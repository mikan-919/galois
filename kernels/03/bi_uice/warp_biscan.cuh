#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// Bi-UICE: Dual Forward-Backward sm_120 Warp-Shuffle Gated Scan (Section 3.2)
//   - Forward scan (j = 0 -> W_blk - 1, W_blk <= 32):
//       f_j = alpha^F_j * f_{j-1} + (1 - alpha^F_j) * u^F_j,   f_{-1} = f_init
//   - Backward scan (j = W_blk - 1 -> 0, W_blk <= 32):
//       b_j = alpha^B_j * b_{j+1} + (1 - alpha^B_j) * u^B_j,   b_{W_blk} = b_init
//
//   1 warp (32 lanes) owns 1 channel d in [0, dim) of 1 block_idx in [0, n_blocks_seq).
//   Lane j in [0, 31] holds macro-clause slot j in [0, W_blk - 1] (zero shared memory!).
//   Logarithmic 5-step associative affine prefix/suffix scan via `__shfl_up_sync` / `__shfl_down_sync`
//   in IEEE FP64 so forward & analytical backward match central differences to < 1e-6.
// =============================================================================

struct BiAffineD {
    double a; // multiplicative decay
    double c; // additive injection
};

// Associative composition for forward recurrence y_j = a_j * y_{j-1} + c_j:
// If left = (a_L, c_L) and right = (a_R, c_R), then right(left(y)) = (a_R * a_L) * y + (a_R * c_L + c_R).
__device__ __forceinline__ BiAffineD bi_compose_fwd(BiAffineD left, BiAffineD right) {
    return {right.a * left.a, right.a * left.c + right.c};
}

// Associative composition for backward recurrence y_j = a_j * y_{j+1} + c_j:
// Applying `cur` after `right` (from j+1 -> j): cur(right(y)) = (cur.a * right.a) * y + (cur.a * right.c + cur.c).
__device__ __forceinline__ BiAffineD bi_compose_bwd(BiAffineD cur, BiAffineD right) {
    return {cur.a * right.a, cur.a * right.c + cur.c};
}

__device__ __forceinline__ double bi_shfl_up_f64(double v, int delta) {
    int hi = __double2hiint(v);
    int lo = __double2loint(v);
    hi = __shfl_up_sync(0xffffffffu, hi, delta);
    lo = __shfl_up_sync(0xffffffffu, lo, delta);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ double bi_shfl_down_f64(double v, int delta) {
    int hi = __double2hiint(v);
    int lo = __double2loint(v);
    hi = __shfl_down_sync(0xffffffffu, hi, delta);
    lo = __shfl_down_sync(0xffffffffu, lo, delta);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ BiAffineD bi_warp_prefix_affine(BiAffineD cur, int lane) {
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        BiAffineD left = {
            bi_shfl_up_f64(cur.a, offset),
            bi_shfl_up_f64(cur.c, offset)
        };
        if (lane >= offset) {
            cur = bi_compose_fwd(left, cur);
        }
    }
    return cur;
}

__device__ __forceinline__ BiAffineD bi_warp_suffix_affine(BiAffineD cur, int lane) {
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        BiAffineD right = {
            bi_shfl_down_f64(cur.a, offset),
            bi_shfl_down_f64(cur.c, offset)
        };
        if (lane + offset < 32) {
            cur = bi_compose_bwd(cur, right);
        }
    }
    return cur;
}

// Forward pass for W_blk <= 32 (1 warp per (blk_id, d)):
//   Input tensors have shape [n_blks, w_blk, dim] (or f_init/b_init: [n_blks, dim] or nullptr).
//   alpha_f_raw, alpha_b_raw: raw gate pre-activations; alpha = sigmoid(raw).
__global__ void k_biuice_warp_biscan_fwd_f32(
    const float* __restrict__ uf_in,         // [n_blks, w_blk, dim]
    const float* __restrict__ ub_in,         // [n_blks, w_blk, dim]
    const float* __restrict__ alpha_f_raw,   // [n_blks, w_blk, dim]
    const float* __restrict__ alpha_b_raw,   // [n_blks, w_blk, dim]
    const float* __restrict__ f_init,        // [n_blks, dim] or nullptr
    const float* __restrict__ b_init,        // [n_blks, dim] or nullptr
    const int32_t* __restrict__ blk_valid_len, // [n_blks] valid length in 1..=w_blk (or nullptr => all w_blk)
    float* __restrict__ f_out,               // [n_blks, w_blk, dim]
    float* __restrict__ b_out,               // [n_blks, w_blk, dim]
    int n_blks,
    int w_blk,
    int dim)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_chains = (size_t)n_blks * dim;
    if (warp_id >= total_chains) return;

    int g = (int)(warp_id / dim);
    int d = (int)(warp_id % dim);
    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;
    if (vlen < 0) vlen = 0;

    bool active = (lane < vlen);
    size_t off = (((size_t)g * w_blk + lane) * dim) + d;

    // 1. Forward scan (j = 0 -> vlen - 1)
    BiAffineD tf = {1.0, 0.0};
    if (active) {
        double af = 1.0 / (1.0 + exp(-(double)alpha_f_raw[off]));
        double uf = (double)uf_in[off];
        tf = {af, (1.0 - af) * uf};
    }
    BiAffineD pref = bi_warp_prefix_affine(tf, lane);
    double f0 = (f_init != nullptr) ? (double)f_init[(size_t)g * dim + d] : 0.0;
    double fj = pref.a * f0 + pref.c;

    // 2. Backward scan (j = vlen - 1 -> 0)
    // Inactive tail lanes j >= vlen carry identity {1.0, 0.0}, so b_{vlen} = b_init propagates cleanly to j = vlen - 1!
    BiAffineD tb = {1.0, 0.0};
    if (active) {
        double ab = 1.0 / (1.0 + exp(-(double)alpha_b_raw[off]));
        double ub = (double)ub_in[off];
        tb = {ab, (1.0 - ab) * ub};
    }
    BiAffineD suff = bi_warp_suffix_affine(tb, lane);
    double b_end = (b_init != nullptr) ? (double)b_init[(size_t)g * dim + d] : 0.0;
    double bj = suff.a * b_end + suff.c;

    if (lane < w_blk) {
        f_out[off] = active ? (float)fj : 0.0f;
        b_out[off] = active ? (float)bj : 0.0f;
    }
}

// Exact analytical backward pass for `k_biuice_warp_biscan_fwd_f32`:
//   Forward recurrence: f_j = af_j * f_{j-1} + (1 - af_j) * uf_j
//     Reverse adjoint (j = vlen - 1 -> 0):
//       df_j = df_out_j + af_{j+1} * df_{j+1}   (suffix affine scan!)
//       duf_j = (1 - af_j) * df_j
//       daf_j = (f_{j-1} - uf_j) * df_j * af_j * (1 - af_j)
//       df_init = af_0 * df_0
//
//   Backward recurrence: b_j = ab_j * b_{j+1} + (1 - ab_j) * ub_j
//     Reverse adjoint (j = 0 -> vlen - 1):
//       db_j = db_out_j + ab_{j-1} * db_{j-1}   (prefix affine scan!)
//       dub_j = (1 - ab_j) * db_j
//       dab_j = (b_{j+1} - ub_j) * db_j * ab_j * (1 - ab_j)
//       db_init = ab_{vlen-1} * db_{vlen-1}
__global__ void k_biuice_warp_biscan_bwd_f32(
    const float* __restrict__ uf_in,
    const float* __restrict__ ub_in,
    const float* __restrict__ alpha_f_raw,
    const float* __restrict__ alpha_b_raw,
    const float* __restrict__ f_init,
    const float* __restrict__ b_init,
    const float* __restrict__ f_out,
    const float* __restrict__ b_out,
    const float* __restrict__ df_out,
    const float* __restrict__ db_out,
    const int32_t* __restrict__ blk_valid_len,
    float* __restrict__ duf_out,
    float* __restrict__ dub_out,
    float* __restrict__ dalpha_f_raw,
    float* __restrict__ dalpha_b_raw,
    float* __restrict__ df_init_out, // optional [n_blks, dim] or nullptr
    float* __restrict__ db_init_out, // optional [n_blks, dim] or nullptr
    int n_blks,
    int w_blk,
    int dim)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_chains = (size_t)n_blks * dim;
    if (warp_id >= total_chains) return;

    int g = (int)(warp_id / dim);
    int d = (int)(warp_id % dim);
    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;
    if (vlen < 0) vlen = 0;

    bool active = (lane < vlen);
    size_t off = (((size_t)g * w_blk + lane) * dim) + d;

    double af = 0.0, uf = 0.0, fj = 0.0, df_ext = 0.0;
    double ab = 0.0, ub = 0.0, bj = 0.0, db_ext = 0.0;
    if (active) {
        af = 1.0 / (1.0 + exp(-(double)alpha_f_raw[off]));
        uf = (double)uf_in[off];
        fj = (double)f_out[off];
        df_ext = (double)df_out[off];

        ab = 1.0 / (1.0 + exp(-(double)alpha_b_raw[off]));
        ub = (double)ub_in[off];
        bj = (double)b_out[off];
        db_ext = (double)db_out[off];
    }

    // Recompute exact FP64 forward scan state `fj` & backward scan state `bj` in registers
    // (avoiding FP32 roundoff in stored `f_out`/`b_out` across 32 steps!)
    BiAffineD tf_fwd = active ? BiAffineD{af, (1.0 - af) * uf} : BiAffineD{1.0, 0.0};
    BiAffineD pref_fwd = bi_warp_prefix_affine(tf_fwd, lane);
    double f0 = (f_init != nullptr) ? (double)f_init[(size_t)g * dim + d] : 0.0;
    double fj_exact = pref_fwd.a * f0 + pref_fwd.c;

    BiAffineD tb_fwd = active ? BiAffineD{ab, (1.0 - ab) * ub} : BiAffineD{1.0, 0.0};
    BiAffineD suff_fwd = bi_warp_suffix_affine(tb_fwd, lane);
    double b_end = (b_init != nullptr) ? (double)b_init[(size_t)g * dim + d] : 0.0;
    double bj_exact = suff_fwd.a * b_end + suff_fwd.c;
    (void)fj;
    (void)bj;

    // --- Adjoint of Forward Scan (suffix scan over j = vlen-1 -> 0) ---
    // Need af_{j+1} at lane j:
    double af_next = bi_shfl_down_f64(af, 1);
    if (!active || (lane + 1 >= vlen)) {
        af_next = 0.0;
    }
    BiAffineD adj_f_step = active ? BiAffineD{af_next, df_ext} : BiAffineD{1.0, 0.0};
    BiAffineD adj_f_suff = bi_warp_suffix_affine(adj_f_step, lane);
    double df_tot = active ? adj_f_suff.c : 0.0;

    double f_prev = bi_shfl_up_f64(fj_exact, 1);
    if (lane == 0) f_prev = f0;

    double duf = active ? ((1.0 - af) * df_tot) : 0.0;
    double daf_raw = active ? ((f_prev - uf) * df_tot * af * (1.0 - af)) : 0.0;

    if (df_init_out != nullptr && lane == 0) {
        df_init_out[(size_t)g * dim + d] = (vlen > 0) ? (float)(af * df_tot) : 0.0f;
    }

    // --- Adjoint of Backward Scan (prefix scan over j = 0 -> vlen-1) ---
    // Need ab_{j-1} at lane j:
    double ab_prev = bi_shfl_up_f64(ab, 1);
    if (!active || lane == 0) {
        ab_prev = 0.0;
    }
    BiAffineD adj_b_step = active ? BiAffineD{ab_prev, db_ext} : BiAffineD{1.0, 0.0};
    BiAffineD adj_b_pref = bi_warp_prefix_affine(adj_b_step, lane);
    double db_tot = active ? adj_b_pref.c : 0.0;

    double b_next = bi_shfl_down_f64(bj_exact, 1);
    if (lane + 1 == vlen) b_next = b_end;

    double dub = active ? ((1.0 - ab) * db_tot) : 0.0;
    double dab_raw = active ? ((b_next - ub) * db_tot * ab * (1.0 - ab)) : 0.0;

    if (db_init_out != nullptr) {
        if (vlen == 0 && lane == 0) {
            db_init_out[(size_t)g * dim + d] = 0.0f;
        } else if (vlen > 0 && lane == vlen - 1) {
            db_init_out[(size_t)g * dim + d] = (float)(ab * db_tot);
        }
    }

    if (lane < w_blk) {
        duf_out[off] = (float)duf;
        dub_out[off] = (float)dub;
        dalpha_f_raw[off] = (float)daf_raw;
        dalpha_b_raw[off] = (float)dab_raw;
    }
}

// Multi-warp fallback for 32 < W_blk <= 64 (1 thread per (g, d) sequential 64-step register scan)
__global__ void k_biuice_seq64_biscan_fwd_f32(
    const float* __restrict__ uf_in,
    const float* __restrict__ ub_in,
    const float* __restrict__ alpha_f_raw,
    const float* __restrict__ alpha_b_raw,
    const float* __restrict__ f_init,
    const float* __restrict__ b_init,
    const int32_t* __restrict__ blk_valid_len,
    float* __restrict__ f_out,
    float* __restrict__ b_out,
    int n_blks,
    int w_blk,
    int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_blks * dim;
    if (idx >= total) return;
    int g = (int)(idx / dim);
    int d = (int)(idx % dim);
    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;
    if (vlen < 0) vlen = 0;

    double f_cur = (f_init != nullptr) ? (double)f_init[idx] : 0.0;
    for (int j = 0; j < w_blk; ++j) {
        size_t off = (((size_t)g * w_blk + j) * dim) + d;
        if (j < vlen) {
            double af = 1.0 / (1.0 + exp(-(double)alpha_f_raw[off]));
            f_cur = af * f_cur + (1.0 - af) * (double)uf_in[off];
            f_out[off] = (float)f_cur;
        } else {
            f_out[off] = 0.0f;
        }
    }

    double b_cur = (b_init != nullptr) ? (double)b_init[idx] : 0.0;
    for (int j = w_blk - 1; j >= 0; --j) {
        size_t off = (((size_t)g * w_blk + j) * dim) + d;
        if (j < vlen) {
            double ab = 1.0 / (1.0 + exp(-(double)alpha_b_raw[off]));
            b_cur = ab * b_cur + (1.0 - ab) * (double)ub_in[off];
            b_out[off] = (float)b_cur;
        } else {
            b_out[off] = 0.0f;
        }
    }
}

__global__ void k_biuice_seq64_biscan_bwd_f32(
    const float* __restrict__ uf_in,
    const float* __restrict__ ub_in,
    const float* __restrict__ alpha_f_raw,
    const float* __restrict__ alpha_b_raw,
    const float* __restrict__ f_init,
    const float* __restrict__ b_init,
    const float* __restrict__ f_out,
    const float* __restrict__ b_out,
    const float* __restrict__ df_out,
    const float* __restrict__ db_out,
    const int32_t* __restrict__ blk_valid_len,
    float* __restrict__ duf_out,
    float* __restrict__ dub_out,
    float* __restrict__ dalpha_f_raw,
    float* __restrict__ dalpha_b_raw,
    float* __restrict__ df_init_out,
    float* __restrict__ db_init_out,
    int n_blks,
    int w_blk,
    int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_blks * dim;
    if (idx >= total) return;
    int g = (int)(idx / dim);
    int d = (int)(idx % dim);
    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;
    if (vlen < 0) vlen = 0;

    double f0 = (f_init != nullptr) ? (double)f_init[idx] : 0.0;
    double df_carry = 0.0;
    for (int j = w_blk - 1; j >= 0; --j) {
        size_t off = (((size_t)g * w_blk + j) * dim) + d;
        if (j >= vlen) {
            duf_out[off] = 0.0f;
            dalpha_f_raw[off] = 0.0f;
            continue;
        }
        double af = 1.0 / (1.0 + exp(-(double)alpha_f_raw[off]));
        double uf = (double)uf_in[off];
        double f_prev = (j > 0) ? (double)f_out[(((size_t)g * w_blk + (j - 1)) * dim) + d] : f0;
        double df = (double)df_out[off] + df_carry;
        duf_out[off] = (float)((1.0 - af) * df);
        dalpha_f_raw[off] = (float)((f_prev - uf) * df * af * (1.0 - af));
        df_carry = af * df;
    }
    if (df_init_out != nullptr) df_init_out[idx] = (float)df_carry;

    double b_end = (b_init != nullptr) ? (double)b_init[idx] : 0.0;
    double db_carry = 0.0;
    for (int j = 0; j < w_blk; ++j) {
        size_t off = (((size_t)g * w_blk + j) * dim) + d;
        if (j >= vlen) {
            dub_out[off] = 0.0f;
            dalpha_b_raw[off] = 0.0f;
            continue;
        }
        double ab = 1.0 / (1.0 + exp(-(double)alpha_b_raw[off]));
        double ub = (double)ub_in[off];
        double b_next = (j + 1 < vlen) ? (double)b_out[(((size_t)g * w_blk + (j + 1)) * dim) + d] : b_end;
        double db = (double)db_out[off] + db_carry;
        dub_out[off] = (float)((1.0 - ab) * db);
        dalpha_b_raw[off] = (float)((b_next - ub) * db * ab * (1.0 - ab));
        db_carry = ab * db;
    }
    if (db_init_out != nullptr) db_init_out[idx] = (float)db_carry;
}

// 100%-coalesced 1-thread-per-(g, d) native FP32 forward/backward scan for fast training (`g_use_fast_gemm != 0`)
__global__ void k_biuice_coalesced_biscan_fwd_fast_f32(
    const float* __restrict__ uf_in,
    const float* __restrict__ ub_in,
    const float* __restrict__ alpha_f_raw,
    const float* __restrict__ alpha_b_raw,
    const float* __restrict__ f_init,
    const float* __restrict__ b_init,
    const int32_t* __restrict__ blk_valid_len,
    float* __restrict__ f_out,
    float* __restrict__ b_out,
    int n_blks,
    int w_blk,
    int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_blks * dim;
    if (idx >= total) return;
    int g = (int)(idx / dim);
    int d = (int)(idx % dim);
    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;
    if (vlen < 0) vlen = 0;

    size_t g_base = (size_t)g * w_blk * dim + d;
    float f_cur = (f_init != nullptr) ? f_init[idx] : 0.0f;
    for (int j = 0; j < vlen; ++j) {
        size_t off = g_base + (size_t)j * dim;
        float af = 1.0f / (1.0f + expf(-alpha_f_raw[off]));
        f_cur = af * f_cur + (1.0f - af) * uf_in[off];
        f_out[off] = f_cur;
    }
    for (int j = vlen; j < w_blk; ++j) {
        f_out[g_base + (size_t)j * dim] = 0.0f;
    }

    float b_cur = (b_init != nullptr) ? b_init[idx] : 0.0f;
    for (int j = w_blk - 1; j >= vlen; --j) {
        b_out[g_base + (size_t)j * dim] = 0.0f;
    }
    for (int j = vlen - 1; j >= 0; --j) {
        size_t off = g_base + (size_t)j * dim;
        float ab = 1.0f / (1.0f + expf(-alpha_b_raw[off]));
        b_cur = ab * b_cur + (1.0f - ab) * ub_in[off];
        b_out[off] = b_cur;
    }
}

__global__ void k_biuice_coalesced_biscan_bwd_fast_f32(
    const float* __restrict__ uf_in,
    const float* __restrict__ ub_in,
    const float* __restrict__ alpha_f_raw,
    const float* __restrict__ alpha_b_raw,
    const float* __restrict__ f_init,
    const float* __restrict__ b_init,
    const float* __restrict__ f_out,
    const float* __restrict__ b_out,
    const float* __restrict__ df_out,
    const float* __restrict__ db_out,
    const int32_t* __restrict__ blk_valid_len,
    float* __restrict__ duf_out,
    float* __restrict__ dub_out,
    float* __restrict__ dalpha_f_raw,
    float* __restrict__ dalpha_b_raw,
    float* __restrict__ df_init_out,
    float* __restrict__ db_init_out,
    int n_blks,
    int w_blk,
    int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_blks * dim;
    if (idx >= total) return;
    int g = (int)(idx / dim);
    int d = (int)(idx % dim);
    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;
    if (vlen < 0) vlen = 0;

    size_t g_base = (size_t)g * w_blk * dim + d;
    for (int j = vlen; j < w_blk; ++j) {
        size_t off = g_base + (size_t)j * dim;
        duf_out[off] = 0.0f;
        dalpha_f_raw[off] = 0.0f;
        dub_out[off] = 0.0f;
        dalpha_b_raw[off] = 0.0f;
    }

    float f0 = (f_init != nullptr) ? f_init[idx] : 0.0f;
    float df_carry = 0.0f;
    for (int j = vlen - 1; j >= 0; --j) {
        size_t off = g_base + (size_t)j * dim;
        float af = 1.0f / (1.0f + expf(-alpha_f_raw[off]));
        float uf = uf_in[off];
        float f_prev = (j > 0) ? f_out[off - (size_t)dim] : f0;
        float df = df_out[off] + df_carry;
        duf_out[off] = (1.0f - af) * df;
        dalpha_f_raw[off] = (f_prev - uf) * df * af * (1.0f - af);
        df_carry = af * df;
    }
    if (df_init_out != nullptr) df_init_out[idx] = df_carry;

    float b_end = (b_init != nullptr) ? b_init[idx] : 0.0f;
    float db_carry = 0.0f;
    for (int j = 0; j < vlen; ++j) {
        size_t off = g_base + (size_t)j * dim;
        float ab = 1.0f / (1.0f + expf(-alpha_b_raw[off]));
        float ub = ub_in[off];
        float b_next = (j + 1 < vlen) ? b_out[off + (size_t)dim] : b_end;
        float db = db_out[off] + db_carry;
        dub_out[off] = (1.0f - ab) * db;
        dalpha_b_raw[off] = (b_next - ub) * db * ab * (1.0f - ab);
        db_carry = ab * db;
    }
    if (db_init_out != nullptr) db_init_out[idx] = db_carry;
}
