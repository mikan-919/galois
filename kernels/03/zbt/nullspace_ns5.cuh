// kernels/03/zbt/nullspace_ns5.cuh — Zero-Backprop Titans (ZBT v0.2) Nullspace-Protected NS5 & 3-Clock CMS Kernels
//   - Power-Iteration + FP64-Accumulated Modified Gram-Schmidt Protection Subspace P_l (P_l^T P_l = I)
//   - Provenance-Gated Outlier-Bounded Epistemic Surprise Pseudo-Gradient G_l (Eq. 1, O(1) depth memory)
//   - Dense & Exact C x C Factored Nullspace-Projected 5-Iteration Quintic NS5(beta=3.4445) (Eq. 2)
//   - Clock-1 Orthonormal Low-Rank Fast Delta Update (A_l, B_l with B_l^T P_l = 0, Eq. 3)
//   - Clock-2 Subspace-Split Spherical Geodesic Sleep Consolidation (||W_l^base||_F == ||W_l^(0)||_F AND W_l^base P_l == W_l^(0) P_l)
//   - Galois-03 Zero-Sync Byte-to-Word Residual Reduction & Active-Support Nibble-DFA Row Masking
#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define ZBT_TILE 16

__device__ __forceinline__ double zbt_warp_sum_f64(double v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float zbt_warp_sum_f32(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

// -----------------------------------------------------------------------------
// 1. Tiled Shared-Memory Row-Major FP32 GEMM (Zero cuBLAS Workspace Overhead!)
//    C[M, N] = alpha * op(A)[M, K] * op(B)[K, N] + beta * C[M, N]
// -----------------------------------------------------------------------------
__global__ void k_zbt_gemm_f32(
    int trans_a,
    int trans_b,
    int M,
    int N,
    int K,
    float alpha,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float beta,
    float* __restrict__ C
) {
    __shared__ float sA[ZBT_TILE][ZBT_TILE + 1];
    __shared__ float sB[ZBT_TILE][ZBT_TILE + 1];

    int tx = threadIdx.x; // col within tile [0..15]
    int ty = threadIdx.y; // row within tile [0..15]
    int row = blockIdx.y * ZBT_TILE + ty;
    int col = blockIdx.x * ZBT_TILE + tx;

    double acc = 0.0;
    int n_tiles = (K + ZBT_TILE - 1) / ZBT_TILE;

    for (int t = 0; t < n_tiles; ++t) {
        int k_a = t * ZBT_TILE + tx;
        int k_b = t * ZBT_TILE + ty;

        if (row < M && k_a < K) {
            sA[ty][tx] = trans_a ? A[(size_t)k_a * M + row] : A[(size_t)row * K + k_a];
        } else {
            sA[ty][tx] = 0.0f;
        }

        if (k_b < K && col < N) {
            sB[ty][tx] = trans_b ? B[(size_t)col * K + k_b] : B[(size_t)k_b * N + col];
        } else {
            sB[ty][tx] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int j = 0; j < ZBT_TILE; ++j) {
            acc += (double)sA[ty][j] * (double)sB[j][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        size_t idx = (size_t)row * N + col;
        double prev = (beta == 0.0f) ? 0.0 : ((double)beta * (double)C[idx]);
        C[idx] = (float)((double)alpha * acc + prev);
    }
}

inline void zbt_launch_gemm_f32(
    int trans_a,
    int trans_b,
    int M,
    int N,
    int K,
    float alpha,
    const float* A,
    const float* B,
    float beta,
    float* C
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 threads(ZBT_TILE, ZBT_TILE);
    dim3 blocks((N + ZBT_TILE - 1) / ZBT_TILE, (M + ZBT_TILE - 1) / ZBT_TILE);
    k_zbt_gemm_f32<<<blocks, threads>>>(trans_a, trans_b, M, N, K, alpha, A, B, beta, C);
}

// -----------------------------------------------------------------------------
// 2. FP64-Accumulated Frobenius Norm Squared & Matrix Scaling / Transpose
// -----------------------------------------------------------------------------
__global__ void k_zbt_frob_sq_f64(size_t n, const float* __restrict__ x, double* __restrict__ out_n2) {
    size_t tid = threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    double acc = 0.0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        double v = (double)x[i];
        acc += v * v;
    }
    acc = zbt_warp_sum_f64(acc);
    __shared__ double sh[8];
    if ((tid & 31) == 0) sh[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (size_t w = 0; w < (blockDim.x >> 5); ++w) tot += sh[w];
        atomicAdd(out_n2, tot);
    }
}

__global__ void k_zbt_norm_copy_transpose_f32(
    int R,
    int C,
    int do_transpose,
    const double* __restrict__ d_n2,
    float numer_scale,
    const float* __restrict__ src,
    float* __restrict__ dst
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)R * (size_t)C;
    if (idx >= tot) return;
    double nrm = sqrt(d_n2[0]);
    float sc = (nrm > 1e-18) ? (float)((double)numer_scale / nrm) : 0.0f;
    if (!do_transpose) {
        dst[idx] = src[idx] * sc;
    } else {
        int r = (int)(idx / (size_t)C);
        int c = (int)(idx % (size_t)C);
        dst[(size_t)c * (size_t)R + (size_t)r] = src[idx] * sc;
    }
}

// Transposes X[C, D] -> X_t[D, C] with optional per-token weight gamma[i] * inv_c (for Factored-NS5).
__global__ void k_zbt_scale_rows_transpose_f32(
    int C,
    int D,
    float inv_c,
    const float* __restrict__ gamma, // nullable -> uniform 1.0f (ignoring inv_c)
    const float* __restrict__ src,   // [C, D]
    float* __restrict__ dst          // [D, C]
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)C * (size_t)D;
    if (idx >= tot) return;
    int i = (int)(idx / (size_t)D);
    int d = (int)(idx % (size_t)D);
    float w = (gamma != nullptr) ? (gamma[i] * inv_c) : 1.0f;
    dst[(size_t)d * (size_t)C + (size_t)i] = src[idx] * w;
}

// Quintic NS5 Polynomial: B[i, j] = 3.4445 * delta_ij - 4.7750 * A[i, j] + 2.0315 * A2[i, j]
__global__ void k_zbt_ns5_poly_diag_f32(
    int D1,
    const float* __restrict__ A,
    const float* __restrict__ A2,
    float* __restrict__ B_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D1 * D1) return;
    int r = idx / D1;
    int c = idx % D1;
    float diag = (r == c) ? 3.4445f : 0.0f;
    B_out[idx] = diag - 4.7750f * A[idx] + 2.0315f * A2[idx];
}

// -----------------------------------------------------------------------------
// 3. GPU Modified Gram-Schmidt QR Orthonormalization (`QR_Orth`)
//    Orthonormalizes columns of Q [D, R] in-place with FP64 inner products so
//    ||Q^T Q - I_R||_F < 1e-7 AND ||P_prot^T Q||_F < 1e-7 (even on rank-deficient inputs).
// -----------------------------------------------------------------------------
__global__ void k_zbt_mgs_orthonormalize_cols_f32(
    int D,
    int R,
    const float* __restrict__ P_prot, // optional [D, r_prot] to enforce P_prot^T Q = 0 per column!
    int r_prot,
    float* __restrict__ Q
) {
    // Single-block 256-thread cooperative MGS kernel (exact barrier sync across all D rows, zero host round-trips!)
    int tid = threadIdx.x;
    __shared__ double sh_red[8];
    __shared__ double sh_val;

    auto block_dot = [&](int col_a_is_p, int col_a, int col_q) -> double {
        double s = 0.0;
        for (int i = tid; i < D; i += blockDim.x) {
            double va = col_a_is_p
                ? (double)P_prot[(size_t)i * (size_t)r_prot + (size_t)col_a]
                : (double)Q[(size_t)i * (size_t)R + (size_t)col_a];
            double vb = (double)Q[(size_t)i * (size_t)R + (size_t)col_q];
            s += va * vb;
        }
        s = zbt_warp_sum_f64(s);
        if ((tid & 31) == 0) sh_red[tid >> 5] = s;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int w = 0; w < (blockDim.x >> 5); ++w) tot += sh_red[w];
            sh_val = tot;
        }
        __syncthreads();
        return sh_val;
    };

    for (int k = 0; k < R; ++k) {
        // Two-pass deflation against P_prot (if provided) AND previous columns 0..k-1 (MGS2 = machine precision!)
        for (int pass = 0; pass < 2; ++pass) {
            if (P_prot != nullptr && r_prot > 0) {
                for (int p = 0; p < r_prot; ++p) {
                    double dp = block_dot(1, p, k);
                    for (int i = tid; i < D; i += blockDim.x) {
                        Q[(size_t)i * (size_t)R + (size_t)k] = (float)(
                            (double)Q[(size_t)i * (size_t)R + (size_t)k]
                            - dp * (double)P_prot[(size_t)i * (size_t)r_prot + (size_t)p]
                        );
                    }
                    __syncthreads();
                }
            }
            for (int j = 0; j < k; ++j) {
                double dj = block_dot(0, j, k);
                for (int i = tid; i < D; i += blockDim.x) {
                    Q[(size_t)i * (size_t)R + (size_t)k] = (float)(
                        (double)Q[(size_t)i * (size_t)R + (size_t)k]
                        - dj * (double)Q[(size_t)i * (size_t)R + (size_t)j]
                    );
                }
                __syncthreads();
            }
        }

        double n2 = block_dot(0, k, k);
        if (n2 < 1e-20) {
            // Degenerate column fallback: deterministic canonical basis vector with two-pass MGS2 deflation!
            for (int cand = 0; cand < D; ++cand) {
                int idx_c = (k * 37 + cand) % D;
                for (int i = tid; i < D; i += blockDim.x) {
                    Q[(size_t)i * (size_t)R + (size_t)k] = (i == idx_c) ? 1.0f : 0.0f;
                }
                __syncthreads();
                for (int pass = 0; pass < 2; ++pass) {
                    if (P_prot != nullptr && r_prot > 0) {
                        for (int p = 0; p < r_prot; ++p) {
                            double dp = block_dot(1, p, k);
                            for (int i = tid; i < D; i += blockDim.x) {
                                Q[(size_t)i * (size_t)R + (size_t)k] = (float)(
                                    (double)Q[(size_t)i * (size_t)R + (size_t)k]
                                    - dp * (double)P_prot[(size_t)i * (size_t)r_prot + (size_t)p]
                                );
                            }
                            __syncthreads();
                        }
                    }
                    for (int j = 0; j < k; ++j) {
                        double dj = block_dot(0, j, k);
                        for (int i = tid; i < D; i += blockDim.x) {
                            Q[(size_t)i * (size_t)R + (size_t)k] = (float)(
                                (double)Q[(size_t)i * (size_t)R + (size_t)k]
                                - dj * (double)Q[(size_t)i * (size_t)R + (size_t)j]
                            );
                        }
                        __syncthreads();
                    }
                }
                n2 = block_dot(0, k, k);
                if (n2 >= 1e-12) break;
            }
        }
        double inv_n = (n2 > 1e-24) ? (1.0 / sqrt(n2)) : 0.0;
        for (int i = tid; i < D; i += blockDim.x) {
            Q[(size_t)i * (size_t)R + (size_t)k] =
                (float)((double)Q[(size_t)i * (size_t)R + (size_t)k] * inv_n);
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 4. Provenance & Outlier-Bounded Epistemic Surprise Gate + Outer-Product (Eq. 1)
//    - Normal novel regime (`z <= 6.5`): exact `sigmoid((s_i - s_bar - beta_margin) / tau_s)`
//    - Extreme aleatoric spike tail (`z > 6.5`): Gaussian roll-off `exp(-0.15 * (z - 6.5)^2)`
//      + Winsorized EMA statistic `[s_bar - 4.5*tau, s_bar + 4.5*tau]` so 1-off corrupted bytes
//      or random UUID spikes cannot hijack `s_bar` or rank-1 updates!
// -----------------------------------------------------------------------------
__global__ void k_zbt_surprise_gate_f32(
    int C,
    float s_bar,
    float beta_margin,
    float tau_s,
    const float* __restrict__ s_nll,
    const uint8_t* __restrict__ pi_prov,
    float* __restrict__ gamma_out,
    double* __restrict__ stats_out // [0] = sum(gamma), [1] = sum(pi_prov * s_winsor), [2] = sum(pi_prov)
) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    double g_val = 0.0, s_val = 0.0, p_cnt = 0.0;
    if (i < C) {
        uint8_t pv = (pi_prov != nullptr) ? pi_prov[i] : 1u;
        if (pv != 0u) {
            float tau_eff = fmaxf(tau_s, 1e-4f);
            float s_raw = s_nll[i];
            float z_raw = (s_raw - s_bar - beta_margin) / tau_eff;
            float z_sig = fminf(fmaxf(z_raw, -20.0f), 20.0f);
            float g = 1.0f / (1.0f + expf(-z_sig));
            if (s_bar > 0.05f) {
                float z_out = (s_raw - s_bar) / tau_eff;
                if (z_out > 6.5f) {
                    float dz = fminf(z_out - 6.5f, 12.0f);
                    g *= expf(-0.15f * dz * dz);
                }
            }
            gamma_out[i] = g;
            g_val = (double)g;
            float s_win = s_raw;
            if (s_bar > 0.05f) {
                float s_win_hi = s_bar + 4.5f * tau_eff;
                float s_win_lo = fmaxf(0.0f, s_bar - 4.5f * tau_eff);
                s_win = fminf(fmaxf(s_raw, s_win_lo), s_win_hi);
            }
            s_val = (double)s_win;
            p_cnt = 1.0;
        } else {
            gamma_out[i] = 0.0f;
        }
    }
    double sg = zbt_warp_sum_f64(g_val);
    double ss = zbt_warp_sum_f64(s_val);
    double sp = zbt_warp_sum_f64(p_cnt);
    if ((tid & 31) == 0 && stats_out != nullptr) {
        atomicAdd(&stats_out[0], sg);
        atomicAdd(&stats_out[1], ss);
        atomicAdd(&stats_out[2], sp);
    }
}

__global__ void k_zbt_weighted_outer_grad_f32(
    int C,
    int d_out,
    int d_in,
    const float* __restrict__ gamma, // [C]
    const float* __restrict__ E_err, // [C, d_out]
    const float* __restrict__ X_act, // [C, d_in]
    float* __restrict__ G_out        // [d_out, d_in]
) {
    __shared__ float sE[ZBT_TILE][ZBT_TILE + 1]; // [tile_dout, tile_c]
    __shared__ float sX[ZBT_TILE][ZBT_TILE + 1]; // [tile_c, tile_din]

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int r_out = blockIdx.y * ZBT_TILE + ty;
    int c_in  = blockIdx.x * ZBT_TILE + tx;

    double acc = 0.0;
    int n_tiles = (C + ZBT_TILE - 1) / ZBT_TILE;
    for (int t = 0; t < n_tiles; ++t) {
        int ci_e = t * ZBT_TILE + tx;
        int ci_x = t * ZBT_TILE + ty;

        if (r_out < d_out && ci_e < C) {
            sE[ty][tx] = gamma[ci_e] * E_err[(size_t)ci_e * (size_t)d_out + (size_t)r_out];
        } else {
            sE[ty][tx] = 0.0f;
        }
        if (ci_x < C && c_in < d_in) {
            sX[ty][tx] = X_act[(size_t)ci_x * (size_t)d_in + (size_t)c_in];
        } else {
            sX[ty][tx] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < ZBT_TILE; ++j) {
            acc += (double)sE[ty][j] * (double)sX[j][tx];
        }
        __syncthreads();
    }

    if (r_out < d_out && c_in < d_in) {
        float inv_c = 1.0f / fmaxf((float)C, 1.0f);
        G_out[(size_t)r_out * (size_t)d_in + (size_t)c_in] = (float)(acc * (double)inv_c);
    }
}

// -----------------------------------------------------------------------------
// 5. Clock-1 Linear Combination Helper & Clock-2 Spherical Geodesic Sleep Merge
// -----------------------------------------------------------------------------
__global__ void k_zbt_axpby_f32(
    size_t n,
    float a,
    const float* __restrict__ X,
    float b,
    const float* __restrict__ Y,
    float* __restrict__ Out
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        Out[i] = a * X[i] + b * Y[i];
    }
}

// Fuses W_base += eta_slow * (A_top * B_top^T) (handling both [d_out, d_in] and [d_in, d_out] layouts)
// and optionally accumulates ||W_base_updated||_F^2 in FP64 when out_n2 != nullptr.
__global__ void k_zbt_sleep_fuse_and_norm_f32(
    int d_out,
    int d_in,
    int r_persist,
    int base_is_din_dout,
    float eta_slow,
    const float* __restrict__ A_top, // [d_out, r_persist]
    const float* __restrict__ B_top, // [d_in, r_persist]
    float* __restrict__ W_base,
    double* __restrict__ out_n2
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)d_out * (size_t)d_in;
    double sq = 0.0;
    if (idx < tot) {
        int r_out, c_in;
        if (!base_is_din_dout) {
            r_out = (int)(idx / (size_t)d_in);
            c_in  = (int)(idx % (size_t)d_in);
        } else {
            c_in  = (int)(idx / (size_t)d_out);
            r_out = (int)(idx % (size_t)d_out);
        }
        double delta = 0.0;
        const float* ar = A_top + (size_t)r_out * (size_t)r_persist;
        const float* br = B_top + (size_t)c_in * (size_t)r_persist;
        for (int k = 0; k < r_persist; ++k) {
            delta += (double)ar[k] * (double)br[k];
        }
        double w_new = (double)W_base[idx] + (double)eta_slow * delta;
        W_base[idx] = (float)w_new;
        sq = w_new * w_new;
    }
    if (out_n2 != nullptr) {
        sq = zbt_warp_sum_f64(sq);
        __shared__ double sh[8];
        int tid = threadIdx.x;
        if ((tid & 31) == 0) sh[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            double sum_b = 0.0;
            for (int w = 0; w < (blockDim.x >> 5); ++w) sum_b += sh[w];
            atomicAdd(out_n2, sum_b);
        }
    }
}

__global__ void k_zbt_sleep_sphere_lock_f32(
    size_t n,
    double target_frob_norm,
    const double* __restrict__ cur_n2,
    float* __restrict__ W_base
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double cur = sqrt(cur_n2[0]);
    double scale = (cur > 1e-18) ? (target_frob_norm / cur) : ((target_frob_norm == 0.0) ? 0.0 : 1.0);
    W_base[i] = (float)((double)W_base[i] * scale);
}

// -----------------------------------------------------------------------------
// 6. Galois-03 Zero-Sync Byte-to-Word Residual Reduction & Active-Support Nibble Masking
// -----------------------------------------------------------------------------

// Deterministic FP64-accumulated byte-to-word residual reduction (`[nb, d_byte] -> [nw, d_byte]`)
// exploiting TreeBatch's monotonically non-decreasing `byte_to_word[0..nb)` index array:
// Zero atomicAdd, zero host D2H/H2D round-trips, zero allocations!
__global__ void k_zbt_reduce_bytes_to_words_f32(
    const float* __restrict__ ds_byte,       // [nb, d_byte]
    const int32_t* __restrict__ byte_to_word,// [nb] sorted non-decreasing in [0, nw)
    const int32_t* __restrict__ byte_slot,   // [nb] nullable; if non-null, requires 0 <= slot < max_b_per_word
    int nb,
    int nw,
    int max_b_per_word,
    int d_byte,
    float scale_w,
    float* __restrict__ e_ctx_out            // [nw, d_byte]
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nw * (size_t)d_byte;
    if (idx >= tot) return;

    int w = (int)(idx / (size_t)d_byte);
    int d = (int)(idx % (size_t)d_byte);

    // Binary search lower_bound for first byte index b0 with byte_to_word[b0] >= w
    int lo = 0;
    int hi = nb;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (byte_to_word[mid] < w) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    double acc = 0.0;
    for (int b = lo; b < nb && byte_to_word[b] == w; ++b) {
        if (byte_slot == nullptr || ((uint32_t)byte_slot[b] < (uint32_t)max_b_per_word)) {
            acc += (double)ds_byte[(size_t)b * (size_t)d_byte + (size_t)d];
        }
    }
    e_ctx_out[idx] = (float)(acc * (double)scale_w);
}

// Active-Support Nibble-DFA Negative-Class Row Masking & Zero-Sum Active-Band Centering:
//   - Marks observed high nibbles `h = targets[b] >> 4` across `b in 0..nb`.
//   - Zeros unobserved high-nibble rows `dw_hi[h, :]` (`0..16`) AND `dw_lo[16*h .. 16*h+16, :]` (`16..272`),
//     so unobserved UTF-8 script bands (e.g. Japanese `0xE` during pure-ASCII adaptation) remain `0.0f`
//     identically through NS5 and Clock-1!
//   - Centers active high-nibble rows so `sum_{h=0..15} dw_hi[h, :] == 0` (no global script-prior cannibalization).
__global__ void k_zbt_mask_active_nibble_rows_f32(
    const uint8_t* __restrict__ d_targets, // [nb]
    int nb,
    int d_byte,
    float* __restrict__ d_g_nib            // [272, d_byte]
) {
    __shared__ uint32_t s_hi_mask;
    if (threadIdx.x == 0) {
        s_hi_mask = 0u;
    }
    __syncthreads();

    uint32_t local_mask = 0u;
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        uint32_t h = (uint32_t)(d_targets[i] >> 4);
        local_mask |= (1u << h);
    }
    if (local_mask != 0u) {
        atomicOr(&s_hi_mask, local_mask);
    }
    __syncthreads();

    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= d_byte) return;

    uint32_t mask = s_hi_mask;
    int n_active = __popc(mask);

    double active_sum = 0.0;
    for (int h = 0; h < 16; ++h) {
        size_t idx = (size_t)h * (size_t)d_byte + (size_t)d;
        if ((mask >> h) & 1u) {
            active_sum += (double)d_g_nib[idx];
        } else {
            d_g_nib[idx] = 0.0f;
        }
    }

    if (n_active >= 2) {
        double mean_act = active_sum / (double)n_active;
        for (int h = 0; h < 16; ++h) {
            if ((mask >> h) & 1u) {
                size_t idx = (size_t)h * (size_t)d_byte + (size_t)d;
                d_g_nib[idx] = (float)((double)d_g_nib[idx] - mean_act);
            }
        }
    } else {
        for (int h = 0; h < 16; ++h) {
            d_g_nib[(size_t)h * (size_t)d_byte + (size_t)d] = 0.0f;
        }
    }

    for (int h = 0; h < 16; ++h) {
        if (((mask >> h) & 1u) == 0u) {
            for (int lo = 0; lo < 16; ++lo) {
                d_g_nib[(size_t)(16 + h * 16 + lo) * (size_t)d_byte + (size_t)d] = 0.0f;
            }
        }
    }
}
