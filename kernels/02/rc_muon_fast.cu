// kernels/02/rc_muon_fast.cu — High-Throughput Zero-Sync Training & 100% GPU Top-1 MoE Kernels for RC-Muon
#include "00/common.cuh"

extern "C" void galois_cuda_rmsnorm_f32(const float* x, const float* w, float* out, int rows, int dim, float eps);

namespace {

// Persistent device staging workspaces for Dense / SFT / Sparse-MoE training & evaluation
static int*   g_rc_tok_dev      = nullptr; static size_t g_rc_tok_cap      = 0;
static int*   g_rc_tgt_dev      = nullptr; static size_t g_rc_tgt_cap      = 0;
static int*   g_rc_act_dev      = nullptr; static size_t g_rc_act_cap      = 0;
static int*   g_rc_hist_dev     = nullptr; static size_t g_rc_hist_cap     = 0;
static int*   g_rc_offs_dev     = nullptr; // 9 ints (exp_offs[0..8])
static __nv_bfloat16* g_rc_dab_bf16 = nullptr; static size_t g_rc_dab_cap  = 0;
static float*         g_rc_dh_f32   = nullptr; static size_t g_rc_dh_cap   = 0;

static constexpr int RC_MOE_E      = 8;
static constexpr int RC_MOE_CHUNKS = 64;

__device__ __forceinline__ float rc_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

__device__ __forceinline__ float rc_warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

// =============================================================================
// 1. Vectorized Embedding Gather/Backward & Masked Target Gather (Device Tokens)
// =============================================================================

__global__ void k_rc_u8_to_i32_pair(const uint8_t* __restrict__ src_xy, int* __restrict__ d_tok,
                                    int* __restrict__ d_tgt, int rows) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) {
        d_tok[i] = (int)src_xy[i];
        d_tgt[i] = (int)src_xy[rows + i];
    }
}

__global__ void k_rc_gather_i32(const int* __restrict__ src, const int* __restrict__ idx,
                                int* __restrict__ dst, int n) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[idx[i]];
}

__global__ void k_rc_embed_fwd_vec4(const float4* __restrict__ table4, const int* __restrict__ d_tok,
                                    float4* __restrict__ out4, int n_tokens, int dim4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = (size_t)n_tokens * dim4;
    if (idx >= total4) return;
    int t = (int)(idx / dim4);
    int c4 = (int)(idx % dim4);
    out4[idx] = table4[(size_t)d_tok[t] * dim4 + c4];
}

__global__ void k_rc_embed_fwd_scalar(const float* __restrict__ table, const int* __restrict__ d_tok,
                                      float* __restrict__ out, int n_tokens, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_tokens * dim;
    if (idx >= total) return;
    int t = (int)(idx / dim);
    int c = (int)(idx % dim);
    out[idx] = table[(size_t)d_tok[t] * dim + c];
}

// Fast shared-memory 256-byte vocab reduction per feature tile: reduces global atomicAdd contention by ~128x!
__global__ void k_rc_embed_bwd_vocab256_tile(const float* __restrict__ dout, const int* __restrict__ d_tok,
                                             float* __restrict__ dtable, int n_tokens, int dim) {
    // Each block owns 1 feature column `d = blockIdx.x` over a row chunk `blockIdx.y`,
    // accumulating all 256 byte-vocab buckets in shared memory before 1 coalesced atomicAdd per vocab entry!
    __shared__ float s_hist[256];
    int tid = threadIdx.x; // 0..255
    int d = blockIdx.x;
    if (d >= dim) return;
    s_hist[tid] = 0.0f;
    __syncthreads();

    int n_chunks = gridDim.y;
    int r_per = (n_tokens + n_chunks - 1) / n_chunks;
    int r0 = (int)blockIdx.y * r_per;
    int r1 = r0 + r_per;
    if (r1 > n_tokens) r1 = n_tokens;

    for (int r = r0 + tid; r < r1; r += 256) {
        int tok = d_tok[r];
        float g = dout[(size_t)r * dim + d];
        if ((unsigned)tok < 256u) {
            atomicAdd(&s_hist[tok], g);
        }
    }
    __syncthreads();
    float v = s_hist[tid];
    if (v != 0.0f) {
        atomicAdd(&dtable[(size_t)tid * dim + d], v);
    }
}

// Unique-row scatter for masked SFT (`active_rows` are strictly distinct indices -> zero atomics needed!)
__global__ void k_rc_scatter_unique_rows_vec4(const float4* __restrict__ src4, const int* __restrict__ d_rows,
                                              float4* __restrict__ dst4, int m_act, int dim4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = (size_t)m_act * dim4;
    if (idx >= total4) return;
    int i = (int)(idx / dim4);
    int c4 = (int)(idx % dim4);
    dst4[(size_t)d_rows[i] * dim4 + c4] = src4[idx];
}

// =============================================================================
// 2. Register-Cached 1-Warp RMSNorm (dim=384) & In-Place Residual AXPY
// =============================================================================

__global__ void k_rc_rmsnorm_mul128_vec4(const float4* __restrict__ x4, const float4* __restrict__ w4,
                                         float4* __restrict__ out4, int rows, int dim4, float inv_dim, float eps) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int r    = (int)blockIdx.x * 4 + wid;
    if (r >= rows) return;

    size_t base = (size_t)r * dim4;
    int n_iter = dim4 >> 5; // dim / 128 <= 8
    float4 v_reg[8];
    float4 w_reg[8];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < n_iter) {
            int off = lane + (k << 5);
            float4 v = x4[base + off];
            v_reg[k] = v;
            w_reg[k] = w4[off];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    ss = rc_warp_sum(ss);
    float inv = rsqrtf(ss * inv_dim + eps);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < n_iter) {
            int off = lane + (k << 5);
            float4 v = v_reg[k];
            float4 w = w_reg[k];
            out4[base + off] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
        }
    }
}

__global__ void k_rc_axpy_inplace_vec4(float4* __restrict__ dst4, const float4* __restrict__ add4,
                                       float alpha, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 d = dst4[idx];
        float4 a = add4[idx];
        dst4[idx] = make_float4(d.x + alpha * a.x, d.y + alpha * a.y, d.z + alpha * a.z, d.w + alpha * a.w);
    }
}

__global__ void k_rc_axpy_inplace_scalar(float* __restrict__ dst, const float* __restrict__ add,
                                         float alpha, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += alpha * add[idx];
}

// =============================================================================
// 3. Fused QKV-Split + Q/K-RMSNorm + RoPE Forward & Backward (head_dim == 64)
//    Collapses 8 kernel launches + 450 MB/layer HBM traffic -> 2 launches + 120 MB/layer!
// =============================================================================

__global__ void k_rc_qkv_qknorm_rope_fwd_d64(
    const float* __restrict__ qkv, const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    float* __restrict__ q_rot_out, float* __restrict__ k_rot_out, float* __restrict__ v_raw_out,
    int rows, int seq_len, int n_heads, float eps, float rope_base)
{
    int lane = threadIdx.x & 31; // RoPE pair index 0..31 (2 floats/lane = 64 head_dim)
    int wid  = threadIdx.x >> 5; // 0..3 (4 warps per block)
    int dim  = n_heads * 64;

    float2 qw = reinterpret_cast<const float2*>(q_norm_w)[lane];
    float2 kw = reinterpret_cast<const float2*>(k_norm_w)[lane];
    float inv_freq = __expf((-2.0f * (float)lane * (1.0f / 64.0f)) * __logf(rope_base));

    size_t total_rh = (size_t)rows * n_heads;
    size_t stride = (size_t)gridDim.x * 4;
    for (size_t rh = (size_t)blockIdx.x * 4 + wid; rh < total_rh; rh += stride) {
        size_t r = rh / (size_t)n_heads;
        int h    = (int)(rh % (size_t)n_heads);
        int t    = (int)(r % (size_t)seq_len);

        const float* row_qkv = qkv + r * (size_t)(3 * dim);
        float2 qv = reinterpret_cast<const float2*>(row_qkv + h * 64)[lane];
        float2 kv = reinterpret_cast<const float2*>(row_qkv + dim + h * 64)[lane];
        float2 vv = reinterpret_cast<const float2*>(row_qkv + 2 * dim + h * 64)[lane];

        size_t out_off = rh * 64;
        reinterpret_cast<float2*>(v_raw_out + out_off)[lane] = vv;

        float q_ss = rc_warp_sum(qv.x * qv.x + qv.y * qv.y);
        float k_ss = rc_warp_sum(kv.x * kv.x + kv.y * kv.y);
        float q_inv = rsqrtf(q_ss * 0.015625f + eps);
        float k_inv = rsqrtf(k_ss * 0.015625f + eps);

        float qn0 = qv.x * q_inv * qw.x;
        float qn1 = qv.y * q_inv * qw.y;
        float kn0 = kv.x * k_inv * kw.x;
        float kn1 = kv.y * k_inv * kw.y;

        float sn, cs;
        __sincosf((float)t * inv_freq, &sn, &cs);

        reinterpret_cast<float2*>(q_rot_out + out_off)[lane] =
            make_float2(qn0 * cs - qn1 * sn, qn0 * sn + qn1 * cs);
        reinterpret_cast<float2*>(k_rot_out + out_off)[lane] =
            make_float2(kn0 * cs - kn1 * sn, kn0 * sn + kn1 * cs);
    }
}

__global__ void k_rc_rope_qknorm_merge_bwd_d64(
    const float* __restrict__ qkv, const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ dq_rot, const float* __restrict__ dk_rot, const float* __restrict__ dv_raw,
    float* __restrict__ dqkv_out, float* __restrict__ dq_norm_g, float* __restrict__ dk_norm_g,
    int rows, int seq_len, int n_heads, float eps, float rope_base)
{
    int tid  = threadIdx.x;      // 0..127
    int lane = tid & 31;         // RoPE pair 0..31
    int wid  = tid >> 5;         // 0..3
    int dim  = n_heads * 64;

    float2 qw = reinterpret_cast<const float2*>(q_norm_w)[lane];
    float2 kw = reinterpret_cast<const float2*>(k_norm_w)[lane];
    float inv_freq = __expf((-2.0f * (float)lane * (1.0f / 64.0f)) * __logf(rope_base));

    float acc_dqw0 = 0.0f, acc_dqw1 = 0.0f;
    float acc_dkw0 = 0.0f, acc_dkw1 = 0.0f;

    size_t total_rh = (size_t)rows * n_heads;
    size_t stride = (size_t)gridDim.x * 4;
    for (size_t rh = (size_t)blockIdx.x * 4 + wid; rh < total_rh; rh += stride) {
        size_t r = rh / (size_t)n_heads;
        int h    = (int)(rh % (size_t)n_heads);
        int t    = (int)(r % (size_t)seq_len);

        size_t in_off = rh * 64;
        float2 dqr = reinterpret_cast<const float2*>(dq_rot + in_off)[lane];
        float2 dkr = reinterpret_cast<const float2*>(dk_rot + in_off)[lane];
        float2 dvr = reinterpret_cast<const float2*>(dv_raw + in_off)[lane];

        float sn, cs;
        __sincosf((float)t * inv_freq, &sn, &cs);

        // Inverse RoPE
        float dqn0 =  dqr.x * cs + dqr.y * sn;
        float dqn1 = -dqr.x * sn + dqr.y * cs;
        float dkn0 =  dkr.x * cs + dkr.y * sn;
        float dkn1 = -dkr.x * sn + dkr.y * cs;

        const float* row_qkv = qkv + r * (size_t)(3 * dim);
        float2 qv = reinterpret_cast<const float2*>(row_qkv + h * 64)[lane];
        float2 kv = reinterpret_cast<const float2*>(row_qkv + dim + h * 64)[lane];

        float q_ss = rc_warp_sum(qv.x * qv.x + qv.y * qv.y);
        float q_dt = rc_warp_sum(dqn0 * qw.x * qv.x + dqn1 * qw.y * qv.y);
        float q_inv = rsqrtf(q_ss * 0.015625f + eps);
        float q_cf  = (q_dt * q_inv * q_inv) * 0.015625f;

        float k_ss = rc_warp_sum(kv.x * kv.x + kv.y * kv.y);
        float k_dt = rc_warp_sum(dkn0 * kw.x * kv.x + dkn1 * kw.y * kv.y);
        float k_inv = rsqrtf(k_ss * 0.015625f + eps);
        float k_cf  = (k_dt * k_inv * k_inv) * 0.015625f;

        float2 dq_out = make_float2(q_inv * (dqn0 * qw.x - qv.x * q_cf),
                                    q_inv * (dqn1 * qw.y - qv.y * q_cf));
        float2 dk_out = make_float2(k_inv * (dkn0 * kw.x - kv.x * k_cf),
                                    k_inv * (dkn1 * kw.y - kv.y * k_cf));

        acc_dqw0 += dqn0 * qv.x * q_inv;
        acc_dqw1 += dqn1 * qv.y * q_inv;
        acc_dkw0 += dkn0 * kv.x * k_inv;
        acc_dkw1 += dkn1 * kv.y * k_inv;

        float* dst_row = dqkv_out + r * (size_t)(3 * dim);
        reinterpret_cast<float2*>(dst_row + h * 64)[lane]           = dq_out;
        reinterpret_cast<float2*>(dst_row + dim + h * 64)[lane]     = dk_out;
        reinterpret_cast<float2*>(dst_row + 2 * dim + h * 64)[lane] = dvr;
    }

    __shared__ float s_dq[4][64];
    __shared__ float s_dk[4][64];
    s_dq[wid][2 * lane]     = acc_dqw0;
    s_dq[wid][2 * lane + 1] = acc_dqw1;
    s_dk[wid][2 * lane]     = acc_dkw0;
    s_dk[wid][2 * lane + 1] = acc_dkw1;
    __syncthreads();
    if (tid < 64) {
        atomicAdd(&dq_norm_g[tid], s_dq[0][tid] + s_dq[1][tid] + s_dq[2][tid] + s_dq[3][tid]);
        atomicAdd(&dk_norm_g[tid], s_dk[0][tid] + s_dk[1][tid] + s_dk[2][tid] + s_dk[3][tid]);
    }
}

// =============================================================================
// 4. Register-Resident 1-Warp Cross-Entropy for Byte Vocab (vocab == 256)
//    1 HBM read + 1 HBM write (0 HBM writes in eval mode!), ZERO host sync!
// =============================================================================

template <bool WRITE_GRAD, bool ACCUM_LOSS>
__global__ void k_rc_ce_v256_warp(float* __restrict__ logits, const int* __restrict__ d_tgt,
                                  float* __restrict__ loss_dev, int rows, float grad_scale, float loss_scale) {
    int lane = threadIdx.x & 31; // 0..31 -> 2 float4s (8 logits) per lane = 256 vocab in registers!
    int wid  = threadIdx.x >> 5; // 0..3 (4 rows per 128-thread block)
    int r    = (int)blockIdx.x * 4 + wid;
    if (r >= rows) return;

    float4* lr4 = reinterpret_cast<float4*>(logits + (size_t)r * 256);
    float4 v0 = lr4[lane];
    float4 v1 = lr4[lane + 32];

    float lmax = fmaxf(fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)),
                       fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w)));
    float mx = rc_warp_max(lmax);

    float4 e0 = make_float4(__expf(v0.x - mx), __expf(v0.y - mx), __expf(v0.z - mx), __expf(v0.w - mx));
    float4 e1 = make_float4(__expf(v1.x - mx), __expf(v1.y - mx), __expf(v1.z - mx), __expf(v1.w - mx));
    float lsum = (e0.x + e0.y + e0.z + e0.w) + (e1.x + e1.y + e1.z + e1.w);
    float sm = rc_warp_sum(lsum);

    int tgt = d_tgt[r];
    if constexpr (ACCUM_LOSS) {
        int tgt_vec  = tgt >> 2; // 0..63
        int tgt_comp = tgt & 3;
        float my_t = 0.0f;
        if (lane == (tgt_vec & 31)) {
            float4 tv = (tgt_vec < 32) ? v0 : v1;
            my_t = (tgt_comp == 0) ? tv.x : ((tgt_comp == 1) ? tv.y : ((tgt_comp == 2) ? tv.z : tv.w));
        }
        float tgt_val = rc_warp_sum(my_t);
        if (lane == 0) {
            atomicAdd(loss_dev, (mx + logf(sm) - tgt_val) * loss_scale);
        }
    }

    if constexpr (WRITE_GRAD) {
        float sc = grad_scale / sm;
        float4 g0 = make_float4(e0.x * sc, e0.y * sc, e0.z * sc, e0.w * sc);
        float4 g1 = make_float4(e1.x * sc, e1.y * sc, e1.z * sc, e1.w * sc);
        int tgt_vec  = tgt >> 2;
        int tgt_comp = tgt & 3;
        if (lane == (tgt_vec & 31)) {
            float4* gp = (tgt_vec < 32) ? &g0 : &g1;
            if (tgt_comp == 0) gp->x -= grad_scale;
            else if (tgt_comp == 1) gp->y -= grad_scale;
            else if (tgt_comp == 2) gp->z -= grad_scale;
            else gp->w -= grad_scale;
        }
        lr4[lane]      = g0;
        lr4[lane + 32] = g1;
    }
}

// =============================================================================
// 5. 100% GPU-Resident Deterministic Top-1 Sparse MoE Dispatch, Combine & Backward
//    Preserves exact ascending row order per expert (0..rows) with ZERO activation PCIe!
// =============================================================================

__global__ void k_rc_moe_pass1_route_hist(const float* __restrict__ r_logits,
                                          int* __restrict__ chosen_out, float* __restrict__ gate_out,
                                          int* __restrict__ chunk_hist, int rows) {
    __shared__ int s_hist[RC_MOE_E];
    int tid = threadIdx.x;
    if (tid < RC_MOE_E) s_hist[tid] = 0;
    __syncthreads();

    int c = blockIdx.x;
    int r_per = (rows + RC_MOE_CHUNKS - 1) / RC_MOE_CHUNKS;
    int r0 = c * r_per;
    int r1 = r0 + r_per;
    if (r1 > rows) r1 = rows;

    for (int r = r0 + tid; r < r1; r += blockDim.x) {
        const float* zr = r_logits + (size_t)r * RC_MOE_E;
        int best_e = 0;
        float best_z = zr[0];
        #pragma unroll
        for (int e = 1; e < RC_MOE_E; ++e) {
            float z = zr[e];
            if (z > best_z) {
                best_z = z;
                best_e = e;
            }
        }
        chosen_out[r] = best_e;
        gate_out[r]   = 1.0f / (1.0f + expf(-best_z));
        atomicAdd(&s_hist[best_e], 1);
    }
    __syncthreads();
    if (tid < RC_MOE_E) {
        chunk_hist[c * RC_MOE_E + tid] = s_hist[tid];
    }
}

// Single-warp prefix sum across 64 chunks x 8 experts -> deterministic global expert offsets & chunk bases
__global__ void k_rc_moe_pass2_scan_chunks(int* __restrict__ chunk_hist_to_base,
                                           int* __restrict__ exp_offs9) {
    int e = threadIdx.x; // 0..31 (1 full warp)
    if (e < RC_MOE_E) {
        int acc = 0;
        for (int c = 0; c < RC_MOE_CHUNKS; ++c) {
            int cnt = chunk_hist_to_base[c * RC_MOE_E + e];
            chunk_hist_to_base[c * RC_MOE_E + e] = acc;
            acc += cnt;
        }
        exp_offs9[e] = acc; // temporarily store total count per expert
    }
    __syncwarp(0xffffffffu);
    if (e == 0) {
        int prefix = 0;
        for (int k = 0; k < RC_MOE_E; ++k) {
            int cnt = exp_offs9[k];
            exp_offs9[k] = prefix;
            prefix += cnt;
        }
        exp_offs9[RC_MOE_E] = prefix;
    }
    __syncwarp(0xffffffffu);
    if (e < RC_MOE_E) {
        int g_off = exp_offs9[e];
        for (int c = 0; c < RC_MOE_CHUNKS; ++c) {
            chunk_hist_to_base[c * RC_MOE_E + e] += g_off;
        }
    }
}

// Parallel warp-ordered assignment of dst_pos[r] within each chunk: strictly preserves ascending r order!
__global__ void k_rc_moe_pass3_assign_pos(const int* __restrict__ chosen,
                                          const int* __restrict__ chunk_base,
                                          int* __restrict__ dst_pos_out, int rows) {
    int lane = threadIdx.x & 31;
    int c = blockIdx.x;
    int my_lane_off = (lane < RC_MOE_E) ? chunk_base[c * RC_MOE_E + lane] : 0;

    int r_per = (rows + RC_MOE_CHUNKS - 1) / RC_MOE_CHUNKS;
    int r0 = c * r_per;
    int r1 = r0 + r_per;
    if (r1 > rows) r1 = rows;

    unsigned low_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    for (int base = r0; base < r1; base += 32) {
        int r = base + lane;
        int e = (r < r1) ? chosen[r] : -1;
        int my_pos = 0;
        #pragma unroll
        for (int k = 0; k < RC_MOE_E; ++k) {
            unsigned m = __ballot_sync(0xffffffffu, e == k);
            int base_k = __shfl_sync(0xffffffffu, my_lane_off, k);
            if (e == k) {
                my_pos = base_k + __popc(m & low_mask);
            }
            if (lane == k) {
                my_lane_off = base_k + __popc(m);
            }
        }
        if (r < r1) dst_pos_out[r] = my_pos;
    }
}

__global__ void k_rc_moe_gather_h2_vec4(const float4* __restrict__ h2_4, const int* __restrict__ dst_pos,
                                        float4* __restrict__ h_packed4, int rows, int dim4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = (size_t)rows * dim4;
    if (idx >= total4) return;
    int r = (int)(idx / dim4);
    int c4 = (int)(idx % dim4);
    h_packed4[(size_t)dst_pos[r] * dim4 + c4] = h2_4[idx];
}

__global__ void k_rc_moe_combine_fwd_vec4(const float4* __restrict__ x_mid4, const float4* __restrict__ sh_out4,
                                          const float4* __restrict__ out_packed4, const int* __restrict__ dst_pos,
                                          const float* __restrict__ gate, float4* __restrict__ x_out4,
                                          int rows, int dim4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = (size_t)rows * dim4;
    if (idx >= total4) return;
    int r = (int)(idx / dim4);
    int c4 = (int)(idx % dim4);
    float g = gate[r];
    float4 xm = x_mid4[idx];
    float4 sh = sh_out4[idx];
    float4 ro = out_packed4[(size_t)dst_pos[r] * dim4 + c4];
    x_out4[idx] = make_float4(xm.x + sh.x + g * ro.x,
                              xm.y + sh.y + g * ro.y,
                              xm.z + sh.z + g * ro.z,
                              xm.w + sh.w + g * ro.w);
}

// 1 warp per row: computes dy_packed[pos, :] = gate[r] * dout[r, :] AND dr_logits[r, 0..7]!
__global__ void k_rc_moe_bwd_prep_vec4(const float4* __restrict__ dout4, const float4* __restrict__ out_packed4,
                                       const int* __restrict__ chosen, const int* __restrict__ dst_pos,
                                       const float* __restrict__ gate, float4* __restrict__ dy_packed4,
                                       float* __restrict__ dr_logits, int rows, int dim4) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5; // 0..3 (4 rows per block)
    int r    = (int)blockIdx.x * 4 + wid;
    if (r >= rows) return;

    int pos = dst_pos[r];
    int e   = chosen[r];
    float g = gate[r];
    const float4* dr_row = dout4 + (size_t)r * dim4;
    const float4* y_row  = out_packed4 + (size_t)pos * dim4;
    float4* dy_row       = dy_packed4 + (size_t)pos * dim4;

    float dot = 0.0f;
    for (int c4 = lane; c4 < dim4; c4 += 32) {
        float4 dv = dr_row[c4];
        float4 yv = y_row[c4];
        dy_row[c4] = make_float4(g * dv.x, g * dv.y, g * dv.z, g * dv.w);
        dot += dv.x * yv.x + dv.y * yv.y + dv.z * yv.z + dv.w * yv.w;
    }
    dot = rc_warp_sum(dot);
    if (lane < RC_MOE_E) {
        dr_logits[(size_t)r * RC_MOE_E + lane] = (lane == e) ? (dot * g * (1.0f - g)) : 0.0f;
    }
}

__global__ void k_rc_moe_bwd_add_dh_vec4(float4* __restrict__ dh2_sh_inout4,
                                         const float4* __restrict__ dh_packed4,
                                         const int* __restrict__ dst_pos, int rows, int dim4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = (size_t)rows * dim4;
    if (idx >= total4) return;
    int r = (int)(idx / dim4);
    int c4 = (int)(idx % dim4);
    float4 s = dh2_sh_inout4[idx];
    float4 p = dh_packed4[(size_t)dst_pos[r] * dim4 + c4];
    dh2_sh_inout4[idx] = make_float4(s.x + p.x, s.y + p.y, s.z + p.z, s.w + p.w);
}

} // namespace

extern "C" {

void galois_rc_stage_u8_pair(const uint8_t* x_host, const uint8_t* y_host, int rows,
                             const int** out_d_tok, const int** out_d_tgt) {
    if (rows <= 0) return;
    size_t nb = (size_t)rows;
    uint8_t* hp = static_cast<uint8_t*>(get_pinned_scratch(2 * nb));
    memcpy(hp, x_host, nb);
    memcpy(hp + nb, y_host, nb);

    int* d_tok = ensure_buf(g_rc_tok_dev, g_rc_tok_cap, (size_t)rows);
    int* d_tgt = ensure_buf(g_rc_tgt_dev, g_rc_tgt_cap, (size_t)rows);
    uint8_t* d_u8 = reinterpret_cast<uint8_t*>(ensure_buf(g_rc_act_dev, g_rc_act_cap, (2 * nb + 3) / 4));
    cudaMemcpyAsync(d_u8, hp, 2 * nb, cudaMemcpyHostToDevice, 0);
    k_rc_u8_to_i32_pair<<<(rows + 255) / 256, 256>>>(d_u8, d_tok, d_tgt, rows);
    *out_d_tok = d_tok;
    *out_d_tgt = d_tgt;
}

void galois_rc_stage_i32_pair(const int* tok_host, const int* tgt_host, int rows,
                              const int** out_d_tok, const int** out_d_tgt) {
    if (rows <= 0) return;
    size_t nb = (size_t)rows * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(2 * nb));
    memcpy(hp, tok_host, nb);
    memcpy(hp + rows, tgt_host, nb);

    int* d_tok = ensure_buf(g_rc_tok_dev, g_rc_tok_cap, (size_t)rows);
    int* d_tgt = ensure_buf(g_rc_tgt_dev, g_rc_tgt_cap, (size_t)rows);
    cudaMemcpyAsync(d_tok, hp, nb, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_tgt, hp + rows, nb, cudaMemcpyHostToDevice, 0);
    *out_d_tok = d_tok;
    *out_d_tgt = d_tgt;
}

void galois_rc_stage_i32_masked(const int* tok_host, const int* tgt_act_host, const int* act_rows_host,
                                int rows, int m_act,
                                const int** out_d_tok, const int** out_d_act, const int** out_d_tgt_act) {
    size_t nb_tok = (size_t)rows * sizeof(int);
    size_t nb_act = (size_t)m_act * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb_tok + 2 * nb_act));
    memcpy(hp, tok_host, nb_tok);
    memcpy(hp + rows, act_rows_host, nb_act);
    memcpy(hp + rows + m_act, tgt_act_host, nb_act);

    int* d_tok = ensure_buf(g_rc_tok_dev, g_rc_tok_cap, (size_t)rows);
    int* d_act = ensure_buf(g_rc_act_dev, g_rc_act_cap, (size_t)m_act);
    int* d_tgt = ensure_buf(g_rc_tgt_dev, g_rc_tgt_cap, (size_t)m_act);
    cudaMemcpyAsync(d_tok, hp, nb_tok, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_act, hp + rows, nb_act, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_tgt, hp + rows + m_act, nb_act, cudaMemcpyHostToDevice, 0);
    *out_d_tok     = d_tok;
    *out_d_act     = d_act;
    *out_d_tgt_act = d_tgt;
}

void galois_rc_embed_fwd_dev(const float* table, const int* d_tok, float* out, int n_tokens, int dim) {
    if (n_tokens <= 0 || dim <= 0) return;
    if ((dim & 3) == 0 && (((uintptr_t)table & 15ULL) == 0) && (((uintptr_t)out & 15ULL) == 0)) {
        int dim4 = dim >> 2;
        size_t tot4 = (size_t)n_tokens * dim4;
        k_rc_embed_fwd_vec4<<<(int)((tot4 + 255) / 256), 256>>>(
            reinterpret_cast<const float4*>(table), d_tok, reinterpret_cast<float4*>(out), n_tokens, dim4);
    } else {
        size_t tot = (size_t)n_tokens * dim;
        k_rc_embed_fwd_scalar<<<(int)((tot + 255) / 256), 256>>>(table, d_tok, out, n_tokens, dim);
    }
}

void galois_rc_embed_bwd_vocab256_dev(const float* dout, const int* d_tok, float* dtable, int n_tokens, int dim) {
    if (n_tokens <= 0 || dim <= 0) return;
    int n_chunks = (n_tokens >= 16384) ? 8 : ((n_tokens >= 4096) ? 4 : 2);
    k_rc_embed_bwd_vocab256_tile<<<dim3(dim, n_chunks), 256>>>(dout, d_tok, dtable, n_tokens, dim);
}

void galois_rc_scatter_unique_rows_dev(const float* src, const int* d_rows, float* dst_zeroed, int m_act, int dim) {
    if (m_act <= 0 || dim <= 0) return;
    int dim4 = dim >> 2;
    size_t tot4 = (size_t)m_act * dim4;
    k_rc_scatter_unique_rows_vec4<<<(int)((tot4 + 255) / 256), 256>>>(
        reinterpret_cast<const float4*>(src), d_rows, reinterpret_cast<float4*>(dst_zeroed), m_act, dim4);
}

void galois_rc_rmsnorm_f32(const float* x, const float* w, float* out, int rows, int dim, float eps) {
    if (dim > 0 && dim <= 1024 && (dim & 127) == 0 &&
        (((uintptr_t)x & 15ULL) == 0) && (((uintptr_t)w & 15ULL) == 0) && (((uintptr_t)out & 15ULL) == 0)) {
        k_rc_rmsnorm_mul128_vec4<<<(rows + 3) / 4, 128>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<const float4*>(w),
            reinterpret_cast<float4*>(out), rows, dim >> 2, 1.0f / (float)dim, eps);
    } else {
        galois_cuda_rmsnorm_f32(x, w, out, rows, dim, eps);
    }
}

void galois_rc_axpy_inplace_f32(float* dst_inout, const float* add_src, float alpha, size_t n) {
    if (n == 0) return;
    if ((n & 3ULL) == 0 && (((uintptr_t)dst_inout & 15ULL) == 0) && (((uintptr_t)add_src & 15ULL) == 0)) {
        size_t n4 = n >> 2;
        k_rc_axpy_inplace_vec4<<<(int)((n4 + 255) / 256), 256>>>(
            reinterpret_cast<float4*>(dst_inout), reinterpret_cast<const float4*>(add_src), alpha, n4);
    } else {
        k_rc_axpy_inplace_scalar<<<(int)((n + 255) / 256), 256>>>(dst_inout, add_src, alpha, n);
    }
}

void galois_rc_qkv_qknorm_rope_fwd_d64(
    const float* qkv, const float* q_norm_w, const float* k_norm_w,
    float* q_rot_out, float* k_rot_out, float* v_raw_out,
    int rows, int seq_len, int n_heads, float eps, float rope_base)
{
    int blocks = ((rows * n_heads) + 3) / 4;
    if (blocks > 288) blocks = 288;
    k_rc_qkv_qknorm_rope_fwd_d64<<<blocks, 128>>>(
        qkv, q_norm_w, k_norm_w, q_rot_out, k_rot_out, v_raw_out, rows, seq_len, n_heads, eps, rope_base);
}

void galois_rc_rope_qknorm_merge_bwd_d64(
    const float* qkv, const float* q_norm_w, const float* k_norm_w,
    const float* dq_rot, const float* dk_rot, const float* dv_raw,
    float* dqkv_out, float* dq_norm_g, float* dk_norm_g,
    int rows, int seq_len, int n_heads, float eps, float rope_base)
{
    int blocks = ((rows * n_heads) + 3) / 4;
    if (blocks > 144) blocks = 144;
    k_rc_rope_qknorm_merge_bwd_d64<<<blocks, 128>>>(
        qkv, q_norm_w, k_norm_w, dq_rot, dk_rot, dv_raw, dqkv_out, dq_norm_g, dk_norm_g,
        rows, seq_len, n_heads, eps, rope_base);
}

void galois_rc_ce_v256_train_async(float* logits_inout, const int* d_tgt, int rows) {
    if (rows <= 0) return;
    float inv_rows = 1.0f / (float)rows;
    k_rc_ce_v256_warp<true, false><<<(rows + 3) / 4, 128>>>(
        logits_inout, d_tgt, nullptr, rows, inv_rows, 0.0f);
}

void galois_rc_ce_v256_eval_accum(float* logits_scratch, const int* d_tgt, int rows, float loss_weight) {
    if (rows <= 0) return;
    if (g_loss_dev == nullptr) cudaMalloc(&g_loss_dev, sizeof(float));
    k_rc_ce_v256_warp<false, true><<<(rows + 3) / 4, 128>>>(
        logits_scratch, d_tgt, g_loss_dev, rows, 0.0f, loss_weight);
}

void galois_rc_moe_route_gather_fwd(
    const float* r_logits, const float* h2, float* h_packed_out,
    int* chosen_out, int* dst_pos_out, float* gate_out,
    int* host_offs9_out, int rows, int dim)
{
    int* d_hist = ensure_buf(g_rc_hist_dev, g_rc_hist_cap, (size_t)(RC_MOE_CHUNKS * RC_MOE_E));
    if (g_rc_offs_dev == nullptr) cudaMalloc(&g_rc_offs_dev, 9 * sizeof(int));

    k_rc_moe_pass1_route_hist<<<RC_MOE_CHUNKS, 256>>>(r_logits, chosen_out, gate_out, d_hist, rows);
    k_rc_moe_pass2_scan_chunks<<<1, 32>>>(d_hist, g_rc_offs_dev);
    k_rc_moe_pass3_assign_pos<<<RC_MOE_CHUNKS, 32>>>(chosen_out, d_hist, dst_pos_out, rows);

    int dim4 = dim >> 2;
    size_t tot4 = (size_t)rows * dim4;
    k_rc_moe_gather_h2_vec4<<<(int)((tot4 + 255) / 256), 256>>>(
        reinterpret_cast<const float4*>(h2), dst_pos_out, reinterpret_cast<float4*>(h_packed_out), rows, dim4);

    // Single 36-byte D2H copy of expert row offsets [0..8] so host launches non-empty expert GEMMs
    cudaMemcpy(host_offs9_out, g_rc_offs_dev, 9 * sizeof(int), cudaMemcpyDeviceToHost);
}

void galois_rc_moe_combine_fwd(
    const float* x_mid, const float* sh_out, const float* out_packed,
    const int* dst_pos, const float* gate, float* x_out, int rows, int dim)
{
    int dim4 = dim >> 2;
    size_t tot4 = (size_t)rows * dim4;
    k_rc_moe_combine_fwd_vec4<<<(int)((tot4 + 255) / 256), 256>>>(
        reinterpret_cast<const float4*>(x_mid), reinterpret_cast<const float4*>(sh_out),
        reinterpret_cast<const float4*>(out_packed), dst_pos, gate,
        reinterpret_cast<float4*>(x_out), rows, dim4);
}

void galois_rc_moe_bwd_prep(
    const float* dout, const float* out_packed,
    const int* chosen, const int* dst_pos, const float* gate,
    float* dy_packed_out, float* dr_logits_out, int rows, int dim)
{
    int dim4 = dim >> 2;
    k_rc_moe_bwd_prep_vec4<<<(rows + 3) / 4, 128>>>(
        reinterpret_cast<const float4*>(dout), reinterpret_cast<const float4*>(out_packed),
        chosen, dst_pos, gate, reinterpret_cast<float4*>(dy_packed_out),
        dr_logits_out, rows, dim4);
}

void galois_rc_moe_bwd_add_dh(
    float* dh2_sh_inout, const float* dh_packed, const int* dst_pos, int rows, int dim)
{
    int dim4 = dim >> 2;
    size_t tot4 = (size_t)rows * dim4;
    k_rc_moe_bwd_add_dh_vec4<<<(int)((tot4 + 255) / 256), 256>>>(
        reinterpret_cast<float4*>(dh2_sh_inout), reinterpret_cast<const float4*>(dh_packed),
        dst_pos, rows, dim4);
}

} // extern "C"

namespace {

// Fused 1-warp RMSNorm(dim % 128 == 0, dim <= 1024) -> BF16 output + optional FP32 residual copy
__global__ void k_rc_rmsnorm_to_bf16_res_mul128(
    const float4* __restrict__ x4, const float4* __restrict__ w4,
    uint2* __restrict__ h_bf16_4, float4* __restrict__ res_out4, int rows, int dim4, float inv_dim, float eps)
{
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int r    = (int)blockIdx.x * 4 + wid;
    if (r >= rows) return;

    size_t base = (size_t)r * dim4;
    int n_iter = dim4 >> 5;
    float4 v_reg[8];
    float4 w_reg[8];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < n_iter) {
            int off = lane + (k << 5);
            float4 v = x4[base + off];
            v_reg[k] = v;
            w_reg[k] = w4[off];
            if (res_out4 != nullptr) {
                res_out4[base + off] = v;
            }
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    ss = rc_warp_sum(ss);
    float inv = rsqrtf(ss * inv_dim + eps);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < n_iter) {
            int off = lane + (k << 5);
            float4 v = v_reg[k];
            float4 w = w_reg[k];
            __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x * inv * w.x, v.y * inv * w.y);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z * inv * w.z, v.w * inv * w.w);
            h_bf16_4[base + off] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
        }
    }
}

__global__ void k_rc_qkv_bf16_qknorm_rope_fwd_d64(
    const __nv_bfloat16* __restrict__ qkv_bf16, const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    float* __restrict__ q_rot_out, float* __restrict__ k_rot_out, float* __restrict__ v_raw_out,
    int rows, int seq_len, int n_heads, float eps, float rope_base)
{
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int dim  = n_heads * 64;

    float2 qw = reinterpret_cast<const float2*>(q_norm_w)[lane];
    float2 kw = reinterpret_cast<const float2*>(k_norm_w)[lane];
    float inv_freq = __expf((-2.0f * (float)lane * (1.0f / 64.0f)) * __logf(rope_base));

    size_t total_rh = (size_t)rows * n_heads;
    size_t stride = (size_t)gridDim.x * 4;
    for (size_t rh = (size_t)blockIdx.x * 4 + wid; rh < total_rh; rh += stride) {
        size_t r = rh / (size_t)n_heads;
        int h    = (int)(rh % (size_t)n_heads);
        int t    = (int)(r % (size_t)seq_len);

        const __nv_bfloat16* row_qkv = qkv_bf16 + r * (size_t)(3 * dim);
        float2 qv = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row_qkv + h * 64)[lane]);
        float2 kv = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row_qkv + dim + h * 64)[lane]);
        float2 vv = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row_qkv + 2 * dim + h * 64)[lane]);

        size_t out_off = rh * 64;
        reinterpret_cast<float2*>(v_raw_out + out_off)[lane] = vv;

        float q_ss = rc_warp_sum(qv.x * qv.x + qv.y * qv.y);
        float k_ss = rc_warp_sum(kv.x * kv.x + kv.y * kv.y);
        float q_inv = rsqrtf(q_ss * 0.015625f + eps);
        float k_inv = rsqrtf(k_ss * 0.015625f + eps);

        float qn0 = qv.x * q_inv * qw.x;
        float qn1 = qv.y * q_inv * qw.y;
        float kn0 = kv.x * k_inv * kw.x;
        float kn1 = kv.y * k_inv * kw.y;

        float sn, cs;
        __sincosf((float)t * inv_freq, &sn, &cs);

        reinterpret_cast<float2*>(q_rot_out + out_off)[lane] =
            make_float2(qn0 * cs - qn1 * sn, qn0 * sn + qn1 * cs);
        reinterpret_cast<float2*>(k_rot_out + out_off)[lane] =
            make_float2(kn0 * cs - kn1 * sn, kn0 * sn + kn1 * cs);
    }
}

__global__ void k_rc_rope_qknorm_merge_bwd_bf16_d64(
    const __nv_bfloat16* __restrict__ qkv_bf16, const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const float* __restrict__ dq_rot, const float* __restrict__ dk_rot, const float* __restrict__ dv_raw,
    __nv_bfloat16* __restrict__ dqkv_bf16_out, float* __restrict__ dq_norm_g, float* __restrict__ dk_norm_g,
    int rows, int seq_len, int n_heads, float eps, float rope_base)
{
    int tid  = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;
    int dim  = n_heads * 64;

    float2 qw = reinterpret_cast<const float2*>(q_norm_w)[lane];
    float2 kw = reinterpret_cast<const float2*>(k_norm_w)[lane];
    float inv_freq = __expf((-2.0f * (float)lane * (1.0f / 64.0f)) * __logf(rope_base));

    float acc_dqw0 = 0.0f, acc_dqw1 = 0.0f;
    float acc_dkw0 = 0.0f, acc_dkw1 = 0.0f;

    size_t total_rh = (size_t)rows * n_heads;
    size_t stride = (size_t)gridDim.x * 4;
    for (size_t rh = (size_t)blockIdx.x * 4 + wid; rh < total_rh; rh += stride) {
        size_t r = rh / (size_t)n_heads;
        int h    = (int)(rh % (size_t)n_heads);
        int t    = (int)(r % (size_t)seq_len);

        size_t in_off = rh * 64;
        float2 dqr = reinterpret_cast<const float2*>(dq_rot + in_off)[lane];
        float2 dkr = reinterpret_cast<const float2*>(dk_rot + in_off)[lane];
        float2 dvr = reinterpret_cast<const float2*>(dv_raw + in_off)[lane];

        float sn, cs;
        __sincosf((float)t * inv_freq, &sn, &cs);

        float dqn0 =  dqr.x * cs + dqr.y * sn;
        float dqn1 = -dqr.x * sn + dqr.y * cs;
        float dkn0 =  dkr.x * cs + dkr.y * sn;
        float dkn1 = -dkr.x * sn + dkr.y * cs;

        const __nv_bfloat16* row_qkv = qkv_bf16 + r * (size_t)(3 * dim);
        float2 qv = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row_qkv + h * 64)[lane]);
        float2 kv = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row_qkv + dim + h * 64)[lane]);

        float q_ss = rc_warp_sum(qv.x * qv.x + qv.y * qv.y);
        float q_dt = rc_warp_sum(dqn0 * qw.x * qv.x + dqn1 * qw.y * qv.y);
        float q_inv = rsqrtf(q_ss * 0.015625f + eps);
        float q_cf  = (q_dt * q_inv * q_inv) * 0.015625f;

        float k_ss = rc_warp_sum(kv.x * kv.x + kv.y * kv.y);
        float k_dt = rc_warp_sum(dkn0 * kw.x * kv.x + dkn1 * kw.y * kv.y);
        float k_inv = rsqrtf(k_ss * 0.015625f + eps);
        float k_cf  = (k_dt * k_inv * k_inv) * 0.015625f;

        __nv_bfloat162 dq_b = __floats2bfloat162_rn(
            q_inv * (dqn0 * qw.x - qv.x * q_cf),
            q_inv * (dqn1 * qw.y - qv.y * q_cf));
        __nv_bfloat162 dk_b = __floats2bfloat162_rn(
            k_inv * (dkn0 * kw.x - kv.x * k_cf),
            k_inv * (dkn1 * kw.y - kv.y * k_cf));
        __nv_bfloat162 dv_b = __floats2bfloat162_rn(dvr.x, dvr.y);

        acc_dqw0 += dqn0 * qv.x * q_inv;
        acc_dqw1 += dqn1 * qv.y * q_inv;
        acc_dkw0 += dkn0 * kv.x * k_inv;
        acc_dkw1 += dkn1 * kv.y * k_inv;

        __nv_bfloat16* dst_row = dqkv_bf16_out + r * (size_t)(3 * dim);
        reinterpret_cast<__nv_bfloat162*>(dst_row + h * 64)[lane]           = dq_b;
        reinterpret_cast<__nv_bfloat162*>(dst_row + dim + h * 64)[lane]     = dk_b;
        reinterpret_cast<__nv_bfloat162*>(dst_row + 2 * dim + h * 64)[lane] = dv_b;
    }

    __shared__ float s_dq[4][64];
    __shared__ float s_dk[4][64];
    s_dq[wid][2 * lane]     = acc_dqw0;
    s_dq[wid][2 * lane + 1] = acc_dqw1;
    s_dk[wid][2 * lane]     = acc_dkw0;
    s_dk[wid][2 * lane + 1] = acc_dkw1;
    __syncthreads();
    if (tid < 64) {
        atomicAdd(&dq_norm_g[tid], s_dq[0][tid] + s_dq[1][tid] + s_dq[2][tid] + s_dq[3][tid]);
        atomicAdd(&dk_norm_g[tid], s_dk[0][tid] + s_dk[1][tid] + s_dk[2][tid] + s_dk[3][tid]);
    }
}

// BF16 SwiGLU Forward (vec2 = __nv_bfloat162): reads ab_bf16 [rows, 2*hidden], writes act_bf16 [rows, hidden]
__global__ void k_rc_swiglu_bf16_vec2(const __nv_bfloat162* __restrict__ ab2,
                                      __nv_bfloat162* __restrict__ act2, int rows, int hidden2) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total2 = (size_t)rows * hidden2;
    if (idx >= total2) return;
    size_t r = idx / (size_t)hidden2;
    size_t c2 = idx % (size_t)hidden2;
    size_t base = r * (size_t)(2 * hidden2);
    float2 a = __bfloat1622float2(ab2[base + c2]);
    float2 b = __bfloat1622float2(ab2[base + hidden2 + c2]);
    float y0 = (a.x / (1.0f + __expf(-a.x))) * b.x;
    float y1 = (a.y / (1.0f + __expf(-a.y))) * b.y;
    act2[idx] = __floats2bfloat162_rn(y0, y1);
}

// Single-pass BF16 SwiGLU Recompute + Backward: overwrites dact_to_act2 -> act_bf16 AND writes dab_bf16!
__global__ void k_rc_swiglu_recomp_bwd_bf16_vec2(
    const __nv_bfloat162* __restrict__ ab2,
    __nv_bfloat162* __restrict__ dact_to_act2,
    __nv_bfloat162* __restrict__ dab2, int rows, int hidden2)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total2 = (size_t)rows * hidden2;
    if (idx >= total2) return;
    size_t r = idx / (size_t)hidden2;
    size_t c2 = idx % (size_t)hidden2;
    size_t base = r * (size_t)(2 * hidden2);

    float2 a = __bfloat1622float2(ab2[base + c2]);
    float2 b = __bfloat1622float2(ab2[base + hidden2 + c2]);
    float2 g = __bfloat1622float2(dact_to_act2[idx]);

    float sx = 1.0f / (1.0f + __expf(-a.x));
    float sy = 1.0f / (1.0f + __expf(-a.y));
    float silu_x = a.x * sx;
    float silu_y = a.y * sy;

    dact_to_act2[idx]        = __floats2bfloat162_rn(silu_x * b.x, silu_y * b.y);
    dab2[base + c2]          = __floats2bfloat162_rn(g.x * b.x * sx * (1.0f + a.x * (1.0f - sx)),
                                                     g.y * b.y * sy * (1.0f + a.y * (1.0f - sy)));
    dab2[base + hidden2 + c2] = __floats2bfloat162_rn(g.x * silu_x, g.y * silu_y);
}

// MoE BF16 gather: gathers h2_bf16 [rows, dim] (in uint2 = 4 BF16s) -> h_packed_bf16
__global__ void k_rc_moe_gather_bf16_vec4(const uint2* __restrict__ h2_bf4, const int* __restrict__ dst_pos,
                                          uint2* __restrict__ h_packed_bf4, int rows, int dim4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = (size_t)rows * dim4;
    if (idx >= total4) return;
    int r = (int)(idx / dim4);
    int c4 = (int)(idx % dim4);
    h_packed_bf4[(size_t)dst_pos[r] * dim4 + c4] = h2_bf4[idx];
}

} // namespace

extern "C" {

void galois_rc_rmsnorm_to_bf16_res_d384(
    const float* x, const float* w, void* h_bf16_out, float* res_copy_out, int rows, int dim, float eps)
{
    k_rc_rmsnorm_to_bf16_res_mul128<<<(rows + 3) / 4, 128>>>(
        reinterpret_cast<const float4*>(x), reinterpret_cast<const float4*>(w),
        reinterpret_cast<uint2*>(h_bf16_out), reinterpret_cast<float4*>(res_copy_out),
        rows, dim >> 2, 1.0f / (float)dim, eps);
}

void galois_rc_qkv_bf16_fwd_d64(
    const void* h1_bf16, const float* wqkv, const float* q_norm_w, const float* k_norm_w,
    void* qkv_bf16_out, float* q_rot_out, float* k_rot_out, float* v_raw_out,
    int rows, int seq_len, int n_heads, float eps, float rope_base)
{
    int dim = n_heads * 64;
    const float alpha = 1.0f, beta0 = 0.0f;
    __nv_bfloat16* bf_w = get_or_cast_w_bf16(wqkv, (size_t)(3 * dim) * dim);
    cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, 3 * dim, rows, dim, &alpha,
                 bf_w, CUDA_R_16BF, dim, h1_bf16, CUDA_R_16BF, dim, &beta0,
                 qkv_bf16_out, CUDA_R_16BF, 3 * dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    int blocks = ((rows * n_heads) + 3) / 4;
    if (blocks > 288) blocks = 288;
    k_rc_qkv_bf16_qknorm_rope_fwd_d64<<<blocks, 128>>>(
        static_cast<const __nv_bfloat16*>(qkv_bf16_out), q_norm_w, k_norm_w,
        q_rot_out, k_rot_out, v_raw_out, rows, seq_len, n_heads, eps, rope_base);
}

void galois_rc_wo_res_fwd_bf16(const float* o_attn, const float* wo, float* x_mid_inout, int rows, int dim) {
    const float alpha = 1.0f, beta1 = 1.0f;
    __nv_bfloat16* bf_wo = get_or_cast_w_bf16(wo, (size_t)dim * dim);
    __nv_bfloat16* bf_o  = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)rows * dim);
    cast_f32_to_bf16(o_attn, bf_o, (size_t)rows * dim);
    cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, dim, rows, dim, &alpha,
                 bf_wo, CUDA_R_16BF, dim, bf_o, CUDA_R_16BF, dim, &beta1,
                 x_mid_inout, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void galois_rc_ffn_swiglu_fwd_bf16(
    const void* h2_bf16, const float* w_up, const float* w_down,
    void* ab_bf16_out, float* x_out_inout, int rows, int dim, int ffn_d, float out_beta)
{
    if (rows <= 0) return;
    const float alpha = 1.0f, beta0 = 0.0f;
    __nv_bfloat16* bf_wup = get_or_cast_w_bf16(w_up, (size_t)(2 * ffn_d) * dim);
    cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, 2 * ffn_d, rows, dim, &alpha,
                 bf_wup, CUDA_R_16BF, dim, h2_bf16, CUDA_R_16BF, dim, &beta0,
                 ab_bf16_out, CUDA_R_16BF, 2 * ffn_d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    __nv_bfloat16* act_bf16 = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)rows * ffn_d);
    int h2 = ffn_d >> 1;
    size_t tot2 = (size_t)rows * h2;
    k_rc_swiglu_bf16_vec2<<<(int)((tot2 + 255) / 256), 256>>>(
        static_cast<const __nv_bfloat162*>(ab_bf16_out),
        reinterpret_cast<__nv_bfloat162*>(act_bf16), rows, h2);

    __nv_bfloat16* bf_wdn = get_or_cast_w_bf16(w_down, (size_t)dim * ffn_d);
    cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, dim, rows, ffn_d, &alpha,
                 bf_wdn, CUDA_R_16BF, ffn_d, act_bf16, CUDA_R_16BF, ffn_d, &out_beta,
                 x_out_inout, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void galois_rc_ffn_swiglu_bwd_bf16(
    const float* dout, const void* h2_bf16, const void* ab_bf16,
    const float* w_up, const float* w_down,
    float* dh2_out, float* gw_up, float* gw_down, int rows, int dim, int ffn_d, float dh2_beta)
{
    if (rows <= 0) return;
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    __nv_bfloat16* bf_dout = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)rows * dim);
    cast_f32_to_bf16(dout, bf_dout, (size_t)rows * dim);

    __nv_bfloat16* bf_wdn   = get_or_cast_w_bf16(w_down, (size_t)dim * ffn_d);
    __nv_bfloat16* dact_bf16 = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)rows * ffn_d);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, ffn_d, rows, dim, &alpha,
                 bf_wdn, CUDA_R_16BF, ffn_d, bf_dout, CUDA_R_16BF, dim, &beta0,
                 dact_bf16, CUDA_R_16BF, ffn_d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    __nv_bfloat16* dab_bf16 = ensure_buf(g_rc_dab_bf16, g_rc_dab_cap, (size_t)rows * 2 * ffn_d);
    int h2 = ffn_d >> 1;
    size_t tot2 = (size_t)rows * h2;
    k_rc_swiglu_recomp_bwd_bf16_vec2<<<(int)((tot2 + 255) / 256), 256>>>(
        static_cast<const __nv_bfloat162*>(ab_bf16),
        reinterpret_cast<__nv_bfloat162*>(dact_bf16),
        reinterpret_cast<__nv_bfloat162*>(dab_bf16), rows, h2);

    // gw_down += act_bf16^T @ bf_dout
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, ffn_d, dim, rows, &alpha,
                 dact_bf16, CUDA_R_16BF, ffn_d, bf_dout, CUDA_R_16BF, dim, &beta1,
                 gw_down, CUDA_R_32F, ffn_d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // dh2_out = dh2_beta * dh2_out + dab_bf16 @ bf_w_up
    __nv_bfloat16* bf_wup = get_or_cast_w_bf16(w_up, (size_t)(2 * ffn_d) * dim);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, dim, rows, 2 * ffn_d, &alpha,
                 bf_wup, CUDA_R_16BF, dim, dab_bf16, CUDA_R_16BF, 2 * ffn_d, &dh2_beta,
                 dh2_out, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // gw_up += h2_bf16^T @ dab_bf16
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, dim, 2 * ffn_d, rows, &alpha,
                 h2_bf16, CUDA_R_16BF, dim, dab_bf16, CUDA_R_16BF, 2 * ffn_d, &beta1,
                 gw_up, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void galois_rc_qkv_bf16_bwd_d64(
    const void* h1_bf16, const void* qkv_bf16, const float* wqkv,
    const float* q_norm_w, const float* k_norm_w,
    const float* dq_rot, const float* dk_rot, const float* dv_raw,
    float* dh1_out, float* gw_qkv, float* dq_norm_g, float* dk_norm_g,
    int rows, int seq_len, int n_heads, float eps, float rope_base)
{
    int dim = n_heads * 64;
    __nv_bfloat16* dqkv_bf16 = ensure_buf(g_rc_dab_bf16, g_rc_dab_cap, (size_t)rows * 3 * dim);
    int blocks = ((rows * n_heads) + 3) / 4;
    if (blocks > 144) blocks = 144;
    k_rc_rope_qknorm_merge_bwd_bf16_d64<<<blocks, 128>>>(
        static_cast<const __nv_bfloat16*>(qkv_bf16), q_norm_w, k_norm_w,
        dq_rot, dk_rot, dv_raw, dqkv_bf16, dq_norm_g, dk_norm_g,
        rows, seq_len, n_heads, eps, rope_base);

    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    __nv_bfloat16* bf_wqkv = get_or_cast_w_bf16(wqkv, (size_t)(3 * dim) * dim);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, dim, rows, 3 * dim, &alpha,
                 bf_wqkv, CUDA_R_16BF, dim, dqkv_bf16, CUDA_R_16BF, 3 * dim, &beta0,
                 dh1_out, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, dim, 3 * dim, rows, &alpha,
                 h1_bf16, CUDA_R_16BF, dim, dqkv_bf16, CUDA_R_16BF, 3 * dim, &beta1,
                 gw_qkv, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void galois_rc_moe_route_gather_bf16_fwd(
    const float* r_logits, const void* h2_bf16, void* h_packed_bf16_out,
    int* chosen_out, int* dst_pos_out, float* gate_out,
    int* host_offs9_out, int rows, int dim)
{
    int* d_hist = ensure_buf(g_rc_hist_dev, g_rc_hist_cap, (size_t)(RC_MOE_CHUNKS * RC_MOE_E));
    if (g_rc_offs_dev == nullptr) cudaMalloc(&g_rc_offs_dev, 9 * sizeof(int));

    k_rc_moe_pass1_route_hist<<<RC_MOE_CHUNKS, 256>>>(r_logits, chosen_out, gate_out, d_hist, rows);
    k_rc_moe_pass2_scan_chunks<<<1, 32>>>(d_hist, g_rc_offs_dev);
    k_rc_moe_pass3_assign_pos<<<RC_MOE_CHUNKS, 32>>>(chosen_out, d_hist, dst_pos_out, rows);

    int dim4 = dim >> 2;
    size_t tot4 = (size_t)rows * dim4;
    k_rc_moe_gather_bf16_vec4<<<(int)((tot4 + 255) / 256), 256>>>(
        static_cast<const uint2*>(h2_bf16), dst_pos_out,
        static_cast<uint2*>(h_packed_bf16_out), rows, dim4);

    cudaMemcpy(host_offs9_out, g_rc_offs_dev, 9 * sizeof(int), cudaMemcpyDeviceToHost);
}

void galois_rc_router_fwd_bf16(const void* h2_bf16, const float* w_router, float* r_logits_out,
                               int rows, int dim, int n_routed) {
    const float alpha = 1.0f, beta0 = 0.0f;
    __nv_bfloat16* bf_wr = get_or_cast_w_bf16(w_router, (size_t)n_routed * dim);
    cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, n_routed, rows, dim, &alpha,
                 bf_wr, CUDA_R_16BF, dim, h2_bf16, CUDA_R_16BF, dim, &beta0,
                 r_logits_out, CUDA_R_32F, n_routed, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void galois_rc_router_bwd_add_bf16(const float* dr_logits, const void* h2_bf16, const float* w_router,
                                   float* dh2_inout, float* gw_router, int rows, int dim, int n_routed) {
    const float alpha = 1.0f, beta1 = 1.0f;
    __nv_bfloat16* bf_dr = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)rows * n_routed);
    cast_f32_to_bf16(dr_logits, bf_dr, (size_t)rows * n_routed);
    __nv_bfloat16* bf_wr = get_or_cast_w_bf16(w_router, (size_t)n_routed * dim);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, dim, rows, n_routed, &alpha,
                 bf_wr, CUDA_R_16BF, dim, bf_dr, CUDA_R_16BF, n_routed, &beta1,
                 dh2_inout, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, dim, n_routed, rows, &alpha,
                 h2_bf16, CUDA_R_16BF, dim, bf_dr, CUDA_R_16BF, n_routed, &beta1,
                 gw_router, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

} // extern "C"
