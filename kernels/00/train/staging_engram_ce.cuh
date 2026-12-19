#pragma once
#include "00/common.cuh"

namespace {
__global__ void k_embed_lookup_staged_f32(const float* __restrict__ tbl, const int32_t* __restrict__ d_tok, float* __restrict__ out, int rows, int dim, int vocab) {
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= dim) return;
    for (int r = (int)blockIdx.y; r < rows; r += (int)gridDim.y) {
        int tk = d_tok[r];
        out[(size_t)r * dim + c] = (tk >= 0 && tk < vocab) ? tbl[(size_t)tk * dim + c] : 0.0f;
    }
}

__global__ void k_embed_bwd_staged_f32(const float* __restrict__ dout, const int32_t* __restrict__ d_tok, float* __restrict__ dtbl, int rows, int dim, int vocab) {
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= dim) return;
    for (int r = (int)blockIdx.y; r < rows; r += (int)gridDim.y) {
        int tk = d_tok[r];
        if (tk >= 0 && tk < vocab) atomicAdd(&dtbl[(size_t)tk * dim + c], dout[(size_t)r * dim + c]);
    }
}

using bf16 = __nv_bfloat16;

static inline bf16* wsa(size_t n) { ensure_dev_buf(&s_bf16_ws_a, &s_bf16_cap_a, n); return s_bf16_ws_a; }
static inline bf16* wsb(size_t n) { ensure_dev_buf(&s_bf16_ws_b, &s_bf16_cap_b, n); return s_bf16_ws_b; }
static inline bf16* wsc(size_t n) { ensure_dev_buf(&s_bf16_ws_c, &s_bf16_cap_c, n); return s_bf16_ws_c; }
static inline float* wsf(size_t n) { ensure_dev_buf(&s_f32_ws_a, &s_f32_cap_a, n); return s_f32_ws_a; }

static inline dim3 grid2d(int cols, unsigned bx, int rows) {
    return dim3(((unsigned)cols + bx - 1u) / bx, rows < 65535 ? (unsigned)rows : 65535u);
}

static void d2h_sync_f32(float* dst_h, const float* src_d, size_t n) {
    ensure_pinned_buf(&s_h_router_pin, &s_h_router_cap, n);
    cudaMemcpyAsync(s_h_router_pin, src_d, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(nullptr);
    memcpy(dst_h, s_h_router_pin, n * sizeof(float));
}

static void lin_fwd_dispatch(const float* x, const float* w, float* y, int M, int N, int K) {
    if (g_use_fast_gemm) {
        bf16* bx = wsa((size_t)M * K);
        launch_f32_to_bf16(x, bx, (size_t)M * K);
        gemm_rm_nt_bf16(bx, get_or_cast_w_bf16(w, (size_t)N * K), y, CUDA_R_32F, M, N, K, 1.0f, 0.0f);
    } else {
        sgemm_rm_nt_f32(x, w, y, M, N, K, 1.0f, 0.0f);
    }
}

static void lin_bwd_dispatch(
    const float* dy, const float* x, const float* w,
    float* dx, float dx_beta, float* dw, int M, int N, int K
) {
    if (g_use_fast_gemm) {
        bf16 *bx = wsa((size_t)M * K), *bdy = wsb((size_t)M * N);
        launch_f32_to_bf16(x, bx, (size_t)M * K);
        launch_f32_to_bf16(dy, bdy, (size_t)M * N);
        gemm_rm_nn_bf16(bdy, get_or_cast_w_bf16(w, (size_t)N * K), dx, CUDA_R_32F, M, N, K, 1.0f, dx_beta);
        gemm_rm_tn_bf16_f32out(bdy, bx, dw, M, N, K, 1.0f, 1.0f);
    } else {
        sgemm_rm_nn_f32(dy, w, dx, M, N, K, 1.0f, dx_beta);
        sgemm_rm_tn_f32(dy, x, dw, M, N, K, 1.0f, 1.0f);
    }
}

__device__ __forceinline__ float warp_max(float v) {
    for (int k = 16; k > 0; k >>= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, k);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ float warp_sum_all(float v) {
    for (int k = 16; k > 0; k >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, k);
    }
    return v;
}

// Bit-exact GPU match to hash_byte_engram_step (head-major d_idx4_out[h * rows + row], h = 0..4)
__global__ void k_engram4_build_idx(
    const int32_t* __restrict__ d_tokens,
    int32_t* __restrict__ d_idx4_out,
    int batch,
    int seq_len,
    int engram_slots
) {
    int row  = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int rows = batch * seq_len;
    if (row >= rows) return;

    int b = row / seq_len;
    int t = row - b * seq_len;
    const int32_t* seq = d_tokens + (size_t)b * seq_len;

    uint64_t b0 = (uint64_t)(uint32_t)seq[t];
    uint64_t b1 = (t >= 1) ? (uint64_t)(uint32_t)seq[t - 1] : 256ULL;
    uint64_t b2 = (t >= 2) ? (uint64_t)(uint32_t)seq[t - 2] : 257ULL;
    uint64_t b3 = (t >= 3) ? (uint64_t)(uint32_t)seq[t - 3] : 258ULL;
    uint64_t b4 = (t >= 4) ? (uint64_t)(uint32_t)seq[t - 4] : 259ULL;
    uint64_t b5 = (t >= 5) ? (uint64_t)(uint32_t)seq[t - 5] : 260ULL;

    uint64_t mask = (uint64_t)(engram_slots - 1);
    uint64_t v2 = ((b1 & 0xFFULL) << 8) | (b0 & 0xFFULL);
    uint64_t v3 = ((b2 * 0x9E3779B97F4A7C15ULL)
                 ^ (b1 * 0xBF58476D1CE4E5B9ULL)
                 ^ (b0 * 0x94D049BB133111EBULL))
                * 0xD6E8FEB86659FD93ULL;
    uint64_t v4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                * 0x9E3779B97F4A7C15ULL
                * 0xBF58476D1CE4E5B9ULL;
    uint64_t v6 = ((((b5 << 40) | (b4 << 32) | (b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                * 0x94D049BB133111EBULL)
                ^ 0xA0761D6478BD642FULL)
                * 0xE7037ED1A0B428DBULL;

    d_idx4_out[0 * rows + row] = (int32_t)(v2 & mask);
    d_idx4_out[1 * rows + row] = (int32_t)((v3 >> 16) & mask);
    d_idx4_out[2 * rows + row] = (int32_t)((v4 >> 16) & mask);
    d_idx4_out[3 * rows + row] = (int32_t)((v6 >> 16) & mask);
}

__global__ void k_engram4_gather_4tbl(
    const float* __restrict__ t0,
    const float* __restrict__ t1,
    const float* __restrict__ t2,
    const float* __restrict__ t3,
    const int32_t* __restrict__ d_idx4,
    float* __restrict__ out,
    int rows,
    int hd
) {
    int dim4 = hd << 2;
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= dim4) return;
    int h  = c / hd;
    int sc = c - h * hd;
    const float* tbl = (h == 0) ? t0 : ((h == 1) ? t1 : ((h == 2) ? t2 : t3));
    for (int r = (int)blockIdx.y; r < rows; r += (int)gridDim.y) {
        uint32_t slot = (uint32_t)d_idx4[(size_t)h * rows + r];
        out[(size_t)r * dim4 + c] = tbl[(size_t)slot * hd + sc];
    }
}

__global__ void k_engram4_scatter_4tbl(
    const float* __restrict__ dout,
    const int32_t* __restrict__ d_idx4,
    float* __restrict__ g0,
    float* __restrict__ g1,
    float* __restrict__ g2,
    float* __restrict__ g3,
    int rows,
    int hd
) {
    int dim4 = hd << 2;
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= dim4) return;
    int h  = c / hd;
    int sc = c - h * hd;
    float* gtbl = (h == 0) ? g0 : ((h == 1) ? g1 : ((h == 2) ? g2 : g3));
    for (int r = (int)blockIdx.y; r < rows; r += (int)gridDim.y) {
        uint32_t slot = (uint32_t)d_idx4[(size_t)h * rows + r];
        atomicAdd(&gtbl[(size_t)slot * hd + sc], dout[(size_t)r * dim4 + c]);
    }
}

// Outputs causal byte surprisal in NATS clamped to [0.0f, 8.0f], matching galois_cuda_byte_surprisal_f32
__global__ void k_byte_surprisal_causal_256_f32(
    const float* __restrict__ logits,
    const int32_t* __restrict__ d_tokens,
    float* __restrict__ surp_out,
    int rows,
    int seq_len,
    int logit_stride
) {
    int wg   = (int)(blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = (int)threadIdx.x & 31;
    if (wg >= rows) return;

    if ((wg % seq_len) == 0) {
        if (lane == 0) surp_out[wg] = 0.0f;
        return;
    }

    const float* prev_row = logits + (size_t)(wg - 1) * logit_stride;
    float v[8], m = -1e30f, se = 0.0f;
    for (int i = 0; i < 8; ++i) {
        v[i] = prev_row[lane + i * 32];
        if (v[i] > m) m = v[i];
    }
    m = warp_max(m);
    for (int i = 0; i < 8; ++i) se += expf(v[i] - m);
    se = warp_sum_all(se);

    if (lane == 0) {
        float target_l = prev_row[d_tokens[wg] & 0xFF];
        float nll = -(target_l - m - logf(se + 1e-12f));
        surp_out[wg] = (nll < 0.0f) ? 0.0f : ((nll > 8.0f) ? 8.0f : nll);
    }
}

template <bool AUX_CLAMP_NEWLINE>
__global__ void k_softmax_ce_bwd_inplace_f32(
    float* __restrict__ logits_io,
    const int32_t* __restrict__ d_targets,
    int rows,
    int vocab_valid,
    int vocab_pad,
    float loss_scale,
    float grad_scale,
    float* __restrict__ d_loss_opt
) {
    __shared__ float s_wl[4];
    int tid = (int)threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int wg  = (int)blockIdx.x * 4 + wid;
    float my_loss = 0.0f;

    if (wg < rows) {
        float* rl = logits_io + (size_t)wg * vocab_pad;
        int tgt   = d_targets[wg];
        if (AUX_CLAMP_NEWLINE && (tgt < 0 || tgt >= 256)) {
            tgt = 10; // b'\n'
        }
        if (tgt >= 0 && tgt < vocab_valid) {
            float m = -1e30f, se = 0.0f;
            for (int c = lane; c < vocab_valid; c += 32) {
                if (rl[c] > m) m = rl[c];
            }
            m = warp_max(m);
            for (int c = lane; c < vocab_valid; c += 32) {
                se += expf(rl[c] - m);
            }
            se = warp_sum_all(se);

            float tl = (lane == 0) ? rl[tgt] : 0.0f;
            if (lane == 0 && d_loss_opt) {
                my_loss = (logf(se) - (tl - m)) * loss_scale;
            }
            float inv = 1.0f / se;
            for (int c = lane; c < vocab_valid; c += 32) {
                rl[c] = (expf(rl[c] - m) * inv - ((c == tgt) ? 1.0f : 0.0f)) * grad_scale;
            }
            for (int c = vocab_valid + lane; c < vocab_pad; c += 32) {
                rl[c] = 0.0f;
            }
        } else {
            for (int c = lane; c < vocab_pad; c += 32) {
                rl[c] = 0.0f;
            }
        }
    }

    if (d_loss_opt) {
        if (lane == 0) s_wl[wid] = my_loss;
        __syncthreads();
        if (tid == 0) {
            float bl = s_wl[0] + s_wl[1] + s_wl[2] + s_wl[3];
            if (bl != 0.0f) atomicAdd(d_loss_opt, bl);
        }
    }
}

__global__ void k_accum_moe4_gates_f32(
    const float* __restrict__ gates_r4,
    int rows,
    float* __restrict__ d_sum,
    int32_t* __restrict__ d_cnt,
    int slot
) {
    __shared__ float ss[4][8];
    int tid = (int)threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = tid; r < rows; r += (int)blockDim.x) {
        for (int k = 0; k < 4; ++k) g[k] += gates_r4[(size_t)r * 4 + k];
    }
    for (int k = 0; k < 4; ++k) {
        float s = warp_sum_all(g[k]);
        if (lane == 0) ss[k][wid] = s;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ss[tid][w];
        d_sum[slot * 4 + tid] += tot;
        if (tid == 0) d_cnt[slot] += rows;
    }
}

static inline void ensure_route_scalar_slots() {
    if (!s_d_route_stats) {
        cudaMalloc(reinterpret_cast<void**>(&s_d_route_stats), 8 * sizeof(int32_t));
        cudaMemsetAsync(s_d_route_stats, 0, 8 * sizeof(int32_t));
    }
    if (!s_h_route_stats_pin) {
        cudaMallocHost(reinterpret_cast<void**>(&s_h_route_stats_pin), 8 * sizeof(int32_t));
    }
    if (!s_d_mlp1_grad) cudaMalloc(reinterpret_cast<void**>(&s_d_mlp1_grad), 160 * sizeof(float));
    if (!s_d_mlp2_grad) cudaMalloc(reinterpret_cast<void**>(&s_d_mlp2_grad), 160 * sizeof(float));
}


} // namespace
