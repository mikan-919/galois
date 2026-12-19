#pragma once
#include "00/common.cuh"

extern "C" {
// ============================================================================
// Chunkwise Causal Non-Adjacent KV Merging v2 (Chunk-Parallel + Recency ALiBi)
// ============================================================================
// 1. Chunk-parallel cosine matching: all C=64 tokens in chunk c match against
//    the existing bank simultaneously in registers (64x fewer __syncthreads!).
// 2. Distributed novelty allocation: chunk 0 seeds 16 evenly-spaced clusters;
//    subsequent chunks open up to 8 new slots for lowest-similarity (novel)
//    tokens below tau until M=64 is full, preventing chunk-0 slot monopolization.
// 3. Recency-refreshed ALiBi bias: tracks last_chunk[m] per merged node and
//    adds -slope_h * (c - last_chunk[m]) alongside ToMe +log(s_m) proportional
//    attention (0 extra params, exact suffix-sum analytical backward).

#define KVMERGE_M 64
#define KVMERGE_MAX_D 64

__global__ void k_kvmerge_build_bank_fwd(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    __nv_bfloat16* __restrict__ bank_k_bf16,
    __nv_bfloat16* __restrict__ bank_v_bf16,
    float* __restrict__ bank_s_out,
    float* __restrict__ bank_pos_out,
    int* __restrict__ assign_out,
    int batch, int seq_len, int n_heads, int head_dim,
    int chunk_sz, int n_chunks, float tau)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    int bh = b * n_heads + h;
    int tid = threadIdx.x; // 0..63

    __shared__ float bank_sum_k[KVMERGE_M * KVMERGE_MAX_D];
    __shared__ float bank_sum_v[KVMERGE_M * KVMERGE_MAX_D];
    __shared__ float bank_s[KVMERGE_M];
    __shared__ float bank_inv_norm[KVMERGE_M];
    __shared__ float bank_last_c[KVMERGE_M];
    __shared__ float s_best_sim[64];
    __shared__ int   s_best_m[64];
    __shared__ int   s_assign[64];
    __shared__ int   s_active;

    if (tid < KVMERGE_M) {
        bank_s[tid] = 0.0f;
        bank_inv_norm[tid] = 0.0f;
        bank_last_c[tid] = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            bank_sum_k[tid * head_dim + d] = 0.0f;
            bank_sum_v[tid * head_dim + d] = 0.0f;
        }
    }
    if (tid == 0) s_active = 0;
    __syncthreads();

    for (int c = 0; c < n_chunks; ++c) {
        int active = s_active;
        size_t snap_base = ((size_t)bh * n_chunks + c) * KVMERGE_M;

        // 1. Snapshot current causal bank (chunks < c) to global BF16
        if (tid < head_dim) {
            for (int m = 0; m < KVMERGE_M; ++m) {
                size_t dst = (snap_base + m) * head_dim + tid;
                if (m < active) {
                    float inv_s = 1.0f / bank_s[m];
                    bank_k_bf16[dst] = __float2bfloat16(bank_sum_k[m * head_dim + tid] * inv_s);
                    bank_v_bf16[dst] = __float2bfloat16(bank_sum_v[m * head_dim + tid] * inv_s);
                } else {
                    bank_k_bf16[dst] = __float2bfloat16(0.0f);
                    bank_v_bf16[dst] = __float2bfloat16(0.0f);
                }
            }
        }
        if (tid < KVMERGE_M) {
            bank_s_out[snap_base + tid] = (tid < active) ? bank_s[tid] : 0.0f;
            bank_pos_out[snap_base + tid] = (tid < active) ? bank_last_c[tid] : 0.0f;
        }
        __syncthreads();

        int t_start = c * chunk_sz;
        int t_end = t_start + chunk_sz;
        if (t_end > seq_len) t_end = seq_len;
        int c_len = t_end - t_start;

        if (c == n_chunks - 1) {
            for (int i = tid; i < c_len; i += blockDim.x) {
                assign_out[(size_t)bh * seq_len + t_start + i] = -1;
            }
            break;
        }

        // 2. Chunk-parallel matching!
        if (c == 0) {
            // Seed 16 evenly-spaced clusters from chunk 0 so later chunks get novelty slots too
            int n_seed = (c_len < 16) ? c_len : 16;
            int step = (c_len >= 16) ? (c_len / 16) : 1;
            if (tid < head_dim) {
                for (int m = 0; m < n_seed; ++m) {
                    int t_seed = t_start + m * step;
                    size_t kv_off = (((size_t)b * seq_len + t_seed) * n_heads + h) * head_dim + tid;
                    bank_sum_k[m * head_dim + tid] = k_in[kv_off];
                    bank_sum_v[m * head_dim + tid] = v_in[kv_off];
                }
            }
            if (tid < n_seed) {
                bank_s[tid] = 1.0f;
                bank_last_c[tid] = 0.0f;
            }
            if (tid == 0) s_active = n_seed;
            __syncthreads();

            // Compute inv_norm for the n_seed clusters in parallel
            if (tid < n_seed) {
                float sq = 0.0f;
                const float* bm = bank_sum_k + tid * head_dim;
                #pragma unroll 8
                for (int d = 0; d < head_dim; ++d) sq += bm[d] * bm[d];
                bank_inv_norm[tid] = rsqrtf(sq + 1e-12f);
            }
            __syncthreads();

            // All other tokens in chunk 0 match to the n_seed clusters in parallel
            if (tid < c_len) {
                bool is_seed = (tid % step == 0) && ((tid / step) < n_seed);
                if (is_seed) {
                    s_assign[tid] = tid / step;
                } else {
                    size_t kv_off = (((size_t)b * seq_len + t_start + tid) * n_heads + h) * head_dim;
                    float k_reg[KVMERGE_MAX_D];
                    float sq = 0.0f;
                    #pragma unroll 8
                    for (int d = 0; d < head_dim; ++d) {
                        float v = k_in[kv_off + d];
                        k_reg[d] = v;
                        sq += v * v;
                    }
                    float inv_nk = rsqrtf(sq + 1e-12f);
                    int bm_best = 0;
                    float sim_best = -2.0f;
                    for (int m = 0; m < n_seed; ++m) {
                        const float* bm = bank_sum_k + m * head_dim;
                        float dot = 0.0f;
                        #pragma unroll 8
                        for (int d = 0; d < head_dim; ++d) dot += k_reg[d] * bm[d];
                        float sc = dot * inv_nk * bank_inv_norm[m];
                        if (sc > sim_best) { sim_best = sc; bm_best = m; }
                    }
                    s_assign[tid] = bm_best;
                }
            }
            __syncthreads();

            // Accumulate non-seed tokens of chunk 0 into bank_sum_k / bank_sum_v
            if (tid < head_dim) {
                for (int i = 0; i < c_len; ++i) {
                    bool is_seed = (i % step == 0) && ((i / step) < n_seed);
                    if (!is_seed) {
                        int m = s_assign[i];
                        size_t kv_off = (((size_t)b * seq_len + t_start + i) * n_heads + h) * head_dim + tid;
                        bank_sum_k[m * head_dim + tid] += k_in[kv_off];
                        bank_sum_v[m * head_dim + tid] += v_in[kv_off];
                    }
                }
            }
            if (tid == 0) {
                for (int i = 0; i < c_len; ++i) {
                    bool is_seed = (i % step == 0) && ((i / step) < n_seed);
                    int m = s_assign[i];
                    if (!is_seed) bank_s[m] += 1.0f;
                    assign_out[(size_t)bh * seq_len + t_start + i] = m;
                }
            }
            __syncthreads();
        } else {
            // Chunks c >= 1: ALL c_len tokens match against bank[0..active-1] in 100% parallel!
            int cur_active = s_active;
            if (tid < c_len) {
                size_t kv_off = (((size_t)b * seq_len + t_start + tid) * n_heads + h) * head_dim;
                float k_reg[KVMERGE_MAX_D];
                float sq = 0.0f;
                #pragma unroll 8
                for (int d = 0; d < head_dim; ++d) {
                    float v = k_in[kv_off + d];
                    k_reg[d] = v;
                    sq += v * v;
                }
                float inv_nk = rsqrtf(sq + 1e-12f);
                int bm_best = 0;
                float sim_best = -2.0f;
                for (int m = 0; m < cur_active; ++m) {
                    const float* bm = bank_sum_k + m * head_dim;
                    float dot = 0.0f;
                    #pragma unroll 8
                    for (int d = 0; d < head_dim; ++d) dot += k_reg[d] * bm[d];
                    // Note: bank_inv_norm[m] is 1/||bank_sum_k[m]||, which equals cosine sim!
                    float sc = dot * inv_nk * bank_inv_norm[m];
                    if (sc > sim_best) { sim_best = sc; bm_best = m; }
                }
                s_best_m[tid] = bm_best;
                s_best_sim[tid] = sim_best;
            }
            __syncthreads();

            // Thread 0 opens up to 8 novel slots for tokens with best_sim < tau
            if (tid == 0) {
                int opened = 0;
                const int max_new = 8;
                for (int i = 0; i < c_len; ++i) {
                    int m;
                    if (cur_active < KVMERGE_M && opened < max_new && s_best_sim[i] < tau) {
                        m = cur_active++;
                        opened++;
                        bank_s[m] = 1.0f;
                    } else {
                        m = s_best_m[i];
                        bank_s[m] += 1.0f;
                    }
                    bank_last_c[m] = (float)c;
                    s_assign[i] = m;
                    assign_out[(size_t)bh * seq_len + t_start + i] = m;
                }
                s_active = cur_active;
            }
            __syncthreads();

            // Coalesced parallel scatter-add into bank_sum_k / bank_sum_v (zero conflicts!)
            if (tid < head_dim) {
                for (int i = 0; i < c_len; ++i) {
                    int m = s_assign[i];
                    size_t kv_off = (((size_t)b * seq_len + t_start + i) * n_heads + h) * head_dim + tid;
                    bank_sum_k[m * head_dim + tid] += k_in[kv_off];
                    bank_sum_v[m * head_dim + tid] += v_in[kv_off];
                }
            }
            __syncthreads();
        }

        // Recompute bank_inv_norm[m] = 1 / ||bank_sum_k[m]|| in parallel across all active nodes
        int new_active = s_active;
        if (tid < new_active) {
            float sq = 0.0f;
            const float* bm = bank_sum_k + tid * head_dim;
            #pragma unroll 8
            for (int d = 0; d < head_dim; ++d) sq += bm[d] * bm[d];
            bank_inv_norm[tid] = rsqrtf(sq + 1e-12f);
        }
        __syncthreads();
    }
}

// (k_kvmerge_transpose_q_to_pad_bf16 & k_kvmerge_transpose_o_from_pad_f32 moved to common.cuh)

__global__ void k_kvmerge_softmax_fwd_bf16(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ bank_s,
    const float* __restrict__ bank_pos,
    __nv_bfloat16* __restrict__ p_buf,
    float* __restrict__ lse_out,
    int n_heads, int n_chunks, int chunk_sz, int seq_len)
{
    int q_loc = blockIdx.x;   // 0..chunk_sz-1
    int ch_idx = blockIdx.y;  // 0..B*H*n_chunks-1
    int m = threadIdx.x;      // 0..63 (KVMERGE_M)

    int c = ch_idx % n_chunks;
    int bh = ch_idx / n_chunks;
    int h = bh % n_heads;
    int t = c * chunk_sz + q_loc;

    float sm = bank_s[(size_t)ch_idx * KVMERGE_M + m];
    size_t s_off = ((size_t)ch_idx * chunk_sz + q_loc) * KVMERGE_M + m;
    float slope = 0.25f * powf(0.5f, (float)h);
    float age = (float)c - bank_pos[(size_t)ch_idx * KVMERGE_M + m];
    float val = (sm > 0.0f && t < seq_len) ? (__bfloat162float(s_buf[s_off]) + logf(sm) - slope * age) : -1e30f;

    __shared__ float sh[KVMERGE_M];
    sh[m] = val;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (m < off && sh[m + off] > sh[m]) sh[m] = sh[m + off];
        __syncthreads();
    }
    float mx = sh[0];
    if (mx < -1e20f) {
        p_buf[s_off] = __float2bfloat16(0.0f);
        if (m == 0 && t < seq_len) lse_out[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }
    float ex = (sm > 0.0f && t < seq_len) ? expf(val - mx) : 0.0f;
    sh[m] = ex;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (m < off) sh[m] += sh[m + off];
        __syncthreads();
    }
    float denom = sh[0];
    p_buf[s_off] = __float2bfloat16(ex / (denom + 1e-20f));
    if (m == 0 && t < seq_len) {
        lse_out[(size_t)bh * seq_len + t] = mx + logf(denom + 1e-20f);
    }
}

__global__ void k_kvmerge_bwd_p_ds_bf16(
    const __nv_bfloat16* __restrict__ s_buf,
    const __nv_bfloat16* __restrict__ dp_buf,
    const float* __restrict__ bank_s,
    const float* __restrict__ bank_pos,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    __nv_bfloat16* __restrict__ p_buf,
    __nv_bfloat16* __restrict__ ds_buf,
    int n_heads, int n_chunks, int chunk_sz, int seq_len, size_t total_elems, float scale)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    int m = (int)(idx % KVMERGE_M);
    size_t row = idx / KVMERGE_M;
    int q_loc = (int)(row % chunk_sz);
    size_t ch_idx = row / chunk_sz;
    int c = (int)(ch_idx % n_chunks);
    size_t bh = ch_idx / n_chunks;
    int t = c * chunk_sz + q_loc;

    if (t >= seq_len) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    float sm = bank_s[ch_idx * KVMERGE_M + m];
    float lv = lse[bh * seq_len + t];
    if (sm <= 0.0f || lv < -1e20f) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    size_t b_idx = bh / n_heads;
    size_t h_idx = bh % n_heads;
    float slope = 0.25f * powf(0.5f, (float)h_idx);
    float age = (float)c - bank_pos[ch_idx * KVMERGE_M + m];
    float s = __bfloat162float(s_buf[idx]) + logf(sm) - slope * age;
    float p = expf(s - lv);
    float dp = __bfloat162float(dp_buf[idx]);
    float dv = d_arr[(b_idx * seq_len + t) * n_heads + h_idx];
    p_buf[idx] = __float2bfloat16(p);
    ds_buf[idx] = __float2bfloat16(p * (dp - dv) * scale);
}

__global__ void k_kvmerge_bwd_scatter_kv(
    const float* __restrict__ dkb_bh,
    const float* __restrict__ dvb_bh,
    const float* __restrict__ bank_s,
    const int* __restrict__ assign,
    float* __restrict__ dk_out,
    float* __restrict__ dv_out,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int n_chunks)
{
    int m = blockIdx.x;   // 0..KVMERGE_M-1
    int bh = blockIdx.y;  // 0..B*H-1
    int d = threadIdx.x;  // 0..head_dim-1
    if (d >= head_dim) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    float acc_k = 0.0f;
    float acc_v = 0.0f;

    for (int c_t = n_chunks - 2; c_t >= 0; --c_t) {
        int c_read = c_t + 1;
        size_t snap_m = ((size_t)bh * n_chunks + c_read) * KVMERGE_M + m;
        float s = bank_s[snap_m];
        if (s > 0.0f) {
            float inv_s = 1.0f / s;
            acc_k += dkb_bh[snap_m * head_dim + d] * inv_s;
            acc_v += dvb_bh[snap_m * head_dim + d] * inv_s;
        }
        int t_start = c_t * chunk_sz;
        int t_end = t_start + chunk_sz;
        if (t_end > seq_len) t_end = seq_len;
        for (int t = t_start; t < t_end; ++t) {
            if (assign[(size_t)bh * seq_len + t] == m) {
                size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
                dk_out[kv_off] += acc_k;
                dv_out[kv_off] += acc_v;
            }
        }
    }
}

void galois_cuda_kvmerge_attn_fwd_f32(
    const float* q, const float* k, const float* v,
    void* bank_k_bf16_out, void* bank_v_bf16_out,
    float* bank_s_out, float* bank_pos_out, int* assign_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    int total_chunks = bh * n_chunks;

    __nv_bfloat16* bk = (__nv_bfloat16*)bank_k_bf16_out;
    __nv_bfloat16* bv = (__nv_bfloat16*)bank_v_bf16_out;

    k_kvmerge_build_bank_fwd<<<dim3(n_heads, batch), 64>>>(
        k, v, bk, bv, bank_s_out, bank_pos_out, assign_out,
        batch, seq_len, n_heads, head_dim, chunk_sz, n_chunks, tau);

    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t s_elems = (size_t)total_chunks * chunk_sz * KVMERGE_M;
    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)chunk_sz * head_dim;
    long long str_k = (long long)KVMERGE_M * head_dim;
    long long str_s = (long long)chunk_sz * KVMERGE_M;

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                               KVMERGE_M, chunk_sz, head_dim, &scale,
                               bk, CUDA_R_16BF, head_dim, str_k,
                               q_pad, CUDA_R_16BF, head_dim, str_q,
                               &zero, s_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    k_kvmerge_softmax_fwd_bf16<<<dim3(chunk_sz, total_chunks), KVMERGE_M>>>(
        s_buf, bank_s_out, bank_pos_out, p_buf, lse, n_heads, n_chunks, chunk_sz, seq_len);

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                               head_dim, chunk_sz, KVMERGE_M, &one,
                               bv, CUDA_R_16BF, head_dim, str_k,
                               p_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               &zero, o_pad, CUDA_R_32F, head_dim, str_q,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_kvmerge_attn_bwd_f32(
    const float* q, const void* bank_k_bf16, const void* bank_v_bf16,
    const float* bank_s, const float* bank_pos, const int* assign,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    int total_chunks = bh * n_chunks;

    const __nv_bfloat16* bk = (const __nv_bfloat16*)bank_k_bf16;
    const __nv_bfloat16* bv = (const __nv_bfloat16*)bank_v_bf16;

    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t total_b = (size_t)total_chunks * KVMERGE_M * head_dim;
    size_t s_elems = (size_t)total_chunks * chunk_sz * KVMERGE_M;

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);
    float* dkb_bh = ensure_buf(g_tc_dk, g_tc_dk_cap, total_b);
    float* dvb_bh = ensure_buf(g_tc_dv, g_tc_dv_cap, total_b);

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)chunk_sz * head_dim;
    long long str_k = (long long)KVMERGE_M * head_dim;
    long long str_s = (long long)chunk_sz * KVMERGE_M;

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                               KVMERGE_M, chunk_sz, head_dim, &scale,
                               bk, CUDA_R_16BF, head_dim, str_k,
                               q_pad, CUDA_R_16BF, head_dim, str_q,
                               &zero, s_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                               KVMERGE_M, chunk_sz, head_dim, &one,
                               bv, CUDA_R_16BF, head_dim, str_k,
                               do_pad, CUDA_R_16BF, head_dim, str_q,
                               &zero, dp_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    k_kvmerge_bwd_p_ds_bf16<<<(int)((s_elems + 255) / 256), 256>>>(
        s_buf, dp_buf, bank_s, bank_pos, lse, d_arr, p_buf, ds_buf,
        n_heads, n_chunks, chunk_sz, seq_len, s_elems, scale);

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                               head_dim, KVMERGE_M, chunk_sz, &one,
                               do_pad, CUDA_R_16BF, head_dim, str_q,
                               p_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               &zero, dvb_bh, CUDA_R_32F, head_dim, str_k,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                               head_dim, KVMERGE_M, chunk_sz, &one,
                               q_pad, CUDA_R_16BF, head_dim, str_q,
                               ds_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               &zero, dkb_bh, CUDA_R_32F, head_dim, str_k,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                               head_dim, chunk_sz, KVMERGE_M, &one,
                               bk, CUDA_R_16BF, head_dim, str_k,
                               ds_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               &zero, dq_pad, CUDA_R_32F, head_dim, str_q,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);

    if (n_chunks > 1) {
        k_kvmerge_bwd_scatter_kv<<<dim3(KVMERGE_M, bh), head_dim>>>(
            dkb_bh, dvb_bh, bank_s, assign, dk_acc, dv_acc,
            batch, seq_len, n_heads, head_dim, chunk_sz, n_chunks);
    }
}


} // extern "C"
