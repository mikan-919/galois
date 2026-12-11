// kernels/kv_merge.cu — KV-Merge v2/v3, 1M Probe, FFN Reuse Router, and Persistent Unbounded KV-Merge
#include "common.cuh"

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

// ============================================================================
// Unbounded Causal Non-Adjacent KV Merging v3 (Dynamic m_cap + Token-Level ALiBi + Fast SFU)
// ============================================================================
// 1. Dynamic m_cap per chunk: shrinks GEMM width to actual max_active across heads
//    (rounded to multiple of 16 for Tensor Cores) -> speed scales directly with merge rate!
// 2. Exact token-level recency last_t[m] (uint16_t) + sharper geometric ALiBi
//    slope_h = 2^(-h) per 128 tokens -> fixes early Step 200/400 convergence!
// 3. Fast SFU (__exp2f, __logf, __expf) + 128-thread softmax -> zero slow powf().

static float* g_unb_bk = nullptr; static size_t g_unb_bk_cap = 0;
static float* g_unb_bv = nullptr; static size_t g_unb_bv_cap = 0;
static float* g_unb_bs = nullptr; static size_t g_unb_bs_cap = 0;
static float* g_unb_bn = nullptr; static size_t g_unb_bn_cap = 0;
static unsigned short* g_unb_bp = nullptr; static size_t g_unb_bp_cap = 0;
static float* g_unb_adk = nullptr; static size_t g_unb_adk_cap = 0;
static float* g_unb_adv = nullptr; static size_t g_unb_adv_cap = 0;
// (g_unb_bk16 & g_unb_bv16 moved to common.cu)
static __nv_bfloat16* g_unb_bkrot16 = nullptr; static size_t g_unb_bkrot16_cap = 0;
// (g_unb_bv16 moved to common.cu)
static __nv_bfloat16* g_unb_k16  = nullptr; static size_t g_unb_k16_cap  = 0;
static float* g_unb_kinv = nullptr; static size_t g_unb_kinv_cap = 0;

__global__ void k_unb_init_zero(
    float* bk, float* bv, float* bs, float* bn, unsigned short* bp, int* n_active_cur,
    int bh, int seq_len, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_kv = (size_t)bh * seq_len * head_dim;
    if (idx < total_kv) { bk[idx] = 0.0f; bv[idx] = 0.0f; }
    size_t total_m = (size_t)bh * seq_len;
    if (idx < total_m) { bs[idx] = 0.0f; bn[idx] = 0.0f; bp[idx] = 0; }
    if (idx < (size_t)bh) { n_active_cur[idx] = 0; }
}

__global__ void k_unb_prep_k_bh_bf16_and_invn(
    const float* __restrict__ k_in,
    __nv_bfloat16* __restrict__ k_bh16,
    float* __restrict__ k_invn,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int b = bh / n_heads;
    int h = bh % n_heads;
    float kv = k_in[(((size_t)b * seq_len + t) * n_heads + h) * head_dim + d];
    k_bh16[((size_t)bh * seq_len + t) * head_dim + d] = __float2bfloat16(kv);
    float sq = kv * kv;
    __shared__ float s_sq[2];
    int lane = d & 31, warp = d >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_sq[0] + ((head_dim > 32) ? s_sq[1] : 0.0f);
        k_invn[(size_t)bh * seq_len + t] = rsqrtf(tot + 1e-12f);
    }
}

__global__ void k_unb_snapshot_meta(
    const unsigned short* __restrict__ cur_bp,
    const int* __restrict__ cur_active,
    unsigned short* __restrict__ hist_bp,
    int* __restrict__ hist_active,
    int bh, int n_chunks, int c, int seq_len, int m_cap)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)bh * m_cap;
    if (idx < total) {
        int b_h = (int)(idx / m_cap);
        int m = (int)(idx % m_cap);
        hist_bp[((size_t)b_h * n_chunks + c) * seq_len + m] = cur_bp[(size_t)b_h * seq_len + m];
    }
    if (idx < (size_t)bh) {
        hist_active[(size_t)idx * n_chunks + c] = cur_active[idx];
    }
}

// Converts active bank means (bk_fp32/bs, bv_fp32/bs) into BF16 (pure NoPE!)
// and computes 1 / ||mean_k|| in one coalesced pass.
__global__ void k_unb_bank_to_bf16_nope(
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const float* __restrict__ bs,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ bn,
    int seq_len, int head_dim, int m_cap)
{
    int m = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    size_t m_off = (size_t)bh * seq_len + m;
    float s = bs[m_off];
    size_t kv_off = m_off * head_dim + d;
    float km = 0.0f, vm = 0.0f;
    if (s > 0.0f) {
        float inv_s = 1.0f / s;
        km = bk[kv_off] * inv_s;
        vm = bv[kv_off] * inv_s;
    }
    bk16[kv_off] = __float2bfloat16(km);
    bv16[kv_off] = __float2bfloat16(vm);
    if (bn != nullptr) {
        float sq = km * km;
        __shared__ float s_sq[2];
        int lane = d & 31, warp = d >> 5;
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
        if (lane == 0) s_sq[warp] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = s_sq[0] + ((head_dim > 32) ? s_sq[1] : 0.0f);
            bn[m_off] = (s > 0.0f) ? rsqrtf(tot + 1e-12f) : 0.0f;
        }
    }
}

__global__ void k_unb_tc_softmax_fwd(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ bs,
    const unsigned short* __restrict__ bp,
    __nv_bfloat16* __restrict__ p_buf,
    float* __restrict__ lse_out,
    int n_heads, int seq_len, int chunk_sz, int c, int m_cap)
{
    int q_loc = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int t = c * chunk_sz + q_loc;
    int h = bh % n_heads;

    const __nv_bfloat16* s_row = s_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    __nv_bfloat16* p_row = p_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    const float* my_bs = bs + (size_t)bh * seq_len;
    const unsigned short* my_bp = bp + (size_t)bh * seq_len;
    // Winning v2 gentle ALiBi slope: 0.25 * 2^(-h) per 128 tokens
    float slope_tok = 0.25f * ldexpf(1.0f, -h) * (1.0f / 128.0f);

    float local_max = -1e30f;
    if (t < seq_len) {
        for (int m = tid; m < m_cap; m += blockDim.x) {
            float sm = my_bs[m];
            if (sm > 0.0f) {
                float age_tok = (float)(t - (int)my_bp[m]);
                float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
                if (v > local_max) local_max = v;
            }
        }
    }
    __shared__ float sh[128];
    sh[tid] = local_max;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off && sh[tid + off] > sh[tid]) sh[tid] = sh[tid + off];
        __syncthreads();
    }
    float mx = sh[0];
    if (mx < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        if (tid == 0 && t < seq_len) lse_out[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    float local_sum = 0.0f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age_tok = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
            local_sum += __expf(v - mx);
        }
    }
    sh[tid] = local_sum;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    float inv_denom = 1.0f / (sh[0] + 1e-20f);
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age_tok = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
            p_row[m] = __float2bfloat16(__expf(v - mx) * inv_denom);
        } else {
            p_row[m] = __float2bfloat16(0.0f);
        }
    }
    if (tid == 0 && t < seq_len) {
        lse_out[(size_t)bh * seq_len + t] = mx + __logf(sh[0] + 1e-20f);
    }
}

__global__ void k_unb_tc_merge_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ sim_buf,
    const float* __restrict__ k_invn,
    const float* __restrict__ bn,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    unsigned short* __restrict__ bp,
    int* __restrict__ cur_active,
    int* __restrict__ assign_out,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int c, int n_chunks, int m_cap, float tau)
{
    int bh = blockIdx.x;
    int b = bh / n_heads;
    int h = bh % n_heads;
    int tid = threadIdx.x; // 0..255

    int t_start = c * chunk_sz;
    int t_end = t_start + chunk_sz;
    if (t_end > seq_len) t_end = seq_len;
    int c_len = t_end - t_start;

    if (c == n_chunks - 1) {
        for (int i = tid; i < c_len; i += blockDim.x) {
            assign_out[(size_t)bh * seq_len + t_start + i] = -1;
        }
        return;
    }

    float* my_bk = bk + (size_t)bh * seq_len * head_dim;
    float* my_bv = bv + (size_t)bh * seq_len * head_dim;
    float* my_bs = bs + (size_t)bh * seq_len;
    const float* my_bn = bn + (size_t)bh * seq_len;
    unsigned short* my_bp = bp + (size_t)bh * seq_len;

    __shared__ int s_best_m[256];
    __shared__ int s_is_new[256];
    __shared__ int s_assign[256];
    __shared__ float s_bn[2048];
    __shared__ int s_old_active;

    if (tid == 0) s_old_active = cur_active[bh];
    __syncthreads();
    int old_act = s_old_active;

    for (int m = tid; m < old_act && m < 2048; m += blockDim.x) {
        s_bn[m] = my_bn[m];
    }
    __syncthreads();

    // 1. Parallel cosine argmax across all c_len tokens (256 threads)
    if (tid < c_len) {
        int is_new = 1;
        int bm_best = 0;
        if (old_act > 0 && m_cap > 0) {
            float inv_nk = k_invn[(size_t)bh * seq_len + t_start + tid];
            const __nv_bfloat16* sim_row = sim_buf + ((size_t)bh * chunk_sz + tid) * m_cap;
            float sim_best = -2.0f;
            int lim = (old_act <= 2048) ? old_act : 2048;
            for (int m = 0; m < lim; ++m) {
                float sc = __bfloat162float(sim_row[m]) * inv_nk * s_bn[m];
                if (sc > sim_best) { sim_best = sc; bm_best = m; }
            }
            if (sim_best >= tau) is_new = 0;
        }
        s_best_m[tid] = bm_best;
        s_is_new[tid] = is_new;
    } else {
        s_is_new[tid] = 0;
    }
    __syncthreads();

    // 2. Parallel Hillis-Steele inclusive scan over s_is_new[0..255] in shared memory
    for (int offset = 1; offset < 256; offset <<= 1) {
        int val = (tid >= offset) ? s_is_new[tid - offset] : 0;
        __syncthreads();
        if (tid >= offset) s_is_new[tid] += val;
        __syncthreads();
    }

    if (tid < c_len) {
        int prev_new = (tid > 0) ? s_is_new[tid - 1] : 0;
        int my_new = s_is_new[tid] - prev_new;
        int m = my_new ? (old_act + prev_new) : s_best_m[tid];
        s_assign[tid] = m;
        assign_out[(size_t)bh * seq_len + t_start + tid] = m;
        atomicAdd(&my_bs[m], 1.0f);
        // Deterministic max position for bp[m]
        unsigned int prev_pos = (unsigned int)my_bp[m];
        if ((unsigned int)(t_start + tid) > prev_pos) {
            my_bp[m] = (unsigned short)(t_start + tid);
        }
    }
    if (tid == c_len - 1) {
        cur_active[bh] = old_act + s_is_new[c_len - 1];
    }
    __syncthreads();

    // 3. Parallel scatter-add: launch (c_len * head_dim) work across 256 threads!
    // Each thread handles multiple (i, d) pairs or we use 2D mapping:
    // 256 threads = 4 tokens/step * 64 head_dim -> 64 steps instead of 256!
    int tok_per_step = blockDim.x / head_dim; // 256 / 64 = 4
    int my_d = tid % head_dim;
    int my_tok_off = tid / head_dim;
    if (my_tok_off < tok_per_step) {
        for (int i = my_tok_off; i < c_len; i += tok_per_step) {
            int m = s_assign[i];
            size_t kv_off = (((size_t)b * seq_len + t_start + i) * n_heads + h) * head_dim + my_d;
            atomicAdd(&my_bk[(size_t)m * head_dim + my_d], k_in[kv_off]);
            atomicAdd(&my_bv[(size_t)m * head_dim + my_d], v_in[kv_off]);
        }
    }
}

__global__ void k_unb_tc_bwd_p_ds(
    const __nv_bfloat16* __restrict__ s_buf,
    const __nv_bfloat16* __restrict__ dp_buf,
    const float* __restrict__ bs,
    const unsigned short* __restrict__ hist_bp,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    __nv_bfloat16* __restrict__ p_buf,
    __nv_bfloat16* __restrict__ ds_buf,
    int n_heads, int n_chunks, int chunk_sz, int seq_len, int c, int m_cap, size_t total_elems, float scale)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    int m = (int)(idx % m_cap);
    size_t row = idx / m_cap;
    int q_loc = (int)(row % chunk_sz);
    size_t bh = row / chunk_sz;
    int t = c * chunk_sz + q_loc;
    if (t >= seq_len) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    float sm = bs[bh * seq_len + m];
    float lv = lse[bh * seq_len + t];
    if (sm <= 0.0f || lv < -1e20f) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    size_t b_idx = bh / n_heads;
    size_t h_idx = bh % n_heads;
    float slope_tok = 0.25f * ldexpf(1.0f, -(int)h_idx) * (1.0f / 128.0f);
    float age_tok = (float)(t - (int)hist_bp[(bh * n_chunks + c) * seq_len + m]);
    float s = __bfloat162float(s_buf[idx]) + __logf(sm) - slope_tok * age_tok;
    float p = __expf(s - lv);
    float dp = __bfloat162float(dp_buf[idx]);
    float dv = d_arr[(b_idx * seq_len + t) * n_heads + h_idx];
    p_buf[idx] = __float2bfloat16(p);
    ds_buf[idx] = __float2bfloat16(p * (dp - dv) * scale);
}

__global__ void k_unb_tc_acc_dkv_nope(
    const float* __restrict__ dk_tmp,
    const float* __restrict__ dv_tmp,
    const float* __restrict__ bs,
    float* __restrict__ acc_dk,
    float* __restrict__ acc_dv,
    int seq_len, int head_dim, int m_cap)
{
    int m = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    size_t m_off = (size_t)bh * seq_len + m;
    float s = bs[m_off];
    if (s > 0.0f) {
        float inv_s = 1.0f / s;
        size_t tmp_off = ((size_t)bh * m_cap + m) * head_dim + d;
        size_t dst_off = m_off * head_dim + d;
        acc_dk[dst_off] += dk_tmp[tmp_off] * inv_s;
        acc_dv[dst_off] += dv_tmp[tmp_off] * inv_s;
    }
}

// Parallel replay of final bank: grid=(t_lim, bh), block=head_dim
__global__ void k_unb_replay_final_bank_par(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ assign,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int m = assign[(size_t)bh * seq_len + t];
    if (m < 0) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    size_t m_off = (size_t)bh * seq_len + m;
    atomicAdd(&bk[m_off * head_dim + d], k_in[kv_off]);
    atomicAdd(&bv[m_off * head_dim + d], v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], 1.0f);
}

// Parallel unmerge of chunk c_unmerge: grid=(c_len, bh), block=head_dim
__global__ void k_unb_unmerge_chunk_bwd_par(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ assign,
    const float* __restrict__ acc_dk,
    const float* __restrict__ acc_dv,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    float* __restrict__ dk_out,
    float* __restrict__ dv_out,
    int batch, int seq_len, int n_heads, int head_dim, int t_start)
{
    int t = t_start + blockIdx.x;
    if (t >= seq_len) return;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int m = assign[(size_t)bh * seq_len + t];
    if (m < 0) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    size_t m_off = (size_t)bh * seq_len + m;
    size_t md_off = m_off * head_dim + d;

    dk_out[kv_off] += acc_dk[md_off];
    dv_out[kv_off] += acc_dv[md_off];
    atomicAdd(&bk[md_off], -k_in[kv_off]);
    atomicAdd(&bv[md_off], -v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], -1.0f);
}

void galois_cuda_kvmerge_unb_fwd_f32(
    const float* q, const float* k, const float* v,
    int* assign_out, int* hist_active_out, unsigned short* hist_bp_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv = (size_t)bh * seq_len * head_dim;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t total_m = (size_t)bh * seq_len;
    size_t max_s_elems = (size_t)bh * chunk_sz * seq_len;

    float* bk = ensure_buf(g_unb_bk, g_unb_bk_cap, total_kv);
    float* bv = ensure_buf(g_unb_bv, g_unb_bv_cap, total_kv);
    float* bs = ensure_buf(g_unb_bs, g_unb_bs_cap, total_m);
    float* bn = ensure_buf(g_unb_bn, g_unb_bn_cap, total_m);
    unsigned short* bp = ensure_buf(g_unb_bp, g_unb_bp_cap, total_m);
    int* cur_active = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)bh);

    __nv_bfloat16* bk16    = ensure_buf(g_unb_bk16,    g_unb_bk16_cap,    total_kv);
    __nv_bfloat16* bkrot16 = ensure_buf(g_unb_bkrot16, g_unb_bkrot16_cap, total_kv);
    __nv_bfloat16* bv16    = ensure_buf(g_unb_bv16,    g_unb_bv16_cap,    total_kv);
    __nv_bfloat16* k16     = ensure_buf(g_unb_k16,     g_unb_k16_cap,     total_kv);
    float* k_invn          = ensure_buf(g_unb_kinv,    g_unb_kinv_cap,    total_m);

    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    k_unb_init_zero<<<(int)((total_kv + 255) / 256), 256>>>(bk, bv, bs, bn, bp, cur_active, bh, seq_len, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_unb_prep_k_bh_bf16_and_invn<<<dim3(seq_len, bh), head_dim>>>(k, k16, k_invn, batch, seq_len, n_heads, head_dim);
    cudaMemsetAsync(o_pad, 0, total_q_pad * sizeof(float), 0);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)seq_len * head_dim;

    for (int c = 0; c < n_chunks; ++c) {
        int m_cap = c * chunk_sz;
        if (m_cap > seq_len) m_cap = seq_len;

        if (m_cap > 0) {
            size_t snap_tot = (size_t)bh * m_cap;
            k_unb_snapshot_meta<<<(int)((snap_tot + 255) / 256), 256>>>(
                bp, cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, seq_len, m_cap);
        } else {
            k_unb_snapshot_meta<<<1, 64>>>(
                bp, cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, seq_len, 1);
        }

        if (c == 0) {
            k_unb_tc_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, bs, bp, p_buf, lse, n_heads, seq_len, chunk_sz, 0, 1);
        } else {
            long long str_s = (long long)chunk_sz * m_cap;
            k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
                bk, bv, bs, bk16, bv16, bn, seq_len, head_dim, m_cap);

            // GEMM 1: S = Q_nope_c @ K_bank_nope^T * scale
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_tc_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, bs, bp, p_buf, lse, n_heads, seq_len, chunk_sz, c, m_cap);

            // GEMM 2: O_c = P @ V_bank
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_k,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            // GEMM 3: Pre-RoPE Cosine Dot Products Sim = K_nope_c @ K_bank_nope^T
            if (c < n_chunks - 1) {
                int c_len = (c + 1) * chunk_sz <= seq_len ? chunk_sz : (seq_len - c * chunk_sz);
                cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                           m_cap, c_len, head_dim, &one,
                                           bk16, CUDA_R_16BF, head_dim, str_k,
                                           k16 + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_k,
                                           &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                           bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
        }

        k_unb_tc_merge_chunk<<<bh, chunk_sz>>>(
            k, v, s_buf, k_invn, bn, bk, bv, bs, bp, cur_active, assign_out,
            batch, seq_len, n_heads, head_dim, chunk_sz, c, n_chunks, m_cap, tau);
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_kvmerge_unb_bwd_f32(
    const float* q, const float* k, const float* v,
    const int* assign, const int* hist_active, const unsigned short* hist_bp,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz)
{
    (void)hist_active;
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv = (size_t)bh * seq_len * head_dim;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t total_m = (size_t)bh * seq_len;
    size_t max_s_elems = (size_t)bh * chunk_sz * seq_len;

    float* bk  = ensure_buf(g_unb_bk,  g_unb_bk_cap,  total_kv);
    float* bv  = ensure_buf(g_unb_bv,  g_unb_bv_cap,  total_kv);
    float* bs  = ensure_buf(g_unb_bs,  g_unb_bs_cap,  total_m);
    float* adk = ensure_buf(g_unb_adk, g_unb_adk_cap, total_kv);
    float* adv = ensure_buf(g_unb_adv, g_unb_adv_cap, total_kv);
    __nv_bfloat16* bkrot16 = ensure_buf(g_unb_bkrot16, g_unb_bkrot16_cap, total_kv);
    __nv_bfloat16* bv16    = ensure_buf(g_unb_bv16,    g_unb_bv16_cap,    total_kv);

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);
    float* dk_tmp = ensure_buf(g_tc_dk, g_tc_dk_cap, total_kv);
    float* dv_tmp = ensure_buf(g_tc_dv, g_tc_dv_cap, total_kv);

    cudaMemsetAsync(dq_pad, 0, total_q_pad * sizeof(float), 0);
    if (n_chunks <= 1) {
        cudaMemsetAsync(dq, 0, total_kv * sizeof(float), 0);
        return;
    }

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    int h_act[4096];
    int n_ha = bh * n_chunks;
    if (n_ha <= 4096) {
        cudaMemcpy(h_act, hist_active, n_ha * sizeof(int), cudaMemcpyDeviceToHost);
    }
    int m_caps[64];
    for (int c = 0; c < n_chunks && c < 64; ++c) {
        int mx = 0;
        if (n_ha <= 4096) {
            for (int i = 0; i < bh; ++i) {
                int v_act = h_act[i * n_chunks + c];
                if (v_act > mx) mx = v_act;
            }
        } else {
            mx = c * chunk_sz;
        }
        int mc = ((mx + 15) / 16) * 16;
        if (mc > seq_len) mc = seq_len;
        if (c > 0 && mc < 16) mc = 16;
        m_caps[c] = mc;
    }

    int max_m_final = (n_chunks - 1) * chunk_sz;
    if (max_m_final > seq_len) max_m_final = seq_len;
    cudaMemsetAsync(bk, 0, total_kv * sizeof(float), 0);
    cudaMemsetAsync(bv, 0, total_kv * sizeof(float), 0);
    cudaMemsetAsync(bs, 0, total_m * sizeof(float), 0);
    cudaMemsetAsync(adk, 0, total_kv * sizeof(float), 0);
    cudaMemsetAsync(adv, 0, total_kv * sizeof(float), 0);
    if (max_m_final > 0) {
        k_unb_replay_final_bank_par<<<dim3(max_m_final, bh), head_dim>>>(
            k, v, assign, bk, bv, bs, batch, seq_len, n_heads, head_dim);
    }

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)seq_len * head_dim;

    for (int c = n_chunks - 1; c >= 1; --c) {
        int m_cap = (c < 64) ? m_caps[c] : seq_len;
        long long str_s = (long long)chunk_sz * m_cap;
        long long str_dk = (long long)m_cap * head_dim;
        size_t s_elems = (size_t)bh * chunk_sz * m_cap;

        k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
            bk, bv, bs, bkrot16, bv16, nullptr, seq_len, head_dim, m_cap);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &scale,
                                   bkrot16, CUDA_R_16BF, head_dim, str_k,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &one,
                                   bv16, CUDA_R_16BF, head_dim, str_k,
                                   do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_unb_tc_bwd_p_ds<<<(int)((s_elems + 255) / 256), 256>>>(
            s_buf, dp_buf, bs, hist_bp, lse, d_arr, p_buf, ds_buf,
            n_heads, n_chunks, chunk_sz, seq_len, c, m_cap, s_elems, scale);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                   head_dim, m_cap, chunk_sz, &one,
                                   do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   p_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, dv_tmp, CUDA_R_32F, head_dim, str_dk,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                   head_dim, m_cap, chunk_sz, &one,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   ds_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, dk_tmp, CUDA_R_32F, head_dim, str_dk,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                   head_dim, chunk_sz, m_cap, &one,
                                   bkrot16, CUDA_R_16BF, head_dim, str_k,
                                   ds_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_unb_tc_acc_dkv_nope<<<dim3(m_cap, bh), head_dim>>>(
            dk_tmp, dv_tmp, bs, adk, adv, seq_len, head_dim, m_cap);
        int t_unm_start = (c - 1) * chunk_sz;
        int c_unm_len = (t_unm_start + chunk_sz <= seq_len) ? chunk_sz : (seq_len - t_unm_start);
        k_unb_unmerge_chunk_bwd_par<<<dim3(c_unm_len, bh), head_dim>>>(
            k, v, assign, adk, adv, bk, bv, bs, dk_acc, dv_acc,
            batch, seq_len, n_heads, head_dim, t_unm_start);
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
}

// ============================================================================
// Persistent 1M-Token Unbounded KV-Merge Saturation Probe (GPU BF16 TC)
// ============================================================================
// Streams chunks of K [seq_len, H, D] (B=1) into a persistent per-layer bank
// up to max_cap nodes/head, using BF16 Tensor Core GEMM for cosine matching.

__global__ void k_probe1m_k_unit_bf16(
    const float* __restrict__ k_in,
    __nv_bfloat16* __restrict__ k_unit_bh,
    int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    float kv = k_in[((size_t)t * n_heads + h) * head_dim + d];
    float sq = kv * kv;
    __shared__ float s_sq[2];
    int lane = d & 31, warp = d >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    float inv_n = rsqrtf(s_sq[0] + ((head_dim > 32) ? s_sq[1] : 0.0f) + 1e-12f);
    k_unit_bh[((size_t)h * seq_len + t) * head_dim + d] = __float2bfloat16(kv * inv_n);
}

__global__ void k_probe1m_merge_subchunk(
    const float* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ sim_buf,
    float* __restrict__ bank_sum,
    __nv_bfloat16* __restrict__ bank_unit,
    float* __restrict__ bank_s,
    int* __restrict__ cur_active,
    int* __restrict__ overflow_flag,
    int seq_len, int n_heads, int head_dim, int t_start, int c_len, int m_cap, int max_cap, float tau)
{
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..127 (c_len <= 128)

    float* my_sum = bank_sum + (size_t)h * max_cap * head_dim;
    __nv_bfloat16* my_unit = bank_unit + (size_t)h * max_cap * head_dim;
    float* my_s = bank_s + (size_t)h * max_cap;

    __shared__ int s_best_m[128];
    __shared__ int s_is_new[128];
    __shared__ int s_assign[128];
    __shared__ int s_old_act;

    if (tid == 0) s_old_act = cur_active[h];
    __syncthreads();
    int old_act = s_old_act;

    if (tid < c_len) {
        int is_new = 1;
        int bm = 0;
        if (old_act > 0 && m_cap > 0) {
            const __nv_bfloat16* row = sim_buf + ((size_t)h * c_len + tid) * m_cap;
            float best_sc = -2.0f;
            for (int m = 0; m < old_act; ++m) {
                float sc = __bfloat162float(row[m]);
                if (sc > best_sc) { best_sc = sc; bm = m; }
            }
            if (best_sc >= tau) is_new = 0;
        }
        s_best_m[tid] = bm;
        s_is_new[tid] = is_new;
    } else {
        s_is_new[tid] = 0;
    }
    __syncthreads();

    // Hillis-Steele inclusive scan over 128 elements
    for (int off = 1; off < 128; off <<= 1) {
        int v = (tid >= off) ? s_is_new[tid - off] : 0;
        __syncthreads();
        if (tid >= off) s_is_new[tid] += v;
        __syncthreads();
    }

    if (tid < c_len) {
        int prev_new = (tid > 0) ? s_is_new[tid - 1] : 0;
        int my_new = s_is_new[tid] - prev_new;
        int m;
        if (my_new) {
            int cand = old_act + prev_new;
            if (cand < max_cap) {
                m = cand;
            } else {
                m = s_best_m[tid];
                atomicAdd(overflow_flag, 1);
            }
        } else {
            m = s_best_m[tid];
        }
        s_assign[tid] = m;
        atomicAdd(&my_s[m], 1.0f);
    }
    if (tid == c_len - 1) {
        int next_act = old_act + s_is_new[c_len - 1];
        cur_active[h] = (next_act <= max_cap) ? next_act : max_cap;
    }
    __syncthreads();

    // Update bank_sum in parallel (2 tokens/step * 64 dims = 128 threads)
    int d = tid % head_dim;
    int tok_off = tid / head_dim;
    int tok_stride = blockDim.x / head_dim;
    if (tok_off < tok_stride) {
        for (int i = tok_off; i < c_len; i += tok_stride) {
            int m = s_assign[i];
            float kv = k_in[((size_t)(t_start + i) * n_heads + h) * head_dim + d];
            atomicAdd(&my_sum[(size_t)m * head_dim + d], kv);
        }
    }
    __syncthreads();

    // Re-normalize touched bank_unit[m] in parallel (1 thread per token i)
    if (tid < c_len) {
        int m = s_assign[tid];
        const float* sv = my_sum + (size_t)m * head_dim;
        float sq = 0.0f;
        #pragma unroll 8
        for (int dd = 0; dd < head_dim; ++dd) sq += sv[dd] * sv[dd];
        float inv_n = rsqrtf(sq + 1e-12f);
        __nv_bfloat16* uv = my_unit + (size_t)m * head_dim;
        #pragma unroll 8
        for (int dd = 0; dd < head_dim; ++dd) uv[dd] = __float2bfloat16(sv[dd] * inv_n);
    }
}

void galois_cuda_probe_1m_step_f32(
    const float* k_in,
    float* bank_sum, void* bank_unit_bf16, float* bank_s,
    int* cur_active_dev, int* overflow_dev,
    int seq_len, int n_heads, int head_dim, int max_cap, float tau,
    int* cur_active_host_out)
{
    size_t k_elems = (size_t)n_heads * seq_len * head_dim;
    __nv_bfloat16* k_unit = ensure_buf(g_unb_k16, g_unb_k16_cap, k_elems);
    k_probe1m_k_unit_bf16<<<dim3(seq_len, n_heads), head_dim>>>(k_in, k_unit, seq_len, n_heads, head_dim);

    int h_act[64];
    cudaMemcpy(h_act, cur_active_dev, n_heads * sizeof(int), cudaMemcpyDeviceToHost);

    const int sub_c = 128;
    const float one = 1.0f, zero = 0.0f;
    long long str_k = (long long)seq_len * head_dim;
    long long str_b = (long long)max_cap * head_dim;

    for (int t0 = 0; t0 < seq_len; t0 += sub_c) {
        int c_len = (t0 + sub_c <= seq_len) ? sub_c : (seq_len - t0);
        int mx = 0;
        for (int h = 0; h < n_heads; ++h) if (h_act[h] > mx) mx = h_act[h];
        int m_cap = ((mx + 15) / 16) * 16;
        if (m_cap > max_cap) m_cap = max_cap;

        __nv_bfloat16* sim_buf = nullptr;
        if (m_cap > 0) {
            size_t sim_elems = (size_t)n_heads * c_len * m_cap;
            sim_buf = ensure_buf(g_tc_s, g_tc_s_cap, sim_elems);
            long long str_s = (long long)c_len * m_cap;
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, c_len, head_dim, &one,
                                       (__nv_bfloat16*)bank_unit_bf16, CUDA_R_16BF, head_dim, str_b,
                                       k_unit + (size_t)t0 * head_dim, CUDA_R_16BF, head_dim, str_k,
                                       &zero, sim_buf, CUDA_R_16BF, m_cap, str_s,
                                       n_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        k_probe1m_merge_subchunk<<<n_heads, 128>>>(
            k_in, sim_buf, bank_sum, (__nv_bfloat16*)bank_unit_bf16, bank_s,
            cur_active_dev, overflow_dev, seq_len, n_heads, head_dim, t0, c_len, m_cap, max_cap, tau);
        cudaMemcpy(h_act, cur_active_dev, n_heads * sizeof(int), cudaMemcpyDeviceToHost);
    }
    for (int h = 0; h < n_heads; ++h) cur_active_host_out[h] = h_act[h];
}

// ============================================================================
// Causal Non-Adjacent FFN Reuse Router (BF16 Tensor Core H2 @ H2^T)
// ============================================================================
// Finds strictly causal (j < t) cosine match >= tau for each token's h2 vector.
// Returns parent[b, t] <= t; host path-compresses to compact active_idx & row_to_act.

__global__ void k_ffn_unit_norm_bf16(
    const float* __restrict__ h2,
    __nv_bfloat16* __restrict__ h2_u16,
    int rows, int dim)
{
    int r = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    const float* row = h2 + (size_t)r * dim;
    __nv_bfloat16* out = h2_u16 + (size_t)r * dim;
    float sq = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        float v = row[d];
        sq += v * v;
    }
    __shared__ float sh[256];
    sh[tid] = sq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    float inv_n = rsqrtf(sh[0] + 1e-12f);
    for (int d = tid; d < dim; d += blockDim.x) {
        out[d] = __float2bfloat16(row[d] * inv_n);
    }
}

__global__ void k_ffn_best_past(
    const __nv_bfloat16* __restrict__ sim_bll,
    int* __restrict__ parent_out,
    int seq_len, float tau)
{
    int t = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    if (t == 0) {
        if (tid == 0) parent_out[(size_t)b * seq_len] = 0;
        return;
    }
    const __nv_bfloat16* row = sim_bll + ((size_t)b * seq_len + t) * seq_len;
    float best_sc = -2.0f;
    int best_j = t;
    for (int j = tid; j < t; j += blockDim.x) {
        float sc = __bfloat162float(row[j]);
        if (sc > best_sc) { best_sc = sc; best_j = j; }
    }
    __shared__ float sh_sc[128];
    __shared__ int sh_j[128];
    sh_sc[tid] = best_sc;
    sh_j[tid] = best_j;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off && sh_sc[tid + off] > sh_sc[tid]) {
            sh_sc[tid] = sh_sc[tid + off];
            sh_j[tid] = sh_j[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        parent_out[(size_t)b * seq_len + t] = (sh_sc[0] >= tau) ? sh_j[0] : t;
    }
}

void galois_cuda_ffn_reuse_route_f32(
    const float* h2, int* parent_host_out,
    int batch, int seq_len, int dim, float tau)
{
    int rows = batch * seq_len;
    size_t h_elems = (size_t)rows * dim;
    size_t s_elems = (size_t)batch * seq_len * seq_len;
    __nv_bfloat16* h2_u16 = ensure_buf(g_tc_q, g_tc_q_cap, h_elems);
    __nv_bfloat16* sim_bll = ensure_buf(g_tc_s, g_tc_s_cap, s_elems);
    int* d_parent = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)rows);

    k_ffn_unit_norm_bf16<<<rows, 256>>>(h2, h2_u16, rows, dim);

    const float one = 1.0f, zero = 0.0f;
    long long str_h = (long long)seq_len * dim;
    long long str_s = (long long)seq_len * seq_len;
    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                               seq_len, seq_len, dim, &one,
                               h2_u16, CUDA_R_16BF, dim, str_h,
                               h2_u16, CUDA_R_16BF, dim, str_h,
                               &zero, sim_bll, CUDA_R_16BF, seq_len, str_s,
                               batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    k_ffn_best_past<<<dim3(seq_len, batch), 128>>>(sim_bll, d_parent, seq_len, tau);
    cudaMemcpy(parent_host_out, d_parent, (size_t)rows * sizeof(int), cudaMemcpyDeviceToHost);
}

// ============================================================================
// Stateful Cross-Window Persistent KV-Merge Eval (Transformer-XL style, B=1)
// ============================================================================
// Keeps a persistent non-adjacent merged bank [H, max_cap, D] across consecutive
// 2048-token windows! Uses int bp_global so ALiBi recency works across 32K+.

__global__ void k_st_softmax_fwd(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ bs,
    const int* __restrict__ bp,
    __nv_bfloat16* __restrict__ p_buf,
    int n_heads, int max_cap, int chunk_sz, int t_base, int c, int m_cap)
{
    int q_loc = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int t_glob = t_base + c * chunk_sz + q_loc;

    const __nv_bfloat16* s_row = s_buf + ((size_t)h * chunk_sz + q_loc) * m_cap;
    __nv_bfloat16* p_row = p_buf + ((size_t)h * chunk_sz + q_loc) * m_cap;
    const float* my_bs = bs + (size_t)h * max_cap;
    const int* my_bp = bp + (size_t)h * max_cap;
    float slope_tok = 0.25f * ldexpf(1.0f, -h) * (1.0f / 128.0f);

    float local_max = -1e30f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age = (float)(t_glob - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age;
            if (v > local_max) local_max = v;
        }
    }
    __shared__ float sh[128];
    sh[tid] = local_max;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off && sh[tid + off] > sh[tid]) sh[tid] = sh[tid + off];
        __syncthreads();
    }
    float mx = sh[0];
    if (mx < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        return;
    }
    float local_sum = 0.0f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age = (float)(t_glob - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age;
            local_sum += __expf(v - mx);
        }
    }
    sh[tid] = local_sum;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    float inv_d = 1.0f / (sh[0] + 1e-20f);
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age = (float)(t_glob - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age;
            p_row[m] = __float2bfloat16(__expf(v - mx) * inv_d);
        } else {
            p_row[m] = __float2bfloat16(0.0f);
        }
    }
}

__global__ void k_st_merge_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ sim_buf,
    const float* __restrict__ k_invn,
    const float* __restrict__ bn,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int* __restrict__ bp,
    int* __restrict__ cur_active,
    int seq_len, int n_heads, int head_dim, int chunk_sz, int t_base, int c, int m_cap, int max_cap, float tau)
{
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int t_start = c * chunk_sz;
    int c_len = (t_start + chunk_sz <= seq_len) ? chunk_sz : (seq_len - t_start);

    float* my_bk = bk + (size_t)h * max_cap * head_dim;
    float* my_bv = bv + (size_t)h * max_cap * head_dim;
    float* my_bs = bs + (size_t)h * max_cap;
    const float* my_bn = bn + (size_t)h * max_cap;
    int* my_bp = bp + (size_t)h * max_cap;

    __shared__ int s_best_m[256];
    __shared__ int s_is_new[256];
    __shared__ int s_assign[256];
    __shared__ int s_old_act;
    if (tid == 0) s_old_act = cur_active[h];
    __syncthreads();
    int old_act = s_old_act;

    if (tid < c_len) {
        int is_new = 1, bm = 0;
        if (old_act > 0 && m_cap > 0) {
            float inv_nk = k_invn[(size_t)h * seq_len + t_start + tid];
            const __nv_bfloat16* row = sim_buf + ((size_t)h * chunk_sz + tid) * m_cap;
            float best_sc = -2.0f;
            for (int m = 0; m < old_act; ++m) {
                float sc = __bfloat162float(row[m]) * inv_nk * my_bn[m];
                if (sc > best_sc) { best_sc = sc; bm = m; }
            }
            if (best_sc >= tau) is_new = 0;
        }
        s_best_m[tid] = bm;
        s_is_new[tid] = is_new;
    } else {
        s_is_new[tid] = 0;
    }
    __syncthreads();

    for (int off = 1; off < 256; off <<= 1) {
        int v = (tid >= off) ? s_is_new[tid - off] : 0;
        __syncthreads();
        if (tid >= off) s_is_new[tid] += v;
        __syncthreads();
    }

    if (tid < c_len) {
        int prev_new = (tid > 0) ? s_is_new[tid - 1] : 0;
        int my_new = s_is_new[tid] - prev_new;
        int m = my_new ? (old_act + prev_new) : s_best_m[tid];
        if (m >= max_cap) m = s_best_m[tid];
        s_assign[tid] = m;
        atomicAdd(&my_bs[m], 1.0f);
        atomicMax(&my_bp[m], t_base + t_start + tid);
    }
    if (tid == c_len - 1) {
        int na = old_act + s_is_new[c_len - 1];
        cur_active[h] = (na <= max_cap) ? na : max_cap;
    }
    __syncthreads();

    int tok_stride = blockDim.x / head_dim;
    int my_d = tid % head_dim;
    int tok_off = tid / head_dim;
    if (tok_off < tok_stride) {
        for (int i = tok_off; i < c_len; i += tok_stride) {
            int m = s_assign[i];
            size_t kv_off = ((size_t)(t_start + i) * n_heads + h) * head_dim + my_d;
            atomicAdd(&my_bk[(size_t)m * head_dim + my_d], k_in[kv_off]);
            atomicAdd(&my_bv[(size_t)m * head_dim + my_d], v_in[kv_off]);
        }
    }
}

void galois_cuda_kvmerge_stateful_fwd_f32(
    const float* q, const float* k, const float* v,
    float* bk, float* bv, float* bs, int* bp, int* cur_active_dev,
    float* out,
    int seq_len, int n_heads, int head_dim, int chunk_sz, int t_base, int max_cap, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    size_t total_kv_cap = (size_t)n_heads * max_cap * head_dim;
    size_t total_m_cap = (size_t)n_heads * max_cap;
    size_t total_q_pad = (size_t)n_heads * pad_len * head_dim;

    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_cap);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_cap);
    __nv_bfloat16* k16  = ensure_buf(g_unb_k16,  g_unb_k16_cap,  (size_t)n_heads * seq_len * head_dim);
    float* k_invn       = ensure_buf(g_unb_kinv, g_unb_kinv_cap, (size_t)n_heads * seq_len);
    float* bn           = ensure_buf(g_unb_bn,   g_unb_bn_cap,   total_m_cap);

    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, 1, seq_len, pad_len, n_heads, head_dim);
    k_unb_prep_k_bh_bf16_and_invn<<<dim3(seq_len, n_heads), head_dim>>>(k, k16, k_invn, 1, seq_len, n_heads, head_dim);
    cudaMemsetAsync(o_pad, 0, total_q_pad * sizeof(float), 0);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)max_cap * head_dim;
    long long str_kin = (long long)seq_len * head_dim;

    int h_act[64];
    for (int c = 0; c < n_chunks; ++c) {
        cudaMemcpy(h_act, cur_active_dev, n_heads * sizeof(int), cudaMemcpyDeviceToHost);
        int mx = 0;
        for (int h = 0; h < n_heads; ++h) if (h_act[h] > mx) mx = h_act[h];
        int m_cap = ((mx + 15) / 16) * 16;
        if (m_cap > max_cap) m_cap = max_cap;

        __nv_bfloat16* s_buf = nullptr;
        if (m_cap > 0) {
            size_t s_elems = (size_t)n_heads * chunk_sz * m_cap;
            s_buf = ensure_buf(g_tc_s, g_tc_s_cap, s_elems);
            __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, s_elems);
            long long str_s = (long long)chunk_sz * m_cap;

            k_unb_bank_to_bf16_nope<<<dim3(m_cap, n_heads), head_dim>>>(
                bk, bv, bs, bk16, bv16, bn, max_cap, head_dim, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       n_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_st_softmax_fwd<<<dim3(chunk_sz, n_heads), 128>>>(
                s_buf, bs, bp, p_buf, n_heads, max_cap, chunk_sz, t_base, c, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_k,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       n_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            int c_len = (c + 1) * chunk_sz <= seq_len ? chunk_sz : (seq_len - c * chunk_sz);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, c_len, head_dim, &one,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       k16 + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_kin,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       n_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        k_st_merge_chunk<<<n_heads, chunk_sz>>>(
            k, v, s_buf, k_invn, bn, bk, bv, bs, bp, cur_active_dev,
            seq_len, n_heads, head_dim, chunk_sz, t_base, c, m_cap, max_cap, tau);
    }

    size_t total_o = (size_t)seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, 1, seq_len, pad_len, n_heads, head_dim);
}

// ============================================================================
// Stateful Persistent Unbounded KV-Merge (Training FWD + Exact BWD)
// ============================================================================

__global__ void k_unb_st_prep_bank(
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int* __restrict__ bp,
    int* __restrict__ cur_active,
    const int* __restrict__ reset_lanes,
    int seq_len, int n_heads, int head_dim, int bank_cap)
{
    int bh = blockIdx.x;
    int b = bh / n_heads;
    int tid = threadIdx.x;
    int rst = reset_lanes ? reset_lanes[b] : 0;

    __shared__ int s_act;
    if (tid == 0) s_act = cur_active[bh];
    __syncthreads();
    int act = s_act;
    if (act > bank_cap) act = bank_cap;

    float* my_bk = bk + (size_t)bh * bank_cap * head_dim;
    float* my_bv = bv + (size_t)bh * bank_cap * head_dim;
    float* my_bs = bs + (size_t)bh * bank_cap;
    int* my_bp = bp + (size_t)bh * bank_cap;

    if (rst) {
        for (int m = tid; m < act; m += blockDim.x) {
            my_bs[m] = 0.0f;
            my_bp[m] = -1000000;
        }
        size_t tot = (size_t)act * head_dim;
        for (size_t i = tid; i < tot; i += blockDim.x) {
            my_bk[i] = 0.0f;
            my_bv[i] = 0.0f;
        }
        if (tid == 0) cur_active[bh] = 0;
    } else {
        for (int m = tid; m < act; m += blockDim.x) {
            if (my_bs[m] > 0.0f) {
                my_bp[m] -= seq_len;
            } else {
                my_bp[m] = -1000000;
            }
        }
    }
}

__global__ void k_unb_st_snapshot_meta(
    const int* __restrict__ bp,
    const int* __restrict__ cur_active,
    int* __restrict__ hist_bp,
    int* __restrict__ hist_active,
    int bh_total, int n_chunks, int c, int bank_cap, int m_cap)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)bh_total * m_cap;
    if (idx < total) {
        int bh = (int)(idx / m_cap);
        int m  = (int)(idx % m_cap);
        hist_bp[((size_t)bh * n_chunks + c) * bank_cap + m] = bp[(size_t)bh * bank_cap + m];
    }
    if (idx < (size_t)bh_total) {
        hist_active[(size_t)idx * n_chunks + c] = cur_active[idx];
    }
}

__global__ void k_unb_st_softmax_fwd(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ bs,
    const int* __restrict__ bp,
    __nv_bfloat16* __restrict__ p_buf,
    float* __restrict__ lse_out,
    int n_heads, int seq_len, int bank_cap, int chunk_sz, int c, int m_cap)
{
    int q_loc = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int t = c * chunk_sz + q_loc;
    int h_idx = bh % n_heads;

    if (m_cap <= 0) {
        if (tid == 0 && t < seq_len) lse_out[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    const __nv_bfloat16* s_row = s_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    __nv_bfloat16* p_row = p_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    const float* my_bs = bs + (size_t)bh * bank_cap;
    const int* my_bp = bp + (size_t)bh * bank_cap;
    float slope_tok = 0.25f * ldexpf(1.0f, -h_idx) * (1.0f / 128.0f);

    float local_max = -1e30f;
    if (t < seq_len) {
        for (int m = tid; m < m_cap; m += blockDim.x) {
            float sm = my_bs[m];
            if (sm > 0.0f) {
                float age_tok = (float)(t - my_bp[m]);
                float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
                if (v > local_max) local_max = v;
            }
        }
    }
    __shared__ float sh[128];
    sh[tid] = local_max;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off && sh[tid + off] > sh[tid]) sh[tid] = sh[tid + off];
        __syncthreads();
    }
    float mx = sh[0];
    if (mx < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        if (tid == 0 && t < seq_len) lse_out[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    float local_sum = 0.0f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age_tok = (float)(t - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
            local_sum += __expf(v - mx);
        }
    }
    sh[tid] = local_sum;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    float inv_denom = 1.0f / (sh[0] + 1e-20f);
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age_tok = (float)(t - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
            p_row[m] = __float2bfloat16(__expf(v - mx) * inv_denom);
        } else {
            p_row[m] = __float2bfloat16(0.0f);
        }
    }
    if (tid == 0 && t < seq_len) {
        lse_out[(size_t)bh * seq_len + t] = mx + __logf(sh[0] + 1e-20f);
    }
}

__global__ void k_unb_st_merge_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ sim_buf,
    const float* __restrict__ k_invn,
    const float* __restrict__ bn,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int* __restrict__ bp,
    int* __restrict__ cur_active,
    int* __restrict__ assign_out,
    int seq_len, int n_heads, int head_dim, int chunk_sz, int c, int m_cap, int bank_cap, float tau)
{
    int bh = blockIdx.x;
    int b = bh / n_heads;
    int h = bh % n_heads;
    int tid = threadIdx.x; // 0..255

    int t_start = c * chunk_sz;
    int t_end = t_start + chunk_sz;
    if (t_end > seq_len) t_end = seq_len;
    int c_len = t_end - t_start;

    float* my_bk = bk + (size_t)bh * bank_cap * head_dim;
    float* my_bv = bv + (size_t)bh * bank_cap * head_dim;
    float* my_bs = bs + (size_t)bh * bank_cap;
    const float* my_bn = bn + (size_t)bh * bank_cap;
    int* my_bp = bp + (size_t)bh * bank_cap;

    __shared__ int s_best_m[256];
    __shared__ int s_is_new[256];
    __shared__ int s_assign[256];
    __shared__ float s_bn[4096];
    __shared__ int s_old_active;

    if (tid == 0) s_old_active = cur_active[bh];
    __syncthreads();
    int old_act = s_old_active;
    if (old_act > bank_cap) old_act = bank_cap;

    int cache_lim = (old_act <= 4096) ? old_act : 4096;
    for (int m = tid; m < cache_lim; m += blockDim.x) {
        s_bn[m] = my_bn[m];
    }
    __syncthreads();

    if (tid < c_len) {
        int is_new = 1;
        int bm_best = 0;
        if (old_act > 0 && m_cap > 0) {
            float inv_nk = k_invn[(size_t)bh * seq_len + t_start + tid];
            const __nv_bfloat16* sim_row = sim_buf + ((size_t)bh * chunk_sz + tid) * m_cap;
            float sim_best = -2.0f;
            for (int m = 0; m < old_act; ++m) {
                float bnorm = (m < 4096) ? s_bn[m] : my_bn[m];
                float sc = __bfloat162float(sim_row[m]) * inv_nk * bnorm;
                if (sc > sim_best) { sim_best = sc; bm_best = m; }
            }
            if (sim_best >= tau) is_new = 0;
        }
        s_best_m[tid] = bm_best;
        s_is_new[tid] = is_new;
    } else {
        s_is_new[tid] = 0;
    }
    __syncthreads();

    for (int offset = 1; offset < 256; offset <<= 1) {
        int val = (tid >= offset) ? s_is_new[tid - offset] : 0;
        __syncthreads();
        if (tid >= offset) s_is_new[tid] += val;
        __syncthreads();
    }

    if (tid < c_len) {
        int prev_new = (tid > 0) ? s_is_new[tid - 1] : 0;
        int my_new = s_is_new[tid] - prev_new;
        int m = my_new ? (old_act + prev_new) : s_best_m[tid];
        if (m >= bank_cap) m = s_best_m[tid];
        s_assign[tid] = m;
        assign_out[(size_t)bh * seq_len + t_start + tid] = m;
        atomicAdd(&my_bs[m], 1.0f);
        atomicMax(&my_bp[m], t_start + tid);
    }
    if (tid == c_len - 1) {
        int na = old_act + s_is_new[c_len - 1];
        cur_active[bh] = (na <= bank_cap) ? na : bank_cap;
    }
    __syncthreads();

    int tok_stride = blockDim.x / head_dim;
    int my_d = tid % head_dim;
    int tok_off = tid / head_dim;
    if (tok_off < tok_stride) {
        for (int i = tok_off; i < c_len; i += tok_stride) {
            int m = s_assign[i];
            size_t kv_off = (((size_t)b * seq_len + (t_start + i)) * n_heads + h) * head_dim + my_d;
            atomicAdd(&my_bk[(size_t)m * head_dim + my_d], k_in[kv_off]);
            atomicAdd(&my_bv[(size_t)m * head_dim + my_d], v_in[kv_off]);
        }
    }
}

__global__ void k_unb_st_bwd_p_ds(
    const __nv_bfloat16* __restrict__ s_buf,
    const __nv_bfloat16* __restrict__ dp_buf,
    const float* __restrict__ bs,
    const int* __restrict__ hist_bp,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    __nv_bfloat16* __restrict__ p_buf,
    __nv_bfloat16* __restrict__ ds_buf,
    int n_heads, int n_chunks, int chunk_sz, int seq_len, int bank_cap, int c, int m_cap, size_t total, float scale)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    size_t tmp = idx;
    int m = (int)(tmp % m_cap);
    tmp /= m_cap;
    int q_loc = (int)(tmp % chunk_sz);
    size_t bh = tmp / chunk_sz;
    int t = c * chunk_sz + q_loc;
    if (t >= seq_len) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    float sm = bs[bh * bank_cap + m];
    float lv = lse[bh * seq_len + t];
    if (sm <= 0.0f || lv < -1e20f) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    size_t b_idx = bh / n_heads;
    size_t h_idx = bh % n_heads;
    float slope_tok = 0.25f * ldexpf(1.0f, -(int)h_idx) * (1.0f / 128.0f);
    float age_tok = (float)(t - hist_bp[(bh * n_chunks + c) * bank_cap + m]);
    float s = __bfloat162float(s_buf[idx]) + __logf(sm) - slope_tok * age_tok;
    float p = __expf(s - lv);
    float dp = __bfloat162float(dp_buf[idx]);
    float dv = d_arr[(b_idx * seq_len + t) * n_heads + h_idx];
    p_buf[idx] = __float2bfloat16(p);
    ds_buf[idx] = __float2bfloat16(p * (dp - dv) * scale);
}

__global__ void k_unb_st_sub_last_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ assign,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int seq_len, int n_heads, int head_dim, int bank_cap, int t_start)
{
    int t = t_start + blockIdx.x;
    if (t >= seq_len) return;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int m = assign[(size_t)bh * seq_len + t];
    if (m < 0) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    size_t m_off = (size_t)bh * bank_cap + m;
    atomicAdd(&bk[m_off * head_dim + d], -k_in[kv_off]);
    atomicAdd(&bv[m_off * head_dim + d], -v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], -1.0f);
}

__global__ void k_unb_st_unmerge_chunk_bwd_par(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ assign,
    const float* __restrict__ acc_dk,
    const float* __restrict__ acc_dv,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    float* __restrict__ dk_out,
    float* __restrict__ dv_out,
    int seq_len, int n_heads, int head_dim, int bank_cap, int t_start)
{
    int t = t_start + blockIdx.x;
    if (t >= seq_len) return;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int m = assign[(size_t)bh * seq_len + t];
    if (m < 0) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    size_t m_off = (size_t)bh * bank_cap + m;
    size_t md_off = m_off * head_dim + d;

    dk_out[kv_off] += acc_dk[md_off];
    dv_out[kv_off] += acc_dv[md_off];
    atomicAdd(&bk[md_off], -k_in[kv_off]);
    atomicAdd(&bv[md_off], -v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], -1.0f);
}

void galois_cuda_kvmerge_unb_stateful_fwd_f32(
    const float* q, const float* k, const float* v,
    float* st_bk, float* st_bv, float* st_bs, int* st_bp, int* st_cur_active,
    const int* reset_lanes,
    int* assign_out, int* hist_active_out, int* hist_bp_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bk = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bk  = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    int* d_rst = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)batch);
    if (reset_lanes) {
        cudaMemcpyAsync(d_rst, reset_lanes, (size_t)batch * sizeof(int), cudaMemcpyHostToDevice, 0);
    } else {
        cudaMemsetAsync(d_rst, 0, (size_t)batch * sizeof(int), 0);
    }
    k_unb_st_prep_bank<<<bh, 256>>>(st_bk, st_bv, st_bs, st_bp, st_cur_active, d_rst, seq_len, n_heads, head_dim, bank_cap);

    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_bk);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_bk);
    __nv_bfloat16* k16  = ensure_buf(g_unb_k16,  g_unb_k16_cap,  total_kv_in);
    float* k_invn       = ensure_buf(g_unb_kinv, g_unb_kinv_cap, (size_t)bh * seq_len);
    float* bn           = ensure_buf(g_unb_bn,   g_unb_bn_cap,   total_m_bk);

    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_unb_prep_k_bh_bf16_and_invn<<<dim3(seq_len, bh), head_dim>>>(k, k16, k_invn, batch, seq_len, n_heads, head_dim);
    cudaMemsetAsync(o_pad, 0, total_q_pad * sizeof(float), 0);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q   = (long long)pad_len * head_dim;
    long long str_bk  = (long long)bank_cap * head_dim;
    long long str_kin = (long long)seq_len * head_dim;

    int h_act[256];
    for (int c = 0; c < n_chunks; ++c) {
        cudaMemcpy(h_act, st_cur_active, (size_t)bh * sizeof(int), cudaMemcpyDeviceToHost);
        int mx = 0;
        for (int i = 0; i < bh; ++i) if (h_act[i] > mx) mx = h_act[i];
        int m_cap = ((mx + 15) / 16) * 16;
        if (m_cap > bank_cap) m_cap = bank_cap;

        if (m_cap > 0) {
            size_t snap_tot = (size_t)bh * m_cap;
            k_unb_st_snapshot_meta<<<(int)((snap_tot + 255) / 256), 256>>>(
                st_bp, st_cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, bank_cap, m_cap);
        } else {
            k_unb_st_snapshot_meta<<<1, 64>>>(
                st_bp, st_cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, bank_cap, 1);
        }

        if (m_cap == 0) {
            k_unb_st_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, st_bs, st_bp, p_buf, lse, n_heads, seq_len, bank_cap, chunk_sz, c, 0);
        } else {
            long long str_s = (long long)chunk_sz * m_cap;
            k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
                st_bk, st_bv, st_bs, bk16, bv16, bn, bank_cap, head_dim, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_bk,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_st_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, st_bs, st_bp, p_buf, lse, n_heads, seq_len, bank_cap, chunk_sz, c, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_bk,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            int c_len = (c + 1) * chunk_sz <= seq_len ? chunk_sz : (seq_len - c * chunk_sz);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, c_len, head_dim, &one,
                                       bk16, CUDA_R_16BF, head_dim, str_bk,
                                       k16 + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_kin,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        k_unb_st_merge_chunk<<<bh, chunk_sz>>>(
            k, v, s_buf, k_invn, bn, st_bk, st_bv, st_bs, st_bp, st_cur_active, assign_out,
            seq_len, n_heads, head_dim, chunk_sz, c, m_cap, bank_cap, tau);
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_kvmerge_unb_stateful_bwd_f32(
    const float* q, const float* k, const float* v,
    const float* final_bk, const float* final_bv, const float* final_bs,
    const int* assign, const int* hist_active, const int* hist_bp,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bk = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bk  = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    float* bk  = ensure_buf(g_unb_bk,  g_unb_bk_cap,  total_kv_bk);
    float* bv  = ensure_buf(g_unb_bv,  g_unb_bv_cap,  total_kv_bk);
    float* bs  = ensure_buf(g_unb_bs,  g_unb_bs_cap,  total_m_bk);
    float* adk = ensure_buf(g_unb_adk, g_unb_adk_cap, total_kv_bk);
    float* adv = ensure_buf(g_unb_adv, g_unb_adv_cap, total_kv_bk);
    __nv_bfloat16* bkrot16 = ensure_buf(g_unb_bkrot16, g_unb_bkrot16_cap, total_kv_bk);
    __nv_bfloat16* bv16    = ensure_buf(g_unb_bv16,    g_unb_bv16_cap,    total_kv_bk);

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);
    float* dk_tmp = ensure_buf(g_tc_dk, g_tc_dk_cap, total_kv_bk);
    float* dv_tmp = ensure_buf(g_tc_dv, g_tc_dv_cap, total_kv_bk);

    cudaMemsetAsync(dq_pad, 0, total_q_pad * sizeof(float), 0);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    int h_act[4096];
    int n_ha = bh * n_chunks;
    if (n_ha <= 4096) {
        cudaMemcpy(h_act, hist_active, (size_t)n_ha * sizeof(int), cudaMemcpyDeviceToHost);
    }
    int m_caps[64];
    for (int c = 0; c < n_chunks && c < 64; ++c) {
        int mx = 0;
        if (n_ha <= 4096) {
            for (int i = 0; i < bh; ++i) {
                int v_act = h_act[i * n_chunks + c];
                if (v_act > mx) mx = v_act;
            }
        } else {
            mx = bank_cap;
        }
        int mc = ((mx + 15) / 16) * 16;
        if (mc > bank_cap) mc = bank_cap;
        m_caps[c] = mc;
    }

    cudaMemcpyAsync(bk, final_bk, total_kv_bk * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    cudaMemcpyAsync(bv, final_bv, total_kv_bk * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    cudaMemcpyAsync(bs, final_bs, total_m_bk  * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    cudaMemsetAsync(adk, 0, total_kv_bk * sizeof(float), 0);
    cudaMemsetAsync(adv, 0, total_kv_bk * sizeof(float), 0);

    int t_last_start = (n_chunks - 1) * chunk_sz;
    int c_last_len = seq_len - t_last_start;
    if (c_last_len > 0) {
        k_unb_st_sub_last_chunk<<<dim3(c_last_len, bh), head_dim>>>(
            k, v, assign, bk, bv, bs, seq_len, n_heads, head_dim, bank_cap, t_last_start);
    }

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q  = (long long)pad_len * head_dim;
    long long str_bk = (long long)bank_cap * head_dim;

    for (int c = n_chunks - 1; c >= 0; --c) {
        int m_cap = (c < 64) ? m_caps[c] : bank_cap;
        if (m_cap > 0) {
            long long str_s  = (long long)chunk_sz * m_cap;
            long long str_dk = (long long)m_cap * head_dim;
            size_t s_elems   = (size_t)bh * chunk_sz * m_cap;

            k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
                bk, bv, bs, bkrot16, bv16, nullptr, bank_cap, head_dim, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bkrot16, CUDA_R_16BF, head_dim, str_bk,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_bk,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_st_bwd_p_ds<<<(int)((s_elems + 255) / 256), 256>>>(
                s_buf, dp_buf, bs, hist_bp, lse, d_arr, p_buf, ds_buf,
                n_heads, n_chunks, chunk_sz, seq_len, bank_cap, c, m_cap, s_elems, scale);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, dv_tmp, CUDA_R_32F, head_dim, str_dk,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, dk_tmp, CUDA_R_32F, head_dim, str_dk,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bkrot16, CUDA_R_16BF, head_dim, str_bk,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_tc_acc_dkv_nope<<<dim3(m_cap, bh), head_dim>>>(
                dk_tmp, dv_tmp, bs, adk, adv, bank_cap, head_dim, m_cap);
        }

        if (c >= 1) {
            int t_unm_start = (c - 1) * chunk_sz;
            int c_unm_len = (t_unm_start + chunk_sz <= seq_len) ? chunk_sz : (seq_len - t_unm_start);
            k_unb_st_unmerge_chunk_bwd_par<<<dim3(c_unm_len, bh), head_dim>>>(
                k, v, assign, adk, adv, bk, bv, bs, dk_acc, dv_acc,
                seq_len, n_heads, head_dim, bank_cap, t_unm_start);
        }
    }

    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_kv_in + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
}


} // extern "C"
