#pragma once
#include "00/common.cuh"

extern "C" {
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


} // extern "C"
