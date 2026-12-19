#pragma once
#include "00/common.cuh"

extern "C" {
// =============================================================================
// Gated-DSCA: Strictly-Causal Block-Pooled Landmark Attention (block_size = 16)
// =============================================================================

__global__ void k_pool_kv_blocks_fwd_f32(const float* __restrict__ k, const float* __restrict__ v,
                                         float* __restrict__ kb, float* __restrict__ vb,
                                         int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int n_blk = seq_len / blk_sz;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_blk * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int nb = (int)(tmp % n_blk);
    int b = (int)(tmp / n_blk);
    float sk = 0.0f, sv = 0.0f;
    float inv = 1.0f / (float)blk_sz;
    int t0 = nb * blk_sz;
    for (int u = 0; u < blk_sz; ++u) {
        size_t s_idx = (((size_t)b * seq_len + t0 + u) * n_heads + h) * head_dim + d;
        sk += k[s_idx];
        sv += v[s_idx];
    }
    kb[idx] = sk * inv;
    vb[idx] = sv * inv;
}

__global__ void k_pool_kv_blocks_bwd_f32(const float* __restrict__ dkb, const float* __restrict__ dvb,
                                         float* __restrict__ dk, float* __restrict__ dv,
                                         int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int n_blk = seq_len / blk_sz;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    int nb = t / blk_sz;
    if (nb < n_blk) {
        float inv = 1.0f / (float)blk_sz;
        size_t b_idx = (((size_t)b * n_blk + nb) * n_heads + h) * head_dim + d;
        dk[idx] += dkb[b_idx] * inv;
        dv[idx] += dvb[b_idx] * inv;
    }
}

// (block_bcast_sum and k_landmark_attn_fwd_f32 moved to common.cuh)

__global__ void k_landmark_attn_bwd_f32(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                                        const float* __restrict__ out, const float* __restrict__ dout, const float* __restrict__ lse,
                                        float* __restrict__ dq, float* __restrict__ dkb, float* __restrict__ dvb,
                                        int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;
    int d = threadIdx.x;
    int n_blk = seq_len / blk_sz;
    int max_blk = t / blk_sz;
    size_t q_base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim;
    if (max_blk <= 0) {
        dq[q_base + d] = 0.0f;
        return;
    }
    float qd = q[q_base + d];
    float dod = dout[q_base + d];
    float od = out[q_base + d];
    float lse_t = lse[((size_t)b * seq_len + t) * n_heads + h];
    float D_val = block_bcast_sum(dod * od);
    float scale = rsqrtf((float)head_dim);
    float dq_acc = 0.0f;

    for (int nb = 0; nb < max_blk; ++nb) {
        size_t k_base = (((size_t)b * n_blk + nb) * n_heads + h) * head_dim;
        float kd = kb[k_base + d];
        float vd = vb[k_base + d];
        float dot = block_bcast_sum(qd * kd) * scale;
        float dp = block_bcast_sum(dod * vd);
        float p = __expf(dot - lse_t);
        float ds = p * (dp - D_val) * scale;
        dq_acc += ds * kd;
        atomicAdd(&dkb[k_base + d], ds * qd);
        atomicAdd(&dvb[k_base + d], p * dod);
    }
    dq[q_base + d] = dq_acc;
}

// (BF16 Tensor Core Landmark Attention helpers moved to common.cuh)

void galois_cuda_landmark_attn_fwd_f32(const float* q, const float* k, const float* v,
                                       float* kb, float* vb, float* out, float* lse,
                                       int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int n_blk = seq_len / blk_sz;
    size_t total_b = (size_t)batch * n_blk * n_heads * head_dim;
    k_pool_kv_blocks_fwd_f32<<<(int)((total_b + 255) / 256), 256>>>(k, v, kb, vb, batch, seq_len, n_heads, head_dim, blk_sz);
    if (!g_use_fast_gemm || n_blk > 128 || n_blk <= 0) {
        k_landmark_attn_fwd_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(q, kb, vb, out, lse, batch, seq_len, n_heads, head_dim, blk_sz);
        return;
    }
    int bh = batch * n_heads;
    size_t total_q = (size_t)bh * seq_len * head_dim;
    size_t s_elems = (size_t)bh * seq_len * n_blk;
    __nv_bfloat16* q_bh  = ensure_buf(g_tc_q, g_tc_q_cap, total_q);
    __nv_bfloat16* kb_bh = ensure_buf(g_tc_k, g_tc_k_cap, total_b);
    __nv_bfloat16* vb_bh = ensure_buf(g_tc_v, g_tc_v_cap, total_b);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, s_elems);
    float* o_bh          = ensure_buf(g_tc_o, g_tc_o_cap, total_q);

    // Transpose Q [B,L,H,D]->[BH,L,D] and K_blk,V_blk [B,Nb,H,D]->[BH,Nb,D] into BF16
    k_transpose_single_to_bhld_bf16<<<(int)((total_q + 255) / 256), 256>>>(q, q_bh, batch, seq_len, n_heads, head_dim);
    k_transpose_kv_blk_to_bhld_bf16<<<(int)((total_b + 255) / 256), 256>>>(kb, vb, kb_bh, vb_bh, batch, n_blk, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)seq_len * head_dim, str_k = (long long)n_blk * head_dim, str_s = (long long)seq_len * n_blk;
    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, n_blk, seq_len, head_dim, &scale,
                               kb_bh, CUDA_R_16BF, head_dim, str_k, q_bh, CUDA_R_16BF, head_dim, str_q,
                               &zero, s_buf, CUDA_R_16BF, n_blk, str_s, bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    int sm_th = (n_blk <= 32) ? 32 : ((n_blk <= 64) ? 64 : 128);
    k_landmark_softmax_fwd_bf16<<<dim3(seq_len, bh), sm_th>>>(s_buf, p_buf, lse, n_heads, seq_len, n_blk, blk_sz);
    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, head_dim, seq_len, n_blk, &one,
                               vb_bh, CUDA_R_16BF, head_dim, str_k, p_buf, CUDA_R_16BF, n_blk, str_s,
                               &zero, o_bh, CUDA_R_32F, head_dim, str_q, bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    k_transpose_o_to_blhd_f32<<<(int)((total_q + 255) / 256), 256>>>(o_bh, out, batch, seq_len, n_heads, head_dim);
}

void galois_cuda_landmark_attn_bwd_f32(const float* q, const float* kb, const float* vb,
                                       const float* out, const float* dout, const float* lse,
                                       float* dq, float* dk, float* dv,
                                       int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int n_blk = seq_len / blk_sz;
    size_t total_b = (size_t)batch * n_blk * n_heads * head_dim;
    float* dkb = (float*)pool_alloc(total_b * sizeof(float));
    float* dvb = (float*)pool_alloc(total_b * sizeof(float));
    if (!g_use_fast_gemm || n_blk > 128 || n_blk <= 0) {
        cudaMemsetAsync(dkb, 0, total_b * sizeof(float), 0);
        cudaMemsetAsync(dvb, 0, total_b * sizeof(float), 0);
        k_landmark_attn_bwd_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(q, kb, vb, out, dout, lse, dq, dkb, dvb, batch, seq_len, n_heads, head_dim, blk_sz);
        size_t total_s = (size_t)batch * seq_len * n_heads * head_dim;
        k_pool_kv_blocks_bwd_f32<<<(int)((total_s + 255) / 256), 256>>>(dkb, dvb, dk, dv, batch, seq_len, n_heads, head_dim, blk_sz);
        pool_free(dkb); pool_free(dvb);
        return;
    }
    int bh = batch * n_heads;
    size_t total_q = (size_t)bh * seq_len * head_dim;
    size_t s_elems = (size_t)bh * seq_len * n_blk;
    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_bh   = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q);
    __nv_bfloat16* do_bh  = ensure_buf(g_tc_do, g_tc_do_cap, total_q);
    __nv_bfloat16* kb_bh  = ensure_buf(g_tc_k,  g_tc_k_cap,  total_b);
    __nv_bfloat16* vb_bh  = ensure_buf(g_tc_v,  g_tc_v_cap,  total_b);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, s_elems);
    float* dq_bh  = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q);
    float* dkb_bh = ensure_buf(g_tc_dk, g_tc_dk_cap, total_b);
    float* dvb_bh = ensure_buf(g_tc_dv, g_tc_dv_cap, total_b);

    k_transpose_single_to_bhld_bf16<<<(int)((total_q + 255) / 256), 256>>>(q, q_bh, batch, seq_len, n_heads, head_dim);
    k_transpose_single_to_bhld_bf16<<<(int)((total_q + 255) / 256), 256>>>(dout, do_bh, batch, seq_len, n_heads, head_dim);
    k_transpose_kv_blk_to_bhld_bf16<<<(int)((total_b + 255) / 256), 256>>>(kb, vb, kb_bh, vb_bh, batch, n_blk, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)seq_len * head_dim, str_k = (long long)n_blk * head_dim, str_s = (long long)seq_len * n_blk;

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, n_blk, seq_len, head_dim, &scale,
                               kb_bh, CUDA_R_16BF, head_dim, str_k, q_bh, CUDA_R_16BF, head_dim, str_q,
                               &zero, s_buf, CUDA_R_16BF, n_blk, str_s, bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, n_blk, seq_len, head_dim, &one,
                               vb_bh, CUDA_R_16BF, head_dim, str_k, do_bh, CUDA_R_16BF, head_dim, str_q,
                               &zero, dp_buf, CUDA_R_16BF, n_blk, str_s, bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    k_landmark_bwd_p_ds_bf16<<<(int)((s_elems + 255) / 256), 256>>>(s_buf, dp_buf, lse, d_arr, p_buf, ds_buf, n_heads, seq_len, n_blk, blk_sz, scale);

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, head_dim, n_blk, seq_len, &one,
                               do_bh, CUDA_R_16BF, head_dim, str_q, p_buf, CUDA_R_16BF, n_blk, str_s,
                               &zero, dvb_bh, CUDA_R_32F, head_dim, str_k, bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, head_dim, seq_len, n_blk, &one,
                               kb_bh, CUDA_R_16BF, head_dim, str_k, ds_buf, CUDA_R_16BF, n_blk, str_s,
                               &zero, dq_bh, CUDA_R_32F, head_dim, str_q, bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, head_dim, n_blk, seq_len, &one,
                               q_bh, CUDA_R_16BF, head_dim, str_q, ds_buf, CUDA_R_16BF, n_blk, str_s,
                               &zero, dkb_bh, CUDA_R_32F, head_dim, str_k, bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    k_transpose_o_to_blhd_f32<<<(int)((total_q + 255) / 256), 256>>>(dq_bh, dq, batch, seq_len, n_heads, head_dim);
    k_transpose_dkvb_to_blhd_f32<<<(int)((total_b + 255) / 256), 256>>>(dkb_bh, dvb_bh, dkb, dvb, batch, n_blk, n_heads, head_dim);
    k_pool_kv_blocks_bwd_f32<<<(int)((total_q + 255) / 256), 256>>>(dkb, dvb, dk, dv, batch, seq_len, n_heads, head_dim, blk_sz);
    pool_free(dkb);
    pool_free(dvb);
}

// Tiny elementwise helpers for Bi-FWP (sigmoid, mul_silu) & Rev-MoD (split/merge half)
__global__ void k_sigmoid_f32(const float* __restrict__ x, float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.0f / (1.0f + __expf(-x[i]));
}

__global__ void k_sigmoid_bwd_f32(const float* __restrict__ y, const float* __restrict__ dy, float* __restrict__ dx, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float yi = y[i]; dx[i] = dy[i] * yi * (1.0f - yi); }
}

__global__ void k_mul_silu_fwd_f32(const float* __restrict__ a, const float* __restrict__ g, float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gi = g[i];
        float sg = gi / (1.0f + __expf(-gi));
        out[i] = a[i] * sg;
    }
}

__global__ void k_mul_silu_bwd_f32(const float* __restrict__ a, const float* __restrict__ g, const float* __restrict__ dout,
                                   float* __restrict__ da, float* __restrict__ dg, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float ai = a[i], gi = g[i], dy = dout[i];
        float sig = 1.0f / (1.0f + __expf(-gi));
        float sg = gi * sig;
        da[i] = dy * sg;
        dg[i] = dy * ai * sig * (1.0f + gi * (1.0f - sig));
    }
}

__global__ void k_split_half_f32(const float* __restrict__ x, float* __restrict__ u, float* __restrict__ v, int rows, int half_d) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * half_d;
    if (idx >= total) return;
    int r = (int)(idx / half_d);
    int d = (int)(idx % half_d);
    u[idx] = x[(size_t)r * (2 * half_d) + d];
    v[idx] = x[(size_t)r * (2 * half_d) + half_d + d];
}

__global__ void k_merge_half_f32(const float* __restrict__ u, const float* __restrict__ v, float* __restrict__ x, int rows, int half_d) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * half_d;
    if (idx >= total) return;
    int r = (int)(idx / half_d);
    int d = (int)(idx % half_d);
    x[(size_t)r * (2 * half_d) + d] = u[idx];
    x[(size_t)r * (2 * half_d) + half_d + d] = v[idx];
}

void galois_cuda_sigmoid_f32(const float* x, float* out, size_t n) {
    k_sigmoid_f32<<<(int)((n + 255) / 256), 256>>>(x, out, n);
}
void galois_cuda_sigmoid_bwd_f32(const float* y, const float* dy, float* dx, size_t n) {
    k_sigmoid_bwd_f32<<<(int)((n + 255) / 256), 256>>>(y, dy, dx, n);
}
void galois_cuda_mul_silu_fwd_f32(const float* a, const float* g, float* out, size_t n) {
    k_mul_silu_fwd_f32<<<(int)((n + 255) / 256), 256>>>(a, g, out, n);
}
void galois_cuda_mul_silu_bwd_f32(const float* a, const float* g, const float* dout, float* da, float* dg, size_t n) {
    k_mul_silu_bwd_f32<<<(int)((n + 255) / 256), 256>>>(a, g, dout, da, dg, n);
}
void galois_cuda_split_half_f32(const float* x, float* u, float* v, int rows, int half_d) {
    size_t total = (size_t)rows * half_d;
    k_split_half_f32<<<(int)((total + 255) / 256), 256>>>(x, u, v, rows, half_d);
}
void galois_cuda_merge_half_f32(const float* u, const float* v, float* x, int rows, int half_d) {
    size_t total = (size_t)rows * half_d;
    k_merge_half_f32<<<(int)((total + 255) / 256), 256>>>(u, v, x, rows, half_d);
}


} // extern "C"
