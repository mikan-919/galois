#pragma once
#include "00/common.cuh"

extern "C" {
// =============================================================================
// Lifting-DSCA: Causal Lifting-Compressed Landmark Pooling (100% Exact Fwd & Bwd)
//   r[u] = k[u] - (u>0 ? k[u-1] : 0)   [Causal Haar Lifting Predict]
//   pi   = softmax_u( (lift_w . r[u])/sqrt(D) + lift_pos[u] )
//   kb   = sum_u pi[u] * (k[u] + lift_gamma * r[u]),  vb = sum_u pi[u] * v[u]
// =============================================================================

__global__ void k_lifting_pool_kv_fwd_f32(
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ lift_w, const float* __restrict__ lift_pos, const float* __restrict__ lift_gamma,
    float* __restrict__ kb, float* __restrict__ vb, float* __restrict__ pi_out,
    int batch, int seq_len, int n_heads, int head_dim, int blk_sz)
{
    int nb = blockIdx.x;
    int h  = blockIdx.y;
    int b  = blockIdx.z;
    int d  = threadIdx.x; // 0..head_dim-1 (64)
    int n_blk = seq_len / blk_sz;
    int t0 = nb * blk_sz;
    float scale = rsqrtf((float)head_dim);
    float lw = lift_w[h * head_dim + d];
    float lg = lift_gamma[h * head_dim + d];

    __shared__ float s_scores[64];
    __shared__ float s_pi[64];

    // 1. Compute scores s[u] for u = 0..blk_sz-1
    float prev_k = 0.0f;
    for (int u = 0; u < blk_sz; ++u) {
        size_t s_idx = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * head_dim + d;
        float ku = k[s_idx];
        float ru = (u > 0) ? (ku - prev_k) : ku;
        prev_k = ku;
        float dot = block_reduce_sum(lw * ru);
        if (d == 0) s_scores[u] = dot * scale + lift_pos[u];
        __syncthreads();
    }

    // 2. Softmax over u = 0..blk_sz-1 (thread 0)
    if (d == 0) {
        float mx = -1e30f;
        for (int u = 0; u < blk_sz; ++u) mx = fmaxf(mx, s_scores[u]);
        float sm = 0.0f;
        for (int u = 0; u < blk_sz; ++u) {
            float e = __expf(s_scores[u] - mx);
            s_pi[u] = e;
            sm += e;
        }
        float inv_sm = (sm > 0.0f) ? (1.0f / sm) : (1.0f / (float)blk_sz);
        size_t pi_base = (((size_t)b * n_blk + nb) * n_heads + h) * blk_sz;
        for (int u = 0; u < blk_sz; ++u) {
            float p = s_pi[u] * inv_sm;
            s_pi[u] = p;
            pi_out[pi_base + u] = p;
        }
    }
    __syncthreads();

    // 3. Weighted Lifting Update: kb[d] = sum_u pi[u]*(k[u] + lg*r[u]), vb[d] = sum_u pi[u]*v[u]
    float acc_k = 0.0f, acc_v = 0.0f;
    prev_k = 0.0f;
    for (int u = 0; u < blk_sz; ++u) {
        size_t s_idx = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * head_dim + d;
        float ku = k[s_idx];
        float ru = (u > 0) ? (ku - prev_k) : ku;
        prev_k = ku;
        float p = s_pi[u];
        acc_k += p * (ku + lg * ru);
        acc_v += p * v[s_idx];
    }
    size_t b_idx = (((size_t)b * n_blk + nb) * n_heads + h) * head_dim + d;
    kb[b_idx] = acc_k;
    vb[b_idx] = acc_v;
}

__global__ void k_lifting_pool_kv_bwd_f32(
    const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ pi_in,
    const float* __restrict__ lift_w, const float* __restrict__ lift_gamma,
    const float* __restrict__ dkb, const float* __restrict__ dvb,
    float* __restrict__ dk, float* __restrict__ dv,
    float* __restrict__ d_lift_w, float* __restrict__ d_lift_pos, float* __restrict__ d_lift_gamma,
    int batch, int seq_len, int n_heads, int head_dim, int blk_sz)
{
    int nb = blockIdx.x;
    int h  = blockIdx.y;
    int b  = blockIdx.z;
    int d  = threadIdx.x; // 0..63
    int n_blk = seq_len / blk_sz;
    int t0 = nb * blk_sz;
    float scale = rsqrtf((float)head_dim);
    float lw = lift_w[h * head_dim + d];
    float lg = lift_gamma[h * head_dim + d];
    size_t b_idx = (((size_t)b * n_blk + nb) * n_heads + h) * head_dim + d;
    float dkbd = dkb[b_idx];
    float dvbd = dvb[b_idx];

    __shared__ float s_pi[64];
    __shared__ float s_dpi[64];
    __shared__ float s_ds[64];

    size_t pi_base = (((size_t)b * n_blk + nb) * n_heads + h) * blk_sz;
    if (d < blk_sz) s_pi[d] = pi_in[pi_base + d];
    __syncthreads();

    // 1. Compute dpi[u]
    float prev_k = 0.0f;
    for (int u = 0; u < blk_sz; ++u) {
        size_t s_idx = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * head_dim + d;
        float ku = k[s_idx];
        float ru = (u > 0) ? (ku - prev_k) : ku;
        prev_k = ku;
        float part = dkbd * (ku + lg * ru) + dvbd * v[s_idx];
        float tot = block_reduce_sum(part);
        if (d == 0) s_dpi[u] = tot;
        __syncthreads();
    }

    // 2. Softmax backward ds[u] = pi[u] * (dpi[u] - sum_m pi[m]*dpi[m])
    if (d == 0) {
        float dot_p = 0.0f;
        for (int u = 0; u < blk_sz; ++u) dot_p += s_pi[u] * s_dpi[u];
        for (int u = 0; u < blk_sz; ++u) {
            float ds = s_pi[u] * (s_dpi[u] - dot_p);
            s_ds[u] = ds;
            atomicAdd(&d_lift_pos[u], ds);
        }
    }
    __syncthreads();

    // 3. Accumulate d_lift_w, d_lift_gamma, dk, dv (reverse pass for exact dr[u+1]!)
    float dlw_acc = 0.0f, dlg_acc = 0.0f;
    float next_dr = 0.0f;
    for (int u = blk_sz - 1; u >= 0; --u) {
        size_t s_idx = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * head_dim + d;
        float ku = k[s_idx];
        float km1 = (u > 0) ? k[(((size_t)b * seq_len + (t0 + u - 1)) * n_heads + h) * head_dim + d] : 0.0f;
        float ru = (u > 0) ? (ku - km1) : ku;
        float p = s_pi[u];
        float ds = s_ds[u];

        dlw_acc += ds * scale * ru;
        dlg_acc += p * dkbd * ru;

        float dr_u = ds * scale * lw + p * lg * dkbd;
        dk[s_idx] += p * dkbd + dr_u - next_dr;
        dv[s_idx] += p * dvbd;
        next_dr = (u > 0) ? dr_u : 0.0f;
    }
    atomicAdd(&d_lift_w[h * head_dim + d], dlw_acc);
    atomicAdd(&d_lift_gamma[h * head_dim + d], dlg_acc);
}

void galois_cuda_lifting_landmark_attn_fwd_f32(
    const float* q, const float* k, const float* v,
    const float* lift_w, const float* lift_pos, const float* lift_gamma,
    float* kb, float* vb, float* pi_out, float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int blk_sz)
{
    int n_blk = seq_len / blk_sz;
    k_lifting_pool_kv_fwd_f32<<<dim3(n_blk, n_heads, batch), head_dim>>>(
        k, v, lift_w, lift_pos, lift_gamma, kb, vb, pi_out, batch, seq_len, n_heads, head_dim, blk_sz);

    if (!g_use_fast_gemm || n_blk > 128 || n_blk <= 0) {
        k_landmark_attn_fwd_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(q, kb, vb, out, lse, batch, seq_len, n_heads, head_dim, blk_sz);
        return;
    }
    int bh = batch * n_heads;
    size_t total_q = (size_t)bh * seq_len * head_dim;
    size_t total_b = (size_t)bh * n_blk * head_dim;
    size_t s_elems = (size_t)bh * seq_len * n_blk;
    __nv_bfloat16* q_bh  = ensure_buf(g_tc_q, g_tc_q_cap, total_q);
    __nv_bfloat16* kb_bh = ensure_buf(g_tc_k, g_tc_k_cap, total_b);
    __nv_bfloat16* vb_bh = ensure_buf(g_tc_v, g_tc_v_cap, total_b);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, s_elems);
    float* o_bh          = ensure_buf(g_tc_o, g_tc_o_cap, total_q);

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

void galois_cuda_lifting_landmark_attn_bwd_f32(
    const float* q, const float* k, const float* v, const float* kb, const float* vb, const float* pi_in,
    const float* lift_w, const float* lift_gamma,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk, float* dv,
    float* d_lift_w, float* d_lift_pos, float* d_lift_gamma,
    int batch, int seq_len, int n_heads, int head_dim, int blk_sz)
{
    int n_blk = seq_len / blk_sz;
    int bh = batch * n_heads;
    size_t total_q = (size_t)bh * seq_len * head_dim;
    size_t total_b = (size_t)bh * n_blk * head_dim;
    size_t s_elems = (size_t)bh * seq_len * n_blk;
    float* dkb = (float*)pool_alloc(total_b * sizeof(float));
    float* dvb = (float*)pool_alloc(total_b * sizeof(float));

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
    k_lifting_pool_kv_bwd_f32<<<dim3(n_blk, n_heads, batch), head_dim>>>(
        k, v, pi_in, lift_w, lift_gamma, dkb, dvb, dk, dv, d_lift_w, d_lift_pos, d_lift_gamma,
        batch, seq_len, n_heads, head_dim, blk_sz);
    pool_free(dkb);
    pool_free(dvb);
}


} // extern "C"
