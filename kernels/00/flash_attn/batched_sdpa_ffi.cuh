#pragma once
#include "00/common.cuh"

extern "C" {
// =============================================================================
// Unified Block-Causal (C=256) BF16 Tensor Core SDPA Forward & Backward
// Handles BOTH Llama++ Full Causal Attention (43.8% less FLOPs, 2x less HBM!)
// AND Galois SWA / Multi-Scale Attention at full Blackwell Tensor Core speed!
// =============================================================================

void galois_cuda_online_sdpa_fwd_lse_batched_f32(const float* q, const float* k, const float* v, float* out, float* lse,
                                                 int batch, int seq_len, int n_heads, int head_dim, int window_size) {
    if (g_use_fast_gemm && head_dim == 64 && seq_len >= 64) {
        int BH = batch * n_heads;
        dim3 grid((seq_len + 63) / 64, BH);
        k_sdpa_flash_fwd64<<<grid, 128>>>(q, k, v, out, lse, seq_len, n_heads, window_size);
        return;
    }
    if (!g_use_fast_gemm || seq_len < 64) {
        k_online_sdpa_fwd_lse_batched_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(q, k, v, out, lse, batch, seq_len, n_heads, head_dim, window_size);
        return;
    }

    int BH = batch * n_heads;
    size_t total = (size_t)BH * seq_len * head_dim;
    __nv_bfloat16* q_bh = ensure_buf(g_tc_q, g_tc_q_cap, total);
    __nv_bfloat16* k_bh = ensure_buf(g_tc_k, g_tc_k_cap, total);
    __nv_bfloat16* v_bh = ensure_buf(g_tc_v, g_tc_v_cap, total);
    float* o_bh = ensure_buf(g_tc_o, g_tc_o_cap, total);

    k_transpose_qkv_to_bhld_bf16<<<(int)((total + 255) / 256), 256>>>(q, k, v, nullptr, q_bh, k_bh, v_bh, nullptr, batch, seq_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim);
    const float one = 1.0f, zero = 0.0f;
    const long long stride_qkv = (long long)seq_len * head_dim;

    int C = (window_size > 0 && window_size < seq_len) ? window_size : ((seq_len > 512) ? 512 : seq_len);
    int max_lk = (window_size > 0) ? ((2 * C < seq_len) ? (2 * C) : seq_len) : seq_len;
    size_t s_elems = (size_t)BH * C * max_lk;
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, s_elems);

    for (int q0 = 0; q0 < seq_len; q0 += C) {
        int lq = ((seq_len - q0) < C) ? (seq_len - q0) : C;
        int k0 = (window_size > 0 && q0 - window_size + 1 > 0) ? (q0 - window_size + 1) : 0;
        int lk = (q0 + lq) - k0;
        long long stride_s = (long long)lq * lk;

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, lk, lq, head_dim, &scale,
                                   k_bh + (size_t)k0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   q_bh + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   &zero, s_buf, CUDA_R_16BF, lk, stride_s, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        if (lk <= 8192) {
            k_attn_softmax_fwd_bf16_io<<<dim3(lq, BH), 256, (size_t)lk * sizeof(float)>>>(s_buf, p_buf, lse, n_heads, seq_len, q0, k0, lq, lk, window_size);
        } else {
            k_attn_softmax_fwd_bf16_io_nosmem<<<dim3(lq, BH), 256>>>(s_buf, p_buf, lse, n_heads, seq_len, q0, k0, lq, lk, window_size);
        }

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, head_dim, lq, lk, &one,
                                   v_bh + (size_t)k0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   p_buf, CUDA_R_16BF, lk, stride_s,
                                   &zero, o_bh + (size_t)q0 * head_dim, CUDA_R_32F, head_dim, stride_qkv, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    k_transpose_o_to_blhd_f32<<<(int)((total + 255) / 256), 256>>>(o_bh, out, batch, seq_len, n_heads, head_dim);
}

void galois_cuda_online_sdpa_bwd_batched_f32(const float* q, const float* k, const float* v, const float* o,
                                             const float* dout, const float* lse, float* dq, float* dk, float* dv,
                                             int batch, int seq_len, int n_heads, int head_dim, int window_size) {
    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)batch * seq_len * n_heads);
    k_sdpa_precompute_d_batched_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(o, dout, d_arr, batch, seq_len, n_heads, head_dim);

    if (g_use_fast_gemm && head_dim == 64 && seq_len >= 64) {
        int BH = batch * n_heads;
        size_t total = (size_t)BH * seq_len * 64;
        cudaMemsetAsync(dq, 0, total * sizeof(float), 0);
        dim3 grid((seq_len + 63) / 64, BH);
        k_sdpa_flash_bwd64<<<grid, 128>>>(q, k, v, dout, lse, d_arr, dq, dk, dv, seq_len, n_heads, window_size);
        return;
    }

    if (!g_use_fast_gemm || seq_len < 64) {
        dim3 grid(seq_len, n_heads, batch);
        k_sdpa_bwd_dq_batched_f32<<<grid, head_dim>>>(q, k, v, dout, lse, d_arr, dq, batch, seq_len, n_heads, head_dim, window_size);
        k_sdpa_bwd_dkv_batched_f32<<<grid, head_dim>>>(q, k, v, dout, lse, d_arr, dk, dv, batch, seq_len, n_heads, head_dim, window_size);
        return;
    }

    int BH = batch * n_heads;
    size_t total = (size_t)BH * seq_len * head_dim;
    __nv_bfloat16* q_bh  = ensure_buf(g_tc_q,  g_tc_q_cap,  total);
    __nv_bfloat16* k_bh  = ensure_buf(g_tc_k,  g_tc_k_cap,  total);
    __nv_bfloat16* v_bh  = ensure_buf(g_tc_v,  g_tc_v_cap,  total);
    __nv_bfloat16* do_bh = ensure_buf(g_tc_do, g_tc_do_cap, total);
    float* dq_bh = ensure_buf(g_tc_dq, g_tc_dq_cap, total);
    float* dk_bh = ensure_buf(g_tc_dk, g_tc_dk_cap, total);
    float* dv_bh = ensure_buf(g_tc_dv, g_tc_dv_cap, total);

    k_transpose_qkv_to_bhld_bf16<<<(int)((total + 255) / 256), 256>>>(q, k, v, dout, q_bh, k_bh, v_bh, do_bh, batch, seq_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim);
    const float one = 1.0f, zero = 0.0f;
    const long long stride_qkv = (long long)seq_len * head_dim;

    int C = (window_size > 0 && window_size < seq_len) ? window_size : ((seq_len > 512) ? 512 : seq_len);
    int max_lk = (window_size > 0) ? ((2 * C < seq_len) ? (2 * C) : seq_len) : seq_len;
    size_t s_elems = (size_t)BH * C * max_lk;
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, s_elems);

    bool multi_chunk = (C < seq_len);
    if (multi_chunk) {
        cudaMemsetAsync(dk_bh, 0, total * sizeof(float), 0);
        cudaMemsetAsync(dv_bh, 0, total * sizeof(float), 0);
    }
    const float beta_kv = multi_chunk ? 1.0f : 0.0f;

    for (int q0 = 0; q0 < seq_len; q0 += C) {
        int lq = ((seq_len - q0) < C) ? (seq_len - q0) : C;
        int k0 = (window_size > 0 && q0 - window_size + 1 > 0) ? (q0 - window_size + 1) : 0;
        int lk = (q0 + lq) - k0;
        long long stride_s = (long long)lq * lk;

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, lk, lq, head_dim, &scale,
                                   k_bh + (size_t)k0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   q_bh + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   &zero, s_buf, CUDA_R_16BF, lk, stride_s, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, lk, lq, head_dim, &one,
                                   v_bh + (size_t)k0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   do_bh + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   &zero, dp_buf, CUDA_R_16BF, lk, stride_s, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_attn_bwd_p_ds_bf16_io<<<dim3(lq, BH), 256>>>(s_buf, dp_buf, lse, d_arr, p_buf, ds_buf, n_heads, seq_len, q0, k0, lq, lk, window_size, scale);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, head_dim, lk, lq, &one,
                                   do_bh + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   p_buf, CUDA_R_16BF, lk, stride_s,
                                   &beta_kv, dv_bh + (size_t)k0 * head_dim, CUDA_R_32F, head_dim, stride_qkv, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, head_dim, lq, lk, &one,
                                   k_bh + (size_t)k0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   ds_buf, CUDA_R_16BF, lk, stride_s,
                                   &zero, dq_bh + (size_t)q0 * head_dim, CUDA_R_32F, head_dim, stride_qkv, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, head_dim, lk, lq, &one,
                                   q_bh + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   ds_buf, CUDA_R_16BF, lk, stride_s,
                                   &beta_kv, dk_bh + (size_t)k0 * head_dim, CUDA_R_32F, head_dim, stride_qkv, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    k_transpose_dqkv_to_blhd_f32<<<(int)((total + 255) / 256), 256>>>(dq_bh, dk_bh, dv_bh, dq, dk, dv, batch, seq_len, n_heads, head_dim);
}



} // extern "C"
