#pragma once
#include "00/common.cuh"

extern "C" {

void galois_cuda_embed_fwd_f32(const float* table, const int* tokens_host, float* out, int n_tokens, int dim) {
    if (n_tokens <= 0 || dim <= 0) return;
    size_t total = (size_t)n_tokens * dim;
    if (n_tokens <= 16) {
        IdxPack16 pack = {};
        for (int i = 0; i < n_tokens; ++i) pack.idx[i] = tokens_host[i];
        k_gather_rows_pack16_f32<<<(int)((total + 255) / 256), 256>>>(table, out, pack, n_tokens, dim);
        return;
    }
    size_t nb = (size_t)n_tokens * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, tokens_host, nb);
    size_t cap_req = ((size_t)n_tokens > 65536ULL) ? (size_t)n_tokens : 65536ULL;
    int* d_tok = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_tok, hp, nb, cudaMemcpyHostToDevice, 0);
    k_embed_fwd_f32<<<(int)((total + 255) / 256), 256>>>(table, d_tok, out, n_tokens, dim);
}

void galois_cuda_embed_bwd_f32(const float* dout, const int* tokens_host, float* dtable, int n_tokens, int dim) {
    if (n_tokens <= 0 || dim <= 0) return;
    size_t nb = (size_t)n_tokens * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, tokens_host, nb);
    size_t cap_req = ((size_t)n_tokens > 65536ULL) ? (size_t)n_tokens : 65536ULL;
    int* d_tok = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_tok, hp, nb, cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_tokens * dim;
    k_embed_bwd_f32<<<(int)((total + 255) / 256), 256>>>(dout, d_tok, dtable, n_tokens, dim);
}


static inline bool should_use_bf16_linear_fwd(int M, int K, int N) {
    if (!g_use_fast_gemm) return false;
    if ((size_t)M * (size_t)K * (size_t)N >= 4000000ULL) return true;
    return (K >= 128 && N >= 64 && ((K & 7) == 0) && ((N & 7) == 0) && (size_t)K * (size_t)N >= 16384ULL);
}

void galois_cuda_linear_f32(const float* A, const float* B, float* C, int M, int K, int N) {
    const float alpha = 1.0f, beta = 0.0f;
    if (should_use_bf16_linear_fwd(M, K, N)) {
        __nv_bfloat16* bf_b = get_or_cast_w_bf16(B, (size_t)N * K);
        if (M >= 1 && M <= 8 && (K & 7) == 0 && (((uintptr_t)bf_b & 15ULL) == 0)) {
            int grid = (N + 3) / 4;
            switch (M) {
                case 1: k_linear_bf16w_small_m<1><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 2: k_linear_bf16w_small_m<2><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 3: k_linear_bf16w_small_m<3><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 4: k_linear_bf16w_small_m<4><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 5: k_linear_bf16w_small_m<5><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 6: k_linear_bf16w_small_m<6><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 7: k_linear_bf16w_small_m<7><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 8: k_linear_bf16w_small_m<8><<<grid, 128>>>(A, bf_b, C, K, N); return;
            }
        }
        __nv_bfloat16* bf_a = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * K);
        cast_f32_to_bf16(A, bf_a, (size_t)M * K);
        cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     bf_b, CUDA_R_16BF, K, bf_a, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        cublasSgemm(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, K, A, K, &beta, C, N);
    }
}

static inline bool should_use_bf16_linear_bwd(int M, int K, int N) {
    if (!g_use_fast_gemm) return false;
    if ((size_t)M * (size_t)K * (size_t)N >= 4000000ULL) return true;
    return (M >= 16 && K >= 64 && N >= 64 && ((K & 7) == 0) && ((N & 7) == 0) && (size_t)M * (size_t)K * (size_t)N >= 524288ULL);
}

void galois_cuda_linear_bwd_accum_f32(
    const float* dy, const float* x, const float* w,
    float* dx, float* dw, int M, int K, int N, float dx_beta)
{
    const float alpha = 1.0f, beta1 = 1.0f;
    if (should_use_bf16_linear_bwd(M, K, N)) {
        __nv_bfloat16* bf_dy = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * N);
        cast_f32_to_bf16(dy, bf_dy, (size_t)M * N);

        if (dx != nullptr) {
            __nv_bfloat16* bf_w = get_or_cast_w_bf16(w, (size_t)N * K);
            cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha,
                         bf_w, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &dx_beta,
                         dx, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        if (dw != nullptr) {
            __nv_bfloat16* bf_x = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)M * K);
            cast_f32_to_bf16(x, bf_x, (size_t)M * K);
            cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha,
                         bf_x, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &beta1,
                         dw, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    } else {
        if (dx != nullptr) {
            cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, w, K, dy, N, &dx_beta, dx, K);
        }
        if (dw != nullptr) {
            cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha, x, K, dy, N, &beta1, dw, K);
        }
    }
}

void galois_cuda_linear_bwd_f32(const float* dy, const float* x, const float* w, float* dx, float* dw, int M, int K, int N) {
    galois_cuda_linear_bwd_accum_f32(dy, x, w, dx, dw, M, K, N, 0.0f);
}

void galois_cuda_linear_bwd_x_bf16(const float* dy, const void* x_bf16, const float* w, float* dx, float* dw, int M, int K, int N) {
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    __nv_bfloat16* bf_dy = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * N);
    cast_f32_to_bf16(dy, bf_dy, (size_t)M * N);

    __nv_bfloat16* bf_w = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)N * K);
    cast_f32_to_bf16(w, bf_w, (size_t)N * K);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha,
                 bf_w, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &beta0,
                 dx, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha,
                 (const __nv_bfloat16*)x_bf16, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &beta1,
                 dw, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

int galois_cuda_is_fast_gemm() {
    return g_use_fast_gemm;
}

static __nv_bfloat16* g_ffn_du_bf16 = nullptr; static size_t g_ffn_du_bf16_cap = 0;

__global__ void k_relu2_bf16_vec2(const __nv_bfloat162* __restrict__ src, __nv_bfloat162* __restrict__ dst, size_t n2) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        float2 v = __bfloat1622float2(src[idx]);
        float a = (v.x > 0.0f) ? (v.x * v.x) : 0.0f;
        float b = (v.y > 0.0f) ? (v.y * v.y) : 0.0f;
        dst[idx] = __floats2bfloat162_rn(a, b);
    }
}

__global__ void k_relu2_fwd_bwd_bf16_vec2(const __nv_bfloat162* __restrict__ u,
                                          __nv_bfloat162* __restrict__ dact_to_act,
                                          __nv_bfloat162* __restrict__ du, size_t n2) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        float2 uv = __bfloat1622float2(u[idx]);
        float2 dv = __bfloat1622float2(dact_to_act[idx]);
        float ax  = (uv.x > 0.0f) ? (uv.x * uv.x) : 0.0f;
        float ay  = (uv.y > 0.0f) ? (uv.y * uv.y) : 0.0f;
        float dux = (uv.x > 0.0f) ? (2.0f * uv.x * dv.x) : 0.0f;
        float duy = (uv.y > 0.0f) ? (2.0f * uv.y * dv.y) : 0.0f;
        dact_to_act[idx] = __floats2bfloat162_rn(ax, ay);
        du[idx]          = __floats2bfloat162_rn(dux, duy);
    }
}

void galois_cuda_ffn_relu2_fwd_bf16(const float* h2, const float* w1, const float* w2,
                                    float* x2_inout, void* u_bf16_out, int rows, int d, int w) {
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    __nv_bfloat16* bf_w1 = get_or_cast_w_bf16(w1, (size_t)w * d);
    __nv_bfloat16* bf_h2 = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)rows * d);
    cast_f32_to_bf16(h2, bf_h2, (size_t)rows * d);

    // u_bf16 = h2 @ w1^T (writes 2x less HBM directly in BF16!)
    cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, w, rows, d, &alpha,
                 bf_w1, CUDA_R_16BF, d, bf_h2, CUDA_R_16BF, d, &beta0,
                 u_bf16_out, CUDA_R_16BF, w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // act_bf16 = relu(u_bf16)^2
    size_t n2 = ((size_t)rows * w) >> 1;
    __nv_bfloat16* act_bf16 = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)rows * w);
    k_relu2_bf16_vec2<<<(int)((n2 + 255) / 256), 256>>>(
        (const __nv_bfloat162*)u_bf16_out, (__nv_bfloat162*)act_bf16, n2);

    // x2_inout += act_bf16 @ w2^T (fused residual add via beta=1.0!)
    __nv_bfloat16* bf_w2 = get_or_cast_w_bf16(w2, (size_t)d * w);
    cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, d, rows, w, &alpha,
                 bf_w2, CUDA_R_16BF, w, act_bf16, CUDA_R_16BF, w, &beta1,
                 x2_inout, CUDA_R_32F, d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void galois_cuda_ffn_relu2_bwd_bf16(const float* dx2, const float* h2, const void* u_bf16,
                                    const float* w1, const float* w2, float* dh2_out,
                                    float* gw1, float* gw2, int rows, int d, int w) {
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    __nv_bfloat16* bf_dx2 = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)rows * d);
    cast_f32_to_bf16(dx2, bf_dx2, (size_t)rows * d);

    __nv_bfloat16* bf_w2 = get_or_cast_w_bf16(w2, (size_t)d * w);
    __nv_bfloat16* dact_bf16 = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)rows * w);

    // dact_bf16 = dx2 @ w2 (writes BF16 directly!)
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, w, rows, d, &alpha,
                 bf_w2, CUDA_R_16BF, w, bf_dx2, CUDA_R_16BF, d, &beta0,
                 dact_bf16, CUDA_R_16BF, w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // Single-pass fused kernel: overwrite dact_bf16 -> act_bf16 AND produce du_bf16
    __nv_bfloat16* du_bf16 = ensure_buf(g_ffn_du_bf16, g_ffn_du_bf16_cap, (size_t)rows * w);
    size_t n2 = ((size_t)rows * w) >> 1;
    k_relu2_fwd_bwd_bf16_vec2<<<(int)((n2 + 255) / 256), 256>>>(
        (const __nv_bfloat162*)u_bf16, (__nv_bfloat162*)dact_bf16, (__nv_bfloat162*)du_bf16, n2);

    // gw2 += act_bf16^T @ dx2
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, w, d, rows, &alpha,
                 dact_bf16, CUDA_R_16BF, w, bf_dx2, CUDA_R_16BF, d, &beta1,
                 gw2, CUDA_R_32F, w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // dh2_out = du_bf16 @ w1
    __nv_bfloat16* bf_w1 = get_or_cast_w_bf16(w1, (size_t)w * d);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, d, rows, w, &alpha,
                 bf_w1, CUDA_R_16BF, d, du_bf16, CUDA_R_16BF, w, &beta0,
                 dh2_out, CUDA_R_32F, d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // gw1 += h2^T @ du_bf16
    cast_f32_to_bf16(h2, bf_dx2, (size_t)rows * d);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, d, w, rows, &alpha,
                 bf_dx2, CUDA_R_16BF, d, du_bf16, CUDA_R_16BF, w, &beta1,
                 gw1, CUDA_R_32F, d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

// Step-level cached w_emb (cast ONCE per optimizer step; invalidated automatically by galois_cuda_adamw_f32!)
void galois_cuda_lm_head_ce_bwd_f32(const float* h_f, const float* w_emb, const int* targets_host,
                                    float* dh_f, float* g_emb, int total_rows, int dim, int vocab, float loss_scale, float grad_mult) {
    if (g_loss_dev == nullptr) cudaMalloc(&g_loss_dev, sizeof(float));
    int max_cr = (vocab <= 32768) ? 1024 : 512;
    int chunk_rows = (total_rows < max_cr) ? total_rows : max_cr;
    float* logits_chunk = (float*)pool_alloc((size_t)chunk_rows * vocab * sizeof(float));
    int* d_tgt = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)chunk_rows);

    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    const float grad_scale = grad_mult / (float)total_rows;
    const float lscale = loss_scale / (float)total_rows;
    bool use_bf16 = g_use_fast_gemm && ((size_t)chunk_rows * dim * vocab >= 4000000ULL);

    __nv_bfloat16* bf_w = nullptr;
    if (use_bf16) {
        bf_w = get_or_cast_w_bf16(w_emb, (size_t)vocab * dim);
    }

    for (int start = 0; start < total_rows; start += chunk_rows) {
        int cur = ((total_rows - start) < chunk_rows) ? (total_rows - start) : chunk_rows;
        const float* h_ptr = h_f + (size_t)start * dim;
        float* dh_ptr = dh_f + (size_t)start * dim;

        if (use_bf16) {
            __nv_bfloat16* bf_h  = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)cur * dim);
            __nv_bfloat16* bf_dl = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)cur * vocab);
            cast_f32_to_bf16(h_ptr, bf_h, (size_t)cur * dim);

            cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, vocab, cur, dim, &alpha,
                         bf_w, CUDA_R_16BF, dim, bf_h, CUDA_R_16BF, dim, &beta0,
                         logits_chunk, CUDA_R_32F, vocab, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cudaMemcpyAsync(d_tgt, targets_host + start, (size_t)cur * sizeof(int), cudaMemcpyHostToDevice, 0);
            k_cross_entropy_inplace_f32<<<cur, 512>>>(logits_chunk, d_tgt, g_loss_dev, cur, vocab, grad_scale, lscale);

            cast_f32_to_bf16(logits_chunk, bf_dl, (size_t)cur * vocab);

            cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, dim, cur, vocab, &alpha,
                         bf_w, CUDA_R_16BF, dim, bf_dl, CUDA_R_16BF, vocab, &beta0,
                         dh_ptr, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, dim, vocab, cur, &alpha,
                         bf_h, CUDA_R_16BF, dim, bf_dl, CUDA_R_16BF, vocab, &beta1,
                         g_emb, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            cublasSgemm(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, vocab, cur, dim, &alpha, w_emb, dim, h_ptr, dim, &beta0, logits_chunk, vocab);
            cudaMemcpyAsync(d_tgt, targets_host + start, (size_t)cur * sizeof(int), cudaMemcpyHostToDevice, 0);
            k_cross_entropy_inplace_f32<<<cur, 512>>>(logits_chunk, d_tgt, g_loss_dev, cur, vocab, grad_scale, lscale);
            cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, dim, cur, vocab, &alpha, w_emb, dim, logits_chunk, vocab, &beta0, dh_ptr, dim);
            cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, dim, vocab, cur, &alpha, h_ptr, dim, logits_chunk, vocab, &beta1, g_emb, dim);
        }
    }
    pool_free(logits_chunk);
}

void galois_cuda_rmsnorm_f32(const float* x, const float* w, float* out, int rows, int dim, float eps) {
    k_rmsnorm_f32<<<rows, (dim < 256) ? 64 : 256>>>(x, w, out, rows, dim, eps);
}

void galois_cuda_rmsnorm_bwd_f32(const float* x, const float* w, const float* dy, float* dx, float* dw, int rows, int dim, float eps) {
    if (dim == 64 && rows >= 128) {
        int nb = (rows + 3) / 4;
        if (nb > 144) nb = 144;
        k_rmsnorm_bwd_fused_d64<<<nb, 128>>>(x, w, dy, dx, dw, rows, eps);
        return;
    }
    if (dim <= 4096 && rows >= 64) {
        int nb = rows;
        if (nb > 144) nb = 144;
        if (dim <= 1024) {
            k_rmsnorm_bwd_fused_blk<4><<<nb, 256>>>(x, w, dy, dx, dw, rows, dim, eps);
        } else if (dim <= 2048) {
            k_rmsnorm_bwd_fused_blk<8><<<nb, 256>>>(x, w, dy, dx, dw, rows, dim, eps);
        } else {
            k_rmsnorm_bwd_fused_blk<16><<<nb, 256>>>(x, w, dy, dx, dw, rows, dim, eps);
        }
        return;
    }
    float* inv_buf = ensure_buf(g_rms_inv_buf, g_rms_inv_cap, (size_t)rows);
    k_rmsnorm_bwd_dx_f32<<<rows, (dim < 256) ? 64 : 256>>>(x, w, dy, dx, inv_buf, rows, dim, eps);
    int n_chunks = (rows >= 4096) ? 16 : ((rows >= 512) ? 4 : 1);
    k_rmsnorm_bwd_dw_f32<<<dim3(dim, n_chunks), 256>>>(x, dy, inv_buf, dw, rows, dim, n_chunks);
}

void galois_cuda_rope_batched_f32(float* x, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, batch, seq_len, n_heads, head_dim, offset, rope_base);
}

void galois_cuda_rope_bwd_batched_f32(float* dx, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_bwd_batched_f32<<<(int)((total + 255) / 256), 256>>>(dx, batch, seq_len, n_heads, head_dim, offset, rope_base);
}

void galois_cuda_rope_qk_batched_f32(float* q, float* k, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_qk_batched_f32<<<(int)((total + 255) / 256), 256>>>(q, k, batch, seq_len, n_heads, head_dim, offset, rope_base);
}

void galois_cuda_rope_qk_bwd_batched_f32(float* dq, float* dk, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_qk_bwd_batched_f32<<<(int)((total + 255) / 256), 256>>>(dq, dk, batch, seq_len, n_heads, head_dim, offset, rope_base);
}

void galois_cuda_rope_qk_yarn_batched_f32(float* q, float* k, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base, float scale, int orig_max_pos) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_qk_yarn_batched_f32<<<(int)((total + 255) / 256), 256>>>(q, k, batch, seq_len, n_heads, head_dim, offset, rope_base, scale, orig_max_pos);
}

void galois_cuda_rope_qk_yarn_bwd_batched_f32(float* dq, float* dk, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base, float scale, int orig_max_pos) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_qk_yarn_bwd_batched_f32<<<(int)((total + 255) / 256), 256>>>(dq, dk, batch, seq_len, n_heads, head_dim, offset, rope_base, scale, orig_max_pos);
}

void galois_cuda_swiglu_f32(const float* ab, float* out, int rows, int hidden) {
    if ((hidden & 3) == 0 && (((uintptr_t)ab & 15ULL) == 0) && (((uintptr_t)out & 15ULL) == 0)) {
        int h4 = hidden >> 2;
        size_t total = (size_t)rows * h4;
        k_swiglu_vec4_f32<<<(int)((total + 255) / 256), 256>>>(ab, out, rows, h4);
    } else {
        size_t total = (size_t)rows * hidden;
        k_swiglu_f32<<<(int)((total + 255) / 256), 256>>>(ab, out, rows, hidden);
    }
}

void galois_cuda_swiglu_bwd_f32(const float* ab, const float* dout, float* dab, int rows, int hidden) {
    if ((hidden & 3) == 0 && (((uintptr_t)ab & 15ULL) == 0) && (((uintptr_t)dout & 15ULL) == 0) && (((uintptr_t)dab & 15ULL) == 0)) {
        int h4 = hidden >> 2;
        size_t total = (size_t)rows * h4;
        k_swiglu_bwd_vec4_f32<<<(int)((total + 255) / 256), 256>>>(ab, dout, dab, rows, h4);
    } else {
        size_t total = (size_t)rows * hidden;
        k_swiglu_bwd_f32<<<(int)((total + 255) / 256), 256>>>(ab, dout, dab, rows, hidden);
    }
}

void galois_cuda_silu_inplace_f32(float* x, size_t n) {
    k_silu_inplace_f32<<<(int)((n + 255) / 256), 256>>>(x, n);
}

void galois_cuda_silu_bwd_f32(const float* x, const float* dout, float* dx, size_t n) {
    k_silu_bwd_f32<<<(int)((n + 255) / 256), 256>>>(x, dout, dx, n);
}


void galois_cuda_conv5_prefill_batched_f32(const float* x, const float* w, const float* scale, float* out,
                                           float* conv_buf, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * seq_len * dim;
    k_causal_conv5_prefill_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, w, scale, out, conv_buf, batch, seq_len, dim);
}

void galois_cuda_conv5_step_f32(const float* x_t, const float* w, const float* scale, float* conv_buf, float* out, int dim) {
    k_causal_conv5_step_f32<<<(dim + 255) / 256, 256>>>(x_t, w, scale, conv_buf, out, dim);
}

void galois_cuda_conv5_bwd_batched_f32(const float* x, const float* w, const float* scale, const float* dy,
                                       float* dx, float* dw, float* dscale, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * seq_len * dim;
    k_conv5_bwd_dx_batched_f32<<<(int)((total + 255) / 256), 256>>>(w, scale, dy, dx, batch, seq_len, dim);
    k_conv5_bwd_dw_batched_f32<<<dim3(dim, batch), 128>>>(x, w, scale, dy, dw, dscale, batch, seq_len, dim);
}

void galois_cuda_split_even_odd_batched_f32(const float* x, float* xe, float* xo, int batch, int seq_len, int n_pairs, int dim) {
    size_t total = (size_t)batch * n_pairs * dim;
    k_split_even_odd_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, xe, xo, batch, seq_len, n_pairs, dim);
}

void galois_cuda_interleave_lifting_batched_f32(const float* xe, const float* xo_out, const float* dc,
                                                const float* eg, const float* eb, const float* ob,
                                                float* out, int batch, int seq_len, int n_pairs, int dim) {
    size_t total = (size_t)batch * n_pairs * dim;
    k_interleave_lifting_batched_f32<<<(int)((total + 255) / 256), 256>>>(xe, xo_out, dc, eg, eb, ob, out, batch, seq_len, n_pairs, dim);
}

void galois_cuda_interleave_bwd_batched_f32(const float* dout, const float* dc, const float* eg,
                                            float* dxe, float* dxo, float* ddc, float* deg, float* deb, float* dob,
                                            int batch, int seq_len, int n_pairs, int dim) {
    size_t total = (size_t)batch * n_pairs * dim;
    k_interleave_bwd_dx_batched_f32<<<(int)((total + 255) / 256), 256>>>(dout, eg, dxe, dxo, ddc, batch, seq_len, n_pairs, dim);
    k_interleave_bwd_param_batched_f32<<<dim3(dim, batch), 128>>>(dout, dc, deg, deb, dob, batch, seq_len, n_pairs, dim);
}

void galois_cuda_merge_even_odd_batched_f32(const float* xe, const float* xo, float* out, int batch, int seq_len, int n_pairs, int dim) {
    size_t total = (size_t)batch * n_pairs * dim;
    k_merge_even_odd_batched_f32<<<(int)((total + 255) / 256), 256>>>(xe, xo, out, batch, seq_len, n_pairs, dim);
}

void galois_cuda_axpy_f32(const float* a, const float* b, float* out, float alpha, size_t n) {
    if ((n & 3ULL) == 0 && (((uintptr_t)a & 15ULL) == 0) && (((uintptr_t)b & 15ULL) == 0) && (((uintptr_t)out & 15ULL) == 0)) {
        size_t n4 = n >> 2;
        k_axpy_f32_vec4<<<(int)((n4 + 255) / 256), 256>>>(reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b), reinterpret_cast<float4*>(out), alpha, n4);
    } else {
        k_axpy_f32<<<(int)((n + 255) / 256), 256>>>(a, b, out, alpha, n);
    }
}

void galois_cuda_scaled_diff_f32(const float* a, const float* b, const float* s, float* out, int rows, int dim) {
    size_t total = (size_t)rows * dim;
    k_scaled_diff_f32<<<(int)((total + 255) / 256), 256>>>(a, b, s, out, rows, dim);
}

void galois_cuda_scaled_diff_bwd_f32(const float* a, const float* b, const float* scale, const float* dout,
                                     float* da, float* dscale, int rows, int dim) {
    if (dim <= 1024 && rows >= 64) {
        int nb = rows;
        if (nb > 144) nb = 144;
        k_scaled_diff_bwd_fused_f32<<<nb, 256>>>(a, b, scale, dout, da, dscale, rows, dim);
        return;
    }
    size_t total = (size_t)rows * dim;
    k_scaled_diff_bwd_da_f32<<<(int)((total + 255) / 256), 256>>>(scale, dout, da, rows, dim);
    k_scaled_diff_bwd_s_f32<<<dim, 256>>>(a, b, dout, dscale, rows, dim);
}

void galois_cuda_even_inject_f32(const float* x, const float* dc, const float* g, const float* b, float* out, int dim) {
    k_even_inject_f32<<<(dim + 255) / 256, 256>>>(x, dc, g, b, out, dim);
}

void galois_cuda_add_bias_f32(const float* x, const float* b, float* out, int dim) {
    k_add_bias_f32<<<(dim + 255) / 256, 256>>>(x, b, out, dim);
}

void galois_cuda_qkv_split_f32(const float* qkv, float* q, float* k, float* v, int rows, int dim) {
    size_t total = (size_t)rows * dim;
    k_qkv_split_f32<<<(int)((total + 255) / 256), 256>>>(qkv, q, k, v, rows, dim);
}

void galois_cuda_qkv_merge_f32(const float* dq, const float* dk, const float* dv, float* dqkv, int rows, int dim) {
    size_t total = (size_t)rows * dim;
    k_qkv_merge_f32<<<(int)((total + 255) / 256), 256>>>(dq, dk, dv, dqkv, rows, dim);
}

void galois_cuda_loss_reset() {
    if (g_loss_dev == nullptr) cudaMalloc(&g_loss_dev, sizeof(float));
    cudaMemsetAsync(g_loss_dev, 0, sizeof(float), 0);
}

void galois_cuda_cross_entropy_inplace_f32(float* logits_inout, const int* targets_host, int rows, int vocab, float inv_total_rows) {
    int* d_tok = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)rows);
    if (g_loss_dev == nullptr) cudaMalloc(&g_loss_dev, sizeof(float));
    cudaMemcpyAsync(d_tok, targets_host, (size_t)rows * sizeof(int), cudaMemcpyHostToDevice, 0);
    k_cross_entropy_inplace_f32<<<rows, 512>>>(logits_inout, d_tok, g_loss_dev, rows, vocab, inv_total_rows, inv_total_rows);
}

float galois_cuda_loss_read() {
    float h_loss = 0.0f;
    if (g_loss_dev != nullptr) {
        cudaMemcpy(&h_loss, g_loss_dev, sizeof(float), cudaMemcpyDeviceToHost);
    }
    return h_loss;
}

void galois_cuda_head_gate_fwd_f32(const float* x, const float* gate_logits, float* out, int rows, int n_heads, int head_dim) {
    size_t total = (size_t)rows * n_heads * head_dim;
    k_head_gate_fwd_f32<<<(int)((total + 255) / 256), 256>>>(x, gate_logits, out, rows, n_heads, head_dim);
}

void galois_cuda_head_gate_bwd_f32(const float* x, const float* gate_logits, const float* dout, float* dx, float* dgate, int rows, int n_heads, int head_dim) {
    k_head_gate_bwd_f32<<<dim3(rows, n_heads), head_dim>>>(x, gate_logits, dout, dx, dgate, rows, n_heads, head_dim);
}

void galois_cuda_prepend_token_batched_f32(const float* x, const float* init_tok, float* out, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * (seq_len + 1) * dim;
    k_prepend_token_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, init_tok, out, batch, seq_len, dim);
}

void galois_cuda_slice_drop_first_batched_f32(const float* x, float* out, float* d_init_opt, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * seq_len * dim;
    size_t launch = (total > (size_t)dim) ? total : (size_t)dim;
    k_slice_drop_first_batched_f32<<<(int)((launch + 255) / 256), 256>>>(x, out, d_init_opt, batch, seq_len, dim);
}

void galois_cuda_prepend_zero_batched_f32(const float* x, float* out, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * (seq_len + 1) * dim;
    k_prepend_zero_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, out, batch, seq_len, dim);
}

void galois_cuda_norm_sq_reset() {
    if (g_norm_sq_dev == nullptr) cudaMalloc(&g_norm_sq_dev, sizeof(float));
    cudaMemsetAsync(g_norm_sq_dev, 0, sizeof(float), 0);
}

void galois_cuda_norm_sq_accum(const float* g, int n) {
    if (g_norm_sq_dev == nullptr) cudaMalloc(&g_norm_sq_dev, sizeof(float));
    int blocks = (n + 255) / 256;
    if (blocks > 256) blocks = 256;
    k_grad_sq_norm_f32<<<blocks, 256>>>(g, g_norm_sq_dev, n);
}

float galois_cuda_norm_sq_read() {
    float h_sq = 0.0f;
    if (g_norm_sq_dev != nullptr) {
        cudaMemcpy(&h_sq, g_norm_sq_dev, sizeof(float), cudaMemcpyDeviceToHost);
    }
    return h_sq;
}

void galois_cuda_adamw_f32(float* p, const float* g, float* m, float* v, int n, float lr,
                           float beta1, float beta2, float eps, float wd, float bc1, float bc2, float gscale) {
    invalidate_w_bf16(p);
    k_adamw_f32<<<(n + 255) / 256, 256>>>(p, g, m, v, n, lr, beta1, beta2, eps, wd, bc1, bc2, gscale);
}

float galois_cuda_vram_used_mb() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        return (float)(total_b - free_b) / (1024.0f * 1024.0f);
    }
    return 0.0f;
}

void galois_cuda_relu2_f32(const float* x, float* out, size_t n) {
    if ((n & 3ULL) == 0 && (((uintptr_t)x & 15ULL) == 0) && (((uintptr_t)out & 15ULL) == 0)) {
        size_t n4 = n >> 2;
        k_relu2_vec4_f32<<<(int)((n4 + 255) / 256), 256>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(out), n4);
    } else {
        k_relu2_f32<<<(int)((n + 255) / 256), 256>>>(x, out, n);
    }
}

void galois_cuda_relu2_bwd_f32(const float* x, const float* dout, float* dx, size_t n) {
    if ((n & 3ULL) == 0 && (((uintptr_t)x & 15ULL) == 0) && (((uintptr_t)dout & 15ULL) == 0) && (((uintptr_t)dx & 15ULL) == 0)) {
        size_t n4 = n >> 2;
        k_relu2_bwd_vec4_f32<<<(int)((n4 + 255) / 256), 256>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<const float4*>(dout), reinterpret_cast<float4*>(dx), n4);
    } else {
        k_relu2_bwd_f32<<<(int)((n + 255) / 256), 256>>>(x, dout, dx, n);
    }
}

void galois_cuda_canon4_fwd_batched_f32(const float* x, const float* w, float* out, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * seq_len * dim;
    k_canon4_fwd_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, w, out, batch, seq_len, dim);
}

void galois_cuda_canon4_bwd_batched_f32(const float* x, const float* w, const float* dy, float* dx, float* dw, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * seq_len * dim;
    k_canon4_bwd_dx_batched_f32<<<(int)((total + 255) / 256), 256>>>(w, dy, dx, batch, seq_len, dim);
    k_canon4_bwd_dw_batched_f32<<<dim3(dim, 4), 128>>>(x, dy, dw, batch, seq_len, dim);
}

void galois_cuda_gather_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim) {
    if (n_idx <= 0 || dim <= 0) return;
    size_t total = (size_t)n_idx * dim;
    if (n_idx <= 16) {
        IdxPack16 pack = {};
        for (int i = 0; i < n_idx; ++i) pack.idx[i] = indices_host[i];
        k_gather_rows_pack16_f32<<<(int)((total + 255) / 256), 256>>>(src, dst, pack, n_idx, dim);
        return;
    }
    size_t nb = (size_t)n_idx * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, indices_host, nb);
    size_t cap_req = ((size_t)n_idx > 65536ULL) ? (size_t)n_idx : 65536ULL;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_idx, hp, nb, cudaMemcpyHostToDevice, 0);
    k_gather_rows_f32<<<(int)((total + 255) / 256), 256>>>(src, d_idx, dst, n_idx, dim);
}

void galois_cuda_scatter_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim) {
    if (n_idx <= 0 || dim <= 0) return;
    size_t nb = (size_t)n_idx * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, indices_host, nb);
    size_t cap_req = ((size_t)n_idx > 65536ULL) ? (size_t)n_idx : 65536ULL;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_idx, hp, nb, cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_idx * dim;
    k_scatter_rows_f32<<<(int)((total + 255) / 256), 256>>>(src, d_idx, dst, n_idx, dim);
}

void galois_cuda_scatter_add_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim) {
    if (n_idx <= 0 || dim <= 0) return;
    size_t nb = (size_t)n_idx * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, indices_host, nb);
    size_t cap_req = ((size_t)n_idx > 65536ULL) ? (size_t)n_idx : 65536ULL;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_idx, hp, nb, cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_idx * dim;
    k_scatter_add_rows_f32<<<(int)((total + 255) / 256), 256>>>(src, d_idx, dst, n_idx, dim);
}

// Computes C [M, N] = A [M, K] @ B [K, N] (row-major)
void galois_cuda_matmul_nn_f32(const float* A, const float* B, float* C, int M, int K, int N) {
    const float alpha = 1.0f, beta = 0.0f;
    if (g_use_fast_gemm && (size_t)M * (size_t)K * (size_t)N >= 4000000ULL) {
        __nv_bfloat16* bf_b = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)K * N);
        __nv_bfloat16* bf_a = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * K);
        cast_f32_to_bf16(B, bf_b, (size_t)K * N);
        cast_f32_to_bf16(A, bf_a, (size_t)M * K);
        cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                     bf_b, CUDA_R_16BF, N, bf_a, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
    }
}

// NorMuon (Quintic-5 Newton-Schulz orthogonalization + row-wise 2nd moment normalization, BF16 Tensor Cores)
static __nv_bfloat16* g_muon_bf1 = nullptr; static size_t g_muon_bf1_cap = 0;
static __nv_bfloat16* g_muon_bf2 = nullptr; static size_t g_muon_bf2_cap = 0;

static inline void muon_gemm_bf16(cublasOperation_t opA, cublasOperation_t opB, int m, int n, int k,
                                  const float* A, int lda, const float* B, int ldb, float* C, int ldc,
                                  size_t elemsA, size_t elemsB) {
    const float one = 1.0f, zero = 0.0f;
    if (g_use_fast_gemm) {
        __nv_bfloat16* bA = ensure_buf(g_muon_bf1, g_muon_bf1_cap, elemsA);
        __nv_bfloat16* bB = ensure_buf(g_muon_bf2, g_muon_bf2_cap, elemsB);
        cast_f32_to_bf16(A, bA, elemsA);
        if (A == B) {
            cublasGemmEx(get_cublas(), opA, opB, m, n, k, &one,
                         bA, CUDA_R_16BF, lda, bA, CUDA_R_16BF, ldb, &zero,
                         C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            cast_f32_to_bf16(B, bB, elemsB);
            cublasGemmEx(get_cublas(), opA, opB, m, n, k, &one,
                         bA, CUDA_R_16BF, lda, bB, CUDA_R_16BF, ldb, &zero,
                         C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    } else {
        cublasSgemm(get_cublas(), opA, opB, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc);
    }
}

static __nv_bfloat16* g_muon_xbf = nullptr; static size_t g_muon_xbf_cap = 0;
static __nv_bfloat16* g_muon_abf = nullptr; static size_t g_muon_abf_cap = 0;
static __nv_bfloat16* g_muon_b_bf = nullptr; static size_t g_muon_b_bf_cap = 0;
static __nv_bfloat16* g_muon_ybf = nullptr; static size_t g_muon_ybf_cap = 0;

void galois_cuda_normuon_f32(float* p, const float* g, float* m, float* v_row, int rows, int cols,
                             float lr, float beta1, float beta2, float wd, float bc2, float gscale) {
    invalidate_w_bf16(p);
    int n = rows * cols;
    float aspect = sqrtf(fmaxf(1.0f, (float)rows / (float)cols));
    float lr_eff = lr * aspect;

    // Fast 1-launch SMEM path for small-row 2D gates/projections (e.g. 8 x 512)
    if (rows <= 16 && n <= 8192) {
        k_normuon_small_rows_f32<<<1, 256>>>(p, g, m, v_row, rows, cols, lr_eff, beta1, beta2, wd, bc2, gscale);
        return;
    }

    float* x = ensure_buf(g_muon_x, g_muon_x_cap, (size_t)n);
    if (g_norm_sq_dev == nullptr) cudaMalloc(&g_norm_sq_dev, sizeof(float));
    cudaMemsetAsync(g_norm_sq_dev, 0, sizeof(float), 0);
    int nb = (n + 255) / 256;
    if (nb > 256) nb = 256;
    k_muon_nesterov_norm_f32<<<nb, 256>>>(g, m, x, g_norm_sq_dev, n, beta1, gscale);

    int s = (rows <= cols) ? rows : cols;
    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;

    if (g_use_fast_gemm) {
        // Pure BF16-IO Newton-Schulz (0 intermediate casts across all 5 iterations)
        __nv_bfloat16* x_bf  = ensure_buf(g_muon_xbf,  g_muon_xbf_cap,  (size_t)n);
        __nv_bfloat16* a_bf  = ensure_buf(g_muon_abf,  g_muon_abf_cap,  (size_t)s * s);
        __nv_bfloat16* a2_bf = ensure_buf(g_muon_b_bf, g_muon_b_bf_cap, (size_t)s * s);
        __nv_bfloat16* bx_bf = ensure_buf(g_muon_ybf,  g_muon_ybf_cap,  (size_t)n);
        k_scale_to_bf16_by_dev_sq<<<(n + 255) / 256, 256>>>(x, x_bf, n, g_norm_sq_dev);

        const float one = 1.0f, zero = 0.0f;
        for (int it = 0; it < 5; ++it) {
            if (rows <= cols) {
                cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, &one,
                             x_bf, CUDA_R_16BF, cols, x_bf, CUDA_R_16BF, cols, &zero,
                             a_bf, CUDA_R_16BF, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, &one,
                             a_bf, CUDA_R_16BF, rows, a_bf, CUDA_R_16BF, rows, &zero,
                             a2_bf, CUDA_R_16BF, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                k_ns_combine_b_bf16<<<(rows * rows + 255) / 256, 256>>>(a_bf, a2_bf, a2_bf, rows * rows, b_c, c_c);
                cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, &one,
                             x_bf, CUDA_R_16BF, cols, a2_bf, CUDA_R_16BF, rows, &zero,
                             bx_bf, CUDA_R_16BF, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, &one,
                             x_bf, CUDA_R_16BF, cols, x_bf, CUDA_R_16BF, cols, &zero,
                             a_bf, CUDA_R_16BF, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, &one,
                             a_bf, CUDA_R_16BF, cols, a_bf, CUDA_R_16BF, cols, &zero,
                             a2_bf, CUDA_R_16BF, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                k_ns_combine_b_bf16<<<(cols * cols + 255) / 256, 256>>>(a_bf, a2_bf, a2_bf, cols * cols, b_c, c_c);
                cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, &one,
                             a2_bf, CUDA_R_16BF, cols, x_bf, CUDA_R_16BF, cols, &zero,
                             bx_bf, CUDA_R_16BF, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            k_ns_update_x_bf16<<<(n + 255) / 256, 256>>>(x_bf, bx_bf, n, a_c);
        }
        k_normuon_apply_bf16<<<rows, (cols < 256) ? 64 : 256>>>(p, x_bf, v_row, rows, cols, lr_eff, beta2, wd, bc2);
        return;
    }

    k_scale_inplace_by_dev_sq_f32<<<(n + 255) / 256, 256>>>(x, n, g_norm_sq_dev);
    float* a_mat  = ensure_buf(g_muon_a, g_muon_a_cap, (size_t)s * s);
    float* a2_mat = ensure_buf(g_muon_b, g_muon_b_cap, (size_t)s * s);
    float* bx_mat = ensure_buf(g_muon_y, g_muon_y_cap, (size_t)n);

    for (int it = 0; it < 5; ++it) {
        if (rows <= cols) {
            muon_gemm_bf16(CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, x, cols, x, cols, a_mat, rows, (size_t)n, (size_t)n);
            muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, a_mat, rows, a_mat, rows, a2_mat, rows, (size_t)s * s, (size_t)s * s);
            k_ns_combine_b_f32<<<(rows * rows + 255) / 256, 256>>>(a_mat, a2_mat, a2_mat, rows * rows, b_c, c_c);
            muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, x, cols, a2_mat, rows, bx_mat, cols, (size_t)n, (size_t)s * s);
        } else {
            muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, x, cols, x, cols, a_mat, cols, (size_t)n, (size_t)n);
            muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, a_mat, cols, a_mat, cols, a2_mat, cols, (size_t)s * s, (size_t)s * s);
            k_ns_combine_b_f32<<<(cols * cols + 255) / 256, 256>>>(a_mat, a2_mat, a2_mat, cols * cols, b_c, c_c);
            muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, a2_mat, cols, x, cols, bx_mat, cols, (size_t)s * s, (size_t)n);
        }
        k_ns_update_x_f32<<<(n + 255) / 256, 256>>>(x, bx_mat, n, a_c);
    }

    k_normuon_apply_f32<<<rows, (cols < 256) ? 64 : 256>>>(p, x, v_row, rows, cols, lr_eff, beta2, wd, bc2);
}

} // close extern "C" for C++ templates & device kernels
