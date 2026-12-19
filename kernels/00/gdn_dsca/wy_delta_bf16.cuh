#pragma once
#include "00/common.cuh"

extern "C" {
// =============================================================================
// Stage 3C: BF16-IO Native WY Chunk-Parallel (C=64) Gated DeltaNet
//   - Zero redundant FP32->BF16 casts (all chunk matrices stay in BF16!)
//   - 100% Blackwell BF16 Tensor Cores (94 TFLOPS) for BOTH intra-chunk & chunk-state hops!
//   - Overflow-proof (all exp() arguments <= 0), BF16 h_hist (2x smaller VRAM!)
// =============================================================================

static __nv_bfloat16* g_wyb_q   = nullptr; static size_t g_wyb_q_cap   = 0;
static __nv_bfloat16* g_wyb_k   = nullptr; static size_t g_wyb_k_cap   = 0;
static __nv_bfloat16* g_wyb_v   = nullptr; static size_t g_wyb_v_cap   = 0;
static __nv_bfloat16* g_wyb_do  = nullptr; static size_t g_wyb_do_cap  = 0;
static __nv_bfloat16* g_wyb_kk  = nullptr; static size_t g_wyb_kk_cap  = 0;
static __nv_bfloat16* g_wyb_u   = nullptr; static size_t g_wyb_u_cap   = 0;
static __nv_bfloat16* g_wyb_w   = nullptr; static size_t g_wyb_w_cap   = 0;
static __nv_bfloat16* g_wyb_ut  = nullptr; static size_t g_wyb_ut_cap  = 0;
static __nv_bfloat16* g_wyb_qg  = nullptr; static size_t g_wyb_qg_cap  = 0;
static __nv_bfloat16* g_wyb_ke  = nullptr; static size_t g_wyb_ke_cap  = 0;
static __nv_bfloat16* g_wyb_p   = nullptr; static size_t g_wyb_p_cap   = 0;
static __nv_bfloat16* g_wyb_dp  = nullptr; static size_t g_wyb_dp_cap  = 0;
static __nv_bfloat16* g_wyb_du  = nullptr; static size_t g_wyb_du_cap  = 0;
static __nv_bfloat16* g_wyb_h   = nullptr; static size_t g_wyb_h_cap   = 0;
static __nv_bfloat16* g_wyb_dh  = nullptr; static size_t g_wyb_dh_cap  = 0;

static inline void gemm_bf16_batched(cublasOperation_t opA, cublasOperation_t opB,
                                     float alpha, const __nv_bfloat16* A, long long sA,
                                     const __nv_bfloat16* B, long long sB,
                                     float beta, __nv_bfloat16* C, long long sC, int count) {
    cublasGemmStridedBatchedEx(get_cublas(), opA, opB, WY_C, WY_C, WY_C, &alpha,
        A, CUDA_R_16BF, WY_C, sA, B, CUDA_R_16BF, WY_C, sB,
        &beta, C, CUDA_R_16BF, WY_C, sC, count,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

static inline void gemm_bf16_to_f32_batched(cublasOperation_t opA, cublasOperation_t opB,
                                            float alpha, const __nv_bfloat16* A, long long sA,
                                            const __nv_bfloat16* B, long long sB,
                                            float beta, float* C, long long sC, int count) {
    cublasGemmStridedBatchedEx(get_cublas(), opA, opB, WY_C, WY_C, WY_C, &alpha,
        A, CUDA_R_16BF, WY_C, sA, B, CUDA_R_16BF, WY_C, sB,
        &beta, C, CUDA_R_32F, WY_C, sC, count,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

__global__ void k_wyb_pack_qkv(const float* __restrict__ q, const float* __restrict__ k,
                               const float* __restrict__ v, const float* __restrict__ dout,
                               __nv_bfloat16* __restrict__ qo, __nv_bfloat16* __restrict__ ko,
                               __nv_bfloat16* __restrict__ vo, __nv_bfloat16* __restrict__ doo,
                               int batch, int seq_len, int n_heads) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * 64;
    if (idx >= total) return;
    int d = (int)(idx & 63);
    size_t tmp = idx >> 6;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    size_t dst = (((size_t)b * n_heads + h) * seq_len + t) * 64 + d;
    qo[dst] = __float2bfloat16_rn(q[idx]);
    ko[dst] = __float2bfloat16_rn(k[idx]);
    vo[dst] = __float2bfloat16_rn(v[idx]);
    if (dout != nullptr) doo[dst] = __float2bfloat16_rn(dout[idx]);
}

__global__ void k_wyb_solve_fwd(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ kk, const float* __restrict__ cum_g, const float* __restrict__ beta_c,
    __nv_bfloat16* __restrict__ u_out, __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ qg_out, __nv_bfloat16* __restrict__ ke_out)
{
    int bhn = blockIdx.x;
    int d = threadIdx.x;
    size_t mat_off = (size_t)bhn * WY_C * WY_C;
    size_t vec_off = (size_t)bhn * WY_C;

    __shared__ float s_g[WY_C];
    __shared__ float s_b[WY_C];
    __shared__ float s_A[WY_C][WY_C + 1];

    s_g[d] = cum_g[vec_off + d];
    s_b[d] = beta_c[vec_off + d];
    __syncthreads();

    float g_end = s_g[WY_C - 1];
    for (int i = 0; i < WY_C; ++i) {
        s_A[i][d] = (d < i) ? (s_b[i] * __expf(s_g[i] - s_g[d]) * __bfloat162float(kk[mat_off + i * WY_C + d])) : 0.0f;
    }
    __syncthreads();

    float U_col[WY_C];
    float W_col[WY_C];
    for (int i = 0; i < WY_C; ++i) {
        float gi = s_g[i];
        float bi = s_b[i];
        float gam = __expf(gi);
        float end_fac = __expf(g_end - gi);

        float q_id = __bfloat162float(q[mat_off + i * WY_C + d]);
        float k_id = __bfloat162float(k[mat_off + i * WY_C + d]);
        float v_id = __bfloat162float(v[mat_off + i * WY_C + d]);

        qg_out[mat_off + i * WY_C + d] = __float2bfloat16_rn(gam * q_id);
        ke_out[mat_off + i * WY_C + d] = __float2bfloat16_rn(end_fac * k_id);

        float rhs_u = bi * v_id;
        float rhs_w = bi * gam * k_id;
        for (int j = 0; j < i; ++j) {
            float aij = s_A[i][j];
            rhs_u -= aij * U_col[j];
            rhs_w -= aij * W_col[j];
        }
        U_col[i] = rhs_u;
        W_col[i] = rhs_w;
        u_out[mat_off + i * WY_C + d] = __float2bfloat16_rn(rhs_u);
        w_out[mat_off + i * WY_C + d] = __float2bfloat16_rn(rhs_w);
    }
}

__global__ void k_wyb_tril_decay_mask(__nv_bfloat16* __restrict__ p, const float* __restrict__ cum_g, int bhn) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)bhn * WY_C * WY_C;
    if (idx >= total) return;
    int j = (int)(idx & 63);
    int i = (int)((idx >> 6) & 63);
    if (j > i) {
        p[idx] = __float2bfloat16_rn(0.0f);
    } else {
        int chunk = (int)(idx >> 12);
        const float* cg = cum_g + (size_t)chunk * WY_C;
        p[idx] = __float2bfloat16_rn(__bfloat162float(p[idx]) * __expf(cg[i] - cg[j]));
    }
}

__global__ void k_wyb_scale_state(__nv_bfloat16* __restrict__ h_state, const float* __restrict__ cum_g, int bh, int n_chunks, int c) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)bh * WY_C * WY_C;
    if (idx >= total) return;
    int head = (int)(idx / (WY_C * WY_C));
    float gamma_end = __expf(cum_g[((size_t)head * n_chunks + c) * WY_C + (WY_C - 1)]);
    h_state[idx] = __float2bfloat16_rn(__bfloat162float(h_state[idx]) * gamma_end);
}

__global__ void k_wyb_dgamma(const __nv_bfloat16* __restrict__ dH, const __nv_bfloat16* __restrict__ H_c,
                             float* __restrict__ dGamma_out, int bh, int n_chunks, int c) {
    int head = blockIdx.x;
    if (head >= bh) return;
    const __nv_bfloat16* dh = dH + (size_t)head * WY_C * WY_C;
    const __nv_bfloat16* hc = H_c + ((size_t)head * n_chunks + c) * WY_C * WY_C;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < WY_C * WY_C; i += blockDim.x) {
        acc += __bfloat162float(dh[i]) * __bfloat162float(hc[i]);
    }
    float tot = block_reduce_sum(acc);
    if (threadIdx.x == 0) dGamma_out[(size_t)head * n_chunks + c] = tot;
}

__global__ void k_wyb_add_dho(__nv_bfloat16* __restrict__ dH, const float* __restrict__ dHo, int bh, int n_chunks, int c) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t s64 = WY_C * WY_C;
    size_t total = (size_t)bh * s64;
    if (idx >= total) return;
    int head = (int)(idx / s64);
    size_t elem = idx % s64;
    dH[idx] = __float2bfloat16_rn(__bfloat162float(dH[idx]) + dHo[((size_t)head * n_chunks + c) * s64 + elem]);
}

__global__ void k_wyb_dp_decay_mask(__nv_bfloat16* __restrict__ dp, const __nv_bfloat16* __restrict__ p_decayed,
                                    const float* __restrict__ cum_g, float* __restrict__ dg_intra) {
    int chunk = blockIdx.x;
    int tid = threadIdx.x;
    size_t mat_off = (size_t)chunk * WY_C * WY_C;
    size_t vec_off = (size_t)chunk * WY_C;
    __shared__ float s_g[WY_C];
    __shared__ float s_dg[WY_C];
    s_g[tid] = cum_g[vec_off + tid];
    s_dg[tid] = 0.0f;
    __syncthreads();

    float gi = s_g[tid];
    float dg_row = 0.0f;
    for (int j = 0; j <= tid; ++j) {
        size_t idx = mat_off + tid * WY_C + j;
        float dp_ij = __bfloat162float(dp[idx]);
        float p_ij = __bfloat162float(p_decayed[idx]);
        float term = dp_ij * p_ij;
        dg_row += term;
        if (j < tid) atomicAdd(&s_dg[j], -term);
        dp[idx] = __float2bfloat16_rn(dp_ij * __expf(gi - s_g[j]));
    }
    const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
    for (int j = tid + 1; j < WY_C; ++j) dp[mat_off + tid * WY_C + j] = z;
    atomicAdd(&s_dg[tid], dg_row);
    __syncthreads();
    dg_intra[vec_off + tid] = s_dg[tid];
}

// Fast Step 4A: Reverse triangular solve ONLY (I+A)^T ZU = dU, (I+A)^T ZW = dW -> BF16 outputs!
__global__ void k_wyb_rev_solve_only(
    const __nv_bfloat16* __restrict__ kk, const float* __restrict__ cum_g, const float* __restrict__ beta_c,
    __nv_bfloat16* __restrict__ du_to_zu, const float* __restrict__ dw, __nv_bfloat16* __restrict__ zw_out)
{
    int bhn = blockIdx.x;
    int d = threadIdx.x;
    size_t mat_off = (size_t)bhn * WY_C * WY_C;
    size_t vec_off = (size_t)bhn * WY_C;

    __shared__ float s_g[WY_C];
    __shared__ float s_b[WY_C];
    __shared__ float s_A[WY_C][WY_C + 1];

    s_g[d] = cum_g[vec_off + d];
    s_b[d] = beta_c[vec_off + d];
    __syncthreads();

    for (int i = 0; i < WY_C; ++i) {
        s_A[i][d] = (d < i) ? (s_b[i] * __expf(s_g[i] - s_g[d]) * __bfloat162float(kk[mat_off + i * WY_C + d])) : 0.0f;
    }
    __syncthreads();

    float ZU_col[WY_C];
    float ZW_col[WY_C];
    for (int i = WY_C - 1; i >= 0; --i) {
        float zu = __bfloat162float(du_to_zu[mat_off + i * WY_C + d]);
        float zw = dw[mat_off + i * WY_C + d];
        for (int j = i + 1; j < WY_C; ++j) {
            float aji = s_A[j][i];
            zu -= aji * ZU_col[j];
            zw -= aji * ZW_col[j];
        }
        ZU_col[i] = zu;
        ZW_col[i] = zw;
        du_to_zu[mat_off + i * WY_C + d] = __float2bfloat16_rn(zu);
        zw_out[mat_off + i * WY_C + d] = __float2bfloat16_rn(zw);
    }
}

// Fast Step 4B: Mask dA (i > j), scale dA_scaled[i,j] = dA[i,j]*beta[i]*exp(g[i]-g[j]), accumulate dA's dg & dbeta
__global__ void k_wyb_da_mask_scale(
    __nv_bfloat16* __restrict__ da_inout, const __nv_bfloat16* __restrict__ kk,
    const float* __restrict__ cum_g, const float* __restrict__ beta_c,
    float* __restrict__ dg_da, float* __restrict__ db_da)
{
    int bhn = blockIdx.x;
    int tid = threadIdx.x; // 0..63 (row i = tid)
    size_t mat_off = (size_t)bhn * WY_C * WY_C;
    size_t vec_off = (size_t)bhn * WY_C;
    __shared__ float s_g[WY_C];
    __shared__ float s_dg[WY_C];
    s_g[tid] = cum_g[vec_off + tid];
    s_dg[tid] = 0.0f;
    __syncthreads();

    float gi = s_g[tid];
    float bi = beta_c[vec_off + tid];
    float dg_row = 0.0f;
    float db_row = 0.0f;
    for (int j = 0; j < tid; ++j) {
        size_t idx = mat_off + tid * WY_C + j;
        float da_val = __bfloat162float(da_inout[idx]);
        float eij = __expf(gi - s_g[j]);
        float kk_ij = __bfloat162float(kk[idx]);
        float term = da_val * bi * eij * kk_ij;
        dg_row += term;
        atomicAdd(&s_dg[j], -term);
        db_row += da_val * eij * kk_ij;
        da_inout[idx] = __float2bfloat16_rn(da_val * bi * eij);
    }
    const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
    for (int j = tid; j < WY_C; ++j) da_inout[mat_off + tid * WY_C + j] = z;
    atomicAdd(&s_dg[tid], dg_row);
    __syncthreads();
    dg_da[vec_off + tid] = s_dg[tid];
    db_da[vec_off + tid] = db_row;
}

// Fast Step 4C: Combine all dQ, dK, dV, dalpha, dbeta in 1 lightweight O(C^2) pass!
__global__ void k_wyb_finalize_bwd(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ zu, const __nv_bfloat16* __restrict__ zw,
    const float* __restrict__ cum_g, const float* __restrict__ beta_c, const float* __restrict__ alpha_orig,
    const float* __restrict__ dqg, const float* __restrict__ dq_intra,
    const float* __restrict__ dki, const float* __restrict__ dke, const float* __restrict__ dk_da,
    const float* __restrict__ dgamma, const float* __restrict__ dg_intra,
    const float* __restrict__ dg_da, const float* __restrict__ db_da,
    float* __restrict__ dq_out, float* __restrict__ dk_out, float* __restrict__ dv_out,
    float* __restrict__ dalpha_out, float* __restrict__ dbeta_out,
    int batch, int seq_len, int n_heads, int n_chunks)
{
    int bhn = blockIdx.x;
    int d = threadIdx.x;
    int c = bhn % n_chunks;
    int bh = bhn / n_chunks;
    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t mat_off = (size_t)bhn * WY_C * WY_C;
    size_t vec_off = (size_t)bhn * WY_C;

    __shared__ float s_g[WY_C];
    __shared__ float s_b[WY_C];
    __shared__ float s_dg[WY_C];
    __shared__ float s_db[WY_C];

    s_g[d] = cum_g[vec_off + d];
    s_b[d] = beta_c[vec_off + d];
    s_dg[d] = dg_intra[vec_off + d] + dg_da[vec_off + d];
    s_db[d] = db_da[vec_off + d];
    __syncthreads();

    float g_end = s_g[WY_C - 1];
    for (int i = 0; i < WY_C; ++i) {
        float gi = s_g[i];
        float bi = s_b[i];
        float gam = __expf(gi);
        float end_fac = __expf(g_end - gi);

        size_t idx = mat_off + i * WY_C + d;
        float q_id = __bfloat162float(q[idx]);
        float k_id = __bfloat162float(k[idx]);
        float v_id = __bfloat162float(v[idx]);
        float zu_id = __bfloat162float(zu[idx]);
        float zw_id = __bfloat162float(zw[idx]);
        float dqg_id = dqg[idx];
        float dke_id = dke[idx];

        dq_out[idx] = gam * dqg_id + dq_intra[idx];
        dv_out[idx] = bi * zu_id;
        dk_out[idx] = dki[idx] + end_fac * dke_id + bi * gam * zw_id + dk_da[idx];

        float db_tot = block_reduce_sum(zu_id * v_id + gam * zw_id * k_id);
        float dg_tot = block_reduce_sum(gam * dqg_id * q_id - end_fac * dke_id * k_id + bi * gam * zw_id * k_id);
        float dg_end_tot = block_reduce_sum(end_fac * dke_id * k_id);
        if (d == 0) {
            s_db[i] += db_tot;
            s_dg[i] += dg_tot;
            s_dg[WY_C - 1] += dg_end_tot;
        }
        __syncthreads();
    }

    if (d == 0) {
        s_dg[WY_C - 1] += dgamma[bhn] * __expf(g_end);
        float suf = 0.0f;
        for (int i = WY_C - 1; i >= 0; --i) {
            suf += s_dg[i];
            int t = c * WY_C + i;
            size_t ab_idx = ((size_t)b * seq_len + t) * n_heads + h;
            float al = fmaxf(alpha_orig[ab_idx], 1e-4f);
            dalpha_out[ab_idx] = suf / al;
            dbeta_out[ab_idx] = s_db[i];
        }
    }
}

void galois_cuda_wy_bf16_fwd_f32(const float* q, const float* k, const float* v,
                                 const float* alpha, const float* beta,
                                 float* out, float* h_hist_bf16_as_f32,
                                 int batch, int seq_len, int n_heads) {
    int bh = batch * n_heads;
    int n_chunks = seq_len / WY_C;
    int bhn = bh * n_chunks;
    size_t total = (size_t)batch * seq_len * n_heads * WY_C;
    size_t ab_sz = (size_t)bhn * WY_C;
    long long s64 = WY_C * WY_C;
    long long stride_chunk_bh = (long long)n_chunks * s64;

    __nv_bfloat16* qp  = ensure_buf(g_wyb_q,  g_wyb_q_cap,  total);
    __nv_bfloat16* kp  = ensure_buf(g_wyb_k,  g_wyb_k_cap,  total);
    __nv_bfloat16* vp  = ensure_buf(g_wyb_v,  g_wyb_v_cap,  total);
    __nv_bfloat16* kk  = ensure_buf(g_wyb_kk, g_wyb_kk_cap, total);
    __nv_bfloat16* u   = ensure_buf(g_wyb_u,  g_wyb_u_cap,  total);
    __nv_bfloat16* w   = ensure_buf(g_wyb_w,  g_wyb_w_cap,  total);
    __nv_bfloat16* ut  = ensure_buf(g_wyb_ut, g_wyb_ut_cap, total);
    __nv_bfloat16* qg  = ensure_buf(g_wyb_qg, g_wyb_qg_cap, total);
    __nv_bfloat16* ke  = ensure_buf(g_wyb_ke, g_wyb_ke_cap, total);
    __nv_bfloat16* p   = ensure_buf(g_wyb_p,  g_wyb_p_cap,  total);
    __nv_bfloat16* h_cur = ensure_buf(g_wyb_h, g_wyb_h_cap, (size_t)bh * s64);
    __nv_bfloat16* h_hist = reinterpret_cast<__nv_bfloat16*>(h_hist_bf16_as_f32);
    float* op  = ensure_buf(g_wy_o,  g_wy_o_cap,  total);
    float* ab  = ensure_buf(g_wy_ab, g_wy_ab_cap, ab_sz * 2);
    float* cum_g = ab;
    float* beta_c = ab + ab_sz;

    k_wyb_pack_qkv<<<(int)((total + 255) / 256), 256>>>(q, k, v, nullptr, qp, kp, vp, nullptr, batch, seq_len, n_heads);
    k_wy_pack_ab_f32<<<bhn, 32>>>(alpha, beta, cum_g, beta_c, batch, seq_len, n_heads, n_chunks);

    // 1. KK = K @ K^T (pure BF16 Tensor Core, zero casts!)
    gemm_bf16_batched(CUBLAS_OP_T, CUBLAS_OP_N, 1.0f, kp, s64, kp, s64, 0.0f, kk, s64, bhn);

    // 2. Solve U, W + build Q_g, K_end in BF16
    k_wyb_solve_fwd<<<bhn, WY_C>>>(qp, kp, vp, kk, cum_g, beta_c, u, w, qg, ke);

    // 3. Chunk recurrence in BF16 Tensor Cores (ZERO casts!)
    cudaMemsetAsync(h_cur, 0, (size_t)bh * s64 * sizeof(__nv_bfloat16), 0);
    cudaMemcpyAsync(ut, u, total * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, 0);

    for (int c = 0; c < n_chunks; ++c) {
        size_t off_c = (size_t)c * s64;
        cudaMemcpy2DAsync(h_hist + off_c, stride_chunk_bh * sizeof(__nv_bfloat16),
                          h_cur, s64 * sizeof(__nv_bfloat16),
                          s64 * sizeof(__nv_bfloat16), bh, cudaMemcpyDeviceToDevice, 0);
        gemm_bf16_batched(CUBLAS_OP_N, CUBLAS_OP_N, -1.0f, h_cur, s64, w + off_c, stride_chunk_bh, 1.0f, ut + off_c, stride_chunk_bh, bh);
        k_wyb_scale_state<<<(int)(((size_t)bh * s64 + 255) / 256), 256>>>(h_cur, cum_g, bh, n_chunks, c);
        gemm_bf16_batched(CUBLAS_OP_N, CUBLAS_OP_T, 1.0f, ut + off_c, stride_chunk_bh, ke + off_c, stride_chunk_bh, 1.0f, h_cur, s64, bh);
    }

    // 4. Output: O = Q_g @ H_hist + tril_decay(Q @ K^T) @ U_tilde (pure BF16 Tensor Cores!)
    gemm_bf16_batched(CUBLAS_OP_T, CUBLAS_OP_N, 1.0f, kp, s64, qp, s64, 0.0f, p, s64, bhn);
    k_wyb_tril_decay_mask<<<(int)((total + 255) / 256), 256>>>(p, cum_g, bhn);
    gemm_bf16_to_f32_batched(CUBLAS_OP_N, CUBLAS_OP_N, 1.0f, h_hist, s64, qg, s64, 0.0f, op, s64, bhn);
    gemm_bf16_to_f32_batched(CUBLAS_OP_N, CUBLAS_OP_N, 1.0f, ut, s64, p, s64, 1.0f, op, s64, bhn);

    k_wy_unpack_f32<<<(int)((total + 255) / 256), 256>>>(op, out, batch, seq_len, n_heads);
}

void galois_cuda_wy_bf16_bwd_f32(const float* q, const float* k, const float* v,
                                 const float* alpha, const float* beta,
                                 const float* dout, const float* h_hist_bf16_as_f32,
                                 float* dq, float* dk, float* dv, float* dalpha, float* dbeta,
                                 int batch, int seq_len, int n_heads) {
    int bh = batch * n_heads;
    int n_chunks = seq_len / WY_C;
    int bhn = bh * n_chunks;
    size_t total = (size_t)batch * seq_len * n_heads * WY_C;
    size_t ab_sz = (size_t)bhn * WY_C;
    long long s64 = WY_C * WY_C;
    long long stride_chunk_bh = (long long)n_chunks * s64;

    __nv_bfloat16* qp  = ensure_buf(g_wyb_q,  g_wyb_q_cap,  total);
    __nv_bfloat16* kp  = ensure_buf(g_wyb_k,  g_wyb_k_cap,  total);
    __nv_bfloat16* vp  = ensure_buf(g_wyb_v,  g_wyb_v_cap,  total);
    __nv_bfloat16* dop = ensure_buf(g_wyb_do, g_wyb_do_cap, total);
    __nv_bfloat16* kk  = ensure_buf(g_wyb_kk, g_wyb_kk_cap, total);
    __nv_bfloat16* u   = ensure_buf(g_wyb_u,  g_wyb_u_cap,  total);
    __nv_bfloat16* w   = ensure_buf(g_wyb_w,  g_wyb_w_cap,  total);
    __nv_bfloat16* ut  = ensure_buf(g_wyb_ut, g_wyb_ut_cap, total);
    __nv_bfloat16* qg  = ensure_buf(g_wyb_qg, g_wyb_qg_cap, total);
    __nv_bfloat16* ke  = ensure_buf(g_wyb_ke, g_wyb_ke_cap, total);
    __nv_bfloat16* p   = ensure_buf(g_wyb_p,  g_wyb_p_cap,  total);
    __nv_bfloat16* dp  = ensure_buf(g_wyb_dp, g_wyb_dp_cap, total);
    __nv_bfloat16* du  = ensure_buf(g_wyb_du, g_wyb_du_cap, total);
    __nv_bfloat16* dH  = ensure_buf(g_wyb_dh, g_wyb_dh_cap, (size_t)bh * s64);
    const __nv_bfloat16* h_hist = reinterpret_cast<const __nv_bfloat16*>(h_hist_bf16_as_f32);

    float* ab   = ensure_buf(g_wy_ab,  g_wy_ab_cap,  ab_sz * 5);
    float* cum_g = ab; float* beta_c = ab + ab_sz; float* dg_intra = ab + ab_sz * 2;
    float* dg_da = ab + ab_sz * 3; float* db_da = ab + ab_sz * 4;
    float* dqp  = ensure_buf(g_wy_dq,  g_wy_dq_cap,  total);
    float* dkp  = ensure_buf(g_wy_dk,  g_wy_dk_cap,  total);
    float* dvp  = ensure_buf(g_wy_dv,  g_wy_dv_cap,  total);
    float* dqg  = ensure_buf(g_wy_o,   g_wy_o_cap,   total);
    float* dqi  = ensure_buf(g_wy_ki,  g_wy_ki_cap,  total);
    float* dw   = ensure_buf(g_wy_dw,  g_wy_dw_cap,  total);
    float* dHo  = ensure_buf(g_wy_dho, g_wy_dho_cap, total);
    float* dke  = ensure_buf(g_wy_dke, g_wy_dke_cap, total);
    float* dki  = ensure_buf(g_wy_dki, g_wy_dki_cap, total);
    float* dgm  = ensure_buf(g_wy_dgm, g_wy_dgm_cap, (size_t)bhn);

    // 1. Recompute U, W, U_tilde, Q_g, K_end, P in BF16 (zero casts!)
    k_wyb_pack_qkv<<<(int)((total + 255) / 256), 256>>>(q, k, v, dout, qp, kp, vp, dop, batch, seq_len, n_heads);
    k_wy_pack_ab_f32<<<bhn, 32>>>(alpha, beta, cum_g, beta_c, batch, seq_len, n_heads, n_chunks);
    gemm_bf16_batched(CUBLAS_OP_T, CUBLAS_OP_N, 1.0f, kp, s64, kp, s64, 0.0f, kk, s64, bhn);
    k_wyb_solve_fwd<<<bhn, WY_C>>>(qp, kp, vp, kk, cum_g, beta_c, u, w, qg, ke);
    cudaMemcpyAsync(ut, u, total * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, 0);
    gemm_bf16_batched(CUBLAS_OP_N, CUBLAS_OP_N, -1.0f, h_hist, s64, w, s64, 1.0f, ut, s64, bhn);
    gemm_bf16_batched(CUBLAS_OP_T, CUBLAS_OP_N, 1.0f, kp, s64, qp, s64, 0.0f, p, s64, bhn);
    k_wyb_tril_decay_mask<<<(int)((total + 255) / 256), 256>>>(p, cum_g, bhn);

    // 2. Intra-chunk gradients (ALL bhn chunks in parallel, pure BF16 Tensor Cores!)
    gemm_bf16_batched(CUBLAS_OP_T, CUBLAS_OP_N, 1.0f, ut, s64, dop, s64, 0.0f, dp, s64, bhn);
    k_wyb_dp_decay_mask<<<bhn, WY_C>>>(dp, p, cum_g, dg_intra);
    gemm_bf16_to_f32_batched(CUBLAS_OP_T, CUBLAS_OP_N, 1.0f, h_hist, s64, dop, s64, 0.0f, dqg, s64, bhn);
    gemm_bf16_to_f32_batched(CUBLAS_OP_N, CUBLAS_OP_N, 1.0f, kp, s64, dp, s64, 0.0f, dqi, s64, bhn);
    gemm_bf16_to_f32_batched(CUBLAS_OP_N, CUBLAS_OP_T, 1.0f, qp, s64, dp, s64, 0.0f, dki, s64, bhn);
    gemm_bf16_batched(CUBLAS_OP_N, CUBLAS_OP_T, 1.0f, dop, s64, p, s64, 0.0f, du, s64, bhn);
    gemm_bf16_to_f32_batched(CUBLAS_OP_N, CUBLAS_OP_T, 1.0f, dop, s64, qg, s64, 0.0f, dHo, s64, bhn);

    // 3. Reverse chunk recurrence (pure BF16 Tensor Cores, ZERO casts!)
    cudaMemsetAsync(dH, 0, (size_t)bh * s64 * sizeof(__nv_bfloat16), 0);
    for (int c = n_chunks - 1; c >= 0; --c) {
        size_t off_c = (size_t)c * s64;
        gemm_bf16_batched(CUBLAS_OP_N, CUBLAS_OP_N, 1.0f, dH, s64, ke + off_c, stride_chunk_bh, 1.0f, du + off_c, stride_chunk_bh, bh);
        gemm_bf16_to_f32_batched(CUBLAS_OP_T, CUBLAS_OP_N, 1.0f, dH, s64, ut + off_c, stride_chunk_bh, 0.0f, dke + off_c, stride_chunk_bh, bh);
        k_wyb_dgamma<<<bh, 256>>>(dH, h_hist, dgm, bh, n_chunks, c);
        gemm_bf16_to_f32_batched(CUBLAS_OP_T, CUBLAS_OP_N, -1.0f, h_hist + off_c, stride_chunk_bh, du + off_c, stride_chunk_bh, 0.0f, dw + off_c, stride_chunk_bh, bh);
        k_wyb_scale_state<<<(int)(((size_t)bh * s64 + 255) / 256), 256>>>(dH, cum_g, bh, n_chunks, c);
        gemm_bf16_batched(CUBLAS_OP_N, CUBLAS_OP_T, -1.0f, du + off_c, stride_chunk_bh, w + off_c, stride_chunk_bh, 1.0f, dH, s64, bh);
        k_wyb_add_dho<<<(int)(((size_t)bh * s64 + 255) / 256), 256>>>(dH, dHo, bh, n_chunks, c);
    }

    // 4. Reverse triangular solve + Tensor Core dA & dK_from_A (ZERO scalar O(C^3) loops!)
    // Step 4A: du -> ZU (in-place), dp -> ZW
    k_wyb_rev_solve_only<<<bhn, WY_C>>>(kk, cum_g, beta_c, du, dw, dp);
    // Step 4B: dA (in p scratch) = -(ZU @ U^T + ZW @ W^T) via BF16 Tensor Cores!
    gemm_bf16_batched(CUBLAS_OP_T, CUBLAS_OP_N, -1.0f, u, s64, du, s64, 0.0f, p, s64, bhn);
    gemm_bf16_batched(CUBLAS_OP_T, CUBLAS_OP_N, -1.0f, w, s64, dp, s64, 1.0f, p, s64, bhn);
    k_wyb_da_mask_scale<<<bhn, WY_C>>>(p, kk, cum_g, beta_c, dg_da, db_da);
    // Step 4C: dK_from_A (in dHo scratch) = dA_scaled @ K + dA_scaled^T @ K via BF16 Tensor Cores!
    gemm_bf16_to_f32_batched(CUBLAS_OP_N, CUBLAS_OP_N, 1.0f, kp, s64, p, s64, 0.0f, dHo, s64, bhn);
    gemm_bf16_to_f32_batched(CUBLAS_OP_N, CUBLAS_OP_T, 1.0f, kp, s64, p, s64, 1.0f, dHo, s64, bhn);
    // Step 4D: Finalize dQ, dK, dV, dalpha, dbeta
    k_wyb_finalize_bwd<<<bhn, WY_C>>>(
        qp, kp, vp, du, dp, cum_g, beta_c, alpha,
        dqg, dqi, dki, dke, dHo, dgm, dg_intra, dg_da, db_da,
        dqp, dkp, dvp, dalpha, dbeta,
        batch, seq_len, n_heads, n_chunks);

    k_wy_unpack_f32<<<(int)((total + 255) / 256), 256>>>(dqp, dq, batch, seq_len, n_heads);
    k_wy_unpack_f32<<<(int)((total + 255) / 256), 256>>>(dkp, dk, batch, seq_len, n_heads);
    k_wy_unpack_f32<<<(int)((total + 255) / 256), 256>>>(dvp, dv, batch, seq_len, n_heads);
}

__global__ void k_qkvg_split_f32(const float* __restrict__ qkvg, float* __restrict__ q, float* __restrict__ k,
                                 float* __restrict__ v, float* __restrict__ g, int rows, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int d = (int)(idx % dim);
    size_t base = (size_t)r * (4 * dim) + d;
    q[idx] = qkvg[base];
    k[idx] = qkvg[base + dim];
    v[idx] = qkvg[base + 2 * dim];
    g[idx] = qkvg[base + 3 * dim];
}

__global__ void k_qkvg_merge_f32(const float* __restrict__ dq, const float* __restrict__ dk,
                                 const float* __restrict__ dv, const float* __restrict__ dg,
                                 float* __restrict__ dqkvg, int rows, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int d = (int)(idx % dim);
    size_t base = (size_t)r * (4 * dim) + d;
    dqkvg[base]           = dq[idx];
    dqkvg[base + dim]     = dk[idx];
    dqkvg[base + 2 * dim] = dv[idx];
    dqkvg[base + 3 * dim] = dg[idx];
}

void galois_cuda_qkvg_split_f32(const float* qkvg, float* q, float* k, float* v, float* g, int rows, int dim) {
    size_t total = (size_t)rows * dim;
    k_qkvg_split_f32<<<(int)((total + 255) / 256), 256>>>(qkvg, q, k, v, g, rows, dim);
}

void galois_cuda_qkvg_merge_f32(const float* dq, const float* dk, const float* dv, const float* dg, float* dqkvg, int rows, int dim) {
    size_t total = (size_t)rows * dim;
    k_qkvg_merge_f32<<<(int)((total + 255) / 256), 256>>>(dq, dk, dv, dg, dqkvg, rows, dim);
}

__global__ void k_sigmoid_bias_f32(const float* __restrict__ x, const float* __restrict__ bias,
                                   float* __restrict__ out, int rows, int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    int c = (int)(idx % cols);
    float v = x[idx] + bias[c];
    out[idx] = 1.0f / (1.0f + __expf(-v));
}

__global__ void k_sigmoid_bias_bwd_dx_f32(const float* __restrict__ y, const float* __restrict__ dy,
                                          float* __restrict__ dx, size_t total) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float yi = y[idx];
    dx[idx] = dy[idx] * yi * (1.0f - yi);
}

__global__ void k_sigmoid_bias_bwd_db_f32(const float* __restrict__ dx, float* __restrict__ dbias, int rows, int cols) {
    int c = blockIdx.x;
    if (c >= cols) return;
    float acc = 0.0f;
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        acc += dx[(size_t)r * cols + c];
    }
    float tot = block_reduce_sum(acc);
    if (threadIdx.x == 0) dbias[c] += tot;
}

void galois_cuda_sigmoid_bias_f32(const float* x, const float* bias, float* out, int rows, int cols) {
    size_t total = (size_t)rows * cols;
    k_sigmoid_bias_f32<<<(int)((total + 255) / 256), 256>>>(x, bias, out, rows, cols);
}

void galois_cuda_sigmoid_bias_bwd_f32(const float* y, const float* dy, float* dx, float* dbias, int rows, int cols) {
    size_t total = (size_t)rows * cols;
    k_sigmoid_bias_bwd_dx_f32<<<(int)((total + 255) / 256), 256>>>(y, dy, dx, total);
    k_sigmoid_bias_bwd_db_f32<<<cols, 256>>>(dx, dbias, rows, cols);
}



} // extern "C"
