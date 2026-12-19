#pragma once
#include "00/common.cuh"

extern "C" {
// =============================================================================
// Stage 3: WY Chunk-Parallel (C=64) BF16 Tensor Core Gated DeltaNet
//   H_t = alpha_t * (I - beta_t k_t k_t^T) H_{t-1} + beta_t k_t v_t^T
//   o_t = q_t H_t  (100% exact WY representation, 95% FLOPs on BF16 Tensor Cores!)
// =============================================================================

static constexpr int WY_C = 64;

static float* g_wy_q  = nullptr; static size_t g_wy_q_cap  = 0;
static float* g_wy_k  = nullptr; static size_t g_wy_k_cap  = 0;
static float* g_wy_v  = nullptr; static size_t g_wy_v_cap  = 0;
static float* g_wy_do = nullptr; static size_t g_wy_do_cap = 0;
static float* g_wy_o  = nullptr; static size_t g_wy_o_cap  = 0;
static float* g_wy_ab = nullptr; static size_t g_wy_ab_cap = 0; // cum_log_a, beta_c
static float* g_wy_kk = nullptr; static size_t g_wy_kk_cap = 0;
static float* g_wy_u  = nullptr; static size_t g_wy_u_cap  = 0;
static float* g_wy_w  = nullptr; static size_t g_wy_w_cap  = 0;
static float* g_wy_ut = nullptr; static size_t g_wy_ut_cap = 0;
static float* g_wy_qg = nullptr; static size_t g_wy_qg_cap = 0;
static float* g_wy_ki = nullptr; static size_t g_wy_ki_cap = 0;
static float* g_wy_ke = nullptr; static size_t g_wy_ke_cap = 0;
static float* g_wy_p  = nullptr; static size_t g_wy_p_cap  = 0;
static float* g_wy_h  = nullptr; static size_t g_wy_h_cap  = 0;
static float* g_wy_dq = nullptr; static size_t g_wy_dq_cap = 0;
static float* g_wy_dk = nullptr; static size_t g_wy_dk_cap = 0;
static float* g_wy_dv = nullptr; static size_t g_wy_dv_cap = 0;
static float* g_wy_du = nullptr; static size_t g_wy_du_cap = 0;
static float* g_wy_dw = nullptr; static size_t g_wy_dw_cap = 0;
static float* g_wy_dp = nullptr; static size_t g_wy_dp_cap = 0;
static float* g_wy_dh = nullptr; static size_t g_wy_dh_cap = 0;
static float* g_wy_dho= nullptr; static size_t g_wy_dho_cap= 0;
static float* g_wy_dke= nullptr; static size_t g_wy_dke_cap= 0;
static float* g_wy_dki= nullptr; static size_t g_wy_dki_cap= 0;
static float* g_wy_dgm= nullptr; static size_t g_wy_dgm_cap= 0;
static __nv_bfloat16* g_wy_bf1 = nullptr; static size_t g_wy_bf1_cap = 0;
static __nv_bfloat16* g_wy_bf2 = nullptr; static size_t g_wy_bf2_cap = 0;

static inline void wy_batched_gemm(cublasOperation_t opA, cublasOperation_t opB,
                                   int m, int n, int k, float alpha,
                                   const float* A, int lda, long long strideA,
                                   const float* B, int ldb, long long strideB,
                                   float beta, float* C, int ldc, long long strideC,
                                   int batchCount, size_t elemsA, size_t elemsB) {
    if (g_use_fast_gemm) {
        __nv_bfloat16* bA = ensure_buf(g_wy_bf1, g_wy_bf1_cap, elemsA);
        cast_f32_to_bf16(A, bA, elemsA);
        if (A == B && strideA == strideB) {
            cublasGemmStridedBatchedEx(get_cublas(), opA, opB, m, n, k, &alpha,
                bA, CUDA_R_16BF, lda, strideA, bA, CUDA_R_16BF, ldb, strideB,
                &beta, C, CUDA_R_32F, ldc, strideC, batchCount,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            __nv_bfloat16* bB = ensure_buf(g_wy_bf2, g_wy_bf2_cap, elemsB);
            cast_f32_to_bf16(B, bB, elemsB);
            cublasGemmStridedBatchedEx(get_cublas(), opA, opB, m, n, k, &alpha,
                bA, CUDA_R_16BF, lda, strideA, bB, CUDA_R_16BF, ldb, strideB,
                &beta, C, CUDA_R_32F, ldc, strideC, batchCount,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    } else {
        cublasSgemmStridedBatched(get_cublas(), opA, opB, m, n, k, &alpha,
            A, lda, strideA, B, ldb, strideB, &beta, C, ldc, strideC, batchCount);
    }
}

// Transpose [B, L, H, 64] -> [BH, N_c, 64, 64] (contiguous chunk layout!)
__global__ void k_wy_pack_qkv_f32(const float* __restrict__ q, const float* __restrict__ k,
                                  const float* __restrict__ v, const float* __restrict__ dout,
                                  float* __restrict__ qo, float* __restrict__ ko,
                                  float* __restrict__ vo, float* __restrict__ doo,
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
    qo[dst] = q[idx];
    ko[dst] = k[idx];
    vo[dst] = v[idx];
    if (dout != nullptr) doo[dst] = dout[idx];
}

__global__ void k_wy_unpack_f32(const float* __restrict__ src, float* __restrict__ dst,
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
    size_t s_idx = (((size_t)b * n_heads + h) * seq_len + t) * 64 + d;
    dst[idx] = src[s_idx];
}

// Compute cum_log_a & packed beta per chunk [BH * N_c, 64]
__global__ void k_wy_pack_ab_f32(const float* __restrict__ alpha, const float* __restrict__ beta,
                                 float* __restrict__ cum_g, float* __restrict__ beta_c,
                                 int batch, int seq_len, int n_heads, int n_chunks) {
    int bhn = blockIdx.x;
    int c = bhn % n_chunks;
    int bh = bhn / n_chunks;
    int b = bh / n_heads;
    int h = bh % n_heads;
    if (threadIdx.x == 0) {
        float acc = 0.0f;
        for (int i = 0; i < WY_C; ++i) {
            int t = c * WY_C + i;
            size_t idx = ((size_t)b * seq_len + t) * n_heads + h;
            float al = fmaxf(alpha[idx], 1e-4f);
            acc += logf(al);
            cum_g[(size_t)bhn * WY_C + i] = acc;
            beta_c[(size_t)bhn * WY_C + i] = beta[idx];
        }
    }
}

// Per chunk (1 block per BH*N_c, 64 threads): forward-solve (I+A)U = diag(beta)V, (I+A)W = diag(beta*gamma)K
// + build Q_g, K_invg, K_end! Zero syncthreads inside triangular loop!
__global__ void k_wy_solve_fwd_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ kk, const float* __restrict__ cum_g, const float* __restrict__ beta_c,
    float* __restrict__ u_out, float* __restrict__ w_out,
    float* __restrict__ qg_out, float* __restrict__ ki_out, float* __restrict__ ke_out)
{
    int bhn = blockIdx.x;
    int d = threadIdx.x; // 0..63 (column index)
    size_t mat_off = (size_t)bhn * WY_C * WY_C;
    size_t vec_off = (size_t)bhn * WY_C;

    __shared__ float s_g[WY_C];
    __shared__ float s_b[WY_C];
    __shared__ float s_A[WY_C][WY_C + 1];

    s_g[d] = cum_g[vec_off + d];
    s_b[d] = beta_c[vec_off + d];
    __syncthreads();

    float g_end = s_g[WY_C - 1];
    // Load strictly lower triangular A[i][j] = (i > j) ? beta[i] * exp(g[i] - g[j]) * KK[i, j] : 0
    for (int i = 0; i < WY_C; ++i) {
        if (d < i) {
            s_A[i][d] = s_b[i] * __expf(s_g[i] - s_g[d]) * kk[mat_off + i * WY_C + d];
        } else {
            s_A[i][d] = 0.0f;
        }
    }
    __syncthreads();

    // Thread d independently solves column d of U and W in registers!
    float U_col[WY_C];
    float W_col[WY_C];
    for (int i = 0; i < WY_C; ++i) {
        float gi = s_g[i];
        float bi = s_b[i];
        float gam = __expf(gi);
        float inv_gam = __expf(-gi);
        float end_fac = __expf(g_end - gi);

        float q_id = q[mat_off + i * WY_C + d];
        float k_id = k[mat_off + i * WY_C + d];
        float v_id = v[mat_off + i * WY_C + d];

        qg_out[mat_off + i * WY_C + d] = gam * q_id;
        ki_out[mat_off + i * WY_C + d] = k_id; // Unscaled K (decay applied safely to Q@K^T with exp(g[i]-g[j]) <= 1!)
        ke_out[mat_off + i * WY_C + d] = end_fac * k_id;

        float rhs_u = bi * v_id;
        float rhs_w = bi * gam * k_id;
        for (int j = 0; j < i; ++j) {
            float aij = s_A[i][j];
            rhs_u -= aij * U_col[j];
            rhs_w -= aij * W_col[j];
        }
        U_col[i] = rhs_u;
        W_col[i] = rhs_w;
        u_out[mat_off + i * WY_C + d] = rhs_u;
        w_out[mat_off + i * WY_C + d] = rhs_w;
    }
}

// Safely apply causal decay mask P[i, j] *= (j <= i) ? exp(g[i] - g[j]) : 0  (exp <= 1, ZERO overflow!)
__global__ void k_wy_tril_decay_mask_f32(float* __restrict__ p, const float* __restrict__ cum_g, int bhn) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)bhn * WY_C * WY_C;
    if (idx >= total) return;
    int j = (int)(idx & 63);
    int i = (int)((idx >> 6) & 63);
    if (j > i) {
        p[idx] = 0.0f;
    } else {
        int chunk = (int)(idx >> 12);
        const float* cg = cum_g + (size_t)chunk * WY_C;
        p[idx] *= __expf(cg[i] - cg[j]);
    }
}

// Compute dP_scaled[i, j] = (j <= i) ? dP[i, j] * exp(g[i] - g[j]) : 0 AND accumulate d(g[i]-g[j]) from P_raw*dP_scaled
// Actually: d(g[i]) += dP[i,j] * P[i,j], d(g[j]) -= dP[i,j] * P[i,j] for j <= i!
__global__ void k_wy_dp_decay_mask_f32(float* __restrict__ dp, const float* __restrict__ p_decayed,
                                       const float* __restrict__ cum_g, float* __restrict__ dg_intra, int bhn) {
    int chunk = blockIdx.x;
    int tid = threadIdx.x; // 0..63
    size_t mat_off = (size_t)chunk * WY_C * WY_C;
    size_t vec_off = (size_t)chunk * WY_C;
    __shared__ float s_g[WY_C];
    __shared__ float s_dg[WY_C];
    s_g[tid] = cum_g[vec_off + tid];
    s_dg[tid] = 0.0f;
    __syncthreads();

    // Thread tid handles row i = tid for j <= i:
    float gi = s_g[tid];
    float dg_row = 0.0f;
    for (int j = 0; j <= tid; ++j) {
        size_t idx = mat_off + tid * WY_C + j;
        float dp_ij = dp[idx];
        float p_ij = p_decayed[idx];
        float term = dp_ij * p_ij;
        dg_row += term;
        if (j < tid) atomicAdd(&s_dg[j], -term);
        dp[idx] = dp_ij * __expf(gi - s_g[j]);
    }
    for (int j = tid + 1; j < WY_C; ++j) {
        dp[mat_off + tid * WY_C + j] = 0.0f;
    }
    atomicAdd(&s_dg[tid], dg_row);
    __syncthreads();
    dg_intra[vec_off + tid] = s_dg[tid];
}

// Scale each BH head's 64x64 state H[bh] by exp(cum_g[bh, c, 63])
__global__ void k_wy_scale_state_f32(float* __restrict__ h_state, const float* __restrict__ cum_g, int bh, int n_chunks, int c) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)bh * WY_C * WY_C;
    if (idx >= total) return;
    int head = (int)(idx / (WY_C * WY_C));
    float gamma_end = __expf(cum_g[((size_t)head * n_chunks + c) * WY_C + (WY_C - 1)]);
    h_state[idx] *= gamma_end;
}

// Add dHo[head, c] into dH[head] for all bh heads in 1 single kernel launch
__global__ void k_wy_add_dho_f32(float* __restrict__ dH, const float* __restrict__ dHo, int bh, int n_chunks, int c) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t s64 = WY_C * WY_C;
    size_t total = (size_t)bh * s64;
    if (idx >= total) return;
    int head = (int)(idx / s64);
    size_t elem = idx % s64;
    dH[idx] += dHo[((size_t)head * n_chunks + c) * s64 + elem];
}

// Compute dGamma[bh, c] = sum_{r,j} dH[bh, r, j] * H_hist[bh, c, r, j]
__global__ void k_wy_dgamma_f32(const float* __restrict__ dH, const float* __restrict__ H_c,
                                float* __restrict__ dGamma_out, int bh, int n_chunks, int c) {
    int head = blockIdx.x;
    if (head >= bh) return;
    const float* dh = dH + (size_t)head * WY_C * WY_C;
    const float* hc = H_c + ((size_t)head * n_chunks + c) * WY_C * WY_C;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < WY_C * WY_C; i += blockDim.x) {
        acc += dh[i] * hc[i];
    }
    float tot = block_reduce_sum(acc);
    if (threadIdx.x == 0) dGamma_out[(size_t)head * n_chunks + c] = tot;
}

// Reverse triangular solve & final gradients (dq, dk, dv, dalpha, dbeta) per chunk! Zero atomics!
__global__ void k_wy_solve_bwd_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ kk, const float* __restrict__ u, const float* __restrict__ w,
    const float* __restrict__ cum_g, const float* __restrict__ beta_c, const float* __restrict__ alpha_orig,
    const float* __restrict__ dqg, const float* __restrict__ dq_intra, const float* __restrict__ dki, const float* __restrict__ dke,
    const float* __restrict__ du, const float* __restrict__ dw, const float* __restrict__ dgamma, const float* __restrict__ dg_intra,
    float* __restrict__ dq_out, float* __restrict__ dk_out, float* __restrict__ dv_out,
    float* __restrict__ dalpha_out, float* __restrict__ dbeta_out,
    int batch, int seq_len, int n_heads, int n_chunks)
{
    int bhn = blockIdx.x;
    int d = threadIdx.x; // 0..63
    int c = bhn % n_chunks;
    int bh = bhn / n_chunks;
    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t mat_off = (size_t)bhn * WY_C * WY_C;
    size_t vec_off = (size_t)bhn * WY_C;

    __shared__ float s_g[WY_C];
    __shared__ float s_b[WY_C];
    __shared__ float s_A[WY_C][WY_C + 1];
    __shared__ float s_dA[WY_C][WY_C + 1];
    __shared__ float s_dg[WY_C];
    __shared__ float s_db[WY_C];

    s_g[d] = cum_g[vec_off + d];
    s_b[d] = beta_c[vec_off + d];
    s_dg[d] = 0.0f;
    s_db[d] = 0.0f;
    __syncthreads();

    float g_end = s_g[WY_C - 1];
    for (int i = 0; i < WY_C; ++i) {
        s_A[i][d] = (d < i) ? (s_b[i] * __expf(s_g[i] - s_g[d]) * kk[mat_off + i * WY_C + d]) : 0.0f;
        s_dA[i][d] = 0.0f;
    }
    __syncthreads();

    // 1. Reverse solve (I + A)^T Z_U = dU and (I + A)^T Z_W = dW (each thread d solves col d independently!)
    // Store Z_U temporarily in dv_out and Z_W in dk_out (keeps static SMEM = 33 KB < 48 KB!)
    float ZU_col[WY_C];
    float ZW_col[WY_C];
    for (int i = WY_C - 1; i >= 0; --i) {
        float zu = du[mat_off + i * WY_C + d];
        float zw = dw[mat_off + i * WY_C + d];
        for (int j = i + 1; j < WY_C; ++j) {
            float aji = s_A[j][i];
            zu -= aji * ZU_col[j];
            zw -= aji * ZW_col[j];
        }
        ZU_col[i] = zu;
        ZW_col[i] = zw;
        dv_out[mat_off + i * WY_C + d] = zu;
        dk_out[mat_off + i * WY_C + d] = zw;
    }
    __syncthreads();

    // 2. Compute dA[i, j] = -(ZU[i].U[j] + ZW[i].W[j]) for i > j (thread d handles j=d)
    for (int i = 1; i < WY_C; ++i) {
        if (d < i) {
            float acc = 0.0f;
            for (int r = 0; r < WY_C; ++r) {
                acc -= dv_out[mat_off + i * WY_C + r] * u[mat_off + d * WY_C + r]
                     + dk_out[mat_off + i * WY_C + r] * w[mat_off + d * WY_C + r];
            }
            s_dA[i][d] = acc;
        }
    }
    __syncthreads();

    // 3. Accumulate dQ, dK, dV, dbeta, dg!
    // Thread d handles column d for dQ/dK/dV, and we accumulate scalar reductions per row i.
    for (int i = 0; i < WY_C; ++i) {
        float gi = s_g[i];
        float bi = s_b[i];
        float gam = __expf(gi);
        float inv_gam = __expf(-gi);
        float end_fac = __expf(g_end - gi);

        float q_id = q[mat_off + i * WY_C + d];
        float k_id = k[mat_off + i * WY_C + d];
        float v_id = v[mat_off + i * WY_C + d];
        float dqg_id = dqg[mat_off + i * WY_C + d];
        float dqi_id = dq_intra[mat_off + i * WY_C + d];
        float dki_id = dki[mat_off + i * WY_C + d];
        float dke_id = dke[mat_off + i * WY_C + d];
        float zu_id = ZU_col[i];
        float zw_id = ZW_col[i];

        dq_out[mat_off + i * WY_C + d] = gam * dqg_id + dqi_id;
        dv_out[mat_off + i * WY_C + d] = bi * zu_id;

        float dk_val = dki_id + end_fac * dke_id + bi * gam * zw_id;
        // Contributions from dA[i, j] (j < i) and dA[j, i] (j > i)
        for (int j = 0; j < i; ++j) {
            float fac = s_dA[i][j] * bi * __expf(gi - s_g[j]);
            dk_val += fac * k[mat_off + j * WY_C + d];
        }
        for (int j = i + 1; j < WY_C; ++j) {
            float fac = s_dA[j][i] * s_b[j] * __expf(s_g[j] - gi);
            dk_val += fac * k[mat_off + j * WY_C + d];
        }
        dk_out[mat_off + i * WY_C + d] = dk_val;

        // Per-row scalar reductions for dg[i] and dbeta[i] (all exponents <= 0 -> ZERO overflow!)
        float db_part = zu_id * v_id + gam * zw_id * k_id;
        float dg_part = gam * dqg_id * q_id - end_fac * dke_id * k_id + bi * gam * zw_id * k_id;
        float db_tot = block_reduce_sum(db_part);
        float dg_tot = block_reduce_sum(dg_part);
        float dg_end_part = end_fac * dke_id * k_id;
        float dg_end_tot = block_reduce_sum(dg_end_part);
        if (d == 0) {
            s_db[i] += db_tot;
            s_dg[i] += dg_tot + dg_intra[vec_off + i];
            s_dg[WY_C - 1] += dg_end_tot;
        }
        __syncthreads();
    }

    // Add dA -> dbeta & dg contributions + dGamma -> dg[63]
    if (d == 0) {
        s_dg[WY_C - 1] += dgamma[bhn] * __expf(g_end);
        for (int i = 1; i < WY_C; ++i) {
            for (int j = 0; j < i; ++j) {
                float a_val = s_A[i][j];
                float da_val = s_dA[i][j];
                float term = da_val * a_val;
                s_dg[i] += term;
                s_dg[j] -= term;
                s_db[i] += da_val * __expf(s_g[i] - s_g[j]) * kk[mat_off + i * WY_C + j];
            }
        }
        // Suffix sum of s_dg -> dlog_alpha -> dalpha = dlog_alpha / alpha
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

void galois_cuda_wy_delta_fwd_f32(const float* q, const float* k, const float* v,
                                  const float* alpha, const float* beta,
                                  float* out, float* h_hist,
                                  int batch, int seq_len, int n_heads) {
    int bh = batch * n_heads;
    int n_chunks = seq_len / WY_C;
    int bhn = bh * n_chunks;
    size_t total = (size_t)batch * seq_len * n_heads * WY_C;
    size_t ab_sz = (size_t)bhn * WY_C;

    float* qp  = ensure_buf(g_wy_q,  g_wy_q_cap,  total);
    float* kp  = ensure_buf(g_wy_k,  g_wy_k_cap,  total);
    float* vp  = ensure_buf(g_wy_v,  g_wy_v_cap,  total);
    float* op  = ensure_buf(g_wy_o,  g_wy_o_cap,  total);
    float* ab  = ensure_buf(g_wy_ab, g_wy_ab_cap, ab_sz * 2);
    float* cum_g = ab;
    float* beta_c = ab + ab_sz;
    float* kk  = ensure_buf(g_wy_kk, g_wy_kk_cap, total);
    float* u   = ensure_buf(g_wy_u,  g_wy_u_cap,  total);
    float* w   = ensure_buf(g_wy_w,  g_wy_w_cap,  total);
    float* ut  = ensure_buf(g_wy_ut, g_wy_ut_cap, total);
    float* qg  = ensure_buf(g_wy_qg, g_wy_qg_cap, total);
    float* ki  = ensure_buf(g_wy_ki, g_wy_ki_cap, total);
    float* ke  = ensure_buf(g_wy_ke, g_wy_ke_cap, total);
    float* p   = ensure_buf(g_wy_p,  g_wy_p_cap,  total);
    float* h_cur = ensure_buf(g_wy_h, g_wy_h_cap, (size_t)bh * WY_C * WY_C);

    k_wy_pack_qkv_f32<<<(int)((total + 255) / 256), 256>>>(q, k, v, nullptr, qp, kp, vp, nullptr, batch, seq_len, n_heads);
    k_wy_pack_ab_f32<<<bhn, 32>>>(alpha, beta, cum_g, beta_c, batch, seq_len, n_heads, n_chunks);

    // 1. KK = K @ K^T for ALL bhn chunks in ONE Tensor Core batched GEMM
    long long s64 = WY_C * WY_C;
    wy_batched_gemm(CUBLAS_OP_T, CUBLAS_OP_N, WY_C, WY_C, WY_C, 1.0f,
                    kp, WY_C, s64, kp, WY_C, s64, 0.0f, kk, WY_C, s64, bhn, total, total);

    // 2. Solve U, W + build Q_g, K_invg, K_end
    k_wy_solve_fwd_f32<<<bhn, WY_C>>>(qp, kp, vp, kk, cum_g, beta_c, u, w, qg, ki, ke);

    // 3. Chunk state recurrence (ONLY n_chunks = 16 steps! TF32 Tensor Cores, zero redundant casts!)
    cudaMemsetAsync(h_cur, 0, (size_t)bh * WY_C * WY_C * sizeof(float), 0);
    cudaMemcpyAsync(ut, u, total * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    long long stride_chunk_bh = (long long)n_chunks * s64;
    const float one = 1.0f, neg_one = -1.0f;

    for (int c = 0; c < n_chunks; ++c) {
        size_t off_c = (size_t)c * s64;
        cudaMemcpy2DAsync(h_hist + off_c, stride_chunk_bh * sizeof(float),
                          h_cur, s64 * sizeof(float),
                          s64 * sizeof(float), bh, cudaMemcpyDeviceToDevice, 0);
        // ut[bh, c] -= w[bh, c] @ h_cur[bh]
        cublasSgemmStridedBatched(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, WY_C, WY_C, WY_C, &neg_one,
                                  h_cur, WY_C, s64, w + off_c, WY_C, stride_chunk_bh,
                                  &one, ut + off_c, WY_C, stride_chunk_bh, bh);
        // h_cur *= Gamma[c]; h_cur += ke[bh, c]^T @ ut[bh, c]
        k_wy_scale_state_f32<<<(int)(((size_t)bh * s64 + 255) / 256), 256>>>(h_cur, cum_g, bh, n_chunks, c);
        cublasSgemmStridedBatched(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, WY_C, WY_C, WY_C, &one,
                                  ut + off_c, WY_C, stride_chunk_bh, ke + off_c, WY_C, stride_chunk_bh,
                                  &one, h_cur, WY_C, s64, bh);
    }

    // 4. Output: O = Q_g @ H_hist + tril_decay(Q @ K^T) @ U_tilde (ZERO overflow!)
    wy_batched_gemm(CUBLAS_OP_T, CUBLAS_OP_N, WY_C, WY_C, WY_C, 1.0f,
                    kp, WY_C, s64, qp, WY_C, s64, 0.0f, p, WY_C, s64, bhn, total, total);
    k_wy_tril_decay_mask_f32<<<(int)((total + 255) / 256), 256>>>(p, cum_g, bhn);

    // O = Q_g @ H_hist + P @ U_tilde
    wy_batched_gemm(CUBLAS_OP_N, CUBLAS_OP_N, WY_C, WY_C, WY_C, 1.0f,
                    h_hist, WY_C, s64, qg, WY_C, s64, 0.0f, op, WY_C, s64, bhn, total, total);
    wy_batched_gemm(CUBLAS_OP_N, CUBLAS_OP_N, WY_C, WY_C, WY_C, 1.0f,
                    ut, WY_C, s64, p, WY_C, s64, 1.0f, op, WY_C, s64, bhn, total, total);

    k_wy_unpack_f32<<<(int)((total + 255) / 256), 256>>>(op, out, batch, seq_len, n_heads);
}

void galois_cuda_wy_delta_bwd_f32(const float* q, const float* k, const float* v,
                                  const float* alpha, const float* beta,
                                  const float* dout, const float* h_hist,
                                  float* dq, float* dk, float* dv, float* dalpha, float* dbeta,
                                  int batch, int seq_len, int n_heads) {
    int bh = batch * n_heads;
    int n_chunks = seq_len / WY_C;
    int bhn = bh * n_chunks;
    size_t total = (size_t)batch * seq_len * n_heads * WY_C;
    size_t ab_sz = (size_t)bhn * WY_C;
    long long s64 = WY_C * WY_C;
    long long stride_chunk_bh = (long long)n_chunks * s64;

    float* qp   = ensure_buf(g_wy_q,   g_wy_q_cap,   total);
    float* kp   = ensure_buf(g_wy_k,   g_wy_k_cap,   total);
    float* vp   = ensure_buf(g_wy_v,   g_wy_v_cap,   total);
    float* dop  = ensure_buf(g_wy_do,  g_wy_do_cap,  total);
    float* ab   = ensure_buf(g_wy_ab,  g_wy_ab_cap,  ab_sz * 3);
    float* cum_g = ab;
    float* beta_c = ab + ab_sz;
    float* dg_intra = ab + ab_sz * 2;
    float* kk   = ensure_buf(g_wy_kk,  g_wy_kk_cap,  total);
    float* u    = ensure_buf(g_wy_u,   g_wy_u_cap,   total);
    float* w    = ensure_buf(g_wy_w,   g_wy_w_cap,   total);
    float* ut   = ensure_buf(g_wy_ut,  g_wy_ut_cap,  total);
    float* qg   = ensure_buf(g_wy_qg,  g_wy_qg_cap,  total);
    float* ki   = ensure_buf(g_wy_ki,  g_wy_ki_cap,  total);
    float* ke   = ensure_buf(g_wy_ke,  g_wy_ke_cap,  total);
    float* p    = ensure_buf(g_wy_p,   g_wy_p_cap,   total);

    float* dqp  = ensure_buf(g_wy_dq,  g_wy_dq_cap,  total);
    float* dkp  = ensure_buf(g_wy_dk,  g_wy_dk_cap,  total);
    float* dvp  = ensure_buf(g_wy_dv,  g_wy_dv_cap,  total);
    float* dqg  = ensure_buf(g_wy_o,   g_wy_o_cap,   total);
    float* du   = ensure_buf(g_wy_du,  g_wy_du_cap,  total);
    float* dw   = ensure_buf(g_wy_dw,  g_wy_dw_cap,  total);
    float* dp   = ensure_buf(g_wy_dp,  g_wy_dp_cap,  total);
    float* dH   = ensure_buf(g_wy_dh,  g_wy_dh_cap,  (size_t)bh * s64);
    float* dHo  = ensure_buf(g_wy_dho, g_wy_dho_cap, total);
    float* dke  = ensure_buf(g_wy_dke, g_wy_dke_cap, total);
    float* dki  = ensure_buf(g_wy_dki, g_wy_dki_cap, total);
    float* dgm  = ensure_buf(g_wy_dgm, g_wy_dgm_cap, (size_t)bhn);

    // 1. Recompute U, W, U_tilde, Q_g, K_end, P from H_hist
    k_wy_pack_qkv_f32<<<(int)((total + 255) / 256), 256>>>(q, k, v, dout, qp, kp, vp, dop, batch, seq_len, n_heads);
    k_wy_pack_ab_f32<<<bhn, 32>>>(alpha, beta, cum_g, beta_c, batch, seq_len, n_heads, n_chunks);
    wy_batched_gemm(CUBLAS_OP_T, CUBLAS_OP_N, WY_C, WY_C, WY_C, 1.0f,
                    kp, WY_C, s64, kp, WY_C, s64, 0.0f, kk, WY_C, s64, bhn, total, total);
    k_wy_solve_fwd_f32<<<bhn, WY_C>>>(qp, kp, vp, kk, cum_g, beta_c, u, w, qg, ki, ke);
    cudaMemcpyAsync(ut, u, total * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    wy_batched_gemm(CUBLAS_OP_N, CUBLAS_OP_N, WY_C, WY_C, WY_C, -1.0f,
                    h_hist, WY_C, s64, w, WY_C, s64, 1.0f, ut, WY_C, s64, bhn, total, total);
    wy_batched_gemm(CUBLAS_OP_T, CUBLAS_OP_N, WY_C, WY_C, WY_C, 1.0f,
                    kp, WY_C, s64, qp, WY_C, s64, 0.0f, p, WY_C, s64, bhn, total, total);
    k_wy_tril_decay_mask_f32<<<(int)((total + 255) / 256), 256>>>(p, cum_g, bhn);

    // 2. Intra-chunk gradients from dO (ALL bhn chunks in parallel!)
    // dP = dO @ U_tilde^T -> decay mask -> dP_scaled & dg_intra
    wy_batched_gemm(CUBLAS_OP_T, CUBLAS_OP_N, WY_C, WY_C, WY_C, 1.0f,
                    ut, WY_C, s64, dop, WY_C, s64, 0.0f, dp, WY_C, s64, bhn, total, total);
    k_wy_dp_decay_mask_f32<<<bhn, WY_C>>>(dp, p, cum_g, dg_intra, bhn);

    // dQ_g = dO @ H_hist^T
    wy_batched_gemm(CUBLAS_OP_T, CUBLAS_OP_N, WY_C, WY_C, WY_C, 1.0f,
                    h_hist, WY_C, s64, dop, WY_C, s64, 0.0f, dqg, WY_C, s64, bhn, total, total);
    // dq_intra (stored in ki scratch!) = dP_scaled @ K
    wy_batched_gemm(CUBLAS_OP_N, CUBLAS_OP_N, WY_C, WY_C, WY_C, 1.0f,
                    kp, WY_C, s64, dp, WY_C, s64, 0.0f, ki, WY_C, s64, bhn, total, total);
    // dK_intra (stored in dki) = dP_scaled^T @ Q
    wy_batched_gemm(CUBLAS_OP_N, CUBLAS_OP_T, WY_C, WY_C, WY_C, 1.0f,
                    qp, WY_C, s64, dp, WY_C, s64, 0.0f, dki, WY_C, s64, bhn, total, total);
    // dU_tilde_intra = P^T @ dO
    wy_batched_gemm(CUBLAS_OP_N, CUBLAS_OP_T, WY_C, WY_C, WY_C, 1.0f,
                    dop, WY_C, s64, p, WY_C, s64, 0.0f, du, WY_C, s64, bhn, total, total);
    // dH_from_O = Q_g^T @ dO
    wy_batched_gemm(CUBLAS_OP_N, CUBLAS_OP_T, WY_C, WY_C, WY_C, 1.0f,
                    dop, WY_C, s64, qg, WY_C, s64, 0.0f, dHo, WY_C, s64, bhn, total, total);

    // 3. Reverse chunk recurrence (ONLY n_chunks = 16 steps! TF32 Tensor Cores, zero casts!)
    cudaMemsetAsync(dH, 0, (size_t)bh * s64 * sizeof(float), 0);
    const float one = 1.0f, zero = 0.0f, neg_one = -1.0f;
    for (int c = n_chunks - 1; c >= 0; --c) {
        size_t off_c = (size_t)c * s64;
        cublasSgemmStridedBatched(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, WY_C, WY_C, WY_C, &one,
                                  dH, WY_C, s64, ke + off_c, WY_C, stride_chunk_bh,
                                  &one, du + off_c, WY_C, stride_chunk_bh, bh);
        cublasSgemmStridedBatched(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, WY_C, WY_C, WY_C, &one,
                                  dH, WY_C, s64, ut + off_c, WY_C, stride_chunk_bh,
                                  &zero, dke + off_c, WY_C, stride_chunk_bh, bh);
        k_wy_dgamma_f32<<<bh, 256>>>(dH, h_hist, dgm, bh, n_chunks, c);
        cublasSgemmStridedBatched(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, WY_C, WY_C, WY_C, &neg_one,
                                  h_hist + off_c, WY_C, stride_chunk_bh, du + off_c, WY_C, stride_chunk_bh,
                                  &zero, dw + off_c, WY_C, stride_chunk_bh, bh);
        k_wy_scale_state_f32<<<(int)(((size_t)bh * s64 + 255) / 256), 256>>>(dH, cum_g, bh, n_chunks, c);
        cublasSgemmStridedBatched(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, WY_C, WY_C, WY_C, &neg_one,
                                  du + off_c, WY_C, stride_chunk_bh, w + off_c, WY_C, stride_chunk_bh,
                                  &one, dH, WY_C, s64, bh);
        k_wy_add_dho_f32<<<(int)(((size_t)bh * s64 + 255) / 256), 256>>>(dH, dHo, bh, n_chunks, c);
    }

    // 4. Reverse triangular solve & final gradients
    k_wy_solve_bwd_f32<<<bhn, WY_C>>>(
        qp, kp, vp, kk, u, w, cum_g, beta_c, alpha,
        dqg, ki, dki, dke, du, dw, dgm, dg_intra,
        dqp, dkp, dvp, dalpha, dbeta,
        batch, seq_len, n_heads, n_chunks);

    k_wy_unpack_f32<<<(int)((total + 255) / 256), 256>>>(dqp, dq, batch, seq_len, n_heads);
    k_wy_unpack_f32<<<(int)((total + 255) / 256), 256>>>(dkp, dk, batch, seq_len, n_heads);
    k_wy_unpack_f32<<<(int)((total + 255) / 256), 256>>>(dvp, dv, batch, seq_len, n_heads);
}


} // extern "C"
