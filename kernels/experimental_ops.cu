// kernels/experimental_ops.cu — Lifting-DSCA, MoE/Looped/PKM FFN, Clifford Cl(3,0), Engram v2, H-Net, mHC, BF16 Tape
#include "common.cuh"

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

// =============================================================================
// FFN-Replacement Kernels (Looped FiLM, Shared Block-MoE, Block Product-Key)
// =============================================================================

__global__ void k_film_fwd_f32(
    const float* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ out, int rows, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx < total) {
        int c = idx % dim;
        out[idx] = x[idx] * gamma[c] + beta[c];
    }
}

__global__ void k_film_bwd_dx_f32(
    const float* __restrict__ gamma, const float* __restrict__ dout,
    float* __restrict__ dx, int rows, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx < total) {
        int c = idx % dim;
        dx[idx] = dout[idx] * gamma[c];
    }
}

__global__ void k_film_bwd_gb_f32(
    const float* __restrict__ x, const float* __restrict__ dout,
    float* __restrict__ dgamma, float* __restrict__ dbeta, int rows, int dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    int r0 = blockIdx.y * 128;
    int r1 = min(r0 + 128, rows);
    float sg = 0.0f, sb = 0.0f;
    for (int r = r0; r < r1; ++r) {
        float dy = dout[r * dim + c];
        sg += dy * x[r * dim + c];
        sb += dy;
    }
    atomicAdd(&dgamma[c], sg);
    if (dbeta != nullptr) atomicAdd(&dbeta[c], sb);
}

__global__ void k_vec_scale_add_fwd_f32(
    const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ scale,
    float* __restrict__ out, int rows, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx < total) {
        int c = idx % dim;
        out[idx] = a[idx] + b[idx] * scale[c];
    }
}

__global__ void k_scale_rows_fwd_f32(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out, int rows, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx < total) {
        int r = idx / dim;
        out[idx] = x[idx] * w[r];
    }
}

__global__ void k_scale_rows_bwd_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ dout,
    float* __restrict__ dx, float* __restrict__ dw, int rows, int dim)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    float wr = w[r];
    float local_dot = 0.0f;
    int base = r * dim;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float dy = dout[base + c];
        dx[base + c] = dy * wr;
        local_dot += dy * x[base + c];
    }
    __shared__ float s_red[256];
    s_red[threadIdx.x] = local_dot;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) dw[r] = s_red[0];
}

__global__ void k_split_halves_f32(
    const float* __restrict__ x, float* __restrict__ x1, float* __restrict__ x2,
    int rows, int half_d)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * half_d;
    if (idx < total) {
        int r = idx / half_d;
        int c = idx % half_d;
        x1[idx] = x[r * (2 * half_d) + c];
        x2[idx] = x[r * (2 * half_d) + half_d + c];
    }
}

__global__ void k_concat_halves_f32(
    const float* __restrict__ x1, const float* __restrict__ x2, float* __restrict__ out,
    int rows, int half_d)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * half_d;
    if (idx < total) {
        int r = idx / half_d;
        int c = idx % half_d;
        out[r * (2 * half_d) + c] = x1[idx];
        out[r * (2 * half_d) + half_d + c] = x2[idx];
    }
}

// Product-Key Top-K (K=8, M=32 => 1024 slots). Exact Top-K of s1[i] + s2[j].
__global__ void k_pkm_topk8_fwd_f32(
    const float* __restrict__ s1, const float* __restrict__ s2,
    int* __restrict__ out_idx, float* __restrict__ out_w, int rows, int M)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows) return;
    const float* a = s1 + t * M;
    const float* b = s2 + t * M;

    int top_i[8], top_j[8];
    float top_a[8], top_b[8];
    for (int k = 0; k < 8; ++k) {
        top_i[k] = 0; top_j[k] = 0;
        top_a[k] = -1e30f; top_b[k] = -1e30f;
    }
    for (int m = 0; m < M; ++m) {
        float va = a[m];
        if (va > top_a[7]) {
            int pos = 7;
            while (pos > 0 && va > top_a[pos - 1]) {
                top_a[pos] = top_a[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_a[pos] = va; top_i[pos] = m;
        }
        float vb = b[m];
        if (vb > top_b[7]) {
            int pos = 7;
            while (pos > 0 && vb > top_b[pos - 1]) {
                top_b[pos] = top_b[pos - 1];
                top_j[pos] = top_j[pos - 1];
                --pos;
            }
            top_b[pos] = vb; top_j[pos] = m;
        }
    }

    int best_idx[8];
    float best_sc[8];
    for (int k = 0; k < 8; ++k) { best_idx[k] = 0; best_sc[k] = -1e30f; }
    for (int p = 0; p < 8; ++p) {
        for (int q = 0; q < 8; ++q) {
            float sc = top_a[p] + top_b[q];
            if (sc > best_sc[7]) {
                int slot = top_i[p] * M + top_j[q];
                int pos = 7;
                while (pos > 0 && sc > best_sc[pos - 1]) {
                    best_sc[pos] = best_sc[pos - 1];
                    best_idx[pos] = best_idx[pos - 1];
                    --pos;
                }
                best_sc[pos] = sc; best_idx[pos] = slot;
            }
        }
    }
    float mx = best_sc[0];
    float sum_e = 0.0f;
    float ex[8];
    for (int k = 0; k < 8; ++k) {
        ex[k] = expf(best_sc[k] - mx);
        sum_e += ex[k];
    }
    float inv = 1.0f / (sum_e + 1e-12f);
    for (int k = 0; k < 8; ++k) {
        out_idx[t * 8 + k] = best_idx[k];
        out_w[t * 8 + k] = ex[k] * inv;
    }
}

__global__ void k_pkm_topk8_bwd_f32(
    const int* __restrict__ idx, const float* __restrict__ w, const float* __restrict__ dw,
    float* __restrict__ ds1, float* __restrict__ ds2, int rows, int M)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows) return;
    float* g1 = ds1 + t * M;
    float* g2 = ds2 + t * M;
    for (int m = 0; m < M; ++m) { g1[m] = 0.0f; g2[m] = 0.0f; }
    float dot = 0.0f;
    for (int k = 0; k < 8; ++k) dot += w[t * 8 + k] * dw[t * 8 + k];
    for (int k = 0; k < 8; ++k) {
        float dsc = w[t * 8 + k] * (dw[t * 8 + k] - dot);
        int slot = idx[t * 8 + k];
        int i = slot / M;
        int j = slot % M;
        g1[i] += dsc;
        g2[j] += dsc;
    }
}

__global__ void k_pkm_val_fwd_f32(
    const float* __restrict__ val_bank, const int* __restrict__ idx,
    const float* __restrict__ w, const float* __restrict__ u,
    float* __restrict__ out, int rows, int dim, int r_rank)
{
    int t = blockIdx.x;
    if (t >= rows) return;
    __shared__ int s_idx[8];
    __shared__ float s_w[8];
    __shared__ float s_u[16];
    if (threadIdx.x < 8) {
        s_idx[threadIdx.x] = idx[t * 8 + threadIdx.x];
        s_w[threadIdx.x] = w[t * 8 + threadIdx.x];
    }
    if (threadIdx.x < r_rank) {
        s_u[threadIdx.x] = u[t * r_rank + threadIdx.x];
    }
    __syncthreads();

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int slot = s_idx[k];
            float wk = s_w[k];
            size_t base = (size_t)slot * r_rank * dim + c;
            float inner = 0.0f;
            for (int p = 0; p < r_rank; ++p) {
                inner += s_u[p] * val_bank[base + (size_t)p * dim];
            }
            acc += wk * inner;
        }
        out[t * dim + c] = acc;
    }
}

__global__ void k_pkm_val_bwd_f32(
    const float* __restrict__ val_bank, const int* __restrict__ idx,
    const float* __restrict__ w, const float* __restrict__ u, const float* __restrict__ dout,
    float* __restrict__ d_val_bank, float* __restrict__ dw, float* __restrict__ du,
    int rows, int dim, int r_rank)
{
    int t = blockIdx.x;
    if (t >= rows) return;
    __shared__ int s_idx[8];
    __shared__ float s_w[8];
    __shared__ float s_u[16];
    __shared__ float s_du[16];
    __shared__ float s_red[256];

    if (threadIdx.x < 8) {
        s_idx[threadIdx.x] = idx[t * 8 + threadIdx.x];
        s_w[threadIdx.x] = w[t * 8 + threadIdx.x];
    }
    if (threadIdx.x < r_rank) {
        s_u[threadIdx.x] = u[t * r_rank + threadIdx.x];
        s_du[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int k = 0; k < 8; ++k) {
        int slot = s_idx[k];
        float wk = s_w[k];
        float dw_k_acc = 0.0f;
        for (int p = 0; p < r_rank; ++p) {
            float up = s_u[p];
            float coeff = wk * up;
            size_t base = ((size_t)slot * r_rank + p) * dim;
            float local_dot = 0.0f;
            for (int c = threadIdx.x; c < dim; c += blockDim.x) {
                float dy = dout[t * dim + c];
                local_dot += dy * val_bank[base + c];
                atomicAdd(&d_val_bank[base + c], coeff * dy);
            }
            s_red[threadIdx.x] = local_dot;
            __syncthreads();
            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                float dot_kp = s_red[0];
                dw_k_acc += up * dot_kp;
                s_du[p] += wk * dot_kp;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) dw[t * 8 + k] = dw_k_acc;
    }
    if (threadIdx.x < r_rank) {
        du[t * r_rank + threadIdx.x] = s_du[threadIdx.x];
    }
}

void galois_cuda_film_fwd_f32(const float* x, const float* gamma, const float* beta, float* out, int rows, int dim) {
    int n = rows * dim;
    k_film_fwd_f32<<<(n + 255) / 256, 256>>>(x, gamma, beta, out, rows, dim);
}

void galois_cuda_film_bwd_f32(const float* x, const float* gamma, const float* dout, float* dx, float* dgamma, float* dbeta, int rows, int dim) {
    int n = rows * dim;
    k_film_bwd_dx_f32<<<(n + 255) / 256, 256>>>(gamma, dout, dx, rows, dim);
    dim3 grid((dim + 63) / 64, (rows + 127) / 128);
    k_film_bwd_gb_f32<<<grid, 64>>>(x, dout, dgamma, dbeta, rows, dim);
}

void galois_cuda_vec_scale_add_fwd_f32(const float* a, const float* b, const float* scale, float* out, int rows, int dim) {
    int n = rows * dim;
    k_vec_scale_add_fwd_f32<<<(n + 255) / 256, 256>>>(a, b, scale, out, rows, dim);
}

void galois_cuda_vec_scale_bwd_f32(const float* b, const float* scale, const float* dout, float* db, float* dscale, int rows, int dim) {
    int n = rows * dim;
    k_film_bwd_dx_f32<<<(n + 255) / 256, 256>>>(scale, dout, db, rows, dim);
    dim3 grid((dim + 63) / 64, (rows + 127) / 128);
    k_film_bwd_gb_f32<<<grid, 64>>>(b, dout, dscale, nullptr, rows, dim);
}

void galois_cuda_scale_rows_fwd_f32(const float* x, const float* w, float* out, int rows, int dim) {
    int n = rows * dim;
    k_scale_rows_fwd_f32<<<(n + 255) / 256, 256>>>(x, w, out, rows, dim);
}

void galois_cuda_scale_rows_bwd_f32(const float* x, const float* w, const float* dout, float* dx, float* dw, int rows, int dim) {
    k_scale_rows_bwd_f32<<<rows, 256>>>(x, w, dout, dx, dw, rows, dim);
}

void galois_cuda_split_halves_f32(const float* x, float* x1, float* x2, int rows, int half_d) {
    int n = rows * half_d;
    k_split_halves_f32<<<(n + 255) / 256, 256>>>(x, x1, x2, rows, half_d);
}

void galois_cuda_concat_halves_f32(const float* x1, const float* x2, float* out, int rows, int half_d) {
    int n = rows * half_d;
    k_concat_halves_f32<<<(n + 255) / 256, 256>>>(x1, x2, out, rows, half_d);
}

void galois_cuda_pkm_fwd_f32(
    const float* s1, const float* s2, const float* val_bank, const float* u,
    int* out_idx, float* out_w, float* out, int rows, int dim, int M, int r_rank)
{
    k_pkm_topk8_fwd_f32<<<(rows + 255) / 256, 256>>>(s1, s2, out_idx, out_w, rows, M);
    k_pkm_val_fwd_f32<<<rows, 256>>>(val_bank, out_idx, out_w, u, out, rows, dim, r_rank);
}

void galois_cuda_pkm_bwd_f32(
    const float* val_bank, const int* idx, const float* w, const float* u, const float* dout,
    float* d_val_bank, float* du, float* ds1, float* ds2, int rows, int dim, int M, int r_rank)
{
    float* dw = (float*)pool_alloc((size_t)rows * 8 * sizeof(float));
    k_pkm_val_bwd_f32<<<rows, 256>>>(val_bank, idx, w, u, dout, d_val_bank, dw, du, rows, dim, r_rank);
    k_pkm_topk8_bwd_f32<<<(rows + 255) / 256, 256>>>(idx, w, dw, ds1, ds2, rows, M);
    pool_free(dw);
}

void galois_cuda_moe_experts_fwd_f32(
    const float* h2,
    const int* tok_ids_host, const float* tok_wts_host, const int* offs_host,
    const float* const* w1_ptrs, const float* const* w2_ptrs,
    float* ffn_out,
    int rows, int dim, int d_e, int n_experts)
{
    int total = offs_host[n_experts];
    cudaMemset(ffn_out, 0, (size_t)rows * dim * sizeof(float));
    if (total == 0) return;

    int max_cnt = 0;
    for (int e = 0; e < n_experts; ++e) {
        int c = offs_host[e + 1] - offs_host[e];
        if (c > max_cnt) max_cnt = c;
    }

    float* x_all = (float*)pool_alloc((size_t)total * dim * sizeof(float));
    float* y_all = (float*)pool_alloc((size_t)total * dim * sizeof(float));
    float* u_scr = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* a_scr = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* w_dev = (float*)pool_alloc((size_t)total * sizeof(float));

    cudaMemcpy(w_dev, tok_wts_host, (size_t)total * sizeof(float), cudaMemcpyHostToDevice);
    galois_cuda_gather_rows_f32(h2, tok_ids_host, x_all, total, dim);

    for (int e = 0; e < n_experts; ++e) {
        int off = offs_host[e];
        int cnt = offs_host[e + 1] - off;
        if (cnt <= 0) continue;
        galois_cuda_linear_f32(x_all + (size_t)off * dim, w1_ptrs[e], u_scr, cnt, dim, d_e);
        galois_cuda_relu2_f32(u_scr, a_scr, (size_t)cnt * d_e);
        galois_cuda_linear_f32(a_scr, w2_ptrs[e], y_all + (size_t)off * dim, cnt, d_e, dim);
    }

    galois_cuda_scale_rows_fwd_f32(y_all, w_dev, y_all, total, dim);
    galois_cuda_scatter_add_rows_f32(y_all, tok_ids_host, ffn_out, total, dim);

    pool_free(w_dev);
    pool_free(a_scr);
    pool_free(u_scr);
    pool_free(y_all);
    pool_free(x_all);
}

void galois_cuda_moe_experts_bwd_f32(
    const float* h2, const float* dffn,
    const int* tok_ids_host, const float* tok_wts_host, const int* offs_host,
    const float* const* w1_ptrs, const float* const* w2_ptrs,
    float* const* gw1_ptrs, float* const* gw2_ptrs,
    float* dh2, float* dw_host,
    int rows, int dim, int d_e, int n_experts)
{
    int total = offs_host[n_experts];
    cudaMemset(dh2, 0, (size_t)rows * dim * sizeof(float));
    if (total == 0) return;

    int max_cnt = 0;
    for (int e = 0; e < n_experts; ++e) {
        int c = offs_host[e + 1] - offs_host[e];
        if (c > max_cnt) max_cnt = c;
    }

    float* x_all  = (float*)pool_alloc((size_t)total * dim * sizeof(float));
    float* dy_all = (float*)pool_alloc((size_t)total * dim * sizeof(float));
    float* dx_all = (float*)pool_alloc((size_t)total * dim * sizeof(float));
    float* u_scr  = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* a_scr  = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* y_scr  = (float*)pool_alloc((size_t)max_cnt * dim * sizeof(float));
    float* dy_u   = (float*)pool_alloc((size_t)max_cnt * dim * sizeof(float));
    float* da_scr = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* du_scr = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* w_dev  = (float*)pool_alloc((size_t)total * sizeof(float));
    float* dw_dev = (float*)pool_alloc((size_t)total * sizeof(float));

    cudaMemcpy(w_dev, tok_wts_host, (size_t)total * sizeof(float), cudaMemcpyHostToDevice);
    galois_cuda_gather_rows_f32(h2, tok_ids_host, x_all, total, dim);
    galois_cuda_gather_rows_f32(dffn, tok_ids_host, dy_all, total, dim);

    for (int e = 0; e < n_experts; ++e) {
        int off = offs_host[e];
        int cnt = offs_host[e + 1] - off;
        if (cnt <= 0) continue;
        const float* x_e = x_all + (size_t)off * dim;
        const float* dy_e = dy_all + (size_t)off * dim;
        float* dx_e = dx_all + (size_t)off * dim;

        galois_cuda_linear_f32(x_e, w1_ptrs[e], u_scr, cnt, dim, d_e);
        galois_cuda_relu2_f32(u_scr, a_scr, (size_t)cnt * d_e);
        galois_cuda_linear_f32(a_scr, w2_ptrs[e], y_scr, cnt, d_e, dim);

        galois_cuda_scale_rows_bwd_f32(y_scr, w_dev + off, dy_e, dy_u, dw_dev + off, cnt, dim);
        galois_cuda_linear_bwd_f32(dy_u, a_scr, w2_ptrs[e], da_scr, gw2_ptrs[e], cnt, d_e, dim);
        galois_cuda_relu2_bwd_f32(u_scr, da_scr, du_scr, (size_t)cnt * d_e);
        galois_cuda_linear_bwd_f32(du_scr, x_e, w1_ptrs[e], dx_e, gw1_ptrs[e], cnt, dim, d_e);
    }

    galois_cuda_scatter_add_rows_f32(dx_all, tok_ids_host, dh2, total, dim);
    cudaMemcpy(dw_host, dw_dev, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);

    pool_free(dw_dev);
    pool_free(w_dev);
    pool_free(du_scr);
    pool_free(da_scr);
    pool_free(dy_u);
    pool_free(y_scr);
    pool_free(a_scr);
    pool_free(u_scr);
    pool_free(dx_all);
    pool_free(dy_all);
    pool_free(x_all);
}

// =============================================================================
// Radical Non-FFN Primitives: Cl(3,0) Clifford Geometric Product & 2-Bit STE
// =============================================================================

// Exact Cl(3,0) multivector product: basis (1, e1, e2, e3, e23, e31, e12, e123)
// Normalized per 8-dim multivector (RMSNorm) before multiplication for bilinear stability.
__global__ void k_clifford3_fwd_f32(
    const float* __restrict__ u, const float* __restrict__ v, float* __restrict__ out,
    int n_mv)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_mv) return;
    int base = idx * 8;
    float a[8], b[8];
    float su = 0.0f, sv = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = u[base + i]; su += a[i] * a[i];
        b[i] = v[base + i]; sv += b[i] * b[i];
    }
    float iu = rsqrtf(su * 0.125f + 1e-6f);
    float iv = rsqrtf(sv * 0.125f + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) { a[i] *= iu; b[i] *= iv; }

    float a0=a[0], a1=a[1], a2=a[2], a3=a[3], a4=a[4], a5=a[5], a6=a[6], a7=a[7];
    float b0=b[0], b1=b[1], b2=b[2], b3=b[3], b4=b[4], b5=b[5], b6=b[6], b7=b[7];

    // Scalar (1)
    out[base + 0] = a0*b0 + a1*b1 + a2*b2 + a3*b3 - a4*b4 - a5*b5 - a6*b6 - a7*b7;
    // Vectors (e1, e2, e3): a0*vb + b0*va - (va x bb) - (ba x vb) - pa*bb - pb*ba
    out[base + 1] = a0*b1 + b0*a1 - (a2*b6 - a3*b5) - (a5*b3 - a6*b2) - a7*b4 - b7*a4;
    out[base + 2] = a0*b2 + b0*a2 - (a3*b4 - a1*b6) - (a6*b1 - a4*b3) - a7*b5 - b7*a5;
    out[base + 3] = a0*b3 + b0*a3 - (a1*b5 - a2*b4) - (a4*b2 - a5*b1) - a7*b6 - b7*a6;
    // Bivectors (e23, e31, e12): a0*bb + b0*ba + (va x vb) - (ba x bb) + pa*vb + pb*va
    out[base + 4] = a0*b4 + b0*a4 + (a2*b3 - a3*b2) - (a5*b6 - a6*b5) + a7*b1 + b7*a1;
    out[base + 5] = a0*b5 + b0*a5 + (a3*b1 - a1*b3) - (a6*b4 - a4*b6) + a7*b2 + b7*a2;
    out[base + 6] = a0*b6 + b0*a6 + (a1*b2 - a2*b1) - (a4*b5 - a5*b4) + a7*b3 + b7*a3;
    // Pseudoscalar (e123)
    out[base + 7] = a0*b7 + a7*b0 + a1*b4 + a2*b5 + a3*b6 + a4*b1 + a5*b2 + a6*b3;
}

__global__ void k_clifford3_bwd_f32(
    const float* __restrict__ u, const float* __restrict__ v, const float* __restrict__ dout,
    float* __restrict__ du, float* __restrict__ dv, int n_mv)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_mv) return;
    int base = idx * 8;
    float a[8], b[8], g[8];
    float su = 0.0f, sv = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = u[base + i]; su += a[i] * a[i];
        b[i] = v[base + i]; sv += b[i] * b[i];
        g[i] = dout[base + i];
    }
    float iu = rsqrtf(su * 0.125f + 1e-6f);
    float iv = rsqrtf(sv * 0.125f + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) { a[i] *= iu; b[i] *= iv; }

    float a0=a[0], a1=a[1], a2=a[2], a3=a[3], a4=a[4], a5=a[5], a6=a[6], a7=a[7];
    float b0=b[0], b1=b[1], b2=b[2], b3=b[3], b4=b[4], b5=b[5], b6=b[6], b7=b[7];
    float g0=g[0], g1=g[1], g2=g[2], g3=g[3], g4=g[4], g5=g[5], g6=g[6], g7=g[7];

    float da[8], db[8];
    da[0] = g0*b0 + g1*b1 + g2*b2 + g3*b3 + g4*b4 + g5*b5 + g6*b6 + g7*b7;
    da[1] = g0*b1 + g1*b0 + g2*b6 - g3*b5 + g5*(-b3) + g6*b2 + g4*b7 + g7*b4;
    da[2] = g0*b2 + g2*b0 - g1*b6 + g3*b4 + g4*b3 - g6*b1 + g5*b7 + g7*b5;
    da[3] = g0*b3 + g3*b0 + g1*b5 - g2*b4 - g4*b2 + g5*b1 + g6*b7 + g7*b6;
    da[4] = -g0*b4 - g1*b7 + g2*b3 - g3*b2 + g4*b0 + g5*b6 - g6*b5 + g7*b1;
    da[5] = -g0*b5 - g2*b7 - g1*b3 + g3*b1 - g4*b6 + g5*b0 + g6*b4 + g7*b2;
    da[6] = -g0*b6 - g3*b7 + g1*b2 - g2*b1 + g4*b5 - g5*b4 + g6*b0 + g7*b3;
    da[7] = -g0*b7 - g1*b4 - g2*b5 - g3*b6 + g4*b1 + g5*b2 + g6*b3 + g7*b0;

    db[0] = g0*a0 + g1*a1 + g2*a2 + g3*a3 + g4*a4 + g5*a5 + g6*a6 + g7*a7;
    db[1] = g0*a1 + g1*a0 - g2*a6 + g3*a5 + g5*a3 - g6*a2 + g4*a7 + g7*a4;
    db[2] = g0*a2 + g2*a0 + g1*a6 - g3*a4 - g4*a3 + g6*a1 + g5*a7 + g7*a5;
    db[3] = g0*a3 + g3*a0 - g1*a5 + g2*a4 + g4*a2 - g5*a1 + g6*a7 + g7*a6;
    db[4] = -g0*a4 - g1*a7 - g2*a3 + g3*a2 + g4*a0 - g5*a6 + g6*a5 + g7*a1;
    db[5] = -g0*a5 - g2*a7 + g1*a3 - g3*a1 + g4*a6 + g5*a0 - g6*a4 + g7*a2;
    db[6] = -g0*a6 - g3*a7 - g1*a2 + g2*a1 - g4*a5 + g5*a4 + g6*a0 + g7*a3;
    db[7] = -g0*a7 - g1*a4 - g2*a5 - g3*a6 + g4*a1 + g5*a2 + g6*a3 + g7*a0;

    // RMSNorm backward on a and b
    float dot_a = 0.0f, dot_b = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { dot_a += da[i] * a[i]; dot_b += db[i] * b[i]; }
    dot_a *= 0.125f; dot_b *= 0.125f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        du[base + i] = iu * (da[i] - a[i] * dot_a);
        dv[base + i] = iv * (db[i] - b[i] * dot_b);
    }
}

// Per-row 2-bit symmetric quantization ({-1.5, -0.5, +0.5, +1.5} * scale) for STE training
__global__ void k_quant2_per_row_f32(const float* __restrict__ w, float* __restrict__ wq, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* wr = w + (size_t)r * cols;
    float* qr = wq + (size_t)r * cols;
    float local_abs = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) local_abs += fabsf(wr[c]);
    __shared__ float s_red[256];
    s_red[threadIdx.x] = local_abs;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    // Optimal Gaussian 2-bit step ~ 0.996 * sigma, absmean ~ 0.798 * sigma => step ~ 1.25 * absmean
    float scale = (s_red[0] / (float)cols) * 1.25f + 1e-8f;
    float inv = 1.0f / scale;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float x = wr[c] * inv;
        float q;
        if (x >= 1.0f) q = 1.5f;
        else if (x >= 0.0f) q = 0.5f;
        else if (x >= -1.0f) q = -0.5f;
        else q = -1.5f;
        qr[c] = q * scale;
    }
}

void galois_cuda_clifford3_fwd_f32(const float* u, const float* v, float* out, int n_mv) {
    k_clifford3_fwd_f32<<<(n_mv + 255) / 256, 256>>>(u, v, out, n_mv);
}

void galois_cuda_clifford3_bwd_f32(const float* u, const float* v, const float* dout, float* du, float* dv, int n_mv) {
    k_clifford3_bwd_f32<<<(n_mv + 255) / 256, 256>>>(u, v, dout, du, dv, n_mv);
}

void galois_cuda_quant2_per_row_f32(const float* w, float* wq, int rows, int cols) {
    k_quant2_per_row_f32<<<rows, 256>>>(w, wq, rows, cols);
}

// =============================================================================
// Context-Dependent Cosine Gate for Engram v2:
//   alpha_r = sigmoid( (RMSNorm(h_r) . RMSNorm(e_r)) / sqrt(d) )
//   out[r, c] = x[r, c] + alpha_r * scale[c] * e[r, c]
// =============================================================================

__global__ void k_ctx_gate_add_fwd_f32(
    const float* __restrict__ x, const float* __restrict__ h,
    const float* __restrict__ e, const float* __restrict__ scale,
    float* __restrict__ out, float* __restrict__ alpha_out, int rows, int dim)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    int base = r * dim;
    float sh = 0.0f, se = 0.0f, dot = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float hv = h[base + c];
        float ev = e[base + c];
        sh += hv * hv;
        se += ev * ev;
        dot += hv * ev;
    }
    __shared__ float s_h[256], s_e[256], s_d[256];
    s_h[threadIdx.x] = sh; s_e[threadIdx.x] = se; s_d[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_h[threadIdx.x] += s_h[threadIdx.x + s];
            s_e[threadIdx.x] += s_e[threadIdx.x + s];
            s_d[threadIdx.x] += s_d[threadIdx.x + s];
        }
        __syncthreads();
    }
    float inv_d = 1.0f / (float)dim;
    float nh = rsqrtf(s_h[0] * inv_d + 1e-6f);
    float ne = rsqrtf(s_e[0] * inv_d + 1e-6f);
    float z = (s_d[0] * nh * ne) * rsqrtf((float)dim);
    float al = 1.0f / (1.0f + expf(-z));
    if (threadIdx.x == 0) alpha_out[r] = al;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        out[base + c] = x[base + c] + al * scale[c] * e[base + c];
    }
}

__global__ void k_ctx_gate_bwd_he_f32(
    const float* __restrict__ h, const float* __restrict__ e,
    const float* __restrict__ scale, const float* __restrict__ dout,
    float* __restrict__ dh, float* __restrict__ de, float* __restrict__ alpha_out,
    int rows, int dim)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    int base = r * dim;
    float sh = 0.0f, se = 0.0f, dot = 0.0f, dal = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float hv = h[base + c];
        float ev = e[base + c];
        sh += hv * hv;
        se += ev * ev;
        dot += hv * ev;
        dal += dout[base + c] * scale[c] * ev;
    }
    __shared__ float s_h[256], s_e[256], s_d[256], s_a[256];
    s_h[threadIdx.x] = sh; s_e[threadIdx.x] = se; s_d[threadIdx.x] = dot; s_a[threadIdx.x] = dal;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_h[threadIdx.x] += s_h[threadIdx.x + s];
            s_e[threadIdx.x] += s_e[threadIdx.x + s];
            s_d[threadIdx.x] += s_d[threadIdx.x + s];
            s_a[threadIdx.x] += s_a[threadIdx.x + s];
        }
        __syncthreads();
    }
    float inv_d = 1.0f / (float)dim;
    float rsqrt_d = rsqrtf((float)dim);
    float nh = rsqrtf(s_h[0] * inv_d + 1e-6f);
    float ne = rsqrtf(s_e[0] * inv_d + 1e-6f);
    float cos_r = s_d[0] * nh * ne * inv_d;
    float z = cos_r * sqrtf((float)dim);
    float al = 1.0f / (1.0f + expf(-z));
    if (threadIdx.x == 0) alpha_out[r] = al;
    float dz = s_a[0] * al * (1.0f - al) * rsqrt_d;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float hn = h[base + c] * nh;
        float en = e[base + c] * ne;
        dh[base + c] = dz * nh * (en - hn * cos_r);
        de[base + c] = al * scale[c] * dout[base + c] + dz * ne * (hn - en * cos_r);
    }
}

__global__ void k_ctx_gate_bwd_scale_f32(
    const float* __restrict__ e, const float* __restrict__ alpha, const float* __restrict__ dout,
    float* __restrict__ dscale, int rows, int dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    int r0 = blockIdx.y * 128;
    int r1 = min(r0 + 128, rows);
    float acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
        acc += alpha[r] * dout[r * dim + c] * e[r * dim + c];
    }
    atomicAdd(&dscale[c], acc);
}

void galois_cuda_ctx_gate_add_fwd_f32(
    const float* x, const float* h, const float* e, const float* scale,
    float* out, int rows, int dim)
{
    float* al_tmp = (float*)pool_alloc((size_t)rows * sizeof(float));
    k_ctx_gate_add_fwd_f32<<<rows, 256>>>(x, h, e, scale, out, al_tmp, rows, dim);
    pool_free(al_tmp);
}

void galois_cuda_ctx_gate_bwd_f32(
    const float* h, const float* e, const float* scale, const float* dout,
    float* dh, float* de, float* dscale, int rows, int dim)
{
    float* al_tmp = (float*)pool_alloc((size_t)rows * sizeof(float));
    k_ctx_gate_bwd_he_f32<<<rows, 256>>>(h, e, scale, dout, dh, de, al_tmp, rows, dim);
    dim3 grid((dim + 63) / 64, (rows + 127) / 128);
    k_ctx_gate_bwd_scale_f32<<<grid, 64>>>(e, al_tmp, dout, dscale, rows, dim);
    pool_free(al_tmp);
}

// =============================================================================
// Causal Finite Difference for Adaptive Lifting (d[b,t] = x[b,t] - x[b,t-1])
// =============================================================================

__global__ void k_causal_diff_fwd_f32(const float* __restrict__ x, float* __restrict__ out, int batch, int seq_len, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq_len * dim;
    if (idx >= total) return;
    int c = idx % dim;
    int bt = idx / dim;
    int t = bt % seq_len;
    if (t == 0) out[idx] = 0.0f;
    else out[idx] = x[idx] - x[(bt - 1) * dim + c];
}

__global__ void k_causal_diff_bwd_f32(const float* __restrict__ dout, float* __restrict__ dx, int batch, int seq_len, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq_len * dim;
    if (idx >= total) return;
    int c = idx % dim;
    int bt = idx / dim;
    int t = bt % seq_len;
    float g = (t > 0) ? dout[idx] : 0.0f;
    if (t + 1 < seq_len) g -= dout[(bt + 1) * dim + c];
    dx[idx] = g;
}

void galois_cuda_causal_diff_fwd_f32(const float* x, float* out, int batch, int seq_len, int dim) {
    int n = batch * seq_len * dim;
    k_causal_diff_fwd_f32<<<(n + 255) / 256, 256>>>(x, out, batch, seq_len, dim);
}

void galois_cuda_causal_diff_bwd_f32(const float* dout, float* dx, int batch, int seq_len, int dim) {
    int n = batch * seq_len * dim;
    k_causal_diff_bwd_f32<<<(n + 255) / 256, 256>>>(dout, dx, batch, seq_len, dim);
}

// =============================================================================
// True H-Net Adaptive Chunking Kernels:
//   1. Cosine Dissimilarity Boundary: p[b,t] = 0.5 * (1 - cos(q[b,t], k[b,t-1]))
//   2. Causal EMA De-Chunking: cbar[m] = p[m]*c[m] + (1-p[m])*cbar[m-1]
// =============================================================================

__global__ void k_cos_boundary_fwd_f32(
    const float* __restrict__ q, const float* __restrict__ k, float* __restrict__ p_out,
    int batch, int seq_len, int dim)
{
    int bt = blockIdx.x;
    if (bt >= batch * seq_len) return;
    int t = bt % seq_len;
    if (t == 0) {
        if (threadIdx.x == 0) p_out[bt] = 1.0f;
        return;
    }
    int base_q = bt * dim;
    int base_k = (bt - 1) * dim;
    float sq = 0.0f, sk = 0.0f, dot = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float qv = q[base_q + c];
        float kv = k[base_k + c];
        sq += qv * qv;
        sk += kv * kv;
        dot += qv * kv;
    }
    __shared__ float s_q[256], s_k[256], s_d[256];
    s_q[threadIdx.x] = sq; s_k[threadIdx.x] = sk; s_d[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_q[threadIdx.x] += s_q[threadIdx.x + s];
            s_k[threadIdx.x] += s_k[threadIdx.x + s];
            s_d[threadIdx.x] += s_d[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float cos_v = s_d[0] * rsqrtf(s_q[0] + 1e-8f) * rsqrtf(s_k[0] + 1e-8f);
        p_out[bt] = 0.5f * (1.0f - cos_v);
    }
}

__global__ void k_cos_boundary_bwd_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ dp,
    float* __restrict__ dq, float* __restrict__ dk, int batch, int seq_len, int dim)
{
    int bt = blockIdx.x;
    if (bt >= batch * seq_len) return;
    int t = bt % seq_len;
    int base_q = bt * dim;
    if (t == 0) {
        for (int c = threadIdx.x; c < dim; c += blockDim.x) dq[base_q + c] = 0.0f;
        return;
    }
    int base_k = (bt - 1) * dim;
    float sq = 0.0f, sk = 0.0f, dot = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float qv = q[base_q + c];
        float kv = k[base_k + c];
        sq += qv * qv;
        sk += kv * kv;
        dot += qv * kv;
    }
    __shared__ float s_q[256], s_k[256], s_d[256];
    s_q[threadIdx.x] = sq; s_k[threadIdx.x] = sk; s_d[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_q[threadIdx.x] += s_q[threadIdx.x + s];
            s_k[threadIdx.x] += s_k[threadIdx.x + s];
            s_d[threadIdx.x] += s_d[threadIdx.x + s];
        }
        __syncthreads();
    }
    float inv_q = rsqrtf(s_q[0] + 1e-8f);
    float inv_k = rsqrtf(s_k[0] + 1e-8f);
    float cos_v = s_d[0] * inv_q * inv_k;
    // dp/dcos = -0.5
    float dcos = -0.5f * dp[bt];
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float qn = q[base_q + c] * inv_q;
        float kn = k[base_k + c] * inv_k;
        dq[base_q + c] = dcos * inv_q * (kn - cos_v * qn);
        dk[base_k + c] = dcos * inv_k * (qn - cos_v * kn);
    }
}

__global__ void k_hnet_ema_fwd_f32(
    const float* __restrict__ c_in, const float* __restrict__ p_sel,
    const int* __restrict__ seq_offs, float* __restrict__ c_bar,
    int batch, int dim)
{
    int b = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= batch || col >= dim) return;
    int s0 = seq_offs[b];
    int s1 = seq_offs[b + 1];
    float acc = 0.0f;
    for (int m = s0; m < s1; ++m) {
        float cv = c_in[(size_t)m * dim + col];
        if (m == s0) {
            acc = cv;
        } else {
            float pm = p_sel[m];
            acc = pm * cv + (1.0f - pm) * acc;
        }
        c_bar[(size_t)m * dim + col] = acc;
    }
}

__global__ void k_hnet_ema_bwd_f32(
    const float* __restrict__ c_in, const float* __restrict__ c_bar,
    const float* __restrict__ p_sel, const int* __restrict__ seq_offs,
    const float* __restrict__ d_cbar, float* __restrict__ dc_in, float* __restrict__ dp_sel,
    int batch, int dim)
{
    int b = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= batch || col >= dim) return;
    int s0 = seq_offs[b];
    int s1 = seq_offs[b + 1];
    float g_next = 0.0f;
    for (int m = s1 - 1; m >= s0; --m) {
        float g = d_cbar[(size_t)m * dim + col] + g_next;
        if (m == s0) {
            dc_in[(size_t)m * dim + col] = g;
            g_next = 0.0f;
        } else {
            float pm = p_sel[m];
            dc_in[(size_t)m * dim + col] = pm * g;
            float diff = c_in[(size_t)m * dim + col] - c_bar[(size_t)(m - 1) * dim + col];
            atomicAdd(&dp_sel[m], g * diff);
            g_next = (1.0f - pm) * g;
        }
    }
}

void galois_cuda_cos_boundary_fwd_f32(const float* q, const float* k, float* p_out, int batch, int seq_len, int dim) {
    k_cos_boundary_fwd_f32<<<batch * seq_len, 256>>>(q, k, p_out, batch, seq_len, dim);
}

void galois_cuda_cos_boundary_bwd_f32(const float* q, const float* k, const float* dp, float* dq, float* dk, int batch, int seq_len, int dim) {
    cudaMemsetAsync(dk, 0, (size_t)batch * seq_len * dim * sizeof(float), 0);
    k_cos_boundary_bwd_f32<<<batch * seq_len, 256>>>(q, k, dp, dq, dk, batch, seq_len, dim);
}

void galois_cuda_hnet_ema_fwd_f32(const float* c_in, const float* p_sel, const int* seq_offs_host, float* c_bar, int batch, int dim) {
    size_t nb = (size_t)(batch + 1) * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, seq_offs_host, nb);
    size_t cap_req = ((size_t)(batch + 1) > 65536ULL) ? (size_t)(batch + 1) : 65536ULL;
    int* d_offs = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_offs, hp, nb, cudaMemcpyHostToDevice, 0);
    dim3 grid(batch, (dim + 255) / 256);
    k_hnet_ema_fwd_f32<<<grid, 256>>>(c_in, p_sel, d_offs, c_bar, batch, dim);
}

void galois_cuda_hnet_ema_bwd_f32(
    const float* c_in, const float* c_bar, const float* p_sel, const int* seq_offs_host,
    const float* d_cbar, float* dc_in, float* dp_sel, int batch, int n_sel, int dim)
{
    size_t nb = (size_t)(batch + 1) * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, seq_offs_host, nb);
    size_t cap_req = ((size_t)(batch + 1) > 65536ULL) ? (size_t)(batch + 1) : 65536ULL;
    int* d_offs = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_offs, hp, nb, cudaMemcpyHostToDevice, 0);
    cudaMemsetAsync(dp_sel, 0, (size_t)n_sel * sizeof(float), 0);
    dim3 grid(batch, (dim + 255) / 256);
    k_hnet_ema_bwd_f32<<<grid, 256>>>(c_in, c_bar, p_sel, d_offs, d_cbar, dc_in, dp_sel, batch, dim);
}

// =============================================================================
// Adaptive Chunk Landmark Attention (H-Net Semantic Chunks x Tensor Core BF16)
// Strictly causal: token t in chunk c = chunk_id[b, t] attends ONLY to nb < c.
// Boundary-weighted pooling: w_t = 0.5 + p_t -> exact analytical grad into p_t!
// =============================================================================
__global__ void k_adaptive_pool_kv_fwd_f32(
    const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ p,
    const int* __restrict__ chunk_start,
    float* __restrict__ kb, float* __restrict__ vb, float* __restrict__ wsum_out,
    int batch, int seq_len, int n_blk, int n_heads, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_blk * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int nb = (int)(tmp % n_blk);
    int b = (int)(tmp / n_blk);
    int t0 = chunk_start[b * (n_blk + 1) + nb];
    int t1 = chunk_start[b * (n_blk + 1) + nb + 1];
    if (t0 >= t1) {
        kb[idx] = 0.0f;
        vb[idx] = 0.0f;
        if (h == 0 && d == 0) wsum_out[b * n_blk + nb] = 1.0f;
        return;
    }
    float sk = 0.0f, sv = 0.0f, ws = 0.0f;
    for (int t = t0; t < t1; ++t) {
        float wt = 0.5f + p[b * seq_len + t];
        size_t s = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
        sk += wt * k[s];
        sv += wt * v[s];
        ws += wt;
    }
    float inv = 1.0f / fmaxf(ws, 1e-6f);
    kb[idx] = sk * inv;
    vb[idx] = sv * inv;
    if (h == 0 && d == 0) wsum_out[b * n_blk + nb] = ws;
}

__global__ void k_adaptive_pool_kv_bwd_f32(
    const float* __restrict__ dkb, const float* __restrict__ dvb,
    const float* __restrict__ p, const int* __restrict__ chunk_id, const float* __restrict__ wsum,
    float* __restrict__ dk, float* __restrict__ dv,
    int batch, int seq_len, int n_blk, int n_heads, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    int nb = chunk_id[b * seq_len + t];
    float ws = wsum[b * n_blk + nb];
    float wt = (0.5f + p[b * seq_len + t]) / fmaxf(ws, 1e-6f);
    size_t b_idx = (((size_t)b * n_blk + nb) * n_heads + h) * head_dim + d;
    dk[idx] += wt * dkb[b_idx];
    dv[idx] += wt * dvb[b_idx];
}

__global__ void k_adaptive_pool_dp_f32(
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ kb, const float* __restrict__ vb,
    const float* __restrict__ dkb, const float* __restrict__ dvb,
    const int* __restrict__ chunk_id, const float* __restrict__ wsum,
    float* __restrict__ dp,
    int batch, int seq_len, int n_blk, int dim)
{
    int row = blockIdx.x; // b * seq_len + t
    if (row >= batch * seq_len) return;
    int b = row / seq_len;
    int nb = chunk_id[row];
    float inv_ws = 1.0f / fmaxf(wsum[b * n_blk + nb], 1e-6f);
    size_t t_base = (size_t)row * dim;
    size_t c_base = (size_t)(b * n_blk + nb) * dim;
    float sum = 0.0f;
    for (int col = threadIdx.x; col < dim; col += blockDim.x) {
        sum += dkb[c_base + col] * (k[t_base + col] - kb[c_base + col])
             + dvb[c_base + col] * (v[t_base + col] - vb[c_base + col]);
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) dp[row] += sum * inv_ws;
}

__global__ void k_adaptive_landmark_softmax_fwd_bf16(
    const __nv_bfloat16* __restrict__ s, __nv_bfloat16* __restrict__ p,
    float* __restrict__ lse, const int* __restrict__ chunk_id,
    int n_heads, int seq_len, int n_blk)
{
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int j = threadIdx.x;
    int b = bh / n_heads, h = bh % n_heads;
    int max_blk = chunk_id[b * seq_len + t];
    size_t row_off = ((size_t)bh * seq_len + t) * n_blk;
    size_t lse_idx = ((size_t)b * seq_len + t) * n_heads + h;

    if (max_blk <= 0) {
        if (j < n_blk) p[row_off + j] = __float2bfloat16_rn(0.0f);
        if (j == 0) lse[lse_idx] = -1e30f;
        return;
    }
    float val = (j < max_blk) ? __bfloat162float(s[row_off + j]) : -1e30f;
    __shared__ float s_mx, s_sm;
    float mx = block_reduce_max(val);
    if (j == 0) s_mx = mx;
    __syncthreads();
    mx = s_mx;
    float e = (j < max_blk) ? __expf(val - mx) : 0.0f;
    float sm = block_reduce_sum(e);
    if (j == 0) {
        s_sm = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        lse[lse_idx] = mx + logf(fmaxf(sm, 1e-30f));
    }
    __syncthreads();
    if (j < n_blk) p[row_off + j] = (j < max_blk) ? __float2bfloat16_rn(e * s_sm) : __float2bfloat16_rn(0.0f);
}

__global__ void k_adaptive_landmark_bwd_p_ds_bf16(
    const __nv_bfloat16* __restrict__ s, const __nv_bfloat16* __restrict__ dp,
    const float* __restrict__ lse, const float* __restrict__ d_arr,
    const int* __restrict__ chunk_id,
    __nv_bfloat16* __restrict__ p, __nv_bfloat16* __restrict__ ds,
    int n_heads, int seq_len, int n_blk, size_t total_s, float scale)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_s) return;
    int j = (int)(idx % n_blk);
    size_t row = idx / n_blk;
    int t = (int)(row % seq_len);
    int bh = (int)(row / seq_len);
    int b = bh / n_heads, h = bh % n_heads;
    int max_blk = chunk_id[b * seq_len + t];
    if (j >= max_blk) {
        p[idx] = __float2bfloat16_rn(0.0f);
        ds[idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    size_t lh_idx = ((size_t)b * seq_len + t) * n_heads + h;
    float pv = __expf(__bfloat162float(s[idx]) - lse[lh_idx]);
    float dsv = pv * (__bfloat162float(dp[idx]) - d_arr[lh_idx]) * scale;
    p[idx] = __float2bfloat16_rn(pv);
    ds[idx] = __float2bfloat16_rn(dsv);
}

__global__ void k_adaptive_chunk_rope_f32(
    float* __restrict__ kb, const int* __restrict__ chunk_start,
    int batch, int n_blk, int n_heads, int head_dim, float rope_base, float sign)
{
    int half = head_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_blk * n_heads * half;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    size_t tmp = idx / half;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int nb = (int)(tmp % n_blk);
    int b = (int)(tmp / n_blk);
    int t0 = chunk_start[b * (n_blk + 1) + nb];
    int t1 = chunk_start[b * (n_blk + 1) + nb + 1];
    if (t0 >= t1) return;
    float pos = 0.5f * (float)(t0 + t1 - 1);
    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float angle = sign * pos * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    size_t base = (((size_t)b * n_blk + nb) * n_heads + h) * head_dim + (pair << 1);
    float x0 = kb[base], x1 = kb[base + 1];
    kb[base]     = x0 * cs - x1 * sn;
    kb[base + 1] = x0 * sn + x1 * cs;
}

void galois_cuda_adaptive_landmark_attn_fwd_f32(
    const float* q, const float* k, const float* v, const float* p_bnd,
    const int* chunk_id_host, const int* chunk_start_host,
    float* kb, float* vb, float* wsum, float* out, float* lse,
    int batch, int seq_len, int n_blk, int n_heads, int head_dim)
{
    size_t n_cid = (size_t)batch * seq_len;
    size_t n_cst = (size_t)batch * (n_blk + 1);
    int* d_int = ensure_buf(g_int_scratch, g_int_scratch_cap, n_cid + n_cst);
    int* d_cid = d_int;
    int* d_cst = d_int + n_cid;
    cudaMemcpyAsync(d_cid, chunk_id_host, n_cid * sizeof(int), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_cst, chunk_start_host, n_cst * sizeof(int), cudaMemcpyHostToDevice, 0);

    size_t total_b = (size_t)batch * n_blk * n_heads * head_dim;
    k_adaptive_pool_kv_fwd_f32<<<(int)((total_b + 255) / 256), 256>>>(
        k, v, p_bnd, d_cst, kb, vb, wsum, batch, seq_len, n_blk, n_heads, head_dim);
    // Apply Chunk-Center RoPE AFTER Pre-RoPE pooling (zero destructive RoPE cancellation!)
    size_t total_rope = (size_t)batch * n_blk * n_heads * (head_dim >> 1);
    k_adaptive_chunk_rope_f32<<<(int)((total_rope + 255) / 256), 256>>>(
        kb, d_cst, batch, n_blk, n_heads, head_dim, 10000.0f, 1.0f);

    int bh = batch * n_heads;
    size_t total_q = (size_t)bh * seq_len * head_dim;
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
    k_adaptive_landmark_softmax_fwd_bf16<<<dim3(seq_len, bh), sm_th>>>(s_buf, p_buf, lse, d_cid, n_heads, seq_len, n_blk);
    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, head_dim, seq_len, n_blk, &one,
                               vb_bh, CUDA_R_16BF, head_dim, str_k, p_buf, CUDA_R_16BF, n_blk, str_s,
                               &zero, o_bh, CUDA_R_32F, head_dim, str_q, bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    k_transpose_o_to_blhd_f32<<<(int)((total_q + 255) / 256), 256>>>(o_bh, out, batch, seq_len, n_heads, head_dim);
}

void galois_cuda_adaptive_landmark_attn_bwd_f32(
    const float* q, const float* k, const float* v, const float* p_bnd,
    const int* chunk_id_host, const int* chunk_start_host,
    const float* kb, const float* vb, const float* wsum,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk, float* dv, float* dp_bnd,
    int batch, int seq_len, int n_blk, int n_heads, int head_dim)
{
    size_t n_cid = (size_t)batch * seq_len;
    size_t n_cst = (size_t)batch * (n_blk + 1);
    int* d_int = ensure_buf(g_int_scratch, g_int_scratch_cap, n_cid + n_cst);
    int* d_cid = d_int;
    int* d_cst = d_int + n_cid;
    cudaMemcpyAsync(d_cid, chunk_id_host, n_cid * sizeof(int), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_cst, chunk_start_host, n_cst * sizeof(int), cudaMemcpyHostToDevice, 0);

    size_t total_b = (size_t)batch * n_blk * n_heads * head_dim;
    float* dkb = (float*)pool_alloc(total_b * sizeof(float));
    float* dvb = (float*)pool_alloc(total_b * sizeof(float));
    float* kb_pre = (float*)pool_alloc(total_b * sizeof(float));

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
    k_adaptive_landmark_bwd_p_ds_bf16<<<(int)((s_elems + 255) / 256), 256>>>(
        s_buf, dp_buf, lse, d_arr, d_cid, p_buf, ds_buf, n_heads, seq_len, n_blk, s_elems, scale);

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

    // Inverse Chunk-Center RoPE on dkb and kb_pre so pooling backward operates in Pre-RoPE space!
    cudaMemcpyAsync(kb_pre, kb, total_b * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    size_t total_rope = (size_t)batch * n_blk * n_heads * (head_dim >> 1);
    k_adaptive_chunk_rope_f32<<<(int)((total_rope + 255) / 256), 256>>>(
        dkb, d_cst, batch, n_blk, n_heads, head_dim, 10000.0f, -1.0f);
    k_adaptive_chunk_rope_f32<<<(int)((total_rope + 255) / 256), 256>>>(
        kb_pre, d_cst, batch, n_blk, n_heads, head_dim, 10000.0f, -1.0f);

    k_adaptive_pool_kv_bwd_f32<<<(int)((total_q + 255) / 256), 256>>>(
        dkb, dvb, p_bnd, d_cid, wsum, dk, dv, batch, seq_len, n_blk, n_heads, head_dim);
    k_adaptive_pool_dp_f32<<<batch * seq_len, 256>>>(
        k, v, kb_pre, vb, dkb, dvb, d_cid, wsum, dp_bnd, batch, seq_len, n_blk, n_heads * head_dim);
    pool_free(dkb);
    pool_free(dvb);
    pool_free(kb_pre);
}

// =============================================================================
// mHC (Manifold-Constrained Hyper-Connections, n = 4 streams)
// Register-unrolled 4-stream pre-aggregation and doubly-stochastic post-mixing!
// =============================================================================
__global__ void k_mhc_pre_fwd_f32(
    const float* __restrict__ X, float h0, float h1, float h2, float h3,
    float* __restrict__ x_in, int rows, int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int c = (int)(idx % dim);
    size_t b = (size_t)r * 4 * dim + c;
    x_in[idx] = h0 * X[b] + h1 * X[b + dim] + h2 * X[b + 2 * dim] + h3 * X[b + 3 * dim];
}

__global__ void k_mhc_pre_bwd_f32(
    const float* __restrict__ X, const float* __restrict__ dx_in,
    float h0, float h1, float h2, float h3,
    float* __restrict__ dX, float* __restrict__ dh_pre, int rows, int dim)
{
    __shared__ float s_dh[4][256];
    int tid = threadIdx.x;
    size_t total = (size_t)rows * dim;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + tid; idx < total; idx += stride) {
        int r = (int)(idx / dim);
        int c = (int)(idx % dim);
        size_t b = (size_t)r * 4 * dim + c;
        float g = dx_in[idx];
        dX[b]           += h0 * g;
        dX[b + dim]     += h1 * g;
        dX[b + 2 * dim] += h2 * g;
        dX[b + 3 * dim] += h3 * g;
        a0 += X[b] * g;
        a1 += X[b + dim] * g;
        a2 += X[b + 2 * dim] * g;
        a3 += X[b + 3 * dim] * g;
    }
    s_dh[0][tid] = a0; s_dh[1][tid] = a1; s_dh[2][tid] = a2; s_dh[3][tid] = a3;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_dh[0][tid] += s_dh[0][tid + s];
            s_dh[1][tid] += s_dh[1][tid + s];
            s_dh[2][tid] += s_dh[2][tid + s];
            s_dh[3][tid] += s_dh[3][tid + s];
        }
        __syncthreads();
    }
    if (tid < 4) atomicAdd(&dh_pre[tid], s_dh[tid][0]);
}

__global__ void k_mhc_post_fwd_f32(
    const float* __restrict__ X, const float* __restrict__ y,
    const float* __restrict__ H_and_hp, // 16 floats H_res + 4 floats h_post
    float* __restrict__ X_new, int rows, int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int c = (int)(idx % dim);
    size_t b = (size_t)r * 4 * dim + c;
    float x0 = X[b], x1 = X[b + dim], x2 = X[b + 2 * dim], x3 = X[b + 3 * dim];
    float yc = y[idx];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        X_new[b + (size_t)i * dim] =
            H_and_hp[i * 4 + 0] * x0 + H_and_hp[i * 4 + 1] * x1 +
            H_and_hp[i * 4 + 2] * x2 + H_and_hp[i * 4 + 3] * x3 +
            H_and_hp[16 + i] * yc;
    }
}

__global__ void k_mhc_post_bwd_f32(
    const float* __restrict__ X, const float* __restrict__ y, const float* __restrict__ dX_new,
    const float* __restrict__ H_and_hp,
    float* __restrict__ dX, float* __restrict__ dy, float* __restrict__ dH_and_dhp,
    int rows, int dim)
{
    __shared__ float s_acc[20][256];
    int tid = threadIdx.x;
    size_t total = (size_t)rows * dim;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc[20];
    #pragma unroll
    for (int k = 0; k < 20; ++k) acc[k] = 0.0f;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + tid; idx < total; idx += stride) {
        int r = (int)(idx / dim);
        int c = (int)(idx % dim);
        size_t b = (size_t)r * 4 * dim + c;
        float x[4], g[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = X[b + (size_t)i * dim];
            g[i] = dX_new[b + (size_t)i * dim];
        }
        float yc = y[idx];
        dy[idx] = H_and_hp[16] * g[0] + H_and_hp[17] * g[1] + H_and_hp[18] * g[2] + H_and_hp[19] * g[3];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dX[b + (size_t)j * dim] =
                H_and_hp[0 * 4 + j] * g[0] + H_and_hp[1 * 4 + j] * g[1] +
                H_and_hp[2 * 4 + j] * g[2] + H_and_hp[3 * 4 + j] * g[3];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[i * 4 + j] += g[i] * x[j];
            acc[16 + i] += g[i] * yc;
        }
    }
    #pragma unroll
    for (int k = 0; k < 20; ++k) s_acc[k][tid] = acc[k];
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int k = 0; k < 20; ++k) s_acc[k][tid] += s_acc[k][tid + s];
        }
        __syncthreads();
    }
    if (tid < 20) atomicAdd(&dH_and_dhp[tid], s_acc[tid][0]);
}

static float* g_mhc_param_buf = nullptr; static size_t g_mhc_param_cap = 0;

void galois_cuda_mhc_pre_fwd_f32(const float* X, const float* h_pre_host, float* x_in, int rows, int dim) {
    size_t total = (size_t)rows * dim;
    k_mhc_pre_fwd_f32<<<(int)((total + 255) / 256), 256>>>(X, h_pre_host[0], h_pre_host[1], h_pre_host[2], h_pre_host[3], x_in, rows, dim);
}

void galois_cuda_mhc_pre_bwd_f32(const float* X, const float* dx_in, const float* h_pre_host, float* dX, float* dh_pre_host, int rows, int dim) {
    float* d_dh = ensure_buf(g_mhc_param_buf, g_mhc_param_cap, 32);
    cudaMemsetAsync(d_dh, 0, 4 * sizeof(float), 0);
    size_t total = (size_t)rows * dim;
    k_mhc_pre_bwd_f32<<<(int)((total + 255) / 256), 256>>>(X, dx_in, h_pre_host[0], h_pre_host[1], h_pre_host[2], h_pre_host[3], dX, d_dh, rows, dim);
    cudaMemcpy(dh_pre_host, d_dh, 4 * sizeof(float), cudaMemcpyDeviceToHost);
}

void galois_cuda_mhc_post_fwd_f32(const float* X, const float* y, const float* H_and_hp_host, float* X_new, int rows, int dim) {
    float* d_p = ensure_buf(g_mhc_param_buf, g_mhc_param_cap, 32);
    cudaMemcpyAsync(d_p, H_and_hp_host, 20 * sizeof(float), cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)rows * dim;
    k_mhc_post_fwd_f32<<<(int)((total + 255) / 256), 256>>>(X, y, d_p, X_new, rows, dim);
}

void galois_cuda_mhc_post_bwd_f32(const float* X, const float* y, const float* dX_new, const float* H_and_hp_host,
                                  float* dX, float* dy, float* dH_and_dhp_host, int rows, int dim) {
    float* d_p = ensure_buf(g_mhc_param_buf, g_mhc_param_cap, 64);
    float* d_g = d_p + 32;
    cudaMemcpyAsync(d_p, H_and_hp_host, 20 * sizeof(float), cudaMemcpyHostToDevice, 0);
    cudaMemsetAsync(d_g, 0, 20 * sizeof(float), 0);
    size_t total = (size_t)rows * dim;
    k_mhc_post_bwd_f32<<<(int)((total + 255) / 256), 256>>>(X, y, dX_new, d_p, dX, dy, d_g, rows, dim);
    cudaMemcpy(dH_and_dhp_host, d_g, 20 * sizeof(float), cudaMemcpyDeviceToHost);
}

void galois_cuda_mhc_pre_bwd_dev_f32(const float* X, const float* dx_in, const float* h_pre_host, float* dX, float* dh_pre_dev, int rows, int dim) {
    size_t total = (size_t)rows * dim;
    int nb = (int)((total + 255) / 256);
    if (nb > 128) nb = 128;
    k_mhc_pre_bwd_f32<<<nb, 256>>>(X, dx_in, h_pre_host[0], h_pre_host[1], h_pre_host[2], h_pre_host[3], dX, dh_pre_dev, rows, dim);
}

void galois_cuda_mhc_post_bwd_dev_f32(const float* X, const float* y, const float* dX_new, const float* H_and_hp_host,
                                      float* dX, float* dy, float* dH_and_dhp_dev, int rows, int dim) {
    float* d_p = ensure_buf(g_mhc_param_buf, g_mhc_param_cap, 32);
    cudaMemcpyAsync(d_p, H_and_hp_host, 20 * sizeof(float), cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)rows * dim;
    int nb = (int)((total + 255) / 256);
    if (nb > 128) nb = 128;
    k_mhc_post_bwd_f32<<<nb, 256>>>(X, y, dX_new, d_p, dX, dy, dH_and_dhp_dev, rows, dim);
}

// =============================================================================
// Fused 4-Head Engram v2 Gather / ScatterAdd (7 kernels -> 1 kernel!)
// =============================================================================
__global__ void k_engram4_gather_f32(
    const float* __restrict__ t0, const float* __restrict__ t1,
    const float* __restrict__ t2, const float* __restrict__ t3,
    const int* __restrict__ idx4, // [4 * rows]
    float* __restrict__ out, int rows, int hd)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * 4 * hd;
    if (i >= total) return;
    int col = (int)(i % (4 * hd));
    int r = (int)(i / (4 * hd));
    int h = col / hd;
    int d = col % hd;
    int slot = idx4[(size_t)h * rows + r];
    const float* tbl = (h == 0) ? t0 : ((h == 1) ? t1 : ((h == 2) ? t2 : t3));
    out[i] = tbl[(size_t)slot * hd + d];
}

__global__ void k_engram4_scatter_add_f32(
    float* __restrict__ g0, float* __restrict__ g1,
    float* __restrict__ g2, float* __restrict__ g3,
    const int* __restrict__ idx4,
    const float* __restrict__ d_out, int rows, int hd)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * 4 * hd;
    if (i >= total) return;
    int col = (int)(i % (4 * hd));
    int r = (int)(i / (4 * hd));
    int h = col / hd;
    int d = col % hd;
    int slot = idx4[(size_t)h * rows + r];
    float* tbl = (h == 0) ? g0 : ((h == 1) ? g1 : ((h == 2) ? g2 : g3));
    atomicAdd(&tbl[(size_t)slot * hd + d], d_out[i]);
}

struct IdxPack64 {
    int idx[64];
};

__global__ void k_engram4_gather_pack64_f32(
    const float* __restrict__ t0, const float* __restrict__ t1,
    const float* __restrict__ t2, const float* __restrict__ t3,
    IdxPack64 pack,
    float* __restrict__ out, int rows, int hd)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * 4 * hd;
    if (i >= total) return;
    int col = (int)(i % (4 * hd));
    int r = (int)(i / (4 * hd));
    int h = col / hd;
    int d = col % hd;
    int slot = pack.idx[h * rows + r];
    const float* tbl = (h == 0) ? t0 : ((h == 1) ? t1 : ((h == 2) ? t2 : t3));
    out[i] = tbl[(size_t)slot * hd + d];
}

void galois_cuda_engram4_gather_f32(
    const float* t0, const float* t1, const float* t2, const float* t3,
    const int* idx4_host, float* out, int rows, int hd)
{
    if (rows <= 0 || hd <= 0) return;
    size_t total = (size_t)rows * 4 * hd;
    if (rows <= 16) {
        IdxPack64 pack = {};
        int n_idx = 4 * rows;
        for (int i = 0; i < n_idx; ++i) pack.idx[i] = idx4_host[i];
        k_engram4_gather_pack64_f32<<<(int)((total + 255) / 256), 256>>>(t0, t1, t2, t3, pack, out, rows, hd);
        return;
    }
    size_t n_idx = (size_t)4 * rows;
    size_t nb = n_idx * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, idx4_host, nb);
    size_t cap_req = (n_idx > 65536ULL) ? n_idx : 65536ULL;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_idx, hp, nb, cudaMemcpyHostToDevice, 0);
    k_engram4_gather_f32<<<(int)((total + 255) / 256), 256>>>(t0, t1, t2, t3, d_idx, out, rows, hd);
}

void galois_cuda_engram4_scatter_add_f32(
    float* g0, float* g1, float* g2, float* g3,
    const int* idx4_host, const float* d_out, int rows, int hd)
{
    if (rows <= 0 || hd <= 0) return;
    size_t n_idx = (size_t)4 * rows;
    size_t nb = n_idx * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, idx4_host, nb);
    size_t cap_req = (n_idx > 65536ULL) ? n_idx : 65536ULL;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_idx, hp, nb, cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)rows * 4 * hd;
    k_engram4_scatter_add_f32<<<(int)((total + 255) / 256), 256>>>(g0, g1, g2, g3, d_idx, d_out, rows, hd);
}

// =============================================================================
// BF16 Activation Tape Pack / Unpack (vectorized 4-elem float4 <-> uint2!)
// =============================================================================
__global__ void k_pack_bf16_f32(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = n >> 2;
    if (idx4 < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[idx4];
        __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<unsigned int*>(&p0);
        out.y = *reinterpret_cast<unsigned int*>(&p1);
        reinterpret_cast<uint2*>(dst)[idx4] = out;
    } else if (idx4 == n4) {
        for (size_t i = n4 << 2; i < n; ++i) dst[i] = __float2bfloat16_rn(src[i]);
    }
}

__global__ void k_unpack_bf16_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = n >> 2;
    if (idx4 < n4) {
        uint2 in = reinterpret_cast<const uint2*>(src)[idx4];
        __nv_bfloat162 p0 = *reinterpret_cast<__nv_bfloat162*>(&in.x);
        __nv_bfloat162 p1 = *reinterpret_cast<__nv_bfloat162*>(&in.y);
        float2 f0 = __bfloat1622float2(p0);
        float2 f1 = __bfloat1622float2(p1);
        reinterpret_cast<float4*>(dst)[idx4] = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if (idx4 == n4) {
        for (size_t i = n4 << 2; i < n; ++i) dst[i] = __bfloat162float(src[i]);
    }
}

void galois_cuda_pack_bf16_f32(const float* src, void* dst_bf16, size_t n) {
    size_t n4 = (n + 3) >> 2;
    k_pack_bf16_f32<<<(int)((n4 + 255) / 256), 256>>>(src, (__nv_bfloat16*)dst_bf16, n);
}

void galois_cuda_unpack_bf16_f32(const void* src_bf16, float* dst, size_t n) {
    size_t n4 = (n + 3) >> 2;
    k_unpack_bf16_f32<<<(int)((n4 + 255) / 256), 256>>>((const __nv_bfloat16*)src_bf16, dst, n);
}

// =============================================================================
// BF16-Native Vectorized (4-elem uint2/float4) mHC Kernels
// =============================================================================
__device__ __forceinline__ float4 load_bf16x4(const __nv_bfloat16* ptr) {
    uint2 v = *reinterpret_cast<const uint2*>(ptr);
    __nv_bfloat162 p0 = *reinterpret_cast<__nv_bfloat162*>(&v.x);
    __nv_bfloat162 p1 = *reinterpret_cast<__nv_bfloat162*>(&v.y);
    float2 f0 = __bfloat1622float2(p0);
    float2 f1 = __bfloat1622float2(p1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* ptr, float4 v) {
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<unsigned int*>(&p0);
    out.y = *reinterpret_cast<unsigned int*>(&p1);
    *reinterpret_cast<uint2*>(ptr) = out;
}

__global__ void k_mhc_pre_fwd_bf16(
    const __nv_bfloat16* __restrict__ X, float h0, float h1, float h2, float h3,
    float* __restrict__ x_in, int rows, int dim)
{
    int dim4 = dim >> 2;
    size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = (size_t)rows * dim4;
    if (idx4 >= total4) return;
    int r = (int)(idx4 / dim4);
    int c4 = (int)(idx4 % dim4);
    size_t b = (size_t)r * 4 * dim + (size_t)c4 * 4;
    float4 a0 = load_bf16x4(X + b);
    float4 a1 = load_bf16x4(X + b + dim);
    float4 a2 = load_bf16x4(X + b + 2 * dim);
    float4 a3 = load_bf16x4(X + b + 3 * dim);
    reinterpret_cast<float4*>(x_in)[idx4] = make_float4(
        h0 * a0.x + h1 * a1.x + h2 * a2.x + h3 * a3.x,
        h0 * a0.y + h1 * a1.y + h2 * a2.y + h3 * a3.y,
        h0 * a0.z + h1 * a1.z + h2 * a2.z + h3 * a3.z,
        h0 * a0.w + h1 * a1.w + h2 * a2.w + h3 * a3.w
    );
}

__global__ void k_mhc_post_fwd_bf16(
    const __nv_bfloat16* __restrict__ X, const float* __restrict__ y,
    const float* __restrict__ H_and_hp,
    __nv_bfloat16* __restrict__ X_new, int rows, int dim)
{
    int dim4 = dim >> 2;
    size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total4 = (size_t)rows * dim4;
    if (idx4 >= total4) return;
    int r = (int)(idx4 / dim4);
    int c4 = (int)(idx4 % dim4);
    size_t b = (size_t)r * 4 * dim + (size_t)c4 * 4;
    float4 x0 = load_bf16x4(X + b);
    float4 x1 = load_bf16x4(X + b + dim);
    float4 x2 = load_bf16x4(X + b + 2 * dim);
    float4 x3 = load_bf16x4(X + b + 3 * dim);
    float4 yc = reinterpret_cast<const float4*>(y)[idx4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float w0 = H_and_hp[i * 4 + 0], w1 = H_and_hp[i * 4 + 1], w2 = H_and_hp[i * 4 + 2], w3 = H_and_hp[i * 4 + 3], wp = H_and_hp[16 + i];
        float4 out = make_float4(
            w0 * x0.x + w1 * x1.x + w2 * x2.x + w3 * x3.x + wp * yc.x,
            w0 * x0.y + w1 * x1.y + w2 * x2.y + w3 * x3.y + wp * yc.y,
            w0 * x0.z + w1 * x1.z + w2 * x2.z + w3 * x3.z + wp * yc.z,
            w0 * x0.w + w1 * x1.w + w2 * x2.w + w3 * x3.w + wp * yc.w
        );
        store_bf16x4(X_new + b + (size_t)i * dim, out);
    }
}

__global__ void k_mhc_pre_bwd_bf16(
    const __nv_bfloat16* __restrict__ X, const float* __restrict__ dx_in,
    float h0, float h1, float h2, float h3,
    __nv_bfloat16* __restrict__ dX, float* __restrict__ dh_pre, int rows, int dim)
{
    __shared__ float s_dh[4][256];
    int tid = threadIdx.x;
    int dim4 = dim >> 2;
    size_t total4 = (size_t)rows * dim4;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (size_t idx4 = (size_t)blockIdx.x * blockDim.x + tid; idx4 < total4; idx4 += stride) {
        int r = (int)(idx4 / dim4);
        int c4 = (int)(idx4 % dim4);
        size_t b = (size_t)r * 4 * dim + (size_t)c4 * 4;
        float4 g = reinterpret_cast<const float4*>(dx_in)[idx4];
        float4 x0 = load_bf16x4(X + b);
        float4 x1 = load_bf16x4(X + b + dim);
        float4 x2 = load_bf16x4(X + b + 2 * dim);
        float4 x3 = load_bf16x4(X + b + 3 * dim);
        a0 += x0.x * g.x + x0.y * g.y + x0.z * g.z + x0.w * g.w;
        a1 += x1.x * g.x + x1.y * g.y + x1.z * g.z + x1.w * g.w;
        a2 += x2.x * g.x + x2.y * g.y + x2.z * g.z + x2.w * g.w;
        a3 += x3.x * g.x + x3.y * g.y + x3.z * g.z + x3.w * g.w;
        float4 d0 = load_bf16x4(dX + b);
        float4 d1 = load_bf16x4(dX + b + dim);
        float4 d2 = load_bf16x4(dX + b + 2 * dim);
        float4 d3 = load_bf16x4(dX + b + 3 * dim);
        store_bf16x4(dX + b,           make_float4(d0.x + h0*g.x, d0.y + h0*g.y, d0.z + h0*g.z, d0.w + h0*g.w));
        store_bf16x4(dX + b + dim,     make_float4(d1.x + h1*g.x, d1.y + h1*g.y, d1.z + h1*g.z, d1.w + h1*g.w));
        store_bf16x4(dX + b + 2 * dim, make_float4(d2.x + h2*g.x, d2.y + h2*g.y, d2.z + h2*g.z, d2.w + h2*g.w));
        store_bf16x4(dX + b + 3 * dim, make_float4(d3.x + h3*g.x, d3.y + h3*g.y, d3.z + h3*g.z, d3.w + h3*g.w));
    }
    s_dh[0][tid] = a0; s_dh[1][tid] = a1; s_dh[2][tid] = a2; s_dh[3][tid] = a3;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_dh[0][tid] += s_dh[0][tid + s];
            s_dh[1][tid] += s_dh[1][tid + s];
            s_dh[2][tid] += s_dh[2][tid + s];
            s_dh[3][tid] += s_dh[3][tid + s];
        }
        __syncthreads();
    }
    if (tid < 4) atomicAdd(&dh_pre[tid], s_dh[tid][0]);
}

__global__ void k_mhc_post_bwd_bf16(
    const __nv_bfloat16* __restrict__ X, const float* __restrict__ y, const __nv_bfloat16* __restrict__ dX_new,
    const float* __restrict__ H_and_hp,
    __nv_bfloat16* __restrict__ dX, float* __restrict__ dy, float* __restrict__ dH_and_dhp,
    int rows, int dim)
{
    __shared__ float s_acc[20][256];
    int tid = threadIdx.x;
    int dim4 = dim >> 2;
    size_t total4 = (size_t)rows * dim4;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc[20];
    #pragma unroll
    for (int k = 0; k < 20; ++k) acc[k] = 0.0f;
    for (size_t idx4 = (size_t)blockIdx.x * blockDim.x + tid; idx4 < total4; idx4 += stride) {
        int r = (int)(idx4 / dim4);
        int c4 = (int)(idx4 % dim4);
        size_t b = (size_t)r * 4 * dim + (size_t)c4 * 4;
        float4 x[4], g[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = load_bf16x4(X + b + (size_t)i * dim);
            g[i] = load_bf16x4(dX_new + b + (size_t)i * dim);
        }
        float4 yc = reinterpret_cast<const float4*>(y)[idx4];
        float hp0 = H_and_hp[16], hp1 = H_and_hp[17], hp2 = H_and_hp[18], hp3 = H_and_hp[19];
        reinterpret_cast<float4*>(dy)[idx4] = make_float4(
            hp0 * g[0].x + hp1 * g[1].x + hp2 * g[2].x + hp3 * g[3].x,
            hp0 * g[0].y + hp1 * g[1].y + hp2 * g[2].y + hp3 * g[3].y,
            hp0 * g[0].z + hp1 * g[1].z + hp2 * g[2].z + hp3 * g[3].z,
            hp0 * g[0].w + hp1 * g[1].w + hp2 * g[2].w + hp3 * g[3].w
        );
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float w0 = H_and_hp[0 * 4 + j], w1 = H_and_hp[1 * 4 + j], w2 = H_and_hp[2 * 4 + j], w3 = H_and_hp[3 * 4 + j];
            store_bf16x4(dX + b + (size_t)j * dim, make_float4(
                w0 * g[0].x + w1 * g[1].x + w2 * g[2].x + w3 * g[3].x,
                w0 * g[0].y + w1 * g[1].y + w2 * g[2].y + w3 * g[3].y,
                w0 * g[0].z + w1 * g[1].z + w2 * g[2].z + w3 * g[3].z,
                w0 * g[0].w + w1 * g[1].w + w2 * g[2].w + w3 * g[3].w
            ));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i * 4 + j] += g[i].x * x[j].x + g[i].y * x[j].y + g[i].z * x[j].z + g[i].w * x[j].w;
            }
            acc[16 + i] += g[i].x * yc.x + g[i].y * yc.y + g[i].z * yc.z + g[i].w * yc.w;
        }
    }
    #pragma unroll
    for (int k = 0; k < 20; ++k) s_acc[k][tid] = acc[k];
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int k = 0; k < 20; ++k) s_acc[k][tid] += s_acc[k][tid + s];
        }
        __syncthreads();
    }
    if (tid < 20) atomicAdd(&dH_and_dhp[tid], s_acc[tid][0]);
}

void galois_cuda_mhc_pre_fwd_bf16(const void* X, const float* h_pre_host, float* x_in, int rows, int dim) {
    size_t total4 = (size_t)rows * (dim >> 2);
    k_mhc_pre_fwd_bf16<<<(int)((total4 + 255) / 256), 256>>>((const __nv_bfloat16*)X, h_pre_host[0], h_pre_host[1], h_pre_host[2], h_pre_host[3], x_in, rows, dim);
}

void galois_cuda_mhc_post_fwd_bf16(const void* X, const float* y, const float* H_and_hp_host, void* X_new, int rows, int dim) {
    float* d_p = ensure_buf(g_mhc_param_buf, g_mhc_param_cap, 32);
    cudaMemcpyAsync(d_p, H_and_hp_host, 20 * sizeof(float), cudaMemcpyHostToDevice, 0);
    size_t total4 = (size_t)rows * (dim >> 2);
    k_mhc_post_fwd_bf16<<<(int)((total4 + 255) / 256), 256>>>((const __nv_bfloat16*)X, y, d_p, (__nv_bfloat16*)X_new, rows, dim);
}

void galois_cuda_mhc_pre_bwd_bf16(const void* X, const float* dx_in, const float* h_pre_host, void* dX, float* dh_pre_dev, int rows, int dim) {
    size_t total4 = (size_t)rows * (dim >> 2);
    int nb = (int)((total4 + 255) / 256);
    if (nb > 1024) nb = 1024;
    k_mhc_pre_bwd_bf16<<<nb, 256>>>((const __nv_bfloat16*)X, dx_in, h_pre_host[0], h_pre_host[1], h_pre_host[2], h_pre_host[3], (__nv_bfloat16*)dX, dh_pre_dev, rows, dim);
}

void galois_cuda_mhc_post_bwd_bf16(const void* X, const float* y, const void* dX_new, const float* H_and_hp_host,
                                   void* dX, float* dy, float* dH_and_dhp_dev, int rows, int dim) {
    float* d_p = ensure_buf(g_mhc_param_buf, g_mhc_param_cap, 32);
    cudaMemcpyAsync(d_p, H_and_hp_host, 20 * sizeof(float), cudaMemcpyHostToDevice, 0);
    size_t total4 = (size_t)rows * (dim >> 2);
    int nb = (int)((total4 + 255) / 256);
    if (nb > 1024) nb = 1024;
    k_mhc_post_bwd_bf16<<<nb, 256>>>((const __nv_bfloat16*)X, y, (const __nv_bfloat16*)dX_new, d_p, (__nv_bfloat16*)dX, dy, dH_and_dhp_dev, rows, dim);
}

// ============================================================================
// GPU-Fused Causal Byte Surprisal: s_t = clamp(-log P(x_t | h_{t-1}), 0, 8)
// 1 block of 256 threads per row -> 256x less D2H transfer than copying logits!
// ============================================================================
static int* g_surp_tok_buf = nullptr;
static size_t g_surp_tok_cap = 0;

__global__ void k_byte_surprisal_f32(
    const float* __restrict__ aux_logits, // [batch * seq_len, 256]
    const int* __restrict__ tokens,       // [batch * seq_len]
    float* __restrict__ out_surp,         // [batch * seq_len]
    int seq_len)
{
    int row = blockIdx.x;
    int t = row % seq_len;
    int tid = threadIdx.x; // 0..255
    if (t == 0) {
        if (tid == 0) out_surp[row] = 0.0f;
        return;
    }
    const float* row_logits = aux_logits + (size_t)(row - 1) * 256;
    float v = row_logits[tid];

    // Warp max
    float wmax = v;
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffff, wmax, off));
    __shared__ float s_buf[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) s_buf[warp] = wmax;
    __syncthreads();
    float bmax = (tid < 8) ? s_buf[tid] : -1e30f;
    if (warp == 0) {
        for (int off = 4; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, off));
        if (lane == 0) s_buf[0] = bmax;
    }
    __syncthreads();
    float mx = s_buf[0];

    // Warp sum of exp(v - mx)
    float e = __expf(v - mx);
    float wsum = e;
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xffffffff, wsum, off);
    if (lane == 0) s_buf[warp] = wsum;
    __syncthreads();
    float bsum = (tid < 8) ? s_buf[tid] : 0.0f;
    if (warp == 0) {
        for (int off = 4; off > 0; off >>= 1) bsum += __shfl_xor_sync(0xffffffff, bsum, off);
        if (lane == 0) {
            int tgt = tokens[row] & 255;
            float nll = -(row_logits[tgt] - mx - __logf(bsum + 1e-12f));
            out_surp[row] = fminf(fmaxf(nll, 0.0f), 8.0f);
        }
    }
}

void galois_cuda_byte_surprisal_f32(
    const float* aux_logits, const int* tokens_host, float* out_surp, int batch, int seq_len)
{
    int rows = batch * seq_len;
    if ((size_t)rows > g_surp_tok_cap) {
        if (g_surp_tok_buf) cudaFree(g_surp_tok_buf);
        g_surp_tok_cap = (size_t)rows * 2;
        cudaMalloc(&g_surp_tok_buf, g_surp_tok_cap * sizeof(int));
    }
    cudaMemcpyAsync(g_surp_tok_buf, tokens_host, (size_t)rows * sizeof(int), cudaMemcpyHostToDevice, 0);
    k_byte_surprisal_f32<<<rows, 256>>>(aux_logits, g_surp_tok_buf, out_surp, seq_len);
}


} // extern "C"
