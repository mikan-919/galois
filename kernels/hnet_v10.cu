// kernels/hnet_v10.cu — Galois-HNet v10 kernels:
//   1. Warp/SMEM Fused Fast Walsh-Hadamard Transform (FWHT) + Hadamard-Monarch FFN (BF16 Tensor Core StridedBatched)
//   2. Phasor-VSA (Complex FHRR) Superposition Pack & Parallel Unbind with exact analytical gradients
#include "common.cuh"

// =============================================================================
// Persistent workspaces for Monarch FFN
// =============================================================================
static __nv_bfloat16* g_mon_act_bf16 = nullptr; static size_t g_mon_act_cap = 0;
static __nv_bfloat16* g_mon_du_bf16  = nullptr; static size_t g_mon_du_cap  = 0;
static float*         g_mon_y_f32    = nullptr; static size_t g_mon_y_cap   = 0;
static int*           g_v10_int_a    = nullptr; static size_t g_v10_int_a_cap = 0;
static int*           g_v10_int_b    = nullptr; static size_t g_v10_int_b_cap = 0;

// =============================================================================
// Device Helper: In-SMEM Normalized FWHT for power-of-2 dim <= 1024 (blockDim.x = dim/2)
// =============================================================================
__device__ __forceinline__ void smem_fwht_inplace(float* s, int dim) {
    int tid = threadIdx.x;
    for (int stride = 1; stride < dim; stride <<= 1) {
        int mask = stride - 1;
        int i0 = ((tid & ~mask) << 1) | (tid & mask);
        int i1 = i0 + stride;
        float a = s[i0];
        float b = s[i1];
        if (stride < 32) {
            __syncwarp();
            s[i0] = a + b;
            s[i1] = a - b;
            __syncwarp();
        } else {
            __syncthreads();
            s[i0] = a + b;
            s[i1] = a - b;
            __syncthreads();
        }
    }
    float inv = rsqrtf((float)dim);
    s[tid] *= inv;
    s[tid + (dim >> 1)] *= inv;
    __syncthreads();
}

// FWHT(x[rows, d]) -> grouped BF16 [g, rows, d_g]
__global__ void k_fwht_to_grouped_bf16(
    const float* __restrict__ x, __nv_bfloat16* __restrict__ out_grouped,
    int rows, int d, int g, int d_g)
{
    extern __shared__ float s[];
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int half = d >> 1;
    const float* xr = x + (size_t)r * d;
    s[tid]        = xr[tid];
    s[tid + half] = xr[tid + half];
    __syncthreads();

    smem_fwht_inplace(s, d);

    // Scatter into [g, rows, d_g]
    int c0 = tid;
    int g0 = c0 / d_g;
    int l0 = c0 - g0 * d_g;
    out_grouped[((size_t)g0 * rows + r) * d_g + l0] = __float2bfloat16(s[c0]);

    int c1 = tid + half;
    int g1 = c1 / d_g;
    int l1 = c1 - g1 * d_g;
    out_grouped[((size_t)g1 * rows + r) * d_g + l1] = __float2bfloat16(s[c1]);
}

// un-group y_grouped[g, rows, d_g] -> FWHT -> add to x2_inout[rows, d] (or overwrite if !add_res)
__global__ void k_grouped_fwht_add_f32(
    const float* __restrict__ y_grouped, float* __restrict__ x2_inout,
    int rows, int d, int g, int d_g, int add_res)
{
    extern __shared__ float s[];
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int half = d >> 1;

    int c0 = tid;
    int g0 = c0 / d_g;
    int l0 = c0 - g0 * d_g;
    s[c0] = y_grouped[((size_t)g0 * rows + r) * d_g + l0];

    int c1 = tid + half;
    int g1 = c1 / d_g;
    int l1 = c1 - g1 * d_g;
    s[c1] = y_grouped[((size_t)g1 * rows + r) * d_g + l1];
    __syncthreads();

    smem_fwht_inplace(s, d);

    float* dst = x2_inout + (size_t)r * d;
    if (add_res) {
        dst[c0] += s[c0];
        dst[c1] += s[c1];
    } else {
        dst[c0] = s[c0];
        dst[c1] = s[c1];
    }
}

__global__ void k_mon_relu2_bf16_vec2(const __nv_bfloat162* __restrict__ u, __nv_bfloat162* __restrict__ act, size_t n2) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        float2 uv = __bfloat1622float2(u[idx]);
        float rx = (uv.x > 0.0f) ? uv.x : 0.0f;
        float ry = (uv.y > 0.0f) ? uv.y : 0.0f;
        act[idx] = __floats2bfloat162_rn(rx * rx, ry * ry);
    }
}

__global__ void k_mon_relu2_fwd_bwd_bf16_vec2(
    const __nv_bfloat162* __restrict__ u,
    __nv_bfloat162* __restrict__ dact_to_act,
    __nv_bfloat162* __restrict__ du, size_t n2)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        float2 uv = __bfloat1622float2(u[idx]);
        float2 dv = __bfloat1622float2(dact_to_act[idx]);
        float ax = (uv.x > 0.0f) ? (uv.x * uv.x) : 0.0f;
        float ay = (uv.y > 0.0f) ? (uv.y * uv.y) : 0.0f;
        float dux = (uv.x > 0.0f) ? (2.0f * uv.x * dv.x) : 0.0f;
        float duy = (uv.y > 0.0f) ? (2.0f * uv.y * dv.y) : 0.0f;
        dact_to_act[idx] = __floats2bfloat162_rn(ax, ay);
        du[idx]          = __floats2bfloat162_rn(dux, duy);
    }
}

// =============================================================================
// 1. Hadamard-Monarch FFN (BF16 Tensor Core StridedBatched)
//    y = H_d( BlockDiag(W2) * ReLU^2( BlockDiag(W1) * H_d(h2) ) )
//    W1: [g, h_g, d_g], W2: [g, d_g, h_g], where d = g * d_g
// =============================================================================
extern "C" void galois_cuda_monarch_ffn_fwd_bf16(
    const float* h2, const float* w1, const float* w2,
    float* x2_inout, void* z_bf16_out, void* u_bf16_out,
    int rows, int d, int g, int h_g)
{
    int d_g = d / g;
    const float alpha = 1.0f, beta0 = 0.0f;

    // 1. FWHT(h2) -> z_bf16_out [g, rows, d_g]
    k_fwht_to_grouped_bf16<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        h2, (__nv_bfloat16*)z_bf16_out, rows, d, g, d_g);

    // 2. u_bf16 [g, rows, h_g] = z_bf16 @ W1^T
    __nv_bfloat16* bf_w1 = get_or_cast_w_bf16(w1, (size_t)g * h_g * d_g);
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
        h_g, rows, d_g, &alpha,
        bf_w1, CUDA_R_16BF, d_g, (long long)h_g * d_g,
        z_bf16_out, CUDA_R_16BF, d_g, (long long)rows * d_g,
        &beta0,
        u_bf16_out, CUDA_R_16BF, h_g, (long long)rows * h_g,
        g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 3. act_bf16 = relu2(u_bf16)
    size_t total_u = (size_t)g * rows * h_g;
    __nv_bfloat16* act_bf16 = ensure_buf(g_mon_act_bf16, g_mon_act_cap, total_u);
    size_t n2 = total_u >> 1;
    k_mon_relu2_bf16_vec2<<<(int)((n2 + 255) / 256), 256>>>(
        (const __nv_bfloat162*)u_bf16_out, (__nv_bfloat162*)act_bf16, n2);

    // 4. y_grouped_f32 [g, rows, d_g] = act_bf16 @ W2^T
    __nv_bfloat16* bf_w2 = get_or_cast_w_bf16(w2, (size_t)g * d_g * h_g);
    float* y_f32 = ensure_buf(g_mon_y_f32, g_mon_y_cap, (size_t)rows * d);
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
        d_g, rows, h_g, &alpha,
        bf_w2, CUDA_R_16BF, h_g, (long long)d_g * h_g,
        act_bf16, CUDA_R_16BF, h_g, (long long)rows * h_g,
        &beta0,
        y_f32, CUDA_R_32F, d_g, (long long)rows * d_g,
        g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 5. x2_inout += FWHT(un-group(y_grouped_f32))
    k_grouped_fwht_add_f32<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        y_f32, x2_inout, rows, d, g, d_g, 1);
}

extern "C" void galois_cuda_monarch_ffn_bwd_bf16(
    const float* dx2, const void* z_bf16, const void* u_bf16,
    const float* w1, const float* w2,
    float* dh2_out, float* gw1, float* gw2,
    int rows, int d, int g, int h_g)
{
    int d_g = d / g;
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;

    // 1. dy_bf16 [g, rows, d_g] = grouped(FWHT(dx2))
    __nv_bfloat16* dy_bf16 = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)rows * d);
    k_fwht_to_grouped_bf16<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        dx2, dy_bf16, rows, d, g, d_g);

    // 2. dact_bf16 [g, rows, h_g] = dy_bf16 @ W2
    size_t total_u = (size_t)g * rows * h_g;
    __nv_bfloat16* bf_w2 = get_or_cast_w_bf16(w2, (size_t)g * d_g * h_g);
    __nv_bfloat16* dact_bf16 = ensure_buf(g_mon_act_bf16, g_mon_act_cap, total_u);
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
        h_g, rows, d_g, &alpha,
        bf_w2, CUDA_R_16BF, h_g, (long long)d_g * h_g,
        dy_bf16, CUDA_R_16BF, d_g, (long long)rows * d_g,
        &beta0,
        dact_bf16, CUDA_R_16BF, h_g, (long long)rows * h_g,
        g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 3. Fused relu2 fwd+bwd: dact_bf16 -> act_bf16, produce du_bf16
    __nv_bfloat16* du_bf16 = ensure_buf(g_mon_du_bf16, g_mon_du_cap, total_u);
    size_t n2 = total_u >> 1;
    k_mon_relu2_fwd_bwd_bf16_vec2<<<(int)((n2 + 255) / 256), 256>>>(
        (const __nv_bfloat162*)u_bf16, (__nv_bfloat162*)dact_bf16, (__nv_bfloat162*)du_bf16, n2);

    // 4. gw2 [g, d_g, h_g] += dy_bf16^T @ act_bf16
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
        h_g, d_g, rows, &alpha,
        dact_bf16, CUDA_R_16BF, h_g, (long long)rows * h_g,
        dy_bf16, CUDA_R_16BF, d_g, (long long)rows * d_g,
        &beta1,
        gw2, CUDA_R_32F, h_g, (long long)d_g * h_g,
        g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 5. dz_f32 [g, rows, d_g] = du_bf16 @ W1
    __nv_bfloat16* bf_w1 = get_or_cast_w_bf16(w1, (size_t)g * h_g * d_g);
    float* dz_f32 = ensure_buf(g_mon_y_f32, g_mon_y_cap, (size_t)rows * d);
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
        d_g, rows, h_g, &alpha,
        bf_w1, CUDA_R_16BF, d_g, (long long)h_g * d_g,
        du_bf16, CUDA_R_16BF, h_g, (long long)rows * h_g,
        &beta0,
        dz_f32, CUDA_R_32F, d_g, (long long)rows * d_g,
        g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 6. gw1 [g, h_g, d_g] += du_bf16^T @ z_bf16
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
        d_g, h_g, rows, &alpha,
        z_bf16, CUDA_R_16BF, d_g, (long long)rows * d_g,
        du_bf16, CUDA_R_16BF, h_g, (long long)rows * h_g,
        &beta1,
        gw1, CUDA_R_32F, d_g, (long long)h_g * d_g,
        g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 7. dh2_out = FWHT(un-group(dz_f32))
    k_grouped_fwht_add_f32<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        dz_f32, dh2_out, rows, d, g, d_g, 0);
}

// =============================================================================
// 1b. Hadamard-Monarch Square Linear + Residual (BF16 Tensor Core StridedBatched)
//     x_inout += FWHT( BlockDiag(W) * FWHT(x_in) ), W: [g, d_g, d_g]
// =============================================================================
extern "C" void galois_cuda_monarch_linear_fwd_bf16(
    const float* x_in, const float* w, float* x_inout, void* z_bf16_out,
    int rows, int d, int g)
{
    int d_g = d / g;
    const float alpha = 1.0f, beta0 = 0.0f;

    k_fwht_to_grouped_bf16<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        x_in, (__nv_bfloat16*)z_bf16_out, rows, d, g, d_g);

    __nv_bfloat16* bf_w = get_or_cast_w_bf16(w, (size_t)g * d_g * d_g);
    float* y_f32 = ensure_buf(g_mon_y_f32, g_mon_y_cap, (size_t)rows * d);
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
        d_g, rows, d_g, &alpha,
        bf_w, CUDA_R_16BF, d_g, (long long)d_g * d_g,
        z_bf16_out, CUDA_R_16BF, d_g, (long long)rows * d_g,
        &beta0,
        y_f32, CUDA_R_32F, d_g, (long long)rows * d_g,
        g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    k_grouped_fwht_add_f32<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        y_f32, x_inout, rows, d, g, d_g, 1);
}

extern "C" void galois_cuda_monarch_linear_bwd_bf16(
    const float* dout, const void* z_bf16, const float* w,
    float* dx_out, float* gw,
    int rows, int d, int g)
{
    int d_g = d / g;
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;

    __nv_bfloat16* dy_bf16 = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)rows * d);
    k_fwht_to_grouped_bf16<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        dout, dy_bf16, rows, d, g, d_g);

    // gw [g, d_g, d_g] += dy_bf16^T @ z_bf16
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
        d_g, d_g, rows, &alpha,
        z_bf16, CUDA_R_16BF, d_g, (long long)rows * d_g,
        dy_bf16, CUDA_R_16BF, d_g, (long long)rows * d_g,
        &beta1,
        gw, CUDA_R_32F, d_g, (long long)d_g * d_g,
        g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // dz_f32 [g, rows, d_g] = dy_bf16 @ W
    __nv_bfloat16* bf_w = get_or_cast_w_bf16(w, (size_t)g * d_g * d_g);
    float* dz_f32 = ensure_buf(g_mon_y_f32, g_mon_y_cap, (size_t)rows * d);
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
        d_g, rows, d_g, &alpha,
        bf_w, CUDA_R_16BF, d_g, (long long)d_g * d_g,
        dy_bf16, CUDA_R_16BF, d_g, (long long)rows * d_g,
        &beta0,
        dz_f32, CUDA_R_32F, d_g, (long long)rows * d_g,
        g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    k_grouped_fwht_add_f32<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        dz_f32, dx_out, rows, d, g, d_g, 0);
}

// =============================================================================
// 2. Phasor-VSA (Complex FHRR) Superposition Pack & Parallel Unbind
//    Treats d floats as d/2 complex pairs (2j, 2j+1) with learnable frequencies omega[d/2].
//    Zero atomicAdd on activations (slot-parallel spans)!
// =============================================================================

__global__ void k_phasor_pack_fwd_f32(
    const float* __restrict__ x, const float* __restrict__ omega,
    const int* __restrict__ span_start, const int* __restrict__ span_end,
    float* __restrict__ out, int total_slots, int dim)
{
    int slot = blockIdx.x;
    int j = threadIdx.x;
    int half = dim >> 1;
    if (slot >= total_slots || j >= half) return;

    int t0 = span_start[slot];
    int t1 = span_end[slot];
    int len = t1 - t0;
    if (len <= 0) {
        out[(size_t)slot * dim + 2 * j]     = 0.0f;
        out[(size_t)slot * dim + 2 * j + 1] = 0.0f;
        return;
    }

    float w = omega[j];
    float acc_u = 0.0f, acc_v = 0.0f;
    for (int t = t0; t < t1; ++t) {
        float delta = (float)(t - t0);
        float s, c;
        __sincosf(w * delta, &s, &c);
        float xu = x[(size_t)t * dim + 2 * j];
        float xv = x[(size_t)t * dim + 2 * j + 1];
        acc_u += xu * c - xv * s;
        acc_v += xu * s + xv * c;
    }
    float inv_sqrt = rsqrtf((float)len);
    out[(size_t)slot * dim + 2 * j]     = acc_u * inv_sqrt;
    out[(size_t)slot * dim + 2 * j + 1] = acc_v * inv_sqrt;
}

__global__ void k_phasor_pack_bwd_f32(
    const float* __restrict__ x, const float* __restrict__ omega,
    const int* __restrict__ span_start, const int* __restrict__ span_end,
    const float* __restrict__ dout,
    float* __restrict__ dx, float* __restrict__ domega,
    int total_slots, int dim)
{
    int slot = blockIdx.x;
    int j = threadIdx.x;
    int half = dim >> 1;
    if (slot >= total_slots || j >= half) return;

    int t0 = span_start[slot];
    int t1 = span_end[slot];
    int len = t1 - t0;
    if (len <= 0) return;

    float inv_sqrt = rsqrtf((float)len);
    float gu = dout[(size_t)slot * dim + 2 * j]     * inv_sqrt;
    float gv = dout[(size_t)slot * dim + 2 * j + 1] * inv_sqrt;
    float w = omega[j];
    float dw = 0.0f;

    for (int t = t0; t < t1; ++t) {
        float delta = (float)(t - t0);
        float s, c;
        __sincosf(w * delta, &s, &c);
        float xu = x[(size_t)t * dim + 2 * j];
        float xv = x[(size_t)t * dim + 2 * j + 1];

        dx[(size_t)t * dim + 2 * j]     += gu * c + gv * s;
        dx[(size_t)t * dim + 2 * j + 1] += -gu * s + gv * c;

        // d(rot)/dtheta = (-rot_v, rot_u)
        float ru = xu * c - xv * s;
        float rv = xu * s + xv * c;
        dw += (-gu * rv + gv * ru) * delta;
    }
    if (dw != 0.0f) atomicAdd(&domega[j], dw);
}

__global__ void k_phasor_unbind_fwd_f32(
    const float* __restrict__ c_in, const float* __restrict__ omega,
    const int* __restrict__ chunk_of_tok, const int* __restrict__ chunk_pos,
    float* __restrict__ out, int rows, int dim)
{
    int r = blockIdx.x;
    int j = threadIdx.x;
    int half = dim >> 1;
    if (r >= rows || j >= half) return;

    int slot = chunk_of_tok[r];
    float delta = (float)chunk_pos[r];
    float s, c;
    __sincosf(omega[j] * delta, &s, &c);

    float cu = c_in[(size_t)slot * dim + 2 * j];
    float cv = c_in[(size_t)slot * dim + 2 * j + 1];
    // Inverse rotation R(-theta)
    out[(size_t)r * dim + 2 * j]     = cu * c + cv * s;
    out[(size_t)r * dim + 2 * j + 1] = -cu * s + cv * c;
}

__global__ void k_phasor_unbind_bwd_f32(
    const float* __restrict__ c_in, const float* __restrict__ omega,
    const int* __restrict__ dec_start, const int* __restrict__ dec_end,
    const float* __restrict__ dout,
    float* __restrict__ dc_in, float* __restrict__ domega,
    int total_slots, int dim)
{
    int slot = blockIdx.x;
    int j = threadIdx.x;
    int half = dim >> 1;
    if (slot >= total_slots || j >= half) return;

    int t0 = dec_start[slot];
    int t1 = dec_end[slot];
    if (t0 >= t1) {
        dc_in[(size_t)slot * dim + 2 * j]     = 0.0f;
        dc_in[(size_t)slot * dim + 2 * j + 1] = 0.0f;
        return;
    }

    float w = omega[j];
    float cu = c_in[(size_t)slot * dim + 2 * j];
    float cv = c_in[(size_t)slot * dim + 2 * j + 1];
    float acc_u = 0.0f, acc_v = 0.0f, dw = 0.0f;

    for (int t = t0; t < t1; ++t) {
        float delta = (float)(t - t0);
        float s, c;
        __sincosf(w * delta, &s, &c);
        float gu = dout[(size_t)t * dim + 2 * j];
        float gv = dout[(size_t)t * dim + 2 * j + 1];

        // Transpose of R(-theta) is R(+theta)
        acc_u += gu * c - gv * s;
        acc_v += gu * s + gv * c;

        // U = R(-theta) c = (cu*c + cv*s, -cu*s + cv*c)
        // dU/dtheta = (U_v, -U_u)
        float uu = cu * c + cv * s;
        float uv = -cu * s + cv * c;
        dw += (gu * uv - gv * uu) * delta;
    }
    dc_in[(size_t)slot * dim + 2 * j]     = acc_u;
    dc_in[(size_t)slot * dim + 2 * j + 1] = acc_v;
    if (dw != 0.0f) atomicAdd(&domega[j], dw);
}

extern "C" void galois_cuda_phasor_pack_fwd_f32(
    const float* x, const float* omega,
    const int* span_start_host, const int* span_end_host,
    float* out, int total_slots, int dim)
{
    int* d_s0 = ensure_buf(g_v10_int_a, g_v10_int_a_cap, (size_t)total_slots);
    int* d_s1 = ensure_buf(g_v10_int_b, g_v10_int_b_cap, (size_t)total_slots);
    cudaMemcpyAsync(d_s0, span_start_host, (size_t)total_slots * sizeof(int), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_s1, span_end_host,   (size_t)total_slots * sizeof(int), cudaMemcpyHostToDevice, 0);
    k_phasor_pack_fwd_f32<<<total_slots, dim >> 1>>>(x, omega, d_s0, d_s1, out, total_slots, dim);
}

extern "C" void galois_cuda_phasor_pack_bwd_f32(
    const float* x, const float* omega,
    const int* span_start_host, const int* span_end_host,
    const float* dout, float* dx_inout, float* domega_inout,
    int total_slots, int dim)
{
    int* d_s0 = ensure_buf(g_v10_int_a, g_v10_int_a_cap, (size_t)total_slots);
    int* d_s1 = ensure_buf(g_v10_int_b, g_v10_int_b_cap, (size_t)total_slots);
    cudaMemcpyAsync(d_s0, span_start_host, (size_t)total_slots * sizeof(int), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_s1, span_end_host,   (size_t)total_slots * sizeof(int), cudaMemcpyHostToDevice, 0);
    k_phasor_pack_bwd_f32<<<total_slots, dim >> 1>>>(x, omega, d_s0, d_s1, dout, dx_inout, domega_inout, total_slots, dim);
}

extern "C" void galois_cuda_phasor_unbind_fwd_f32(
    const float* c_in, const float* omega,
    const int* chunk_of_tok_host, const int* chunk_pos_host,
    float* out, int rows, int dim)
{
    int* d_cot = ensure_buf(g_v10_int_a, g_v10_int_a_cap, (size_t)rows);
    int* d_pos = ensure_buf(g_v10_int_b, g_v10_int_b_cap, (size_t)rows);
    cudaMemcpyAsync(d_cot, chunk_of_tok_host, (size_t)rows * sizeof(int), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_pos, chunk_pos_host,    (size_t)rows * sizeof(int), cudaMemcpyHostToDevice, 0);
    k_phasor_unbind_fwd_f32<<<rows, dim >> 1>>>(c_in, omega, d_cot, d_pos, out, rows, dim);
}

extern "C" void galois_cuda_phasor_unbind_bwd_f32(
    const float* c_in, const float* omega,
    const int* dec_start_host, const int* dec_end_host,
    const float* dout, float* dc_in_out, float* domega_inout,
    int total_slots, int dim)
{
    int* d_s0 = ensure_buf(g_v10_int_a, g_v10_int_a_cap, (size_t)total_slots);
    int* d_s1 = ensure_buf(g_v10_int_b, g_v10_int_b_cap, (size_t)total_slots);
    cudaMemcpyAsync(d_s0, dec_start_host, (size_t)total_slots * sizeof(int), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(d_s1, dec_end_host,   (size_t)total_slots * sizeof(int), cudaMemcpyHostToDevice, 0);
    k_phasor_unbind_bwd_f32<<<total_slots, dim >> 1>>>(c_in, omega, d_s0, d_s1, dout, dc_in_out, domega_inout, total_slots, dim);
}

// =============================================================================
// 3. Hadamard-Subspace Monarch-MoE (H-MonMoE) FFN — Strict Causal Top-1/Subspace
//    G = d / 64 orthogonal Hadamard subspaces (d_g = 64), E experts per subspace.
//    Zero CPU-GPU sync, zero sorting, Aux-Loss-Free GPU bias load-balancing,
//    and 100% BF16 Tensor Core StridedBatched GEMMs (batch = G * E).
// =============================================================================
static int*   g_moe_counts = nullptr; static size_t g_moe_counts_cap = 0;
static float* g_moe_dscore = nullptr; static size_t g_moe_dscore_cap = 0;
static __nv_bfloat16* g_moe_dy_bf16 = nullptr; static size_t g_moe_dy_cap = 0;

// Fused FWHT + Per-Subspace Warp Router + Sigmoid Gate + Atomic Slot Pack (d_g == 64)
__global__ void k_hmon_moe_fwht_route_pack(
    const float* __restrict__ h2,
    const float* __restrict__ w_r,      // [G * E, 64]
    const float* __restrict__ b_r,      // [G * E]
    int* __restrict__ counts,           // [G * E]
    __nv_bfloat16* __restrict__ z_pack, // [G * E, cap, 64]
    int* __restrict__ tok_route,        // [rows, G] -> e * cap + pos (or -1)
    float* __restrict__ tok_gate,       // [rows, G]
    int* __restrict__ slot_tok,         // [G * E, cap] -> r (or -1)
    int rows, int d, int g_cnt, int e_sub, int cap)
{
    extern __shared__ float s[];
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int half = d >> 1;
    const float* xr = h2 + (size_t)r * d;
    s[tid]        = xr[tid];
    s[tid + half] = xr[tid + half];
    __syncthreads();

    smem_fwht_inplace(s, d);

    // 1 warp per subspace g (32 lanes x 2 floats = 64 = d_g)
    int g = tid >> 5;
    int l = tid & 31;
    float z0 = s[g * 64 + l];
    float z1 = s[g * 64 + 32 + l];

    int best_e = 0;
    float best_sel = -1e30f;
    float best_score = 0.0f;
    for (int e = 0; e < e_sub; ++e) {
        const float* wr = w_r + (size_t)(g * e_sub + e) * 64;
        float dot = z0 * wr[l] + z1 * wr[32 + l];
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFF, dot, off);
        }
        if (l == 0) {
            float sel = dot + b_r[g * e_sub + e];
            if (sel > best_sel) {
                best_sel = sel;
                best_e = e;
                best_score = dot;
            }
        }
    }
    int pos = -1;
    if (l == 0) {
        float gate = 1.0f / (1.0f + expf(-best_score));
        int ge = g * e_sub + best_e;
        pos = atomicAdd(&counts[ge], 1);
        if (pos < cap) {
            tok_route[(size_t)r * g_cnt + g] = best_e * cap + pos;
            tok_gate[(size_t)r * g_cnt + g]  = gate;
            slot_tok[(size_t)ge * cap + pos] = r;
        } else {
            tok_route[(size_t)r * g_cnt + g] = -1;
            tok_gate[(size_t)r * g_cnt + g]  = 0.0f;
        }
    }
    best_e = __shfl_sync(0xFFFFFFFF, best_e, 0);
    pos    = __shfl_sync(0xFFFFFFFF, pos, 0);
    if (pos >= 0 && pos < cap) {
        size_t dst = ((size_t)(g * e_sub + best_e) * cap + pos) * 64;
        z_pack[dst + l]      = __float2bfloat16(z0);
        z_pack[dst + 32 + l] = __float2bfloat16(z1);
    }
}

// DeepSeek-V3 Aux-Loss-Free Load-Balancing Bias Update on GPU
__global__ void k_hmon_moe_update_bias(
    const int* __restrict__ counts, float* __restrict__ b_r,
    int total_ge, float target_load)
{
    int ge = blockIdx.x * blockDim.x + threadIdx.x;
    if (ge < total_ge) {
        float c = (float)counts[ge];
        float b = b_r[ge] + ((c > target_load) ? -0.002f : (c < target_load ? 0.002f : 0.0f));
        b_r[ge] = fminf(2.0f, fmaxf(-2.0f, b));
    }
}

// Unpack gated y_pack_bf16 -> FWHT -> add to x2_inout
__global__ void k_hmon_moe_unpack_fwht_add(
    const __nv_bfloat16* __restrict__ y_pack,
    const int* __restrict__ tok_route,
    const float* __restrict__ tok_gate,
    float* __restrict__ x2_inout,
    int rows, int d, int g_cnt, int e_sub, int cap)
{
    extern __shared__ float s[];
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int half = d >> 1;

    int c0 = tid;
    int g0 = c0 >> 6;
    int l0 = c0 & 63;
    int ep0 = tok_route[(size_t)r * g_cnt + g0];
    s[c0] = (ep0 >= 0) ? (tok_gate[(size_t)r * g_cnt + g0] * __bfloat162float(y_pack[((size_t)g0 * e_sub * cap + ep0) * 64 + l0])) : 0.0f;

    int c1 = tid + half;
    int g1 = c1 >> 6;
    int l1 = c1 & 63;
    int ep1 = tok_route[(size_t)r * g_cnt + g1];
    s[c1] = (ep1 >= 0) ? (tok_gate[(size_t)r * g_cnt + g1] * __bfloat162float(y_pack[((size_t)g1 * e_sub * cap + ep1) * 64 + l1])) : 0.0f;
    __syncthreads();

    smem_fwht_inplace(s, d);

    float* dst = x2_inout + (size_t)r * d;
    dst[c0] += s[c0];
    dst[c1] += s[c1];
}

// Backward: FWHT(dx2) -> pack gated dy_pack_bf16 + compute exact router slot_dscore
__global__ void k_hmon_moe_bwd_fwht_pack(
    const float* __restrict__ dx2,
    const __nv_bfloat16* __restrict__ y_pack,
    const int* __restrict__ tok_route,
    const float* __restrict__ tok_gate,
    __nv_bfloat16* __restrict__ dy_pack,
    float* __restrict__ slot_dscore,
    int rows, int d, int g_cnt, int e_sub, int cap)
{
    extern __shared__ float s[];
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int half = d >> 1;
    const float* xr = dx2 + (size_t)r * d;
    s[tid]        = xr[tid];
    s[tid + half] = xr[tid + half];
    __syncthreads();

    smem_fwht_inplace(s, d);

    int g = tid >> 5;
    int l = tid & 31;
    int ep = tok_route[(size_t)r * g_cnt + g];
    if (ep >= 0) {
        float gate = tok_gate[(size_t)r * g_cnt + g];
        float dy0 = s[g * 64 + l];
        float dy1 = s[g * 64 + 32 + l];
        size_t slot_idx = (size_t)g * e_sub * cap + ep;
        size_t off = slot_idx * 64;
        dy_pack[off + l]      = __float2bfloat16(gate * dy0);
        dy_pack[off + 32 + l] = __float2bfloat16(gate * dy1);

        float dg = dy0 * __bfloat162float(y_pack[off + l]) + dy1 * __bfloat162float(y_pack[off + 32 + l]);
        for (int sh = 16; sh > 0; sh >>= 1) {
            dg += __shfl_down_sync(0xFFFFFFFF, dg, sh);
        }
        if (l == 0) {
            slot_dscore[slot_idx] = dg * gate * (1.0f - gate);
        }
    }
}

// Backward: accumulate router weight grad gw_r[ge, 64] without atomics
__global__ void k_hmon_moe_bwd_router_w(
    const __nv_bfloat16* __restrict__ z_pack,
    const int* __restrict__ slot_tok,
    const float* __restrict__ slot_dscore,
    float* __restrict__ gw_r,
    int total_ge, int cap)
{
    int ge = blockIdx.x;
    int l = threadIdx.x; // 0..63
    if (ge >= total_ge || l >= 64) return;
    float acc = 0.0f;
    size_t base = (size_t)ge * cap;
    for (int pos = 0; pos < cap; ++pos) {
        if (slot_tok[base + pos] >= 0) {
            acc += slot_dscore[base + pos] * __bfloat162float(z_pack[(base + pos) * 64 + l]);
        }
    }
    gw_r[(size_t)ge * 64 + l] += acc;
}

// Backward: unpack dz_pack + router input grad -> FWHT -> dh2_out
__global__ void k_hmon_moe_bwd_unpack_fwht(
    const float* __restrict__ dz_pack,
    const float* __restrict__ slot_dscore,
    const float* __restrict__ w_r,
    const int* __restrict__ tok_route,
    float* __restrict__ dh2_out,
    int rows, int d, int g_cnt, int e_sub, int cap)
{
    extern __shared__ float s[];
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int half = d >> 1;

    int c0 = tid;
    int g0 = c0 >> 6;
    int l0 = c0 & 63;
    int ep0 = tok_route[(size_t)r * g_cnt + g0];
    if (ep0 >= 0) {
        int e0 = ep0 / cap;
        size_t slot0 = (size_t)g0 * e_sub * cap + ep0;
        s[c0] = dz_pack[slot0 * 64 + l0] + slot_dscore[slot0] * w_r[(size_t)(g0 * e_sub + e0) * 64 + l0];
    } else {
        s[c0] = 0.0f;
    }

    int c1 = tid + half;
    int g1 = c1 >> 6;
    int l1 = c1 & 63;
    int ep1 = tok_route[(size_t)r * g_cnt + g1];
    if (ep1 >= 0) {
        int e1 = ep1 / cap;
        size_t slot1 = (size_t)g1 * e_sub * cap + ep1;
        s[c1] = dz_pack[slot1 * 64 + l1] + slot_dscore[slot1] * w_r[(size_t)(g1 * e_sub + e1) * 64 + l1];
    } else {
        s[c1] = 0.0f;
    }
    __syncthreads();

    smem_fwht_inplace(s, d);

    float* dst = dh2_out + (size_t)r * d;
    dst[c0] = s[c0];
    dst[c1] = s[c1];
}

extern "C" void galois_cuda_hmon_moe_ffn_fwd_bf16(
    const float* h2, const float* w1, const float* w2, const float* w_r,
    float* b_r_inout, float* x2_inout,
    void* z_pack_bf16_out, void* u_pack_bf16_out, void* y_pack_bf16_out,
    int* tok_route_out, float* tok_gate_out, int* slot_tok_out,
    int rows, int d, int g_cnt, int e_sub, int h_e, int cap, int update_bias)
{
    int d_g = d / g_cnt; // 64
    int total_ge = g_cnt * e_sub;
    const float alpha = 1.0f, beta0 = 0.0f;

    int* counts = ensure_buf(g_moe_counts, g_moe_counts_cap, (size_t)total_ge);
    cudaMemsetAsync(counts, 0, (size_t)total_ge * sizeof(int), 0);
    cudaMemsetAsync(z_pack_bf16_out, 0, (size_t)total_ge * cap * d_g * sizeof(__nv_bfloat16), 0);
    cudaMemsetAsync(slot_tok_out, 0xFF, (size_t)total_ge * cap * sizeof(int), 0); // -1

    k_hmon_moe_fwht_route_pack<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        h2, w_r, b_r_inout, counts, (__nv_bfloat16*)z_pack_bf16_out,
        tok_route_out, tok_gate_out, slot_tok_out, rows, d, g_cnt, e_sub, cap);

    if (update_bias) {
        k_hmon_moe_update_bias<<<(total_ge + 63) / 64, 64>>>(
            counts, b_r_inout, total_ge, (float)rows / (float)e_sub);
    }

    __nv_bfloat16* bf_w1 = get_or_cast_w_bf16(w1, (size_t)total_ge * h_e * d_g);
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
        h_e, cap, d_g, &alpha,
        bf_w1, CUDA_R_16BF, d_g, (long long)h_e * d_g,
        z_pack_bf16_out, CUDA_R_16BF, d_g, (long long)cap * d_g,
        &beta0,
        u_pack_bf16_out, CUDA_R_16BF, h_e, (long long)cap * h_e,
        total_ge, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    size_t total_u = (size_t)total_ge * cap * h_e;
    __nv_bfloat16* act_bf16 = ensure_buf(g_mon_act_bf16, g_mon_act_cap, total_u);
    size_t n2 = total_u >> 1;
    k_mon_relu2_bf16_vec2<<<(int)((n2 + 255) / 256), 256>>>(
        (const __nv_bfloat162*)u_pack_bf16_out, (__nv_bfloat162*)act_bf16, n2);

    __nv_bfloat16* bf_w2 = get_or_cast_w_bf16(w2, (size_t)total_ge * d_g * h_e);
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
        d_g, cap, h_e, &alpha,
        bf_w2, CUDA_R_16BF, h_e, (long long)d_g * h_e,
        act_bf16, CUDA_R_16BF, h_e, (long long)cap * h_e,
        &beta0,
        y_pack_bf16_out, CUDA_R_16BF, d_g, (long long)cap * d_g,
        total_ge, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    k_hmon_moe_unpack_fwht_add<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        (const __nv_bfloat16*)y_pack_bf16_out, tok_route_out, tok_gate_out,
        x2_inout, rows, d, g_cnt, e_sub, cap);
}

extern "C" void galois_cuda_hmon_moe_ffn_bwd_bf16(
    const float* dx2,
    const void* z_pack_bf16, const void* u_pack_bf16, const void* y_pack_bf16,
    const int* tok_route, const float* tok_gate, const int* slot_tok,
    const float* w1, const float* w2, const float* w_r,
    float* dh2_out, float* gw1, float* gw2, float* gw_r,
    int rows, int d, int g_cnt, int e_sub, int h_e, int cap)
{
    int d_g = d / g_cnt; // 64
    int total_ge = g_cnt * e_sub;
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;

    size_t pack_d = (size_t)total_ge * cap * d_g;
    __nv_bfloat16* dy_pack = ensure_buf(g_moe_dy_bf16, g_moe_dy_cap, pack_d);
    float* slot_dscore = ensure_buf(g_moe_dscore, g_moe_dscore_cap, (size_t)total_ge * cap);
    cudaMemsetAsync(dy_pack, 0, pack_d * sizeof(__nv_bfloat16), 0);
    cudaMemsetAsync(slot_dscore, 0, (size_t)total_ge * cap * sizeof(float), 0);

    k_hmon_moe_bwd_fwht_pack<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        dx2, (const __nv_bfloat16*)y_pack_bf16, tok_route, tok_gate,
        dy_pack, slot_dscore, rows, d, g_cnt, e_sub, cap);

    size_t total_u = (size_t)total_ge * cap * h_e;
    __nv_bfloat16* dact_bf16 = ensure_buf(g_mon_act_bf16, g_mon_act_cap, total_u);
    __nv_bfloat16* du_bf16   = ensure_buf(g_mon_du_bf16,  g_mon_du_cap,  total_u);
    __nv_bfloat16* bf_w2     = get_or_cast_w_bf16(w2, (size_t)total_ge * d_g * h_e);

    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
        h_e, cap, d_g, &alpha,
        bf_w2, CUDA_R_16BF, h_e, (long long)d_g * h_e,
        dy_pack, CUDA_R_16BF, d_g, (long long)cap * d_g,
        &beta0,
        dact_bf16, CUDA_R_16BF, h_e, (long long)cap * h_e,
        total_ge, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    size_t n2 = total_u >> 1;
    k_mon_relu2_fwd_bwd_bf16_vec2<<<(int)((n2 + 255) / 256), 256>>>(
        (const __nv_bfloat162*)u_pack_bf16,
        (__nv_bfloat162*)dact_bf16,
        (__nv_bfloat162*)du_bf16, n2);

    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
        h_e, d_g, cap, &alpha,
        dact_bf16, CUDA_R_16BF, h_e, (long long)cap * h_e,
        dy_pack,   CUDA_R_16BF, d_g, (long long)cap * d_g,
        &beta1,
        gw2, CUDA_R_32F, h_e, (long long)d_g * h_e,
        total_ge, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
        d_g, h_e, cap, &alpha,
        z_pack_bf16, CUDA_R_16BF, d_g, (long long)cap * d_g,
        du_bf16,     CUDA_R_16BF, h_e, (long long)cap * h_e,
        &beta1,
        gw1, CUDA_R_32F, d_g, (long long)h_e * d_g,
        total_ge, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    __nv_bfloat16* bf_w1 = get_or_cast_w_bf16(w1, (size_t)total_ge * h_e * d_g);
    float* dz_pack = ensure_buf(g_mon_y_f32, g_mon_y_cap, pack_d);
    cublasGemmStridedBatchedEx(
        get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
        d_g, cap, h_e, &alpha,
        bf_w1,   CUDA_R_16BF, d_g, (long long)h_e * d_g,
        du_bf16, CUDA_R_16BF, h_e, (long long)cap * h_e,
        &beta0,
        dz_pack, CUDA_R_32F, d_g, (long long)cap * d_g,
        total_ge, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    k_hmon_moe_bwd_router_w<<<total_ge, 64>>>(
        (const __nv_bfloat16*)z_pack_bf16, slot_tok, slot_dscore, gw_r, total_ge, cap);

    k_hmon_moe_bwd_unpack_fwht<<<rows, d >> 1, (size_t)d * sizeof(float)>>>(
        dz_pack, slot_dscore, w_r, tok_route, dh2_out, rows, d, g_cnt, e_sub, cap);
}

// =============================================================================
// 5. PixelHNet (v11): Fused Engram-Conditional Pixel Pack & Byte Head
// =============================================================================

static int*   g_pix_tok_d   = nullptr;
static size_t g_pix_tok_cap = 0;

static int* ensure_pix_i32(const int* host_ptr, size_t n) {
    if (g_pix_tok_cap < n) {
        if (g_pix_tok_d) cudaFree(g_pix_tok_d);
        cudaMalloc(&g_pix_tok_d, n * sizeof(int));
        g_pix_tok_cap = n;
    }
    cudaMemcpy(g_pix_tok_d, host_ptr, n * sizeof(int), cudaMemcpyHostToDevice);
    return g_pix_tok_d;
}

__global__ void k_pixel_pack_fwd(
    const int*   __restrict__ tokens,
    const float* __restrict__ byte_emb,
    const float* __restrict__ eraw,
    float*       __restrict__ pack_out,
    int B, int T, int M, int M_act, int K, int d_b, int d_e)
{
    int bm = blockIdx.x;
    if (bm >= B * M) return;
    int b = bm / M;
    int m = bm % M;
    int stride_k = d_b + d_e;
    int row_dim  = K * stride_k;
    float* dst = pack_out + (size_t)bm * row_dim;
    for (int idx = threadIdx.x; idx < row_dim; idx += blockDim.x) {
        int j = idx / stride_k;
        int c = idx % stride_k;
        int pos = m * K - (K - 1) + j;
        if (m < M_act && pos >= 0 && pos < T) {
            if (c < d_b) {
                int tok = tokens[b * T + pos];
                dst[idx] = byte_emb[(size_t)tok * d_b + c];
            } else {
                dst[idx] = eraw[(size_t)(b * T + pos) * d_e + (c - d_b)];
            }
        } else if (m < M_act && pos < 0) {
            if (c < d_b) {
                dst[idx] = byte_emb[(size_t)256 * d_b + c];
            } else {
                dst[idx] = 0.0f;
            }
        } else {
            dst[idx] = 0.0f;
        }
    }
}

__global__ void k_pixel_pack_bwd(
    const float* __restrict__ d_pack,
    const int*   __restrict__ tokens,
    float*       __restrict__ g_byte_emb,
    float*       __restrict__ d_eraw_inout,
    int B, int T, int M, int M_act, int K, int d_b, int d_e)
{
    int bm = blockIdx.x;
    if (bm >= B * M) return;
    int b = bm / M;
    int m = bm % M;
    if (m >= M_act) return;
    int stride_k = d_b + d_e;
    int row_dim  = K * stride_k;
    const float* src = d_pack + (size_t)bm * row_dim;
    for (int idx = threadIdx.x; idx < row_dim; idx += blockDim.x) {
        int j = idx / stride_k;
        int c = idx % stride_k;
        int pos = m * K - (K - 1) + j;
        float g = src[idx];
        if (pos >= 0 && pos < T) {
            if (c < d_b) {
                int tok = tokens[b * T + pos];
                atomicAdd(&g_byte_emb[(size_t)tok * d_b + c], g);
            } else {
                d_eraw_inout[(size_t)(b * T + pos) * d_e + (c - d_b)] += g;
            }
        } else if (pos < 0) {
            if (c < d_b) {
                atomicAdd(&g_byte_emb[(size_t)256 * d_b + c], g);
            }
        }
    }
}

__global__ void k_pixel_cond_fwd(
    const float* __restrict__ z_slot,
    const float* __restrict__ e_cond,
    const float* __restrict__ cond_emb,
    const int*   __restrict__ targets,
    float*       __restrict__ u_out,
    int B, int T, int M, int K, int d_h)
{
    int r = blockIdx.x;
    if (r >= B * T) return;
    int d = threadIdx.x;
    if (d >= d_h) return;
    int b = r / T;
    int t = r % T;
    int m = t / K;
    int k = t % K;
    float z = z_slot[((size_t)(b * M + m) * K + k) * d_h + d];
    float c = e_cond[(size_t)r * d_h + d];
    for (int j = 0; j < k; ++j) {
        int slot = (k * (k - 1)) / 2 + j;
        int pb = targets[b * T + m * K + j];
        c += cond_emb[(size_t)(slot * 256 + pb) * d_h + d];
    }
    float g = 1.0f / (1.0f + expf(-z));
    u_out[(size_t)r * d_h + d] = z + g * c;
}

__global__ void k_pixel_cond_bwd(
    const float* __restrict__ du,
    const float* __restrict__ z_slot,
    const float* __restrict__ e_cond,
    const float* __restrict__ cond_emb,
    const int*   __restrict__ targets,
    float*       __restrict__ dz_slot,
    float*       __restrict__ de_cond,
    float*       __restrict__ g_cond_emb,
    int B, int T, int M, int K, int d_h)
{
    int r = blockIdx.x;
    if (r >= B * T) return;
    int d = threadIdx.x;
    if (d >= d_h) return;
    int b = r / T;
    int t = r % T;
    int m = t / K;
    int k = t % K;
    size_t z_idx = ((size_t)(b * M + m) * K + k) * d_h + d;
    float z = z_slot[z_idx];
    float c = e_cond[(size_t)r * d_h + d];
    for (int j = 0; j < k; ++j) {
        int slot = (k * (k - 1)) / 2 + j;
        int pb = targets[b * T + m * K + j];
        c += cond_emb[(size_t)(slot * 256 + pb) * d_h + d];
    }
    float g = 1.0f / (1.0f + expf(-z));
    float du_v = du[(size_t)r * d_h + d];
    float dc = du_v * g;
    float dz = du_v * (1.0f + g * (1.0f - g) * c);
    dz_slot[z_idx] = dz;
    de_cond[(size_t)r * d_h + d] = dc;
    for (int j = 0; j < k; ++j) {
        int slot = (k * (k - 1)) / 2 + j;
        int pb = targets[b * T + m * K + j];
        atomicAdd(&g_cond_emb[(size_t)(slot * 256 + pb) * d_h + d], dc);
    }
}

extern "C" void galois_cuda_pixel_pack_fwd_f32(
    const int* tokens_host, const float* byte_emb, const float* eraw, float* pack_out,
    int B, int T, int M, int M_act, int K, int d_b, int d_e)
{
    int* tok_d = ensure_pix_i32(tokens_host, (size_t)B * T);
    k_pixel_pack_fwd<<<B * M, 256>>>(tok_d, byte_emb, eraw, pack_out, B, T, M, M_act, K, d_b, d_e);
}

extern "C" void galois_cuda_pixel_pack_bwd_f32(
    const float* d_pack, const int* tokens_host, float* g_byte_emb, float* d_eraw_inout,
    int B, int T, int M, int M_act, int K, int d_b, int d_e)
{
    int* tok_d = ensure_pix_i32(tokens_host, (size_t)B * T);
    k_pixel_pack_bwd<<<B * M, 256>>>(d_pack, tok_d, g_byte_emb, d_eraw_inout, B, T, M, M_act, K, d_b, d_e);
}

extern "C" void galois_cuda_pixel_cond_fwd_f32(
    const float* z_slot, const float* e_cond, const float* cond_emb, const int* targets_host,
    float* u_out, int B, int T, int M, int K, int d_h)
{
    int* tgt_d = ensure_pix_i32(targets_host, (size_t)B * T);
    k_pixel_cond_fwd<<<B * T, d_h>>>(z_slot, e_cond, cond_emb, tgt_d, u_out, B, T, M, K, d_h);
}

extern "C" void galois_cuda_pixel_cond_bwd_f32(
    const float* du, const float* z_slot, const float* e_cond, const float* cond_emb,
    const int* targets_host, float* dz_slot, float* de_cond, float* g_cond_emb,
    int B, int T, int M, int K, int d_h)
{
    int* tgt_d = ensure_pix_i32(targets_host, (size_t)B * T);
    cudaMemset(dz_slot, 0, (size_t)B * M * K * d_h * sizeof(float));
    k_pixel_cond_bwd<<<B * T, d_h>>>(du, z_slot, e_cond, cond_emb, tgt_d, dz_slot, de_cond, g_cond_emb, B, T, M, K, d_h);
}

// =============================================================================
// 6. Looped Emergent-Communication SWA Replacement (v12):
//    Block-4 Weighted Pool, Shifted Causal Broadcast (Agent m-1 -> Block m),
//    and Round-Embedding Bias Add.
// =============================================================================

__global__ void k_comm_pool_fwd(
    const float* __restrict__ x,      // [B, T, D]
    const float* __restrict__ w,      // [K, D]
    float*       __restrict__ out,    // [B, M, D]
    int B, int T, int M, int K, int D)
{
    int bm = blockIdx.x;
    if (bm >= B * M) return;
    int b = bm / M;
    int m = bm % M;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        int base_t = m * K;
        for (int j = 0; j < K; ++j) {
            int t = base_t + j;
            if (t < T) {
                acc += w[(size_t)j * D + d] * x[((size_t)b * T + t) * D + d];
            }
        }
        out[(size_t)bm * D + d] = acc;
    }
}

__global__ void k_comm_pool_bwd(
    const float* __restrict__ dout,   // [B, M, D]
    const float* __restrict__ x,      // [B, T, D]
    const float* __restrict__ w,      // [K, D]
    float*       __restrict__ dx,     // [B, T, D]
    float*       __restrict__ gw,     // [K, D] (atomicAdd)
    int B, int T, int M, int K, int D)
{
    int bt = blockIdx.x;
    if (bt >= B * T) return;
    int b = bt / T;
    int t = bt % T;
    int m = t / K;
    int j = t % K;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float g = dout[((size_t)b * M + m) * D + d];
        dx[(size_t)bt * D + d] = g * w[(size_t)j * D + d];
        atomicAdd(&gw[(size_t)j * D + d], g * x[(size_t)bt * D + d]);
    }
}

// Strictly causal shifted broadcast: token (b, t) in block m reads Agent (b, m - 1).
// For m == 0, outputs 0.0f (no strictly past block yet).
__global__ void k_comm_bcast_fwd(
    const float* __restrict__ a,      // [B, M, D]
    const float* __restrict__ w,      // [K, D]
    float*       __restrict__ out,    // [B, T, D]
    int B, int T, int M, int K, int D)
{
    int bt = blockIdx.x;
    if (bt >= B * T) return;
    int b = bt / T;
    int t = bt % T;
    int m = t / K;
    int j = t % K;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        if (m == 0) {
            out[(size_t)bt * D + d] = 0.0f;
        } else {
            out[(size_t)bt * D + d] = w[(size_t)j * D + d] * a[((size_t)b * M + (m - 1)) * D + d];
        }
    }
}

__global__ void k_comm_bcast_bwd_da(
    const float* __restrict__ dout,   // [B, T, D]
    const float* __restrict__ w,      // [K, D]
    float*       __restrict__ da,     // [B, M, D]
    int B, int T, int M, int K, int D)
{
    int bm = blockIdx.x;
    if (bm >= B * M) return;
    int b = bm / M;
    int m = bm % M;
    int dst_m = m + 1; // Agent m was broadcast to block m + 1
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        int base_t = dst_m * K;
        if (base_t < T) {
            for (int j = 0; j < K; ++j) {
                int t = base_t + j;
                if (t < T) {
                    acc += w[(size_t)j * D + d] * dout[((size_t)b * T + t) * D + d];
                }
            }
        }
        da[(size_t)bm * D + d] = acc;
    }
}

__global__ void k_comm_bcast_bwd_gw(
    const float* __restrict__ dout,   // [B, T, D]
    const float* __restrict__ a,      // [B, M, D]
    float*       __restrict__ gw,     // [K, D]
    int B, int T, int M, int K, int D)
{
    int bt = blockIdx.x;
    if (bt >= B * T) return;
    int b = bt / T;
    int t = bt % T;
    int m = t / K;
    if (m == 0) return;
    int j = t % K;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float g = dout[(size_t)bt * D + d];
        float av = a[((size_t)b * M + (m - 1)) * D + d];
        atomicAdd(&gw[(size_t)j * D + d], g * av);
    }
}

__global__ void k_add_row_vec_fwd(
    const float* __restrict__ x,    // [rows, D]
    const float* __restrict__ vec,  // [D]
    float*       __restrict__ out,  // [rows, D]
    int rows, int D)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        out[(size_t)r * D + d] = x[(size_t)r * D + d] + vec[d];
    }
}

__global__ void k_add_row_vec_bwd(
    const float* __restrict__ dout,  // [rows, D]
    float*       __restrict__ gvec,  // [D] (accum)
    int rows, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int r = 0; r < rows; ++r) {
        acc += dout[(size_t)r * D + d];
    }
    gvec[d] += acc;
}

extern "C" void galois_cuda_comm_pool_fwd_f32(
    const float* x, const float* w, float* out, int B, int T, int M, int K, int D)
{
    k_comm_pool_fwd<<<B * M, 256>>>(x, w, out, B, T, M, K, D);
}

extern "C" void galois_cuda_comm_pool_bwd_f32(
    const float* dout, const float* x, const float* w, float* dx, float* gw, int B, int T, int M, int K, int D)
{
    k_comm_pool_bwd<<<B * T, 256>>>(dout, x, w, dx, gw, B, T, M, K, D);
}

extern "C" void galois_cuda_comm_bcast_fwd_f32(
    const float* a, const float* w, float* out, int B, int T, int M, int K, int D)
{
    k_comm_bcast_fwd<<<B * T, 256>>>(a, w, out, B, T, M, K, D);
}

extern "C" void galois_cuda_comm_bcast_bwd_f32(
    const float* dout, const float* a, const float* w, float* da, float* gw, int B, int T, int M, int K, int D)
{
    k_comm_bcast_bwd_da<<<B * M, 256>>>(dout, w, da, B, T, M, K, D);
    k_comm_bcast_bwd_gw<<<B * T, 256>>>(dout, a, gw, B, T, M, K, D);
}

extern "C" void galois_cuda_add_row_vec_fwd_f32(
    const float* x, const float* vec, float* out, int rows, int D)
{
    k_add_row_vec_fwd<<<rows, 256>>>(x, vec, out, rows, D);
}

extern "C" void galois_cuda_add_row_vec_bwd_f32(
    const float* dout, float* gvec, int rows, int D)
{
    k_add_row_vec_bwd<<<(D + 255) / 256, 256>>>(dout, gvec, rows, D);
}

// ============================================================================
// Causal Request-Board (`ReqBoard`): SMEM-Resident Open-Request Memory
//   S = 16 slots, HD = 64, CKPT_STRIDE = 4 (exact FP32 BPTT)
//   Layout: rk/rv/ak/out are [B, T, H, 64]; post_logit/res_logit are [B, T, H]
// ============================================================================

static constexpr int RB_S = 16;
static constexpr int RB_HD = 64;
static constexpr int RB_CKPT = 4;
static constexpr float RB_SCALE = 0.125f;
static constexpr float RB_EPS = 1e-4f;
static constexpr float RB_BETA = 4.0f;

__device__ __forceinline__ float rb_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void k_reqboard_fwd(
    const float* __restrict__ rk,          // [B, T, H, 64]
    const float* __restrict__ rv,          // [B, T, H, 64]
    const float* __restrict__ ak,          // [B, T, H, 64]
    const float* __restrict__ post_logit,  // [B, T, H]
    const float* __restrict__ res_logit,   // [B, T, H]
    float*       __restrict__ out,         // [B, T, H, 64]
    float*       __restrict__ ckpt_K,      // [B*H, n_ckpt, 16, 64]
    float*       __restrict__ ckpt_V,      // [B*H, n_ckpt, 16, 64]
    float*       __restrict__ ckpt_O,      // [B*H, n_ckpt, 16]
    int B, int T, int H, int n_ckpt)
{
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int d = threadIdx.x; // 0..63
    int lane = d & 31;
    int warp = d >> 5;

    __shared__ float s_warp[2][RB_S];
    __shared__ float s_O[RB_S];
    __shared__ float s_alpha[RB_S];
    __shared__ float s_w[RB_S];

    float K[RB_S];
    float V[RB_S];
    #pragma unroll
    for (int s = 0; s < RB_S; ++s) {
        K[s] = 0.0f;
        V[s] = 0.0f;
    }
    if (d < RB_S) s_O[d] = 0.0f;
    __syncthreads();

    for (int t = 0; t < T; ++t) {
        if ((t % RB_CKPT) == 0) {
            int c = t / RB_CKPT;
            size_t base_kv = ((size_t)bh * n_ckpt + c) * RB_S * RB_HD;
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) {
                ckpt_K[base_kv + (size_t)s * RB_HD + d] = K[s];
                ckpt_V[base_kv + (size_t)s * RB_HD + d] = V[s];
            }
            if (d < RB_S) {
                ckpt_O[((size_t)bh * n_ckpt + c) * RB_S + d] = s_O[d];
            }
        }

        size_t tok_h = (size_t)(b * T + t) * H + h;
        size_t off = tok_h * RB_HD + d;
        float ak_d = ak[off];
        float rk_d = rk[off];
        float rv_d = rv[off];

        // 1. Dot product ak . K[s] across 64 threads (2 warps)
        float partial[RB_S];
        #pragma unroll
        for (int s = 0; s < RB_S; ++s) {
            float p = ak_d * K[s];
            p += __shfl_down_sync(0xffffffffu, p, 16);
            p += __shfl_down_sync(0xffffffffu, p, 8);
            p += __shfl_down_sync(0xffffffffu, p, 4);
            p += __shfl_down_sync(0xffffffffu, p, 2);
            p += __shfl_down_sync(0xffffffffu, p, 1);
            partial[s] = p;
        }
        if (lane == 0) {
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) s_warp[warp][s] = partial[s];
        }
        __syncthreads();

        // Thread 0 computes softmax match, resolve, and post weights
        if (d == 0) {
            float logit[RB_S];
            float mx = 0.0f; // dummy no-match logit = 0
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) {
                float sim = RB_SCALE * (s_warp[0][s] + s_warp[1][s]);
                float lg = sim + logf(s_O[s] + RB_EPS);
                logit[s] = lg;
                if (lg > mx) mx = lg;
            }
            float z = expf(-mx);
            float ex[RB_S];
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) {
                ex[s] = expf(logit[s] - mx);
                z += ex[s];
            }
            float inv_z = 1.0f / z;
            float rg = rb_sigmoid(res_logit[tok_h]);
            float pg = rb_sigmoid(post_logit[tok_h]);

            float O_mid[RB_S];
            float u_max = -1e30f;
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) {
                float a = ex[s] * inv_z;
                s_alpha[s] = a;
                float om = s_O[s] * (1.0f - rg * a);
                O_mid[s] = om;
                float u = -RB_BETA * om;
                if (u > u_max) u_max = u;
            }
            float zu = 0.0f;
            float eu[RB_S];
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) {
                eu[s] = expf(-RB_BETA * O_mid[s] - u_max);
                zu += eu[s];
            }
            float inv_zu = 1.0f / zu;
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) {
                float w = pg * (eu[s] * inv_zu);
                s_w[s] = w;
                s_O[s] = (1.0f - w) * O_mid[s] + w;
            }
        }
        __syncthreads();

        // 2. Read output & 4. Update K, V in registers
        float o_val = 0.0f;
        #pragma unroll
        for (int s = 0; s < RB_S; ++s) {
            o_val += s_alpha[s] * V[s];
            float w = s_w[s];
            K[s] = (1.0f - w) * K[s] + w * rk_d;
            V[s] = (1.0f - w) * V[s] + w * rv_d;
        }
        out[off] = o_val;
        __syncthreads();
    }
}

__global__ void k_reqboard_bwd(
    const float* __restrict__ dout,        // [B, T, H, 64]
    const float* __restrict__ rk,          // [B, T, H, 64]
    const float* __restrict__ rv,          // [B, T, H, 64]
    const float* __restrict__ ak,          // [B, T, H, 64]
    const float* __restrict__ post_logit,  // [B, T, H]
    const float* __restrict__ res_logit,   // [B, T, H]
    const float* __restrict__ ckpt_K,      // [B*H, n_ckpt, 16, 64]
    const float* __restrict__ ckpt_V,      // [B*H, n_ckpt, 16, 64]
    const float* __restrict__ ckpt_O,      // [B*H, n_ckpt, 16]
    float*       __restrict__ drk,         // [B, T, H, 64]
    float*       __restrict__ drv,         // [B, T, H, 64]
    float*       __restrict__ dak,         // [B, T, H, 64]
    float*       __restrict__ dpost_logit, // [B, T, H]
    float*       __restrict__ dres_logit,  // [B, T, H]
    int B, int T, int H, int n_ckpt)
{
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;

    // 32 KB + ~1.5 KB SMEM for 4-step chunk recomputation
    __shared__ float K_buf[RB_CKPT][RB_S][RB_HD];
    __shared__ float V_buf[RB_CKPT][RB_S][RB_HD];
    __shared__ float O_buf[RB_CKPT][RB_S];
    __shared__ float alpha_buf[RB_CKPT][RB_S];
    __shared__ float O_mid_buf[RB_CKPT][RB_S];
    __shared__ float pfree_buf[RB_CKPT][RB_S];
    __shared__ float pg_buf[RB_CKPT];
    __shared__ float rg_buf[RB_CKPT];

    __shared__ float s_warp[2][RB_S];
    __shared__ float s_warp2[2][RB_S];
    __shared__ float s_dO[RB_S];
    __shared__ float s_dsim[RB_S];
    __shared__ float s_O_cur[RB_S];

    float dK[RB_S];
    float dV[RB_S];
    #pragma unroll
    for (int s = 0; s < RB_S; ++s) {
        dK[s] = 0.0f;
        dV[s] = 0.0f;
    }
    if (d < RB_S) s_dO[d] = 0.0f;
    __syncthreads();

    for (int c = n_ckpt - 1; c >= 0; --c) {
        int t_start = c * RB_CKPT;
        int t_end = t_start + RB_CKPT;
        if (t_end > T) t_end = T;
        int len = t_end - t_start;

        // 1. Load checkpoint state at t_start into registers + s_O_cur
        float K[RB_S];
        float V[RB_S];
        size_t base_kv = ((size_t)bh * n_ckpt + c) * RB_S * RB_HD;
        #pragma unroll
        for (int s = 0; s < RB_S; ++s) {
            K[s] = ckpt_K[base_kv + (size_t)s * RB_HD + d];
            V[s] = ckpt_V[base_kv + (size_t)s * RB_HD + d];
        }
        if (d < RB_S) {
            s_O_cur[d] = ckpt_O[((size_t)bh * n_ckpt + c) * RB_S + d];
        }
        __syncthreads();

        // 2. Forward-recompute chunk [0 .. len-1] into SMEM
        for (int j = 0; j < len; ++j) {
            int t = t_start + j;
            size_t tok_h = (size_t)(b * T + t) * H + h;
            size_t off = tok_h * RB_HD + d;
            float ak_d = ak[off];
            float rk_d = rk[off];
            float rv_d = rv[off];

            // Save pre-step K, V, O
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) {
                K_buf[j][s][d] = K[s];
                V_buf[j][s][d] = V[s];
            }
            if (d < RB_S) O_buf[j][d] = s_O_cur[d];

            float partial[RB_S];
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) {
                float p = ak_d * K[s];
                p += __shfl_down_sync(0xffffffffu, p, 16);
                p += __shfl_down_sync(0xffffffffu, p, 8);
                p += __shfl_down_sync(0xffffffffu, p, 4);
                p += __shfl_down_sync(0xffffffffu, p, 2);
                p += __shfl_down_sync(0xffffffffu, p, 1);
                partial[s] = p;
            }
            if (lane == 0) {
                #pragma unroll
                for (int s = 0; s < RB_S; ++s) s_warp[warp][s] = partial[s];
            }
            __syncthreads();

            if (d == 0) {
                float logit[RB_S];
                float mx = 0.0f;
                #pragma unroll
                for (int s = 0; s < RB_S; ++s) {
                    float sim = RB_SCALE * (s_warp[0][s] + s_warp[1][s]);
                    float lg = sim + logf(s_O_cur[s] + RB_EPS);
                    logit[s] = lg;
                    if (lg > mx) mx = lg;
                }
                float z = expf(-mx);
                float ex[RB_S];
                #pragma unroll
                for (int s = 0; s < RB_S; ++s) {
                    ex[s] = expf(logit[s] - mx);
                    z += ex[s];
                }
                float inv_z = 1.0f / z;
                float rg = rb_sigmoid(res_logit[tok_h]);
                float pg = rb_sigmoid(post_logit[tok_h]);
                rg_buf[j] = rg;
                pg_buf[j] = pg;

                float u_max = -1e30f;
                #pragma unroll
                for (int s = 0; s < RB_S; ++s) {
                    float a = ex[s] * inv_z;
                    alpha_buf[j][s] = a;
                    float om = s_O_cur[s] * (1.0f - rg * a);
                    O_mid_buf[j][s] = om;
                    float u = -RB_BETA * om;
                    if (u > u_max) u_max = u;
                }
                float zu = 0.0f;
                float eu[RB_S];
                #pragma unroll
                for (int s = 0; s < RB_S; ++s) {
                    eu[s] = expf(-RB_BETA * O_mid_buf[j][s] - u_max);
                    zu += eu[s];
                }
                float inv_zu = 1.0f / zu;
                #pragma unroll
                for (int s = 0; s < RB_S; ++s) {
                    float pf = eu[s] * inv_zu;
                    pfree_buf[j][s] = pf;
                    float w = pg * pf;
                    s_O_cur[s] = (1.0f - w) * O_mid_buf[j][s] + w;
                }
            }
            __syncthreads();

            float pg = pg_buf[j];
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) {
                float w = pg * pfree_buf[j][s];
                K[s] = (1.0f - w) * K[s] + w * rk_d;
                V[s] = (1.0f - w) * V[s] + w * rv_d;
            }
            __syncthreads();
        }

        // 3. Exact reverse-mode BPTT for j = len-1 .. 0
        for (int j = len - 1; j >= 0; --j) {
            int t = t_start + j;
            size_t tok_h = (size_t)(b * T + t) * H + h;
            size_t off = tok_h * RB_HD + d;

            float dout_d = dout[off];
            float rk_d = rk[off];
            float rv_d = rv[off];
            float ak_d = ak[off];
            float pg = pg_buf[j];

            // Compute drk, drv and 2 sets of 16-slot dot products:
            //   s_warp : dw_kv[s] = sum_d (dK[s]*(rk - K_prev[s]) + dV[s]*(rv - V_prev[s]))
            //   s_warp2: dalpha_read[s] = sum_d (dout * V_prev[s])
            float drk_d = 0.0f;
            float drv_d = 0.0f;
            float p_dw[RB_S];
            float p_da[RB_S];
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) {
                float w = pg * pfree_buf[j][s];
                float ks = K_buf[j][s][d];
                float vs = V_buf[j][s][d];
                drk_d += w * dK[s];
                drv_d += w * dV[s];

                float dw_term = dK[s] * (rk_d - ks) + dV[s] * (rv_d - vs);
                dw_term += __shfl_down_sync(0xffffffffu, dw_term, 16);
                dw_term += __shfl_down_sync(0xffffffffu, dw_term, 8);
                dw_term += __shfl_down_sync(0xffffffffu, dw_term, 4);
                dw_term += __shfl_down_sync(0xffffffffu, dw_term, 2);
                dw_term += __shfl_down_sync(0xffffffffu, dw_term, 1);
                p_dw[s] = dw_term;

                float da_term = dout_d * vs;
                da_term += __shfl_down_sync(0xffffffffu, da_term, 16);
                da_term += __shfl_down_sync(0xffffffffu, da_term, 8);
                da_term += __shfl_down_sync(0xffffffffu, da_term, 4);
                da_term += __shfl_down_sync(0xffffffffu, da_term, 2);
                da_term += __shfl_down_sync(0xffffffffu, da_term, 1);
                p_da[s] = da_term;
            }
            drk[off] = drk_d;
            drv[off] = drv_d;

            if (lane == 0) {
                #pragma unroll
                for (int s = 0; s < RB_S; ++s) {
                    s_warp[warp][s] = p_dw[s];
                    s_warp2[warp][s] = p_da[s];
                }
            }
            __syncthreads();

            // Thread 0 executes scalar reverse-mode over S=16 slots
            if (d == 0) {
                float rg = rg_buf[j];
                float dw[RB_S];
                float dp_free[RB_S];
                float dO_mid[RB_S];
                float dpg = 0.0f;
                float dot_pf = 0.0f;

                #pragma unroll
                for (int s = 0; s < RB_S; ++s) {
                    float pf = pfree_buf[j][s];
                    float w = pg * pf;
                    float om = O_mid_buf[j][s];
                    float dws = (s_warp[0][s] + s_warp[1][s]) + s_dO[s] * (1.0f - om);
                    dw[s] = dws;
                    dpg += dws * pf;
                    float dpf = dws * pg;
                    dp_free[s] = dpf;
                    dot_pf += dpf * pf;
                    dO_mid[s] = (1.0f - w) * s_dO[s];
                }
                dpost_logit[tok_h] = dpg * pg * (1.0f - pg);

                float drg = 0.0f;
                float dalpha[RB_S];
                float dot_a = 0.0f;
                #pragma unroll
                for (int s = 0; s < RB_S; ++s) {
                    float pf = pfree_buf[j][s];
                    float du = pf * (dp_free[s] - dot_pf);
                    float dom = dO_mid[s] - RB_BETA * du;

                    float os = O_buf[j][s];
                    float a = alpha_buf[j][s];
                    s_dO[s] = dom * (1.0f - rg * a);
                    drg += -dom * os * a;
                    float da_tot = (s_warp2[0][s] + s_warp2[1][s]) - dom * os * rg;
                    dalpha[s] = da_tot;
                    dot_a += da_tot * a;
                }
                dres_logit[tok_h] = drg * rg * (1.0f - rg);

                #pragma unroll
                for (int s = 0; s < RB_S; ++s) {
                    float a = alpha_buf[j][s];
                    float dlogit = a * (dalpha[s] - dot_a);
                    s_dO[s] += dlogit / (O_buf[j][s] + RB_EPS);
                    s_dsim[s] = RB_SCALE * dlogit;
                }
            }
            __syncthreads();

            // Propagate dak, dK, dV to step t-1
            float dak_d = 0.0f;
            #pragma unroll
            for (int s = 0; s < RB_S; ++s) {
                float w = pg * pfree_buf[j][s];
                float ds = s_dsim[s];
                dak_d += ds * K_buf[j][s][d];
                dK[s] = (1.0f - w) * dK[s] + ds * ak_d;
                dV[s] = (1.0f - w) * dV[s] + alpha_buf[j][s] * dout_d;
            }
            dak[off] = dak_d;
            __syncthreads();
        }
    }
}

extern "C" void galois_cuda_reqboard_fwd_f32(
    const float* rk, const float* rv, const float* ak,
    const float* post_logit, const float* res_logit,
    float* out, float* ckpt_K, float* ckpt_V, float* ckpt_O,
    int B, int T, int H, int n_ckpt)
{
    k_reqboard_fwd<<<B * H, RB_HD>>>(
        rk, rv, ak, post_logit, res_logit, out, ckpt_K, ckpt_V, ckpt_O,
        B, T, H, n_ckpt);
}

extern "C" void galois_cuda_reqboard_bwd_f32(
    const float* dout, const float* rk, const float* rv, const float* ak,
    const float* post_logit, const float* res_logit,
    const float* ckpt_K, const float* ckpt_V, const float* ckpt_O,
    float* drk, float* drv, float* dak, float* dpost_logit, float* dres_logit,
    int B, int T, int H, int n_ckpt)
{
    k_reqboard_bwd<<<B * H, RB_HD>>>(
        dout, rk, rv, ak, post_logit, res_logit,
        ckpt_K, ckpt_V, ckpt_O,
        drk, drv, dak, dpost_logit, dres_logit,
        B, T, H, n_ckpt);
}

// ============================================================================
// Block-TopK Request-Response (`BlockRR`): Future-Request -> Past-Response MLP
//   K = 4 top past blocks per target block m (strictly causal: a in 0..m-1,
//   using Request R_q[m-1] so tokens in block m only see tokens < m*P).
// ============================================================================

static constexpr int BRR_K = 4;

__global__ void k_block_rr_route_gather_fwd(
    const float* __restrict__ H,        // [B, M, Ds]
    const float* __restrict__ H_k,      // [B, M, Ds]
    const float* __restrict__ R_src,    // [B, M, Ds]
    const float* __restrict__ R_q,      // [B, M, Ds]
    int*         __restrict__ idx_out,  // [B, M, K]
    float*       __restrict__ w_out,    // [B, M, K]
    float*       __restrict__ pair_in,  // [B, M, K, 2*Ds]
    int B, int M, int Ds)
{
    int bm = blockIdx.x;
    if (bm >= B * M) return;
    int b = bm / M;
    int m = bm % M;
    int tid = threadIdx.x; // 0..127 (blockDim.x = 128)

    __shared__ int   s_idx[BRR_K];
    __shared__ float s_w[BRR_K];
    __shared__ float s_warp[4];

    if (m == 0) {
        if (tid < BRR_K) {
            idx_out[(size_t)bm * BRR_K + tid] = -1;
            w_out[(size_t)bm * BRR_K + tid] = 0.0f;
        }
        size_t base_p = (size_t)bm * BRR_K * (2 * Ds);
        for (int i = tid; i < BRR_K * 2 * Ds; i += blockDim.x) {
            pair_in[base_p + i] = 0.0f;
        }
        return;
    }

    float inv_sqrt_ds = rsqrtf((float)Ds);
    const float* rq = R_q + ((size_t)b * M + (m - 1)) * Ds;

    // Top-K selection over a in 0 .. m-1
    float top_val[BRR_K];
    int   top_idx[BRR_K];
    #pragma unroll
    for (int k = 0; k < BRR_K; ++k) {
        top_val[k] = -1e30f;
        top_idx[k] = -1;
    }

    int lane = tid & 31;
    int warp = tid >> 5;
    for (int a = 0; a < m; ++a) {
        const float* hk = H_k + ((size_t)b * M + a) * Ds;
        float acc = 0.0f;
        for (int d = tid; d < Ds; d += blockDim.x) {
            acc += rq[d] * hk[d];
        }
        acc += __shfl_down_sync(0xffffffffu, acc, 16);
        acc += __shfl_down_sync(0xffffffffu, acc, 8);
        acc += __shfl_down_sync(0xffffffffu, acc, 4);
        acc += __shfl_down_sync(0xffffffffu, acc, 2);
        acc += __shfl_down_sync(0xffffffffu, acc, 1);
        if (lane == 0) s_warp[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            float sc = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * inv_sqrt_ds;
            // Insert into sorted top-K (descending)
            if (sc > top_val[BRR_K - 1]) {
                top_val[BRR_K - 1] = sc;
                top_idx[BRR_K - 1] = a;
                for (int k = BRR_K - 1; k > 0; --k) {
                    if (top_val[k] > top_val[k - 1]) {
                        float tv = top_val[k - 1]; top_val[k - 1] = top_val[k]; top_val[k] = tv;
                        int ti = top_idx[k - 1]; top_idx[k - 1] = top_idx[k]; top_idx[k] = ti;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = -1e30f;
        for (int k = 0; k < BRR_K; ++k) {
            if (top_idx[k] >= 0 && top_val[k] > mx) mx = top_val[k];
        }
        float z = 0.0f;
        float ex[BRR_K];
        for (int k = 0; k < BRR_K; ++k) {
            if (top_idx[k] >= 0) {
                ex[k] = expf(top_val[k] - mx);
                z += ex[k];
            } else {
                ex[k] = 0.0f;
            }
        }
        float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        for (int k = 0; k < BRR_K; ++k) {
            s_idx[k] = top_idx[k];
            s_w[k] = ex[k] * inv_z;
            idx_out[(size_t)bm * BRR_K + k] = top_idx[k];
            w_out[(size_t)bm * BRR_K + k] = s_w[k];
        }
    }
    __syncthreads();

    // Gather pair_in[b, m, k] = [H[b, a], R_src[b, m-1]]
    const float* rs = R_src + ((size_t)b * M + (m - 1)) * Ds;
    for (int k = 0; k < BRR_K; ++k) {
        int a = s_idx[k];
        float* dst = pair_in + ((size_t)bm * BRR_K + k) * (2 * Ds);
        if (a >= 0) {
            const float* ha = H + ((size_t)b * M + a) * Ds;
            for (int d = tid; d < Ds; d += blockDim.x) {
                dst[d] = ha[d];
                dst[Ds + d] = rs[d];
            }
        } else {
            for (int d = tid; d < 2 * Ds; d += blockDim.x) {
                dst[d] = 0.0f;
            }
        }
    }
}

__global__ void k_block_rr_route_gather_bwd(
    const float* __restrict__ d_pair_in,  // [B, M, K, 2*Ds]
    const float* __restrict__ d_w_route,  // [B, M, K]
    const int*   __restrict__ idx,        // [B, M, K]
    const float* __restrict__ w_route,    // [B, M, K]
    const float* __restrict__ H_k,        // [B, M, Ds]
    const float* __restrict__ R_q,        // [B, M, Ds]
    float*       __restrict__ dH,         // [B, M, Ds] (zeroed)
    float*       __restrict__ dH_k,       // [B, M, Ds] (zeroed)
    float*       __restrict__ dR_src,     // [B, M, Ds] (zeroed)
    float*       __restrict__ dR_q,       // [B, M, Ds] (zeroed)
    int B, int M, int Ds)
{
    int bm = blockIdx.x;
    if (bm >= B * M) return;
    int b = bm / M;
    int m = bm % M;
    if (m == 0) return;
    int tid = threadIdx.x;

    __shared__ int   s_idx[BRR_K];
    __shared__ float s_dsc[BRR_K];

    if (tid == 0) {
        float dot_w = 0.0f;
        float wv[BRR_K];
        float dwv[BRR_K];
        for (int k = 0; k < BRR_K; ++k) {
            int a = idx[(size_t)bm * BRR_K + k];
            s_idx[k] = a;
            if (a >= 0) {
                wv[k] = w_route[(size_t)bm * BRR_K + k];
                dwv[k] = d_w_route[(size_t)bm * BRR_K + k];
                dot_w += wv[k] * dwv[k];
            } else {
                wv[k] = 0.0f;
                dwv[k] = 0.0f;
            }
        }
        float inv_sqrt_ds = rsqrtf((float)Ds);
        for (int k = 0; k < BRR_K; ++k) {
            s_dsc[k] = (s_idx[k] >= 0) ? (wv[k] * (dwv[k] - dot_w) * inv_sqrt_ds) : 0.0f;
        }
    }
    __syncthreads();

    const float* rq = R_q + ((size_t)b * M + (m - 1)) * Ds;
    float* drs_dst = dR_src + ((size_t)b * M + (m - 1)) * Ds;
    float* drq_dst = dR_q + ((size_t)b * M + (m - 1)) * Ds;

    for (int d = tid; d < Ds; d += blockDim.x) {
        float acc_drs = 0.0f;
        float acc_drq = 0.0f;
        float rq_d = rq[d];
        for (int k = 0; k < BRR_K; ++k) {
            int a = s_idx[k];
            if (a < 0) continue;
            const float* dp = d_pair_in + ((size_t)bm * BRR_K + k) * (2 * Ds);
            atomicAdd(&dH[((size_t)b * M + a) * Ds + d], dp[d]);
            acc_drs += dp[Ds + d];
            float dsc = s_dsc[k];
            acc_drq += dsc * H_k[((size_t)b * M + a) * Ds + d];
            atomicAdd(&dH_k[((size_t)b * M + a) * Ds + d], dsc * rq_d);
        }
        if (acc_drs != 0.0f) atomicAdd(&drs_dst[d], acc_drs);
        if (acc_drq != 0.0f) atomicAdd(&drq_dst[d], acc_drq);
    }
}

__global__ void k_block_rr_read_fwd(
    const float* __restrict__ tq,       // [B, T, Ds]
    const float* __restrict__ ans,      // [B, M, K, Ds]
    const float* __restrict__ w_route,  // [B, M, K]
    const int*   __restrict__ idx,      // [B, M, K]
    float*       __restrict__ out,      // [B, T, Ds]
    float*       __restrict__ alpha_out,// [B, T, K]
    int B, int T, int M, int P, int Ds)
{
    int bt = blockIdx.x;
    if (bt >= B * T) return;
    int b = bt / T;
    int t = bt % T;
    int m = t / P;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    if (m == 0) {
        for (int d = tid; d < Ds; d += blockDim.x) out[(size_t)bt * Ds + d] = 0.0f;
        if (tid < BRR_K) alpha_out[(size_t)bt * BRR_K + tid] = 0.0f;
        return;
    }

    __shared__ float s_warp[4][BRR_K];
    __shared__ float s_alpha[BRR_K];
    __shared__ float s_eff[BRR_K];

    int bm = b * M + m;
    const float* tq_p = tq + (size_t)bt * Ds;

    float part[BRR_K];
    #pragma unroll
    for (int k = 0; k < BRR_K; ++k) {
        int a = idx[(size_t)bm * BRR_K + k];
        float p = 0.0f;
        if (a >= 0) {
            const float* ak = ans + ((size_t)bm * BRR_K + k) * Ds;
            for (int d = tid; d < Ds; d += blockDim.x) p += tq_p[d] * ak[d];
        }
        p += __shfl_down_sync(0xffffffffu, p, 16);
        p += __shfl_down_sync(0xffffffffu, p, 8);
        p += __shfl_down_sync(0xffffffffu, p, 4);
        p += __shfl_down_sync(0xffffffffu, p, 2);
        p += __shfl_down_sync(0xffffffffu, p, 1);
        part[k] = p;
    }
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < BRR_K; ++k) s_warp[warp][k] = part[k];
    }
    __syncthreads();

    if (tid == 0) {
        float inv_sqrt_ds = rsqrtf((float)Ds);
        float lg[BRR_K];
        float mx = -1e30f;
        for (int k = 0; k < BRR_K; ++k) {
            if (idx[(size_t)bm * BRR_K + k] >= 0) {
                float v = (s_warp[0][k] + s_warp[1][k] + s_warp[2][k] + s_warp[3][k]) * inv_sqrt_ds;
                lg[k] = v;
                if (v > mx) mx = v;
            } else {
                lg[k] = -1e30f;
            }
        }
        float z = 0.0f;
        float ex[BRR_K];
        for (int k = 0; k < BRR_K; ++k) {
            if (idx[(size_t)bm * BRR_K + k] >= 0) {
                ex[k] = expf(lg[k] - mx);
                z += ex[k];
            } else {
                ex[k] = 0.0f;
            }
        }
        float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        for (int k = 0; k < BRR_K; ++k) {
            float al = ex[k] * inv_z;
            s_alpha[k] = al;
            s_eff[k] = al * w_route[(size_t)bm * BRR_K + k];
            alpha_out[(size_t)bt * BRR_K + k] = al;
        }
    }
    __syncthreads();

    for (int d = tid; d < Ds; d += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < BRR_K; ++k) {
            if (s_eff[k] != 0.0f) {
                acc += s_eff[k] * ans[((size_t)bm * BRR_K + k) * Ds + d];
            }
        }
        out[(size_t)bt * Ds + d] = acc;
    }
}

__global__ void k_block_rr_read_bwd(
    const float* __restrict__ dout,      // [B, T, Ds]
    const float* __restrict__ tq,        // [B, T, Ds]
    const float* __restrict__ ans,       // [B, M, K, Ds]
    const float* __restrict__ w_route,   // [B, M, K]
    const float* __restrict__ alpha,     // [B, T, K]
    const int*   __restrict__ idx,       // [B, M, K]
    float*       __restrict__ dtq,       // [B, T, Ds]
    float*       __restrict__ dans,      // [B, M, K, Ds] (zeroed)
    float*       __restrict__ dw_route,  // [B, M, K] (zeroed)
    int B, int T, int M, int P, int Ds)
{
    int bt = blockIdx.x;
    if (bt >= B * T) return;
    int b = bt / T;
    int t = bt % T;
    int m = t / P;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    if (m == 0) {
        for (int d = tid; d < Ds; d += blockDim.x) dtq[(size_t)bt * Ds + d] = 0.0f;
        return;
    }

    __shared__ float s_warp[4][BRR_K];
    __shared__ float s_dlogit_sc[BRR_K];
    __shared__ float s_eff[BRR_K];

    int bm = b * M + m;
    const float* do_p = dout + (size_t)bt * Ds;

    float part[BRR_K];
    #pragma unroll
    for (int k = 0; k < BRR_K; ++k) {
        int a = idx[(size_t)bm * BRR_K + k];
        float p = 0.0f;
        if (a >= 0) {
            const float* ak = ans + ((size_t)bm * BRR_K + k) * Ds;
            for (int d = tid; d < Ds; d += blockDim.x) p += do_p[d] * ak[d];
        }
        p += __shfl_down_sync(0xffffffffu, p, 16);
        p += __shfl_down_sync(0xffffffffu, p, 8);
        p += __shfl_down_sync(0xffffffffu, p, 4);
        p += __shfl_down_sync(0xffffffffu, p, 2);
        p += __shfl_down_sync(0xffffffffu, p, 1);
        part[k] = p;
    }
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < BRR_K; ++k) s_warp[warp][k] = part[k];
    }
    __syncthreads();

    if (tid == 0) {
        float inv_sqrt_ds = rsqrtf((float)Ds);
        float da[BRR_K];
        float al[BRR_K];
        float dot_a = 0.0f;
        for (int k = 0; k < BRR_K; ++k) {
            int a = idx[(size_t)bm * BRR_K + k];
            if (a >= 0) {
                float vd = s_warp[0][k] + s_warp[1][k] + s_warp[2][k] + s_warp[3][k];
                float wr = w_route[(size_t)bm * BRR_K + k];
                float alk = alpha[(size_t)bt * BRR_K + k];
                al[k] = alk;
                da[k] = wr * vd;
                dot_a += alk * da[k];
                s_eff[k] = alk * wr;
                atomicAdd(&dw_route[(size_t)bm * BRR_K + k], alk * vd);
            } else {
                al[k] = 0.0f;
                da[k] = 0.0f;
                s_eff[k] = 0.0f;
            }
        }
        for (int k = 0; k < BRR_K; ++k) {
            s_dlogit_sc[k] = al[k] * (da[k] - dot_a) * inv_sqrt_ds;
        }
    }
    __syncthreads();

    const float* tq_p = tq + (size_t)bt * Ds;
    for (int d = tid; d < Ds; d += blockDim.x) {
        float do_d = do_p[d];
        float tq_d = tq_p[d];
        float acc_dtq = 0.0f;
        #pragma unroll
        for (int k = 0; k < BRR_K; ++k) {
            int a = idx[(size_t)bm * BRR_K + k];
            if (a < 0) continue;
            size_t a_off = ((size_t)bm * BRR_K + k) * Ds + d;
            acc_dtq += s_dlogit_sc[k] * ans[a_off];
            float g_ans = s_eff[k] * do_d + s_dlogit_sc[k] * tq_d;
            atomicAdd(&dans[a_off], g_ans);
        }
        dtq[(size_t)bt * Ds + d] = acc_dtq;
    }
}

extern "C" void galois_cuda_block_rr_route_gather_fwd_f32(
    const float* H, const float* H_k, const float* R_src, const float* R_q,
    int* idx_out, float* w_out, float* pair_in, int B, int M, int Ds)
{
    k_block_rr_route_gather_fwd<<<B * M, 128>>>(H, H_k, R_src, R_q, idx_out, w_out, pair_in, B, M, Ds);
}

extern "C" void galois_cuda_block_rr_route_gather_bwd_f32(
    const float* d_pair_in, const float* d_w_route, const int* idx, const float* w_route,
    const float* H_k, const float* R_q,
    float* dH, float* dH_k, float* dR_src, float* dR_q, int B, int M, int Ds)
{
    k_block_rr_route_gather_bwd<<<B * M, 128>>>(d_pair_in, d_w_route, idx, w_route, H_k, R_q, dH, dH_k, dR_src, dR_q, B, M, Ds);
}

extern "C" void galois_cuda_block_rr_read_fwd_f32(
    const float* tq, const float* ans, const float* w_route, const int* idx,
    float* out, float* alpha_out, int B, int T, int M, int P, int Ds)
{
    k_block_rr_read_fwd<<<B * T, 128>>>(tq, ans, w_route, idx, out, alpha_out, B, T, M, P, Ds);
}

extern "C" void galois_cuda_block_rr_read_bwd_f32(
    const float* dout, const float* tq, const float* ans, const float* w_route,
    const float* alpha, const int* idx,
    float* dtq, float* dans, float* dw_route, int B, int T, int M, int P, int Ds)
{
    k_block_rr_read_bwd<<<B * T, 128>>>(dout, tq, ans, w_route, alpha, idx, dtq, dans, dw_route, B, T, M, P, Ds);
}

// =============================================================================
// 6. Write-Slow / Read-Fast Strictly-Causal Chunk Cross-Read (hd = 64)
//    Each byte bt in batch b attends ONLY to completed/active trunk slots
//    bm in [b*M, clamp(cot[bt], b*M, b*M+M-1)]. Register-online Flash softmax,
//    zero score-matrix VRAM, zero atomicAdd in backward.
// =============================================================================

static int* g_xread_cot = nullptr;
static size_t g_xread_cot_cap = 0;

__device__ __forceinline__ float xread_alibi_slope(int h) {
    if (h == 3) return 0.05f;
    if (h == 4) return 0.15f;
    if (h >= 5) return 0.40f;
    return 0.0f;
}

__global__ void k_hnet_xread_fwd_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const int* __restrict__ cot,
    float* __restrict__ Out,
    float* __restrict__ LSE,
    int B, int T, int M, int H)
{
    int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_qh = B * T * H;
    if (wid >= total_qh) return;

    int bt = wid / H;
    int h  = wid - bt * H;
    int b  = bt / T;
    int bm_base = b * M;
    int bm_end  = cot[bt];
    if (bm_end < bm_base) bm_end = bm_base;
    if (bm_end >= bm_base + M) bm_end = bm_base + M - 1;

    const float scale = 0.125f;
    const float slope = xread_alibi_slope(h);
    const float* q_ptr = Q + ((size_t)bt * H + h) * 64;
    float q0 = q_ptr[lane];
    float q1 = q_ptr[lane + 32];

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (int bm = bm_base; bm <= bm_end; ++bm) {
        const float* k_ptr = K + ((size_t)bm * H + h) * 64;
        float prod = q0 * k_ptr[lane] + q1 * k_ptr[lane + 32];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_xor_sync(0xffffffff, prod, off);
        }
        float score = prod * scale - slope * (float)(bm_end - bm);
        float m_new = fmaxf(m_max, score);
        float alpha = __expf(m_max - m_new);
        float w     = __expf(score - m_new);
        l_sum = l_sum * alpha + w;
        m_max = m_new;
        const float* v_ptr = V + ((size_t)bm * H + h) * 64;
        o0 = o0 * alpha + w * v_ptr[lane];
        o1 = o1 * alpha + w * v_ptr[lane + 32];
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
    float* out_ptr = Out + ((size_t)bt * H + h) * 64;
    out_ptr[lane]      = o0 * inv_l;
    out_ptr[lane + 32] = o1 * inv_l;
    if (lane == 0) {
        LSE[wid] = m_max + logf(fmaxf(l_sum, 1e-20f));
    }
}

__global__ void k_hnet_xread_q_bwd_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ Out,
    const float* __restrict__ dOut,
    const float* __restrict__ LSE,
    const int* __restrict__ cot,
    float* __restrict__ dQ,
    float* __restrict__ D_buf,
    int B, int T, int M, int H)
{
    int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_qh = B * T * H;
    if (wid >= total_qh) return;

    int bt = wid / H;
    int h  = wid - bt * H;
    int b  = bt / T;
    int bm_base = b * M;
    int bm_end  = cot[bt];
    if (bm_end < bm_base) bm_end = bm_base;
    if (bm_end >= bm_base + M) bm_end = bm_base + M - 1;

    const float scale = 0.125f;
    const float slope = xread_alibi_slope(h);
    size_t q_off = ((size_t)bt * H + h) * 64;
    float q0  = Q[q_off + lane];
    float q1  = Q[q_off + lane + 32];
    float do0 = dOut[q_off + lane];
    float do1 = dOut[q_off + lane + 32];
    float d_i = Out[q_off + lane] * do0 + Out[q_off + lane + 32] * do1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_i += __shfl_xor_sync(0xffffffff, d_i, off);
    }
    if (lane == 0) {
        D_buf[wid] = d_i;
    }
    float lse = LSE[wid];

    float dq0 = 0.0f;
    float dq1 = 0.0f;
    for (int bm = bm_base; bm <= bm_end; ++bm) {
        size_t kv_off = ((size_t)bm * H + h) * 64;
        float k0 = K[kv_off + lane];
        float k1 = K[kv_off + lane + 32];
        float v0 = V[kv_off + lane];
        float v1 = V[kv_off + lane + 32];

        float prod = q0 * k0 + q1 * k1;
        float dp   = do0 * v0 + do1 * v1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_xor_sync(0xffffffff, prod, off);
            dp   += __shfl_xor_sync(0xffffffff, dp, off);
        }
        float score = prod * scale - slope * (float)(bm_end - bm);
        float p  = __expf(score - lse);
        float ds = p * (dp - d_i) * scale;
        dq0 += ds * k0;
        dq1 += ds * k1;
    }
    dQ[q_off + lane]      = dq0;
    dQ[q_off + lane + 32] = dq1;
}

__global__ void k_hnet_xread_kv_bwd_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ dOut,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    const int* __restrict__ cot,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int B, int T, int M, int H)
{
    __shared__ float s_dk[4][64];
    __shared__ float s_dv[4][64];

    int bm = blockIdx.x;
    int h  = blockIdx.y;
    if (bm >= B * M || h >= H) return;

    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int b       = bm / M;
    int bm_base = b * M;
    int bt_base = b * T;
    int bt_lim  = bt_base + T;

    const float scale = 0.125f;
    const float slope = xread_alibi_slope(h);
    size_t kv_off = ((size_t)bm * H + h) * 64;
    float k0 = K[kv_off + lane];
    float k1 = K[kv_off + lane + 32];
    float v0 = V[kv_off + lane];
    float v1 = V[kv_off + lane + 32];

    float dk0 = 0.0f, dk1 = 0.0f;
    float dv0 = 0.0f, dv1 = 0.0f;

    for (int bt = bt_base + warp_id; bt < bt_lim; bt += 4) {
        int bm_end = cot[bt];
        if (bm_end < bm_base) bm_end = bm_base;
        if (bm_end >= bm_base + M) bm_end = bm_base + M - 1;
        if (bm > bm_end) continue;

        int wid_q = bt * H + h;
        size_t q_off = ((size_t)bt * H + h) * 64;
        float q0  = Q[q_off + lane];
        float q1  = Q[q_off + lane + 32];
        float do0 = dOut[q_off + lane];
        float do1 = dOut[q_off + lane + 32];

        float prod = q0 * k0 + q1 * k1;
        float dp   = do0 * v0 + do1 * v1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            prod += __shfl_xor_sync(0xffffffff, prod, off);
            dp   += __shfl_xor_sync(0xffffffff, dp, off);
        }
        float score = prod * scale - slope * (float)(bm_end - bm);
        float p  = __expf(score - LSE[wid_q]);
        float ds = p * (dp - D_buf[wid_q]) * scale;

        dk0 += ds * q0;
        dk1 += ds * q1;
        dv0 += p * do0;
        dv1 += p * do1;
    }

    s_dk[warp_id][lane]      = dk0;
    s_dk[warp_id][lane + 32] = dk1;
    s_dv[warp_id][lane]      = dv0;
    s_dv[warp_id][lane + 32] = dv1;
    __syncthreads();

    if (warp_id == 0) {
        dK[kv_off + lane]      = s_dk[0][lane] + s_dk[1][lane] + s_dk[2][lane] + s_dk[3][lane];
        dK[kv_off + lane + 32] = s_dk[0][lane + 32] + s_dk[1][lane + 32] + s_dk[2][lane + 32] + s_dk[3][lane + 32];
        dV[kv_off + lane]      = s_dv[0][lane] + s_dv[1][lane] + s_dv[2][lane] + s_dv[3][lane];
        dV[kv_off + lane + 32] = s_dv[0][lane + 32] + s_dv[1][lane + 32] + s_dv[2][lane + 32] + s_dv[3][lane + 32];
    }
}

extern "C" void galois_cuda_hnet_xread_fwd_f32(
    const float* Q, const float* K, const float* V, const int* cot_host,
    float* Out, float* LSE, int B, int T, int M, int H)
{
    int rows = B * T;
    int* d_cot = ensure_buf(g_xread_cot, g_xread_cot_cap, (size_t)rows);
    cudaMemcpyAsync(d_cot, cot_host, (size_t)rows * sizeof(int), cudaMemcpyHostToDevice, 0);
    int total_qh = rows * H;
    int grid = (total_qh + 3) / 4;
    k_hnet_xread_fwd_f32<<<grid, 128>>>(Q, K, V, d_cot, Out, LSE, B, T, M, H);
}

extern "C" void galois_cuda_hnet_xread_bwd_f32(
    const float* Q, const float* K, const float* V,
    const float* Out, const float* dOut, const float* LSE,
    const int* cot_host,
    float* dQ, float* dK, float* dV, float* D_buf,
    int B, int T, int M, int H)
{
    int rows = B * T;
    int* d_cot = ensure_buf(g_xread_cot, g_xread_cot_cap, (size_t)rows);
    cudaMemcpyAsync(d_cot, cot_host, (size_t)rows * sizeof(int), cudaMemcpyHostToDevice, 0);
    int total_qh = rows * H;
    int grid_q = (total_qh + 3) / 4;
    k_hnet_xread_q_bwd_f32<<<grid_q, 128>>>(Q, K, V, Out, dOut, LSE, d_cot, dQ, D_buf, B, T, M, H);
    dim3 grid_kv(B * M, H);
    k_hnet_xread_kv_bwd_f32<<<grid_kv, 128>>>(Q, K, V, dOut, LSE, D_buf, d_cot, dK, dV, B, T, M, H);
}
