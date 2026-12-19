#pragma once
#include "00/common.cuh"

static float* g_muon_a = nullptr; static size_t g_muon_a_cap = 0;
static float* g_muon_b = nullptr; static size_t g_muon_b_cap = 0;
static float* g_muon_y = nullptr; static size_t g_muon_y_cap = 0;

__global__ void k_muon_nesterov_f32(const float* __restrict__ g, float* __restrict__ m, float* __restrict__ u,
                                    int n, float beta1, float gscale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * gscale;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    m[i] = mi;
    u[i] = beta1 * mi + (1.0f - beta1) * gi;
}

__global__ void k_scale_inplace_f32(float* __restrict__ x, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] *= scale;
}

__global__ void k_scale_inplace_by_dev_sq_f32(float* __restrict__ x, int n, const float* __restrict__ norm_sq_dev) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv_norm = 1.0f / (sqrtf(*norm_sq_dev) + 1e-7f);
    x[i] *= inv_norm;
}

__global__ void k_ns_combine_b_f32(const float* __restrict__ a, const float* __restrict__ a2, float* __restrict__ b_out,
                                   int n, float b_coef, float c_coef) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    b_out[i] = b_coef * a[i] + c_coef * a2[i];
}

__global__ void k_ns_update_x_f32(float* __restrict__ x, const float* __restrict__ bx, int n, float a_coef) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = a_coef * x[i] + bx[i];
}

__global__ void k_muon_nesterov_norm_f32(const float* __restrict__ g, float* __restrict__ m, float* __restrict__ u,
                                         float* __restrict__ norm_sq_dev, int n, float beta1, float gscale) {
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float gi = g[i] * gscale;
        float mi = beta1 * m[i] + (1.0f - beta1) * gi;
        m[i] = mi;
        float ui = beta1 * mi + (1.0f - beta1) * gi;
        u[i] = ui;
        acc += ui * ui;
    }
    float bsum = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(norm_sq_dev, bsum);
}

__global__ void k_scale_to_bf16_by_dev_sq(const float* __restrict__ x, __nv_bfloat16* __restrict__ x_bf,
                                          int n, const float* __restrict__ norm_sq_dev) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv_norm = 1.0f / (sqrtf(*norm_sq_dev) + 1e-7f);
    x_bf[i] = __float2bfloat16_rn(x[i] * inv_norm);
}

__global__ void k_ns_combine_b_bf16(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ a2,
                                    __nv_bfloat16* __restrict__ b_out, int n, float b_coef, float c_coef) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    b_out[i] = __float2bfloat16_rn(b_coef * __bfloat162float(a[i]) + c_coef * __bfloat162float(a2[i]));
}

__global__ void k_ns_combine_b_bf16_vec4(const uint2* __restrict__ a4, const uint2* __restrict__ a2_4,
                                         uint2* __restrict__ b4, int n4, float b_coef, float c_coef) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n4) return;
    uint2 ua = a4[i4], ua2 = a2_4[i4];
    float2 fa01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua.x));
    float2 fa23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua.y));
    float2 fb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua2.x));
    float2 fb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua2.y));
    __nv_bfloat162 o01 = __floats2bfloat162_rn(b_coef * fa01.x + c_coef * fb01.x, b_coef * fa01.y + c_coef * fb01.y);
    __nv_bfloat162 o23 = __floats2bfloat162_rn(b_coef * fa23.x + c_coef * fb23.x, b_coef * fa23.y + c_coef * fb23.y);
    b4[i4] = {*reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23)};
}

static inline void launch_ns_combine_b_bf16(const __nv_bfloat16* a, const __nv_bfloat16* a2,
                                            __nv_bfloat16* b_out, int n, float b_coef, float c_coef) {
    if ((n & 3) == 0 && (((uintptr_t)a & 7ULL) == 0) && (((uintptr_t)a2 & 7ULL) == 0) && (((uintptr_t)b_out & 7ULL) == 0)) {
        int n4 = n >> 2;
        k_ns_combine_b_bf16_vec4<<<(n4 + 255) / 256, 256>>>(
            reinterpret_cast<const uint2*>(a), reinterpret_cast<const uint2*>(a2), reinterpret_cast<uint2*>(b_out), n4, b_coef, c_coef);
    } else {
        k_ns_combine_b_bf16<<<(n + 255) / 256, 256>>>(a, a2, b_out, n, b_coef, c_coef);
    }
}

__global__ void k_ns_update_x_bf16(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bx, int n, float a_coef) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = __float2bfloat16_rn(a_coef * __bfloat162float(x[i]) + __bfloat162float(bx[i]));
}

__global__ void k_ns_update_x_bf16_vec4(uint2* __restrict__ x4, const uint2* __restrict__ bx4, int n4, float a_coef) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n4) return;
    uint2 ux = x4[i4], ub = bx4[i4];
    float2 fx01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ux.x));
    float2 fx23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ux.y));
    float2 fb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.x));
    float2 fb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.y));
    __nv_bfloat162 o01 = __floats2bfloat162_rn(a_coef * fx01.x + fb01.x, a_coef * fx01.y + fb01.y);
    __nv_bfloat162 o23 = __floats2bfloat162_rn(a_coef * fx23.x + fb23.x, a_coef * fx23.y + fb23.y);
    x4[i4] = {*reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23)};
}

static inline void launch_ns_update_x_bf16(__nv_bfloat16* x, const __nv_bfloat16* bx, int n, float a_coef) {
    if ((n & 3) == 0 && (((uintptr_t)x & 7ULL) == 0) && (((uintptr_t)bx & 7ULL) == 0)) {
        int n4 = n >> 2;
        k_ns_update_x_bf16_vec4<<<(n4 + 255) / 256, 256>>>(
            reinterpret_cast<uint2*>(x), reinterpret_cast<const uint2*>(bx), n4, a_coef);
    } else {
        k_ns_update_x_bf16<<<(n + 255) / 256, 256>>>(x, bx, n, a_coef);
    }
}

__global__ void k_normuon_apply_bf16(float* __restrict__ p, const __nv_bfloat16* __restrict__ orth, float* __restrict__ v_row,
                                     int rows, int cols, float lr_eff, float beta2, float wd, float bc2) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* orow = orth + (size_t)r * cols;
    float* prow = p + (size_t)r * cols;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __bfloat162float(orow[c]);
        acc += v * v;
    }
    float row_mean_sq = block_reduce_sum(acc) / (float)cols;
    __shared__ float s_row_scale;
    if (threadIdx.x == 0) {
        float vr = beta2 * v_row[r] + (1.0f - beta2) * row_mean_sq;
        v_row[r] = vr;
        float rms_after = sqrtf(fmaxf(vr / bc2, 1e-12f));
        float target_rms = rsqrtf((float)cols);
        s_row_scale = fminf(fmaxf(target_rms / rms_after, 0.25f), 4.0f);
    }
    __syncthreads();
    float rscale = s_row_scale;
    float wd_mult = 1.0f - lr_eff * wd;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        prow[c] = prow[c] * wd_mult - lr_eff * (__bfloat162float(orow[c]) * rscale);
    }
}

// Single-block fused SMEM NorMuon for small-row matrices (rows <= 16, rows*cols <= 8192)
// Replaces ~45 kernel launches (15 cuBLAS GEMMs + 20 casts + 10 elementwise) with 1 launch.
__global__ void k_normuon_small_rows_f32(
    float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v_row,
    int rows, int cols, float lr_eff, float beta1, float beta2, float wd, float bc2, float gscale)
{
    int tid = threadIdx.x; // 0..255
    int n = rows * cols;
    __shared__ float s_X[8192];
    __shared__ float s_A[256];
    __shared__ float s_B[256];
    __shared__ float s_rscale[16];
    __shared__ float s_inv_n;

    float sq = 0.0f;
    for (int idx = tid; idx < n; idx += 256) {
        float gi = g[idx] * gscale;
        float mi = beta1 * m[idx] + (1.0f - beta1) * gi;
        m[idx] = mi;
        float ui = beta1 * mi + (1.0f - beta1) * gi;
        s_X[idx] = ui;
        sq += ui * ui;
    }
    float tot_sq = block_reduce_sum(sq);
    if (tid == 0) s_inv_n = 1.0f / (sqrtf(tot_sq) + 1e-7f);
    __syncthreads();
    float inv_n = s_inv_n;
    for (int idx = tid; idx < n; idx += 256) s_X[idx] *= inv_n;
    __syncthreads();

    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;
    int rr = rows * rows;
    for (int it = 0; it < 5; ++it) {
        if (tid < rr) {
            int r = tid / rows, c = tid % rows;
            float acc = 0.0f;
            const float* xr = &s_X[r * cols];
            const float* xc = &s_X[c * cols];
            for (int k = 0; k < cols; ++k) acc += xr[k] * xc[k];
            s_A[tid] = acc;
        }
        __syncthreads();
        if (tid < rr) {
            int r = tid / rows, c = tid % rows;
            float a2 = 0.0f;
            for (int k = 0; k < rows; ++k) a2 += s_A[r * rows + k] * s_A[k * rows + c];
            s_B[tid] = b_c * s_A[tid] + c_c * a2;
        }
        __syncthreads();
        for (int col = tid; col < cols; col += 256) {
            float xc[16];
            for (int r = 0; r < rows; ++r) xc[r] = s_X[r * cols + col];
            for (int r = 0; r < rows; ++r) {
                float bx = 0.0f;
                for (int k = 0; k < rows; ++k) bx += s_B[r * rows + k] * xc[k];
                s_X[r * cols + col] = a_c * xc[r] + bx;
            }
        }
        __syncthreads();
    }

    if (tid < rows) {
        float acc = 0.0f;
        const float* xr = &s_X[tid * cols];
        for (int c = 0; c < cols; ++c) acc += xr[c] * xr[c];
        float row_mean_sq = acc / (float)cols;
        float vr = beta2 * v_row[tid] + (1.0f - beta2) * row_mean_sq;
        v_row[tid] = vr;
        float rms_after = sqrtf(fmaxf(vr / bc2, 1e-12f));
        float target_rms = rsqrtf((float)cols);
        s_rscale[tid] = fminf(fmaxf(target_rms / rms_after, 0.25f), 4.0f);
    }
    __syncthreads();

    float wd_mult = 1.0f - lr_eff * wd;
    for (int idx = tid; idx < n; idx += 256) {
        int r = idx / cols;
        p[idx] = p[idx] * wd_mult - lr_eff * (s_X[idx] * s_rscale[r]);
    }
}

// NorMuon row-wise 2nd moment normalization + weight decay + parameter update
__global__ void k_normuon_apply_f32(float* __restrict__ p, const float* __restrict__ orth, float* __restrict__ v_row,
                                    int rows, int cols, float lr_eff, float beta2, float wd, float bc2) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* orow = orth + (size_t)r * cols;
    float* prow = p + (size_t)r * cols;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = orow[c];
        acc += v * v;
    }
    float row_mean_sq = block_reduce_sum(acc) / (float)cols;
    __shared__ float s_row_scale;
    if (threadIdx.x == 0) {
        float vr = beta2 * v_row[r] + (1.0f - beta2) * row_mean_sq;
        v_row[r] = vr;
        float rms_after = sqrtf(fmaxf(vr / bc2, 1e-12f));
        // Normalize row to unit-ish RMS matched to orthogonal matrix scale sqrt(1/cols)
        float target_rms = rsqrtf((float)cols);
        s_row_scale = fminf(fmaxf(target_rms / rms_after, 0.25f), 4.0f);
    }
    __syncthreads();
    float rscale = s_row_scale;
    float wd_mult = 1.0f - lr_eff * wd;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        prow[c] = prow[c] * wd_mult - lr_eff * (orow[c] * rscale);
    }
}

// Row-independent deterministic BF16-weight small-M (M = 1..8) GEMV/GEMM kernel:
// Zero shared memory, zero `__syncthreads()`, L1/__ldg `A` broadcast + 128-bit `uint4` BF16 weight streaming,
// and 100% bit-exact IEEE-754 output per row regardless of `M_RUN` (`spec_k = 1 == spec_k = 4..8`!).
template <int M_RUN>
__global__ void k_linear_bf16w_small_m(
    const float* __restrict__ A,
    const __nv_bfloat16* __restrict__ B_bf16,
    float* __restrict__ C,
    int K,
    int N)
{
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = (int)blockIdx.x * 4 + wid;
    if (n >= N) return;

    const __nv_bfloat16* brow = B_bf16 + (size_t)n * K;
    const int c8 = lane * 8;

    float acc[M_RUN];
    #pragma unroll
    for (int m = 0; m < M_RUN; ++m) acc[m] = 0.0f;

    #pragma unroll 4
    for (int k_base = c8; k_base < K; k_base += 256) {
        uint4 w_raw = *reinterpret_cast<const uint4*>(brow + k_base);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        float2 f0 = __bfloat1622float2(w2[0]);
        float2 f1 = __bfloat1622float2(w2[1]);
        float2 f2 = __bfloat1622float2(w2[2]);
        float2 f3 = __bfloat1622float2(w2[3]);

        #pragma unroll
        for (int m = 0; m < M_RUN; ++m) {
            const float* ap = A + (size_t)m * K + k_base;
            float4 a_lo = __ldg(reinterpret_cast<const float4*>(ap));
            float4 a_hi = __ldg(reinterpret_cast<const float4*>(ap + 4));
            float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(a_lo.x, a_lo.y));
            float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(a_lo.z, a_lo.w));
            float2 b2 = __bfloat1622float2(__floats2bfloat162_rn(a_hi.x, a_hi.y));
            float2 b3 = __bfloat1622float2(__floats2bfloat162_rn(a_hi.z, a_hi.w));

            float s = acc[m];
            s = fmaf(f0.x, b0.x, s);
            s = fmaf(f0.y, b0.y, s);
            s = fmaf(f1.x, b1.x, s);
            s = fmaf(f1.y, b1.y, s);
            s = fmaf(f2.x, b2.x, s);
            s = fmaf(f2.y, b2.y, s);
            s = fmaf(f3.x, b3.x, s);
            s = fmaf(f3.y, b3.y, s);
            acc[m] = s;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_RUN; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, mask);
        }
        if (lane == 0) {
            C[(size_t)m * N + n] = v;
        }
    }
}

struct IdxPack16 {
    int idx[16];
};

__global__ void k_gather_rows_pack16_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    IdxPack16 pack,
    int n_idx,
    int dim)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_idx * dim;
    if (i < total) {
        int r = (int)(i / dim);
        int c = (int)(i % dim);
        int sr = pack.idx[r];
        dst[i] = (sr >= 0) ? src[(size_t)sr * dim + c] : 0.0f;
    }
}


