// kernels/01/primitives/batched_ops.cuh — Galois-01 Batched Linear (BF16/FP32), RMSNorm, SwiGLU & Residual Ops
#pragma once
#include "00/common.cuh"

namespace g01_prim {

inline __nv_bfloat16* s_blinear_a = nullptr;
inline size_t s_blinear_a_cap = 0;
inline __nv_bfloat16* s_blinear_b = nullptr;
inline size_t s_blinear_b_cap = 0;

__global__ void k_batched_rmsnorm_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ y,
    float* __restrict__ rstd_out,
    int K_ag, int M, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= K_ag * M) return;
    int k = row / M;
    const float* xr = x + (size_t)row * D;
    const float* gk = gamma + (size_t)k * D;
    float* yr = y + (size_t)row * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = xr[d];
        sq += v * v;
    }
    sq = block_reduce_sum(sq);
    __shared__ float s_rstd;
    if (threadIdx.x == 0) {
        float r = rsqrtf(sq / (float)D + eps);
        s_rstd = r;
        rstd_out[row] = r;
    }
    __syncthreads();
    float rstd = s_rstd;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = xr[d] * rstd * gk[d];
    }
}

__global__ void k_batched_rmsnorm_bwd_dx_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    const float* __restrict__ rstd,
    float* __restrict__ dx,
    int K_ag, int M, int D, float dx_beta)
{
    int row = blockIdx.x;
    if (row >= K_ag * M) return;
    int k = row / M;
    const float* dyr = dy + (size_t)row * D;
    const float* xr = x + (size_t)row * D;
    const float* gk = gamma + (size_t)k * D;
    float* dxr = dx + (size_t)row * D;
    float r = rstd[row];

    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dot += dyr[d] * gk[d] * xr[d];
    }
    dot = block_reduce_sum(dot);
    __shared__ float s_c;
    if (threadIdx.x == 0) {
        s_c = (dot * r * r) / (float)D;
    }
    __syncthreads();
    float c = s_c;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float g = r * (dyr[d] * gk[d] - xr[d] * c);
        dxr[d] = (dx_beta == 0.0f) ? g : (dx_beta * dxr[d] + g);
    }
}

__global__ void k_batched_rmsnorm_bwd_dgamma_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ rstd,
    float* __restrict__ dgamma,
    int K_ag, int M, int D)
{
    int k = blockIdx.x;
    int d = threadIdx.x;
    if (k >= K_ag || d >= D) return;
    const float* dy_k = dy + (size_t)k * M * D;
    const float* x_k  = x  + (size_t)k * M * D;
    const float* rs_k = rstd + (size_t)k * M;
    float acc = 0.0f;
    for (int m = 0; m < M; ++m) {
        acc += dy_k[(size_t)m * D + d] * x_k[(size_t)m * D + d] * rs_k[m];
    }
    dgamma[(size_t)k * D + d] += acc;
}

__global__ void k_swiglu_fwd_f32(const float* __restrict__ gu, float* __restrict__ y, int rows, int d_ffn) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * d_ffn) return;
    int r = idx / d_ffn;
    int c = idx - r * d_ffn;
    const float* row = gu + (size_t)r * (2 * d_ffn);
    float g = row[c];
    float u = row[d_ffn + c];
    float sig = 1.0f / (1.0f + expf(-g));
    y[idx] = (g * sig) * u;
}

__global__ void k_swiglu_bwd_f32(
    const float* __restrict__ gu, const float* __restrict__ dy,
    float* __restrict__ dgu, int rows, int d_ffn)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * d_ffn) return;
    int r = idx / d_ffn;
    int c = idx - r * d_ffn;
    const float* row = gu + (size_t)r * (2 * d_ffn);
    float* drow = dgu + (size_t)r * (2 * d_ffn);
    float g = row[c];
    float u = row[d_ffn + c];
    float dy_v = dy[idx];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    drow[d_ffn + c] = dy_v * silu;
    drow[c] = dy_v * u * sig * (1.0f + g * (1.0f - sig));
}

__global__ void k_vec_add_f32(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void k_extrap_scale_add_fwd_f32(
    const float* __restrict__ h_in,
    const float* __restrict__ bus_proj,
    const float* __restrict__ gamma_bus,
    float* __restrict__ out,
    int rows, int D)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)rows * D;
    if (idx >= tot) return;
    int d = (int)(idx % (size_t)D);
    out[idx] = h_in[idx] + gamma_bus[d] * bus_proj[idx];
}

__global__ void k_extrap_scale_bwd_f32(
    const float* __restrict__ dout,
    const float* __restrict__ bus_proj,
    const float* __restrict__ gamma_bus,
    float* __restrict__ dbus_proj_out,
    float* __restrict__ dgamma_accum,
    int rows, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    int r_tiles = gridDim.y;
    int r_tid = blockIdx.y;
    int r_begin = (rows * r_tid) / r_tiles;
    int r_end = (rows * (r_tid + 1)) / r_tiles;
    if (r_begin >= r_end) return;

    float gb = gamma_bus[d];
    float dgam = 0.0f;
    for (int r = r_begin; r < r_end; ++r) {
        size_t idx = (size_t)r * D + (size_t)d;
        float g = dout[idx];
        dbus_proj_out[idx] = g * gb;
        dgam += g * bus_proj[idx];
    }
    if (dgamma_accum != nullptr) {
        atomicAdd(&dgamma_accum[d], dgam);
    }
}

} // namespace g01_prim
