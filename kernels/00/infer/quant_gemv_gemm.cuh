#pragma once
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

static cudaStream_t g_infer_stream = nullptr;

static inline cudaStream_t get_stream() {
    if (!g_infer_stream) {
        cudaStreamCreateWithFlags(&g_infer_stream, cudaStreamNonBlocking);
    }
    return g_infer_stream;
}

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Helper: Cooperatively quantize 1 row x[0..K] into per-group-64 INT8 in SMEM.
// Requires blockDim.x == 256 (8 warps) and K % 64 == 0.
static __device__ __forceinline__ void quantize_x_group64_smem(
    const float* __restrict__ x,
    int8_t* __restrict__ sx_i8,
    float* __restrict__ sx_scale,
    int K)
{
    int wid  = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31; // 0..31
    int n_groups = K >> 6;
    for (int g = wid; g < n_groups; g += 8) {
        int base = g << 6;
        float v0 = x[base + lane];
        float v1 = x[base + lane + 32];
        float mx = warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1)));
        mx = __shfl_sync(0xffffffffu, mx, 0);
        float sc = (mx > 1e-12f) ? (mx * (1.0f / 127.0f)) : 1.0f;
        float inv_sc = (mx > 1e-12f) ? (127.0f / mx) : 0.0f;
        if (lane == 0) sx_scale[g] = sc;
        sx_i8[base + lane]      = (int8_t)__float2int_rn(fminf(fmaxf(v0 * inv_sc, -127.0f), 127.0f));
        sx_i8[base + lane + 32] = (int8_t)__float2int_rn(fminf(fmaxf(v1 * inv_sc, -127.0f), 127.0f));
    }
}

// -----------------------------------------------------------------------------
// 1. Embedding Lookup (Decode M=1 via d_state[0], and Prefill Batched)
// -----------------------------------------------------------------------------
__global__ void k_infer_embed_bf16(
    const __nv_bfloat16* __restrict__ tok_emb,
    const int* __restrict__ d_state,
    float* __restrict__ out,
    int dim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        int tok_id = d_state[0];
        out[i] = __bfloat162float(tok_emb[(size_t)tok_id * dim + i]);
    }
}

__global__ void k_infer_embed_bf16_batched(
    const __nv_bfloat16* __restrict__ tok_emb,
    const int* __restrict__ tok_ids,
    float* __restrict__ out,
    int M,
    int dim)
{
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < M && i < dim) {
        int tok_id = tok_ids[t];
        out[(size_t)t * dim + i] = __bfloat162float(tok_emb[(size_t)tok_id * dim + i]);
    }
}

// -----------------------------------------------------------------------------
// 2. RMSNorm (Decode M=1: grid=1, Prefill: grid=M)
// -----------------------------------------------------------------------------
__global__ void k_infer_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps)
{
    int row = blockIdx.x;
    const float* x_row = x + (size_t)row * dim;
    float* out_row     = out + (size_t)row * dim;

    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x_row[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[8];
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)dim + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        out_row[i] = x_row[i] * inv * w[i];
    }
}

// -----------------------------------------------------------------------------
// 3A. W4A16 Hardware DP4A GEMV (M = 1)
// -----------------------------------------------------------------------------
__global__ void k_infer_gemv_w4a16(
    const uint8_t* __restrict__ W_packed,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K,
    int act_mode)
{
    extern __shared__ uint8_t smem_raw[];
    int8_t* sx_i8    = reinterpret_cast<int8_t*>(smem_raw);
    float*  sx_scale = reinterpret_cast<float*>(smem_raw + K);

    quantize_x_group64_smem(x, sx_i8, sx_scale, K);
    __syncthreads();

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 8 + wid;
    if (row >= N) return;

    int n_groups = K >> 6;
    int k16      = K >> 4;
    const uint2* w_vec = reinterpret_cast<const uint2*>(W_packed + (size_t)row * (K >> 1));
    const float* s_row = scales + (size_t)row * n_groups;
    const int4*  x_vec = reinterpret_cast<const int4*>(sx_i8);

    float acc = 0.0f;
    for (int c = lane; c < k16; c += 32) {
        uint2 u2 = w_vec[c];
        int4  x4 = x_vec[c];

        uint32_t e0 = u2.x & 0x0F0F0F0Fu;
        uint32_t o0 = (u2.x >> 4) & 0x0F0F0F0Fu;
        int p0 = (int)__byte_perm(e0, o0, 0x5140);
        int p1 = (int)__byte_perm(e0, o0, 0x7362);

        uint32_t e1 = u2.y & 0x0F0F0F0Fu;
        uint32_t o1 = (u2.y >> 4) & 0x0F0F0F0Fu;
        int p2 = (int)__byte_perm(e1, o1, 0x5140);
        int p3 = (int)__byte_perm(e1, o1, 0x7362);

        int dot = 0;
        dot = __dp4a(p0, x4.x, dot);
        dot = __dp4a(p1, x4.y, dot);
        dot = __dp4a(p2, x4.z, dot);
        dot = __dp4a(p3, x4.w, dot);

        int xsum = 0;
        xsum = __dp4a(0x01010101, x4.x, xsum);
        xsum = __dp4a(0x01010101, x4.y, xsum);
        xsum = __dp4a(0x01010101, x4.z, xsum);
        xsum = __dp4a(0x01010101, x4.w, xsum);

        int g = c >> 2;
        acc = fmaf((float)(dot - (xsum << 3)), s_row[g] * sx_scale[g], acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (act_mode == 1) {
            float r = fmaxf(0.0f, acc);
            y[row] = r * r;
        } else if (act_mode == 2) {
            y[row] += acc;
        } else {
            y[row] = acc;
        }
    }
}

// -----------------------------------------------------------------------------
// 3B. W8A16 Hardware DP4A GEMV (M = 1)
// -----------------------------------------------------------------------------
__global__ void k_infer_gemv_w8a16(
    const int8_t* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K,
    int act_mode)
{
    extern __shared__ uint8_t smem_raw[];
    int8_t* sx_i8    = reinterpret_cast<int8_t*>(smem_raw);
    float*  sx_scale = reinterpret_cast<float*>(smem_raw + K);

    quantize_x_group64_smem(x, sx_i8, sx_scale, K);
    __syncthreads();

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const int8_t* w_row = W + (size_t)row * K;
    int k16 = K >> 4;
    const int4* w_vec = reinterpret_cast<const int4*>(w_row);
    const int4* x_vec = reinterpret_cast<const int4*>(sx_i8);

    float acc = 0.0f;
    for (int c = lane; c < k16; c += 32) {
        int4 w4 = w_vec[c];
        int4 x4 = x_vec[c];
        int dot = 0;
        dot = __dp4a(w4.x, x4.x, dot);
        dot = __dp4a(w4.y, x4.y, dot);
        dot = __dp4a(w4.z, x4.z, dot);
        dot = __dp4a(w4.w, x4.w, dot);
        acc = fmaf((float)dot, sx_scale[c >> 2], acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float val = acc * scales[row];
        if (act_mode == 1) {
            float r = fmaxf(0.0f, val);
            y[row] = r * r;
        } else if (act_mode == 2) {
            y[row] += val;
        } else {
            y[row] = val;
        }
    }
}

// -----------------------------------------------------------------------------
// 3C. BF16 Warp-Vectorized GEMV (M = 1)
// -----------------------------------------------------------------------------
__global__ void k_infer_gemv_bf16(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K,
    int act_mode)
{
    extern __shared__ float sx[];
    int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) {
        sx[i] = x[i];
    }
    __syncthreads();

    int wid  = tid >> 5;
    int lane = tid & 31;
    int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const __nv_bfloat16* w_row = W + (size_t)row * K;
    float acc = 0.0f;

    int k8 = K >> 3;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    const float4* x_vec = reinterpret_cast<const float4*>(sx);

    for (int c = lane; c < k8; c += 32) {
        uint4 u = w_vec[c];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 w0 = __bfloat1622float2(b2[0]);
        float2 w1 = __bfloat1622float2(b2[1]);
        float2 w2 = __bfloat1622float2(b2[2]);
        float2 w3 = __bfloat1622float2(b2[3]);

        int base2 = c << 1;
        float4 x0 = x_vec[base2 + 0];
        float4 x1 = x_vec[base2 + 1];

        acc = fmaf(w0.x, x0.x, acc);
        acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x0.z, acc);
        acc = fmaf(w1.y, x0.w, acc);

        acc = fmaf(w2.x, x1.x, acc);
        acc = fmaf(w2.y, x1.y, acc);
        acc = fmaf(w3.x, x1.z, acc);
        acc = fmaf(w3.y, x1.w, acc);
    }

    int rem_start = k8 << 3;
    for (int k = rem_start + lane; k < K; k += 32) {
        acc = fmaf(__bfloat162float(w_row[k]), sx[k], acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (act_mode == 1) {
            float r = fmaxf(0.0f, acc);
            y[row] = r * r;
        } else if (act_mode == 2) {
            y[row] += acc;
        } else {
            y[row] = acc;
        }
    }
}

// -----------------------------------------------------------------------------
// 3D. Tiled Weight-Reuse Batched GEMM for Prefill (TM = 4 tokens per weight load!)
//     Loads each weight chunk ONCE from VRAM and computes 4 prompt tokens in parallel.
//     SMEM for TM=4: 4 * (K + K/64*4) <= 21.8 KB even at K=5120 -> fits in 48 KB!
// -----------------------------------------------------------------------------
template <int TM>
__global__ void k_infer_gemm_w4a16_tiled(
    const uint8_t* __restrict__ W_packed,
    const float* __restrict__ scales,
    const float* __restrict__ X, // [M, K]
    float* __restrict__ Y,       // [M, N]
    int M, int N, int K, int act_mode)
{
    extern __shared__ uint8_t smem_raw[];
    int n_groups = K >> 6;
    int8_t* sx_i8    = reinterpret_cast<int8_t*>(smem_raw);
    float*  sx_scale = reinterpret_cast<float*>(smem_raw + (size_t)TM * K);

    int t0 = blockIdx.y * TM;
    int tm_act = (t0 + TM <= M) ? TM : (M - t0);

    for (int dt = 0; dt < tm_act; ++dt) {
        quantize_x_group64_smem(
            X + (size_t)(t0 + dt) * K,
            sx_i8 + (size_t)dt * K,
            sx_scale + (size_t)dt * n_groups,
            K);
    }
    __syncthreads();

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 8 + wid;
    if (row >= N) return;

    int k16 = K >> 4;
    const uint2* w_vec = reinterpret_cast<const uint2*>(W_packed + (size_t)row * (K >> 1));
    const float* s_row = scales + (size_t)row * n_groups;

    float acc[TM];
    #pragma unroll
    for (int dt = 0; dt < TM; ++dt) acc[dt] = 0.0f;

    for (int c = lane; c < k16; c += 32) {
        uint2 u2 = w_vec[c];
        uint32_t e0 = u2.x & 0x0F0F0F0Fu;
        uint32_t o0 = (u2.x >> 4) & 0x0F0F0F0Fu;
        int p0 = (int)__byte_perm(e0, o0, 0x5140);
        int p1 = (int)__byte_perm(e0, o0, 0x7362);
        uint32_t e1 = u2.y & 0x0F0F0F0Fu;
        uint32_t o1 = (u2.y >> 4) & 0x0F0F0F0Fu;
        int p2 = (int)__byte_perm(e1, o1, 0x5140);
        int p3 = (int)__byte_perm(e1, o1, 0x7362);

        int g = c >> 2;
        float ws = s_row[g];

        #pragma unroll
        for (int dt = 0; dt < TM; ++dt) {
            if (dt < tm_act) {
                const int4* x_vec = reinterpret_cast<const int4*>(sx_i8 + (size_t)dt * K);
                int4 x4 = x_vec[c];
                int dot = 0;
                dot = __dp4a(p0, x4.x, dot);
                dot = __dp4a(p1, x4.y, dot);
                dot = __dp4a(p2, x4.z, dot);
                dot = __dp4a(p3, x4.w, dot);
                int xsum = 0;
                xsum = __dp4a(0x01010101, x4.x, xsum);
                xsum = __dp4a(0x01010101, x4.y, xsum);
                xsum = __dp4a(0x01010101, x4.z, xsum);
                xsum = __dp4a(0x01010101, x4.w, xsum);
                acc[dt] = fmaf((float)(dot - (xsum << 3)), ws * sx_scale[(size_t)dt * n_groups + g], acc[dt]);
            }
        }
    }

    #pragma unroll
    for (int dt = 0; dt < TM; ++dt) {
        if (dt < tm_act) {
            float v = warp_reduce_sum(acc[dt]);
            if (lane == 0) {
                size_t y_off = (size_t)(t0 + dt) * N + row;
                if (act_mode == 1) {
                    float r = fmaxf(0.0f, v);
                    Y[y_off] = r * r;
                } else if (act_mode == 2) {
                    Y[y_off] += v;
                } else {
                    Y[y_off] = v;
                }
            }
        }
    }
}

template <int TM>
__global__ void k_infer_gemm_w8a16_tiled(
    const int8_t* __restrict__ W,
    const float* __restrict__ scales,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, int act_mode)
{
    extern __shared__ uint8_t smem_raw[];
    int n_groups = K >> 6;
    int8_t* sx_i8    = reinterpret_cast<int8_t*>(smem_raw);
    float*  sx_scale = reinterpret_cast<float*>(smem_raw + (size_t)TM * K);

    int t0 = blockIdx.y * TM;
    int tm_act = (t0 + TM <= M) ? TM : (M - t0);

    for (int dt = 0; dt < tm_act; ++dt) {
        quantize_x_group64_smem(
            X + (size_t)(t0 + dt) * K,
            sx_i8 + (size_t)dt * K,
            sx_scale + (size_t)dt * n_groups,
            K);
    }
    __syncthreads();

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 8 + wid;
    if (row >= N) return;

    int k16 = K >> 4;
    const int4* w_vec = reinterpret_cast<const int4*>(W + (size_t)row * K);

    float acc[TM];
    #pragma unroll
    for (int dt = 0; dt < TM; ++dt) acc[dt] = 0.0f;

    for (int c = lane; c < k16; c += 32) {
        int4 w4 = w_vec[c];
        int g = c >> 2;
        #pragma unroll
        for (int dt = 0; dt < TM; ++dt) {
            if (dt < tm_act) {
                const int4* x_vec = reinterpret_cast<const int4*>(sx_i8 + (size_t)dt * K);
                int4 x4 = x_vec[c];
                int dot = 0;
                dot = __dp4a(w4.x, x4.x, dot);
                dot = __dp4a(w4.y, x4.y, dot);
                dot = __dp4a(w4.z, x4.z, dot);
                dot = __dp4a(w4.w, x4.w, dot);
                acc[dt] = fmaf((float)dot, sx_scale[(size_t)dt * n_groups + g], acc[dt]);
            }
        }
    }

    float rsc = scales[row];
    #pragma unroll
    for (int dt = 0; dt < TM; ++dt) {
        if (dt < tm_act) {
            float v = warp_reduce_sum(acc[dt]) * rsc;
            if (lane == 0) {
                size_t y_off = (size_t)(t0 + dt) * N + row;
                if (act_mode == 1) {
                    float r = fmaxf(0.0f, v);
                    Y[y_off] = r * r;
                } else if (act_mode == 2) {
                    Y[y_off] += v;
                } else {
                    Y[y_off] = v;
                }
            }
        }
    }
}

template <int TM>
__global__ void k_infer_gemm_bf16_tiled(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, int act_mode)
{
    extern __shared__ __nv_bfloat16 sx16[]; // store X in BF16 in SMEM -> 2x smaller!
    int t0 = blockIdx.y * TM;
    int tm_act = (t0 + TM <= M) ? TM : (M - t0);

    int tid = threadIdx.x;
    for (int dt = 0; dt < tm_act; ++dt) {
        const float* x_src = X + (size_t)(t0 + dt) * K;
        __nv_bfloat16* x_dst = sx16 + (size_t)dt * K;
        for (int i = tid; i < K; i += blockDim.x) {
            x_dst[i] = __float2bfloat16(x_src[i]);
        }
    }
    __syncthreads();

    int wid  = tid >> 5;
    int lane = tid & 31;
    int row  = blockIdx.x * 8 + wid;
    if (row >= N) return;

    int k8 = K >> 3;
    const uint4* w_vec = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[TM];
    #pragma unroll
    for (int dt = 0; dt < TM; ++dt) acc[dt] = 0.0f;

    for (int c = lane; c < k8; c += 32) {
        uint4 wu = w_vec[c];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
        float2 w0 = __bfloat1622float2(wb[0]);
        float2 w1 = __bfloat1622float2(wb[1]);
        float2 w2 = __bfloat1622float2(wb[2]);
        float2 w3 = __bfloat1622float2(wb[3]);

        #pragma unroll
        for (int dt = 0; dt < TM; ++dt) {
            if (dt < tm_act) {
                const uint4* x_vec = reinterpret_cast<const uint4*>(sx16 + (size_t)dt * K);
                uint4 xu = x_vec[c];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
                float2 x0 = __bfloat1622float2(xb[0]);
                float2 x1 = __bfloat1622float2(xb[1]);
                float2 x2 = __bfloat1622float2(xb[2]);
                float2 x3 = __bfloat1622float2(xb[3]);

                float a = acc[dt];
                a = fmaf(w0.x, x0.x, a); a = fmaf(w0.y, x0.y, a);
                a = fmaf(w1.x, x1.x, a); a = fmaf(w1.y, x1.y, a);
                a = fmaf(w2.x, x2.x, a); a = fmaf(w2.y, x2.y, a);
                a = fmaf(w3.x, x3.x, a); a = fmaf(w3.y, x3.y, a);
                acc[dt] = a;
            }
        }
    }

    #pragma unroll
    for (int dt = 0; dt < TM; ++dt) {
        if (dt < tm_act) {
            float v = warp_reduce_sum(acc[dt]);
            if (lane == 0) {
                size_t y_off = (size_t)(t0 + dt) * N + row;
                if (act_mode == 1) {
                    float r = fmaxf(0.0f, v);
                    Y[y_off] = r * r;
                } else if (act_mode == 2) {
                    Y[y_off] += v;
                } else {
                    Y[y_off] = v;
                }
            }
        }
    }
}

