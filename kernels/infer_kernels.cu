// =============================================================================
// Project Galois — Ultra-Fast Inference CUDA Kernels (16L SWA + 8L kvmerge_unb)
// Features:
//   - Dedicated non-blocking CUDA stream + full-step CUDA Graph capture/replay
//   - W4A16 (INT4 group-64) & W8A16 (INT8 per-row) Hardware DP4A GEMV (M=1)
//     and Tiled Weight-Reuse Batched GEMM (Prefill M>1, 4x-8x fewer weight reads)
//   - BF16 GEMV & Tiled Batched GEMM
//   - Fused activation/epilogue modes: 0=store, 1=ReLU^2, 2=Residual Add (+=)
//   - Fused QKV split + V-Residual + QK-RMSNorm + RoPE + SWA RingBuf + BF16 Stage
//   - Fused SWA + kvmerge_unb Global Bank + Sigmoid Head-Gate (Decode & Prefill)
//   - Zero-Duplicate-Storage kvmerge_unb Bank Flush (BF16-only centroids, -60% VRAM)
// =============================================================================

#include <cuda_runtime.h>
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

// -----------------------------------------------------------------------------
// 4. Fused QKV Split + V-Res + QK-RMSNorm + RoPE + SWA RingBuf + BF16 Stage
//    Supports both Decode (M=1, pos from d_state[1]) and Batched Prefill (M>1)!
// -----------------------------------------------------------------------------
__global__ void k_infer_qkv_prep_and_cache(
    const float* __restrict__ qkv,         // [M, 3 * dim]
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v_res_alpha,
    const int* __restrict__ d_state,       // used when pos_override < 0
    float* __restrict__ v_first,           // [M, dim]
    float* __restrict__ q_rot_out,         // [M, dim]
    float* __restrict__ q_nope_out,        // [M, dim]
    __nv_bfloat16* __restrict__ swa_k_ring,
    __nv_bfloat16* __restrict__ swa_v_ring,
    __nv_bfloat16* __restrict__ stage_k,   // BF16! (2x smaller cache)
    __nv_bfloat16* __restrict__ stage_v,   // BF16! (2x smaller cache)
    int layer_idx,
    int swa_only,
    int pos_override, // < 0 -> read d_state[1], >= 0 -> pos_override + blockIdx.y
    int n_heads,
    int head_dim,
    int swa_win,
    float rope_base)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x; // 0..63
    if (h >= n_heads || d >= head_dim) return;

    int pos = (pos_override < 0) ? d_state[1] : (pos_override + t);
    int dim = n_heads * head_dim;
    int idx = h * head_dim + d;
    size_t row_qkv = (size_t)t * 3 * dim;
    size_t row_dim = (size_t)t * dim;

    float qv = qkv[row_qkv + idx];
    float kv = qkv[row_qkv + dim + idx];
    float vv = qkv[row_qkv + 2 * dim + idx];

    float v_eff;
    if (layer_idx == 0) {
        v_first[row_dim + idx] = vv;
        v_eff = vv;
    } else {
        float v1 = v_first[row_dim + idx];
        v_eff = vv + v_res_alpha[idx] * (v1 - vv);
    }

    __shared__ float sq_warp[2];
    __shared__ float sk_warp[2];
    int wid  = d >> 5;
    int lane = d & 31;

    float qss = warp_reduce_sum(qv * qv);
    float kss = warp_reduce_sum(kv * kv);
    if (lane == 0) {
        sq_warp[wid] = qss;
        sk_warp[wid] = kss;
    }
    __syncthreads();

    float q_inv = rsqrtf((sq_warp[0] + sq_warp[1]) / (float)head_dim + 1e-6f);
    float k_inv = rsqrtf((sk_warp[0] + sk_warp[1]) / (float)head_dim + 1e-6f);

    float q_nope = qv * q_inv * q_norm[d];
    float k_nope = kv * k_inv * k_norm[d];

    if (!swa_only) {
        q_nope_out[row_dim + idx] = q_nope;
        int st_slot = pos & 255;
        size_t st_off = ((size_t)h * 256 + st_slot) * head_dim + d;
        stage_k[st_off] = __float2bfloat16(k_nope);
        stage_v[st_off] = __float2bfloat16(v_eff);
    }

    int pair = d >> 1;
    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float angle = (float)pos * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);

    float q_partner = __shfl_xor_sync(0xffffffffu, q_nope, 1);
    float k_partner = __shfl_xor_sync(0xffffffffu, k_nope, 1);
    float q_rot = ((d & 1) == 0) ? (q_nope * cs - q_partner * sn) : (q_partner * sn + q_nope * cs);
    float k_rot = ((d & 1) == 0) ? (k_nope * cs - k_partner * sn) : (k_partner * sn + k_nope * cs);

    q_rot_out[row_dim + idx] = q_rot;

    int ring_slot = pos % swa_win;
    size_t ring_off = ((size_t)h * swa_win + ring_slot) * head_dim + d;
    swa_k_ring[ring_off] = __float2bfloat16(k_rot);
    swa_v_ring[ring_off] = __float2bfloat16(v_eff);
}

// -----------------------------------------------------------------------------
// 5. Fused SWA + kvmerge_unb Global Bank + Sigmoid Head-Gate Attention
//    Supports BOTH Decode (M=1, pos from d_state[1]) and Causal Batched Prefill!
// -----------------------------------------------------------------------------
__global__ void k_infer_attn_decode(
    const float* __restrict__ q_rot,        // [M, n_heads, 64]
    const float* __restrict__ q_nope,       // [M, n_heads, 64]
    const __nv_bfloat16* __restrict__ swa_k,
    const __nv_bfloat16* __restrict__ swa_v,
    const __nv_bfloat16* __restrict__ bk16,
    const __nv_bfloat16* __restrict__ bv16,
    const float* __restrict__ log_bs,
    const int* __restrict__ bp,
    const int* __restrict__ cur_active,
    const float* __restrict__ gloc,         // [M, n_heads]
    const float* __restrict__ gglb,         // [M, n_heads]
    const int* __restrict__ d_state,
    float* __restrict__ attn_out,           // [M, n_heads, 64]
    int swa_only,
    int pos_override, // < 0 -> read d_state[1], >= 0 -> pos_override + blockIdx.y
    int n_heads,
    int swa_win,
    int bank_cap)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads) return;

    int pos  = (pos_override < 0) ? d_state[1] : (pos_override + t);
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int d0   = lane;
    int d1   = lane + 32;
    const float scale = 0.125f;

    size_t q_base = ((size_t)t * n_heads + h) * 64;
    size_t g_idx  = (size_t)t * n_heads + h;

    float qr0 = q_rot[q_base + d0];
    float qr1 = q_rot[q_base + d1];

    int j_start = (pos + 1 > swa_win) ? (pos + 1 - swa_win) : 0;
    int win_len = pos - j_start + 1;
    const __nv_bfloat16* my_sk = swa_k + (size_t)h * swa_win * 64;
    const __nv_bfloat16* my_sv = swa_v + (size_t)h * swa_win * 64;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float a0_w = 0.0f, a1_w = 0.0f;

    for (int rel = wid; rel < win_len; rel += 4) {
        int slot = (j_start + rel) % swa_win;
        size_t off = (size_t)slot * 64;
        float k0 = __bfloat162float(my_sk[off + d0]);
        float k1 = __bfloat162float(my_sk[off + d1]);
        float dot = warp_reduce_sum(qr0 * k0 + qr1 * k1) * scale;
        dot = __shfl_sync(0xffffffffu, dot, 0);

        float v0 = __bfloat162float(my_sv[off + d0]);
        float v1 = __bfloat162float(my_sv[off + d1]);

        float m_new = fmaxf(m_w, dot);
        float alpha = __expf(m_w - m_new);
        float p     = __expf(dot - m_new);
        l_w  = l_w * alpha + p;
        a0_w = a0_w * alpha + p * v0;
        a1_w = a1_w * alpha + p * v1;
        m_w  = m_new;
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4][64];

    if (lane == 0) {
        sm_m[wid] = m_w;
        sm_l[wid] = l_w;
    }
    sm_o[wid][d0] = a0_w;
    sm_o[wid][d1] = a1_w;
    __syncthreads();

    float g_swa_0 = 0.0f, g_swa_1 = 0.0f;
    if (wid == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? __expf(sm_m[0] - mg) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? __expf(sm_m[1] - mg) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? __expf(sm_m[2] - mg) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? __expf(sm_m[3] - mg) : 0.0f;
        float denom = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float o0 = (w0 * sm_o[0][d0] + w1 * sm_o[1][d0] + w2 * sm_o[2][d0] + w3 * sm_o[3][d0]) * inv_d;
        float o1 = (w0 * sm_o[0][d1] + w1 * sm_o[1][d1] + w2 * sm_o[2][d1] + w3 * sm_o[3][d1]) * inv_d;

        float sig_loc = 1.0f / (1.0f + __expf(-gloc[g_idx]));
        g_swa_0 = o0 * sig_loc;
        g_swa_1 = o1 * sig_loc;
    }

    if (swa_only) {
        if (wid == 0) {
            attn_out[q_base + d0] = g_swa_0;
            attn_out[q_base + d1] = g_swa_1;
        }
        return;
    }

    int n_act = cur_active[h];
    if (n_act <= 0) {
        if (wid == 0) {
            attn_out[q_base + d0] = g_swa_0;
            attn_out[q_base + d1] = g_swa_1;
        }
        return;
    }
    __syncthreads();

    float qn0 = q_nope[q_base + d0];
    float qn1 = q_nope[q_base + d1];
    const __nv_bfloat16* my_bk = bk16 + (size_t)h * bank_cap * 64;
    const __nv_bfloat16* my_bv = bv16 + (size_t)h * bank_cap * 64;
    const float* my_lbs = log_bs + (size_t)h * bank_cap;
    const int*   my_bp  = bp     + (size_t)h * bank_cap;
    float slope_tok = 0.25f * ldexpf(1.0f, -h) * (1.0f / 128.0f);

    float bm_w = -1e30f;
    float bl_w = 0.0f;
    float ba0_w = 0.0f, ba1_w = 0.0f;

    for (int m = wid; m < n_act; m += 4) {
        size_t off = (size_t)m * 64;
        float k0 = __bfloat162float(my_bk[off + d0]);
        float k1 = __bfloat162float(my_bk[off + d1]);
        float dot = warp_reduce_sum(qn0 * k0 + qn1 * k1) * scale;
        dot = __shfl_sync(0xffffffffu, dot, 0);

        float age_tok = (float)(pos - my_bp[m]);
        float sc = dot + my_lbs[m] - slope_tok * age_tok;

        float v0 = __bfloat162float(my_bv[off + d0]);
        float v1 = __bfloat162float(my_bv[off + d1]);

        float m_new = fmaxf(bm_w, sc);
        float alpha = __expf(bm_w - m_new);
        float p     = __expf(sc - m_new);
        bl_w  = bl_w * alpha + p;
        ba0_w = ba0_w * alpha + p * v0;
        ba1_w = ba1_w * alpha + p * v1;
        bm_w  = m_new;
    }

    if (lane == 0) {
        sm_m[wid] = bm_w;
        sm_l[wid] = bl_w;
    }
    sm_o[wid][d0] = ba0_w;
    sm_o[wid][d1] = ba1_w;
    __syncthreads();

    if (wid == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? __expf(sm_m[0] - mg) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? __expf(sm_m[1] - mg) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? __expf(sm_m[2] - mg) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? __expf(sm_m[3] - mg) : 0.0f;
        float denom = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float o0 = (w0 * sm_o[0][d0] + w1 * sm_o[1][d0] + w2 * sm_o[2][d0] + w3 * sm_o[3][d0]) * inv_d;
        float o1 = (w0 * sm_o[0][d1] + w1 * sm_o[1][d1] + w2 * sm_o[2][d1] + w3 * sm_o[3][d1]) * inv_d;

        float sig_glb = 1.0f / (1.0f + __expf(-gglb[g_idx]));
        attn_out[q_base + d0] = g_swa_0 + o0 * sig_glb;
        attn_out[q_base + d1] = g_swa_1 + o1 * sig_glb;
    }
}

// -----------------------------------------------------------------------------
// 6. Zero-Duplicate-Storage kvmerge_unb Bank Flush (BF16-only centroids!)
//    Eliminates FP32 bk_sum/bv_sum completely (-60% bank VRAM) via exact
//    weighted running mean in-place on bk16/bv16 with zero global atomics!
// -----------------------------------------------------------------------------
__global__ void k_infer_kvmerge_flush_chunk(
    const __nv_bfloat16* __restrict__ stage_k,
    const __nv_bfloat16* __restrict__ stage_v,
    float* __restrict__ bs,
    int* __restrict__ bp,
    int* __restrict__ cur_active,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ log_bs,
    float* __restrict__ bn_inv,
    int t_start,
    int c_len,
    int bank_cap,
    float tau)
{
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..255

    const __nv_bfloat16* my_sk = stage_k + (size_t)h * 256 * 64;
    const __nv_bfloat16* my_sv = stage_v + (size_t)h * 256 * 64;
    float* my_bs = bs + (size_t)h * bank_cap;
    int*   my_bp = bp + (size_t)h * bank_cap;
    __nv_bfloat16* my_bk16 = bk16 + (size_t)h * bank_cap * 64;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)h * bank_cap * 64;
    float* my_lbs = log_bs + (size_t)h * bank_cap;
    float* my_bni = bn_inv + (size_t)h * bank_cap;

    __shared__ int s_best_m[256];
    __shared__ int s_is_new[256];
    __shared__ int s_assign[256];
    __shared__ int s_old_act;

    if (tid == 0) s_old_act = cur_active[h];
    __syncthreads();
    int old_act = s_old_act;
    if (old_act > bank_cap) old_act = bank_cap;

    // Step 1: Find best matching existing centroid per staged token
    if (tid < c_len) {
        int is_new = 1;
        int bm_best = 0;
        if (old_act > 0) {
            const __nv_bfloat16* k_row = my_sk + (size_t)tid * 64;
            float kn2 = 0.0f;
            for (int d = 0; d < 64; ++d) {
                float kv = __bfloat162float(k_row[d]);
                kn2 += kv * kv;
            }
            float inv_nk = rsqrtf(kn2 + 1e-12f);

            float sim_best = -2.0f;
            for (int m = 0; m < old_act; ++m) {
                const __nv_bfloat16* b_row = my_bk16 + (size_t)m * 64;
                float dot = 0.0f;
                for (int d = 0; d < 64; ++d) {
                    dot += __bfloat162float(k_row[d]) * __bfloat162float(b_row[d]);
                }
                float sc = dot * inv_nk * my_bni[m];
                if (sc > sim_best) {
                    sim_best = sc;
                    bm_best = m;
                }
            }
            if (sim_best >= tau) is_new = 0;
        }
        s_best_m[tid] = bm_best;
        s_is_new[tid] = is_new;
    } else {
        s_is_new[tid] = 0;
    }
    __syncthreads();

    // Step 2: Inclusive scan on s_is_new
    for (int offset = 1; offset < 256; offset <<= 1) {
        int val = (tid >= offset) ? s_is_new[tid - offset] : 0;
        __syncthreads();
        if (tid >= offset) s_is_new[tid] += val;
        __syncthreads();
    }

    // Step 3: Assign slots & update counts / max position
    if (tid < c_len) {
        int prev_new = (tid > 0) ? s_is_new[tid - 1] : 0;
        int my_new = s_is_new[tid] - prev_new;
        int m = my_new ? (old_act + prev_new) : s_best_m[tid];
        if (m >= bank_cap) m = s_best_m[tid];
        s_assign[tid] = m;
        atomicAdd(&my_bs[m], 1.0f);
        atomicMax(&my_bp[m], t_start + tid);
    }
    __shared__ int s_new_act;
    if (tid == c_len - 1) {
        int na = old_act + s_is_new[c_len - 1];
        if (na > bank_cap) na = bank_cap;
        cur_active[h] = na;
        s_new_act = na;
    }
    __syncthreads();

    // Step 4: Deterministic in-place running-mean update on BF16 centroids (zero atomics!)
    int new_act = s_new_act;
    int my_d = tid & 63;
    int m_off = tid >> 6; // 4 nodes in parallel x 64 dims
    for (int m = m_off; m < new_act; m += 4) {
        float sk = 0.0f, sv = 0.0f;
        int cnt = 0;
        for (int i = 0; i < c_len; ++i) {
            if (s_assign[i] == m) {
                sk += __bfloat162float(my_sk[(size_t)i * 64 + my_d]);
                sv += __bfloat162float(my_sv[(size_t)i * 64 + my_d]);
                cnt += 1;
            }
        }
        if (cnt > 0) {
            float new_s = my_bs[m];
            float old_s = new_s - (float)cnt;
            float inv_s = 1.0f / new_s;
            float old_k = (old_s > 0.0f) ? __bfloat162float(my_bk16[(size_t)m * 64 + my_d]) : 0.0f;
            float old_v = (old_s > 0.0f) ? __bfloat162float(my_bv16[(size_t)m * 64 + my_d]) : 0.0f;
            my_bk16[(size_t)m * 64 + my_d] = __float2bfloat16((old_k * old_s + sk) * inv_s);
            my_bv16[(size_t)m * 64 + my_d] = __float2bfloat16((old_v * old_s + sv) * inv_s);
        }
    }
    __syncthreads();

    // Step 5: Refresh log_bs and bn_inv
    for (int m = tid; m < new_act; m += 256) {
        float sm = my_bs[m];
        my_lbs[m] = (sm > 0.0f) ? __logf(sm) : -1e30f;
        float n2 = 0.0f;
        const __nv_bfloat16* b_row = my_bk16 + (size_t)m * 64;
        for (int d = 0; d < 64; ++d) {
            float kv = __bfloat162float(b_row[d]);
            n2 += kv * kv;
        }
        my_bni[m] = rsqrtf(n2 + 1e-12f);
    }
}

// -----------------------------------------------------------------------------
// 7. GPU Argmax for Greedy Decoding
// -----------------------------------------------------------------------------
__global__ void k_infer_argmax_f32(
    const float* __restrict__ logits,
    int* __restrict__ out_idx,
    int n)
{
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int   best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sm_v[256];
    __shared__ int   sm_i[256];
    sm_v[tid] = best_v;
    sm_i[tid] = best_i;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sm_v[tid + s] > sm_v[tid]) {
            sm_v[tid] = sm_v[tid + s];
            sm_i[tid] = sm_i[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) *out_idx = sm_i[0];
}

// =============================================================================
// C ABI Exports
// =============================================================================
extern "C" {

void* galois_infer_malloc(size_t bytes) {
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[galois_infer] cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(err));
        return nullptr;
    }
    return p;
}

void galois_infer_free(void* p) {
    if (p) cudaFree(p);
}

void galois_infer_h2d(void* dst, const void* src, size_t bytes) {
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, get_stream());
    cudaStreamSynchronize(get_stream());
}

void galois_infer_h2d_async(void* dst, const void* src, size_t bytes) {
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, get_stream());
}

void galois_infer_d2h(void* dst, const void* src, size_t bytes) {
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, get_stream());
    cudaStreamSynchronize(get_stream());
}

void galois_infer_memset_zero(void* dst, size_t bytes) {
    cudaMemsetAsync(dst, 0, bytes, get_stream());
}

void galois_infer_sync() {
    cudaStreamSynchronize(get_stream());
}

void galois_infer_graph_begin_capture() {
    cudaStreamBeginCapture(get_stream(), cudaStreamCaptureModeGlobal);
}

void* galois_infer_graph_end_capture() {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t err = cudaStreamEndCapture(get_stream(), &graph);
    if (err != cudaSuccess || !graph) {
        fprintf(stderr, "[galois_infer] cudaStreamEndCapture failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
        fprintf(stderr, "[galois_infer] cudaGraphInstantiate failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    return reinterpret_cast<void*>(exec);
}

void galois_infer_graph_launch(void* exec) {
    cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec), get_stream());
}

void galois_infer_graph_destroy(void* exec) {
    if (exec) cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec));
}

void galois_infer_embed_bf16(const uint16_t* tok_emb, const int* d_state, float* out, int dim) {
    k_infer_embed_bf16<<<(dim + 255) / 256, 256, 0, get_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(tok_emb), d_state, out, dim);
}

void galois_infer_embed_bf16_batched(const uint16_t* tok_emb, const int* tok_ids, float* out, int M, int dim) {
    dim3 grid((dim + 255) / 256, M);
    k_infer_embed_bf16_batched<<<grid, 256, 0, get_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(tok_emb), tok_ids, out, M, dim);
}

void galois_infer_rmsnorm(const float* x, const float* w, float* out, int dim, float eps) {
    k_infer_rmsnorm_f32<<<1, 256, 0, get_stream()>>>(x, w, out, dim, eps);
}

void galois_infer_rmsnorm_batched(const float* x, const float* w, float* out, int M, int dim, float eps) {
    k_infer_rmsnorm_f32<<<M, 256, 0, get_stream()>>>(x, w, out, dim, eps);
}

void galois_infer_gemv_w4a16(const uint8_t* W, const float* scales, const float* x, float* y, int N, int K, int act_mode) {
    int blocks = (N + 7) / 8;
    size_t smem = (size_t)K + (size_t)(K >> 6) * sizeof(float);
    k_infer_gemv_w4a16<<<blocks, 256, smem, get_stream()>>>(W, scales, x, y, N, K, act_mode);
}

void galois_infer_gemv_w8a16(const int8_t* W, const float* scales, const float* x, float* y, int N, int K, int act_mode) {
    int blocks = (N + 7) / 8;
    size_t smem = (size_t)K + (size_t)(K >> 6) * sizeof(float);
    k_infer_gemv_w8a16<<<blocks, 256, smem, get_stream()>>>(W, scales, x, y, N, K, act_mode);
}

void galois_infer_gemv_bf16(const uint16_t* W, const float* x, float* y, int N, int K, int act_mode) {
    int blocks = (N + 3) / 4;
    size_t smem = (size_t)K * sizeof(float);
    k_infer_gemv_bf16<<<blocks, 128, smem, get_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(W), x, y, N, K, act_mode);
}

void galois_infer_gemm_w4a16(const uint8_t* W, const float* scales, const float* X, float* Y, int M, int N, int K, int act_mode) {
    constexpr int TM = 4;
    dim3 grid((N + 7) / 8, (M + TM - 1) / TM);
    size_t smem = (size_t)TM * ((size_t)K + (size_t)(K >> 6) * sizeof(float));
    k_infer_gemm_w4a16_tiled<TM><<<grid, 256, smem, get_stream()>>>(W, scales, X, Y, M, N, K, act_mode);
}

void galois_infer_gemm_w8a16(const int8_t* W, const float* scales, const float* X, float* Y, int M, int N, int K, int act_mode) {
    constexpr int TM = 4;
    dim3 grid((N + 7) / 8, (M + TM - 1) / TM);
    size_t smem = (size_t)TM * ((size_t)K + (size_t)(K >> 6) * sizeof(float));
    k_infer_gemm_w8a16_tiled<TM><<<grid, 256, smem, get_stream()>>>(W, scales, X, Y, M, N, K, act_mode);
}

void galois_infer_gemm_bf16(const uint16_t* W, const float* X, float* Y, int M, int N, int K, int act_mode) {
    constexpr int TM = 4;
    dim3 grid((N + 7) / 8, (M + TM - 1) / TM);
    size_t smem = (size_t)TM * (size_t)K * sizeof(__nv_bfloat16);
    k_infer_gemm_bf16_tiled<TM><<<grid, 256, smem, get_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(W), X, Y, M, N, K, act_mode);
}

void galois_infer_qkv_prep_and_cache(
    const float* qkv, const float* q_norm, const float* k_norm, const float* v_res_alpha,
    const int* d_state,
    float* v_first, float* q_rot_out, float* q_nope_out,
    uint16_t* swa_k_ring, uint16_t* swa_v_ring,
    uint16_t* stage_k, uint16_t* stage_v,
    int layer_idx, int swa_only, int n_heads, int head_dim, int swa_win, float rope_base)
{
    k_infer_qkv_prep_and_cache<<<dim3(n_heads, 1), head_dim, 0, get_stream()>>>(
        qkv, q_norm, k_norm, v_res_alpha, d_state, v_first, q_rot_out, q_nope_out,
        reinterpret_cast<__nv_bfloat16*>(swa_k_ring),
        reinterpret_cast<__nv_bfloat16*>(swa_v_ring),
        reinterpret_cast<__nv_bfloat16*>(stage_k),
        reinterpret_cast<__nv_bfloat16*>(stage_v),
        layer_idx, swa_only, -1, n_heads, head_dim, swa_win, rope_base);
}

void galois_infer_qkv_prep_and_cache_batched(
    const float* qkv, const float* q_norm, const float* k_norm, const float* v_res_alpha,
    float* v_first, float* q_rot_out, float* q_nope_out,
    uint16_t* swa_k_ring, uint16_t* swa_v_ring,
    uint16_t* stage_k, uint16_t* stage_v,
    int layer_idx, int swa_only, int pos_start, int M, int n_heads, int head_dim, int swa_win, float rope_base)
{
    k_infer_qkv_prep_and_cache<<<dim3(n_heads, M), head_dim, 0, get_stream()>>>(
        qkv, q_norm, k_norm, v_res_alpha, nullptr, v_first, q_rot_out, q_nope_out,
        reinterpret_cast<__nv_bfloat16*>(swa_k_ring),
        reinterpret_cast<__nv_bfloat16*>(swa_v_ring),
        reinterpret_cast<__nv_bfloat16*>(stage_k),
        reinterpret_cast<__nv_bfloat16*>(stage_v),
        layer_idx, swa_only, pos_start, n_heads, head_dim, swa_win, rope_base);
}

void galois_infer_attn_decode(
    const float* q_rot, const float* q_nope,
    const uint16_t* swa_k, const uint16_t* swa_v,
    const uint16_t* bk16, const uint16_t* bv16,
    const float* log_bs, const int* bp, const int* cur_active,
    const float* gloc, const float* gglb,
    const int* d_state,
    float* attn_out,
    int swa_only, int n_heads, int swa_win, int bank_cap)
{
    k_infer_attn_decode<<<dim3(n_heads, 1), 128, 0, get_stream()>>>(
        q_rot, q_nope,
        reinterpret_cast<const __nv_bfloat16*>(swa_k),
        reinterpret_cast<const __nv_bfloat16*>(swa_v),
        reinterpret_cast<const __nv_bfloat16*>(bk16),
        reinterpret_cast<const __nv_bfloat16*>(bv16),
        log_bs, bp, cur_active, gloc, gglb, d_state, attn_out,
        swa_only, -1, n_heads, swa_win, bank_cap);
}

void galois_infer_attn_prefill_batched(
    const float* q_rot, const float* q_nope,
    const uint16_t* swa_k, const uint16_t* swa_v,
    const uint16_t* bk16, const uint16_t* bv16,
    const float* log_bs, const int* bp, const int* cur_active,
    const float* gloc, const float* gglb,
    float* attn_out,
    int swa_only, int pos_start, int M, int n_heads, int swa_win, int bank_cap)
{
    k_infer_attn_decode<<<dim3(n_heads, M), 128, 0, get_stream()>>>(
        q_rot, q_nope,
        reinterpret_cast<const __nv_bfloat16*>(swa_k),
        reinterpret_cast<const __nv_bfloat16*>(swa_v),
        reinterpret_cast<const __nv_bfloat16*>(bk16),
        reinterpret_cast<const __nv_bfloat16*>(bv16),
        log_bs, bp, cur_active, gloc, gglb, nullptr, attn_out,
        swa_only, pos_start, n_heads, swa_win, bank_cap);
}

void galois_infer_kvmerge_flush_chunk(
    const uint16_t* stage_k, const uint16_t* stage_v,
    float* bs, int* bp, int* cur_active,
    uint16_t* bk16, uint16_t* bv16, float* log_bs, float* bn_inv,
    int n_heads, int t_start, int c_len, int bank_cap, float tau)
{
    k_infer_kvmerge_flush_chunk<<<n_heads, 256, 0, get_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(stage_k),
        reinterpret_cast<const __nv_bfloat16*>(stage_v),
        bs, bp, cur_active,
        reinterpret_cast<__nv_bfloat16*>(bk16),
        reinterpret_cast<__nv_bfloat16*>(bv16),
        log_bs, bn_inv, t_start, c_len, bank_cap, tau);
}

void galois_infer_argmax(const float* logits, int* out_idx, int n) {
    k_infer_argmax_f32<<<1, 256, 0, get_stream()>>>(logits, out_idx, n);
}

} // extern "C"
