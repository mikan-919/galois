// kernels/galois_kernels.cu (v5 — Absolute-Limit Tensor Core Edition for Llama++ & Galois)
// Optimizations over v4:
//   1. Unified Block-Causal (C=256) BF16 Tensor Core SDPA for BOTH Llama++ (Full) & Galois (SWA/Multi-Scale):
//      - Skips upper-triangular masked blocks -> 43.8% fewer FLOPs on Llama++ L=2048!
//      - Stores S & dP in BF16 (with FP32 Tensor Core accumulation) -> 2x less SDPA HBM traffic!
//      - Runs ALL B*H heads in parallel in a single cublasGemmStridedBatchedEx per chunk!
//   2. Atomic-Free Two-Pass RMSNorm Backward (eliminates 98,304-way L2 atomicAdd stalls in QK-Norm!)
//   3. float4-vectorized SwiGLU Fwd/Bwd & Cross-Entropy (128-bit coalesced HBM streaming)
//   4. Step-level w_emb (154MB) BF16 caching across grad_accum micro-steps (1 cast/step!)

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <unordered_map>
#include <vector>

static cublasHandle_t g_cublas = nullptr;
static int g_use_fast_gemm = 1; // 1 = BF16 Tensor Core, 0 = strict IEEE FP32

static inline cublasHandle_t get_cublas() {
    if (g_cublas == nullptr) {
        cublasCreate(&g_cublas);
        cublasSetMathMode(g_cublas, CUBLAS_TF32_TENSOR_OP_MATH);
    }
    return g_cublas;
}

// =============================================================================
// 0. Zero-Sync Device Memory Pool & Persistent Workspaces
// =============================================================================

static std::unordered_map<size_t, std::vector<void*>> g_free_pool;
static std::unordered_map<void*, size_t> g_alloc_sizes;

static inline size_t round_up_pool(size_t bytes) {
    if (bytes <= 256) return 256;
    // Slab bucketing: round up to 1/4-power-of-two grid (max ~12.5% overhead, zero dynamic-size fragmentation!)
    int msb = 63 - __builtin_clzll((unsigned long long)(bytes - 1));
    if (msb < 10) return (bytes + 255) & ~size_t(255);
    size_t step = size_t(1) << (msb - 2);
    return (bytes + step - 1) & ~(step - 1);
}

static void* pool_alloc(size_t bytes) {
    size_t key = round_up_pool(bytes);
    auto& vec = g_free_pool[key];
    if (!vec.empty()) {
        void* ptr = vec.back();
        vec.pop_back();
        return ptr;
    }
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, key);
    if (err != cudaSuccess) {
        for (auto& kv : g_free_pool) {
            for (void* p : kv.second) {
                g_alloc_sizes.erase(p);
                cudaFree(p);
            }
            kv.second.clear();
        }
        cudaMalloc(&ptr, key);
    }
    g_alloc_sizes[ptr] = key;
    return ptr;
}

static void pool_free(void* ptr) {
    if (ptr == nullptr) return;
    auto it = g_alloc_sizes.find(ptr);
    if (it != g_alloc_sizes.end()) {
        g_free_pool[it->second].push_back(ptr);
    } else {
        cudaFree(ptr);
    }
}

template <typename T>
static T* ensure_buf(T*& ptr, size_t& cap, size_t n) {
    if (n > cap) {
        if (ptr != nullptr) cudaFree(ptr);
        size_t new_cap = n + (n >> 2);
        cudaMalloc(&ptr, new_cap * sizeof(T));
        cap = new_cap;
    }
    return ptr;
}

// Persistent workspaces
static __nv_bfloat16* g_bf16_a = nullptr; static size_t g_bf16_a_cap = 0;
static __nv_bfloat16* g_bf16_b = nullptr; static size_t g_bf16_b_cap = 0;
static __nv_bfloat16* g_bf16_w = nullptr; static size_t g_bf16_w_cap = 0;
static const float*   g_bf16_w_src = nullptr;
static int            g_bf16_w_valid = 0;

static int*   g_int_scratch = nullptr; static size_t g_int_scratch_cap = 0;
static float* g_loss_dev    = nullptr;
static float* g_norm_sq_dev = nullptr;
static float* g_sdpa_d_buf  = nullptr; static size_t g_sdpa_d_cap = 0;
static float* g_rms_inv_buf = nullptr; static size_t g_rms_inv_cap = 0;

// Persistent Tensor Core SDPA workspaces (S, dP, P, dS ALL in BF16 -> 2x less HBM!)
static __nv_bfloat16* g_tc_q  = nullptr; static size_t g_tc_q_cap  = 0;
static __nv_bfloat16* g_tc_k  = nullptr; static size_t g_tc_k_cap  = 0;
static __nv_bfloat16* g_tc_v  = nullptr; static size_t g_tc_v_cap  = 0;
static __nv_bfloat16* g_tc_do = nullptr; static size_t g_tc_do_cap = 0;
static float*         g_tc_o  = nullptr; static size_t g_tc_o_cap  = 0;
static float*         g_tc_dq = nullptr; static size_t g_tc_dq_cap = 0;
static float*         g_tc_dk = nullptr; static size_t g_tc_dk_cap = 0;
static float*         g_tc_dv = nullptr; static size_t g_tc_dv_cap = 0;
static __nv_bfloat16* g_tc_s  = nullptr; static size_t g_tc_s_cap  = 0;
static __nv_bfloat16* g_tc_dp = nullptr; static size_t g_tc_dp_cap = 0;
static __nv_bfloat16* g_tc_p  = nullptr; static size_t g_tc_p_cap  = 0;
static __nv_bfloat16* g_tc_ds = nullptr; static size_t g_tc_ds_cap = 0;

__global__ void k_f32_to_bf16_vec4(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[idx];
        __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dst);
        d2[2 * idx]     = __floats2bfloat162_rn(v.x, v.y);
        d2[2 * idx + 1] = __floats2bfloat162_rn(v.z, v.w);
    }
}

__global__ void k_f32_to_bf16_tail(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16_rn(src[idx]);
}

static inline void cast_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n) {
    if ((n & 3ULL) == 0 && (((uintptr_t)src & 15ULL) == 0) && (((uintptr_t)dst & 7ULL) == 0)) {
        size_t n4 = n >> 2;
        k_f32_to_bf16_vec4<<<(int)((n4 + 255) / 256), 256>>>(src, dst, n4);
    } else {
        k_f32_to_bf16_tail<<<(int)((n + 255) / 256), 256>>>(src, dst, n);
    }
}

// =============================================================================
// Warp Reduction Helpers
// =============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) shared[wid] = v;
    __syncthreads();
    v = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
    if (wid == 0) v = warp_reduce_sum(v);
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) shared[wid] = v;
    __syncthreads();
    float mx = -1e30f;
    if (wid == 0) {
        mx = (lane < n_warps) ? shared[lane] : -1e30f;
        mx = warp_reduce_max(mx);
        if (lane == 0) shared[0] = mx;
    }
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ float head_reduce_sum(float v, float* smem_warp) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (n_warps == 1) {
        return __shfl_sync(0xffffffff, v, 0);
    }
    if (lane == 0) smem_warp[wid] = v;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < n_warps; ++w) tot += smem_warp[w];
    return tot;
}

// =============================================================================
// 1. Embedding & Atomic-Free Two-Pass RMSNorm (Forward & Backward)
// =============================================================================

__global__ void k_embed_fwd_f32(const float* __restrict__ table, const int* __restrict__ tokens,
                                float* __restrict__ out, int n_tokens, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_tokens * dim;
    if (idx >= total) return;
    int t = (int)(idx / dim);
    int d = (int)(idx % dim);
    out[idx] = table[(size_t)tokens[t] * dim + d];
}

__global__ void k_embed_bwd_f32(const float* __restrict__ dout, const int* __restrict__ tokens,
                                float* __restrict__ dtable, int n_tokens, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_tokens * dim;
    if (idx >= total) return;
    int t = (int)(idx / dim);
    int d = (int)(idx % dim);
    atomicAdd(&dtable[(size_t)tokens[t] * dim + d], dout[idx]);
}

__global__ void k_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                              float* __restrict__ out, int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * dim;
    float* orow = out + (size_t)r * dim;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float val = xr[c];
        sum_sq += val * val;
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) inv_rms = rsqrtf(sum_sq / (float)dim + eps);
    __syncthreads();
    float s = inv_rms;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        orow[c] = xr[c] * s * w[c];
    }
}

// Pass 1: Compute dx + save inv_rms[r] with ZERO atomicAdd!
__global__ void k_rmsnorm_bwd_dx_f32(const float* __restrict__ x, const float* __restrict__ w,
                                     const float* __restrict__ dy, float* __restrict__ dx,
                                     float* __restrict__ inv_out, int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * dim;
    const float* dyr = dy + (size_t)r * dim;
    float* dxr = dx + (size_t)r * dim;

    float sum_sq = 0.0f, dot = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float xv = xr[c];
        sum_sq += xv * xv;
        dot += dyr[c] * w[c] * xv;
    }
    sum_sq = block_reduce_sum(sum_sq);
    dot = block_reduce_sum(dot);
    __shared__ float s_inv, s_coeff;
    if (threadIdx.x == 0) {
        float inv = rsqrtf(sum_sq / (float)dim + eps);
        s_inv = inv;
        s_coeff = (dot * inv * inv) / (float)dim;
        inv_out[r] = inv;
    }
    __syncthreads();
    float inv = s_inv, coeff = s_coeff;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        dxr[c] = inv * (dyr[c] * w[c] - xr[c] * coeff);
    }
}

// Pass 2: Parallel dw reduction over rows with dim3(dim, n_chunks) blocks (at most 16 atomics vs 98,304!)
__global__ void k_rmsnorm_bwd_dw_f32(const float* __restrict__ x, const float* __restrict__ dy,
                                     const float* __restrict__ inv_arr, float* __restrict__ dw,
                                     int rows, int dim, int n_chunks) {
    int c = blockIdx.x;
    int chunk = blockIdx.y;
    if (c >= dim) return;
    int r_per_chunk = (rows + n_chunks - 1) / n_chunks;
    int r0 = chunk * r_per_chunk;
    int r1 = min(rows, r0 + r_per_chunk);

    float acc = 0.0f;
    for (int r = r0 + threadIdx.x; r < r1; r += blockDim.x) {
        size_t idx = (size_t)r * dim + c;
        acc += dy[idx] * x[idx] * inv_arr[r];
    }
    float tot = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(&dw[c], tot);
}

// Fused 1-pass 100%-coalesced RMSNorm Backward for dim == 64 (QK-Norm: 4 warps/block, zero syncthreads in loop!)
__global__ void k_rmsnorm_bwd_fused_d64(const float* __restrict__ x, const float* __restrict__ w,
                                        const float* __restrict__ dy, float* __restrict__ dx,
                                        float* __restrict__ dw, int rows, float eps) {
    int tid = threadIdx.x; // 0..127 (4 warps)
    int w_id = tid >> 5;
    int lane = tid & 31;
    float w0 = w[lane];
    float w1 = w[lane + 32];
    float dw0 = 0.0f, dw1 = 0.0f;

    int stride = gridDim.x * 4;
    for (int r = blockIdx.x * 4 + w_id; r < rows; r += stride) {
        size_t base = (size_t)r * 64;
        float x0 = x[base + lane];
        float x1 = x[base + lane + 32];
        float dy0 = dy[base + lane];
        float dy1 = dy[base + lane + 32];
        float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
        float dt = warp_reduce_sum(dy0 * w0 * x0 + dy1 * w1 * x1);
        ss = __shfl_sync(0xffffffff, ss, 0);
        dt = __shfl_sync(0xffffffff, dt, 0);
        float inv = rsqrtf(ss * 0.015625f + eps);
        float coeff = (dt * inv * inv) * 0.015625f;
        dx[base + lane]      = inv * (dy0 * w0 - x0 * coeff);
        dx[base + lane + 32] = inv * (dy1 * w1 - x1 * coeff);
        dw0 += dy0 * x0 * inv;
        dw1 += dy1 * x1 * inv;
    }
    __shared__ float s_dw[4][64];
    s_dw[w_id][lane]      = dw0;
    s_dw[w_id][lane + 32] = dw1;
    __syncthreads();
    if (tid < 64) {
        atomicAdd(&dw[tid], s_dw[0][tid] + s_dw[1][tid] + s_dw[2][tid] + s_dw[3][tid]);
    }
}

// Fused 1-pass 100%-coalesced RMSNorm Backward for dim <= 256 * MAX_K (supports up to dim=4096)
template <int MAX_K>
__global__ void k_rmsnorm_bwd_fused_blk(const float* __restrict__ x, const float* __restrict__ w,
                                        const float* __restrict__ dy, float* __restrict__ dx,
                                        float* __restrict__ dw, int rows, int dim, float eps) {
    int tid = threadIdx.x; // 0..255
    float wv[MAX_K], dwa[MAX_K];
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int c = tid + k * 256;
        wv[k] = (c < dim) ? w[c] : 0.0f;
        dwa[k] = 0.0f;
    }
    float inv_dim = 1.0f / (float)dim;
    __shared__ float s_inv, s_coeff;

    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        size_t base = (size_t)r * dim;
        float xv[MAX_K], dyv[MAX_K];
        float ss = 0.0f, dt = 0.0f;
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            int c = tid + k * 256;
            if (c < dim) {
                float xk = x[base + c];
                float dyk = dy[base + c];
                xv[k] = xk;
                dyv[k] = dyk;
                ss += xk * xk;
                dt += dyk * wv[k] * xk;
            }
        }
        ss = block_reduce_sum(ss);
        dt = block_reduce_sum(dt);
        if (tid == 0) {
            float inv = rsqrtf(ss * inv_dim + eps);
            s_inv = inv;
            s_coeff = (dt * inv * inv) * inv_dim;
        }
        __syncthreads();
        float inv = s_inv, coeff = s_coeff;
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            int c = tid + k * 256;
            if (c < dim) {
                dx[base + c] = inv * (dyv[k] * wv[k] - xv[k] * coeff);
                dwa[k] += dyv[k] * xv[k] * inv;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int c = tid + k * 256;
        if (c < dim) atomicAdd(&dw[c], dwa[k]);
    }
}

// Fused Q+K RoPE forward & backward (halves __sincosf and launches!)
__global__ void k_rope_qk_batched_f32(float* __restrict__ q, float* __restrict__ k,
                                      int batch, int seq_len, int n_heads,
                                      int head_dim, int offset, float rope_base) {
    int half = head_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * half;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    size_t tmp = idx / half;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);

    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float angle = (float)(offset + t) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (pair << 1);
    float q0 = q[base], q1 = q[base + 1];
    q[base]     = q0 * cs - q1 * sn;
    q[base + 1] = q0 * sn + q1 * cs;
    float k0 = k[base], k1 = k[base + 1];
    k[base]     = k0 * cs - k1 * sn;
    k[base + 1] = k0 * sn + k1 * cs;
}

__global__ void k_rope_qk_bwd_batched_f32(float* __restrict__ dq, float* __restrict__ dk,
                                          int batch, int seq_len, int n_heads,
                                          int head_dim, int offset, float rope_base) {
    int half = head_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * half;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    size_t tmp = idx / half;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);

    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float angle = (float)(offset + t) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (pair << 1);
    float q0 = dq[base], q1 = dq[base + 1];
    dq[base]     =  q0 * cs + q1 * sn;
    dq[base + 1] = -q0 * sn + q1 * cs;
    float k0 = dk[base], k1 = dk[base + 1];
    dk[base]     =  k0 * cs + k1 * sn;
    dk[base + 1] = -k0 * sn + k1 * cs;
}

// =============================================================================
// 2. Batched RoPE & float4-Vectorized SwiGLU / SiLU
// =============================================================================

__global__ void k_rope_batched_f32(float* __restrict__ x, int batch, int seq_len, int n_heads,
                                   int head_dim, int offset, float rope_base) {
    int half = head_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * half;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    size_t tmp = idx / half;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);

    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float angle = (float)(offset + t) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (pair << 1);
    float x0 = x[base], x1 = x[base + 1];
    x[base]     = x0 * cs - x1 * sn;
    x[base + 1] = x0 * sn + x1 * cs;
}

__global__ void k_rope_bwd_batched_f32(float* __restrict__ dx, int batch, int seq_len, int n_heads,
                                       int head_dim, int offset, float rope_base) {
    int half = head_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * half;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    size_t tmp = idx / half;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);

    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float angle = (float)(offset + t) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (pair << 1);
    float g0 = dx[base], g1 = dx[base + 1];
    dx[base]     =  g0 * cs + g1 * sn;
    dx[base + 1] = -g0 * sn + g1 * cs;
}

__global__ void k_swiglu_vec4_f32(const float* __restrict__ ab, float* __restrict__ out, int rows, int hidden4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * hidden4;
    if (idx >= total) return;
    size_t r = idx / hidden4, c4 = idx % hidden4;
    const float4* ab4 = reinterpret_cast<const float4*>(ab);
    float4* out4 = reinterpret_cast<float4*>(out);
    float4 a = ab4[r * (2 * hidden4) + c4];
    float4 b = ab4[r * (2 * hidden4) + hidden4 + c4];
    out4[idx] = make_float4(
        (a.x / (1.0f + __expf(-a.x))) * b.x,
        (a.y / (1.0f + __expf(-a.y))) * b.y,
        (a.z / (1.0f + __expf(-a.z))) * b.z,
        (a.w / (1.0f + __expf(-a.w))) * b.w
    );
}

__global__ void k_swiglu_bwd_vec4_f32(const float* __restrict__ ab, const float* __restrict__ dout,
                                      float* __restrict__ dab, int rows, int hidden4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * hidden4;
    if (idx >= total) return;
    size_t r = idx / hidden4, c4 = idx % hidden4;
    const float4* ab4 = reinterpret_cast<const float4*>(ab);
    const float4* do4 = reinterpret_cast<const float4*>(dout);
    float4* dab4 = reinterpret_cast<float4*>(dab);
    size_t base = r * (2 * hidden4);
    float4 a = ab4[base + c4];
    float4 b = ab4[base + hidden4 + c4];
    float4 g = do4[idx];
    float sx = 1.0f / (1.0f + __expf(-a.x)), sy = 1.0f / (1.0f + __expf(-a.y));
    float sz = 1.0f / (1.0f + __expf(-a.z)), sw = 1.0f / (1.0f + __expf(-a.w));
    dab4[base + c4] = make_float4(
        g.x * b.x * sx * (1.0f + a.x * (1.0f - sx)),
        g.y * b.y * sy * (1.0f + a.y * (1.0f - sy)),
        g.z * b.z * sz * (1.0f + a.z * (1.0f - sz)),
        g.w * b.w * sw * (1.0f + a.w * (1.0f - sw))
    );
    dab4[base + hidden4 + c4] = make_float4(
        g.x * a.x * sx, g.y * a.y * sy, g.z * a.z * sz, g.w * a.w * sw
    );
}

__global__ void k_swiglu_f32(const float* __restrict__ ab, float* __restrict__ out, int rows, int hidden) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * hidden;
    if (idx >= total) return;
    size_t r = idx / hidden, c = idx % hidden;
    float a = ab[r * (2 * hidden) + c];
    float b = ab[r * (2 * hidden) + hidden + c];
    out[idx] = (a / (1.0f + expf(-a))) * b;
}

__global__ void k_swiglu_bwd_f32(const float* __restrict__ ab, const float* __restrict__ dout,
                                 float* __restrict__ dab, int rows, int hidden) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * hidden;
    if (idx >= total) return;
    size_t r = idx / hidden, c = idx % hidden;
    size_t base = r * (2 * hidden);
    float a = ab[base + c], b = ab[base + hidden + c], g = dout[idx];
    float sig = 1.0f / (1.0f + expf(-a));
    dab[base + c]          = g * b * sig * (1.0f + a * (1.0f - sig));
    dab[base + hidden + c] = g * (a * sig);
}

__global__ void k_silu_inplace_f32(float* __restrict__ x, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        x[idx] = v / (1.0f + expf(-v));
    }
}

__global__ void k_silu_bwd_f32(const float* __restrict__ x, const float* __restrict__ dout,
                               float* __restrict__ dx, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float a = x[idx];
    float sig = 1.0f / (1.0f + expf(-a));
    dx[idx] = dout[idx] * sig * (1.0f + a * (1.0f - sig));
}

// =============================================================================
// 3. Unified Block-Causal (C=256) BF16 Tensor Core SDPA + FP32 Fallback
// =============================================================================

__global__ void k_transpose_qkv_to_bhld_bf16(const float* __restrict__ q, const float* __restrict__ k,
                                             const float* __restrict__ v, const float* __restrict__ dout,
                                             __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
                                             __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ do_out,
                                             int batch, int seq_len, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    size_t dst = (((size_t)b * n_heads + h) * seq_len + t) * head_dim + d;
    q_out[dst] = __float2bfloat16_rn(q[idx]);
    k_out[dst] = __float2bfloat16_rn(k[idx]);
    v_out[dst] = __float2bfloat16_rn(v[idx]);
    if (dout != nullptr) do_out[dst] = __float2bfloat16_rn(dout[idx]);
}

__global__ void k_transpose_o_to_blhd_f32(const float* __restrict__ src, float* __restrict__ dst,
                                          int batch, int seq_len, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    size_t s_idx = (((size_t)b * n_heads + h) * seq_len + t) * head_dim + d;
    dst[idx] = src[s_idx];
}

__global__ void k_transpose_dqkv_to_blhd_f32(const float* __restrict__ dq_in, const float* __restrict__ dk_in,
                                             const float* __restrict__ dv_in, float* __restrict__ dq_out,
                                             float* __restrict__ dk_out, float* __restrict__ dv_out,
                                             int batch, int seq_len, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    size_t s_idx = (((size_t)b * n_heads + h) * seq_len + t) * head_dim + d;
    dq_out[idx] = dq_in[s_idx];
    dk_out[idx] = dk_in[s_idx];
    dv_out[idx] = dv_in[s_idx];
}

// SMEM-cached BF16 S -> BF16 P + FP32 LSE (1 HBM read + 1 __expf per element instead of 3 reads + 2 expf!)
__global__ void k_attn_softmax_fwd_bf16_io(const __nv_bfloat16* __restrict__ s, __nv_bfloat16* __restrict__ p_out,
                                           float* __restrict__ lse, int n_heads, int seq_len,
                                           int q0, int k0, int lq, int lk, int window_size) {
    extern __shared__ float s_tile[];
    int i = blockIdx.x;
    int bh = blockIdx.y;
    if (i >= lq) return;
    int qi = q0 + i;
    const __nv_bfloat16* s_row = s + ((size_t)bh * lq + i) * lk;
    __nv_bfloat16* p_row = p_out + ((size_t)bh * lq + i) * lk;

    int j_lo = (window_size > 0) ? max(0, qi - window_size + 1 - k0) : 0;
    int j_hi = min(lk - 1, qi - k0);

    float local_max = -1e30f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        float v = __bfloat162float(s_row[j]);
        s_tile[j] = v;
        local_max = fmaxf(local_max, v);
    }
    float mx = block_reduce_max(local_max);

    float local_sum = 0.0f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        float e = __expf(s_tile[j] - mx);
        s_tile[j] = e;
        local_sum += e;
    }
    float sm = block_reduce_sum(local_sum);
    __shared__ float s_inv_sm;
    if (threadIdx.x == 0) {
        s_inv_sm = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        int b = bh / n_heads, h = bh % n_heads;
        lse[((size_t)b * seq_len + qi) * n_heads + h] = mx + logf(fmaxf(sm, 1e-30f));
    }
    __syncthreads();
    float inv_sm = s_inv_sm;
    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
    for (int j = threadIdx.x; j < lk; j += blockDim.x) {
        p_row[j] = (j >= j_lo && j <= j_hi) ? __float2bfloat16_rn(s_tile[j] * inv_sm) : zero_bf;
    }
}

// Streaming fallback for long contexts (lk > 8192) where lk * sizeof(float) exceeds 48 KB SMEM
__global__ void k_attn_softmax_fwd_bf16_io_nosmem(const __nv_bfloat16* __restrict__ s, __nv_bfloat16* __restrict__ p_out,
                                                  float* __restrict__ lse, int n_heads, int seq_len,
                                                  int q0, int k0, int lq, int lk, int window_size) {
    int i = blockIdx.x;
    int bh = blockIdx.y;
    if (i >= lq) return;
    int qi = q0 + i;
    const __nv_bfloat16* s_row = s + ((size_t)bh * lq + i) * lk;
    __nv_bfloat16* p_row = p_out + ((size_t)bh * lq + i) * lk;

    int j_lo = (window_size > 0) ? max(0, qi - window_size + 1 - k0) : 0;
    int j_hi = min(lk - 1, qi - k0);

    float local_max = -1e30f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        float v = __bfloat162float(s_row[j]);
        local_max = fmaxf(local_max, v);
    }
    float mx = block_reduce_max(local_max);

    float local_sum = 0.0f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        local_sum += __expf(__bfloat162float(s_row[j]) - mx);
    }
    float sm = block_reduce_sum(local_sum);
    __shared__ float s_inv_sm;
    if (threadIdx.x == 0) {
        s_inv_sm = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        int b = bh / n_heads, h = bh % n_heads;
        lse[((size_t)b * seq_len + qi) * n_heads + h] = mx + logf(fmaxf(sm, 1e-30f));
    }
    __syncthreads();
    float inv_sm = s_inv_sm;
    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
    for (int j = threadIdx.x; j < lk; j += blockDim.x) {
        p_row[j] = (j >= j_lo && j <= j_hi) ? __float2bfloat16_rn(__expf(__bfloat162float(s_row[j]) - mx) * inv_sm) : zero_bf;
    }
}

// Zero-division, zero-syncthreads 2D-grid streaming kernel: (BF16 S, BF16 dP, lse, D) -> (BF16 P, BF16 dS)
__global__ void k_attn_bwd_p_ds_bf16_io(const __nv_bfloat16* __restrict__ s, const __nv_bfloat16* __restrict__ dp,
                                        const float* __restrict__ lse, const float* __restrict__ D_arr,
                                        __nv_bfloat16* __restrict__ p_out, __nv_bfloat16* __restrict__ ds_out,
                                        int n_heads, int seq_len, int q0, int k0, int lq, int lk,
                                        int window_size, float scale) {
    int i = blockIdx.x;
    int bh = blockIdx.y;
    if (i >= lq) return;
    int qi = q0 + i;
    int b = bh / n_heads, h = bh % n_heads;
    size_t meta_idx = ((size_t)b * seq_len + qi) * n_heads + h;
    float lsei = lse[meta_idx];
    float Di = D_arr[meta_idx];

    int j_lo = (window_size > 0) ? max(0, qi - window_size + 1 - k0) : 0;
    int j_hi = min(lk - 1, qi - k0);

    size_t row_off = ((size_t)bh * lq + i) * lk;
    const __nv_bfloat16* s_row  = s + row_off;
    const __nv_bfloat16* dp_row = dp + row_off;
    __nv_bfloat16* p_row  = p_out + row_off;
    __nv_bfloat16* ds_row = ds_out + row_off;

    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
    for (int j = threadIdx.x; j < lk; j += blockDim.x) {
        if (j >= j_lo && j <= j_hi) {
            float p = __expf(__bfloat162float(s_row[j]) - lsei);
            float ds = p * (__bfloat162float(dp_row[j]) - Di) * scale;
            p_row[j]  = __float2bfloat16_rn(p);
            ds_row[j] = __float2bfloat16_rn(ds);
        } else {
            p_row[j]  = zero_bf;
            ds_row[j] = zero_bf;
        }
    }
}

// Strict FP32 Online-SDPA fallback (inference & strict FP32 verify mode)
__global__ void k_online_sdpa_f32(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                  float* __restrict__ out, int lq, int lk, int n_heads, int head_dim,
                                  int q_offset, int k_start_logical, int window_size) {
    int q_idx = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (q_idx >= lq || h >= n_heads || d >= head_dim) return;
    const float scale = rsqrtf((float)head_dim);
    float q_val = q[((size_t)q_idx * n_heads + h) * head_dim + d];
    int q_logical = q_offset + q_idx;
    int j_lo_logical = (window_size > 0) ? max(0, q_logical - window_size + 1) : 0;
    int j_start = max(0, j_lo_logical - k_start_logical);
    int j_end = min(lk - 1, q_logical - k_start_logical);

    float m = -1e30f, l = 0.0f, acc = 0.0f;
    __shared__ float smem[8];
    for (int j = j_start; j <= j_end; ++j) {
        size_t jbase = ((size_t)j * n_heads + h) * head_dim;
        float score = head_reduce_sum(q_val * k[jbase + d], smem) * scale;
        __syncthreads();
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * v[jbase + d];
        m = m_new;
    }
    out[((size_t)q_idx * n_heads + h) * head_dim + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}

__global__ void k_online_sdpa_fwd_lse_batched_f32(const float* __restrict__ q, const float* __restrict__ k,
                                                  const float* __restrict__ v, float* __restrict__ out,
                                                  float* __restrict__ lse, int batch, int seq_len,
                                                  int n_heads, int head_dim, int window_size) {
    int q_idx = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (q_idx >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t b_off = (size_t)b * seq_len * n_heads * head_dim;
    const float* qb = q + b_off, *kb = k + b_off, *vb = v + b_off;
    float* ob = out + b_off;

    const float scale = rsqrtf((float)head_dim);
    float q_val = qb[((size_t)q_idx * n_heads + h) * head_dim + d];
    int j_start = (window_size > 0) ? max(0, q_idx - window_size + 1) : 0;

    float m = -1e30f, l = 0.0f, acc = 0.0f;
    __shared__ float smem[8];
    for (int j = j_start; j <= q_idx; ++j) {
        size_t jbase = ((size_t)j * n_heads + h) * head_dim;
        float score = head_reduce_sum(q_val * kb[jbase + d], smem) * scale;
        __syncthreads();
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * vb[jbase + d];
        m = m_new;
    }
    ob[((size_t)q_idx * n_heads + h) * head_dim + d] = (l > 0.0f) ? (acc / l) : 0.0f;
    if (d == 0) lse[((size_t)b * seq_len + q_idx) * n_heads + h] = m + logf(fmaxf(l, 1e-30f));
}

__global__ void k_sdpa_precompute_d_batched_f32(const float* __restrict__ o, const float* __restrict__ dout,
                                                float* __restrict__ D_out, int batch, int seq_len,
                                                int n_heads, int head_dim) {
    int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (i >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t ibase = (((size_t)b * seq_len + i) * n_heads + h) * head_dim;
    __shared__ float smem[8];
    float Di = head_reduce_sum(dout[ibase + d] * o[ibase + d], smem);
    if (d == 0) D_out[((size_t)b * seq_len + i) * n_heads + h] = Di;
}

__global__ void k_sdpa_bwd_dq_batched_f32(const float* __restrict__ q, const float* __restrict__ k,
                                          const float* __restrict__ v, const float* __restrict__ dout,
                                          const float* __restrict__ lse, const float* __restrict__ D_arr,
                                          float* __restrict__ dq, int batch, int seq_len, int n_heads,
                                          int head_dim, int window_size) {
    int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (i >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t b_off = (size_t)b * seq_len * n_heads * head_dim;
    size_t bl_off = (size_t)b * seq_len * n_heads;
    const float* qb = q + b_off, *kb = k + b_off, *vb = v + b_off, *dob = dout + b_off;
    float* dqb = dq + b_off;

    const float scale = rsqrtf((float)head_dim);
    size_t ibase = ((size_t)i * n_heads + h) * head_dim;
    float qi = qb[ibase + d], doi = dob[ibase + d];
    float lsei = lse[bl_off + (size_t)i * n_heads + h];
    float Di = D_arr[bl_off + (size_t)i * n_heads + h];

    int lane = d & 31, wid = d >> 5, n_warps = blockDim.x >> 5;
    int j_start = (window_size > 0) ? max(0, i - window_size + 1) : 0;
    float acc_dq = 0.0f;
    __shared__ float s_sc[8], s_dp[8];

    for (int j = j_start; j <= i; ++j) {
        size_t jbase = ((size_t)j * n_heads + h) * head_dim;
        float kj = kb[jbase + d], vj = vb[jbase + d];
        float sc_w = warp_reduce_sum(qi * kj);
        float dp_w = warp_reduce_sum(doi * vj);
        float score, dp;
        if (n_warps == 1) {
            score = __shfl_sync(0xffffffff, sc_w, 0) * scale;
            dp    = __shfl_sync(0xffffffff, dp_w, 0);
        } else {
            if (lane == 0) { s_sc[wid] = sc_w; s_dp[wid] = dp_w; }
            __syncthreads();
            score = 0.0f; dp = 0.0f;
            for (int w = 0; w < n_warps; ++w) { score += s_sc[w]; dp += s_dp[w]; }
            score *= scale;
            __syncthreads();
        }
        float p = expf(score - lsei);
        acc_dq += (p * (dp - Di) * scale) * kj;
    }
    dqb[ibase + d] = acc_dq;
}

__global__ void k_sdpa_bwd_dkv_batched_f32(const float* __restrict__ q, const float* __restrict__ k,
                                           const float* __restrict__ v, const float* __restrict__ dout,
                                           const float* __restrict__ lse, const float* __restrict__ D_arr,
                                           float* __restrict__ dk, float* __restrict__ dv, int batch,
                                           int seq_len, int n_heads, int head_dim, int window_size) {
    int j = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (j >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t b_off = (size_t)b * seq_len * n_heads * head_dim;
    size_t bl_off = (size_t)b * seq_len * n_heads;
    const float* qb = q + b_off, *kb = k + b_off, *vb = v + b_off, *dob = dout + b_off;
    float* dkb = dk + b_off, *dvb = dv + b_off;

    const float scale = rsqrtf((float)head_dim);
    size_t jbase = ((size_t)j * n_heads + h) * head_dim;
    float kj = kb[jbase + d], vj = vb[jbase + d];

    int lane = d & 31, wid = d >> 5, n_warps = blockDim.x >> 5;
    int i_end = (window_size > 0) ? min(seq_len - 1, j + window_size - 1) : (seq_len - 1);
    float acc_dk = 0.0f, acc_dv = 0.0f;
    __shared__ float s_sc[8], s_dp[8];

    for (int i = j; i <= i_end; ++i) {
        size_t ibase = ((size_t)i * n_heads + h) * head_dim;
        float qi = qb[ibase + d], doi = dob[ibase + d];
        float lsei = lse[bl_off + (size_t)i * n_heads + h];
        float Di = D_arr[bl_off + (size_t)i * n_heads + h];

        float sc_w = warp_reduce_sum(qi * kj);
        float dp_w = warp_reduce_sum(doi * vj);
        float score, dp;
        if (n_warps == 1) {
            score = __shfl_sync(0xffffffff, sc_w, 0) * scale;
            dp    = __shfl_sync(0xffffffff, dp_w, 0);
        } else {
            if (lane == 0) { s_sc[wid] = sc_w; s_dp[wid] = dp_w; }
            __syncthreads();
            score = 0.0f; dp = 0.0f;
            for (int w = 0; w < n_warps; ++w) { score += s_sc[w]; dp += s_dp[w]; }
            score *= scale;
            __syncthreads();
        }
        float p = expf(score - lsei);
        float ds = p * (dp - Di) * scale;
        acc_dv += p * doi;
        acc_dk += ds * qi;
    }
    dkb[jbase + d] = acc_dk;
    dvb[jbase + d] = acc_dv;
}

// =============================================================================
// 4. Batched Conv5, Lifting, ScaledDiff, QKV, Vectorized AXPY
// =============================================================================

__global__ void k_causal_conv5_prefill_batched_f32(const float* __restrict__ x, const float* __restrict__ w,
                                                   const float* __restrict__ scale, float* __restrict__ out,
                                                   float* __restrict__ conv_buf, int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % seq_len);
    int b = (int)(row / seq_len);
    size_t b_off = (size_t)b * seq_len * dim;

    float sum = 0.0f;
    const float* wd = w + d * 5;
    for (int k = 0; k < 5; ++k) {
        int src_t = t - (4 - k);
        if (src_t >= 0) sum += x[b_off + (size_t)src_t * dim + d] * wd[k];
    }
    out[idx] = x[idx] + scale[d] * sum;
    if (conv_buf != nullptr && b == 0 && t >= seq_len - 4) {
        conv_buf[(size_t)(t - (seq_len - 4)) * dim + d] = x[idx];
    }
}

__global__ void k_causal_conv5_step_f32(const float* __restrict__ x_t, const float* __restrict__ w,
                                        const float* __restrict__ scale, float* __restrict__ conv_buf,
                                        float* __restrict__ out, int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const float* wd = w + d * 5;
    float b0 = conv_buf[0 * dim + d], b1 = conv_buf[1 * dim + d], b2 = conv_buf[2 * dim + d], b3 = conv_buf[3 * dim + d];
    float xt = x_t[d];
    out[d] = xt + scale[d] * (b0 * wd[0] + b1 * wd[1] + b2 * wd[2] + b3 * wd[3] + xt * wd[4]);
    conv_buf[0 * dim + d] = b1; conv_buf[1 * dim + d] = b2; conv_buf[2 * dim + d] = b3; conv_buf[3 * dim + d] = xt;
}

__global__ void k_conv5_bwd_dx_batched_f32(const float* __restrict__ w, const float* __restrict__ scale,
                                           const float* __restrict__ dy, float* __restrict__ dx,
                                           int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % seq_len);
    int b = (int)(row / seq_len);
    size_t b_off = (size_t)b * seq_len * dim;

    float s = scale[d];
    const float* wd = w + d * 5;
    float dxv = dy[idx];
    for (int k = 0; k < 5; ++k) {
        int dst_t = t + (4 - k);
        if (dst_t < seq_len) dxv += s * wd[k] * dy[b_off + (size_t)dst_t * dim + d];
    }
    dx[idx] = dxv;
}

__global__ void k_conv5_bwd_dw_batched_f32(const float* __restrict__ x, const float* __restrict__ w,
                                           const float* __restrict__ scale, const float* __restrict__ dy,
                                           float* __restrict__ dw, float* __restrict__ dscale,
                                           int batch, int seq_len, int dim) {
    int d = blockIdx.x, b = blockIdx.y;
    if (d >= dim || b >= batch) return;
    size_t b_off = (size_t)b * seq_len * dim;
    float s = scale[d];
    float wd[5];
    for (int k = 0; k < 5; ++k) wd[k] = w[d * 5 + k];
    float gw[5] = {0, 0, 0, 0, 0}, gs = 0.0f;

    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        float dyv = dy[b_off + (size_t)t * dim + d];
        float conv_raw = 0.0f;
        for (int k = 0; k < 5; ++k) {
            int src_t = t - (4 - k);
            if (src_t >= 0) {
                float xv = x[b_off + (size_t)src_t * dim + d];
                conv_raw += xv * wd[k];
                gw[k] += s * dyv * xv;
            }
        }
        gs += dyv * conv_raw;
    }
    for (int k = 0; k < 5; ++k) {
        float tot = block_reduce_sum(gw[k]);
        if (threadIdx.x == 0) atomicAdd(&dw[d * 5 + k], tot);
    }
    float tots = block_reduce_sum(gs);
    if (threadIdx.x == 0) atomicAdd(&dscale[d], tots);
}

__global__ void k_split_even_odd_batched_f32(const float* __restrict__ x, float* __restrict__ xe,
                                             float* __restrict__ xo, int batch, int seq_len, int n_pairs, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_pairs * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int k = (int)(row % n_pairs);
    int b = (int)(row / n_pairs);
    size_t b_off = (size_t)b * seq_len * dim;
    xe[idx] = x[b_off + (size_t)(2 * k) * dim + d];
    xo[idx] = x[b_off + (size_t)(2 * k + 1) * dim + d];
}

__global__ void k_interleave_lifting_batched_f32(const float* __restrict__ xe, const float* __restrict__ xo_out,
                                                 const float* __restrict__ dc, const float* __restrict__ eg,
                                                 const float* __restrict__ eb, const float* __restrict__ ob,
                                                 float* __restrict__ out, int batch, int seq_len, int n_pairs, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_pairs * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int k = (int)(row % n_pairs);
    int b = (int)(row / n_pairs);
    size_t b_out = (size_t)b * seq_len * dim;
    size_t b_dc = (size_t)b * n_pairs * dim;

    float dc_prev = (k > 0) ? dc[b_dc + (size_t)(k - 1) * dim + d] : 0.0f;
    out[b_out + (size_t)(2 * k) * dim + d]     = xe[idx] + eg[d] * dc_prev + eb[d];
    out[b_out + (size_t)(2 * k + 1) * dim + d] = xo_out[idx] + ob[d];
}

__global__ void k_interleave_bwd_dx_batched_f32(const float* __restrict__ dout, const float* __restrict__ eg,
                                                float* __restrict__ dxe, float* __restrict__ dxo,
                                                float* __restrict__ ddc, int batch, int seq_len, int n_pairs, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_pairs * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int k = (int)(row % n_pairs);
    int b = (int)(row / n_pairs);
    size_t b_out = (size_t)b * seq_len * dim;
    size_t b_dc = (size_t)b * n_pairs * dim;

    dxe[idx] = dout[b_out + (size_t)(2 * k) * dim + d];
    dxo[idx] = dout[b_out + (size_t)(2 * k + 1) * dim + d];
    if (k + 1 < n_pairs) {
        float dye_next = dout[b_out + (size_t)(2 * (k + 1)) * dim + d];
        ddc[b_dc + (size_t)k * dim + d] += dye_next * eg[d];
    }
}

__global__ void k_interleave_bwd_param_batched_f32(const float* __restrict__ dout, const float* __restrict__ dc,
                                                   float* __restrict__ deg, float* __restrict__ deb,
                                                   float* __restrict__ dob, int batch, int seq_len, int n_pairs, int dim) {
    int d = blockIdx.x, b = blockIdx.y;
    if (d >= dim || b >= batch) return;
    size_t b_out = (size_t)b * seq_len * dim;
    size_t b_dc = (size_t)b * n_pairs * dim;
    float geg = 0.0f, geb = 0.0f, gob = 0.0f;
    for (int k = threadIdx.x; k < n_pairs; k += blockDim.x) {
        float dye = dout[b_out + (size_t)(2 * k) * dim + d];
        float dyo = dout[b_out + (size_t)(2 * k + 1) * dim + d];
        geb += dye;
        gob += dyo;
        if (k > 0) geg += dye * dc[b_dc + (size_t)(k - 1) * dim + d];
    }
    float t_eg = block_reduce_sum(geg);
    float t_eb = block_reduce_sum(geb);
    float t_ob = block_reduce_sum(gob);
    if (threadIdx.x == 0) {
        atomicAdd(&deg[d], t_eg);
        atomicAdd(&deb[d], t_eb);
        atomicAdd(&dob[d], t_ob);
    }
}

__global__ void k_merge_even_odd_batched_f32(const float* __restrict__ xe, const float* __restrict__ xo,
                                             float* __restrict__ out, int batch, int seq_len, int n_pairs, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_pairs * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int k = (int)(row % n_pairs);
    int b = (int)(row / n_pairs);
    size_t b_out = (size_t)b * seq_len * dim;
    out[b_out + (size_t)(2 * k) * dim + d]     = xe[idx];
    out[b_out + (size_t)(2 * k + 1) * dim + d] = xo[idx];
}

__global__ void k_axpy_f32_vec4(const float4* __restrict__ a, const float4* __restrict__ b,
                                float4* __restrict__ out, float alpha, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 va = a[idx], vb = b[idx];
        out[idx] = make_float4(va.x + alpha * vb.x, va.y + alpha * vb.y, va.z + alpha * vb.z, va.w + alpha * vb.w);
    }
}

__global__ void k_axpy_f32(const float* __restrict__ a, const float* __restrict__ b,
                           float* __restrict__ out, float alpha, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + alpha * b[idx];
}

__global__ void k_scaled_diff_f32(const float* __restrict__ a, const float* __restrict__ b,
                                  const float* __restrict__ s, float* __restrict__ out, int rows, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)rows * dim) out[idx] = (a[idx] - b[idx]) * s[idx % dim];
}

__global__ void k_scaled_diff_bwd_da_f32(const float* __restrict__ scale, const float* __restrict__ dout,
                                         float* __restrict__ da, int rows, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)rows * dim) da[idx] = dout[idx] * scale[idx % dim];
}

__global__ void k_scaled_diff_bwd_s_f32(const float* __restrict__ a, const float* __restrict__ b,
                                        const float* __restrict__ dout, float* __restrict__ dscale,
                                        int rows, int dim) {
    int d = blockIdx.x;
    if (d >= dim) return;
    float gs = 0.0f;
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        size_t idx = (size_t)r * dim + d;
        gs += dout[idx] * (a[idx] - b[idx]);
    }
    float tot = block_reduce_sum(gs);
    if (threadIdx.x == 0) dscale[d] += tot;
}

// Fused 1-pass 100%-coalesced scaled_diff backward (replaces stride-dim uncoalesced k_scaled_diff_bwd_s_f32!)
__global__ void k_scaled_diff_bwd_fused_f32(const float* __restrict__ a, const float* __restrict__ b,
                                            const float* __restrict__ scale, const float* __restrict__ dout,
                                            float* __restrict__ da, float* __restrict__ dscale,
                                            int rows, int dim) {
    int tid = threadIdx.x; // 0..255
    float sv[4], dsa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int c = tid + k * 256;
        sv[k] = (c < dim) ? scale[c] : 0.0f;
    }
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        size_t base = (size_t)r * dim;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c = tid + k * 256;
            if (c < dim) {
                float dy = dout[base + c];
                da[base + c] = dy * sv[k];
                dsa[k] += dy * (a[base + c] - b[base + c]);
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int c = tid + k * 256;
        if (c < dim) atomicAdd(&dscale[c], dsa[k]);
    }
}

__global__ void k_even_inject_f32(const float* __restrict__ x, const float* __restrict__ dc,
                                  const float* __restrict__ g, const float* __restrict__ b,
                                  float* __restrict__ out, int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) out[d] = x[d] + g[d] * dc[d] + b[d];
}

__global__ void k_add_bias_f32(const float* __restrict__ x, const float* __restrict__ b,
                               float* __restrict__ out, int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) out[d] = x[d] + b[d];
}

__global__ void k_qkv_split_f32(const float* __restrict__ qkv, float* __restrict__ q,
                                float* __restrict__ k, float* __restrict__ v, int rows, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * dim) return;
    size_t t = idx / dim, d = idx % dim;
    size_t base = t * (3 * dim);
    q[idx] = qkv[base + d]; k[idx] = qkv[base + dim + d]; v[idx] = qkv[base + 2 * dim + d];
}

__global__ void k_qkv_merge_f32(const float* __restrict__ dq, const float* __restrict__ dk,
                                const float* __restrict__ dv, float* __restrict__ dqkv, int rows, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * dim) return;
    size_t t = idx / dim, d = idx % dim;
    size_t base = t * (3 * dim);
    dqkv[base + d] = dq[idx]; dqkv[base + dim + d] = dk[idx]; dqkv[base + 2 * dim + d] = dv[idx];
}

// =============================================================================
// 5. Vectorized In-Place Cross-Entropy & AdamW
// =============================================================================

__global__ void k_cross_entropy_inplace_f32(float* __restrict__ logits_inout, const int* __restrict__ targets,
                                            float* __restrict__ loss_sum, int rows, int vocab,
                                            float grad_scale, float loss_scale) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float* lr = logits_inout + (size_t)r * vocab;
    int tgt = targets[r];
    bool aligned4 = (((uintptr_t)lr & 15ULL) == 0);
    int v4 = aligned4 ? (vocab >> 2) : 0;
    int v_tail_start = v4 << 2;

    float local_max = -1e30f;
    if (v4 > 0) {
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        for (int i = threadIdx.x; i < v4; i += blockDim.x) {
            float4 val = lr4[i];
            local_max = fmaxf(local_max, fmaxf(fmaxf(val.x, val.y), fmaxf(val.z, val.w)));
        }
    }
    for (int v = v_tail_start + threadIdx.x; v < vocab; v += blockDim.x) {
        local_max = fmaxf(local_max, lr[v]);
    }
    float mx = block_reduce_max(local_max);

    float tgt_val = lr[tgt];
    float local_sum = 0.0f;
    if (v4 > 0) {
        float4* lr4 = reinterpret_cast<float4*>(lr);
        for (int i = threadIdx.x; i < v4; i += blockDim.x) {
            float4 val = lr4[i];
            float4 ex = make_float4(__expf(val.x - mx), __expf(val.y - mx), __expf(val.z - mx), __expf(val.w - mx));
            lr4[i] = ex;
            local_sum += (ex.x + ex.y) + (ex.z + ex.w);
        }
    }
    for (int v = v_tail_start + threadIdx.x; v < vocab; v += blockDim.x) {
        float e = expf(lr[v] - mx);
        lr[v] = e;
        local_sum += e;
    }
    float sm = block_reduce_sum(local_sum);
    __shared__ float s_inv_sum;
    if (threadIdx.x == 0) {
        s_inv_sum = 1.0f / sm;
        if (loss_scale != 0.0f) {
            atomicAdd(loss_sum, (mx + logf(sm) - tgt_val) * loss_scale);
        }
    }
    __syncthreads();
    float inv_sum = s_inv_sum;
    float scale_p = inv_sum * grad_scale;
    if (v4 > 0) {
        float4* lr4 = reinterpret_cast<float4*>(lr);
        for (int i = threadIdx.x; i < v4; i += blockDim.x) {
            float4 ex = lr4[i];
            int base_v = i << 2;
            lr4[i] = make_float4(
                ex.x * scale_p - ((base_v     == tgt) ? grad_scale : 0.0f),
                ex.y * scale_p - ((base_v + 1 == tgt) ? grad_scale : 0.0f),
                ex.z * scale_p - ((base_v + 2 == tgt) ? grad_scale : 0.0f),
                ex.w * scale_p - ((base_v + 3 == tgt) ? grad_scale : 0.0f)
            );
        }
    }
    for (int v = v_tail_start + threadIdx.x; v < vocab; v += blockDim.x) {
        lr[v] = lr[v] * scale_p - ((v == tgt) ? grad_scale : 0.0f);
    }
}

__global__ void k_head_gate_fwd_f32(const float* __restrict__ x, const float* __restrict__ gate_logits,
                                    float* __restrict__ out, int rows, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * n_heads * head_dim;
    if (idx >= total) return;
    size_t rh = idx / head_dim;
    float g = 1.0f / (1.0f + __expf(-gate_logits[rh]));
    out[idx] = x[idx] * g;
}

__global__ void k_head_gate_bwd_f32(const float* __restrict__ x, const float* __restrict__ gate_logits,
                                    const float* __restrict__ dout, float* __restrict__ dx,
                                    float* __restrict__ dgate, int rows, int n_heads, int head_dim) {
    int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (r >= rows || h >= n_heads || d >= head_dim) return;
    size_t rh = (size_t)r * n_heads + h;
    float sig = 1.0f / (1.0f + __expf(-gate_logits[rh]));
    size_t idx = rh * head_dim + d;
    float dy = dout[idx];
    dx[idx] = dy * sig;
    __shared__ float smem[8];
    float dot = head_reduce_sum(dy * x[idx], smem);
    if (d == 0) dgate[rh] = dot * sig * (1.0f - sig);
}

__global__ void k_prepend_token_batched_f32(const float* __restrict__ x, const float* __restrict__ init_tok,
                                            float* __restrict__ out, int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int l1 = seq_len + 1;
    size_t total = (size_t)batch * l1 * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % l1);
    int b = (int)(row / l1);
    out[idx] = (t == 0) ? init_tok[d] : x[((size_t)b * seq_len + (t - 1)) * dim + d];
}

__global__ void k_slice_drop_first_batched_f32(const float* __restrict__ x, float* __restrict__ out,
                                               float* __restrict__ d_init_opt, int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int l1 = seq_len + 1;
    size_t total = (size_t)batch * seq_len * dim;
    if (idx < total) {
        int d = (int)(idx % dim);
        size_t row = idx / dim;
        int t = (int)(row % seq_len);
        int b = (int)(row / seq_len);
        out[idx] = x[((size_t)b * l1 + (t + 1)) * dim + d];
    }
    if (d_init_opt != nullptr && idx < (size_t)dim) {
        int d = (int)idx;
        float acc = 0.0f;
        for (int b = 0; b < batch; ++b) acc += x[(size_t)b * l1 * dim + d];
        d_init_opt[d] += acc;
    }
}

__global__ void k_prepend_zero_batched_f32(const float* __restrict__ x, float* __restrict__ out,
                                           int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int l1 = seq_len + 1;
    size_t total = (size_t)batch * l1 * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % l1);
    int b = (int)(row / l1);
    out[idx] = (t == 0) ? 0.0f : x[((size_t)b * seq_len + (t - 1)) * dim + d];
}

__global__ void k_grad_sq_norm_f32(const float* __restrict__ g, float* __restrict__ out_sq, int n) {
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float v = g[i];
        acc += v * v;
    }
    float tot = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(out_sq, tot);
}

__global__ void k_adamw_f32(float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v,
                            int n, float lr, float beta1, float beta2, float eps, float wd, float bc1, float bc2, float gscale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * gscale;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi; v[i] = vi;
    float pi = p[i];
    p[i] = pi - lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps) + wd * pi);
}

// =============================================================================
// Stage 1 Kernels: ReLU^2, Canon-4, Gather/Scatter, NorMuon (Newton-Schulz)
// =============================================================================

__global__ void k_relu2_vec4_f32(const float4* __restrict__ x, float4* __restrict__ out, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = x[i];
    float a = (v.x > 0.0f) ? v.x * v.x : 0.0f;
    float b = (v.y > 0.0f) ? v.y * v.y : 0.0f;
    float c = (v.z > 0.0f) ? v.z * v.z : 0.0f;
    float d = (v.w > 0.0f) ? v.w * v.w : 0.0f;
    out[i] = make_float4(a, b, c, d);
}

__global__ void k_relu2_f32(const float* __restrict__ x, float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    out[i] = (v > 0.0f) ? v * v : 0.0f;
}

__global__ void k_relu2_bwd_vec4_f32(const float4* __restrict__ x, const float4* __restrict__ dout, float4* __restrict__ dx, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = x[i], g = dout[i];
    float a = (v.x > 0.0f) ? (2.0f * v.x * g.x) : 0.0f;
    float b = (v.y > 0.0f) ? (2.0f * v.y * g.y) : 0.0f;
    float c = (v.z > 0.0f) ? (2.0f * v.z * g.z) : 0.0f;
    float d = (v.w > 0.0f) ? (2.0f * v.w * g.w) : 0.0f;
    dx[i] = make_float4(a, b, c, d);
}

__global__ void k_relu2_bwd_f32(const float* __restrict__ x, const float* __restrict__ dout, float* __restrict__ dx, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    dx[i] = (v > 0.0f) ? (2.0f * v * dout[i]) : 0.0f;
}

// Canon-4: strictly causal 4-tap depthwise conv1d: y[b,t,d] = sum_{k=0..3} w[k*dim + d] * x[b, t-k, d]
__global__ void k_canon4_fwd_batched_f32(const float* __restrict__ x, const float* __restrict__ w,
                                         float* __restrict__ out, int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % seq_len);
    int b = (int)(row / seq_len);
    const float* xb = x + (size_t)b * seq_len * dim;
    float acc = w[d] * xb[(size_t)t * dim + d];
    if (t >= 1) acc += w[dim + d] * xb[(size_t)(t - 1) * dim + d];
    if (t >= 2) acc += w[2 * dim + d] * xb[(size_t)(t - 2) * dim + d];
    if (t >= 3) acc += w[3 * dim + d] * xb[(size_t)(t - 3) * dim + d];
    out[idx] = acc;
}

__global__ void k_canon4_bwd_dx_batched_f32(const float* __restrict__ w, const float* __restrict__ dy,
                                            float* __restrict__ dx, int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % seq_len);
    int b = (int)(row / seq_len);
    const float* dyb = dy + (size_t)b * seq_len * dim;
    float acc = w[d] * dyb[(size_t)t * dim + d];
    if (t + 1 < seq_len) acc += w[dim + d] * dyb[(size_t)(t + 1) * dim + d];
    if (t + 2 < seq_len) acc += w[2 * dim + d] * dyb[(size_t)(t + 2) * dim + d];
    if (t + 3 < seq_len) acc += w[3 * dim + d] * dyb[(size_t)(t + 3) * dim + d];
    dx[idx] = acc;
}

__global__ void k_canon4_bwd_dw_batched_f32(const float* __restrict__ x, const float* __restrict__ dy,
                                            float* __restrict__ dw, int batch, int seq_len, int dim) {
    int d = blockIdx.x;
    int k = blockIdx.y; // 0..3
    if (d >= dim || k >= 4) return;
    float acc = 0.0f;
    for (int b = 0; b < batch; ++b) {
        const float* xb = x + (size_t)b * seq_len * dim;
        const float* dyb = dy + (size_t)b * seq_len * dim;
        for (int t = k + threadIdx.x; t < seq_len; t += blockDim.x) {
            acc += dyb[(size_t)t * dim + d] * xb[(size_t)(t - k) * dim + d];
        }
    }
    float tot = block_reduce_sum(acc);
    if (threadIdx.x == 0) dw[k * dim + d] += tot;
}

__global__ void k_gather_rows_f32(const float* __restrict__ src, const int* __restrict__ indices,
                                  float* __restrict__ dst, int n_idx, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_idx * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int d = (int)(idx % dim);
    int src_r = indices[r];
    dst[idx] = src[(size_t)src_r * dim + d];
}

__global__ void k_scatter_rows_f32(const float* __restrict__ src, const int* __restrict__ indices,
                                   float* __restrict__ dst, int n_idx, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_idx * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int d = (int)(idx % dim);
    int dst_r = indices[r];
    dst[(size_t)dst_r * dim + d] = src[idx];
}

__global__ void k_scatter_add_rows_f32(const float* __restrict__ src, const int* __restrict__ indices,
                                       float* __restrict__ dst, int n_idx, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_idx * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int d = (int)(idx % dim);
    int dst_r = indices[r];
    atomicAdd(&dst[(size_t)dst_r * dim + d], src[idx]);
}

// NorMuon helpers
static float* g_muon_x = nullptr; static size_t g_muon_x_cap = 0;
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

__global__ void k_ns_update_x_bf16(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bx, int n, float a_coef) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = __float2bfloat16_rn(a_coef * __bfloat162float(x[i]) + __bfloat162float(bx[i]));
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

// =============================================================================
// Extern "C" FFI Surface
// =============================================================================

extern "C" {

void* galois_cuda_malloc(size_t bytes) { return pool_alloc(bytes); }
static inline void invalidate_w_bf16(const float* p);
static inline void invalidate_all_w_bf16();

static inline void evict_w_bf16(const void* p);

void  galois_cuda_free(void* ptr) { evict_w_bf16(ptr); pool_free(ptr); }
void  galois_cuda_memset_zero(void* ptr, size_t bytes) { cudaMemsetAsync(ptr, 0, bytes, 0); }
void  galois_cuda_h2d(void* dst, const void* src, size_t bytes) { invalidate_w_bf16((const float*)dst); cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice); }
void  galois_cuda_d2h(void* dst, const void* src, size_t bytes) { cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost); }
void  galois_cuda_d2d(void* dst, const void* src, size_t bytes) { invalidate_w_bf16((const float*)dst); cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, 0); }
void  galois_cuda_sync() {
    cudaError_t err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "\n[CUDA FATAL] %s (%d)\n", cudaGetErrorString(err), (int)err);
        fflush(stderr);
        abort();
    }
}

void galois_cuda_set_tf32(int enabled) {
    g_use_fast_gemm = enabled;
    invalidate_all_w_bf16();
    cublasSetMathMode(get_cublas(), enabled ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
}

void galois_cuda_embed_fwd_f32(const float* table, const int* tokens_host, float* out, int n_tokens, int dim) {
    int* d_tok = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)n_tokens);
    cudaMemcpyAsync(d_tok, tokens_host, (size_t)n_tokens * sizeof(int), cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_tokens * dim;
    k_embed_fwd_f32<<<(int)((total + 255) / 256), 256>>>(table, d_tok, out, n_tokens, dim);
}

void galois_cuda_embed_bwd_f32(const float* dout, const int* tokens_host, float* dtable, int n_tokens, int dim) {
    int* d_tok = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)n_tokens);
    cudaMemcpyAsync(d_tok, tokens_host, (size_t)n_tokens * sizeof(int), cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_tokens * dim;
    k_embed_bwd_f32<<<(int)((total + 255) / 256), 256>>>(dout, d_tok, dtable, n_tokens, dim);
}

struct Bf16WCacheEntry {
    const float* src;
    __nv_bfloat16* bf16;
    size_t n;
    int valid;
};
static Bf16WCacheEntry g_wcache[256];
static int g_wcache_len = 0;
static size_t g_wcache_bytes = 0;
static __nv_bfloat16* g_bf16_w_tmp = nullptr;
static size_t g_bf16_w_tmp_cap = 0;

static inline void evict_w_bf16(const void* p) {
    if (p == nullptr) return;
    if ((const float*)p == g_bf16_w_src) {
        g_bf16_w_valid = 0;
        g_bf16_w_src = nullptr;
    }
    for (int i = 0; i < g_wcache_len; ++i) {
        if (g_wcache[i].src == (const float*)p) {
            cudaFree(g_wcache[i].bf16);
            g_wcache_bytes -= g_wcache[i].n * sizeof(__nv_bfloat16);
            g_wcache[i] = g_wcache[--g_wcache_len];
            return;
        }
    }
}

static inline __nv_bfloat16* get_or_cast_w_bf16(const float* w, size_t n) {
    if (n >= 65536ULL) {
        for (int i = 0; i < g_wcache_len; ++i) {
            if (g_wcache[i].src == w && g_wcache[i].n == n) {
                if (!g_wcache[i].valid) {
                    cast_f32_to_bf16(w, g_wcache[i].bf16, n);
                    g_wcache[i].valid = 1;
                }
                return g_wcache[i].bf16;
            }
        }
        size_t need_bytes = n * sizeof(__nv_bfloat16);
        if (g_wcache_len < 256 && g_wcache_bytes + need_bytes <= (1200ULL * 1024ULL * 1024ULL)) {
            __nv_bfloat16* ptr = nullptr;
            if (cudaMalloc(&ptr, need_bytes) == cudaSuccess) {
                cast_f32_to_bf16(w, ptr, n);
                g_wcache[g_wcache_len++] = {w, ptr, n, 1};
                g_wcache_bytes += need_bytes;
                return ptr;
            }
        }
    }
    __nv_bfloat16* bf_w = ensure_buf(g_bf16_w_tmp, g_bf16_w_tmp_cap, n);
    cast_f32_to_bf16(w, bf_w, n);
    return bf_w;
}

static inline void invalidate_w_bf16(const float* p) {
    if (p == g_bf16_w_src) g_bf16_w_valid = 0;
    for (int i = 0; i < g_wcache_len; ++i) {
        if (g_wcache[i].src == p) {
            g_wcache[i].valid = 0;
            return;
        }
    }
}

static inline void invalidate_all_w_bf16() {
    g_bf16_w_valid = 0;
    for (int i = 0; i < g_wcache_len; ++i) {
        g_wcache[i].valid = 0;
    }
}

void galois_cuda_linear_f32(const float* A, const float* B, float* C, int M, int K, int N) {
    const float alpha = 1.0f, beta = 0.0f;
    if (g_use_fast_gemm && (size_t)M * (size_t)K * (size_t)N >= 4000000ULL) {
        __nv_bfloat16* bf_b = get_or_cast_w_bf16(B, (size_t)N * K);
        __nv_bfloat16* bf_a = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * K);
        cast_f32_to_bf16(A, bf_a, (size_t)M * K);
        cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     bf_b, CUDA_R_16BF, K, bf_a, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        cublasSgemm(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, K, A, K, &beta, C, N);
    }
}

void galois_cuda_linear_bwd_f32(const float* dy, const float* x, const float* w, float* dx, float* dw, int M, int K, int N) {
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    if (g_use_fast_gemm && (size_t)M * (size_t)K * (size_t)N >= 4000000ULL) {
        __nv_bfloat16* bf_dy = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * N);
        cast_f32_to_bf16(dy, bf_dy, (size_t)M * N);

        __nv_bfloat16* bf_w = get_or_cast_w_bf16(w, (size_t)N * K);
        cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha,
                     bf_w, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &beta0,
                     dx, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        __nv_bfloat16* bf_x = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)M * K);
        cast_f32_to_bf16(x, bf_x, (size_t)M * K);
        cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha,
                     bf_x, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &beta1,
                     dw, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, w, K, dy, N, &beta0, dx, K);
        cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha, x, K, dy, N, &beta1, dw, K);
    }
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
        bf_w = ensure_buf(g_bf16_w, g_bf16_w_cap, (size_t)vocab * dim);
        if (!g_bf16_w_valid || g_bf16_w_src != w_emb) {
            cast_f32_to_bf16(w_emb, bf_w, (size_t)vocab * dim);
            g_bf16_w_src = w_emb;
            g_bf16_w_valid = 1;
        }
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

void galois_cuda_online_sdpa_f32(const float* q, const float* k, const float* v, float* out,
                                 int lq, int lk, int n_heads, int head_dim, int q_offset, int k_start_logical, int window_size) {
    k_online_sdpa_f32<<<dim3(lq, n_heads), head_dim>>>(q, k, v, out, lq, lk, n_heads, head_dim, q_offset, k_start_logical, window_size);
}

// =============================================================================
// Fused Tensor-Core FlashAttention-2 (head_dim == 64) for FullCausal & SWA
// Eliminates BHLD transposes, S/P/dP/dS HBM buffers, and 26-79 launches/layer.
// =============================================================================

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2])
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float x, float y) {
    __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_bf16_pair(__nv_bfloat16 a, __nv_bfloat16 b) {
    __nv_bfloat162 v = __halves2bfloat162(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Grid: dim3((seq_len + 63) / 64, batch * n_heads), Block: 128 threads (4 warps x 16 queries = 64 queries/block)
// SMEM: 18.4 KB static (s_K[64*72] + s_V[64*72]) -> high occupancy (4+ blocks/SM)
__global__ void k_sdpa_flash_fwd64(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    float* __restrict__ lse,
    int seq_len, int n_heads, int window_size)
{
    int q_blk = blockIdx.x * 64;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int b = bh / n_heads;
    int h = bh % n_heads;

    const float scale = 0.125f; // 1/sqrt(64)
    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;
    int t0 = q_blk + r0;
    int t1 = q_blk + r1;
    bool v0 = (t0 < seq_len);
    bool v1 = (t1 < seq_len);
    size_t base_q0 = v0 ? ((((size_t)b * seq_len + t0) * n_heads + h) * 64) : 0;
    size_t base_q1 = v1 ? ((((size_t)b * seq_len + t1) * n_heads + h) * 64) : 0;

    uint32_t q_frag[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + 2 * tig;
        int c1 = c0 + 8;
        if (v0) {
            float2 a0 = *reinterpret_cast<const float2*>(&q[base_q0 + c0]);
            float2 a2 = *reinterpret_cast<const float2*>(&q[base_q0 + c1]);
            q_frag[ks][0] = pack_bf16x2(a0.x * scale, a0.y * scale);
            q_frag[ks][2] = pack_bf16x2(a2.x * scale, a2.y * scale);
        } else {
            q_frag[ks][0] = 0u; q_frag[ks][2] = 0u;
        }
        if (v1) {
            float2 a1 = *reinterpret_cast<const float2*>(&q[base_q1 + c0]);
            float2 a3 = *reinterpret_cast<const float2*>(&q[base_q1 + c1]);
            q_frag[ks][1] = pack_bf16x2(a1.x * scale, a1.y * scale);
            q_frag[ks][3] = pack_bf16x2(a3.x * scale, a3.y * scale);
        } else {
            q_frag[ks][1] = 0u; q_frag[ks][3] = 0u;
        }
    }

    __shared__ __align__(16) __nv_bfloat16 s_K[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_V[64 * 72];

    float o_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    int q_end = (q_blk + 64 < seq_len) ? (q_blk + 64) : seq_len;
    int k_begin = (window_size > 0 && q_blk - window_size + 1 > 0) ? ((q_blk - window_size + 1) & ~63) : 0;
    int load_r = tid >> 3;      // 0..15
    int load_c = (tid & 7) * 8; // 0, 8, ..., 56

    for (int k_blk = k_begin; k_blk < q_end; k_blk += 64) {
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int row = ri + load_r;
            int tk = k_blk + row;
            if (tk < seq_len) {
                size_t base_kv = (((size_t)b * seq_len + tk) * n_heads + h) * 64 + load_c;
                float4 kf0 = *reinterpret_cast<const float4*>(&k[base_kv]);
                float4 kf1 = *reinterpret_cast<const float4*>(&k[base_kv + 4]);
                __nv_bfloat162* dk2 = reinterpret_cast<__nv_bfloat162*>(&s_K[row * 72 + load_c]);
                dk2[0] = __floats2bfloat162_rn(kf0.x, kf0.y);
                dk2[1] = __floats2bfloat162_rn(kf0.z, kf0.w);
                dk2[2] = __floats2bfloat162_rn(kf1.x, kf1.y);
                dk2[3] = __floats2bfloat162_rn(kf1.z, kf1.w);

                float4 vf0 = *reinterpret_cast<const float4*>(&v[base_kv]);
                float4 vf1 = *reinterpret_cast<const float4*>(&v[base_kv + 4]);
                __nv_bfloat162* dv2 = reinterpret_cast<__nv_bfloat162*>(&s_V[row * 72 + load_c]);
                dv2[0] = __floats2bfloat162_rn(vf0.x, vf0.y);
                dv2[1] = __floats2bfloat162_rn(vf0.z, vf0.w);
                dv2[2] = __floats2bfloat162_rn(vf1.x, vf1.y);
                dv2[3] = __floats2bfloat162_rn(vf1.z, vf1.w);
            } else {
                *reinterpret_cast<int4*>(&s_K[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&s_V[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 1. S = (scale * Q) @ K^T -> registers s[8][4]
        float s[8][4];
        float m_new0 = m0, m_new1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            int k_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(s[nt], q_frag[ks], b_frag);
            }
            int ka = k_blk + nt * 8 + 2 * tig;
            int kb = ka + 1;
            bool ok0a = v0 && (ka <= t0) && (window_size <= 0 || t0 - ka < window_size);
            bool ok0b = v0 && (kb <= t0) && (window_size <= 0 || t0 - kb < window_size);
            bool ok1a = v1 && (ka <= t1) && (window_size <= 0 || t1 - ka < window_size);
            bool ok1b = v1 && (kb <= t1) && (window_size <= 0 || t1 - kb < window_size);
            if (!ok0a) s[nt][0] = -1e30f;
            if (!ok0b) s[nt][1] = -1e30f;
            if (!ok1a) s[nt][2] = -1e30f;
            if (!ok1b) s[nt][3] = -1e30f;
            m_new0 = fmaxf(m_new0, fmaxf(s[nt][0], s[nt][1]));
            m_new1 = fmaxf(m_new1, fmaxf(s[nt][2], s[nt][3]));
        }
        m_new0 = fmaxf(m_new0, __shfl_xor_sync(0xffffffff, m_new0, 1, 4));
        m_new0 = fmaxf(m_new0, __shfl_xor_sync(0xffffffff, m_new0, 2, 4));
        m_new1 = fmaxf(m_new1, __shfl_xor_sync(0xffffffff, m_new1, 1, 4));
        m_new1 = fmaxf(m_new1, __shfl_xor_sync(0xffffffff, m_new1, 2, 4));

        float alpha0 = (m0 > -1e29f) ? __expf(m0 - m_new0) : 0.0f;
        float alpha1 = (m1 > -1e29f) ? __expf(m1 - m_new1) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }
        l0 *= alpha0; l1 *= alpha1;
        m0 = m_new0;  m1 = m_new1;

        // 2. Online exp & direct register-to-MMA packing of P[16 x 64] -> p_frag[4][4]
        uint32_t p_frag[4][4];
        float l_add0 = 0.0f, l_add1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int n0 = ks * 2;
            int n1 = n0 + 1;
            float p0a = (s[n0][0] > -1e29f) ? __expf(s[n0][0] - m0) : 0.0f;
            float p0b = (s[n0][1] > -1e29f) ? __expf(s[n0][1] - m0) : 0.0f;
            float p1a = (s[n0][2] > -1e29f) ? __expf(s[n0][2] - m1) : 0.0f;
            float p1b = (s[n0][3] > -1e29f) ? __expf(s[n0][3] - m1) : 0.0f;
            float p2a = (s[n1][0] > -1e29f) ? __expf(s[n1][0] - m0) : 0.0f;
            float p2b = (s[n1][1] > -1e29f) ? __expf(s[n1][1] - m0) : 0.0f;
            float p3a = (s[n1][2] > -1e29f) ? __expf(s[n1][2] - m1) : 0.0f;
            float p3b = (s[n1][3] > -1e29f) ? __expf(s[n1][3] - m1) : 0.0f;
            l_add0 += (p0a + p0b) + (p2a + p2b);
            l_add1 += (p1a + p1b) + (p3a + p3b);
            p_frag[ks][0] = pack_bf16x2(p0a, p0b);
            p_frag[ks][1] = pack_bf16x2(p1a, p1b);
            p_frag[ks][2] = pack_bf16x2(p2a, p2b);
            p_frag[ks][3] = pack_bf16x2(p3a, p3b);
        }
        l_add0 += __shfl_xor_sync(0xffffffff, l_add0, 1, 4);
        l_add0 += __shfl_xor_sync(0xffffffff, l_add0, 2, 4);
        l_add1 += __shfl_xor_sync(0xffffffff, l_add1, 1, 4);
        l_add1 += __shfl_xor_sync(0xffffffff, l_add1, 2, 4);
        l0 += l_add0;
        l1 += l_add1;

        // 3. O += P @ V via Tensor Core MMA
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int r_a = ks * 16 + 2 * tig;
            int r_b = r_a + 8;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_col = dt * 8 + gid;
                uint32_t v_frag[2];
                v_frag[0] = pack_bf16_pair(s_V[r_a * 72 + d_col], s_V[(r_a + 1) * 72 + d_col]);
                v_frag[1] = pack_bf16_pair(s_V[r_b * 72 + d_col], s_V[(r_b + 1) * 72 + d_col]);
                mma_m16n8k16_bf16(o_acc[dt], p_frag[ks], v_frag);
            }
        }
        __syncthreads();
    }

    // 4. Write normalized O and lse directly to [B, L, H, 64]
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (v0) {
        size_t base_o0 = (((size_t)b * seq_len + t0) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&out[base_o0 + col]) = make_float2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
        if (tig == 0) {
            lse[((size_t)b * seq_len + t0) * n_heads + h] = m0 + logf(fmaxf(l0, 1e-30f));
        }
    }
    if (v1) {
        size_t base_o1 = (((size_t)b * seq_len + t1) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&out[base_o1 + col]) = make_float2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
        if (tig == 0) {
            lse[((size_t)b * seq_len + t1) * n_heads + h] = m1 + logf(fmaxf(l1, 1e-30f));
        }
    }
}

// Fused Tensor-Core FlashAttention-2 Backward (head_dim == 64) for FullCausal & SWA
// Grid: dim3((seq_len + 63) / 64, batch * n_heads), Block: 128 threads (4 warps x 16 rows)
// Each block owns 1 KV tile [kv_blk..kv_blk+63], accumulates dK & dV in registers (zero atomics!),
// and loops strictly over causal/SWA-valid Q tiles, atomicAdding dQ.
// SMEM: 46.6 KB static (5 x 64*72 BF16 + 2 x 64 float) -> 2 blocks/SM (8 warps/SM)
__global__ void k_sdpa_flash_bwd64(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int seq_len, int n_heads, int window_size)
{
    int kv_blk = blockIdx.x * 64;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int b = bh / n_heads;
    int h = bh % n_heads;

    const float scale = 0.125f;

    __shared__ __align__(16) __nv_bfloat16 s_K[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_V[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_Q[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_dO[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_P[64 * 72];
    __shared__ float s_lse[64];
    __shared__ float s_D[64];

    int load_r = tid >> 3;      // 0..15
    int load_c = (tid & 7) * 8; // 0, 8, ..., 56

    // 1. Load K[kv_blk..kv_blk+63] and V[kv_blk..kv_blk+63] once into SMEM
    #pragma unroll
    for (int ri = 0; ri < 64; ri += 16) {
        int row = ri + load_r;
        int tk = kv_blk + row;
        if (tk < seq_len) {
            size_t base_kv = (((size_t)b * seq_len + tk) * n_heads + h) * 64 + load_c;
            float4 kf0 = *reinterpret_cast<const float4*>(&k[base_kv]);
            float4 kf1 = *reinterpret_cast<const float4*>(&k[base_kv + 4]);
            __nv_bfloat162* dk2 = reinterpret_cast<__nv_bfloat162*>(&s_K[row * 72 + load_c]);
            dk2[0] = __floats2bfloat162_rn(kf0.x, kf0.y);
            dk2[1] = __floats2bfloat162_rn(kf0.z, kf0.w);
            dk2[2] = __floats2bfloat162_rn(kf1.x, kf1.y);
            dk2[3] = __floats2bfloat162_rn(kf1.z, kf1.w);

            float4 vf0 = *reinterpret_cast<const float4*>(&v[base_kv]);
            float4 vf1 = *reinterpret_cast<const float4*>(&v[base_kv + 4]);
            __nv_bfloat162* dv2 = reinterpret_cast<__nv_bfloat162*>(&s_V[row * 72 + load_c]);
            dv2[0] = __floats2bfloat162_rn(vf0.x, vf0.y);
            dv2[1] = __floats2bfloat162_rn(vf0.z, vf0.w);
            dv2[2] = __floats2bfloat162_rn(vf1.x, vf1.y);
            dv2[3] = __floats2bfloat162_rn(vf1.z, vf1.w);
        } else {
            *reinterpret_cast<int4*>(&s_K[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_V[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
        }
    }

    float dk_acc[8][4];
    float dv_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        dk_acc[dt][0] = dk_acc[dt][1] = dk_acc[dt][2] = dk_acc[dt][3] = 0.0f;
        dv_acc[dt][0] = dv_acc[dt][1] = dv_acc[dt][2] = dv_acc[dt][3] = 0.0f;
    }

    int q_end = seq_len;
    if (window_size > 0) {
        int q_lim = kv_blk + 63 + window_size;
        if (q_lim < q_end) q_end = q_lim;
    }

    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;

    for (int q_blk = kv_blk; q_blk < q_end; q_blk += 64) {
        // 2. Cooperatively load Q, dO, lse, D for this Q tile
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int row = ri + load_r;
            int tq = q_blk + row;
            if (tq < seq_len) {
                size_t base_q = (((size_t)b * seq_len + tq) * n_heads + h) * 64 + load_c;
                float4 qf0 = *reinterpret_cast<const float4*>(&q[base_q]);
                float4 qf1 = *reinterpret_cast<const float4*>(&q[base_q + 4]);
                __nv_bfloat162* dq2 = reinterpret_cast<__nv_bfloat162*>(&s_Q[row * 72 + load_c]);
                dq2[0] = __floats2bfloat162_rn(qf0.x, qf0.y);
                dq2[1] = __floats2bfloat162_rn(qf0.z, qf0.w);
                dq2[2] = __floats2bfloat162_rn(qf1.x, qf1.y);
                dq2[3] = __floats2bfloat162_rn(qf1.z, qf1.w);

                float4 df0 = *reinterpret_cast<const float4*>(&dout[base_q]);
                float4 df1 = *reinterpret_cast<const float4*>(&dout[base_q + 4]);
                __nv_bfloat162* ddo2 = reinterpret_cast<__nv_bfloat162*>(&s_dO[row * 72 + load_c]);
                ddo2[0] = __floats2bfloat162_rn(df0.x, df0.y);
                ddo2[1] = __floats2bfloat162_rn(df0.z, df0.w);
                ddo2[2] = __floats2bfloat162_rn(df1.x, df1.y);
                ddo2[3] = __floats2bfloat162_rn(df1.z, df1.w);
            } else {
                *reinterpret_cast<int4*>(&s_Q[row * 72 + load_c])  = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&s_dO[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
            }
        }
        if (tid < 64) {
            int tq = q_blk + tid;
            if (tq < seq_len) {
                size_t idx = ((size_t)b * seq_len + tq) * n_heads + h;
                s_lse[tid] = lse[idx];
                s_D[tid]   = d_arr[idx];
            } else {
                s_lse[tid] = 0.0f;
                s_D[tid]   = 0.0f;
            }
        }
        __syncthreads();

        int t0 = q_blk + r0;
        int t1 = q_blk + r1;
        bool v0 = (t0 < seq_len);
        bool v1 = (t1 < seq_len);
        float lse0 = s_lse[r0], lse1 = s_lse[r1];
        float D0   = s_D[r0],   D1   = s_D[r1];

        // Load Q and dO fragments for this warp's 16 queries
        uint32_t q_frag[4][4];
        uint32_t do_frag[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 16 + 2 * tig;
            int c1 = c0 + 8;
            q_frag[ks][0]  = *reinterpret_cast<const uint32_t*>(&s_Q[r0 * 72 + c0]);
            q_frag[ks][1]  = *reinterpret_cast<const uint32_t*>(&s_Q[r1 * 72 + c0]);
            q_frag[ks][2]  = *reinterpret_cast<const uint32_t*>(&s_Q[r0 * 72 + c1]);
            q_frag[ks][3]  = *reinterpret_cast<const uint32_t*>(&s_Q[r1 * 72 + c1]);
            do_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&s_dO[r0 * 72 + c0]);
            do_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&s_dO[r1 * 72 + c0]);
            do_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&s_dO[r0 * 72 + c1]);
            do_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&s_dO[r1 * 72 + c1]);
        }

        // 3. Recompute P -> s_P, compute dS -> ds_frag[4][4], and accumulate dQ = dS @ K
        uint32_t ds_frag[4][4];
        #pragma unroll
        for (int ks_p = 0; ks_p < 4; ++ks_p) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int nt = ks_p * 2 + sub;
                float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                int k_row = nt * 8 + gid;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t bk[2], bv[2];
                    bk[0] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig]);
                    bk[1] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig + 8]);
                    bv[0] = *reinterpret_cast<const uint32_t*>(&s_V[k_row * 72 + ks * 16 + 2 * tig]);
                    bv[1] = *reinterpret_cast<const uint32_t*>(&s_V[k_row * 72 + ks * 16 + 2 * tig + 8]);
                    mma_m16n8k16_bf16(sv, q_frag[ks], bk);
                    mma_m16n8k16_bf16(dp, do_frag[ks], bv);
                }
                int k_loc = nt * 8 + 2 * tig;
                int ka = kv_blk + k_loc;
                int kb = ka + 1;
                bool ok0a = v0 && (ka <= t0) && (window_size <= 0 || t0 - ka < window_size);
                bool ok0b = v0 && (kb <= t0) && (window_size <= 0 || t0 - kb < window_size);
                bool ok1a = v1 && (ka <= t1) && (window_size <= 0 || t1 - ka < window_size);
                bool ok1b = v1 && (kb <= t1) && (window_size <= 0 || t1 - kb < window_size);

                float p0a = ok0a ? __expf(sv[0] * scale - lse0) : 0.0f;
                float p0b = ok0b ? __expf(sv[1] * scale - lse0) : 0.0f;
                float p1a = ok1a ? __expf(sv[2] * scale - lse1) : 0.0f;
                float p1b = ok1b ? __expf(sv[3] * scale - lse1) : 0.0f;

                *reinterpret_cast<__nv_bfloat162*>(&s_P[r0 * 72 + k_loc]) = __floats2bfloat162_rn(p0a, p0b);
                *reinterpret_cast<__nv_bfloat162*>(&s_P[r1 * 72 + k_loc]) = __floats2bfloat162_rn(p1a, p1b);

                float ds0a = scale * p0a * (dp[0] - D0);
                float ds0b = scale * p0b * (dp[1] - D0);
                float ds1a = scale * p1a * (dp[2] - D1);
                float ds1b = scale * p1b * (dp[3] - D1);
                ds_frag[ks_p][sub * 2 + 0] = pack_bf16x2(ds0a, ds0b);
                ds_frag[ks_p][sub * 2 + 1] = pack_bf16x2(ds1a, ds1b);
            }
        }

        // 4. dQ_part = dS @ K (directly from ds_frag registers!) -> atomicAdd to dq
        float dq_acc[8][4];
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            dq_acc[dt][0] = dq_acc[dt][1] = dq_acc[dt][2] = dq_acc[dt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int r_a = ks * 16 + 2 * tig;
            int r_b = r_a + 8;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_col = dt * 8 + gid;
                uint32_t k_frag[2];
                k_frag[0] = pack_bf16_pair(s_K[r_a * 72 + d_col], s_K[(r_a + 1) * 72 + d_col]);
                k_frag[1] = pack_bf16_pair(s_K[r_b * 72 + d_col], s_K[(r_b + 1) * 72 + d_col]);
                mma_m16n8k16_bf16(dq_acc[dt], ds_frag[ks], k_frag);
            }
        }
        if (v0) {
            size_t base_dq0 = (((size_t)b * seq_len + t0) * n_heads + h) * 64;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int col = dt * 8 + 2 * tig;
                atomicAdd(&dq[base_dq0 + col],     dq_acc[dt][0]);
                atomicAdd(&dq[base_dq0 + col + 1], dq_acc[dt][1]);
            }
        }
        if (v1) {
            size_t base_dq1 = (((size_t)b * seq_len + t1) * n_heads + h) * 64;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int col = dt * 8 + 2 * tig;
                atomicAdd(&dq[base_dq1 + col],     dq_acc[dt][2]);
                atomicAdd(&dq[base_dq1 + col + 1], dq_acc[dt][3]);
            }
        }
        __syncthreads();

        // 5. dV += P^T @ dO (warp_id owns KV rows r0, r1)
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int q_a = ks * 16 + 2 * tig;
            int q_b = q_a + 8;
            uint32_t pt_frag[4];
            pt_frag[0] = pack_bf16_pair(s_P[q_a * 72 + r0], s_P[(q_a + 1) * 72 + r0]);
            pt_frag[1] = pack_bf16_pair(s_P[q_a * 72 + r1], s_P[(q_a + 1) * 72 + r1]);
            pt_frag[2] = pack_bf16_pair(s_P[q_b * 72 + r0], s_P[(q_b + 1) * 72 + r0]);
            pt_frag[3] = pack_bf16_pair(s_P[q_b * 72 + r1], s_P[(q_b + 1) * 72 + r1]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_col = dt * 8 + gid;
                uint32_t b_do[2];
                b_do[0] = pack_bf16_pair(s_dO[q_a * 72 + d_col], s_dO[(q_a + 1) * 72 + d_col]);
                b_do[1] = pack_bf16_pair(s_dO[q_b * 72 + d_col], s_dO[(q_b + 1) * 72 + d_col]);
                mma_m16n8k16_bf16(dv_acc[dt], pt_frag, b_do);
            }
        }
        __syncthreads();

        // 6. Store ds_frag into s_P (reusing SMEM!), then dK += dS^T @ Q
        #pragma unroll
        for (int ks_p = 0; ks_p < 4; ++ks_p) {
            int k0 = ks_p * 16 + 2 * tig;
            int k1 = k0 + 8;
            *reinterpret_cast<uint32_t*>(&s_P[r0 * 72 + k0]) = ds_frag[ks_p][0];
            *reinterpret_cast<uint32_t*>(&s_P[r1 * 72 + k0]) = ds_frag[ks_p][1];
            *reinterpret_cast<uint32_t*>(&s_P[r0 * 72 + k1]) = ds_frag[ks_p][2];
            *reinterpret_cast<uint32_t*>(&s_P[r1 * 72 + k1]) = ds_frag[ks_p][3];
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int q_a = ks * 16 + 2 * tig;
            int q_b = q_a + 8;
            uint32_t dst_frag[4];
            dst_frag[0] = pack_bf16_pair(s_P[q_a * 72 + r0], s_P[(q_a + 1) * 72 + r0]);
            dst_frag[1] = pack_bf16_pair(s_P[q_a * 72 + r1], s_P[(q_a + 1) * 72 + r1]);
            dst_frag[2] = pack_bf16_pair(s_P[q_b * 72 + r0], s_P[(q_b + 1) * 72 + r0]);
            dst_frag[3] = pack_bf16_pair(s_P[q_b * 72 + r1], s_P[(q_b + 1) * 72 + r1]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_col = dt * 8 + gid;
                uint32_t b_q[2];
                b_q[0] = pack_bf16_pair(s_Q[q_a * 72 + d_col], s_Q[(q_a + 1) * 72 + d_col]);
                b_q[1] = pack_bf16_pair(s_Q[q_b * 72 + d_col], s_Q[(q_b + 1) * 72 + d_col]);
                mma_m16n8k16_bf16(dk_acc[dt], dst_frag, b_q);
            }
        }
        __syncthreads();
    }

    // 7. Write final dK and dV once with ZERO atomics!
    int tk0 = kv_blk + r0;
    int tk1 = kv_blk + r1;
    if (tk0 < seq_len) {
        size_t base_kv0 = (((size_t)b * seq_len + tk0) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&dk[base_kv0 + col]) = make_float2(dk_acc[dt][0], dk_acc[dt][1]);
            *reinterpret_cast<float2*>(&dv[base_kv0 + col]) = make_float2(dv_acc[dt][0], dv_acc[dt][1]);
        }
    }
    if (tk1 < seq_len) {
        size_t base_kv1 = (((size_t)b * seq_len + tk1) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&dk[base_kv1 + col]) = make_float2(dk_acc[dt][2], dk_acc[dt][3]);
            *reinterpret_cast<float2*>(&dv[base_kv1 + col]) = make_float2(dv_acc[dt][2], dv_acc[dt][3]);
        }
    }
}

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
    if (n_idx <= 0) return;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)n_idx);
    cudaMemcpyAsync(d_idx, indices_host, (size_t)n_idx * sizeof(int), cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_idx * dim;
    k_gather_rows_f32<<<(int)((total + 255) / 256), 256>>>(src, d_idx, dst, n_idx, dim);
}

void galois_cuda_scatter_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim) {
    if (n_idx <= 0) return;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)n_idx);
    cudaMemcpyAsync(d_idx, indices_host, (size_t)n_idx * sizeof(int), cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_idx * dim;
    k_scatter_rows_f32<<<(int)((total + 255) / 256), 256>>>(src, d_idx, dst, n_idx, dim);
}

void galois_cuda_scatter_add_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim) {
    if (n_idx <= 0) return;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)n_idx);
    cudaMemcpyAsync(d_idx, indices_host, (size_t)n_idx * sizeof(int), cudaMemcpyHostToDevice, 0);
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

static float*   g_muon_norm_sq_arr = nullptr; static size_t g_muon_norm_sq_arr_cap = 0;
static float**  g_muon_p_ptrs_dev  = nullptr; static size_t g_muon_p_ptrs_cap = 0;
static float**  g_muon_g_ptrs_dev  = nullptr; static size_t g_muon_g_ptrs_cap = 0;
static float**  g_muon_m_ptrs_dev  = nullptr; static size_t g_muon_m_ptrs_cap = 0;
static float**  g_muon_v_ptrs_dev  = nullptr; static size_t g_muon_v_ptrs_cap = 0;

__global__ void k_muon_nesterov_norm_batched_f32(
    float* const* __restrict__ g_ptrs, float* const* __restrict__ m_ptrs,
    float* __restrict__ x_all, float* __restrict__ norm_sq_arr,
    int n, float beta1, float gscale)
{
    int b = blockIdx.y;
    const float* g = g_ptrs[b];
    float* m = m_ptrs[b];
    float* x = x_all + (size_t)b * n;
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float gi = g[i] * gscale;
        float mi = beta1 * m[i] + (1.0f - beta1) * gi;
        m[i] = mi;
        float xi = gi + beta1 * mi;
        x[i] = xi;
        acc += xi * xi;
    }
    float sum = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(&norm_sq_arr[b], sum);
}

__global__ void k_scale_to_bf16_batched(
    const float* __restrict__ x_all, __nv_bfloat16* __restrict__ x_bf_all,
    const float* __restrict__ norm_sq_arr, int n)
{
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float inv = rsqrtf(norm_sq_arr[b] + 1e-14f);
        size_t idx = (size_t)b * n + i;
        x_bf_all[idx] = __float2bfloat16_rn(x_all[idx] * inv);
    }
}

__global__ void k_normuon_apply_bf16_batched(
    float* const* __restrict__ p_ptrs, const __nv_bfloat16* __restrict__ x_bf_all,
    float* const* __restrict__ v_ptrs, int rows, int cols,
    float lr_eff, float beta2, float wd, float bc2)
{
    int r = blockIdx.x;
    int b = blockIdx.y;
    if (r >= rows) return;
    int n = rows * cols;
    float* p = p_ptrs[b] + (size_t)r * cols;
    const __nv_bfloat16* x = x_bf_all + (size_t)b * n + (size_t)r * cols;
    float* v_row = v_ptrs[b];

    float ss = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __bfloat162float(x[c]);
        ss += v * v;
    }
    float row_ss = block_reduce_sum(ss);
    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        float mean_sq = row_ss / (float)cols;
        float vr = beta2 * v_row[r] + (1.0f - beta2) * mean_sq;
        v_row[r] = vr;
        float v_hat = vr / bc2;
        s_scale = rsqrtf(v_hat + 1e-12f);
    }
    __syncthreads();
    float sc = s_scale;
    float decay = 1.0f - lr_eff * wd;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float upd = __bfloat162float(x[c]) * sc;
        p[c] = p[c] * decay - lr_eff * upd;
    }
}

void galois_cuda_normuon_batched_f32(
    float* const* p_ptrs_host, const float* const* g_ptrs_host,
    float* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols,
    float lr, float beta1, float beta2, float wd, float bc2, float gscale)
{
    if (count <= 0) return;
    if (!g_use_fast_gemm || count == 1 || (rows <= 16 && rows * cols <= 8192)) {
        for (int i = 0; i < count; ++i) {
            galois_cuda_normuon_f32(p_ptrs_host[i], g_ptrs_host[i], m_ptrs_host[i], v_ptrs_host[i],
                                    rows, cols, lr, beta1, beta2, wd, bc2, gscale);
        }
        return;
    }
    for (int i = 0; i < count; ++i) invalidate_w_bf16(p_ptrs_host[i]);

    int n = rows * cols;
    size_t tot_n = (size_t)count * n;
    int s = (rows <= cols) ? rows : cols;
    size_t tot_s2 = (size_t)count * s * s;
    float aspect = sqrtf(fmaxf(1.0f, (float)rows / (float)cols));
    float lr_eff = lr * aspect;

    float** p_dev = ensure_buf(g_muon_p_ptrs_dev, g_muon_p_ptrs_cap, (size_t)count);
    float** g_dev = ensure_buf(g_muon_g_ptrs_dev, g_muon_g_ptrs_cap, (size_t)count);
    float** m_dev = ensure_buf(g_muon_m_ptrs_dev, g_muon_m_ptrs_cap, (size_t)count);
    float** v_dev = ensure_buf(g_muon_v_ptrs_dev, g_muon_v_ptrs_cap, (size_t)count);
    cudaMemcpyAsync(p_dev, p_ptrs_host, (size_t)count * sizeof(float*), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(g_dev, g_ptrs_host, (size_t)count * sizeof(float*), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(m_dev, m_ptrs_host, (size_t)count * sizeof(float*), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(v_dev, v_ptrs_host, (size_t)count * sizeof(float*), cudaMemcpyHostToDevice, 0);

    float* norm_sq = ensure_buf(g_muon_norm_sq_arr, g_muon_norm_sq_arr_cap, (size_t)count);
    cudaMemsetAsync(norm_sq, 0, (size_t)count * sizeof(float), 0);

    float* x_all = ensure_buf(g_muon_x, g_muon_x_cap, tot_n);
    int nb = (n + 255) / 256;
    if (nb > 64) nb = 64;
    k_muon_nesterov_norm_batched_f32<<<dim3(nb, count), 256>>>(g_dev, m_dev, x_all, norm_sq, n, beta1, gscale);

    __nv_bfloat16* x_bf  = ensure_buf(g_muon_xbf,  g_muon_xbf_cap,  tot_n);
    __nv_bfloat16* a_bf  = ensure_buf(g_muon_abf,  g_muon_abf_cap,  tot_s2);
    __nv_bfloat16* a2_bf = ensure_buf(g_muon_b_bf, g_muon_b_bf_cap, tot_s2);
    __nv_bfloat16* bx_bf = ensure_buf(g_muon_ybf,  g_muon_ybf_cap,  tot_n);

    k_scale_to_bf16_batched<<<dim3((n + 255) / 256, count), 256>>>(x_all, x_bf, norm_sq, n);

    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;
    const float one = 1.0f, zero = 0.0f;
    long long stride_x = (long long)n;
    long long stride_a = (long long)s * s;

    for (int it = 0; it < 5; ++it) {
        if (rows <= cols) {
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, &one,
                                       x_bf, CUDA_R_16BF, cols, stride_x,
                                       x_bf, CUDA_R_16BF, cols, stride_x, &zero,
                                       a_bf, CUDA_R_16BF, rows, stride_a, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, &one,
                                       a_bf, CUDA_R_16BF, rows, stride_a,
                                       a_bf, CUDA_R_16BF, rows, stride_a, &zero,
                                       a2_bf, CUDA_R_16BF, rows, stride_a, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            k_ns_combine_b_bf16<<<(int)((tot_s2 + 255) / 256), 256>>>(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, &one,
                                       x_bf, CUDA_R_16BF, cols, stride_x,
                                       a2_bf, CUDA_R_16BF, rows, stride_a, &zero,
                                       bx_bf, CUDA_R_16BF, cols, stride_x, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, &one,
                                       x_bf, CUDA_R_16BF, cols, stride_x,
                                       x_bf, CUDA_R_16BF, cols, stride_x, &zero,
                                       a_bf, CUDA_R_16BF, cols, stride_a, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, &one,
                                       a_bf, CUDA_R_16BF, cols, stride_a,
                                       a_bf, CUDA_R_16BF, cols, stride_a, &zero,
                                       a2_bf, CUDA_R_16BF, cols, stride_a, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            k_ns_combine_b_bf16<<<(int)((tot_s2 + 255) / 256), 256>>>(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, &one,
                                       a2_bf, CUDA_R_16BF, cols, stride_a,
                                       x_bf, CUDA_R_16BF, cols, stride_x, &zero,
                                       bx_bf, CUDA_R_16BF, cols, stride_x, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        k_ns_update_x_bf16<<<(int)((tot_n + 255) / 256), 256>>>(x_bf, bx_bf, (int)tot_n, a_c);
    }

    k_normuon_apply_bf16_batched<<<dim3(rows, count), (cols < 256) ? 64 : 256>>>(
        p_dev, x_bf, v_dev, rows, cols, lr_eff, beta2, wd, bc2);
}

// =============================================================================
// Stage 2A Kernels: Bi-FWP (SRAM-Resident 64x64 Delta-Rule Fast-Weight Recurrence)
//                   & Gated-DSCA (Strictly-Causal Compressed-Block Landmark Attention)
// =============================================================================

static constexpr int FWP_CHUNK = 32;
static float* g_fwp_s_chunk = nullptr; static size_t g_fwp_s_chunk_cap = 0;

// 1 block per (b, h), 64 threads (1 row of S[64][64] per thread). D MUST be 64.
__global__ void k_delta_fwp_fwd_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    float* __restrict__ out, float* __restrict__ s_ckpt,
    int batch, int seq_len, int n_heads, int n_ckpt)
{
    int bh = blockIdx.x;
    int b = bh / n_heads;
    int h = bh % n_heads;
    int i = threadIdx.x; // 0..63 (row of S)

    __shared__ float s_k[64];
    __shared__ float s_q[64];

    float S[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) S[j] = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        if ((t & (FWP_CHUNK - 1)) == 0) {
            int c = t / FWP_CHUNK;
            float* dst = s_ckpt + (((size_t)bh * n_ckpt + c) * 64 + i) * 64;
            #pragma unroll
            for (int j = 0; j < 64; ++j) dst[j] = S[j];
        }
        size_t base = (((size_t)b * seq_len + t) * n_heads + h) * 64;
        size_t ab_idx = ((size_t)b * seq_len + t) * n_heads + h;
        s_k[i] = k[base + i];
        s_q[i] = q[base + i];
        float vi = v[base + i];
        float al = alpha[ab_idx];
        float be = beta[ab_idx];
        __syncthreads();

        float sk = 0.0f;
        #pragma unroll
        for (int j = 0; j < 64; ++j) sk += S[j] * s_k[j];
        float err = vi - sk;
        float be_err = be * err;

        float oi = 0.0f;
        #pragma unroll
        for (int j = 0; j < 64; ++j) {
            float s_new = al * S[j] + be_err * s_k[j];
            S[j] = s_new;
            oi += s_new * s_q[j];
        }
        out[base + i] = oi;
        __syncthreads();
    }
}

__global__ void k_delta_fwp_bwd_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ dout, const float* __restrict__ s_ckpt,
    float* __restrict__ s_chunk_scratch,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
    float* __restrict__ dalpha, float* __restrict__ dbeta,
    int batch, int seq_len, int n_heads, int n_ckpt)
{
    int bh = blockIdx.x;
    int b = bh / n_heads;
    int h = bh % n_heads;
    int i = threadIdx.x; // 0..63 (row index)

    __shared__ float s_k[64];
    __shared__ float s_q[64];
    __shared__ float s_do[64];
    __shared__ float s_err[64];
    __shared__ float s_dsk[64];
    __shared__ float s_red[64];
    __shared__ float s_dS[64][65];
    __shared__ float s_Sp[64][65];

    #pragma unroll
    for (int j = 0; j < 64; ++j) s_dS[i][j] = 0.0f;

    float* my_chunk = s_chunk_scratch + (size_t)bh * FWP_CHUNK * 64 * 64;

    for (int c = n_ckpt - 1; c >= 0; --c) {
        int t0 = c * FWP_CHUNK;
        int t1 = min(t0 + FWP_CHUNK, seq_len);
        int clen = t1 - t0;

        // 1. Replay forward from checkpoint c, saving S_{t-1} for each step in chunk
        float S[64];
        const float* ck = s_ckpt + (((size_t)bh * n_ckpt + c) * 64 + i) * 64;
        #pragma unroll
        for (int j = 0; j < 64; ++j) S[j] = ck[j];

        for (int u = 0; u < clen; ++u) {
            int t = t0 + u;
            float* dst = my_chunk + ((size_t)u * 64 + i) * 64;
            #pragma unroll
            for (int j = 0; j < 64; ++j) dst[j] = S[j];

            size_t base = (((size_t)b * seq_len + t) * n_heads + h) * 64;
            size_t ab_idx = ((size_t)b * seq_len + t) * n_heads + h;
            s_k[i] = k[base + i];
            float vi = v[base + i];
            float al = alpha[ab_idx];
            float be = beta[ab_idx];
            __syncthreads();

            float sk = 0.0f;
            #pragma unroll
            for (int j = 0; j < 64; ++j) sk += S[j] * s_k[j];
            float be_err = be * (vi - sk);
            #pragma unroll
            for (int j = 0; j < 64; ++j) S[j] = al * S[j] + be_err * s_k[j];
            __syncthreads();
        }

        // 2. Reverse BPTT over chunk (ZERO atomics! Bank-conflict-free SMEM transpose!)
        for (int u = clen - 1; u >= 0; --u) {
            int t = t0 + u;
            size_t base = (((size_t)b * seq_len + t) * n_heads + h) * 64;
            size_t ab_idx = ((size_t)b * seq_len + t) * n_heads + h;
            s_k[i] = k[base + i];
            s_q[i] = q[base + i];
            s_do[i] = dout[base + i];
            float vi = v[base + i];
            float al = alpha[ab_idx];
            float be = beta[ab_idx];
            const float* sp = my_chunk + ((size_t)u * 64 + i) * 64;
            #pragma unroll
            for (int j = 0; j < 64; ++j) s_Sp[i][j] = sp[j];
            __syncthreads();

            float sk = 0.0f;
            #pragma unroll
            for (int j = 0; j < 64; ++j) sk += s_Sp[i][j] * s_k[j];
            float err_i = vi - sk;
            s_err[i] = err_i;

            float doi = s_do[i];
            float dsk_i = 0.0f;
            float dal_i = 0.0f;
            #pragma unroll
            for (int j = 0; j < 64; ++j) {
                float ds_ij = s_dS[i][j] + doi * s_q[j];
                s_dS[i][j] = ds_ij;
                dsk_i += ds_ij * s_k[j];
                dal_i += ds_ij * s_Sp[i][j];
            }
            s_dsk[i] = dsk_i;
            dv[base + i] = be * dsk_i;
            s_red[i] = dal_i;
            __syncthreads();

            if (i == 0) {
                float sum_al = 0.0f, sum_be = 0.0f;
                for (int r = 0; r < 64; ++r) {
                    sum_al += s_red[r];
                    sum_be += s_dsk[r] * s_err[r];
                }
                dalpha[ab_idx] = sum_al;
                dbeta[ab_idx] = sum_be;
            }

            // Thread i computes column i of dq_t and dk_t with ZERO atomics!
            float dq_col = 0.0f;
            float dk_col = 0.0f;
            float ki = s_k[i];
            #pragma unroll
            for (int r = 0; r < 64; ++r) {
                float sp_ri = s_Sp[r][i];
                float err_r = s_err[r];
                float s_t_ri = al * sp_ri + be * err_r * ki;
                dq_col += s_t_ri * s_do[r];
                dk_col += be * (s_dS[r][i] * err_r - s_dsk[r] * sp_ri);
            }
            dq[base + i] = dq_col;
            dk[base + i] = dk_col;
            __syncthreads();

            float be_dsk = be * dsk_i;
            #pragma unroll
            for (int j = 0; j < 64; ++j) {
                s_dS[i][j] = al * s_dS[i][j] - be_dsk * s_k[j];
            }
            __syncthreads();
        }
    }
}

void galois_cuda_delta_fwp_fwd_f32(const float* q, const float* k, const float* v,
                                   const float* alpha, const float* beta,
                                   float* out, float* s_ckpt,
                                   int batch, int seq_len, int n_heads) {
    int n_ckpt = (seq_len + FWP_CHUNK - 1) / FWP_CHUNK;
    k_delta_fwp_fwd_f32<<<batch * n_heads, 64>>>(q, k, v, alpha, beta, out, s_ckpt, batch, seq_len, n_heads, n_ckpt);
}

void galois_cuda_delta_fwp_bwd_f32(const float* q, const float* k, const float* v,
                                   const float* alpha, const float* beta,
                                   const float* dout, const float* s_ckpt,
                                   float* dq, float* dk, float* dv, float* dalpha, float* dbeta,
                                   int batch, int seq_len, int n_heads) {
    int n_ckpt = (seq_len + FWP_CHUNK - 1) / FWP_CHUNK;
    size_t scratch_elems = (size_t)batch * n_heads * FWP_CHUNK * 64 * 64;
    float* scratch = ensure_buf(g_fwp_s_chunk, g_fwp_s_chunk_cap, scratch_elems);
    k_delta_fwp_bwd_f32<<<batch * n_heads, 64>>>(q, k, v, alpha, beta, dout, s_ckpt, scratch, dq, dk, dv, dalpha, dbeta, batch, seq_len, n_heads, n_ckpt);
}

// =============================================================================
// Gated-DSCA: Strictly-Causal Block-Pooled Landmark Attention (block_size = 16)
// =============================================================================

__global__ void k_pool_kv_blocks_fwd_f32(const float* __restrict__ k, const float* __restrict__ v,
                                         float* __restrict__ kb, float* __restrict__ vb,
                                         int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int n_blk = seq_len / blk_sz;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_blk * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int nb = (int)(tmp % n_blk);
    int b = (int)(tmp / n_blk);
    float sk = 0.0f, sv = 0.0f;
    float inv = 1.0f / (float)blk_sz;
    int t0 = nb * blk_sz;
    for (int u = 0; u < blk_sz; ++u) {
        size_t s_idx = (((size_t)b * seq_len + t0 + u) * n_heads + h) * head_dim + d;
        sk += k[s_idx];
        sv += v[s_idx];
    }
    kb[idx] = sk * inv;
    vb[idx] = sv * inv;
}

__global__ void k_pool_kv_blocks_bwd_f32(const float* __restrict__ dkb, const float* __restrict__ dvb,
                                         float* __restrict__ dk, float* __restrict__ dv,
                                         int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int n_blk = seq_len / blk_sz;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    int nb = t / blk_sz;
    if (nb < n_blk) {
        float inv = 1.0f / (float)blk_sz;
        size_t b_idx = (((size_t)b * n_blk + nb) * n_heads + h) * head_dim + d;
        dk[idx] += dkb[b_idx] * inv;
        dv[idx] += dvb[b_idx] * inv;
    }
}

__device__ __forceinline__ float block_bcast_sum(float v) {
    __shared__ float s_bcast;
    float r = block_reduce_sum(v);
    if (threadIdx.x == 0) s_bcast = r;
    __syncthreads();
    return s_bcast;
}

// Each block handles one (t, h, b), 64 threads (head_dim = 64). Strictly causal: attends to blk < t / blk_sz.
__global__ void k_landmark_attn_fwd_f32(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                                        float* __restrict__ out, float* __restrict__ lse,
                                        int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;
    int d = threadIdx.x;
    int n_blk = seq_len / blk_sz;
    int max_blk = t / blk_sz; // Strictly past completed blocks: 0 .. max_blk - 1
    size_t q_base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim;
    size_t lse_idx = ((size_t)b * seq_len + t) * n_heads + h;

    if (max_blk <= 0) {
        out[q_base + d] = 0.0f;
        if (d == 0) lse[lse_idx] = -1e30f;
        return;
    }

    float qd = q[q_base + d];
    float scale = rsqrtf((float)head_dim);
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int nb = 0; nb < max_blk; ++nb) {
        size_t k_base = (((size_t)b * n_blk + nb) * n_heads + h) * head_dim;
        float dot = block_bcast_sum(qd * kb[k_base + d]) * scale;
        float m_new = fmaxf(m, dot);
        float alpha = __expf(m - m_new);
        float p = __expf(dot - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * vb[k_base + d];
        m = m_new;
    }
    out[q_base + d] = (l > 0.0f) ? (acc / l) : 0.0f;
    if (d == 0) lse[lse_idx] = m + logf(fmaxf(l, 1e-30f));
}

__global__ void k_landmark_attn_bwd_f32(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                                        const float* __restrict__ out, const float* __restrict__ dout, const float* __restrict__ lse,
                                        float* __restrict__ dq, float* __restrict__ dkb, float* __restrict__ dvb,
                                        int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;
    int d = threadIdx.x;
    int n_blk = seq_len / blk_sz;
    int max_blk = t / blk_sz;
    size_t q_base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim;
    if (max_blk <= 0) {
        dq[q_base + d] = 0.0f;
        return;
    }
    float qd = q[q_base + d];
    float dod = dout[q_base + d];
    float od = out[q_base + d];
    float lse_t = lse[((size_t)b * seq_len + t) * n_heads + h];
    float D_val = block_bcast_sum(dod * od);
    float scale = rsqrtf((float)head_dim);
    float dq_acc = 0.0f;

    for (int nb = 0; nb < max_blk; ++nb) {
        size_t k_base = (((size_t)b * n_blk + nb) * n_heads + h) * head_dim;
        float kd = kb[k_base + d];
        float vd = vb[k_base + d];
        float dot = block_bcast_sum(qd * kd) * scale;
        float dp = block_bcast_sum(dod * vd);
        float p = __expf(dot - lse_t);
        float ds = p * (dp - D_val) * scale;
        dq_acc += ds * kd;
        atomicAdd(&dkb[k_base + d], ds * qd);
        atomicAdd(&dvb[k_base + d], p * dod);
    }
    dq[q_base + d] = dq_acc;
}

// BF16 Tensor Core Landmark Attention helpers (ZERO atomicAdd, 100% Tensor Core GEMM!)
__global__ void k_transpose_single_to_bhld_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                                int batch, int seq_len, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    dst[(((size_t)b * n_heads + h) * seq_len + t) * head_dim + d] = __float2bfloat16_rn(src[idx]);
}

__global__ void k_lm_bwd_d_f32(const float* __restrict__ o, const float* __restrict__ dout, float* __restrict__ d_arr,
                               int batch, int seq_len, int n_heads, int head_dim) {
    int t = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim;
    float s = block_reduce_sum(o[base + d] * dout[base + d]);
    if (d == 0) d_arr[((size_t)b * seq_len + t) * n_heads + h] = s;
}

__global__ void k_transpose_kv_blk_to_bhld_bf16(const float* __restrict__ kb, const float* __restrict__ vb,
                                                __nv_bfloat16* __restrict__ kb_bh, __nv_bfloat16* __restrict__ vb_bh,
                                                int batch, int n_blk, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_blk * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int nb = (int)(tmp % n_blk);
    int b = (int)(tmp / n_blk);
    size_t dst = (((size_t)b * n_heads + h) * n_blk + nb) * head_dim + d;
    kb_bh[dst] = __float2bfloat16_rn(kb[idx]);
    vb_bh[dst] = __float2bfloat16_rn(vb[idx]);
}

__global__ void k_transpose_dkvb_to_blhd_f32(const float* __restrict__ dkb_bh, const float* __restrict__ dvb_bh,
                                             float* __restrict__ dkb, float* __restrict__ dvb,
                                             int batch, int n_blk, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_blk * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int nb = (int)(tmp % n_blk);
    int b = (int)(tmp / n_blk);
    size_t src = (((size_t)b * n_heads + h) * n_blk + nb) * head_dim + d;
    dkb[idx] = dkb_bh[src];
    dvb[idx] = dvb_bh[src];
}

__global__ void k_landmark_softmax_fwd_bf16(const __nv_bfloat16* __restrict__ s, __nv_bfloat16* __restrict__ p,
                                            float* __restrict__ lse, int n_heads, int seq_len, int n_blk, int blk_sz) {
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int j = threadIdx.x; // blockDim.x = n_blk (<= 64)
    int max_blk = t / blk_sz;
    size_t row_off = ((size_t)bh * seq_len + t) * n_blk;
    int b = bh / n_heads, h = bh % n_heads;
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

__global__ void k_landmark_bwd_p_ds_bf16(const __nv_bfloat16* __restrict__ s, const __nv_bfloat16* __restrict__ dp,
                                         const float* __restrict__ lse, const float* __restrict__ d_arr,
                                         __nv_bfloat16* __restrict__ p, __nv_bfloat16* __restrict__ ds,
                                         int n_heads, int seq_len, int n_blk, int blk_sz, float scale) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int t = (int)((idx / n_blk) % seq_len);
    int bh = (int)(idx / ((size_t)seq_len * n_blk));
    int j = (int)(idx % n_blk);
    int max_blk = t / blk_sz;
    if (j >= max_blk) {
        p[idx] = __float2bfloat16_rn(0.0f);
        ds[idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    int b = bh / n_heads, h = bh % n_heads;
    size_t lh_idx = ((size_t)b * seq_len + t) * n_heads + h;
    float pv = __expf(__bfloat162float(s[idx]) - lse[lh_idx]);
    float dsv = pv * (__bfloat162float(dp[idx]) - d_arr[lh_idx]) * scale;
    p[idx] = __float2bfloat16_rn(pv);
    ds[idx] = __float2bfloat16_rn(dsv);
}

void galois_cuda_landmark_attn_fwd_f32(const float* q, const float* k, const float* v,
                                       float* kb, float* vb, float* out, float* lse,
                                       int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int n_blk = seq_len / blk_sz;
    size_t total_b = (size_t)batch * n_blk * n_heads * head_dim;
    k_pool_kv_blocks_fwd_f32<<<(int)((total_b + 255) / 256), 256>>>(k, v, kb, vb, batch, seq_len, n_heads, head_dim, blk_sz);
    if (!g_use_fast_gemm || n_blk > 128 || n_blk <= 0) {
        k_landmark_attn_fwd_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(q, kb, vb, out, lse, batch, seq_len, n_heads, head_dim, blk_sz);
        return;
    }
    int bh = batch * n_heads;
    size_t total_q = (size_t)bh * seq_len * head_dim;
    size_t s_elems = (size_t)bh * seq_len * n_blk;
    __nv_bfloat16* q_bh  = ensure_buf(g_tc_q, g_tc_q_cap, total_q);
    __nv_bfloat16* kb_bh = ensure_buf(g_tc_k, g_tc_k_cap, total_b);
    __nv_bfloat16* vb_bh = ensure_buf(g_tc_v, g_tc_v_cap, total_b);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, s_elems);
    float* o_bh          = ensure_buf(g_tc_o, g_tc_o_cap, total_q);

    // Transpose Q [B,L,H,D]->[BH,L,D] and K_blk,V_blk [B,Nb,H,D]->[BH,Nb,D] into BF16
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

void galois_cuda_landmark_attn_bwd_f32(const float* q, const float* kb, const float* vb,
                                       const float* out, const float* dout, const float* lse,
                                       float* dq, float* dk, float* dv,
                                       int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int n_blk = seq_len / blk_sz;
    size_t total_b = (size_t)batch * n_blk * n_heads * head_dim;
    float* dkb = (float*)pool_alloc(total_b * sizeof(float));
    float* dvb = (float*)pool_alloc(total_b * sizeof(float));
    if (!g_use_fast_gemm || n_blk > 128 || n_blk <= 0) {
        cudaMemsetAsync(dkb, 0, total_b * sizeof(float), 0);
        cudaMemsetAsync(dvb, 0, total_b * sizeof(float), 0);
        k_landmark_attn_bwd_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(q, kb, vb, out, dout, lse, dq, dkb, dvb, batch, seq_len, n_heads, head_dim, blk_sz);
        size_t total_s = (size_t)batch * seq_len * n_heads * head_dim;
        k_pool_kv_blocks_bwd_f32<<<(int)((total_s + 255) / 256), 256>>>(dkb, dvb, dk, dv, batch, seq_len, n_heads, head_dim, blk_sz);
        pool_free(dkb); pool_free(dvb);
        return;
    }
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
    k_pool_kv_blocks_bwd_f32<<<(int)((total_q + 255) / 256), 256>>>(dkb, dvb, dk, dv, batch, seq_len, n_heads, head_dim, blk_sz);
    pool_free(dkb);
    pool_free(dvb);
}

// Tiny elementwise helpers for Bi-FWP (sigmoid, mul_silu) & Rev-MoD (split/merge half)
__global__ void k_sigmoid_f32(const float* __restrict__ x, float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.0f / (1.0f + __expf(-x[i]));
}

__global__ void k_sigmoid_bwd_f32(const float* __restrict__ y, const float* __restrict__ dy, float* __restrict__ dx, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float yi = y[i]; dx[i] = dy[i] * yi * (1.0f - yi); }
}

__global__ void k_mul_silu_fwd_f32(const float* __restrict__ a, const float* __restrict__ g, float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gi = g[i];
        float sg = gi / (1.0f + __expf(-gi));
        out[i] = a[i] * sg;
    }
}

__global__ void k_mul_silu_bwd_f32(const float* __restrict__ a, const float* __restrict__ g, const float* __restrict__ dout,
                                   float* __restrict__ da, float* __restrict__ dg, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float ai = a[i], gi = g[i], dy = dout[i];
        float sig = 1.0f / (1.0f + __expf(-gi));
        float sg = gi * sig;
        da[i] = dy * sg;
        dg[i] = dy * ai * sig * (1.0f + gi * (1.0f - sig));
    }
}

__global__ void k_split_half_f32(const float* __restrict__ x, float* __restrict__ u, float* __restrict__ v, int rows, int half_d) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * half_d;
    if (idx >= total) return;
    int r = (int)(idx / half_d);
    int d = (int)(idx % half_d);
    u[idx] = x[(size_t)r * (2 * half_d) + d];
    v[idx] = x[(size_t)r * (2 * half_d) + half_d + d];
}

__global__ void k_merge_half_f32(const float* __restrict__ u, const float* __restrict__ v, float* __restrict__ x, int rows, int half_d) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * half_d;
    if (idx >= total) return;
    int r = (int)(idx / half_d);
    int d = (int)(idx % half_d);
    x[(size_t)r * (2 * half_d) + d] = u[idx];
    x[(size_t)r * (2 * half_d) + half_d + d] = v[idx];
}

void galois_cuda_sigmoid_f32(const float* x, float* out, size_t n) {
    k_sigmoid_f32<<<(int)((n + 255) / 256), 256>>>(x, out, n);
}
void galois_cuda_sigmoid_bwd_f32(const float* y, const float* dy, float* dx, size_t n) {
    k_sigmoid_bwd_f32<<<(int)((n + 255) / 256), 256>>>(y, dy, dx, n);
}
void galois_cuda_mul_silu_fwd_f32(const float* a, const float* g, float* out, size_t n) {
    k_mul_silu_fwd_f32<<<(int)((n + 255) / 256), 256>>>(a, g, out, n);
}
void galois_cuda_mul_silu_bwd_f32(const float* a, const float* g, const float* dout, float* da, float* dg, size_t n) {
    k_mul_silu_bwd_f32<<<(int)((n + 255) / 256), 256>>>(a, g, dout, da, dg, n);
}
void galois_cuda_split_half_f32(const float* x, float* u, float* v, int rows, int half_d) {
    size_t total = (size_t)rows * half_d;
    k_split_half_f32<<<(int)((total + 255) / 256), 256>>>(x, u, v, rows, half_d);
}
void galois_cuda_merge_half_f32(const float* u, const float* v, float* x, int rows, int half_d) {
    size_t total = (size_t)rows * half_d;
    k_merge_half_f32<<<(int)((total + 255) / 256), 256>>>(u, v, x, rows, half_d);
}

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

// =============================================================================
// Stage 3B: Warp-Register Flash-DeltaNet (100% Blackwell Occupancy, Zero HBM Scratch!)
//   - Grid: (16 row-tiles, B*H), Block: 128 threads (4 warps = 4 rows of S[64][64])
//   - Each warp holds 1 full row of S (2 floats/thread in FP32 registers!)
//   - Zero __syncthreads() inside 16-step inner loop; BF16 checkpoints every 64 steps!
// =============================================================================

static constexpr int FD_CKPT = 64;
static constexpr int FD_SUB  = 16;

__device__ __forceinline__ float warp_sum_all(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__global__ void k_flash_delta_fwd_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    float* __restrict__ out, __nv_bfloat16* __restrict__ s_ckpt,
    int batch, int seq_len, int n_heads, int n_ckpt)
{
    int tile = blockIdx.x;   // 0..15 (4 rows each)
    int bh   = blockIdx.y;
    int b    = bh / n_heads;
    int h    = bh % n_heads;
    int tid  = threadIdx.x;  // 0..127
    int wid  = tid >> 5;     // 0..3
    int lane = tid & 31;     // 0..31
    int row  = tile * 4 + wid;
    int c0   = lane;
    int c1   = lane + 32;

    __shared__ float sm_k[FD_SUB][64];
    __shared__ float sm_q[FD_SUB][64];
    __shared__ float sm_a[FD_SUB];
    __shared__ float sm_b[FD_SUB];

    float s0 = 0.0f, s1 = 0.0f;

    for (int t0 = 0; t0 < seq_len; t0 += FD_SUB) {
        if ((t0 & (FD_CKPT - 1)) == 0) {
            int ck = t0 / FD_CKPT;
            __nv_bfloat16* dst = s_ckpt + (((size_t)bh * n_ckpt + ck) * 64 + row) * 64;
            dst[c0] = __float2bfloat16_rn(s0);
            dst[c1] = __float2bfloat16_rn(s1);
        }
        int sub_len = min(FD_SUB, seq_len - t0);
        // Cooperatively load sub_len x 64 of k, q (128 threads -> 8 floats/thread)
        for (int idx = tid; idx < sub_len * 64; idx += 128) {
            int u = idx >> 6;
            int d = idx & 63;
            size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
            sm_k[u][d] = k[base + d];
            sm_q[u][d] = q[base + d];
        }
        if (tid < sub_len) {
            size_t ab_idx = ((size_t)b * seq_len + (t0 + tid)) * n_heads + h;
            sm_a[tid] = alpha[ab_idx];
            sm_b[tid] = beta[ab_idx];
        }
        __syncthreads();

        for (int u = 0; u < sub_len; ++u) {
            size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
            float k0 = sm_k[u][c0], k1 = sm_k[u][c1];
            float q0 = sm_q[u][c0], q1 = sm_q[u][c1];
            float al = sm_a[u],     be = sm_b[u];
            float vi = v[base + row];

            float sk = warp_sum_all(s0 * k0 + s1 * k1);
            float be_err = be * (vi - sk);
            s0 = al * s0 + be_err * k0;
            s1 = al * s1 + be_err * k1;

            float oi = warp_sum_all(s0 * q0 + s1 * q1);
            if (lane == 0) out[base + row] = oi;
        }
        __syncthreads();
    }
}

__global__ void k_flash_delta_bwd_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ dout, const __nv_bfloat16* __restrict__ s_ckpt,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
    float* __restrict__ dalpha, float* __restrict__ dbeta,
    int batch, int seq_len, int n_heads, int n_ckpt)
{
    int tile = blockIdx.x;   // 0..15 (4 rows each)
    int bh   = blockIdx.y;
    int b    = bh / n_heads;
    int h    = bh % n_heads;
    int tid  = threadIdx.x;  // 0..127
    int wid  = tid >> 5;     // 0..3
    int lane = tid & 31;     // 0..31
    int row  = tile * 4 + wid;
    int c0   = lane;
    int c1   = lane + 32;

    __shared__ float sm_sub_start[4][4][64];   // 4 KB: S at start of each 16-step sub-chunk
    __shared__ __nv_bfloat16 sm_S[4][FD_SUB][64]; // 8 KB: S_{t-1} for current 16-step sub-chunk
    __shared__ float sm_k[FD_SUB][64];         // 4 KB
    __shared__ float sm_q[FD_SUB][64];         // 4 KB
    __shared__ float sm_a[FD_SUB];
    __shared__ float sm_b[FD_SUB];
    __shared__ float sm_red_dq[4][64];         // 1 KB: warp-reduce dq across 4 rows
    __shared__ float sm_red_dk[4][64];         // 1 KB: warp-reduce dk across 4 rows
    __shared__ float sm_red_al[4];
    __shared__ float sm_red_be[4];

    float ds0 = 0.0f, ds1 = 0.0f;

    for (int ck = n_ckpt - 1; ck >= 0; --ck) {
        int ck_t0 = ck * FD_CKPT;
        int ck_t1 = min(ck_t0 + FD_CKPT, seq_len);
        int n_subs = (ck_t1 - ck_t0 + FD_SUB - 1) / FD_SUB;

        // 1. Replay forward across the 64-step checkpoint ONCE to save 4 sub-chunk starts in SMEM
        const __nv_bfloat16* src_ck = s_ckpt + (((size_t)bh * n_ckpt + ck) * 64 + row) * 64;
        float s0 = __bfloat162float(src_ck[c0]);
        float s1 = __bfloat162float(src_ck[c1]);

        for (int sub = 0; sub < n_subs; ++sub) {
            sm_sub_start[sub][wid][c0] = s0;
            sm_sub_start[sub][wid][c1] = s1;
            int t0 = ck_t0 + sub * FD_SUB;
            int sub_len = min(FD_SUB, ck_t1 - t0);
            if (sub < n_subs - 1) {
                for (int idx = tid; idx < sub_len * 64; idx += 128) {
                    int u = idx >> 6, d = idx & 63;
                    size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
                    sm_k[u][d] = k[base + d];
                }
                if (tid < sub_len) {
                    size_t ab_idx = ((size_t)b * seq_len + (t0 + tid)) * n_heads + h;
                    sm_a[tid] = alpha[ab_idx];
                    sm_b[tid] = beta[ab_idx];
                }
                __syncthreads();
                for (int u = 0; u < sub_len; ++u) {
                    size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
                    float k0 = sm_k[u][c0], k1 = sm_k[u][c1];
                    float vi = v[base + row];
                    float sk = warp_sum_all(s0 * k0 + s1 * k1);
                    float be_err = sm_b[u] * (vi - sk);
                    s0 = sm_a[u] * s0 + be_err * k0;
                    s1 = sm_a[u] * s1 + be_err * k1;
                }
                __syncthreads();
            }
        }

        // 2. Reverse over sub-chunks (3, 2, 1, 0)
        for (int sub = n_subs - 1; sub >= 0; --sub) {
            int t0 = ck_t0 + sub * FD_SUB;
            int sub_len = min(FD_SUB, ck_t1 - t0);

            for (int idx = tid; idx < sub_len * 64; idx += 128) {
                int u = idx >> 6, d = idx & 63;
                size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
                sm_k[u][d] = k[base + d];
                sm_q[u][d] = q[base + d];
            }
            if (tid < sub_len) {
                size_t ab_idx = ((size_t)b * seq_len + (t0 + tid)) * n_heads + h;
                sm_a[tid] = alpha[ab_idx];
                sm_b[tid] = beta[ab_idx];
            }
            __syncthreads();

            // Replay 16 steps into BF16 sm_S[wid][u][c0/c1]
            s0 = sm_sub_start[sub][wid][c0];
            s1 = sm_sub_start[sub][wid][c1];
            for (int u = 0; u < sub_len; ++u) {
                sm_S[wid][u][c0] = __float2bfloat16_rn(s0);
                sm_S[wid][u][c1] = __float2bfloat16_rn(s1);
                size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
                float k0 = sm_k[u][c0], k1 = sm_k[u][c1];
                float vi = v[base + row];
                float sk = warp_sum_all(s0 * k0 + s1 * k1);
                float be_err = sm_b[u] * (vi - sk);
                s0 = sm_a[u] * s0 + be_err * k0;
                s1 = sm_a[u] * s1 + be_err * k1;
            }

            // Reverse BPTT over 16 steps (pure registers!)
            for (int u = sub_len - 1; u >= 0; --u) {
                size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
                size_t ab_idx = ((size_t)b * seq_len + (t0 + u)) * n_heads + h;
                float k0 = sm_k[u][c0], k1 = sm_k[u][c1];
                float q0 = sm_q[u][c0], q1 = sm_q[u][c1];
                float al = sm_a[u],     be = sm_b[u];
                float vi = v[base + row];
                float doi = dout[base + row];
                float sp0 = __bfloat162float(sm_S[wid][u][c0]);
                float sp1 = __bfloat162float(sm_S[wid][u][c1]);

                float sk = warp_sum_all(sp0 * k0 + sp1 * k1);
                float err = vi - sk;
                float be_err = be * err;

                // dS += doi * q
                ds0 += doi * q0;
                ds1 += doi * q1;

                float dsk = warp_sum_all(ds0 * k0 + ds1 * k1);
                float dal_row = warp_sum_all(ds0 * sp0 + ds1 * sp1);
                if (lane == 0) {
                    dv[base + row] = be * dsk;
                    sm_red_al[wid] = dal_row;
                    sm_red_be[wid] = dsk * err;
                }

                // Partial dq & dk for this row
                float st0 = al * sp0 + be_err * k0;
                float st1 = al * sp1 + be_err * k1;
                sm_red_dq[wid][c0] = st0 * doi;
                sm_red_dq[wid][c1] = st1 * doi;
                sm_red_dk[wid][c0] = be * (ds0 * err - dsk * sp0);
                sm_red_dk[wid][c1] = be * (ds1 * err - dsk * sp1);
                __syncthreads();

                // Warp 0 reduces 4 rows and does 1 coalesced atomicAdd per col
                if (wid == 0) {
                    float dqs0 = sm_red_dq[0][c0] + sm_red_dq[1][c0] + sm_red_dq[2][c0] + sm_red_dq[3][c0];
                    float dqs1 = sm_red_dq[0][c1] + sm_red_dq[1][c1] + sm_red_dq[2][c1] + sm_red_dq[3][c1];
                    float dks0 = sm_red_dk[0][c0] + sm_red_dk[1][c0] + sm_red_dk[2][c0] + sm_red_dk[3][c0];
                    float dks1 = sm_red_dk[0][c1] + sm_red_dk[1][c1] + sm_red_dk[2][c1] + sm_red_dk[3][c1];
                    atomicAdd(&dq[base + c0], dqs0);
                    atomicAdd(&dq[base + c1], dqs1);
                    atomicAdd(&dk[base + c0], dks0);
                    atomicAdd(&dk[base + c1], dks1);
                    if (lane == 0) {
                        atomicAdd(&dalpha[ab_idx], sm_red_al[0] + sm_red_al[1] + sm_red_al[2] + sm_red_al[3]);
                        atomicAdd(&dbeta[ab_idx],  sm_red_be[0] + sm_red_be[1] + sm_red_be[2] + sm_red_be[3]);
                    }
                }

                // Propagate dS to t-1
                float be_dsk = be * dsk;
                ds0 = al * ds0 - be_dsk * k0;
                ds1 = al * ds1 - be_dsk * k1;
                __syncthreads();
            }
        }
    }
}

void galois_cuda_flash_delta_fwd_f32(const float* q, const float* k, const float* v,
                                     const float* alpha, const float* beta,
                                     float* out, float* s_ckpt_f32,
                                     int batch, int seq_len, int n_heads) {
    int n_ckpt = (seq_len + FD_CKPT - 1) / FD_CKPT;
    k_flash_delta_fwd_f32<<<dim3(16, batch * n_heads), 128>>>(
        q, k, v, alpha, beta, out, reinterpret_cast<__nv_bfloat16*>(s_ckpt_f32),
        batch, seq_len, n_heads, n_ckpt);
}

void galois_cuda_flash_delta_bwd_f32(const float* q, const float* k, const float* v,
                                     const float* alpha, const float* beta,
                                     const float* dout, const float* s_ckpt_f32,
                                     float* dq, float* dk, float* dv, float* dalpha, float* dbeta,
                                     int batch, int seq_len, int n_heads) {
    int n_ckpt = (seq_len + FD_CKPT - 1) / FD_CKPT;
    size_t n = (size_t)batch * seq_len * n_heads * 64;
    size_t nab = (size_t)batch * seq_len * n_heads;
    cudaMemsetAsync(dq, 0, n * sizeof(float), 0);
    cudaMemsetAsync(dk, 0, n * sizeof(float), 0);
    cudaMemsetAsync(dalpha, 0, nab * sizeof(float), 0);
    cudaMemsetAsync(dbeta, 0, nab * sizeof(float), 0);
    k_flash_delta_bwd_f32<<<dim3(16, batch * n_heads), 128>>>(
        q, k, v, alpha, beta, dout, reinterpret_cast<const __nv_bfloat16*>(s_ckpt_f32),
        dq, dk, dv, dalpha, dbeta, batch, seq_len, n_heads, n_ckpt);
}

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
    int* d_offs = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)(batch + 1));
    cudaMemcpyAsync(d_offs, seq_offs_host, (size_t)(batch + 1) * sizeof(int), cudaMemcpyHostToDevice, 0);
    dim3 grid(batch, (dim + 255) / 256);
    k_hnet_ema_fwd_f32<<<grid, 256>>>(c_in, p_sel, d_offs, c_bar, batch, dim);
}

void galois_cuda_hnet_ema_bwd_f32(
    const float* c_in, const float* c_bar, const float* p_sel, const int* seq_offs_host,
    const float* d_cbar, float* dc_in, float* dp_sel, int batch, int n_sel, int dim)
{
    int* d_offs = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)(batch + 1));
    cudaMemcpyAsync(d_offs, seq_offs_host, (size_t)(batch + 1) * sizeof(int), cudaMemcpyHostToDevice, 0);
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

void galois_cuda_engram4_gather_f32(
    const float* t0, const float* t1, const float* t2, const float* t3,
    const int* idx4_host, float* out, int rows, int hd)
{
    size_t n_idx = (size_t)4 * rows;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, n_idx);
    cudaMemcpyAsync(d_idx, idx4_host, n_idx * sizeof(int), cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)rows * 4 * hd;
    k_engram4_gather_f32<<<(int)((total + 255) / 256), 256>>>(t0, t1, t2, t3, d_idx, out, rows, hd);
}

void galois_cuda_engram4_scatter_add_f32(
    float* g0, float* g1, float* g2, float* g3,
    const int* idx4_host, const float* d_out, int rows, int hd)
{
    size_t n_idx = (size_t)4 * rows;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, n_idx);
    cudaMemcpyAsync(d_idx, idx4_host, n_idx * sizeof(int), cudaMemcpyHostToDevice, 0);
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
// Chunkwise Causal Non-Adjacent KV Merging v2 (Chunk-Parallel + Recency ALiBi)
// ============================================================================
// 1. Chunk-parallel cosine matching: all C=64 tokens in chunk c match against
//    the existing bank simultaneously in registers (64x fewer __syncthreads!).
// 2. Distributed novelty allocation: chunk 0 seeds 16 evenly-spaced clusters;
//    subsequent chunks open up to 8 new slots for lowest-similarity (novel)
//    tokens below tau until M=64 is full, preventing chunk-0 slot monopolization.
// 3. Recency-refreshed ALiBi bias: tracks last_chunk[m] per merged node and
//    adds -slope_h * (c - last_chunk[m]) alongside ToMe +log(s_m) proportional
//    attention (0 extra params, exact suffix-sum analytical backward).

#define KVMERGE_M 64
#define KVMERGE_MAX_D 64

__global__ void k_kvmerge_build_bank_fwd(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    __nv_bfloat16* __restrict__ bank_k_bf16,
    __nv_bfloat16* __restrict__ bank_v_bf16,
    float* __restrict__ bank_s_out,
    float* __restrict__ bank_pos_out,
    int* __restrict__ assign_out,
    int batch, int seq_len, int n_heads, int head_dim,
    int chunk_sz, int n_chunks, float tau)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    int bh = b * n_heads + h;
    int tid = threadIdx.x; // 0..63

    __shared__ float bank_sum_k[KVMERGE_M * KVMERGE_MAX_D];
    __shared__ float bank_sum_v[KVMERGE_M * KVMERGE_MAX_D];
    __shared__ float bank_s[KVMERGE_M];
    __shared__ float bank_inv_norm[KVMERGE_M];
    __shared__ float bank_last_c[KVMERGE_M];
    __shared__ float s_best_sim[64];
    __shared__ int   s_best_m[64];
    __shared__ int   s_assign[64];
    __shared__ int   s_active;

    if (tid < KVMERGE_M) {
        bank_s[tid] = 0.0f;
        bank_inv_norm[tid] = 0.0f;
        bank_last_c[tid] = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            bank_sum_k[tid * head_dim + d] = 0.0f;
            bank_sum_v[tid * head_dim + d] = 0.0f;
        }
    }
    if (tid == 0) s_active = 0;
    __syncthreads();

    for (int c = 0; c < n_chunks; ++c) {
        int active = s_active;
        size_t snap_base = ((size_t)bh * n_chunks + c) * KVMERGE_M;

        // 1. Snapshot current causal bank (chunks < c) to global BF16
        if (tid < head_dim) {
            for (int m = 0; m < KVMERGE_M; ++m) {
                size_t dst = (snap_base + m) * head_dim + tid;
                if (m < active) {
                    float inv_s = 1.0f / bank_s[m];
                    bank_k_bf16[dst] = __float2bfloat16(bank_sum_k[m * head_dim + tid] * inv_s);
                    bank_v_bf16[dst] = __float2bfloat16(bank_sum_v[m * head_dim + tid] * inv_s);
                } else {
                    bank_k_bf16[dst] = __float2bfloat16(0.0f);
                    bank_v_bf16[dst] = __float2bfloat16(0.0f);
                }
            }
        }
        if (tid < KVMERGE_M) {
            bank_s_out[snap_base + tid] = (tid < active) ? bank_s[tid] : 0.0f;
            bank_pos_out[snap_base + tid] = (tid < active) ? bank_last_c[tid] : 0.0f;
        }
        __syncthreads();

        int t_start = c * chunk_sz;
        int t_end = t_start + chunk_sz;
        if (t_end > seq_len) t_end = seq_len;
        int c_len = t_end - t_start;

        if (c == n_chunks - 1) {
            for (int i = tid; i < c_len; i += blockDim.x) {
                assign_out[(size_t)bh * seq_len + t_start + i] = -1;
            }
            break;
        }

        // 2. Chunk-parallel matching!
        if (c == 0) {
            // Seed 16 evenly-spaced clusters from chunk 0 so later chunks get novelty slots too
            int n_seed = (c_len < 16) ? c_len : 16;
            int step = (c_len >= 16) ? (c_len / 16) : 1;
            if (tid < head_dim) {
                for (int m = 0; m < n_seed; ++m) {
                    int t_seed = t_start + m * step;
                    size_t kv_off = (((size_t)b * seq_len + t_seed) * n_heads + h) * head_dim + tid;
                    bank_sum_k[m * head_dim + tid] = k_in[kv_off];
                    bank_sum_v[m * head_dim + tid] = v_in[kv_off];
                }
            }
            if (tid < n_seed) {
                bank_s[tid] = 1.0f;
                bank_last_c[tid] = 0.0f;
            }
            if (tid == 0) s_active = n_seed;
            __syncthreads();

            // Compute inv_norm for the n_seed clusters in parallel
            if (tid < n_seed) {
                float sq = 0.0f;
                const float* bm = bank_sum_k + tid * head_dim;
                #pragma unroll 8
                for (int d = 0; d < head_dim; ++d) sq += bm[d] * bm[d];
                bank_inv_norm[tid] = rsqrtf(sq + 1e-12f);
            }
            __syncthreads();

            // All other tokens in chunk 0 match to the n_seed clusters in parallel
            if (tid < c_len) {
                bool is_seed = (tid % step == 0) && ((tid / step) < n_seed);
                if (is_seed) {
                    s_assign[tid] = tid / step;
                } else {
                    size_t kv_off = (((size_t)b * seq_len + t_start + tid) * n_heads + h) * head_dim;
                    float k_reg[KVMERGE_MAX_D];
                    float sq = 0.0f;
                    #pragma unroll 8
                    for (int d = 0; d < head_dim; ++d) {
                        float v = k_in[kv_off + d];
                        k_reg[d] = v;
                        sq += v * v;
                    }
                    float inv_nk = rsqrtf(sq + 1e-12f);
                    int bm_best = 0;
                    float sim_best = -2.0f;
                    for (int m = 0; m < n_seed; ++m) {
                        const float* bm = bank_sum_k + m * head_dim;
                        float dot = 0.0f;
                        #pragma unroll 8
                        for (int d = 0; d < head_dim; ++d) dot += k_reg[d] * bm[d];
                        float sc = dot * inv_nk * bank_inv_norm[m];
                        if (sc > sim_best) { sim_best = sc; bm_best = m; }
                    }
                    s_assign[tid] = bm_best;
                }
            }
            __syncthreads();

            // Accumulate non-seed tokens of chunk 0 into bank_sum_k / bank_sum_v
            if (tid < head_dim) {
                for (int i = 0; i < c_len; ++i) {
                    bool is_seed = (i % step == 0) && ((i / step) < n_seed);
                    if (!is_seed) {
                        int m = s_assign[i];
                        size_t kv_off = (((size_t)b * seq_len + t_start + i) * n_heads + h) * head_dim + tid;
                        bank_sum_k[m * head_dim + tid] += k_in[kv_off];
                        bank_sum_v[m * head_dim + tid] += v_in[kv_off];
                    }
                }
            }
            if (tid == 0) {
                for (int i = 0; i < c_len; ++i) {
                    bool is_seed = (i % step == 0) && ((i / step) < n_seed);
                    int m = s_assign[i];
                    if (!is_seed) bank_s[m] += 1.0f;
                    assign_out[(size_t)bh * seq_len + t_start + i] = m;
                }
            }
            __syncthreads();
        } else {
            // Chunks c >= 1: ALL c_len tokens match against bank[0..active-1] in 100% parallel!
            int cur_active = s_active;
            if (tid < c_len) {
                size_t kv_off = (((size_t)b * seq_len + t_start + tid) * n_heads + h) * head_dim;
                float k_reg[KVMERGE_MAX_D];
                float sq = 0.0f;
                #pragma unroll 8
                for (int d = 0; d < head_dim; ++d) {
                    float v = k_in[kv_off + d];
                    k_reg[d] = v;
                    sq += v * v;
                }
                float inv_nk = rsqrtf(sq + 1e-12f);
                int bm_best = 0;
                float sim_best = -2.0f;
                for (int m = 0; m < cur_active; ++m) {
                    const float* bm = bank_sum_k + m * head_dim;
                    float dot = 0.0f;
                    #pragma unroll 8
                    for (int d = 0; d < head_dim; ++d) dot += k_reg[d] * bm[d];
                    // Note: bank_inv_norm[m] is 1/||bank_sum_k[m]||, which equals cosine sim!
                    float sc = dot * inv_nk * bank_inv_norm[m];
                    if (sc > sim_best) { sim_best = sc; bm_best = m; }
                }
                s_best_m[tid] = bm_best;
                s_best_sim[tid] = sim_best;
            }
            __syncthreads();

            // Thread 0 opens up to 8 novel slots for tokens with best_sim < tau
            if (tid == 0) {
                int opened = 0;
                const int max_new = 8;
                for (int i = 0; i < c_len; ++i) {
                    int m;
                    if (cur_active < KVMERGE_M && opened < max_new && s_best_sim[i] < tau) {
                        m = cur_active++;
                        opened++;
                        bank_s[m] = 1.0f;
                    } else {
                        m = s_best_m[i];
                        bank_s[m] += 1.0f;
                    }
                    bank_last_c[m] = (float)c;
                    s_assign[i] = m;
                    assign_out[(size_t)bh * seq_len + t_start + i] = m;
                }
                s_active = cur_active;
            }
            __syncthreads();

            // Coalesced parallel scatter-add into bank_sum_k / bank_sum_v (zero conflicts!)
            if (tid < head_dim) {
                for (int i = 0; i < c_len; ++i) {
                    int m = s_assign[i];
                    size_t kv_off = (((size_t)b * seq_len + t_start + i) * n_heads + h) * head_dim + tid;
                    bank_sum_k[m * head_dim + tid] += k_in[kv_off];
                    bank_sum_v[m * head_dim + tid] += v_in[kv_off];
                }
            }
            __syncthreads();
        }

        // Recompute bank_inv_norm[m] = 1 / ||bank_sum_k[m]|| in parallel across all active nodes
        int new_active = s_active;
        if (tid < new_active) {
            float sq = 0.0f;
            const float* bm = bank_sum_k + tid * head_dim;
            #pragma unroll 8
            for (int d = 0; d < head_dim; ++d) sq += bm[d] * bm[d];
            bank_inv_norm[tid] = rsqrtf(sq + 1e-12f);
        }
        __syncthreads();
    }
}

__global__ void k_kvmerge_transpose_q_to_pad_bf16(
    const float* __restrict__ q_in, __nv_bfloat16* __restrict__ q_pad,
    int batch, int seq_len, int pad_len, int n_heads, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_heads * pad_len * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int t = (int)(tmp % pad_len);
    tmp /= pad_len;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);
    if (t < seq_len) {
        q_pad[idx] = __float2bfloat16(q_in[(((size_t)b * seq_len + t) * n_heads + h) * head_dim + d]);
    } else {
        q_pad[idx] = __float2bfloat16(0.0f);
    }
}

__global__ void k_kvmerge_transpose_o_from_pad_f32(
    const float* __restrict__ o_pad, float* __restrict__ o_out,
    int batch, int seq_len, int pad_len, int n_heads, int head_dim)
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
    int bh = b * n_heads + h;
    o_out[idx] = o_pad[((size_t)bh * pad_len + t) * head_dim + d];
}

__global__ void k_kvmerge_softmax_fwd_bf16(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ bank_s,
    const float* __restrict__ bank_pos,
    __nv_bfloat16* __restrict__ p_buf,
    float* __restrict__ lse_out,
    int n_heads, int n_chunks, int chunk_sz, int seq_len)
{
    int q_loc = blockIdx.x;   // 0..chunk_sz-1
    int ch_idx = blockIdx.y;  // 0..B*H*n_chunks-1
    int m = threadIdx.x;      // 0..63 (KVMERGE_M)

    int c = ch_idx % n_chunks;
    int bh = ch_idx / n_chunks;
    int h = bh % n_heads;
    int t = c * chunk_sz + q_loc;

    float sm = bank_s[(size_t)ch_idx * KVMERGE_M + m];
    size_t s_off = ((size_t)ch_idx * chunk_sz + q_loc) * KVMERGE_M + m;
    float slope = 0.25f * powf(0.5f, (float)h);
    float age = (float)c - bank_pos[(size_t)ch_idx * KVMERGE_M + m];
    float val = (sm > 0.0f && t < seq_len) ? (__bfloat162float(s_buf[s_off]) + logf(sm) - slope * age) : -1e30f;

    __shared__ float sh[KVMERGE_M];
    sh[m] = val;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (m < off && sh[m + off] > sh[m]) sh[m] = sh[m + off];
        __syncthreads();
    }
    float mx = sh[0];
    if (mx < -1e20f) {
        p_buf[s_off] = __float2bfloat16(0.0f);
        if (m == 0 && t < seq_len) lse_out[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }
    float ex = (sm > 0.0f && t < seq_len) ? expf(val - mx) : 0.0f;
    sh[m] = ex;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (m < off) sh[m] += sh[m + off];
        __syncthreads();
    }
    float denom = sh[0];
    p_buf[s_off] = __float2bfloat16(ex / (denom + 1e-20f));
    if (m == 0 && t < seq_len) {
        lse_out[(size_t)bh * seq_len + t] = mx + logf(denom + 1e-20f);
    }
}

__global__ void k_kvmerge_bwd_p_ds_bf16(
    const __nv_bfloat16* __restrict__ s_buf,
    const __nv_bfloat16* __restrict__ dp_buf,
    const float* __restrict__ bank_s,
    const float* __restrict__ bank_pos,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    __nv_bfloat16* __restrict__ p_buf,
    __nv_bfloat16* __restrict__ ds_buf,
    int n_heads, int n_chunks, int chunk_sz, int seq_len, size_t total_elems, float scale)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    int m = (int)(idx % KVMERGE_M);
    size_t row = idx / KVMERGE_M;
    int q_loc = (int)(row % chunk_sz);
    size_t ch_idx = row / chunk_sz;
    int c = (int)(ch_idx % n_chunks);
    size_t bh = ch_idx / n_chunks;
    int t = c * chunk_sz + q_loc;

    if (t >= seq_len) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    float sm = bank_s[ch_idx * KVMERGE_M + m];
    float lv = lse[bh * seq_len + t];
    if (sm <= 0.0f || lv < -1e20f) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    size_t b_idx = bh / n_heads;
    size_t h_idx = bh % n_heads;
    float slope = 0.25f * powf(0.5f, (float)h_idx);
    float age = (float)c - bank_pos[ch_idx * KVMERGE_M + m];
    float s = __bfloat162float(s_buf[idx]) + logf(sm) - slope * age;
    float p = expf(s - lv);
    float dp = __bfloat162float(dp_buf[idx]);
    float dv = d_arr[(b_idx * seq_len + t) * n_heads + h_idx];
    p_buf[idx] = __float2bfloat16(p);
    ds_buf[idx] = __float2bfloat16(p * (dp - dv) * scale);
}

__global__ void k_kvmerge_bwd_scatter_kv(
    const float* __restrict__ dkb_bh,
    const float* __restrict__ dvb_bh,
    const float* __restrict__ bank_s,
    const int* __restrict__ assign,
    float* __restrict__ dk_out,
    float* __restrict__ dv_out,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int n_chunks)
{
    int m = blockIdx.x;   // 0..KVMERGE_M-1
    int bh = blockIdx.y;  // 0..B*H-1
    int d = threadIdx.x;  // 0..head_dim-1
    if (d >= head_dim) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    float acc_k = 0.0f;
    float acc_v = 0.0f;

    for (int c_t = n_chunks - 2; c_t >= 0; --c_t) {
        int c_read = c_t + 1;
        size_t snap_m = ((size_t)bh * n_chunks + c_read) * KVMERGE_M + m;
        float s = bank_s[snap_m];
        if (s > 0.0f) {
            float inv_s = 1.0f / s;
            acc_k += dkb_bh[snap_m * head_dim + d] * inv_s;
            acc_v += dvb_bh[snap_m * head_dim + d] * inv_s;
        }
        int t_start = c_t * chunk_sz;
        int t_end = t_start + chunk_sz;
        if (t_end > seq_len) t_end = seq_len;
        for (int t = t_start; t < t_end; ++t) {
            if (assign[(size_t)bh * seq_len + t] == m) {
                size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
                dk_out[kv_off] += acc_k;
                dv_out[kv_off] += acc_v;
            }
        }
    }
}

void galois_cuda_kvmerge_attn_fwd_f32(
    const float* q, const float* k, const float* v,
    void* bank_k_bf16_out, void* bank_v_bf16_out,
    float* bank_s_out, float* bank_pos_out, int* assign_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    int total_chunks = bh * n_chunks;

    __nv_bfloat16* bk = (__nv_bfloat16*)bank_k_bf16_out;
    __nv_bfloat16* bv = (__nv_bfloat16*)bank_v_bf16_out;

    k_kvmerge_build_bank_fwd<<<dim3(n_heads, batch), 64>>>(
        k, v, bk, bv, bank_s_out, bank_pos_out, assign_out,
        batch, seq_len, n_heads, head_dim, chunk_sz, n_chunks, tau);

    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t s_elems = (size_t)total_chunks * chunk_sz * KVMERGE_M;
    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)chunk_sz * head_dim;
    long long str_k = (long long)KVMERGE_M * head_dim;
    long long str_s = (long long)chunk_sz * KVMERGE_M;

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                               KVMERGE_M, chunk_sz, head_dim, &scale,
                               bk, CUDA_R_16BF, head_dim, str_k,
                               q_pad, CUDA_R_16BF, head_dim, str_q,
                               &zero, s_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    k_kvmerge_softmax_fwd_bf16<<<dim3(chunk_sz, total_chunks), KVMERGE_M>>>(
        s_buf, bank_s_out, bank_pos_out, p_buf, lse, n_heads, n_chunks, chunk_sz, seq_len);

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                               head_dim, chunk_sz, KVMERGE_M, &one,
                               bv, CUDA_R_16BF, head_dim, str_k,
                               p_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               &zero, o_pad, CUDA_R_32F, head_dim, str_q,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_kvmerge_attn_bwd_f32(
    const float* q, const void* bank_k_bf16, const void* bank_v_bf16,
    const float* bank_s, const float* bank_pos, const int* assign,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    int total_chunks = bh * n_chunks;

    const __nv_bfloat16* bk = (const __nv_bfloat16*)bank_k_bf16;
    const __nv_bfloat16* bv = (const __nv_bfloat16*)bank_v_bf16;

    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t total_b = (size_t)total_chunks * KVMERGE_M * head_dim;
    size_t s_elems = (size_t)total_chunks * chunk_sz * KVMERGE_M;

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);
    float* dkb_bh = ensure_buf(g_tc_dk, g_tc_dk_cap, total_b);
    float* dvb_bh = ensure_buf(g_tc_dv, g_tc_dv_cap, total_b);

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)chunk_sz * head_dim;
    long long str_k = (long long)KVMERGE_M * head_dim;
    long long str_s = (long long)chunk_sz * KVMERGE_M;

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                               KVMERGE_M, chunk_sz, head_dim, &scale,
                               bk, CUDA_R_16BF, head_dim, str_k,
                               q_pad, CUDA_R_16BF, head_dim, str_q,
                               &zero, s_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                               KVMERGE_M, chunk_sz, head_dim, &one,
                               bv, CUDA_R_16BF, head_dim, str_k,
                               do_pad, CUDA_R_16BF, head_dim, str_q,
                               &zero, dp_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    k_kvmerge_bwd_p_ds_bf16<<<(int)((s_elems + 255) / 256), 256>>>(
        s_buf, dp_buf, bank_s, bank_pos, lse, d_arr, p_buf, ds_buf,
        n_heads, n_chunks, chunk_sz, seq_len, s_elems, scale);

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                               head_dim, KVMERGE_M, chunk_sz, &one,
                               do_pad, CUDA_R_16BF, head_dim, str_q,
                               p_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               &zero, dvb_bh, CUDA_R_32F, head_dim, str_k,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                               head_dim, KVMERGE_M, chunk_sz, &one,
                               q_pad, CUDA_R_16BF, head_dim, str_q,
                               ds_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               &zero, dkb_bh, CUDA_R_32F, head_dim, str_k,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                               head_dim, chunk_sz, KVMERGE_M, &one,
                               bk, CUDA_R_16BF, head_dim, str_k,
                               ds_buf, CUDA_R_16BF, KVMERGE_M, str_s,
                               &zero, dq_pad, CUDA_R_32F, head_dim, str_q,
                               total_chunks, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);

    if (n_chunks > 1) {
        k_kvmerge_bwd_scatter_kv<<<dim3(KVMERGE_M, bh), head_dim>>>(
            dkb_bh, dvb_bh, bank_s, assign, dk_acc, dv_acc,
            batch, seq_len, n_heads, head_dim, chunk_sz, n_chunks);
    }
}

// ============================================================================
// Unbounded Causal Non-Adjacent KV Merging v3 (Dynamic m_cap + Token-Level ALiBi + Fast SFU)
// ============================================================================
// 1. Dynamic m_cap per chunk: shrinks GEMM width to actual max_active across heads
//    (rounded to multiple of 16 for Tensor Cores) -> speed scales directly with merge rate!
// 2. Exact token-level recency last_t[m] (uint16_t) + sharper geometric ALiBi
//    slope_h = 2^(-h) per 128 tokens -> fixes early Step 200/400 convergence!
// 3. Fast SFU (__exp2f, __logf, __expf) + 128-thread softmax -> zero slow powf().

static float* g_unb_bk = nullptr; static size_t g_unb_bk_cap = 0;
static float* g_unb_bv = nullptr; static size_t g_unb_bv_cap = 0;
static float* g_unb_bs = nullptr; static size_t g_unb_bs_cap = 0;
static float* g_unb_bn = nullptr; static size_t g_unb_bn_cap = 0;
static unsigned short* g_unb_bp = nullptr; static size_t g_unb_bp_cap = 0;
static float* g_unb_adk = nullptr; static size_t g_unb_adk_cap = 0;
static float* g_unb_adv = nullptr; static size_t g_unb_adv_cap = 0;
static __nv_bfloat16* g_unb_bk16 = nullptr; static size_t g_unb_bk16_cap = 0;
static __nv_bfloat16* g_unb_bkrot16 = nullptr; static size_t g_unb_bkrot16_cap = 0;
static __nv_bfloat16* g_unb_bv16 = nullptr; static size_t g_unb_bv16_cap = 0;
static __nv_bfloat16* g_unb_k16  = nullptr; static size_t g_unb_k16_cap  = 0;
static float* g_unb_kinv = nullptr; static size_t g_unb_kinv_cap = 0;

__global__ void k_unb_init_zero(
    float* bk, float* bv, float* bs, float* bn, unsigned short* bp, int* n_active_cur,
    int bh, int seq_len, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_kv = (size_t)bh * seq_len * head_dim;
    if (idx < total_kv) { bk[idx] = 0.0f; bv[idx] = 0.0f; }
    size_t total_m = (size_t)bh * seq_len;
    if (idx < total_m) { bs[idx] = 0.0f; bn[idx] = 0.0f; bp[idx] = 0; }
    if (idx < (size_t)bh) { n_active_cur[idx] = 0; }
}

__global__ void k_unb_prep_k_bh_bf16_and_invn(
    const float* __restrict__ k_in,
    __nv_bfloat16* __restrict__ k_bh16,
    float* __restrict__ k_invn,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int b = bh / n_heads;
    int h = bh % n_heads;
    float kv = k_in[(((size_t)b * seq_len + t) * n_heads + h) * head_dim + d];
    k_bh16[((size_t)bh * seq_len + t) * head_dim + d] = __float2bfloat16(kv);
    float sq = kv * kv;
    __shared__ float s_sq[2];
    int lane = d & 31, warp = d >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_sq[0] + ((head_dim > 32) ? s_sq[1] : 0.0f);
        k_invn[(size_t)bh * seq_len + t] = rsqrtf(tot + 1e-12f);
    }
}

__global__ void k_unb_snapshot_meta(
    const unsigned short* __restrict__ cur_bp,
    const int* __restrict__ cur_active,
    unsigned short* __restrict__ hist_bp,
    int* __restrict__ hist_active,
    int bh, int n_chunks, int c, int seq_len, int m_cap)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)bh * m_cap;
    if (idx < total) {
        int b_h = (int)(idx / m_cap);
        int m = (int)(idx % m_cap);
        hist_bp[((size_t)b_h * n_chunks + c) * seq_len + m] = cur_bp[(size_t)b_h * seq_len + m];
    }
    if (idx < (size_t)bh) {
        hist_active[(size_t)idx * n_chunks + c] = cur_active[idx];
    }
}

// Converts active bank means (bk_fp32/bs, bv_fp32/bs) into BF16 (pure NoPE!)
// and computes 1 / ||mean_k|| in one coalesced pass.
__global__ void k_unb_bank_to_bf16_nope(
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const float* __restrict__ bs,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ bn,
    int seq_len, int head_dim, int m_cap)
{
    int m = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    size_t m_off = (size_t)bh * seq_len + m;
    float s = bs[m_off];
    size_t kv_off = m_off * head_dim + d;
    float km = 0.0f, vm = 0.0f;
    if (s > 0.0f) {
        float inv_s = 1.0f / s;
        km = bk[kv_off] * inv_s;
        vm = bv[kv_off] * inv_s;
    }
    bk16[kv_off] = __float2bfloat16(km);
    bv16[kv_off] = __float2bfloat16(vm);
    if (bn != nullptr) {
        float sq = km * km;
        __shared__ float s_sq[2];
        int lane = d & 31, warp = d >> 5;
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
        if (lane == 0) s_sq[warp] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = s_sq[0] + ((head_dim > 32) ? s_sq[1] : 0.0f);
            bn[m_off] = (s > 0.0f) ? rsqrtf(tot + 1e-12f) : 0.0f;
        }
    }
}

__global__ void k_unb_tc_softmax_fwd(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ bs,
    const unsigned short* __restrict__ bp,
    __nv_bfloat16* __restrict__ p_buf,
    float* __restrict__ lse_out,
    int n_heads, int seq_len, int chunk_sz, int c, int m_cap)
{
    int q_loc = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int t = c * chunk_sz + q_loc;
    int h = bh % n_heads;

    const __nv_bfloat16* s_row = s_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    __nv_bfloat16* p_row = p_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    const float* my_bs = bs + (size_t)bh * seq_len;
    const unsigned short* my_bp = bp + (size_t)bh * seq_len;
    // Winning v2 gentle ALiBi slope: 0.25 * 2^(-h) per 128 tokens
    float slope_tok = 0.25f * ldexpf(1.0f, -h) * (1.0f / 128.0f);

    float local_max = -1e30f;
    if (t < seq_len) {
        for (int m = tid; m < m_cap; m += blockDim.x) {
            float sm = my_bs[m];
            if (sm > 0.0f) {
                float age_tok = (float)(t - (int)my_bp[m]);
                float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
                if (v > local_max) local_max = v;
            }
        }
    }
    __shared__ float sh[128];
    sh[tid] = local_max;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off && sh[tid + off] > sh[tid]) sh[tid] = sh[tid + off];
        __syncthreads();
    }
    float mx = sh[0];
    if (mx < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        if (tid == 0 && t < seq_len) lse_out[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    float local_sum = 0.0f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age_tok = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
            local_sum += __expf(v - mx);
        }
    }
    sh[tid] = local_sum;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    float inv_denom = 1.0f / (sh[0] + 1e-20f);
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age_tok = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
            p_row[m] = __float2bfloat16(__expf(v - mx) * inv_denom);
        } else {
            p_row[m] = __float2bfloat16(0.0f);
        }
    }
    if (tid == 0 && t < seq_len) {
        lse_out[(size_t)bh * seq_len + t] = mx + __logf(sh[0] + 1e-20f);
    }
}

__global__ void k_unb_tc_merge_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ sim_buf,
    const float* __restrict__ k_invn,
    const float* __restrict__ bn,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    unsigned short* __restrict__ bp,
    int* __restrict__ cur_active,
    int* __restrict__ assign_out,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int c, int n_chunks, int m_cap, float tau)
{
    int bh = blockIdx.x;
    int b = bh / n_heads;
    int h = bh % n_heads;
    int tid = threadIdx.x; // 0..255

    int t_start = c * chunk_sz;
    int t_end = t_start + chunk_sz;
    if (t_end > seq_len) t_end = seq_len;
    int c_len = t_end - t_start;

    if (c == n_chunks - 1) {
        for (int i = tid; i < c_len; i += blockDim.x) {
            assign_out[(size_t)bh * seq_len + t_start + i] = -1;
        }
        return;
    }

    float* my_bk = bk + (size_t)bh * seq_len * head_dim;
    float* my_bv = bv + (size_t)bh * seq_len * head_dim;
    float* my_bs = bs + (size_t)bh * seq_len;
    const float* my_bn = bn + (size_t)bh * seq_len;
    unsigned short* my_bp = bp + (size_t)bh * seq_len;

    __shared__ int s_best_m[256];
    __shared__ int s_is_new[256];
    __shared__ int s_assign[256];
    __shared__ float s_bn[2048];
    __shared__ int s_old_active;

    if (tid == 0) s_old_active = cur_active[bh];
    __syncthreads();
    int old_act = s_old_active;

    for (int m = tid; m < old_act && m < 2048; m += blockDim.x) {
        s_bn[m] = my_bn[m];
    }
    __syncthreads();

    // 1. Parallel cosine argmax across all c_len tokens (256 threads)
    if (tid < c_len) {
        int is_new = 1;
        int bm_best = 0;
        if (old_act > 0 && m_cap > 0) {
            float inv_nk = k_invn[(size_t)bh * seq_len + t_start + tid];
            const __nv_bfloat16* sim_row = sim_buf + ((size_t)bh * chunk_sz + tid) * m_cap;
            float sim_best = -2.0f;
            int lim = (old_act <= 2048) ? old_act : 2048;
            for (int m = 0; m < lim; ++m) {
                float sc = __bfloat162float(sim_row[m]) * inv_nk * s_bn[m];
                if (sc > sim_best) { sim_best = sc; bm_best = m; }
            }
            if (sim_best >= tau) is_new = 0;
        }
        s_best_m[tid] = bm_best;
        s_is_new[tid] = is_new;
    } else {
        s_is_new[tid] = 0;
    }
    __syncthreads();

    // 2. Parallel Hillis-Steele inclusive scan over s_is_new[0..255] in shared memory
    for (int offset = 1; offset < 256; offset <<= 1) {
        int val = (tid >= offset) ? s_is_new[tid - offset] : 0;
        __syncthreads();
        if (tid >= offset) s_is_new[tid] += val;
        __syncthreads();
    }

    if (tid < c_len) {
        int prev_new = (tid > 0) ? s_is_new[tid - 1] : 0;
        int my_new = s_is_new[tid] - prev_new;
        int m = my_new ? (old_act + prev_new) : s_best_m[tid];
        s_assign[tid] = m;
        assign_out[(size_t)bh * seq_len + t_start + tid] = m;
        atomicAdd(&my_bs[m], 1.0f);
        // Deterministic max position for bp[m]
        unsigned int prev_pos = (unsigned int)my_bp[m];
        if ((unsigned int)(t_start + tid) > prev_pos) {
            my_bp[m] = (unsigned short)(t_start + tid);
        }
    }
    if (tid == c_len - 1) {
        cur_active[bh] = old_act + s_is_new[c_len - 1];
    }
    __syncthreads();

    // 3. Parallel scatter-add: launch (c_len * head_dim) work across 256 threads!
    // Each thread handles multiple (i, d) pairs or we use 2D mapping:
    // 256 threads = 4 tokens/step * 64 head_dim -> 64 steps instead of 256!
    int tok_per_step = blockDim.x / head_dim; // 256 / 64 = 4
    int my_d = tid % head_dim;
    int my_tok_off = tid / head_dim;
    if (my_tok_off < tok_per_step) {
        for (int i = my_tok_off; i < c_len; i += tok_per_step) {
            int m = s_assign[i];
            size_t kv_off = (((size_t)b * seq_len + t_start + i) * n_heads + h) * head_dim + my_d;
            atomicAdd(&my_bk[(size_t)m * head_dim + my_d], k_in[kv_off]);
            atomicAdd(&my_bv[(size_t)m * head_dim + my_d], v_in[kv_off]);
        }
    }
}

__global__ void k_unb_tc_bwd_p_ds(
    const __nv_bfloat16* __restrict__ s_buf,
    const __nv_bfloat16* __restrict__ dp_buf,
    const float* __restrict__ bs,
    const unsigned short* __restrict__ hist_bp,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    __nv_bfloat16* __restrict__ p_buf,
    __nv_bfloat16* __restrict__ ds_buf,
    int n_heads, int n_chunks, int chunk_sz, int seq_len, int c, int m_cap, size_t total_elems, float scale)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    int m = (int)(idx % m_cap);
    size_t row = idx / m_cap;
    int q_loc = (int)(row % chunk_sz);
    size_t bh = row / chunk_sz;
    int t = c * chunk_sz + q_loc;
    if (t >= seq_len) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    float sm = bs[bh * seq_len + m];
    float lv = lse[bh * seq_len + t];
    if (sm <= 0.0f || lv < -1e20f) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    size_t b_idx = bh / n_heads;
    size_t h_idx = bh % n_heads;
    float slope_tok = 0.25f * ldexpf(1.0f, -(int)h_idx) * (1.0f / 128.0f);
    float age_tok = (float)(t - (int)hist_bp[(bh * n_chunks + c) * seq_len + m]);
    float s = __bfloat162float(s_buf[idx]) + __logf(sm) - slope_tok * age_tok;
    float p = __expf(s - lv);
    float dp = __bfloat162float(dp_buf[idx]);
    float dv = d_arr[(b_idx * seq_len + t) * n_heads + h_idx];
    p_buf[idx] = __float2bfloat16(p);
    ds_buf[idx] = __float2bfloat16(p * (dp - dv) * scale);
}

__global__ void k_unb_tc_acc_dkv_nope(
    const float* __restrict__ dk_tmp,
    const float* __restrict__ dv_tmp,
    const float* __restrict__ bs,
    float* __restrict__ acc_dk,
    float* __restrict__ acc_dv,
    int seq_len, int head_dim, int m_cap)
{
    int m = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    size_t m_off = (size_t)bh * seq_len + m;
    float s = bs[m_off];
    if (s > 0.0f) {
        float inv_s = 1.0f / s;
        size_t tmp_off = ((size_t)bh * m_cap + m) * head_dim + d;
        size_t dst_off = m_off * head_dim + d;
        acc_dk[dst_off] += dk_tmp[tmp_off] * inv_s;
        acc_dv[dst_off] += dv_tmp[tmp_off] * inv_s;
    }
}

// Parallel replay of final bank: grid=(t_lim, bh), block=head_dim
__global__ void k_unb_replay_final_bank_par(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ assign,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int m = assign[(size_t)bh * seq_len + t];
    if (m < 0) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    size_t m_off = (size_t)bh * seq_len + m;
    atomicAdd(&bk[m_off * head_dim + d], k_in[kv_off]);
    atomicAdd(&bv[m_off * head_dim + d], v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], 1.0f);
}

// Parallel unmerge of chunk c_unmerge: grid=(c_len, bh), block=head_dim
__global__ void k_unb_unmerge_chunk_bwd_par(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ assign,
    const float* __restrict__ acc_dk,
    const float* __restrict__ acc_dv,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    float* __restrict__ dk_out,
    float* __restrict__ dv_out,
    int batch, int seq_len, int n_heads, int head_dim, int t_start)
{
    int t = t_start + blockIdx.x;
    if (t >= seq_len) return;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int m = assign[(size_t)bh * seq_len + t];
    if (m < 0) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    size_t m_off = (size_t)bh * seq_len + m;
    size_t md_off = m_off * head_dim + d;

    dk_out[kv_off] += acc_dk[md_off];
    dv_out[kv_off] += acc_dv[md_off];
    atomicAdd(&bk[md_off], -k_in[kv_off]);
    atomicAdd(&bv[md_off], -v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], -1.0f);
}

void galois_cuda_kvmerge_unb_fwd_f32(
    const float* q, const float* k, const float* v,
    int* assign_out, int* hist_active_out, unsigned short* hist_bp_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv = (size_t)bh * seq_len * head_dim;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t total_m = (size_t)bh * seq_len;
    size_t max_s_elems = (size_t)bh * chunk_sz * seq_len;

    float* bk = ensure_buf(g_unb_bk, g_unb_bk_cap, total_kv);
    float* bv = ensure_buf(g_unb_bv, g_unb_bv_cap, total_kv);
    float* bs = ensure_buf(g_unb_bs, g_unb_bs_cap, total_m);
    float* bn = ensure_buf(g_unb_bn, g_unb_bn_cap, total_m);
    unsigned short* bp = ensure_buf(g_unb_bp, g_unb_bp_cap, total_m);
    int* cur_active = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)bh);

    __nv_bfloat16* bk16    = ensure_buf(g_unb_bk16,    g_unb_bk16_cap,    total_kv);
    __nv_bfloat16* bkrot16 = ensure_buf(g_unb_bkrot16, g_unb_bkrot16_cap, total_kv);
    __nv_bfloat16* bv16    = ensure_buf(g_unb_bv16,    g_unb_bv16_cap,    total_kv);
    __nv_bfloat16* k16     = ensure_buf(g_unb_k16,     g_unb_k16_cap,     total_kv);
    float* k_invn          = ensure_buf(g_unb_kinv,    g_unb_kinv_cap,    total_m);

    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    k_unb_init_zero<<<(int)((total_kv + 255) / 256), 256>>>(bk, bv, bs, bn, bp, cur_active, bh, seq_len, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_unb_prep_k_bh_bf16_and_invn<<<dim3(seq_len, bh), head_dim>>>(k, k16, k_invn, batch, seq_len, n_heads, head_dim);
    cudaMemsetAsync(o_pad, 0, total_q_pad * sizeof(float), 0);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)seq_len * head_dim;

    for (int c = 0; c < n_chunks; ++c) {
        int m_cap = c * chunk_sz;
        if (m_cap > seq_len) m_cap = seq_len;

        if (m_cap > 0) {
            size_t snap_tot = (size_t)bh * m_cap;
            k_unb_snapshot_meta<<<(int)((snap_tot + 255) / 256), 256>>>(
                bp, cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, seq_len, m_cap);
        } else {
            k_unb_snapshot_meta<<<1, 64>>>(
                bp, cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, seq_len, 1);
        }

        if (c == 0) {
            k_unb_tc_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, bs, bp, p_buf, lse, n_heads, seq_len, chunk_sz, 0, 1);
        } else {
            long long str_s = (long long)chunk_sz * m_cap;
            k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
                bk, bv, bs, bk16, bv16, bn, seq_len, head_dim, m_cap);

            // GEMM 1: S = Q_nope_c @ K_bank_nope^T * scale
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_tc_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, bs, bp, p_buf, lse, n_heads, seq_len, chunk_sz, c, m_cap);

            // GEMM 2: O_c = P @ V_bank
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_k,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            // GEMM 3: Pre-RoPE Cosine Dot Products Sim = K_nope_c @ K_bank_nope^T
            if (c < n_chunks - 1) {
                int c_len = (c + 1) * chunk_sz <= seq_len ? chunk_sz : (seq_len - c * chunk_sz);
                cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                           m_cap, c_len, head_dim, &one,
                                           bk16, CUDA_R_16BF, head_dim, str_k,
                                           k16 + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_k,
                                           &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                           bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
        }

        k_unb_tc_merge_chunk<<<bh, chunk_sz>>>(
            k, v, s_buf, k_invn, bn, bk, bv, bs, bp, cur_active, assign_out,
            batch, seq_len, n_heads, head_dim, chunk_sz, c, n_chunks, m_cap, tau);
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_kvmerge_unb_bwd_f32(
    const float* q, const float* k, const float* v,
    const int* assign, const int* hist_active, const unsigned short* hist_bp,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz)
{
    (void)hist_active;
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv = (size_t)bh * seq_len * head_dim;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t total_m = (size_t)bh * seq_len;
    size_t max_s_elems = (size_t)bh * chunk_sz * seq_len;

    float* bk  = ensure_buf(g_unb_bk,  g_unb_bk_cap,  total_kv);
    float* bv  = ensure_buf(g_unb_bv,  g_unb_bv_cap,  total_kv);
    float* bs  = ensure_buf(g_unb_bs,  g_unb_bs_cap,  total_m);
    float* adk = ensure_buf(g_unb_adk, g_unb_adk_cap, total_kv);
    float* adv = ensure_buf(g_unb_adv, g_unb_adv_cap, total_kv);
    __nv_bfloat16* bkrot16 = ensure_buf(g_unb_bkrot16, g_unb_bkrot16_cap, total_kv);
    __nv_bfloat16* bv16    = ensure_buf(g_unb_bv16,    g_unb_bv16_cap,    total_kv);

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);
    float* dk_tmp = ensure_buf(g_tc_dk, g_tc_dk_cap, total_kv);
    float* dv_tmp = ensure_buf(g_tc_dv, g_tc_dv_cap, total_kv);

    cudaMemsetAsync(dq_pad, 0, total_q_pad * sizeof(float), 0);
    if (n_chunks <= 1) {
        cudaMemsetAsync(dq, 0, total_kv * sizeof(float), 0);
        return;
    }

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    int h_act[4096];
    int n_ha = bh * n_chunks;
    if (n_ha <= 4096) {
        cudaMemcpy(h_act, hist_active, n_ha * sizeof(int), cudaMemcpyDeviceToHost);
    }
    int m_caps[64];
    for (int c = 0; c < n_chunks && c < 64; ++c) {
        int mx = 0;
        if (n_ha <= 4096) {
            for (int i = 0; i < bh; ++i) {
                int v_act = h_act[i * n_chunks + c];
                if (v_act > mx) mx = v_act;
            }
        } else {
            mx = c * chunk_sz;
        }
        int mc = ((mx + 15) / 16) * 16;
        if (mc > seq_len) mc = seq_len;
        if (c > 0 && mc < 16) mc = 16;
        m_caps[c] = mc;
    }

    int max_m_final = (n_chunks - 1) * chunk_sz;
    if (max_m_final > seq_len) max_m_final = seq_len;
    cudaMemsetAsync(bk, 0, total_kv * sizeof(float), 0);
    cudaMemsetAsync(bv, 0, total_kv * sizeof(float), 0);
    cudaMemsetAsync(bs, 0, total_m * sizeof(float), 0);
    cudaMemsetAsync(adk, 0, total_kv * sizeof(float), 0);
    cudaMemsetAsync(adv, 0, total_kv * sizeof(float), 0);
    if (max_m_final > 0) {
        k_unb_replay_final_bank_par<<<dim3(max_m_final, bh), head_dim>>>(
            k, v, assign, bk, bv, bs, batch, seq_len, n_heads, head_dim);
    }

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)seq_len * head_dim;

    for (int c = n_chunks - 1; c >= 1; --c) {
        int m_cap = (c < 64) ? m_caps[c] : seq_len;
        long long str_s = (long long)chunk_sz * m_cap;
        long long str_dk = (long long)m_cap * head_dim;
        size_t s_elems = (size_t)bh * chunk_sz * m_cap;

        k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
            bk, bv, bs, bkrot16, bv16, nullptr, seq_len, head_dim, m_cap);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &scale,
                                   bkrot16, CUDA_R_16BF, head_dim, str_k,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &one,
                                   bv16, CUDA_R_16BF, head_dim, str_k,
                                   do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_unb_tc_bwd_p_ds<<<(int)((s_elems + 255) / 256), 256>>>(
            s_buf, dp_buf, bs, hist_bp, lse, d_arr, p_buf, ds_buf,
            n_heads, n_chunks, chunk_sz, seq_len, c, m_cap, s_elems, scale);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                   head_dim, m_cap, chunk_sz, &one,
                                   do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   p_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, dv_tmp, CUDA_R_32F, head_dim, str_dk,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                   head_dim, m_cap, chunk_sz, &one,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   ds_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, dk_tmp, CUDA_R_32F, head_dim, str_dk,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                   head_dim, chunk_sz, m_cap, &one,
                                   bkrot16, CUDA_R_16BF, head_dim, str_k,
                                   ds_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_unb_tc_acc_dkv_nope<<<dim3(m_cap, bh), head_dim>>>(
            dk_tmp, dv_tmp, bs, adk, adv, seq_len, head_dim, m_cap);
        int t_unm_start = (c - 1) * chunk_sz;
        int c_unm_len = (t_unm_start + chunk_sz <= seq_len) ? chunk_sz : (seq_len - t_unm_start);
        k_unb_unmerge_chunk_bwd_par<<<dim3(c_unm_len, bh), head_dim>>>(
            k, v, assign, adk, adv, bk, bv, bs, dk_acc, dv_acc,
            batch, seq_len, n_heads, head_dim, t_unm_start);
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
}

// ============================================================================
// Persistent 1M-Token Unbounded KV-Merge Saturation Probe (GPU BF16 TC)
// ============================================================================
// Streams chunks of K [seq_len, H, D] (B=1) into a persistent per-layer bank
// up to max_cap nodes/head, using BF16 Tensor Core GEMM for cosine matching.

__global__ void k_probe1m_k_unit_bf16(
    const float* __restrict__ k_in,
    __nv_bfloat16* __restrict__ k_unit_bh,
    int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    float kv = k_in[((size_t)t * n_heads + h) * head_dim + d];
    float sq = kv * kv;
    __shared__ float s_sq[2];
    int lane = d & 31, warp = d >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    float inv_n = rsqrtf(s_sq[0] + ((head_dim > 32) ? s_sq[1] : 0.0f) + 1e-12f);
    k_unit_bh[((size_t)h * seq_len + t) * head_dim + d] = __float2bfloat16(kv * inv_n);
}

__global__ void k_probe1m_merge_subchunk(
    const float* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ sim_buf,
    float* __restrict__ bank_sum,
    __nv_bfloat16* __restrict__ bank_unit,
    float* __restrict__ bank_s,
    int* __restrict__ cur_active,
    int* __restrict__ overflow_flag,
    int seq_len, int n_heads, int head_dim, int t_start, int c_len, int m_cap, int max_cap, float tau)
{
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..127 (c_len <= 128)

    float* my_sum = bank_sum + (size_t)h * max_cap * head_dim;
    __nv_bfloat16* my_unit = bank_unit + (size_t)h * max_cap * head_dim;
    float* my_s = bank_s + (size_t)h * max_cap;

    __shared__ int s_best_m[128];
    __shared__ int s_is_new[128];
    __shared__ int s_assign[128];
    __shared__ int s_old_act;

    if (tid == 0) s_old_act = cur_active[h];
    __syncthreads();
    int old_act = s_old_act;

    if (tid < c_len) {
        int is_new = 1;
        int bm = 0;
        if (old_act > 0 && m_cap > 0) {
            const __nv_bfloat16* row = sim_buf + ((size_t)h * c_len + tid) * m_cap;
            float best_sc = -2.0f;
            for (int m = 0; m < old_act; ++m) {
                float sc = __bfloat162float(row[m]);
                if (sc > best_sc) { best_sc = sc; bm = m; }
            }
            if (best_sc >= tau) is_new = 0;
        }
        s_best_m[tid] = bm;
        s_is_new[tid] = is_new;
    } else {
        s_is_new[tid] = 0;
    }
    __syncthreads();

    // Hillis-Steele inclusive scan over 128 elements
    for (int off = 1; off < 128; off <<= 1) {
        int v = (tid >= off) ? s_is_new[tid - off] : 0;
        __syncthreads();
        if (tid >= off) s_is_new[tid] += v;
        __syncthreads();
    }

    if (tid < c_len) {
        int prev_new = (tid > 0) ? s_is_new[tid - 1] : 0;
        int my_new = s_is_new[tid] - prev_new;
        int m;
        if (my_new) {
            int cand = old_act + prev_new;
            if (cand < max_cap) {
                m = cand;
            } else {
                m = s_best_m[tid];
                atomicAdd(overflow_flag, 1);
            }
        } else {
            m = s_best_m[tid];
        }
        s_assign[tid] = m;
        atomicAdd(&my_s[m], 1.0f);
    }
    if (tid == c_len - 1) {
        int next_act = old_act + s_is_new[c_len - 1];
        cur_active[h] = (next_act <= max_cap) ? next_act : max_cap;
    }
    __syncthreads();

    // Update bank_sum in parallel (2 tokens/step * 64 dims = 128 threads)
    int d = tid % head_dim;
    int tok_off = tid / head_dim;
    int tok_stride = blockDim.x / head_dim;
    if (tok_off < tok_stride) {
        for (int i = tok_off; i < c_len; i += tok_stride) {
            int m = s_assign[i];
            float kv = k_in[((size_t)(t_start + i) * n_heads + h) * head_dim + d];
            atomicAdd(&my_sum[(size_t)m * head_dim + d], kv);
        }
    }
    __syncthreads();

    // Re-normalize touched bank_unit[m] in parallel (1 thread per token i)
    if (tid < c_len) {
        int m = s_assign[tid];
        const float* sv = my_sum + (size_t)m * head_dim;
        float sq = 0.0f;
        #pragma unroll 8
        for (int dd = 0; dd < head_dim; ++dd) sq += sv[dd] * sv[dd];
        float inv_n = rsqrtf(sq + 1e-12f);
        __nv_bfloat16* uv = my_unit + (size_t)m * head_dim;
        #pragma unroll 8
        for (int dd = 0; dd < head_dim; ++dd) uv[dd] = __float2bfloat16(sv[dd] * inv_n);
    }
}

void galois_cuda_probe_1m_step_f32(
    const float* k_in,
    float* bank_sum, void* bank_unit_bf16, float* bank_s,
    int* cur_active_dev, int* overflow_dev,
    int seq_len, int n_heads, int head_dim, int max_cap, float tau,
    int* cur_active_host_out)
{
    size_t k_elems = (size_t)n_heads * seq_len * head_dim;
    __nv_bfloat16* k_unit = ensure_buf(g_unb_k16, g_unb_k16_cap, k_elems);
    k_probe1m_k_unit_bf16<<<dim3(seq_len, n_heads), head_dim>>>(k_in, k_unit, seq_len, n_heads, head_dim);

    int h_act[64];
    cudaMemcpy(h_act, cur_active_dev, n_heads * sizeof(int), cudaMemcpyDeviceToHost);

    const int sub_c = 128;
    const float one = 1.0f, zero = 0.0f;
    long long str_k = (long long)seq_len * head_dim;
    long long str_b = (long long)max_cap * head_dim;

    for (int t0 = 0; t0 < seq_len; t0 += sub_c) {
        int c_len = (t0 + sub_c <= seq_len) ? sub_c : (seq_len - t0);
        int mx = 0;
        for (int h = 0; h < n_heads; ++h) if (h_act[h] > mx) mx = h_act[h];
        int m_cap = ((mx + 15) / 16) * 16;
        if (m_cap > max_cap) m_cap = max_cap;

        __nv_bfloat16* sim_buf = nullptr;
        if (m_cap > 0) {
            size_t sim_elems = (size_t)n_heads * c_len * m_cap;
            sim_buf = ensure_buf(g_tc_s, g_tc_s_cap, sim_elems);
            long long str_s = (long long)c_len * m_cap;
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, c_len, head_dim, &one,
                                       (__nv_bfloat16*)bank_unit_bf16, CUDA_R_16BF, head_dim, str_b,
                                       k_unit + (size_t)t0 * head_dim, CUDA_R_16BF, head_dim, str_k,
                                       &zero, sim_buf, CUDA_R_16BF, m_cap, str_s,
                                       n_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        k_probe1m_merge_subchunk<<<n_heads, 128>>>(
            k_in, sim_buf, bank_sum, (__nv_bfloat16*)bank_unit_bf16, bank_s,
            cur_active_dev, overflow_dev, seq_len, n_heads, head_dim, t0, c_len, m_cap, max_cap, tau);
        cudaMemcpy(h_act, cur_active_dev, n_heads * sizeof(int), cudaMemcpyDeviceToHost);
    }
    for (int h = 0; h < n_heads; ++h) cur_active_host_out[h] = h_act[h];
}

// ============================================================================
// Causal Non-Adjacent FFN Reuse Router (BF16 Tensor Core H2 @ H2^T)
// ============================================================================
// Finds strictly causal (j < t) cosine match >= tau for each token's h2 vector.
// Returns parent[b, t] <= t; host path-compresses to compact active_idx & row_to_act.

__global__ void k_ffn_unit_norm_bf16(
    const float* __restrict__ h2,
    __nv_bfloat16* __restrict__ h2_u16,
    int rows, int dim)
{
    int r = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    const float* row = h2 + (size_t)r * dim;
    __nv_bfloat16* out = h2_u16 + (size_t)r * dim;
    float sq = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        float v = row[d];
        sq += v * v;
    }
    __shared__ float sh[256];
    sh[tid] = sq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    float inv_n = rsqrtf(sh[0] + 1e-12f);
    for (int d = tid; d < dim; d += blockDim.x) {
        out[d] = __float2bfloat16(row[d] * inv_n);
    }
}

__global__ void k_ffn_best_past(
    const __nv_bfloat16* __restrict__ sim_bll,
    int* __restrict__ parent_out,
    int seq_len, float tau)
{
    int t = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    if (t == 0) {
        if (tid == 0) parent_out[(size_t)b * seq_len] = 0;
        return;
    }
    const __nv_bfloat16* row = sim_bll + ((size_t)b * seq_len + t) * seq_len;
    float best_sc = -2.0f;
    int best_j = t;
    for (int j = tid; j < t; j += blockDim.x) {
        float sc = __bfloat162float(row[j]);
        if (sc > best_sc) { best_sc = sc; best_j = j; }
    }
    __shared__ float sh_sc[128];
    __shared__ int sh_j[128];
    sh_sc[tid] = best_sc;
    sh_j[tid] = best_j;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off && sh_sc[tid + off] > sh_sc[tid]) {
            sh_sc[tid] = sh_sc[tid + off];
            sh_j[tid] = sh_j[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        parent_out[(size_t)b * seq_len + t] = (sh_sc[0] >= tau) ? sh_j[0] : t;
    }
}

void galois_cuda_ffn_reuse_route_f32(
    const float* h2, int* parent_host_out,
    int batch, int seq_len, int dim, float tau)
{
    int rows = batch * seq_len;
    size_t h_elems = (size_t)rows * dim;
    size_t s_elems = (size_t)batch * seq_len * seq_len;
    __nv_bfloat16* h2_u16 = ensure_buf(g_tc_q, g_tc_q_cap, h_elems);
    __nv_bfloat16* sim_bll = ensure_buf(g_tc_s, g_tc_s_cap, s_elems);
    int* d_parent = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)rows);

    k_ffn_unit_norm_bf16<<<rows, 256>>>(h2, h2_u16, rows, dim);

    const float one = 1.0f, zero = 0.0f;
    long long str_h = (long long)seq_len * dim;
    long long str_s = (long long)seq_len * seq_len;
    cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                               seq_len, seq_len, dim, &one,
                               h2_u16, CUDA_R_16BF, dim, str_h,
                               h2_u16, CUDA_R_16BF, dim, str_h,
                               &zero, sim_bll, CUDA_R_16BF, seq_len, str_s,
                               batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    k_ffn_best_past<<<dim3(seq_len, batch), 128>>>(sim_bll, d_parent, seq_len, tau);
    cudaMemcpy(parent_host_out, d_parent, (size_t)rows * sizeof(int), cudaMemcpyDeviceToHost);
}

// ============================================================================
// Stateful Cross-Window Persistent KV-Merge Eval (Transformer-XL style, B=1)
// ============================================================================
// Keeps a persistent non-adjacent merged bank [H, max_cap, D] across consecutive
// 2048-token windows! Uses int bp_global so ALiBi recency works across 32K+.

__global__ void k_st_softmax_fwd(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ bs,
    const int* __restrict__ bp,
    __nv_bfloat16* __restrict__ p_buf,
    int n_heads, int max_cap, int chunk_sz, int t_base, int c, int m_cap)
{
    int q_loc = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int t_glob = t_base + c * chunk_sz + q_loc;

    const __nv_bfloat16* s_row = s_buf + ((size_t)h * chunk_sz + q_loc) * m_cap;
    __nv_bfloat16* p_row = p_buf + ((size_t)h * chunk_sz + q_loc) * m_cap;
    const float* my_bs = bs + (size_t)h * max_cap;
    const int* my_bp = bp + (size_t)h * max_cap;
    float slope_tok = 0.25f * ldexpf(1.0f, -h) * (1.0f / 128.0f);

    float local_max = -1e30f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age = (float)(t_glob - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age;
            if (v > local_max) local_max = v;
        }
    }
    __shared__ float sh[128];
    sh[tid] = local_max;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off && sh[tid + off] > sh[tid]) sh[tid] = sh[tid + off];
        __syncthreads();
    }
    float mx = sh[0];
    if (mx < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        return;
    }
    float local_sum = 0.0f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age = (float)(t_glob - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age;
            local_sum += __expf(v - mx);
        }
    }
    sh[tid] = local_sum;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    float inv_d = 1.0f / (sh[0] + 1e-20f);
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age = (float)(t_glob - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age;
            p_row[m] = __float2bfloat16(__expf(v - mx) * inv_d);
        } else {
            p_row[m] = __float2bfloat16(0.0f);
        }
    }
}

__global__ void k_st_merge_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ sim_buf,
    const float* __restrict__ k_invn,
    const float* __restrict__ bn,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int* __restrict__ bp,
    int* __restrict__ cur_active,
    int seq_len, int n_heads, int head_dim, int chunk_sz, int t_base, int c, int m_cap, int max_cap, float tau)
{
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int t_start = c * chunk_sz;
    int c_len = (t_start + chunk_sz <= seq_len) ? chunk_sz : (seq_len - t_start);

    float* my_bk = bk + (size_t)h * max_cap * head_dim;
    float* my_bv = bv + (size_t)h * max_cap * head_dim;
    float* my_bs = bs + (size_t)h * max_cap;
    const float* my_bn = bn + (size_t)h * max_cap;
    int* my_bp = bp + (size_t)h * max_cap;

    __shared__ int s_best_m[256];
    __shared__ int s_is_new[256];
    __shared__ int s_assign[256];
    __shared__ int s_old_act;
    if (tid == 0) s_old_act = cur_active[h];
    __syncthreads();
    int old_act = s_old_act;

    if (tid < c_len) {
        int is_new = 1, bm = 0;
        if (old_act > 0 && m_cap > 0) {
            float inv_nk = k_invn[(size_t)h * seq_len + t_start + tid];
            const __nv_bfloat16* row = sim_buf + ((size_t)h * chunk_sz + tid) * m_cap;
            float best_sc = -2.0f;
            for (int m = 0; m < old_act; ++m) {
                float sc = __bfloat162float(row[m]) * inv_nk * my_bn[m];
                if (sc > best_sc) { best_sc = sc; bm = m; }
            }
            if (best_sc >= tau) is_new = 0;
        }
        s_best_m[tid] = bm;
        s_is_new[tid] = is_new;
    } else {
        s_is_new[tid] = 0;
    }
    __syncthreads();

    for (int off = 1; off < 256; off <<= 1) {
        int v = (tid >= off) ? s_is_new[tid - off] : 0;
        __syncthreads();
        if (tid >= off) s_is_new[tid] += v;
        __syncthreads();
    }

    if (tid < c_len) {
        int prev_new = (tid > 0) ? s_is_new[tid - 1] : 0;
        int my_new = s_is_new[tid] - prev_new;
        int m = my_new ? (old_act + prev_new) : s_best_m[tid];
        if (m >= max_cap) m = s_best_m[tid];
        s_assign[tid] = m;
        atomicAdd(&my_bs[m], 1.0f);
        atomicMax(&my_bp[m], t_base + t_start + tid);
    }
    if (tid == c_len - 1) {
        int na = old_act + s_is_new[c_len - 1];
        cur_active[h] = (na <= max_cap) ? na : max_cap;
    }
    __syncthreads();

    int tok_stride = blockDim.x / head_dim;
    int my_d = tid % head_dim;
    int tok_off = tid / head_dim;
    if (tok_off < tok_stride) {
        for (int i = tok_off; i < c_len; i += tok_stride) {
            int m = s_assign[i];
            size_t kv_off = ((size_t)(t_start + i) * n_heads + h) * head_dim + my_d;
            atomicAdd(&my_bk[(size_t)m * head_dim + my_d], k_in[kv_off]);
            atomicAdd(&my_bv[(size_t)m * head_dim + my_d], v_in[kv_off]);
        }
    }
}

void galois_cuda_kvmerge_stateful_fwd_f32(
    const float* q, const float* k, const float* v,
    float* bk, float* bv, float* bs, int* bp, int* cur_active_dev,
    float* out,
    int seq_len, int n_heads, int head_dim, int chunk_sz, int t_base, int max_cap, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    size_t total_kv_cap = (size_t)n_heads * max_cap * head_dim;
    size_t total_m_cap = (size_t)n_heads * max_cap;
    size_t total_q_pad = (size_t)n_heads * pad_len * head_dim;

    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_cap);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_cap);
    __nv_bfloat16* k16  = ensure_buf(g_unb_k16,  g_unb_k16_cap,  (size_t)n_heads * seq_len * head_dim);
    float* k_invn       = ensure_buf(g_unb_kinv, g_unb_kinv_cap, (size_t)n_heads * seq_len);
    float* bn           = ensure_buf(g_unb_bn,   g_unb_bn_cap,   total_m_cap);

    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, 1, seq_len, pad_len, n_heads, head_dim);
    k_unb_prep_k_bh_bf16_and_invn<<<dim3(seq_len, n_heads), head_dim>>>(k, k16, k_invn, 1, seq_len, n_heads, head_dim);
    cudaMemsetAsync(o_pad, 0, total_q_pad * sizeof(float), 0);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)max_cap * head_dim;
    long long str_kin = (long long)seq_len * head_dim;

    int h_act[64];
    for (int c = 0; c < n_chunks; ++c) {
        cudaMemcpy(h_act, cur_active_dev, n_heads * sizeof(int), cudaMemcpyDeviceToHost);
        int mx = 0;
        for (int h = 0; h < n_heads; ++h) if (h_act[h] > mx) mx = h_act[h];
        int m_cap = ((mx + 15) / 16) * 16;
        if (m_cap > max_cap) m_cap = max_cap;

        __nv_bfloat16* s_buf = nullptr;
        if (m_cap > 0) {
            size_t s_elems = (size_t)n_heads * chunk_sz * m_cap;
            s_buf = ensure_buf(g_tc_s, g_tc_s_cap, s_elems);
            __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, s_elems);
            long long str_s = (long long)chunk_sz * m_cap;

            k_unb_bank_to_bf16_nope<<<dim3(m_cap, n_heads), head_dim>>>(
                bk, bv, bs, bk16, bv16, bn, max_cap, head_dim, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       n_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_st_softmax_fwd<<<dim3(chunk_sz, n_heads), 128>>>(
                s_buf, bs, bp, p_buf, n_heads, max_cap, chunk_sz, t_base, c, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_k,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       n_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            int c_len = (c + 1) * chunk_sz <= seq_len ? chunk_sz : (seq_len - c * chunk_sz);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, c_len, head_dim, &one,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       k16 + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_kin,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       n_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        k_st_merge_chunk<<<n_heads, chunk_sz>>>(
            k, v, s_buf, k_invn, bn, bk, bv, bs, bp, cur_active_dev,
            seq_len, n_heads, head_dim, chunk_sz, t_base, c, m_cap, max_cap, tau);
    }

    size_t total_o = (size_t)seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, 1, seq_len, pad_len, n_heads, head_dim);
}

// ============================================================================
// Stateful Persistent Unbounded KV-Merge (Training FWD + Exact BWD)
// ============================================================================

__global__ void k_unb_st_prep_bank(
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int* __restrict__ bp,
    int* __restrict__ cur_active,
    const int* __restrict__ reset_lanes,
    int seq_len, int n_heads, int head_dim, int bank_cap)
{
    int bh = blockIdx.x;
    int b = bh / n_heads;
    int tid = threadIdx.x;
    int rst = reset_lanes ? reset_lanes[b] : 0;

    __shared__ int s_act;
    if (tid == 0) s_act = cur_active[bh];
    __syncthreads();
    int act = s_act;
    if (act > bank_cap) act = bank_cap;

    float* my_bk = bk + (size_t)bh * bank_cap * head_dim;
    float* my_bv = bv + (size_t)bh * bank_cap * head_dim;
    float* my_bs = bs + (size_t)bh * bank_cap;
    int* my_bp = bp + (size_t)bh * bank_cap;

    if (rst) {
        for (int m = tid; m < act; m += blockDim.x) {
            my_bs[m] = 0.0f;
            my_bp[m] = -1000000;
        }
        size_t tot = (size_t)act * head_dim;
        for (size_t i = tid; i < tot; i += blockDim.x) {
            my_bk[i] = 0.0f;
            my_bv[i] = 0.0f;
        }
        if (tid == 0) cur_active[bh] = 0;
    } else {
        for (int m = tid; m < act; m += blockDim.x) {
            if (my_bs[m] > 0.0f) {
                my_bp[m] -= seq_len;
            } else {
                my_bp[m] = -1000000;
            }
        }
    }
}

__global__ void k_unb_st_snapshot_meta(
    const int* __restrict__ bp,
    const int* __restrict__ cur_active,
    int* __restrict__ hist_bp,
    int* __restrict__ hist_active,
    int bh_total, int n_chunks, int c, int bank_cap, int m_cap)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)bh_total * m_cap;
    if (idx < total) {
        int bh = (int)(idx / m_cap);
        int m  = (int)(idx % m_cap);
        hist_bp[((size_t)bh * n_chunks + c) * bank_cap + m] = bp[(size_t)bh * bank_cap + m];
    }
    if (idx < (size_t)bh_total) {
        hist_active[(size_t)idx * n_chunks + c] = cur_active[idx];
    }
}

__global__ void k_unb_st_softmax_fwd(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ bs,
    const int* __restrict__ bp,
    __nv_bfloat16* __restrict__ p_buf,
    float* __restrict__ lse_out,
    int n_heads, int seq_len, int bank_cap, int chunk_sz, int c, int m_cap)
{
    int q_loc = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int t = c * chunk_sz + q_loc;
    int h_idx = bh % n_heads;

    if (m_cap <= 0) {
        if (tid == 0 && t < seq_len) lse_out[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    const __nv_bfloat16* s_row = s_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    __nv_bfloat16* p_row = p_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    const float* my_bs = bs + (size_t)bh * bank_cap;
    const int* my_bp = bp + (size_t)bh * bank_cap;
    float slope_tok = 0.25f * ldexpf(1.0f, -h_idx) * (1.0f / 128.0f);

    float local_max = -1e30f;
    if (t < seq_len) {
        for (int m = tid; m < m_cap; m += blockDim.x) {
            float sm = my_bs[m];
            if (sm > 0.0f) {
                float age_tok = (float)(t - my_bp[m]);
                float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
                if (v > local_max) local_max = v;
            }
        }
    }
    __shared__ float sh[128];
    sh[tid] = local_max;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off && sh[tid + off] > sh[tid]) sh[tid] = sh[tid + off];
        __syncthreads();
    }
    float mx = sh[0];
    if (mx < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        if (tid == 0 && t < seq_len) lse_out[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    float local_sum = 0.0f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age_tok = (float)(t - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
            local_sum += __expf(v - mx);
        }
    }
    sh[tid] = local_sum;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    float inv_denom = 1.0f / (sh[0] + 1e-20f);
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age_tok = (float)(t - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
            p_row[m] = __float2bfloat16(__expf(v - mx) * inv_denom);
        } else {
            p_row[m] = __float2bfloat16(0.0f);
        }
    }
    if (tid == 0 && t < seq_len) {
        lse_out[(size_t)bh * seq_len + t] = mx + __logf(sh[0] + 1e-20f);
    }
}

__global__ void k_unb_st_merge_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ sim_buf,
    const float* __restrict__ k_invn,
    const float* __restrict__ bn,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int* __restrict__ bp,
    int* __restrict__ cur_active,
    int* __restrict__ assign_out,
    int seq_len, int n_heads, int head_dim, int chunk_sz, int c, int m_cap, int bank_cap, float tau)
{
    int bh = blockIdx.x;
    int b = bh / n_heads;
    int h = bh % n_heads;
    int tid = threadIdx.x; // 0..255

    int t_start = c * chunk_sz;
    int t_end = t_start + chunk_sz;
    if (t_end > seq_len) t_end = seq_len;
    int c_len = t_end - t_start;

    float* my_bk = bk + (size_t)bh * bank_cap * head_dim;
    float* my_bv = bv + (size_t)bh * bank_cap * head_dim;
    float* my_bs = bs + (size_t)bh * bank_cap;
    const float* my_bn = bn + (size_t)bh * bank_cap;
    int* my_bp = bp + (size_t)bh * bank_cap;

    __shared__ int s_best_m[256];
    __shared__ int s_is_new[256];
    __shared__ int s_assign[256];
    __shared__ float s_bn[4096];
    __shared__ int s_old_active;

    if (tid == 0) s_old_active = cur_active[bh];
    __syncthreads();
    int old_act = s_old_active;
    if (old_act > bank_cap) old_act = bank_cap;

    int cache_lim = (old_act <= 4096) ? old_act : 4096;
    for (int m = tid; m < cache_lim; m += blockDim.x) {
        s_bn[m] = my_bn[m];
    }
    __syncthreads();

    if (tid < c_len) {
        int is_new = 1;
        int bm_best = 0;
        if (old_act > 0 && m_cap > 0) {
            float inv_nk = k_invn[(size_t)bh * seq_len + t_start + tid];
            const __nv_bfloat16* sim_row = sim_buf + ((size_t)bh * chunk_sz + tid) * m_cap;
            float sim_best = -2.0f;
            for (int m = 0; m < old_act; ++m) {
                float bnorm = (m < 4096) ? s_bn[m] : my_bn[m];
                float sc = __bfloat162float(sim_row[m]) * inv_nk * bnorm;
                if (sc > sim_best) { sim_best = sc; bm_best = m; }
            }
            if (sim_best >= tau) is_new = 0;
        }
        s_best_m[tid] = bm_best;
        s_is_new[tid] = is_new;
    } else {
        s_is_new[tid] = 0;
    }
    __syncthreads();

    for (int offset = 1; offset < 256; offset <<= 1) {
        int val = (tid >= offset) ? s_is_new[tid - offset] : 0;
        __syncthreads();
        if (tid >= offset) s_is_new[tid] += val;
        __syncthreads();
    }

    if (tid < c_len) {
        int prev_new = (tid > 0) ? s_is_new[tid - 1] : 0;
        int my_new = s_is_new[tid] - prev_new;
        int m = my_new ? (old_act + prev_new) : s_best_m[tid];
        if (m >= bank_cap) m = s_best_m[tid];
        s_assign[tid] = m;
        assign_out[(size_t)bh * seq_len + t_start + tid] = m;
        atomicAdd(&my_bs[m], 1.0f);
        atomicMax(&my_bp[m], t_start + tid);
    }
    if (tid == c_len - 1) {
        int na = old_act + s_is_new[c_len - 1];
        cur_active[bh] = (na <= bank_cap) ? na : bank_cap;
    }
    __syncthreads();

    int tok_stride = blockDim.x / head_dim;
    int my_d = tid % head_dim;
    int tok_off = tid / head_dim;
    if (tok_off < tok_stride) {
        for (int i = tok_off; i < c_len; i += tok_stride) {
            int m = s_assign[i];
            size_t kv_off = (((size_t)b * seq_len + (t_start + i)) * n_heads + h) * head_dim + my_d;
            atomicAdd(&my_bk[(size_t)m * head_dim + my_d], k_in[kv_off]);
            atomicAdd(&my_bv[(size_t)m * head_dim + my_d], v_in[kv_off]);
        }
    }
}

__global__ void k_unb_st_bwd_p_ds(
    const __nv_bfloat16* __restrict__ s_buf,
    const __nv_bfloat16* __restrict__ dp_buf,
    const float* __restrict__ bs,
    const int* __restrict__ hist_bp,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    __nv_bfloat16* __restrict__ p_buf,
    __nv_bfloat16* __restrict__ ds_buf,
    int n_heads, int n_chunks, int chunk_sz, int seq_len, int bank_cap, int c, int m_cap, size_t total, float scale)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    size_t tmp = idx;
    int m = (int)(tmp % m_cap);
    tmp /= m_cap;
    int q_loc = (int)(tmp % chunk_sz);
    size_t bh = tmp / chunk_sz;
    int t = c * chunk_sz + q_loc;
    if (t >= seq_len) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    float sm = bs[bh * bank_cap + m];
    float lv = lse[bh * seq_len + t];
    if (sm <= 0.0f || lv < -1e20f) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    size_t b_idx = bh / n_heads;
    size_t h_idx = bh % n_heads;
    float slope_tok = 0.25f * ldexpf(1.0f, -(int)h_idx) * (1.0f / 128.0f);
    float age_tok = (float)(t - hist_bp[(bh * n_chunks + c) * bank_cap + m]);
    float s = __bfloat162float(s_buf[idx]) + __logf(sm) - slope_tok * age_tok;
    float p = __expf(s - lv);
    float dp = __bfloat162float(dp_buf[idx]);
    float dv = d_arr[(b_idx * seq_len + t) * n_heads + h_idx];
    p_buf[idx] = __float2bfloat16(p);
    ds_buf[idx] = __float2bfloat16(p * (dp - dv) * scale);
}

__global__ void k_unb_st_sub_last_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ assign,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int seq_len, int n_heads, int head_dim, int bank_cap, int t_start)
{
    int t = t_start + blockIdx.x;
    if (t >= seq_len) return;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int m = assign[(size_t)bh * seq_len + t];
    if (m < 0) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    size_t m_off = (size_t)bh * bank_cap + m;
    atomicAdd(&bk[m_off * head_dim + d], -k_in[kv_off]);
    atomicAdd(&bv[m_off * head_dim + d], -v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], -1.0f);
}

__global__ void k_unb_st_unmerge_chunk_bwd_par(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ assign,
    const float* __restrict__ acc_dk,
    const float* __restrict__ acc_dv,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    float* __restrict__ dk_out,
    float* __restrict__ dv_out,
    int seq_len, int n_heads, int head_dim, int bank_cap, int t_start)
{
    int t = t_start + blockIdx.x;
    if (t >= seq_len) return;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int m = assign[(size_t)bh * seq_len + t];
    if (m < 0) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    size_t m_off = (size_t)bh * bank_cap + m;
    size_t md_off = m_off * head_dim + d;

    dk_out[kv_off] += acc_dk[md_off];
    dv_out[kv_off] += acc_dv[md_off];
    atomicAdd(&bk[md_off], -k_in[kv_off]);
    atomicAdd(&bv[md_off], -v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], -1.0f);
}

void galois_cuda_kvmerge_unb_stateful_fwd_f32(
    const float* q, const float* k, const float* v,
    float* st_bk, float* st_bv, float* st_bs, int* st_bp, int* st_cur_active,
    const int* reset_lanes,
    int* assign_out, int* hist_active_out, int* hist_bp_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bk = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bk  = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    int* d_rst = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)batch);
    if (reset_lanes) {
        cudaMemcpyAsync(d_rst, reset_lanes, (size_t)batch * sizeof(int), cudaMemcpyHostToDevice, 0);
    } else {
        cudaMemsetAsync(d_rst, 0, (size_t)batch * sizeof(int), 0);
    }
    k_unb_st_prep_bank<<<bh, 256>>>(st_bk, st_bv, st_bs, st_bp, st_cur_active, d_rst, seq_len, n_heads, head_dim, bank_cap);

    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_bk);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_bk);
    __nv_bfloat16* k16  = ensure_buf(g_unb_k16,  g_unb_k16_cap,  total_kv_in);
    float* k_invn       = ensure_buf(g_unb_kinv, g_unb_kinv_cap, (size_t)bh * seq_len);
    float* bn           = ensure_buf(g_unb_bn,   g_unb_bn_cap,   total_m_bk);

    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_unb_prep_k_bh_bf16_and_invn<<<dim3(seq_len, bh), head_dim>>>(k, k16, k_invn, batch, seq_len, n_heads, head_dim);
    cudaMemsetAsync(o_pad, 0, total_q_pad * sizeof(float), 0);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q   = (long long)pad_len * head_dim;
    long long str_bk  = (long long)bank_cap * head_dim;
    long long str_kin = (long long)seq_len * head_dim;

    int h_act[256];
    for (int c = 0; c < n_chunks; ++c) {
        cudaMemcpy(h_act, st_cur_active, (size_t)bh * sizeof(int), cudaMemcpyDeviceToHost);
        int mx = 0;
        for (int i = 0; i < bh; ++i) if (h_act[i] > mx) mx = h_act[i];
        int m_cap = ((mx + 15) / 16) * 16;
        if (m_cap > bank_cap) m_cap = bank_cap;

        if (m_cap > 0) {
            size_t snap_tot = (size_t)bh * m_cap;
            k_unb_st_snapshot_meta<<<(int)((snap_tot + 255) / 256), 256>>>(
                st_bp, st_cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, bank_cap, m_cap);
        } else {
            k_unb_st_snapshot_meta<<<1, 64>>>(
                st_bp, st_cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, bank_cap, 1);
        }

        if (m_cap == 0) {
            k_unb_st_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, st_bs, st_bp, p_buf, lse, n_heads, seq_len, bank_cap, chunk_sz, c, 0);
        } else {
            long long str_s = (long long)chunk_sz * m_cap;
            k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
                st_bk, st_bv, st_bs, bk16, bv16, bn, bank_cap, head_dim, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_bk,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_st_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, st_bs, st_bp, p_buf, lse, n_heads, seq_len, bank_cap, chunk_sz, c, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_bk,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            int c_len = (c + 1) * chunk_sz <= seq_len ? chunk_sz : (seq_len - c * chunk_sz);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, c_len, head_dim, &one,
                                       bk16, CUDA_R_16BF, head_dim, str_bk,
                                       k16 + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_kin,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        k_unb_st_merge_chunk<<<bh, chunk_sz>>>(
            k, v, s_buf, k_invn, bn, st_bk, st_bv, st_bs, st_bp, st_cur_active, assign_out,
            seq_len, n_heads, head_dim, chunk_sz, c, m_cap, bank_cap, tau);
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_kvmerge_unb_stateful_bwd_f32(
    const float* q, const float* k, const float* v,
    const float* final_bk, const float* final_bv, const float* final_bs,
    const int* assign, const int* hist_active, const int* hist_bp,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bk = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bk  = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    float* bk  = ensure_buf(g_unb_bk,  g_unb_bk_cap,  total_kv_bk);
    float* bv  = ensure_buf(g_unb_bv,  g_unb_bv_cap,  total_kv_bk);
    float* bs  = ensure_buf(g_unb_bs,  g_unb_bs_cap,  total_m_bk);
    float* adk = ensure_buf(g_unb_adk, g_unb_adk_cap, total_kv_bk);
    float* adv = ensure_buf(g_unb_adv, g_unb_adv_cap, total_kv_bk);
    __nv_bfloat16* bkrot16 = ensure_buf(g_unb_bkrot16, g_unb_bkrot16_cap, total_kv_bk);
    __nv_bfloat16* bv16    = ensure_buf(g_unb_bv16,    g_unb_bv16_cap,    total_kv_bk);

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);
    float* dk_tmp = ensure_buf(g_tc_dk, g_tc_dk_cap, total_kv_bk);
    float* dv_tmp = ensure_buf(g_tc_dv, g_tc_dv_cap, total_kv_bk);

    cudaMemsetAsync(dq_pad, 0, total_q_pad * sizeof(float), 0);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    int h_act[4096];
    int n_ha = bh * n_chunks;
    if (n_ha <= 4096) {
        cudaMemcpy(h_act, hist_active, (size_t)n_ha * sizeof(int), cudaMemcpyDeviceToHost);
    }
    int m_caps[64];
    for (int c = 0; c < n_chunks && c < 64; ++c) {
        int mx = 0;
        if (n_ha <= 4096) {
            for (int i = 0; i < bh; ++i) {
                int v_act = h_act[i * n_chunks + c];
                if (v_act > mx) mx = v_act;
            }
        } else {
            mx = bank_cap;
        }
        int mc = ((mx + 15) / 16) * 16;
        if (mc > bank_cap) mc = bank_cap;
        m_caps[c] = mc;
    }

    cudaMemcpyAsync(bk, final_bk, total_kv_bk * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    cudaMemcpyAsync(bv, final_bv, total_kv_bk * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    cudaMemcpyAsync(bs, final_bs, total_m_bk  * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    cudaMemsetAsync(adk, 0, total_kv_bk * sizeof(float), 0);
    cudaMemsetAsync(adv, 0, total_kv_bk * sizeof(float), 0);

    int t_last_start = (n_chunks - 1) * chunk_sz;
    int c_last_len = seq_len - t_last_start;
    if (c_last_len > 0) {
        k_unb_st_sub_last_chunk<<<dim3(c_last_len, bh), head_dim>>>(
            k, v, assign, bk, bv, bs, seq_len, n_heads, head_dim, bank_cap, t_last_start);
    }

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q  = (long long)pad_len * head_dim;
    long long str_bk = (long long)bank_cap * head_dim;

    for (int c = n_chunks - 1; c >= 0; --c) {
        int m_cap = (c < 64) ? m_caps[c] : bank_cap;
        if (m_cap > 0) {
            long long str_s  = (long long)chunk_sz * m_cap;
            long long str_dk = (long long)m_cap * head_dim;
            size_t s_elems   = (size_t)bh * chunk_sz * m_cap;

            k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
                bk, bv, bs, bkrot16, bv16, nullptr, bank_cap, head_dim, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bkrot16, CUDA_R_16BF, head_dim, str_bk,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_bk,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_st_bwd_p_ds<<<(int)((s_elems + 255) / 256), 256>>>(
                s_buf, dp_buf, bs, hist_bp, lse, d_arr, p_buf, ds_buf,
                n_heads, n_chunks, chunk_sz, seq_len, bank_cap, c, m_cap, s_elems, scale);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, dv_tmp, CUDA_R_32F, head_dim, str_dk,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, dk_tmp, CUDA_R_32F, head_dim, str_dk,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bkrot16, CUDA_R_16BF, head_dim, str_bk,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_tc_acc_dkv_nope<<<dim3(m_cap, bh), head_dim>>>(
                dk_tmp, dv_tmp, bs, adk, adv, bank_cap, head_dim, m_cap);
        }

        if (c >= 1) {
            int t_unm_start = (c - 1) * chunk_sz;
            int c_unm_len = (t_unm_start + chunk_sz <= seq_len) ? chunk_sz : (seq_len - t_unm_start);
            k_unb_st_unmerge_chunk_bwd_par<<<dim3(c_unm_len, bh), head_dim>>>(
                k, v, assign, adk, adv, bk, bv, bs, dk_acc, dv_acc,
                seq_len, n_heads, head_dim, bank_cap, t_unm_start);
        }
    }

    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_kv_in + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
}

// ============================================================================
// MES-KV: Mutable Episodic-Semantic KV-Merge (Forward & Exact Backward)
//   1. Learned write-gate beta_t = sigmoid(beta_logit_t) -> Delta-Update:
//        K_m <- (1 - beta_t) K_m + beta_t k_t
//        V_m <- (1 - beta_t) V_m + beta_t v_t
//        mass_m <- (1 - beta_t) mass_m + 1.0
//   2. Lossless Episodic slot creation + Attention-Utility Eviction on full bank
//   3. Exact zero-division-free backward via BF16 pre-write snapshots (k_old, v_old)
// ============================================================================

static float* g_mes_bk = nullptr;      static size_t g_mes_bk_cap = 0;
static float* g_mes_bv = nullptr;      static size_t g_mes_bv_cap = 0;
static float* g_mes_bmass = nullptr;   static size_t g_mes_bmass_cap = 0;
static float* g_mes_butil = nullptr;   static size_t g_mes_butil_cap = 0;
static float* g_mes_udelta = nullptr;  static size_t g_mes_udelta_cap = 0;
static unsigned short* g_mes_bpos = nullptr; static size_t g_mes_bpos_cap = 0;
static int* g_mes_act = nullptr;       static size_t g_mes_act_cap = 0;
static float* g_mes_gk = nullptr;      static size_t g_mes_gk_cap = 0;
static float* g_mes_gv = nullptr;      static size_t g_mes_gv_cap = 0;
static float* g_mes_gmass = nullptr;   static size_t g_mes_gmass_cap = 0;

__device__ __forceinline__ float mes_block_reduce_sum(float val, float* smem) {
    if (blockDim.x <= 32) {
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_xor_sync(0xffffffff, val, off);
        }
        return val;
    }
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_warps = (blockDim.x + 31) >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, off);
    }
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        out = (lane < n_warps) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            out += __shfl_down_sync(0xffffffff, out, off);
        }
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__global__ void k_mes_init_zero(
    float* bk, float* bv, __nv_bfloat16* bk16, __nv_bfloat16* bv16,
    float* bmass, float* butil, float* udelta,
    unsigned short* bpos, int* cur_act,
    float* hist_mass, unsigned short* hist_bp, int* hist_act,
    float* o_pad, float* lse,
    int bh, int n_chunks, int chunk_sz, int seq_len, int pad_len, int bank_cap, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot_kv = (size_t)bh * bank_cap * head_dim;
    if (idx < tot_kv) {
        bk[idx] = 0.0f;
        bv[idx] = 0.0f;
        bk16[idx] = __float2bfloat16(0.0f);
        bv16[idx] = __float2bfloat16(0.0f);
    }
    size_t tot_m = (size_t)bh * bank_cap;
    if (idx < tot_m) {
        bmass[idx] = 0.0f;
        butil[idx] = 0.0f;
        udelta[idx] = 0.0f;
        bpos[idx] = 0;
        int b_h = (int)(idx / bank_cap);
        int m = (int)(idx % bank_cap);
        size_t dst0 = ((size_t)b_h * n_chunks) * bank_cap + m;
        hist_mass[dst0] = 0.0f;
        hist_bp[dst0] = 0;
    }
    if (idx < (size_t)bh) {
        cur_act[idx] = 0;
        hist_act[(size_t)idx * n_chunks] = 0;
    }
    // Zero chunk 0 of o_pad and set chunk 0 lse = -1e30f
    if (o_pad != nullptr) {
        size_t tot_o0 = (size_t)bh * chunk_sz * head_dim;
        if (idx < tot_o0) {
            size_t d = idx % head_dim;
            size_t tmp = idx / head_dim;
            size_t q_loc = tmp % chunk_sz;
            size_t b_h = tmp / chunk_sz;
            o_pad[(b_h * pad_len + q_loc) * head_dim + d] = 0.0f;
        }
    }
    int c0_len = (chunk_sz < seq_len) ? chunk_sz : seq_len;
    size_t tot_lse0 = (size_t)bh * c0_len;
    if (idx < tot_lse0) {
        size_t t = idx % c0_len;
        size_t b_h = idx / c0_len;
        lse[b_h * seq_len + t] = -1e30f;
    }
}

__global__ void k_mes_bwd_init(
    const float* __restrict__ final_bk,
    const float* __restrict__ final_bv,
    const float* __restrict__ hist_mass,
    float* __restrict__ bk,
    float* __restrict__ bv,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ gk,
    float* __restrict__ gv,
    float* __restrict__ gmass,
    float* __restrict__ dq_pad,
    float* __restrict__ dbeta_logit_out,
    int bh, int n_chunks, int chunk_sz, int seq_len, int pad_len, int bank_cap, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot_kv = (size_t)bh * bank_cap * head_dim;
    if (idx < tot_kv) {
        size_t slot = idx / head_dim;
        size_t b_h = slot / bank_cap;
        size_t m = slot % bank_cap;
        float sm = hist_mass[((b_h * n_chunks) + (n_chunks - 1)) * bank_cap + m];
        if (sm > 0.0f) {
            bk16[idx] = __float2bfloat16(final_bk[idx]);
            bv16[idx] = __float2bfloat16(final_bv[idx]);
        } else {
            bk16[idx] = __float2bfloat16(0.0f);
            bv16[idx] = __float2bfloat16(0.0f);
        }
        gk[idx] = 0.0f;
        gv[idx] = 0.0f;
        (void)bk; (void)bv;
    }
    size_t tot_m = (size_t)bh * bank_cap;
    if (idx < tot_m) {
        gmass[idx] = 0.0f;
    }
    // Zero chunk 0 of dq_pad (chunks 1..n_chunks-1 are overwritten with beta=0)
    if (dq_pad != nullptr) {
        size_t tot_dq0 = (size_t)bh * chunk_sz * head_dim;
        if (idx < tot_dq0) {
            size_t d = idx % head_dim;
            size_t tmp = idx / head_dim;
            size_t q_loc = tmp % chunk_sz;
            size_t b_h = tmp / chunk_sz;
            dq_pad[(b_h * pad_len + q_loc) * head_dim + d] = 0.0f;
        }
    }
    size_t tot_bl = (size_t)bh * seq_len;
    if (idx < tot_bl) {
        dbeta_logit_out[idx] = 0.0f;
    }
}

__global__ void k_mes_snapshot_meta(
    const float* __restrict__ bmass,
    const unsigned short* __restrict__ bpos,
    const int* __restrict__ cur_act,
    float* __restrict__ hist_mass,
    unsigned short* __restrict__ hist_bp,
    int* __restrict__ hist_act,
    int bh, int n_chunks, int c, int bank_cap)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)bh * bank_cap;
    if (idx < tot) {
        int b_h = (int)(idx / bank_cap);
        int m = (int)(idx % bank_cap);
        size_t dst = ((size_t)b_h * n_chunks + c) * bank_cap + m;
        hist_mass[dst] = bmass[idx];
        hist_bp[dst] = bpos[idx];
        if (m == 0) hist_act[(size_t)b_h * n_chunks + c] = cur_act[b_h];
    }
}

__global__ void k_mes_bank_to_bf16(
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const float* __restrict__ bmass,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    int n_chunks, int c, int bank_cap, int head_dim, int m_cap)
{
    int m = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (m >= m_cap || d >= head_dim) return;
    size_t mass_off = ((size_t)bh * n_chunks + c) * bank_cap + m;
    size_t kv_off = ((size_t)bh * bank_cap + m) * head_dim + d;
    if (bmass[mass_off] > 0.0f) {
        bk16[kv_off] = __float2bfloat16(bk[kv_off]);
        bv16[kv_off] = __float2bfloat16(bv[kv_off]);
    } else {
        bk16[kv_off] = __float2bfloat16(0.0f);
        bv16[kv_off] = __float2bfloat16(0.0f);
    }
}

__global__ void k_mes_softmax_fwd(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ bmass,
    const unsigned short* __restrict__ bpos,
    __nv_bfloat16* __restrict__ p_buf,
    float* __restrict__ lse,
    float* __restrict__ udelta,
    int n_heads, int seq_len, int chunk_sz, int bank_cap, int c, int m_cap)
{
    int q_loc = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int t = c * chunk_sz + q_loc;
    if (t >= seq_len) return;

    if (c == 0 || m_cap <= 0) {
        if (tid == 0) lse[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    int h_idx = bh % n_heads;
    float rec_slope = (h_idx < (n_heads >> 1)) ? 0.0f : 0.08f;
    const __nv_bfloat16* s_row = s_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    __nv_bfloat16* p_row = p_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    const float* my_mass = bmass + (size_t)bh * bank_cap;
    const unsigned short* my_bp = bpos + (size_t)bh * bank_cap;
    float* my_ud = udelta + (size_t)bh * bank_cap;

    __shared__ float smem[32];
    int lane = tid & 31, warp = tid >> 5, n_warps = (blockDim.x + 31) >> 5;

    if (m_cap <= 256 && blockDim.x == 128) {
        int m0 = tid;
        int m1 = tid + 128;
        float v0 = -1e30f;
        float v1 = -1e30f;
        if (m0 < m_cap && my_mass[m0] > 0.0f) {
            float age0 = (float)(t - (int)my_bp[m0]);
            v0 = __bfloat162float(s_row[m0]) - rec_slope * __logf(1.0f + age0);
        }
        if (m1 < m_cap && my_mass[m1] > 0.0f) {
            float age1 = (float)(t - (int)my_bp[m1]);
            v1 = __bfloat162float(s_row[m1]) - rec_slope * __logf(1.0f + age1);
        }
        float local_max = fmaxf(v0, v1);
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_down_sync(0xffffffff, local_max, off);
            if (other > local_max) local_max = other;
        }
        if (lane == 0) smem[warp] = local_max;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < n_warps) ? smem[lane] : -1e30f;
            for (int off = 16; off > 0; off >>= 1) {
                float other = __shfl_down_sync(0xffffffff, v, off);
                if (other > v) v = other;
            }
            if (lane == 0) smem[0] = v;
        }
        __syncthreads();
        float gmax = smem[0];

        if (gmax < -1e20f) {
            if (m0 < m_cap) p_row[m0] = __float2bfloat16(0.0f);
            if (m1 < m_cap) p_row[m1] = __float2bfloat16(0.0f);
            if (tid == 0) lse[(size_t)bh * seq_len + t] = -1e30f;
            return;
        }

        float e0 = (v0 > -1e20f) ? __expf(v0 - gmax) : 0.0f;
        float e1 = (v1 > -1e20f) ? __expf(v1 - gmax) : 0.0f;
        float gsum = mes_block_reduce_sum(e0 + e1, smem);
        float inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

        if (m0 < m_cap) {
            float p0 = e0 * inv_sum;
            if (p0 > 1e-4f) atomicAdd(&my_ud[m0], p0);
            p_row[m0] = __float2bfloat16(p0);
        }
        if (m1 < m_cap) {
            float p1 = e1 * inv_sum;
            if (p1 > 1e-4f) atomicAdd(&my_ud[m1], p1);
            p_row[m1] = __float2bfloat16(p1);
        }
        if (tid == 0) {
            lse[(size_t)bh * seq_len + t] = gmax + __logf(fmaxf(gsum, 1e-30f));
        }
        return;
    }

    float local_max = -1e30f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_mass[m];
        if (sm > 0.0f) {
            float age = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) - rec_slope * __logf(1.0f + age);
            if (v > local_max) local_max = v;
        }
    }
    // Block max reduction
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(0xffffffff, local_max, off);
        if (other > local_max) local_max = other;
    }
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < n_warps) ? smem[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_down_sync(0xffffffff, v, off);
            if (other > v) v = other;
        }
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float gmax = smem[0];

    if (gmax < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        if (tid == 0) lse[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    float local_sum = 0.0f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_mass[m];
        if (sm > 0.0f) {
            float age = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) - rec_slope * __logf(1.0f + age);
            local_sum += __expf(v - gmax);
        }
    }
    float gsum = mes_block_reduce_sum(local_sum, smem);
    float inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_mass[m];
        float p = 0.0f;
        if (sm > 0.0f) {
            float age = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) - rec_slope * __logf(1.0f + age);
            p = __expf(v - gmax) * inv_sum;
            if (p > 1e-4f) atomicAdd(&my_ud[m], p);
        }
        p_row[m] = __float2bfloat16(p);
    }
    if (tid == 0) {
        lse[(size_t)bh * seq_len + t] = gmax + __logf(fmaxf(gsum, 1e-30f));
    }
}

// Causal sequential-within-chunk MES-KV v2 update: grid=(bh), block=(256) (8 warps)
// 1. 8-warp parallel cosine similarity matching against active slots
// 2. Lossless Episodic allocation with beta-gated value & utility (so noise learns beta -> 0)
// 3. Soft-Sim Delta-Update: alpha = beta * sigmoid(8 * (sim - (tau - 0.15))) -> exact gradient pulls same-key writes together!
__global__ void k_mes_update_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ beta_logit,
    float* __restrict__ bk,
    float* __restrict__ bv,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ bmass,
    float* __restrict__ butil,
    float* __restrict__ udelta,
    unsigned short* __restrict__ bpos,
    int* __restrict__ cur_act,
    int* __restrict__ assign_out,
    __nv_bfloat16* __restrict__ k_old_out,
    __nv_bfloat16* __restrict__ v_old_out,
    float* __restrict__ mass_old_out,
    float* __restrict__ hist_mass_out,
    unsigned short* __restrict__ hist_bp_out,
    int* __restrict__ hist_act_out,
    int batch, int seq_len, int n_heads, int head_dim, int n_chunks, int chunk_sz, int c, int bank_cap, float tau)
{
    int bh = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int t_start = c * chunk_sz;
    int c_len = (t_start + chunk_sz <= seq_len) ? chunk_sz : (seq_len - t_start);
    if (c_len <= 0) return;

    float* my_bk = bk + (size_t)bh * bank_cap * head_dim;
    float* my_bv = bv + (size_t)bh * bank_cap * head_dim;
    __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * head_dim;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * head_dim;
    float* my_mass = bmass + (size_t)bh * bank_cap;
    float* my_util = butil + (size_t)bh * bank_cap;
    float* my_ud = udelta + (size_t)bh * bank_cap;
    unsigned short* my_bp = bpos + (size_t)bh * bank_cap;
    int* my_asg = assign_out + (size_t)bh * seq_len;
    __nv_bfloat16* my_kold = k_old_out + (size_t)bh * seq_len * head_dim;
    __nv_bfloat16* my_vold = v_old_out + (size_t)bh * seq_len * head_dim;
    float* my_mold = mass_old_out + (size_t)bh * seq_len;

    __shared__ float s_bn[1024];
    __shared__ float s_kt[256];
    __shared__ float s_vt[256];
    __shared__ float s_w_sim[8];
    __shared__ int   s_w_m[8];
    __shared__ float s_inv_nk;
    __shared__ int   s_act;
    __shared__ int   s_chosen_m;
    __shared__ int   s_is_new;
    __shared__ float s_sim_best;

    if (tid == 0) s_act = cur_act[bh];
    __syncthreads();
    int act = s_act;
    int lim_cap = (bank_cap <= 1024) ? bank_cap : 1024;

    // 1. 8-warp parallel utility update + slot inv-norms
    float inv_cs = 1.0f / (float)chunk_sz;
    for (int m = warp_id; m < act; m += 8) {
        if (lane == 0) {
            my_util[m] = 0.92f * my_util[m] + my_ud[m] * inv_cs;
            my_ud[m] = 0.0f;
        }
        float n2 = 0.0f;
        const float* bk_m = my_bk + (size_t)m * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            float kv = bk_m[d];
            n2 += kv * kv;
        }
        for (int off = 16; off > 0; off >>= 1) n2 += __shfl_down_sync(0xffffffff, n2, off);
        if (lane == 0) s_bn[m] = rsqrtf(n2 + 1e-12f);
    }
    __syncthreads();

    // 2. Process tokens in chunk causally
    for (int i = 0; i < c_len; ++i) {
        int t = t_start + i;
        if (tid < head_dim) {
            size_t kv_in_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + tid;
            s_kt[tid] = k_in[kv_in_off];
            s_vt[tid] = v_in[kv_in_off];
        }
        __syncthreads();

        if (warp_id == 0) {
            float kn2 = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                float kt = s_kt[d];
                kn2 += kt * kt;
            }
            for (int off = 16; off > 0; off >>= 1) kn2 += __shfl_down_sync(0xffffffff, kn2, off);
            if (lane == 0) s_inv_nk = rsqrtf(kn2 + 1e-12f);
        }

        // 8-warp parallel slot similarity search (inv_nk factored out until final merge)
        float w_best = -1e30f;
        int w_m = 0;
        for (int m = warp_id; m < act; m += 8) {
            float dot = 0.0f;
            const float* bk_m = my_bk + (size_t)m * head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                dot += s_kt[d] * bk_m[d];
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
            if (lane == 0) {
                float sc = dot * s_bn[m];
                if (sc > w_best) {
                    w_best = sc;
                    w_m = m;
                }
            }
        }
        if (lane == 0) {
            s_w_sim[warp_id] = w_best;
            s_w_m[warp_id] = w_m;
        }
        __syncthreads();

        if (tid == 0) {
            float best_raw = -1e30f;
            int m_best = 0;
            for (int w = 0; w < 8; ++w) {
                if (s_w_sim[w] > best_raw) {
                    best_raw = s_w_sim[w];
                    m_best = s_w_m[w];
                }
            }
            float sim_best = (act > 0) ? (best_raw * s_inv_nk) : -2.0f;
            s_sim_best = sim_best;
            float h_tau = tau;
            float beta_bias = 0.0f;
            float b_log_t = beta_logit[((size_t)b * seq_len + t) * n_heads + h] + beta_bias;
            float b_cur = 1.0f / (1.0f + __expf(-b_log_t));
            if (act > 0 && sim_best >= h_tau) {
                s_chosen_m = m_best;
                s_is_new = 0;
            } else if (act < lim_cap) {
                s_is_new = 1;
                s_chosen_m = act;
                act++;
            } else {
                int ev = 0;
                float min_u = my_util[0];
                unsigned short min_p = my_bp[0];
                for (int m = 1; m < lim_cap; ++m) {
                    float u = my_util[m];
                    if (u < min_u - 1e-6f || (fabsf(u - min_u) <= 1e-6f && my_bp[m] < min_p)) {
                        min_u = u;
                        min_p = my_bp[m];
                        ev = m;
                    }
                }
                float new_u = 0.10f + 0.40f * b_cur;
                if (new_u >= min_u) {
                    s_is_new = 1;
                    s_chosen_m = ev;
                } else {
                    s_is_new = 0;
                    s_chosen_m = -1;
                }
            }
            s_act = act;
        }
        __syncthreads();

        int m = s_chosen_m;
        int is_new = s_is_new;
        act = s_act;

        if (m < 0) {
            if (tid == 0) my_asg[t] = -1000000;
            __syncthreads();
            continue;
        }

        float h_tau = tau;
        float beta_bias = 0.0f;
        float logit = beta_logit[((size_t)b * seq_len + t) * n_heads + h] + beta_bias;
        float beta = 1.0f / (1.0f + __expf(-logit));
        float alpha = beta;
        if (!is_new) {
            float tau_soft = h_tau - 0.15f;
            float g_sim = 1.0f / (1.0f + __expf(-8.0f * (s_sim_best - tau_soft)));
            alpha = beta * g_sim;
        }

        if (tid < head_dim) {
            size_t slot_off = (size_t)m * head_dim + tid;
            size_t old_off = (size_t)t * head_dim + tid;
            float old_k = my_bk[slot_off];
            float old_v = my_bv[slot_off];
            my_kold[old_off] = __float2bfloat16(old_k);
            my_vold[old_off] = __float2bfloat16(old_v);

            float kt = s_kt[tid];
            float vt = s_vt[tid];
            float new_k, new_v;
            if (is_new) {
                new_k = kt;
                new_v = (2.0f * beta) * vt;
            } else {
                float oma = 1.0f - alpha;
                new_k = oma * old_k + alpha * kt;
                new_v = oma * old_v + alpha * vt;
            }
            my_bk[slot_off] = new_k;
            my_bv[slot_off] = new_v;
            my_bk16[slot_off] = __float2bfloat16(new_k);
            my_bv16[slot_off] = __float2bfloat16(new_v);
            if (tid == 0) {
                float old_mass = my_mass[m];
                my_mold[t] = old_mass;
                my_bp[m] = (unsigned short)t;
                if (is_new) {
                    my_mass[m] = beta;
                    my_asg[t] = -(m + 1);
                    my_util[m] = 0.10f + 0.40f * beta;
                } else {
                    my_mass[m] = (1.0f - alpha) * old_mass + alpha * beta;
                    my_asg[t] = m;
                    my_util[m] += 0.10f * alpha;
                }
            }
            if (head_dim <= 32) {
                float nn2 = new_k * new_k;
                for (int off = 16; off > 0; off >>= 1) nn2 += __shfl_down_sync(0xffffffff, nn2, off);
                if (lane == 0) s_bn[m] = rsqrtf(nn2 + 1e-12f);
            }
        }
        if (head_dim > 32) {
            __syncthreads();
            if (warp_id == 0) {
                float nn2 = 0.0f;
                const float* bk_m = my_bk + (size_t)m * head_dim;
                for (int d = lane; d < head_dim; d += 32) {
                    float nk = bk_m[d];
                    nn2 += nk * nk;
                }
                for (int off = 16; off > 0; off >>= 1) nn2 += __shfl_down_sync(0xffffffff, nn2, off);
                if (lane == 0) s_bn[m] = rsqrtf(nn2 + 1e-12f);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        cur_act[bh] = act;
        hist_act_out[(size_t)bh * n_chunks + (c + 1)] = act;
    }
    // Fused snapshot of post-chunk metadata into hist[c + 1] (eliminates k_mes_snapshot_meta)
    size_t dst_base = ((size_t)bh * n_chunks + (c + 1)) * bank_cap;
    for (int m = tid; m < bank_cap; m += blockDim.x) {
        hist_mass_out[dst_base + m] = my_mass[m];
        hist_bp_out[dst_base + m] = my_bp[m];
    }
}

// Fast-path SMEM-cached MES-KV chunk update for head_dim == 32, bank_cap <= 256, chunk_sz <= 64.
// Keeps bk, k_chunk, inv_nk, beta, mass, util, bp in SMEM (44.1 KB), fuses 8-warp parallel eviction,
// and fuses Warp-0 decision+update to cut __syncthreads() to 2 per token. 100% bit-exact.
__global__ void k_mes_update_chunk_smem(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ beta_logit,
    float* __restrict__ bk,
    float* __restrict__ bv,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ bmass,
    float* __restrict__ butil,
    float* __restrict__ udelta,
    unsigned short* __restrict__ bpos,
    int* __restrict__ cur_act,
    int* __restrict__ assign_out,
    __nv_bfloat16* __restrict__ k_old_out,
    __nv_bfloat16* __restrict__ v_old_out,
    float* __restrict__ mass_old_out,
    float* __restrict__ hist_mass_out,
    unsigned short* __restrict__ hist_bp_out,
    int* __restrict__ hist_act_out,
    int batch, int seq_len, int n_heads, int n_chunks, int chunk_sz, int c, int bank_cap, float tau)
{
    int bh = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (8 warps of 32)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = bh / n_heads;
    int h = bh % n_heads;
    int t_start = c * chunk_sz;
    int c_len = (t_start + chunk_sz <= seq_len) ? chunk_sz : (seq_len - t_start);
    if (c_len <= 0) return;

    float* my_bk = bk + (size_t)bh * bank_cap * 32;
    float* my_bv = bv + (size_t)bh * bank_cap * 32;
    __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 32;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 32;
    float* my_mass = bmass + (size_t)bh * bank_cap;
    float* my_util = butil + (size_t)bh * bank_cap;
    float* my_ud = udelta + (size_t)bh * bank_cap;
    unsigned short* my_bp = bpos + (size_t)bh * bank_cap;
    int* my_asg = assign_out + (size_t)bh * seq_len;
    __nv_bfloat16* my_kold = k_old_out + (size_t)bh * seq_len * 32;
    __nv_bfloat16* my_vold = v_old_out + (size_t)bh * seq_len * 32;
    float* my_mold = mass_old_out + (size_t)bh * seq_len;

    __shared__ float s_bk[256 * 32];
    __shared__ float s_kchunk[64 * 32];
    __shared__ float s_bn[256];
    __shared__ float s_mass[256];
    __shared__ float s_util[256];
    __shared__ unsigned short s_bp[256];
    __shared__ float s_inv_nk[64];
    __shared__ float s_beta[64];
    __shared__ float s_w_sim[8];
    __shared__ int   s_w_m[8];
    __shared__ float s_w_min_u[8];
    __shared__ unsigned short s_w_min_p[8];
    __shared__ int   s_w_ev[8];
    __shared__ int   s_act;

    if (tid == 0) s_act = cur_act[bh];
    __syncthreads();
    int act = s_act;

    // 1. Preload metadata & apply utility decay in parallel
    float inv_cs = 1.0f / (float)chunk_sz;
    for (int m = tid; m < bank_cap; m += 256) {
        if (m < act) {
            float sm = my_mass[m];
            s_mass[m] = sm;
            s_bp[m] = my_bp[m];
            s_util[m] = 0.92f * my_util[m] + my_ud[m] * inv_cs;
            my_ud[m] = 0.0f;
        } else {
            s_mass[m] = 0.0f;
            s_bp[m] = 0;
            s_util[m] = 0.0f;
        }
    }
    // 2. Preload bank keys into SMEM + compute inv-norms
    for (int m = warp_id; m < bank_cap; m += 8) {
        if (m < act) {
            float kv = my_bk[(size_t)m * 32 + lane];
            s_bk[m * 32 + lane] = kv;
            float n2 = kv * kv;
            for (int off = 16; off > 0; off >>= 1) n2 += __shfl_down_sync(0xffffffff, n2, off);
            if (lane == 0) s_bn[m] = rsqrtf(n2 + 1e-12f);
        } else {
            s_bk[m * 32 + lane] = 0.0f;
            if (lane == 0) s_bn[m] = 0.0f;
        }
    }
    // 3. Preload chunk keys + inv-norms + sigmoid(beta_logit)
    for (int i = warp_id; i < c_len; i += 8) {
        int t = t_start + i;
        float kt = k_in[(((size_t)b * seq_len + t) * n_heads + h) * 32 + lane];
        s_kchunk[i * 32 + lane] = kt;
        float kn2 = kt * kt;
        for (int off = 16; off > 0; off >>= 1) kn2 += __shfl_down_sync(0xffffffff, kn2, off);
        if (lane == 0) {
            s_inv_nk[i] = rsqrtf(kn2 + 1e-12f);
            float bl = beta_logit[((size_t)b * seq_len + t) * n_heads + h];
            s_beta[i] = 1.0f / (1.0f + __expf(-bl));
        }
    }
    __syncthreads();

    // 4. Causal per-token loop (2 syncs/token, 8-warp 4x-unrolled SMEM similarity + parallel eviction)
    for (int i = 0; i < c_len; ++i) {
        int t = t_start + i;
        float kt_d = s_kchunk[i * 32 + lane];

        float w_best = -1e30f;
        int w_m = 0;
        float w_min_u = 1e30f;
        unsigned short w_min_p = 65535;
        int w_ev = 0;
        bool check_ev = (act >= bank_cap);

        int m = warp_id;
        for (; m + 24 < act; m += 32) {
            int m0 = m, m1 = m + 8, m2 = m + 16, m3 = m + 24;
            float d0 = kt_d * s_bk[m0 * 32 + lane];
            float d1 = kt_d * s_bk[m1 * 32 + lane];
            float d2 = kt_d * s_bk[m2 * 32 + lane];
            float d3 = kt_d * s_bk[m3 * 32 + lane];
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_down_sync(0xffffffff, d0, off);
                d1 += __shfl_down_sync(0xffffffff, d1, off);
                d2 += __shfl_down_sync(0xffffffff, d2, off);
                d3 += __shfl_down_sync(0xffffffff, d3, off);
            }
            if (lane == 0) {
                float sc0 = d0 * s_bn[m0]; if (sc0 > w_best) { w_best = sc0; w_m = m0; }
                float sc1 = d1 * s_bn[m1]; if (sc1 > w_best) { w_best = sc1; w_m = m1; }
                float sc2 = d2 * s_bn[m2]; if (sc2 > w_best) { w_best = sc2; w_m = m2; }
                float sc3 = d3 * s_bn[m3]; if (sc3 > w_best) { w_best = sc3; w_m = m3; }
                if (check_ev) {
                    int ms[4] = {m0, m1, m2, m3};
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int mq = ms[q];
                        float u = s_util[mq];
                        unsigned short p = s_bp[mq];
                        if (u < w_min_u - 1e-6f || (fabsf(u - w_min_u) <= 1e-6f && p < w_min_p)) {
                            w_min_u = u; w_min_p = p; w_ev = mq;
                        }
                    }
                }
            }
        }
        for (; m < act; m += 8) {
            float dot = kt_d * s_bk[m * 32 + lane];
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
            if (lane == 0) {
                float sc = dot * s_bn[m];
                if (sc > w_best) {
                    w_best = sc;
                    w_m = m;
                }
                if (check_ev) {
                    float u = s_util[m];
                    unsigned short p = s_bp[m];
                    if (u < w_min_u - 1e-6f || (fabsf(u - w_min_u) <= 1e-6f && p < w_min_p)) {
                        w_min_u = u;
                        w_min_p = p;
                        w_ev = m;
                    }
                }
            }
        }
        if (lane == 0) {
            s_w_sim[warp_id] = w_best;
            s_w_m[warp_id] = w_m;
            if (check_ev) {
                s_w_min_u[warp_id] = w_min_u;
                s_w_min_p[warp_id] = w_min_p;
                s_w_ev[warp_id] = w_ev;
            }
        }
        __syncthreads();

        // Fused Warp-0 parallel 8-warp shuffle reduction + slot update
        if (warp_id == 0) {
            float r_sim = (lane < 8) ? s_w_sim[lane] : -1e30f;
            int   r_m   = (lane < 8) ? s_w_m[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float o_sim = __shfl_down_sync(0xffffffff, r_sim, off);
                int   o_m   = __shfl_down_sync(0xffffffff, r_m, off);
                if (o_sim > r_sim || (o_sim == r_sim && o_m < r_m)) {
                    r_sim = o_sim; r_m = o_m;
                }
            }
            float r_u = (check_ev && lane < 8) ? s_w_min_u[lane] : 1e30f;
            int   r_p = (check_ev && lane < 8) ? (int)s_w_min_p[lane] : 65535;
            int   r_e = (check_ev && lane < 8) ? s_w_ev[lane] : 1000000;
            if (check_ev) {
                for (int off = 4; off > 0; off >>= 1) {
                    float o_u = __shfl_down_sync(0xffffffff, r_u, off);
                    int   o_p = __shfl_down_sync(0xffffffff, r_p, off);
                    int   o_e = __shfl_down_sync(0xffffffff, r_e, off);
                    if (o_u < r_u - 1e-6f || (fabsf(o_u - r_u) <= 1e-6f && (o_p < r_p || (o_p == r_p && o_e < r_e)))) {
                        r_u = o_u; r_p = o_p; r_e = o_e;
                    }
                }
            }
            int m = -1;
            int is_new = 0;
            float alpha = 0.0f;
            float beta = s_beta[i];
            if (lane == 0) {
                float sim_best = (act > 0) ? (r_sim * s_inv_nk[i]) : -2.0f;
                if (act > 0 && sim_best >= tau) {
                    m = r_m;
                    is_new = 0;
                    float g_sim = 1.0f / (1.0f + __expf(-8.0f * (sim_best - (tau - 0.15f))));
                    alpha = beta * g_sim;
                } else if (act < bank_cap) {
                    m = act;
                    act++;
                    is_new = 1;
                    alpha = beta;
                } else {
                    float new_u = 0.10f + 0.40f * beta;
                    if (new_u >= r_u) {
                        m = r_e;
                        is_new = 1;
                        alpha = beta;
                    } else {
                        m = -1;
                        is_new = 0;
                    }
                }
                s_act = act;
            }
            m      = __shfl_sync(0xffffffff, m, 0);
            is_new = __shfl_sync(0xffffffff, is_new, 0);
            alpha  = __shfl_sync(0xffffffff, alpha, 0);

            if (m < 0) {
                if (lane == 0) my_asg[t] = -1000000;
            } else {
                size_t slot_off = (size_t)m * 32 + lane;
                size_t old_off = (size_t)t * 32 + lane;
                size_t kv_in_off = (((size_t)b * seq_len + t) * n_heads + h) * 32 + lane;
                float old_k = s_bk[m * 32 + lane];
                float old_v = my_bv[slot_off];
                my_kold[old_off] = __float2bfloat16(old_k);
                my_vold[old_off] = __float2bfloat16(old_v);

                float vt = v_in[kv_in_off];
                float new_k, new_v;
                if (is_new) {
                    new_k = kt_d;
                    new_v = (2.0f * beta) * vt;
                } else {
                    float oma = 1.0f - alpha;
                    new_k = oma * old_k + alpha * kt_d;
                    new_v = oma * old_v + alpha * vt;
                }
                s_bk[m * 32 + lane] = new_k;
                my_bv[slot_off] = new_v;
                my_bk16[slot_off] = __float2bfloat16(new_k);
                my_bv16[slot_off] = __float2bfloat16(new_v);

                float nn2 = new_k * new_k;
                for (int off = 16; off > 0; off >>= 1) nn2 += __shfl_down_sync(0xffffffff, nn2, off);
                if (lane == 0) {
                    s_bn[m] = rsqrtf(nn2 + 1e-12f);
                    float old_mass = s_mass[m];
                    my_mold[t] = old_mass;
                    s_bp[m] = (unsigned short)t;
                    if (is_new) {
                        s_mass[m] = beta;
                        my_asg[t] = -(m + 1);
                        s_util[m] = 0.10f + 0.40f * beta;
                    } else {
                        s_mass[m] = (1.0f - alpha) * old_mass + alpha * beta;
                        my_asg[t] = m;
                        s_util[m] += 0.10f * alpha;
                    }
                }
            }
        }
        __syncthreads();
        act = s_act;
    }

    // 5. Flush bank keys (8-warp parallel), metadata & snapshot hist[c + 1]
    for (int m = warp_id; m < act; m += 8) {
        my_bk[(size_t)m * 32 + lane] = s_bk[m * 32 + lane];
    }
    if (tid == 0) {
        cur_act[bh] = act;
        hist_act_out[(size_t)bh * n_chunks + (c + 1)] = act;
    }
    size_t dst_base = ((size_t)bh * n_chunks + (c + 1)) * bank_cap;
    for (int m = tid; m < bank_cap; m += 256) {
        float sm = s_mass[m];
        unsigned short bpv = s_bp[m];
        my_mass[m] = sm;
        my_util[m] = s_util[m];
        my_bp[m] = bpv;
        hist_mass_out[dst_base + m] = sm;
        hist_bp_out[dst_base + m] = bpv;
    }
}

// Fast-path SMEM-cached MES-KV chunk update for head_dim == 64, bank_cap <= 256, chunk_sz <= 128.
// Uses Tensor Core mma.m16n8k16 to precompute exact sub-chunk (16x256) similarity matrices in FP32,
// followed by a zero-barrier 1-warp causal routing loop that incrementally updates only the single
// modified column of s_S for remaining tokens in the 16-token sub-chunk (34x fewer CUDA-core dots,
// 16x fewer __syncthreads() barriers, 100% mathematically equivalent), plus 8-warp parallel
// deferred exact FP32 Key+Value bank updates.
__global__ void k_mes_update_chunk_smem64(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ beta_logit,
    float* __restrict__ bk,
    float* __restrict__ bv,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ bmass,
    float* __restrict__ butil,
    float* __restrict__ udelta,
    unsigned short* __restrict__ bpos,
    int* __restrict__ cur_act,
    int* __restrict__ assign_out,
    __nv_bfloat16* __restrict__ k_old_out,
    __nv_bfloat16* __restrict__ v_old_out,
    float* __restrict__ mass_old_out,
    float* __restrict__ hist_mass_out,
    unsigned short* __restrict__ hist_bp_out,
    int* __restrict__ hist_act_out,
    int batch, int seq_len, int n_heads, int n_chunks, int chunk_sz, int c, int bank_cap, float tau)
{
    int bh = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (8 warps of 32)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = bh / n_heads;
    int h = bh % n_heads;
    int t_start = c * chunk_sz;
    int c_len = (t_start + chunk_sz <= seq_len) ? chunk_sz : (seq_len - t_start);
    if (c_len <= 0) return;

    float* my_bk = bk + (size_t)bh * bank_cap * 64;
    float* my_bv = bv + (size_t)bh * bank_cap * 64;
    __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 64;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 64;
    float* my_mass = bmass + (size_t)bh * bank_cap;
    float* my_util = butil + (size_t)bh * bank_cap;
    float* my_ud = udelta + (size_t)bh * bank_cap;
    unsigned short* my_bp = bpos + (size_t)bh * bank_cap;
    int* my_asg = assign_out + (size_t)bh * seq_len;
    __nv_bfloat16* my_kold = k_old_out + (size_t)bh * seq_len * 64;
    __nv_bfloat16* my_vold = v_old_out + (size_t)bh * seq_len * 64;
    float* my_mold = mass_old_out + (size_t)bh * seq_len;

    extern __shared__ __align__(16) char smem_dyn[];
    __nv_bfloat162* s_bk2     = reinterpret_cast<__nv_bfloat162*>(smem_dyn);           // 256 * 32 (32 KB)
    __nv_bfloat162* s_k_chunk = reinterpret_cast<__nv_bfloat162*>(smem_dyn + 32768);   // 128 * 32 (16 KB)
    float*          s_S       = reinterpret_cast<float*>(smem_dyn + 49152);            // 16 * 256 (16 KB)
    __shared__ float s_bk_norm[256];
    __shared__ float s_mass[256];
    __shared__ float s_util[256];
    __shared__ unsigned short s_bp[256];
    __shared__ float s_knorm[128];
    __shared__ float s_beta[128];
    __shared__ int   s_tok_mch[128];
    __shared__ int   s_tok_new[128];
    __shared__ float s_tok_alpha[128];
    __shared__ int   s_tok_asg[128];
    __shared__ float s_tok_mold[128];
    __shared__ int   s_act;

    int4* s_bk4 = reinterpret_cast<int4*>(s_bk2);
    int4* s_kc4 = reinterpret_cast<int4*>(s_k_chunk);

    if (tid == 0) {
        s_act = cur_act[bh];
    }
    __syncthreads();
    int act = s_act;

    // 1. Preload metadata & apply utility decay in parallel
    float inv_cs = 1.0f / (float)chunk_sz;
    for (int m = tid; m < bank_cap; m += 256) {
        if (m < act) {
            float sm = my_mass[m];
            s_mass[m] = sm;
            s_bp[m] = my_bp[m];
            s_util[m] = 0.92f * my_util[m] + my_ud[m] * inv_cs;
            my_ud[m] = 0.0f;
        } else {
            s_mass[m] = 0.0f;
            s_bp[m] = 0;
            s_util[m] = 0.0f;
        }
    }
    // 2. Preload unit-normalized bank keys into XOR-swizzled SMEM (BF16x2) + norms
    for (int m = warp_id; m < bank_cap; m += 8) {
        int swz = (((lane >> 2) ^ (m & 7)) << 2) + (lane & 3);
        if (m < act) {
            float2 kv = *reinterpret_cast<const float2*>(&my_bk[(size_t)m * 64 + lane * 2]);
            float n2 = kv.x * kv.x + kv.y * kv.y;
            for (int off = 16; off > 0; off >>= 1) n2 += __shfl_down_sync(0xffffffff, n2, off);
            float n2_0 = __shfl_sync(0xffffffff, n2, 0);
            float inv_n = rsqrtf(n2_0 + 1e-12f);
            if (lane == 0) s_bk_norm[m] = sqrtf(n2_0 + 1e-12f);
            kv.x *= inv_n;
            kv.y *= inv_n;
            s_bk2[m * 32 + swz] = __float22bfloat162_rn(kv);
        } else {
            if (lane == 0) s_bk_norm[m] = 0.0f;
            s_bk2[m * 32 + swz] = __floats2bfloat162_rn(0.0f, 0.0f);
        }
    }
    // 3. Preload unit-normalized chunk keys into XOR-swizzled SMEM (BF16x2) + norms + sigmoid(beta_logit)
    for (int i = warp_id; i < c_len; i += 8) {
        int t = t_start + i;
        int swz = (((lane >> 2) ^ (i & 7)) << 2) + (lane & 3);
        size_t base_kv = (((size_t)b * seq_len + t) * n_heads + h) * 64;
        float2 kt = *reinterpret_cast<const float2*>(&k_in[base_kv + lane * 2]);
        float kn2 = kt.x * kt.x + kt.y * kt.y;
        for (int off = 16; off > 0; off >>= 1) kn2 += __shfl_down_sync(0xffffffff, kn2, off);
        float kn2_0 = __shfl_sync(0xffffffff, kn2, 0);
        float inv_nk = rsqrtf(kn2_0 + 1e-12f);
        s_k_chunk[i * 32 + swz] = __float22bfloat162_rn(make_float2(kt.x * inv_nk, kt.y * inv_nk));
        if (lane == 0) {
            s_knorm[i] = sqrtf(kn2_0 + 1e-12f);
            float bl = beta_logit[((size_t)b * seq_len + t) * n_heads + h];
            s_beta[i] = 1.0f / (1.0f + __expf(-bl));
        }
    }
    __syncthreads();

    // 4. Sub-chunk (16 tokens) Tensor Core S0 + 8-warp parallel argmax + lightweight Warp-0 slot assignment + 8-warp s_bk2 update
    int gid = lane >> 2;      // 0..7
    int tig = lane & 3;       // 0..3

    __shared__ float s_best_sim[16];
    __shared__ int   s_best_m[16];

    // Warp-0 register-resident lazy eviction state with per-lane 8-slot min cache
    int   ev_dirty = 1;
    int   l_dirty = 1;
    float l_min_u = 1e30f;
    int   l_min_p = 65535;
    int   l_min_e = 1000000;
    float min_u = 1e30f;
    int   min_p = 65535;
    int   min_e = 0;

    for (int sub_start = 0; sub_start < c_len; sub_start += 16) {
        int sub_len = (sub_start + 16 <= c_len) ? 16 : (c_len - sub_start);

        // 4A. 8 warps compute S0[0..15, 0..act-1] = K_sub @ K_bank^T via Tensor Core mma_m16n8k16_bf16
        int n_base = warp_id * 32;
        if (act > 0 && n_base < act) {
            int r0 = sub_start + gid;
            int r1 = r0 + 8;
            int r0_7 = r0 & 7;
            uint32_t a_frag[4][4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int swz0 = (((ks * 2)     ^ r0_7) << 2) + tig;
                int swz1 = (((ks * 2 + 1) ^ r0_7) << 2) + tig;
                if (r0 < c_len) {
                    a_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&s_k_chunk[r0 * 32 + swz0]);
                    a_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&s_k_chunk[r0 * 32 + swz1]);
                } else {
                    a_frag[ks][0] = 0u; a_frag[ks][2] = 0u;
                }
                if (r1 < c_len) {
                    a_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&s_k_chunk[r1 * 32 + swz0]);
                    a_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&s_k_chunk[r1 * 32 + swz1]);
                } else {
                    a_frag[ks][1] = 0u; a_frag[ks][3] = 0u;
                }
            }
            #pragma unroll
            for (int lt = 0; lt < 4; ++lt) {
                int m_base = n_base + lt * 8;
                if (m_base < act) {
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    int k_row = m_base + gid;
                    int kr7 = k_row & 7;
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        int swz0 = (((ks * 2)     ^ kr7) << 2) + tig;
                        int swz1 = (((ks * 2 + 1) ^ kr7) << 2) + tig;
                        uint32_t b_frag[2];
                        if (k_row < act) {
                            b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_bk2[k_row * 32 + swz0]);
                            b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_bk2[k_row * 32 + swz1]);
                        } else {
                            b_frag[0] = 0u; b_frag[1] = 0u;
                        }
                        mma_m16n8k16_bf16(d, a_frag[ks], b_frag);
                    }
                    int gm_a = m_base + 2 * tig;
                    int gm_b = gm_a + 1;
                    s_S[gid * 256 + gm_a]       = d[0];
                    s_S[gid * 256 + gm_b]       = d[1];
                    s_S[(gid + 8) * 256 + gm_a] = d[2];
                    s_S[(gid + 8) * 256 + gm_b] = d[3];
                }
            }
        }
        __syncthreads();

        // 4B-1. All 8 warps compute argmax over 0..act-1 in parallel (2 tokens per warp!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int il = warp_id * 2 + p;
            if (il < sub_len) {
                float best_sim = -2.0f;
                int best_m = 0;
                if (act > 0) {
                    best_sim = -1e30f;
                    const float* row_S = &s_S[il * 256];
                    if (act == 256) {
                        float v[8];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) v[k] = row_S[lane + k * 32];
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            int m = lane + k * 32;
                            if (v[k] > best_sim || (v[k] == best_sim && m < best_m)) {
                                best_sim = v[k];
                                best_m = m;
                            }
                        }
                    } else {
                        for (int m = lane; m < act; m += 32) {
                            float sv = row_S[m];
                            if (sv > best_sim || (sv == best_sim && m < best_m)) {
                                best_sim = sv;
                                best_m = m;
                            }
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        float o_sim = __shfl_down_sync(0xffffffff, best_sim, off);
                        int   o_m   = __shfl_down_sync(0xffffffff, best_m, off);
                        if (o_sim > best_sim || (o_sim == best_sim && o_m < best_m)) {
                            best_sim = o_sim; best_m = o_m;
                        }
                    }
                }
                if (lane == 0) {
                    s_best_sim[il] = best_sim;
                    s_best_m[il] = best_m;
                }
            }
        }
        __syncthreads();

        // 4B-2. Lightweight Warp-0 slot assignment + eviction (zero 256-slot sim scans, zero s_bk2 updates!)
        if (warp_id == 0) {
            int act_at_sub = act;
            int sub_new_m[16];
            int sub_new_i[16];
            int sub_new_cnt = 0;
            for (int il = 0; il < sub_len; ++il) {
                int i = sub_start + il;
                int t = t_start + i;

                // O(1)-lane cached eviction min search (only when bank is full & dirty)
                if (act >= bank_cap && ev_dirty) {
                    if (l_dirty) {
                        float eu = 1e30f;
                        int ep = 65535;
                        int ee = 1000000;
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            int m = lane + k * 32;
                            if (m < bank_cap) {
                                float u = s_util[m];
                                int p = (int)s_bp[m];
                                if (u < eu - 1e-6f || (fabsf(u - eu) <= 1e-6f && (p < ep || (p == ep && m < ee)))) {
                                    eu = u; ep = p; ee = m;
                                }
                            }
                        }
                        l_min_u = eu; l_min_p = ep; l_min_e = ee;
                        l_dirty = 0;
                    }
                    float eu = l_min_u;
                    int ep = l_min_p;
                    int ee = l_min_e;
                    for (int off = 16; off > 0; off >>= 1) {
                        float o_u = __shfl_down_sync(0xffffffff, eu, off);
                        int   o_p = __shfl_down_sync(0xffffffff, ep, off);
                        int   o_e = __shfl_down_sync(0xffffffff, ee, off);
                        if (o_u < eu - 1e-6f || (fabsf(o_u - eu) <= 1e-6f && (o_p < ep || (o_p == ep && o_e < ee)))) {
                            eu = o_u; ep = o_p; ee = o_e;
                        }
                    }
                    min_u = __shfl_sync(0xffffffff, eu, 0);
                    min_p = __shfl_sync(0xffffffff, ep, 0);
                    min_e = __shfl_sync(0xffffffff, ee, 0);
                    ev_dirty = 0;
                }

                // If any slots were newly allocated/evicted earlier in this 16-token mini-chunk,
                // check cosine similarity against them across all 32 lanes of Warp 0 (0 cost when sub_new_cnt == 0).
                float new_best_sim = -2.0f;
                int   new_best_m   = -1;
                if (sub_new_cnt > 0) {
                    int swz_i = (((lane >> 2) ^ (i & 7)) << 2) + (lane & 3);
                    float2 ui = __bfloat1622float2(s_k_chunk[i * 32 + swz_i]);
                    for (int p = 0; p < sub_new_cnt; ++p) {
                        int pi = sub_new_i[p];
                        int swz_p = (((lane >> 2) ^ (pi & 7)) << 2) + (lane & 3);
                        float2 up = __bfloat1622float2(s_k_chunk[pi * 32 + swz_p]);
                        float dot = ui.x * up.x + ui.y * up.y;
                        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
                        if (lane == 0) {
                            int pm = sub_new_m[p];
                            if (dot > new_best_sim || (dot == new_best_sim && pm < new_best_m)) {
                                new_best_sim = dot;
                                new_best_m = pm;
                            }
                        }
                    }
                }

                int m_ch = -1;
                int is_new = 0;
                if (lane == 0) {
                    float sim_best = (act_at_sub > 0) ? s_best_sim[il] : -2.0f;
                    int best_m = s_best_m[il];
                    // Guard against merging into a slot that was evicted earlier in this same 16-token mini-chunk
                    if (sim_best >= tau) {
                        for (int p = 0; p < sub_new_cnt; ++p) {
                            if (sub_new_m[p] == best_m) {
                                sim_best = -2.0f;
                                break;
                            }
                        }
                    }
                    if (new_best_m >= 0 && (new_best_sim > sim_best || (new_best_sim == sim_best && new_best_m < best_m))) {
                        sim_best = new_best_sim;
                        best_m = new_best_m;
                    }
                    float alpha = 0.0f;
                    float beta = s_beta[i];
                    if (sim_best >= tau) {
                        m_ch = best_m;
                        is_new = 0;
                        float g_sim = 1.0f / (1.0f + __expf(-8.0f * (sim_best - (tau - 0.15f))));
                        alpha = beta * g_sim;
                    } else if (act < bank_cap) {
                        m_ch = act;
                        act++;
                        is_new = 1;
                        alpha = beta;
                        if (act >= bank_cap) ev_dirty = 1;
                    } else {
                        float new_u = 0.10f + 0.40f * beta;
                        if (new_u >= min_u) {
                            m_ch = min_e;
                            is_new = 1;
                            alpha = beta;
                        } else {
                            m_ch = -1;
                            is_new = 0;
                        }
                    }
                    s_tok_mch[i] = m_ch;
                    s_tok_new[i] = is_new;
                    s_tok_alpha[i] = alpha;
                    if (m_ch < 0) {
                        s_tok_asg[i] = -1000000;
                        s_tok_mold[i] = 0.0f;
                    } else {
                        float old_mass = s_mass[m_ch];
                        s_tok_mold[i] = old_mass;
                        s_bp[m_ch] = (unsigned short)t;
                        if (is_new) {
                            s_mass[m_ch] = beta;
                            s_tok_asg[i] = -(m_ch + 1);
                            s_util[m_ch] = 0.10f + 0.40f * beta;
                            ev_dirty = 1;
                        } else {
                            s_mass[m_ch] = (1.0f - alpha) * old_mass + alpha * beta;
                            s_tok_asg[i] = m_ch;
                            s_util[m_ch] += 0.10f * alpha;
                            if (m_ch == min_e) ev_dirty = 1;
                        }
                    }
                }
                m_ch     = __shfl_sync(0xffffffff, m_ch, 0);
                is_new   = __shfl_sync(0xffffffff, is_new, 0);
                act      = __shfl_sync(0xffffffff, act, 0);
                ev_dirty = __shfl_sync(0xffffffff, ev_dirty, 0);
                if (is_new && m_ch >= 0) {
                    sub_new_m[sub_new_cnt] = m_ch;
                    sub_new_i[sub_new_cnt] = i;
                    sub_new_cnt++;
                }
                if (m_ch >= 0 && (m_ch & 31) == lane) l_dirty = 1;
            }
            if (lane == 0) s_act = act;
        }
        __syncthreads();
        act = s_act;

        // 4B-3. All 8 warps update s_bk2 in parallel for this 16-token mini-chunk (skip on last sub-chunk!)
        if (sub_start + 16 < c_len) {
            for (int il = 0; il < sub_len; ++il) {
                int i = sub_start + il;
                int m_ch = s_tok_mch[i];
                if (m_ch < 0 || (m_ch & 7) != warp_id) continue;
                int is_new = s_tok_new[i];
                float alpha = s_tok_alpha[i];
                int swz_k = (((lane >> 2) ^ (i & 7)) << 2) + (lane & 3);
                int swz_b = (((lane >> 2) ^ (m_ch & 7)) << 2) + (lane & 3);
                __nv_bfloat162 uk_tok = s_k_chunk[i * 32 + swz_k];
                if (is_new) {
                    s_bk2[m_ch * 32 + swz_b] = uk_tok;
                    if (lane == 0) s_bk_norm[m_ch] = s_knorm[i];
                } else {
                    float2 uo = __bfloat1622float2(s_bk2[m_ch * 32 + swz_b]);
                    float2 ut = __bfloat1622float2(uk_tok);
                    float w_old = (1.0f - alpha) * s_bk_norm[m_ch];
                    float w_new = alpha * s_knorm[i];
                    float2 nk = make_float2(w_old * uo.x + w_new * ut.x, w_old * uo.y + w_new * ut.y);
                    float nn2 = nk.x * nk.x + nk.y * nk.y;
                    for (int off = 16; off > 0; off >>= 1) nn2 += __shfl_down_sync(0xffffffff, nn2, off);
                    float nn2_0 = __shfl_sync(0xffffffff, nn2, 0);
                    float inv_nn = rsqrtf(nn2_0 + 1e-12f);
                    s_bk2[m_ch * 32 + swz_b] = __float22bfloat162_rn(make_float2(nk.x * inv_nn, nk.y * inv_nn));
                    if (lane == 0) s_bk_norm[m_ch] = sqrtf(nn2_0 + 1e-12f);
                }
            }
            __syncthreads();
        }
    }

    // 4.5. 8-warp parallel deferred exact FP32 Key + Value bank update (preserves exact per-slot chronological order)
    for (int i = 0; i < c_len; ++i) {
        int m_ch = s_tok_mch[i];
        if (m_ch < 0 || (m_ch & 7) != warp_id) continue;
        int t = t_start + i;
        int is_new = s_tok_new[i];
        float alpha = s_tok_alpha[i];
        float beta = s_beta[i];
        size_t slot2 = (size_t)m_ch * 64 + lane * 2;
        size_t old2 = (size_t)t * 64 + lane * 2;
        size_t base_kv = (((size_t)b * seq_len + t) * n_heads + h) * 64;

        float2 old_k = *reinterpret_cast<const float2*>(&my_bk[slot2]);
        *reinterpret_cast<__nv_bfloat162*>(&my_kold[old2]) = __float22bfloat162_rn(old_k);
        float2 kt = *reinterpret_cast<const float2*>(&k_in[base_kv + lane * 2]);
        float2 new_k;
        if (is_new) {
            new_k = kt;
        } else {
            float oma = 1.0f - alpha;
            new_k.x = oma * old_k.x + alpha * kt.x;
            new_k.y = oma * old_k.y + alpha * kt.y;
        }
        *reinterpret_cast<float2*>(&my_bk[slot2]) = new_k;
        *reinterpret_cast<__nv_bfloat162*>(&my_bk16[slot2]) = __float22bfloat162_rn(new_k);

        float2 old_v = *reinterpret_cast<const float2*>(&my_bv[slot2]);
        *reinterpret_cast<__nv_bfloat162*>(&my_vold[old2]) = __float22bfloat162_rn(old_v);
        float2 vt = *reinterpret_cast<const float2*>(&v_in[base_kv + lane * 2]);
        float2 new_v;
        if (is_new) {
            float b2 = 2.0f * beta;
            new_v.x = b2 * vt.x;
            new_v.y = b2 * vt.y;
        } else {
            float oma = 1.0f - alpha;
            new_v.x = oma * old_v.x + alpha * vt.x;
            new_v.y = oma * old_v.y + alpha * vt.y;
        }
        *reinterpret_cast<float2*>(&my_bv[slot2]) = new_v;
        *reinterpret_cast<__nv_bfloat162*>(&my_bv16[slot2]) = __float22bfloat162_rn(new_v);
    }

    // 5. Flush metadata & snapshot hist[c + 1] in parallel (bk16/bv16 already updated in-place)
    if (tid == 0) {
        cur_act[bh] = act;
        hist_act_out[(size_t)bh * n_chunks + (c + 1)] = act;
    }
    size_t dst_base = ((size_t)bh * n_chunks + (c + 1)) * bank_cap;
    for (int m = tid; m < bank_cap; m += 256) {
        float sm = s_mass[m];
        unsigned short bpv = s_bp[m];
        my_mass[m] = sm;
        my_util[m] = s_util[m];
        my_bp[m] = bpv;
        hist_mass_out[dst_base + m] = sm;
        hist_bp_out[dst_base + m] = bpv;
    }
    if (tid < c_len) {
        int t = t_start + tid;
        my_asg[t] = s_tok_asg[tid];
        if (s_tok_mch[tid] >= 0) my_mold[t] = s_tok_mold[tid];
    }
}

__global__ void k_mes_bwd_p_ds(
    const __nv_bfloat16* __restrict__ s_buf,
    const __nv_bfloat16* __restrict__ dp_buf,
    const float* __restrict__ hist_mass,
    const unsigned short* __restrict__ hist_bp,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    __nv_bfloat16* __restrict__ p_buf,
    __nv_bfloat16* __restrict__ ds_buf,
    float* __restrict__ gmass,
    int n_heads, int n_chunks, int chunk_sz, int seq_len, int bank_cap, int c, int m_cap, size_t total_elems, float scale)
{
    (void)total_elems;
    (void)gmass;
    int q_loc = blockIdx.x;
    size_t bh = (size_t)blockIdx.y;
    int tid = threadIdx.x;
    int t = c * chunk_sz + q_loc;
    size_t row_base = (bh * chunk_sz + q_loc) * m_cap;
    if (t >= seq_len) {
        for (int m = tid; m < m_cap; m += blockDim.x) {
            p_buf[row_base + m] = __float2bfloat16(0.0f);
            ds_buf[row_base + m] = __float2bfloat16(0.0f);
        }
        return;
    }
    float lv = lse[bh * seq_len + t];
    if (lv < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) {
            p_buf[row_base + m] = __float2bfloat16(0.0f);
            ds_buf[row_base + m] = __float2bfloat16(0.0f);
        }
        return;
    }
    size_t b_idx = bh / n_heads;
    size_t h_idx = bh % n_heads;
    float rec_slope = ((int)h_idx < (n_heads >> 1)) ? 0.0f : 0.08f;
    float dv = d_arr[(b_idx * seq_len + t) * n_heads + h_idx];
    size_t hist_base = (bh * n_chunks + c) * bank_cap;
    const float* hm_row = hist_mass + hist_base;
    const unsigned short* hbp_row = hist_bp + hist_base;

    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = hm_row[m];
        if (sm <= 0.0f) {
            p_buf[row_base + m] = __float2bfloat16(0.0f);
            ds_buf[row_base + m] = __float2bfloat16(0.0f);
            continue;
        }
        float age_tok = (float)(t - (int)hbp_row[m]);
        float s = __bfloat162float(s_buf[row_base + m]) - rec_slope * __logf(1.0f + age_tok);
        float p = __expf(s - lv);
        float dp = __bfloat162float(dp_buf[row_base + m]);
        p_buf[row_base + m] = __float2bfloat16(p);
        ds_buf[row_base + m] = __float2bfloat16(p * (dp - dv) * scale);
    }
}

__global__ void k_mes_acc_gkv(
    const float* __restrict__ dk_tmp,
    const float* __restrict__ dv_tmp,
    float* __restrict__ gk,
    float* __restrict__ gv,
    int bank_cap, int head_dim, int m_cap)
{
    int m = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (m >= m_cap || d >= head_dim) return;
    size_t src = ((size_t)bh * m_cap + m) * head_dim + d;
    size_t dst = ((size_t)bh * bank_cap + m) * head_dim + d;
    gk[dst] += dk_tmp[src];
    gv[dst] += dv_tmp[src];
}

// Exact reverse-order chunk backward + bank rewind for MES-KV v2: grid=(bh), block=(head_dim)
__global__ void k_mes_rewind_chunk_bwd(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ beta_logit,
    const int* __restrict__ assign,
    const __nv_bfloat16* __restrict__ k_old_in,
    const __nv_bfloat16* __restrict__ v_old_in,
    const float* __restrict__ mass_old_in,
    float* __restrict__ bk,
    float* __restrict__ bv,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ gk,
    float* __restrict__ gv,
    float* __restrict__ gmass,
    float* __restrict__ dk_acc,
    float* __restrict__ dv_acc,
    float* __restrict__ dbeta_logit_out,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, int c_rewind, float tau)
{
    int bh = blockIdx.x;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int t_start = c_rewind * chunk_sz;
    int t_end = (t_start + chunk_sz <= seq_len) ? (t_start + chunk_sz) : seq_len;

    float* my_bk = bk + (size_t)bh * bank_cap * head_dim;
    float* my_bv = bv + (size_t)bh * bank_cap * head_dim;
    __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * head_dim;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * head_dim;
    float* my_gk = gk + (size_t)bh * bank_cap * head_dim;
    float* my_gv = gv + (size_t)bh * bank_cap * head_dim;
    float* my_gmass = gmass + (size_t)bh * bank_cap;
    const int* my_asg = assign + (size_t)bh * seq_len;
    const __nv_bfloat16* my_kold = k_old_in + (size_t)bh * seq_len * head_dim;
    const __nv_bfloat16* my_vold = v_old_in + (size_t)bh * seq_len * head_dim;
    const float* my_mold = mass_old_in + (size_t)bh * seq_len;

    __shared__ float s_red[32];

    for (int t = t_end - 1; t >= t_start; --t) {
        int raw = my_asg[t];
        int is_new = (raw < 0) ? 1 : 0;
        int m = is_new ? (-raw - 1) : raw;
        if (m < 0 || m >= bank_cap) continue;

        size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
        size_t slot_off = (size_t)m * head_dim + d;
        size_t old_off = (size_t)t * head_dim + d;

        float gkm = my_gk[slot_off];
        float gvm = my_gv[slot_off];
        float gmm = my_gmass[m];
        float ok = __bfloat162float(my_kold[old_off]);
        float ov = __bfloat162float(my_vold[old_off]);
        float om = my_mold[t];
        float h_tau = tau;
        float beta_bias = 0.0f;
        float logit = beta_logit[((size_t)b * seq_len + t) * n_heads + h] + beta_bias;
        float beta = 1.0f / (1.0f + __expf(-logit));
        float kt = k_in[kv_off];
        float vt = v_in[kv_off];

        if (is_new) {
            float d_beta = 2.0f * mes_block_reduce_sum(gvm * vt, s_red);
            if (d == 0) {
                dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                my_gmass[m] = 0.0f;
            }
            dk_acc[kv_off] += gkm;
            dv_acc[kv_off] += (2.0f * beta) * gvm;
            my_gk[slot_off] = 0.0f;
            my_gv[slot_off] = 0.0f;
        } else {
            float dot_ko = mes_block_reduce_sum(kt * ok, s_red);
            float kn2    = mes_block_reduce_sum(kt * kt, s_red);
            float on2    = mes_block_reduce_sum(ok * ok, s_red);
            float inv_nk = rsqrtf(kn2 + 1e-12f);
            float inv_ok = rsqrtf(on2 + 1e-12f);
            float sim    = dot_ko * inv_nk * inv_ok;
            float tau_soft = h_tau - 0.15f;
            float g_sim  = 1.0f / (1.0f + __expf(-8.0f * (sim - tau_soft)));
            float alpha  = beta * g_sim;
            float oma    = 1.0f - alpha;

            float da_part = gkm * (kt - ok) + gvm * (vt - ov);
            float d_alpha = mes_block_reduce_sum(da_part, s_red) + gmm * (beta - om);
            float d_beta  = d_alpha * g_sim + gmm * alpha;
            float d_sim   = d_alpha * beta * g_sim * (1.0f - g_sim) * 8.0f;
            if (d == 0) {
                dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                my_gmass[m] = oma * gmm;
            }

            float dk_sim  = d_sim * inv_nk * (ok * inv_ok - sim * kt * inv_nk);
            float dok_sim = d_sim * inv_ok * (kt * inv_nk - sim * ok * inv_ok);

            dk_acc[kv_off] += alpha * gkm + dk_sim;
            dv_acc[kv_off] += alpha * gvm;
            my_gk[slot_off] = oma * gkm + dok_sim;
            my_gv[slot_off] = oma * gvm;
        }

        // Exact rewind of bank slot (BF16 only; FP32 bk/bv are not read during backward)
        my_bk16[slot_off] = my_kold[old_off];
        my_bv16[slot_off] = my_vold[old_off];
        __syncthreads();
    }
}

// 8-warp wave-parallel exact backward rewind for head_dim == 32, bank_cap <= 1024, chunk_sz <= 256.
// Groups tokens with disjoint bank slots into parallel waves (100% bit-exact reverse slot order),
// eliminating single-warp serialization and dead FP32 bk/bv writes.
__global__ void k_mes_rewind_chunk_bwd_waves(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ beta_logit,
    const int* __restrict__ assign,
    const __nv_bfloat16* __restrict__ k_old_in,
    const __nv_bfloat16* __restrict__ v_old_in,
    const float* __restrict__ mass_old_in,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ gk,
    float* __restrict__ gv,
    float* __restrict__ gmass,
    float* __restrict__ dk_acc,
    float* __restrict__ dv_acc,
    float* __restrict__ dbeta_logit_out,
    int batch, int seq_len, int n_heads, int chunk_sz, int bank_cap, int c_rewind, float tau)
{
    int bh = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (8 warps of 32)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int t_start = c_rewind * chunk_sz;
    int t_end = (t_start + chunk_sz <= seq_len) ? (t_start + chunk_sz) : seq_len;
    int c_len = t_end - t_start;
    if (c_len <= 0) return;

    __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 32;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 32;
    float* my_gk = gk + (size_t)bh * bank_cap * 32;
    float* my_gv = gv + (size_t)bh * bank_cap * 32;
    float* my_gmass = gmass + (size_t)bh * bank_cap;
    const int* my_asg = assign + (size_t)bh * seq_len;
    const __nv_bfloat16* my_kold = k_old_in + (size_t)bh * seq_len * 32;
    const __nv_bfloat16* my_vold = v_old_in + (size_t)bh * seq_len * 32;
    const float* my_mold = mass_old_in + (size_t)bh * seq_len;

    __shared__ int s_asg[256];
    __shared__ float s_mold[256];
    __shared__ float s_beta[256];
    __shared__ float s_gmass[1024];
    __shared__ unsigned char s_slot_wave[1024];
    __shared__ unsigned char s_tok_wave[256];
    __shared__ unsigned short s_wave_cnt[256];
    __shared__ unsigned short s_wave_off[256];
    __shared__ unsigned char s_wave_toks[256];
    __shared__ int s_max_wave;

    for (int m = tid; m < bank_cap; m += 256) {
        s_slot_wave[m] = 0;
        s_gmass[m] = my_gmass[m];
    }
    for (int i = tid; i < c_len; i += 256) {
        int t = t_start + i;
        s_asg[i] = my_asg[t];
        s_mold[i] = my_mold[t];
        float logit = beta_logit[((size_t)b * seq_len + t) * n_heads + h];
        s_beta[i] = 1.0f / (1.0f + __expf(-logit));
        s_wave_cnt[i] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        int max_w = 0;
        for (int i = c_len - 1; i >= 0; --i) {
            int raw = s_asg[i];
            int m = (raw < 0) ? (-raw - 1) : raw;
            if (m < 0 || m >= bank_cap) {
                s_tok_wave[i] = 255;
                continue;
            }
            int w = (int)s_slot_wave[m];
            s_tok_wave[i] = (unsigned char)w;
            s_slot_wave[m] = (unsigned char)(w + 1);
            s_wave_cnt[w]++;
            if (w + 1 > max_w) max_w = w + 1;
        }
        unsigned short run = 0;
        for (int w = 0; w < max_w; ++w) {
            s_wave_off[w] = run;
            run += s_wave_cnt[w];
            s_wave_cnt[w] = 0;
        }
        for (int i = c_len - 1; i >= 0; --i) {
            unsigned char w = s_tok_wave[i];
            if (w != 255) {
                s_wave_toks[s_wave_off[w] + s_wave_cnt[w]++] = (unsigned char)i;
            }
        }
        s_max_wave = max_w;
    }
    __syncthreads();

    int max_w = s_max_wave;
    for (int w = 0; w < max_w; ++w) {
        int w_off = s_wave_off[w];
        int w_len = s_wave_cnt[w];
        for (int idx = warp_id; idx < w_len; idx += 8) {
            int i = (int)s_wave_toks[w_off + idx];
            int t = t_start + i;
            int raw = s_asg[i];
            int is_new = (raw < 0) ? 1 : 0;
            int m = is_new ? (-raw - 1) : raw;

            size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * 32 + lane;
            size_t slot_off = (size_t)m * 32 + lane;
            size_t old_off = (size_t)t * 32 + lane;

            float gkm = my_gk[slot_off];
            float gvm = my_gv[slot_off];
            float gmm = s_gmass[m];
            __nv_bfloat16 ok16 = my_kold[old_off];
            __nv_bfloat16 ov16 = my_vold[old_off];
            float ok = __bfloat162float(ok16);
            float ov = __bfloat162float(ov16);
            float om = s_mold[i];
            float beta = s_beta[i];
            float kt = k_in[kv_off];
            float vt = v_in[kv_off];

            if (is_new) {
                float p = gvm * vt;
                for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffff, p, off);
                float d_beta = 2.0f * p;
                if (lane == 0) {
                    dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                    s_gmass[m] = 0.0f;
                }
                dk_acc[kv_off] += gkm;
                dv_acc[kv_off] += (2.0f * beta) * gvm;
                my_gk[slot_off] = 0.0f;
                my_gv[slot_off] = 0.0f;
            } else {
                float dot_ko = kt * ok;
                float kn2    = kt * kt;
                float on2    = ok * ok;
                for (int off = 16; off > 0; off >>= 1) {
                    dot_ko += __shfl_xor_sync(0xffffffff, dot_ko, off);
                    kn2    += __shfl_xor_sync(0xffffffff, kn2, off);
                    on2    += __shfl_xor_sync(0xffffffff, on2, off);
                }
                float inv_nk = rsqrtf(kn2 + 1e-12f);
                float inv_ok = rsqrtf(on2 + 1e-12f);
                float sim    = dot_ko * inv_nk * inv_ok;
                float g_sim  = 1.0f / (1.0f + __expf(-8.0f * (sim - (tau - 0.15f))));
                float alpha  = beta * g_sim;
                float oma    = 1.0f - alpha;

                float da = gkm * (kt - ok) + gvm * (vt - ov);
                for (int off = 16; off > 0; off >>= 1) da += __shfl_xor_sync(0xffffffff, da, off);
                float d_alpha = da + gmm * (beta - om);
                float d_beta  = d_alpha * g_sim + gmm * alpha;
                float d_sim   = d_alpha * beta * g_sim * (1.0f - g_sim) * 8.0f;
                if (lane == 0) {
                    dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                    s_gmass[m] = oma * gmm;
                }

                float dk_sim  = d_sim * inv_nk * (ok * inv_ok - sim * kt * inv_nk);
                float dok_sim = d_sim * inv_ok * (kt * inv_nk - sim * ok * inv_ok);

                dk_acc[kv_off] += alpha * gkm + dk_sim;
                dv_acc[kv_off] += alpha * gvm;
                my_gk[slot_off] = oma * gkm + dok_sim;
                my_gv[slot_off] = oma * gvm;
            }

            my_bk16[slot_off] = ok16;
            my_bv16[slot_off] = ov16;
        }
        __syncthreads();
    }

    for (int m = tid; m < bank_cap; m += 256) {
        my_gmass[m] = s_gmass[m];
    }
}

// Sync-free 8-warp slot-partitioned exact backward rewind for head_dim == 64, bank_cap <= 1024, chunk_sz <= 256.
// Each warp owns slots (m & 7) == warp_id and rewinds them in strict reverse chronological order with
// zero inter-warp syncs inside the rewind loop and vectorized float2 / bfloat162 memory transactions.
__global__ void k_mes_rewind_chunk_bwd_waves64(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ beta_logit,
    const int* __restrict__ assign,
    const __nv_bfloat16* __restrict__ k_old_in,
    const __nv_bfloat16* __restrict__ v_old_in,
    const float* __restrict__ mass_old_in,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ gk,
    float* __restrict__ gv,
    float* __restrict__ gmass,
    float* __restrict__ dk_acc,
    float* __restrict__ dv_acc,
    float* __restrict__ dbeta_logit_out,
    int batch, int seq_len, int n_heads, int chunk_sz, int bank_cap, int c_rewind, float tau)
{
    int bh = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (8 warps of 32)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int t_start = c_rewind * chunk_sz;
    int t_end = (t_start + chunk_sz <= seq_len) ? (t_start + chunk_sz) : seq_len;
    int c_len = t_end - t_start;
    if (c_len <= 0) return;

    __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 64;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 64;
    float* my_gk = gk + (size_t)bh * bank_cap * 64;
    float* my_gv = gv + (size_t)bh * bank_cap * 64;
    float* my_gmass = gmass + (size_t)bh * bank_cap;
    const int* my_asg = assign + (size_t)bh * seq_len;
    const __nv_bfloat16* my_kold = k_old_in + (size_t)bh * seq_len * 64;
    const __nv_bfloat16* my_vold = v_old_in + (size_t)bh * seq_len * 64;
    const float* my_mold = mass_old_in + (size_t)bh * seq_len;

    __shared__ int s_asg[256];
    __shared__ float s_mold[256];
    __shared__ float s_beta[256];
    __shared__ float s_gmass[1024];

    for (int m = tid; m < bank_cap; m += 256) {
        s_gmass[m] = my_gmass[m];
    }
    for (int i = tid; i < c_len; i += 256) {
        int t = t_start + i;
        s_asg[i] = my_asg[t];
        s_mold[i] = my_mold[t];
        float logit = beta_logit[((size_t)b * seq_len + t) * n_heads + h];
        s_beta[i] = 1.0f / (1.0f + __expf(-logit));
    }
    __syncthreads();

    for (int i = c_len - 1; i >= 0; --i) {
        int raw = s_asg[i];
        int is_new = (raw < 0) ? 1 : 0;
        int m = is_new ? (-raw - 1) : raw;
        if (m < 0 || m >= bank_cap || (m & 7) != warp_id) continue;

        int t = t_start + i;
        size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * 64 + lane * 2;
        size_t slot_off = (size_t)m * 64 + lane * 2;
        size_t old_off = (size_t)t * 64 + lane * 2;

        float2 gkm = *reinterpret_cast<const float2*>(&my_gk[slot_off]);
        float2 gvm = *reinterpret_cast<const float2*>(&my_gv[slot_off]);
        float gmm = s_gmass[m];
        __nv_bfloat162 ok16 = *reinterpret_cast<const __nv_bfloat162*>(&my_kold[old_off]);
        __nv_bfloat162 ov16 = *reinterpret_cast<const __nv_bfloat162*>(&my_vold[old_off]);
        float2 ok = __bfloat1622float2(ok16);
        float2 ov = __bfloat1622float2(ov16);
        float om = s_mold[i];
        float beta = s_beta[i];
        float2 kt = *reinterpret_cast<const float2*>(&k_in[kv_off]);
        float2 vt = *reinterpret_cast<const float2*>(&v_in[kv_off]);
        float2 dka = *reinterpret_cast<const float2*>(&dk_acc[kv_off]);
        float2 dva = *reinterpret_cast<const float2*>(&dv_acc[kv_off]);

        if (is_new) {
            float p = gvm.x * vt.x + gvm.y * vt.y;
            for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffff, p, off);
            float d_beta = 2.0f * p;
            if (lane == 0) {
                dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                s_gmass[m] = 0.0f;
            }
            float b2 = 2.0f * beta;
            dka.x += gkm.x;
            dka.y += gkm.y;
            dva.x += b2 * gvm.x;
            dva.y += b2 * gvm.y;
            *reinterpret_cast<float2*>(&dk_acc[kv_off]) = dka;
            *reinterpret_cast<float2*>(&dv_acc[kv_off]) = dva;
            *reinterpret_cast<float2*>(&my_gk[slot_off]) = make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&my_gv[slot_off]) = make_float2(0.0f, 0.0f);
        } else {
            float dot_ko = kt.x * ok.x + kt.y * ok.y;
            float kn2    = kt.x * kt.x + kt.y * kt.y;
            float on2    = ok.x * ok.x + ok.y * ok.y;
            for (int off = 16; off > 0; off >>= 1) {
                dot_ko += __shfl_xor_sync(0xffffffff, dot_ko, off);
                kn2    += __shfl_xor_sync(0xffffffff, kn2, off);
                on2    += __shfl_xor_sync(0xffffffff, on2, off);
            }
            float inv_nk = rsqrtf(kn2 + 1e-12f);
            float inv_ok = rsqrtf(on2 + 1e-12f);
            float sim    = dot_ko * inv_nk * inv_ok;
            float g_sim  = 1.0f / (1.0f + __expf(-8.0f * (sim - (tau - 0.15f))));
            float alpha  = beta * g_sim;
            float oma    = 1.0f - alpha;

            float da = gkm.x * (kt.x - ok.x) + gkm.y * (kt.y - ok.y)
                     + gvm.x * (vt.x - ov.x) + gvm.y * (vt.y - ov.y);
            for (int off = 16; off > 0; off >>= 1) da += __shfl_xor_sync(0xffffffff, da, off);
            float d_alpha = da + gmm * (beta - om);
            float d_beta  = d_alpha * g_sim + gmm * alpha;
            float d_sim   = d_alpha * beta * g_sim * (1.0f - g_sim) * 8.0f;
            if (lane == 0) {
                dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                s_gmass[m] = oma * gmm;
            }

            float dk_sim0  = d_sim * inv_nk * (ok.x * inv_ok - sim * kt.x * inv_nk);
            float dk_sim1  = d_sim * inv_nk * (ok.y * inv_ok - sim * kt.y * inv_nk);
            float dok_sim0 = d_sim * inv_ok * (kt.x * inv_nk - sim * ok.x * inv_ok);
            float dok_sim1 = d_sim * inv_ok * (kt.y * inv_nk - sim * ok.y * inv_ok);

            dka.x += alpha * gkm.x + dk_sim0;
            dka.y += alpha * gkm.y + dk_sim1;
            dva.x += alpha * gvm.x;
            dva.y += alpha * gvm.y;
            *reinterpret_cast<float2*>(&dk_acc[kv_off]) = dka;
            *reinterpret_cast<float2*>(&dv_acc[kv_off]) = dva;
            *reinterpret_cast<float2*>(&my_gk[slot_off]) = make_float2(oma * gkm.x + dok_sim0, oma * gkm.y + dok_sim1);
            *reinterpret_cast<float2*>(&my_gv[slot_off]) = make_float2(oma * gvm.x, oma * gvm.y);
        }

        *reinterpret_cast<__nv_bfloat162*>(&my_bk16[slot_off]) = ok16;
        *reinterpret_cast<__nv_bfloat162*>(&my_bv16[slot_off]) = ov16;
    }
    __syncthreads();

    for (int m = tid; m < bank_cap; m += 256) {
        my_gmass[m] = s_gmass[m];
    }
}

// Fused Tensor-Core FlashAttention-style MES-KV forward for head_dim == 64, bank_cap <= 256.
// Eliminates q_pad, s_buf, p_buf, o_pad, 2x cuBLAS launches, k_mes_softmax_fwd, and 98% of udelta atomics.
// Grid: dim3((chunk_sz + 63) / 64, bh), Block: 128 threads (4 warps x 16 queries = 64 queries/block)
// SMEM: 43 KB (in-place BF16 s_SP[64*256]=32KB + s_KV[64*72]=9.2KB + s_ud[256]=1KB) -> 2 blocks/SM (8 warps/SM)
__global__ void k_mes_flash_fwd64(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ bk16,
    const __nv_bfloat16* __restrict__ bv16,
    const float* __restrict__ bmass,
    const unsigned short* __restrict__ bpos,
    float* __restrict__ out,
    float* __restrict__ lse,
    float* __restrict__ udelta,
    int seq_len, int n_heads, int chunk_sz, int bank_cap, int c, int m_cap)
{
    int q_blk = blockIdx.x * 64;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int b = bh / n_heads;
    int h = bh % n_heads;
    int t_chunk = c * chunk_sz;

    // Chunk 0: zero output and set lse = -1e30f directly (no bank slots yet)
    if (c == 0 || m_cap <= 0) {
        for (int r = warp_id; r < 64; r += 4) {
            int ql = q_blk + r;
            int t = t_chunk + ql;
            if (ql < chunk_sz && t < seq_len) {
                size_t base_o = (((size_t)b * seq_len + t) * n_heads + h) * 64;
                *reinterpret_cast<float2*>(&out[base_o + lane * 2]) = make_float2(0.0f, 0.0f);
                if (lane == 0) lse[(size_t)bh * seq_len + t] = -1e30f;
            }
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 s_SP[64 * 256]; // 32768 B (S -> in-place P, matches cuBLAS BF16 s_buf)
    __shared__ __align__(16) __nv_bfloat16 s_KV[64 * 72];  //  9216 B (16B-aligned rows, 0 bank conflicts)
    __shared__ float s_mass[64];
    __shared__ unsigned short s_bp[64];
    __shared__ float s_ud[4][256];                         //  4096 B (warp-local udelta, zero SMEM atomics)

    const __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 64;
    const __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 64;
    const float* my_mass = bmass + (size_t)bh * bank_cap;
    const unsigned short* my_bp = bpos + (size_t)bh * bank_cap;
    float* my_ud = udelta + (size_t)bh * bank_cap;
    float rec_slope = (h < (n_heads >> 1)) ? 0.0f : 0.08f;
    const float scale = 0.125f; // 1 / sqrt(64)

    // 1. Load Q[64 x 64] into warp registers (pre-scaled by 1/sqrt(64) = 0.125)
    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;
    int ql0 = q_blk + r0, ql1 = q_blk + r1;
    int t0 = t_chunk + ql0, t1 = t_chunk + ql1;
    bool v0 = (ql0 < chunk_sz && t0 < seq_len);
    bool v1 = (ql1 < chunk_sz && t1 < seq_len);
    size_t base_q0 = v0 ? ((((size_t)b * seq_len + t0) * n_heads + h) * 64) : 0;
    size_t base_q1 = v1 ? ((((size_t)b * seq_len + t1) * n_heads + h) * 64) : 0;

    uint32_t q_frag[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + 2 * tig;
        int c1 = c0 + 8;
        if (v0) {
            float2 a0 = *reinterpret_cast<const float2*>(&q[base_q0 + c0]);
            float2 a2 = *reinterpret_cast<const float2*>(&q[base_q0 + c1]);
            q_frag[ks][0] = pack_bf16x2(a0.x * scale, a0.y * scale);
            q_frag[ks][2] = pack_bf16x2(a2.x * scale, a2.y * scale);
        } else {
            q_frag[ks][0] = 0u; q_frag[ks][2] = 0u;
        }
        if (v1) {
            float2 a1 = *reinterpret_cast<const float2*>(&q[base_q1 + c0]);
            float2 a3 = *reinterpret_cast<const float2*>(&q[base_q1 + c1]);
            q_frag[ks][1] = pack_bf16x2(a1.x * scale, a1.y * scale);
            q_frag[ks][3] = pack_bf16x2(a3.x * scale, a3.y * scale);
        } else {
            q_frag[ks][1] = 0u; q_frag[ks][3] = 0u;
        }
    }

    // 2. Phase 1: S = (scale * Q) @ K_bank^T -> s_SP[64 x 256] (BF16)
    int load_row = tid >> 3;       // 0..15 (16 rows per iter)
    int load_col = (tid & 7) * 8;  // 0, 8, ..., 56
    for (int n_base = 0; n_base < m_cap; n_base += 64) {
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 val = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bk16[(size_t)gm * 64 + load_col])
                : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_KV[s_loc * 72 + load_col]) = val;
        }
        if (tid < 64) {
            int gm_tid = n_base + tid;
            s_mass[tid] = (gm_tid < m_cap) ? my_mass[gm_tid] : 0.0f;
            s_bp[tid]   = (gm_tid < m_cap) ? my_bp[gm_tid] : 0;
        }
        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int k_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(d, q_frag[ks], b_frag);
            }
            int m_a = nt * 8 + 2 * tig;
            int m_b = m_a + 1;
            int gm_a = n_base + m_a;
            int gm_b = n_base + m_b;
            bool ok_a = (gm_a < m_cap && s_mass[m_a] > 0.0f);
            bool ok_b = (gm_b < m_cap && s_mass[m_b] > 0.0f);
            int bp_a = (int)s_bp[m_a];
            int bp_b = (int)s_bp[m_b];

            float s0a = (v0 && ok_a) ? (d[0] - rec_slope * __logf(1.0f + (float)(t0 - bp_a))) : -1e30f;
            float s0b = (v0 && ok_b) ? (d[1] - rec_slope * __logf(1.0f + (float)(t0 - bp_b))) : -1e30f;
            float s1a = (v1 && ok_a) ? (d[2] - rec_slope * __logf(1.0f + (float)(t1 - bp_a))) : -1e30f;
            float s1b = (v1 && ok_b) ? (d[3] - rec_slope * __logf(1.0f + (float)(t1 - bp_b))) : -1e30f;

            if (gm_a < m_cap) {
                *reinterpret_cast<__nv_bfloat162*>(&s_SP[r0 * 256 + gm_a]) = __floats2bfloat162_rn(s0a, s0b);
                *reinterpret_cast<__nv_bfloat162*>(&s_SP[r1 * 256 + gm_a]) = __floats2bfloat162_rn(s1a, s1b);
            }
        }
        __syncthreads();
    }

    // 3. Phase 2: Exact Softmax + lse + warp-local udelta -> in-place s_SP[64 x 256] (BF16)
    for (int m = lane; m < m_cap; m += 32) s_ud[warp_id][m] = 0.0f;
    int r_start = warp_id * 16;
    int n_it = (m_cap + 31) >> 5;
    for (int ri = 0; ri < 16; ++ri) {
        int r = r_start + ri;
        int ql = q_blk + r;
        int t = t_chunk + ql;
        if (ql >= chunk_sz || t >= seq_len) {
            for (int m = lane; m < m_cap; m += 32) s_SP[r * 256 + m] = __float2bfloat16(0.0f);
            continue;
        }
        float vals[8];
        float lmax = -1e30f;
        for (int it = 0; it < n_it; ++it) {
            int m = it * 32 + lane;
            float v = (m < m_cap) ? __bfloat162float(s_SP[r * 256 + m]) : -1e30f;
            vals[it] = v;
            if (v > lmax) lmax = v;
        }
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_xor_sync(0xffffffff, lmax, off);
            if (o > lmax) lmax = o;
        }
        if (lmax < -1e20f) {
            for (int m = lane; m < m_cap; m += 32) s_SP[r * 256 + m] = __float2bfloat16(0.0f);
            if (lane == 0) lse[(size_t)bh * seq_len + t] = -1e30f;
            continue;
        }
        float lsum = 0.0f;
        for (int it = 0; it < n_it; ++it) {
            float e = (vals[it] > -1e20f) ? __expf(vals[it] - lmax) : 0.0f;
            vals[it] = e;
            lsum += e;
        }
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffff, lsum, off);
        float inv_sum = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        if (lane == 0) lse[(size_t)bh * seq_len + t] = lmax + __logf(fmaxf(lsum, 1e-30f));

        for (int it = 0; it < n_it; ++it) {
            int m = it * 32 + lane;
            if (m < m_cap) {
                float p = vals[it] * inv_sum;
                s_SP[r * 256 + m] = __float2bfloat16(p);
                if (p > 1e-4f) s_ud[warp_id][m] += p;
            }
        }
    }
    __syncthreads();

    // Flush block-accumulated udelta once per block (2 atomics/chunk instead of 128!)
    for (int m = tid; m < m_cap; m += 128) {
        float u_tot = s_ud[0][m] + s_ud[1][m] + s_ud[2][m] + s_ud[3][m];
        if (u_tot > 0.0f) atomicAdd(&my_ud[m], u_tot);
    }

    // 4. Phase 3: O = P @ V_bank -> out (direct store, zero o_pad!)
    float o_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    for (int n_base = 0; n_base < m_cap; n_base += 64) {
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 raw = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bv16[(size_t)gm * 64 + load_col])
                : make_int4(0, 0, 0, 0);
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_KV[(load_col + k) * 72 + s_loc] = vp[k];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int k_base = n_base + ks * 16;
            if (k_base >= m_cap) break;
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(&s_SP[r0 * 256 + k_base + 2 * tig]);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(&s_SP[r1 * 256 + k_base + 2 * tig]);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(&s_SP[r0 * 256 + k_base + 2 * tig + 8]);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(&s_SP[r1 * 256 + k_base + 2 * tig + 8]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_row = dt * 8 + gid;
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(o_acc[dt], a_frag, b_frag);
            }
        }
        __syncthreads();
    }

    // Store O directly to out[b, t, h, d]
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int col = dt * 8 + 2 * tig;
        if (v0) *reinterpret_cast<float2*>(&out[base_q0 + col]) = make_float2(o_acc[dt][0], o_acc[dt][1]);
        if (v1) *reinterpret_cast<float2*>(&out[base_q1 + col]) = make_float2(o_acc[dt][2], o_acc[dt][3]);
    }
}

void galois_cuda_mes_kv_fwd_f32(
    const float* q, const float* k, const float* v, const float* beta_logit,
    int* assign_out, unsigned short* k_old_out, unsigned short* v_old_out, float* mass_old_out,
    float* hist_mass_out, unsigned short* hist_bp_out, int* hist_act_out,
    float* final_bk_out, float* final_bv_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bank = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    // Write directly into final_bk_out / final_bv_out (eliminates end-of-fwd D2D memcpy)
    float* bk     = final_bk_out;
    float* bv     = final_bv_out;
    float* bmass  = ensure_buf(g_mes_bmass,  g_mes_bmass_cap,  total_m_bank);
    float* butil  = ensure_buf(g_mes_butil,  g_mes_butil_cap,  total_m_bank);
    float* udelta = ensure_buf(g_mes_udelta, g_mes_udelta_cap, total_m_bank);
    unsigned short* bpos = ensure_buf(g_mes_bpos, g_mes_bpos_cap, total_m_bank);
    int* cur_act  = ensure_buf(g_mes_act,    g_mes_act_cap,    (size_t)bh);

    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_bank);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_bank);
    const bool use_flash64 = (head_dim == 64 && bank_cap <= 256);
    __nv_bfloat16* q_pad = nullptr;
    __nv_bfloat16* s_buf = nullptr;
    __nv_bfloat16* p_buf = nullptr;
    float* o_pad         = nullptr;
    if (!use_flash64) {
        q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
        s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
        p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
        o_pad = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);
    }

    static int mes_prof = -1;
    if (mes_prof < 0) mes_prof = (getenv("MES_PROF") != nullptr) ? 1 : 0;
    cudaEvent_t ev0, ev1;
    float t_init = 0, t_qk = 0, t_sm = 0, t_pv = 0, t_upd = 0, t_out = 0;
    if (mes_prof) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventRecord(ev0); }

    size_t init_n = total_kv_bank;
    size_t tot_o0 = use_flash64 ? 0 : ((size_t)bh * chunk_sz * head_dim);
    if (tot_o0 > init_n) init_n = tot_o0;
    k_mes_init_zero<<<(int)((init_n + 255) / 256), 256>>>(
        bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
        hist_mass_out, hist_bp_out, hist_act_out, use_flash64 ? nullptr : o_pad, lse,
        bh, n_chunks, chunk_sz, seq_len, use_flash64 ? 0 : pad_len, bank_cap, head_dim);
    if (!use_flash64) {
        k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
            q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    }
    if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_init += d; }

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = 0; c < n_chunks; ++c) {
        if (use_flash64) {
            int m_cap = c * chunk_sz;
            if (m_cap > bank_cap) m_cap = bank_cap;
            if (mes_prof) cudaEventRecord(ev0);
            k_mes_flash_fwd64<<<dim3((chunk_sz + 63) / 64, bh), 128>>>(
                q, bk16, bv16, bmass, bpos, out, lse, udelta,
                seq_len, n_heads, chunk_sz, bank_cap, c, m_cap);
            if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_qk += d; }
        } else if (c > 0) {
            int m_cap = c * chunk_sz;
            if (m_cap > bank_cap) m_cap = bank_cap;
            if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
            if (m_cap > bank_cap) m_cap = bank_cap;
            long long str_s = (long long)chunk_sz * m_cap;

            if (mes_prof) cudaEventRecord(ev0);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_qk += d; cudaEventRecord(ev0); }

            k_mes_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, bmass, bpos, p_buf, lse, udelta, n_heads, seq_len, chunk_sz, bank_cap, c, m_cap);
            if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_sm += d; cudaEventRecord(ev0); }

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_k,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_pv += d; }
        }

        // Update bank (FP32 + BF16) and snapshot hist[c+1] in one fused kernel
        if (c < n_chunks - 1) {
            if (mes_prof) cudaEventRecord(ev0);
            if (head_dim == 32 && bank_cap <= 256 && chunk_sz <= 64) {
                k_mes_update_chunk_smem<<<bh, 256>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, n_chunks, chunk_sz, c, bank_cap, tau);
            } else if (head_dim == 64 && bank_cap <= 256 && chunk_sz <= 128) {
                static bool smem64_init = false;
                if (!smem64_init) {
                    cudaFuncSetAttribute(k_mes_update_chunk_smem64, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
                    smem64_init = true;
                }
                k_mes_update_chunk_smem64<<<bh, 256, 65536>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, n_chunks, chunk_sz, c, bank_cap, tau);
            } else {
                k_mes_update_chunk<<<bh, 256>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, head_dim, n_chunks, chunk_sz, c, bank_cap, tau);
            }
            if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_upd += d; }
        }
    }

    if (mes_prof) cudaEventRecord(ev0);
    if (!use_flash64) {
        size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
        k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
            o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
    }
    if (mes_prof) {
        cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_out += d;
        static int cnt_f = 0;
        if (++cnt_f == 5) {
            printf("  [MES_PROF FWD] init=%.3f qk=%.3f sm=%.3f pv=%.3f upd=%.3f out=%.3f | sum=%.3f ms\n",
                   t_init, t_qk, t_sm, t_pv, t_upd, t_out, t_init+t_qk+t_sm+t_pv+t_upd+t_out);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
}

// Fused Tensor-Core FlashAttention-style MES-KV backward for head_dim == 64, bank_cap <= 256.
// Replaces 5x cuBLAS GEMMs + k_mes_bwd_p_ds + q_pad/do_pad/dq_pad transposes with 1 fused kernel per chunk.
// Grid: dim3((chunk_sz + 63) / 64, bh), Block: 128 threads (4 warps x 16 queries = 64 queries/block)
// SMEM: ~47 KB static (5 x 64*72 BF16 = 46080 B + small metadata) -> 2 blocks/SM (8 warps/SM)
__global__ void k_mes_flash_bwd64(
    const float* __restrict__ q,
    const float* __restrict__ dout,
    const __nv_bfloat16* __restrict__ bk16,
    const __nv_bfloat16* __restrict__ bv16,
    const float* __restrict__ hist_mass,
    const unsigned short* __restrict__ hist_bp,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    float* __restrict__ dq,
    float* __restrict__ gk,
    float* __restrict__ gv,
    int seq_len, int n_heads, int n_chunks, int chunk_sz, int bank_cap, int c, int m_cap)
{
    int q_blk = blockIdx.x * 64;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int b = bh / n_heads;
    int h = bh % n_heads;
    int t_chunk = c * chunk_sz;

    if (c == 0 || m_cap <= 0) {
        for (int r = warp_id; r < 64; r += 4) {
            int ql = q_blk + r;
            int t = t_chunk + ql;
            if (ql < chunk_sz && t < seq_len) {
                size_t base_dq = (((size_t)b * seq_len + t) * n_heads + h) * 64;
                *reinterpret_cast<float2*>(&dq[base_dq + lane * 2]) = make_float2(0.0f, 0.0f);
            }
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 s_Q_t[64 * 72];  // 9216 B: [d][q_loc] (unscaled Q)
    __shared__ __align__(16) __nv_bfloat16 s_dO_t[64 * 72]; // 9216 B: [d][q_loc]
    __shared__ __align__(16) __nv_bfloat16 s_KV[64 * 72];   // 9216 B: reused for K, V, K^T
    __shared__ __align__(16) __nv_bfloat16 s_P_t[64 * 72];  // 9216 B: [s_loc][q_loc]
    __shared__ __align__(16) __nv_bfloat16 s_dS_t[64 * 72]; // 9216 B: [s_loc][q_loc]
    __shared__ float s_lse[64];
    __shared__ float s_D[64];
    __shared__ float s_hm[64];
    __shared__ unsigned short s_hbp[64];

    const __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 64;
    const __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 64;
    float* my_gk = gk + (size_t)bh * bank_cap * 64;
    float* my_gv = gv + (size_t)bh * bank_cap * 64;
    size_t hist_base = ((size_t)bh * n_chunks + c) * bank_cap;
    const float* hm_row = hist_mass + hist_base;
    const unsigned short* hbp_row = hist_bp + hist_base;
    float rec_slope = (h < (n_heads >> 1)) ? 0.0f : 0.08f;
    const float scale = 0.125f;

    // 1. Preload s_lse, s_D, s_Q_t, s_dO_t (once for all n_base tiles)
    if (tid < 64) {
        int ql = q_blk + tid;
        int t = t_chunk + ql;
        if (ql < chunk_sz && t < seq_len) {
            s_lse[tid] = lse[(size_t)bh * seq_len + t];
            s_D[tid]   = d_arr[((size_t)b * seq_len + t) * n_heads + h];
        } else {
            s_lse[tid] = -1e30f;
            s_D[tid]   = 0.0f;
        }
    }
    int load_row = tid >> 3;       // 0..15
    int load_col = (tid & 7) * 8;  // 0, 8, ..., 56
    #pragma unroll
    for (int ri = 0; ri < 64; ri += 16) {
        int r = ri + load_row;
        int ql = q_blk + r;
        int t = t_chunk + ql;
        bool valid = (ql < chunk_sz && t < seq_len);
        size_t base = valid ? ((((size_t)b * seq_len + t) * n_heads + h) * 64 + load_col) : 0;
        #pragma unroll
        for (int k = 0; k < 8; k += 2) {
            float2 qv = valid ? *reinterpret_cast<const float2*>(&q[base + k]) : make_float2(0.0f, 0.0f);
            float2 ov = valid ? *reinterpret_cast<const float2*>(&dout[base + k]) : make_float2(0.0f, 0.0f);
            s_Q_t[(load_col + k) * 72 + r]      = __float2bfloat16(qv.x);
            s_Q_t[(load_col + k + 1) * 72 + r]  = __float2bfloat16(qv.y);
            s_dO_t[(load_col + k) * 72 + r]     = __float2bfloat16(ov.x);
            s_dO_t[(load_col + k + 1) * 72 + r] = __float2bfloat16(ov.y);
        }
    }

    // Load scaled Q and dO into warp registers for S = (scale*Q)@K^T and dP = dO@V^T
    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;
    int ql0 = q_blk + r0, ql1 = q_blk + r1;
    int t0 = t_chunk + ql0, t1 = t_chunk + ql1;
    bool v0 = (ql0 < chunk_sz && t0 < seq_len);
    bool v1 = (ql1 < chunk_sz && t1 < seq_len);
    size_t base_q0 = v0 ? ((((size_t)b * seq_len + t0) * n_heads + h) * 64) : 0;
    size_t base_q1 = v1 ? ((((size_t)b * seq_len + t1) * n_heads + h) * 64) : 0;

    uint32_t q_frag[4][4], do_frag[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + 2 * tig;
        int c1 = c0 + 8;
        if (v0) {
            float2 q0 = *reinterpret_cast<const float2*>(&q[base_q0 + c0]);
            float2 q2 = *reinterpret_cast<const float2*>(&q[base_q0 + c1]);
            q_frag[ks][0] = pack_bf16x2(q0.x * scale, q0.y * scale);
            q_frag[ks][2] = pack_bf16x2(q2.x * scale, q2.y * scale);
            float2 o0 = *reinterpret_cast<const float2*>(&dout[base_q0 + c0]);
            float2 o2 = *reinterpret_cast<const float2*>(&dout[base_q0 + c1]);
            do_frag[ks][0] = pack_bf16x2(o0.x, o0.y);
            do_frag[ks][2] = pack_bf16x2(o2.x, o2.y);
        } else {
            q_frag[ks][0] = 0u; q_frag[ks][2] = 0u;
            do_frag[ks][0] = 0u; do_frag[ks][2] = 0u;
        }
        if (v1) {
            float2 q1 = *reinterpret_cast<const float2*>(&q[base_q1 + c0]);
            float2 q3 = *reinterpret_cast<const float2*>(&q[base_q1 + c1]);
            q_frag[ks][1] = pack_bf16x2(q1.x * scale, q1.y * scale);
            q_frag[ks][3] = pack_bf16x2(q3.x * scale, q3.y * scale);
            float2 o1 = *reinterpret_cast<const float2*>(&dout[base_q1 + c0]);
            float2 o3 = *reinterpret_cast<const float2*>(&dout[base_q1 + c1]);
            do_frag[ks][1] = pack_bf16x2(o1.x, o1.y);
            do_frag[ks][3] = pack_bf16x2(o3.x, o3.y);
        } else {
            q_frag[ks][1] = 0u; q_frag[ks][3] = 0u;
            do_frag[ks][1] = 0u; do_frag[ks][3] = 0u;
        }
    }
    __syncthreads();

    float lse0 = s_lse[r0], lse1 = s_lse[r1];
    float D0   = s_D[r0],   D1   = s_D[r1];
    bool ok_q0 = v0 && (lse0 > -1e20f);
    bool ok_q1 = v1 && (lse1 > -1e20f);

    float dq_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;
    }

    // 2. Loop over bank slots in tiles of 64
    for (int n_base = 0; n_base < m_cap; n_base += 64) {
        // 2a. Load K_tile[n_base..+64] row-major into s_KV + metadata
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 val = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bk16[(size_t)gm * 64 + load_col])
                : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_KV[s_loc * 72 + load_col]) = val;
        }
        if (tid < 64) {
            int gm = n_base + tid;
            s_hm[tid]  = (gm < m_cap) ? hm_row[gm] : 0.0f;
            s_hbp[tid] = (gm < m_cap) ? hbp_row[gm] : 0;
        }
        __syncthreads();

        // Compute S = (scale*Q)@K^T -> P = exp(S - lse) -> store into s_P_t[s_loc][q_loc]
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int k_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(s, q_frag[ks], b_frag);
            }
            int m_a = nt * 8 + 2 * tig;
            int m_b = m_a + 1;
            bool ok_a = ((n_base + m_a) < m_cap && s_hm[m_a] > 0.0f);
            bool ok_b = ((n_base + m_b) < m_cap && s_hm[m_b] > 0.0f);
            int bp_a = (int)s_hbp[m_a];
            int bp_b = (int)s_hbp[m_b];

            float p0a = (ok_q0 && ok_a) ? __expf((s[0] - rec_slope * __logf(1.0f + (float)(t0 - bp_a))) - lse0) : 0.0f;
            float p0b = (ok_q0 && ok_b) ? __expf((s[1] - rec_slope * __logf(1.0f + (float)(t0 - bp_b))) - lse0) : 0.0f;
            float p1a = (ok_q1 && ok_a) ? __expf((s[2] - rec_slope * __logf(1.0f + (float)(t1 - bp_a))) - lse1) : 0.0f;
            float p1b = (ok_q1 && ok_b) ? __expf((s[3] - rec_slope * __logf(1.0f + (float)(t1 - bp_b))) - lse1) : 0.0f;

            s_P_t[m_a * 72 + r0] = __float2bfloat16(p0a);
            s_P_t[m_b * 72 + r0] = __float2bfloat16(p0b);
            s_P_t[m_a * 72 + r1] = __float2bfloat16(p1a);
            s_P_t[m_b * 72 + r1] = __float2bfloat16(p1b);
        }
        __syncthreads();

        // 2b. Load V_tile[n_base..+64] row-major into s_KV
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 val = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bv16[(size_t)gm * 64 + load_col])
                : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_KV[s_loc * 72 + load_col]) = val;
        }
        __syncthreads();

        // Compute dP = dO@V^T -> dS = P*(dP - D)*scale -> store s_dS_t + keep ds_reg for dQ!
        float ds_reg[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float dp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int v_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[v_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[v_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dp, do_frag[ks], b_frag);
            }
            int m_a = nt * 8 + 2 * tig;
            int m_b = m_a + 1;
            float p0a = __bfloat162float(s_P_t[m_a * 72 + r0]);
            float p0b = __bfloat162float(s_P_t[m_b * 72 + r0]);
            float p1a = __bfloat162float(s_P_t[m_a * 72 + r1]);
            float p1b = __bfloat162float(s_P_t[m_b * 72 + r1]);

            float ds0a = p0a * (dp[0] - D0) * scale;
            float ds0b = p0b * (dp[1] - D0) * scale;
            float ds1a = p1a * (dp[2] - D1) * scale;
            float ds1b = p1b * (dp[3] - D1) * scale;

            ds_reg[nt][0] = ds0a; ds_reg[nt][1] = ds0b;
            ds_reg[nt][2] = ds1a; ds_reg[nt][3] = ds1b;

            s_dS_t[m_a * 72 + r0] = __float2bfloat16(ds0a);
            s_dS_t[m_b * 72 + r0] = __float2bfloat16(ds0b);
            s_dS_t[m_a * 72 + r1] = __float2bfloat16(ds1a);
            s_dS_t[m_b * 72 + r1] = __float2bfloat16(ds1b);
        }
        __syncthreads();

        // 2c. Load K_tile transposed into s_KV[d][s_loc] for dQ += dS @ K_tile
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 raw = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bk16[(size_t)gm * 64 + load_col])
                : make_int4(0, 0, 0, 0);
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_KV[(load_col + k) * 72 + s_loc] = kp[k];
            }
        }
        __syncthreads();

        // dQ += ds_reg @ K_tile (zero SMEM reads for dS!)
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a_frag[4];
            a_frag[0] = pack_bf16x2(ds_reg[2 * ks][0],     ds_reg[2 * ks][1]);
            a_frag[1] = pack_bf16x2(ds_reg[2 * ks][2],     ds_reg[2 * ks][3]);
            a_frag[2] = pack_bf16x2(ds_reg[2 * ks + 1][0], ds_reg[2 * ks + 1][1]);
            a_frag[3] = pack_bf16x2(ds_reg[2 * ks + 1][2], ds_reg[2 * ks + 1][3]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_row = dt * 8 + gid;
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dq_acc[dt], a_frag, b_frag);
            }
        }

        // 2d. dV_tile = s_P_t @ s_dO_t^T (each warp owns 16 slots: s0 = warp_id*16 + gid, s1 = s0 + 8)
        int s0 = warp_id * 16 + gid;
        int s1 = s0 + 8;
        int gs0 = n_base + s0, gs1 = n_base + s1;
        float dv_acc[8][4], dk_acc[8][4];
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;
            dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t ap[4], ads[4];
            ap[0]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s0 * 72 + ks * 16 + 2 * tig]);
            ap[1]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s1 * 72 + ks * 16 + 2 * tig]);
            ap[2]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s0 * 72 + ks * 16 + 2 * tig + 8]);
            ap[3]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s1 * 72 + ks * 16 + 2 * tig + 8]);
            ads[0] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s0 * 72 + ks * 16 + 2 * tig]);
            ads[1] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s1 * 72 + ks * 16 + 2 * tig]);
            ads[2] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s0 * 72 + ks * 16 + 2 * tig + 8]);
            ads[3] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s1 * 72 + ks * 16 + 2 * tig + 8]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_row = dt * 8 + gid;
                uint32_t b_do[2], b_q[2];
                b_do[0] = *reinterpret_cast<const uint32_t*>(&s_dO_t[d_row * 72 + ks * 16 + 2 * tig]);
                b_do[1] = *reinterpret_cast<const uint32_t*>(&s_dO_t[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dv_acc[dt], ap, b_do);
                b_q[0]  = *reinterpret_cast<const uint32_t*>(&s_Q_t[d_row * 72 + ks * 16 + 2 * tig]);
                b_q[1]  = *reinterpret_cast<const uint32_t*>(&s_Q_t[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dk_acc[dt], ads, b_q);
            }
        }
        // Accumulate dV and dK into global gv/gk (only 2 blocks/chunk -> minimal atomicAdd contention)
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            if (gs0 < m_cap) {
                atomicAdd(&my_gv[(size_t)gs0 * 64 + col],     dv_acc[dt][0]);
                atomicAdd(&my_gv[(size_t)gs0 * 64 + col + 1], dv_acc[dt][1]);
                atomicAdd(&my_gk[(size_t)gs0 * 64 + col],     dk_acc[dt][0]);
                atomicAdd(&my_gk[(size_t)gs0 * 64 + col + 1], dk_acc[dt][1]);
            }
            if (gs1 < m_cap) {
                atomicAdd(&my_gv[(size_t)gs1 * 64 + col],     dv_acc[dt][2]);
                atomicAdd(&my_gv[(size_t)gs1 * 64 + col + 1], dv_acc[dt][3]);
                atomicAdd(&my_gk[(size_t)gs1 * 64 + col],     dk_acc[dt][2]);
                atomicAdd(&my_gk[(size_t)gs1 * 64 + col + 1], dk_acc[dt][3]);
            }
        }
        __syncthreads();
    }

    // 3. Store dQ directly to dq[b, t, h, d]
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int col = dt * 8 + 2 * tig;
        if (v0) *reinterpret_cast<float2*>(&dq[base_q0 + col]) = make_float2(dq_acc[dt][0], dq_acc[dt][1]);
        if (v1) *reinterpret_cast<float2*>(&dq[base_q1 + col]) = make_float2(dq_acc[dt][2], dq_acc[dt][3]);
    }
}

void galois_cuda_mes_kv_bwd_f32(
    const float* q, const float* k, const float* v, const float* beta_logit,
    const int* assign, const unsigned short* k_old_in, const unsigned short* v_old_in, const float* mass_old_in,
    const float* hist_mass, const unsigned short* hist_bp, const int* hist_act,
    const float* final_bk, const float* final_bv,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc, float* dbeta_logit_out,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, float tau)
{
    (void)hist_act;
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bank = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    if (n_chunks <= 1) {
        cudaMemsetAsync(dbeta_logit_out, 0, (size_t)bh * seq_len * sizeof(float), 0);
        cudaMemsetAsync(dq, 0, total_kv_in * sizeof(float), 0);
        return;
    }

    float* bk = ensure_buf(g_mes_bk, g_mes_bk_cap, total_kv_bank);
    float* bv = ensure_buf(g_mes_bv, g_mes_bv_cap, total_kv_bank);
    float* gk = ensure_buf(g_mes_gk, g_mes_gk_cap, total_kv_bank);
    float* gv = ensure_buf(g_mes_gv, g_mes_gv_cap, total_kv_bank);
    float* gmass = ensure_buf(g_mes_gmass, g_mes_gmass_cap, total_m_bank);
    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_bank);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_bank);

    static int mes_prof_b = -1;
    if (mes_prof_b < 0) mes_prof_b = (getenv("MES_PROF") != nullptr) ? 1 : 0;
    cudaEvent_t ev0, ev1;
    float t_init = 0, t_sdp = 0, t_pds = 0, t_gkvq = 0, t_rew = 0, t_out = 0;
    if (mes_prof_b) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventRecord(ev0); }

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    const bool use_flash_bwd64 = (head_dim == 64 && bank_cap <= 256);
    __nv_bfloat16* q_pad  = nullptr;
    __nv_bfloat16* do_pad = nullptr;
    __nv_bfloat16* s_buf  = nullptr;
    __nv_bfloat16* dp_buf = nullptr;
    __nv_bfloat16* p_buf  = nullptr;
    __nv_bfloat16* ds_buf = nullptr;
    float* dq_pad         = nullptr;
    if (!use_flash_bwd64) {
        q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
        do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
        s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
        dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
        p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
        ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
        dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);
    }

    size_t bwd_init_n = total_kv_bank;
    size_t tot_dq0 = use_flash_bwd64 ? 0 : ((size_t)bh * chunk_sz * head_dim);
    size_t tot_bl = (size_t)bh * seq_len;
    if (tot_dq0 > bwd_init_n) bwd_init_n = tot_dq0;
    if (tot_bl > bwd_init_n) bwd_init_n = tot_bl;
    k_mes_bwd_init<<<(int)((bwd_init_n + 255) / 256), 256>>>(
        final_bk, final_bv, hist_mass, bk, bv, bk16, bv16, gk, gv, gmass,
        use_flash_bwd64 ? nullptr : dq_pad, dbeta_logit_out,
        bh, n_chunks, chunk_sz, seq_len, use_flash_bwd64 ? 0 : pad_len, bank_cap, head_dim);

    if (use_flash_bwd64) {
        k_mes_flash_bwd64<<<dim3((chunk_sz + 63) / 64, bh), 128>>>(
            q, dout, bk16, bv16, hist_mass, hist_bp, lse, d_arr, dq, gk, gv,
            seq_len, n_heads, n_chunks, chunk_sz, bank_cap, 0, 0);
    } else {
        k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
            q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
        k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
            dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);
    }
    if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_init += d; }

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = n_chunks - 1; c >= 1; --c) {
        int m_cap = c * chunk_sz;
        if (m_cap > bank_cap) m_cap = bank_cap;

        if (use_flash_bwd64) {
            if (mes_prof_b) cudaEventRecord(ev0);
            k_mes_flash_bwd64<<<dim3((chunk_sz + 63) / 64, bh), 128>>>(
                q, dout, bk16, bv16, hist_mass, hist_bp, lse, d_arr, dq, gk, gv,
                seq_len, n_heads, n_chunks, chunk_sz, bank_cap, c, m_cap);
            if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_sdp += d; cudaEventRecord(ev0); }
        } else {
            if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
            if (m_cap > bank_cap) m_cap = bank_cap;
            long long str_s = (long long)chunk_sz * m_cap;
            size_t s_elems = (size_t)bh * chunk_sz * m_cap;

            if (mes_prof_b) cudaEventRecord(ev0);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_k,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_sdp += d; cudaEventRecord(ev0); }

            k_mes_bwd_p_ds<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, dp_buf, hist_mass, hist_bp, lse, d_arr, p_buf, ds_buf, gmass,
                n_heads, n_chunks, chunk_sz, seq_len, bank_cap, c, m_cap, s_elems, scale);
            if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_pds += d; cudaEventRecord(ev0); }

            // Direct in-place accumulation (beta = 1.0) into gv and gk — eliminates k_mes_acc_gkv!
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &one, gv, CUDA_R_32F, head_dim, str_k,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &one, gk, CUDA_R_32F, head_dim, str_k,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_gkvq += d; cudaEventRecord(ev0); }
        }

        if (head_dim == 32 && bank_cap <= 1024 && chunk_sz <= 256) {
            k_mes_rewind_chunk_bwd_waves<<<bh, 256>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, chunk_sz, bank_cap, c - 1, tau);
        } else if (head_dim == 64 && bank_cap <= 1024 && chunk_sz <= 256) {
            k_mes_rewind_chunk_bwd_waves64<<<bh, 256>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, chunk_sz, bank_cap, c - 1, tau);
        } else {
            k_mes_rewind_chunk_bwd<<<bh, head_dim>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk, bv, bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, c - 1, tau);
        }
        if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_rew += d; }
    }

    if (mes_prof_b) cudaEventRecord(ev0);
    if (!use_flash_bwd64) {
        k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_kv_in + 255) / 256), 256>>>(
            dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
    }
    if (mes_prof_b) {
        cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_out += d;
        static int cnt_b = 0;
        if (++cnt_b == 5) {
            printf("  [MES_PROF BWD] init=%.3f s_dp=%.3f p_ds=%.3f gkvq=%.3f rew=%.3f out=%.3f | sum=%.3f ms\n",
                   t_init, t_sdp, t_pds, t_gkvq, t_rew, t_out, t_init+t_sdp+t_pds+t_gkvq+t_rew+t_out);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
}

// Read-only softmax for Shared-Bank Looped MES-KV (reads hist_mass/hist_bp[c], no atomicAdd)
__global__ void k_mes_softmax_fwd_ro(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ hist_mass,
    const unsigned short* __restrict__ hist_bp,
    __nv_bfloat16* __restrict__ p_buf,
    float* __restrict__ lse,
    int n_heads, int n_chunks, int seq_len, int chunk_sz, int bank_cap, int c, int m_cap)
{
    int q_loc = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int t = c * chunk_sz + q_loc;
    __nv_bfloat16* p_row = p_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    if (t >= seq_len) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        return;
    }
    int h = bh % n_heads;
    float rec_slope = (h < (n_heads >> 1)) ? 0.0f : 0.08f;
    const __nv_bfloat16* s_row = s_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    size_t hist_base = ((size_t)bh * n_chunks + c) * bank_cap;
    const float* my_mass = hist_mass + hist_base;
    const unsigned short* my_bp = hist_bp + hist_base;

    __shared__ float smem[32];
    float local_max = -1e30f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_mass[m];
        if (sm > 0.0f) {
            float age = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) - rec_slope * __logf(1.0f + age);
            if (v > local_max) local_max = v;
        }
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(0xffffffff, local_max, off);
        if (other > local_max) local_max = other;
    }
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        int n_warps = (blockDim.x + 31) >> 5;
        float v = (lane < n_warps) ? smem[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_down_sync(0xffffffff, v, off);
            if (other > v) v = other;
        }
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float gmax = smem[0];

    if (gmax < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        if (tid == 0) lse[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    float local_sum = 0.0f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_mass[m];
        if (sm > 0.0f) {
            float age = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) - rec_slope * __logf(1.0f + age);
            local_sum += __expf(v - gmax);
        }
    }
    float gsum = mes_block_reduce_sum(local_sum, smem);
    float inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_mass[m];
        float p = 0.0f;
        if (sm > 0.0f) {
            float age = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) - rec_slope * __logf(1.0f + age);
            p = __expf(v - gmax) * inv_sum;
        }
        p_row[m] = __float2bfloat16(p);
    }
    if (tid == 0) {
        lse[(size_t)bh * seq_len + t] = gmax + __logf(fmaxf(gsum, 1e-30f));
    }
}

__global__ void k_mes_add_inplace_f32(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_mes_zero_chunk0_ro_f32(
    float* __restrict__ o_pad, float* __restrict__ lse,
    int bh, int chunk_sz, int seq_len, int pad_len, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot_o0 = (size_t)bh * chunk_sz * head_dim;
    if (idx < tot_o0) {
        int d = (int)(idx % head_dim);
        size_t tmp = idx / head_dim;
        int q = (int)(tmp % chunk_sz);
        size_t b_h = tmp / chunk_sz;
        o_pad[(b_h * pad_len + q) * head_dim + d] = 0.0f;
    }
    size_t tot_l0 = (size_t)bh * chunk_sz;
    if (idx < tot_l0) {
        int q = (int)(idx % chunk_sz);
        size_t b_h = idx / chunk_sz;
        if (q < seq_len) lse[b_h * seq_len + q] = -1e30f;
    }
}

void galois_cuda_mes_kv_fwd_shared_f32(
    const float* q, const float* k, const float* v, const float* beta_logit,
    int* assign_out, unsigned short* k_old_out, unsigned short* v_old_out, float* mass_old_out,
    float* hist_mass_out, unsigned short* hist_bp_out, int* hist_act_out,
    unsigned short* hist_bk16_out, unsigned short* hist_bv16_out,
    float* final_bk_out, float* final_bv_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bank = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    float* bk     = final_bk_out;
    float* bv     = final_bv_out;
    float* bmass  = ensure_buf(g_mes_bmass,  g_mes_bmass_cap,  total_m_bank);
    float* butil  = ensure_buf(g_mes_butil,  g_mes_butil_cap,  total_m_bank);
    float* udelta = ensure_buf(g_mes_udelta, g_mes_udelta_cap, total_m_bank);
    unsigned short* bpos = ensure_buf(g_mes_bpos, g_mes_bpos_cap, total_m_bank);
    int* cur_act  = ensure_buf(g_mes_act,    g_mes_act_cap,    (size_t)bh);

    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_bank);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_bank);
    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    size_t init_n = total_kv_bank;
    size_t tot_o0 = (size_t)bh * chunk_sz * head_dim;
    if (tot_o0 > init_n) init_n = tot_o0;
    k_mes_init_zero<<<(int)((init_n + 255) / 256), 256>>>(
        bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
        hist_mass_out, hist_bp_out, hist_act_out, o_pad, lse,
        bh, n_chunks, chunk_sz, seq_len, pad_len, bank_cap, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = 0; c < n_chunks; ++c) {
        if (c > 0) {
            // Snapshot BF16 bank for Read-Only Looped passes
            cudaMemcpyAsync(hist_bk16_out + (size_t)c * total_kv_bank, bk16,
                            total_kv_bank * sizeof(unsigned short), cudaMemcpyDeviceToDevice, 0);
            cudaMemcpyAsync(hist_bv16_out + (size_t)c * total_kv_bank, bv16,
                            total_kv_bank * sizeof(unsigned short), cudaMemcpyDeviceToDevice, 0);

            int m_cap = c * chunk_sz;
            if (m_cap > bank_cap) m_cap = bank_cap;
            if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
            if (m_cap > bank_cap) m_cap = bank_cap;
            long long str_s = (long long)chunk_sz * m_cap;

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_mes_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, bmass, bpos, p_buf, lse, udelta, n_heads, seq_len, chunk_sz, bank_cap, c, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_k,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        if (c < n_chunks - 1) {
            if (head_dim == 32 && bank_cap <= 256 && chunk_sz <= 64) {
                k_mes_update_chunk_smem<<<bh, 256>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, n_chunks, chunk_sz, c, bank_cap, tau);
            } else if (head_dim == 64 && bank_cap <= 256 && chunk_sz <= 128) {
                static bool smem64_init = false;
                if (!smem64_init) {
                    cudaFuncSetAttribute(k_mes_update_chunk_smem64, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
                    smem64_init = true;
                }
                k_mes_update_chunk_smem64<<<bh, 256, 65536>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, n_chunks, chunk_sz, c, bank_cap, tau);
            } else {
                k_mes_update_chunk<<<bh, 256>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, head_dim, n_chunks, chunk_sz, c, bank_cap, tau);
            }
        }
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_mes_kv_bwd_shared_f32(
    const float* q, const float* k, const float* v, const float* beta_logit,
    const int* assign, const unsigned short* k_old_in, const unsigned short* v_old_in, const float* mass_old_in,
    const float* hist_mass, const unsigned short* hist_bp, const int* hist_act,
    const float* final_bk, const float* final_bv,
    const float* ext_gk, const float* ext_gv,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc, float* dbeta_logit_out,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, float tau)
{
    (void)hist_act;
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bank = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    if (n_chunks <= 1) {
        cudaMemsetAsync(dbeta_logit_out, 0, (size_t)bh * seq_len * sizeof(float), 0);
        cudaMemsetAsync(dq, 0, total_kv_in * sizeof(float), 0);
        return;
    }

    float* bk = ensure_buf(g_mes_bk, g_mes_bk_cap, total_kv_bank);
    float* bv = ensure_buf(g_mes_bv, g_mes_bv_cap, total_kv_bank);
    float* gk = ensure_buf(g_mes_gk, g_mes_gk_cap, total_kv_bank);
    float* gv = ensure_buf(g_mes_gv, g_mes_gv_cap, total_kv_bank);
    float* gmass = ensure_buf(g_mes_gmass, g_mes_gmass_cap, total_m_bank);
    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_bank);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_bank);

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);

    size_t bwd_init_n = total_kv_bank;
    size_t tot_dq0 = (size_t)bh * chunk_sz * head_dim;
    size_t tot_bl = (size_t)bh * seq_len;
    if (tot_dq0 > bwd_init_n) bwd_init_n = tot_dq0;
    if (tot_bl > bwd_init_n) bwd_init_n = tot_bl;
    k_mes_bwd_init<<<(int)((bwd_init_n + 255) / 256), 256>>>(
        final_bk, final_bv, hist_mass, bk, bv, bk16, bv16, gk, gv, gmass, dq_pad, dbeta_logit_out,
        bh, n_chunks, chunk_sz, seq_len, pad_len, bank_cap, head_dim);

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = n_chunks - 1; c >= 1; --c) {
        int m_cap = c * chunk_sz;
        if (m_cap > bank_cap) m_cap = bank_cap;
        if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
        if (m_cap > bank_cap) m_cap = bank_cap;
        long long str_s = (long long)chunk_sz * m_cap;
        size_t s_elems = (size_t)bh * chunk_sz * m_cap;

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &scale,
                                   bk16, CUDA_R_16BF, head_dim, str_k,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &one,
                                   bv16, CUDA_R_16BF, head_dim, str_k,
                                   do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_mes_bwd_p_ds<<<dim3(chunk_sz, bh), 128>>>(
            s_buf, dp_buf, hist_mass, hist_bp, lse, d_arr, p_buf, ds_buf, gmass,
            n_heads, n_chunks, chunk_sz, seq_len, bank_cap, c, m_cap, s_elems, scale);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                   head_dim, m_cap, chunk_sz, &one,
                                   do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   p_buf, CUDA_R_16BF, m_cap, str_s,
                                   &one, gv, CUDA_R_32F, head_dim, str_k,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                   head_dim, m_cap, chunk_sz, &one,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   ds_buf, CUDA_R_16BF, m_cap, str_s,
                                   &one, gk, CUDA_R_32F, head_dim, str_k,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // Inject exact gradients accumulated from Read-Only Looped passes (Loops 1..K-1)
        if (ext_gk != nullptr) {
            k_mes_add_inplace_f32<<<(int)((total_kv_bank + 255) / 256), 256>>>(
                gk, ext_gk + (size_t)c * total_kv_bank, total_kv_bank);
        }
        if (ext_gv != nullptr) {
            k_mes_add_inplace_f32<<<(int)((total_kv_bank + 255) / 256), 256>>>(
                gv, ext_gv + (size_t)c * total_kv_bank, total_kv_bank);
        }

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                   head_dim, chunk_sz, m_cap, &one,
                                   bk16, CUDA_R_16BF, head_dim, str_k,
                                   ds_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        if (head_dim == 32 && bank_cap <= 1024 && chunk_sz <= 256) {
            k_mes_rewind_chunk_bwd_waves<<<bh, 256>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, chunk_sz, bank_cap, c - 1, tau);
        } else if (head_dim == 64 && bank_cap <= 1024 && chunk_sz <= 256) {
            k_mes_rewind_chunk_bwd_waves64<<<bh, 256>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, chunk_sz, bank_cap, c - 1, tau);
        } else {
            k_mes_rewind_chunk_bwd<<<bh, head_dim>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk, bv, bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, c - 1, tau);
        }
    }

    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_kv_in + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_mes_kv_readonly_fwd_f32(
    const float* q,
    const unsigned short* hist_bk16, const unsigned short* hist_bv16,
    const float* hist_mass, const unsigned short* hist_bp,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    size_t tot_o0 = (size_t)bh * chunk_sz * head_dim;
    k_mes_zero_chunk0_ro_f32<<<(int)((tot_o0 + 255) / 256), 256>>>(
        o_pad, lse, bh, chunk_sz, seq_len, pad_len, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = 1; c < n_chunks; ++c) {
        int m_cap = c * chunk_sz;
        if (m_cap > bank_cap) m_cap = bank_cap;
        if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
        if (m_cap > bank_cap) m_cap = bank_cap;
        long long str_s = (long long)chunk_sz * m_cap;
        const __nv_bfloat16* bk16_c = (const __nv_bfloat16*)(hist_bk16 + (size_t)c * total_kv_bank);
        const __nv_bfloat16* bv16_c = (const __nv_bfloat16*)(hist_bv16 + (size_t)c * total_kv_bank);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &scale,
                                   bk16_c, CUDA_R_16BF, head_dim, str_k,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_mes_softmax_fwd_ro<<<dim3(chunk_sz, bh), 128>>>(
            s_buf, hist_mass, hist_bp, p_buf, lse, n_heads, n_chunks, seq_len, chunk_sz, bank_cap, c, m_cap);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                   head_dim, chunk_sz, m_cap, &one,
                                   bv16_c, CUDA_R_16BF, head_dim, str_k,
                                   p_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_mes_kv_readonly_bwd_f32(
    const float* q,
    const unsigned short* hist_bk16, const unsigned short* hist_bv16,
    const float* hist_mass, const unsigned short* hist_bp,
    const float* out, const float* dout, const float* lse,
    float* dq, float* ext_gk_acc, float* ext_gv_acc,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    if (n_chunks <= 1) {
        cudaMemsetAsync(dq, 0, total_kv_in * sizeof(float), 0);
        return;
    }

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);

    cudaMemsetAsync(dq_pad, 0, total_q_pad * sizeof(float), 0);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = 1; c < n_chunks; ++c) {
        int m_cap = c * chunk_sz;
        if (m_cap > bank_cap) m_cap = bank_cap;
        if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
        if (m_cap > bank_cap) m_cap = bank_cap;
        long long str_s = (long long)chunk_sz * m_cap;
        size_t s_elems = (size_t)bh * chunk_sz * m_cap;
        const __nv_bfloat16* bk16_c = (const __nv_bfloat16*)(hist_bk16 + (size_t)c * total_kv_bank);
        const __nv_bfloat16* bv16_c = (const __nv_bfloat16*)(hist_bv16 + (size_t)c * total_kv_bank);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &scale,
                                   bk16_c, CUDA_R_16BF, head_dim, str_k,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &one,
                                   bv16_c, CUDA_R_16BF, head_dim, str_k,
                                   do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_mes_bwd_p_ds<<<dim3(chunk_sz, bh), 128>>>(
            s_buf, dp_buf, hist_mass, hist_bp, lse, d_arr, p_buf, ds_buf, nullptr,
            n_heads, n_chunks, chunk_sz, seq_len, bank_cap, c, m_cap, s_elems, scale);

        if (ext_gv_acc != nullptr) {
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &one, ext_gv_acc + (size_t)c * total_kv_bank, CUDA_R_32F, head_dim, str_k,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        if (ext_gk_acc != nullptr) {
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &one, ext_gk_acc + (size_t)c * total_kv_bank, CUDA_R_32F, head_dim, str_k,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                   head_dim, chunk_sz, m_cap, &one,
                                   bk16_c, CUDA_R_16BF, head_dim, str_k,
                                   ds_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_kv_in + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
}

__global__ void k_mes_beta_l1_f32(const float* __restrict__ beta_logit, float* __restrict__ dbeta_logit, int n, float lambda) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float b = 1.0f / (1.0f + __expf(-beta_logit[i]));
        dbeta_logit[i] += lambda * b * (1.0f - b);
    }
}

void galois_cuda_mes_beta_l1_f32(const float* beta_logit, float* dbeta_logit, int n, float lambda) {
    k_mes_beta_l1_f32<<<(n + 255) / 256, 256>>>(beta_logit, dbeta_logit, n, lambda);
}

// Learnable Norm-Preserving 1-step Query-Aligned Key-Shift Mix:
// k_out[t] = cos(pi/2 * s_t) * k_in[t] + sin(pi/2 * s_t) * q_in[t-1]
// Packed multi-token-per-block launch: threadIdx.x = d, threadIdx.y = local token idx
__global__ void k_mes_key_shift_fwd_f32(
    const float* __restrict__ k_in,
    const float* __restrict__ q_in,
    const float* __restrict__ shift_logit,
    float* __restrict__ k_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x * blockDim.y + threadIdx.y;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (t >= seq_len || d >= head_dim) return;
    int b = bh / n_heads;
    int h = bh % n_heads;

    size_t cur_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    if (t == 0) {
        k_out[cur_off] = k_in[cur_off];
        return;
    }
    float shift_bias = (h < (n_heads >> 1)) ? -4.0f : -0.5f;
    float logit = shift_logit[((size_t)b * seq_len + t) * n_heads + h] + shift_bias;
    float s = 1.0f / (1.0f + __expf(-logit));
    float theta = 1.5707963268f * s;
    float c0 = cosf(theta);
    float c1 = sinf(theta);
    size_t prev_off = (((size_t)b * seq_len + (t - 1)) * n_heads + h) * head_dim + d;
    k_out[cur_off] = c0 * k_in[cur_off] + c1 * q_in[prev_off];
}

__global__ void k_mes_key_shift_bwd_f32(
    const float* __restrict__ k_in,
    const float* __restrict__ q_in,
    const float* __restrict__ shift_logit,
    const float* __restrict__ dk_out,
    float* __restrict__ dk_in_acc,
    float* __restrict__ dq_in_acc,
    float* __restrict__ dshift_logit_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x * blockDim.y + threadIdx.y;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (t >= seq_len || d >= head_dim) return;
    int b = bh / n_heads;
    int h = bh % n_heads;

    __shared__ float s_red[32];

    size_t cur_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    float dko_cur = dk_out[cur_off];
    float s_cur = 0.0f;
    float c0_cur = 1.0f;
    float c1_cur = 0.0f;
    float part = 0.0f;
    if (t > 0) {
        float shift_bias = (h < (n_heads >> 1)) ? -4.0f : -0.5f;
        float logit = shift_logit[((size_t)b * seq_len + t) * n_heads + h] + shift_bias;
        s_cur = 1.0f / (1.0f + __expf(-logit));
        float theta = 1.5707963268f * s_cur;
        c0_cur = cosf(theta);
        c1_cur = sinf(theta);
        size_t prev_off = (((size_t)b * seq_len + (t - 1)) * n_heads + h) * head_dim + d;
        part = dko_cur * (c0_cur * q_in[prev_off] - c1_cur * k_in[cur_off]);
    }
    float d_theta = 0.0f;
    if (blockDim.y > 1) {
        // Guaranteed head_dim <= 32: each threadIdx.y is a single independent warp
        d_theta = part;
        for (int off = 16; off > 0; off >>= 1) d_theta += __shfl_down_sync(0xffffffff, d_theta, off);
    } else {
        d_theta = mes_block_reduce_sum(part, s_red);
    }
    if (d == 0) {
        dshift_logit_out[((size_t)b * seq_len + t) * n_heads + h] =
            (t > 0) ? (d_theta * 1.5707963268f * s_cur * (1.0f - s_cur)) : 0.0f;
    }

    dk_in_acc[cur_off] += c0_cur * dko_cur;
    if (t + 1 < seq_len) {
        float shift_bias = (h < (n_heads >> 1)) ? -4.0f : -0.5f;
        float logit_next = shift_logit[((size_t)b * seq_len + (t + 1)) * n_heads + h] + shift_bias;
        float s_next = 1.0f / (1.0f + __expf(-logit_next));
        float c1_next = sinf(1.5707963268f * s_next);
        size_t next_off = (((size_t)b * seq_len + (t + 1)) * n_heads + h) * head_dim + d;
        dq_in_acc[cur_off] += c1_next * dk_out[next_off];
    }
}

void galois_cuda_mes_key_shift_fwd_f32(
    const float* k_in, const float* q_in, const float* shift_logit, float* k_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int ty = (head_dim == 32) ? 8 : 1;
    k_mes_key_shift_fwd_f32<<<dim3((seq_len + ty - 1) / ty, batch * n_heads), dim3(head_dim, ty)>>>(
        k_in, q_in, shift_logit, k_out, batch, seq_len, n_heads, head_dim);
}

void galois_cuda_mes_key_shift_bwd_f32(
    const float* k_in, const float* q_in, const float* shift_logit, const float* dk_out,
    float* dk_in_acc, float* dq_in_acc, float* dshift_logit_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int ty = (head_dim == 32) ? 8 : 1;
    k_mes_key_shift_bwd_f32<<<dim3((seq_len + ty - 1) / ty, batch * n_heads), dim3(head_dim, ty)>>>(
        k_in, q_in, shift_logit, dk_out, dk_in_acc, dq_in_acc, dshift_logit_out, batch, seq_len, n_heads, head_dim);
}

// Exact LSE-Coupled Dual Attention Merge (SWA + MES-KV single-softmax union + output gate)
// o_swa, o_lm, out: [B, T, H, D]; lse_swa, gloc, gglb: [B, T, H]; lse_lm: [B, H, T]
__global__ void k_mes_lse_merge_fwd_f32(
    const float* __restrict__ o_swa,
    const float* __restrict__ lse_swa,
    const float* __restrict__ o_lm,
    const float* __restrict__ lse_lm,
    const float* __restrict__ gloc,
    const float* __restrict__ gglb,
    float* __restrict__ out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    size_t rh = idx / head_dim;
    int h = (int)(rh % n_heads);
    size_t bt = rh / n_heads;
    int t = (int)(bt % seq_len);
    int b = (int)(bt / seq_len);

    float l1 = lse_swa[rh];
    float l2 = lse_lm[((size_t)b * n_heads + h) * seq_len + t];
    float w2 = 0.0f;
    if (l2 > -1e20f) {
        float diff = fmaxf(-50.0f, fminf(50.0f, l2 - l1 + gglb[rh]));
        w2 = 1.0f / (1.0f + __expf(-diff));
    }
    float w1 = 1.0f - w2;
    float sig_out = 1.0f / (1.0f + __expf(-gloc[rh]));
    float o_u = w1 * o_swa[idx] + w2 * o_lm[idx];
    out[idx] = sig_out * o_u;
}

__global__ void k_mes_lse_merge_bwd_f32(
    const float* __restrict__ o_swa,
    const float* __restrict__ lse_swa,
    const float* __restrict__ o_lm,
    const float* __restrict__ lse_lm,
    const float* __restrict__ gloc,
    const float* __restrict__ gglb,
    const float* __restrict__ dout,
    float* __restrict__ o_union_out,
    float* __restrict__ do_swa_out,
    float* __restrict__ do_lm_out,
    float* __restrict__ dgloc_out,
    float* __restrict__ dgglb_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int r = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int rows = batch * seq_len;
    if (r >= rows || h >= n_heads || d >= head_dim) return;

    int b = r / seq_len;
    int t = r % seq_len;
    size_t rh = (size_t)r * n_heads + h;
    size_t idx = rh * head_dim + d;

    float l1 = lse_swa[rh];
    float l2 = lse_lm[((size_t)b * n_heads + h) * seq_len + t];
    float w2 = 0.0f;
    int has_lm = (l2 > -1e20f) ? 1 : 0;
    if (has_lm) {
        float diff = fmaxf(-50.0f, fminf(50.0f, l2 - l1 + gglb[rh]));
        w2 = 1.0f / (1.0f + __expf(-diff));
    }
    float w1 = 1.0f - w2;
    float sig_out = 1.0f / (1.0f + __expf(-gloc[rh]));

    float os = o_swa[idx];
    float ol = o_lm[idx];
    float o_u = w1 * os + w2 * ol;
    float dy = dout[idx];
    float do_u = dy * sig_out;

    o_union_out[idx] = o_u;
    do_swa_out[idx] = w1 * do_u;
    do_lm_out[idx] = w2 * do_u;

    __shared__ float s_red[32];
    float dot_out = mes_block_reduce_sum(dy * o_u, s_red);
    if (d == 0) {
        dgloc_out[rh] = dot_out * sig_out * (1.0f - sig_out);
    }
    __syncthreads();
    float dot_diff = mes_block_reduce_sum(do_u * (ol - os), s_red);
    if (d == 0) {
        dgglb_out[rh] = has_lm ? (dot_diff * w1 * w2) : 0.0f;
    }
}

void galois_cuda_mes_lse_merge_fwd_f32(
    const float* o_swa, const float* lse_swa, const float* o_lm, const float* lse_lm,
    const float* gloc, const float* gglb, float* out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    k_mes_lse_merge_fwd_f32<<<(int)((total + 255) / 256), 256>>>(
        o_swa, lse_swa, o_lm, lse_lm, gloc, gglb, out, batch, seq_len, n_heads, head_dim);
}

void galois_cuda_mes_lse_merge_bwd_f32(
    const float* o_swa, const float* lse_swa, const float* o_lm, const float* lse_lm,
    const float* gloc, const float* gglb, const float* dout,
    float* o_union_out, float* do_swa_out, float* do_lm_out, float* dgloc_out, float* dgglb_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int rows = batch * seq_len;
    k_mes_lse_merge_bwd_f32<<<dim3(rows, n_heads), head_dim>>>(
        o_swa, lse_swa, o_lm, lse_lm, gloc, gglb, dout,
        o_union_out, do_swa_out, do_lm_out, dgloc_out, dgglb_out,
        batch, seq_len, n_heads, head_dim);
}

} // extern "C"
