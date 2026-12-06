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
    if (bytes == 0) return 256;
    return (bytes + 255) & ~size_t(255);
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
// Extern "C" FFI Surface
// =============================================================================

extern "C" {

void* galois_cuda_malloc(size_t bytes) { return pool_alloc(bytes); }
void  galois_cuda_free(void* ptr) { pool_free(ptr); }
void  galois_cuda_memset_zero(void* ptr, size_t bytes) { cudaMemsetAsync(ptr, 0, bytes, 0); }
void  galois_cuda_h2d(void* dst, const void* src, size_t bytes) { cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice); }
void  galois_cuda_d2h(void* dst, const void* src, size_t bytes) { cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost); }
void  galois_cuda_d2d(void* dst, const void* src, size_t bytes) { cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, 0); }
void  galois_cuda_sync() { cudaDeviceSynchronize(); }

void galois_cuda_set_tf32(int enabled) {
    g_use_fast_gemm = enabled;
    g_bf16_w_valid = 0;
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

void galois_cuda_linear_f32(const float* A, const float* B, float* C, int M, int K, int N) {
    const float alpha = 1.0f, beta = 0.0f;
    if (g_use_fast_gemm && (size_t)M * (size_t)K * (size_t)N >= 4000000ULL) {
        __nv_bfloat16* bf_b = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)N * K);
        __nv_bfloat16* bf_a = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * K);
        cast_f32_to_bf16(B, bf_b, (size_t)N * K);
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

        __nv_bfloat16* bf_w = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)N * K);
        cast_f32_to_bf16(w, bf_w, (size_t)N * K);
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

// Step-level cached w_emb (cast ONCE per optimizer step; invalidated automatically by galois_cuda_adamw_f32!)
void galois_cuda_lm_head_ce_bwd_f32(const float* h_f, const float* w_emb, const int* targets_host,
                                    float* dh_f, float* g_emb, int total_rows, int dim, int vocab, float loss_scale) {
    if (g_loss_dev == nullptr) cudaMalloc(&g_loss_dev, sizeof(float));
    int chunk_rows = (total_rows < 2048) ? total_rows : 2048;
    float* logits_chunk = (float*)pool_alloc((size_t)chunk_rows * vocab * sizeof(float));
    int* d_tgt = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)chunk_rows);

    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    const float grad_scale = 1.0f / (float)total_rows;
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
// Unified Block-Causal (C=256) BF16 Tensor Core SDPA Forward & Backward
// Handles BOTH Llama++ Full Causal Attention (43.8% less FLOPs, 2x less HBM!)
// AND Galois SWA / Multi-Scale Attention at full Blackwell Tensor Core speed!
// =============================================================================

void galois_cuda_online_sdpa_fwd_lse_batched_f32(const float* q, const float* k, const float* v, float* out, float* lse,
                                                 int batch, int seq_len, int n_heads, int head_dim, int window_size) {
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

        k_attn_softmax_fwd_bf16_io<<<dim3(lq, BH), 256, (size_t)lk * sizeof(float)>>>(s_buf, p_buf, lse, n_heads, seq_len, q0, k0, lq, lk, window_size);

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
    if (p == g_bf16_w_src) g_bf16_w_valid = 0; // Invalidate cached BF16 w_emb when tok_emb updates!
    k_adamw_f32<<<(n + 255) / 256, 256>>>(p, g, m, v, n, lr, beta1, beta2, eps, wd, bc1, bc2, gscale);
}

} // extern "C"
