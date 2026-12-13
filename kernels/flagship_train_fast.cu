#include "common.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

extern uint64_t g_wcache_epoch;

namespace {

static constexpr int MAX_MULTI_SLOTS     = 12;
static constexpr int MULTI_W_CACHE_CAP   = 32;
static constexpr int MAX_MOE_GATE_LAYERS = 64;

template <typename T>
static void ensure_dev_buf(T** ptr, size_t* cap, size_t needed) {
    if (needed <= *cap && *ptr != nullptr) return;
    if (*ptr) { cudaFree(*ptr); *ptr = nullptr; }
    size_t alloc_n = needed + (needed >> 3) + 1024;
    cudaMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T));
    *cap = alloc_n;
}

template <typename T>
static void ensure_pinned_buf(T** ptr, size_t* cap, size_t needed) {
    if (needed <= *cap && *ptr != nullptr) return;
    if (*ptr) { cudaFreeHost(*ptr); *ptr = nullptr; }
    size_t alloc_n = needed + (needed >> 3) + 1024;
    cudaMallocHost(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T));
    *cap = alloc_n;
}

static __nv_bfloat16* s_bf16_ws_a = nullptr; static size_t s_bf16_cap_a = 0;
static __nv_bfloat16* s_bf16_ws_b = nullptr; static size_t s_bf16_cap_b = 0;
static __nv_bfloat16* s_bf16_ws_c = nullptr; static size_t s_bf16_cap_c = 0;
static float*         s_f32_ws_a  = nullptr; static size_t s_f32_cap_a  = 0;

static int32_t* s_h_tok_tgt_pin = nullptr; static size_t s_h_tok_tgt_cap = 0;
static int32_t* s_d_tok_tgt     = nullptr; static size_t s_d_tok_tgt_cap = 0;
static int      s_staged_rows   = 0;
static int32_t* s_d_idx4        = nullptr; static size_t s_d_idx4_cap    = 0;

static float* s_cached_aux_logits = nullptr; static size_t s_cached_aux_cap = 0;
static bool   s_has_cached_aux    = false;
static int    s_cached_aux_rows   = 0;

static float* s_cached_lm_logits  = nullptr; static size_t s_cached_lm_cap  = 0;
static bool   s_has_cached_lm     = false;
static int    s_cached_lm_rows    = 0;
static int    s_cached_lm_vpad    = 0;

static float* s_d_router_out = nullptr; static size_t s_d_router_cap = 0;
static float* s_h_router_pin = nullptr; static size_t s_h_router_cap = 0;

static float*   s_d_loss_accum    = nullptr;
static float*   s_h_loss_pin      = nullptr;
static float*   s_d_moe_gates_sum = nullptr;
static int32_t* s_d_moe_gates_cnt = nullptr;
static float*   s_h_moe_pin       = nullptr;

static inline void ensure_scalar_slots() {
    if (!s_d_loss_accum) {
        cudaMalloc(reinterpret_cast<void**>(&s_d_loss_accum), sizeof(float));
        cudaMemsetAsync(s_d_loss_accum, 0, sizeof(float));
    }
    if (!s_h_loss_pin) cudaMallocHost(reinterpret_cast<void**>(&s_h_loss_pin), sizeof(float));
    if (!s_d_moe_gates_sum) {
        cudaMalloc(reinterpret_cast<void**>(&s_d_moe_gates_sum), MAX_MOE_GATE_LAYERS * 4 * sizeof(float));
        cudaMemsetAsync(s_d_moe_gates_sum, 0, MAX_MOE_GATE_LAYERS * 4 * sizeof(float));
    }
    if (!s_d_moe_gates_cnt) {
        cudaMalloc(reinterpret_cast<void**>(&s_d_moe_gates_cnt), MAX_MOE_GATE_LAYERS * sizeof(int32_t));
        cudaMemsetAsync(s_d_moe_gates_cnt, 0, MAX_MOE_GATE_LAYERS * sizeof(int32_t));
    }
    if (!s_h_moe_pin) {
        cudaMallocHost(reinterpret_cast<void**>(&s_h_moe_pin),
                       MAX_MOE_GATE_LAYERS * 4 * sizeof(float) + MAX_MOE_GATE_LAYERS * sizeof(int32_t));
    }
}

__global__ void k_f32_to_bf16_vec4(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t n4 = n >> 2, idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[idx];
        __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        uint2 u2;
        memcpy(&u2.x, &lo, 4);
        memcpy(&u2.y, &hi, 4);
        reinterpret_cast<uint2*>(dst)[idx] = u2;
    }
    if (idx == 0) {
        for (size_t i = (n4 << 2); i < n; ++i) dst[i] = __float2bfloat16(src[i]);
    }
}

__global__ void k_f32_to_bf16_scalar(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16(src[idx]);
}

static inline void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n) {
    if (n == 0) return;
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u && n >= 4) {
        unsigned blks = (unsigned)(((n >> 2) + 255) / 256);
        k_f32_to_bf16_vec4<<<blks ? blks : 1u, 256>>>(src, dst, n);
    } else {
        k_f32_to_bf16_scalar<<<(unsigned)((n + 255) / 256), 256>>>(src, dst, n);
    }
}

struct MultiConstPtrMeta {
    const float* ptrs[MAX_MULTI_SLOTS];
    int          offsets[MAX_MULTI_SLOTS + 1];
    int          n_slices;
};

struct MultiMutPtrMeta {
    float* ptrs[MAX_MULTI_SLOTS];
    int    offsets[MAX_MULTI_SLOTS + 1];
    int    n_slices;
};

__device__ __forceinline__ int find_slice_idx(const int* offsets, int n_slices, int idx) {
    int lo = 0, hi = n_slices - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (idx >= offsets[mid]) lo = mid; else hi = mid - 1;
    }
    return lo;
}

__global__ void k_pack_multi_w_bf16(
    MultiConstPtrMeta wm, __nv_bfloat16* __restrict__ w_cat, int n_tot, int n_pad, int in_d
) {
    if ((in_d & 3) == 0) {
        int k4_len = in_d >> 2, k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (k4 >= k4_len) return;
        for (int n = (int)blockIdx.y; n < n_pad; n += (int)gridDim.y) {
            uint2 u2 = {0u, 0u};
            if (n < n_tot) {
                int s = find_slice_idx(wm.offsets, wm.n_slices, n);
                float4 v = reinterpret_cast<const float4*>(wm.ptrs[s] + (size_t)(n - wm.offsets[s]) * in_d)[k4];
                __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
                memcpy(&u2.x, &lo, 4); memcpy(&u2.y, &hi, 4);
            }
            reinterpret_cast<uint2*>(w_cat + (size_t)n * in_d)[k4] = u2;
        }
    } else {
        int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (k >= in_d) return;
        for (int n = (int)blockIdx.y; n < n_pad; n += (int)gridDim.y) {
            float val = 0.0f;
            if (n < n_tot) {
                int s = find_slice_idx(wm.offsets, wm.n_slices, n);
                val = wm.ptrs[s][(size_t)(n - wm.offsets[s]) * in_d + k];
            }
            w_cat[(size_t)n * in_d + k] = __float2bfloat16(val);
        }
    }
}

struct MultiWCacheEntry {
    int            num_weights, in_d, n_tot, n_tot_pad8;
    const float*   w_ptrs[MAX_MULTI_SLOTS];
    int            w_dims[MAX_MULTI_SLOTS];
    uint64_t       epoch, last_use;
    __nv_bfloat16* bf16_cat;
    size_t         cap_elems;
};

static MultiWCacheEntry s_multi_w_cache[MULTI_W_CACHE_CAP] = {};
static uint64_t         s_cache_clock = 1;

static __nv_bfloat16* get_or_pack_multi_w_bf16(
    int nw, const float* const* wp, const int* wd, int in_d, int* out_nt, int* out_np
) {
    int nt = 0;
    MultiConstPtrMeta meta = {};
    meta.n_slices = nw;
    for (int i = 0; i < nw; ++i) { meta.ptrs[i] = wp[i]; nt += wd[i]; meta.offsets[i + 1] = nt; }
    int np = (nt + 7) & ~7;
    *out_nt = nt; *out_np = np;

    ++s_cache_clock;
    int active_cap = (g_live_pool_bytes > (7500ULL << 20)) ? 2 : MULTI_W_CACHE_CAP;
    int slot_idx = -1, lru = 0;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < active_cap; ++i) {
        MultiWCacheEntry& e = s_multi_w_cache[i];
        if (e.num_weights == nw && e.in_d == in_d && e.n_tot == nt) {
            bool ok = true;
            for (int j = 0; j < nw; ++j) if (e.w_ptrs[j] != wp[j] || e.w_dims[j] != wd[j]) { ok = false; break; }
            if (ok) { slot_idx = i; break; }
        }
        if (e.num_weights == 0) { lru = i; oldest = 0; }
        else if (e.last_use < oldest) { oldest = e.last_use; lru = i; }
    }
    if (slot_idx < 0) {
        slot_idx = lru;
        MultiWCacheEntry& e = s_multi_w_cache[slot_idx];
        e.num_weights = nw; e.in_d = in_d; e.n_tot = nt; e.n_tot_pad8 = np;
        for (int j = 0; j < nw; ++j) { e.w_ptrs[j] = wp[j]; e.w_dims[j] = wd[j]; }
        e.epoch = 0;
    }
    MultiWCacheEntry& s = s_multi_w_cache[slot_idx];
    if (s.epoch != g_wcache_epoch) {
        ensure_dev_buf(&s.bf16_cat, &s.cap_elems, (size_t)np * in_d);
        unsigned xw = ((in_d & 3) == 0) ? (unsigned)(in_d >> 2) : (unsigned)in_d;
        k_pack_multi_w_bf16<<<dim3((xw + 127u) / 128u, np < 65535 ? (unsigned)np : 65535u), 128>>>(meta, s.bf16_cat, nt, np, in_d);
        s.epoch = g_wcache_epoch;
    }
    s.last_use = s_cache_clock;
    return s.bf16_cat;
}

static inline void gemm_rm_nt_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, void* y, cudaDataType_t yt, int M, int N, int K, float a, float b) {
    cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &a, w, CUDA_R_16BF, K, x, CUDA_R_16BF, K, &b, y, yt, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
static inline void gemm_rm_nn_bf16(const __nv_bfloat16* dy, const __nv_bfloat16* w, void* dx, cudaDataType_t dxt, int M, int N, int K, float a, float b) {
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &a, w, CUDA_R_16BF, K, dy, CUDA_R_16BF, N, &b, dx, dxt, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
static inline void gemm_rm_tn_bf16_f32out(const __nv_bfloat16* dy, const __nv_bfloat16* x, float* dw, int M, int N, int K, float a, float b) {
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &a, x, CUDA_R_16BF, K, dy, CUDA_R_16BF, N, &b, dw, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
static inline void gemm_rm_tn_bf16_anyout(const __nv_bfloat16* dy, const __nv_bfloat16* x, void* dw, cudaDataType_t dwt, int M, int N, int K, float a, float b) {
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &a, x, CUDA_R_16BF, K, dy, CUDA_R_16BF, N, &b, dw, dwt, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
static inline void sgemm_rm_nt_f32(const float* x, const float* w, float* y, int M, int N, int K, float a, float b) {
    cublasSgemm(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &a, w, K, x, K, &b, y, N);
}
static inline void sgemm_rm_nn_f32(const float* dy, const float* w, float* dx, int M, int N, int K, float a, float b) {
    cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &a, w, K, dy, N, &b, dx, K);
}
static inline void sgemm_rm_tn_f32(const float* dy, const float* x, float* dw, int M, int N, int K, float a, float b) {
    cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &a, x, K, dy, N, &b, dw, K);
}

__global__ void k_relu2_fwd_bf16(const __nv_bfloat16* __restrict__ u, __nv_bfloat16* __restrict__ act, size_t n) {
    size_t n2 = n >> 1, idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        __nv_bfloat162 u2 = reinterpret_cast<const __nv_bfloat162*>(u)[idx];
        float u0 = __low2float(u2), u1 = __high2float(u2);
        reinterpret_cast<__nv_bfloat162*>(act)[idx] = __floats2bfloat162_rn(u0 > 0.0f ? u0 * u0 : 0.0f, u1 > 0.0f ? u1 * u1 : 0.0f);
    }
    if (idx == 0 && (n & 1u)) { float v = __bfloat162float(u[n - 1]); act[n - 1] = __float2bfloat16(v > 0.0f ? v * v : 0.0f); }
}

__global__ void k_relu2_bwd_act_du_bf16(const __nv_bfloat16* __restrict__ u, __nv_bfloat16* __restrict__ dact_du, __nv_bfloat16* __restrict__ act, size_t n) {
    size_t n2 = n >> 1, idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        __nv_bfloat162 u2 = reinterpret_cast<const __nv_bfloat162*>(u)[idx], da2 = reinterpret_cast<const __nv_bfloat162*>(dact_du)[idx];
        float u0 = __low2float(u2), u1 = __high2float(u2), da0 = __low2float(da2), da1 = __high2float(da2);
        reinterpret_cast<__nv_bfloat162*>(act)[idx]     = __floats2bfloat162_rn(u0 > 0.0f ? u0 * u0 : 0.0f, u1 > 0.0f ? u1 * u1 : 0.0f);
        reinterpret_cast<__nv_bfloat162*>(dact_du)[idx] = __floats2bfloat162_rn(u0 > 0.0f ? 2.0f * u0 * da0 : 0.0f, u1 > 0.0f ? 2.0f * u1 * da1 : 0.0f);
    }
    if (idx == 0 && (n & 1u)) {
        float v = __bfloat162float(u[n - 1]), da = __bfloat162float(dact_du[n - 1]);
        act[n - 1] = __float2bfloat16(v > 0.0f ? v * v : 0.0f);
        dact_du[n - 1] = __float2bfloat16(v > 0.0f ? 2.0f * v * da : 0.0f);
    }
}

__global__ void k_rmsnorm_add_fwd_f32(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ res, float* __restrict__ out, int rows, int dim, float eps) {
    __shared__ float sw[8];
    int tid = (int)threadIdx.x, lane = tid & 31, wid = tid >> 5;
    bool v4 = ((dim & 3) == 0) && (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
    for (int r = (int)blockIdx.x; r < rows; r += (int)gridDim.x) {
        const float *xr = x + (size_t)r * dim, *rr = res + (size_t)r * dim;
        float* orow = out + (size_t)r * dim;
        float sq = 0.0f;
        if (v4) {
            for (int c4 = tid; c4 < (dim >> 2); c4 += (int)blockDim.x) {
                float4 v = reinterpret_cast<const float4*>(xr)[c4];
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        } else {
            for (int c = tid; c < dim; c += (int)blockDim.x) sq += xr[c] * xr[c];
        }
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        float tot = (tid < 8) ? sw[tid] : 0.0f;
        if (wid == 0) {
            for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
            if (lane == 0) sw[0] = rsqrtf(tot / (float)dim + eps);
        }
        __syncthreads();
        float irms = sw[0];
        if (v4) {
            for (int c4 = tid; c4 < (dim >> 2); c4 += (int)blockDim.x) {
                float4 xv = reinterpret_cast<const float4*>(xr)[c4], wv = reinterpret_cast<const float4*>(w)[c4], rv = reinterpret_cast<const float4*>(rr)[c4];
                reinterpret_cast<float4*>(orow)[c4] = {
                    __fadd_rn(rv.x, __fmul_rn(__fmul_rn(xv.x, irms), wv.x)), __fadd_rn(rv.y, __fmul_rn(__fmul_rn(xv.y, irms), wv.y)),
                    __fadd_rn(rv.z, __fmul_rn(__fmul_rn(xv.z, irms), wv.z)), __fadd_rn(rv.w, __fmul_rn(__fmul_rn(xv.w, irms), wv.w))
                };
            }
        } else {
            for (int c = tid; c < dim; c += (int)blockDim.x) orow[c] = __fadd_rn(rr[c], __fmul_rn(__fmul_rn(xr[c], irms), w[c]));
        }
        __syncthreads();
    }
}

__global__ void k_unpack_split_f32(const float* __restrict__ y_cat, MultiMutPtrMeta om, int rows, int n_tot, int n_pad) {
    int col = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (col >= n_tot) return;
    int s = find_slice_idx(om.offsets, om.n_slices, col), off = col - om.offsets[s], w = om.offsets[s + 1] - om.offsets[s];
    float* dst = om.ptrs[s] + off;
    for (int r = (int)blockIdx.y; r < rows; r += (int)gridDim.y) dst[(size_t)r * w] = y_cat[(size_t)r * n_pad + col];
}

__global__ void k_pack_merge_bf16(MultiConstPtrMeta dm, __nv_bfloat16* __restrict__ bf_dy, int rows, int n_tot, int n_pad) {
    int col = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (col >= n_pad) return;
    if (col < n_tot) {
        int s = find_slice_idx(dm.offsets, dm.n_slices, col), off = col - dm.offsets[s], w = dm.offsets[s + 1] - dm.offsets[s];
        const float* src = dm.ptrs[s] + off;
        for (int r = (int)blockIdx.y; r < rows; r += (int)gridDim.y) bf_dy[(size_t)r * n_pad + col] = __float2bfloat16(src[(size_t)r * w]);
    } else {
        __nv_bfloat16 z = __float2bfloat16(0.0f);
        for (int r = (int)blockIdx.y; r < rows; r += (int)gridDim.y) bf_dy[(size_t)r * n_pad + col] = z;
    }
}

__global__ void k_scatter_accum_multi_dw_ex(const float* __restrict__ dw_cat, MultiMutPtrMeta wm, int n_tot, int in_d, uint32_t bf16_mask) {
    if ((in_d & 3) == 0) {
        int k4 = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (k4 >= (in_d >> 2)) return;
        for (int n = (int)blockIdx.y; n < n_tot; n += (int)gridDim.y) {
            int s = find_slice_idx(wm.offsets, wm.n_slices, n);
            size_t r_loc = (size_t)(n - wm.offsets[s]);
            float4 a = reinterpret_cast<const float4*>(dw_cat + (size_t)n * in_d)[k4];
            if ((bf16_mask >> s) & 1u) {
                uint2* dst16 = reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(wm.ptrs[s]) + r_loc * in_d);
                uint2 u = dst16[k4];
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x + a.x, f01.y + a.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x + a.z, f23.y + a.w);
                dst16[k4] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            } else {
                float4* dst = reinterpret_cast<float4*>(wm.ptrs[s] + r_loc * in_d);
                float4 c = dst[k4];
                dst[k4] = {c.x + a.x, c.y + a.y, c.z + a.z, c.w + a.w};
            }
        }
    } else {
        int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (k >= in_d) return;
        for (int n = (int)blockIdx.y; n < n_tot; n += (int)gridDim.y) {
            int s = find_slice_idx(wm.offsets, wm.n_slices, n);
            size_t idx = (size_t)(n - wm.offsets[s]) * in_d + k;
            float av = dw_cat[(size_t)n * in_d + k];
            if ((bf16_mask >> s) & 1u) {
                __nv_bfloat16* d16 = reinterpret_cast<__nv_bfloat16*>(wm.ptrs[s]);
                d16[idx] = __float2bfloat16_rn(__bfloat162float(d16[idx]) + av);
            } else {
                wm.ptrs[s][idx] += av;
            }
        }
    }
}

__global__ void k_embed_lookup_staged_f32(const float* __restrict__ tbl, const int32_t* __restrict__ d_tok, float* __restrict__ out, int rows, int dim, int vocab) {
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= dim) return;
    for (int r = (int)blockIdx.y; r < rows; r += (int)gridDim.y) {
        int tk = d_tok[r];
        out[(size_t)r * dim + c] = (tk >= 0 && tk < vocab) ? tbl[(size_t)tk * dim + c] : 0.0f;
    }
}

__global__ void k_embed_bwd_staged_f32(const float* __restrict__ dout, const int32_t* __restrict__ d_tok, float* __restrict__ dtbl, int rows, int dim, int vocab) {
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= dim) return;
    for (int r = (int)blockIdx.y; r < rows; r += (int)gridDim.y) {
        int tk = d_tok[r];
        if (tk >= 0 && tk < vocab) atomicAdd(&dtbl[(size_t)tk * dim + c], dout[(size_t)r * dim + c]);
    }
}

using bf16 = __nv_bfloat16;

static inline bf16* wsa(size_t n) { ensure_dev_buf(&s_bf16_ws_a, &s_bf16_cap_a, n); return s_bf16_ws_a; }
static inline bf16* wsb(size_t n) { ensure_dev_buf(&s_bf16_ws_b, &s_bf16_cap_b, n); return s_bf16_ws_b; }
static inline bf16* wsc(size_t n) { ensure_dev_buf(&s_bf16_ws_c, &s_bf16_cap_c, n); return s_bf16_ws_c; }
static inline float* wsf(size_t n) { ensure_dev_buf(&s_f32_ws_a, &s_f32_cap_a, n); return s_f32_ws_a; }

static inline dim3 grid2d(int cols, unsigned bx, int rows) {
    return dim3(((unsigned)cols + bx - 1u) / bx, rows < 65535 ? (unsigned)rows : 65535u);
}

static void d2h_sync_f32(float* dst_h, const float* src_d, size_t n) {
    ensure_pinned_buf(&s_h_router_pin, &s_h_router_cap, n);
    cudaMemcpyAsync(s_h_router_pin, src_d, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(nullptr);
    memcpy(dst_h, s_h_router_pin, n * sizeof(float));
}

static void lin_fwd_dispatch(const float* x, const float* w, float* y, int M, int N, int K) {
    if (g_use_fast_gemm) {
        bf16* bx = wsa((size_t)M * K);
        launch_f32_to_bf16(x, bx, (size_t)M * K);
        gemm_rm_nt_bf16(bx, get_or_cast_w_bf16(w, (size_t)N * K), y, CUDA_R_32F, M, N, K, 1.0f, 0.0f);
    } else {
        sgemm_rm_nt_f32(x, w, y, M, N, K, 1.0f, 0.0f);
    }
}

static void lin_bwd_dispatch(
    const float* dy, const float* x, const float* w,
    float* dx, float dx_beta, float* dw, int M, int N, int K
) {
    if (g_use_fast_gemm) {
        bf16 *bx = wsa((size_t)M * K), *bdy = wsb((size_t)M * N);
        launch_f32_to_bf16(x, bx, (size_t)M * K);
        launch_f32_to_bf16(dy, bdy, (size_t)M * N);
        gemm_rm_nn_bf16(bdy, get_or_cast_w_bf16(w, (size_t)N * K), dx, CUDA_R_32F, M, N, K, 1.0f, dx_beta);
        gemm_rm_tn_bf16_f32out(bdy, bx, dw, M, N, K, 1.0f, 1.0f);
    } else {
        sgemm_rm_nn_f32(dy, w, dx, M, N, K, 1.0f, dx_beta);
        sgemm_rm_tn_f32(dy, x, dw, M, N, K, 1.0f, 1.0f);
    }
}

__device__ __forceinline__ float warp_max(float v) {
    for (int k = 16; k > 0; k >>= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, k);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ float warp_sum_all(float v) {
    for (int k = 16; k > 0; k >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, k);
    }
    return v;
}

// Bit-exact GPU match to hash_byte_engram_step (head-major d_idx4_out[h * rows + row], h = 0..4)
__global__ void k_engram4_build_idx(
    const int32_t* __restrict__ d_tokens,
    int32_t* __restrict__ d_idx4_out,
    int batch,
    int seq_len,
    int engram_slots
) {
    int row  = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int rows = batch * seq_len;
    if (row >= rows) return;

    int b = row / seq_len;
    int t = row - b * seq_len;
    const int32_t* seq = d_tokens + (size_t)b * seq_len;

    uint64_t b0 = (uint64_t)(uint32_t)seq[t];
    uint64_t b1 = (t >= 1) ? (uint64_t)(uint32_t)seq[t - 1] : 256ULL;
    uint64_t b2 = (t >= 2) ? (uint64_t)(uint32_t)seq[t - 2] : 257ULL;
    uint64_t b3 = (t >= 3) ? (uint64_t)(uint32_t)seq[t - 3] : 258ULL;
    uint64_t b4 = (t >= 4) ? (uint64_t)(uint32_t)seq[t - 4] : 259ULL;
    uint64_t b5 = (t >= 5) ? (uint64_t)(uint32_t)seq[t - 5] : 260ULL;

    uint64_t mask = (uint64_t)(engram_slots - 1);
    uint64_t v2 = ((b1 & 0xFFULL) << 8) | (b0 & 0xFFULL);
    uint64_t v3 = ((b2 * 0x9E3779B97F4A7C15ULL)
                 ^ (b1 * 0xBF58476D1CE4E5B9ULL)
                 ^ (b0 * 0x94D049BB133111EBULL))
                * 0xD6E8FEB86659FD93ULL;
    uint64_t v4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                * 0x9E3779B97F4A7C15ULL
                * 0xBF58476D1CE4E5B9ULL;
    uint64_t v6 = ((((b5 << 40) | (b4 << 32) | (b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                * 0x94D049BB133111EBULL)
                ^ 0xA0761D6478BD642FULL)
                * 0xE7037ED1A0B428DBULL;

    d_idx4_out[0 * rows + row] = (int32_t)(v2 & mask);
    d_idx4_out[1 * rows + row] = (int32_t)((v3 >> 16) & mask);
    d_idx4_out[2 * rows + row] = (int32_t)((v4 >> 16) & mask);
    d_idx4_out[3 * rows + row] = (int32_t)((v6 >> 16) & mask);
}

__global__ void k_engram4_gather_4tbl(
    const float* __restrict__ t0,
    const float* __restrict__ t1,
    const float* __restrict__ t2,
    const float* __restrict__ t3,
    const int32_t* __restrict__ d_idx4,
    float* __restrict__ out,
    int rows,
    int hd
) {
    int dim4 = hd << 2;
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= dim4) return;
    int h  = c / hd;
    int sc = c - h * hd;
    const float* tbl = (h == 0) ? t0 : ((h == 1) ? t1 : ((h == 2) ? t2 : t3));
    for (int r = (int)blockIdx.y; r < rows; r += (int)gridDim.y) {
        uint32_t slot = (uint32_t)d_idx4[(size_t)h * rows + r];
        out[(size_t)r * dim4 + c] = tbl[(size_t)slot * hd + sc];
    }
}

__global__ void k_engram4_scatter_4tbl(
    const float* __restrict__ dout,
    const int32_t* __restrict__ d_idx4,
    float* __restrict__ g0,
    float* __restrict__ g1,
    float* __restrict__ g2,
    float* __restrict__ g3,
    int rows,
    int hd
) {
    int dim4 = hd << 2;
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= dim4) return;
    int h  = c / hd;
    int sc = c - h * hd;
    float* gtbl = (h == 0) ? g0 : ((h == 1) ? g1 : ((h == 2) ? g2 : g3));
    for (int r = (int)blockIdx.y; r < rows; r += (int)gridDim.y) {
        uint32_t slot = (uint32_t)d_idx4[(size_t)h * rows + r];
        atomicAdd(&gtbl[(size_t)slot * hd + sc], dout[(size_t)r * dim4 + c]);
    }
}

// Outputs causal byte surprisal in NATS clamped to [0.0f, 8.0f], matching galois_cuda_byte_surprisal_f32
__global__ void k_byte_surprisal_causal_256_f32(
    const float* __restrict__ logits,
    const int32_t* __restrict__ d_tokens,
    float* __restrict__ surp_out,
    int rows,
    int seq_len,
    int logit_stride
) {
    int wg   = (int)(blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = (int)threadIdx.x & 31;
    if (wg >= rows) return;

    if ((wg % seq_len) == 0) {
        if (lane == 0) surp_out[wg] = 0.0f;
        return;
    }

    const float* prev_row = logits + (size_t)(wg - 1) * logit_stride;
    float v[8], m = -1e30f, se = 0.0f;
    for (int i = 0; i < 8; ++i) {
        v[i] = prev_row[lane + i * 32];
        if (v[i] > m) m = v[i];
    }
    m = warp_max(m);
    for (int i = 0; i < 8; ++i) se += expf(v[i] - m);
    se = warp_sum_all(se);

    if (lane == 0) {
        float target_l = prev_row[d_tokens[wg] & 0xFF];
        float nll = -(target_l - m - logf(se + 1e-12f));
        surp_out[wg] = (nll < 0.0f) ? 0.0f : ((nll > 8.0f) ? 8.0f : nll);
    }
}

template <bool AUX_CLAMP_NEWLINE>
__global__ void k_softmax_ce_bwd_inplace_f32(
    float* __restrict__ logits_io,
    const int32_t* __restrict__ d_targets,
    int rows,
    int vocab_valid,
    int vocab_pad,
    float loss_scale,
    float grad_scale,
    float* __restrict__ d_loss_opt
) {
    __shared__ float s_wl[4];
    int tid = (int)threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int wg  = (int)blockIdx.x * 4 + wid;
    float my_loss = 0.0f;

    if (wg < rows) {
        float* rl = logits_io + (size_t)wg * vocab_pad;
        int tgt   = d_targets[wg];
        if (AUX_CLAMP_NEWLINE && (tgt < 0 || tgt >= 256)) {
            tgt = 10; // b'\n'
        }
        if (tgt >= 0 && tgt < vocab_valid) {
            float m = -1e30f, se = 0.0f;
            for (int c = lane; c < vocab_valid; c += 32) {
                if (rl[c] > m) m = rl[c];
            }
            m = warp_max(m);
            for (int c = lane; c < vocab_valid; c += 32) {
                se += expf(rl[c] - m);
            }
            se = warp_sum_all(se);

            float tl = (lane == 0) ? rl[tgt] : 0.0f;
            if (lane == 0 && d_loss_opt) {
                my_loss = (logf(se) - (tl - m)) * loss_scale;
            }
            float inv = 1.0f / se;
            for (int c = lane; c < vocab_valid; c += 32) {
                rl[c] = (expf(rl[c] - m) * inv - ((c == tgt) ? 1.0f : 0.0f)) * grad_scale;
            }
            for (int c = vocab_valid + lane; c < vocab_pad; c += 32) {
                rl[c] = 0.0f;
            }
        } else {
            for (int c = lane; c < vocab_pad; c += 32) {
                rl[c] = 0.0f;
            }
        }
    }

    if (d_loss_opt) {
        if (lane == 0) s_wl[wid] = my_loss;
        __syncthreads();
        if (tid == 0) {
            float bl = s_wl[0] + s_wl[1] + s_wl[2] + s_wl[3];
            if (bl != 0.0f) atomicAdd(d_loss_opt, bl);
        }
    }
}

__global__ void k_accum_moe4_gates_f32(
    const float* __restrict__ gates_r4,
    int rows,
    float* __restrict__ d_sum,
    int32_t* __restrict__ d_cnt,
    int slot
) {
    __shared__ float ss[4][8];
    int tid = (int)threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = tid; r < rows; r += (int)blockDim.x) {
        for (int k = 0; k < 4; ++k) g[k] += gates_r4[(size_t)r * 4 + k];
    }
    for (int k = 0; k < 4; ++k) {
        float s = warp_sum_all(g[k]);
        if (lane == 0) ss[k][wid] = s;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += ss[tid][w];
        d_sum[slot * 4 + tid] += tot;
        if (tid == 0) d_cnt[slot] += rows;
    }
}

} // anonymous namespace

extern "C" {

void galois_cuda_invalidate_multi_w_cache(void) {
    ++g_wcache_epoch;
    s_has_cached_aux = false;
    s_has_cached_lm  = false;
}

void galois_cuda_fast_train_clear_cache(void) {
    ++g_wcache_epoch;
    s_has_cached_aux = false;
    s_has_cached_lm  = false;
    for (int i = 0; i < MULTI_W_CACHE_CAP; ++i) {
        if (s_multi_w_cache[i].bf16_cat) {
            cudaFree(s_multi_w_cache[i].bf16_cat);
            s_multi_w_cache[i].bf16_cat = nullptr;
        }
        s_multi_w_cache[i] = {};
    }
    auto free_ws = [](auto** p, size_t* c) {
        if (*p) { cudaFree(*p); *p = nullptr; }
        *c = 0;
    };
    free_ws(&s_bf16_ws_a, &s_bf16_cap_a);
    free_ws(&s_bf16_ws_b, &s_bf16_cap_b);
    free_ws(&s_bf16_ws_c, &s_bf16_cap_c);
    free_ws(&s_f32_ws_a, &s_f32_cap_a);
    free_ws(&s_cached_aux_logits, &s_cached_aux_cap);
    free_ws(&s_cached_lm_logits, &s_cached_lm_cap);
}

void galois_cuda_ffn_relu2_nores_fwd_bf16(
    const float* h2, const float* w1, const float* w2,
    float* f2_out, void* u_bf16_out, int rows, int d, int w
) {
    if (rows <= 0 || d <= 0 || w <= 0) return;
    size_t hd = (size_t)rows * d, hw = (size_t)rows * w, wd = (size_t)w * d;
    bf16 *bh = wsa(hd), *ba = wsb(hw), *bu = (bf16*)u_bf16_out;
    launch_f32_to_bf16(h2, bh, hd);
    gemm_rm_nt_bf16(bh, get_or_cast_w_bf16(w1, wd), bu, CUDA_R_16BF, rows, w, d, 1.0f, 0.0f);
    unsigned blks = (unsigned)((((hw + 1) >> 1) + 255) / 256);
    k_relu2_fwd_bf16<<<blks ? blks : 1u, 256>>>(bu, ba, hw);
    gemm_rm_nt_bf16(ba, get_or_cast_w_bf16(w2, wd), f2_out, CUDA_R_32F, rows, d, w, 1.0f, 0.0f);
}

void galois_cuda_linear_bwd_bf16g(
    const float* dy, const float* x, const float* w,
    float* dx, void* dw_bf16, int M, int K, int N
) {
    if (M <= 0 || K <= 0 || N <= 0) return;
    bf16 *bx = wsa((size_t)M * K), *bdy = wsb((size_t)M * N);
    launch_f32_to_bf16(x, bx, (size_t)M * K);
    launch_f32_to_bf16(dy, bdy, (size_t)M * N);
    gemm_rm_nn_bf16(bdy, get_or_cast_w_bf16(w, (size_t)N * K), dx, CUDA_R_32F, M, N, K, 1.0f, 0.0f);
    gemm_rm_tn_bf16_anyout(bdy, bx, dw_bf16, CUDA_R_16BF, M, N, K, 1.0f, 1.0f);
}

void galois_cuda_ffn_relu2_nores_bwd_bf16_ex(
    const float* df2, const float* h2, const void* u_bf16,
    const float* w1, const float* w2,
    float* dh2_out, void* gw1, void* gw2, int rows, int d, int w, int gw_is_bf16
) {
    if (rows <= 0 || d <= 0 || w <= 0) return;
    size_t hd = (size_t)rows * d, hw = (size_t)rows * w, wd = (size_t)w * d;
    cudaDataType_t gwt = gw_is_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    bf16 *bdf = wsa(hd), *bdu = wsb(hw), *ba = wsc(hw);
    launch_f32_to_bf16(df2, bdf, hd);
    bf16 *bw2 = get_or_cast_w_bf16(w2, wd);
    gemm_rm_nn_bf16(bdf, bw2, bdu, CUDA_R_16BF, rows, d, w, 1.0f, 0.0f);
    unsigned blks = (unsigned)((((hw + 1) >> 1) + 255) / 256);
    k_relu2_bwd_act_du_bf16<<<blks ? blks : 1u, 256>>>((const bf16*)u_bf16, bdu, ba, hw);
    gemm_rm_tn_bf16_anyout(bdf, ba, gw2, gwt, rows, d, w, 1.0f, 1.0f);
    bf16 *bw1 = get_or_cast_w_bf16(w1, wd);
    gemm_rm_nn_bf16(bdu, bw1, dh2_out, CUDA_R_32F, rows, w, d, 1.0f, 0.0f);
    launch_f32_to_bf16(h2, bdf, hd);
    gemm_rm_tn_bf16_anyout(bdu, bdf, gw1, gwt, rows, w, d, 1.0f, 1.0f);
}

void galois_cuda_ffn_relu2_nores_bwd_bf16(
    const float* df2, const float* h2, const void* u_bf16,
    const float* w1, const float* w2,
    float* dh2_out, float* gw1, float* gw2, int rows, int d, int w
) {
    galois_cuda_ffn_relu2_nores_bwd_bf16_ex(df2, h2, u_bf16, w1, w2, dh2_out, gw1, gw2, rows, d, w, 0);
}

void galois_cuda_rmsnorm_add_fwd_f32(
    const float* x, const float* w, const float* residual, float* out, int rows, int dim, float eps
) {
    if (rows > 0 && dim > 0) {
        k_rmsnorm_add_fwd_f32<<<(rows < 65535 ? (unsigned)rows : 65535u), 256>>>(x, w, residual, out, rows, dim, eps);
    }
}

void galois_cuda_multi_linear_fwd_bf16(
    const float* x, int nw, const float* const* wp, const int* wd,
    int no, float* const* op, const int* od, int rows, int in_d
) {
    if (rows <= 0 || in_d <= 0 || nw <= 0 || no <= 0) return;
    int nt = 0, np = 0;
    bf16 *wc = get_or_pack_multi_w_bf16(nw, wp, wd, in_d, &nt, &np), *bx = wsa((size_t)rows * in_d);
    float* yc = wsf((size_t)rows * np);
    launch_f32_to_bf16(x, bx, (size_t)rows * in_d);
    gemm_rm_nt_bf16(bx, wc, yc, CUDA_R_32F, rows, np, in_d, 1.0f, 0.0f);

    MultiMutPtrMeta om = {};
    om.n_slices = no;
    for (int j = 0; j < no; ++j) { om.ptrs[j] = op[j]; om.offsets[j + 1] = om.offsets[j] + od[j]; }
    k_unpack_split_f32<<<grid2d(nt, 256, rows), 256>>>(yc, om, rows, nt, np);
}

void galois_cuda_multi_linear_bwd_bf16_ex(
    const float* x, int nw, const float* const* wp, float* const* dwp, const int* wd,
    int no, const float* const* dop, const int* od, float* dx, float dx_beta, int rows, int in_d, uint32_t dw_bf16_mask
) {
    if (rows <= 0 || in_d <= 0 || nw <= 0 || no <= 0) return;
    int nt = 0, np = 0;
    bf16 *wc = get_or_pack_multi_w_bf16(nw, wp, wd, in_d, &nt, &np);
    bf16 *bx = wsa((size_t)rows * in_d), *bdy = wsb((size_t)rows * np);
    float* dwc = wsf((size_t)np * in_d);

    MultiConstPtrMeta dm = {};
    dm.n_slices = no;
    for (int j = 0; j < no; ++j) { dm.ptrs[j] = dop[j]; dm.offsets[j + 1] = dm.offsets[j] + od[j]; }
    k_pack_merge_bf16<<<grid2d(np, 256, rows), 256>>>(dm, bdy, rows, nt, np);

    gemm_rm_nn_bf16(bdy, wc, dx, CUDA_R_32F, rows, np, in_d, 1.0f, dx_beta);
    launch_f32_to_bf16(x, bx, (size_t)rows * in_d);
    gemm_rm_tn_bf16_f32out(bdy, bx, dwc, rows, np, in_d, 1.0f, 0.0f);

    MultiMutPtrMeta wm = {};
    wm.n_slices = nw;
    for (int i = 0; i < nw; ++i) { wm.ptrs[i] = dwp[i]; wm.offsets[i + 1] = wm.offsets[i] + wd[i]; }
    k_scatter_accum_multi_dw_ex<<<grid2d(((in_d & 3) == 0) ? (in_d >> 2) : in_d, 128, nt), 128>>>(dwc, wm, nt, in_d, dw_bf16_mask);
}

void galois_cuda_multi_linear_bwd_bf16(
    const float* x, int nw, const float* const* wp, float* const* dwp, const int* wd,
    int no, const float* const* dop, const int* od, float* dx, float dx_beta, int rows, int in_d
) {
    galois_cuda_multi_linear_bwd_bf16_ex(x, nw, wp, dwp, wd, no, dop, od, dx, dx_beta, rows, in_d, 0u);
}

void galois_cuda_stage_tokens_targets(const int32_t* tok_h, const int32_t* tgt_h, int rows) {
    if (rows <= 0) return;
    size_t n2 = (size_t)rows * 2;
    ensure_pinned_buf(&s_h_tok_tgt_pin, &s_h_tok_tgt_cap, n2);
    ensure_dev_buf(&s_d_tok_tgt, &s_d_tok_tgt_cap, n2);
    memcpy(s_h_tok_tgt_pin, tok_h, (size_t)rows * sizeof(int32_t));
    memcpy(s_h_tok_tgt_pin + rows, tgt_h, (size_t)rows * sizeof(int32_t));
    cudaMemcpyAsync(s_d_tok_tgt, s_h_tok_tgt_pin, n2 * sizeof(int32_t), cudaMemcpyHostToDevice);
    s_staged_rows = rows;
    s_has_cached_aux = false;
    s_has_cached_lm  = false;
}

void galois_cuda_embed_lookup_staged_f32(const float* tbl, float* out, int rows, int dim, int vocab) {
    if (rows > 0 && dim > 0 && s_d_tok_tgt) {
        k_embed_lookup_staged_f32<<<grid2d(dim, 128, rows), 128>>>(tbl, s_d_tok_tgt, out, rows, dim, vocab);
    }
}

void galois_cuda_embed_bwd_staged_f32(const float* dout, float* dtbl, int rows, int dim, int vocab) {
    if (rows > 0 && dim > 0 && s_d_tok_tgt) {
        k_embed_bwd_staged_f32<<<grid2d(dim, 128, rows), 128>>>(dout, s_d_tok_tgt, dtbl, rows, dim, vocab);
    }
}

void galois_cuda_engram4_build_and_gather_4tbl_f32(
    const float* t0, const float* t1, const float* t2, const float* t3,
    float* out, int batch, int seq_len, int hd, int slots
) {
    int rows = batch * seq_len;
    if (rows <= 0 || hd <= 0 || !s_d_tok_tgt) return;
    ensure_dev_buf(&s_d_idx4, &s_d_idx4_cap, (size_t)rows * 4);
    k_engram4_build_idx<<<((unsigned)rows + 255u) / 256u, 256>>>(s_d_tok_tgt, s_d_idx4, batch, seq_len, slots);
    k_engram4_gather_4tbl<<<grid2d(hd * 4, 128, rows), 128>>>(t0, t1, t2, t3, s_d_idx4, out, rows, hd);
}

void galois_cuda_engram4_scatter_add_staged_4tbl_f32(
    const float* dout, float* g0, float* g1, float* g2, float* g3, int rows, int hd
) {
    if (rows > 0 && hd > 0 && s_d_idx4) {
        k_engram4_scatter_4tbl<<<grid2d(hd * 4, 128, rows), 128>>>(dout, s_d_idx4, g0, g1, g2, g3, rows, hd);
    }
}

void galois_cuda_router1_prep_f32(
    const float* h_aux, const float* w_aux, const float* w_r1,
    float* out_host, int batch, int seq_len, int dl, int use_toll
) {
    int rows = batch * seq_len;
    if (rows <= 0 || dl <= 0 || !s_d_tok_tgt) return;
    bool dt = (use_toll != 0) && (w_r1 != nullptr);
    size_t on = dt ? ((size_t)rows * 5) : (size_t)rows;
    ensure_dev_buf(&s_cached_aux_logits, &s_cached_aux_cap, (size_t)rows * 256);
    ensure_dev_buf(&s_d_router_out, &s_d_router_cap, on);

    if (g_use_fast_gemm && dt) {
        const float* wp[2] = {w_aux, w_r1};
        const int wd[2] = {256, 4}, od[2] = {256, 4};
        float* op[2] = {s_cached_aux_logits, s_d_router_out + rows};
        galois_cuda_multi_linear_fwd_bf16(h_aux, 2, wp, wd, 2, op, od, rows, dl);
    } else {
        lin_fwd_dispatch(h_aux, w_aux, s_cached_aux_logits, rows, 256, dl);
        if (dt) sgemm_rm_nt_f32(h_aux, w_r1, s_d_router_out + rows, rows, 4, dl, 1.0f, 0.0f);
    }
    s_has_cached_aux  = true;
    s_cached_aux_rows = rows;

    k_byte_surprisal_causal_256_f32<<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_aux_logits, s_d_tok_tgt, s_d_router_out, rows, seq_len, 256
    );
    d2h_sync_f32(out_host, s_d_router_out, on);
}

void galois_cuda_aux_ce_from_cached_logits(
    const float* h_aux, const float* w_aux, float* dh_aux, float dh_beta,
    float* gw_aux, int rows, int dl, float grad_mult
) {
    const int32_t* d_tgt = s_d_tok_tgt ? (s_d_tok_tgt + s_staged_rows) : nullptr;
    if (rows <= 0 || dl <= 0 || !d_tgt) return;
    ensure_dev_buf(&s_cached_aux_logits, &s_cached_aux_cap, (size_t)rows * 256);
    if (!s_has_cached_aux || s_cached_aux_rows != rows) {
        lin_fwd_dispatch(h_aux, w_aux, s_cached_aux_logits, rows, 256, dl);
    }
    s_has_cached_aux = false;
    float grad_scale = grad_mult / (float)rows;
    k_softmax_ce_bwd_inplace_f32<true><<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_aux_logits, d_tgt, rows, 256, 256, 0.0f, grad_scale, nullptr
    );
    lin_bwd_dispatch(s_cached_aux_logits, h_aux, w_aux, dh_aux, dh_beta, gw_aux, rows, 256, dl);
}

void galois_cuda_lm_logits_surp_f32(
    const float* h_f, const float* lm_head, float* surp_host,
    int batch, int seq_len, int dl, int vocab_pad
) {
    int rows = batch * seq_len;
    if (rows <= 0 || dl <= 0 || vocab_pad < 256 || !s_d_tok_tgt) return;
    ensure_dev_buf(&s_cached_lm_logits, &s_cached_lm_cap, (size_t)rows * vocab_pad);
    ensure_dev_buf(&s_d_router_out, &s_d_router_cap, (size_t)rows);

    lin_fwd_dispatch(h_f, lm_head, s_cached_lm_logits, rows, vocab_pad, dl);
    s_has_cached_lm  = true;
    s_cached_lm_rows = rows;
    s_cached_lm_vpad = vocab_pad;

    k_byte_surprisal_causal_256_f32<<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_lm_logits, s_d_tok_tgt, s_d_router_out, rows, seq_len, vocab_pad
    );
    d2h_sync_f32(surp_host, s_d_router_out, (size_t)rows);
}

void galois_cuda_lm_ce_bwd_reuse_f32(
    const float* h_f, const float* lm_head, float* dh_f, float* g_lm,
    int rows, int dl, int vocab_valid, int vocab_pad, float loss_s, float grad_s
) {
    const int32_t* d_tgt = s_d_tok_tgt ? (s_d_tok_tgt + s_staged_rows) : nullptr;
    if (rows <= 0 || dl <= 0 || vocab_valid <= 0 || vocab_pad < vocab_valid || !d_tgt) return;
    ensure_scalar_slots();
    ensure_dev_buf(&s_cached_lm_logits, &s_cached_lm_cap, (size_t)rows * vocab_pad);
    if (!s_has_cached_lm || s_cached_lm_rows != rows || s_cached_lm_vpad != vocab_pad) {
        lin_fwd_dispatch(h_f, lm_head, s_cached_lm_logits, rows, vocab_pad, dl);
    }
    s_has_cached_lm = false;
    k_softmax_ce_bwd_inplace_f32<false><<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_lm_logits, d_tgt, rows, vocab_valid, vocab_pad, loss_s, grad_s, s_d_loss_accum
    );
    lin_bwd_dispatch(s_cached_lm_logits, h_f, lm_head, dh_f, 0.0f, g_lm, rows, vocab_pad, dl);
}

void galois_cuda_fast_loss_reset(void) {
    ensure_scalar_slots();
    cudaMemsetAsync(s_d_loss_accum, 0, sizeof(float));
}

float galois_cuda_fast_loss_read(void) {
    ensure_scalar_slots();
    cudaMemcpyAsync(s_h_loss_pin, s_d_loss_accum, sizeof(float), cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(nullptr);
    return *s_h_loss_pin;
}

void galois_cuda_moe4_gates_reset(void) {
    ensure_scalar_slots();
    cudaMemsetAsync(s_d_moe_gates_sum, 0, MAX_MOE_GATE_LAYERS * 4 * sizeof(float));
    cudaMemsetAsync(s_d_moe_gates_cnt, 0, MAX_MOE_GATE_LAYERS * sizeof(int32_t));
}

void galois_cuda_moe4_gates_accum_async(const float* gates_r4, int rows, int layer_idx) {
    if (rows > 0 && layer_idx >= 0 && layer_idx < MAX_MOE_GATE_LAYERS) {
        ensure_scalar_slots();
        k_accum_moe4_gates_f32<<<1, 256>>>(gates_r4, rows, s_d_moe_gates_sum, s_d_moe_gates_cnt, layer_idx);
    }
}

void galois_cuda_moe4_gates_sync_read(float* means_out, int32_t* cnts_out, int n_layers) {
    if (n_layers <= 0) return;
    if (n_layers > MAX_MOE_GATE_LAYERS) n_layers = MAX_MOE_GATE_LAYERS;
    ensure_scalar_slots();
    float* ps   = s_h_moe_pin;
    int32_t* pc = reinterpret_cast<int32_t*>(s_h_moe_pin + MAX_MOE_GATE_LAYERS * 4);
    cudaMemcpyAsync(ps, s_d_moe_gates_sum, (size_t)n_layers * 4 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpyAsync(pc, s_d_moe_gates_cnt, (size_t)n_layers * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(nullptr);
    for (int l = 0; l < n_layers; ++l) {
        int32_t c = pc[l];
        if (cnts_out) cnts_out[l] = c;
        float inv = (c > 0) ? (1.0f / (float)c) : 0.0f;
        for (int k = 0; k < 4; ++k) means_out[l * 4 + k] = ps[l * 4 + k] * inv;
    }
    cudaMemsetAsync(s_d_moe_gates_sum, 0, (size_t)n_layers * 4 * sizeof(float));
    cudaMemsetAsync(s_d_moe_gates_cnt, 0, (size_t)n_layers * sizeof(int32_t));
}

} // extern "C"
