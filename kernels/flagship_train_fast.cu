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

// Multi-tile staging & active bound tile pointers (zero-copy switching across Phase 1 & Phase 3)
static int32_t*       s_h_tiles_pin    = nullptr; static size_t s_h_tiles_cap    = 0;
static int32_t*       s_d_tiles_tok    = nullptr; static size_t s_d_tiles_tok_cap = 0;
static int32_t*       s_d_tiles_tgt    = nullptr; static size_t s_d_tiles_tgt_cap = 0;
static const int32_t* s_cur_tok_ptr    = nullptr;
static const int32_t* s_cur_tgt_ptr    = nullptr;
static int            s_bound_tile_idx = -1;

static float* s_cached_aux_logits = nullptr; static size_t s_cached_aux_cap = 0;
static bool   s_has_cached_aux    = false;
static int    s_cached_aux_rows   = 0;
static int    s_cached_aux_tile   = -2;

static float* s_cached_lm_logits  = nullptr; static size_t s_cached_lm_cap  = 0;
static bool   s_has_cached_lm     = false;
static int    s_cached_lm_rows    = 0;
static int    s_cached_lm_vpad    = 0;
static int    s_cached_lm_tile    = -2;

static float* s_d_router_out = nullptr; static size_t s_d_router_cap = 0;
static float* s_h_router_pin = nullptr; static size_t s_h_router_cap = 0;

// 100% GPU-Resident Router-1 + Router-2 + GPU TollMlp Supervision persistent workspace
static float*   s_d_surp1_all       = nullptr; static size_t s_surp1_all_cap      = 0;
static float*   s_d_r1_proj4_all    = nullptr; static size_t s_r1_proj4_all_cap   = 0;
static float*   s_d_surp_fin_all    = nullptr; static size_t s_surp_fin_all_cap   = 0;
static uint8_t* s_d_fired1_all      = nullptr; static size_t s_fired1_all_cap     = 0;
static int32_t* s_d_n_act1          = nullptr; static size_t s_n_act1_cap         = 0;
static int32_t* s_d_ev1_t           = nullptr; static size_t s_ev1_cap            = 0;
static int32_t* s_d_ev1_start       = nullptr; static size_t s_ev1_start_cap      = 0;
static float*   s_d_ev1_p           = nullptr; static size_t s_ev1_p_cap          = 0;
static float*   s_d_ev1_sbits       = nullptr; static size_t s_ev1_sbits_cap      = 0;
static int32_t* s_d_ev1_sh0         = nullptr; static size_t s_ev1_sh0_cap        = 0;
static int32_t* s_d_ev1_sh1         = nullptr; static size_t s_ev1_sh1_cap        = 0;

static int32_t* s_d_sel1_idx        = nullptr; static size_t s_sel1_cap           = 0;
static float*   s_d_p1_sel          = nullptr; static size_t s_p1_cap             = 0;
static float*   s_d_ev1_sbits_pad   = nullptr; static size_t s_ev1_sbp_cap        = 0;
static int32_t* s_d_span1_h0        = nullptr; static size_t s_sp1_h0_cap         = 0;
static int32_t* s_d_span1_h1        = nullptr; static size_t s_sp1_h1_cap         = 0;
static int32_t* s_d_pool1_dst       = nullptr; static size_t s_pool1_cap          = 0;
static int32_t* s_d_chunk1_pos      = nullptr; static size_t s_cpos1_cap          = 0;
static int32_t* s_d_subslot1_idx    = nullptr; static size_t s_sub1_cap           = 0;
static int32_t* s_d_seq1_offs       = nullptr; static size_t s_seq1_offs_cap      = 0;

static uint8_t* s_d_fired2_all      = nullptr; static size_t s_fired2_cap         = 0;
static float*   s_d_s2_bits_trace   = nullptr; static size_t s_s2_trace_cap       = 0;
static float*   s_d_dcos_trace      = nullptr; static size_t s_dcos_trace_cap     = 0;
static int32_t* s_d_n_act2          = nullptr; static size_t s_n_act2_cap         = 0;
static int32_t* s_d_ev2_m           = nullptr; static size_t s_ev2_m_cap          = 0;
static int32_t* s_d_ev2_start       = nullptr; static size_t s_ev2_st_cap         = 0;
static float*   s_d_ev2_p           = nullptr; static size_t s_ev2_p_cap          = 0;
static int32_t* s_d_ev2_sh0         = nullptr; static size_t s_ev2_sh0_cap        = 0;
static int32_t* s_d_ev2_sh1         = nullptr; static size_t s_ev2_sh1_cap        = 0;

static int32_t* s_d_sel2_idx        = nullptr; static size_t s_sel2_cap           = 0;
static float*   s_d_p2_sel          = nullptr; static size_t s_p2_cap             = 0;
static int32_t* s_d_span2_h0        = nullptr; static size_t s_sp2_h0_cap         = 0;
static int32_t* s_d_span2_h1        = nullptr; static size_t s_sp2_h1_cap         = 0;
static int32_t* s_d_pool2_dst       = nullptr; static size_t s_pool2_cap          = 0;
static int32_t* s_d_chunk2_pos      = nullptr; static size_t s_cpos2_cap          = 0;
static int32_t* s_d_subslot2_idx    = nullptr; static size_t s_sub2_cap           = 0;
static int32_t* s_d_seq2_offs       = nullptr; static size_t s_seq2_offs_cap      = 0;

static float*   s_d_dp4_tile        = nullptr; static size_t s_dp4_tile_cap       = 0;
static float*   s_d_dp8_all         = nullptr; static size_t s_dp8_all_cap        = 0;
static int32_t* s_d_route_stats     = nullptr; // [0..1]: r1 (max_f1, uncapped1), [2..4]: r2 (max_f2, uncapped2, tot_act1), [5]: r2_sup_cnt
static int32_t* s_h_route_stats_pin = nullptr;
static float*   s_d_mlp1_grad       = nullptr; // 145 floats
static float*   s_d_mlp2_grad       = nullptr; // 145 floats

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

static inline void ensure_route_scalar_slots() {
    if (!s_d_route_stats) {
        cudaMalloc(reinterpret_cast<void**>(&s_d_route_stats), 8 * sizeof(int32_t));
        cudaMemsetAsync(s_d_route_stats, 0, 8 * sizeof(int32_t));
    }
    if (!s_h_route_stats_pin) {
        cudaMallocHost(reinterpret_cast<void**>(&s_h_route_stats_pin), 8 * sizeof(int32_t));
    }
    if (!s_d_mlp1_grad) cudaMalloc(reinterpret_cast<void**>(&s_d_mlp1_grad), 160 * sizeof(float));
    if (!s_d_mlp2_grad) cudaMalloc(reinterpret_cast<void**>(&s_d_mlp2_grad), 160 * sizeof(float));
}

__global__ void k_init_route_stats(int32_t* __restrict__ st, int which) {
    if (threadIdx.x == 0) {
        if (which == 1) {
            st[0] = 1; // max_f1 >= 1
            st[1] = 0; // uncapped_fires1
        } else {
            st[2] = 1; // max_f2 >= 1
            st[3] = 0; // uncapped_fires2
            st[4] = 0; // tot_act1
        }
    }
}

__device__ __forceinline__ int gpu_utf8_dfa_raw(uint8_t st, int b) {
    if (b < 0 || b >= 257) return -1;
    switch (st & 7u) {
        case 0:
            if (b < 128 || b == 256) return 0;
            if (b >= 0xC2 && b < 0xE0) return 1;
            if (b == 0xE0) return 4;
            if (b == 0xED) return 5;
            if (b > 0xE0 && b < 0xF0) return 2;
            if (b == 0xF0) return 6;
            if (b == 0xF4) return 7;
            if (b > 0xF0 && b < 0xF4) return 3;
            return -1;
        case 1: return (b >= 0x80 && b < 0xC0) ? 0 : -1;
        case 2: return (b >= 0x80 && b < 0xC0) ? 1 : -1;
        case 3: return (b >= 0x80 && b < 0xC0) ? 2 : -1;
        case 4: return (b >= 0xA0 && b < 0xC0) ? 1 : -1;
        case 5: return (b >= 0x80 && b < 0xA0) ? 1 : -1;
        case 6: return (b >= 0x90 && b < 0xC0) ? 2 : -1;
        default: return (b >= 0x80 && b < 0x90) ? 2 : -1;
    }
}

__device__ __forceinline__ uint8_t gpu_utf8_dfa_step(uint8_t state, int sym) {
    if (sym < 0 || sym >= 257) return 0u;
    int ns = gpu_utf8_dfa_raw(state, sym);
    if (ns >= 0) return (uint8_t)ns;
    int retry = gpu_utf8_dfa_raw(0u, sym);
    return (retry >= 0) ? (uint8_t)retry : 0u;
}

__device__ __forceinline__ void gpu_hash_span_2head(
    const int32_t* __restrict__ d_tok_seq, int start_t, int end_t, int n_slots,
    int32_t* out0, int32_t* out1
) {
    uint64_t mask = (uint64_t)(n_slots - 1);
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x84222325cbf29ce4ULL;
    int len = end_t - start_t + 1;
    int take_n = (len < 16) ? len : 16;
    for (int i = 0; i < take_n; ++i) {
        uint64_t b = ((uint64_t)(uint32_t)d_tok_seq[start_t + i]) & 0xFFULL;
        h1 ^= b;
        h1 *= 0x1000000001b3ULL;
        h2 ^= (b + 0x9E37ULL);
        h2 *= 0xBF58476D1CE4E5B9ULL;
    }
    uint64_t ulen = (uint64_t)len;
    h1 ^= ulen * 0x9E3779B97F4A7C15ULL;
    h2 ^= ulen * 0x94D049BB133111EBULL;
    *out0 = (int32_t)((h1 >> 16) & mask);
    *out1 = (int32_t)((h2 >> 16) & mask);
}

__device__ __forceinline__ void gpu_hash_super_span_2head(
    const int32_t* __restrict__ sh0_seq, const int32_t* __restrict__ sh1_seq,
    int start_m, int end_m, int n_slots, int32_t* out0, int32_t* out1
) {
    uint64_t mask = (uint64_t)(n_slots - 1);
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    int len = end_m - start_m + 1;
    int take_n = (len < 16) ? len : 16;
    for (int i = 0; i < take_n; ++i) {
        uint64_t a = (uint64_t)(uint32_t)sh0_seq[start_m + i];
        uint64_t b = (uint64_t)(uint32_t)sh1_seq[start_m + i];
        uint64_t u = (a << 32) | b;
        h1 = (h1 ^ u) * 0x1000000001b3ULL;
        h2 = (h2 * 0xBF58476D1CE4E5B9ULL) ^ (u * 0x94D049BB133111EBULL);
    }
    uint64_t ulen = (uint64_t)len;
    h1 ^= ulen * 0x9E3779B97F4A7C15ULL;
    h2 ^= ulen * 0x94D049BB133111EBULL;
    *out0 = (int32_t)((h1 >> 16) & mask);
    *out1 = (int32_t)((h2 >> 16) & mask);
}

static constexpr float GPU_LN2_F32     = 0.6931471805599453f;
static constexpr int   GPU_MAX_S1_CHK  = 64;
static constexpr int   GPU_MAX_S2_CHK  = 16;
static constexpr int   GPU_MAX_S2_RUN  = 8;
static constexpr float GPU_MDL_CAP_BIT = 5.6f;

// 1 warp (32 threads) per sequence in the current tile
__global__ void k_gpu_router1_scan_tile(
    const int32_t* __restrict__ d_tok_tile,
    const float*   __restrict__ d_surp1_tile,
    const float*   __restrict__ d_proj4_tile,
    const float*   __restrict__ d_mlp1_state,
    uint8_t*       __restrict__ d_fired1_all,
    int32_t*       __restrict__ d_n_act1,
    int32_t*       __restrict__ d_ev1_t,
    int32_t*       __restrict__ d_ev1_start,
    float*         __restrict__ d_ev1_p,
    float*         __restrict__ d_ev1_sbits,
    int32_t*       __restrict__ d_ev1_sh0,
    int32_t*       __restrict__ d_ev1_sh1,
    int32_t*       __restrict__ d_r1_stats,
    int tile_idx, int b_tile, int seq_len, int span_slots, float h1_bits, int use_toll
) {
    __shared__ float sm_w[145];
    int bi   = (int)blockIdx.x;
    int lane = (int)threadIdx.x & 31;
    if (bi >= b_tile) return;

    if (use_toll && d_mlp1_state) {
        for (int i = lane; i < 145; i += 32) sm_w[i] = d_mlp1_state[i];
    }
    __syncwarp();

    int g_bi        = tile_idx * b_tile + bi;
    int tile_base   = bi * seq_len;
    size_t glo_base = (size_t)g_bi * seq_len;

    float   accum          = 0.0f;
    float   raw_chunk_bits = 0.0f;
    int     run_len        = 0;
    int     chunk_start    = 0;
    float   s_ema4         = 3.0f;
    uint8_t dfa_state      = 0u;
    int     n_ev           = 0;

    for (int t = 0; t < seq_len; ++t) {
        int rt = tile_base + t;
        int tk = d_tok_tile[rt];
        run_len += 1;
        dfa_state = gpu_utf8_dfa_step(dfa_state, tk);
        bool char_ready = (dfa_state == 0u);

        float s_bits_cur = (t == 0) ? 0.0f : (d_surp1_tile[rt] / GPU_LN2_F32);
        raw_chunk_bits += s_bits_cur;
        if (t > 0) s_ema4 = 0.75f * s_ema4 + 0.25f * s_bits_cur;

        bool  want_fire = false;
        float p_t       = 1.0f;
        if (!use_toll) {
            float s_b = (t == 0) ? h1_bits : s_bits_cur;
            accum += s_b;
            p_t = 1.0f / (1.0f + expf(-(accum - h1_bits) / 0.8f));
            want_fire = (t == 0)
                     || (char_ready && accum >= h1_bits)
                     || (char_ready && run_len >= GPU_MAX_S1_CHK - 3)
                     || (run_len >= GPU_MAX_S1_CHK);
        } else if (t == 0) {
            want_fire = true;
            p_t = 1.0f;
        } else {
            const float* p4 = d_proj4_tile + (size_t)rt * 4;
            float feat[7] = {
                p4[0], p4[1], p4[2], p4[3],
                s_bits_cur * 0.125f, s_ema4 * 0.125f, (float)run_len * 0.0625f
            };
            float hj = 0.0f;
            if (lane < 16) {
                const float* w1j = &sm_w[lane * 7];
                float z = sm_w[112 + lane];
                #pragma unroll
                for (int k = 0; k < 7; ++k) z += w1j[k] * feat[k];
                hj = tanhf(z);
            }
            float logit = sm_w[144];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                logit += sm_w[128 + j] * __shfl_sync(0xffffffffu, hj, j);
            }
            float u_t = 1.0f / (1.0f + expf(-logit));
            accum += u_t * s_bits_cur;
            p_t = 1.0f / (1.0f + expf(-(accum - h1_bits) / 0.6f));
            want_fire = (char_ready && accum >= h1_bits)
                     || (char_ready && run_len >= GPU_MAX_S1_CHK - 3)
                     || (run_len >= GPU_MAX_S1_CHK);
        }

        if (lane == 0) {
            d_fired1_all[glo_base + t] = want_fire ? 1u : 0u;
            if (want_fire) {
                size_t eslot = glo_base + n_ev;
                d_ev1_t[eslot]     = t;
                d_ev1_start[eslot] = chunk_start;
                d_ev1_p[eslot]     = (n_ev == 0) ? 1.0f : fminf(0.995f, fmaxf(0.05f, p_t));
                d_ev1_sbits[eslot] = (n_ev == 0) ? 0.0f : raw_chunk_bits;
                int32_t sh0 = 0, sh1 = 0;
                gpu_hash_span_2head(d_tok_tile + tile_base, chunk_start, t, span_slots, &sh0, &sh1);
                d_ev1_sh0[eslot] = sh0;
                d_ev1_sh1[eslot] = sh1;
                n_ev += 1;
            }
        }
        if (want_fire) {
            chunk_start    = (t == 0) ? 0 : ((t + 1 < seq_len) ? (t + 1) : (seq_len - 1));
            accum          = 0.0f;
            raw_chunk_bits = 0.0f;
            run_len        = 0;
        }
    }

    if (lane == 0) {
        d_n_act1[g_bi] = n_ev;
        atomicMax(&d_r1_stats[0], n_ev);
        atomicAdd(&d_r1_stats[1], n_ev);
    }
}

__global__ void k_gpu_router1_scatter_layout(
    int32_t*       __restrict__ d_n_act1,
    const int32_t* __restrict__ d_ev1_t,
    const int32_t* __restrict__ d_ev1_start,
    const float*   __restrict__ d_ev1_p,
    const float*   __restrict__ d_ev1_sbits,
    const int32_t* __restrict__ d_ev1_sh0,
    const int32_t* __restrict__ d_ev1_sh1,
    int32_t*       __restrict__ d_sel1_idx,
    float*         __restrict__ d_p1_sel,
    float*         __restrict__ d_ev1_sbits_pad,
    int32_t*       __restrict__ d_span1_h0,
    int32_t*       __restrict__ d_span1_h1,
    int32_t*       __restrict__ d_pool1_dst,
    int32_t*       __restrict__ d_chunk1_pos,
    int32_t*       __restrict__ d_subslot1_idx,
    int32_t*       __restrict__ d_seq1_offs,
    int b_super, int seq_len, int m1_step, int ks
) {
    int bi  = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (bi >= b_super) return;

    int total_m1  = b_super * m1_step;
    int row_base  = bi * seq_len;
    int slot_base = bi * m1_step;
    int n_raw     = d_n_act1[bi];
    int n_act     = (n_raw < m1_step) ? n_raw : m1_step;

    if (tid == 0) {
        d_n_act1[bi]    = n_act;
        d_seq1_offs[bi] = slot_base;
        if (bi == b_super - 1) d_seq1_offs[b_super] = total_m1;
    }
    for (int t = tid; t < seq_len; t += (int)blockDim.x) {
        d_pool1_dst[row_base + t] = total_m1;
    }
    __syncthreads();

    size_t ebase = (size_t)bi * seq_len;
    for (int m = tid; m < n_act; m += (int)blockDim.x) {
        int slot  = slot_base + m;
        int ev_t  = d_ev1_t[ebase + m];
        int ev_st = d_ev1_start[ebase + m];
        int row   = row_base + ev_t;
        d_sel1_idx[slot]      = row;
        d_p1_sel[slot]        = d_ev1_p[ebase + m];
        d_ev1_sbits_pad[slot] = d_ev1_sbits[ebase + m];
        d_span1_h0[slot]      = d_ev1_sh0[ebase + m];
        d_span1_h1[slot]      = d_ev1_sh1[ebase + m];

        if (m > 0) {
            for (int rp = row_base + ev_st; rp < row; ++rp) {
                d_pool1_dst[rp] = slot;
            }
        }
        int next_t = (m + 1 < n_act) ? d_ev1_t[ebase + m + 1] : seq_len;
        for (int tt = ev_t; tt < next_t; ++tt) {
            int cpos = tt - ev_t;
            if (cpos >= GPU_MAX_S1_CHK) cpos = GPU_MAX_S1_CHK - 1;
            d_chunk1_pos[row_base + tt] = cpos;
            d_subslot1_idx[row_base + tt] = (ks <= 1) ? slot : (slot * ks + ((cpos < ks) ? cpos : (ks - 1)));
        }
    }

    int last_tok = row_base + seq_len - 1;
    for (int pad = n_act + tid; pad < m1_step; pad += (int)blockDim.x) {
        int slot = slot_base + pad;
        d_sel1_idx[slot]      = last_tok;
        d_p1_sel[slot]        = 0.0f;
        d_ev1_sbits_pad[slot] = 0.0f;
        d_span1_h0[slot]      = 0;
        d_span1_h1[slot]      = 0;
    }
}

// 1 warp (32 threads) per sequence across all B_super sequences
__global__ void k_gpu_router2_scan(
    const int32_t* __restrict__ d_n_act1,
    const float*   __restrict__ d_ev1_sbits_pad,
    const int32_t* __restrict__ d_span1_h0,
    const int32_t* __restrict__ d_span1_h1,
    const float*   __restrict__ d_r2_proj8,
    const float*   __restrict__ d_mlp2_state,
    uint8_t*       __restrict__ d_fired2_all,
    float*         __restrict__ d_s2_bits_trace,
    float*         __restrict__ d_dcos_trace,
    int32_t*       __restrict__ d_n_act2,
    int32_t*       __restrict__ d_ev2_m,
    int32_t*       __restrict__ d_ev2_start,
    float*         __restrict__ d_ev2_p,
    int32_t*       __restrict__ d_ev2_sh0,
    int32_t*       __restrict__ d_ev2_sh1,
    int32_t*       __restrict__ d_r2_stats,
    int b_super, int m1_step, int span_slots, float h1_bits, float h2_bits, int use_toll
) {
    __shared__ float sm_w[145];
    int bi   = (int)blockIdx.x;
    int lane = (int)threadIdx.x & 31;
    if (bi >= b_super) return;

    if (use_toll && d_mlp2_state) {
        for (int i = lane; i < 145; i += 32) sm_w[i] = d_mlp2_state[i];
    }
    __syncwarp();

    int m1_base = bi * m1_step;
    int n_act1  = d_n_act1[bi];
    if (n_act1 < 1) n_act1 = 1;

    float prev_z4[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    float accum2       = 0.0f;
    int   run_len2     = 0;
    float s2_ema4      = 2.0f;
    int   chunk2_start = 0;
    int   n_ev2        = 0;
    float h1_denom     = fmaxf(1.0f, h1_bits);

    for (int m = 0; m < n_act1; ++m) {
        int   slot1   = m1_base + m;
        float ev_bits = d_ev1_sbits_pad[slot1];
        run_len2 += 1;

        bool  want_fire2 = false;
        float p2_t       = 1.0f;
        float s2_b       = 0.0f;
        float dc         = 0.0f;

        if (!use_toll) {
            float s_b = (m == 0) ? h2_bits : ev_bits;
            accum2 += s_b;
            p2_t       = 1.0f / (1.0f + expf(-(accum2 - h2_bits) / 0.8f));
            want_fire2 = (m == 0) || (accum2 >= h2_bits) || (run_len2 >= GPU_MAX_S2_RUN);
            s2_b       = (m == 0) ? 0.0f : ev_bits;
        } else {
            const float* p8 = d_r2_proj8 + (size_t)slot1 * 8;
            float n2  = p8[4]*p8[4] + p8[5]*p8[5] + p8[6]*p8[6] + p8[7]*p8[7] + 1e-12f;
            float inv = 1.0f / sqrtf(n2);
            float z0 = p8[4]*inv, z1 = p8[5]*inv, z2 = p8[6]*inv, z3 = p8[7]*inv;
            if (m == 0) {
                prev_z4[0] = z0; prev_z4[1] = z1; prev_z4[2] = z2; prev_z4[3] = z3;
                want_fire2 = true;
                p2_t       = 1.0f;
            } else {
                float cos_m = z0*prev_z4[0] + z1*prev_z4[1] + z2*prev_z4[2] + z3*prev_z4[3];
                cos_m = fminf(1.0f, fmaxf(-1.0f, cos_m));
                prev_z4[0] = z0; prev_z4[1] = z1; prev_z4[2] = z2; prev_z4[3] = z3;
                dc = 1.0f - cos_m;
                float ev_rel = fminf(2.5f, fmaxf(0.25f, ev_bits / h1_denom));
                s2_b = 1.25f * dc + 1.0f * ev_rel;
                s2_ema4 = 0.75f * s2_ema4 + 0.25f * s2_b;

                float feat[7] = {
                    p8[0], p8[1], p8[2], p8[3],
                    s2_b * 0.125f, s2_ema4 * 0.125f, (float)run_len2 * 0.125f
                };
                float hj = 0.0f;
                if (lane < 16) {
                    const float* w1j = &sm_w[lane * 7];
                    float z = sm_w[112 + lane];
                    #pragma unroll
                    for (int k = 0; k < 7; ++k) z += w1j[k] * feat[k];
                    hj = tanhf(z);
                }
                float logit = sm_w[144];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    logit += sm_w[128 + j] * __shfl_sync(0xffffffffu, hj, j);
                }
                float u2 = 1.0f / (1.0f + expf(-logit));
                accum2 += u2 * s2_b;
                p2_t       = 1.0f / (1.0f + expf(-(accum2 - h2_bits) / 0.6f));
                want_fire2 = (accum2 >= h2_bits) || (run_len2 >= GPU_MAX_S2_RUN);
            }
        }

        if (lane == 0) {
            d_s2_bits_trace[slot1] = s2_b;
            d_dcos_trace[slot1]    = dc;
            d_fired2_all[slot1]    = want_fire2 ? 1u : 0u;
            if (want_fire2) {
                size_t eslot = (size_t)m1_base + n_ev2;
                d_ev2_m[eslot]     = m;
                d_ev2_start[eslot] = chunk2_start;
                d_ev2_p[eslot]     = (n_ev2 == 0) ? 1.0f : fminf(0.995f, fmaxf(0.05f, p2_t));
                int32_t sh2_0 = 0, sh2_1 = 0;
                gpu_hash_super_span_2head(
                    d_span1_h0 + m1_base, d_span1_h1 + m1_base,
                    chunk2_start, m, span_slots, &sh2_0, &sh2_1
                );
                d_ev2_sh0[eslot] = sh2_0;
                d_ev2_sh1[eslot] = sh2_1;
                n_ev2 += 1;
            }
        }
        if (want_fire2) {
            int max_st = (n_act1 > 0) ? (n_act1 - 1) : 0;
            chunk2_start = (m == 0) ? 0 : ((m + 1 < max_st) ? (m + 1) : max_st);
            accum2       = 0.0f;
            run_len2     = 0;
        }
    }

    for (int m = n_act1 + lane; m < m1_step; m += 32) {
        int slot1 = m1_base + m;
        d_fired2_all[slot1]    = 0u;
        d_s2_bits_trace[slot1] = 0.0f;
        d_dcos_trace[slot1]    = 0.0f;
    }

    if (lane == 0) {
        d_n_act2[bi] = n_ev2;
        atomicMax(&d_r2_stats[2], n_ev2);
        atomicAdd(&d_r2_stats[3], n_ev2);
        atomicAdd(&d_r2_stats[4], n_act1);
    }
}

__global__ void k_gpu_router2_scatter_layout(
    const int32_t* __restrict__ d_n_act1,
    int32_t*       __restrict__ d_n_act2,
    const int32_t* __restrict__ d_ev2_m,
    const int32_t* __restrict__ d_ev2_start,
    const float*   __restrict__ d_ev2_p,
    const int32_t* __restrict__ d_ev2_sh0,
    const int32_t* __restrict__ d_ev2_sh1,
    int32_t*       __restrict__ d_sel2_idx,
    float*         __restrict__ d_p2_sel,
    int32_t*       __restrict__ d_span2_h0,
    int32_t*       __restrict__ d_span2_h1,
    int32_t*       __restrict__ d_pool2_dst,
    int32_t*       __restrict__ d_chunk2_pos,
    int32_t*       __restrict__ d_subslot2_idx,
    int32_t*       __restrict__ d_seq2_offs,
    int b_super, int m1_step, int m2_step, int ks2
) {
    int bi  = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (bi >= b_super) return;

    int total_m2   = b_super * m2_step;
    int m1_base    = bi * m1_step;
    int slot2_base = bi * m2_step;
    int n_act1     = d_n_act1[bi];
    if (n_act1 < 1) n_act1 = 1;
    int n_raw2     = d_n_act2[bi];
    int n_act2     = (n_raw2 < m2_step) ? n_raw2 : m2_step;

    if (tid == 0) {
        d_n_act2[bi]    = n_act2;
        d_seq2_offs[bi] = slot2_base;
        if (bi == b_super - 1) d_seq2_offs[b_super] = total_m2;
    }
    for (int m = tid; m < m1_step; m += (int)blockDim.x) {
        d_pool2_dst[m1_base + m] = total_m2;
    }
    __syncthreads();

    size_t ebase = (size_t)bi * m1_step;
    for (int m2 = tid; m2 < n_act2; m2 += (int)blockDim.x) {
        int slot2  = slot2_base + m2;
        int ev_m   = d_ev2_m[ebase + m2];
        int ev_st  = d_ev2_start[ebase + m2];
        int row_m1 = m1_base + ev_m;
        d_sel2_idx[slot2] = row_m1;
        d_p2_sel[slot2]   = d_ev2_p[ebase + m2];
        d_span2_h0[slot2] = d_ev2_sh0[ebase + m2];
        d_span2_h1[slot2] = d_ev2_sh1[ebase + m2];

        if (m2 > 0) {
            for (int rp = m1_base + ev_st; rp < row_m1; ++rp) {
                d_pool2_dst[rp] = slot2;
            }
        }
        int next_m = (m2 + 1 < n_act2) ? d_ev2_m[ebase + m2 + 1] : n_act1;
        for (int mm = ev_m; mm < next_m; ++mm) {
            int cpos = mm - ev_m;
            if (cpos >= GPU_MAX_S2_CHK) cpos = GPU_MAX_S2_CHK - 1;
            d_chunk2_pos[m1_base + mm]   = cpos;
            d_subslot2_idx[m1_base + mm] = (ks2 <= 1) ? slot2 : (slot2 * ks2 + ((cpos < ks2) ? cpos : (ks2 - 1)));
        }
    }

    int last_s2 = slot2_base + ((n_act2 > 0) ? (n_act2 - 1) : 0);
    for (int mm = n_act1 + tid; mm < m1_step; mm += (int)blockDim.x) {
        d_chunk2_pos[m1_base + mm]   = 0;
        d_subslot2_idx[m1_base + mm] = (ks2 <= 1) ? last_s2 : (last_s2 * ks2);
    }

    int last_m1 = m1_base + ((n_act1 > 0) ? (n_act1 - 1) : 0);
    for (int pad2 = n_act2 + tid; pad2 < m2_step; pad2 += (int)blockDim.x) {
        int slot2 = slot2_base + pad2;
        d_sel2_idx[slot2] = last_m1;
        d_p2_sel[slot2]   = 0.0f;
        d_span2_h0[slot2] = 0;
        d_span2_h1[slot2] = 0;
    }
}

// Device-pointer gather / scatter-add / embed / H-Net EMA (zero CPU index uploads!)
__global__ void k_gather_rows_dev_f32(
    const float* __restrict__ src, const int32_t* __restrict__ d_idx,
    float* __restrict__ dst, int n_idx, int dim
) {
    if ((dim & 3) == 0 && (((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u) {
        int dim4 = dim >> 2;
        size_t tot4 = (size_t)n_idx * dim4;
        size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= tot4) return;
        int row  = (int)(idx4 / (size_t)dim4);
        int col4 = (int)(idx4 - (size_t)row * dim4);
        int srow = d_idx[row];
        reinterpret_cast<float4*>(dst)[idx4] =
            reinterpret_cast<const float4*>(src)[(size_t)srow * dim4 + col4];
    } else {
        size_t tot = (size_t)n_idx * dim;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= tot) return;
        int row = (int)(idx / (size_t)dim);
        int col = (int)(idx - (size_t)row * dim);
        dst[idx] = src[(size_t)d_idx[row] * dim + col];
    }
}

__global__ void k_scatter_add_rows_dev_f32(
    const float* __restrict__ src, const int32_t* __restrict__ d_idx,
    float* __restrict__ dst, int n_idx, int dim
) {
    size_t tot = (size_t)n_idx * dim;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int row  = (int)(idx / (size_t)dim);
    int col  = (int)(idx - (size_t)row * dim);
    int drow = d_idx[row];
    atomicAdd(&dst[(size_t)drow * dim + col], src[idx]);
}

__global__ void k_hnet_ema_fwd_dev_f32(
    const float* __restrict__ c_in, const float* __restrict__ p_sel,
    const int32_t* __restrict__ seq_offs, float* __restrict__ c_bar,
    int batch, int dim
) {
    int b   = (int)blockIdx.x;
    int col = (int)(blockIdx.y * blockDim.x + threadIdx.x);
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

__global__ void k_hnet_ema_bwd_dev_nodp_f32(
    const float* __restrict__ p_sel, const int32_t* __restrict__ seq_offs,
    const float* __restrict__ d_cbar, float* __restrict__ dc_in,
    int batch, int dim
) {
    int b   = (int)blockIdx.x;
    int col = (int)(blockIdx.y * blockDim.x + threadIdx.x);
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
            g_next = (1.0f - pm) * g;
        }
    }
}

// GPU TollMlp Stage-1 Supervision per tile + Stage-2 Supervision + Device Adam Step
__global__ void k_gpu_route1_sup_tile(
    const float*   __restrict__ d_surp1_all,
    const float*   __restrict__ d_surp_fin_tile,
    const float*   __restrict__ d_proj4_all,
    const uint8_t* __restrict__ d_fired1_all,
    const float*   __restrict__ d_mlp1_state,
    float*         __restrict__ d_dp4_tile,
    float*         __restrict__ d_mlp1_grad,
    int tile_idx, int b_tile, int seq_len, float eff_l1, float inv_n1
) {
    __shared__ float sm_w[145];
    int bi   = (int)blockIdx.x;
    int lane = (int)threadIdx.x & 31;
    if (bi >= b_tile) return;

    for (int i = lane; i < 145; i += 32) sm_w[i] = d_mlp1_state[i];
    __syncwarp();

    int g_bi      = tile_idx * b_tile + bi;
    int tile_base = bi * seq_len;
    size_t g_base = (size_t)g_bi * seq_len;

    if (lane < 4 && seq_len > 0) {
        d_dp4_tile[(size_t)tile_base * 4 + lane] = 0.0f;
        d_dp4_tile[(size_t)(tile_base + seq_len - 1) * 4 + lane] = 0.0f;
    }

    float acc_w1[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_b1    = 0.0f;
    float acc_w2    = 0.0f;
    float acc_b2    = 0.0f;

    float s_ema4 = 3.0f;
    int   run_l  = 0;

    for (int t = 1; t < seq_len - 1; ++t) {
        size_t rg = g_base + t;
        int    rt = tile_base + t;
        if (d_fired1_all[rg]) run_l = 1; else run_l += 1;

        float s_bits = d_surp1_all[rg] / GPU_LN2_F32;
        s_ema4 = 0.75f * s_ema4 + 0.25f * s_bits;

        float s_loc1 = fminf(GPU_MDL_CAP_BIT, d_surp1_all[rg + 1] / GPU_LN2_F32);
        float s_fin1 = d_surp_fin_tile[rt + 1] / GPU_LN2_F32;
        float gain1  = fmaxf(-1.0f, s_loc1 - s_fin1);
        float gain2  = 0.0f;
        if (t + 2 < seq_len) {
            float s_loc2 = fminf(GPU_MDL_CAP_BIT, d_surp1_all[rg + 2] / GPU_LN2_F32);
            float s_fin2 = d_surp_fin_tile[rt + 2] / GPU_LN2_F32;
            gain2 = fmaxf(0.0f, s_loc2 - s_fin2);
        }
        float g_bits   = gain1 + 0.5f * gain2;
        float target_u = fminf(0.99f, fmaxf(0.002f, 1.0f / (1.0f + expf(-(g_bits - eff_l1) / 0.14f))));

        const float* p4 = d_proj4_all + rg * 4;
        float feat[7] = {
            p4[0], p4[1], p4[2], p4[3],
            s_bits * 0.125f, s_ema4 * 0.125f, (float)run_l * 0.0625f
        };

        float hj = 0.0f;
        if (lane < 16) {
            const float* w1j = &sm_w[lane * 7];
            float z = sm_w[112 + lane];
            #pragma unroll
            for (int k = 0; k < 7; ++k) z += w1j[k] * feat[k];
            hj = tanhf(z);
        }
        float logit = sm_w[144];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            logit += sm_w[128 + j] * __shfl_sync(0xffffffffu, hj, j);
        }
        float u_t    = 1.0f / (1.0f + expf(-logit));
        float dlogit = u_t - target_u;
        if (lane == 0) acc_b2 += dlogit;

        float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
        if (lane < 16) {
            acc_w2 += dlogit * hj;
            float dz = dlogit * sm_w[128 + lane] * (1.0f - hj * hj);
            acc_b1 += dz;
            const float* w1j = &sm_w[lane * 7];
            #pragma unroll
            for (int k = 0; k < 7; ++k) acc_w1[k] += dz * feat[k];
            dp0 = dz * w1j[0];
            dp1 = dz * w1j[1];
            dp2 = dz * w1j[2];
            dp3 = dz * w1j[3];
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dp0 += __shfl_down_sync(0xffffffffu, dp0, off);
            dp1 += __shfl_down_sync(0xffffffffu, dp1, off);
            dp2 += __shfl_down_sync(0xffffffffu, dp2, off);
            dp3 += __shfl_down_sync(0xffffffffu, dp3, off);
        }
        if (lane == 0) {
            float* dst4 = d_dp4_tile + (size_t)rt * 4;
            dst4[0] = dp0 * inv_n1;
            dst4[1] = dp1 * inv_n1;
            dst4[2] = dp2 * inv_n1;
            dst4[3] = dp3 * inv_n1;
        }
    }

    if (lane < 16) {
        #pragma unroll
        for (int k = 0; k < 7; ++k) atomicAdd(&d_mlp1_grad[lane * 7 + k], acc_w1[k]);
        atomicAdd(&d_mlp1_grad[112 + lane], acc_b1);
        atomicAdd(&d_mlp1_grad[128 + lane], acc_w2);
    }
    if (lane == 0) atomicAdd(&d_mlp1_grad[144], acc_b2);
}

__global__ void k_gpu_route2_sup(
    const int32_t* __restrict__ d_n_act1,
    const int32_t* __restrict__ d_sel1_idx,
    const uint8_t* __restrict__ d_fired2_all,
    const float*   __restrict__ d_s2_bits_trace,
    const float*   __restrict__ d_dcos_trace,
    const float*   __restrict__ d_surp1_all,
    const float*   __restrict__ d_surp_fin_all,
    const float*   __restrict__ d_r2_proj8,
    const float*   __restrict__ d_mlp2_state,
    float*         __restrict__ d_dp8_all,
    float*         __restrict__ d_mlp2_grad,
    int32_t*       __restrict__ d_r2_cnt_out,
    int b_super, int m1_step, int total_rows, float eff_l2
) {
    __shared__ float sm_w[145];
    int bi   = (int)blockIdx.x;
    int lane = (int)threadIdx.x & 31;
    if (bi >= b_super) return;

    for (int i = lane; i < 145; i += 32) sm_w[i] = d_mlp2_state[i];
    __syncwarp();

    int m1_base = bi * m1_step;
    int n_act1  = d_n_act1[bi];

    // Zero all 8-wide slots in this sequence first so m=0, m>=n_act1-1, and cols 4..7 are 0.0f
    for (int i = lane; i < m1_step * 8; i += 32) {
        d_dp8_all[(size_t)m1_base * 8 + i] = 0.0f;
    }
    __syncwarp();

    float acc_w1[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_b1    = 0.0f;
    float acc_w2    = 0.0f;
    float acc_b2    = 0.0f;
    int   my_cnt    = 0;

    float s2_ema = 2.0f;
    int   run2   = 0;
    int   m_end  = (n_act1 > 1) ? (n_act1 - 1) : 1;

    for (int m = 1; m < m_end; ++m) {
        int slot1 = m1_base + m;
        if (d_fired2_all[slot1]) run2 = 1; else run2 += 1;
        float s2_b  = d_s2_bits_trace[slot1];
        float d_cos = d_dcos_trace[slot1];
        s2_ema = 0.75f * s2_ema + 0.25f * s2_b;

        int nx_row = d_sel1_idx[slot1 + 1];
        if (nx_row < 0) nx_row = 0;
        if (nx_row >= total_rows) nx_row = total_rows - 1;

        float s_loc_nx  = fminf(GPU_MDL_CAP_BIT, d_surp1_all[nx_row] / GPU_LN2_F32);
        float s_fin_nx  = d_surp_fin_all[nx_row] / GPU_LN2_F32;
        float g2_bits   = fmaxf(-1.0f, s_loc_nx - s_fin_nx) + 0.35f * d_cos;
        float target_u2 = fminf(0.92f, fmaxf(0.18f, 1.0f / (1.0f + expf(-(g2_bits - eff_l2) / 0.25f))));

        const float* p8 = d_r2_proj8 + (size_t)slot1 * 8;
        float feat[7] = {
            p8[0], p8[1], p8[2], p8[3],
            s2_b * 0.125f, s2_ema * 0.125f, (float)run2 * 0.125f
        };

        float hj = 0.0f;
        if (lane < 16) {
            const float* w1j = &sm_w[lane * 7];
            float z = sm_w[112 + lane];
            #pragma unroll
            for (int k = 0; k < 7; ++k) z += w1j[k] * feat[k];
            hj = tanhf(z);
        }
        float logit = sm_w[144];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            logit += sm_w[128 + j] * __shfl_sync(0xffffffffu, hj, j);
        }
        float u2     = 1.0f / (1.0f + expf(-logit));
        float dlogit = u2 - target_u2;
        if (lane == 0) {
            acc_b2 += dlogit;
            my_cnt += 1;
        }

        float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
        if (lane < 16) {
            acc_w2 += dlogit * hj;
            float dz = dlogit * sm_w[128 + lane] * (1.0f - hj * hj);
            acc_b1 += dz;
            const float* w1j = &sm_w[lane * 7];
            #pragma unroll
            for (int k = 0; k < 7; ++k) acc_w1[k] += dz * feat[k];
            dp0 = dz * w1j[0];
            dp1 = dz * w1j[1];
            dp2 = dz * w1j[2];
            dp3 = dz * w1j[3];
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dp0 += __shfl_down_sync(0xffffffffu, dp0, off);
            dp1 += __shfl_down_sync(0xffffffffu, dp1, off);
            dp2 += __shfl_down_sync(0xffffffffu, dp2, off);
            dp3 += __shfl_down_sync(0xffffffffu, dp3, off);
        }
        if (lane == 0) {
            float* dst8 = d_dp8_all + (size_t)slot1 * 8;
            dst8[0] = dp0;
            dst8[1] = dp1;
            dst8[2] = dp2;
            dst8[3] = dp3;
        }
    }

    if (lane < 16) {
        #pragma unroll
        for (int k = 0; k < 7; ++k) atomicAdd(&d_mlp2_grad[lane * 7 + k], acc_w1[k]);
        atomicAdd(&d_mlp2_grad[112 + lane], acc_b1);
        atomicAdd(&d_mlp2_grad[128 + lane], acc_w2);
    }
    if (lane == 0) {
        atomicAdd(&d_mlp2_grad[144], acc_b2);
        if (my_cnt > 0) atomicAdd(d_r2_cnt_out, my_cnt);
    }
}

__global__ void k_scale_vec_by_dev_cnt(float* __restrict__ vec, size_t n, const int32_t* __restrict__ d_cnt) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int c = d_cnt[0];
        float inv = 1.0f / ((c > 1) ? (float)c : 1.0f);
        vec[idx] *= inv;
    }
}

__global__ void k_gpu_toll_adam_step(
    float* __restrict__ d_state,
    const float* __restrict__ d_grad,
    float inv_n_fixed,
    const int32_t* __restrict__ d_cnt_opt,
    int step
) {
    int idx = (int)threadIdx.x;
    if (idx >= 145) return;
    float inv_n = d_cnt_opt ? (1.0f / ((d_cnt_opt[0] > 1) ? (float)d_cnt_opt[0] : 1.0f)) : inv_n_fixed;
    float s_adam = (float)(step + 1);
    float bc1    = 1.0f - powf(0.9f, s_adam);
    float bc2    = 1.0f - powf(0.98f, s_adam);
    float g      = d_grad[idx] * inv_n;
    float m      = 0.9f * d_state[145 + idx] + 0.1f * g;
    float v      = 0.98f * d_state[290 + idx] + 0.02f * g * g;
    d_state[145 + idx] = m;
    d_state[290 + idx] = v;
    float w   = d_state[idx];
    float upd = (m / bc1) / (sqrtf(v / bc2) + 1e-8f);
    if (idx < 112) upd += 0.01f * w;
    d_state[idx] = w - 1.5e-3f * upd;
}

} // anonymous namespace

struct CudaRoute1Layout {
    int32_t        m1_step;
    int32_t        uncapped_fires;
    const int32_t* d_sel_idx;
    const float*   d_p_sel;
    const int32_t* d_pool_dst;
    const int32_t* d_span_h0;
    const int32_t* d_span_h1;
    const int32_t* d_chunk_pos;
    const int32_t* d_subslot_idx;
    const int32_t* d_seq_offs;
};

struct CudaRoute2Layout {
    int32_t        m2_step;
    int32_t        uncapped_fires2;
    int32_t        tot_act1;
    const int32_t* d_sel2_idx;
    const float*   d_p2_sel;
    const int32_t* d_pool2_dst;
    const int32_t* d_span2_h0;
    const int32_t* d_span2_h1;
    const int32_t* d_chunk2_pos;
    const int32_t* d_subslot2_idx;
    const int32_t* d_seq2_offs;
};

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
    free_ws(&s_d_tiles_tok, &s_d_tiles_tok_cap);
    free_ws(&s_d_tiles_tgt, &s_d_tiles_tgt_cap);
    free_ws(&s_d_surp1_all, &s_surp1_all_cap);
    free_ws(&s_d_r1_proj4_all, &s_r1_proj4_all_cap);
    free_ws(&s_d_surp_fin_all, &s_surp_fin_all_cap);
    free_ws(&s_d_fired1_all, &s_fired1_all_cap);
    free_ws(&s_d_n_act1, &s_n_act1_cap);
    free_ws(&s_d_ev1_t, &s_ev1_cap);
    free_ws(&s_d_ev1_start, &s_ev1_start_cap);
    free_ws(&s_d_ev1_p, &s_ev1_p_cap);
    free_ws(&s_d_ev1_sbits, &s_ev1_sbits_cap);
    free_ws(&s_d_ev1_sh0, &s_ev1_sh0_cap);
    free_ws(&s_d_ev1_sh1, &s_ev1_sh1_cap);
    free_ws(&s_d_sel1_idx, &s_sel1_cap);
    free_ws(&s_d_p1_sel, &s_p1_cap);
    free_ws(&s_d_ev1_sbits_pad, &s_ev1_sbp_cap);
    free_ws(&s_d_span1_h0, &s_sp1_h0_cap);
    free_ws(&s_d_span1_h1, &s_sp1_h1_cap);
    free_ws(&s_d_pool1_dst, &s_pool1_cap);
    free_ws(&s_d_chunk1_pos, &s_cpos1_cap);
    free_ws(&s_d_subslot1_idx, &s_sub1_cap);
    free_ws(&s_d_seq1_offs, &s_seq1_offs_cap);
    free_ws(&s_d_fired2_all, &s_fired2_cap);
    free_ws(&s_d_s2_bits_trace, &s_s2_trace_cap);
    free_ws(&s_d_dcos_trace, &s_dcos_trace_cap);
    free_ws(&s_d_n_act2, &s_n_act2_cap);
    free_ws(&s_d_ev2_m, &s_ev2_m_cap);
    free_ws(&s_d_ev2_start, &s_ev2_st_cap);
    free_ws(&s_d_ev2_p, &s_ev2_p_cap);
    free_ws(&s_d_ev2_sh0, &s_ev2_sh0_cap);
    free_ws(&s_d_ev2_sh1, &s_ev2_sh1_cap);
    free_ws(&s_d_sel2_idx, &s_sel2_cap);
    free_ws(&s_d_p2_sel, &s_p2_cap);
    free_ws(&s_d_span2_h0, &s_sp2_h0_cap);
    free_ws(&s_d_span2_h1, &s_sp2_h1_cap);
    free_ws(&s_d_pool2_dst, &s_pool2_cap);
    free_ws(&s_d_chunk2_pos, &s_cpos2_cap);
    free_ws(&s_d_subslot2_idx, &s_sub2_cap);
    free_ws(&s_d_seq2_offs, &s_seq2_offs_cap);
    free_ws(&s_d_dp4_tile, &s_dp4_tile_cap);
    free_ws(&s_d_dp8_all, &s_dp8_all_cap);
    s_cur_tok_ptr = nullptr;
    s_cur_tgt_ptr = nullptr;
    s_bound_tile_idx = -1;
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
    s_cur_tok_ptr    = s_d_tok_tgt;
    s_cur_tgt_ptr    = s_d_tok_tgt + rows;
    s_staged_rows    = rows;
    s_bound_tile_idx = -1;
    s_has_cached_aux = false;
    s_has_cached_lm  = false;
}

void galois_cuda_stage_tiles_begin(int n_tiles, int tile_rows, int b_tile) {
    if (n_tiles <= 0 || tile_rows <= 0 || b_tile <= 0) return;
    ensure_route_scalar_slots();
    size_t total_rows = (size_t)n_tiles * tile_rows;
    size_t b_super    = (size_t)n_tiles * b_tile;
    ensure_pinned_buf(&s_h_tiles_pin, &s_h_tiles_cap, total_rows * 2);
    ensure_dev_buf(&s_d_tiles_tok, &s_d_tiles_tok_cap, total_rows);
    ensure_dev_buf(&s_d_tiles_tgt, &s_d_tiles_tgt_cap, total_rows);

    ensure_dev_buf(&s_d_surp1_all, &s_surp1_all_cap, total_rows);
    ensure_dev_buf(&s_d_r1_proj4_all, &s_r1_proj4_all_cap, total_rows * 4);
    ensure_dev_buf(&s_d_fired1_all, &s_fired1_all_cap, total_rows);
    ensure_dev_buf(&s_d_n_act1, &s_n_act1_cap, b_super);
    ensure_dev_buf(&s_d_ev1_t, &s_ev1_cap, total_rows);
    ensure_dev_buf(&s_d_ev1_start, &s_ev1_start_cap, total_rows);
    ensure_dev_buf(&s_d_ev1_p, &s_ev1_p_cap, total_rows);
    ensure_dev_buf(&s_d_ev1_sbits, &s_ev1_sbits_cap, total_rows);
    ensure_dev_buf(&s_d_ev1_sh0, &s_ev1_sh0_cap, total_rows);
    ensure_dev_buf(&s_d_ev1_sh1, &s_ev1_sh1_cap, total_rows);

    k_init_route_stats<<<1, 1>>>(s_d_route_stats, 1);
    s_bound_tile_idx = -1;
    s_has_cached_aux = false;
    s_has_cached_lm  = false;
}

void galois_cuda_bind_staged_tile(int tile_idx, int tile_rows) {
    if (tile_idx < 0 || tile_rows <= 0 || !s_d_tiles_tok || !s_d_tiles_tgt) return;
    size_t off    = (size_t)tile_idx * tile_rows;
    s_cur_tok_ptr = s_d_tiles_tok + off;
    s_cur_tgt_ptr = s_d_tiles_tgt + off;
    s_staged_rows = tile_rows;
    if (s_cached_aux_tile != tile_idx) s_has_cached_aux = false;
    if (s_cached_lm_tile  != tile_idx) s_has_cached_lm  = false;
    s_bound_tile_idx = tile_idx;
}

void galois_cuda_stage_tile_tokens(int tile_idx, const int32_t* tok_h, const int32_t* tgt_h, int tile_rows) {
    if (tile_idx < 0 || tile_rows <= 0 || !s_h_tiles_pin || !s_d_tiles_tok || !s_d_tiles_tgt) return;
    int32_t* h_tok = s_h_tiles_pin + (size_t)tile_idx * 2 * tile_rows;
    int32_t* h_tgt = h_tok + tile_rows;
    memcpy(h_tok, tok_h, (size_t)tile_rows * sizeof(int32_t));
    memcpy(h_tgt, tgt_h, (size_t)tile_rows * sizeof(int32_t));
    size_t off = (size_t)tile_idx * tile_rows;
    cudaMemcpyAsync(s_d_tiles_tok + off, h_tok, (size_t)tile_rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(s_d_tiles_tgt + off, h_tgt, (size_t)tile_rows * sizeof(int32_t), cudaMemcpyHostToDevice);
    s_has_cached_aux  = false;
    s_has_cached_lm   = false;
    s_cached_aux_tile = -2;
    s_cached_lm_tile  = -2;
    galois_cuda_bind_staged_tile(tile_idx, tile_rows);
}

void galois_cuda_embed_lookup_staged_f32(const float* tbl, float* out, int rows, int dim, int vocab) {
    if (rows > 0 && dim > 0 && s_cur_tok_ptr) {
        k_embed_lookup_staged_f32<<<grid2d(dim, 128, rows), 128>>>(tbl, s_cur_tok_ptr, out, rows, dim, vocab);
    }
}

void galois_cuda_embed_bwd_staged_f32(const float* dout, float* dtbl, int rows, int dim, int vocab) {
    if (rows > 0 && dim > 0 && s_cur_tok_ptr) {
        k_embed_bwd_staged_f32<<<grid2d(dim, 128, rows), 128>>>(dout, s_cur_tok_ptr, dtbl, rows, dim, vocab);
    }
}

void galois_cuda_engram4_build_and_gather_4tbl_f32(
    const float* t0, const float* t1, const float* t2, const float* t3,
    float* out, int batch, int seq_len, int hd, int slots
) {
    int rows = batch * seq_len;
    if (rows <= 0 || hd <= 0 || !s_cur_tok_ptr) return;
    ensure_dev_buf(&s_d_idx4, &s_d_idx4_cap, (size_t)rows * 4);
    k_engram4_build_idx<<<((unsigned)rows + 255u) / 256u, 256>>>(s_cur_tok_ptr, s_d_idx4, batch, seq_len, slots);
    k_engram4_gather_4tbl<<<grid2d(hd * 4, 128, rows), 128>>>(t0, t1, t2, t3, s_d_idx4, out, rows, hd);
}

void galois_cuda_engram4_scatter_add_staged_4tbl_f32(
    const float* dout, float* g0, float* g1, float* g2, float* g3, int rows, int hd
) {
    if (rows > 0 && hd > 0 && s_d_idx4) {
        k_engram4_scatter_4tbl<<<grid2d(hd * 4, 128, rows), 128>>>(dout, s_d_idx4, g0, g1, g2, g3, rows, hd);
    }
}

// Device-pointer Gather / Scatter-Add / Embed / H-Net EMA entry points
void galois_cuda_gather_rows_dev_f32(const float* src, const int32_t* d_idx, float* dst, int n_idx, int dim) {
    if (n_idx <= 0 || dim <= 0 || !d_idx) return;
    if ((dim & 3) == 0 && (((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u) {
        size_t tot4 = (size_t)n_idx * (dim >> 2);
        k_gather_rows_dev_f32<<<(unsigned)((tot4 + 255u) / 256u), 256>>>(src, d_idx, dst, n_idx, dim);
    } else {
        size_t tot = (size_t)n_idx * dim;
        k_gather_rows_dev_f32<<<(unsigned)((tot + 255u) / 256u), 256>>>(src, d_idx, dst, n_idx, dim);
    }
}

void galois_cuda_scatter_add_rows_dev_f32(const float* src, const int32_t* d_idx, float* dst, int n_idx, int dim) {
    if (n_idx <= 0 || dim <= 0 || !d_idx) return;
    size_t tot = (size_t)n_idx * dim;
    k_scatter_add_rows_dev_f32<<<(unsigned)((tot + 255u) / 256u), 256>>>(src, d_idx, dst, n_idx, dim);
}

void galois_cuda_embed_fwd_dev_f32(const float* tbl, const int32_t* d_idx, float* out, int rows, int dim, int vocab) {
    if (rows > 0 && dim > 0 && d_idx) {
        k_embed_lookup_staged_f32<<<grid2d(dim, 128, rows), 128>>>(tbl, d_idx, out, rows, dim, vocab);
    }
}

void galois_cuda_embed_bwd_dev_f32(const float* dout, const int32_t* d_idx, float* dtbl, int rows, int dim, int vocab) {
    if (rows > 0 && dim > 0 && d_idx) {
        k_embed_bwd_staged_f32<<<grid2d(dim, 128, rows), 128>>>(dout, d_idx, dtbl, rows, dim, vocab);
    }
}

void galois_cuda_hnet_ema_fwd_dev_f32(
    const float* c_in, const float* d_p_sel, const int32_t* d_seq_offs, float* c_bar, int batch, int dim
) {
    if (batch <= 0 || dim <= 0 || !d_p_sel || !d_seq_offs) return;
    dim3 grid((unsigned)batch, ((unsigned)dim + 255u) / 256u);
    k_hnet_ema_fwd_dev_f32<<<grid, 256>>>(c_in, d_p_sel, d_seq_offs, c_bar, batch, dim);
}

void galois_cuda_hnet_ema_bwd_dev_nodp_f32(
    const float* d_p_sel, const int32_t* d_seq_offs, const float* d_cbar, float* dc_in, int batch, int dim
) {
    if (batch <= 0 || dim <= 0 || !d_p_sel || !d_seq_offs) return;
    dim3 grid((unsigned)batch, ((unsigned)dim + 255u) / 256u);
    k_hnet_ema_bwd_dev_nodp_f32<<<grid, 256>>>(d_p_sel, d_seq_offs, d_cbar, dc_in, batch, dim);
}

// 100% GPU-Resident Router-1 (zero D2H sync per tile!)
void galois_cuda_gpu_router1_tile_prep_and_scan(
    int tile_idx, const float* h_aux, const float* w_aux, const float* w_r1,
    const float* d_mlp1_state, int b_tile, int seq_len, int dl,
    int span_slots, float h1_bits, int use_toll
) {
    int rows = b_tile * seq_len;
    if (rows <= 0 || dl <= 0 || !s_cur_tok_ptr) return;
    bool dt = (use_toll != 0) && (w_r1 != nullptr);
    ensure_dev_buf(&s_cached_aux_logits, &s_cached_aux_cap, (size_t)rows * 256);

    float* d_surp_tile  = s_d_surp1_all + (size_t)tile_idx * rows;
    float* d_proj4_tile = s_d_r1_proj4_all + (size_t)tile_idx * rows * 4;

    if (g_use_fast_gemm && dt) {
        const float* wp[2] = {w_aux, w_r1};
        const int wd[2] = {256, 4}, od[2] = {256, 4};
        float* op[2] = {s_cached_aux_logits, d_proj4_tile};
        galois_cuda_multi_linear_fwd_bf16(h_aux, 2, wp, wd, 2, op, od, rows, dl);
    } else {
        lin_fwd_dispatch(h_aux, w_aux, s_cached_aux_logits, rows, 256, dl);
        if (dt) sgemm_rm_nt_f32(h_aux, w_r1, d_proj4_tile, rows, 4, dl, 1.0f, 0.0f);
    }
    s_has_cached_aux  = true;
    s_cached_aux_rows = rows;
    s_cached_aux_tile = tile_idx;

    k_byte_surprisal_causal_256_f32<<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_aux_logits, s_cur_tok_ptr, d_surp_tile, rows, seq_len, 256
    );
    k_gpu_router1_scan_tile<<<(unsigned)b_tile, 32>>>(
        s_cur_tok_ptr, d_surp_tile, dt ? d_proj4_tile : nullptr, d_mlp1_state,
        s_d_fired1_all, s_d_n_act1, s_d_ev1_t, s_d_ev1_start, s_d_ev1_p, s_d_ev1_sbits,
        s_d_ev1_sh0, s_d_ev1_sh1, s_d_route_stats,
        tile_idx, b_tile, seq_len, span_slots, h1_bits, dt ? 1 : 0
    );
}

void galois_cuda_gpu_router1_finalize(
    int b_super, int seq_len, int align1, int dechunk_slots, CudaRoute1Layout* out_layout
) {
    if (b_super <= 0 || seq_len <= 0 || !out_layout) return;
    ensure_route_scalar_slots();
    cudaMemcpyAsync(s_h_route_stats_pin, s_d_route_stats, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(nullptr);

    int max_f1 = s_h_route_stats_pin[0];
    if (max_f1 < 1) max_f1 = 1;
    int uncapped1 = s_h_route_stats_pin[1];

    int al = (align1 > 16) ? align1 : 16;
    int max_seq_aligned = ((seq_len + al - 1) / al) * al;
    if (max_seq_aligned < al) max_seq_aligned = al;
    int m1_step = ((max_f1 + al - 1) / al) * al;
    if (m1_step < al) m1_step = al;
    if (m1_step > max_seq_aligned) m1_step = max_seq_aligned;

    size_t total_m1   = (size_t)b_super * m1_step;
    size_t total_rows = (size_t)b_super * seq_len;
    ensure_dev_buf(&s_d_sel1_idx, &s_sel1_cap, total_m1);
    ensure_dev_buf(&s_d_p1_sel, &s_p1_cap, total_m1);
    ensure_dev_buf(&s_d_ev1_sbits_pad, &s_ev1_sbp_cap, total_m1);
    ensure_dev_buf(&s_d_span1_h0, &s_sp1_h0_cap, total_m1);
    ensure_dev_buf(&s_d_span1_h1, &s_sp1_h1_cap, total_m1);
    ensure_dev_buf(&s_d_pool1_dst, &s_pool1_cap, total_rows);
    ensure_dev_buf(&s_d_chunk1_pos, &s_cpos1_cap, total_rows);
    ensure_dev_buf(&s_d_subslot1_idx, &s_sub1_cap, total_rows);
    ensure_dev_buf(&s_d_seq1_offs, &s_seq1_offs_cap, (size_t)b_super + 1);

    int ks = (dechunk_slots > 1) ? dechunk_slots : 1;
    k_gpu_router1_scatter_layout<<<(unsigned)b_super, 128>>>(
        s_d_n_act1, s_d_ev1_t, s_d_ev1_start, s_d_ev1_p, s_d_ev1_sbits, s_d_ev1_sh0, s_d_ev1_sh1,
        s_d_sel1_idx, s_d_p1_sel, s_d_ev1_sbits_pad, s_d_span1_h0, s_d_span1_h1,
        s_d_pool1_dst, s_d_chunk1_pos, s_d_subslot1_idx, s_d_seq1_offs,
        b_super, seq_len, m1_step, ks
    );

    out_layout->m1_step        = m1_step;
    out_layout->uncapped_fires = uncapped1;
    out_layout->d_sel_idx      = s_d_sel1_idx;
    out_layout->d_p_sel        = s_d_p1_sel;
    out_layout->d_pool_dst     = s_d_pool1_dst;
    out_layout->d_span_h0      = s_d_span1_h0;
    out_layout->d_span_h1      = s_d_span1_h1;
    out_layout->d_chunk_pos    = s_d_chunk1_pos;
    out_layout->d_subslot_idx  = s_d_subslot1_idx;
    out_layout->d_seq_offs     = s_d_seq1_offs;
}

// 100% GPU-Resident Router-2 (single 12-byte scalar read across all B_super sequences!)
void galois_cuda_gpu_router2_run(
    const float* d_r2_proj8, const float* d_mlp2_state,
    int b_super, int m1_step, int align2, int dechunk2_slots, int span_slots,
    float h1_bits, float h2_bits, int use_toll, CudaRoute2Layout* out_layout
) {
    if (b_super <= 0 || m1_step <= 0 || !out_layout) return;
    ensure_route_scalar_slots();
    size_t total_m1 = (size_t)b_super * m1_step;

    ensure_dev_buf(&s_d_fired2_all, &s_fired2_cap, total_m1);
    ensure_dev_buf(&s_d_s2_bits_trace, &s_s2_trace_cap, total_m1);
    ensure_dev_buf(&s_d_dcos_trace, &s_dcos_trace_cap, total_m1);
    ensure_dev_buf(&s_d_n_act2, &s_n_act2_cap, (size_t)b_super);
    ensure_dev_buf(&s_d_ev2_m, &s_ev2_m_cap, total_m1);
    ensure_dev_buf(&s_d_ev2_start, &s_ev2_st_cap, total_m1);
    ensure_dev_buf(&s_d_ev2_p, &s_ev2_p_cap, total_m1);
    ensure_dev_buf(&s_d_ev2_sh0, &s_ev2_sh0_cap, total_m1);
    ensure_dev_buf(&s_d_ev2_sh1, &s_ev2_sh1_cap, total_m1);

    bool dt = (use_toll != 0) && (d_r2_proj8 != nullptr);
    k_init_route_stats<<<1, 1>>>(s_d_route_stats, 2);
    k_gpu_router2_scan<<<(unsigned)b_super, 32>>>(
        s_d_n_act1, s_d_ev1_sbits_pad, s_d_span1_h0, s_d_span1_h1,
        dt ? d_r2_proj8 : nullptr, d_mlp2_state,
        s_d_fired2_all, s_d_s2_bits_trace, s_d_dcos_trace,
        s_d_n_act2, s_d_ev2_m, s_d_ev2_start, s_d_ev2_p, s_d_ev2_sh0, s_d_ev2_sh1,
        s_d_route_stats, b_super, m1_step, span_slots, h1_bits, h2_bits, dt ? 1 : 0
    );

    cudaMemcpyAsync(s_h_route_stats_pin + 2, s_d_route_stats + 2, 3 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(nullptr);

    int max_f2 = s_h_route_stats_pin[2];
    if (max_f2 < 1) max_f2 = 1;
    int uncapped2 = s_h_route_stats_pin[3];
    int tot_act1  = s_h_route_stats_pin[4];

    int al2 = (align2 > 16) ? align2 : 16;
    int max_m1_aligned = ((m1_step + al2 - 1) / al2) * al2;
    if (max_m1_aligned < al2) max_m1_aligned = al2;
    int m2_step = ((max_f2 + al2 - 1) / al2) * al2;
    if (m2_step < al2) m2_step = al2;
    if (m2_step > max_m1_aligned) m2_step = max_m1_aligned;

    size_t total_m2 = (size_t)b_super * m2_step;
    ensure_dev_buf(&s_d_sel2_idx, &s_sel2_cap, total_m2);
    ensure_dev_buf(&s_d_p2_sel, &s_p2_cap, total_m2);
    ensure_dev_buf(&s_d_span2_h0, &s_sp2_h0_cap, total_m2);
    ensure_dev_buf(&s_d_span2_h1, &s_sp2_h1_cap, total_m2);
    ensure_dev_buf(&s_d_pool2_dst, &s_pool2_cap, total_m1);
    ensure_dev_buf(&s_d_chunk2_pos, &s_cpos2_cap, total_m1);
    ensure_dev_buf(&s_d_subslot2_idx, &s_sub2_cap, total_m1);
    ensure_dev_buf(&s_d_seq2_offs, &s_seq2_offs_cap, (size_t)b_super + 1);

    int ks2 = (dechunk2_slots > 1) ? dechunk2_slots : 1;
    k_gpu_router2_scatter_layout<<<(unsigned)b_super, 128>>>(
        s_d_n_act1, s_d_n_act2, s_d_ev2_m, s_d_ev2_start, s_d_ev2_p, s_d_ev2_sh0, s_d_ev2_sh1,
        s_d_sel2_idx, s_d_p2_sel, s_d_span2_h0, s_d_span2_h1,
        s_d_pool2_dst, s_d_chunk2_pos, s_d_subslot2_idx, s_d_seq2_offs,
        b_super, m1_step, m2_step, ks2
    );

    out_layout->m2_step         = m2_step;
    out_layout->uncapped_fires2 = uncapped2;
    out_layout->tot_act1        = tot_act1;
    out_layout->d_sel2_idx      = s_d_sel2_idx;
    out_layout->d_p2_sel        = s_d_p2_sel;
    out_layout->d_pool2_dst     = s_d_pool2_dst;
    out_layout->d_span2_h0      = s_d_span2_h0;
    out_layout->d_span2_h1      = s_d_span2_h1;
    out_layout->d_chunk2_pos    = s_d_chunk2_pos;
    out_layout->d_subslot2_idx  = s_d_subslot2_idx;
    out_layout->d_seq2_offs     = s_d_seq2_offs;
}

// 100% GPU-Resident TollMlp Supervision (zero D2H / H2D syncs!)
void galois_cuda_gpu_route_sup_reset(int total_rows) {
    ensure_route_scalar_slots();
    if (total_rows > 0) ensure_dev_buf(&s_d_surp_fin_all, &s_surp_fin_all_cap, (size_t)total_rows);
    cudaMemsetAsync(s_d_mlp1_grad, 0, 145 * sizeof(float));
    cudaMemsetAsync(s_d_mlp2_grad, 0, 145 * sizeof(float));
    cudaMemsetAsync(s_d_route_stats + 5, 0, sizeof(int32_t));
}

void galois_cuda_gpu_route1_sup_tile(
    int tile_idx, const float* h_f, const float* lm_head,
    const float* h_aux, float* g_w_route1, const float* d_mlp1_state,
    int n_tiles, int b_tile, int seq_len, int dl, int vocab_pad, float eff_l1
) {
    int rows = b_tile * seq_len;
    if (rows <= 0 || dl <= 0 || vocab_pad < 256 || !s_cur_tok_ptr) return;
    ensure_route_scalar_slots();
    ensure_dev_buf(&s_cached_lm_logits, &s_cached_lm_cap, (size_t)rows * vocab_pad);
    ensure_dev_buf(&s_d_surp_fin_all, &s_surp_fin_all_cap, (size_t)n_tiles * rows);
    ensure_dev_buf(&s_d_dp4_tile, &s_dp4_tile_cap, (size_t)rows * 4);

    lin_fwd_dispatch(h_f, lm_head, s_cached_lm_logits, rows, vocab_pad, dl);
    s_has_cached_lm  = true;
    s_cached_lm_rows = rows;
    s_cached_lm_vpad = vocab_pad;
    s_cached_lm_tile = tile_idx;

    float* d_surp_fin_tile = s_d_surp_fin_all + (size_t)tile_idx * rows;
    k_byte_surprisal_causal_256_f32<<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_lm_logits, s_cur_tok_ptr, d_surp_fin_tile, rows, seq_len, vocab_pad
    );

    int b_super = n_tiles * b_tile;
    int cnt1    = b_super * ((seq_len > 2) ? (seq_len - 2) : 0);
    float inv_n1 = 1.0f / ((cnt1 > 1) ? (float)cnt1 : 1.0f);

    k_gpu_route1_sup_tile<<<(unsigned)b_tile, 32>>>(
        s_d_surp1_all, d_surp_fin_tile, s_d_r1_proj4_all, s_d_fired1_all,
        d_mlp1_state, s_d_dp4_tile, s_d_mlp1_grad,
        tile_idx, b_tile, seq_len, eff_l1, inv_n1
    );
    sgemm_rm_tn_f32(s_d_dp4_tile, h_aux, g_w_route1, rows, 4, dl, 1.0f, 1.0f);
}

void galois_cuda_gpu_route1_adam_step(float* d_mlp1_state, int b_super, int seq_len, int step) {
    if (!d_mlp1_state) return;
    ensure_route_scalar_slots();
    int cnt1 = b_super * ((seq_len > 2) ? (seq_len - 2) : 0);
    float inv_n1 = 1.0f / ((cnt1 > 1) ? (float)cnt1 : 1.0f);
    k_gpu_toll_adam_step<<<1, 160>>>(d_mlp1_state, s_d_mlp1_grad, inv_n1, nullptr, step);
}

void galois_cuda_gpu_route2_sup_and_adam(
    const float* d_r2_proj8, const float* d_hr2, const float* w_route2,
    float* d_dhr2_out, float* g_w_route2, float* d_mlp2_state,
    int b_super, int m1_step, int total_rows, int dm, float eff_l2, int step
) {
    int total_m1 = b_super * m1_step;
    if (total_m1 <= 0 || dm <= 0 || !d_r2_proj8 || !d_mlp2_state) return;
    ensure_route_scalar_slots();
    size_t dp8_n = (size_t)total_m1 * 8;
    ensure_dev_buf(&s_d_dp8_all, &s_dp8_all_cap, dp8_n);

    k_gpu_route2_sup<<<(unsigned)b_super, 32>>>(
        s_d_n_act1, s_d_sel1_idx, s_d_fired2_all, s_d_s2_bits_trace, s_d_dcos_trace,
        s_d_surp1_all, s_d_surp_fin_all, d_r2_proj8, d_mlp2_state,
        s_d_dp8_all, s_d_mlp2_grad, s_d_route_stats + 5,
        b_super, m1_step, total_rows, eff_l2
    );
    k_scale_vec_by_dev_cnt<<<(unsigned)((dp8_n + 255u) / 256u), 256>>>(s_d_dp8_all, dp8_n, s_d_route_stats + 5);
    sgemm_rm_nn_f32(s_d_dp8_all, w_route2, d_dhr2_out, total_m1, 8, dm, 1.0f, 0.0f);
    sgemm_rm_tn_f32(s_d_dp8_all, d_hr2, g_w_route2, total_m1, 8, dm, 1.0f, 1.0f);
    k_gpu_toll_adam_step<<<1, 160>>>(d_mlp2_state, s_d_mlp2_grad, 1.0f, s_d_route_stats + 5, step);
}

void galois_cuda_router1_prep_f32(
    const float* h_aux, const float* w_aux, const float* w_r1,
    float* out_host, int batch, int seq_len, int dl, int use_toll
) {
    int rows = batch * seq_len;
    if (rows <= 0 || dl <= 0 || !s_cur_tok_ptr) return;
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
    s_cached_aux_tile = s_bound_tile_idx;

    k_byte_surprisal_causal_256_f32<<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_aux_logits, s_cur_tok_ptr, s_d_router_out, rows, seq_len, 256
    );
    d2h_sync_f32(out_host, s_d_router_out, on);
}

void galois_cuda_aux_ce_from_cached_logits(
    const float* h_aux, const float* w_aux, float* dh_aux, float dh_beta,
    float* gw_aux, int rows, int dl, float grad_mult
) {
    const int32_t* d_tgt = s_cur_tgt_ptr;
    if (rows <= 0 || dl <= 0 || !d_tgt) return;
    ensure_dev_buf(&s_cached_aux_logits, &s_cached_aux_cap, (size_t)rows * 256);
    if (!s_has_cached_aux || s_cached_aux_rows != rows || s_cached_aux_tile != s_bound_tile_idx) {
        lin_fwd_dispatch(h_aux, w_aux, s_cached_aux_logits, rows, 256, dl);
    }
    s_has_cached_aux  = false;
    s_cached_aux_tile = -2;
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
    if (rows <= 0 || dl <= 0 || vocab_pad < 256 || !s_cur_tok_ptr) return;
    ensure_dev_buf(&s_cached_lm_logits, &s_cached_lm_cap, (size_t)rows * vocab_pad);
    ensure_dev_buf(&s_d_router_out, &s_d_router_cap, (size_t)rows);

    lin_fwd_dispatch(h_f, lm_head, s_cached_lm_logits, rows, vocab_pad, dl);
    s_has_cached_lm  = true;
    s_cached_lm_rows = rows;
    s_cached_lm_vpad = vocab_pad;
    s_cached_lm_tile = s_bound_tile_idx;

    k_byte_surprisal_causal_256_f32<<<((unsigned)rows + 3u) / 4u, 128>>>(
        s_cached_lm_logits, s_cur_tok_ptr, s_d_router_out, rows, seq_len, vocab_pad
    );
    d2h_sync_f32(surp_host, s_d_router_out, (size_t)rows);
}

void galois_cuda_lm_ce_bwd_reuse_f32(
    const float* h_f, const float* lm_head, float* dh_f, float* g_lm,
    int rows, int dl, int vocab_valid, int vocab_pad, float loss_s, float grad_s
) {
    const int32_t* d_tgt = s_cur_tgt_ptr;
    if (rows <= 0 || dl <= 0 || vocab_valid <= 0 || vocab_pad < vocab_valid || !d_tgt) return;
    ensure_scalar_slots();
    ensure_dev_buf(&s_cached_lm_logits, &s_cached_lm_cap, (size_t)rows * vocab_pad);
    if (!s_has_cached_lm || s_cached_lm_rows != rows || s_cached_lm_vpad != vocab_pad || s_cached_lm_tile != s_bound_tile_idx) {
        lin_fwd_dispatch(h_f, lm_head, s_cached_lm_logits, rows, vocab_pad, dl);
    }
    s_has_cached_lm  = false;
    s_cached_lm_tile = -2;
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
