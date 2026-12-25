#pragma once
#include "00/common.cuh"

extern uint64_t g_wcache_epoch;

namespace {

static constexpr int MAX_MULTI_SLOTS     = 12;
static constexpr int MULTI_W_CACHE_CAP   = 256;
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
    int active_cap = (g_live_pool_bytes > (12288ULL << 20)) ? 8 : MULTI_W_CACHE_CAP;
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


} // namespace
