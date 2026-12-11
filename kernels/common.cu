// kernels/common.cu — Shared cuBLAS handle, slab device memory pool, BF16 weight cache, and FFI memory ops
#include "common.cuh"

cublasHandle_t g_cublas = nullptr;
int g_use_fast_gemm = 1; // 1 = BF16 Tensor Core, 0 = strict IEEE FP32

cublasHandle_t get_cublas() {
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

void pool_clear() {
    for (auto& kv : g_free_pool) {
        for (void* p : kv.second) {
            g_alloc_sizes.erase(p);
            cudaFree(p);
        }
        kv.second.clear();
    }
}

void* pool_alloc(size_t bytes) {
    size_t key = round_up_pool(bytes);
    auto& vec = g_free_pool[key];
    if (!vec.empty()) {
        void* ptr = vec.back();
        vec.pop_back();
        return ptr;
    }
    // Proactively flush cached free slabs before cudaMalloc if free VRAM is getting low,
    // preventing silent spilling to slow host shared memory on WDDM/unified-fallback drivers.
    size_t free_mem = 0, total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
        if (free_mem < key + (512ULL << 20)) {
            pool_clear();
        }
    }
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, key);
    if (err != cudaSuccess) {
        pool_clear();
        cudaMalloc(&ptr, key);
    }
    g_alloc_sizes[ptr] = key;
    return ptr;
}

void pool_free(void* ptr) {
    if (ptr == nullptr) return;
    auto it = g_alloc_sizes.find(ptr);
    if (it != g_alloc_sizes.end()) {
        g_free_pool[it->second].push_back(ptr);
    } else {
        cudaFree(ptr);
    }
}

// Persistent workspaces
__nv_bfloat16* g_bf16_a = nullptr; size_t g_bf16_a_cap = 0;
__nv_bfloat16* g_bf16_b = nullptr; size_t g_bf16_b_cap = 0;
__nv_bfloat16* g_bf16_w = nullptr; size_t g_bf16_w_cap = 0;
const float*   g_bf16_w_src = nullptr;
int            g_bf16_w_valid = 0;

int*   g_int_scratch = nullptr; size_t g_int_scratch_cap = 0;
float* g_loss_dev    = nullptr;
float* g_norm_sq_dev = nullptr;
float* g_sdpa_d_buf  = nullptr; size_t g_sdpa_d_cap = 0;
float* g_rms_inv_buf = nullptr; size_t g_rms_inv_cap = 0;

// Persistent Tensor Core SDPA workspaces (S, dP, P, dS ALL in BF16 -> 2x less HBM!)
__nv_bfloat16* g_tc_q  = nullptr; size_t g_tc_q_cap  = 0;
__nv_bfloat16* g_tc_k  = nullptr; size_t g_tc_k_cap  = 0;
__nv_bfloat16* g_tc_v  = nullptr; size_t g_tc_v_cap  = 0;
__nv_bfloat16* g_tc_do = nullptr; size_t g_tc_do_cap = 0;
float*         g_tc_o  = nullptr; size_t g_tc_o_cap  = 0;
float*         g_tc_dq = nullptr; size_t g_tc_dq_cap = 0;
float*         g_tc_dk = nullptr; size_t g_tc_dk_cap = 0;
float*         g_tc_dv = nullptr; size_t g_tc_dv_cap = 0;
__nv_bfloat16* g_tc_s  = nullptr; size_t g_tc_s_cap  = 0;
__nv_bfloat16* g_tc_dp = nullptr; size_t g_tc_dp_cap = 0;
__nv_bfloat16* g_tc_p  = nullptr; size_t g_tc_p_cap  = 0;
__nv_bfloat16* g_tc_ds = nullptr; size_t g_tc_ds_cap = 0;

// Shared KV-Merge / MES-KV bank BF16 staging buffers
__nv_bfloat16* g_unb_bk16 = nullptr; size_t g_unb_bk16_cap = 0;
__nv_bfloat16* g_unb_bv16 = nullptr; size_t g_unb_bv16_cap = 0;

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

void cast_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n) {
    if ((n & 3ULL) == 0 && (((uintptr_t)src & 15ULL) == 0) && (((uintptr_t)dst & 7ULL) == 0)) {
        size_t n4 = n >> 2;
        k_f32_to_bf16_vec4<<<(int)((n4 + 255) / 256), 256>>>(src, dst, n4);
    } else {
        k_f32_to_bf16_tail<<<(int)((n + 255) / 256), 256>>>(src, dst, n);
    }
}

// =============================================================================
// Persistent BF16 Weight Cache
// =============================================================================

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

void evict_w_bf16(const void* p) {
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

__nv_bfloat16* get_or_cast_w_bf16(const float* w, size_t n) {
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

void invalidate_w_bf16(const float* p) {
    if (p == g_bf16_w_src) g_bf16_w_valid = 0;
    for (int i = 0; i < g_wcache_len; ++i) {
        if (g_wcache[i].src == p) {
            g_wcache[i].valid = 0;
            return;
        }
    }
}

void invalidate_all_w_bf16() {
    g_bf16_w_valid = 0;
    for (int i = 0; i < g_wcache_len; ++i) {
        g_wcache[i].valid = 0;
    }
}

// =============================================================================
// Core Memory & Device Lifecycle FFI
// =============================================================================

extern "C" {

void* galois_cuda_malloc(size_t bytes) { return pool_alloc(bytes); }
void  galois_cuda_free(void* ptr) { evict_w_bf16(ptr); pool_free(ptr); }
void  galois_cuda_pool_clear() { cudaDeviceSynchronize(); invalidate_all_w_bf16(); pool_clear(); }
void  galois_cuda_memset_zero(void* ptr, size_t bytes) { cudaMemsetAsync(ptr, 0, bytes, 0); }
void  galois_cuda_h2d(void* dst, const void* src, size_t bytes) { invalidate_w_bf16((const float*)dst); cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice); }
void  galois_cuda_d2h(void* dst, const void* src, size_t bytes) { cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost); }
void  galois_cuda_d2d(void* dst, const void* src, size_t bytes) { invalidate_w_bf16((const float*)dst); cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, 0); }

void galois_cuda_sync() {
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

} // extern "C"
