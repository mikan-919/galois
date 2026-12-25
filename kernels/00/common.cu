// kernels/common.cu — Shared cuBLAS handle, slab device memory pool, BF16 weight cache, and FFI memory ops
#include "00/common.cuh"

cublasHandle_t g_cublas = nullptr;
int g_use_fast_gemm = 1; // 1 = BF16 Tensor Core, 0 = strict IEEE FP32
uint64_t g_wcache_epoch = 1;
static std::mutex g_cublas_mu;

cublasHandle_t get_cublas() {
    std::lock_guard<std::mutex> lk(g_cublas_mu);
    if (g_cublas == nullptr) {
        cublasStatus_t st = cublasCreate(&g_cublas);
        if (st != CUBLAS_STATUS_SUCCESS || g_cublas == nullptr) {
            fprintf(stderr, "\n[CUDA FATAL] cublasCreate failed (%d)\n", (int)st);
            fflush(stderr);
            abort();
        }
        cublasSetMathMode(g_cublas, g_use_fast_gemm ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
    }
    return g_cublas;
}

// =============================================================================
// 0. Thread-Safe Slab Device Memory Pool, Pinned Scratch Ring & Persistent Workspaces
// =============================================================================

struct FreeSlabEntry {
    void*    ptr;
    uint64_t tick;
};

static std::mutex g_pool_mu;
static std::unordered_map<size_t, std::vector<FreeSlabEntry>> g_free_pool;
static std::unordered_map<void*, size_t> g_alloc_sizes;
size_t g_live_pool_bytes = 0;
size_t g_free_pool_bytes = 0;
static uint64_t g_pool_clock = 1;

static size_t pool_live_bytes_snapshot() {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    return g_live_pool_bytes;
}

static inline size_t round_up_pool(size_t bytes) {
    if (bytes <= 256) return 256;
    if (bytes >= (64ULL << 20)) {
        // >= 64 MiB: 256 KiB alignment eliminates multi-GiB slab padding on giant 1B/3.5B weights
        return (bytes + 262143ULL) & ~size_t(262143ULL);
    }
    if (bytes >= (8ULL << 20)) {
        // [8 MiB, 64 MiB): 8 MiB buckets collapse dynamic phrase/word/ARL-survivor shapes
        // (e.g. B=64 `np ~ 10,000..10,300` straddling 20 MiB and `nw ~ 28k..33k` straddling 32 MiB)
        // into deterministic hot slabs, preventing `max_live_cap` WDDM cudaFree/cudaMalloc thrashing!
        return (bytes + 8388607ULL) & ~size_t(8388607ULL);
    }
    if (bytes >= (2ULL << 20)) {
        // [2 MiB, 8 MiB): 2 MiB buckets maximize reuse across dynamic `nw` WordTrunk/MoE activation tapes!
        return (bytes + 2097151ULL) & ~size_t(2097151ULL);
    }
    if (bytes >= (256ULL << 10)) {
        // [256 KiB, 2 MiB): 256 KiB buckets prevent fine-grained `nw` bucket proliferation
        return (bytes + 262143ULL) & ~size_t(262143ULL);
    }
    if (bytes >= (16ULL << 10)) {
        // [16 KiB, 256 KiB): 16 KiB buckets
        return (bytes + 16383ULL) & ~size_t(16383ULL);
    }
    int msb = 63 - __builtin_clzll((unsigned long long)(bytes - 1));
    if (msb < 10) return (bytes + 255) & ~size_t(255);
    size_t step = size_t(1) << (msb - 1);
    return (bytes + step - 1) & ~(step - 1);
}

static void pool_clear_locked() {
    for (auto& kv : g_free_pool) {
        for (const FreeSlabEntry& e : kv.second) {
            if (g_live_pool_bytes >= kv.first) g_live_pool_bytes -= kv.first;
            else g_live_pool_bytes = 0;
            g_alloc_sizes.erase(e.ptr);
            cudaFree(e.ptr);
        }
        kv.second.clear();
    }
    g_free_pool_bytes = 0;
}

void pool_clear() {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    pool_clear_locked();
}

static void pool_evict_incremental_locked(size_t needed_key, size_t max_free_cap, size_t max_live_cap) {
    // Strict True-LRU Eviction across all free buckets: always evicts the oldest untouched slab
    // (e.g. cold outlier `nw` or eval-only buffers) instead of hot `unordered_map`-order active buckets!
    while (g_free_pool_bytes > max_free_cap
           || (g_free_pool_bytes > 0 && g_live_pool_bytes + needed_key > max_live_cap)) {
        size_t best_key = 0;
        size_t best_idx = 0;
        uint64_t oldest_tick = UINT64_MAX;
        bool found = false;

        for (auto& kv : g_free_pool) {
            if (kv.first == needed_key || kv.second.empty()) continue;
            // Front of vector (`[0]`) is the oldest entry pushed into this bucket!
            if (kv.second[0].tick < oldest_tick) {
                oldest_tick = kv.second[0].tick;
                best_key = kv.first;
                best_idx = 0;
                found = true;
            }
        }
        if (!found) {
            auto it = g_free_pool.find(needed_key);
            if (it != g_free_pool.end() && !it->second.empty()
                && g_live_pool_bytes + needed_key > max_live_cap) {
                best_key = needed_key;
                best_idx = 0;
                found = true;
            }
        }
        if (!found) break;

        auto& vec = g_free_pool[best_key];
        void* p = vec[best_idx].ptr;
        vec.erase(vec.begin() + (ptrdiff_t)best_idx);
        if (g_live_pool_bytes >= best_key) g_live_pool_bytes -= best_key;
        else g_live_pool_bytes = 0;
        if (g_free_pool_bytes >= best_key) g_free_pool_bytes -= best_key;
        else g_free_pool_bytes = 0;
        g_alloc_sizes.erase(p);
        cudaFree(p);
    }
}

void* pool_alloc(size_t bytes) {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    size_t key = round_up_pool(bytes);
    {
        auto& vec = g_free_pool[key];
        if (!vec.empty()) {
            void* ptr = vec.back().ptr;
            vec.pop_back();
            if (g_free_pool_bytes >= key) g_free_pool_bytes -= key;
            else g_free_pool_bytes = 0;
            return ptr;
        }
    }
    // Keep up to 5.50 GiB of hot activation tape slabs resident across step boundaries
    // while strictly capping total pool allocations at 7.75 GiB so total physical GPU footprint
    // (including Engram/MoE workspaces + ~1.8 GiB Windows WDDM DWM/browser VRAM) stays <= 12.1 GiB
    // and NEVER reaches the WSL2 WDDM PCIe shared-memory paging cliff!
    const size_t max_free_cap = 5632ULL << 20;
    const size_t max_live_cap = 7936ULL << 20;
    if (g_free_pool_bytes > max_free_cap
        || (g_free_pool_bytes > 0 && g_live_pool_bytes + key > max_live_cap)) {
        pool_evict_incremental_locked(key, max_free_cap, max_live_cap);
    }
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, key);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        pool_clear_locked();
        err = cudaMalloc(&ptr, key);
    }
    if (err != cudaSuccess || ptr == nullptr) {
        fprintf(stderr, "\n[CUDA FATAL] pool_alloc failed for %zu bytes (live=%zu MiB): %s (%d)\n",
                key, g_live_pool_bytes >> 20, cudaGetErrorString(err), (int)err);
        fflush(stderr);
        abort();
    }
    g_alloc_sizes[ptr] = key;
    g_live_pool_bytes += key;
    return ptr;
}

void pool_free(void* ptr) {
    if (ptr == nullptr) return;
    std::lock_guard<std::mutex> lk(g_pool_mu);
    auto it = g_alloc_sizes.find(ptr);
    if (it != g_alloc_sizes.end()) {
        g_free_pool[it->second].push_back({ptr, ++g_pool_clock});
        g_free_pool_bytes += it->second;
    } else {
        cudaFree(ptr);
    }
}

// Persistent pinned host ring-buffer arena (8 MiB default; 256B-aligned sub-allocations
// prevent CPU overwrite races across back-to-back async stream-0 H2D DMAs on WSL2 WDDM)
static std::mutex g_pinned_mu;
static char*  g_pinned_ring = nullptr;
static size_t g_pinned_cap  = 0;
static size_t g_pinned_off  = 0;

void reset_pinned_scratch() {
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    g_pinned_off = 0;
}

static void* get_pinned_scratch_locked(size_t bytes) {
    size_t aligned = (bytes > 0) ? ((bytes + 255ULL) & ~size_t(255ULL)) : 256ULL;
    const size_t min_ring = 32ULL << 20; // 32 MiB pinned DMA ring
    if (aligned > g_pinned_cap) {
        if (g_pinned_ring != nullptr) {
            cudaStreamSynchronize(0);
            cudaFreeHost(g_pinned_ring);
            g_pinned_ring = nullptr;
        }
        size_t new_cap = (aligned * 2 > min_ring) ? (aligned * 2) : min_ring;
        void* raw = nullptr;
        if (cudaHostAlloc(&raw, new_cap, cudaHostAllocDefault) != cudaSuccess || raw == nullptr) {
            fprintf(stderr, "\n[CUDA FATAL] cudaHostAlloc failed for %zu bytes\n", new_cap);
            fflush(stderr);
            abort();
        }
        g_pinned_ring = static_cast<char*>(raw);
        g_pinned_cap = new_cap;
        g_pinned_off = 0;
    } else if (g_pinned_off + aligned > g_pinned_cap) {
        // Drain in-flight async H2D reads before wrapping the 8 MiB ring
        cudaStreamSynchronize(0);
        g_pinned_off = 0;
    }
    void* out = g_pinned_ring + g_pinned_off;
    g_pinned_off += aligned;
    return out;
}

void* get_pinned_scratch(size_t bytes) {
    std::lock_guard<std::mutex> lk(g_pinned_mu);
    return get_pinned_scratch_locked(bytes);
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
// Persistent O(1) Hash-Indexed BF16 Weight Cache (1024 entries, 1536 MiB cap, n >= 1024)
// =============================================================================

struct Bf16WCacheEntry {
    const float* src;
    __nv_bfloat16* bf16;
    size_t n;
    int valid;
};

static constexpr int    WCACHE_MAX_ENTRIES     = 1024;
static constexpr size_t WCACHE_MAX_BYTES       = 1536ULL * 1024ULL * 1024ULL;
static constexpr size_t WCACHE_VRAM_HIGH_WATER = 12288ULL * 1024ULL * 1024ULL;
static constexpr size_t WCACHE_MIN_ELEMS       = 1024ULL;

static std::mutex g_wcache_mu;
static Bf16WCacheEntry g_wcache[WCACHE_MAX_ENTRIES];
static int g_wcache_len = 0;
static size_t g_wcache_bytes = 0;
static std::unordered_map<const float*, int> g_wcache_map;
static __nv_bfloat16* g_bf16_w_tmp[4] = {nullptr, nullptr, nullptr, nullptr};
static size_t g_bf16_w_tmp_cap[4] = {0, 0, 0, 0};
static int g_bf16_w_tmp_ring = 0;

static void evict_w_bf16_locked(const void* p) {
    if (p == nullptr) return;
    const float* fp = static_cast<const float*>(p);
    if (fp == g_bf16_w_src) {
        g_bf16_w_valid = 0;
        g_bf16_w_src = nullptr;
    }
    auto it = g_wcache_map.find(fp);
    if (it != g_wcache_map.end()) {
        ++g_wcache_epoch;
        int idx = it->second;
        pool_free(g_wcache[idx].bf16);
        g_wcache_bytes -= g_wcache[idx].n * sizeof(__nv_bfloat16);
        g_wcache_map.erase(it);
        int last = --g_wcache_len;
        if (idx != last) {
            g_wcache[idx] = g_wcache[last];
            g_wcache_map[g_wcache[idx].src] = idx;
        }
    }
}

static void invalidate_w_bf16_locked(const float* p) {
    if (p == g_bf16_w_src) {
        g_bf16_w_valid = 0;
        ++g_wcache_epoch;
    }
    auto it = g_wcache_map.find(p);
    if (it != g_wcache_map.end()) {
        ++g_wcache_epoch;
        g_wcache[it->second].valid = 0;
    }
}

void clear_all_w_bf16_allocs() {
    std::lock_guard<std::mutex> lk(g_wcache_mu);
    ++g_wcache_epoch;
    g_bf16_w_valid = 0;
    g_bf16_w_src = nullptr;
    for (int i = 0; i < g_wcache_len; ++i) {
        if (g_wcache[i].bf16) pool_free(g_wcache[i].bf16);
    }
    g_wcache_len = 0;
    g_wcache_bytes = 0;
    g_wcache_map.clear();
    for (int s = 0; s < 4; ++s) {
        if (g_bf16_w_tmp[s]) {
            cudaFree(g_bf16_w_tmp[s]);
            g_bf16_w_tmp[s] = nullptr;
            g_bf16_w_tmp_cap[s] = 0;
        }
    }
}

void evict_w_bf16(const void* p) {
    std::lock_guard<std::mutex> lk(g_wcache_mu);
    evict_w_bf16_locked(p);
}

__nv_bfloat16* get_or_cast_w_bf16(const float* w, size_t n) {
    std::lock_guard<std::mutex> lk(g_wcache_mu);
    if (n >= WCACHE_MIN_ELEMS) {
        auto it = g_wcache_map.find(w);
        if (it != g_wcache_map.end()) {
            Bf16WCacheEntry& e = g_wcache[it->second];
            if (e.n == n) {
                if (!e.valid) {
                    cast_f32_to_bf16(w, e.bf16, n);
                    e.valid = 1;
                }
                return e.bf16;
            }
            evict_w_bf16_locked(w);
        }
        size_t need_bytes = n * sizeof(__nv_bfloat16);
        if (g_wcache_len < WCACHE_MAX_ENTRIES
            && g_wcache_bytes + need_bytes <= WCACHE_MAX_BYTES
            && pool_live_bytes_snapshot() + need_bytes <= WCACHE_VRAM_HIGH_WATER) {
            __nv_bfloat16* ptr = static_cast<__nv_bfloat16*>(pool_alloc(need_bytes));
            cast_f32_to_bf16(w, ptr, n);
            int idx = g_wcache_len++;
            g_wcache[idx] = {w, ptr, n, 1};
            g_wcache_map[w] = idx;
            g_wcache_bytes += need_bytes;
            return ptr;
        }
    }
    int slot = g_bf16_w_tmp_ring;
    g_bf16_w_tmp_ring = (slot + 1) & 3;
    __nv_bfloat16* bf_w = ensure_buf(g_bf16_w_tmp[slot], g_bf16_w_tmp_cap[slot], n);
    cast_f32_to_bf16(w, bf_w, n);
    return bf_w;
}

__nv_bfloat16* lookup_cached_w_bf16_buf(const float* w) {
    std::lock_guard<std::mutex> lk(g_wcache_mu);
    ++g_wcache_epoch;
    if (w == g_bf16_w_src) g_bf16_w_valid = 0;
    auto it = g_wcache_map.find(w);
    if (it == g_wcache_map.end()) return nullptr;
    Bf16WCacheEntry& e = g_wcache[it->second];
    if (!g_use_fast_gemm) {
        e.valid = 0;
        return nullptr;
    }
    e.valid = 1;
    return e.bf16;
}

__nv_bfloat16* peek_valid_or_alloc_w_bf16_slot(const float* w, size_t n) {
    std::lock_guard<std::mutex> lk(g_wcache_mu);
    ++g_wcache_epoch;
    if (w == g_bf16_w_src) g_bf16_w_valid = 0;
    if (!g_use_fast_gemm || n < WCACHE_MIN_ELEMS) {
        invalidate_w_bf16_locked(w);
        return nullptr;
    }
    auto it = g_wcache_map.find(w);
    if (it != g_wcache_map.end()) {
        Bf16WCacheEntry& e = g_wcache[it->second];
        if (e.n == n) {
            e.valid = 1;
            return e.bf16;
        }
        evict_w_bf16_locked(w);
    }
    size_t need_bytes = n * sizeof(__nv_bfloat16);
    if (g_wcache_len < WCACHE_MAX_ENTRIES
        && g_wcache_bytes + need_bytes <= WCACHE_MAX_BYTES
        && pool_live_bytes_snapshot() + need_bytes <= WCACHE_VRAM_HIGH_WATER) {
        __nv_bfloat16* ptr = static_cast<__nv_bfloat16*>(pool_alloc(need_bytes));
        int idx = g_wcache_len++;
        g_wcache[idx] = {w, ptr, n, 1};
        g_wcache_map[w] = idx;
        g_wcache_bytes += need_bytes;
        return ptr;
    }
    return nullptr;
}

void invalidate_w_bf16(const float* p) {
    std::lock_guard<std::mutex> lk(g_wcache_mu);
    invalidate_w_bf16_locked(p);
}

void invalidate_all_w_bf16() {
    std::lock_guard<std::mutex> lk(g_wcache_mu);
    ++g_wcache_epoch;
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
void  galois_cuda_pool_clear() {
    cudaDeviceSynchronize();
    reset_pinned_scratch();
    clear_all_w_bf16_allocs();
    galois_cuda_fast_train_clear_cache();
    pool_clear();
}
void  galois_cuda_memset_zero(void* ptr, size_t bytes) { cudaMemsetAsync(ptr, 0, bytes, 0); }
void  galois_cuda_h2d(void* dst, const void* src, size_t bytes) {
    invalidate_w_bf16((const float*)dst);
    if (bytes == 0) return;
    if (bytes <= (512ULL << 10)) {
        std::lock_guard<std::mutex> lk(g_pinned_mu);
        void* hp = get_pinned_scratch_locked(bytes);
        memcpy(hp, src, bytes);
        cudaMemcpyAsync(dst, hp, bytes, cudaMemcpyHostToDevice, 0);
    } else {
        cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    }
}
void  galois_cuda_d2h(void* dst, const void* src, size_t bytes) {
    cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
    reset_pinned_scratch();
}
void  galois_cuda_d2d(void* dst, const void* src, size_t bytes) { invalidate_w_bf16((const float*)dst); cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, 0); }

void galois_cuda_sync() {
    cudaError_t err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "\n[CUDA FATAL] %s (%d)\n", cudaGetErrorString(err), (int)err);
        fflush(stderr);
        abort();
    }
    reset_pinned_scratch();
}

void galois_cuda_set_tf32(int enabled) {
    g_use_fast_gemm = enabled;
    invalidate_all_w_bf16();
    cublasHandle_t h = get_cublas();
    std::lock_guard<std::mutex> lk(g_cublas_mu);
    cublasSetMathMode(h, enabled ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH);
}

} // extern "C"
