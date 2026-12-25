// kernels/00/common.cuh — Shared CUDA runtime state, memory pool, BF16 weight cache, and warp helpers
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unordered_map>
#include <vector>
#include <mutex>

// Global cuBLAS handle, fast GEMM toggle & weight-cache epoch (defined in kernels/00/common.cu)
extern cublasHandle_t g_cublas;
extern int g_use_fast_gemm; // 1 = BF16 Tensor Core, 0 = strict IEEE FP32
extern uint64_t g_wcache_epoch;
extern size_t g_live_pool_bytes;

cublasHandle_t get_cublas();
extern "C" void galois_cuda_fast_train_clear_cache(void);

// Zero-sync slab device memory pool & pinned host ring arena (defined in kernels/00/common.cu)
void* pool_alloc(size_t bytes);
void  pool_free(void* ptr);
void* get_pinned_scratch(size_t bytes);
void  reset_pinned_scratch();

template <typename T>
inline T* ensure_buf(T*& ptr, size_t& cap, size_t n) {
    if (n > cap) {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        size_t new_cap = n + (n >> 2);
        cudaError_t err = cudaMalloc(&ptr, new_cap * sizeof(T));
        if (err != cudaSuccess || ptr == nullptr) {
            fprintf(stderr,
                    "\n[CUDA FATAL] ensure_buf cudaMalloc failed for %zu bytes: %s (%d)\n",
                    new_cap * sizeof(T), cudaGetErrorString(err), (int)err);
            fflush(stderr);
            abort();
        }
        cap = new_cap;
    }
    return ptr;
}

// Persistent workspaces (defined in kernels/00/common.cu)
extern __nv_bfloat16* g_bf16_a; extern size_t g_bf16_a_cap;
extern __nv_bfloat16* g_bf16_b; extern size_t g_bf16_b_cap;
extern __nv_bfloat16* g_bf16_w; extern size_t g_bf16_w_cap;
extern const float*   g_bf16_w_src;
extern int            g_bf16_w_valid;

extern int*   g_int_scratch; extern size_t g_int_scratch_cap;
extern float* g_loss_dev;
extern float* g_norm_sq_dev;
extern float* g_sdpa_d_buf;  extern size_t g_sdpa_d_cap;
extern float* g_rms_inv_buf; extern size_t g_rms_inv_cap;

// Persistent Tensor Core SDPA workspaces (defined in kernels/00/common.cu)
extern __nv_bfloat16* g_tc_q;  extern size_t g_tc_q_cap;
extern __nv_bfloat16* g_tc_k;  extern size_t g_tc_k_cap;
extern __nv_bfloat16* g_tc_v;  extern size_t g_tc_v_cap;
extern __nv_bfloat16* g_tc_do; extern size_t g_tc_do_cap;
extern float*         g_tc_o;  extern size_t g_tc_o_cap;
extern float*         g_tc_dq; extern size_t g_tc_dq_cap;
extern float*         g_tc_dk; extern size_t g_tc_dk_cap;
extern float*         g_tc_dv; extern size_t g_tc_dv_cap;
extern __nv_bfloat16* g_tc_s;  extern size_t g_tc_s_cap;
extern __nv_bfloat16* g_tc_dp; extern size_t g_tc_dp_cap;
extern __nv_bfloat16* g_tc_p;  extern size_t g_tc_p_cap;
extern __nv_bfloat16* g_tc_ds; extern size_t g_tc_ds_cap;

// Shared KV-Merge / MES-KV bank BF16 staging buffers (defined in kernels/00/common.cu)
extern __nv_bfloat16* g_unb_bk16; extern size_t g_unb_bk16_cap;
extern __nv_bfloat16* g_unb_bv16; extern size_t g_unb_bv16_cap;

// 64-byte cache-line-aligned multi-tensor AdamW descriptor (matches Rust CudaAdamWDesc)
// use_aux_norm: 0 = main norm clip, 1 = decoupled aux norm clip, 2 = unclipped fixed eff = 1.0f
struct AdamWDesc {
    float* p;
    const float* g;
    float* m;
    float* v;
    __nv_bfloat16* bf16_w;
    int n;
    float lr;
    float wd;
    int use_aux_norm;
    int start_blk;
    int _pad;
};
static_assert(sizeof(AdamWDesc) == 64, "AdamWDesc must be exactly 64 bytes");

// Cross-TU core FFI ops (defined in kernels/core_ops.cu)
extern "C" {
void galois_cuda_linear_f32(const float* A, const float* B, float* C, int M, int K, int N);
void galois_cuda_linear_bwd_f32(const float* dy, const float* x, const float* w, float* dx, float* dw, int M, int K, int N);
void galois_cuda_linear_bwd_accum_f32(const float* dy, const float* x, const float* w, float* dx, float* dw, int M, int K, int N, float dx_beta);
void galois_cuda_relu2_f32(const float* x, float* out, size_t n);
void galois_cuda_relu2_bwd_f32(const float* x, const float* dout, float* dx, size_t n);
void galois_cuda_gather_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim);
void galois_cuda_scatter_add_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim);

void galois_cuda_multi_zero_f32(float* const* ptrs_host, const int* lens_host, int count);
void galois_cuda_multi_grad_norm2_f32(
    const float* const* main_ptrs, const int* main_lens, int main_cnt,
    const float* const* aux_ptrs, const int* aux_lens, int aux_cnt,
    float* out_two_sq_dev);
void galois_cuda_read_grad_norm2_f32(float* main_sq_out, float* aux_sq_out);
const float* galois_cuda_grad_norm2_dev_ptr();
void galois_cuda_multi_adamw_f32(
    const AdamWDesc* descs_host, int count, const float* norm_sq_dev_ptr,
    float beta1, float beta2, float eps, float bc1, float bc2,
    float grad_scale, float max_grad_norm, float aux_weight, float aux_max_norm);
void galois_cuda_normuon_batched_clipped_f32(
    float* const* p_ptrs_host, const float* const* g_ptrs_host,
    float* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols,
    float lr, float beta1, float beta2, float wd, float bc2,
    const float* norm_sq_dev_ptr, float grad_scale, float max_grad_norm);
void galois_cuda_normuon_batched_clipped_ex(
    float* const* p_ptrs_host, const void* const* g_ptrs_host,
    void* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols,
    float lr, float beta1, float beta2, float wd, float bc2,
    const float* norm_sq_dev_ptr, float grad_scale, float max_grad_norm,
    int g_is_bf16, int m_is_bf16);
}

// FP32 -> BF16 vectorized cast & persistent O(1) BF16 weight cache (defined in kernels/00/common.cu)
void cast_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n);
void evict_w_bf16(const void* p);
__nv_bfloat16* get_or_cast_w_bf16(const float* w, size_t n);
__nv_bfloat16* lookup_cached_w_bf16_buf(const float* w);
__nv_bfloat16* peek_valid_or_alloc_w_bf16_slot(const float* w, size_t n);
void invalidate_w_bf16(const float* p);
void invalidate_all_w_bf16();

// =============================================================================
// Warp / Block Reduction Helpers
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

__device__ __forceinline__ float block_bcast_sum(float v) {
    __shared__ float s_bcast;
    float r = block_reduce_sum(v);
    if (threadIdx.x == 0) s_bcast = r;
    __syncthreads();
    return s_bcast;
}

// =============================================================================
// Shared Tensor Core MMA & BF16 Packing Helpers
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

// =============================================================================
// Shared Utility Kernels (static __global__ so each TU compiles cleanly without -rdc)
// =============================================================================

static __global__ void k_transpose_o_to_blhd_f32(const float* __restrict__ src, float* __restrict__ dst,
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

static __global__ void k_transpose_single_to_bhld_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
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

static __global__ void k_lm_bwd_d_f32(const float* __restrict__ o, const float* __restrict__ dout, float* __restrict__ d_arr,
                                      int batch, int seq_len, int n_heads, int head_dim) {
    int t = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim;
    float s = block_reduce_sum(o[base + d] * dout[base + d]);
    if (d == 0) d_arr[((size_t)b * seq_len + t) * n_heads + h] = s;
}

static __global__ void k_transpose_kv_blk_to_bhld_bf16(const float* __restrict__ kb, const float* __restrict__ vb,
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

static __global__ void k_transpose_dkvb_to_blhd_f32(const float* __restrict__ dkb_bh, const float* __restrict__ dvb_bh,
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

static __global__ void k_landmark_attn_fwd_f32(const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
                                               float* __restrict__ out, float* __restrict__ lse,
                                               int batch, int seq_len, int n_heads, int head_dim, int blk_sz) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;
    int d = threadIdx.x;
    int n_blk = seq_len / blk_sz;
    int max_blk = t / blk_sz;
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

static __global__ void k_landmark_softmax_fwd_bf16(const __nv_bfloat16* __restrict__ s, __nv_bfloat16* __restrict__ p,
                                                   float* __restrict__ lse, int n_heads, int seq_len, int n_blk, int blk_sz) {
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int j = threadIdx.x;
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

static __global__ void k_landmark_bwd_p_ds_bf16(const __nv_bfloat16* __restrict__ s, const __nv_bfloat16* __restrict__ dp,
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

static __global__ void k_kvmerge_transpose_q_to_pad_bf16(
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

static __global__ void k_kvmerge_transpose_o_from_pad_f32(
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
