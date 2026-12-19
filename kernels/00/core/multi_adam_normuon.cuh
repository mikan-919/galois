#pragma once
#include "00/common.cuh"


struct MultiZeroDesc { float* ptr; int n; int start_blk; };
static_assert(sizeof(MultiZeroDesc) == 16, "MultiZeroDesc size");

struct MultiNormDesc { const float* ptr; int n; int start_blk; int is_aux; int _pad; };
static_assert(sizeof(MultiNormDesc) == 24, "MultiNormDesc size");

static MultiZeroDesc* g_mzero_dev = nullptr; static size_t g_mzero_cap = 0;
static MultiNormDesc* g_mnorm_dev = nullptr; static size_t g_mnorm_cap = 0;
static float*         g_mnorm_partials_dev = nullptr; static size_t g_mnorm_partials_cap = 0;
static AdamWDesc*     g_madam_dev = nullptr; static size_t g_madam_cap = 0;
static float*         g_two_norm_sq_dev = nullptr;
static char*          g_muon_meta_dev = nullptr; static size_t g_muon_meta_cap = 0;
static float*         g_muon_partials_dev = nullptr; static size_t g_muon_partials_cap = 0;

template <typename DescT>
__device__ __forceinline__ int find_tensor_for_block(const DescT* __restrict__ descs, int count, int blk) {
    int lo = 0, hi = count - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (descs[mid].start_blk <= blk) lo = mid; else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ float compute_clipped_gscale(
    const float* __restrict__ norm_sq_dev, float grad_scale, float max_grad_norm)
{
    if (norm_sq_dev == nullptr) return grad_scale;
    float gn = sqrtf(norm_sq_dev[0]) * grad_scale;
    float clip = (max_grad_norm > 0.0f && gn > max_grad_norm) ? (max_grad_norm / gn) : 1.0f;
    return grad_scale * clip;
}

static constexpr int MZERO_CHUNK = 4096;
static constexpr int MNORM_CHUNK = 16384;
static constexpr int MADAM_CHUNK = 4096;

__global__ void k_multi_zero_f32(const MultiZeroDesc* __restrict__ descs, int count) {
    __shared__ int s_tidx;
    int blk = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (tid == 0) s_tidx = find_tensor_for_block(descs, count, blk);
    __syncthreads();
    const MultiZeroDesc d = descs[s_tidx];
    int base = (blk - d.start_blk) * MZERO_CHUNK;
    int end = base + MZERO_CHUNK;
    if (end > d.n) end = d.n;
    float* ptr = d.ptr;
    if (((uintptr_t)ptr & 15ULL) == 0) {
        int vec_end = end & ~3;
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = base + (tid << 2); i < vec_end; i += 1024)
            *reinterpret_cast<float4*>(ptr + i) = z4;
        int tail = vec_end + tid;
        if (tail < end) ptr[tail] = 0.0f;
    } else {
        for (int i = base + tid; i < end; i += 256) ptr[i] = 0.0f;
    }
}

__global__ void k_multi_grad_norm2_f32(const MultiNormDesc* __restrict__ descs, int count, float* __restrict__ out_two_sq) {
    __shared__ int s_tidx;
    int blk = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (tid == 0) s_tidx = find_tensor_for_block(descs, count, blk);
    __syncthreads();
    const MultiNormDesc d = descs[s_tidx];
    int base = (blk - d.start_blk) * MNORM_CHUNK;
    int end = base + MNORM_CHUNK;
    if (end > d.n) end = d.n;
    float acc = 0.0f;
    if (d._pad != 0) {
        const __nv_bfloat16* p16 = reinterpret_cast<const __nv_bfloat16*>(d.ptr);
        if (((uintptr_t)p16 & 7ULL) == 0) {
            int vec_end = end & ~3;
            for (int i = base + (tid << 2); i < vec_end; i += 1024) {
                uint2 u = *reinterpret_cast<const uint2*>(p16 + i);
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                acc += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
            }
            int tail = vec_end + tid;
            if (tail < end) { float v = __bfloat162float(p16[tail]); acc += v * v; }
        } else {
            for (int i = base + tid; i < end; i += 256) { float v = __bfloat162float(p16[i]); acc += v * v; }
        }
    } else {
        const float* ptr = d.ptr;
        if (((uintptr_t)ptr & 15ULL) == 0) {
            int vec_end = end & ~3;
            for (int i = base + (tid << 2); i < vec_end; i += 1024) {
                float4 v = *reinterpret_cast<const float4*>(ptr + i);
                acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            int tail = vec_end + tid;
            if (tail < end) { float v = ptr[tail]; acc += v * v; }
        } else {
            for (int i = base + tid; i < end; i += 256) { float v = ptr[i]; acc += v * v; }
        }
    }
    float bsum = block_reduce_sum(acc);
    if (tid == 0) out_two_sq[blk] = bsum;
}

__global__ void k_reduce_two_norm_sq_det(
    const float* __restrict__ partials, int main_blks, int total_blks, float* __restrict__ dst)
{
    int which = (int)blockIdx.x;
    int start = (which == 0) ? 0 : main_blks;
    int end   = (which == 0) ? main_blks : total_blks;
    float acc = 0.0f;
    for (int i = start + (int)threadIdx.x; i < end; i += (int)blockDim.x) {
        acc += partials[i];
    }
    float tot = block_reduce_sum(acc);
    if (threadIdx.x == 0) dst[which] = tot;
}

__global__ void k_multi_adamw_f32(
    const AdamWDesc* __restrict__ descs, int count, const float* __restrict__ norm_sq_dev,
    float beta1, float beta2, float eps, float inv_bc1, float inv_bc2,
    float grad_scale, float max_grad_norm, float aux_weight, float aux_max_norm)
{
    __shared__ int s_tidx;
    __shared__ float s_gscale;
    int blk = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (tid == 0) {
        int idx = find_tensor_for_block(descs, count, blk);
        s_tidx = idx;
        int mode = descs[idx].use_aux_norm;
        float eff = grad_scale;
        if (mode == 2) {
            eff = 1.0f;
        } else if (mode == 1) {
            if (norm_sq_dev != nullptr) {
                float inv_aw = grad_scale / aux_weight;
                float aux_gn = fmaxf(sqrtf(norm_sq_dev[1]) * inv_aw, 1.0e-6f);
                float aux_clip = (aux_max_norm > 0.0f && aux_gn > aux_max_norm) ? (aux_max_norm / aux_gn) : 1.0f;
                eff = inv_aw * aux_clip;
            }
        } else {
            eff = compute_clipped_gscale(norm_sq_dev, grad_scale, max_grad_norm);
        }
        s_gscale = eff;
    }
    __syncthreads();

    const AdamWDesc d = descs[s_tidx];
    const float gscale = s_gscale, ob1 = 1.0f - beta1, ob2 = 1.0f - beta2, lr = d.lr, wd = d.wd;
    int base = (blk - d.start_blk) * MADAM_CHUNK;
    int end = base + MADAM_CHUNK;
    if (end > d.n) end = d.n;
    float* __restrict__ p = d.p;
    const float* __restrict__ g = d.g;
    float* __restrict__ m = d.m;
    float* __restrict__ v = d.v;
    __nv_bfloat16* __restrict__ bf_w = d.bf16_w;

    bool aligned = (((uintptr_t)p & 15ULL) == 0) && (((uintptr_t)g & 15ULL) == 0)
                && (((uintptr_t)m & 15ULL) == 0) && (((uintptr_t)v & 15ULL) == 0)
                && (bf_w == nullptr || (((uintptr_t)bf_w & 7ULL) == 0));
    if (aligned) {
        int vec_end = end & ~3;
        for (int i = base + (tid << 2); i < vec_end; i += 1024) {
            float4 gv = *reinterpret_cast<const float4*>(g + i);
            float4 mv = *reinterpret_cast<const float4*>(m + i);
            float4 vv = *reinterpret_cast<const float4*>(v + i);
            float4 pv = *reinterpret_cast<const float4*>(p + i);
            #define AL(L) do { float gi = gv.L * gscale; float mi = beta1 * mv.L + ob1 * gi; \
                float vi = beta2 * vv.L + ob2 * gi * gi; mv.L = mi; vv.L = vi; float pi = pv.L; \
                pv.L = pi - lr * ((mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps) + wd * pi); } while (0)
            AL(x); AL(y); AL(z); AL(w);
            #undef AL
            *reinterpret_cast<float4*>(m + i) = mv;
            *reinterpret_cast<float4*>(v + i) = vv;
            *reinterpret_cast<float4*>(p + i) = pv;
            if (bf_w != nullptr) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(pv.x, pv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(pv.z, pv.w);
                uint2 pk = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
                reinterpret_cast<uint2*>(bf_w)[i >> 2] = pk;
            }
        }
        int tail = vec_end + tid;
        if (tail < end) {
            float gi = g[tail] * gscale;
            float mi = beta1 * m[tail] + ob1 * gi, vi = beta2 * v[tail] + ob2 * gi * gi;
            m[tail] = mi; v[tail] = vi;
            float pi = p[tail];
            float pn = pi - lr * ((mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps) + wd * pi);
            p[tail] = pn;
            if (bf_w != nullptr) bf_w[tail] = __float2bfloat16_rn(pn);
        }
    } else {
        for (int i = base + tid; i < end; i += 256) {
            float gi = g[i] * gscale;
            float mi = beta1 * m[i] + ob1 * gi, vi = beta2 * v[i] + ob2 * gi * gi;
            m[i] = mi; v[i] = vi;
            float pi = p[i];
            float pn = pi - lr * ((mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps) + wd * pi);
            p[i] = pn;
            if (bf_w != nullptr) bf_w[i] = __float2bfloat16_rn(pn);
        }
    }
}

template <bool G_BF16, bool M_BF16>
__global__ void k_muon_nesterov_norm_batched_vec_ex(
    const void* const* __restrict__ g_ptrs, void* const* __restrict__ m_ptrs,
    float* __restrict__ x_all, float* __restrict__ norm_sq_arr, int n, float beta1,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm)
{
    int b = blockIdx.y;
    const void* g_raw = g_ptrs[b]; void* m_raw = m_ptrs[b]; float* x = x_all + (size_t)b * n;
    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    const float ob1 = 1.0f - beta1;
    float acc = 0.0f;
    uintptr_t g_mask = G_BF16 ? 7ULL : 15ULL;
    uintptr_t m_mask = M_BF16 ? 7ULL : 15ULL;
    if ((n & 3) == 0 && (((uintptr_t)g_raw & g_mask) == 0) && (((uintptr_t)m_raw & m_mask) == 0) && (((uintptr_t)x & 15ULL) == 0)) {
        int n4 = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(x);
        for (int i4 = blockIdx.x * blockDim.x + threadIdx.x; i4 < n4; i4 += gridDim.x * blockDim.x) {
            float4 gv, mv, xv;
            if constexpr (G_BF16) {
                uint2 u = reinterpret_cast<const uint2*>(g_raw)[i4];
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                gv = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                gv = reinterpret_cast<const float4*>(g_raw)[i4];
            }
            if constexpr (M_BF16) {
                uint2 u = reinterpret_cast<const uint2*>(m_raw)[i4];
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                mv = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                mv = reinterpret_cast<const float4*>(m_raw)[i4];
            }
            #define MN(L) do { float gi = gv.L * gscale; float mi = beta1 * mv.L + ob1 * gi; \
                mv.L = mi; float xi = beta1 * mi + ob1 * gi; xv.L = xi; acc += xi * xi; } while (0)
            MN(x); MN(y); MN(z); MN(w);
            #undef MN
            if constexpr (M_BF16) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(mv.x, mv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(mv.z, mv.w);
                reinterpret_cast<uint2*>(m_raw)[i4] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            } else {
                reinterpret_cast<float4*>(m_raw)[i4] = mv;
            }
            x4[i4] = xv;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            float gi = (G_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_raw)[i]) : reinterpret_cast<const float*>(g_raw)[i]) * gscale;
            float mp = M_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(m_raw)[i]) : reinterpret_cast<const float*>(m_raw)[i];
            float mi = beta1 * mp + ob1 * gi;
            if constexpr (M_BF16) reinterpret_cast<__nv_bfloat16*>(m_raw)[i] = __float2bfloat16_rn(mi);
            else reinterpret_cast<float*>(m_raw)[i] = mi;
            float xi = beta1 * mi + ob1 * gi; x[i] = xi; acc += xi * xi;
        }
    }
    float sum = block_reduce_sum(acc);
    if (threadIdx.x == 0) norm_sq_arr[b * 64 + blockIdx.x] = sum;
}

__global__ void k_reduce_muon_partials_det(
    const float* __restrict__ partials_arr, float* __restrict__ norm_sq_arr, int count, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    float s = 0.0f;
    const float* row = partials_arr + (size_t)b * 64;
    for (int j = 0; j < nb; ++j) s += row[j];
    norm_sq_arr[b] = s;
}

__global__ void k_scale_to_bf16_batched_vec(
    const float* __restrict__ x_all, __nv_bfloat16* __restrict__ x_bf_all,
    const float* __restrict__ norm_sq_arr, int n)
{
    int b = blockIdx.y;
    float inv = rsqrtf(norm_sq_arr[b] + 1e-14f);
    const float* xb = x_all + (size_t)b * n;
    __nv_bfloat16* xbf = x_bf_all + (size_t)b * n;
    if ((n & 3) == 0 && (((uintptr_t)xb & 15ULL) == 0) && (((uintptr_t)xbf & 7ULL) == 0)) {
        int i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 < (n >> 2)) {
            float4 v = reinterpret_cast<const float4*>(xb)[i4];
            __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x * inv, v.y * inv);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z * inv, v.w * inv);
            uint2 out = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            reinterpret_cast<uint2*>(xbf)[i4] = out;
        }
    } else {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) xbf[i] = __float2bfloat16_rn(xb[i] * inv);
    }
}

__global__ void k_normuon_apply_bf16_batched_vec(
    float* const* __restrict__ p_ptrs, const __nv_bfloat16* __restrict__ x_bf_all,
    float* const* __restrict__ v_ptrs, __nv_bfloat16* const* __restrict__ bf16_w_ptrs,
    int rows, int cols, float lr_eff, float beta2, float wd, float bc2)
{
    int r = blockIdx.x, b = blockIdx.y;
    if (r >= rows) return;
    size_t roff = (size_t)r * cols;
    float* p = p_ptrs[b] + roff;
    const __nv_bfloat16* x = x_bf_all + (size_t)b * rows * cols + roff;
    float* v_row = v_ptrs[b];
    __nv_bfloat16* bf_w = (bf16_w_ptrs && bf16_w_ptrs[b]) ? (bf16_w_ptrs[b] + roff) : nullptr;
    bool vec4 = ((cols & 3) == 0) && (((uintptr_t)p & 15ULL) == 0) && (((uintptr_t)x & 7ULL) == 0)
             && (bf_w == nullptr || (((uintptr_t)bf_w & 7ULL) == 0));

    float ss = 0.0f;
    if (vec4) {
        int cols4 = cols >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x);
        for (int c4 = threadIdx.x; c4 < cols4; c4 += blockDim.x) {
            uint2 u = x4[c4];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            ss += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) { float v = __bfloat162float(x[c]); ss += v * v; }
    }
    float row_ss = block_reduce_sum(ss);
    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        float vr = beta2 * v_row[r] + (1.0f - beta2) * (row_ss / (float)cols);
        v_row[r] = vr;
        s_scale = fminf(fmaxf(rsqrtf((float)cols) / sqrtf(fmaxf(vr / bc2, 1e-12f)), 0.25f), 4.0f);
    }
    __syncthreads();
    float sc = s_scale, decay = 1.0f - lr_eff * wd;
    if (vec4) {
        int cols4 = cols >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x);
        float4* p4 = reinterpret_cast<float4*>(p);
        uint2* w4 = bf_w ? reinterpret_cast<uint2*>(bf_w) : nullptr;
        for (int c4 = threadIdx.x; c4 < cols4; c4 += blockDim.x) {
            uint2 u = x4[c4];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float4 pv = p4[c4];
            pv.x = pv.x * decay - lr_eff * (f01.x * sc);
            pv.y = pv.y * decay - lr_eff * (f01.y * sc);
            pv.z = pv.z * decay - lr_eff * (f23.x * sc);
            pv.w = pv.w * decay - lr_eff * (f23.y * sc);
            p4[c4] = pv;
            if (w4) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(pv.x, pv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(pv.z, pv.w);
                w4[c4] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            }
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            float pn = p[c] * decay - lr_eff * (__bfloat162float(x[c]) * sc);
            p[c] = pn;
            if (bf_w) bf_w[c] = __float2bfloat16_rn(pn);
        }
    }
}

__global__ void k_normuon_small_rows_batched_ex(
    float* const* __restrict__ p_ptrs, const void* const* __restrict__ g_ptrs,
    void* const* __restrict__ m_ptrs, float* const* __restrict__ v_ptrs,
    __nv_bfloat16* const* __restrict__ bf16_w_ptrs,
    int rows, int cols, float lr_eff, float beta1, float beta2, float wd, float bc2,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm,
    int g_is_bf16, int m_is_bf16)
{
    int b = blockIdx.x, tid = threadIdx.x, n = rows * cols;
    float* p = p_ptrs[b]; const void* g_raw = g_ptrs[b]; void* m_raw = m_ptrs[b]; float* v_row = v_ptrs[b];
    __nv_bfloat16* bf_w = bf16_w_ptrs ? bf16_w_ptrs[b] : nullptr;
    __shared__ float s_X[8192], s_A[256], s_B[256], s_rscale[16], s_inv_n;

    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    float sq = 0.0f;
    for (int idx = tid; idx < n; idx += 256) {
        float gi = (g_is_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_raw)[idx]) : reinterpret_cast<const float*>(g_raw)[idx]) * gscale;
        float mp = m_is_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(m_raw)[idx]) : reinterpret_cast<const float*>(m_raw)[idx];
        float mi = beta1 * mp + (1.0f - beta1) * gi;
        if (m_is_bf16) reinterpret_cast<__nv_bfloat16*>(m_raw)[idx] = __float2bfloat16_rn(mi);
        else reinterpret_cast<float*>(m_raw)[idx] = mi;
        float ui = beta1 * mi + (1.0f - beta1) * gi; s_X[idx] = ui; sq += ui * ui;
    }
    float tot_sq = block_reduce_sum(sq);
    if (tid == 0) s_inv_n = 1.0f / (sqrtf(tot_sq) + 1e-7f);
    __syncthreads();
    for (int idx = tid; idx < n; idx += 256) s_X[idx] *= s_inv_n;
    __syncthreads();

    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;
    int rr = rows * rows;
    for (int it = 0; it < 5; ++it) {
        if (tid < rr) {
            int r = tid / rows, c = tid % rows; float acc = 0.0f;
            for (int k = 0; k < cols; ++k) acc += s_X[r * cols + k] * s_X[c * cols + k];
            s_A[tid] = acc;
        }
        __syncthreads();
        if (tid < rr) {
            int r = tid / rows, c = tid % rows; float a2 = 0.0f;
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
        for (int c = 0; c < cols; ++c) acc += s_X[tid * cols + c] * s_X[tid * cols + c];
        float vr = beta2 * v_row[tid] + (1.0f - beta2) * (acc / (float)cols);
        v_row[tid] = vr;
        s_rscale[tid] = fminf(fmaxf(rsqrtf((float)cols) / sqrtf(fmaxf(vr / bc2, 1e-12f)), 0.25f), 4.0f);
    }
    __syncthreads();
    float wd_mult = 1.0f - lr_eff * wd;
    for (int idx = tid; idx < n; idx += 256) {
        float pn = p[idx] * wd_mult - lr_eff * (s_X[idx] * s_rscale[idx / cols]);
        p[idx] = pn;
        if (bf_w) bf_w[idx] = __float2bfloat16_rn(pn);
    }
}

__global__ void k_muon_nesterov_norm_clipped_f32(
    const float* __restrict__ g, float* __restrict__ m, float* __restrict__ u,
    float* __restrict__ out_u_sq_dev, int n, float beta1,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm)
{
    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float gi = g[i] * gscale, mi = beta1 * m[i] + (1.0f - beta1) * gi;
        m[i] = mi; float ui = beta1 * mi + (1.0f - beta1) * gi; u[i] = ui; acc += ui * ui;
    }
    float bsum = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(out_u_sq_dev, bsum);
}

static inline void muon_bf16_bmm(
    cublasOperation_t opA, cublasOperation_t opB, int m, int n, int k,
    const __nv_bfloat16* A, int lda, long long sA, const __nv_bfloat16* B, int ldb, long long sB,
    __nv_bfloat16* C, int ldc, long long sC, int count)
{
    const float one = 1.0f, zero = 0.0f;
    if (count == 1) {
        cublasGemmEx(get_cublas(), opA, opB, m, n, k, &one, A, CUDA_R_16BF, lda,
                     B, CUDA_R_16BF, ldb, &zero, C, CUDA_R_16BF, ldc,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        cublasGemmStridedBatchedEx(get_cublas(), opA, opB, m, n, k, &one,
                                   A, CUDA_R_16BF, lda, sA, B, CUDA_R_16BF, ldb, sB, &zero,
                                   C, CUDA_R_16BF, ldc, sC, count,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

