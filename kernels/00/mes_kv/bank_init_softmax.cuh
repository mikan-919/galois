#pragma once
#include "00/common.cuh"

extern "C" {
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


} // extern "C"
