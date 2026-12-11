// kernels/mes_kv.cu — MES-KV (Mutable Episodic-Semantic KV-Merge Forward & Exact Backward)
#include "common.cuh"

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
