#pragma once
#include "00/common.cuh"

extern "C" {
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

} // extern "C"
