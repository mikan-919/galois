// =============================================================================
// kernels/flagship_stream.cu — Zero-PCIe GPU-Resident O(1) Streaming Kernels
// for Project Galois Unified Flagship (`ICENet v2 x MES-MoE`).
// =============================================================================

#include "common.cuh"

static __device__ __forceinline__ float bf16_round_dev(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

static __device__ __forceinline__ float fs_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

static __device__ __forceinline__ float fs_warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

// -----------------------------------------------------------------------------
// 1. Linear Lerp / Accumulate: dst[i] = alpha * dst[i] + beta * src[row_off + i]
// -----------------------------------------------------------------------------
__global__ void k_flagship_axpby_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float alpha,
    float beta,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = alpha * dst[i] + beta * src[i];
    }
}

// -----------------------------------------------------------------------------
// 2. Dechunk 4-Slot + ChunkPos + VecScaleAdd Prep (supports 1..16 rows!)
//    x_dec[r, i] = x_enc[r, i] + coarse_scale[i] * dechunk_slots[min(pos, ks-1)*dl + i]
//                  + chunk_pos_emb[pos*dl + i]
// -----------------------------------------------------------------------------
struct PosPack16 {
    int pos[16];
};

__global__ void k_flagship_dechunk_pos_prep_f32(
    const float* __restrict__ x_enc,
    const float* __restrict__ dechunk_slots,
    const float* __restrict__ coarse_scale,
    const float* __restrict__ chunk_pos_emb,
    float* __restrict__ x_dec_out,
    PosPack16 pack,
    int rows,
    int dl,
    int ks)
{
    int r = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && i < dl) {
        int cpos = pack.pos[r];
        int sub_s = (cpos < ks - 1) ? cpos : (ks - 1);
        float c_val = dechunk_slots[sub_s * dl + i];
        float p_val = chunk_pos_emb[cpos * dl + i];
        x_dec_out[r * dl + i] = x_enc[r * dl + i] + coarse_scale[i] * c_val + p_val;
    }
}

// -----------------------------------------------------------------------------
// 3. Fused LocalBlock Canon-4 + Key-Shift + RoPE + Rollback-Safe Ring Write
//    `canon_ring` & `prev_qn_ring` hold 16 history slots indexed by `p & 15`,
//    `k_ring` & `v_ring` hold `ring_cap = swa_win + 16` slots indexed by `p % ring_cap`.
//    Iterates r = 0..rows inside 1 threadblock so multi-byte speculative verification
//    sees exact sequential dependencies with zero inter-block sync and zero-copy rollback!
// -----------------------------------------------------------------------------
__global__ void k_flagship_local_prep_ring_f32(
    const float* __restrict__ h1,
    const float* __restrict__ canon_w,
    const float* __restrict__ q_n,
    const float* __restrict__ k_n,
    const float* __restrict__ v_in,
    const float* __restrict__ ks_logit,
    float* __restrict__ canon_ring,
    float* __restrict__ prev_qn_ring,
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    float* __restrict__ c4_out,
    float* __restrict__ q_rope_out,
    int start_pos,
    int rows,
    int dim,
    int n_heads,
    int head_dim,
    int ring_cap)
{
    int tid = threadIdx.x;
    int half_dim = dim >> 1;
    int half_hd = head_dim >> 1;

    for (int r = 0; r < rows; ++r) {
        int p = start_pos + r;
        int row_off = r * dim;

        // A. Canon-4 causal depthwise FIR filter using p-1, p-2, p-3
        for (int i = tid; i < dim; i += blockDim.x) {
            float h0  = h1[row_off + i];
            float hm1 = (p >= 1) ? canon_ring[((p - 1) & 15) * dim + i] : 0.0f;
            float hm2 = (p >= 2) ? canon_ring[((p - 2) & 15) * dim + i] : 0.0f;
            float hm3 = (p >= 3) ? canon_ring[((p - 3) & 15) * dim + i] : 0.0f;
            c4_out[row_off + i] = canon_w[i] * h0
                                + canon_w[dim + i] * hm1
                                + canon_w[2 * dim + i] * hm2
                                + canon_w[3 * dim + i] * hm3;
        }
        __syncthreads();

        for (int i = tid; i < dim; i += blockDim.x) {
            canon_ring[(p & 15) * dim + i] = h1[row_off + i];
        }

        // B. Key-Shift (using p-1 prev_qn) + Interleaved RoPE + Ring KV Write
        int rslot_base = (p % ring_cap) * dim;
        for (int pair_idx = tid; pair_idx < half_dim; pair_idx += blockDim.x) {
            int c0_idx = 2 * pair_idx;
            int h = c0_idx / head_dim;
            int pair_in_h = pair_idx % half_hd;

            float q0 = q_n[row_off + c0_idx];
            float q1 = q_n[row_off + c0_idx + 1];
            float k0 = k_n[row_off + c0_idx];
            float k1 = k_n[row_off + c0_idx + 1];

            if (p > 0) {
                float shift_bias = (h < (n_heads >> 1)) ? -4.0f : -0.5f;
                float s = 1.0f / (1.0f + expf(-(ks_logit[r * n_heads + h] + shift_bias)));
                float theta = 1.5707963267948966f * s;
                float cs_k = cosf(theta);
                float sn_k = sinf(theta);
                int prev_base = ((p - 1) & 15) * dim + c0_idx;
                k0 = cs_k * k0 + sn_k * prev_qn_ring[prev_base];
                k1 = cs_k * k1 + sn_k * prev_qn_ring[prev_base + 1];
            }

            float inv_freq = powf(10000.0f, -2.0f * (float)pair_in_h / (float)head_dim);
            float ang = (float)p * inv_freq;
            float sn = sinf(ang);
            float cs = cosf(ang);

            q_rope_out[row_off + c0_idx]     = q0 * cs - q1 * sn;
            q_rope_out[row_off + c0_idx + 1] = q0 * sn + q1 * cs;

            k_ring[rslot_base + c0_idx]     = k0 * cs - k1 * sn;
            k_ring[rslot_base + c0_idx + 1] = k0 * sn + k1 * cs;
            v_ring[rslot_base + c0_idx]     = v_in[row_off + c0_idx];
            v_ring[rslot_base + c0_idx + 1] = v_in[row_off + c0_idx + 1];
        }
        __syncthreads();

        for (int i = tid; i < dim; i += blockDim.x) {
            prev_qn_ring[(p & 15) * dim + i] = q_n[row_off + i];
        }
        __syncthreads();
    }
}

// -----------------------------------------------------------------------------
// 4. Fused Trunk SWA RoPE (optional) + Ring KV Write (1 row at `m_pos`)
// -----------------------------------------------------------------------------
__global__ void k_flagship_trunk_ring_write_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ q_out,
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    int m_pos,
    int dim,
    int head_dim,
    int ring_cap,
    int use_rope)
{
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = dim >> 1;
    if (pair_idx >= half_dim) return;

    int c0 = 2 * pair_idx;
    int rslot = (m_pos % ring_cap) * dim + c0;

    float q0 = q_in[c0];
    float q1 = q_in[c0 + 1];
    float k0 = k_in[c0];
    float k1 = k_in[c0 + 1];

    if (use_rope) {
        int half_hd = head_dim >> 1;
        int pair_in_h = pair_idx % half_hd;
        float inv_freq = powf(10000.0f, -2.0f * (float)pair_in_h / (float)head_dim);
        float ang = (float)m_pos * inv_freq;
        float sn = sinf(ang);
        float cs = cosf(ang);
        q_out[c0]     = q0 * cs - q1 * sn;
        q_out[c0 + 1] = q0 * sn + q1 * cs;
        k_ring[rslot]     = k0 * cs - k1 * sn;
        k_ring[rslot + 1] = k0 * sn + k1 * cs;
    } else {
        q_out[c0]     = q0;
        q_out[c0 + 1] = q1;
        k_ring[rslot]     = k0;
        k_ring[rslot + 1] = k1;
    }
    v_ring[rslot]     = v_in[c0];
    v_ring[rslot + 1] = v_in[c0 + 1];
}

// -----------------------------------------------------------------------------
// 5. Causal Ring-Buffer SDPA (1..16 query rows, exact FP32 softmax + LSE)
//    grid = (n_heads, rows), block = 128 (4 warps)
//    Attends over positions [max(0, p + 1 - swa_win) ..= p] stored at `pos % ring_cap`.
// -----------------------------------------------------------------------------
__global__ void k_flagship_ring_sdpa_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_ring,
    const float* __restrict__ v_ring,
    float* __restrict__ out,
    float* __restrict__ lse_out,
    int start_pos,
    int n_heads,
    int head_dim,
    int swa_win,
    int ring_cap)
{
    int h = blockIdx.x;
    int r = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int dim = n_heads * head_dim;

    int p = start_pos + r;
    int act_len = (p + 1 < swa_win) ? (p + 1) : swa_win;
    int oldest = p + 1 - act_len;
    float scale = rsqrtf((float)head_dim);

    __shared__ float s_q[128];
    __shared__ float s_scores[512];
    __shared__ float s_warp[4];
    __shared__ float s_mx;
    __shared__ float s_sum;

    const float* qh = q + (r * n_heads + h) * head_dim;
    for (int j = tid; j < head_dim; j += blockDim.x) {
        s_q[j] = qh[j] * scale;
    }
    __syncthreads();

    // Pass 1: 1 warp per key position `s` (`wid = 0..3`, `s = wid, wid+4, ...`)
    float local_mx = -1e30f;
    for (int s = wid; s < act_len; s += 4) {
        int slot = (oldest + s) % ring_cap;
        const float* kh = k_ring + slot * dim + h * head_dim;
        float dot = 0.0f;
        for (int j = lane; j < head_dim; j += 32) {
            dot += s_q[j] * kh[j];
        }
        dot = fs_warp_sum(dot);
        if (lane == 0) {
            s_scores[s] = dot;
            local_mx = fmaxf(local_mx, dot);
        }
    }
    __syncthreads();

    if (lane == 0) s_warp[wid] = local_mx;
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3]));
        s_mx = m;
    }
    __syncthreads();

    // Pass 2: exp(score - mx) & sum
    float mx = s_mx;
    float local_sum = 0.0f;
    for (int s = tid; s < act_len; s += blockDim.x) {
        float e = expf(s_scores[s] - mx);
        s_scores[s] = e;
        local_sum += e;
    }
    local_sum = fs_warp_sum(local_sum);
    if (lane == 0) s_warp[wid] = local_sum;
    __syncthreads();
    if (tid == 0) {
        float sm = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        s_sum = sm;
        if (lse_out != nullptr) {
            lse_out[r * n_heads + h] = mx + logf(fmaxf(sm, 1e-30f));
        }
    }
    __syncthreads();

    // Pass 3: weighted value sum across `j in 0..head_dim`
    float inv_sum = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
    float* oh = out + (r * n_heads + h) * head_dim;
    for (int j = tid; j < head_dim; j += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < act_len; ++s) {
            int slot = (oldest + s) % ring_cap;
            acc += s_scores[s] * v_ring[slot * dim + h * head_dim + j];
        }
        oh[j] = acc * inv_sum;
    }
}

// -----------------------------------------------------------------------------
// 6. GPU-Resident MES-KV Bank Query + Pending Append + Every-`chunk_kv` Commit
//    grid = h_kv, block = 64 (1 thread per head_dim j in 0..hd_kv, hd_kv <= 64)
//    Supports elastic `cap_kv` up to 1024 slots with zero dynamic allocations!
// -----------------------------------------------------------------------------
__global__ void k_flagship_mes_bank_step_f32(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v_pre,
    const float* __restrict__ beta_routed,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bk16,
    float* __restrict__ bv16,
    float* __restrict__ bmass,
    float* __restrict__ butil,
    float* __restrict__ udelta,
    int*   __restrict__ bpos,
    int*   __restrict__ act_arr,
    float* __restrict__ pend_k,
    float* __restrict__ pend_v,
    float* __restrict__ pend_beta,
    float* __restrict__ o_lm_out,
    float* __restrict__ lse_lm_out,
    int m_pos,
    int h_kv,
    int hd_kv,
    int chunk_kv,
    int cap_kv,
    float tau_kv)
{
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..63
    int lane = tid & 31;
    int wid = tid >> 5;    // 0 or 1

    __shared__ float s_wred[2];
    __shared__ float s_vals[1024];
    __shared__ float s_sbn[1024];
    __shared__ float s_scalar[4];
    __shared__ int   s_int[4];

    int chunk_idx = m_pos / chunk_kv;
    int m_cap = chunk_idx * chunk_kv;
    if (m_cap > cap_kv) m_cap = cap_kv;

    float* bk_h     = bk     + (size_t)h * cap_kv * hd_kv;
    float* bv_h     = bv     + (size_t)h * cap_kv * hd_kv;
    float* bk16_h   = bk16   + (size_t)h * cap_kv * hd_kv;
    float* bv16_h   = bv16   + (size_t)h * cap_kv * hd_kv;
    float* bmass_h  = bmass  + (size_t)h * cap_kv;
    float* butil_h  = butil  + (size_t)h * cap_kv;
    float* udelta_h = udelta + (size_t)h * cap_kv;
    int*   bpos_h   = bpos   + (size_t)h * cap_kv;
    int    act      = act_arr[h];

    const float* qh = q_norm + h * hd_kv;
    const float* kh = k_norm + h * hd_kv;
    const float* vh = v_pre  + h * hd_kv;
    float* out_h    = o_lm_out + h * hd_kv;

    // --- Part A: Bank Query ---
    if (chunk_idx == 0 || m_cap == 0 || act == 0) {
        if (tid < hd_kv) out_h[tid] = 0.0f;
        if (tid == 0) lse_lm_out[h] = -1e30f;
    } else {
        float scale = rsqrtf((float)hd_kv);
        float q16 = (tid < hd_kv) ? bf16_round_dev(qh[tid] * scale) : 0.0f;
        float rec_slope = (h < (h_kv >> 1)) ? 0.0f : 0.08f;

        for (int m = 0; m < m_cap; ++m) {
            if (bmass_h[m] > 0.0f) {
                float prod = (tid < hd_kv) ? (q16 * bk16_h[m * hd_kv + tid]) : 0.0f;
                float wsum = fs_warp_sum(prod);
                if (lane == 0) s_wred[wid] = wsum;
                __syncthreads();
                if (tid == 0) {
                    float dot = s_wred[0] + s_wred[1];
                    float s_bf16 = bf16_round_dev(dot);
                    int bp = bpos_h[m];
                    float age = (m_pos > bp) ? (float)(m_pos - bp) : 0.0f;
                    s_vals[m] = s_bf16 - rec_slope * logf(1.0f + age);
                }
                __syncthreads();
            } else {
                if (tid == 0) s_vals[m] = -1e30f;
                __syncthreads();
            }
        }

        if (tid == 0) {
            float mx = -1e30f;
            for (int m = 0; m < m_cap; ++m) {
                if (s_vals[m] > mx) mx = s_vals[m];
            }
            s_scalar[0] = mx;
        }
        __syncthreads();

        float mx = s_scalar[0];
        if (mx < -1e20f) {
            if (tid < hd_kv) out_h[tid] = 0.0f;
            if (tid == 0) lse_lm_out[h] = -1e30f;
        } else {
            if (tid == 0) {
                float gsum = 0.0f;
                for (int m = 0; m < m_cap; ++m) {
                    if (s_vals[m] > -1e20f) {
                        float e = expf(s_vals[m] - mx);
                        s_vals[m] = e;
                        gsum += e;
                    } else {
                        s_vals[m] = 0.0f;
                    }
                }
                s_scalar[1] = gsum;
                lse_lm_out[h] = mx + logf(fmaxf(gsum, 1e-30f));
            }
            __syncthreads();

            float gsum = s_scalar[1];
            float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
            float acc_out = 0.0f;
            for (int m = 0; m < m_cap; ++m) {
                float p = s_vals[m] * inv;
                if (tid == 0 && p > 1e-4f) {
                    udelta_h[m] += p;
                }
                float p16 = bf16_round_dev(p);
                if (p16 > 0.0f && tid < hd_kv) {
                    acc_out += p16 * bv16_h[m * hd_kv + tid];
                }
            }
            if (tid < hd_kv) out_h[tid] = acc_out;
        }
    }
    __syncthreads();

    // --- Part B: Append Pending Chunk Buffer ---
    int pslot = m_pos % chunk_kv;
    float* pk_h = pend_k    + (size_t)h * chunk_kv * hd_kv;
    float* pv_h = pend_v    + (size_t)h * chunk_kv * hd_kv;
    float* pb_h = pend_beta + (size_t)h * chunk_kv;
    if (tid < hd_kv) {
        pk_h[pslot * hd_kv + tid] = kh[tid];
        pv_h[pslot * hd_kv + tid] = vh[tid];
    }
    if (tid == 0) {
        pb_h[pslot] = beta_routed[h];
    }
    __syncthreads();

    // --- Part C: Every-`chunk_kv` Slot Bank Commit ---
    if ((m_pos + 1) % chunk_kv == 0) {
        int t_start = chunk_idx * chunk_kv;
        float inv_cs = 1.0f / (float)chunk_kv;

        for (int m = 0; m < act; ++m) {
            float bkv = (tid < hd_kv) ? bk_h[m * hd_kv + tid] : 0.0f;
            float n2w = fs_warp_sum(bkv * bkv);
            if (lane == 0) s_wred[wid] = n2w;
            __syncthreads();
            if (tid == 0) {
                butil_h[m] = 0.92f * butil_h[m] + udelta_h[m] * inv_cs;
                udelta_h[m] = 0.0f;
                s_sbn[m] = rsqrtf(s_wred[0] + s_wred[1] + 1e-12f);
            }
            __syncthreads();
        }

        for (int i = 0; i < chunk_kv; ++i) {
            int t_cur = t_start + i;
            float kt = (tid < hd_kv) ? pk_h[i * hd_kv + tid] : 0.0f;
            float vt = (tid < hd_kv) ? pv_h[i * hd_kv + tid] : 0.0f;

            float kn2w = fs_warp_sum(kt * kt);
            if (lane == 0) s_wred[wid] = kn2w;
            __syncthreads();
            if (tid == 0) {
                s_scalar[0] = rsqrtf(s_wred[0] + s_wred[1] + 1e-12f); // inv_nk
            }
            __syncthreads();

            for (int m = 0; m < act; ++m) {
                float dw = fs_warp_sum(kt * ((tid < hd_kv) ? bk_h[m * hd_kv + tid] : 0.0f));
                if (lane == 0) s_wred[wid] = dw;
                __syncthreads();
                if (tid == 0) {
                    s_vals[m] = (s_wred[0] + s_wred[1]) * s_sbn[m];
                }
                __syncthreads();
            }

            if (tid == 0) {
                float best_raw = -1e30f;
                int m_best = 0;
                for (int m = 0; m < act; ++m) {
                    if (s_vals[m] > best_raw) {
                        best_raw = s_vals[m];
                        m_best = m;
                    }
                }
                float sim_best = (act > 0) ? (best_raw * s_scalar[0]) : -2.0f;
                float beta = 1.0f / (1.0f + expf(-pb_h[i]));

                int chosen_m = -1;
                int is_new = 0;
                if (act > 0 && sim_best >= tau_kv) {
                    chosen_m = m_best;
                    is_new = 0;
                } else if (act < cap_kv) {
                    chosen_m = act;
                    act += 1;
                    is_new = 1;
                } else {
                    int ev = 0;
                    float min_u = butil_h[0];
                    int min_p = bpos_h[0];
                    for (int m = 1; m < cap_kv; ++m) {
                        float u = butil_h[m];
                        if (u < min_u - 1e-6f || (fabsf(u - min_u) <= 1e-6f && bpos_h[m] < min_p)) {
                            min_u = u;
                            min_p = bpos_h[m];
                            ev = m;
                        }
                    }
                    float new_u = 0.10f + 0.40f * beta;
                    if (new_u >= min_u) {
                        chosen_m = ev;
                        is_new = 1;
                    }
                }

                float alpha = 0.0f;
                if (chosen_m >= 0) {
                    if (is_new) {
                        alpha = beta;
                        bmass_h[chosen_m] = beta;
                        butil_h[chosen_m] = 0.10f + 0.40f * beta;
                    } else {
                        float tau_soft = tau_kv - 0.15f;
                        float g_sim = 1.0f / (1.0f + expf(-8.0f * (sim_best - tau_soft)));
                        alpha = beta * g_sim;
                        bmass_h[chosen_m] = (1.0f - alpha) * bmass_h[chosen_m] + alpha * beta;
                        butil_h[chosen_m] += 0.10f * alpha;
                    }
                    bpos_h[chosen_m] = t_cur;
                }
                s_int[0] = chosen_m;
                s_int[1] = is_new;
                s_int[2] = act;
                s_scalar[1] = beta;
                s_scalar[2] = alpha;
            }
            __syncthreads();

            int chosen_m = s_int[0];
            act = s_int[2];
            if (chosen_m >= 0) {
                int is_new = s_int[1];
                float beta = s_scalar[1];
                float alpha = s_scalar[2];
                float nk = 0.0f;
                if (tid < hd_kv) {
                    int off = chosen_m * hd_kv + tid;
                    float nv;
                    if (is_new) {
                        nk = kt;
                        nv = (2.0f * beta) * vt;
                    } else {
                        float oma = 1.0f - alpha;
                        nk = oma * bk_h[off] + alpha * kt;
                        nv = oma * bv_h[off] + alpha * vt;
                    }
                    bk_h[off]   = nk;
                    bv_h[off]   = nv;
                    bk16_h[off] = bf16_round_dev(nk);
                    bv16_h[off] = bf16_round_dev(nv);
                }
                float nn2w = fs_warp_sum(nk * nk);
                if (lane == 0) s_wred[wid] = nn2w;
                __syncthreads();
                if (tid == 0) {
                    s_sbn[chosen_m] = rsqrtf(s_wred[0] + s_wred[1] + 1e-12f);
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            act_arr[h] = act;
        }
    }
}

// -----------------------------------------------------------------------------
// 7. Fused QAKS-R1Only Rotation + 16x16x16 Householder-Delta DTPR-H Single Step
//    grid = h_tpr, block = 256 (tid = fm * 16 + a, fm in 0..16, a in 0..16)
// -----------------------------------------------------------------------------
__global__ void k_flagship_qaks_tpr_step_f32(
    const float* __restrict__ r1_in,
    const float* __restrict__ r2_in,
    const float* __restrict__ q1_in,
    const float* __restrict__ q2_in,
    const float* __restrict__ f_in,
    const float* __restrict__ gam_in,
    const float* __restrict__ bet_in,
    const float* __restrict__ gv_qaks,
    float* __restrict__ prev_q1,
    float* __restrict__ tpr_s,
    float* __restrict__ y_tpr_out,
    int m_pos)
{
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int fm = tid >> 4;     // 0..15
    int a  = tid & 15;     // 0..15

    __shared__ float s_r1[16];
    __shared__ float s_r2[16];
    __shared__ float s_q1[16];
    __shared__ float s_q2[16];
    __shared__ float s_f[16];
    __shared__ float s_meta[3]; // gam, bet, q_self

    if (tid < 16) {
        int off = h * 16 + tid;
        float r1v = r1_in[off];
        float q1v = q1_in[off];
        float pq1 = prev_q1[off];

        float u = r1v;
        if (m_pos > 0) {
            float g = gv_qaks[2 * h];
            float v = gv_qaks[2 * h + 1];
            float silu = g / (1.0f + expf(-g));
            float theta = 1.5707963267948966f * tanhf(silu * (1.0f + v));
            u = cosf(theta) * r1v + sinf(theta) * pq1;
        }
        // Normalize u across 16 lanes of half-warp 0
        float n2 = 1e-12f + u * u;
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            n2 += __shfl_xor_sync(0x0000ffffu, n2, mask);
        }
        float r1_rot = u * rsqrtf(n2);
        s_r1[tid] = r1_rot;
        s_r2[tid] = r2_in[off];
        s_q1[tid] = q1v;
        s_q2[tid] = q2_in[off];
        s_f[tid]  = f_in[off];
        prev_q1[off] = q1v;

        float d1 = r1_rot * q1v;
        float d2 = s_r2[tid] * s_q2[tid];
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            d1 += __shfl_xor_sync(0x0000ffffu, d1, mask);
            d2 += __shfl_xor_sync(0x0000ffffu, d2, mask);
        }
        if (tid == 0) {
            s_meta[0] = gam_in[h];
            s_meta[1] = bet_in[h];
            s_meta[2] = d1 * d2;
        }
    }
    __syncthreads();

    float gam    = s_meta[0];
    float bet    = s_meta[1];
    float q_self = s_meta[2];

    float* s_row = tpr_s + (size_t)h * 4096 + fm * 256 + a * 16;
    float reg_s[16];
    float sr2 = 0.0f;
    float sq2 = 0.0f;
    #pragma unroll
    for (int bb = 0; bb < 16; ++bb) {
        float sv = s_row[bb];
        reg_s[bb] = sv;
        sr2 += sv * s_r2[bb];
        sq2 += sv * s_q2[bb];
    }

    float p_part = sr2 * s_r1[a];
    float h_part = sq2 * s_q1[a];
    // Reduce across the 16 `a` lanes belonging to the same `fm` (half-warp!)
    #pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
        p_part += __shfl_xor_sync(0xffffffffu, p_part, mask);
        h_part += __shfl_xor_sync(0xffffffffu, h_part, mask);
    }

    float u_m = bet * (s_f[fm] - gam * p_part);
    if (a == 0) {
        y_tpr_out[h * 16 + fm] = gam * h_part + q_self * u_m;
    }

    float ur1 = u_m * s_r1[a];
    #pragma unroll
    for (int bb = 0; bb < 16; ++bb) {
        s_row[bb] = gam * reg_s[bb] + ur1 * s_r2[bb];
    }
}

extern "C" {

void galois_cuda_flagship_axpby_f32(float* dst, const float* src, float alpha, float beta, int n) {
    if (n <= 0) return;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    k_flagship_axpby_f32<<<blocks, threads>>>(dst, src, alpha, beta, n);
}

void galois_cuda_flagship_dechunk_pos_prep_f32(
    const float* x_enc,
    const float* dechunk_slots,
    const float* coarse_scale,
    const float* chunk_pos_emb,
    float* x_dec_out,
    const int* pos_host,
    int rows,
    int dl,
    int ks)
{
    if (rows <= 0 || dl <= 0) return;
    PosPack16 pack;
    for (int r = 0; r < 16; ++r) {
        pack.pos[r] = (r < rows) ? pos_host[r] : 0;
    }
    int threads = 128;
    dim3 blocks((dl + threads - 1) / threads, rows);
    k_flagship_dechunk_pos_prep_f32<<<blocks, threads>>>(
        x_enc, dechunk_slots, coarse_scale, chunk_pos_emb, x_dec_out, pack, rows, dl, ks
    );
}

void galois_cuda_flagship_local_prep_ring_f32(
    const float* h1,
    const float* canon_w,
    const float* q_n,
    const float* k_n,
    const float* v_in,
    const float* ks_logit,
    float* canon_ring,
    float* prev_qn_ring,
    float* k_ring,
    float* v_ring,
    float* c4_out,
    float* q_rope_out,
    int start_pos,
    int rows,
    int dim,
    int n_heads,
    int head_dim,
    int ring_cap)
{
    if (rows <= 0) return;
    k_flagship_local_prep_ring_f32<<<1, 256>>>(
        h1, canon_w, q_n, k_n, v_in, ks_logit,
        canon_ring, prev_qn_ring, k_ring, v_ring,
        c4_out, q_rope_out,
        start_pos, rows, dim, n_heads, head_dim, ring_cap
    );
}

void galois_cuda_flagship_trunk_ring_write_f32(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    float* q_out,
    float* k_ring,
    float* v_ring,
    int m_pos,
    int dim,
    int head_dim,
    int ring_cap,
    int use_rope)
{
    int half_dim = dim >> 1;
    int threads = 256;
    int blocks = (half_dim + threads - 1) / threads;
    k_flagship_trunk_ring_write_f32<<<blocks, threads>>>(
        q_in, k_in, v_in, q_out, k_ring, v_ring, m_pos, dim, head_dim, ring_cap, use_rope
    );
}

void galois_cuda_flagship_ring_sdpa_f32(
    const float* q,
    const float* k_ring,
    const float* v_ring,
    float* out,
    float* lse_out,
    int start_pos,
    int rows,
    int n_heads,
    int head_dim,
    int swa_win,
    int ring_cap)
{
    if (rows <= 0 || n_heads <= 0) return;
    dim3 grid(n_heads, rows);
    k_flagship_ring_sdpa_f32<<<grid, 128>>>(
        q, k_ring, v_ring, out, lse_out, start_pos, n_heads, head_dim, swa_win, ring_cap
    );
}

void galois_cuda_flagship_mes_bank_step_f32(
    const float* q_norm,
    const float* k_norm,
    const float* v_pre,
    const float* beta_routed,
    float* bk,
    float* bv,
    float* bk16,
    float* bv16,
    float* bmass,
    float* butil,
    float* udelta,
    int* bpos,
    int* act_arr,
    float* pend_k,
    float* pend_v,
    float* pend_beta,
    float* o_lm_out,
    float* lse_lm_out,
    int m_pos,
    int h_kv,
    int hd_kv,
    int chunk_kv,
    int cap_kv,
    float tau_kv)
{
    k_flagship_mes_bank_step_f32<<<h_kv, 64>>>(
        q_norm, k_norm, v_pre, beta_routed,
        bk, bv, bk16, bv16, bmass, butil, udelta, bpos, act_arr,
        pend_k, pend_v, pend_beta, o_lm_out, lse_lm_out,
        m_pos, h_kv, hd_kv, chunk_kv, cap_kv, tau_kv
    );
}

void galois_cuda_flagship_qaks_tpr_step_f32(
    const float* r1_in,
    const float* r2_in,
    const float* q1_in,
    const float* q2_in,
    const float* f_in,
    const float* gam_in,
    const float* bet_in,
    const float* gv_qaks,
    float* prev_q1,
    float* tpr_s,
    float* y_tpr_out,
    int m_pos,
    int h_tpr)
{
    k_flagship_qaks_tpr_step_f32<<<h_tpr, 256>>>(
        r1_in, r2_in, q1_in, q2_in, f_in, gam_in, bet_in, gv_qaks,
        prev_q1, tpr_s, y_tpr_out, m_pos
    );
}

} // extern "C"
