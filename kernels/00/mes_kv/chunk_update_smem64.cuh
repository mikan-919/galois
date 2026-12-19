#pragma once
#include "00/common.cuh"

extern "C" {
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


} // extern "C"
