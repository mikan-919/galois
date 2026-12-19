#pragma once
#include "00/common.cuh"

extern "C" {
// =============================================================================
// 4c. MES-TPR v2: Zero-Softmax Polynomial Attention + Strictly Causal 3D Kronecker Merge
//   attn_mode: 0 = Softmax-1, 1 = Zero-Softmax ReLU^2 (eps=0.05), 2 = Zero-Softmax ReLU^3 (eps=0.05)
//   merge_tau: <= 1.0 enables 3D Kronecker Rank-1 merge when (r1·r1_c)(r2·r2_c) > merge_tau;
//              > 1.0 disables merging (pure FIFO bounded/unbounded bank).
// =============================================================================

__global__ void kron_bank_merge_fwd_kernel(
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ f,
    const float* __restrict__ surp,
    const float* __restrict__ tau_surp_raw,
    const float* __restrict__ tau_merge_raw,
    float* __restrict__ mer_r1,
    float* __restrict__ mer_r2,
    float* __restrict__ mer_f,
    float* __restrict__ mer_r1_inv,
    float* __restrict__ mer_r2_inv,
    int* __restrict__ entry_t,
    int* __restrict__ superseded_at,
    int* __restrict__ parent,
    int* __restrict__ mass,
    int* __restrict__ prefix_cnt,
    int* __restrict__ min_active_e,
    int* __restrict__ bank_len,
    int* __restrict__ total_entries,
    float tau, float merge_tau, int cap, int B, int T, int H
) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int a = threadIdx.x; // 0..15
    int D = H * 16;

    size_t bh_t = (size_t)bh * T;
    size_t bh_v = (size_t)bh * T * 16;

    int e_cnt = 0;
    int active_cnt = 0;
    int min_act = 0;
    __shared__ int act_ids[512];
    int act_len = 0;

    float ema_mu = 0.0f;
    float ema_var = 0.01f;

    bool use_learn_ts = (tau_surp_raw != nullptr && tau < -5.0f);
    bool use_learn_tm = (tau_merge_raw != nullptr && merge_tau < -5.0f);
    float tau_s = 0.0f;
    if (use_learn_ts) {
        float raw_ts = tau_surp_raw[h];
        tau_s = (raw_ts > 20.0f) ? raw_ts : log1pf(expf(raw_ts));
    }
    float tau_m = 0.0f;
    if (use_learn_tm) {
        tau_m = 1.0f / (1.0f + expf(-tau_merge_raw[h]));
    }

    for (int t = 0; t < T; ++t) {
        float s = surp[(size_t)(b * T + t) * H + h];
        bool admit = false;
        float g_s = 1.0f;
        if (use_learn_ts) {
            admit = (s > tau_s);
            if (admit) {
                g_s = 1.0f / (1.0f + expf(-4.0f * (s - tau_s)));
            }
        } else if (tau >= 0.0f) {
            admit = (s > tau);
        } else {
            // Auto Z-score admission (strictly causal EMA): admit if s > mu + (-tau) * sigma
            if (t == 0) {
                ema_mu = s;
                ema_var = 0.01f;
                admit = true;
            } else {
                float sigma = sqrtf(ema_var + 1e-6f);
                admit = (s > ema_mu + (-tau) * sigma);
                float diff = s - ema_mu;
                ema_mu += 0.05f * diff;
                ema_var = 0.95f * (ema_var + 0.05f * diff * diff);
            }
        }
        if (admit) {
            size_t t_off = ((size_t)(b * T + t) * D) + h * 16 + a;
            float r1_t = r1[t_off];
            float r2_t = r2[t_off];
            float f_t  = f[t_off];

            int best_pos = -1;
            float best_sim = -2.0f;
            if ((use_learn_tm || merge_tau <= 1.0f) && act_len > 0) {
                for (int i = 0; i < act_len; ++i) {
                    int c = act_ids[i];
                    size_t c_off = bh_v + (size_t)c * 16 + a;
                    float c1 = r1_t * mer_r1[c_off];
                    float c2 = r2_t * mer_r2[c_off];
                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) {
                        c1 += __shfl_xor_sync(0x0000ffffu, c1, sh, 16);
                        c2 += __shfl_xor_sync(0x0000ffffu, c2, sh, 16);
                    }
                    float sim = c1 * c2;
                    if (sim > best_sim) {
                        best_sim = sim;
                        best_pos = i;
                    }
                }
            }

            bool do_merge = false;
            float g_m = 1.0f;
            if (use_learn_tm) {
                do_merge = (best_pos >= 0 && best_sim > tau_m);
                if (do_merge) {
                    g_m = 1.0f / (1.0f + expf(-6.0f * (best_sim - tau_m)));
                }
            } else if (merge_tau < 0.0f) {
                // Capacity-Triggered Auto 3D-Merge:
                // 1) Always collapse near-exact duplicates (sim > 0.985)
                // 2) When bank hits physical cap, merge into most similar positively-correlated slot
                bool near_exact = (best_pos >= 0 && best_sim > 0.985f);
                bool cap_full_merge = (cap > 0 && active_cnt >= cap && best_pos >= 0 && best_sim > 0.0f);
                do_merge = near_exact || cap_full_merge;
            } else if (merge_tau <= 1.0f) {
                do_merge = (best_pos >= 0 && best_sim > merge_tau);
            }

            int e = e_cnt;
            size_t e_off = bh_v + (size_t)e * 16 + a;
            if (do_merge) {
                int p = act_ids[best_pos];
                int m_new = mass[bh_t + p] + 1;
                float eta = g_m / (float)m_new;
                float one_m_eta = 1.0f - eta;
                size_t p_off = bh_v + (size_t)p * 16 + a;
                float u1 = one_m_eta * mer_r1[p_off] + eta * r1_t;
                float u2 = one_m_eta * mer_r2[p_off] + eta * r2_t;
                float uf = one_m_eta * mer_f[p_off]  + eta * (g_s * f_t);

                float n1 = u1 * u1;
                float n2 = u2 * u2;
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    n1 += __shfl_xor_sync(0x0000ffffu, n1, sh, 16);
                    n2 += __shfl_xor_sync(0x0000ffffu, n2, sh, 16);
                }
                float inv1 = rsqrtf(n1 + 1e-12f);
                float inv2 = rsqrtf(n2 + 1e-12f);
                mer_r1[e_off] = u1 * inv1;
                mer_r2[e_off] = u2 * inv2;
                mer_f[e_off]  = uf;
                if (a == 0) {
                    mer_r1_inv[bh_t + e] = inv1;
                    mer_r2_inv[bh_t + e] = inv2;
                    entry_t[bh_t + e] = t;
                    superseded_at[bh_t + e] = T;
                    superseded_at[bh_t + p] = t;
                    parent[bh_t + e] = p;
                    mass[bh_t + e] = m_new;
                    for (int i = best_pos; i < act_len - 1; ++i) act_ids[i] = act_ids[i + 1];
                    act_ids[act_len - 1] = e;
                }
            } else {
                mer_r1[e_off] = r1_t;
                mer_r2[e_off] = r2_t;
                mer_f[e_off]  = g_s * f_t;
                if (a == 0) {
                    mer_r1_inv[bh_t + e] = 1.0f;
                    mer_r2_inv[bh_t + e] = 1.0f;
                    entry_t[bh_t + e] = t;
                    superseded_at[bh_t + e] = T;
                    parent[bh_t + e] = -1;
                    mass[bh_t + e] = 1;
                }
                active_cnt++;
                if (cap > 0 && active_cnt > cap) {
                    if (a == 0 && act_len > 0) {
                        int old = act_ids[0];
                        superseded_at[bh_t + old] = t;
                        for (int i = 0; i < act_len - 1; ++i) act_ids[i] = act_ids[i + 1];
                        act_ids[act_len - 1] = e;
                    }
                    active_cnt--;
                } else {
                    if (act_len < 512) {
                        if (a == 0) act_ids[act_len] = e;
                        act_len++;
                    } else if (a == 0) {
                        for (int i = 0; i < 511; ++i) act_ids[i] = act_ids[i + 1];
                        act_ids[511] = e;
                    }
                }
            }
            e_cnt++;
            __syncwarp(0x0000ffffu);
            while (min_act < e_cnt && superseded_at[bh_t + min_act] <= t) {
                min_act++;
            }
        }
        if (a == 0) {
            prefix_cnt[bh_t + t] = e_cnt;
            min_active_e[bh_t + t] = min_act;
        }
    }
    if (a == 0) {
        bank_len[bh] = active_cnt;
        total_entries[bh] = e_cnt;
    }
}

// Fast SMEM-cached parallel active-slot scan for cap in [1, 64] (256 threads = 16 parallel slot workers x 16 lanes).
// Mathematically identical to kron_bank_merge_fwd_kernel (same tie-breaking via min slot_e, same FIFO eviction via min slot_e).
__global__ void __launch_bounds__(64, 6) kron_bank_merge_fwd_fast_kernel(
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ f,
    const float* __restrict__ surp,
    const float* __restrict__ tau_surp_raw,
    const float* __restrict__ tau_merge_raw,
    float* __restrict__ mer_r1,
    float* __restrict__ mer_r2,
    float* __restrict__ mer_f,
    float* __restrict__ mer_r1_inv,
    float* __restrict__ mer_r2_inv,
    int* __restrict__ entry_t,
    int* __restrict__ superseded_at,
    int* __restrict__ parent,
    int* __restrict__ mass,
    int* __restrict__ prefix_cnt,
    int* __restrict__ min_active_e,
    int* __restrict__ bank_len,
    int* __restrict__ total_entries,
    float tau, float merge_tau, int cap, int B, int T, int H
) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int w = tid >> 4;   // 0..3 sub-warp (64 threads = 2 warps)
    int a = tid & 15;   // 0..15 dim lane
    int D = H * 16;

    size_t bh_t = (size_t)bh * T;
    size_t bh_v = (size_t)bh * T * 16;

    __shared__ float act_r1[64][16];
    __shared__ float act_r2[64][16];
    __shared__ float act_f[64][16];
    __shared__ int   slot_e[64];
    __shared__ int   slot_mass[64];
    __shared__ float red_sim[4];
    __shared__ int   red_slot[4];
    __shared__ int   red_e[4];
    __shared__ int   red_old_slot[4];
    __shared__ int   red_old_e[4];
    __shared__ int   s_do_merge;

    int e_cnt = 0;
    int active_cnt = 0;
    int act_len = 0;
    int min_act = 0;

    float ema_mu = 0.0f;
    float ema_var = 0.01f;

    bool use_learn_ts = (tau_surp_raw != nullptr && tau < -5.0f);
    bool use_learn_tm = (tau_merge_raw != nullptr && merge_tau < -5.0f);
    float tau_s = 0.0f;
    if (use_learn_ts) {
        float raw_ts = tau_surp_raw[h];
        tau_s = (raw_ts > 20.0f) ? raw_ts : log1pf(expf(raw_ts));
    }
    float tau_m = 0.0f;
    if (use_learn_tm) {
        tau_m = 1.0f / (1.0f + expf(-tau_merge_raw[h]));
    }
    bool need_sim = (use_learn_tm || merge_tau <= 1.0f);

    for (int t = 0; t < T; ++t) {
        float s = surp[(size_t)(b * T + t) * H + h];
        bool admit = false;
        float g_s = 1.0f;
        if (use_learn_ts) {
            admit = (s > tau_s);
            if (admit) {
                g_s = 1.0f / (1.0f + expf(-4.0f * (s - tau_s)));
            }
        } else if (tau >= 0.0f) {
            admit = (s > tau);
        } else {
            if (t == 0) {
                ema_mu = s;
                ema_var = 0.01f;
                admit = true;
            } else {
                float sigma = sqrtf(ema_var + 1e-6f);
                admit = (s > ema_mu + (-tau) * sigma);
                float diff = s - ema_mu;
                ema_mu += 0.05f * diff;
                ema_var = 0.95f * (ema_var + 0.05f * diff * diff);
            }
        }

        if (admit) {
            size_t t_off = ((size_t)(b * T + t) * D) + h * 16 + a;
            float r1_t = r1[t_off];
            float r2_t = r2[t_off];

            if (act_len > 0) {
                float my_best_sim = -2.0f;
                int my_best_slot = -1;
                int my_best_e = 0x7fffffff;
                int my_old_e = 0x7fffffff;
                int my_old_slot = -1;

                unsigned sub_mask = (w & 1) ? 0xffff0000u : 0x0000ffffu;
                for (int i = w; i < act_len; i += 4) {
                    int se = slot_e[i];
                    if (se < my_old_e) {
                        my_old_e = se;
                        my_old_slot = i;
                    }
                    if (need_sim) {
                        float c1 = r1_t * act_r1[i][a];
                        float c2 = r2_t * act_r2[i][a];
                        #pragma unroll
                        for (int sh = 8; sh > 0; sh >>= 1) {
                            c1 += __shfl_xor_sync(sub_mask, c1, sh, 16);
                            c2 += __shfl_xor_sync(sub_mask, c2, sh, 16);
                        }
                        float sim = c1 * c2;
                        if (sim > my_best_sim || (sim == my_best_sim && se < my_best_e)) {
                            my_best_sim = sim;
                            my_best_slot = i;
                            my_best_e = se;
                        }
                    }
                }
                if (a == 0) {
                    red_sim[w] = my_best_sim;
                    red_slot[w] = my_best_slot;
                    red_e[w] = my_best_e;
                    red_old_slot[w] = my_old_slot;
                    red_old_e[w] = my_old_e;
                }
                __syncthreads();
            }

            if (w == 0) {
                float best_sim = -2.0f;
                int best_slot = -1;
                int oldest_slot = -1;
                int oldest_e = 0x7fffffff;
                if (act_len > 0) {
                    int n_active_w = min(4, act_len);
                    bool valid_lane = (a < n_active_w);
                    float b_sim = (valid_lane && need_sim) ? red_sim[a] : -2.0f;
                    int b_slot  = (valid_lane && need_sim) ? red_slot[a] : -1;
                    int b_e     = (valid_lane && need_sim) ? red_e[a] : 0x7fffffff;
                    int o_e     = valid_lane ? red_old_e[a] : 0x7fffffff;
                    int o_slot  = valid_lane ? red_old_slot[a] : -1;
                    #pragma unroll
                    for (int sh = 2; sh > 0; sh >>= 1) {
                        float r_sim = __shfl_xor_sync(0x0000ffffu, b_sim, sh, 4);
                        int r_slot  = __shfl_xor_sync(0x0000ffffu, b_slot, sh, 4);
                        int r_e     = __shfl_xor_sync(0x0000ffffu, b_e, sh, 4);
                        if (r_sim > b_sim || (r_sim == b_sim && r_e < b_e)) {
                            b_sim = r_sim;
                            b_slot = r_slot;
                            b_e = r_e;
                        }
                        int ro_e    = __shfl_xor_sync(0x0000ffffu, o_e, sh, 4);
                        int ro_slot = __shfl_xor_sync(0x0000ffffu, o_slot, sh, 4);
                        if (ro_e < o_e) {
                            o_e = ro_e;
                            o_slot = ro_slot;
                        }
                    }
                    best_sim = __shfl_sync(0x0000ffffu, b_sim, 0, 16);
                    best_slot = __shfl_sync(0x0000ffffu, b_slot, 0, 16);
                    oldest_slot = __shfl_sync(0x0000ffffu, o_slot, 0, 16);
                    oldest_e = __shfl_sync(0x0000ffffu, o_e, 0, 16);
                }

                bool do_merge = false;
                float g_m = 1.0f;
                if (use_learn_tm) {
                    do_merge = (best_slot >= 0 && best_sim > tau_m);
                    if (do_merge) {
                        g_m = 1.0f / (1.0f + expf(-6.0f * (best_sim - tau_m)));
                    }
                } else if (merge_tau < 0.0f) {
                    bool near_exact = (best_slot >= 0 && best_sim > 0.985f);
                    bool cap_full_merge = (active_cnt >= cap && best_slot >= 0 && best_sim > 0.0f);
                    do_merge = near_exact || cap_full_merge;
                } else if (merge_tau <= 1.0f) {
                    do_merge = (best_slot >= 0 && best_sim > merge_tau);
                }

                float f_t = f[t_off];
                int e = e_cnt;
                size_t e_off = bh_v + (size_t)e * 16 + a;
                bool need_recompute_min = false;
                int next_act_len = act_len;
                if (do_merge) {
                    int p = slot_e[best_slot];
                    int m_new = slot_mass[best_slot] + 1;
                    float eta = g_m / (float)m_new;
                    float one_m_eta = 1.0f - eta;
                    float u1 = one_m_eta * act_r1[best_slot][a] + eta * r1_t;
                    float u2 = one_m_eta * act_r2[best_slot][a] + eta * r2_t;
                    float uf = one_m_eta * act_f[best_slot][a]  + eta * (g_s * f_t);

                    float n1 = u1 * u1;
                    float n2 = u2 * u2;
                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) {
                        n1 += __shfl_xor_sync(0x0000ffffu, n1, sh, 16);
                        n2 += __shfl_xor_sync(0x0000ffffu, n2, sh, 16);
                    }
                    float inv1 = rsqrtf(n1 + 1e-12f);
                    float inv2 = rsqrtf(n2 + 1e-12f);
                    float nr1 = u1 * inv1;
                    float nr2 = u2 * inv2;
                    mer_r1[e_off] = nr1;
                    mer_r2[e_off] = nr2;
                    mer_f[e_off]  = uf;
                    act_r1[best_slot][a] = nr1;
                    act_r2[best_slot][a] = nr2;
                    act_f[best_slot][a]  = uf;
                    if (a == 0) {
                        mer_r1_inv[bh_t + e] = inv1;
                        mer_r2_inv[bh_t + e] = inv2;
                        entry_t[bh_t + e] = t;
                        superseded_at[bh_t + e] = T;
                        superseded_at[bh_t + p] = t;
                        parent[bh_t + e] = p;
                        mass[bh_t + e] = m_new;
                        slot_e[best_slot] = e;
                        slot_mass[best_slot] = m_new;
                        s_do_merge = 1;
                    }
                    need_recompute_min = (best_slot == oldest_slot);
                    if (!need_recompute_min) min_act = oldest_e;
                } else {
                    float gf_t = g_s * f_t;
                    mer_r1[e_off] = r1_t;
                    mer_r2[e_off] = r2_t;
                    mer_f[e_off]  = gf_t;
                    if (a == 0) {
                        mer_r1_inv[bh_t + e] = 1.0f;
                        mer_r2_inv[bh_t + e] = 1.0f;
                        entry_t[bh_t + e] = t;
                        superseded_at[bh_t + e] = T;
                        parent[bh_t + e] = -1;
                        mass[bh_t + e] = 1;
                        s_do_merge = 0;
                    }
                    if (active_cnt + 1 > cap) {
                        int old = slot_e[oldest_slot];
                        act_r1[oldest_slot][a] = r1_t;
                        act_r2[oldest_slot][a] = r2_t;
                        act_f[oldest_slot][a]  = gf_t;
                        if (a == 0) {
                            superseded_at[bh_t + old] = t;
                            slot_e[oldest_slot] = e;
                            slot_mass[oldest_slot] = 1;
                        }
                        need_recompute_min = true;
                    } else {
                        act_r1[act_len][a] = r1_t;
                        act_r2[act_len][a] = r2_t;
                        act_f[act_len][a]  = gf_t;
                        if (a == 0) {
                            slot_e[act_len] = e;
                            slot_mass[act_len] = 1;
                        }
                        min_act = (act_len == 0) ? e : oldest_e;
                        next_act_len = act_len + 1;
                    }
                }
                if (need_recompute_min) {
                    __syncwarp(0x0000ffffu);
                    int my_m = 0x7fffffff;
                    for (int i = a; i < next_act_len; i += 16) {
                        int se = slot_e[i];
                        if (se < my_m) my_m = se;
                    }
                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) {
                        int rm = __shfl_xor_sync(0x0000ffffu, my_m, sh, 16);
                        if (rm < my_m) my_m = rm;
                    }
                    min_act = my_m;
                }
            }
            __syncthreads();
            if (!s_do_merge && active_cnt + 1 <= cap) {
                active_cnt++;
                act_len++;
            }
            e_cnt++;
        }
        if (tid == 0) {
            prefix_cnt[bh_t + t] = e_cnt;
            min_active_e[bh_t + t] = min_act;
        }
    }
    if (tid == 0) {
        bank_len[bh] = active_cnt;
        total_entries[bh] = e_cnt;
    }
}

} // extern "C"
