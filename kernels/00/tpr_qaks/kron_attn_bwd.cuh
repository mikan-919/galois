#pragma once
#include "00/common.cuh"

extern "C" {
__global__ void kron_overflow_attn_fwd_kernel_v2(
    const float* __restrict__ mer_r1,
    const float* __restrict__ mer_r2,
    const float* __restrict__ mer_f,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ y_base,
    const float* __restrict__ alpha_raw,
    const int* __restrict__ superseded_at,
    const int* __restrict__ prefix_cnt,
    const int* __restrict__ min_active_e,
    float* __restrict__ y_out,
    float* __restrict__ o_bank,
    float* __restrict__ lse,
    float alpha_bias, int attn_mode, int B, int T, int H
) {
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int m = tid >> 4;
    int a = tid & 15;
    int t0 = q_tile * 16;
    if (t0 >= T) return;
    int qlen = min(16, T - t0);
    int D = H * 16;

    size_t bh_t = (size_t)bh * T;
    size_t bh_v = (size_t)bh * T * 16;
    int blk_e_start = min_active_e[bh_t + t0];
    int blk_e_end   = prefix_cnt[bh_t + (t0 + qlen - 1)];

    float q1_reg = 0.0f, q2_reg = 0.0f;
    int my_t = t0 + m;
    int my_e_end = 0;
    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + my_t) * D) + h * 16 + a;
        q1_reg = q1[q_off];
        q2_reg = q2[q_off];
        my_e_end = prefix_cnt[bh_t + my_t];
    }

    float m_val = 0.0f;
    float l_val = (attn_mode == 0) ? 1.0f : 0.05f;
    float o_acc = 0.0f;

    __shared__ float r1_s[16][16], r2_s[16][16], f_s[16][16];
    __shared__ int sup_s[16];

    for (int k0 = blk_e_start; k0 < blk_e_end; k0 += 16) {
        int klen = min(16, blk_e_end - k0);
        int sv = 0;
        if (m < klen) {
            sv = superseded_at[bh_t + (k0 + m)];
            if (a == 0) sup_s[m] = sv;
        }
        if (!__syncthreads_or(m < klen && sv > t0)) continue;
        if (m < klen && sv > t0) {
            size_t e_off = bh_v + (size_t)(k0 + m) * 16 + a;
            r1_s[m][a] = mer_r1[e_off];
            r2_s[m][a] = mer_r2[e_off];
            f_s[m][a]  = mer_f[e_off];
        }
        __syncthreads();

        for (int k = 0; k < klen; ++k) {
            if (sup_s[k] <= t0) continue;
            int e_idx = k0 + k;
            float c1 = q1_reg * r1_s[k][a];
            float c2 = q2_reg * r2_s[k][a];
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                c1 += __shfl_xor_sync(0xffffffff, c1, sh, 16);
                c2 += __shfl_xor_sync(0xffffffff, c2, sh, 16);
            }
            if (m < qlen && e_idx < my_e_end && my_t < sup_s[k]) {
                if (attn_mode == 0) {
                    float score = 16.0f * c1 * c2;
                    float m_new = fmaxf(m_val, score);
                    float scale_old = expf(m_val - m_new);
                    float w = expf(score - m_new);
                    l_val = l_val * scale_old + w;
                    o_acc = o_acc * scale_old + w * f_s[k][a];
                    m_val = m_new;
                } else {
                    float c = c1 * c2;
                    if (c > 0.0f) {
                        float w = (attn_mode == 1) ? (c * c) : (c * c * c);
                        l_val += w;
                        o_acc += w * f_s[k][a];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + my_t) * D) + h * 16 + a;
        size_t bth = (size_t)(b * T + my_t) * H + h;
        float o_val = o_acc / l_val;
        float a_raw = alpha_raw[bth];
        float alpha = 1.0f / (1.0f + expf(-(a_raw + alpha_bias)));
        o_bank[q_off] = o_val;
        y_out[q_off]  = y_base[q_off] + alpha * o_val;
        if (a == 0) {
            lse[bth] = (attn_mode == 0) ? (m_val + logf(l_val)) : l_val;
        }
    }
}

__global__ void kron_overflow_attn_bwd_kernel_v2(
    const float* __restrict__ mer_r1,
    const float* __restrict__ mer_r2,
    const float* __restrict__ mer_f,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ o_bank,
    const float* __restrict__ lse,
    const int* __restrict__ superseded_at,
    const int* __restrict__ prefix_cnt,
    const int* __restrict__ min_active_e,
    const float* __restrict__ dy,
    float* __restrict__ dmer_r1,
    float* __restrict__ dmer_r2,
    float* __restrict__ dmer_f,
    float* __restrict__ dq1,
    float* __restrict__ dq2,
    float* __restrict__ dalpha_raw,
    float alpha_bias, int attn_mode, int B, int T, int H
) {
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int m = tid >> 4;
    int a = tid & 15;
    int t0 = q_tile * 16;
    if (t0 >= T) return;
    int qlen = min(16, T - t0);
    int D = H * 16;

    size_t bh_t = (size_t)bh * T;
    size_t bh_v = (size_t)bh * T * 16;
    int blk_e_start = min_active_e[bh_t + t0];
    int blk_e_end   = prefix_cnt[bh_t + (t0 + qlen - 1)];

    float q1_reg = 0.0f, q2_reg = 0.0f, do_reg = 0.0f;
    float lse_reg = 0.0f, D_reg = 0.0f, dalpha_val = 0.0f;
    int my_t = t0 + m;
    int my_e_end = 0;

    float dy_o_part = 0.0f;
    float alpha = 0.0f;
    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + my_t) * D) + h * 16 + a;
        size_t bth = (size_t)(b * T + my_t) * H + h;
        q1_reg = q1[q_off];
        q2_reg = q2[q_off];
        float dy_v = dy[q_off];
        float o_v = o_bank[q_off];
        float a_raw = alpha_raw[bth];
        alpha = 1.0f / (1.0f + expf(-(a_raw + alpha_bias)));
        do_reg = alpha * dy_v;
        dy_o_part = dy_v * o_v;
        lse_reg = lse[bth];
        my_e_end = prefix_cnt[bh_t + my_t];
    }
    #pragma unroll
    for (int sh = 8; sh > 0; sh >>= 1) {
        dy_o_part += __shfl_xor_sync(0xffffffff, dy_o_part, sh, 16);
    }
    if (m < qlen) {
        dalpha_val = dy_o_part * alpha * (1.0f - alpha);
        D_reg = alpha * dy_o_part;
    }

    float dq1_acc = 0.0f, dq2_acc = 0.0f;

    __shared__ float q1_s[16][16], q2_s[16][16], do_s[16][16];
    __shared__ float r1_s[16][16], r2_s[16][16], f_s[16][16];
    __shared__ float dc1_s[16][16], dc2_s[16][16], p_s[16][16];
    __shared__ int sup_s[16];

    q1_s[m][a] = q1_reg;
    q2_s[m][a] = q2_reg;
    do_s[m][a] = do_reg;

    for (int k0 = blk_e_start; k0 < blk_e_end; k0 += 16) {
        int klen = min(16, blk_e_end - k0);
        int sv = 0;
        if (m < klen) {
            sv = superseded_at[bh_t + (k0 + m)];
            if (a == 0) sup_s[m] = sv;
        }
        if (!__syncthreads_or(m < klen && sv > t0)) continue;
        if (m < klen && sv > t0) {
            size_t e_off = bh_v + (size_t)(k0 + m) * 16 + a;
            r1_s[m][a] = mer_r1[e_off];
            r2_s[m][a] = mer_r2[e_off];
            f_s[m][a]  = mer_f[e_off];
        }
        __syncthreads();

        for (int k = 0; k < klen; ++k) {
            if (sup_s[k] <= t0) continue;
            int e_idx = k0 + k;
            float c1 = q1_reg * r1_s[k][a];
            float c2 = q2_reg * r2_s[k][a];
            float dof = do_reg * f_s[k][a];
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                c1  += __shfl_xor_sync(0xffffffff, c1,  sh, 16);
                c2  += __shfl_xor_sync(0xffffffff, c2,  sh, 16);
                dof += __shfl_xor_sync(0xffffffff, dof, sh, 16);
            }
            float dc1_v = 0.0f, dc2_v = 0.0f, p_v = 0.0f;
            if (m < qlen && e_idx < my_e_end && my_t < sup_s[k]) {
                if (attn_mode == 0) {
                    float score = 16.0f * c1 * c2;
                    float p = expf(score - lse_reg);
                    float ds = p * (dof - D_reg);
                    dc1_v = 16.0f * ds * c2;
                    dc2_v = 16.0f * ds * c1;
                    p_v = p;
                    dq1_acc += dc1_v * r1_s[k][a];
                    dq2_acc += dc2_v * r2_s[k][a];
                } else {
                    float c = c1 * c2;
                    if (c > 0.0f) {
                        float w = (attn_mode == 1) ? (c * c) : (c * c * c);
                        float inv_z = 1.0f / lse_reg;
                        float p = w * inv_z;
                        float dw = (dof - D_reg) * inv_z;
                        float dc = dw * ((attn_mode == 1) ? (2.0f * c) : (3.0f * c * c));
                        dc1_v = dc * c2;
                        dc2_v = dc * c1;
                        p_v = p;
                        dq1_acc += dc1_v * r1_s[k][a];
                        dq2_acc += dc2_v * r2_s[k][a];
                    }
                }
            }
            if (a == 0) {
                dc1_s[m][k] = dc1_v;
                dc2_s[m][k] = dc2_v;
                p_s[m][k]   = p_v;
            }
        }
        __syncthreads();

        if (m < klen && sup_s[m] > t0) {
            float gr1 = 0.0f, gr2 = 0.0f, gf = 0.0f;
            #pragma unroll
            for (int q = 0; q < 16; ++q) {
                if (q < qlen) {
                    gr1 += dc1_s[q][m] * q1_s[q][a];
                    gr2 += dc2_s[q][m] * q2_s[q][a];
                    gf  += p_s[q][m]   * do_s[q][a];
                }
            }
            size_t e_off = bh_v + (size_t)(k0 + m) * 16 + a;
            atomicAdd(&dmer_r1[e_off], gr1);
            atomicAdd(&dmer_r2[e_off], gr2);
            atomicAdd(&dmer_f[e_off],  gf);
        }
        __syncthreads();
    }

    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + my_t) * D) + h * 16 + a;
        dq1[q_off] += dq1_acc;
        dq2[q_off] += dq2_acc;
        if (a == 0) {
            dalpha_raw[(size_t)(b * T + my_t) * H + h] = dalpha_val;
        }
    }
}

__global__ void kron_bank_merge_bwd_kernel(
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ f,
    const float* __restrict__ surp,
    const float* __restrict__ tau_surp_raw,
    const float* __restrict__ tau_merge_raw,
    const float* __restrict__ mer_r1,
    const float* __restrict__ mer_r2,
    const float* __restrict__ mer_f,
    const float* __restrict__ mer_r1_inv,
    const float* __restrict__ mer_r2_inv,
    const int* __restrict__ entry_t,
    const int* __restrict__ parent,
    const int* __restrict__ mass,
    const int* __restrict__ total_entries,
    float* __restrict__ dmer_r1,
    float* __restrict__ dmer_r2,
    float* __restrict__ dmer_f,
    float* __restrict__ dr1,
    float* __restrict__ dr2,
    float* __restrict__ df,
    float* __restrict__ dtau_surp_raw,
    float* __restrict__ dtau_merge_raw,
    float tau, float merge_tau, int B, int T, int H
) {
    int sub_w = threadIdx.x >> 4;
    int a = threadIdx.x & 15; // 0..15
    int bh = blockIdx.x * 8 + sub_w;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int D = H * 16;
    unsigned sub_mask = (sub_w & 1) ? 0xffff0000u : 0x0000ffffu;

    size_t bh_t = (size_t)bh * T;
    size_t bh_v = (size_t)bh * T * 16;
    int M = total_entries[bh];

    bool use_learn_ts = (tau_surp_raw != nullptr && tau < -5.0f);
    bool use_learn_tm = (tau_merge_raw != nullptr && merge_tau < -5.0f);
    float raw_ts = use_learn_ts ? tau_surp_raw[h] : 0.0f;
    float tau_s  = use_learn_ts ? ((raw_ts > 20.0f) ? raw_ts : log1pf(expf(raw_ts))) : 0.0f;
    float raw_tm = use_learn_tm ? tau_merge_raw[h] : 0.0f;
    float tau_m  = use_learn_tm ? (1.0f / (1.0f + expf(-raw_tm))) : 0.0f;
    float d_tau_s_acc = 0.0f;
    float d_tau_m_acc = 0.0f;

    for (int e = M - 1; e >= 0; --e) {
        size_t e_off = bh_v + (size_t)e * 16 + a;
        float gr1 = dmer_r1[e_off];
        float gr2 = dmer_r2[e_off];
        float gf  = dmer_f[e_off];
        int t = entry_t[bh_t + e];
        int p = parent[bh_t + e];
        size_t t_off = ((size_t)(b * T + t) * D) + h * 16 + a;

        float g_s = 1.0f;
        if (use_learn_ts) {
            float s = surp[(size_t)(b * T + t) * H + h];
            g_s = 1.0f / (1.0f + expf(-4.0f * (s - tau_s)));
        }

        if (p < 0) {
            dr1[t_off] += gr1;
            dr2[t_off] += gr2;
            df[t_off]  += g_s * gf;
            if (use_learn_ts) {
                float dg_s = gf * f[t_off];
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    dg_s += __shfl_xor_sync(sub_mask, dg_s, sh, 16);
                }
                if (a == 0) d_tau_s_acc += -4.0f * g_s * (1.0f - g_s) * dg_s;
            }
        } else {
            float y1 = mer_r1[e_off];
            float y2 = mer_r2[e_off];
            float dot1 = gr1 * y1;
            float dot2 = gr2 * y2;
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                dot1 += __shfl_xor_sync(sub_mask, dot1, sh, 16);
                dot2 += __shfl_xor_sync(sub_mask, dot2, sh, 16);
            }
            float inv1 = mer_r1_inv[bh_t + e];
            float inv2 = mer_r2_inv[bh_t + e];
            float du1 = inv1 * (gr1 - y1 * dot1);
            float du2 = inv2 * (gr2 - y2 * dot2);

            float m_new_f = (float)mass[bh_t + e];
            size_t p_off = bh_v + (size_t)p * 16 + a;
            float g_m = 1.0f;
            float c1 = 0.0f, c2 = 0.0f;
            float r1_t = 0.0f, r2_t = 0.0f, p_r1 = 0.0f, p_r2 = 0.0f;
            float f_t = (use_learn_ts || use_learn_tm) ? f[t_off] : 0.0f;
            if (use_learn_tm) {
                r1_t = r1[t_off];
                r2_t = r2[t_off];
                p_r1 = mer_r1[p_off];
                p_r2 = mer_r2[p_off];
                c1 = r1_t * p_r1;
                c2 = r2_t * p_r2;
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    c1 += __shfl_xor_sync(sub_mask, c1, sh, 16);
                    c2 += __shfl_xor_sync(sub_mask, c2, sh, 16);
                }
                float sim = c1 * c2;
                g_m = 1.0f / (1.0f + expf(-6.0f * (sim - tau_m)));
            }
            float eta = g_m / m_new_f;
            float one_m_eta = 1.0f - eta;
            dmer_r1[p_off] += one_m_eta * du1;
            dmer_r2[p_off] += one_m_eta * du2;
            dmer_f[p_off]  += one_m_eta * gf;
            dr1[t_off] += eta * du1;
            dr2[t_off] += eta * du2;
            df[t_off]  += (eta * g_s) * gf;

            if (use_learn_ts) {
                float dg_s = eta * gf * f_t;
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    dg_s += __shfl_xor_sync(sub_mask, dg_s, sh, 16);
                }
                if (a == 0) d_tau_s_acc += -4.0f * g_s * (1.0f - g_s) * dg_s;
            }
            if (use_learn_tm) {
                float p_f = mer_f[p_off];
                float d_eta = du1 * (r1_t - p_r1) + du2 * (r2_t - p_r2) + gf * (g_s * f_t - p_f);
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    d_eta += __shfl_xor_sync(sub_mask, d_eta, sh, 16);
                }
                float d_margin_m = (d_eta / m_new_f) * 6.0f * g_m * (1.0f - g_m);
                if (a == 0) d_tau_m_acc += -d_margin_m;
                dr1[t_off]     += d_margin_m * c2 * p_r1;
                dmer_r1[p_off] += d_margin_m * c2 * r1_t;
                dr2[t_off]     += d_margin_m * c1 * p_r2;
                dmer_r2[p_off] += d_margin_m * c1 * r2_t;
            }
        }
    }
    if (a == 0) {
        if (use_learn_ts && dtau_surp_raw != nullptr) {
            float sig_ts = 1.0f / (1.0f + expf(-raw_ts));
            atomicAdd(&dtau_surp_raw[h], d_tau_s_acc * sig_ts);
        }
        if (use_learn_tm && dtau_merge_raw != nullptr) {
            atomicAdd(&dtau_merge_raw[h], d_tau_m_acc * tau_m * (1.0f - tau_m));
        }
    }
}

void galois_cuda_kron_overflow_v2_fwd_f32(
    const float* r1, const float* r2, const float* q1, const float* q2, const float* f,
    const float* y_base, const float* alpha_raw, const float* surp,
    const float* tau_surp_raw, const float* tau_merge_raw,
    float* y_out, float* o_bank, float* lse,
    float* mer_r1, float* mer_r2, float* mer_f, float* mer_inv,
    int* meta_i32, int* bank_len,
    float tau, float merge_tau, float alpha_bias, int cap, int attn_mode,
    int B, int T, int H
) {
    size_t bhT = (size_t)B * H * T;
    float* mer_r1_inv = mer_inv;
    float* mer_r2_inv = mer_inv + bhT;
    int* entry_t       = meta_i32 + 0 * bhT;
    int* superseded_at = meta_i32 + 1 * bhT;
    int* parent        = meta_i32 + 2 * bhT;
    int* mass          = meta_i32 + 3 * bhT;
    int* prefix_cnt    = meta_i32 + 4 * bhT;
    int* min_active_e  = meta_i32 + 5 * bhT;
    int* total_entries = meta_i32 + 6 * bhT;

    if (cap > 0 && cap <= 64) {
        kron_bank_merge_fwd_fast_kernel<<<B * H, 64>>>(
            r1, r2, f, surp, tau_surp_raw, tau_merge_raw,
            mer_r1, mer_r2, mer_f, mer_r1_inv, mer_r2_inv,
            entry_t, superseded_at, parent, mass, prefix_cnt, min_active_e,
            bank_len, total_entries,
            tau, merge_tau, cap, B, T, H
        );
    } else {
        kron_bank_merge_fwd_kernel<<<B * H, 16>>>(
            r1, r2, f, surp, tau_surp_raw, tau_merge_raw,
            mer_r1, mer_r2, mer_f, mer_r1_inv, mer_r2_inv,
            entry_t, superseded_at, parent, mass, prefix_cnt, min_active_e,
            bank_len, total_entries,
            tau, merge_tau, cap, B, T, H
        );
    }
    dim3 grid((T + 15) / 16, B * H);
    kron_overflow_attn_fwd_kernel_v2<<<grid, 256>>>(
        mer_r1, mer_r2, mer_f, q1, q2, y_base, alpha_raw,
        superseded_at, prefix_cnt, min_active_e,
        y_out, o_bank, lse,
        alpha_bias, attn_mode, B, T, H
    );
}

void galois_cuda_kron_overflow_v2_bwd_f32(
    const float* r1, const float* r2, const float* f, const float* surp,
    const float* tau_surp_raw, const float* tau_merge_raw,
    const float* mer_r1, const float* mer_r2, const float* mer_f, const float* mer_inv,
    const float* q1, const float* q2, const float* alpha_raw,
    const float* o_bank, const float* lse, const int* meta_i32, const float* dy,
    float* dr1, float* dr2, float* dq1, float* dq2, float* df,
    float* dalpha_raw, float* dtau_surp_raw, float* dtau_merge_raw,
    float tau, float merge_tau, float alpha_bias, int attn_mode, int B, int T, int H
) {
    size_t bhT = (size_t)B * H * T;
    size_t vec_elems = bhT * 16;
    const float* mer_r1_inv = mer_inv;
    const float* mer_r2_inv = mer_inv + bhT;
    const int* entry_t       = meta_i32 + 0 * bhT;
    const int* superseded_at = meta_i32 + 1 * bhT;
    const int* parent        = meta_i32 + 2 * bhT;
    const int* mass          = meta_i32 + 3 * bhT;
    const int* prefix_cnt    = meta_i32 + 4 * bhT;
    const int* min_active_e  = meta_i32 + 5 * bhT;
    const int* total_entries = meta_i32 + 6 * bhT;

    float* scratch = ensure_buf(g_arena_scratch, g_arena_scratch_cap, 3 * vec_elems);
    cudaMemsetAsync(scratch, 0, 3 * vec_elems * sizeof(float), 0);
    float* dmer_r1 = scratch;
    float* dmer_r2 = scratch + vec_elems;
    float* dmer_f  = scratch + 2 * vec_elems;

    dim3 grid((T + 15) / 16, B * H);
    kron_overflow_attn_bwd_kernel_v2<<<grid, 256>>>(
        mer_r1, mer_r2, mer_f, q1, q2, alpha_raw, o_bank, lse,
        superseded_at, prefix_cnt, min_active_e, dy,
        dmer_r1, dmer_r2, dmer_f, dq1, dq2, dalpha_raw,
        alpha_bias, attn_mode, B, T, H
    );
    kron_bank_merge_bwd_kernel<<<(B * H + 7) / 8, 128>>>(
        r1, r2, f, surp, tau_surp_raw, tau_merge_raw,
        mer_r1, mer_r2, mer_f, mer_r1_inv, mer_r2_inv,
        entry_t, parent, mass, total_entries,
        dmer_r1, dmer_r2, dmer_f, dr1, dr2, df,
        dtau_surp_raw, dtau_merge_raw,
        tau, merge_tau, B, T, H
    );
}

} // extern "C"
