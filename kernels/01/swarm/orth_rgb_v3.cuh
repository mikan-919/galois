#pragma once
#include "00/common.cuh"

namespace {
// =============================================================================
// Waterfall-Council v3.0 & Stage-2 SFT Kernels:
//   1. Submodular Diversity Orthogonal Whiteboard (`v_j^\perp` + Redundancy Gate Penalty)
//   2. Byte-RGB 3-Byte Tuple Embedding + 4-Tap Causal Pixel Conv (12-Byte Local Receptive Field)
//   3. Multiplicative-Additive Intra-Step Autoregressive Sub-Head (`h_r -> h_g(r) -> h_b(r, g)`)
//   4. Arbitrary-Vocab (`256` Byte / `257` Byte+EOS) Strided Weighted Cross-Entropy
// =============================================================================

__global__ void k_wf3_orth_council_fwd_f32(
    const float* __restrict__ chair_qu,   // [B * T, 65] (q_raw[64], u0_l[1])
    const float* __restrict__ cards_vkq,  // [B * K * 8, 192] (tanh-squashed v[64], k[64], qhop[64])
    const float* __restrict__ cards_gate, // [B * K * 8, 3]   (g1, g2, g3)
    const float* __restrict__ bias5,      // [5]              (b_u0, b_alpha, b_beta, b_eta, orth_logit)
    float* __restrict__ mu_stages,        // [B * K * T, 64]
    float* __restrict__ u_stages,         // [B * K * T]
    float* __restrict__ act_stages,       // [B * K * T]
    int B, int K, int T, int mute, int use_orth)
{
    int bt = blockIdx.x;
    int u = threadIdx.x & 31;
    if (bt >= B * T) return;

    int b = bt / T;
    int t = bt - b * T;

    float b_u0    = bias5[0];
    float b_alpha = bias5[1];
    float b_beta  = bias5[2];
    float b_eta   = bias5[3];
    float beta    = (use_orth != 0) ? (0.85f * wf_sigmoid(bias5[4])) : 0.0f;

    float mu0 = 0.0f;
    float mu1 = 0.0f;
    float q0  = tanhf(chair_qu[(size_t)bt * 65 + u]);
    float q1  = tanhf(chair_qu[(size_t)bt * 65 + 32 + u]);
    float u0_sig = wf_sigmoid(chair_qu[(size_t)bt * 65 + 64] + b_u0);
    float U_cur = (mute != 0) ? 0.0f : u0_sig;

    const float c_att    = 0.35f;
    const float c_nov    = 0.015625f;
    const float eps_orth = 0.08f;
    const float delta_r  = 0.05f;

    for (int j = 0; j < K; ++j) {
        size_t rj = ((size_t)b * K + (size_t)j) * T + (size_t)t;
        if (mute != 0) {
            mu_stages[rj * 64 + u] = 0.0f;
            mu_stages[rj * 64 + 32 + u] = 0.0f;
            if (u == 0) {
                u_stages[rj] = 0.0f;
                act_stages[rj] = 0.0f;
            }
            continue;
        }

        size_t base_card = ((size_t)b * K + (size_t)j) * WF2_NCARDS;
        float sc[WF2_NCARDS];
        float mx = -1e30f;
        #pragma unroll
        for (int p = 0; p < WF2_NCARDS; ++p) {
            const float* ck = &cards_vkq[(base_card + p) * 192 + 64];
            float dot = wf_warp_sum(q0 * ck[u] + q1 * ck[32 + u]);
            float s = c_att * dot;
            sc[p] = s;
            if (s > mx) mx = s;
        }

        float w[WF2_NCARDS];
        float sum_e = 0.0f;
        #pragma unroll
        for (int p = 0; p < WF2_NCARDS; ++p) {
            float e = expf(sc[p] - mx);
            w[p] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / fmaxf(sum_e, 1e-20f);

        float vj0 = 0.0f, vj1 = 0.0f;
        float qhj0 = 0.0f, qhj1 = 0.0f;
        float g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float r_res = 0.0f;

        #pragma unroll
        for (int p = 0; p < WF2_NCARDS; ++p) {
            w[p] *= inv_e;
            float wp = w[p];
            const float* cv = &cards_vkq[(base_card + p) * 192];
            const float* cg = &cards_gate[(base_card + p) * 3];
            vj0  += wp * cv[u];
            vj1  += wp * cv[32 + u];
            qhj0 += wp * cv[128 + u];
            qhj1 += wp * cv[128 + 32 + u];
            g1   += wp * cg[0];
            g2   += wp * cg[1];
            g3   += wp * cg[2];
            r_res += wp * sc[p];
        }

        float dot_vm = wf_warp_sum(vj0 * mu0 + vj1 * mu1);
        float norm_m = eps_orth + wf_warp_sum(mu0 * mu0 + mu1 * mu1);
        float p_raw  = dot_vm / norm_m;
        float rad    = sqrtf(p_raw * p_raw + delta_r * delta_r);
        float p_plus = 0.5f * (p_raw + rad - delta_r);
        float c_mu   = 1.0f + beta * (p_plus - 1.0f);
        float pen    = 1.5f * beta * p_plus;

        float diff0 = vj0 - c_mu * mu0;
        float diff1 = vj1 - c_mu * mu1;
        float d_nov = c_nov * wf_warp_sum(diff0 * diff0 + diff1 * diff1);

        float s1 = wf_sigmoid(g1 + b_alpha + r_res - pen);
        float s2 = wf_sigmoid(g2 + b_beta + 0.5f * r_res + d_nov - pen);
        float alpha = 0.55f * s1 * s2;
        float g_eff = U_cur * alpha;

        float mu_next0 = mu0 + g_eff * diff0;
        float mu_next1 = mu1 + g_eff * diff1;
        float U_next   = U_cur * (1.0f - alpha);

        float s_eta = wf_sigmoid(g3 + b_eta);
        float eta   = g_eff * s_eta;
        float q_next0 = (1.0f - eta) * q0 + eta * qhj0;
        float q_next1 = (1.0f - eta) * q1 + eta * qhj1;

        mu_stages[rj * 64 + u]      = mu_next0;
        mu_stages[rj * 64 + 32 + u] = mu_next1;
        if (u == 0) {
            u_stages[rj]   = U_next;
            act_stages[rj] = g_eff;
        }

        mu0   = mu_next0;
        mu1   = mu_next1;
        q0    = q_next0;
        q1    = q_next1;
        U_cur = U_next;
    }
}

__global__ void k_wf3_orth_council_bwd_f32(
    const float* __restrict__ chair_qu,      // [B * T, 65]
    const float* __restrict__ cards_vkq,     // [B * K * 8, 192]
    const float* __restrict__ cards_gate,    // [B * K * 8, 3]
    const float* __restrict__ bias5,         // [5]
    const float* __restrict__ dmu_stages,    // [B * K * T, 64]
    float* __restrict__ dchair_qu_out,       // [B * T, 65]
    float* __restrict__ dcards_vkq_accum,    // [B * K * 8, 192] (atomicAdd)
    float* __restrict__ dcards_gate_accum,   // [B * K * 8, 3]   (atomicAdd)
    float* __restrict__ dbias5_accum,        // [5]              (atomicAdd)
    int B, int K, int T, int mute, int use_orth, float speak_fee_per_bt)
{
    __shared__ float sm_mu[WF2_MAX_K + 1][64];
    __shared__ float sm_q[WF2_MAX_K + 1][64];
    __shared__ float sm_U[WF2_MAX_K + 1];

    int bt = blockIdx.x;
    int u = threadIdx.x & 31;
    if (bt >= B * T) return;

    if (mute != 0 || K <= 0) {
        dchair_qu_out[(size_t)bt * 65 + u] = 0.0f;
        dchair_qu_out[(size_t)bt * 65 + 32 + u] = 0.0f;
        if (u == 0) dchair_qu_out[(size_t)bt * 65 + 64] = 0.0f;
        return;
    }

    int b = bt / T;
    int t = bt - b * T;
    int k_eff = (K <= WF2_MAX_K) ? K : WF2_MAX_K;

    float b_u0    = bias5[0];
    float b_alpha = bias5[1];
    float b_beta  = bias5[2];
    float b_eta   = bias5[3];
    float s_orth  = wf_sigmoid(bias5[4]);
    float beta    = (use_orth != 0) ? (0.85f * s_orth) : 0.0f;

    float q_init0 = tanhf(chair_qu[(size_t)bt * 65 + u]);
    float q_init1 = tanhf(chair_qu[(size_t)bt * 65 + 32 + u]);
    float u0_sig  = wf_sigmoid(chair_qu[(size_t)bt * 65 + 64] + b_u0);

    sm_mu[0][u]      = 0.0f;
    sm_mu[0][32 + u] = 0.0f;
    sm_q[0][u]       = q_init0;
    sm_q[0][32 + u]  = q_init1;
    if (u == 0) sm_U[0] = u0_sig;
    __syncwarp();

    const float c_att    = 0.35f;
    const float c_nov    = 0.015625f;
    const float eps_orth = 0.08f;
    const float delta_r  = 0.05f;

    // 1. Forward replay into On-Chip Shared SRAM Tape
    for (int j = 0; j < k_eff; ++j) {
        float mu0 = sm_mu[j][u];
        float mu1 = sm_mu[j][32 + u];
        float q0  = sm_q[j][u];
        float q1  = sm_q[j][32 + u];
        float U_cur = sm_U[j];

        size_t base_card = ((size_t)b * K + (size_t)j) * WF2_NCARDS;
        float sc[WF2_NCARDS];
        float mx = -1e30f;
        #pragma unroll
        for (int p = 0; p < WF2_NCARDS; ++p) {
            const float* ck = &cards_vkq[(base_card + p) * 192 + 64];
            float s = c_att * wf_warp_sum(q0 * ck[u] + q1 * ck[32 + u]);
            sc[p] = s;
            if (s > mx) mx = s;
        }
        float w[WF2_NCARDS];
        float sum_e = 0.0f;
        #pragma unroll
        for (int p = 0; p < WF2_NCARDS; ++p) {
            float e = expf(sc[p] - mx);
            w[p] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / fmaxf(sum_e, 1e-20f);

        float vj0 = 0.0f, vj1 = 0.0f, qhj0 = 0.0f, qhj1 = 0.0f;
        float g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, r_res = 0.0f;
        #pragma unroll
        for (int p = 0; p < WF2_NCARDS; ++p) {
            w[p] *= inv_e;
            float wp = w[p];
            const float* cv = &cards_vkq[(base_card + p) * 192];
            const float* cg = &cards_gate[(base_card + p) * 3];
            vj0  += wp * cv[u];
            vj1  += wp * cv[32 + u];
            qhj0 += wp * cv[128 + u];
            qhj1 += wp * cv[128 + 32 + u];
            g1   += wp * cg[0];
            g2   += wp * cg[1];
            g3   += wp * cg[2];
            r_res += wp * sc[p];
        }

        float dot_vm = wf_warp_sum(vj0 * mu0 + vj1 * mu1);
        float norm_m = eps_orth + wf_warp_sum(mu0 * mu0 + mu1 * mu1);
        float p_raw  = dot_vm / norm_m;
        float rad    = sqrtf(p_raw * p_raw + delta_r * delta_r);
        float p_plus = 0.5f * (p_raw + rad - delta_r);
        float c_mu   = 1.0f + beta * (p_plus - 1.0f);
        float pen    = 1.5f * beta * p_plus;

        float diff0 = vj0 - c_mu * mu0;
        float diff1 = vj1 - c_mu * mu1;
        float d_nov = c_nov * wf_warp_sum(diff0 * diff0 + diff1 * diff1);
        float s1 = wf_sigmoid(g1 + b_alpha + r_res - pen);
        float s2 = wf_sigmoid(g2 + b_beta + 0.5f * r_res + d_nov - pen);
        float alpha = 0.55f * s1 * s2;
        float g_eff = U_cur * alpha;

        float s_eta = wf_sigmoid(g3 + b_eta);
        float eta   = g_eff * s_eta;

        sm_mu[j + 1][u]      = mu0 + g_eff * diff0;
        sm_mu[j + 1][32 + u] = mu1 + g_eff * diff1;
        sm_q[j + 1][u]       = (1.0f - eta) * q0 + eta * qhj0;
        sm_q[j + 1][32 + u]  = (1.0f - eta) * q1 + eta * qhj1;
        if (u == 0) sm_U[j + 1] = U_cur * (1.0f - alpha);
        __syncwarp();
    }

    // 2. Exact Reverse-Mode Adjoint Sweep j = k_eff - 1 .. 0
    float dmu0 = 0.0f, dmu1 = 0.0f;
    float dq0  = 0.0f, dq1  = 0.0f;
    float dU   = 0.0f;
    float db1_acc = 0.0f, db2_acc = 0.0f, db3_acc = 0.0f, dbeta_acc = 0.0f;

    for (int j = k_eff - 1; j >= 0; --j) {
        size_t rj = ((size_t)b * K + (size_t)j) * T + (size_t)t;
        dmu0 += dmu_stages[rj * 64 + u];
        dmu1 += dmu_stages[rj * 64 + 32 + u];

        float mu0 = sm_mu[j][u];
        float mu1 = sm_mu[j][32 + u];
        float q0  = sm_q[j][u];
        float q1  = sm_q[j][32 + u];
        float U_cur = sm_U[j];

        size_t base_card = ((size_t)b * K + (size_t)j) * WF2_NCARDS;
        float sc[WF2_NCARDS];
        float mx = -1e30f;
        #pragma unroll
        for (int p = 0; p < WF2_NCARDS; ++p) {
            const float* ck = &cards_vkq[(base_card + p) * 192 + 64];
            float s = c_att * wf_warp_sum(q0 * ck[u] + q1 * ck[32 + u]);
            sc[p] = s;
            if (s > mx) mx = s;
        }
        float w[WF2_NCARDS];
        float sum_e = 0.0f;
        #pragma unroll
        for (int p = 0; p < WF2_NCARDS; ++p) {
            float e = expf(sc[p] - mx);
            w[p] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / fmaxf(sum_e, 1e-20f);

        float vj0 = 0.0f, vj1 = 0.0f, qhj0 = 0.0f, qhj1 = 0.0f;
        float g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, r_res = 0.0f;
        #pragma unroll
        for (int p = 0; p < WF2_NCARDS; ++p) {
            w[p] *= inv_e;
            float wp = w[p];
            const float* cv = &cards_vkq[(base_card + p) * 192];
            const float* cg = &cards_gate[(base_card + p) * 3];
            vj0  += wp * cv[u];
            vj1  += wp * cv[32 + u];
            qhj0 += wp * cv[128 + u];
            qhj1 += wp * cv[128 + 32 + u];
            g1   += wp * cg[0];
            g2   += wp * cg[1];
            g3   += wp * cg[2];
            r_res += wp * sc[p];
        }

        float dot_vm = wf_warp_sum(vj0 * mu0 + vj1 * mu1);
        float norm_m = eps_orth + wf_warp_sum(mu0 * mu0 + mu1 * mu1);
        float p_raw  = dot_vm / norm_m;
        float rad    = sqrtf(p_raw * p_raw + delta_r * delta_r);
        float p_plus = 0.5f * (p_raw + rad - delta_r);
        float c_mu   = 1.0f + beta * (p_plus - 1.0f);
        float pen    = 1.5f * beta * p_plus;

        float diff0 = vj0 - c_mu * mu0;
        float diff1 = vj1 - c_mu * mu1;
        float d_nov = c_nov * wf_warp_sum(diff0 * diff0 + diff1 * diff1);
        float s1 = wf_sigmoid(g1 + b_alpha + r_res - pen);
        float s2 = wf_sigmoid(g2 + b_beta + 0.5f * r_res + d_nov - pen);
        float alpha = 0.55f * s1 * s2;
        float g_eff = U_cur * alpha;

        float s_eta = wf_sigmoid(g3 + b_eta);
        float eta   = g_eff * s_eta;

        // Backprop q_next = (1 - eta) * q + eta * qhj
        float d_eta = wf_warp_sum(dq0 * (qhj0 - q0) + dq1 * (qhj1 - q1));
        float dqhj0 = dq0 * eta;
        float dqhj1 = dq1 * eta;
        float dq_prev0 = dq0 * (1.0f - eta);
        float dq_prev1 = dq1 * (1.0f - eta);

        float dg_eff = d_eta * s_eta + speak_fee_per_bt;
        float ds_eta = d_eta * g_eff;
        float dg3    = ds_eta * s_eta * (1.0f - s_eta);

        // Backprop mu_next = mu + g_eff * diff
        dg_eff += wf_warp_sum(dmu0 * diff0 + dmu1 * diff1);
        float ddiff0 = dmu0 * g_eff;
        float ddiff1 = dmu1 * g_eff;
        float dmu_prev0 = dmu0;
        float dmu_prev1 = dmu1;

        // Backprop g_eff = U_cur * alpha, U_next = U_cur * (1 - alpha)
        float d_alpha = dg_eff * U_cur - dU * U_cur;
        float dU_prev = dg_eff * alpha + dU * (1.0f - alpha);

        // Backprop alpha = 0.55 * s1 * s2
        float ds1 = d_alpha * (0.55f * s2);
        float ds2 = d_alpha * (0.55f * s1);
        float dg1 = ds1 * s1 * (1.0f - s1);
        float dg2 = ds2 * s2 * (1.0f - s2);
        db1_acc += dg1;
        db2_acc += dg2;
        db3_acc += dg3;

        float dr_res = dg1 + 0.5f * dg2;
        float dd_nov = dg2;
        float dpen   = -(dg1 + dg2);

        ddiff0 += (2.0f * c_nov * dd_nov) * diff0;
        ddiff1 += (2.0f * c_nov * dd_nov) * diff1;

        // Backprop diff = vj - c_mu * mu
        float dvj0 = ddiff0;
        float dvj1 = ddiff1;
        dmu_prev0 -= c_mu * ddiff0;
        dmu_prev1 -= c_mu * ddiff1;
        float dc_mu = -wf_warp_sum(ddiff0 * mu0 + ddiff1 * mu1);

        if (use_orth != 0) {
            dbeta_acc += dc_mu * (p_plus - 1.0f) + dpen * (1.5f * p_plus);
            float dp_plus  = dc_mu * beta + dpen * (1.5f * beta);
            float dp_raw   = dp_plus * 0.5f * (1.0f + p_raw / rad);
            float d_dot_vm = dp_raw / norm_m;
            float d_norm_m = -dp_raw * p_raw / norm_m;

            dvj0 += d_dot_vm * mu0;
            dvj1 += d_dot_vm * mu1;
            dmu_prev0 += d_dot_vm * vj0 + (2.0f * d_norm_m) * mu0;
            dmu_prev1 += d_dot_vm * vj1 + (2.0f * d_norm_m) * mu1;
        }

        float dw[WF2_NCARDS];
        float dot_wdw = 0.0f;
        #pragma unroll
        for (int p = 0; p < WF2_NCARDS; ++p) {
            const float* cv = &cards_vkq[(base_card + p) * 192];
            const float* cg = &cards_gate[(base_card + p) * 3];
            float dwp_vec = wf_warp_sum(
                dvj0 * cv[u] + dvj1 * cv[32 + u] +
                dqhj0 * cv[128 + u] + dqhj1 * cv[128 + 32 + u]
            );
            float dwp = dwp_vec + dg1 * cg[0] + dg2 * cg[1] + dg3 * cg[2] + dr_res * sc[p];
            dw[p] = dwp;
            dot_wdw += w[p] * dwp;
        }

        #pragma unroll
        for (int p = 0; p < WF2_NCARDS; ++p) {
            float wp = w[p];
            float dscp = wp * (dw[p] - dot_wdw) + dr_res * wp;
            float c_dsc = c_att * dscp;

            float* dcv = &dcards_vkq_accum[(base_card + p) * 192];
            const float* ck = &cards_vkq[(base_card + p) * 192 + 64];

            atomicAdd(&dcv[u],            wp * dvj0);
            atomicAdd(&dcv[32 + u],       wp * dvj1);
            atomicAdd(&dcv[64 + u],       c_dsc * q0);
            atomicAdd(&dcv[64 + 32 + u],  c_dsc * q1);
            atomicAdd(&dcv[128 + u],      wp * dqhj0);
            atomicAdd(&dcv[128 + 32 + u], wp * dqhj1);

            dq_prev0 += c_dsc * ck[u];
            dq_prev1 += c_dsc * ck[32 + u];

            if (u == 0) {
                float* dcg = &dcards_gate_accum[(base_card + p) * 3];
                atomicAdd(&dcg[0], wp * dg1);
                atomicAdd(&dcg[1], wp * dg2);
                atomicAdd(&dcg[2], wp * dg3);
            }
        }

        dmu0 = dmu_prev0;
        dmu1 = dmu_prev1;
        dq0  = dq_prev0;
        dq1  = dq_prev1;
        dU   = dU_prev;
    }

    dchair_qu_out[(size_t)bt * 65 + u]      = dq0 * (1.0f - q_init0 * q_init0);
    dchair_qu_out[(size_t)bt * 65 + 32 + u] = dq1 * (1.0f - q_init1 * q_init1);
    if (u == 0) {
        float du0_l = dU * u0_sig * (1.0f - u0_sig);
        dchair_qu_out[(size_t)bt * 65 + 64] = du0_l;
        atomicAdd(&dbias5_accum[0], du0_l);
        atomicAdd(&dbias5_accum[1], db1_acc);
        atomicAdd(&dbias5_accum[2], db2_acc);
        atomicAdd(&dbias5_accum[3], db3_acc);
        if (use_orth != 0) {
            float dorth_l = dbeta_acc * (0.85f * s_orth * (1.0f - s_orth));
            atomicAdd(&dbias5_accum[4], dorth_l);
        }
    }
}

__device__ __forceinline__ float wf3_rgb_pix_val(
    const float* __restrict__ seq_rgb, // [S, 3]
    const float* __restrict__ e_rgb,   // [3 * 256, D]
    int s, int d, int D)
{
    int r = ((int)seq_rgb[s * 3 + 0]) & 255;
    int g = ((int)seq_rgb[s * 3 + 1]) & 255;
    int b = ((int)seq_rgb[s * 3 + 2]) & 255;
    return e_rgb[(0 * 256 + r) * D + d]
         + e_rgb[(1 * 256 + g) * D + d]
         + e_rgb[(2 * 256 + b) * D + d];
}

__global__ void k_wf3_rgb_embed_conv4_fwd_f32(
    const float* __restrict__ rgb_tokens, // [N_seq, S, 3] (0..255 as f32)
    const float* __restrict__ e_rgb,      // [3 * 256, D]
    const float* __restrict__ conv_w,     // [4, D]
    const float* __restrict__ conv_b,     // [D]
    const float* __restrict__ role_vec,   // [D]
    float* __restrict__ out,              // [N_seq, S, D]
    int N_seq, int S, int D)
{
    int row = blockIdx.x;
    if (row >= N_seq * S) return;
    int seq = row / S;
    int s = row - seq * S;
    const float* seq_rgb = rgb_tokens + (size_t)seq * S * 3;
    float* out_r = out + (size_t)row * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float ep0 = wf3_rgb_pix_val(seq_rgb, e_rgb, s, d, D);
        float acc = ep0 * (1.0f + conv_w[0 * D + d]) + conv_b[d] + role_vec[d];
        if (s >= 1) acc += conv_w[1 * D + d] * wf3_rgb_pix_val(seq_rgb, e_rgb, s - 1, d, D);
        if (s >= 2) acc += conv_w[2 * D + d] * wf3_rgb_pix_val(seq_rgb, e_rgb, s - 2, d, D);
        if (s >= 3) acc += conv_w[3 * D + d] * wf3_rgb_pix_val(seq_rgb, e_rgb, s - 3, d, D);
        out_r[d] = acc;
    }
}

__global__ void k_wf3_rgb_embed_conv4_bwd_f32(
    const float* __restrict__ rgb_tokens, // [N_seq, S, 3]
    const float* __restrict__ e_rgb,      // [3 * 256, D]
    const float* __restrict__ conv_w,     // [4, D]
    const float* __restrict__ dy,         // [N_seq, S, D]
    float* __restrict__ de_rgb,           // [3 * 256, D] (accumulated)
    float* __restrict__ dconv_w,          // [4, D]       (accumulated)
    float* __restrict__ dconv_b,          // [D]          (accumulated)
    float* __restrict__ drole_vec,        // [D]          (accumulated)
    int N_seq, int S, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    int s_tiles = gridDim.y;
    int s_tid = blockIdx.y;
    int seq_begin = (N_seq * s_tid) / s_tiles;
    int seq_end   = (N_seq * (s_tid + 1)) / s_tiles;
    if (seq_begin >= seq_end) return;

    float w0 = 1.0f + conv_w[0 * D + d];
    float w1 = conv_w[1 * D + d];
    float w2 = conv_w[2 * D + d];
    float w3 = conv_w[3 * D + d];
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f, db = 0.0f;

    for (int seq = seq_begin; seq < seq_end; ++seq) {
        const float* seq_rgb = rgb_tokens + (size_t)seq * S * 3;
        const float* dy_s    = dy + (size_t)(seq * S) * D;
        for (int s = 0; s < S; ++s) {
            float g0 = dy_s[(size_t)s * D + d];
            db  += g0;
            dw0 += g0 * wf3_rgb_pix_val(seq_rgb, e_rgb, s, d, D);
            if (s >= 1) dw1 += g0 * wf3_rgb_pix_val(seq_rgb, e_rgb, s - 1, d, D);
            if (s >= 2) dw2 += g0 * wf3_rgb_pix_val(seq_rgb, e_rgb, s - 2, d, D);
            if (s >= 3) dw3 += g0 * wf3_rgb_pix_val(seq_rgb, e_rgb, s - 3, d, D);

            float dep = g0 * w0;
            if (s + 1 < S) dep += dy_s[(size_t)(s + 1) * D + d] * w1;
            if (s + 2 < S) dep += dy_s[(size_t)(s + 2) * D + d] * w2;
            if (s + 3 < S) dep += dy_s[(size_t)(s + 3) * D + d] * w3;

            int r = ((int)seq_rgb[s * 3 + 0]) & 255;
            int g = ((int)seq_rgb[s * 3 + 1]) & 255;
            int b = ((int)seq_rgb[s * 3 + 2]) & 255;
            atomicAdd(&de_rgb[(0 * 256 + r) * D + d], dep);
            atomicAdd(&de_rgb[(1 * 256 + g) * D + d], dep);
            atomicAdd(&de_rgb[(2 * 256 + b) * D + d], dep);
        }
    }
    atomicAdd(&dconv_w[0 * D + d], dw0);
    atomicAdd(&dconv_w[1 * D + d], dw1);
    atomicAdd(&dconv_w[2 * D + d], dw2);
    atomicAdd(&dconv_w[3 * D + d], dw3);
    atomicAdd(&dconv_b[d], db);
    atomicAdd(&drole_vec[d], db);
}

__global__ void k_wf3_rgb_autoreg_cond_fwd_f32(
    const float* __restrict__ h_r,       // [rows, D]
    const float* __restrict__ rgb_tgts,  // [rows, 3] (r_t, g_t, b_t)
    const float* __restrict__ c_r,       // [256, D]
    const float* __restrict__ c_g,       // [256, D]
    const float* __restrict__ gamma_gb,  // [2 * D] (gamma_g[D], gamma_b[D])
    float* __restrict__ h_g_out,         // [rows, D]
    float* __restrict__ h_b_out,         // [rows, D]
    int rows, int D)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    int r_raw = (int)rgb_tgts[(size_t)row * 3 + 0];
    int g_raw = (int)rgb_tgts[(size_t)row * 3 + 1];
    int ri = (r_raw < 0) ? 0 : ((r_raw > 255) ? 255 : r_raw);
    int gi = (g_raw < 0) ? 0 : ((g_raw > 255) ? 255 : g_raw);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        size_t idx = (size_t)row * D + d;
        float hr = h_r[idx];
        float gg = gamma_gb[d];
        float gb = gamma_gb[D + d];

        float tg = tanhf(hr * gg);
        float hg = hr + (1.0f + tg) * c_r[ri * D + d];
        float tb = tanhf(hg * gb);
        float hb = hg + (1.0f + tb) * c_g[gi * D + d];

        h_g_out[idx] = hg;
        h_b_out[idx] = hb;
    }
}

__global__ void k_wf3_rgb_autoreg_cond_bwd_f32(
    const float* __restrict__ h_r,       // [rows, D]
    const float* __restrict__ rgb_tgts,  // [rows, 3]
    const float* __restrict__ c_r,       // [256, D]
    const float* __restrict__ c_g,       // [256, D]
    const float* __restrict__ gamma_gb,  // [2 * D]
    const float* __restrict__ dh_r_in,   // [rows, D] (from W_r)
    const float* __restrict__ dh_g_in,   // [rows, D] (from W_g)
    const float* __restrict__ dh_b_in,   // [rows, D] (from W_b)
    float* __restrict__ dh_r_out,        // [rows, D] (total gradient wrt h_r = y_res)
    float* __restrict__ dc_r_accum,      // [256, D]
    float* __restrict__ dc_g_accum,      // [256, D]
    float* __restrict__ dgamma_gb_accum, // [2 * D]
    int rows, int D, int accum_weights)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    int r_tiles = gridDim.y;
    int r_tid = blockIdx.y;
    int r_begin = (rows * r_tid) / r_tiles;
    int r_end   = (rows * (r_tid + 1)) / r_tiles;
    if (r_begin >= r_end) return;

    float gg = gamma_gb[d];
    float gb = gamma_gb[D + d];
    float dgg_acc = 0.0f;
    float dgb_acc = 0.0f;

    for (int row = r_begin; row < r_end; ++row) {
        int r_raw = (int)rgb_tgts[(size_t)row * 3 + 0];
        int g_raw = (int)rgb_tgts[(size_t)row * 3 + 1];
        int ri = (r_raw < 0) ? 0 : ((r_raw > 255) ? 255 : r_raw);
        int gi = (g_raw < 0) ? 0 : ((g_raw > 255) ? 255 : g_raw);

        size_t idx = (size_t)row * D + d;
        float hr   = h_r[idx];
        float cr_v = c_r[ri * D + d];
        float cg_v = c_g[gi * D + d];

        float tg = tanhf(hr * gg);
        float hg = hr + (1.0f + tg) * cr_v;
        float tb = tanhf(hg * gb);

        float dhb = dh_b_in[idx];
        float dcg = dhb * (1.0f + tb);
        float du_b = (dhb * cg_v) * (1.0f - tb * tb);
        dgb_acc += du_b * hg;
        float dhg = dh_g_in[idx] + dhb + du_b * gb;

        float dcr = dhg * (1.0f + tg);
        float du_g = (dhg * cr_v) * (1.0f - tg * tg);
        dgg_acc += du_g * hr;
        float dhr = dh_r_in[idx] + dhg + du_g * gg;

        dh_r_out[idx] = dhr;
        if (accum_weights != 0) {
            atomicAdd(&dc_g_accum[gi * D + d], dcg);
            atomicAdd(&dc_r_accum[ri * D + d], dcr);
        }
    }
    if (accum_weights != 0) {
        atomicAdd(&dgamma_gb_accum[d], dgg_acc);
        atomicAdd(&dgamma_gb_accum[D + d], dgb_acc);
    }
}

__global__ void k_wf_weighted_ce_vocab_f32(
    const float* __restrict__ logits,      // [rows, vocab_pad]
    const float* __restrict__ targets,     // [rows * tgt_stride]
    const float* __restrict__ row_weights, // [rows * tgt_stride] or nullptr (defaults to 1.0f)
    float* __restrict__ dlogits_out,       // [rows, vocab_pad] or nullptr
    double* __restrict__ loss_acc_out,     // scalar f64 or nullptr
    int rows, int vocab_pad, int n_classes, int tgt_stride, int tgt_offset,
    float inv_denom, float grad_scale)
{
    int r = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (r >= rows) return;

    size_t t_idx = (size_t)r * (size_t)tgt_stride + (size_t)tgt_offset;
    float rw = (row_weights != nullptr) ? row_weights[t_idx] : 1.0f;
    if (rw == 0.0f) {
        if (dlogits_out != nullptr) {
            float* dr = dlogits_out + (size_t)r * vocab_pad;
            for (int j = lane; j < vocab_pad; j += 32) {
                dr[j] = 0.0f;
            }
        }
        return;
    }

    const float* lr = logits + (size_t)r * vocab_pad;
    int raw_t = (int)targets[t_idx];
    int tgt = (raw_t < 0) ? 0 : ((raw_t >= n_classes) ? (n_classes - 1) : raw_t);

    float mx = -1e30f;
    for (int j = lane; j < n_classes; j += 32) {
        mx = fmaxf(mx, lr[j]);
    }
    mx = wf_warp_max(mx);

    float sm = 0.0f;
    for (int j = lane; j < n_classes; j += 32) {
        sm += expf(lr[j] - mx);
    }
    sm = wf_warp_sum(sm);

    float nll = (mx + logf(fmaxf(sm, 1e-20f))) - lr[tgt];
    if (lane == 0 && loss_acc_out != nullptr) {
        atomicAdd(loss_acc_out, (double)(nll * rw) * (double)inv_denom);
    }

    if (dlogits_out != nullptr) {
        float* dr = dlogits_out + (size_t)r * vocab_pad;
        float inv_s = 1.0f / fmaxf(sm, 1e-20f);
        float mult = rw * inv_denom * grad_scale;
        for (int j = lane; j < vocab_pad; j += 32) {
            if (j < n_classes) {
                float p = expf(lr[j] - mx) * inv_s;
                float g = (j == tgt) ? (p - 1.0f) : p;
                dr[j] = g * mult;
            } else {
                dr[j] = 0.0f;
            }
        }
    }
}

__global__ void k_wf_per_seq_nll_vocab_f32(
    const float* __restrict__ logits,      // [B * L_tgt, vocab_pad]
    const float* __restrict__ targets,     // [B * L_tgt]
    const float* __restrict__ norm_weights,// [B * L_tgt] (normalized per seq so sum_t == 1.0)
    double* __restrict__ seq_nll_out,      // [B] f64 (zeroed before launch)
    int B, int L_tgt, int vocab_pad, int n_classes)
{
    int bt = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (bt >= B * L_tgt) return;

    float rw = norm_weights[bt];
    if (rw == 0.0f) return;

    int b = bt / L_tgt;
    const float* lr = logits + (size_t)bt * vocab_pad;
    int raw_t = (int)targets[bt];
    int tgt = (raw_t < 0) ? 0 : ((raw_t >= n_classes) ? (n_classes - 1) : raw_t);

    float mx = -1e30f;
    for (int j = lane; j < n_classes; j += 32) {
        mx = fmaxf(mx, lr[j]);
    }
    mx = wf_warp_max(mx);

    float sm = 0.0f;
    for (int j = lane; j < n_classes; j += 32) {
        sm += expf(lr[j] - mx);
    }
    sm = wf_warp_sum(sm);

    float nll = (mx + logf(fmaxf(sm, 1e-20f))) - lr[tgt];
    if (lane == 0) {
        atomicAdd(&seq_nll_out[b], (double)(nll * rw));
    }
}


} // namespace
