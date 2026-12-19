#pragma once
#include "00/common.cuh"

namespace {

constexpr int WF_MAX_K = 64;

__device__ __forceinline__ float wf_warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float wf_warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float wf_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}


// =============================================================================
// Waterfall-Council v2.0: Frozen 8-Card Shard Briefing + 64D On-Chip SRAM Council
// + Zero-Anchored Bilinear SwiGLU Spelling Readout (Zero Target Leakage, O(1) Chair)
// =============================================================================

constexpr int WF2_MAX_K = 36;
constexpr int WF2_NCARDS = 8;

__global__ void k_wf2_extract_card_feats_fwd_f32(
    const float* __restrict__ x_top,      // [B * K, L_sh, D]
    const float* __restrict__ x_mid,      // [B * K, L_sh, D]
    const float* __restrict__ slot_emb,   // [8, D]
    const float* __restrict__ rec_emb,    // [K, D]
    float* __restrict__ out_feats,        // [B * K * 8, D]
    int B, int K, int L_sh, int D)
{
    int row = blockIdx.x; // 0 .. B * K * 8 - 1
    if (row >= B * K * WF2_NCARDS) return;
    int p = row & 7;
    int seq = row >> 3;   // b * K + j
    int j = seq % K;

    int s0 = (p * L_sh) / WF2_NCARDS;
    int s1 = ((p + 1) * L_sh) / WF2_NCARDS;
    if (s1 <= s0) s1 = s0 + 1;
    if (s1 > L_sh) s1 = L_sh;
    int len_p = s1 - s0;
    int s_end = s1 - 1;
    float inv_len = 0.5f / (float)len_p;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = s0; s < s1; ++s) {
            size_t idx = ((size_t)seq * L_sh + (size_t)s) * D + (size_t)d;
            acc += x_top[idx] + 0.5f * x_mid[idx];
        }
        size_t idx_end = ((size_t)seq * L_sh + (size_t)s_end) * D + (size_t)d;
        float v_end = x_top[idx_end] + 0.5f * x_mid[idx_end];
        out_feats[(size_t)row * D + (size_t)d] =
            inv_len * acc + 0.5f * v_end + slot_emb[p * D + d] + rec_emb[j * D + d];
    }
}

__global__ void k_wf2_extract_card_feats_bwd_f32(
    const float* __restrict__ dout_feats, // [B * K * 8, D]
    float* __restrict__ dx_top,           // [B * K, L_sh, D] (written fresh)
    float* __restrict__ dx_mid,           // [B * K, L_sh, D] (written fresh)
    float* __restrict__ dslot_emb_accum,  // [8, D]
    float* __restrict__ drec_emb_out,     // [K, D] (zeroed before launch, atomicAdd)
    int B, int K, int L_sh, int D)
{
    int seq = blockIdx.x; // 0 .. B * K - 1
    if (seq >= B * K) return;
    int j = seq % K;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        for (int p = 0; p < WF2_NCARDS; ++p) {
            int row = seq * WF2_NCARDS + p;
            float g = dout_feats[(size_t)row * D + (size_t)d];
            atomicAdd(&dslot_emb_accum[p * D + d], g);
            atomicAdd(&drec_emb_out[j * D + d], g);

            int s0 = (p * L_sh) / WF2_NCARDS;
            int s1 = ((p + 1) * L_sh) / WF2_NCARDS;
            if (s1 <= s0) s1 = s0 + 1;
            if (s1 > L_sh) s1 = L_sh;
            int len_p = s1 - s0;
            int s_end = s1 - 1;
            float w_mean = 0.5f / (float)len_p;

            for (int s = s0; s < s1; ++s) {
                float mult = w_mean + ((s == s_end) ? 0.5f : 0.0f);
                size_t idx = ((size_t)seq * L_sh + (size_t)s) * D + (size_t)d;
                dx_top[idx] = g * mult;
                dx_mid[idx] = g * (0.5f * mult);
            }
        }
    }
}

__global__ void k_wf2_tanh_fwd_f32(const float* __restrict__ x, float* __restrict__ y, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = tanhf(x[i]);
}

__global__ void k_wf2_tanh_bwd_f32(
    const float* __restrict__ y, const float* __restrict__ dy, float* __restrict__ dx, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float t = y[i];
        dx[i] = dy[i] * (1.0f - t * t);
    }
}

__global__ void k_wf2_add_chair_boundary_pos_fwd_f32(
    const float* __restrict__ x_in,       // [B, T, D]
    const float* __restrict__ pos_emb16,  // [16, D]
    float* __restrict__ y_out,            // [B, T, D]
    int B, int T, int D)
{
    int bt = blockIdx.x;
    if (bt >= B * T) return;
    int t = bt % T;
    int p = (t < 15) ? t : 15;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        y_out[(size_t)bt * D + d] = x_in[(size_t)bt * D + d] + pos_emb16[p * D + d];
    }
}

__global__ void k_wf2_add_chair_boundary_pos_bwd_f32(
    const float* __restrict__ dy,         // [B, T, D]
    float* __restrict__ dpos_emb16_accum, // [16, D]
    int B, int T, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (d >= D || b >= B) return;
    float acc[16];
    #pragma unroll
    for (int p = 0; p < 16; ++p) acc[p] = 0.0f;
    for (int t = 0; t < T; ++t) {
        int p = (t < 15) ? t : 15;
        acc[p] += dy[((size_t)b * T + t) * D + d];
    }
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        atomicAdd(&dpos_emb16_accum[p * D + d], acc[p]);
    }
}

__global__ void k_wf2_permute_cards_doc_f32(
    const float* __restrict__ src, // [B, stride]
    float* __restrict__ dst,       // [B, stride]
    int B, int stride, int doc_shift, int reverse_dir)
{
    size_t tot = (size_t)B * stride;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int b = (int)(idx / (size_t)stride);
    int rem = (int)(idx - (size_t)b * stride);
    int src_b = reverse_dir ? ((b + B - (doc_shift % B)) % B) : ((b + doc_shift) % B);
    dst[idx] = src[(size_t)src_b * stride + rem];
}

// 1 Block = 1 Warp (32 threads) = 1 (b, t) Target byte across j = 0 .. K-1 (64-dim Whiteboard: 2 floats/thread)
__global__ void k_wf2_epistemic_council_fwd_f32(
    const float* __restrict__ chair_qu,   // [B * T, 65] (q_raw[64], u0_l[1])
    const float* __restrict__ cards_vkq,  // [B * K * 8, 192] (already tanh-squashed v[64], k[64], qhop[64])
    const float* __restrict__ cards_gate, // [B * K * 8, 3]   (g1, g2, g3)
    const float* __restrict__ bias4,      // [4]              (b_u0, b_alpha, b_beta, b_eta)
    float* __restrict__ mu_stages,        // [B * K * T, 64]
    float* __restrict__ u_stages,         // [B * K * T]
    float* __restrict__ act_stages,       // [B * K * T]
    int B, int K, int T, int mute)
{
    int bt = blockIdx.x;
    int u = threadIdx.x & 31;
    if (bt >= B * T) return;

    int b = bt / T;
    int t = bt - b * T;

    float b_u0    = bias4[0];
    float b_alpha = bias4[1];
    float b_beta  = bias4[2];
    float b_eta   = bias4[3];

    float mu0 = 0.0f;
    float mu1 = 0.0f;
    float q0  = tanhf(chair_qu[(size_t)bt * 65 + u]);
    float q1  = tanhf(chair_qu[(size_t)bt * 65 + 32 + u]);
    float u0_sig = wf_sigmoid(chair_qu[(size_t)bt * 65 + 64] + b_u0);
    float U_cur = (mute != 0) ? 0.0f : u0_sig;

    const float c_att = 0.35f;      // 2.8 / sqrt(64)
    const float c_nov = 0.015625f;  // 1 / 64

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

        float diff0 = vj0 - mu0;
        float diff1 = vj1 - mu1;
        float d_nov = c_nov * wf_warp_sum(diff0 * diff0 + diff1 * diff1);

        float s1 = wf_sigmoid(g1 + b_alpha + r_res);
        float s2 = wf_sigmoid(g2 + b_beta + 0.5f * r_res + d_nov);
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

__global__ void k_wf2_epistemic_council_bwd_f32(
    const float* __restrict__ chair_qu,      // [B * T, 65]
    const float* __restrict__ cards_vkq,     // [B * K * 8, 192]
    const float* __restrict__ cards_gate,    // [B * K * 8, 3]
    const float* __restrict__ bias4,         // [4]
    const float* __restrict__ dmu_stages,    // [B * K * T, 64]
    float* __restrict__ dchair_qu_out,       // [B * T, 65]
    float* __restrict__ dcards_vkq_accum,    // [B * K * 8, 192] (atomicAdd)
    float* __restrict__ dcards_gate_accum,   // [B * K * 8, 3]   (atomicAdd)
    float* __restrict__ dbias4_accum,        // [4]              (atomicAdd)
    int B, int K, int T, int mute, float speak_fee_per_bt)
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

    float b_u0    = bias4[0];
    float b_alpha = bias4[1];
    float b_beta  = bias4[2];
    float b_eta   = bias4[3];

    float q_init0 = tanhf(chair_qu[(size_t)bt * 65 + u]);
    float q_init1 = tanhf(chair_qu[(size_t)bt * 65 + 32 + u]);
    float u0_sig  = wf_sigmoid(chair_qu[(size_t)bt * 65 + 64] + b_u0);

    sm_mu[0][u]      = 0.0f;
    sm_mu[0][32 + u] = 0.0f;
    sm_q[0][u]       = q_init0;
    sm_q[0][32 + u]  = q_init1;
    if (u == 0) sm_U[0] = u0_sig;
    __syncwarp();

    const float c_att = 0.35f;
    const float c_nov = 0.015625f;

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

        float diff0 = vj0 - mu0;
        float diff1 = vj1 - mu1;
        float d_nov = c_nov * wf_warp_sum(diff0 * diff0 + diff1 * diff1);
        float s1 = wf_sigmoid(g1 + b_alpha + r_res);
        float s2 = wf_sigmoid(g2 + b_beta + 0.5f * r_res + d_nov);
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
    float db1_acc = 0.0f, db2_acc = 0.0f, db3_acc = 0.0f;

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

        float diff0 = vj0 - mu0;
        float diff1 = vj1 - mu1;
        float d_nov = c_nov * wf_warp_sum(diff0 * diff0 + diff1 * diff1);
        float s1 = wf_sigmoid(g1 + b_alpha + r_res);
        float s2 = wf_sigmoid(g2 + b_beta + 0.5f * r_res + d_nov);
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
        float dvj0 = dmu0 * g_eff;
        float dvj1 = dmu1 * g_eff;
        float dmu_prev0 = dmu0 * (1.0f - g_eff);
        float dmu_prev1 = dmu1 * (1.0f - g_eff);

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
        float ddiff0 = (2.0f * c_nov * dd_nov) * diff0;
        float ddiff1 = (2.0f * c_nov * dd_nov) * diff1;
        dvj0 += ddiff0;
        dvj1 += ddiff1;
        dmu_prev0 -= ddiff0;
        dmu_prev1 -= ddiff1;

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
        atomicAdd(&dbias4_accum[0], du0_l);
        atomicAdd(&dbias4_accum[1], db1_acc);
        atomicAdd(&dbias4_accum[2], db2_acc);
        atomicAdd(&dbias4_accum[3], db3_acc);
    }
}

__global__ void k_wf2_gather_stage_mu_fwd_f32(
    const float* __restrict__ mu_stages, // [B * K * T, 64]
    const float* __restrict__ u_stages,  // [B * K * T]
    float* __restrict__ mu_sel_out,      // [B * T, 64]
    double* __restrict__ avg_spk_acc,    // optional scalar f64
    int B, int K, int T, int fixed_stage_j, float early_exit_tau, float inv_bt)
{
    int bt = blockIdx.x;
    if (bt >= B * T) return;
    int b = bt / T;
    int t = bt - b * T;

    int chosen_j = (fixed_stage_j >= 0 && fixed_stage_j < K) ? fixed_stage_j : (K - 1);
    if (early_exit_tau > 0.0f) {
        chosen_j = K - 1;
        for (int j = 0; j < K; ++j) {
            size_t rj = ((size_t)b * K + (size_t)j) * T + (size_t)t;
            if (u_stages[rj] < early_exit_tau) {
                chosen_j = j;
                break;
            }
        }
    }
    size_t r_sel = ((size_t)b * K + (size_t)chosen_j) * T + (size_t)t;
    for (int d = threadIdx.x; d < 64; d += blockDim.x) {
        mu_sel_out[(size_t)bt * 64 + d] = mu_stages[r_sel * 64 + d];
    }
    if (threadIdx.x == 0 && avg_spk_acc != nullptr) {
        atomicAdd(avg_spk_acc, (double)(chosen_j + 1) * (double)inv_bt);
    }
}

__global__ void k_wf2_scatter_stage_mu_bwd_f32(
    const float* __restrict__ dmu_sel,   // [B * T, 64]
    float* __restrict__ dmu_stages_acc,  // [B * K * T, 64]
    int B, int K, int T, int fixed_stage_j, float scale)
{
    int bt = blockIdx.x;
    if (bt >= B * T) return;
    int b = bt / T;
    int t = bt - b * T;
    int j = (fixed_stage_j >= 0 && fixed_stage_j < K) ? fixed_stage_j : (K - 1);
    size_t r_sel = ((size_t)b * K + (size_t)j) * T + (size_t)t;
    for (int d = threadIdx.x; d < 64; d += blockDim.x) {
        dmu_stages_acc[r_sel * 64 + d] += scale * dmu_sel[(size_t)bt * 64 + d];
    }
}

__global__ void k_wf2_bilinear_spell_fwd_f32(
    const float* __restrict__ ctx_proj, // [rows, D]
    const float* __restrict__ b_ctx,    // [D]
    const float* __restrict__ ev_proj,  // [rows, D]
    float* __restrict__ z_out,          // [rows, D]
    int rows, int D)
{
    size_t tot = (size_t)rows * D;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tot) return;
    int d = (int)(i % (size_t)D);
    float c = ctx_proj[i] + b_ctx[d];
    float sig = wf_sigmoid(c);
    float silu_c = c * sig;
    z_out[i] = silu_c * ev_proj[i];
}

__global__ void k_wf2_bilinear_spell_bwd_f32(
    const float* __restrict__ ctx_proj,   // [rows, D]
    const float* __restrict__ b_ctx,      // [D]
    const float* __restrict__ ev_proj,    // [rows, D]
    const float* __restrict__ dz_in,      // [rows, D]
    float* __restrict__ dctx_accum,       // [rows, D] (accumulates!)
    float* __restrict__ dev_out,          // [rows, D] (written fresh)
    int rows, int D, int accum_ctx)
{
    size_t tot = (size_t)rows * D;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tot) return;
    int d = (int)(i % (size_t)D);
    float c = ctx_proj[i] + b_ctx[d];
    float sig = wf_sigmoid(c);
    float silu_c = c * sig;
    float dsilu = sig * (1.0f + c * (1.0f - sig));
    float dz = dz_in[i];
    dev_out[i] = dz * silu_c;
    if (accum_ctx != 0) {
        float dc = dz * ev_proj[i] * dsilu;
        dctx_accum[i] += dc;
    }
}

// Fast 1-Block-per-Column Warp Reduction for `db_ctx` (Zero Global Atomic Contention!)
__global__ void k_wf2_bilinear_dbctx_reduce_f32(
    const float* __restrict__ ctx_proj,
    const float* __restrict__ b_ctx,
    const float* __restrict__ ev_proj,
    const float* __restrict__ dz_in,
    float* __restrict__ db_ctx_accum,
    int rows, int D)
{
    __shared__ float sm_w[8];
    int d = blockIdx.x;
    if (d >= D) return;
    float bc = b_ctx[d];
    float acc = 0.0f;
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        size_t i = (size_t)r * D + d;
        float c = ctx_proj[i] + bc;
        float sig = wf_sigmoid(c);
        float dsilu = sig * (1.0f + c * (1.0f - sig));
        acc += dz_in[i] * ev_proj[i] * dsilu;
    }
    acc = wf_warp_sum(acc);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) sm_w[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm_w[lane] : 0.0f;
        v = wf_warp_sum(v);
        if (lane == 0) db_ctx_accum[d] += v;
    }
}


} // namespace
