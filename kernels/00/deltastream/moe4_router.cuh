#pragma once
#include "00/common.cuh"

// =============================================================================
// 5. 4-Expert Key-Query Aligned Memory MoE Router Kernels (`MESKV x2 + MESTPR x2`)
// =============================================================================

__global__ void k_moe4_prep_fwd(
    const float* __restrict__ z_fam_raw,
    const float* __restrict__ b_fam,
    const float* __restrict__ k_kv,
    const float* __restrict__ q_kv,
    const float* __restrict__ beta_kv_raw,
    const float* __restrict__ q1_tpr,
    const float* __restrict__ w_kv_sh,
    const float* __restrict__ w_tpr_sh,
    float* __restrict__ probs4_out,       // [rows, 4]: (pk, skw, skr, str_r)
    float* __restrict__ beta_kv_routed,   // [rows, h_kv]
    float* __restrict__ gates_sum4_accum, // [4] optional atomic accumulator
    float b_fam_bal, float b_kv_bal, float b_tpr_bal,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= rows) return;

    int hd_kv = d_kv / h_kv;
    int n_pairs = h_kv >> 1;
    int d_te = d_tpr >> 1;

    float pk = 1.0f / (1.0f + expf(-(z_fam_raw[n] + b_fam[0] + b_fam_bal)));
    float pt = 1.0f - pk;

    const float* kk = k_kv + (size_t)n * d_kv;
    const float* qk = q_kv + (size_t)n * d_kv;
    float dot_kw = b_kv_bal;
    float dot_qr = b_kv_bal;
    for (int p = 0; p < n_pairs; ++p) {
        int c_ev = (2 * p) * hd_kv;
        int c_od = (2 * p + 1) * hd_kv;
        int w_off = p * hd_kv;
        for (int m = 0; m < hd_kv; ++m) {
            float wks = w_kv_sh[w_off + m];
            dot_kw += (kk[c_ev + m] + kk[c_od + m]) * wks;
            dot_qr += (qk[c_ev + m] + qk[c_od + m]) * wks;
        }
    }
    float skw = 1.0f / (1.0f + expf(-dot_kw));
    float skr = 1.0f / (1.0f + expf(-dot_qr));

    const float* qt = q1_tpr + (size_t)n * d_tpr;
    float dot_tr = b_tpr_bal;
    for (int j = 0; j < d_te; ++j) {
        dot_tr += (qt[j] + qt[d_te + j]) * w_tpr_sh[j];
    }
    float str_r = 1.0f / (1.0f + expf(-dot_tr));

    probs4_out[n * 4 + 0] = pk;
    probs4_out[n * 4 + 1] = skw;
    probs4_out[n * 4 + 2] = skr;
    probs4_out[n * 4 + 3] = str_r;

    // Negative-only shard write attenuation: never boosts noise tokens above beta_kv_raw!
    // Even heads -> MESKV #0, Odd heads -> MESKV #1 (each expert gets symmetric zero-decay + recency heads).
    float att0 = -2.0f * (1.0f - skw);
    float att1 = -2.0f * skw;
    for (int h = 0; h < h_kv; ++h) {
        beta_kv_routed[n * h_kv + h] = beta_kv_raw[n * h_kv + h] + (((h & 1) == 0) ? att0 : att1);
    }

    if (gates_sum4_accum != nullptr) {
        atomicAdd(&gates_sum4_accum[0], pk * skr);
        atomicAdd(&gates_sum4_accum[1], pk * (1.0f - skr));
        atomicAdd(&gates_sum4_accum[2], pt * str_r);
        atomicAdd(&gates_sum4_accum[3], pt * (1.0f - str_r));
    }
}

__global__ void k_moe4_combine_fwd(
    const float* __restrict__ y_kv,
    const float* __restrict__ y_tpr,
    const float* __restrict__ probs4,
    float* __restrict__ y_comb,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    int d = d_kv + d_tpr;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * d) return;

    int n = (int)(idx / d);
    int c = (int)(idx % d);
    int hd_kv = d_kv / h_kv;
    int d_te = d_tpr >> 1;

    float pk = probs4[n * 4 + 0];
    float skr = probs4[n * 4 + 2];
    float str_r = probs4[n * 4 + 3];
    float pt = 1.0f - pk;

    float val;
    if (c < d_kv) {
        int h = c / hd_kv;
        float g_kv = ((h & 1) == 0) ? (4.0f * pk * skr) : (4.0f * pk * (1.0f - skr));
        val = g_kv * y_kv[(size_t)n * d_kv + c];
    } else if (c < d_kv + d_te) {
        val = (4.0f * pt * str_r) * y_tpr[(size_t)n * d_tpr + (c - d_kv)];
    } else {
        val = (4.0f * pt * (1.0f - str_r)) * y_tpr[(size_t)n * d_tpr + (c - d_kv)];
    }
    y_comb[idx] = val;
}

__global__ void k_moe4_split_dy(
    const float* __restrict__ dy_comb,
    const float* __restrict__ probs4,
    float* __restrict__ dy_kv,
    float* __restrict__ dy_tpr,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    int d = d_kv + d_tpr;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * d) return;

    int n = (int)(idx / d);
    int c = (int)(idx % d);
    int hd_kv = d_kv / h_kv;
    int d_te = d_tpr >> 1;

    float pk = probs4[n * 4 + 0];
    float skr = probs4[n * 4 + 2];
    float str_r = probs4[n * 4 + 3];
    float pt = 1.0f - pk;
    float dy = dy_comb[idx];

    if (c < d_kv) {
        int h = c / hd_kv;
        float g_kv = ((h & 1) == 0) ? (4.0f * pk * skr) : (4.0f * pk * (1.0f - skr));
        dy_kv[(size_t)n * d_kv + c] = g_kv * dy;
    } else if (c < d_kv + d_te) {
        dy_tpr[(size_t)n * d_tpr + (c - d_kv)] = (4.0f * pt * str_r) * dy;
    } else {
        dy_tpr[(size_t)n * d_tpr + (c - d_kv)] = (4.0f * pt * (1.0f - str_r)) * dy;
    }
}

__global__ void k_moe4_router_bwd(
    const float* __restrict__ dy_comb,
    const float* __restrict__ y_kv,
    const float* __restrict__ y_tpr,
    const float* __restrict__ probs4,
    const float* __restrict__ k_kv,
    const float* __restrict__ q_kv,
    const float* __restrict__ q1_tpr,
    const float* __restrict__ dbeta_kv_routed,
    const float* __restrict__ w_kv_sh,
    const float* __restrict__ w_tpr_sh,
    float* __restrict__ dz_fam_out,
    float* __restrict__ db_fam_accum,
    float* __restrict__ dw_kv_sh_accum,
    float* __restrict__ dw_tpr_sh_accum,
    float* __restrict__ dq_kv_inout,
    float* __restrict__ dk_kv_inout,
    float* __restrict__ dq1_tpr_inout,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= rows) return;

    int d = d_kv + d_tpr;
    int hd_kv = d_kv / h_kv;
    int n_pairs = h_kv >> 1;
    int d_te = d_tpr >> 1;

    float pk = probs4[n * 4 + 0];
    float skw = probs4[n * 4 + 1];
    float skr = probs4[n * 4 + 2];
    float str_r = probs4[n * 4 + 3];
    float pt = 1.0f - pk;

    const float* dyc = dy_comb + (size_t)n * d;
    const float* yk = y_kv + (size_t)n * d_kv;
    const float* yt = y_tpr + (size_t)n * d_tpr;

    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    for (int h = 0; h < h_kv; ++h) {
        int base_h = h * hd_kv;
        float acc = 0.0f;
        for (int m = 0; m < hd_kv; ++m) {
            acc += dyc[base_h + m] * yk[base_h + m];
        }
        if ((h & 1) == 0) dot0 += acc;
        else dot1 += acc;
    }
    for (int j = 0; j < d_te; ++j) {
        dot2 += dyc[d_kv + j] * yt[j];
        dot3 += dyc[d_kv + d_te + j] * yt[d_te + j];
    }
    float dg0 = 4.0f * dot0;
    float dg1 = 4.0f * dot1;
    float dg2 = 4.0f * dot2;
    float dg3 = 4.0f * dot3;

    float dp_kv = dg0 * skr + dg1 * (1.0f - skr) - dg2 * str_r - dg3 * (1.0f - str_r);
    float ds_kv0_r = pk * (dg0 - dg1);
    float ds_tpr0_r = pt * (dg2 - dg3);

    float s_ev = 0.0f, s_od = 0.0f;
    for (int h = 0; h < h_kv; ++h) {
        if ((h & 1) == 0) s_ev += dbeta_kv_routed[n * h_kv + h];
        else s_od += dbeta_kv_routed[n * h_kv + h];
    }
    float ds_kv0_w = 2.0f * (s_ev - s_od);

    float dz_fam = dp_kv * pk * pt;
    dz_fam_out[n] = dz_fam;
    atomicAdd(&db_fam_accum[0], dz_fam);

    float dz_kr = ds_kv0_r * skr * (1.0f - skr);
    float dz_kw = ds_kv0_w * skw * (1.0f - skw);
    const float* kk = k_kv + (size_t)n * d_kv;
    const float* qk = q_kv + (size_t)n * d_kv;
    float* dqk = dq_kv_inout + (size_t)n * d_kv;
    float* dkk = dk_kv_inout + (size_t)n * d_kv;

    for (int p = 0; p < n_pairs; ++p) {
        int c_ev = (2 * p) * hd_kv;
        int c_od = (2 * p + 1) * hd_kv;
        int w_off = p * hd_kv;
        for (int m = 0; m < hd_kv; ++m) {
            float wks = w_kv_sh[w_off + m];
            float uqr = qk[c_ev + m] + qk[c_od + m];
            float ukw = kk[c_ev + m] + kk[c_od + m];
            atomicAdd(&dw_kv_sh_accum[w_off + m], dz_kr * uqr + dz_kw * ukw);
            float gq = dz_kr * wks;
            float gk = dz_kw * wks;
            dqk[c_ev + m] += gq;
            dqk[c_od + m] += gq;
            dkk[c_ev + m] += gk;
            dkk[c_od + m] += gk;
        }
    }

    float dz_tr = ds_tpr0_r * str_r * (1.0f - str_r);
    const float* qt = q1_tpr + (size_t)n * d_tpr;
    float* dqt = dq1_tpr_inout + (size_t)n * d_tpr;
    for (int j = 0; j < d_te; ++j) {
        float wts = w_tpr_sh[j];
        float uqt = qt[j] + qt[d_te + j];
        atomicAdd(&dw_tpr_sh_accum[j], dz_tr * uqt);
        float gqt = dz_tr * wts;
        dqt[j] += gqt;
        dqt[d_te + j] += gqt;
    }
}

extern "C" {

void galois_cuda_moe4_prep_fwd_f32(
    const float* z_fam_raw, const float* b_fam,
    const float* k_kv, const float* q_kv, const float* beta_kv_raw,
    const float* q1_tpr, const float* w_kv_sh, const float* w_tpr_sh,
    float* probs4_out, float* beta_kv_routed, float* gates_sum4_accum,
    float b_fam_bal, float b_kv_bal, float b_tpr_bal,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    k_moe4_prep_fwd<<<(rows + 255) / 256, 256>>>(
        z_fam_raw, b_fam, k_kv, q_kv, beta_kv_raw, q1_tpr, w_kv_sh, w_tpr_sh,
        probs4_out, beta_kv_routed, gates_sum4_accum,
        b_fam_bal, b_kv_bal, b_tpr_bal, rows, d_kv, h_kv, d_tpr);
}

void galois_cuda_moe4_combine_fwd_f32(
    const float* y_kv, const float* y_tpr, const float* probs4,
    float* y_comb, int rows, int d_kv, int h_kv, int d_tpr)
{
    size_t tot = (size_t)rows * (d_kv + d_tpr);
    k_moe4_combine_fwd<<<(int)((tot + 255) / 256), 256>>>(
        y_kv, y_tpr, probs4, y_comb, rows, d_kv, h_kv, d_tpr);
}

void galois_cuda_moe4_split_dy_f32(
    const float* dy_comb, const float* probs4,
    float* dy_kv, float* dy_tpr, int rows, int d_kv, int h_kv, int d_tpr)
{
    size_t tot = (size_t)rows * (d_kv + d_tpr);
    k_moe4_split_dy<<<(int)((tot + 255) / 256), 256>>>(
        dy_comb, probs4, dy_kv, dy_tpr, rows, d_kv, h_kv, d_tpr);
}

void galois_cuda_moe4_router_bwd_f32(
    const float* dy_comb, const float* y_kv, const float* y_tpr, const float* probs4,
    const float* k_kv, const float* q_kv, const float* q1_tpr,
    const float* dbeta_kv_routed, const float* w_kv_sh, const float* w_tpr_sh,
    float* dz_fam_out, float* db_fam_accum, float* dw_kv_sh_accum, float* dw_tpr_sh_accum,
    float* dq_kv_inout, float* dk_kv_inout, float* dq1_tpr_inout,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    k_moe4_router_bwd<<<(rows + 255) / 256, 256>>>(
        dy_comb, y_kv, y_tpr, probs4, k_kv, q_kv, q1_tpr,
        dbeta_kv_routed, w_kv_sh, w_tpr_sh,
        dz_fam_out, db_fam_accum, dw_kv_sh_accum, dw_tpr_sh_accum,
        dq_kv_inout, dk_kv_inout, dq1_tpr_inout,
        rows, d_kv, h_kv, d_tpr);
}

} // extern "C"
