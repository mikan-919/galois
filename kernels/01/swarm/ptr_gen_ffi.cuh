#pragma once
#include "00/common.cuh"

namespace {
// =============================================================================
// Pure Galois Phase-Invariant Byte-RGB Copy-Speller (Pointer-Generator Head)
// =============================================================================

constexpr int WF3_DCOPY = 24;
constexpr int WF3_COPY_MAX_STEPS = 64; // Up to 64 * 32 = 2,048 premise bytes per document!

__global__ void k_wf3_pack_copy_keys_fwd_f32(
    const float* __restrict__ k_cur,       // [B * K * S_sh, 3 * 24]
    const float* __restrict__ k_prev,      // [B * K * S_sh, 24]
    const float* __restrict__ prem_rgb,    // [B * K * S_sh, 3]
    float* __restrict__ byte_keys_out,     // [B * K * S_sh * 3, 24]
    float* __restrict__ valid_bytes_out,   // [B * K * S_sh * 3] (-1.0f if pad or <|tag|>, else 0..255)
    int n_seq, int s_sh)
{
    int seq = blockIdx.x; // 0 .. B * K - 1
    int tid = threadIdx.x;
    if (seq >= n_seq) return;

    int l_sh = s_sh * 3;
    const float* pr_seq = prem_rgb + (size_t)seq * s_sh * 3;
    float* vb_seq = valid_bytes_out + (size_t)seq * l_sh;

    // 1. Thread 0 marks valid content bytes (excluding `[32,32,32]` pad pixels and `<|...|>` structural headers!)
    if (tid == 0) {
        bool in_tag = false;
        for (int m = 0; m < s_sh; ++m) {
            int b0 = ((int)pr_seq[m * 3 + 0]) & 255;
            int b1 = ((int)pr_seq[m * 3 + 1]) & 255;
            int b2 = ((int)pr_seq[m * 3 + 2]) & 255;
            bool blank_pix = (b0 == 32 && b1 == 32 && b2 == 32);
            int bs[3] = {b0, b1, b2};
            for (int sub = 0; sub < 3; ++sub) {
                int pos = m * 3 + sub;
                int cur = bs[sub];
                int nxt = (pos + 1 < l_sh) ? (((int)pr_seq[pos + 1]) & 255) : 0;
                if (cur == '<' && nxt == '|') {
                    in_tag = true;
                }
                if (blank_pix || in_tag || cur == '\n') {
                    vb_seq[pos] = -1.0f;
                } else {
                    vb_seq[pos] = (float)cur;
                }
                if (in_tag && cur == '>') {
                    in_tag = false;
                }
            }
        }
    }

    // 2. Pack `tanh(k_cur[m, sub] + k_prev[m - 1])` across all `s_sh * 3 * 24` elements
    int tot = s_sh * 3 * WF3_DCOPY;
    for (int idx = tid; idx < tot; idx += blockDim.x) {
        int d = idx % WF3_DCOPY;
        int rem = idx / WF3_DCOPY;
        int sub = rem % 3;
        int m = rem / 3;
        size_t pix_row = (size_t)seq * s_sh + (size_t)m;
        float v = k_cur[pix_row * (3 * WF3_DCOPY) + sub * WF3_DCOPY + d];
        if (m > 0) {
            v += k_prev[(pix_row - 1) * WF3_DCOPY + d];
        }
        byte_keys_out[((size_t)seq * l_sh + (size_t)(m * 3 + sub)) * WF3_DCOPY + d] = tanhf(v);
    }
}

__global__ void k_wf3_pack_copy_keys_bwd_f32(
    const float* __restrict__ byte_keys,   // [n_seq * l_sh, 24]
    const float* __restrict__ dbyte_keys,  // [n_seq * l_sh, 24]
    float* __restrict__ dk_cur_out,        // [n_seq * s_sh, 72]
    float* __restrict__ dk_prev_out,       // [n_seq * s_sh, 24]
    int n_seq, int s_sh)
{
    int seq = blockIdx.x;
    int tid = threadIdx.x;
    if (seq >= n_seq) return;

    int l_sh = s_sh * 3;
    int tot_pix_d = s_sh * WF3_DCOPY;
    for (int idx = tid; idx < tot_pix_d; idx += blockDim.x) {
        int d = idx % WF3_DCOPY;
        int m = idx / WF3_DCOPY;
        size_t pix_row = (size_t)seq * s_sh + (size_t)m;

        for (int sub = 0; sub < 3; ++sub) {
            size_t b_off = ((size_t)seq * l_sh + (size_t)(m * 3 + sub)) * WF3_DCOPY + d;
            float y = byte_keys[b_off];
            float dy = dbyte_keys[b_off] * (1.0f - y * y);
            dk_cur_out[pix_row * (3 * WF3_DCOPY) + sub * WF3_DCOPY + d] = dy;
        }

        float dp = 0.0f;
        if (m + 1 < s_sh) {
            for (int sub = 0; sub < 3; ++sub) {
                size_t b_next = ((size_t)seq * l_sh + (size_t)((m + 1) * 3 + sub)) * WF3_DCOPY + d;
                float yn = byte_keys[b_next];
                dp += dbyte_keys[b_next] * (1.0f - yn * yn);
            }
        }
        dk_prev_out[pix_row * WF3_DCOPY + d] = dp;
    }
}

__global__ void k_wf3_ptr_gen_ce_bwd_f32(
    const float* __restrict__ logits,          // [rows_pix, vocab_pad]
    const float* __restrict__ rgb_targets,     // [rows_pix, 3]
    const float* __restrict__ rgb_weights,     // [rows_pix, 3] or nullptr
    const float* __restrict__ q_raw,           // [rows_pix, 24]
    const float* __restrict__ gate_logits,     // [rows_pix]
    const float* __restrict__ scale_q_c,       // [24]
    const float* __restrict__ bias_q_c,        // [24]
    const float* __restrict__ b_gate_all,      // [3]
    const float* __restrict__ seat_bias,       // [8]
    const float* __restrict__ byte_keys,       // [B, K * L_sh, 24]
    const float* __restrict__ valid_bytes,     // [B, K * L_sh]
    double* __restrict__ loss_acc_out,         // scalar f64 or nullptr
    float* __restrict__ dlogits_out,           // [rows_pix, vocab_pad] or nullptr
    float* __restrict__ dq_raw_out,            // [rows_pix, 24] or nullptr
    float* __restrict__ dgate_logits_out,      // [rows_pix] or nullptr
    float* __restrict__ dscale_q_c_accum,      // [24] or nullptr
    float* __restrict__ dbias_q_c_accum,       // [24] or nullptr
    float* __restrict__ db_gate_all_accum,     // [3] or nullptr
    float* __restrict__ dseat_bias_accum,      // [8] or nullptr
    float* __restrict__ dbyte_keys_accum,      // [B, K * L_sh, 24] or nullptr
    int B, int K, int S_tgt, int L_sh, int active_k, int vocab_pad, int c_chan,
    float inv_denom, float grad_scale, float aux_lambda, int mute)
{
    __shared__ float sm_q[WF3_DCOPY];

    int row = blockIdx.x;
    int lane = threadIdx.x & 31;
    int rows_pix = B * S_tgt;
    if (row >= rows_pix) return;

    float w_row = (rgb_weights != nullptr) ? rgb_weights[(size_t)row * 3 + c_chan] : 1.0f;
    if (w_row == 0.0f) {
        if (dlogits_out != nullptr) {
            float* dl = dlogits_out + (size_t)row * vocab_pad;
            for (int v = lane; v < vocab_pad; v += 32) dl[v] = 0.0f;
        }
        if (dq_raw_out != nullptr && lane < WF3_DCOPY) {
            dq_raw_out[(size_t)row * WF3_DCOPY + lane] = 0.0f;
        }
        if (dgate_logits_out != nullptr && lane == 0) {
            dgate_logits_out[row] = 0.0f;
        }
        return;
    }

    int b = row / S_tgt;
    int tgt = ((int)rgb_targets[(size_t)row * 3 + c_chan]) & 255;
    const float* lr = logits + (size_t)row * vocab_pad;

    // 1. Vocab Softmax over `0..255`
    float z_v[8];
    float mx_v = -1e30f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        float val = lr[u * 32 + lane];
        z_v[u] = val;
        mx_v = fmaxf(mx_v, val);
    }
    mx_v = wf_warp_max(mx_v);
    float sum_v = 0.0f;
    float p_v[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        float e = expf(z_v[u] - mx_v);
        p_v[u] = e;
        sum_v += e;
    }
    sum_v = wf_warp_sum(sum_v);
    float inv_sv = 1.0f / fmaxf(sum_v, 1e-20f);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        p_v[u] *= inv_sv;
    }
    float p_v_tgt = __shfl_sync(0xffffffff, p_v[tgt >> 5], tgt & 31);

    int tot_prem = K * L_sh;
    int n_active = active_k * L_sh;
    if (n_active > tot_prem) n_active = tot_prem;
    if (n_active > WF3_COPY_MAX_STEPS * 32) n_active = WF3_COPY_MAX_STEPS * 32;
    int n_steps = (n_active + 31) >> 5;

    if (lane < WF3_DCOPY) {
        sm_q[lane] = scale_q_c[lane] * q_raw[(size_t)row * WF3_DCOPY + lane] + bias_q_c[lane];
    }
    __syncwarp();

    float a_reg[WF3_COPY_MAX_STEPS];
    short vb_reg[WF3_COPY_MAX_STEPS];
    float mx_a = -1e30f;

    if (mute == 0 && n_active > 0) {
        const float* bk_b = byte_keys + (size_t)b * tot_prem * WF3_DCOPY;
        const float* vb_b = valid_bytes + (size_t)b * tot_prem;
        for (int st = 0; st < n_steps; ++st) {
            int i = st * 32 + lane;
            int vb = (i < n_active) ? (int)vb_b[i] : -1;
            vb_reg[st] = (short)vb;
            if (vb >= 0) {
                const float* kp = bk_b + (size_t)i * WF3_DCOPY;
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < WF3_DCOPY; ++d) {
                    dot += sm_q[d] * kp[d];
                }
                int sj = (i / L_sh);
                if (sj > 7) sj = 7;
                float sc = 0.25f * dot + seat_bias[sj];
                a_reg[st] = sc;
                mx_a = fmaxf(mx_a, sc);
            } else {
                a_reg[st] = -1e30f;
            }
        }
        mx_a = wf_warp_max(mx_a);
    }

    float mult = w_row * inv_denom * grad_scale;

    if (mute != 0 || mx_a < -1e20f) {
        // Pure Vocab fallback (e.g. Mute pass or all-blank seats)
        if (loss_acc_out != nullptr && lane == 0) {
            double nll = -(double)logf(fmaxf(p_v_tgt, 1e-20f));
            atomicAdd(loss_acc_out, nll * (double)(w_row * inv_denom));
        }
        if (dlogits_out != nullptr) {
            float* dl = dlogits_out + (size_t)row * vocab_pad;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                int v = u * 32 + lane;
                dl[v] = mult * (p_v[u] - ((v == tgt) ? 1.0f : 0.0f));
            }
            for (int v = 256 + lane; v < vocab_pad; v += 32) dl[v] = 0.0f;
        }
        if (dq_raw_out != nullptr && lane < WF3_DCOPY) {
            dq_raw_out[(size_t)row * WF3_DCOPY + lane] = 0.0f;
        }
        if (dgate_logits_out != nullptr && lane == 0) {
            dgate_logits_out[row] = 0.0f;
        }
        return;
    }

    // 2. Normalize Pointer Softmax `a_i` & gather `p_copy_tgt`
    float sum_a = 0.0f;
    for (int st = 0; st < n_steps; ++st) {
        float e = (vb_reg[st] >= 0) ? expf(a_reg[st] - mx_a) : 0.0f;
        a_reg[st] = e;
        sum_a += e;
    }
    sum_a = wf_warp_sum(sum_a);
    float inv_sa = 1.0f / fmaxf(sum_a, 1e-20f);

    float pc_lane = 0.0f;
    int hit_lane = 0;
    for (int st = 0; st < n_steps; ++st) {
        a_reg[st] *= inv_sa;
        if ((int)vb_reg[st] == tgt) {
            pc_lane += a_reg[st];
            hit_lane = 1;
        }
    }
    float p_copy_tgt = wf_warp_sum(pc_lane);
    int any_hit = (__any_sync(0xffffffff, hit_lane != 0) && tgt >= 33) ? 1 : 0;

    float g = wf_sigmoid(gate_logits[row] + b_gate_all[c_chan]);
    float p_mix = fmaxf((1.0f - g) * p_v_tgt + g * p_copy_tgt, 1e-20f);

    if (loss_acc_out != nullptr && lane == 0) {
        double nll = -(double)logf(p_mix);
        if (any_hit != 0 && aux_lambda > 0.0f) {
            nll -= (double)aux_lambda * (double)logf(p_copy_tgt + 1e-4f);
        }
        atomicAdd(loss_acc_out, nll * (double)(w_row * inv_denom));
    }

    if (dlogits_out == nullptr) {
        return;
    }

    // 3. Exact Analytical Backward into Vocab Logits, Copy Gate, Query, and Premise Byte Keys!
    float gamma_v = (1.0f - g) * p_v_tgt / p_mix;
    float* dl = dlogits_out + (size_t)row * vocab_pad;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int v = u * 32 + lane;
        dl[v] = mult * gamma_v * (p_v[u] - ((v == tgt) ? 1.0f : 0.0f));
    }
    for (int v = 256 + lane; v < vocab_pad; v += 32) dl[v] = 0.0f;

    float dgl = mult * (-(p_copy_tgt - p_v_tgt) / p_mix) * g * (1.0f - g);
    if (lane == 0) {
        if (dgate_logits_out != nullptr) dgate_logits_out[row] = dgl;
        if (db_gate_all_accum != nullptr) atomicAdd(&db_gate_all_accum[c_chan], dgl);
    }

    float c_hit = (g / p_mix) + ((any_hit != 0 && aux_lambda > 0.0f) ? (aux_lambda / (p_copy_tgt + 1e-4f)) : 0.0f);
    float dq_acc[WF3_DCOPY];
    #pragma unroll
    for (int d = 0; d < WF3_DCOPY; ++d) dq_acc[d] = 0.0f;

    const float* bk_b = byte_keys + (size_t)b * tot_prem * WF3_DCOPY;
    float* dbk_b = (dbyte_keys_accum != nullptr) ? (dbyte_keys_accum + (size_t)b * tot_prem * WF3_DCOPY) : nullptr;

    for (int st = 0; st < n_steps; ++st) {
        int vb = (int)vb_reg[st];
        if (vb >= 0) {
            int i = st * 32 + lane;
            float ind = (vb == tgt) ? 1.0f : 0.0f;
            float ds = mult * c_hit * a_reg[st] * (p_copy_tgt - ind);
            if (dseat_bias_accum != nullptr) {
                int sj = i / L_sh;
                if (sj > 7) sj = 7;
                atomicAdd(&dseat_bias_accum[sj], ds);
            }
            float ds_sc = 0.25f * ds;
            const float* kp = bk_b + (size_t)i * WF3_DCOPY;
            #pragma unroll
            for (int d = 0; d < WF3_DCOPY; ++d) {
                dq_acc[d] += ds_sc * kp[d];
            }
            if (dbk_b != nullptr) {
                float* dkp = dbk_b + (size_t)i * WF3_DCOPY;
                #pragma unroll
                for (int d = 0; d < WF3_DCOPY; ++d) {
                    atomicAdd(&dkp[d], ds_sc * sm_q[d]);
                }
            }
        }
    }

    #pragma unroll
    for (int d = 0; d < WF3_DCOPY; ++d) {
        float dqd = wf_warp_sum(dq_acc[d]);
        if (lane == d) {
            float qr = q_raw[(size_t)row * WF3_DCOPY + d];
            if (dq_raw_out != nullptr) dq_raw_out[(size_t)row * WF3_DCOPY + d] = dqd * scale_q_c[d];
            if (dscale_q_c_accum != nullptr) atomicAdd(&dscale_q_c_accum[d], dqd * qr);
            if (dbias_q_c_accum != nullptr) atomicAdd(&dbias_q_c_accum[d], dqd);
        }
    }
}

__global__ void k_wf3_ptr_gen_logprobs_f32(
    const float* __restrict__ logits,          // [n_rows, vocab_pad] (n_rows = B * beam_width)
    const float* __restrict__ q_raw,           // [n_rows, 24]
    const float* __restrict__ gate_logits,     // [n_rows]
    const float* __restrict__ scale_q_c,       // [24]
    const float* __restrict__ bias_q_c,        // [24]
    const float* __restrict__ b_gate_all,      // [3]
    const float* __restrict__ seat_bias,       // [8]
    const float* __restrict__ byte_keys,       // [B, K * L_sh, 24]
    const float* __restrict__ valid_bytes,     // [B, K * L_sh]
    float* __restrict__ logprobs_out,          // [n_rows, 256]
    int B, int beam_width, int K, int L_sh, int active_k, int vocab_pad, int c_chan, int mute)
{
    __shared__ float sm_q[WF3_DCOPY];
    __shared__ float sm_pcopy[256];

    int row = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (row >= B * beam_width) return;

    int b = row / beam_width;
    const float* lr = logits + (size_t)row * vocab_pad;

    float z_v[8], p_v[8];
    float mx_v = -1e30f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        float val = lr[u * 32 + lane];
        z_v[u] = val;
        mx_v = fmaxf(mx_v, val);
        sm_pcopy[u * 32 + lane] = 0.0f;
    }
    mx_v = wf_warp_max(mx_v);
    float sum_v = 0.0f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        float e = expf(z_v[u] - mx_v);
        p_v[u] = e;
        sum_v += e;
    }
    sum_v = wf_warp_sum(sum_v);
    float inv_sv = 1.0f / fmaxf(sum_v, 1e-20f);
    #pragma unroll
    for (int u = 0; u < 8; ++u) p_v[u] *= inv_sv;

    int tot_prem = K * L_sh;
    int n_active = active_k * L_sh;
    if (n_active > tot_prem) n_active = tot_prem;
    if (n_active > WF3_COPY_MAX_STEPS * 32) n_active = WF3_COPY_MAX_STEPS * 32;
    int n_steps = (n_active + 31) >> 5;

    if (lane < WF3_DCOPY) {
        sm_q[lane] = scale_q_c[lane] * q_raw[(size_t)row * WF3_DCOPY + lane] + bias_q_c[lane];
    }
    __syncwarp();

    float a_reg[WF3_COPY_MAX_STEPS];
    short vb_reg[WF3_COPY_MAX_STEPS];
    float mx_a = -1e30f;

    if (mute == 0 && n_active > 0) {
        const float* bk_b = byte_keys + (size_t)b * tot_prem * WF3_DCOPY;
        const float* vb_b = valid_bytes + (size_t)b * tot_prem;
        for (int st = 0; st < n_steps; ++st) {
            int i = st * 32 + lane;
            int vb = (i < n_active) ? (int)vb_b[i] : -1;
            vb_reg[st] = (short)vb;
            if (vb >= 0) {
                const float* kp = bk_b + (size_t)i * WF3_DCOPY;
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < WF3_DCOPY; ++d) dot += sm_q[d] * kp[d];
                int sj = i / L_sh;
                if (sj > 7) sj = 7;
                float sc = 0.25f * dot + seat_bias[sj];
                a_reg[st] = sc;
                mx_a = fmaxf(mx_a, sc);
            } else {
                a_reg[st] = -1e30f;
            }
        }
        mx_a = wf_warp_max(mx_a);
    }

    float g = 0.0f;
    if (mute == 0 && mx_a > -1e20f) {
        g = wf_sigmoid(gate_logits[row] + b_gate_all[c_chan]);
        float sum_a = 0.0f;
        for (int st = 0; st < n_steps; ++st) {
            float e = (vb_reg[st] >= 0) ? expf(a_reg[st] - mx_a) : 0.0f;
            a_reg[st] = e;
            sum_a += e;
        }
        sum_a = wf_warp_sum(sum_a);
        float inv_sa = 1.0f / fmaxf(sum_a, 1e-20f);
        for (int st = 0; st < n_steps; ++st) {
            int vb = (int)vb_reg[st];
            if (vb >= 0) {
                atomicAdd(&sm_pcopy[vb & 255], a_reg[st] * inv_sa);
            }
        }
    }
    __syncwarp();

    float* out_r = logprobs_out + (size_t)row * 256;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int v = u * 32 + lane;
        float p_fin = (1.0f - g) * p_v[u] + g * sm_pcopy[v];
        out_r[v] = logf(fmaxf(p_fin, 1e-20f));
    }
}


} // namespace

extern "C" {
void galois_cuda_wf2_extract_card_feats_fwd_f32(
    const float* x_top, const float* x_mid, const float* slot_emb, const float* rec_emb,
    float* out_feats, int b, int k, int l_sh, int d)
{
    int rows = b * k * WF2_NCARDS;
    if (rows <= 0 || d <= 0) return;
    k_wf2_extract_card_feats_fwd_f32<<<rows, 128>>>(x_top, x_mid, slot_emb, rec_emb, out_feats, b, k, l_sh, d);
}

void galois_cuda_wf2_extract_card_feats_bwd_f32(
    const float* dout_feats, float* dx_top, float* dx_mid, float* dslot_emb_accum, float* drec_emb_out,
    int b, int k, int l_sh, int d)
{
    int seqs = b * k;
    if (seqs <= 0 || d <= 0) return;
    k_wf2_extract_card_feats_bwd_f32<<<seqs, 128>>>(dout_feats, dx_top, dx_mid, dslot_emb_accum, drec_emb_out, b, k, l_sh, d);
}

void galois_cuda_wf2_tanh_fwd_f32(const float* x, float* y, size_t n) {
    if (n == 0) return;
    k_wf2_tanh_fwd_f32<<<(int)((n + 255) / 256), 256>>>(x, y, n);
}

void galois_cuda_wf2_tanh_bwd_f32(const float* y, const float* dy, float* dx, size_t n) {
    if (n == 0) return;
    k_wf2_tanh_bwd_f32<<<(int)((n + 255) / 256), 256>>>(y, dy, dx, n);
}

void galois_cuda_wf2_add_chair_boundary_pos_fwd_f32(
    const float* x_in, const float* pos_emb16, float* y_out, int b, int t, int d)
{
    int bt = b * t;
    if (bt <= 0 || d <= 0) return;
    k_wf2_add_chair_boundary_pos_fwd_f32<<<bt, 128>>>(x_in, pos_emb16, y_out, b, t, d);
}

void galois_cuda_wf2_add_chair_boundary_pos_bwd_f32(
    const float* dy, float* dpos_emb16_accum, int b, int t, int d)
{
    if (b * t <= 0 || d <= 0) return;
    dim3 grid((d + 127) / 128, b);
    k_wf2_add_chair_boundary_pos_bwd_f32<<<grid, 128>>>(dy, dpos_emb16_accum, b, t, d);
}

void galois_cuda_wf2_permute_cards_doc_f32(
    const float* src, float* dst, int b, int stride, int doc_shift, int reverse_dir)
{
    size_t tot = (size_t)b * stride;
    if (tot == 0) return;
    k_wf2_permute_cards_doc_f32<<<(int)((tot + 255) / 256), 256>>>(src, dst, b, stride, doc_shift, reverse_dir);
}

void galois_cuda_wf2_epistemic_council_fwd_f32(
    const float* chair_qu, const float* cards_vkq, const float* cards_gate, const float* bias4,
    float* mu_stages, float* u_stages, float* act_stages,
    int b, int k, int t, int mute)
{
    int bt = b * t;
    if (bt <= 0 || k <= 0) return;
    k_wf2_epistemic_council_fwd_f32<<<bt, 32>>>(
        chair_qu, cards_vkq, cards_gate, bias4, mu_stages, u_stages, act_stages, b, k, t, mute);
}

void galois_cuda_wf2_epistemic_council_bwd_f32(
    const float* chair_qu, const float* cards_vkq, const float* cards_gate, const float* bias4,
    const float* dmu_stages,
    float* dchair_qu_out, float* dcards_vkq_accum, float* dcards_gate_accum, float* dbias4_accum,
    int b, int k, int t, int mute, float speak_fee_per_bt)
{
    int bt = b * t;
    if (bt <= 0 || k <= 0) return;
    k_wf2_epistemic_council_bwd_f32<<<bt, 32>>>(
        chair_qu, cards_vkq, cards_gate, bias4, dmu_stages,
        dchair_qu_out, dcards_vkq_accum, dcards_gate_accum, dbias4_accum,
        b, k, t, mute, speak_fee_per_bt);
}

void galois_cuda_wf2_gather_stage_mu_fwd_f32(
    const float* mu_stages, const float* u_stages, float* mu_sel_out, double* avg_spk_acc,
    int b, int k, int t, int fixed_stage_j, float early_exit_tau)
{
    int bt = b * t;
    if (bt <= 0 || k <= 0) return;
    float inv_bt = 1.0f / (float)bt;
    k_wf2_gather_stage_mu_fwd_f32<<<bt, 64>>>(
        mu_stages, u_stages, mu_sel_out, avg_spk_acc, b, k, t, fixed_stage_j, early_exit_tau, inv_bt);
}

void galois_cuda_wf2_scatter_stage_mu_bwd_f32(
    const float* dmu_sel, float* dmu_stages_acc,
    int b, int k, int t, int fixed_stage_j, float scale)
{
    int bt = b * t;
    if (bt <= 0 || k <= 0) return;
    k_wf2_scatter_stage_mu_bwd_f32<<<bt, 64>>>(dmu_sel, dmu_stages_acc, b, k, t, fixed_stage_j, scale);
}

void galois_cuda_wf2_bilinear_spell_fwd_f32(
    const float* ctx_proj, const float* b_ctx, const float* ev_proj, float* z_out, int rows, int d)
{
    size_t tot = (size_t)rows * d;
    if (tot == 0) return;
    k_wf2_bilinear_spell_fwd_f32<<<(int)((tot + 255) / 256), 256>>>(ctx_proj, b_ctx, ev_proj, z_out, rows, d);
}

void galois_cuda_wf2_bilinear_spell_bwd_f32(
    const float* ctx_proj, const float* b_ctx, const float* ev_proj, const float* dz_in,
    float* dctx_accum, float* db_ctx_accum, float* dev_out, int rows, int d, int accum_ctx)
{
    size_t tot = (size_t)rows * d;
    if (tot == 0) return;
    k_wf2_bilinear_spell_bwd_f32<<<(int)((tot + 255) / 256), 256>>>(
        ctx_proj, b_ctx, ev_proj, dz_in, dctx_accum, dev_out, rows, d, accum_ctx);
    if (accum_ctx != 0 && db_ctx_accum != nullptr) {
        k_wf2_bilinear_dbctx_reduce_f32<<<d, 256>>>(ctx_proj, b_ctx, ev_proj, dz_in, db_ctx_accum, rows, d);
    }
}

void galois_cuda_wf3_orth_council_fwd_f32(
    const float* chair_qu, const float* cards_vkq, const float* cards_gate, const float* bias5,
    float* mu_stages, float* u_stages, float* act_stages,
    int b, int k, int t, int mute, int use_orth)
{
    int bt = b * t;
    if (bt <= 0 || k <= 0) return;
    k_wf3_orth_council_fwd_f32<<<bt, 32>>>(
        chair_qu, cards_vkq, cards_gate, bias5, mu_stages, u_stages, act_stages, b, k, t, mute, use_orth);
}

void galois_cuda_wf3_orth_council_bwd_f32(
    const float* chair_qu, const float* cards_vkq, const float* cards_gate, const float* bias5,
    const float* dmu_stages,
    float* dchair_qu_out, float* dcards_vkq_accum, float* dcards_gate_accum, float* dbias5_accum,
    int b, int k, int t, int mute, int use_orth, float speak_fee_per_bt)
{
    int bt = b * t;
    if (bt <= 0 || k <= 0) return;
    k_wf3_orth_council_bwd_f32<<<bt, 32>>>(
        chair_qu, cards_vkq, cards_gate, bias5, dmu_stages,
        dchair_qu_out, dcards_vkq_accum, dcards_gate_accum, dbias5_accum,
        b, k, t, mute, use_orth, speak_fee_per_bt);
}

void galois_cuda_wf3_rgb_embed_conv4_fwd_f32(
    const float* rgb_tokens, const float* e_rgb, const float* conv_w, const float* conv_b, const float* role_vec,
    float* out, int n_seq, int s, int d)
{
    int rows = n_seq * s;
    if (rows <= 0 || d <= 0) return;
    k_wf3_rgb_embed_conv4_fwd_f32<<<rows, 128>>>(rgb_tokens, e_rgb, conv_w, conv_b, role_vec, out, n_seq, s, d);
}

void galois_cuda_wf3_rgb_embed_conv4_bwd_f32(
    const float* rgb_tokens, const float* e_rgb, const float* conv_w, const float* dy,
    float* de_rgb, float* dconv_w, float* dconv_b, float* drole_vec,
    int n_seq, int s, int d)
{
    if (n_seq * s <= 0 || d <= 0) return;
    int tiles = (n_seq < 64) ? n_seq : 64;
    if (tiles < 1) tiles = 1;
    dim3 grid((d + 127) / 128, tiles);
    k_wf3_rgb_embed_conv4_bwd_f32<<<grid, 128>>>(
        rgb_tokens, e_rgb, conv_w, dy, de_rgb, dconv_w, dconv_b, drole_vec, n_seq, s, d);
}

void galois_cuda_wf3_rgb_autoreg_cond_fwd_f32(
    const float* h_r, const float* rgb_tgts, const float* c_r, const float* c_g, const float* gamma_gb,
    float* h_g_out, float* h_b_out, int rows, int d)
{
    if (rows <= 0 || d <= 0) return;
    k_wf3_rgb_autoreg_cond_fwd_f32<<<rows, 128>>>(h_r, rgb_tgts, c_r, c_g, gamma_gb, h_g_out, h_b_out, rows, d);
}

void galois_cuda_wf3_rgb_autoreg_cond_bwd_f32(
    const float* h_r, const float* rgb_tgts, const float* c_r, const float* c_g, const float* gamma_gb,
    const float* dh_r_in, const float* dh_g_in, const float* dh_b_in,
    float* dh_r_out, float* dc_r_accum, float* dc_g_accum, float* dgamma_gb_accum,
    int rows, int d, int accum_weights)
{
    if (rows <= 0 || d <= 0) return;
    int tiles = (rows < 64) ? rows : 64;
    if (tiles < 1) tiles = 1;
    dim3 grid((d + 127) / 128, tiles);
    k_wf3_rgb_autoreg_cond_bwd_f32<<<grid, 128>>>(
        h_r, rgb_tgts, c_r, c_g, gamma_gb, dh_r_in, dh_g_in, dh_b_in,
        dh_r_out, dc_r_accum, dc_g_accum, dgamma_gb_accum, rows, d, accum_weights);
}

void galois_cuda_wf_weighted_ce_vocab_f32(
    const float* logits, const float* targets, const float* row_weights,
    float* dlogits_out, double* loss_acc_out,
    int rows, int vocab_pad, int n_classes, int tgt_stride, int tgt_offset,
    float inv_denom, float grad_scale)
{
    if (rows <= 0 || vocab_pad <= 0 || n_classes <= 0) return;
    k_wf_weighted_ce_vocab_f32<<<rows, 32>>>(
        logits, targets, row_weights, dlogits_out, loss_acc_out,
        rows, vocab_pad, n_classes, tgt_stride, tgt_offset, inv_denom, grad_scale);
}

void galois_cuda_wf_per_seq_nll_vocab_f32(
    const float* logits, const float* targets, const float* norm_weights,
    double* seq_nll_out,
    int b, int l_tgt, int vocab_pad, int n_classes)
{
    int rows = b * l_tgt;
    if (rows <= 0 || vocab_pad <= 0 || n_classes <= 0) return;
    k_wf_per_seq_nll_vocab_f32<<<rows, 32>>>(
        logits, targets, norm_weights, seq_nll_out, b, l_tgt, vocab_pad, n_classes);
}

__global__ void k_wf_l2_anchor_pull_f32(
    float* __restrict__ w,
    const float* __restrict__ w_ref,
    float alpha,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float wi = w[idx];
        float ri = w_ref[idx];
        w[idx] = wi + alpha * (ri - wi);
    }
}

void galois_cuda_wf_l2_anchor_pull_f32(
    float* w, const float* w_ref, float alpha, int n)
{
    if (n <= 0 || alpha <= 0.0f) return;
    int blocks = (n + 255) / 256;
    k_wf_l2_anchor_pull_f32<<<blocks, 256>>>(w, w_ref, alpha, n);
}

void galois_cuda_wf3_pack_copy_keys_fwd_f32(
    const float* k_cur, const float* k_prev, const float* prem_rgb,
    float* byte_keys_out, float* valid_bytes_out,
    int n_seq, int s_sh)
{
    if (n_seq <= 0 || s_sh <= 0) return;
    k_wf3_pack_copy_keys_fwd_f32<<<n_seq, 128>>>(
        k_cur, k_prev, prem_rgb, byte_keys_out, valid_bytes_out, n_seq, s_sh);
}

void galois_cuda_wf3_pack_copy_keys_bwd_f32(
    const float* byte_keys, const float* dbyte_keys,
    float* dk_cur_out, float* dk_prev_out,
    int n_seq, int s_sh)
{
    if (n_seq <= 0 || s_sh <= 0) return;
    k_wf3_pack_copy_keys_bwd_f32<<<n_seq, 128>>>(
        byte_keys, dbyte_keys, dk_cur_out, dk_prev_out, n_seq, s_sh);
}

void galois_cuda_wf3_ptr_gen_ce_bwd_f32(
    const float* logits, const float* rgb_targets, const float* rgb_weights,
    const float* q_raw, const float* gate_logits,
    const float* scale_q_c, const float* bias_q_c,
    const float* b_gate_all, const float* seat_bias,
    const float* byte_keys, const float* valid_bytes,
    double* loss_acc_out,
    float* dlogits_out, float* dq_raw_out, float* dgate_logits_out,
    float* dscale_q_c_accum, float* dbias_q_c_accum,
    float* db_gate_all_accum, float* dseat_bias_accum,
    float* dbyte_keys_accum,
    int b, int k, int s_tgt, int l_sh, int active_k, int vocab_pad, int c_chan,
    float inv_denom, float grad_scale, float aux_lambda, int mute)
{
    int rows_pix = b * s_tgt;
    if (rows_pix <= 0) return;
    k_wf3_ptr_gen_ce_bwd_f32<<<rows_pix, 32>>>(
        logits, rgb_targets, rgb_weights,
        q_raw, gate_logits, scale_q_c, bias_q_c, b_gate_all, seat_bias,
        byte_keys, valid_bytes, loss_acc_out,
        dlogits_out, dq_raw_out, dgate_logits_out,
        dscale_q_c_accum, dbias_q_c_accum,
        db_gate_all_accum, dseat_bias_accum, dbyte_keys_accum,
        b, k, s_tgt, l_sh, active_k, vocab_pad, c_chan,
        inv_denom, grad_scale, aux_lambda, mute);
}

void galois_cuda_wf3_ptr_gen_logprobs_f32(
    const float* logits, const float* q_raw, const float* gate_logits,
    const float* scale_q_c, const float* bias_q_c,
    const float* b_gate_all, const float* seat_bias,
    const float* byte_keys, const float* valid_bytes,
    float* logprobs_out,
    int b, int beam_width, int k, int l_sh, int active_k, int vocab_pad, int c_chan, int mute)
{
    int n_rows = b * beam_width;
    if (n_rows <= 0) return;
    k_wf3_ptr_gen_logprobs_f32<<<n_rows, 32>>>(
        logits, q_raw, gate_logits, scale_q_c, bias_q_c, b_gate_all, seat_bias,
        byte_keys, valid_bytes, logprobs_out,
        b, beam_width, k, l_sh, active_k, vocab_pad, c_chan, mute);
}


} // extern "C"

__global__ void k_wf_speak_fee_loss_f32(
    const float* __restrict__ act_in,
    double* __restrict__ loss_acc_out,
    int b, int k, int t, int t_eval_start, float speak_fee_per_bt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = b * k * t;
    double local = 0.0;
    for (int i = idx; i < total; i += blockDim.x * gridDim.x) {
        int ti = i % t;
        int ki = (i / t) % k;
        if (ki >= 1 && ti >= t_eval_start) {
            local += (double)act_in[i] * (double)speak_fee_per_bt;
        }
    }
    if (local != 0.0) atomicAdd(&loss_acc_out[0], local);
}

extern "C" void galois_cuda_wf_speak_fee_loss_f32(
    const float* act_in, double* loss_acc_out,
    int b, int k, int t, int t_eval_start, float speak_fee_per_bt
) {
    int total = b * k * t;
    if (total <= 0) return;
    int blocks = (total + 255) / 256;
    if (blocks > 128) blocks = 128;
    k_wf_speak_fee_loss_f32<<<blocks, 256>>>(act_in, loss_acc_out, b, k, t, t_eval_start, speak_fee_per_bt);
}
