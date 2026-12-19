#pragma once
#include "00/common.cuh"

namespace {
// =============================================================================
// 4. Tier 3 — M_persist (Zero-Spill Competitive Persistent Slots + Undo-Log)
//    64 threads/block: thread s in [0..63] owns slot s!
// =============================================================================

template <int HD>
__global__ void k_ds11_mpersist_fwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ k0,
    const float* __restrict__ v0,
    const float* __restrict__ w_surp,
    const float* __restrict__ b_surp,
    const float* __restrict__ p_anchor, // optional (nullptr in normal training; used for Stage-2 STE FD check)
    float* __restrict__ out,
    float* __restrict__ final_k,
    float* __restrict__ final_v,
    float* __restrict__ lse_read,
    float* __restrict__ surp_tape,
    int*   __restrict__ undo_slot,
    int*   __restrict__ undo_tok,
    float* __restrict__ undo_lse_route,
    float* __restrict__ undo_occ_pen,
    float* __restrict__ undo_k,
    float* __restrict__ undo_v,
    float* __restrict__ p_star_out,
    float ste_scale,
    int B, int T, int H, int n_chunks)
{
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int s = threadIdx.x; // 0..63 (1 thread per slot!)

    __shared__ float s_K[DS11_SLOTS][HD + 1];
    __shared__ float s_V[DS11_SLOTS][HD + 1];
    __shared__ float s_occ[DS11_SLOTS];
    __shared__ float s_q[HD];
    __shared__ float s_k[HD];
    __shared__ float s_v[HD];
    __shared__ float s_score[DS11_SLOTS];
    __shared__ float s_attn[DS11_SLOTS];
    __shared__ float s_err2[HD];
    __shared__ float s_surp[DS11_CHUNK];
    __shared__ int   s_top_u[DS11_KW];
    __shared__ int   s_mcnt;
    __shared__ int   s_winner;
    __shared__ float s_lse_val;

    const float inv_sqrt_hd = rsqrtf((float)HD);
    const float inv_tau     = 4.0f * inv_sqrt_hd; // tau_route = 0.25 * sqrt(HD)
    const float lambda_occ  = 0.5f;

    const float* k0_s = k0 + ((size_t)h * DS11_SLOTS + s) * HD;
    const float* v0_s = v0 + ((size_t)h * DS11_SLOTS + s) * HD;
    #pragma unroll
    for (int d = 0; d < HD; ++d) {
        s_K[s][d] = k0_s[d];
        s_V[s][d] = v0_s[d];
    }
    s_occ[s] = 0.0f;
    __syncthreads();

    float ws = w_surp[h];
    float bs = b_surp[h];
    int max_events = n_chunks * DS11_KW;

    for (int c = 0; c < n_chunks; ++c) {
        int t0 = c * DS11_CHUNK;
        int clen = min(DS11_CHUNK, T - t0);

        // Phase 1: Parallel strictly causal readout against chunk-start (s_K, s_V)
        for (int u = 0; u < clen; ++u) {
            int t = t0 + u;
            size_t ab_idx = ((size_t)b * T + t) * H + h;
            size_t base = ab_idx * HD;

            if (s < HD) {
                s_q[s] = q[base + s];
                s_v[s] = v[base + s];
            }
            __syncthreads();

            float z_s = 0.0f;
            #pragma unroll
            for (int d = 0; d < HD; ++d) z_s += s_q[d] * s_K[s][d];
            z_s *= inv_sqrt_hd;
            s_score[s] = z_s;
            __syncthreads();

            if (s == 0) {
                float mx = s_score[0];
                for (int sl = 1; sl < DS11_SLOTS; ++sl) mx = fmaxf(mx, s_score[sl]);
                float sm = 0.0f;
                for (int sl = 0; sl < DS11_SLOTS; ++sl) sm += expf(s_score[sl] - mx);
                float lse = mx + logf(fmaxf(sm, 1e-20f));
                s_lse_val = lse;
                lse_read[(size_t)bh * T + t] = lse;
            }
            __syncthreads();

            s_attn[s] = expf(z_s - s_lse_val);
            __syncthreads();

            if (s < HD) {
                float hv = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < DS11_SLOTS; ++sl) hv += s_attn[sl] * s_V[sl][s];
                out[base + s] = hv;
                float diff = s_v[s] - hv;
                s_err2[s] = diff * diff;
            }
            __syncthreads();

            if (s == 0) {
                float e2 = 1e-8f;
                #pragma unroll
                for (int d = 0; d < HD; ++d) e2 += s_err2[d];
                float sp = sqrtf(e2);
                s_surp[u] = sp;
                surp_tape[(size_t)bh * T + t] = sp;
            }
            __syncthreads();
        }

        // Phase 2: Chunk-level Top-K_w residual extraction (sorted chronologically)
        if (s == 0) {
            int mcnt = min(DS11_KW, clen);
            s_mcnt = mcnt;
            int picked_mask = 0;
            for (int m = 0; m < mcnt; ++m) {
                int best_u = -1;
                float best_val = -1e30f;
                for (int u = 0; u < clen; ++u) {
                    if ((picked_mask & (1 << u)) == 0 && s_surp[u] > best_val) {
                        best_val = s_surp[u];
                        best_u = u;
                    }
                }
                picked_mask |= (1 << best_u);
            }
            int ptr = 0;
            for (int u = 0; u < clen && ptr < mcnt; ++u) {
                if ((picked_mask & (1 << u)) != 0) {
                    s_top_u[ptr++] = u;
                }
            }
            for (int m = mcnt; m < DS11_KW; ++m) {
                size_t ev_g = (size_t)bh * max_events + (c * DS11_KW + m);
                undo_slot[ev_g] = -1;
                undo_tok[ev_g]  = -1;
            }
        }
        __syncthreads();

        // Phase 3: Competitive Top-1 STE hard write + Undo-Log recording
        int mcnt = s_mcnt;
        for (int m = 0; m < mcnt; ++m) {
            int u = s_top_u[m];
            int t = t0 + u;
            int ev = c * DS11_KW + m;
            size_t ev_g = (size_t)bh * max_events + ev;
            size_t base = (((size_t)b * T + t) * H + h) * HD;

            if (s < HD) {
                s_k[s] = k[base + s];
                s_v[s] = v[base + s];
            }
            __syncthreads();

            float occ_sum = 1e-6f;
            #pragma unroll
            for (int sl = 0; sl < DS11_SLOTS; ++sl) occ_sum += s_occ[sl];
            float occ_pen = lambda_occ * (s_occ[s] / occ_sum);
            undo_occ_pen[ev_g * DS11_SLOTS + s] = occ_pen;

            float dot_k = 0.0f;
            #pragma unroll
            for (int d = 0; d < HD; ++d) dot_k += s_k[d] * s_K[s][d];
            float rlogit = inv_tau * dot_k - occ_pen;
            s_score[s] = rlogit;
            __syncthreads();

            if (s == 0) {
                int win = 0;
                float mx = s_score[0];
                for (int sl = 1; sl < DS11_SLOTS; ++sl) {
                    if (s_score[sl] > mx) {
                        mx = s_score[sl];
                        win = sl;
                    }
                }
                float sm = 0.0f;
                for (int sl = 0; sl < DS11_SLOTS; ++sl) sm += expf(s_score[sl] - mx);
                float lse_r = mx + logf(fmaxf(sm, 1e-20f));
                s_lse_val = lse_r;
                s_winner = win;
                undo_slot[ev_g] = win;
                undo_tok[ev_g]  = t;
                undo_lse_route[ev_g] = lse_r;
            }
            __syncthreads();

            int win = s_winner;
            float p_win = expf(s_score[win] - s_lse_val);
            if (s == 0 && p_star_out != nullptr) {
                p_star_out[ev_g] = p_win;
            }

            // Record overwritten (K_win, V_win) in Undo-Log before mutation
            if (s < HD) {
                undo_k[ev_g * HD + s] = s_K[win][s];
                undo_v[ev_g * HD + s] = s_V[win][s];
            }
            __syncthreads();

            float g_t = 1.0f / (1.0f + expf(-(ws * s_surp[u] + bs)));
            float g_eff = (p_anchor != nullptr)
                ? (g_t * (1.0f + ste_scale * (p_win - p_anchor[ev_g])))
                : g_t;

            if (s < HD) {
                s_K[win][s] = (1.0f - g_eff) * s_K[win][s] + g_eff * s_k[s];
                s_V[win][s] = (1.0f - g_eff) * s_V[win][s] + g_eff * s_v[s];
            }
            if (s == win) {
                s_occ[win] += g_t; // stop_grad occupancy counter
            }
            __syncthreads();
        }
    }

    // Save final (s_K, s_V) for reverse-time Undo-Log backward & RTC Dual-Tier Z-Core
    float* fk = final_k + ((size_t)bh * DS11_SLOTS + s) * HD;
    float* fv = final_v + ((size_t)bh * DS11_SLOTS + s) * HD;
    #pragma unroll
    for (int d = 0; d < HD; ++d) {
        fk[d] = s_K[s][d];
        fv[d] = s_V[s][d];
    }
}

template <int HD>
__global__ void k_ds11_mpersist_bwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ w_surp,
    const float* __restrict__ b_surp,
    const float* __restrict__ p_anchor,
    const float* __restrict__ final_k,
    const float* __restrict__ final_v,
    const float* __restrict__ lse_read,
    const float* __restrict__ surp_tape,
    const int*   __restrict__ undo_slot,
    const int*   __restrict__ undo_tok,
    const float* __restrict__ undo_lse_route,
    const float* __restrict__ undo_occ_pen,
    const float* __restrict__ undo_k,
    const float* __restrict__ undo_v,
    const float* __restrict__ dout,
    const float* __restrict__ dfinal_k,
    const float* __restrict__ dfinal_v,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dk0,
    float* __restrict__ dv0,
    float* __restrict__ dw_surp,
    float* __restrict__ db_surp,
    float ste_scale,
    int B, int T, int H, int n_chunks)
{
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int s = threadIdx.x; // 0..63 (1 thread per slot!)

    __shared__ float s_K[DS11_SLOTS][HD + 1];
    __shared__ float s_V[DS11_SLOTS][HD + 1];
    __shared__ float s_dk_acc[DS11_CHUNK][HD + 1];
    __shared__ float s_dv_acc[DS11_CHUNK][HD + 1];
    __shared__ float s_q[HD];
    __shared__ float s_k[HD];
    __shared__ float s_v[HD];
    __shared__ float s_dhat_v[HD];
    __shared__ float s_dk_slot[HD];
    __shared__ float s_dv_slot[HD];
    __shared__ float s_attn[DS11_SLOTS];
    __shared__ float s_da[DS11_SLOTS];
    __shared__ float s_dz[DS11_SLOTS];
    __shared__ float s_p[DS11_SLOTS];
    __shared__ float s_dlogit[DS11_SLOTS];
    __shared__ float s_dsurp[DS11_CHUNK];
    __shared__ float s_dg_eff;

    const float inv_sqrt_hd = rsqrtf((float)HD);
    const float inv_tau     = 4.0f * inv_sqrt_hd;

    const float* fk = final_k + ((size_t)bh * DS11_SLOTS + s) * HD;
    const float* fv = final_v + ((size_t)bh * DS11_SLOTS + s) * HD;

    float dK_reg[HD];
    float dV_reg[HD];
    #pragma unroll
    for (int d = 0; d < HD; ++d) {
        s_K[s][d] = fk[d];
        s_V[s][d] = fv[d];
        dK_reg[d] = (dfinal_k != nullptr) ? dfinal_k[((size_t)bh * DS11_SLOTS + s) * HD + d] : 0.0f;
        dV_reg[d] = (dfinal_v != nullptr) ? dfinal_v[((size_t)bh * DS11_SLOTS + s) * HD + d] : 0.0f;
    }
    __syncthreads();

    float ws = w_surp[h];
    float bs = b_surp[h];
    int max_events = n_chunks * DS11_KW;

    for (int c = n_chunks - 1; c >= 0; --c) {
        int t0 = c * DS11_CHUNK;
        int clen = min(DS11_CHUNK, T - t0);

        if (s < HD) {
            for (int u = 0; u < clen; ++u) {
                s_dk_acc[u][s] = 0.0f;
                s_dv_acc[u][s] = 0.0f;
            }
        }
        if (s < DS11_CHUNK) {
            s_dsurp[s] = 0.0f;
        }
        __syncthreads();

        // Step A: Pop Undo-Log in exact reverse chronological order (m = KW - 1 .. 0)
        for (int m = DS11_KW - 1; m >= 0; --m) {
            int ev = c * DS11_KW + m;
            size_t ev_g = (size_t)bh * max_events + ev;
            int win = undo_slot[ev_g];
            if (win < 0) continue;

            int t = undo_tok[ev_g];
            int u = t - t0;
            size_t base = (((size_t)b * T + t) * H + h) * HD;

            // Bit-exact restoration of overwritten (s_K[win], s_V[win]) before write ev
            if (s < HD) {
                s_K[win][s] = undo_k[ev_g * HD + s];
                s_V[win][s] = undo_v[ev_g * HD + s];
                s_k[s] = k[base + s];
                s_v[s] = v[base + s];
            }
            __syncthreads();

            float dot_k = 0.0f;
            #pragma unroll
            for (int d = 0; d < HD; ++d) dot_k += s_k[d] * s_K[s][d];
            float rlogit = inv_tau * dot_k - undo_occ_pen[ev_g * DS11_SLOTS + s];
            float p_s = expf(rlogit - undo_lse_route[ev_g]);
            s_p[s] = p_s;
            __syncthreads();

            float p_win = s_p[win];
            float surp_t = surp_tape[(size_t)bh * T + t];
            float g_t = 1.0f / (1.0f + expf(-(ws * surp_t + bs)));
            float ste_factor = (p_anchor != nullptr)
                ? (1.0f + ste_scale * (p_win - p_anchor[ev_g]))
                : 1.0f;
            float g_eff = g_t * ste_factor;

            if (s == win) {
                float dg = 0.0f;
                #pragma unroll
                for (int d = 0; d < HD; ++d) {
                    float dk_d = dK_reg[d];
                    float dv_d = dV_reg[d];
                    s_dk_slot[d] = dk_d;
                    s_dv_slot[d] = dv_d;
                    dg += dk_d * (s_k[d] - s_K[win][d]) + dv_d * (s_v[d] - s_V[win][d]);
                    dK_reg[d] = (1.0f - g_eff) * dk_d;
                    dV_reg[d] = (1.0f - g_eff) * dv_d;
                }
                s_dg_eff = dg;
            }
            __syncthreads();

            float dg_eff = s_dg_eff;
            if (s == 0) {
                float dg_t = dg_eff * ste_factor;
                float dz_surp = dg_t * g_t * (1.0f - g_t);
                atomicAdd(&dw_surp[h], dz_surp * surp_t);
                atomicAdd(&db_surp[h], dz_surp);
                s_dsurp[u] += dz_surp * ws;
            }

            float dp_win = dg_eff * g_t * ste_scale;
            float dlogit_s = dp_win * p_win * ((s == win ? 1.0f : 0.0f) - p_s);
            s_dlogit[s] = dlogit_s;
            __syncthreads();

            if (s < HD) {
                float dk_route = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < DS11_SLOTS; ++sl) dk_route += s_dlogit[sl] * s_K[sl][s];
                s_dk_acc[u][s] += g_eff * s_dk_slot[s] + inv_tau * dk_route;
                s_dv_acc[u][s] += g_eff * s_dv_slot[s];
            }

            // STE dg_K routing gradient into all 64 pre-write slot keys
            #pragma unroll
            for (int d = 0; d < HD; ++d) {
                dK_reg[d] += inv_tau * dlogit_s * s_k[d];
            }
            __syncthreads();
        }

        // Step B: Backprop chunk c's parallel readouts against restored chunk-start (s_K, s_V)
        for (int u = clen - 1; u >= 0; --u) {
            int t = t0 + u;
            size_t ab_idx = ((size_t)b * T + t) * H + h;
            size_t base = ab_idx * HD;

            if (s < HD) {
                s_q[s] = q[base + s];
                s_v[s] = v[base + s];
                dk[base + s] = s_dk_acc[u][s];
            }
            __syncthreads();

            float z_s = 0.0f;
            #pragma unroll
            for (int d = 0; d < HD; ++d) z_s += s_q[d] * s_K[s][d];
            z_s *= inv_sqrt_hd;
            float a_s = expf(z_s - lse_read[(size_t)bh * T + t]);
            s_attn[s] = a_s;
            __syncthreads();

            if (s < HD) {
                float hv = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < DS11_SLOTS; ++sl) hv += s_attn[sl] * s_V[sl][s];
                float err_d = s_v[s] - hv;
                float sp = fmaxf(surp_tape[(size_t)bh * T + t], 1e-12f);
                float de_d = s_dsurp[u] * (err_d / sp);
                dv[base + s] = s_dv_acc[u][s] + de_d;
                s_dhat_v[s]  = dout[base + s] - de_d;
            }
            __syncthreads();

            float da_s = 0.0f;
            #pragma unroll
            for (int d = 0; d < HD; ++d) {
                float dhv = s_dhat_v[d];
                dV_reg[d] += a_s * dhv;
                da_s += dhv * s_V[s][d];
            }
            s_da[s] = da_s;
            __syncthreads();

            float dot_a = 0.0f;
            #pragma unroll
            for (int sl = 0; sl < DS11_SLOTS; ++sl) dot_a += s_attn[sl] * s_da[sl];
            float dz_s = a_s * (da_s - dot_a) * inv_sqrt_hd;
            s_dz[s] = dz_s;
            __syncthreads();

            if (s < HD) {
                float dq_d = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < DS11_SLOTS; ++sl) dq_d += s_dz[sl] * s_K[sl][s];
                dq[base + s] = dq_d;
            }

            #pragma unroll
            for (int d = 0; d < HD; ++d) {
                dK_reg[d] += dz_s * s_q[d];
            }
            __syncthreads();
        }
    }

    // Accumulate gradients into initial slot bank (K0, V0)
    float* dk0_s = dk0 + ((size_t)h * DS11_SLOTS + s) * HD;
    float* dv0_s = dv0 + ((size_t)h * DS11_SLOTS + s) * HD;
    #pragma unroll
    for (int d = 0; d < HD; ++d) {
        atomicAdd(&dk0_s[d], dK_reg[d]);
        atomicAdd(&dv0_s[d], dV_reg[d]);
    }
}


} // namespace

// =============================================================================
// C FFI Entry Points
// =============================================================================

extern "C" {

void galois_cuda_ds11_qaks_shift_fwd_f32(
    const float* k, const float* q, const float* theta_raw,
    float* k_out, float* inv_norm, int B, int T, int H, int HD)
{
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (HD == 32) {
        k_ds11_qaks_shift_fwd<32><<<blocks, threads>>>(k, q, theta_raw, k_out, inv_norm, B, T, H);
    } else {
        k_ds11_qaks_shift_fwd<64><<<blocks, threads>>>(k, q, theta_raw, k_out, inv_norm, B, T, H);
    }
}

void galois_cuda_ds11_qaks_shift_bwd_f32(
    const float* k, const float* q, const float* k_out, const float* inv_norm,
    const float* theta_raw, const float* dk_out,
    float* dk, float* dq_accum, float* dtheta_raw, int B, int T, int H, int HD)
{
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (HD == 32) {
        k_ds11_qaks_shift_bwd<32><<<blocks, threads>>>(
            k, q, k_out, inv_norm, theta_raw, dk_out, dk, dq_accum, dtheta_raw, B, T, H);
    } else {
        k_ds11_qaks_shift_bwd<64><<<blocks, threads>>>(
            k, q, k_out, inv_norm, theta_raw, dk_out, dk, dq_accum, dtheta_raw, B, T, H);
    }
}

void galois_cuda_ds11_qaks_swiglu_fwd_f32(
    const float* k, const float* q, const float* gv,
    float* k_out, float* inv_norm, int B, int T, int H, int HD)
{
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (HD == 32) {
        k_ds11_qaks_swiglu_fwd<32><<<blocks, threads>>>(k, q, gv, k_out, inv_norm, B, T, H);
    } else {
        k_ds11_qaks_swiglu_fwd<64><<<blocks, threads>>>(k, q, gv, k_out, inv_norm, B, T, H);
    }
}

void galois_cuda_ds11_qaks_swiglu_bwd_f32(
    const float* k, const float* q, const float* k_out, const float* inv_norm,
    const float* gv, const float* dk_out,
    float* dk, float* dq_accum, float* dgv, int B, int T, int H, int HD)
{
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (HD == 32) {
        k_ds11_qaks_swiglu_bwd<32><<<blocks, threads>>>(
            k, q, k_out, inv_norm, gv, dk_out, dk, dq_accum, dgv, B, T, H);
    } else {
        k_ds11_qaks_swiglu_bwd<64><<<blocks, threads>>>(
            k, q, k_out, inv_norm, gv, dk_out, dk, dq_accum, dgv, B, T, H);
    }
}

void galois_cuda_ds11_deltaflow_fwd_f32(
    const float* q, const float* k, const float* v,
    const float* alpha_sig, const float* beta_sig,
    const float* prev_s_ckpt, const float* gamma_flow,
    float* out, float* s_ckpt, float* s_final, float* res_norm,
    int B, int T, int H, int HD)
{
    int n_ckpt = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    if (HD == 32) {
        k_ds11_deltaflow_fwd<32><<<blocks, 32>>>(
            q, k, v, alpha_sig, beta_sig, prev_s_ckpt, gamma_flow,
            out, s_ckpt, s_final, res_norm, B, T, H, n_ckpt);
    } else {
        k_ds11_deltaflow_fwd<64><<<blocks, 64>>>(
            q, k, v, alpha_sig, beta_sig, prev_s_ckpt, gamma_flow,
            out, s_ckpt, s_final, res_norm, B, T, H, n_ckpt);
    }
}

void galois_cuda_ds11_deltaflow_bwd_f32(
    const float* q, const float* k, const float* v,
    const float* alpha_sig, const float* beta_sig,
    const float* prev_s_ckpt, const float* gamma_flow,
    const float* s_ckpt, const float* res_norm,
    const float* dout, const float* dres_norm,
    const float* ds_final, const float* ds_ckpt_in,
    float* dq, float* dk, float* dv,
    float* dalpha_sig, float* dbeta_sig,
    float* dprev_s_ckpt, float* dgamma_flow,
    int B, int T, int H, int HD)
{
    int n_ckpt = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    size_t scratch_elems = (size_t)blocks * DS11_CHUNK * HD * HD;
    float* scratch = ensure_buf(g_ds11_scratch, g_ds11_scratch_cap, scratch_elems);
    if (HD == 32) {
        k_ds11_deltaflow_bwd<32><<<blocks, 32>>>(
            q, k, v, alpha_sig, beta_sig, prev_s_ckpt, gamma_flow,
            s_ckpt, res_norm, dout, dres_norm, ds_final, ds_ckpt_in, scratch,
            dq, dk, dv, dalpha_sig, dbeta_sig, dprev_s_ckpt, dgamma_flow, B, T, H, n_ckpt);
    } else {
        k_ds11_deltaflow_bwd<64><<<blocks, 64>>>(
            q, k, v, alpha_sig, beta_sig, prev_s_ckpt, gamma_flow,
            s_ckpt, res_norm, dout, dres_norm, ds_final, ds_ckpt_in, scratch,
            dq, dk, dv, dalpha_sig, dbeta_sig, dprev_s_ckpt, dgamma_flow, B, T, H, n_ckpt);
    }
}

void galois_cuda_ds11_synapse_ttt_fwd_f32(
    const float* q, const float* k, const float* v,
    const float* alpha_sig, const float* eta_sig, const float* w0,
    float* out, float* w_ckpt, int B, int T, int H, int HD)
{
    int n_chunks = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    if (HD == 32) {
        k_ds11_synapse_ttt_fwd<32><<<blocks, 32>>>(
            q, k, v, alpha_sig, eta_sig, w0, out, w_ckpt, B, T, H, n_chunks);
    } else {
        k_ds11_synapse_ttt_fwd<64><<<blocks, 64>>>(
            q, k, v, alpha_sig, eta_sig, w0, out, w_ckpt, B, T, H, n_chunks);
    }
}

void galois_cuda_ds11_synapse_ttt_bwd_f32(
    const float* q, const float* k, const float* v,
    const float* alpha_sig, const float* eta_sig, const float* w0,
    const float* w_ckpt, const float* dout,
    float* dq, float* dk, float* dv,
    float* dalpha_sig, float* deta_sig, float* dw0,
    int B, int T, int H, int HD)
{
    int n_chunks = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    int stride = HD + 1;
    size_t smem_bytes = (size_t)(4 * HD * stride + 4 * DS11_CHUNK * stride + 2 * DS11_CHUNK * DS11_CHUNK + 2 * HD) * sizeof(float);
    if (HD == 32) {
        k_ds11_synapse_ttt_bwd<32><<<blocks, 32, smem_bytes>>>(
            q, k, v, alpha_sig, eta_sig, w0, w_ckpt, dout,
            dq, dk, dv, dalpha_sig, deta_sig, dw0, B, T, H, n_chunks);
    } else {
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(
                k_ds11_synapse_ttt_bwd<64>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)smem_bytes);
            attr_set = true;
        }
        k_ds11_synapse_ttt_bwd<64><<<blocks, 64, smem_bytes>>>(
            q, k, v, alpha_sig, eta_sig, w0, w_ckpt, dout,
            dq, dk, dv, dalpha_sig, deta_sig, dw0, B, T, H, n_chunks);
    }
}

void galois_cuda_ds11_mpersist_fwd_f32(
    const float* q, const float* k, const float* v,
    const float* k0, const float* v0,
    const float* w_surp, const float* b_surp, const float* p_anchor,
    float* out, float* final_k, float* final_v,
    float* lse_read, float* surp_tape,
    int* undo_slot, int* undo_tok, float* undo_lse_route, float* undo_occ_pen,
    float* undo_k, float* undo_v, float* p_star_out,
    float ste_scale, int B, int T, int H, int HD)
{
    int n_chunks = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    if (HD == 32) {
        k_ds11_mpersist_fwd<32><<<blocks, 64>>>(
            q, k, v, k0, v0, w_surp, b_surp, p_anchor,
            out, final_k, final_v, lse_read, surp_tape,
            undo_slot, undo_tok, undo_lse_route, undo_occ_pen,
            undo_k, undo_v, p_star_out, ste_scale, B, T, H, n_chunks);
    } else {
        k_ds11_mpersist_fwd<64><<<blocks, 64>>>(
            q, k, v, k0, v0, w_surp, b_surp, p_anchor,
            out, final_k, final_v, lse_read, surp_tape,
            undo_slot, undo_tok, undo_lse_route, undo_occ_pen,
            undo_k, undo_v, p_star_out, ste_scale, B, T, H, n_chunks);
    }
}

void galois_cuda_ds11_mpersist_bwd_f32(
    const float* q, const float* k, const float* v,
    const float* w_surp, const float* b_surp, const float* p_anchor,
    const float* final_k, const float* final_v,
    const float* lse_read, const float* surp_tape,
    const int* undo_slot, const int* undo_tok,
    const float* undo_lse_route, const float* undo_occ_pen,
    const float* undo_k, const float* undo_v,
    const float* dout, const float* dfinal_k, const float* dfinal_v,
    float* dq, float* dk, float* dv,
    float* dk0, float* dv0, float* dw_surp, float* db_surp,
    float ste_scale, int B, int T, int H, int HD)
{
    int n_chunks = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    if (HD == 32) {
        k_ds11_mpersist_bwd<32><<<blocks, 64>>>(
            q, k, v, w_surp, b_surp, p_anchor, final_k, final_v,
            lse_read, surp_tape, undo_slot, undo_tok, undo_lse_route, undo_occ_pen,
            undo_k, undo_v, dout, dfinal_k, dfinal_v,
            dq, dk, dv, dk0, dv0, dw_surp, db_surp, ste_scale, B, T, H, n_chunks);
    } else {
        k_ds11_mpersist_bwd<64><<<blocks, 64>>>(
            q, k, v, w_surp, b_surp, p_anchor, final_k, final_v,
            lse_read, surp_tape, undo_slot, undo_tok, undo_lse_route, undo_occ_pen,
            undo_k, undo_v, dout, dfinal_k, dfinal_v,
            dq, dk, dv, dk0, dv0, dw_surp, db_surp, ste_scale, B, T, H, n_chunks);
    }
}

} // extern "C"
