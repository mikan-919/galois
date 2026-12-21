#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// Galois-02 Delayed O(1) 128-Slot U-MES-KV Exact Copy Bridge (m' <= M - 2)
// =============================================================================
//
// 4 Heads x 32 Content-Addressed Erase-Copy Slots = 128 O(1) Slots (`HD_U = 16`).
// One 32-thread warp per `(seq_idx, head)`: lane `s in 0..31` holds slot `s`'s
// `K_s[0..15]` and `V_s[0..15]` in registers!
//
// Strict Delayed Write (`m' <= M - 2`):
//   When reading words belonging to Macro-Clause `M`, ONLY writes from completed
//   Macro-Clauses `m' <= M - 2` have been committed to the 128-slot bank,
//   blocking local shortcut bypass while preserving distant exact identifiers/entities.

static constexpr int G02_UMES_HEADS = 4;
static constexpr int G02_UMES_SLOTS = 32; // 4 * 32 = 128 O(1) slots!
static constexpr int G02_UMES_HD = 16;    // 4 * 16 = 64 total U-MES dim

__global__ void k_g02_delayed_umes_fwd_f32(
    const float* __restrict__ q_read,          // [N_words, 64]
    const float* __restrict__ k_write,         // [N_words, 64]
    const float* __restrict__ v_write,         // [N_words, 64]
    const float* __restrict__ beta_raw,        // [N_words, 4]
    const float* __restrict__ slot_proto,      // [4, 32, 16]
    const float* __restrict__ init_k,          // [N_seq, 4, 32, 16] (or [1, 4, 32, 16] if broadcast)
    const float* __restrict__ init_v,          // [N_seq, 4, 32, 16]
    int init_per_seq,
    const int32_t* __restrict__ seq_word_offs, // [N_seq + 1]
    const int32_t* __restrict__ word_macro_id, // [N_words] (0-based within each sequence)
    const int32_t* __restrict__ seq_macro_offs,// [N_seq + 1]
    const int32_t* __restrict__ macro_word_offs,// [N_macros_tot + 1]
    float* __restrict__ y_copy,                // [N_words, 64]
    float* __restrict__ hist_k,                // [N_macros_tot, 4, 32, 16] (bank BEFORE reading macro M)
    float* __restrict__ hist_v,                // [N_macros_tot, 4, 32, 16]
    float* __restrict__ final_k,               // [N_seq, 4, 32, 16] (optional, after committing M <= M_cnt-2, or all if commit_all_end)
    float* __restrict__ final_v,               // [N_seq, 4, 32, 16]
    int commit_tail_for_stream,
    int n_seq)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31; // slot s in 0..31!
    int total_warps = n_seq * G02_UMES_HEADS;
    if (warp_id >= total_warps) return;

    int b = warp_id / G02_UMES_HEADS;
    int h = warp_id % G02_UMES_HEADS;

    float ks[G02_UMES_HD];
    float vs[G02_UMES_HD];
    size_t init_base = ((size_t)(init_per_seq ? b : 0) * G02_UMES_HEADS + h) * G02_UMES_SLOTS * G02_UMES_HD
                     + (size_t)lane * G02_UMES_HD;
    float proto[G02_UMES_HD];
    size_t proto_base = ((size_t)h * G02_UMES_SLOTS + lane) * G02_UMES_HD;
    #pragma unroll
    for (int d = 0; d < G02_UMES_HD; ++d) {
        ks[d] = init_k[init_base + d];
        vs[d] = init_v[init_base + d];
        proto[d] = slot_proto[proto_base + d];
    }

    int m_start = seq_macro_offs[b];
    int m_end = seq_macro_offs[b + 1];
    int n_macros = m_end - m_start;
    const float inv_sqrt_hd = 0.25f; // 1 / sqrt(16)

    for (int m_local = 0; m_local < n_macros; ++m_local) {
        // Commit Macro-Clause `m_commit = m_local - 2` right before reading Macro `m_local`!
        if (m_local >= 2) {
            int mc_global = m_start + (m_local - 2);
            int w_c0 = macro_word_offs[mc_global];
            int w_c1 = macro_word_offs[mc_global + 1];
            for (int w = w_c0; w < w_c1; ++w) {
                const float* kw = k_write + (size_t)w * 64 + h * G02_UMES_HD;
                const float* vw = v_write + (size_t)w * 64 + h * G02_UMES_HD;
                float beta = 1.0f / (1.0f + expf(-beta_raw[(size_t)w * G02_UMES_HEADS + h]));

                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < G02_UMES_HD; ++d) {
                    dot += proto[d] * kw[d];
                }
                float logit = dot * inv_sqrt_hd;
                float mx = logit;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
                }
                float ex = expf(logit - mx);
                float sm = ex;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sm += __shfl_xor_sync(0xffffffff, sm, off);
                }
                float a_s = ex / sm;
                float eta = beta * a_s;
                float keep = 1.0f - eta;
                #pragma unroll
                for (int d = 0; d < G02_UMES_HD; ++d) {
                    ks[d] = keep * ks[d] + eta * kw[d];
                    vs[d] = keep * vs[d] + eta * vw[d];
                }
            }
        }

        int m_global = m_start + m_local;
        if (hist_k != nullptr && hist_v != nullptr) {
            size_t h_off = (((size_t)m_global * G02_UMES_HEADS + h) * G02_UMES_SLOTS + lane) * G02_UMES_HD;
            #pragma unroll
            for (int d = 0; d < G02_UMES_HD; ++d) {
                hist_k[h_off + d] = ks[d];
                hist_v[h_off + d] = vs[d];
            }
        }

        // Read all words in Macro-Clause `m_local` against delayed bank (m' <= m_local - 2)
        int w0 = macro_word_offs[m_global];
        int w1 = macro_word_offs[m_global + 1];
        for (int w = w0; w < w1; ++w) {
            const float* qr = q_read + (size_t)w * 64 + h * G02_UMES_HD;
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < G02_UMES_HD; ++d) {
                dot += qr[d] * ks[d];
            }
            float score = dot * inv_sqrt_hd;
            float mx = score;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            }
            float ex = expf(score - mx);
            float sm = ex;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sm += __shfl_xor_sync(0xffffffff, sm, off);
            }
            float alpha = ex / sm;

            float out_d[G02_UMES_HD];
            #pragma unroll
            for (int d = 0; d < G02_UMES_HD; ++d) {
                float val = alpha * vs[d];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    val += __shfl_xor_sync(0xffffffff, val, off);
                }
                out_d[d] = val;
            }
            if (lane < G02_UMES_HD) {
                y_copy[(size_t)w * 64 + h * G02_UMES_HD + lane] = out_d[lane];
            }
        }
    }

    (void)commit_tail_for_stream;

    if (final_k != nullptr && final_v != nullptr) {
        size_t f_off = (((size_t)b * G02_UMES_HEADS + h) * G02_UMES_SLOTS + lane) * G02_UMES_HD;
        #pragma unroll
        for (int d = 0; d < G02_UMES_HD; ++d) {
            final_k[f_off + d] = ks[d];
            final_v[f_off + d] = vs[d];
        }
    }
    (void)seq_word_offs;
    (void)word_macro_id;
}

__global__ void k_g02_delayed_umes_bwd_f32(
    const float* __restrict__ q_read,           // [N_words, 64]
    const float* __restrict__ k_write,          // [N_words, 64]
    const float* __restrict__ v_write,          // [N_words, 64]
    const float* __restrict__ beta_raw,         // [N_words, 4]
    const float* __restrict__ slot_proto,       // [4, 32, 16]
    const float* __restrict__ hist_k,           // [N_macros_tot, 4, 32, 16]
    const float* __restrict__ hist_v,           // [N_macros_tot, 4, 32, 16]
    const float* __restrict__ dy_copy,          // [N_words, 64]
    const int32_t* __restrict__ seq_macro_offs, // [N_seq + 1]
    const int32_t* __restrict__ macro_word_offs,// [N_macros_tot + 1]
    float* __restrict__ dq_read,                // [N_words, 64]
    float* __restrict__ dk_write,               // [N_words, 64]
    float* __restrict__ dv_write,               // [N_words, 64]
    float* __restrict__ dbeta_raw,              // [N_words, 4]
    float* __restrict__ dslot_proto,            // [4, 32, 16] atomicAdd
    float* __restrict__ dinit_k,                // [4, 32, 16] atomicAdd
    float* __restrict__ dinit_v,                // [4, 32, 16] atomicAdd
    int n_seq)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = n_seq * G02_UMES_HEADS;
    if (warp_id >= total_warps) return;

    int b = warp_id / G02_UMES_HEADS;
    int h = warp_id % G02_UMES_HEADS;

    float proto[G02_UMES_HD];
    float dproto_acc[G02_UMES_HD];
    float dks[G02_UMES_HD];
    float dvs[G02_UMES_HD];
    size_t proto_base = ((size_t)h * G02_UMES_SLOTS + lane) * G02_UMES_HD;
    #pragma unroll
    for (int d = 0; d < G02_UMES_HD; ++d) {
        proto[d] = slot_proto[proto_base + d];
        dproto_acc[d] = 0.0f;
        dks[d] = 0.0f;
        dvs[d] = 0.0f;
    }

    int m_start = seq_macro_offs[b];
    int m_end = seq_macro_offs[b + 1];
    int n_macros = m_end - m_start;
    const float inv_sqrt_hd = 0.25f;

    // Reverse sweep over macro-clauses M = n_macros - 1 .. 0
    for (int m_local = n_macros - 1; m_local >= 0; --m_local) {
        int m_global = m_start + m_local;
        size_t h_off = (((size_t)m_global * G02_UMES_HEADS + h) * G02_UMES_SLOTS + lane) * G02_UMES_HD;
        float ks[G02_UMES_HD];
        float vs[G02_UMES_HD];
        #pragma unroll
        for (int d = 0; d < G02_UMES_HD; ++d) {
            ks[d] = hist_k[h_off + d];
            vs[d] = hist_v[h_off + d];
        }

        // 1. Backward through all word reads in Macro-Clause `m_local`
        int w0 = macro_word_offs[m_global];
        int w1 = macro_word_offs[m_global + 1];
        for (int w = w0; w < w1; ++w) {
            const float* qr = q_read + (size_t)w * 64 + h * G02_UMES_HD;
            const float* dy = dy_copy + (size_t)w * 64 + h * G02_UMES_HD;

            float dot = 0.0f;
            float dalpha = 0.0f;
            #pragma unroll
            for (int d = 0; d < G02_UMES_HD; ++d) {
                dot += qr[d] * ks[d];
                dalpha += dy[d] * vs[d];
            }
            float score = dot * inv_sqrt_hd;
            float mx = score;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
            float ex = expf(score - mx);
            float sm = ex;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, off);
            float alpha = ex / sm;

            #pragma unroll
            for (int d = 0; d < G02_UMES_HD; ++d) {
                dvs[d] += alpha * dy[d];
            }

            float sum_ad = alpha * dalpha;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_ad += __shfl_xor_sync(0xffffffff, sum_ad, off);
            float dscore = alpha * (dalpha - sum_ad) * inv_sqrt_hd;

            #pragma unroll
            for (int d = 0; d < G02_UMES_HD; ++d) {
                dks[d] += dscore * qr[d];
                float dqd = dscore * ks[d];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dqd += __shfl_xor_sync(0xffffffff, dqd, off);
                if (lane == d) {
                    dq_read[(size_t)w * 64 + h * G02_UMES_HD + d] = dqd;
                }
            }
        }

        // 2. Backward through the delayed write commit of Macro-Clause `m_commit = m_local - 2`
        if (m_local >= 2) {
            int mc_global = m_start + (m_local - 2);
            int wc0 = macro_word_offs[mc_global];
            int wc1 = macro_word_offs[mc_global + 1];
            int n_cw = wc1 - wc0;

            // Load pre-commit bank (= hist of m_local - 1) and replay the `<= 5` words in registers
            int m_prev_global = m_start + (m_local - 1);
            size_t hp_off = (((size_t)m_prev_global * G02_UMES_HEADS + h) * G02_UMES_SLOTS + lane) * G02_UMES_HD;

            float k_stage[6][G02_UMES_HD];
            float v_stage[6][G02_UMES_HD];
            float a_stage[5];
            float beta_stage[5];
            #pragma unroll
            for (int d = 0; d < G02_UMES_HD; ++d) {
                k_stage[0][d] = hist_k[hp_off + d];
                v_stage[0][d] = hist_v[hp_off + d];
            }
            int capped_cw = (n_cw <= 5) ? n_cw : 5;
            for (int j = 0; j < capped_cw; ++j) {
                int w = wc0 + j;
                const float* kw = k_write + (size_t)w * 64 + h * G02_UMES_HD;
                const float* vw = v_write + (size_t)w * 64 + h * G02_UMES_HD;
                float beta = 1.0f / (1.0f + expf(-beta_raw[(size_t)w * G02_UMES_HEADS + h]));
                beta_stage[j] = beta;

                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < G02_UMES_HD; ++d) dot += proto[d] * kw[d];
                float logit = dot * inv_sqrt_hd;
                float mx = logit;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
                float ex = expf(logit - mx);
                float sm = ex;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, off);
                float a_s = ex / sm;
                a_stage[j] = a_s;
                float eta = beta * a_s;
                float keep = 1.0f - eta;
                #pragma unroll
                for (int d = 0; d < G02_UMES_HD; ++d) {
                    k_stage[j + 1][d] = keep * k_stage[j][d] + eta * kw[d];
                    v_stage[j + 1][d] = keep * v_stage[j][d] + eta * vw[d];
                }
            }

            // Reverse across the committed words j = capped_cw - 1 .. 0
            for (int j = capped_cw - 1; j >= 0; --j) {
                int w = wc0 + j;
                const float* kw = k_write + (size_t)w * 64 + h * G02_UMES_HD;
                const float* vw = v_write + (size_t)w * 64 + h * G02_UMES_HD;
                float beta = beta_stage[j];
                float a_s = a_stage[j];
                float eta = beta * a_s;
                float keep = 1.0f - eta;

                float deta = 0.0f;
                float dkw_slot[G02_UMES_HD];
                float dvw_slot[G02_UMES_HD];
                #pragma unroll
                for (int d = 0; d < G02_UMES_HD; ++d) {
                    deta += dks[d] * (kw[d] - k_stage[j][d]) + dvs[d] * (vw[d] - v_stage[j][d]);
                    dkw_slot[d] = eta * dks[d];
                    dvw_slot[d] = eta * dvs[d];
                    dks[d] *= keep;
                    dvs[d] *= keep;
                }

                float dbeta_lane = deta * a_s;
                float dbeta_sum = dbeta_lane;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dbeta_sum += __shfl_xor_sync(0xffffffff, dbeta_sum, off);
                if (lane == 0) {
                    dbeta_raw[(size_t)w * G02_UMES_HEADS + h] = dbeta_sum * beta * (1.0f - beta);
                }

                float da = deta * beta;
                float sum_ada = a_s * da;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sum_ada += __shfl_xor_sync(0xffffffff, sum_ada, off);
                float dlogit = a_s * (da - sum_ada) * inv_sqrt_hd;

                #pragma unroll
                for (int d = 0; d < G02_UMES_HD; ++d) {
                    dproto_acc[d] += dlogit * kw[d];
                    float dkd = dkw_slot[d] + dlogit * proto[d];
                    float dvd = dvw_slot[d];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dkd += __shfl_xor_sync(0xffffffff, dkd, off);
                        dvd += __shfl_xor_sync(0xffffffff, dvd, off);
                    }
                    if (lane == d) {
                        dk_write[(size_t)w * 64 + h * G02_UMES_HD + d] = dkd;
                        dv_write[(size_t)w * 64 + h * G02_UMES_HD + d] = dvd;
                    }
                }
            }
        }
    }

    // Words in the last 2 macro-clauses of each sequence never commit to future clauses in this window:
    // ensure their write gradients were zero-initialized by the caller.
    #pragma unroll
    for (int d = 0; d < G02_UMES_HD; ++d) {
        atomicAdd(&dslot_proto[proto_base + d], dproto_acc[d]);
        atomicAdd(&dinit_k[proto_base + d], dks[d]);
        atomicAdd(&dinit_v[proto_base + d], dvs[d]);
    }
}
