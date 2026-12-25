#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr int BI_UMES_HEADS = 4;
static constexpr int BI_UMES_SLOTS = 32;
static constexpr int BI_UMES_HD = 16;

// =============================================================================
// Bi-UICE Block-Boundary Delayed U-MES-KV (Section 2.1, Invariant I)
//   All macro-clauses `m_local in [M_g, M_g + w_blk)` inside active block `g`
//   read ONLY from the committed O(1) 128-slot `U-MES-KV` bank of strictly prior
//   blocks `m' < M_g`!
//   Right before advancing to block `g + 1`, block `g`'s macro-clauses `M_g .. M_{g+1}-1`
//   are committed in causal order into the 128-slot bank.
// =============================================================================

__global__ void k_biuice_block_umes_fwd_f32(
    const float* __restrict__ q_read,           // [N_words, 64]
    const float* __restrict__ k_write,          // [N_words, 64]
    const float* __restrict__ v_write,          // [N_words, 64]
    const float* __restrict__ beta_raw,         // [N_words, 4]
    const float* __restrict__ slot_proto,       // [4, 32, 16]
    const float* __restrict__ init_k,           // [1, 4, 32, 16]
    const float* __restrict__ init_v,           // [1, 4, 32, 16]
    const int32_t* __restrict__ seq_macro_offs, // [N_seq + 1]
    const int32_t* __restrict__ macro_word_offs,// [N_macros_tot + 1]
    float* __restrict__ y_copy,                 // [N_words, 64]
    float* __restrict__ blk_hist_k,             // [N_blks_tot, 4, 32, 16] (bank BEFORE reading block g!)
    float* __restrict__ blk_hist_v,             // [N_blks_tot, 4, 32, 16]
    int n_seq,
    int blks_per_seq,
    int w_blk)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = n_seq * BI_UMES_HEADS;
    if (warp_id >= total_warps) return;

    int b = warp_id / BI_UMES_HEADS;
    int h = warp_id % BI_UMES_HEADS;

    float ks[BI_UMES_HD];
    float vs[BI_UMES_HD];
    size_t proto_base = ((size_t)h * BI_UMES_SLOTS + lane) * BI_UMES_HD;
    float proto[BI_UMES_HD];
    #pragma unroll
    for (int d = 0; d < BI_UMES_HD; ++d) {
        ks[d] = init_k[proto_base + d];
        vs[d] = init_v[proto_base + d];
        proto[d] = slot_proto[proto_base + d];
    }

    int m_start = seq_macro_offs[b];
    int m_end = seq_macro_offs[b + 1];
    int n_macros = m_end - m_start;
    const float inv_sqrt_hd = 0.25f;

    for (int g_loc = 0; g_loc < blks_per_seq; ++g_loc) {
        int g_global = b * blks_per_seq + g_loc;
        int mg0 = g_loc * w_blk;
        int mg1 = mg0 + w_blk;
        if (mg1 > n_macros) mg1 = n_macros;

        // 1. Save pre-block snapshot M^{UMES}_{<M_g}
        if (blk_hist_k != nullptr && blk_hist_v != nullptr) {
            size_t h_off = (((size_t)g_global * BI_UMES_HEADS + h) * BI_UMES_SLOTS + lane) * BI_UMES_HD;
            #pragma unroll
            for (int d = 0; d < BI_UMES_HD; ++d) {
                blk_hist_k[h_off + d] = ks[d];
                blk_hist_v[h_off + d] = vs[d];
            }
        }

        if (mg0 >= n_macros) continue;

        // 2. Read ALL words in active block [mg0, mg1) against frozen past bank (m' < M_g)
        int w_blk_start = macro_word_offs[m_start + mg0];
        int w_blk_end = macro_word_offs[m_start + mg1];
        for (int w = w_blk_start; w < w_blk_end; ++w) {
            const float* qr = q_read + (size_t)w * 64 + h * BI_UMES_HD;
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < BI_UMES_HD; ++d) {
                dot += qr[d] * ks[d];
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

            float out_d[BI_UMES_HD];
            #pragma unroll
            for (int d = 0; d < BI_UMES_HD; ++d) {
                float val = alpha * vs[d];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffff, val, off);
                out_d[d] = val;
            }
            if (lane < BI_UMES_HD) {
                y_copy[(size_t)w * 64 + h * BI_UMES_HD + lane] = out_d[lane];
            }
        }

        // 3. Commit block g's words in causal order ONLY if there is a next block g_loc + 1 < blks_per_seq
        if (mg1 < n_macros) {
            for (int w = w_blk_start; w < w_blk_end; ++w) {
                const float* kw = k_write + (size_t)w * 64 + h * BI_UMES_HD;
                const float* vw = v_write + (size_t)w * 64 + h * BI_UMES_HD;
                float beta = 1.0f / (1.0f + expf(-beta_raw[(size_t)w * BI_UMES_HEADS + h]));

                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < BI_UMES_HD; ++d) dot += proto[d] * kw[d];
                float logit = dot * inv_sqrt_hd;
                float mx = logit;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
                float ex = expf(logit - mx);
                float sm = ex;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, off);
                float a_s = ex / sm;
                float eta = beta * a_s;
                float keep = 1.0f - eta;
                #pragma unroll
                for (int d = 0; d < BI_UMES_HD; ++d) {
                    ks[d] = keep * ks[d] + eta * kw[d];
                    vs[d] = keep * vs[d] + eta * vw[d];
                }
            }
        }
    }
}

__global__ void k_biuice_block_umes_bwd_f32(
    const float* __restrict__ q_read,
    const float* __restrict__ k_write,
    const float* __restrict__ v_write,
    const float* __restrict__ beta_raw,
    const float* __restrict__ slot_proto,
    const float* __restrict__ blk_hist_k,
    const float* __restrict__ blk_hist_v,
    const float* __restrict__ dy_copy,
    const int32_t* __restrict__ seq_macro_offs,
    const int32_t* __restrict__ macro_word_offs,
    float* __restrict__ dq_read,
    float* __restrict__ dk_write,
    float* __restrict__ dv_write,
    float* __restrict__ dbeta_raw,
    float* __restrict__ dslot_proto,
    float* __restrict__ dinit_k,
    float* __restrict__ dinit_v,
    int n_seq,
    int blks_per_seq,
    int w_blk)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = n_seq * BI_UMES_HEADS;
    if (warp_id >= total_warps) return;

    int b = warp_id / BI_UMES_HEADS;
    int h = warp_id % BI_UMES_HEADS;

    float proto[BI_UMES_HD];
    float dproto_acc[BI_UMES_HD];
    float dks[BI_UMES_HD];
    float dvs[BI_UMES_HD];
    size_t proto_base = ((size_t)h * BI_UMES_SLOTS + lane) * BI_UMES_HD;
    #pragma unroll
    for (int d = 0; d < BI_UMES_HD; ++d) {
        proto[d] = slot_proto[proto_base + d];
        dproto_acc[d] = 0.0f;
        dks[d] = 0.0f;
        dvs[d] = 0.0f;
    }

    int m_start = seq_macro_offs[b];
    int m_end = seq_macro_offs[b + 1];
    int n_macros = m_end - m_start;
    const float inv_sqrt_hd = 0.25f;

    // Reverse sweep over blocks g_loc = blks_per_seq - 1 .. 0
    for (int g_loc = blks_per_seq - 1; g_loc >= 0; --g_loc) {
        int mg0 = g_loc * w_blk;
        if (mg0 >= n_macros) continue;
        int mg1 = mg0 + w_blk;
        if (mg1 > n_macros) mg1 = n_macros;

        int g_global = b * blks_per_seq + g_loc;
        size_t h_off = (((size_t)g_global * BI_UMES_HEADS + h) * BI_UMES_SLOTS + lane) * BI_UMES_HD;
        float ks_pre[BI_UMES_HD];
        float vs_pre[BI_UMES_HD];
        #pragma unroll
        for (int d = 0; d < BI_UMES_HD; ++d) {
            ks_pre[d] = blk_hist_k[h_off + d];
            vs_pre[d] = blk_hist_v[h_off + d];
        }

        int w_blk_start = macro_word_offs[m_start + mg0];
        int w_blk_end = macro_word_offs[m_start + mg1];
        int n_bw = w_blk_end - w_blk_start;

        // 1. If block g committed into g+1 (mg1 < n_macros), backprop dks/dvs through block g's word commits
        if (mg1 < n_macros && n_bw > 0) {
            // Replay block g's commits chunk-by-chunk (<= 16 words per replay chunk in registers, max 32*5 = 160 words)
            // First compute forward checkpoints at every 16 words from ks_pre/vs_pre
            float chk_k[21][BI_UMES_HD];
            float chk_v[21][BI_UMES_HD];
            #pragma unroll
            for (int d = 0; d < BI_UMES_HD; ++d) {
                chk_k[0][d] = ks_pre[d];
                chk_v[0][d] = vs_pre[d];
            }
            int n_sub = (n_bw + 15) / 16;
            if (n_sub > 20) n_sub = 20;
            float cur_k[BI_UMES_HD];
            float cur_v[BI_UMES_HD];
            #pragma unroll
            for (int d = 0; d < BI_UMES_HD; ++d) {
                cur_k[d] = ks_pre[d];
                cur_v[d] = vs_pre[d];
            }
            for (int sb = 0; sb < n_sub; ++sb) {
                int j0 = sb * 16;
                int j1 = (j0 + 16 < n_bw) ? (j0 + 16) : n_bw;
                for (int j = j0; j < j1; ++j) {
                    int w = w_blk_start + j;
                    const float* kw = k_write + (size_t)w * 64 + h * BI_UMES_HD;
                    const float* vw = v_write + (size_t)w * 64 + h * BI_UMES_HD;
                    float beta = 1.0f / (1.0f + expf(-beta_raw[(size_t)w * BI_UMES_HEADS + h]));
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < BI_UMES_HD; ++d) dot += proto[d] * kw[d];
                    float logit = dot * inv_sqrt_hd;
                    float mx = logit;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
                    float ex = expf(logit - mx);
                    float sm = ex;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, off);
                    float eta = beta * (ex / sm);
                    float keep = 1.0f - eta;
                    #pragma unroll
                    for (int d = 0; d < BI_UMES_HD; ++d) {
                        cur_k[d] = keep * cur_k[d] + eta * kw[d];
                        cur_v[d] = keep * cur_v[d] + eta * vw[d];
                    }
                }
                #pragma unroll
                for (int d = 0; d < BI_UMES_HD; ++d) {
                    chk_k[sb + 1][d] = cur_k[d];
                    chk_v[sb + 1][d] = cur_v[d];
                }
            }

            // Reverse across sub-blocks sb = n_sub - 1 .. 0
            for (int sb = n_sub - 1; sb >= 0; --sb) {
                int j0 = sb * 16;
                int j1 = (j0 + 16 < n_bw) ? (j0 + 16) : n_bw;
                int slen = j1 - j0;
                float st_k[17][BI_UMES_HD];
                float st_v[17][BI_UMES_HD];
                float st_a[16];
                float st_b[16];
                #pragma unroll
                for (int d = 0; d < BI_UMES_HD; ++d) {
                    st_k[0][d] = chk_k[sb][d];
                    st_v[0][d] = chk_v[sb][d];
                }
                for (int u = 0; u < slen; ++u) {
                    int w = w_blk_start + j0 + u;
                    const float* kw = k_write + (size_t)w * 64 + h * BI_UMES_HD;
                    const float* vw = v_write + (size_t)w * 64 + h * BI_UMES_HD;
                    float beta = 1.0f / (1.0f + expf(-beta_raw[(size_t)w * BI_UMES_HEADS + h]));
                    st_b[u] = beta;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < BI_UMES_HD; ++d) dot += proto[d] * kw[d];
                    float logit = dot * inv_sqrt_hd;
                    float mx = logit;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
                    float ex = expf(logit - mx);
                    float sm = ex;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, off);
                    float a_s = ex / sm;
                    st_a[u] = a_s;
                    float eta = beta * a_s;
                    float keep = 1.0f - eta;
                    #pragma unroll
                    for (int d = 0; d < BI_UMES_HD; ++d) {
                        st_k[u + 1][d] = keep * st_k[u][d] + eta * kw[d];
                        st_v[u + 1][d] = keep * st_v[u][d] + eta * vw[d];
                    }
                }
                for (int u = slen - 1; u >= 0; --u) {
                    int w = w_blk_start + j0 + u;
                    const float* kw = k_write + (size_t)w * 64 + h * BI_UMES_HD;
                    const float* vw = v_write + (size_t)w * 64 + h * BI_UMES_HD;
                    float beta = st_b[u];
                    float a_s = st_a[u];
                    float eta = beta * a_s;
                    float keep = 1.0f - eta;

                    float deta = 0.0f;
                    float dkw_slot[BI_UMES_HD];
                    float dvw_slot[BI_UMES_HD];
                    #pragma unroll
                    for (int d = 0; d < BI_UMES_HD; ++d) {
                        deta += dks[d] * (kw[d] - st_k[u][d]) + dvs[d] * (vw[d] - st_v[u][d]);
                        dkw_slot[d] = eta * dks[d];
                        dvw_slot[d] = eta * dvs[d];
                        dks[d] *= keep;
                        dvs[d] *= keep;
                    }

                    float dbeta_sum = deta * a_s;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) dbeta_sum += __shfl_xor_sync(0xffffffff, dbeta_sum, off);
                    if (lane == 0) {
                        dbeta_raw[(size_t)w * BI_UMES_HEADS + h] = dbeta_sum * beta * (1.0f - beta);
                    }

                    float da = deta * beta;
                    float sum_ada = a_s * da;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) sum_ada += __shfl_xor_sync(0xffffffff, sum_ada, off);
                    float dlogit = a_s * (da - sum_ada) * inv_sqrt_hd;

                    #pragma unroll
                    for (int d = 0; d < BI_UMES_HD; ++d) {
                        dproto_acc[d] += dlogit * kw[d];
                        float dkd = dkw_slot[d] + dlogit * proto[d];
                        float dvd = dvw_slot[d];
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            dkd += __shfl_xor_sync(0xffffffff, dkd, off);
                            dvd += __shfl_xor_sync(0xffffffff, dvd, off);
                        }
                        if (lane == d) {
                            dk_write[(size_t)w * 64 + h * BI_UMES_HD + d] = dkd;
                            dv_write[(size_t)w * 64 + h * BI_UMES_HD + d] = dvd;
                        }
                    }
                }
            }
        }

        // 2. Backprop all word reads in block g against ks_pre / vs_pre
        for (int w = w_blk_start; w < w_blk_end; ++w) {
            const float* qr = q_read + (size_t)w * 64 + h * BI_UMES_HD;
            const float* dy = dy_copy + (size_t)w * 64 + h * BI_UMES_HD;

            float dot = 0.0f;
            float dalpha = 0.0f;
            #pragma unroll
            for (int d = 0; d < BI_UMES_HD; ++d) {
                dot += qr[d] * ks_pre[d];
                dalpha += dy[d] * vs_pre[d];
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
            for (int d = 0; d < BI_UMES_HD; ++d) {
                dvs[d] += alpha * dy[d];
            }
            float sum_ad = alpha * dalpha;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_ad += __shfl_xor_sync(0xffffffff, sum_ad, off);
            float dscore = alpha * (dalpha - sum_ad) * inv_sqrt_hd;

            #pragma unroll
            for (int d = 0; d < BI_UMES_HD; ++d) {
                dks[d] += dscore * qr[d];
                float dqd = dscore * ks_pre[d];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dqd += __shfl_xor_sync(0xffffffff, dqd, off);
                if (lane == d) {
                    dq_read[(size_t)w * 64 + h * BI_UMES_HD + d] = dqd;
                }
            }
        }
    }

    #pragma unroll
    for (int d = 0; d < BI_UMES_HD; ++d) {
        atomicAdd(&dslot_proto[proto_base + d], dproto_acc[d]);
        atomicAdd(&dinit_k[proto_base + d], dks[d]);
        atomicAdd(&dinit_v[proto_base + d], dvs[d]);
    }
}
