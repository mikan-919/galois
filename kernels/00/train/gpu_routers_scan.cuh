#pragma once
#include "00/common.cuh"

namespace {
__global__ void k_init_route_stats(int32_t* __restrict__ st, int which) {
    if (threadIdx.x == 0) {
        if (which == 1) {
            st[0] = 1; // max_f1 >= 1
            st[1] = 0; // uncapped_fires1
        } else {
            st[2] = 1; // max_f2 >= 1
            st[3] = 0; // uncapped_fires2
            st[4] = 0; // tot_act1
        }
    }
}

__device__ __forceinline__ int gpu_utf8_dfa_raw(uint8_t st, int b) {
    if (b < 0 || b >= 257) return -1;
    switch (st & 7u) {
        case 0:
            if (b < 128 || b == 256) return 0;
            if (b >= 0xC2 && b < 0xE0) return 1;
            if (b == 0xE0) return 4;
            if (b == 0xED) return 5;
            if (b > 0xE0 && b < 0xF0) return 2;
            if (b == 0xF0) return 6;
            if (b == 0xF4) return 7;
            if (b > 0xF0 && b < 0xF4) return 3;
            return -1;
        case 1: return (b >= 0x80 && b < 0xC0) ? 0 : -1;
        case 2: return (b >= 0x80 && b < 0xC0) ? 1 : -1;
        case 3: return (b >= 0x80 && b < 0xC0) ? 2 : -1;
        case 4: return (b >= 0xA0 && b < 0xC0) ? 1 : -1;
        case 5: return (b >= 0x80 && b < 0xA0) ? 1 : -1;
        case 6: return (b >= 0x90 && b < 0xC0) ? 2 : -1;
        default: return (b >= 0x80 && b < 0x90) ? 2 : -1;
    }
}

__device__ __forceinline__ uint8_t gpu_utf8_dfa_step(uint8_t state, int sym) {
    if (sym < 0 || sym >= 257) return 0u;
    int ns = gpu_utf8_dfa_raw(state, sym);
    if (ns >= 0) return (uint8_t)ns;
    int retry = gpu_utf8_dfa_raw(0u, sym);
    return (retry >= 0) ? (uint8_t)retry : 0u;
}

__device__ __forceinline__ void gpu_hash_span_2head(
    const int32_t* __restrict__ d_tok_seq, int start_t, int end_t, int n_slots,
    int32_t* out0, int32_t* out1
) {
    uint64_t mask = (uint64_t)(n_slots - 1);
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x84222325cbf29ce4ULL;
    int len = end_t - start_t + 1;
    int take_n = (len < 16) ? len : 16;
    for (int i = 0; i < take_n; ++i) {
        uint64_t b = ((uint64_t)(uint32_t)d_tok_seq[start_t + i]) & 0xFFULL;
        h1 ^= b;
        h1 *= 0x1000000001b3ULL;
        h2 ^= (b + 0x9E37ULL);
        h2 *= 0xBF58476D1CE4E5B9ULL;
    }
    uint64_t ulen = (uint64_t)len;
    h1 ^= ulen * 0x9E3779B97F4A7C15ULL;
    h2 ^= ulen * 0x94D049BB133111EBULL;
    *out0 = (int32_t)((h1 >> 16) & mask);
    *out1 = (int32_t)((h2 >> 16) & mask);
}

__device__ __forceinline__ void gpu_hash_super_span_2head(
    const int32_t* __restrict__ sh0_seq, const int32_t* __restrict__ sh1_seq,
    int start_m, int end_m, int n_slots, int32_t* out0, int32_t* out1
) {
    uint64_t mask = (uint64_t)(n_slots - 1);
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    int len = end_m - start_m + 1;
    int take_n = (len < 16) ? len : 16;
    for (int i = 0; i < take_n; ++i) {
        uint64_t a = (uint64_t)(uint32_t)sh0_seq[start_m + i];
        uint64_t b = (uint64_t)(uint32_t)sh1_seq[start_m + i];
        uint64_t u = (a << 32) | b;
        h1 = (h1 ^ u) * 0x1000000001b3ULL;
        h2 = (h2 * 0xBF58476D1CE4E5B9ULL) ^ (u * 0x94D049BB133111EBULL);
    }
    uint64_t ulen = (uint64_t)len;
    h1 ^= ulen * 0x9E3779B97F4A7C15ULL;
    h2 ^= ulen * 0x94D049BB133111EBULL;
    *out0 = (int32_t)((h1 >> 16) & mask);
    *out1 = (int32_t)((h2 >> 16) & mask);
}

static constexpr float GPU_LN2_F32     = 0.6931471805599453f;
static constexpr int   GPU_MAX_S1_CHK  = 64;
static constexpr int   GPU_MAX_S2_CHK  = 16;
static constexpr int   GPU_MAX_S2_RUN  = 8;
static constexpr float GPU_MDL_CAP_BIT = 5.6f;

// 1 warp (32 threads) per sequence in the current tile
__global__ void k_gpu_router1_scan_tile(
    const int32_t* __restrict__ d_tok_tile,
    const float*   __restrict__ d_surp1_tile,
    const float*   __restrict__ d_proj4_tile,
    const float*   __restrict__ d_mlp1_state,
    uint8_t*       __restrict__ d_fired1_all,
    int32_t*       __restrict__ d_n_act1,
    int32_t*       __restrict__ d_ev1_t,
    int32_t*       __restrict__ d_ev1_start,
    float*         __restrict__ d_ev1_p,
    float*         __restrict__ d_ev1_sbits,
    int32_t*       __restrict__ d_ev1_sh0,
    int32_t*       __restrict__ d_ev1_sh1,
    int32_t*       __restrict__ d_r1_stats,
    int tile_idx, int b_tile, int seq_len, int span_slots, float h1_bits, int use_toll
) {
    __shared__ float sm_w[145];
    int bi   = (int)blockIdx.x;
    int lane = (int)threadIdx.x & 31;
    if (bi >= b_tile) return;

    if (use_toll && d_mlp1_state) {
        for (int i = lane; i < 145; i += 32) sm_w[i] = d_mlp1_state[i];
    }
    __syncwarp();

    int g_bi        = tile_idx * b_tile + bi;
    int tile_base   = bi * seq_len;
    size_t glo_base = (size_t)g_bi * seq_len;

    float   accum          = 0.0f;
    float   raw_chunk_bits = 0.0f;
    int     run_len        = 0;
    int     chunk_start    = 0;
    float   s_ema4         = 3.0f;
    uint8_t dfa_state      = 0u;
    int     n_ev           = 0;

    for (int t = 0; t < seq_len; ++t) {
        int rt = tile_base + t;
        int tk = d_tok_tile[rt];
        run_len += 1;
        dfa_state = gpu_utf8_dfa_step(dfa_state, tk);
        bool char_ready = (dfa_state == 0u);

        float s_bits_cur = (t == 0) ? 0.0f : (d_surp1_tile[rt] / GPU_LN2_F32);
        raw_chunk_bits += s_bits_cur;
        if (t > 0) s_ema4 = 0.75f * s_ema4 + 0.25f * s_bits_cur;

        bool  want_fire = false;
        float p_t       = 1.0f;
        if (!use_toll) {
            float s_b = (t == 0) ? h1_bits : s_bits_cur;
            accum += s_b;
            p_t = 1.0f / (1.0f + expf(-(accum - h1_bits) / 0.8f));
            want_fire = (t == 0)
                     || (char_ready && accum >= h1_bits)
                     || (char_ready && run_len >= GPU_MAX_S1_CHK - 3)
                     || (run_len >= GPU_MAX_S1_CHK);
        } else if (t == 0) {
            want_fire = true;
            p_t = 1.0f;
        } else {
            const float* p4 = d_proj4_tile + (size_t)rt * 4;
            float feat[7] = {
                p4[0], p4[1], p4[2], p4[3],
                s_bits_cur * 0.125f, s_ema4 * 0.125f, (float)run_len * 0.0625f
            };
            float hj = 0.0f;
            if (lane < 16) {
                const float* w1j = &sm_w[lane * 7];
                float z = sm_w[112 + lane];
                #pragma unroll
                for (int k = 0; k < 7; ++k) z += w1j[k] * feat[k];
                hj = tanhf(z);
            }
            float logit = sm_w[144];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                logit += sm_w[128 + j] * __shfl_sync(0xffffffffu, hj, j);
            }
            float u_t = 1.0f / (1.0f + expf(-logit));
            accum += u_t * s_bits_cur;
            p_t = 1.0f / (1.0f + expf(-(accum - h1_bits) / 0.6f));
            want_fire = (char_ready && accum >= h1_bits)
                     || (char_ready && run_len >= GPU_MAX_S1_CHK - 3)
                     || (run_len >= GPU_MAX_S1_CHK);
        }

        if (lane == 0) {
            d_fired1_all[glo_base + t] = want_fire ? 1u : 0u;
            if (want_fire) {
                size_t eslot = glo_base + n_ev;
                d_ev1_t[eslot]     = t;
                d_ev1_start[eslot] = chunk_start;
                d_ev1_p[eslot]     = (n_ev == 0) ? 1.0f : fminf(0.995f, fmaxf(0.05f, p_t));
                d_ev1_sbits[eslot] = (n_ev == 0) ? 0.0f : raw_chunk_bits;
                int32_t sh0 = 0, sh1 = 0;
                gpu_hash_span_2head(d_tok_tile + tile_base, chunk_start, t, span_slots, &sh0, &sh1);
                d_ev1_sh0[eslot] = sh0;
                d_ev1_sh1[eslot] = sh1;
                n_ev += 1;
            }
        }
        if (want_fire) {
            chunk_start    = (t == 0) ? 0 : ((t + 1 < seq_len) ? (t + 1) : (seq_len - 1));
            accum          = 0.0f;
            raw_chunk_bits = 0.0f;
            run_len        = 0;
        }
    }

    if (lane == 0) {
        d_n_act1[g_bi] = n_ev;
        atomicMax(&d_r1_stats[0], n_ev);
        atomicAdd(&d_r1_stats[1], n_ev);
    }
}

__global__ void k_gpu_router1_scatter_layout(
    int32_t*       __restrict__ d_n_act1,
    const int32_t* __restrict__ d_ev1_t,
    const int32_t* __restrict__ d_ev1_start,
    const float*   __restrict__ d_ev1_p,
    const float*   __restrict__ d_ev1_sbits,
    const int32_t* __restrict__ d_ev1_sh0,
    const int32_t* __restrict__ d_ev1_sh1,
    int32_t*       __restrict__ d_sel1_idx,
    float*         __restrict__ d_p1_sel,
    float*         __restrict__ d_ev1_sbits_pad,
    int32_t*       __restrict__ d_span1_h0,
    int32_t*       __restrict__ d_span1_h1,
    int32_t*       __restrict__ d_pool1_dst,
    int32_t*       __restrict__ d_chunk1_pos,
    int32_t*       __restrict__ d_subslot1_idx,
    int32_t*       __restrict__ d_seq1_offs,
    int b_super, int seq_len, int m1_step, int ks
) {
    int bi  = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (bi >= b_super) return;

    int total_m1  = b_super * m1_step;
    int row_base  = bi * seq_len;
    int slot_base = bi * m1_step;
    int n_raw     = d_n_act1[bi];
    int n_act     = (n_raw < m1_step) ? n_raw : m1_step;

    if (tid == 0) {
        d_n_act1[bi]    = n_act;
        d_seq1_offs[bi] = slot_base;
        if (bi == b_super - 1) d_seq1_offs[b_super] = total_m1;
    }
    for (int t = tid; t < seq_len; t += (int)blockDim.x) {
        d_pool1_dst[row_base + t] = total_m1;
    }
    __syncthreads();

    size_t ebase = (size_t)bi * seq_len;
    for (int m = tid; m < n_act; m += (int)blockDim.x) {
        int slot  = slot_base + m;
        int ev_t  = d_ev1_t[ebase + m];
        int ev_st = d_ev1_start[ebase + m];
        int row   = row_base + ev_t;
        d_sel1_idx[slot]      = row;
        d_p1_sel[slot]        = d_ev1_p[ebase + m];
        d_ev1_sbits_pad[slot] = d_ev1_sbits[ebase + m];
        d_span1_h0[slot]      = d_ev1_sh0[ebase + m];
        d_span1_h1[slot]      = d_ev1_sh1[ebase + m];

        if (m > 0) {
            for (int rp = row_base + ev_st; rp < row; ++rp) {
                d_pool1_dst[rp] = slot;
            }
        }
        int next_t = (m + 1 < n_act) ? d_ev1_t[ebase + m + 1] : seq_len;
        for (int tt = ev_t; tt < next_t; ++tt) {
            int cpos = tt - ev_t;
            if (cpos >= GPU_MAX_S1_CHK) cpos = GPU_MAX_S1_CHK - 1;
            d_chunk1_pos[row_base + tt] = cpos;
            d_subslot1_idx[row_base + tt] = (ks <= 1) ? slot : (slot * ks + ((cpos < ks) ? cpos : (ks - 1)));
        }
    }

    int last_tok = row_base + seq_len - 1;
    for (int pad = n_act + tid; pad < m1_step; pad += (int)blockDim.x) {
        int slot = slot_base + pad;
        d_sel1_idx[slot]      = last_tok;
        d_p1_sel[slot]        = 0.0f;
        d_ev1_sbits_pad[slot] = 0.0f;
        d_span1_h0[slot]      = 0;
        d_span1_h1[slot]      = 0;
    }
}

// 1 warp (32 threads) per sequence across all B_super sequences
__global__ void k_gpu_router2_scan(
    const int32_t* __restrict__ d_n_act1,
    const float*   __restrict__ d_ev1_sbits_pad,
    const int32_t* __restrict__ d_span1_h0,
    const int32_t* __restrict__ d_span1_h1,
    const float*   __restrict__ d_r2_proj8,
    const float*   __restrict__ d_mlp2_state,
    uint8_t*       __restrict__ d_fired2_all,
    float*         __restrict__ d_s2_bits_trace,
    float*         __restrict__ d_dcos_trace,
    int32_t*       __restrict__ d_n_act2,
    int32_t*       __restrict__ d_ev2_m,
    int32_t*       __restrict__ d_ev2_start,
    float*         __restrict__ d_ev2_p,
    int32_t*       __restrict__ d_ev2_sh0,
    int32_t*       __restrict__ d_ev2_sh1,
    int32_t*       __restrict__ d_r2_stats,
    int b_super, int m1_step, int span_slots, float h1_bits, float h2_bits, int use_toll
) {
    __shared__ float sm_w[145];
    int bi   = (int)blockIdx.x;
    int lane = (int)threadIdx.x & 31;
    if (bi >= b_super) return;

    if (use_toll && d_mlp2_state) {
        for (int i = lane; i < 145; i += 32) sm_w[i] = d_mlp2_state[i];
    }
    __syncwarp();

    int m1_base = bi * m1_step;
    int n_act1  = d_n_act1[bi];
    if (n_act1 < 1) n_act1 = 1;

    float prev_z4[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
    float accum2       = 0.0f;
    int   run_len2     = 0;
    float s2_ema4      = 2.0f;
    int   chunk2_start = 0;
    int   n_ev2        = 0;
    float h1_denom     = fmaxf(1.0f, h1_bits);

    for (int m = 0; m < n_act1; ++m) {
        int   slot1   = m1_base + m;
        float ev_bits = d_ev1_sbits_pad[slot1];
        run_len2 += 1;

        bool  want_fire2 = false;
        float p2_t       = 1.0f;
        float s2_b       = 0.0f;
        float dc         = 0.0f;

        if (!use_toll) {
            float s_b = (m == 0) ? h2_bits : ev_bits;
            accum2 += s_b;
            p2_t       = 1.0f / (1.0f + expf(-(accum2 - h2_bits) / 0.8f));
            want_fire2 = (m == 0) || (accum2 >= h2_bits) || (run_len2 >= GPU_MAX_S2_RUN);
            s2_b       = (m == 0) ? 0.0f : ev_bits;
        } else {
            const float* p8 = d_r2_proj8 + (size_t)slot1 * 8;
            float n2  = p8[4]*p8[4] + p8[5]*p8[5] + p8[6]*p8[6] + p8[7]*p8[7] + 1e-12f;
            float inv = 1.0f / sqrtf(n2);
            float z0 = p8[4]*inv, z1 = p8[5]*inv, z2 = p8[6]*inv, z3 = p8[7]*inv;
            if (m == 0) {
                prev_z4[0] = z0; prev_z4[1] = z1; prev_z4[2] = z2; prev_z4[3] = z3;
                want_fire2 = true;
                p2_t       = 1.0f;
            } else {
                float cos_m = z0*prev_z4[0] + z1*prev_z4[1] + z2*prev_z4[2] + z3*prev_z4[3];
                cos_m = fminf(1.0f, fmaxf(-1.0f, cos_m));
                prev_z4[0] = z0; prev_z4[1] = z1; prev_z4[2] = z2; prev_z4[3] = z3;
                dc = 1.0f - cos_m;
                float ev_rel = fminf(2.5f, fmaxf(0.25f, ev_bits / h1_denom));
                s2_b = 1.25f * dc + 1.0f * ev_rel;
                s2_ema4 = 0.75f * s2_ema4 + 0.25f * s2_b;

                float feat[7] = {
                    p8[0], p8[1], p8[2], p8[3],
                    s2_b * 0.125f, s2_ema4 * 0.125f, (float)run_len2 * 0.125f
                };
                float hj = 0.0f;
                if (lane < 16) {
                    const float* w1j = &sm_w[lane * 7];
                    float z = sm_w[112 + lane];
                    #pragma unroll
                    for (int k = 0; k < 7; ++k) z += w1j[k] * feat[k];
                    hj = tanhf(z);
                }
                float logit = sm_w[144];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    logit += sm_w[128 + j] * __shfl_sync(0xffffffffu, hj, j);
                }
                float u2 = 1.0f / (1.0f + expf(-logit));
                accum2 += u2 * s2_b;
                p2_t       = 1.0f / (1.0f + expf(-(accum2 - h2_bits) / 0.6f));
                want_fire2 = (accum2 >= h2_bits) || (run_len2 >= GPU_MAX_S2_RUN);
            }
        }

        if (lane == 0) {
            d_s2_bits_trace[slot1] = s2_b;
            d_dcos_trace[slot1]    = dc;
            d_fired2_all[slot1]    = want_fire2 ? 1u : 0u;
            if (want_fire2) {
                size_t eslot = (size_t)m1_base + n_ev2;
                d_ev2_m[eslot]     = m;
                d_ev2_start[eslot] = chunk2_start;
                d_ev2_p[eslot]     = (n_ev2 == 0) ? 1.0f : fminf(0.995f, fmaxf(0.05f, p2_t));
                int32_t sh2_0 = 0, sh2_1 = 0;
                gpu_hash_super_span_2head(
                    d_span1_h0 + m1_base, d_span1_h1 + m1_base,
                    chunk2_start, m, span_slots, &sh2_0, &sh2_1
                );
                d_ev2_sh0[eslot] = sh2_0;
                d_ev2_sh1[eslot] = sh2_1;
                n_ev2 += 1;
            }
        }
        if (want_fire2) {
            int max_st = (n_act1 > 0) ? (n_act1 - 1) : 0;
            chunk2_start = (m == 0) ? 0 : ((m + 1 < max_st) ? (m + 1) : max_st);
            accum2       = 0.0f;
            run_len2     = 0;
        }
    }

    for (int m = n_act1 + lane; m < m1_step; m += 32) {
        int slot1 = m1_base + m;
        d_fired2_all[slot1]    = 0u;
        d_s2_bits_trace[slot1] = 0.0f;
        d_dcos_trace[slot1]    = 0.0f;
    }

    if (lane == 0) {
        d_n_act2[bi] = n_ev2;
        atomicMax(&d_r2_stats[2], n_ev2);
        atomicAdd(&d_r2_stats[3], n_ev2);
        atomicAdd(&d_r2_stats[4], n_act1);
    }
}

__global__ void k_gpu_router2_scatter_layout(
    const int32_t* __restrict__ d_n_act1,
    int32_t*       __restrict__ d_n_act2,
    const int32_t* __restrict__ d_ev2_m,
    const int32_t* __restrict__ d_ev2_start,
    const float*   __restrict__ d_ev2_p,
    const int32_t* __restrict__ d_ev2_sh0,
    const int32_t* __restrict__ d_ev2_sh1,
    int32_t*       __restrict__ d_sel2_idx,
    float*         __restrict__ d_p2_sel,
    int32_t*       __restrict__ d_span2_h0,
    int32_t*       __restrict__ d_span2_h1,
    int32_t*       __restrict__ d_pool2_dst,
    int32_t*       __restrict__ d_chunk2_pos,
    int32_t*       __restrict__ d_subslot2_idx,
    int32_t*       __restrict__ d_seq2_offs,
    int b_super, int m1_step, int m2_step, int ks2
) {
    int bi  = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (bi >= b_super) return;

    int total_m2   = b_super * m2_step;
    int m1_base    = bi * m1_step;
    int slot2_base = bi * m2_step;
    int n_act1     = d_n_act1[bi];
    if (n_act1 < 1) n_act1 = 1;
    int n_raw2     = d_n_act2[bi];
    int n_act2     = (n_raw2 < m2_step) ? n_raw2 : m2_step;

    if (tid == 0) {
        d_n_act2[bi]    = n_act2;
        d_seq2_offs[bi] = slot2_base;
        if (bi == b_super - 1) d_seq2_offs[b_super] = total_m2;
    }
    for (int m = tid; m < m1_step; m += (int)blockDim.x) {
        d_pool2_dst[m1_base + m] = total_m2;
    }
    __syncthreads();

    size_t ebase = (size_t)bi * m1_step;
    for (int m2 = tid; m2 < n_act2; m2 += (int)blockDim.x) {
        int slot2  = slot2_base + m2;
        int ev_m   = d_ev2_m[ebase + m2];
        int ev_st  = d_ev2_start[ebase + m2];
        int row_m1 = m1_base + ev_m;
        d_sel2_idx[slot2] = row_m1;
        d_p2_sel[slot2]   = d_ev2_p[ebase + m2];
        d_span2_h0[slot2] = d_ev2_sh0[ebase + m2];
        d_span2_h1[slot2] = d_ev2_sh1[ebase + m2];

        if (m2 > 0) {
            for (int rp = m1_base + ev_st; rp < row_m1; ++rp) {
                d_pool2_dst[rp] = slot2;
            }
        }
        int next_m = (m2 + 1 < n_act2) ? d_ev2_m[ebase + m2 + 1] : n_act1;
        for (int mm = ev_m; mm < next_m; ++mm) {
            int cpos = mm - ev_m;
            if (cpos >= GPU_MAX_S2_CHK) cpos = GPU_MAX_S2_CHK - 1;
            d_chunk2_pos[m1_base + mm]   = cpos;
            d_subslot2_idx[m1_base + mm] = (ks2 <= 1) ? slot2 : (slot2 * ks2 + ((cpos < ks2) ? cpos : (ks2 - 1)));
        }
    }

    int last_s2 = slot2_base + ((n_act2 > 0) ? (n_act2 - 1) : 0);
    for (int mm = n_act1 + tid; mm < m1_step; mm += (int)blockDim.x) {
        d_chunk2_pos[m1_base + mm]   = 0;
        d_subslot2_idx[m1_base + mm] = (ks2 <= 1) ? last_s2 : (last_s2 * ks2);
    }

    int last_m1 = m1_base + ((n_act1 > 0) ? (n_act1 - 1) : 0);
    for (int pad2 = n_act2 + tid; pad2 < m2_step; pad2 += (int)blockDim.x) {
        int slot2 = slot2_base + pad2;
        d_sel2_idx[slot2] = last_m1;
        d_p2_sel[slot2]   = 0.0f;
        d_span2_h0[slot2] = 0;
        d_span2_h1[slot2] = 0;
    }
}


} // namespace
