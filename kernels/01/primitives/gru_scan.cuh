// kernels/01/primitives/gru_scan.cuh — Galois-01 Multi-Head CxC Continuous-Timescale Warp GRU Scan (D = 128 / 256)
#pragma once
#include "00/common.cuh"

namespace g01_prim {

inline float* s_ext_dru = nullptr;
inline size_t s_ext_dru_cap = 0;

template <int C>
__global__ void k_extrap_gru_scan_fwd_t(
    const float* __restrict__ wx,
    const float* __restrict__ r_gru,
    const float* __restrict__ b_gru_base,
    const float* __restrict__ dbgru_k,
    float* __restrict__ h_prev_tape,
    float* __restrict__ gate_tape,
    float* __restrict__ h_out,
    int B, int K, int T, float clock_span)
{
    constexpr int D = C * 32;
    constexpr int R_STRIDE = C * C * 32;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int N_seq = B * K;
    if (warp_global >= N_seq) return;

    int k = warp_global % K;
    float u_k = ((float)k + 0.5f) / (float)K;
    float xi_rg = 1.0f / (1.0f + (float)(K - 1 - k));
    float clock_bz = (clock_span >= 0.0f)
        ? (clock_span * (0.35f - u_k))
        : (clock_span * (1.0f - xi_rg));

    const float* dbk = dbgru_k + (size_t)k * (3 * D);
    float h_cur[C];
    float bz[C], br[C], bu[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        int d = c * 32 + lane;
        h_cur[c] = 0.0f;
        bz[c] = b_gru_base[0 * D + d] + dbk[0 * D + d] + clock_bz;
        br[c] = b_gru_base[1 * D + d] + dbk[1 * D + d];
        bu[c] = b_gru_base[2 * D + d] + dbk[2 * D + d];
    }

    for (int t = 0; t < T; ++t) {
        size_t st = (size_t)warp_global * T + (size_t)t;
        const float* wx_t = wx + st * (3 * D);
        float* hp_t = h_prev_tape + st * D;
        float* gt_t = gate_tape + st * (4 * D);
        float* ho_t = h_out + st * D;

        #pragma unroll
        for (int c = 0; c < C; ++c) {
            hp_t[c * 32 + lane] = h_cur[c];
        }

        float rz[C], rr[C], ru[C];
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            rz[c] = 0.0f; rr[c] = 0.0f; ru[c] = 0.0f;
            #pragma unroll
            for (int j = 0; j < C; ++j) {
                float hj = h_cur[j];
                int r_off = (c * C + j) * 32 + lane;
                rz[c] += r_gru[0 * R_STRIDE + r_off] * hj;
                rr[c] += r_gru[1 * R_STRIDE + r_off] * hj;
                ru[c] += r_gru[2 * R_STRIDE + r_off] * hj;
            }
        }

        #pragma unroll
        for (int c = 0; c < C; ++c) {
            int d = c * 32 + lane;
            float z_v = 1.0f / (1.0f + expf(-(wx_t[0 * D + d] + rz[c] + bz[c])));
            float r_v = 1.0f / (1.0f + expf(-(wx_t[1 * D + d] + rr[c] + br[c])));
            float n_v = tanhf(wx_t[2 * D + d] + r_v * ru[c] + bu[c]);
            float h_new = (1.0f - z_v) * h_cur[c] + z_v * n_v;

            gt_t[0 * D + d] = z_v;
            gt_t[1 * D + d] = r_v;
            gt_t[2 * D + d] = n_v;
            gt_t[3 * D + d] = ru[c];
            ho_t[d] = h_new;
            h_cur[c] = h_new;
        }
    }
}

template <int C>
__global__ void k_extrap_gru_scan_bwd_t(
    const float* __restrict__ r_gru,
    const float* __restrict__ h_prev_tape,
    const float* __restrict__ gate_tape,
    const float* __restrict__ dh_out,
    float* __restrict__ dwx_out,
    float* __restrict__ dru_tape_out,
    int B, int K, int T)
{
    constexpr int D = C * 32;
    constexpr int R_STRIDE = C * C * 32;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int N_seq = B * K;
    if (warp_global >= N_seq) return;

    float dh_next[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) dh_next[c] = 0.0f;

    for (int t = T - 1; t >= 0; --t) {
        size_t st = (size_t)warp_global * T + (size_t)t;
        const float* hp_t = h_prev_tape + st * D;
        const float* gt_t = gate_tape + st * (4 * D);
        const float* dho_t = dh_out + st * D;
        float* dwx_t = dwx_out + st * (3 * D);
        float* dru_t = dru_tape_out + st * D;

        float dz_pre[C], dr_pre[C], dru_loc[C], dh_prev_dir[C];
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            int d = c * 32 + lane;
            float dh = dh_next[c] + dho_t[d];
            float h_p = hp_t[d];
            float z_v = gt_t[0 * D + d];
            float r_v = gt_t[1 * D + d];
            float n_v = gt_t[2 * D + d];
            float ru_v = gt_t[3 * D + d];

            float dn = dh * z_v;
            float dz = dh * (n_v - h_p);
            dh_prev_dir[c] = dh * (1.0f - z_v);

            float dup = dn * (1.0f - n_v * n_v);
            float dr = dup * ru_v;
            float dru_v = dup * r_v;
            dru_loc[c] = dru_v;
            dr_pre[c] = dr * r_v * (1.0f - r_v);
            dz_pre[c] = dz * z_v * (1.0f - z_v);

            dwx_t[0 * D + d] = dz_pre[c];
            dwx_t[1 * D + d] = dr_pre[c];
            dwx_t[2 * D + d] = dup;
            dru_t[d] = dru_v;
        }

        #pragma unroll
        for (int j = 0; j < C; ++j) {
            float acc = dh_prev_dir[j];
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                int r_off = (c * C + j) * 32 + lane;
                acc += r_gru[0 * R_STRIDE + r_off] * dz_pre[c];
                acc += r_gru[1 * R_STRIDE + r_off] * dr_pre[c];
                acc += r_gru[2 * R_STRIDE + r_off] * dru_loc[c];
            }
            dh_next[j] = acc;
        }
    }
}

template <int C>
__global__ void k_extrap_gru_rec_dw_t(
    const float* __restrict__ h_prev_tape,
    const float* __restrict__ dwx_tape,
    const float* __restrict__ dru_tape,
    float* __restrict__ dr_gru,
    float* __restrict__ db_gru_base,
    int rows)
{
    constexpr int D = C * 32;
    constexpr int R_STRIDE = C * C * 32;
    int lane = blockIdx.x;
    int tid = threadIdx.x;
    if (lane >= 32 || tid >= C * C) return;
    int r_tiles = gridDim.y;
    int r_tid = blockIdx.y;
    int r_begin = (rows * r_tid) / r_tiles;
    int r_end = (rows * (r_tid + 1)) / r_tiles;
    if (r_begin >= r_end) return;

    int c = tid / C;
    int j = tid % C;
    int dc = c * 32 + lane;
    int dj = j * 32 + lane;

    float drz = 0.0f, drr = 0.0f, dru_acc = 0.0f;
    float dbz = 0.0f, dbr = 0.0f, dbu = 0.0f;

    for (int r = r_begin; r < r_end; ++r) {
        float hj = h_prev_tape[(size_t)r * D + dj];
        float dz = dwx_tape[(size_t)r * (3 * D) + 0 * D + dc];
        float dr = dwx_tape[(size_t)r * (3 * D) + 1 * D + dc];
        float du = dwx_tape[(size_t)r * (3 * D) + 2 * D + dc];
        float dr_u = dru_tape[(size_t)r * D + dc];
        drz += dz * hj;
        drr += dr * hj;
        dru_acc += dr_u * hj;
        if (j == 0) {
            dbz += dz;
            dbr += dr;
            dbu += du;
        }
    }

    int r_off = (c * C + j) * 32 + lane;
    atomicAdd(&dr_gru[0 * R_STRIDE + r_off], drz);
    atomicAdd(&dr_gru[1 * R_STRIDE + r_off], drr);
    atomicAdd(&dr_gru[2 * R_STRIDE + r_off], dru_acc);
    if (j == 0) {
        atomicAdd(&db_gru_base[0 * D + dc], dbz);
        atomicAdd(&db_gru_base[1 * D + dc], dbr);
        atomicAdd(&db_gru_base[2 * D + dc], dbu);
    }
}

template <int C>
__global__ void k_extrap_dbgru_k_dw_t(
    const float* __restrict__ dwx_tape,
    float* __restrict__ ddbgru_k_out,
    int B, int K, int T)
{
    constexpr int D = C * 32;
    int k = blockIdx.x;
    int d = threadIdx.x;
    if (k >= K || d >= D) return;

    float az = 0.0f, ar = 0.0f, au = 0.0f;
    for (int b = 0; b < B; ++b) {
        size_t base = (size_t)(b * K + k) * T;
        for (int t = 0; t < T; ++t) {
            const float* dw = dwx_tape + (base + (size_t)t) * (3 * D);
            az += dw[0 * D + d];
            ar += dw[1 * D + d];
            au += dw[2 * D + d];
        }
    }
    ddbgru_k_out[(size_t)k * (3 * D) + 0 * D + d] = az;
    ddbgru_k_out[(size_t)k * (3 * D) + 1 * D + d] = ar;
    ddbgru_k_out[(size_t)k * (3 * D) + 2 * D + d] = au;
}

} // namespace g01_prim
