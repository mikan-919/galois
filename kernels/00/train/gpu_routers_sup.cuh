#pragma once
#include "00/common.cuh"

namespace {
// Device-pointer gather / scatter-add / embed / H-Net EMA (zero CPU index uploads!)
__global__ void k_gather_rows_dev_f32(
    const float* __restrict__ src, const int32_t* __restrict__ d_idx,
    float* __restrict__ dst, int n_idx, int dim
) {
    if ((dim & 3) == 0 && (((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u) {
        int dim4 = dim >> 2;
        size_t tot4 = (size_t)n_idx * dim4;
        size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= tot4) return;
        int row  = (int)(idx4 / (size_t)dim4);
        int col4 = (int)(idx4 - (size_t)row * dim4);
        int srow = d_idx[row];
        reinterpret_cast<float4*>(dst)[idx4] =
            reinterpret_cast<const float4*>(src)[(size_t)srow * dim4 + col4];
    } else {
        size_t tot = (size_t)n_idx * dim;
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= tot) return;
        int row = (int)(idx / (size_t)dim);
        int col = (int)(idx - (size_t)row * dim);
        dst[idx] = src[(size_t)d_idx[row] * dim + col];
    }
}

__global__ void k_scatter_add_rows_dev_f32(
    const float* __restrict__ src, const int32_t* __restrict__ d_idx,
    float* __restrict__ dst, int n_idx, int dim
) {
    size_t tot = (size_t)n_idx * dim;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int row  = (int)(idx / (size_t)dim);
    int col  = (int)(idx - (size_t)row * dim);
    int drow = d_idx[row];
    atomicAdd(&dst[(size_t)drow * dim + col], src[idx]);
}

__global__ void k_hnet_ema_fwd_dev_f32(
    const float* __restrict__ c_in, const float* __restrict__ p_sel,
    const int32_t* __restrict__ seq_offs, float* __restrict__ c_bar,
    int batch, int dim
) {
    int b   = (int)blockIdx.x;
    int col = (int)(blockIdx.y * blockDim.x + threadIdx.x);
    if (b >= batch || col >= dim) return;
    int s0 = seq_offs[b];
    int s1 = seq_offs[b + 1];
    float acc = 0.0f;
    for (int m = s0; m < s1; ++m) {
        float cv = c_in[(size_t)m * dim + col];
        if (m == s0) {
            acc = cv;
        } else {
            float pm = p_sel[m];
            acc = pm * cv + (1.0f - pm) * acc;
        }
        c_bar[(size_t)m * dim + col] = acc;
    }
}

__global__ void k_hnet_ema_bwd_dev_nodp_f32(
    const float* __restrict__ p_sel, const int32_t* __restrict__ seq_offs,
    const float* __restrict__ d_cbar, float* __restrict__ dc_in,
    int batch, int dim
) {
    int b   = (int)blockIdx.x;
    int col = (int)(blockIdx.y * blockDim.x + threadIdx.x);
    if (b >= batch || col >= dim) return;
    int s0 = seq_offs[b];
    int s1 = seq_offs[b + 1];
    float g_next = 0.0f;
    for (int m = s1 - 1; m >= s0; --m) {
        float g = d_cbar[(size_t)m * dim + col] + g_next;
        if (m == s0) {
            dc_in[(size_t)m * dim + col] = g;
            g_next = 0.0f;
        } else {
            float pm = p_sel[m];
            dc_in[(size_t)m * dim + col] = pm * g;
            g_next = (1.0f - pm) * g;
        }
    }
}

// GPU TollMlp Stage-1 Supervision per tile + Stage-2 Supervision + Device Adam Step
__global__ void k_gpu_route1_sup_tile(
    const float*   __restrict__ d_surp1_all,
    const float*   __restrict__ d_surp_fin_tile,
    const float*   __restrict__ d_proj4_all,
    const uint8_t* __restrict__ d_fired1_all,
    const float*   __restrict__ d_mlp1_state,
    float*         __restrict__ d_dp4_tile,
    float*         __restrict__ d_mlp1_grad,
    int tile_idx, int b_tile, int seq_len, float eff_l1, float inv_n1
) {
    __shared__ float sm_w[145];
    int bi   = (int)blockIdx.x;
    int lane = (int)threadIdx.x & 31;
    if (bi >= b_tile) return;

    for (int i = lane; i < 145; i += 32) sm_w[i] = d_mlp1_state[i];
    __syncwarp();

    int g_bi      = tile_idx * b_tile + bi;
    int tile_base = bi * seq_len;
    size_t g_base = (size_t)g_bi * seq_len;

    if (lane < 4 && seq_len > 0) {
        d_dp4_tile[(size_t)tile_base * 4 + lane] = 0.0f;
        d_dp4_tile[(size_t)(tile_base + seq_len - 1) * 4 + lane] = 0.0f;
    }

    float acc_w1[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_b1    = 0.0f;
    float acc_w2    = 0.0f;
    float acc_b2    = 0.0f;

    float s_ema4 = 3.0f;
    int   run_l  = 0;

    for (int t = 1; t < seq_len - 1; ++t) {
        size_t rg = g_base + t;
        int    rt = tile_base + t;
        if (d_fired1_all[rg]) run_l = 1; else run_l += 1;

        float s_bits = d_surp1_all[rg] / GPU_LN2_F32;
        s_ema4 = 0.75f * s_ema4 + 0.25f * s_bits;

        float s_loc1 = fminf(GPU_MDL_CAP_BIT, d_surp1_all[rg + 1] / GPU_LN2_F32);
        float s_fin1 = d_surp_fin_tile[rt + 1] / GPU_LN2_F32;
        float gain1  = fmaxf(-1.0f, s_loc1 - s_fin1);
        float gain2  = 0.0f;
        if (t + 2 < seq_len) {
            float s_loc2 = fminf(GPU_MDL_CAP_BIT, d_surp1_all[rg + 2] / GPU_LN2_F32);
            float s_fin2 = d_surp_fin_tile[rt + 2] / GPU_LN2_F32;
            gain2 = fmaxf(0.0f, s_loc2 - s_fin2);
        }
        float g_bits   = gain1 + 0.5f * gain2;
        float target_u = fminf(0.99f, fmaxf(0.002f, 1.0f / (1.0f + expf(-(g_bits - eff_l1) / 0.14f))));

        const float* p4 = d_proj4_all + rg * 4;
        float feat[7] = {
            p4[0], p4[1], p4[2], p4[3],
            s_bits * 0.125f, s_ema4 * 0.125f, (float)run_l * 0.0625f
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
        float u_t    = 1.0f / (1.0f + expf(-logit));
        float dlogit = u_t - target_u;
        if (lane == 0) acc_b2 += dlogit;

        float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
        if (lane < 16) {
            acc_w2 += dlogit * hj;
            float dz = dlogit * sm_w[128 + lane] * (1.0f - hj * hj);
            acc_b1 += dz;
            const float* w1j = &sm_w[lane * 7];
            #pragma unroll
            for (int k = 0; k < 7; ++k) acc_w1[k] += dz * feat[k];
            dp0 = dz * w1j[0];
            dp1 = dz * w1j[1];
            dp2 = dz * w1j[2];
            dp3 = dz * w1j[3];
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dp0 += __shfl_down_sync(0xffffffffu, dp0, off);
            dp1 += __shfl_down_sync(0xffffffffu, dp1, off);
            dp2 += __shfl_down_sync(0xffffffffu, dp2, off);
            dp3 += __shfl_down_sync(0xffffffffu, dp3, off);
        }
        if (lane == 0) {
            float* dst4 = d_dp4_tile + (size_t)rt * 4;
            dst4[0] = dp0 * inv_n1;
            dst4[1] = dp1 * inv_n1;
            dst4[2] = dp2 * inv_n1;
            dst4[3] = dp3 * inv_n1;
        }
    }

    if (lane < 16) {
        #pragma unroll
        for (int k = 0; k < 7; ++k) atomicAdd(&d_mlp1_grad[lane * 7 + k], acc_w1[k]);
        atomicAdd(&d_mlp1_grad[112 + lane], acc_b1);
        atomicAdd(&d_mlp1_grad[128 + lane], acc_w2);
    }
    if (lane == 0) atomicAdd(&d_mlp1_grad[144], acc_b2);
}

__global__ void k_gpu_route2_sup(
    const int32_t* __restrict__ d_n_act1,
    const int32_t* __restrict__ d_sel1_idx,
    const uint8_t* __restrict__ d_fired2_all,
    const float*   __restrict__ d_s2_bits_trace,
    const float*   __restrict__ d_dcos_trace,
    const float*   __restrict__ d_surp1_all,
    const float*   __restrict__ d_surp_fin_all,
    const float*   __restrict__ d_r2_proj8,
    const float*   __restrict__ d_mlp2_state,
    float*         __restrict__ d_dp8_all,
    float*         __restrict__ d_mlp2_grad,
    int32_t*       __restrict__ d_r2_cnt_out,
    int b_super, int m1_step, int total_rows, float eff_l2
) {
    __shared__ float sm_w[145];
    int bi   = (int)blockIdx.x;
    int lane = (int)threadIdx.x & 31;
    if (bi >= b_super) return;

    for (int i = lane; i < 145; i += 32) sm_w[i] = d_mlp2_state[i];
    __syncwarp();

    int m1_base = bi * m1_step;
    int n_act1  = d_n_act1[bi];

    // Zero all 8-wide slots in this sequence first so m=0, m>=n_act1-1, and cols 4..7 are 0.0f
    for (int i = lane; i < m1_step * 8; i += 32) {
        d_dp8_all[(size_t)m1_base * 8 + i] = 0.0f;
    }
    __syncwarp();

    float acc_w1[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc_b1    = 0.0f;
    float acc_w2    = 0.0f;
    float acc_b2    = 0.0f;
    int   my_cnt    = 0;

    float s2_ema = 2.0f;
    int   run2   = 0;
    int   m_end  = (n_act1 > 1) ? (n_act1 - 1) : 1;

    for (int m = 1; m < m_end; ++m) {
        int slot1 = m1_base + m;
        if (d_fired2_all[slot1]) run2 = 1; else run2 += 1;
        float s2_b  = d_s2_bits_trace[slot1];
        float d_cos = d_dcos_trace[slot1];
        s2_ema = 0.75f * s2_ema + 0.25f * s2_b;

        int nx_row = d_sel1_idx[slot1 + 1];
        if (nx_row < 0) nx_row = 0;
        if (nx_row >= total_rows) nx_row = total_rows - 1;

        float s_loc_nx  = fminf(GPU_MDL_CAP_BIT, d_surp1_all[nx_row] / GPU_LN2_F32);
        float s_fin_nx  = d_surp_fin_all[nx_row] / GPU_LN2_F32;
        float g2_bits   = fmaxf(-1.0f, s_loc_nx - s_fin_nx) + 0.35f * d_cos;
        float target_u2 = fminf(0.92f, fmaxf(0.18f, 1.0f / (1.0f + expf(-(g2_bits - eff_l2) / 0.25f))));

        const float* p8 = d_r2_proj8 + (size_t)slot1 * 8;
        float feat[7] = {
            p8[0], p8[1], p8[2], p8[3],
            s2_b * 0.125f, s2_ema * 0.125f, (float)run2 * 0.125f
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
        float u2     = 1.0f / (1.0f + expf(-logit));
        float dlogit = u2 - target_u2;
        if (lane == 0) {
            acc_b2 += dlogit;
            my_cnt += 1;
        }

        float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
        if (lane < 16) {
            acc_w2 += dlogit * hj;
            float dz = dlogit * sm_w[128 + lane] * (1.0f - hj * hj);
            acc_b1 += dz;
            const float* w1j = &sm_w[lane * 7];
            #pragma unroll
            for (int k = 0; k < 7; ++k) acc_w1[k] += dz * feat[k];
            dp0 = dz * w1j[0];
            dp1 = dz * w1j[1];
            dp2 = dz * w1j[2];
            dp3 = dz * w1j[3];
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dp0 += __shfl_down_sync(0xffffffffu, dp0, off);
            dp1 += __shfl_down_sync(0xffffffffu, dp1, off);
            dp2 += __shfl_down_sync(0xffffffffu, dp2, off);
            dp3 += __shfl_down_sync(0xffffffffu, dp3, off);
        }
        if (lane == 0) {
            float* dst8 = d_dp8_all + (size_t)slot1 * 8;
            dst8[0] = dp0;
            dst8[1] = dp1;
            dst8[2] = dp2;
            dst8[3] = dp3;
        }
    }

    if (lane < 16) {
        #pragma unroll
        for (int k = 0; k < 7; ++k) atomicAdd(&d_mlp2_grad[lane * 7 + k], acc_w1[k]);
        atomicAdd(&d_mlp2_grad[112 + lane], acc_b1);
        atomicAdd(&d_mlp2_grad[128 + lane], acc_w2);
    }
    if (lane == 0) {
        atomicAdd(&d_mlp2_grad[144], acc_b2);
        if (my_cnt > 0) atomicAdd(d_r2_cnt_out, my_cnt);
    }
}

__global__ void k_scale_vec_by_dev_cnt(float* __restrict__ vec, size_t n, const int32_t* __restrict__ d_cnt) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int c = d_cnt[0];
        float inv = 1.0f / ((c > 1) ? (float)c : 1.0f);
        vec[idx] *= inv;
    }
}

__global__ void k_gpu_toll_adam_step(
    float* __restrict__ d_state,
    const float* __restrict__ d_grad,
    float inv_n_fixed,
    const int32_t* __restrict__ d_cnt_opt,
    int step
) {
    int idx = (int)threadIdx.x;
    if (idx >= 145) return;
    float inv_n = d_cnt_opt ? (1.0f / ((d_cnt_opt[0] > 1) ? (float)d_cnt_opt[0] : 1.0f)) : inv_n_fixed;
    float s_adam = (float)(step + 1);
    float bc1    = 1.0f - powf(0.9f, s_adam);
    float bc2    = 1.0f - powf(0.98f, s_adam);
    float g      = d_grad[idx] * inv_n;
    float m      = 0.9f * d_state[145 + idx] + 0.1f * g;
    float v      = 0.98f * d_state[290 + idx] + 0.02f * g * g;
    d_state[145 + idx] = m;
    d_state[290 + idx] = v;
    float w   = d_state[idx];
    float upd = (m / bc1) / (sqrtf(v / bc2) + 1e-8f);
    if (idx < 112) upd += 0.01f * w;
    d_state[idx] = w - 1.5e-3f * upd;
}


} // namespace


struct CudaRoute1Layout {
    int32_t        m1_step;
    int32_t        uncapped_fires;
    const int32_t* d_sel_idx;
    const float*   d_p_sel;
    const int32_t* d_pool_dst;
    const int32_t* d_span_h0;
    const int32_t* d_span_h1;
    const int32_t* d_chunk_pos;
    const int32_t* d_subslot_idx;
    const int32_t* d_seq_offs;
};

struct CudaRoute2Layout {
    int32_t        m2_step;
    int32_t        uncapped_fires2;
    int32_t        tot_act1;
    const int32_t* d_sel2_idx;
    const float*   d_p2_sel;
    const int32_t* d_pool2_dst;
    const int32_t* d_span2_h0;
    const int32_t* d_span2_h1;
    const int32_t* d_chunk2_pos;
    const int32_t* d_subslot2_idx;
    const int32_t* d_seq2_offs;
};

