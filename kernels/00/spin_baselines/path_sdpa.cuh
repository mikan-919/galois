#pragma once
#include "00/spin_baselines/alibi_sdpa.cuh"


__global__ void k_path_norm_wb_fwd_f32(
    const float* __restrict__ w_raw,
    const float* __restrict__ beta_raw,
    float* __restrict__ w_hat,
    float* __restrict__ beta_val,
    float* __restrict__ r_inv_buf,
    size_t total_wb, int head_dim, float fixed_beta)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= total_wb) return;

    size_t w_off = warp_id * head_dim;
    float wr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) {
            wr[c] = w_raw[w_off + d];
            sq += wr[c] * wr[c];
        }
    }
    float r_inv = rsqrtf(spin_warp_sum(sq) + 1e-12f);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) w_hat[w_off + d] = wr[c] * r_inv;
    }
    if (lane == 0) {
        r_inv_buf[warp_id] = r_inv;
        beta_val[warp_id] = (fixed_beta > 0.0f)
            ? fixed_beta
            : (2.0f / (1.0f + __expf(-beta_raw[warp_id])));
    }
}

__global__ void k_path_sdpa_fwd_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ w_hat,
    const float* __restrict__ beta_val,
    float* __restrict__ o,
    float* __restrict__ lse,
    float* __restrict__ u_tape,  // optional: nullptr in inference/eval
    int batch, int seq_len, int n_heads, int w_heads, int head_dim)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    if (warp_id >= total_warps) return;

    int i = (int)(warp_id % seq_len);
    size_t tmp = warp_id / seq_len;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);
    int wh = (w_heads == 1) ? 0 : (h % w_heads);

    float scale = rsqrtf((float)head_dim);
    size_t t_tri = ((size_t)seq_len * (seq_len + 1)) >> 1;
    size_t tri_base = ((size_t)b * n_heads + h) * t_tri + (((size_t)i * (i + 1)) >> 1);

    float u_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    size_t q_off = (((size_t)b * seq_len + i) * n_heads + h) * head_dim;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) u_reg[c] = q[q_off + d];
    }

    float m = -1e30f;
    float l = 0.0f;
    for (int j = i; j >= 0; --j) {
        if (u_tape != nullptr) {
            size_t u_off = (tri_base + (size_t)j) * head_dim;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane + (c << 5);
                if (d < head_dim) u_tape[u_off + d] = u_reg[c];
            }
        }

        size_t kv_off = (((size_t)b * seq_len + j) * n_heads + h) * head_dim;
        float dot_loc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane + (c << 5);
            if (d < head_dim) dot_loc += u_reg[c] * k[kv_off + d];
        }
        float score = spin_warp_sum(dot_loc) * scale;
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p = __expf(score - m_new);
        l = l * alpha + p;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane + (c << 5);
            if (d < head_dim) o_reg[c] = o_reg[c] * alpha + p * v[kv_off + d];
        }
        m = m_new;

        if (j > 0) {
            size_t wb_idx = ((size_t)b * seq_len + j) * w_heads + wh;
            size_t w_off = wb_idx * head_dim;
            float wj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wu_loc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane + (c << 5);
                if (d < head_dim) {
                    wj[c] = w_hat[w_off + d];
                    wu_loc += wj[c] * u_reg[c];
                }
            }
            float coeff = beta_val[wb_idx] * spin_warp_sum(wu_loc);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                u_reg[c] -= coeff * wj[c];
            }
        }
    }

    float inv_l = 1.0f / fmaxf(l, 1e-30f);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) o[q_off + d] = o_reg[c] * inv_l;
    }
    if (lane == 0) {
        lse[((size_t)b * n_heads + h) * seq_len + i] = m + __logf(fmaxf(l, 1e-30f));
    }
}

__global__ void k_path_sdpa_bwd_f32(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ w_hat,
    const float* __restrict__ beta_val,
    const float* __restrict__ do_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_buf,
    const float* __restrict__ u_tape,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dw_hat,
    float* __restrict__ dbeta_val,
    int batch, int seq_len, int n_heads, int w_heads, int head_dim)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    if (warp_id >= total_warps) return;

    int i = (int)(warp_id % seq_len);
    size_t tmp = warp_id / seq_len;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);
    int wh = (w_heads == 1) ? 0 : (h % w_heads);

    float scale = rsqrtf((float)head_dim);
    size_t bh_off = ((size_t)b * n_heads + h) * seq_len;
    float lse_i = lse[bh_off + i];
    float d_i = d_buf[bh_off + i];

    size_t t_tri = ((size_t)seq_len * (seq_len + 1)) >> 1;
    size_t tri_base = ((size_t)b * n_heads + h) * t_tri + (((size_t)i * (i + 1)) >> 1);

    size_t q_off = (((size_t)b * seq_len + i) * n_heads + h) * head_dim;
    float do_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float du_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) do_reg[c] = do_out[q_off + d];
    }

    for (int kk = 0; kk <= i; ++kk) {
        size_t u_off = (tri_base + (size_t)kk) * head_dim;
        size_t kv_off = (((size_t)b * seq_len + kk) * n_heads + h) * head_dim;

        float uk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float k_vec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dot_uk = 0.0f, dot_dov = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane + (c << 5);
            if (d < head_dim) {
                uk[c] = u_tape[u_off + d];
                k_vec[c] = k[kv_off + d];
                dot_uk += uk[c] * k_vec[c];
                dot_dov += do_reg[c] * v[kv_off + d];
            }
        }
        float score = spin_warp_sum(dot_uk) * scale;
        float p = __expf(score - lse_i);
        float ds = scale * p * (spin_warp_sum(dot_dov) - d_i);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane + (c << 5);
            if (d < head_dim) {
                atomicAdd(&dv[kv_off + d], p * do_reg[c]);
                atomicAdd(&dk[kv_off + d], ds * uk[c]);
                du_reg[c] += ds * k_vec[c];
            }
        }

        if (kk < i) {
            int j = kk + 1;
            size_t up_off = (tri_base + (size_t)j) * head_dim;
            size_t wb_idx = ((size_t)b * seq_len + j) * w_heads + wh;
            size_t w_off = wb_idx * head_dim;
            float beta_j = beta_val[wb_idx];

            float up[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c1_loc = 0.0f, c2_loc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane + (c << 5);
                if (d < head_dim) {
                    up[c] = u_tape[up_off + d];
                    wj[c] = w_hat[w_off + d];
                    c1_loc += wj[c] * up[c];
                    c2_loc += wj[c] * du_reg[c];
                }
            }
            float c1 = spin_warp_sum(c1_loc);
            float c2 = spin_warp_sum(c2_loc);
            if (lane == 0) {
                atomicAdd(&dbeta_val[wb_idx], -c1 * c2);
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane + (c << 5);
                if (d < head_dim) {
                    atomicAdd(&dw_hat[w_off + d], -beta_j * (c2 * up[c] + c1 * du_reg[c]));
                    du_reg[c] -= beta_j * c2 * wj[c];
                }
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) dq[q_off + d] = du_reg[c];
    }
}

__global__ void k_path_norm_wb_bwd_f32(
    const float* __restrict__ beta_raw,
    const float* __restrict__ w_hat,
    const float* __restrict__ r_inv_buf,
    const float* __restrict__ dw_hat,
    const float* __restrict__ dbeta_val,
    float* __restrict__ dw_raw,
    float* __restrict__ dbeta_raw,
    size_t total_wb, int head_dim, float fixed_beta)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= total_wb) return;

    size_t w_off = warp_id * head_dim;
    float wh_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dwh_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float wdw = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) {
            wh_reg[c] = w_hat[w_off + d];
            dwh_reg[c] = dw_hat[w_off + d];
            wdw += wh_reg[c] * dwh_reg[c];
        }
    }
    float dot_wdw = spin_warp_sum(wdw);
    float r_inv = r_inv_buf[warp_id];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) dw_raw[w_off + d] = r_inv * (dwh_reg[c] - wh_reg[c] * dot_wdw);
    }
    if (lane == 0) {
        if (fixed_beta > 0.0f) {
            dbeta_raw[warp_id] = 0.0f;
        } else {
            float sig = 1.0f / (1.0f + __expf(-beta_raw[warp_id]));
            dbeta_raw[warp_id] = dbeta_val[warp_id] * 2.0f * sig * (1.0f - sig);
        }
    }
}

extern "C" {

void galois_cuda_alibi_sdpa_fwd_f32(
    const float* q, const float* k, const float* v,
    float* o, float* lse,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    int threads = 256; // 8 warps/block
    int blocks = (int)((total_warps * 32 + threads - 1) / threads);
    k_alibi_sdpa_fwd_f32<<<blocks, threads>>>(q, k, v, o, lse, batch, seq_len, n_heads, head_dim);
}

void galois_cuda_alibi_sdpa_bwd_f32(
    const float* q, const float* k, const float* v,
    const float* o, const float* do_out, const float* lse,
    float* d_buf, float* dq, float* dk, float* dv,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    int threads = 256;
    int blocks = (int)((total_warps * 32 + threads - 1) / threads);
    k_sdpa_row_dot_f32<<<blocks, threads>>>(o, do_out, d_buf, batch, seq_len, n_heads, head_dim);
    k_alibi_sdpa_bwd_q_f32<<<blocks, threads>>>(q, k, v, do_out, lse, d_buf, dq, batch, seq_len, n_heads, head_dim);
    k_alibi_sdpa_bwd_kv_f32<<<blocks, threads>>>(q, k, v, do_out, lse, d_buf, dk, dv, batch, seq_len, n_heads, head_dim);
}

void galois_cuda_path_sdpa_fwd_f32(
    const float* q, const float* k, const float* v,
    const float* w_raw, const float* beta_raw,
    float* w_hat, float* beta_val, float* r_inv_buf,
    float* o, float* lse, float* u_tape,
    int batch, int seq_len, int n_heads, int w_heads, int head_dim, float fixed_beta)
{
    size_t total_wb = (size_t)batch * seq_len * w_heads;
    int threads = 256;
    int wb_blocks = (int)((total_wb * 32 + threads - 1) / threads);
    k_path_norm_wb_fwd_f32<<<wb_blocks, threads>>>(w_raw, beta_raw, w_hat, beta_val, r_inv_buf, total_wb, head_dim, fixed_beta);

    size_t total_warps = (size_t)batch * n_heads * seq_len;
    int blocks = (int)((total_warps * 32 + threads - 1) / threads);
    k_path_sdpa_fwd_f32<<<blocks, threads>>>(q, k, v, w_hat, beta_val, o, lse, u_tape, batch, seq_len, n_heads, w_heads, head_dim);
}

void galois_cuda_path_sdpa_bwd_f32(
    const float* k, const float* v,
    const float* beta_raw, const float* w_hat, const float* beta_val, const float* r_inv_buf,
    const float* o, const float* do_out, const float* lse, const float* u_tape,
    float* d_buf, float* dw_hat, float* dbeta_val,
    float* dq, float* dk, float* dv, float* dw_raw, float* dbeta_raw,
    int batch, int seq_len, int n_heads, int w_heads, int head_dim, float fixed_beta)
{
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    int threads = 256;
    int blocks = (int)((total_warps * 32 + threads - 1) / threads);
    k_sdpa_row_dot_f32<<<blocks, threads>>>(o, do_out, d_buf, batch, seq_len, n_heads, head_dim);
    k_path_sdpa_bwd_f32<<<blocks, threads>>>(k, v, w_hat, beta_val, do_out, lse, d_buf, u_tape, dq, dk, dv, dw_hat, dbeta_val, batch, seq_len, n_heads, w_heads, head_dim);

    size_t total_wb = (size_t)batch * seq_len * w_heads;
    int wb_blocks = (int)((total_wb * 32 + threads - 1) / threads);
    k_path_norm_wb_bwd_f32<<<wb_blocks, threads>>>(beta_raw, w_hat, r_inv_buf, dw_hat, dbeta_val, dw_raw, dbeta_raw, total_wb, head_dim, fixed_beta);
}

} // extern "C"

// ============================================================================
// PaTH-2H (2-Householder-per-Token Product T_j = H_{j,2} H_{j,1}, det->+1)
// ============================================================================

__global__ void k_path2h_sdpa_fwd_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ w_hat,
    const float* __restrict__ beta_val,
    float* __restrict__ o,
    float* __restrict__ lse,
    float* __restrict__ u_tape, // [batch * n_heads * t_tri * 2 * head_dim] when non-null
    int batch, int seq_len, int n_heads, int w_heads, int head_dim)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    if (warp_id >= total_warps) return;

    int i = (int)(warp_id % seq_len);
    size_t tmp = warp_id / seq_len;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);
    int wh = (w_heads == 1) ? 0 : (h % w_heads);

    float scale = rsqrtf((float)head_dim);
    size_t t_tri = ((size_t)seq_len * (seq_len + 1)) >> 1;
    size_t tri_base = ((size_t)b * n_heads + h) * t_tri + (((size_t)i * (i + 1)) >> 1);

    float u_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    size_t q_off = (((size_t)b * seq_len + i) * n_heads + h) * head_dim;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) u_reg[c] = q[q_off + d];
    }

    float m = -1e30f;
    float l = 0.0f;
    for (int j = i; j >= 0; --j) {
        size_t tri_idx = tri_base + (size_t)j;
        if (u_tape != nullptr) {
            size_t u_top_off = (tri_idx * 2 + 0) * head_dim;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane + (c << 5);
                if (d < head_dim) u_tape[u_top_off + d] = u_reg[c];
            }
        }

        size_t kv_off = (((size_t)b * seq_len + j) * n_heads + h) * head_dim;
        float dot_loc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane + (c << 5);
            if (d < head_dim) dot_loc += u_reg[c] * k[kv_off + d];
        }
        float score = spin_warp_sum(dot_loc) * scale;
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p = __expf(score - m_new);
        l = l * alpha + p;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane + (c << 5);
            if (d < head_dim) o_reg[c] = o_reg[c] * alpha + p * v[kv_off + d];
        }
        m = m_new;

        if (j > 0) {
            size_t wb_base = (((size_t)b * seq_len + j) * w_heads + wh) * 2;
            // Substep A: apply H_{j,2} first when pulling query backward j -> j-1 (T_j^T = H_{j,1} H_{j,2})
            size_t wb1 = wb_base + 1;
            size_t w2_off = wb1 * head_dim;
            float w2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wu2_loc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane + (c << 5);
                if (d < head_dim) {
                    w2[c] = w_hat[w2_off + d];
                    wu2_loc += w2[c] * u_reg[c];
                }
            }
            float coeff2 = beta_val[wb1] * spin_warp_sum(wu2_loc);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                u_reg[c] -= coeff2 * w2[c];
            }

            if (u_tape != nullptr) {
                size_t u_mid_off = (tri_idx * 2 + 1) * head_dim;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int d = lane + (c << 5);
                    if (d < head_dim) u_tape[u_mid_off + d] = u_reg[c];
                }
            }

            // Substep B: apply H_{j,1} second
            size_t wb0 = wb_base + 0;
            size_t w1_off = wb0 * head_dim;
            float w1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float wu1_loc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane + (c << 5);
                if (d < head_dim) {
                    w1[c] = w_hat[w1_off + d];
                    wu1_loc += w1[c] * u_reg[c];
                }
            }
            float coeff1 = beta_val[wb0] * spin_warp_sum(wu1_loc);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                u_reg[c] -= coeff1 * w1[c];
            }
        }
    }

    float inv_l = 1.0f / fmaxf(l, 1e-30f);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) o[q_off + d] = o_reg[c] * inv_l;
    }
    if (lane == 0) {
        lse[((size_t)b * n_heads + h) * seq_len + i] = m + __logf(fmaxf(l, 1e-30f));
    }
}

__global__ void k_path2h_sdpa_bwd_f32(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ w_hat,
    const float* __restrict__ beta_val,
    const float* __restrict__ do_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_buf,
    const float* __restrict__ u_tape,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dw_hat,
    float* __restrict__ dbeta_val,
    int batch, int seq_len, int n_heads, int w_heads, int head_dim)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    if (warp_id >= total_warps) return;

    int i = (int)(warp_id % seq_len);
    size_t tmp = warp_id / seq_len;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);
    int wh = (w_heads == 1) ? 0 : (h % w_heads);

    float scale = rsqrtf((float)head_dim);
    size_t bh_off = ((size_t)b * n_heads + h) * seq_len;
    float lse_i = lse[bh_off + i];
    float d_i = d_buf[bh_off + i];

    size_t t_tri = ((size_t)seq_len * (seq_len + 1)) >> 1;
    size_t tri_base = ((size_t)b * n_heads + h) * t_tri + (((size_t)i * (i + 1)) >> 1);

    size_t q_off = (((size_t)b * seq_len + i) * n_heads + h) * head_dim;
    float do_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float du_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) do_reg[c] = do_out[q_off + d];
    }

    for (int kk = 0; kk <= i; ++kk) {
        size_t tri_kk = tri_base + (size_t)kk;
        size_t u_off = (tri_kk * 2 + 0) * head_dim;
        size_t kv_off = (((size_t)b * seq_len + kk) * n_heads + h) * head_dim;

        float uk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float k_vec[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dot_uk = 0.0f, dot_dov = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane + (c << 5);
            if (d < head_dim) {
                uk[c] = u_tape[u_off + d];
                k_vec[c] = k[kv_off + d];
                dot_uk += uk[c] * k_vec[c];
                dot_dov += do_reg[c] * v[kv_off + d];
            }
        }
        float score = spin_warp_sum(dot_uk) * scale;
        float p = __expf(score - lse_i);
        float ds = scale * p * (spin_warp_sum(dot_dov) - d_i);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane + (c << 5);
            if (d < head_dim) {
                atomicAdd(&dv[kv_off + d], p * do_reg[c]);
                atomicAdd(&dk[kv_off + d], ds * uk[c]);
                du_reg[c] += ds * k_vec[c];
            }
        }

        if (kk < i) {
            int j = kk + 1;
            size_t tri_j = tri_base + (size_t)j;
            size_t wb_base = (((size_t)b * seq_len + j) * w_heads + wh) * 2;

            // Reverse Substep B (H_{j,1}, input was u_mid)
            size_t wb0 = wb_base + 0;
            size_t umid_off = (tri_j * 2 + 1) * head_dim;
            size_t w1_off = wb0 * head_dim;
            float beta1 = beta_val[wb0];
            float umid[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float w1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c1_loc = 0.0f, c2_loc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane + (c << 5);
                if (d < head_dim) {
                    umid[c] = u_tape[umid_off + d];
                    w1[c] = w_hat[w1_off + d];
                    c1_loc += w1[c] * umid[c];
                    c2_loc += w1[c] * du_reg[c];
                }
            }
            float c1 = spin_warp_sum(c1_loc);
            float c2 = spin_warp_sum(c2_loc);
            if (lane == 0) {
                atomicAdd(&dbeta_val[wb0], -c1 * c2);
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane + (c << 5);
                if (d < head_dim) {
                    atomicAdd(&dw_hat[w1_off + d], -beta1 * (c2 * umid[c] + c1 * du_reg[c]));
                    du_reg[c] -= beta1 * c2 * w1[c];
                }
            }

            // Reverse Substep A (H_{j,2}, input was u_top)
            size_t wb1 = wb_base + 1;
            size_t utop_off = (tri_j * 2 + 0) * head_dim;
            size_t w2_off = wb1 * head_dim;
            float beta2 = beta_val[wb1];
            float utop[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float w2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float c1p_loc = 0.0f, c2p_loc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane + (c << 5);
                if (d < head_dim) {
                    utop[c] = u_tape[utop_off + d];
                    w2[c] = w_hat[w2_off + d];
                    c1p_loc += w2[c] * utop[c];
                    c2p_loc += w2[c] * du_reg[c];
                }
            }
            float c1p = spin_warp_sum(c1p_loc);
            float c2p = spin_warp_sum(c2p_loc);
            if (lane == 0) {
                atomicAdd(&dbeta_val[wb1], -c1p * c2p);
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane + (c << 5);
                if (d < head_dim) {
                    atomicAdd(&dw_hat[w2_off + d], -beta2 * (c2p * utop[c] + c1p * du_reg[c]));
                    du_reg[c] -= beta2 * c2p * w2[c];
                }
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) dq[q_off + d] = du_reg[c];
    }
}

extern "C" {

void galois_cuda_path2h_sdpa_fwd_f32(
    const float* q, const float* k, const float* v,
    const float* w_raw, const float* beta_raw,
    float* w_hat, float* beta_val, float* r_inv_buf,
    float* o, float* lse, float* u_tape,
    int batch, int seq_len, int n_heads, int w_heads, int head_dim, float fixed_beta)
{
    size_t total_wb = (size_t)batch * seq_len * w_heads * 2;
    int threads = 256;
    int wb_blocks = (int)((total_wb * 32 + threads - 1) / threads);
    k_path_norm_wb_fwd_f32<<<wb_blocks, threads>>>(w_raw, beta_raw, w_hat, beta_val, r_inv_buf, total_wb, head_dim, fixed_beta);

    size_t total_warps = (size_t)batch * n_heads * seq_len;
    int blocks = (int)((total_warps * 32 + threads - 1) / threads);
    k_path2h_sdpa_fwd_f32<<<blocks, threads>>>(q, k, v, w_hat, beta_val, o, lse, u_tape, batch, seq_len, n_heads, w_heads, head_dim);
}

void galois_cuda_path2h_sdpa_bwd_f32(
    const float* k, const float* v,
    const float* beta_raw, const float* w_hat, const float* beta_val, const float* r_inv_buf,
    const float* o, const float* do_out, const float* lse, const float* u_tape,
    float* d_buf, float* dw_hat, float* dbeta_val,
    float* dq, float* dk, float* dv, float* dw_raw, float* dbeta_raw,
    int batch, int seq_len, int n_heads, int w_heads, int head_dim, float fixed_beta)
{
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    int threads = 256;
    int blocks = (int)((total_warps * 32 + threads - 1) / threads);
    k_sdpa_row_dot_f32<<<blocks, threads>>>(o, do_out, d_buf, batch, seq_len, n_heads, head_dim);
    k_path2h_sdpa_bwd_f32<<<blocks, threads>>>(k, v, w_hat, beta_val, do_out, lse, d_buf, u_tape, dq, dk, dv, dw_hat, dbeta_val, batch, seq_len, n_heads, w_heads, head_dim);

    size_t total_wb = (size_t)batch * seq_len * w_heads * 2;
    int wb_blocks = (int)((total_wb * 32 + threads - 1) / threads);
    k_path_norm_wb_bwd_f32<<<wb_blocks, threads>>>(beta_raw, w_hat, r_inv_buf, dw_hat, dbeta_val, dw_raw, dbeta_raw, total_wb, head_dim, fixed_beta);
}

} // extern "C"
