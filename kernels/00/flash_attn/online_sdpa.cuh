#pragma once
#include "00/common.cuh"

// =============================================================================
// 3. Unified Block-Causal (C=256) BF16 Tensor Core SDPA + FP32 Fallback
// =============================================================================

__global__ void k_transpose_qkv_to_bhld_bf16(const float* __restrict__ q, const float* __restrict__ k,
                                             const float* __restrict__ v, const float* __restrict__ dout,
                                             __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
                                             __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ do_out,
                                             int batch, int seq_len, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    size_t dst = (((size_t)b * n_heads + h) * seq_len + t) * head_dim + d;
    q_out[dst] = __float2bfloat16_rn(q[idx]);
    k_out[dst] = __float2bfloat16_rn(k[idx]);
    v_out[dst] = __float2bfloat16_rn(v[idx]);
    if (dout != nullptr) do_out[dst] = __float2bfloat16_rn(dout[idx]);
}

// (k_transpose_o_to_blhd_f32 moved to common.cuh)

__global__ void k_transpose_dqkv_to_blhd_f32(const float* __restrict__ dq_in, const float* __restrict__ dk_in,
                                             const float* __restrict__ dv_in, float* __restrict__ dq_out,
                                             float* __restrict__ dk_out, float* __restrict__ dv_out,
                                             int batch, int seq_len, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    size_t s_idx = (((size_t)b * n_heads + h) * seq_len + t) * head_dim + d;
    dq_out[idx] = dq_in[s_idx];
    dk_out[idx] = dk_in[s_idx];
    dv_out[idx] = dv_in[s_idx];
}

// SMEM-cached BF16 S -> BF16 P + FP32 LSE (1 HBM read + 1 __expf per element instead of 3 reads + 2 expf!)
__global__ void k_attn_softmax_fwd_bf16_io(const __nv_bfloat16* __restrict__ s, __nv_bfloat16* __restrict__ p_out,
                                           float* __restrict__ lse, int n_heads, int seq_len,
                                           int q0, int k0, int lq, int lk, int window_size) {
    extern __shared__ float s_tile[];
    int i = blockIdx.x;
    int bh = blockIdx.y;
    if (i >= lq) return;
    int qi = q0 + i;
    const __nv_bfloat16* s_row = s + ((size_t)bh * lq + i) * lk;
    __nv_bfloat16* p_row = p_out + ((size_t)bh * lq + i) * lk;

    int j_lo = (window_size > 0) ? max(0, qi - window_size + 1 - k0) : 0;
    int j_hi = min(lk - 1, qi - k0);

    float local_max = -1e30f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        float v = __bfloat162float(s_row[j]);
        s_tile[j] = v;
        local_max = fmaxf(local_max, v);
    }
    float mx = block_reduce_max(local_max);

    float local_sum = 0.0f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        float e = __expf(s_tile[j] - mx);
        s_tile[j] = e;
        local_sum += e;
    }
    float sm = block_reduce_sum(local_sum);
    __shared__ float s_inv_sm;
    if (threadIdx.x == 0) {
        s_inv_sm = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        int b = bh / n_heads, h = bh % n_heads;
        lse[((size_t)b * seq_len + qi) * n_heads + h] = mx + logf(fmaxf(sm, 1e-30f));
    }
    __syncthreads();
    float inv_sm = s_inv_sm;
    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
    for (int j = threadIdx.x; j < lk; j += blockDim.x) {
        p_row[j] = (j >= j_lo && j <= j_hi) ? __float2bfloat16_rn(s_tile[j] * inv_sm) : zero_bf;
    }
}

// Streaming fallback for long contexts (lk > 8192) where lk * sizeof(float) exceeds 48 KB SMEM
__global__ void k_attn_softmax_fwd_bf16_io_nosmem(const __nv_bfloat16* __restrict__ s, __nv_bfloat16* __restrict__ p_out,
                                                  float* __restrict__ lse, int n_heads, int seq_len,
                                                  int q0, int k0, int lq, int lk, int window_size) {
    int i = blockIdx.x;
    int bh = blockIdx.y;
    if (i >= lq) return;
    int qi = q0 + i;
    const __nv_bfloat16* s_row = s + ((size_t)bh * lq + i) * lk;
    __nv_bfloat16* p_row = p_out + ((size_t)bh * lq + i) * lk;

    int j_lo = (window_size > 0) ? max(0, qi - window_size + 1 - k0) : 0;
    int j_hi = min(lk - 1, qi - k0);

    float local_max = -1e30f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        float v = __bfloat162float(s_row[j]);
        local_max = fmaxf(local_max, v);
    }
    float mx = block_reduce_max(local_max);

    float local_sum = 0.0f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        local_sum += __expf(__bfloat162float(s_row[j]) - mx);
    }
    float sm = block_reduce_sum(local_sum);
    __shared__ float s_inv_sm;
    if (threadIdx.x == 0) {
        s_inv_sm = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        int b = bh / n_heads, h = bh % n_heads;
        lse[((size_t)b * seq_len + qi) * n_heads + h] = mx + logf(fmaxf(sm, 1e-30f));
    }
    __syncthreads();
    float inv_sm = s_inv_sm;
    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
    for (int j = threadIdx.x; j < lk; j += blockDim.x) {
        p_row[j] = (j >= j_lo && j <= j_hi) ? __float2bfloat16_rn(__expf(__bfloat162float(s_row[j]) - mx) * inv_sm) : zero_bf;
    }
}

// Zero-division, zero-syncthreads 2D-grid streaming kernel: (BF16 S, BF16 dP, lse, D) -> (BF16 P, BF16 dS)
__global__ void k_attn_bwd_p_ds_bf16_io(const __nv_bfloat16* __restrict__ s, const __nv_bfloat16* __restrict__ dp,
                                        const float* __restrict__ lse, const float* __restrict__ D_arr,
                                        __nv_bfloat16* __restrict__ p_out, __nv_bfloat16* __restrict__ ds_out,
                                        int n_heads, int seq_len, int q0, int k0, int lq, int lk,
                                        int window_size, float scale) {
    int i = blockIdx.x;
    int bh = blockIdx.y;
    if (i >= lq) return;
    int qi = q0 + i;
    int b = bh / n_heads, h = bh % n_heads;
    size_t meta_idx = ((size_t)b * seq_len + qi) * n_heads + h;
    float lsei = lse[meta_idx];
    float Di = D_arr[meta_idx];

    int j_lo = (window_size > 0) ? max(0, qi - window_size + 1 - k0) : 0;
    int j_hi = min(lk - 1, qi - k0);

    size_t row_off = ((size_t)bh * lq + i) * lk;
    const __nv_bfloat16* s_row  = s + row_off;
    const __nv_bfloat16* dp_row = dp + row_off;
    __nv_bfloat16* p_row  = p_out + row_off;
    __nv_bfloat16* ds_row = ds_out + row_off;

    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
    for (int j = threadIdx.x; j < lk; j += blockDim.x) {
        if (j >= j_lo && j <= j_hi) {
            float p = __expf(__bfloat162float(s_row[j]) - lsei);
            float ds = p * (__bfloat162float(dp_row[j]) - Di) * scale;
            p_row[j]  = __float2bfloat16_rn(p);
            ds_row[j] = __float2bfloat16_rn(ds);
        } else {
            p_row[j]  = zero_bf;
            ds_row[j] = zero_bf;
        }
    }
}

// Strict FP32 Online-SDPA fallback (inference & strict FP32 verify mode)
__global__ void k_online_sdpa_f32(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                  float* __restrict__ out, int lq, int lk, int n_heads, int head_dim,
                                  int q_offset, int k_start_logical, int window_size) {
    int q_idx = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (q_idx >= lq || h >= n_heads || d >= head_dim) return;
    const float scale = rsqrtf((float)head_dim);
    float q_val = q[((size_t)q_idx * n_heads + h) * head_dim + d];
    int q_logical = q_offset + q_idx;
    int j_lo_logical = (window_size > 0) ? max(0, q_logical - window_size + 1) : 0;
    int j_start = max(0, j_lo_logical - k_start_logical);
    int j_end = min(lk - 1, q_logical - k_start_logical);

    float m = -1e30f, l = 0.0f, acc = 0.0f;
    __shared__ float smem[8];
    for (int j = j_start; j <= j_end; ++j) {
        size_t jbase = ((size_t)j * n_heads + h) * head_dim;
        float score = head_reduce_sum(q_val * k[jbase + d], smem) * scale;
        __syncthreads();
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * v[jbase + d];
        m = m_new;
    }
    out[((size_t)q_idx * n_heads + h) * head_dim + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}

__global__ void k_online_sdpa_fwd_lse_batched_f32(const float* __restrict__ q, const float* __restrict__ k,
                                                  const float* __restrict__ v, float* __restrict__ out,
                                                  float* __restrict__ lse, int batch, int seq_len,
                                                  int n_heads, int head_dim, int window_size) {
    int q_idx = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (q_idx >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t b_off = (size_t)b * seq_len * n_heads * head_dim;
    const float* qb = q + b_off, *kb = k + b_off, *vb = v + b_off;
    float* ob = out + b_off;

    const float scale = rsqrtf((float)head_dim);
    float q_val = qb[((size_t)q_idx * n_heads + h) * head_dim + d];
    int j_start = (window_size > 0) ? max(0, q_idx - window_size + 1) : 0;

    float m = -1e30f, l = 0.0f, acc = 0.0f;
    __shared__ float smem[8];
    for (int j = j_start; j <= q_idx; ++j) {
        size_t jbase = ((size_t)j * n_heads + h) * head_dim;
        float score = head_reduce_sum(q_val * kb[jbase + d], smem) * scale;
        __syncthreads();
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * vb[jbase + d];
        m = m_new;
    }
    ob[((size_t)q_idx * n_heads + h) * head_dim + d] = (l > 0.0f) ? (acc / l) : 0.0f;
    if (d == 0) lse[((size_t)b * seq_len + q_idx) * n_heads + h] = m + logf(fmaxf(l, 1e-30f));
}

__global__ void k_sdpa_precompute_d_batched_f32(const float* __restrict__ o, const float* __restrict__ dout,
                                                float* __restrict__ D_out, int batch, int seq_len,
                                                int n_heads, int head_dim) {
    int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (i >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t ibase = (((size_t)b * seq_len + i) * n_heads + h) * head_dim;
    __shared__ float smem[8];
    float Di = head_reduce_sum(dout[ibase + d] * o[ibase + d], smem);
    if (d == 0) D_out[((size_t)b * seq_len + i) * n_heads + h] = Di;
}

__global__ void k_sdpa_bwd_dq_batched_f32(const float* __restrict__ q, const float* __restrict__ k,
                                          const float* __restrict__ v, const float* __restrict__ dout,
                                          const float* __restrict__ lse, const float* __restrict__ D_arr,
                                          float* __restrict__ dq, int batch, int seq_len, int n_heads,
                                          int head_dim, int window_size) {
    int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (i >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t b_off = (size_t)b * seq_len * n_heads * head_dim;
    size_t bl_off = (size_t)b * seq_len * n_heads;
    const float* qb = q + b_off, *kb = k + b_off, *vb = v + b_off, *dob = dout + b_off;
    float* dqb = dq + b_off;

    const float scale = rsqrtf((float)head_dim);
    size_t ibase = ((size_t)i * n_heads + h) * head_dim;
    float qi = qb[ibase + d], doi = dob[ibase + d];
    float lsei = lse[bl_off + (size_t)i * n_heads + h];
    float Di = D_arr[bl_off + (size_t)i * n_heads + h];

    int lane = d & 31, wid = d >> 5, n_warps = blockDim.x >> 5;
    int j_start = (window_size > 0) ? max(0, i - window_size + 1) : 0;
    float acc_dq = 0.0f;
    __shared__ float s_sc[8], s_dp[8];

    for (int j = j_start; j <= i; ++j) {
        size_t jbase = ((size_t)j * n_heads + h) * head_dim;
        float kj = kb[jbase + d], vj = vb[jbase + d];
        float sc_w = warp_reduce_sum(qi * kj);
        float dp_w = warp_reduce_sum(doi * vj);
        float score, dp;
        if (n_warps == 1) {
            score = __shfl_sync(0xffffffff, sc_w, 0) * scale;
            dp    = __shfl_sync(0xffffffff, dp_w, 0);
        } else {
            if (lane == 0) { s_sc[wid] = sc_w; s_dp[wid] = dp_w; }
            __syncthreads();
            score = 0.0f; dp = 0.0f;
            for (int w = 0; w < n_warps; ++w) { score += s_sc[w]; dp += s_dp[w]; }
            score *= scale;
            __syncthreads();
        }
        float p = expf(score - lsei);
        acc_dq += (p * (dp - Di) * scale) * kj;
    }
    dqb[ibase + d] = acc_dq;
}

__global__ void k_sdpa_bwd_dkv_batched_f32(const float* __restrict__ q, const float* __restrict__ k,
                                           const float* __restrict__ v, const float* __restrict__ dout,
                                           const float* __restrict__ lse, const float* __restrict__ D_arr,
                                           float* __restrict__ dk, float* __restrict__ dv, int batch,
                                           int seq_len, int n_heads, int head_dim, int window_size) {
    int j = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (j >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t b_off = (size_t)b * seq_len * n_heads * head_dim;
    size_t bl_off = (size_t)b * seq_len * n_heads;
    const float* qb = q + b_off, *kb = k + b_off, *vb = v + b_off, *dob = dout + b_off;
    float* dkb = dk + b_off, *dvb = dv + b_off;

    const float scale = rsqrtf((float)head_dim);
    size_t jbase = ((size_t)j * n_heads + h) * head_dim;
    float kj = kb[jbase + d], vj = vb[jbase + d];

    int lane = d & 31, wid = d >> 5, n_warps = blockDim.x >> 5;
    int i_end = (window_size > 0) ? min(seq_len - 1, j + window_size - 1) : (seq_len - 1);
    float acc_dk = 0.0f, acc_dv = 0.0f;
    __shared__ float s_sc[8], s_dp[8];

    for (int i = j; i <= i_end; ++i) {
        size_t ibase = ((size_t)i * n_heads + h) * head_dim;
        float qi = qb[ibase + d], doi = dob[ibase + d];
        float lsei = lse[bl_off + (size_t)i * n_heads + h];
        float Di = D_arr[bl_off + (size_t)i * n_heads + h];

        float sc_w = warp_reduce_sum(qi * kj);
        float dp_w = warp_reduce_sum(doi * vj);
        float score, dp;
        if (n_warps == 1) {
            score = __shfl_sync(0xffffffff, sc_w, 0) * scale;
            dp    = __shfl_sync(0xffffffff, dp_w, 0);
        } else {
            if (lane == 0) { s_sc[wid] = sc_w; s_dp[wid] = dp_w; }
            __syncthreads();
            score = 0.0f; dp = 0.0f;
            for (int w = 0; w < n_warps; ++w) { score += s_sc[w]; dp += s_dp[w]; }
            score *= scale;
            __syncthreads();
        }
        float p = expf(score - lsei);
        float ds = p * (dp - Di) * scale;
        acc_dv += p * doi;
        acc_dk += ds * qi;
    }
    dkb[jbase + d] = acc_dk;
    dvb[jbase + d] = acc_dv;
}


