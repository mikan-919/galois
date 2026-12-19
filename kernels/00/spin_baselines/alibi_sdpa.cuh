#pragma once
#include "00/common.cuh"

// ============================================================================
// Exact ALiBi & PaTH Attention (Accumulated Householder) CUDA Kernels
// ============================================================================

__device__ __forceinline__ float spin_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__global__ void k_alibi_sdpa_fwd_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ o,
    float* __restrict__ lse,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    if (warp_id >= total_warps) return;

    int i = (int)(warp_id % seq_len);
    size_t tmp = warp_id / seq_len;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);

    float scale = rsqrtf((float)head_dim);
    float slope = exp2f(-8.0f * (float)(h + 1) / (float)n_heads);

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    size_t q_off = (((size_t)b * seq_len + i) * n_heads + h) * head_dim;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) q_reg[c] = q[q_off + d];
    }

    float m = -1e30f;
    float l = 0.0f;
    for (int j = 0; j <= i; ++j) {
        size_t kv_off = (((size_t)b * seq_len + j) * n_heads + h) * head_dim;
        float dot_loc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane + (c << 5);
            if (d < head_dim) dot_loc += q_reg[c] * k[kv_off + d];
        }
        float score = spin_warp_sum(dot_loc) * scale - slope * (float)(i - j);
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

__global__ void k_sdpa_row_dot_f32(
    const float* __restrict__ o,
    const float* __restrict__ do_out,
    float* __restrict__ d_buf,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    if (warp_id >= total_warps) return;

    int i = (int)(warp_id % seq_len);
    size_t tmp = warp_id / seq_len;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);

    size_t off = (((size_t)b * seq_len + i) * n_heads + h) * head_dim;
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) acc += o[off + d] * do_out[off + d];
    }
    float d_val = spin_warp_sum(acc);
    if (lane == 0) {
        d_buf[((size_t)b * n_heads + h) * seq_len + i] = d_val;
    }
}

__global__ void k_alibi_sdpa_bwd_q_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ do_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_buf,
    float* __restrict__ dq,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    if (warp_id >= total_warps) return;

    int i = (int)(warp_id % seq_len);
    size_t tmp = warp_id / seq_len;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);

    float scale = rsqrtf((float)head_dim);
    float slope = exp2f(-8.0f * (float)(h + 1) / (float)n_heads);
    size_t bh_off = ((size_t)b * n_heads + h) * seq_len;
    float lse_i = lse[bh_off + i];
    float d_i = d_buf[bh_off + i];

    size_t q_off = (((size_t)b * seq_len + i) * n_heads + h) * head_dim;
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float do_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dq_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) {
            q_reg[c] = q[q_off + d];
            do_reg[c] = do_out[q_off + d];
        }
    }

    for (int j = 0; j <= i; ++j) {
        size_t kv_off = (((size_t)b * seq_len + j) * n_heads + h) * head_dim;
        float dot_qk = 0.0f, dot_dov = 0.0f;
        float kj[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane + (c << 5);
            if (d < head_dim) {
                kj[c] = k[kv_off + d];
                dot_qk += q_reg[c] * kj[c];
                dot_dov += do_reg[c] * v[kv_off + d];
            }
        }
        float score = spin_warp_sum(dot_qk) * scale - slope * (float)(i - j);
        float p = __expf(score - lse_i);
        float ds = scale * p * (spin_warp_sum(dot_dov) - d_i);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            dq_reg[c] += ds * kj[c];
        }
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) dq[q_off + d] = dq_reg[c];
    }
}

__global__ void k_alibi_sdpa_bwd_kv_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ do_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_buf,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_warps = (size_t)batch * n_heads * seq_len;
    if (warp_id >= total_warps) return;

    int j = (int)(warp_id % seq_len);
    size_t tmp = warp_id / seq_len;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);

    float scale = rsqrtf((float)head_dim);
    float slope = exp2f(-8.0f * (float)(h + 1) / (float)n_heads);
    size_t bh_off = ((size_t)b * n_heads + h) * seq_len;

    size_t kv_off = (((size_t)b * seq_len + j) * n_heads + h) * head_dim;
    float k_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dk_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dv_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) {
            k_reg[c] = k[kv_off + d];
            v_reg[c] = v[kv_off + d];
        }
    }

    for (int i = j; i < seq_len; ++i) {
        size_t q_off = (((size_t)b * seq_len + i) * n_heads + h) * head_dim;
        float dot_qk = 0.0f, dot_dov = 0.0f;
        float qi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float doi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int d = lane + (c << 5);
            if (d < head_dim) {
                qi[c] = q[q_off + d];
                doi[c] = do_out[q_off + d];
                dot_qk += qi[c] * k_reg[c];
                dot_dov += doi[c] * v_reg[c];
            }
        }
        float score = spin_warp_sum(dot_qk) * scale - slope * (float)(i - j);
        float p = __expf(score - lse[bh_off + i]);
        float ds = scale * p * (spin_warp_sum(dot_dov) - d_buf[bh_off + i]);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            dv_reg[c] += p * doi[c];
            dk_reg[c] += ds * qi[c];
        }
    }

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int d = lane + (c << 5);
        if (d < head_dim) {
            dk[kv_off + d] = dk_reg[c];
            dv[kv_off + d] = dv_reg[c];
        }
    }
}

__global__ void k_rope_partial_planes_f32(
    float* __restrict__ x,
    int batch, int seq_len, int n_heads,
    int head_dim, float rope_base, int half_active, float sign)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * (size_t)half_active;
    if (idx >= total) return;
    int p = (int)(idx % (size_t)half_active);
    size_t tmp = idx / (size_t)half_active;
    int h = (int)(tmp % (size_t)n_heads);
    tmp /= (size_t)n_heads;
    int t = (int)(tmp % (size_t)seq_len);
    int b = (int)(tmp / (size_t)seq_len);

    float inv_freq = __expf((-2.0f * (float)p / (float)head_dim) * __logf(rope_base));
    float ang = sign * (float)t * inv_freq;
    float sn, cs;
    __sincosf(ang, &sn, &cs);
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + ((size_t)p << 1);
    float x0 = x[base], x1 = x[base + 1];
    x[base]     = x0 * cs - x1 * sn;
    x[base + 1] = x0 * sn + x1 * cs;
}

extern "C" void galois_cuda_rope_partial_planes_f32(
    float* x, int batch, int seq_len, int n_heads,
    int head_dim, float rope_base, int k_cut, int inverse)
{
    int half = head_dim >> 1;
    int half_active = (k_cut < half) ? k_cut : half;
    if (half_active <= 0) return;
    size_t total = (size_t)batch * seq_len * n_heads * (size_t)half_active;
    float sign = (inverse != 0) ? -1.0f : 1.0f;
    k_rope_partial_planes_f32<<<(int)((total + 255) / 256), 256>>>(
        x, batch, seq_len, n_heads, head_dim, rope_base, half_active, sign);
}
