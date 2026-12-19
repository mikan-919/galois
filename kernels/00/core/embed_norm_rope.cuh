#pragma once
#include "00/common.cuh"

// =============================================================================
// 1. Embedding & Atomic-Free Two-Pass RMSNorm (Forward & Backward)
// =============================================================================

__global__ void k_embed_fwd_f32(const float* __restrict__ table, const int* __restrict__ tokens,
                                float* __restrict__ out, int n_tokens, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_tokens * dim;
    if (idx >= total) return;
    int t = (int)(idx / dim);
    int d = (int)(idx % dim);
    out[idx] = table[(size_t)tokens[t] * dim + d];
}

__global__ void k_embed_bwd_f32(const float* __restrict__ dout, const int* __restrict__ tokens,
                                float* __restrict__ dtable, int n_tokens, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_tokens * dim;
    if (idx >= total) return;
    int t = (int)(idx / dim);
    int d = (int)(idx % dim);
    atomicAdd(&dtable[(size_t)tokens[t] * dim + d], dout[idx]);
}

__global__ void k_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                              float* __restrict__ out, int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * dim;
    float* orow = out + (size_t)r * dim;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float val = xr[c];
        sum_sq += val * val;
    }
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) inv_rms = rsqrtf(sum_sq / (float)dim + eps);
    __syncthreads();
    float s = inv_rms;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        orow[c] = xr[c] * s * w[c];
    }
}

// Pass 1: Compute dx + save inv_rms[r] with ZERO atomicAdd!
__global__ void k_rmsnorm_bwd_dx_f32(const float* __restrict__ x, const float* __restrict__ w,
                                     const float* __restrict__ dy, float* __restrict__ dx,
                                     float* __restrict__ inv_out, int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t)r * dim;
    const float* dyr = dy + (size_t)r * dim;
    float* dxr = dx + (size_t)r * dim;

    float sum_sq = 0.0f, dot = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float xv = xr[c];
        sum_sq += xv * xv;
        dot += dyr[c] * w[c] * xv;
    }
    sum_sq = block_reduce_sum(sum_sq);
    dot = block_reduce_sum(dot);
    __shared__ float s_inv, s_coeff;
    if (threadIdx.x == 0) {
        float inv = rsqrtf(sum_sq / (float)dim + eps);
        s_inv = inv;
        s_coeff = (dot * inv * inv) / (float)dim;
        inv_out[r] = inv;
    }
    __syncthreads();
    float inv = s_inv, coeff = s_coeff;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        dxr[c] = inv * (dyr[c] * w[c] - xr[c] * coeff);
    }
}

// Pass 2: Parallel dw reduction over rows with dim3(dim, n_chunks) blocks (at most 16 atomics vs 98,304!)
__global__ void k_rmsnorm_bwd_dw_f32(const float* __restrict__ x, const float* __restrict__ dy,
                                     const float* __restrict__ inv_arr, float* __restrict__ dw,
                                     int rows, int dim, int n_chunks) {
    int c = blockIdx.x;
    int chunk = blockIdx.y;
    if (c >= dim) return;
    int r_per_chunk = (rows + n_chunks - 1) / n_chunks;
    int r0 = chunk * r_per_chunk;
    int r1 = min(rows, r0 + r_per_chunk);

    float acc = 0.0f;
    for (int r = r0 + threadIdx.x; r < r1; r += blockDim.x) {
        size_t idx = (size_t)r * dim + c;
        acc += dy[idx] * x[idx] * inv_arr[r];
    }
    float tot = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(&dw[c], tot);
}

// Fused 1-pass 100%-coalesced RMSNorm Backward for dim == 64 (QK-Norm: 4 warps/block, zero syncthreads in loop!)
__global__ void k_rmsnorm_bwd_fused_d64(const float* __restrict__ x, const float* __restrict__ w,
                                        const float* __restrict__ dy, float* __restrict__ dx,
                                        float* __restrict__ dw, int rows, float eps) {
    int tid = threadIdx.x; // 0..127 (4 warps)
    int w_id = tid >> 5;
    int lane = tid & 31;
    float w0 = w[lane];
    float w1 = w[lane + 32];
    float dw0 = 0.0f, dw1 = 0.0f;

    int stride = gridDim.x * 4;
    for (int r = blockIdx.x * 4 + w_id; r < rows; r += stride) {
        size_t base = (size_t)r * 64;
        float x0 = x[base + lane];
        float x1 = x[base + lane + 32];
        float dy0 = dy[base + lane];
        float dy1 = dy[base + lane + 32];
        float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
        float dt = warp_reduce_sum(dy0 * w0 * x0 + dy1 * w1 * x1);
        ss = __shfl_sync(0xffffffff, ss, 0);
        dt = __shfl_sync(0xffffffff, dt, 0);
        float inv = rsqrtf(ss * 0.015625f + eps);
        float coeff = (dt * inv * inv) * 0.015625f;
        dx[base + lane]      = inv * (dy0 * w0 - x0 * coeff);
        dx[base + lane + 32] = inv * (dy1 * w1 - x1 * coeff);
        dw0 += dy0 * x0 * inv;
        dw1 += dy1 * x1 * inv;
    }
    __shared__ float s_dw[4][64];
    s_dw[w_id][lane]      = dw0;
    s_dw[w_id][lane + 32] = dw1;
    __syncthreads();
    if (tid < 64) {
        atomicAdd(&dw[tid], s_dw[0][tid] + s_dw[1][tid] + s_dw[2][tid] + s_dw[3][tid]);
    }
}

// Fused 1-pass 100%-coalesced RMSNorm Backward for dim <= 256 * MAX_K (supports up to dim=4096)
template <int MAX_K>
__global__ void k_rmsnorm_bwd_fused_blk(const float* __restrict__ x, const float* __restrict__ w,
                                        const float* __restrict__ dy, float* __restrict__ dx,
                                        float* __restrict__ dw, int rows, int dim, float eps) {
    int tid = threadIdx.x; // 0..255
    float wv[MAX_K], dwa[MAX_K];
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int c = tid + k * 256;
        wv[k] = (c < dim) ? w[c] : 0.0f;
        dwa[k] = 0.0f;
    }
    float inv_dim = 1.0f / (float)dim;
    __shared__ float s_inv, s_coeff;

    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        size_t base = (size_t)r * dim;
        float xv[MAX_K], dyv[MAX_K];
        float ss = 0.0f, dt = 0.0f;
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            int c = tid + k * 256;
            if (c < dim) {
                float xk = x[base + c];
                float dyk = dy[base + c];
                xv[k] = xk;
                dyv[k] = dyk;
                ss += xk * xk;
                dt += dyk * wv[k] * xk;
            }
        }
        ss = block_reduce_sum(ss);
        dt = block_reduce_sum(dt);
        if (tid == 0) {
            float inv = rsqrtf(ss * inv_dim + eps);
            s_inv = inv;
            s_coeff = (dt * inv * inv) * inv_dim;
        }
        __syncthreads();
        float inv = s_inv, coeff = s_coeff;
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k) {
            int c = tid + k * 256;
            if (c < dim) {
                dx[base + c] = inv * (dyv[k] * wv[k] - xv[k] * coeff);
                dwa[k] += dyv[k] * xv[k] * inv;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < MAX_K; ++k) {
        int c = tid + k * 256;
        if (c < dim) atomicAdd(&dw[c], dwa[k]);
    }
}

// Fused Q+K RoPE forward & backward (halves __sincosf and launches!)
__global__ void k_rope_qk_batched_f32(float* __restrict__ q, float* __restrict__ k,
                                      int batch, int seq_len, int n_heads,
                                      int head_dim, int offset, float rope_base) {
    int half = head_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * half;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    size_t tmp = idx / half;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);

    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float angle = (float)(offset + t) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (pair << 1);
    float q0 = q[base], q1 = q[base + 1];
    q[base]     = q0 * cs - q1 * sn;
    q[base + 1] = q0 * sn + q1 * cs;
    float k0 = k[base], k1 = k[base + 1];
    k[base]     = k0 * cs - k1 * sn;
    k[base + 1] = k0 * sn + k1 * cs;
}

__global__ void k_rope_qk_bwd_batched_f32(float* __restrict__ dq, float* __restrict__ dk,
                                          int batch, int seq_len, int n_heads,
                                          int head_dim, int offset, float rope_base) {
    int half = head_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * half;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    size_t tmp = idx / half;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);

    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float angle = (float)(offset + t) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (pair << 1);
    float q0 = dq[base], q1 = dq[base + 1];
    dq[base]     =  q0 * cs + q1 * sn;
    dq[base + 1] = -q0 * sn + q1 * cs;
    float k0 = dk[base], k1 = dk[base + 1];
    dk[base]     =  k0 * cs + k1 * sn;
    dk[base + 1] = -k0 * sn + k1 * cs;
}

// YaRN (Peng et al., 2024, arXiv:2309.00071): NTK-by-parts frequency ramp (alpha=1, beta=32)
// + attention temperature scaling m_scale = 0.1 * ln(scale) + 1.0 applied symmetrically to Q and K.
__global__ void k_rope_qk_yarn_batched_f32(float* __restrict__ q, float* __restrict__ k,
                                           int batch, int seq_len, int n_heads,
                                           int head_dim, int offset, float rope_base,
                                           float scale, int orig_max_pos) {
    int half = head_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * half;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    size_t tmp = idx / half;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);

    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float m_scale = 1.0f;
    if (scale > 1.0001f) {
        float rotations = ((float)orig_max_pos * inv_freq) * 0.15915494309189535f;
        float gamma = fminf(1.0f, fmaxf(0.0f, (rotations - 1.0f) / 31.0f));
        inv_freq = (1.0f - gamma) * (inv_freq / scale) + gamma * inv_freq;
        m_scale = 0.1f * __logf(scale) + 1.0f;
    }
    float angle = (float)(offset + t) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    cs *= m_scale;
    sn *= m_scale;
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (pair << 1);
    float q0 = q[base], q1 = q[base + 1];
    q[base]     = q0 * cs - q1 * sn;
    q[base + 1] = q0 * sn + q1 * cs;
    float k0 = k[base], k1 = k[base + 1];
    k[base]     = k0 * cs - k1 * sn;
    k[base + 1] = k0 * sn + k1 * cs;
}

__global__ void k_rope_qk_yarn_bwd_batched_f32(float* __restrict__ dq, float* __restrict__ dk,
                                               int batch, int seq_len, int n_heads,
                                               int head_dim, int offset, float rope_base,
                                               float scale, int orig_max_pos) {
    int half = head_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * half;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    size_t tmp = idx / half;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);

    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float m_scale = 1.0f;
    if (scale > 1.0001f) {
        float rotations = ((float)orig_max_pos * inv_freq) * 0.15915494309189535f;
        float gamma = fminf(1.0f, fmaxf(0.0f, (rotations - 1.0f) / 31.0f));
        inv_freq = (1.0f - gamma) * (inv_freq / scale) + gamma * inv_freq;
        m_scale = 0.1f * __logf(scale) + 1.0f;
    }
    float angle = (float)(offset + t) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    cs *= m_scale;
    sn *= m_scale;
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (pair << 1);
    float q0 = dq[base], q1 = dq[base + 1];
    dq[base]     =  q0 * cs + q1 * sn;
    dq[base + 1] = -q0 * sn + q1 * cs;
    float k0 = dk[base], k1 = dk[base + 1];
    dk[base]     =  k0 * cs + k1 * sn;
    dk[base + 1] = -k0 * sn + k1 * cs;
}

// =============================================================================
// 2. Batched RoPE & float4-Vectorized SwiGLU / SiLU
// =============================================================================

__global__ void k_rope_batched_f32(float* __restrict__ x, int batch, int seq_len, int n_heads,
                                   int head_dim, int offset, float rope_base) {
    int half = head_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * half;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    size_t tmp = idx / half;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);

    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float angle = (float)(offset + t) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (pair << 1);
    float x0 = x[base], x1 = x[base + 1];
    x[base]     = x0 * cs - x1 * sn;
    x[base + 1] = x0 * sn + x1 * cs;
}

__global__ void k_rope_bwd_batched_f32(float* __restrict__ dx, int batch, int seq_len, int n_heads,
                                       int head_dim, int offset, float rope_base) {
    int half = head_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * half;
    if (idx >= total) return;
    int pair = (int)(idx % half);
    size_t tmp = idx / half;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);

    float inv_freq = __expf((-2.0f * (float)pair / (float)head_dim) * __logf(rope_base));
    float angle = (float)(offset + t) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    size_t base = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (pair << 1);
    float g0 = dx[base], g1 = dx[base + 1];
    dx[base]     =  g0 * cs + g1 * sn;
    dx[base + 1] = -g0 * sn + g1 * cs;
}

__global__ void k_swiglu_vec4_f32(const float* __restrict__ ab, float* __restrict__ out, int rows, int hidden4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * hidden4;
    if (idx >= total) return;
    size_t r = idx / hidden4, c4 = idx % hidden4;
    const float4* ab4 = reinterpret_cast<const float4*>(ab);
    float4* out4 = reinterpret_cast<float4*>(out);
    float4 a = ab4[r * (2 * hidden4) + c4];
    float4 b = ab4[r * (2 * hidden4) + hidden4 + c4];
    out4[idx] = make_float4(
        (a.x / (1.0f + __expf(-a.x))) * b.x,
        (a.y / (1.0f + __expf(-a.y))) * b.y,
        (a.z / (1.0f + __expf(-a.z))) * b.z,
        (a.w / (1.0f + __expf(-a.w))) * b.w
    );
}

__global__ void k_swiglu_bwd_vec4_f32(const float* __restrict__ ab, const float* __restrict__ dout,
                                      float* __restrict__ dab, int rows, int hidden4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * hidden4;
    if (idx >= total) return;
    size_t r = idx / hidden4, c4 = idx % hidden4;
    const float4* ab4 = reinterpret_cast<const float4*>(ab);
    const float4* do4 = reinterpret_cast<const float4*>(dout);
    float4* dab4 = reinterpret_cast<float4*>(dab);
    size_t base = r * (2 * hidden4);
    float4 a = ab4[base + c4];
    float4 b = ab4[base + hidden4 + c4];
    float4 g = do4[idx];
    float sx = 1.0f / (1.0f + __expf(-a.x)), sy = 1.0f / (1.0f + __expf(-a.y));
    float sz = 1.0f / (1.0f + __expf(-a.z)), sw = 1.0f / (1.0f + __expf(-a.w));
    dab4[base + c4] = make_float4(
        g.x * b.x * sx * (1.0f + a.x * (1.0f - sx)),
        g.y * b.y * sy * (1.0f + a.y * (1.0f - sy)),
        g.z * b.z * sz * (1.0f + a.z * (1.0f - sz)),
        g.w * b.w * sw * (1.0f + a.w * (1.0f - sw))
    );
    dab4[base + hidden4 + c4] = make_float4(
        g.x * a.x * sx, g.y * a.y * sy, g.z * a.z * sz, g.w * a.w * sw
    );
}

__global__ void k_swiglu_f32(const float* __restrict__ ab, float* __restrict__ out, int rows, int hidden) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * hidden;
    if (idx >= total) return;
    size_t r = idx / hidden, c = idx % hidden;
    float a = ab[r * (2 * hidden) + c];
    float b = ab[r * (2 * hidden) + hidden + c];
    out[idx] = (a / (1.0f + expf(-a))) * b;
}

__global__ void k_swiglu_bwd_f32(const float* __restrict__ ab, const float* __restrict__ dout,
                                 float* __restrict__ dab, int rows, int hidden) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * hidden;
    if (idx >= total) return;
    size_t r = idx / hidden, c = idx % hidden;
    size_t base = r * (2 * hidden);
    float a = ab[base + c], b = ab[base + hidden + c], g = dout[idx];
    float sig = 1.0f / (1.0f + expf(-a));
    dab[base + c]          = g * b * sig * (1.0f + a * (1.0f - sig));
    dab[base + hidden + c] = g * (a * sig);
}

__global__ void k_silu_inplace_f32(float* __restrict__ x, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        x[idx] = v / (1.0f + expf(-v));
    }
}

__global__ void k_silu_bwd_f32(const float* __restrict__ x, const float* __restrict__ dout,
                               float* __restrict__ dx, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float a = x[idx];
    float sig = 1.0f / (1.0f + expf(-a));
    dx[idx] = dout[idx] * sig * (1.0f + a * (1.0f - sig));
}


