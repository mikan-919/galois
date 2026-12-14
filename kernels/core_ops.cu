// kernels/core_ops.cu — Embedding, RMSNorm, RoPE, SwiGLU/SiLU, Conv5, Lifting, CE, AdamW, Stage 1 (ReLU^2, Canon-4, NorMuon)
#include "common.cuh"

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


// =============================================================================
// 4. Batched Conv5, Lifting, ScaledDiff, QKV, Vectorized AXPY
// =============================================================================

__global__ void k_causal_conv5_prefill_batched_f32(const float* __restrict__ x, const float* __restrict__ w,
                                                   const float* __restrict__ scale, float* __restrict__ out,
                                                   float* __restrict__ conv_buf, int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % seq_len);
    int b = (int)(row / seq_len);
    size_t b_off = (size_t)b * seq_len * dim;

    float sum = 0.0f;
    const float* wd = w + d * 5;
    for (int k = 0; k < 5; ++k) {
        int src_t = t - (4 - k);
        if (src_t >= 0) sum += x[b_off + (size_t)src_t * dim + d] * wd[k];
    }
    out[idx] = x[idx] + scale[d] * sum;
    if (conv_buf != nullptr && b == 0 && t >= seq_len - 4) {
        conv_buf[(size_t)(t - (seq_len - 4)) * dim + d] = x[idx];
    }
}

__global__ void k_causal_conv5_step_f32(const float* __restrict__ x_t, const float* __restrict__ w,
                                        const float* __restrict__ scale, float* __restrict__ conv_buf,
                                        float* __restrict__ out, int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const float* wd = w + d * 5;
    float b0 = conv_buf[0 * dim + d], b1 = conv_buf[1 * dim + d], b2 = conv_buf[2 * dim + d], b3 = conv_buf[3 * dim + d];
    float xt = x_t[d];
    out[d] = xt + scale[d] * (b0 * wd[0] + b1 * wd[1] + b2 * wd[2] + b3 * wd[3] + xt * wd[4]);
    conv_buf[0 * dim + d] = b1; conv_buf[1 * dim + d] = b2; conv_buf[2 * dim + d] = b3; conv_buf[3 * dim + d] = xt;
}

__global__ void k_conv5_bwd_dx_batched_f32(const float* __restrict__ w, const float* __restrict__ scale,
                                           const float* __restrict__ dy, float* __restrict__ dx,
                                           int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % seq_len);
    int b = (int)(row / seq_len);
    size_t b_off = (size_t)b * seq_len * dim;

    float s = scale[d];
    const float* wd = w + d * 5;
    float dxv = dy[idx];
    for (int k = 0; k < 5; ++k) {
        int dst_t = t + (4 - k);
        if (dst_t < seq_len) dxv += s * wd[k] * dy[b_off + (size_t)dst_t * dim + d];
    }
    dx[idx] = dxv;
}

__global__ void k_conv5_bwd_dw_batched_f32(const float* __restrict__ x, const float* __restrict__ w,
                                           const float* __restrict__ scale, const float* __restrict__ dy,
                                           float* __restrict__ dw, float* __restrict__ dscale,
                                           int batch, int seq_len, int dim) {
    int d = blockIdx.x, b = blockIdx.y;
    if (d >= dim || b >= batch) return;
    size_t b_off = (size_t)b * seq_len * dim;
    float s = scale[d];
    float wd[5];
    for (int k = 0; k < 5; ++k) wd[k] = w[d * 5 + k];
    float gw[5] = {0, 0, 0, 0, 0}, gs = 0.0f;

    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        float dyv = dy[b_off + (size_t)t * dim + d];
        float conv_raw = 0.0f;
        for (int k = 0; k < 5; ++k) {
            int src_t = t - (4 - k);
            if (src_t >= 0) {
                float xv = x[b_off + (size_t)src_t * dim + d];
                conv_raw += xv * wd[k];
                gw[k] += s * dyv * xv;
            }
        }
        gs += dyv * conv_raw;
    }
    for (int k = 0; k < 5; ++k) {
        float tot = block_reduce_sum(gw[k]);
        if (threadIdx.x == 0) atomicAdd(&dw[d * 5 + k], tot);
    }
    float tots = block_reduce_sum(gs);
    if (threadIdx.x == 0) atomicAdd(&dscale[d], tots);
}

__global__ void k_split_even_odd_batched_f32(const float* __restrict__ x, float* __restrict__ xe,
                                             float* __restrict__ xo, int batch, int seq_len, int n_pairs, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_pairs * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int k = (int)(row % n_pairs);
    int b = (int)(row / n_pairs);
    size_t b_off = (size_t)b * seq_len * dim;
    xe[idx] = x[b_off + (size_t)(2 * k) * dim + d];
    xo[idx] = x[b_off + (size_t)(2 * k + 1) * dim + d];
}

__global__ void k_interleave_lifting_batched_f32(const float* __restrict__ xe, const float* __restrict__ xo_out,
                                                 const float* __restrict__ dc, const float* __restrict__ eg,
                                                 const float* __restrict__ eb, const float* __restrict__ ob,
                                                 float* __restrict__ out, int batch, int seq_len, int n_pairs, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_pairs * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int k = (int)(row % n_pairs);
    int b = (int)(row / n_pairs);
    size_t b_out = (size_t)b * seq_len * dim;
    size_t b_dc = (size_t)b * n_pairs * dim;

    float dc_prev = (k > 0) ? dc[b_dc + (size_t)(k - 1) * dim + d] : 0.0f;
    out[b_out + (size_t)(2 * k) * dim + d]     = xe[idx] + eg[d] * dc_prev + eb[d];
    out[b_out + (size_t)(2 * k + 1) * dim + d] = xo_out[idx] + ob[d];
}

__global__ void k_interleave_bwd_dx_batched_f32(const float* __restrict__ dout, const float* __restrict__ eg,
                                                float* __restrict__ dxe, float* __restrict__ dxo,
                                                float* __restrict__ ddc, int batch, int seq_len, int n_pairs, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_pairs * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int k = (int)(row % n_pairs);
    int b = (int)(row / n_pairs);
    size_t b_out = (size_t)b * seq_len * dim;
    size_t b_dc = (size_t)b * n_pairs * dim;

    dxe[idx] = dout[b_out + (size_t)(2 * k) * dim + d];
    dxo[idx] = dout[b_out + (size_t)(2 * k + 1) * dim + d];
    if (k + 1 < n_pairs) {
        float dye_next = dout[b_out + (size_t)(2 * (k + 1)) * dim + d];
        ddc[b_dc + (size_t)k * dim + d] += dye_next * eg[d];
    }
}

__global__ void k_interleave_bwd_param_batched_f32(const float* __restrict__ dout, const float* __restrict__ dc,
                                                   float* __restrict__ deg, float* __restrict__ deb,
                                                   float* __restrict__ dob, int batch, int seq_len, int n_pairs, int dim) {
    int d = blockIdx.x, b = blockIdx.y;
    if (d >= dim || b >= batch) return;
    size_t b_out = (size_t)b * seq_len * dim;
    size_t b_dc = (size_t)b * n_pairs * dim;
    float geg = 0.0f, geb = 0.0f, gob = 0.0f;
    for (int k = threadIdx.x; k < n_pairs; k += blockDim.x) {
        float dye = dout[b_out + (size_t)(2 * k) * dim + d];
        float dyo = dout[b_out + (size_t)(2 * k + 1) * dim + d];
        geb += dye;
        gob += dyo;
        if (k > 0) geg += dye * dc[b_dc + (size_t)(k - 1) * dim + d];
    }
    float t_eg = block_reduce_sum(geg);
    float t_eb = block_reduce_sum(geb);
    float t_ob = block_reduce_sum(gob);
    if (threadIdx.x == 0) {
        atomicAdd(&deg[d], t_eg);
        atomicAdd(&deb[d], t_eb);
        atomicAdd(&dob[d], t_ob);
    }
}

__global__ void k_merge_even_odd_batched_f32(const float* __restrict__ xe, const float* __restrict__ xo,
                                             float* __restrict__ out, int batch, int seq_len, int n_pairs, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * n_pairs * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int k = (int)(row % n_pairs);
    int b = (int)(row / n_pairs);
    size_t b_out = (size_t)b * seq_len * dim;
    out[b_out + (size_t)(2 * k) * dim + d]     = xe[idx];
    out[b_out + (size_t)(2 * k + 1) * dim + d] = xo[idx];
}

__global__ void k_axpy_f32_vec4(const float4* __restrict__ a, const float4* __restrict__ b,
                                float4* __restrict__ out, float alpha, size_t n4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 va = a[idx], vb = b[idx];
        out[idx] = make_float4(va.x + alpha * vb.x, va.y + alpha * vb.y, va.z + alpha * vb.z, va.w + alpha * vb.w);
    }
}

__global__ void k_axpy_f32(const float* __restrict__ a, const float* __restrict__ b,
                           float* __restrict__ out, float alpha, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] + alpha * b[idx];
}

__global__ void k_scaled_diff_f32(const float* __restrict__ a, const float* __restrict__ b,
                                  const float* __restrict__ s, float* __restrict__ out, int rows, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)rows * dim) out[idx] = (a[idx] - b[idx]) * s[idx % dim];
}

__global__ void k_scaled_diff_bwd_da_f32(const float* __restrict__ scale, const float* __restrict__ dout,
                                         float* __restrict__ da, int rows, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)rows * dim) da[idx] = dout[idx] * scale[idx % dim];
}

__global__ void k_scaled_diff_bwd_s_f32(const float* __restrict__ a, const float* __restrict__ b,
                                        const float* __restrict__ dout, float* __restrict__ dscale,
                                        int rows, int dim) {
    int d = blockIdx.x;
    if (d >= dim) return;
    float gs = 0.0f;
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        size_t idx = (size_t)r * dim + d;
        gs += dout[idx] * (a[idx] - b[idx]);
    }
    float tot = block_reduce_sum(gs);
    if (threadIdx.x == 0) dscale[d] += tot;
}

// Fused 1-pass 100%-coalesced scaled_diff backward (replaces stride-dim uncoalesced k_scaled_diff_bwd_s_f32!)
__global__ void k_scaled_diff_bwd_fused_f32(const float* __restrict__ a, const float* __restrict__ b,
                                            const float* __restrict__ scale, const float* __restrict__ dout,
                                            float* __restrict__ da, float* __restrict__ dscale,
                                            int rows, int dim) {
    int tid = threadIdx.x; // 0..255
    float sv[4], dsa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int c = tid + k * 256;
        sv[k] = (c < dim) ? scale[c] : 0.0f;
    }
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        size_t base = (size_t)r * dim;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c = tid + k * 256;
            if (c < dim) {
                float dy = dout[base + c];
                da[base + c] = dy * sv[k];
                dsa[k] += dy * (a[base + c] - b[base + c]);
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int c = tid + k * 256;
        if (c < dim) atomicAdd(&dscale[c], dsa[k]);
    }
}

__global__ void k_even_inject_f32(const float* __restrict__ x, const float* __restrict__ dc,
                                  const float* __restrict__ g, const float* __restrict__ b,
                                  float* __restrict__ out, int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) out[d] = x[d] + g[d] * dc[d] + b[d];
}

__global__ void k_add_bias_f32(const float* __restrict__ x, const float* __restrict__ b,
                               float* __restrict__ out, int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < dim) out[d] = x[d] + b[d];
}

__global__ void k_qkv_split_f32(const float* __restrict__ qkv, float* __restrict__ q,
                                float* __restrict__ k, float* __restrict__ v, int rows, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * dim) return;
    size_t t = idx / dim, d = idx % dim;
    size_t base = t * (3 * dim);
    q[idx] = qkv[base + d]; k[idx] = qkv[base + dim + d]; v[idx] = qkv[base + 2 * dim + d];
}

__global__ void k_qkv_merge_f32(const float* __restrict__ dq, const float* __restrict__ dk,
                                const float* __restrict__ dv, float* __restrict__ dqkv, int rows, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * dim) return;
    size_t t = idx / dim, d = idx % dim;
    size_t base = t * (3 * dim);
    dqkv[base + d] = dq[idx]; dqkv[base + dim + d] = dk[idx]; dqkv[base + 2 * dim + d] = dv[idx];
}

// =============================================================================
// 5. Vectorized In-Place Cross-Entropy & AdamW
// =============================================================================

__global__ void k_cross_entropy_inplace_f32(float* __restrict__ logits_inout, const int* __restrict__ targets,
                                            float* __restrict__ loss_sum, int rows, int vocab,
                                            float grad_scale, float loss_scale) {
    int r = blockIdx.x;
    if (r >= rows) return;
    float* lr = logits_inout + (size_t)r * vocab;
    int tgt = targets[r];
    bool aligned4 = (((uintptr_t)lr & 15ULL) == 0);
    int v4 = aligned4 ? (vocab >> 2) : 0;
    int v_tail_start = v4 << 2;

    float local_max = -1e30f;
    if (v4 > 0) {
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        for (int i = threadIdx.x; i < v4; i += blockDim.x) {
            float4 val = lr4[i];
            local_max = fmaxf(local_max, fmaxf(fmaxf(val.x, val.y), fmaxf(val.z, val.w)));
        }
    }
    for (int v = v_tail_start + threadIdx.x; v < vocab; v += blockDim.x) {
        local_max = fmaxf(local_max, lr[v]);
    }
    float mx = block_reduce_max(local_max);

    float tgt_val = lr[tgt];
    float local_sum = 0.0f;
    if (v4 > 0) {
        float4* lr4 = reinterpret_cast<float4*>(lr);
        for (int i = threadIdx.x; i < v4; i += blockDim.x) {
            float4 val = lr4[i];
            float4 ex = make_float4(__expf(val.x - mx), __expf(val.y - mx), __expf(val.z - mx), __expf(val.w - mx));
            lr4[i] = ex;
            local_sum += (ex.x + ex.y) + (ex.z + ex.w);
        }
    }
    for (int v = v_tail_start + threadIdx.x; v < vocab; v += blockDim.x) {
        float e = expf(lr[v] - mx);
        lr[v] = e;
        local_sum += e;
    }
    float sm = block_reduce_sum(local_sum);
    __shared__ float s_inv_sum;
    if (threadIdx.x == 0) {
        s_inv_sum = 1.0f / sm;
        if (loss_scale != 0.0f) {
            atomicAdd(loss_sum, (mx + logf(sm) - tgt_val) * loss_scale);
        }
    }
    __syncthreads();
    float inv_sum = s_inv_sum;
    float scale_p = inv_sum * grad_scale;
    if (v4 > 0) {
        float4* lr4 = reinterpret_cast<float4*>(lr);
        for (int i = threadIdx.x; i < v4; i += blockDim.x) {
            float4 ex = lr4[i];
            int base_v = i << 2;
            lr4[i] = make_float4(
                ex.x * scale_p - ((base_v     == tgt) ? grad_scale : 0.0f),
                ex.y * scale_p - ((base_v + 1 == tgt) ? grad_scale : 0.0f),
                ex.z * scale_p - ((base_v + 2 == tgt) ? grad_scale : 0.0f),
                ex.w * scale_p - ((base_v + 3 == tgt) ? grad_scale : 0.0f)
            );
        }
    }
    for (int v = v_tail_start + threadIdx.x; v < vocab; v += blockDim.x) {
        lr[v] = lr[v] * scale_p - ((v == tgt) ? grad_scale : 0.0f);
    }
}

__global__ void k_head_gate_fwd_f32(const float* __restrict__ x, const float* __restrict__ gate_logits,
                                    float* __restrict__ out, int rows, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * n_heads * head_dim;
    if (idx >= total) return;
    size_t rh = idx / head_dim;
    float g = 1.0f / (1.0f + __expf(-gate_logits[rh]));
    out[idx] = x[idx] * g;
}

__global__ void k_head_gate_bwd_f32(const float* __restrict__ x, const float* __restrict__ gate_logits,
                                    const float* __restrict__ dout, float* __restrict__ dx,
                                    float* __restrict__ dgate, int rows, int n_heads, int head_dim) {
    int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (r >= rows || h >= n_heads || d >= head_dim) return;
    size_t rh = (size_t)r * n_heads + h;
    float sig = 1.0f / (1.0f + __expf(-gate_logits[rh]));
    size_t idx = rh * head_dim + d;
    float dy = dout[idx];
    dx[idx] = dy * sig;
    __shared__ float smem[8];
    float dot = head_reduce_sum(dy * x[idx], smem);
    if (d == 0) dgate[rh] = dot * sig * (1.0f - sig);
}

__global__ void k_prepend_token_batched_f32(const float* __restrict__ x, const float* __restrict__ init_tok,
                                            float* __restrict__ out, int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int l1 = seq_len + 1;
    size_t total = (size_t)batch * l1 * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % l1);
    int b = (int)(row / l1);
    out[idx] = (t == 0) ? init_tok[d] : x[((size_t)b * seq_len + (t - 1)) * dim + d];
}

__global__ void k_slice_drop_first_batched_f32(const float* __restrict__ x, float* __restrict__ out,
                                               float* __restrict__ d_init_opt, int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int l1 = seq_len + 1;
    size_t total = (size_t)batch * seq_len * dim;
    if (idx < total) {
        int d = (int)(idx % dim);
        size_t row = idx / dim;
        int t = (int)(row % seq_len);
        int b = (int)(row / seq_len);
        out[idx] = x[((size_t)b * l1 + (t + 1)) * dim + d];
    }
    if (d_init_opt != nullptr && idx < (size_t)dim) {
        int d = (int)idx;
        float acc = 0.0f;
        for (int b = 0; b < batch; ++b) acc += x[(size_t)b * l1 * dim + d];
        d_init_opt[d] += acc;
    }
}

__global__ void k_prepend_zero_batched_f32(const float* __restrict__ x, float* __restrict__ out,
                                           int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int l1 = seq_len + 1;
    size_t total = (size_t)batch * l1 * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % l1);
    int b = (int)(row / l1);
    out[idx] = (t == 0) ? 0.0f : x[((size_t)b * seq_len + (t - 1)) * dim + d];
}

__global__ void k_grad_sq_norm_f32(const float* __restrict__ g, float* __restrict__ out_sq, int n) {
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float v = g[i];
        acc += v * v;
    }
    float tot = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(out_sq, tot);
}

__global__ void k_adamw_f32(float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v,
                            int n, float lr, float beta1, float beta2, float eps, float wd, float bc1, float bc2, float gscale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * gscale;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi; v[i] = vi;
    float pi = p[i];
    p[i] = pi - lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps) + wd * pi);
}

// =============================================================================
// Stage 1 Kernels: ReLU^2, Canon-4, Gather/Scatter, NorMuon (Newton-Schulz)
// =============================================================================

__global__ void k_relu2_vec4_f32(const float4* __restrict__ x, float4* __restrict__ out, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = x[i];
    float a = (v.x > 0.0f) ? v.x * v.x : 0.0f;
    float b = (v.y > 0.0f) ? v.y * v.y : 0.0f;
    float c = (v.z > 0.0f) ? v.z * v.z : 0.0f;
    float d = (v.w > 0.0f) ? v.w * v.w : 0.0f;
    out[i] = make_float4(a, b, c, d);
}

__global__ void k_relu2_f32(const float* __restrict__ x, float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    out[i] = (v > 0.0f) ? v * v : 0.0f;
}

__global__ void k_relu2_bwd_vec4_f32(const float4* __restrict__ x, const float4* __restrict__ dout, float4* __restrict__ dx, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = x[i], g = dout[i];
    float a = (v.x > 0.0f) ? (2.0f * v.x * g.x) : 0.0f;
    float b = (v.y > 0.0f) ? (2.0f * v.y * g.y) : 0.0f;
    float c = (v.z > 0.0f) ? (2.0f * v.z * g.z) : 0.0f;
    float d = (v.w > 0.0f) ? (2.0f * v.w * g.w) : 0.0f;
    dx[i] = make_float4(a, b, c, d);
}

__global__ void k_relu2_bwd_f32(const float* __restrict__ x, const float* __restrict__ dout, float* __restrict__ dx, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    dx[i] = (v > 0.0f) ? (2.0f * v * dout[i]) : 0.0f;
}

// Canon-4: strictly causal 4-tap depthwise conv1d: y[b,t,d] = sum_{k=0..3} w[k*dim + d] * x[b, t-k, d]
__global__ void k_canon4_fwd_batched_f32(const float* __restrict__ x, const float* __restrict__ w,
                                         float* __restrict__ out, int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % seq_len);
    int b = (int)(row / seq_len);
    const float* xb = x + (size_t)b * seq_len * dim;
    float acc = w[d] * xb[(size_t)t * dim + d];
    if (t >= 1) acc += w[dim + d] * xb[(size_t)(t - 1) * dim + d];
    if (t >= 2) acc += w[2 * dim + d] * xb[(size_t)(t - 2) * dim + d];
    if (t >= 3) acc += w[3 * dim + d] * xb[(size_t)(t - 3) * dim + d];
    out[idx] = acc;
}

__global__ void k_canon4_bwd_dx_batched_f32(const float* __restrict__ w, const float* __restrict__ dy,
                                            float* __restrict__ dx, int batch, int seq_len, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int t = (int)(row % seq_len);
    int b = (int)(row / seq_len);
    const float* dyb = dy + (size_t)b * seq_len * dim;
    float acc = w[d] * dyb[(size_t)t * dim + d];
    if (t + 1 < seq_len) acc += w[dim + d] * dyb[(size_t)(t + 1) * dim + d];
    if (t + 2 < seq_len) acc += w[2 * dim + d] * dyb[(size_t)(t + 2) * dim + d];
    if (t + 3 < seq_len) acc += w[3 * dim + d] * dyb[(size_t)(t + 3) * dim + d];
    dx[idx] = acc;
}

__global__ void k_canon4_bwd_dw_batched_f32(const float* __restrict__ x, const float* __restrict__ dy,
                                            float* __restrict__ dw, int batch, int seq_len, int dim) {
    int d = blockIdx.x;
    int k = blockIdx.y; // 0..3
    if (d >= dim || k >= 4) return;
    float acc = 0.0f;
    for (int b = 0; b < batch; ++b) {
        const float* xb = x + (size_t)b * seq_len * dim;
        const float* dyb = dy + (size_t)b * seq_len * dim;
        for (int t = k + threadIdx.x; t < seq_len; t += blockDim.x) {
            acc += dyb[(size_t)t * dim + d] * xb[(size_t)(t - k) * dim + d];
        }
    }
    float tot = block_reduce_sum(acc);
    if (threadIdx.x == 0) dw[k * dim + d] += tot;
}

__global__ void k_gather_rows_f32(const float* __restrict__ src, const int* __restrict__ indices,
                                  float* __restrict__ dst, int n_idx, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_idx * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int d = (int)(idx % dim);
    int src_r = indices[r];
    dst[idx] = src[(size_t)src_r * dim + d];
}

__global__ void k_scatter_rows_f32(const float* __restrict__ src, const int* __restrict__ indices,
                                   float* __restrict__ dst, int n_idx, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_idx * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int d = (int)(idx % dim);
    int dst_r = indices[r];
    dst[(size_t)dst_r * dim + d] = src[idx];
}

__global__ void k_scatter_add_rows_f32(const float* __restrict__ src, const int* __restrict__ indices,
                                       float* __restrict__ dst, int n_idx, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_idx * dim;
    if (idx >= total) return;
    int r = (int)(idx / dim);
    int d = (int)(idx % dim);
    int dst_r = indices[r];
    atomicAdd(&dst[(size_t)dst_r * dim + d], src[idx]);
}

// NorMuon helpers
static float* g_muon_x = nullptr; static size_t g_muon_x_cap = 0;
static float* g_muon_a = nullptr; static size_t g_muon_a_cap = 0;
static float* g_muon_b = nullptr; static size_t g_muon_b_cap = 0;
static float* g_muon_y = nullptr; static size_t g_muon_y_cap = 0;

__global__ void k_muon_nesterov_f32(const float* __restrict__ g, float* __restrict__ m, float* __restrict__ u,
                                    int n, float beta1, float gscale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * gscale;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    m[i] = mi;
    u[i] = beta1 * mi + (1.0f - beta1) * gi;
}

__global__ void k_scale_inplace_f32(float* __restrict__ x, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] *= scale;
}

__global__ void k_scale_inplace_by_dev_sq_f32(float* __restrict__ x, int n, const float* __restrict__ norm_sq_dev) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv_norm = 1.0f / (sqrtf(*norm_sq_dev) + 1e-7f);
    x[i] *= inv_norm;
}

__global__ void k_ns_combine_b_f32(const float* __restrict__ a, const float* __restrict__ a2, float* __restrict__ b_out,
                                   int n, float b_coef, float c_coef) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    b_out[i] = b_coef * a[i] + c_coef * a2[i];
}

__global__ void k_ns_update_x_f32(float* __restrict__ x, const float* __restrict__ bx, int n, float a_coef) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = a_coef * x[i] + bx[i];
}

__global__ void k_muon_nesterov_norm_f32(const float* __restrict__ g, float* __restrict__ m, float* __restrict__ u,
                                         float* __restrict__ norm_sq_dev, int n, float beta1, float gscale) {
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float gi = g[i] * gscale;
        float mi = beta1 * m[i] + (1.0f - beta1) * gi;
        m[i] = mi;
        float ui = beta1 * mi + (1.0f - beta1) * gi;
        u[i] = ui;
        acc += ui * ui;
    }
    float bsum = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(norm_sq_dev, bsum);
}

__global__ void k_scale_to_bf16_by_dev_sq(const float* __restrict__ x, __nv_bfloat16* __restrict__ x_bf,
                                          int n, const float* __restrict__ norm_sq_dev) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float inv_norm = 1.0f / (sqrtf(*norm_sq_dev) + 1e-7f);
    x_bf[i] = __float2bfloat16_rn(x[i] * inv_norm);
}

__global__ void k_ns_combine_b_bf16(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ a2,
                                    __nv_bfloat16* __restrict__ b_out, int n, float b_coef, float c_coef) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    b_out[i] = __float2bfloat16_rn(b_coef * __bfloat162float(a[i]) + c_coef * __bfloat162float(a2[i]));
}

__global__ void k_ns_combine_b_bf16_vec4(const uint2* __restrict__ a4, const uint2* __restrict__ a2_4,
                                         uint2* __restrict__ b4, int n4, float b_coef, float c_coef) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n4) return;
    uint2 ua = a4[i4], ua2 = a2_4[i4];
    float2 fa01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua.x));
    float2 fa23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua.y));
    float2 fb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua2.x));
    float2 fb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua2.y));
    __nv_bfloat162 o01 = __floats2bfloat162_rn(b_coef * fa01.x + c_coef * fb01.x, b_coef * fa01.y + c_coef * fb01.y);
    __nv_bfloat162 o23 = __floats2bfloat162_rn(b_coef * fa23.x + c_coef * fb23.x, b_coef * fa23.y + c_coef * fb23.y);
    b4[i4] = {*reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23)};
}

static inline void launch_ns_combine_b_bf16(const __nv_bfloat16* a, const __nv_bfloat16* a2,
                                            __nv_bfloat16* b_out, int n, float b_coef, float c_coef) {
    if ((n & 3) == 0 && (((uintptr_t)a & 7ULL) == 0) && (((uintptr_t)a2 & 7ULL) == 0) && (((uintptr_t)b_out & 7ULL) == 0)) {
        int n4 = n >> 2;
        k_ns_combine_b_bf16_vec4<<<(n4 + 255) / 256, 256>>>(
            reinterpret_cast<const uint2*>(a), reinterpret_cast<const uint2*>(a2), reinterpret_cast<uint2*>(b_out), n4, b_coef, c_coef);
    } else {
        k_ns_combine_b_bf16<<<(n + 255) / 256, 256>>>(a, a2, b_out, n, b_coef, c_coef);
    }
}

__global__ void k_ns_update_x_bf16(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bx, int n, float a_coef) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = __float2bfloat16_rn(a_coef * __bfloat162float(x[i]) + __bfloat162float(bx[i]));
}

__global__ void k_ns_update_x_bf16_vec4(uint2* __restrict__ x4, const uint2* __restrict__ bx4, int n4, float a_coef) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n4) return;
    uint2 ux = x4[i4], ub = bx4[i4];
    float2 fx01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ux.x));
    float2 fx23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ux.y));
    float2 fb01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.x));
    float2 fb23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.y));
    __nv_bfloat162 o01 = __floats2bfloat162_rn(a_coef * fx01.x + fb01.x, a_coef * fx01.y + fb01.y);
    __nv_bfloat162 o23 = __floats2bfloat162_rn(a_coef * fx23.x + fb23.x, a_coef * fx23.y + fb23.y);
    x4[i4] = {*reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23)};
}

static inline void launch_ns_update_x_bf16(__nv_bfloat16* x, const __nv_bfloat16* bx, int n, float a_coef) {
    if ((n & 3) == 0 && (((uintptr_t)x & 7ULL) == 0) && (((uintptr_t)bx & 7ULL) == 0)) {
        int n4 = n >> 2;
        k_ns_update_x_bf16_vec4<<<(n4 + 255) / 256, 256>>>(
            reinterpret_cast<uint2*>(x), reinterpret_cast<const uint2*>(bx), n4, a_coef);
    } else {
        k_ns_update_x_bf16<<<(n + 255) / 256, 256>>>(x, bx, n, a_coef);
    }
}

__global__ void k_normuon_apply_bf16(float* __restrict__ p, const __nv_bfloat16* __restrict__ orth, float* __restrict__ v_row,
                                     int rows, int cols, float lr_eff, float beta2, float wd, float bc2) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* orow = orth + (size_t)r * cols;
    float* prow = p + (size_t)r * cols;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __bfloat162float(orow[c]);
        acc += v * v;
    }
    float row_mean_sq = block_reduce_sum(acc) / (float)cols;
    __shared__ float s_row_scale;
    if (threadIdx.x == 0) {
        float vr = beta2 * v_row[r] + (1.0f - beta2) * row_mean_sq;
        v_row[r] = vr;
        float rms_after = sqrtf(fmaxf(vr / bc2, 1e-12f));
        float target_rms = rsqrtf((float)cols);
        s_row_scale = fminf(fmaxf(target_rms / rms_after, 0.25f), 4.0f);
    }
    __syncthreads();
    float rscale = s_row_scale;
    float wd_mult = 1.0f - lr_eff * wd;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        prow[c] = prow[c] * wd_mult - lr_eff * (__bfloat162float(orow[c]) * rscale);
    }
}

// Single-block fused SMEM NorMuon for small-row matrices (rows <= 16, rows*cols <= 8192)
// Replaces ~45 kernel launches (15 cuBLAS GEMMs + 20 casts + 10 elementwise) with 1 launch.
__global__ void k_normuon_small_rows_f32(
    float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v_row,
    int rows, int cols, float lr_eff, float beta1, float beta2, float wd, float bc2, float gscale)
{
    int tid = threadIdx.x; // 0..255
    int n = rows * cols;
    __shared__ float s_X[8192];
    __shared__ float s_A[256];
    __shared__ float s_B[256];
    __shared__ float s_rscale[16];
    __shared__ float s_inv_n;

    float sq = 0.0f;
    for (int idx = tid; idx < n; idx += 256) {
        float gi = g[idx] * gscale;
        float mi = beta1 * m[idx] + (1.0f - beta1) * gi;
        m[idx] = mi;
        float ui = beta1 * mi + (1.0f - beta1) * gi;
        s_X[idx] = ui;
        sq += ui * ui;
    }
    float tot_sq = block_reduce_sum(sq);
    if (tid == 0) s_inv_n = 1.0f / (sqrtf(tot_sq) + 1e-7f);
    __syncthreads();
    float inv_n = s_inv_n;
    for (int idx = tid; idx < n; idx += 256) s_X[idx] *= inv_n;
    __syncthreads();

    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;
    int rr = rows * rows;
    for (int it = 0; it < 5; ++it) {
        if (tid < rr) {
            int r = tid / rows, c = tid % rows;
            float acc = 0.0f;
            const float* xr = &s_X[r * cols];
            const float* xc = &s_X[c * cols];
            for (int k = 0; k < cols; ++k) acc += xr[k] * xc[k];
            s_A[tid] = acc;
        }
        __syncthreads();
        if (tid < rr) {
            int r = tid / rows, c = tid % rows;
            float a2 = 0.0f;
            for (int k = 0; k < rows; ++k) a2 += s_A[r * rows + k] * s_A[k * rows + c];
            s_B[tid] = b_c * s_A[tid] + c_c * a2;
        }
        __syncthreads();
        for (int col = tid; col < cols; col += 256) {
            float xc[16];
            for (int r = 0; r < rows; ++r) xc[r] = s_X[r * cols + col];
            for (int r = 0; r < rows; ++r) {
                float bx = 0.0f;
                for (int k = 0; k < rows; ++k) bx += s_B[r * rows + k] * xc[k];
                s_X[r * cols + col] = a_c * xc[r] + bx;
            }
        }
        __syncthreads();
    }

    if (tid < rows) {
        float acc = 0.0f;
        const float* xr = &s_X[tid * cols];
        for (int c = 0; c < cols; ++c) acc += xr[c] * xr[c];
        float row_mean_sq = acc / (float)cols;
        float vr = beta2 * v_row[tid] + (1.0f - beta2) * row_mean_sq;
        v_row[tid] = vr;
        float rms_after = sqrtf(fmaxf(vr / bc2, 1e-12f));
        float target_rms = rsqrtf((float)cols);
        s_rscale[tid] = fminf(fmaxf(target_rms / rms_after, 0.25f), 4.0f);
    }
    __syncthreads();

    float wd_mult = 1.0f - lr_eff * wd;
    for (int idx = tid; idx < n; idx += 256) {
        int r = idx / cols;
        p[idx] = p[idx] * wd_mult - lr_eff * (s_X[idx] * s_rscale[r]);
    }
}

// NorMuon row-wise 2nd moment normalization + weight decay + parameter update
__global__ void k_normuon_apply_f32(float* __restrict__ p, const float* __restrict__ orth, float* __restrict__ v_row,
                                    int rows, int cols, float lr_eff, float beta2, float wd, float bc2) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* orow = orth + (size_t)r * cols;
    float* prow = p + (size_t)r * cols;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = orow[c];
        acc += v * v;
    }
    float row_mean_sq = block_reduce_sum(acc) / (float)cols;
    __shared__ float s_row_scale;
    if (threadIdx.x == 0) {
        float vr = beta2 * v_row[r] + (1.0f - beta2) * row_mean_sq;
        v_row[r] = vr;
        float rms_after = sqrtf(fmaxf(vr / bc2, 1e-12f));
        // Normalize row to unit-ish RMS matched to orthogonal matrix scale sqrt(1/cols)
        float target_rms = rsqrtf((float)cols);
        s_row_scale = fminf(fmaxf(target_rms / rms_after, 0.25f), 4.0f);
    }
    __syncthreads();
    float rscale = s_row_scale;
    float wd_mult = 1.0f - lr_eff * wd;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        prow[c] = prow[c] * wd_mult - lr_eff * (orow[c] * rscale);
    }
}

// Row-independent deterministic BF16-weight small-M (M = 1..8) GEMV/GEMM kernel:
// Zero shared memory, zero `__syncthreads()`, L1/__ldg `A` broadcast + 128-bit `uint4` BF16 weight streaming,
// and 100% bit-exact IEEE-754 output per row regardless of `M_RUN` (`spec_k = 1 == spec_k = 4..8`!).
template <int M_RUN>
__global__ void k_linear_bf16w_small_m(
    const float* __restrict__ A,
    const __nv_bfloat16* __restrict__ B_bf16,
    float* __restrict__ C,
    int K,
    int N)
{
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = (int)blockIdx.x * 4 + wid;
    if (n >= N) return;

    const __nv_bfloat16* brow = B_bf16 + (size_t)n * K;
    const int c8 = lane * 8;

    float acc[M_RUN];
    #pragma unroll
    for (int m = 0; m < M_RUN; ++m) acc[m] = 0.0f;

    #pragma unroll 4
    for (int k_base = c8; k_base < K; k_base += 256) {
        uint4 w_raw = *reinterpret_cast<const uint4*>(brow + k_base);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);
        float2 f0 = __bfloat1622float2(w2[0]);
        float2 f1 = __bfloat1622float2(w2[1]);
        float2 f2 = __bfloat1622float2(w2[2]);
        float2 f3 = __bfloat1622float2(w2[3]);

        #pragma unroll
        for (int m = 0; m < M_RUN; ++m) {
            const float* ap = A + (size_t)m * K + k_base;
            float4 a_lo = __ldg(reinterpret_cast<const float4*>(ap));
            float4 a_hi = __ldg(reinterpret_cast<const float4*>(ap + 4));
            float2 b0 = __bfloat1622float2(__floats2bfloat162_rn(a_lo.x, a_lo.y));
            float2 b1 = __bfloat1622float2(__floats2bfloat162_rn(a_lo.z, a_lo.w));
            float2 b2 = __bfloat1622float2(__floats2bfloat162_rn(a_hi.x, a_hi.y));
            float2 b3 = __bfloat1622float2(__floats2bfloat162_rn(a_hi.z, a_hi.w));

            float s = acc[m];
            s = fmaf(f0.x, b0.x, s);
            s = fmaf(f0.y, b0.y, s);
            s = fmaf(f1.x, b1.x, s);
            s = fmaf(f1.y, b1.y, s);
            s = fmaf(f2.x, b2.x, s);
            s = fmaf(f2.y, b2.y, s);
            s = fmaf(f3.x, b3.x, s);
            s = fmaf(f3.y, b3.y, s);
            acc[m] = s;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_RUN; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, mask);
        }
        if (lane == 0) {
            C[(size_t)m * N + n] = v;
        }
    }
}

struct IdxPack16 {
    int idx[16];
};

__global__ void k_gather_rows_pack16_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    IdxPack16 pack,
    int n_idx,
    int dim)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_idx * dim;
    if (i < total) {
        int r = (int)(i / dim);
        int c = (int)(i % dim);
        int sr = pack.idx[r];
        dst[i] = (sr >= 0) ? src[(size_t)sr * dim + c] : 0.0f;
    }
}


extern "C" {

void galois_cuda_embed_fwd_f32(const float* table, const int* tokens_host, float* out, int n_tokens, int dim) {
    if (n_tokens <= 0 || dim <= 0) return;
    size_t total = (size_t)n_tokens * dim;
    if (n_tokens <= 16) {
        IdxPack16 pack = {};
        for (int i = 0; i < n_tokens; ++i) pack.idx[i] = tokens_host[i];
        k_gather_rows_pack16_f32<<<(int)((total + 255) / 256), 256>>>(table, out, pack, n_tokens, dim);
        return;
    }
    size_t nb = (size_t)n_tokens * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, tokens_host, nb);
    size_t cap_req = ((size_t)n_tokens > 65536ULL) ? (size_t)n_tokens : 65536ULL;
    int* d_tok = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_tok, hp, nb, cudaMemcpyHostToDevice, 0);
    k_embed_fwd_f32<<<(int)((total + 255) / 256), 256>>>(table, d_tok, out, n_tokens, dim);
}

void galois_cuda_embed_bwd_f32(const float* dout, const int* tokens_host, float* dtable, int n_tokens, int dim) {
    if (n_tokens <= 0 || dim <= 0) return;
    size_t nb = (size_t)n_tokens * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, tokens_host, nb);
    size_t cap_req = ((size_t)n_tokens > 65536ULL) ? (size_t)n_tokens : 65536ULL;
    int* d_tok = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_tok, hp, nb, cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_tokens * dim;
    k_embed_bwd_f32<<<(int)((total + 255) / 256), 256>>>(dout, d_tok, dtable, n_tokens, dim);
}


static inline bool should_use_bf16_linear_fwd(int M, int K, int N) {
    if (!g_use_fast_gemm) return false;
    if ((size_t)M * (size_t)K * (size_t)N >= 4000000ULL) return true;
    return (K >= 128 && N >= 64 && ((K & 7) == 0) && ((N & 7) == 0) && (size_t)K * (size_t)N >= 16384ULL);
}

void galois_cuda_linear_f32(const float* A, const float* B, float* C, int M, int K, int N) {
    const float alpha = 1.0f, beta = 0.0f;
    if (should_use_bf16_linear_fwd(M, K, N)) {
        __nv_bfloat16* bf_b = get_or_cast_w_bf16(B, (size_t)N * K);
        if (M >= 1 && M <= 8 && (K & 7) == 0 && (((uintptr_t)bf_b & 15ULL) == 0)) {
            int grid = (N + 3) / 4;
            switch (M) {
                case 1: k_linear_bf16w_small_m<1><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 2: k_linear_bf16w_small_m<2><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 3: k_linear_bf16w_small_m<3><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 4: k_linear_bf16w_small_m<4><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 5: k_linear_bf16w_small_m<5><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 6: k_linear_bf16w_small_m<6><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 7: k_linear_bf16w_small_m<7><<<grid, 128>>>(A, bf_b, C, K, N); return;
                case 8: k_linear_bf16w_small_m<8><<<grid, 128>>>(A, bf_b, C, K, N); return;
            }
        }
        __nv_bfloat16* bf_a = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * K);
        cast_f32_to_bf16(A, bf_a, (size_t)M * K);
        cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     bf_b, CUDA_R_16BF, K, bf_a, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        cublasSgemm(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, K, A, K, &beta, C, N);
    }
}

void galois_cuda_linear_bwd_accum_f32(
    const float* dy, const float* x, const float* w,
    float* dx, float* dw, int M, int K, int N, float dx_beta)
{
    const float alpha = 1.0f, beta1 = 1.0f;
    if (g_use_fast_gemm && (size_t)M * (size_t)K * (size_t)N >= 4000000ULL) {
        __nv_bfloat16* bf_dy = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * N);
        cast_f32_to_bf16(dy, bf_dy, (size_t)M * N);

        if (dx != nullptr) {
            __nv_bfloat16* bf_w = get_or_cast_w_bf16(w, (size_t)N * K);
            cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha,
                         bf_w, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &dx_beta,
                         dx, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        if (dw != nullptr) {
            __nv_bfloat16* bf_x = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)M * K);
            cast_f32_to_bf16(x, bf_x, (size_t)M * K);
            cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha,
                         bf_x, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &beta1,
                         dw, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    } else {
        if (dx != nullptr) {
            cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, w, K, dy, N, &dx_beta, dx, K);
        }
        if (dw != nullptr) {
            cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha, x, K, dy, N, &beta1, dw, K);
        }
    }
}

void galois_cuda_linear_bwd_f32(const float* dy, const float* x, const float* w, float* dx, float* dw, int M, int K, int N) {
    galois_cuda_linear_bwd_accum_f32(dy, x, w, dx, dw, M, K, N, 0.0f);
}

void galois_cuda_linear_bwd_x_bf16(const float* dy, const void* x_bf16, const float* w, float* dx, float* dw, int M, int K, int N) {
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    __nv_bfloat16* bf_dy = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * N);
    cast_f32_to_bf16(dy, bf_dy, (size_t)M * N);

    __nv_bfloat16* bf_w = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)N * K);
    cast_f32_to_bf16(w, bf_w, (size_t)N * K);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha,
                 bf_w, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &beta0,
                 dx, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha,
                 (const __nv_bfloat16*)x_bf16, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &beta1,
                 dw, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

int galois_cuda_is_fast_gemm() {
    return g_use_fast_gemm;
}

static __nv_bfloat16* g_ffn_du_bf16 = nullptr; static size_t g_ffn_du_bf16_cap = 0;

__global__ void k_relu2_bf16_vec2(const __nv_bfloat162* __restrict__ src, __nv_bfloat162* __restrict__ dst, size_t n2) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        float2 v = __bfloat1622float2(src[idx]);
        float a = (v.x > 0.0f) ? (v.x * v.x) : 0.0f;
        float b = (v.y > 0.0f) ? (v.y * v.y) : 0.0f;
        dst[idx] = __floats2bfloat162_rn(a, b);
    }
}

__global__ void k_relu2_fwd_bwd_bf16_vec2(const __nv_bfloat162* __restrict__ u,
                                          __nv_bfloat162* __restrict__ dact_to_act,
                                          __nv_bfloat162* __restrict__ du, size_t n2) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n2) {
        float2 uv = __bfloat1622float2(u[idx]);
        float2 dv = __bfloat1622float2(dact_to_act[idx]);
        float ax  = (uv.x > 0.0f) ? (uv.x * uv.x) : 0.0f;
        float ay  = (uv.y > 0.0f) ? (uv.y * uv.y) : 0.0f;
        float dux = (uv.x > 0.0f) ? (2.0f * uv.x * dv.x) : 0.0f;
        float duy = (uv.y > 0.0f) ? (2.0f * uv.y * dv.y) : 0.0f;
        dact_to_act[idx] = __floats2bfloat162_rn(ax, ay);
        du[idx]          = __floats2bfloat162_rn(dux, duy);
    }
}

void galois_cuda_ffn_relu2_fwd_bf16(const float* h2, const float* w1, const float* w2,
                                    float* x2_inout, void* u_bf16_out, int rows, int d, int w) {
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    __nv_bfloat16* bf_w1 = get_or_cast_w_bf16(w1, (size_t)w * d);
    __nv_bfloat16* bf_h2 = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)rows * d);
    cast_f32_to_bf16(h2, bf_h2, (size_t)rows * d);

    // u_bf16 = h2 @ w1^T (writes 2x less HBM directly in BF16!)
    cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, w, rows, d, &alpha,
                 bf_w1, CUDA_R_16BF, d, bf_h2, CUDA_R_16BF, d, &beta0,
                 u_bf16_out, CUDA_R_16BF, w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // act_bf16 = relu(u_bf16)^2
    size_t n2 = ((size_t)rows * w) >> 1;
    __nv_bfloat16* act_bf16 = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)rows * w);
    k_relu2_bf16_vec2<<<(int)((n2 + 255) / 256), 256>>>(
        (const __nv_bfloat162*)u_bf16_out, (__nv_bfloat162*)act_bf16, n2);

    // x2_inout += act_bf16 @ w2^T (fused residual add via beta=1.0!)
    __nv_bfloat16* bf_w2 = get_or_cast_w_bf16(w2, (size_t)d * w);
    cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, d, rows, w, &alpha,
                 bf_w2, CUDA_R_16BF, w, act_bf16, CUDA_R_16BF, w, &beta1,
                 x2_inout, CUDA_R_32F, d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void galois_cuda_ffn_relu2_bwd_bf16(const float* dx2, const float* h2, const void* u_bf16,
                                    const float* w1, const float* w2, float* dh2_out,
                                    float* gw1, float* gw2, int rows, int d, int w) {
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    __nv_bfloat16* bf_dx2 = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)rows * d);
    cast_f32_to_bf16(dx2, bf_dx2, (size_t)rows * d);

    __nv_bfloat16* bf_w2 = get_or_cast_w_bf16(w2, (size_t)d * w);
    __nv_bfloat16* dact_bf16 = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)rows * w);

    // dact_bf16 = dx2 @ w2 (writes BF16 directly!)
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, w, rows, d, &alpha,
                 bf_w2, CUDA_R_16BF, w, bf_dx2, CUDA_R_16BF, d, &beta0,
                 dact_bf16, CUDA_R_16BF, w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // Single-pass fused kernel: overwrite dact_bf16 -> act_bf16 AND produce du_bf16
    __nv_bfloat16* du_bf16 = ensure_buf(g_ffn_du_bf16, g_ffn_du_bf16_cap, (size_t)rows * w);
    size_t n2 = ((size_t)rows * w) >> 1;
    k_relu2_fwd_bwd_bf16_vec2<<<(int)((n2 + 255) / 256), 256>>>(
        (const __nv_bfloat162*)u_bf16, (__nv_bfloat162*)dact_bf16, (__nv_bfloat162*)du_bf16, n2);

    // gw2 += act_bf16^T @ dx2
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, w, d, rows, &alpha,
                 dact_bf16, CUDA_R_16BF, w, bf_dx2, CUDA_R_16BF, d, &beta1,
                 gw2, CUDA_R_32F, w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // dh2_out = du_bf16 @ w1
    __nv_bfloat16* bf_w1 = get_or_cast_w_bf16(w1, (size_t)w * d);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, d, rows, w, &alpha,
                 bf_w1, CUDA_R_16BF, d, du_bf16, CUDA_R_16BF, w, &beta0,
                 dh2_out, CUDA_R_32F, d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // gw1 += h2^T @ du_bf16
    cast_f32_to_bf16(h2, bf_dx2, (size_t)rows * d);
    cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, d, w, rows, &alpha,
                 bf_dx2, CUDA_R_16BF, d, du_bf16, CUDA_R_16BF, w, &beta1,
                 gw1, CUDA_R_32F, d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

// Step-level cached w_emb (cast ONCE per optimizer step; invalidated automatically by galois_cuda_adamw_f32!)
void galois_cuda_lm_head_ce_bwd_f32(const float* h_f, const float* w_emb, const int* targets_host,
                                    float* dh_f, float* g_emb, int total_rows, int dim, int vocab, float loss_scale, float grad_mult) {
    if (g_loss_dev == nullptr) cudaMalloc(&g_loss_dev, sizeof(float));
    int max_cr = (vocab <= 32768) ? 1024 : 512;
    int chunk_rows = (total_rows < max_cr) ? total_rows : max_cr;
    float* logits_chunk = (float*)pool_alloc((size_t)chunk_rows * vocab * sizeof(float));
    int* d_tgt = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)chunk_rows);

    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    const float grad_scale = grad_mult / (float)total_rows;
    const float lscale = loss_scale / (float)total_rows;
    bool use_bf16 = g_use_fast_gemm && ((size_t)chunk_rows * dim * vocab >= 4000000ULL);

    __nv_bfloat16* bf_w = nullptr;
    if (use_bf16) {
        bf_w = get_or_cast_w_bf16(w_emb, (size_t)vocab * dim);
    }

    for (int start = 0; start < total_rows; start += chunk_rows) {
        int cur = ((total_rows - start) < chunk_rows) ? (total_rows - start) : chunk_rows;
        const float* h_ptr = h_f + (size_t)start * dim;
        float* dh_ptr = dh_f + (size_t)start * dim;

        if (use_bf16) {
            __nv_bfloat16* bf_h  = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)cur * dim);
            __nv_bfloat16* bf_dl = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)cur * vocab);
            cast_f32_to_bf16(h_ptr, bf_h, (size_t)cur * dim);

            cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, vocab, cur, dim, &alpha,
                         bf_w, CUDA_R_16BF, dim, bf_h, CUDA_R_16BF, dim, &beta0,
                         logits_chunk, CUDA_R_32F, vocab, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cudaMemcpyAsync(d_tgt, targets_host + start, (size_t)cur * sizeof(int), cudaMemcpyHostToDevice, 0);
            k_cross_entropy_inplace_f32<<<cur, 512>>>(logits_chunk, d_tgt, g_loss_dev, cur, vocab, grad_scale, lscale);

            cast_f32_to_bf16(logits_chunk, bf_dl, (size_t)cur * vocab);

            cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, dim, cur, vocab, &alpha,
                         bf_w, CUDA_R_16BF, dim, bf_dl, CUDA_R_16BF, vocab, &beta0,
                         dh_ptr, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, dim, vocab, cur, &alpha,
                         bf_h, CUDA_R_16BF, dim, bf_dl, CUDA_R_16BF, vocab, &beta1,
                         g_emb, CUDA_R_32F, dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            cublasSgemm(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, vocab, cur, dim, &alpha, w_emb, dim, h_ptr, dim, &beta0, logits_chunk, vocab);
            cudaMemcpyAsync(d_tgt, targets_host + start, (size_t)cur * sizeof(int), cudaMemcpyHostToDevice, 0);
            k_cross_entropy_inplace_f32<<<cur, 512>>>(logits_chunk, d_tgt, g_loss_dev, cur, vocab, grad_scale, lscale);
            cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, dim, cur, vocab, &alpha, w_emb, dim, logits_chunk, vocab, &beta0, dh_ptr, dim);
            cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, dim, vocab, cur, &alpha, h_ptr, dim, logits_chunk, vocab, &beta1, g_emb, dim);
        }
    }
    pool_free(logits_chunk);
}

void galois_cuda_rmsnorm_f32(const float* x, const float* w, float* out, int rows, int dim, float eps) {
    k_rmsnorm_f32<<<rows, (dim < 256) ? 64 : 256>>>(x, w, out, rows, dim, eps);
}

void galois_cuda_rmsnorm_bwd_f32(const float* x, const float* w, const float* dy, float* dx, float* dw, int rows, int dim, float eps) {
    if (dim == 64 && rows >= 128) {
        int nb = (rows + 3) / 4;
        if (nb > 144) nb = 144;
        k_rmsnorm_bwd_fused_d64<<<nb, 128>>>(x, w, dy, dx, dw, rows, eps);
        return;
    }
    if (dim <= 4096 && rows >= 64) {
        int nb = rows;
        if (nb > 144) nb = 144;
        if (dim <= 1024) {
            k_rmsnorm_bwd_fused_blk<4><<<nb, 256>>>(x, w, dy, dx, dw, rows, dim, eps);
        } else if (dim <= 2048) {
            k_rmsnorm_bwd_fused_blk<8><<<nb, 256>>>(x, w, dy, dx, dw, rows, dim, eps);
        } else {
            k_rmsnorm_bwd_fused_blk<16><<<nb, 256>>>(x, w, dy, dx, dw, rows, dim, eps);
        }
        return;
    }
    float* inv_buf = ensure_buf(g_rms_inv_buf, g_rms_inv_cap, (size_t)rows);
    k_rmsnorm_bwd_dx_f32<<<rows, (dim < 256) ? 64 : 256>>>(x, w, dy, dx, inv_buf, rows, dim, eps);
    int n_chunks = (rows >= 4096) ? 16 : ((rows >= 512) ? 4 : 1);
    k_rmsnorm_bwd_dw_f32<<<dim3(dim, n_chunks), 256>>>(x, dy, inv_buf, dw, rows, dim, n_chunks);
}

void galois_cuda_rope_batched_f32(float* x, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, batch, seq_len, n_heads, head_dim, offset, rope_base);
}

void galois_cuda_rope_bwd_batched_f32(float* dx, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_bwd_batched_f32<<<(int)((total + 255) / 256), 256>>>(dx, batch, seq_len, n_heads, head_dim, offset, rope_base);
}

void galois_cuda_rope_qk_batched_f32(float* q, float* k, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_qk_batched_f32<<<(int)((total + 255) / 256), 256>>>(q, k, batch, seq_len, n_heads, head_dim, offset, rope_base);
}

void galois_cuda_rope_qk_bwd_batched_f32(float* dq, float* dk, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_qk_bwd_batched_f32<<<(int)((total + 255) / 256), 256>>>(dq, dk, batch, seq_len, n_heads, head_dim, offset, rope_base);
}

void galois_cuda_rope_qk_yarn_batched_f32(float* q, float* k, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base, float scale, int orig_max_pos) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_qk_yarn_batched_f32<<<(int)((total + 255) / 256), 256>>>(q, k, batch, seq_len, n_heads, head_dim, offset, rope_base, scale, orig_max_pos);
}

void galois_cuda_rope_qk_yarn_bwd_batched_f32(float* dq, float* dk, int batch, int seq_len, int n_heads, int head_dim, int offset, float rope_base, float scale, int orig_max_pos) {
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim / 2);
    k_rope_qk_yarn_bwd_batched_f32<<<(int)((total + 255) / 256), 256>>>(dq, dk, batch, seq_len, n_heads, head_dim, offset, rope_base, scale, orig_max_pos);
}

void galois_cuda_swiglu_f32(const float* ab, float* out, int rows, int hidden) {
    if ((hidden & 3) == 0 && (((uintptr_t)ab & 15ULL) == 0) && (((uintptr_t)out & 15ULL) == 0)) {
        int h4 = hidden >> 2;
        size_t total = (size_t)rows * h4;
        k_swiglu_vec4_f32<<<(int)((total + 255) / 256), 256>>>(ab, out, rows, h4);
    } else {
        size_t total = (size_t)rows * hidden;
        k_swiglu_f32<<<(int)((total + 255) / 256), 256>>>(ab, out, rows, hidden);
    }
}

void galois_cuda_swiglu_bwd_f32(const float* ab, const float* dout, float* dab, int rows, int hidden) {
    if ((hidden & 3) == 0 && (((uintptr_t)ab & 15ULL) == 0) && (((uintptr_t)dout & 15ULL) == 0) && (((uintptr_t)dab & 15ULL) == 0)) {
        int h4 = hidden >> 2;
        size_t total = (size_t)rows * h4;
        k_swiglu_bwd_vec4_f32<<<(int)((total + 255) / 256), 256>>>(ab, dout, dab, rows, h4);
    } else {
        size_t total = (size_t)rows * hidden;
        k_swiglu_bwd_f32<<<(int)((total + 255) / 256), 256>>>(ab, dout, dab, rows, hidden);
    }
}

void galois_cuda_silu_inplace_f32(float* x, size_t n) {
    k_silu_inplace_f32<<<(int)((n + 255) / 256), 256>>>(x, n);
}

void galois_cuda_silu_bwd_f32(const float* x, const float* dout, float* dx, size_t n) {
    k_silu_bwd_f32<<<(int)((n + 255) / 256), 256>>>(x, dout, dx, n);
}


void galois_cuda_conv5_prefill_batched_f32(const float* x, const float* w, const float* scale, float* out,
                                           float* conv_buf, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * seq_len * dim;
    k_causal_conv5_prefill_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, w, scale, out, conv_buf, batch, seq_len, dim);
}

void galois_cuda_conv5_step_f32(const float* x_t, const float* w, const float* scale, float* conv_buf, float* out, int dim) {
    k_causal_conv5_step_f32<<<(dim + 255) / 256, 256>>>(x_t, w, scale, conv_buf, out, dim);
}

void galois_cuda_conv5_bwd_batched_f32(const float* x, const float* w, const float* scale, const float* dy,
                                       float* dx, float* dw, float* dscale, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * seq_len * dim;
    k_conv5_bwd_dx_batched_f32<<<(int)((total + 255) / 256), 256>>>(w, scale, dy, dx, batch, seq_len, dim);
    k_conv5_bwd_dw_batched_f32<<<dim3(dim, batch), 128>>>(x, w, scale, dy, dw, dscale, batch, seq_len, dim);
}

void galois_cuda_split_even_odd_batched_f32(const float* x, float* xe, float* xo, int batch, int seq_len, int n_pairs, int dim) {
    size_t total = (size_t)batch * n_pairs * dim;
    k_split_even_odd_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, xe, xo, batch, seq_len, n_pairs, dim);
}

void galois_cuda_interleave_lifting_batched_f32(const float* xe, const float* xo_out, const float* dc,
                                                const float* eg, const float* eb, const float* ob,
                                                float* out, int batch, int seq_len, int n_pairs, int dim) {
    size_t total = (size_t)batch * n_pairs * dim;
    k_interleave_lifting_batched_f32<<<(int)((total + 255) / 256), 256>>>(xe, xo_out, dc, eg, eb, ob, out, batch, seq_len, n_pairs, dim);
}

void galois_cuda_interleave_bwd_batched_f32(const float* dout, const float* dc, const float* eg,
                                            float* dxe, float* dxo, float* ddc, float* deg, float* deb, float* dob,
                                            int batch, int seq_len, int n_pairs, int dim) {
    size_t total = (size_t)batch * n_pairs * dim;
    k_interleave_bwd_dx_batched_f32<<<(int)((total + 255) / 256), 256>>>(dout, eg, dxe, dxo, ddc, batch, seq_len, n_pairs, dim);
    k_interleave_bwd_param_batched_f32<<<dim3(dim, batch), 128>>>(dout, dc, deg, deb, dob, batch, seq_len, n_pairs, dim);
}

void galois_cuda_merge_even_odd_batched_f32(const float* xe, const float* xo, float* out, int batch, int seq_len, int n_pairs, int dim) {
    size_t total = (size_t)batch * n_pairs * dim;
    k_merge_even_odd_batched_f32<<<(int)((total + 255) / 256), 256>>>(xe, xo, out, batch, seq_len, n_pairs, dim);
}

void galois_cuda_axpy_f32(const float* a, const float* b, float* out, float alpha, size_t n) {
    if ((n & 3ULL) == 0 && (((uintptr_t)a & 15ULL) == 0) && (((uintptr_t)b & 15ULL) == 0) && (((uintptr_t)out & 15ULL) == 0)) {
        size_t n4 = n >> 2;
        k_axpy_f32_vec4<<<(int)((n4 + 255) / 256), 256>>>(reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b), reinterpret_cast<float4*>(out), alpha, n4);
    } else {
        k_axpy_f32<<<(int)((n + 255) / 256), 256>>>(a, b, out, alpha, n);
    }
}

void galois_cuda_scaled_diff_f32(const float* a, const float* b, const float* s, float* out, int rows, int dim) {
    size_t total = (size_t)rows * dim;
    k_scaled_diff_f32<<<(int)((total + 255) / 256), 256>>>(a, b, s, out, rows, dim);
}

void galois_cuda_scaled_diff_bwd_f32(const float* a, const float* b, const float* scale, const float* dout,
                                     float* da, float* dscale, int rows, int dim) {
    if (dim <= 1024 && rows >= 64) {
        int nb = rows;
        if (nb > 144) nb = 144;
        k_scaled_diff_bwd_fused_f32<<<nb, 256>>>(a, b, scale, dout, da, dscale, rows, dim);
        return;
    }
    size_t total = (size_t)rows * dim;
    k_scaled_diff_bwd_da_f32<<<(int)((total + 255) / 256), 256>>>(scale, dout, da, rows, dim);
    k_scaled_diff_bwd_s_f32<<<dim, 256>>>(a, b, dout, dscale, rows, dim);
}

void galois_cuda_even_inject_f32(const float* x, const float* dc, const float* g, const float* b, float* out, int dim) {
    k_even_inject_f32<<<(dim + 255) / 256, 256>>>(x, dc, g, b, out, dim);
}

void galois_cuda_add_bias_f32(const float* x, const float* b, float* out, int dim) {
    k_add_bias_f32<<<(dim + 255) / 256, 256>>>(x, b, out, dim);
}

void galois_cuda_qkv_split_f32(const float* qkv, float* q, float* k, float* v, int rows, int dim) {
    size_t total = (size_t)rows * dim;
    k_qkv_split_f32<<<(int)((total + 255) / 256), 256>>>(qkv, q, k, v, rows, dim);
}

void galois_cuda_qkv_merge_f32(const float* dq, const float* dk, const float* dv, float* dqkv, int rows, int dim) {
    size_t total = (size_t)rows * dim;
    k_qkv_merge_f32<<<(int)((total + 255) / 256), 256>>>(dq, dk, dv, dqkv, rows, dim);
}

void galois_cuda_loss_reset() {
    if (g_loss_dev == nullptr) cudaMalloc(&g_loss_dev, sizeof(float));
    cudaMemsetAsync(g_loss_dev, 0, sizeof(float), 0);
}

void galois_cuda_cross_entropy_inplace_f32(float* logits_inout, const int* targets_host, int rows, int vocab, float inv_total_rows) {
    int* d_tok = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)rows);
    if (g_loss_dev == nullptr) cudaMalloc(&g_loss_dev, sizeof(float));
    cudaMemcpyAsync(d_tok, targets_host, (size_t)rows * sizeof(int), cudaMemcpyHostToDevice, 0);
    k_cross_entropy_inplace_f32<<<rows, 512>>>(logits_inout, d_tok, g_loss_dev, rows, vocab, inv_total_rows, inv_total_rows);
}

float galois_cuda_loss_read() {
    float h_loss = 0.0f;
    if (g_loss_dev != nullptr) {
        cudaMemcpy(&h_loss, g_loss_dev, sizeof(float), cudaMemcpyDeviceToHost);
    }
    return h_loss;
}

void galois_cuda_head_gate_fwd_f32(const float* x, const float* gate_logits, float* out, int rows, int n_heads, int head_dim) {
    size_t total = (size_t)rows * n_heads * head_dim;
    k_head_gate_fwd_f32<<<(int)((total + 255) / 256), 256>>>(x, gate_logits, out, rows, n_heads, head_dim);
}

void galois_cuda_head_gate_bwd_f32(const float* x, const float* gate_logits, const float* dout, float* dx, float* dgate, int rows, int n_heads, int head_dim) {
    k_head_gate_bwd_f32<<<dim3(rows, n_heads), head_dim>>>(x, gate_logits, dout, dx, dgate, rows, n_heads, head_dim);
}

void galois_cuda_prepend_token_batched_f32(const float* x, const float* init_tok, float* out, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * (seq_len + 1) * dim;
    k_prepend_token_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, init_tok, out, batch, seq_len, dim);
}

void galois_cuda_slice_drop_first_batched_f32(const float* x, float* out, float* d_init_opt, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * seq_len * dim;
    size_t launch = (total > (size_t)dim) ? total : (size_t)dim;
    k_slice_drop_first_batched_f32<<<(int)((launch + 255) / 256), 256>>>(x, out, d_init_opt, batch, seq_len, dim);
}

void galois_cuda_prepend_zero_batched_f32(const float* x, float* out, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * (seq_len + 1) * dim;
    k_prepend_zero_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, out, batch, seq_len, dim);
}

void galois_cuda_norm_sq_reset() {
    if (g_norm_sq_dev == nullptr) cudaMalloc(&g_norm_sq_dev, sizeof(float));
    cudaMemsetAsync(g_norm_sq_dev, 0, sizeof(float), 0);
}

void galois_cuda_norm_sq_accum(const float* g, int n) {
    if (g_norm_sq_dev == nullptr) cudaMalloc(&g_norm_sq_dev, sizeof(float));
    int blocks = (n + 255) / 256;
    if (blocks > 256) blocks = 256;
    k_grad_sq_norm_f32<<<blocks, 256>>>(g, g_norm_sq_dev, n);
}

float galois_cuda_norm_sq_read() {
    float h_sq = 0.0f;
    if (g_norm_sq_dev != nullptr) {
        cudaMemcpy(&h_sq, g_norm_sq_dev, sizeof(float), cudaMemcpyDeviceToHost);
    }
    return h_sq;
}

void galois_cuda_adamw_f32(float* p, const float* g, float* m, float* v, int n, float lr,
                           float beta1, float beta2, float eps, float wd, float bc1, float bc2, float gscale) {
    invalidate_w_bf16(p);
    k_adamw_f32<<<(n + 255) / 256, 256>>>(p, g, m, v, n, lr, beta1, beta2, eps, wd, bc1, bc2, gscale);
}

float galois_cuda_vram_used_mb() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        return (float)(total_b - free_b) / (1024.0f * 1024.0f);
    }
    return 0.0f;
}

void galois_cuda_relu2_f32(const float* x, float* out, size_t n) {
    if ((n & 3ULL) == 0 && (((uintptr_t)x & 15ULL) == 0) && (((uintptr_t)out & 15ULL) == 0)) {
        size_t n4 = n >> 2;
        k_relu2_vec4_f32<<<(int)((n4 + 255) / 256), 256>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(out), n4);
    } else {
        k_relu2_f32<<<(int)((n + 255) / 256), 256>>>(x, out, n);
    }
}

void galois_cuda_relu2_bwd_f32(const float* x, const float* dout, float* dx, size_t n) {
    if ((n & 3ULL) == 0 && (((uintptr_t)x & 15ULL) == 0) && (((uintptr_t)dout & 15ULL) == 0) && (((uintptr_t)dx & 15ULL) == 0)) {
        size_t n4 = n >> 2;
        k_relu2_bwd_vec4_f32<<<(int)((n4 + 255) / 256), 256>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<const float4*>(dout), reinterpret_cast<float4*>(dx), n4);
    } else {
        k_relu2_bwd_f32<<<(int)((n + 255) / 256), 256>>>(x, dout, dx, n);
    }
}

void galois_cuda_canon4_fwd_batched_f32(const float* x, const float* w, float* out, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * seq_len * dim;
    k_canon4_fwd_batched_f32<<<(int)((total + 255) / 256), 256>>>(x, w, out, batch, seq_len, dim);
}

void galois_cuda_canon4_bwd_batched_f32(const float* x, const float* w, const float* dy, float* dx, float* dw, int batch, int seq_len, int dim) {
    size_t total = (size_t)batch * seq_len * dim;
    k_canon4_bwd_dx_batched_f32<<<(int)((total + 255) / 256), 256>>>(w, dy, dx, batch, seq_len, dim);
    k_canon4_bwd_dw_batched_f32<<<dim3(dim, 4), 128>>>(x, dy, dw, batch, seq_len, dim);
}

void galois_cuda_gather_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim) {
    if (n_idx <= 0 || dim <= 0) return;
    size_t total = (size_t)n_idx * dim;
    if (n_idx <= 16) {
        IdxPack16 pack = {};
        for (int i = 0; i < n_idx; ++i) pack.idx[i] = indices_host[i];
        k_gather_rows_pack16_f32<<<(int)((total + 255) / 256), 256>>>(src, dst, pack, n_idx, dim);
        return;
    }
    size_t nb = (size_t)n_idx * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, indices_host, nb);
    size_t cap_req = ((size_t)n_idx > 65536ULL) ? (size_t)n_idx : 65536ULL;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_idx, hp, nb, cudaMemcpyHostToDevice, 0);
    k_gather_rows_f32<<<(int)((total + 255) / 256), 256>>>(src, d_idx, dst, n_idx, dim);
}

void galois_cuda_scatter_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim) {
    if (n_idx <= 0 || dim <= 0) return;
    size_t nb = (size_t)n_idx * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, indices_host, nb);
    size_t cap_req = ((size_t)n_idx > 65536ULL) ? (size_t)n_idx : 65536ULL;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_idx, hp, nb, cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_idx * dim;
    k_scatter_rows_f32<<<(int)((total + 255) / 256), 256>>>(src, d_idx, dst, n_idx, dim);
}

void galois_cuda_scatter_add_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim) {
    if (n_idx <= 0 || dim <= 0) return;
    size_t nb = (size_t)n_idx * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, indices_host, nb);
    size_t cap_req = ((size_t)n_idx > 65536ULL) ? (size_t)n_idx : 65536ULL;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_idx, hp, nb, cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_idx * dim;
    k_scatter_add_rows_f32<<<(int)((total + 255) / 256), 256>>>(src, d_idx, dst, n_idx, dim);
}

// Computes C [M, N] = A [M, K] @ B [K, N] (row-major)
void galois_cuda_matmul_nn_f32(const float* A, const float* B, float* C, int M, int K, int N) {
    const float alpha = 1.0f, beta = 0.0f;
    if (g_use_fast_gemm && (size_t)M * (size_t)K * (size_t)N >= 4000000ULL) {
        __nv_bfloat16* bf_b = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)K * N);
        __nv_bfloat16* bf_a = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * K);
        cast_f32_to_bf16(B, bf_b, (size_t)K * N);
        cast_f32_to_bf16(A, bf_a, (size_t)M * K);
        cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                     bf_b, CUDA_R_16BF, N, bf_a, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
    }
}

// NorMuon (Quintic-5 Newton-Schulz orthogonalization + row-wise 2nd moment normalization, BF16 Tensor Cores)
static __nv_bfloat16* g_muon_bf1 = nullptr; static size_t g_muon_bf1_cap = 0;
static __nv_bfloat16* g_muon_bf2 = nullptr; static size_t g_muon_bf2_cap = 0;

static inline void muon_gemm_bf16(cublasOperation_t opA, cublasOperation_t opB, int m, int n, int k,
                                  const float* A, int lda, const float* B, int ldb, float* C, int ldc,
                                  size_t elemsA, size_t elemsB) {
    const float one = 1.0f, zero = 0.0f;
    if (g_use_fast_gemm) {
        __nv_bfloat16* bA = ensure_buf(g_muon_bf1, g_muon_bf1_cap, elemsA);
        __nv_bfloat16* bB = ensure_buf(g_muon_bf2, g_muon_bf2_cap, elemsB);
        cast_f32_to_bf16(A, bA, elemsA);
        if (A == B) {
            cublasGemmEx(get_cublas(), opA, opB, m, n, k, &one,
                         bA, CUDA_R_16BF, lda, bA, CUDA_R_16BF, ldb, &zero,
                         C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            cast_f32_to_bf16(B, bB, elemsB);
            cublasGemmEx(get_cublas(), opA, opB, m, n, k, &one,
                         bA, CUDA_R_16BF, lda, bB, CUDA_R_16BF, ldb, &zero,
                         C, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    } else {
        cublasSgemm(get_cublas(), opA, opB, m, n, k, &one, A, lda, B, ldb, &zero, C, ldc);
    }
}

static __nv_bfloat16* g_muon_xbf = nullptr; static size_t g_muon_xbf_cap = 0;
static __nv_bfloat16* g_muon_abf = nullptr; static size_t g_muon_abf_cap = 0;
static __nv_bfloat16* g_muon_b_bf = nullptr; static size_t g_muon_b_bf_cap = 0;
static __nv_bfloat16* g_muon_ybf = nullptr; static size_t g_muon_ybf_cap = 0;

void galois_cuda_normuon_f32(float* p, const float* g, float* m, float* v_row, int rows, int cols,
                             float lr, float beta1, float beta2, float wd, float bc2, float gscale) {
    invalidate_w_bf16(p);
    int n = rows * cols;
    float aspect = sqrtf(fmaxf(1.0f, (float)rows / (float)cols));
    float lr_eff = lr * aspect;

    // Fast 1-launch SMEM path for small-row 2D gates/projections (e.g. 8 x 512)
    if (rows <= 16 && n <= 8192) {
        k_normuon_small_rows_f32<<<1, 256>>>(p, g, m, v_row, rows, cols, lr_eff, beta1, beta2, wd, bc2, gscale);
        return;
    }

    float* x = ensure_buf(g_muon_x, g_muon_x_cap, (size_t)n);
    if (g_norm_sq_dev == nullptr) cudaMalloc(&g_norm_sq_dev, sizeof(float));
    cudaMemsetAsync(g_norm_sq_dev, 0, sizeof(float), 0);
    int nb = (n + 255) / 256;
    if (nb > 256) nb = 256;
    k_muon_nesterov_norm_f32<<<nb, 256>>>(g, m, x, g_norm_sq_dev, n, beta1, gscale);

    int s = (rows <= cols) ? rows : cols;
    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;

    if (g_use_fast_gemm) {
        // Pure BF16-IO Newton-Schulz (0 intermediate casts across all 5 iterations)
        __nv_bfloat16* x_bf  = ensure_buf(g_muon_xbf,  g_muon_xbf_cap,  (size_t)n);
        __nv_bfloat16* a_bf  = ensure_buf(g_muon_abf,  g_muon_abf_cap,  (size_t)s * s);
        __nv_bfloat16* a2_bf = ensure_buf(g_muon_b_bf, g_muon_b_bf_cap, (size_t)s * s);
        __nv_bfloat16* bx_bf = ensure_buf(g_muon_ybf,  g_muon_ybf_cap,  (size_t)n);
        k_scale_to_bf16_by_dev_sq<<<(n + 255) / 256, 256>>>(x, x_bf, n, g_norm_sq_dev);

        const float one = 1.0f, zero = 0.0f;
        for (int it = 0; it < 5; ++it) {
            if (rows <= cols) {
                cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, &one,
                             x_bf, CUDA_R_16BF, cols, x_bf, CUDA_R_16BF, cols, &zero,
                             a_bf, CUDA_R_16BF, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, &one,
                             a_bf, CUDA_R_16BF, rows, a_bf, CUDA_R_16BF, rows, &zero,
                             a2_bf, CUDA_R_16BF, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                k_ns_combine_b_bf16<<<(rows * rows + 255) / 256, 256>>>(a_bf, a2_bf, a2_bf, rows * rows, b_c, c_c);
                cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, &one,
                             x_bf, CUDA_R_16BF, cols, a2_bf, CUDA_R_16BF, rows, &zero,
                             bx_bf, CUDA_R_16BF, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, &one,
                             x_bf, CUDA_R_16BF, cols, x_bf, CUDA_R_16BF, cols, &zero,
                             a_bf, CUDA_R_16BF, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, &one,
                             a_bf, CUDA_R_16BF, cols, a_bf, CUDA_R_16BF, cols, &zero,
                             a2_bf, CUDA_R_16BF, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                k_ns_combine_b_bf16<<<(cols * cols + 255) / 256, 256>>>(a_bf, a2_bf, a2_bf, cols * cols, b_c, c_c);
                cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, &one,
                             a2_bf, CUDA_R_16BF, cols, x_bf, CUDA_R_16BF, cols, &zero,
                             bx_bf, CUDA_R_16BF, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            k_ns_update_x_bf16<<<(n + 255) / 256, 256>>>(x_bf, bx_bf, n, a_c);
        }
        k_normuon_apply_bf16<<<rows, (cols < 256) ? 64 : 256>>>(p, x_bf, v_row, rows, cols, lr_eff, beta2, wd, bc2);
        return;
    }

    k_scale_inplace_by_dev_sq_f32<<<(n + 255) / 256, 256>>>(x, n, g_norm_sq_dev);
    float* a_mat  = ensure_buf(g_muon_a, g_muon_a_cap, (size_t)s * s);
    float* a2_mat = ensure_buf(g_muon_b, g_muon_b_cap, (size_t)s * s);
    float* bx_mat = ensure_buf(g_muon_y, g_muon_y_cap, (size_t)n);

    for (int it = 0; it < 5; ++it) {
        if (rows <= cols) {
            muon_gemm_bf16(CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, x, cols, x, cols, a_mat, rows, (size_t)n, (size_t)n);
            muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, a_mat, rows, a_mat, rows, a2_mat, rows, (size_t)s * s, (size_t)s * s);
            k_ns_combine_b_f32<<<(rows * rows + 255) / 256, 256>>>(a_mat, a2_mat, a2_mat, rows * rows, b_c, c_c);
            muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, x, cols, a2_mat, rows, bx_mat, cols, (size_t)n, (size_t)s * s);
        } else {
            muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, x, cols, x, cols, a_mat, cols, (size_t)n, (size_t)n);
            muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, a_mat, cols, a_mat, cols, a2_mat, cols, (size_t)s * s, (size_t)s * s);
            k_ns_combine_b_f32<<<(cols * cols + 255) / 256, 256>>>(a_mat, a2_mat, a2_mat, cols * cols, b_c, c_c);
            muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, a2_mat, cols, x, cols, bx_mat, cols, (size_t)s * s, (size_t)n);
        }
        k_ns_update_x_f32<<<(n + 255) / 256, 256>>>(x, bx_mat, n, a_c);
    }

    k_normuon_apply_f32<<<rows, (cols < 256) ? 64 : 256>>>(p, x, v_row, rows, cols, lr_eff, beta2, wd, bc2);
}

} // close extern "C" for C++ templates & device kernels

struct MultiZeroDesc { float* ptr; int n; int start_blk; };
static_assert(sizeof(MultiZeroDesc) == 16, "MultiZeroDesc size");

struct MultiNormDesc { const float* ptr; int n; int start_blk; int is_aux; int _pad; };
static_assert(sizeof(MultiNormDesc) == 24, "MultiNormDesc size");

static MultiZeroDesc* g_mzero_dev = nullptr; static size_t g_mzero_cap = 0;
static MultiNormDesc* g_mnorm_dev = nullptr; static size_t g_mnorm_cap = 0;
static AdamWDesc*     g_madam_dev = nullptr; static size_t g_madam_cap = 0;
static float*         g_two_norm_sq_dev = nullptr;
static char*          g_muon_meta_dev = nullptr; static size_t g_muon_meta_cap = 0;

template <typename DescT>
__device__ __forceinline__ int find_tensor_for_block(const DescT* __restrict__ descs, int count, int blk) {
    int lo = 0, hi = count - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (descs[mid].start_blk <= blk) lo = mid; else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ float compute_clipped_gscale(
    const float* __restrict__ norm_sq_dev, float grad_scale, float max_grad_norm)
{
    if (norm_sq_dev == nullptr) return grad_scale;
    float gn = sqrtf(norm_sq_dev[0]) * grad_scale;
    float clip = (max_grad_norm > 0.0f && gn > max_grad_norm) ? (max_grad_norm / gn) : 1.0f;
    return grad_scale * clip;
}

static constexpr int MZERO_CHUNK = 4096;
static constexpr int MNORM_CHUNK = 16384;
static constexpr int MADAM_CHUNK = 4096;

__global__ void k_multi_zero_f32(const MultiZeroDesc* __restrict__ descs, int count) {
    __shared__ int s_tidx;
    int blk = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (tid == 0) s_tidx = find_tensor_for_block(descs, count, blk);
    __syncthreads();
    const MultiZeroDesc d = descs[s_tidx];
    int base = (blk - d.start_blk) * MZERO_CHUNK;
    int end = base + MZERO_CHUNK;
    if (end > d.n) end = d.n;
    float* ptr = d.ptr;
    if (((uintptr_t)ptr & 15ULL) == 0) {
        int vec_end = end & ~3;
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = base + (tid << 2); i < vec_end; i += 1024)
            *reinterpret_cast<float4*>(ptr + i) = z4;
        int tail = vec_end + tid;
        if (tail < end) ptr[tail] = 0.0f;
    } else {
        for (int i = base + tid; i < end; i += 256) ptr[i] = 0.0f;
    }
}

__global__ void k_multi_grad_norm2_f32(const MultiNormDesc* __restrict__ descs, int count, float* __restrict__ out_two_sq) {
    __shared__ int s_tidx;
    int blk = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (tid == 0) s_tidx = find_tensor_for_block(descs, count, blk);
    __syncthreads();
    const MultiNormDesc d = descs[s_tidx];
    int base = (blk - d.start_blk) * MNORM_CHUNK;
    int end = base + MNORM_CHUNK;
    if (end > d.n) end = d.n;
    float acc = 0.0f;
    if (d._pad != 0) {
        const __nv_bfloat16* p16 = reinterpret_cast<const __nv_bfloat16*>(d.ptr);
        if (((uintptr_t)p16 & 7ULL) == 0) {
            int vec_end = end & ~3;
            for (int i = base + (tid << 2); i < vec_end; i += 1024) {
                uint2 u = *reinterpret_cast<const uint2*>(p16 + i);
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                acc += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
            }
            int tail = vec_end + tid;
            if (tail < end) { float v = __bfloat162float(p16[tail]); acc += v * v; }
        } else {
            for (int i = base + tid; i < end; i += 256) { float v = __bfloat162float(p16[i]); acc += v * v; }
        }
    } else {
        const float* ptr = d.ptr;
        if (((uintptr_t)ptr & 15ULL) == 0) {
            int vec_end = end & ~3;
            for (int i = base + (tid << 2); i < vec_end; i += 1024) {
                float4 v = *reinterpret_cast<const float4*>(ptr + i);
                acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            int tail = vec_end + tid;
            if (tail < end) { float v = ptr[tail]; acc += v * v; }
        } else {
            for (int i = base + tid; i < end; i += 256) { float v = ptr[i]; acc += v * v; }
        }
    }
    float bsum = block_reduce_sum(acc);
    if (tid == 0 && bsum != 0.0f) atomicAdd(&out_two_sq[d.is_aux], bsum);
}

__global__ void k_multi_adamw_f32(
    const AdamWDesc* __restrict__ descs, int count, const float* __restrict__ norm_sq_dev,
    float beta1, float beta2, float eps, float inv_bc1, float inv_bc2,
    float grad_scale, float max_grad_norm, float aux_weight, float aux_max_norm)
{
    __shared__ int s_tidx;
    __shared__ float s_gscale;
    int blk = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (tid == 0) {
        int idx = find_tensor_for_block(descs, count, blk);
        s_tidx = idx;
        int mode = descs[idx].use_aux_norm;
        float eff = grad_scale;
        if (mode == 2) {
            eff = 1.0f;
        } else if (mode == 1) {
            if (norm_sq_dev != nullptr) {
                float inv_aw = grad_scale / aux_weight;
                float aux_gn = fmaxf(sqrtf(norm_sq_dev[1]) * inv_aw, 1.0e-6f);
                float aux_clip = (aux_max_norm > 0.0f && aux_gn > aux_max_norm) ? (aux_max_norm / aux_gn) : 1.0f;
                eff = inv_aw * aux_clip;
            }
        } else {
            eff = compute_clipped_gscale(norm_sq_dev, grad_scale, max_grad_norm);
        }
        s_gscale = eff;
    }
    __syncthreads();

    const AdamWDesc d = descs[s_tidx];
    const float gscale = s_gscale, ob1 = 1.0f - beta1, ob2 = 1.0f - beta2, lr = d.lr, wd = d.wd;
    int base = (blk - d.start_blk) * MADAM_CHUNK;
    int end = base + MADAM_CHUNK;
    if (end > d.n) end = d.n;
    float* __restrict__ p = d.p;
    const float* __restrict__ g = d.g;
    float* __restrict__ m = d.m;
    float* __restrict__ v = d.v;
    __nv_bfloat16* __restrict__ bf_w = d.bf16_w;

    bool aligned = (((uintptr_t)p & 15ULL) == 0) && (((uintptr_t)g & 15ULL) == 0)
                && (((uintptr_t)m & 15ULL) == 0) && (((uintptr_t)v & 15ULL) == 0)
                && (bf_w == nullptr || (((uintptr_t)bf_w & 7ULL) == 0));
    if (aligned) {
        int vec_end = end & ~3;
        for (int i = base + (tid << 2); i < vec_end; i += 1024) {
            float4 gv = *reinterpret_cast<const float4*>(g + i);
            float4 mv = *reinterpret_cast<const float4*>(m + i);
            float4 vv = *reinterpret_cast<const float4*>(v + i);
            float4 pv = *reinterpret_cast<const float4*>(p + i);
            #define AL(L) do { float gi = gv.L * gscale; float mi = beta1 * mv.L + ob1 * gi; \
                float vi = beta2 * vv.L + ob2 * gi * gi; mv.L = mi; vv.L = vi; float pi = pv.L; \
                pv.L = pi - lr * ((mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps) + wd * pi); } while (0)
            AL(x); AL(y); AL(z); AL(w);
            #undef AL
            *reinterpret_cast<float4*>(m + i) = mv;
            *reinterpret_cast<float4*>(v + i) = vv;
            *reinterpret_cast<float4*>(p + i) = pv;
            if (bf_w != nullptr) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(pv.x, pv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(pv.z, pv.w);
                uint2 pk = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
                reinterpret_cast<uint2*>(bf_w)[i >> 2] = pk;
            }
        }
        int tail = vec_end + tid;
        if (tail < end) {
            float gi = g[tail] * gscale;
            float mi = beta1 * m[tail] + ob1 * gi, vi = beta2 * v[tail] + ob2 * gi * gi;
            m[tail] = mi; v[tail] = vi;
            float pi = p[tail];
            float pn = pi - lr * ((mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps) + wd * pi);
            p[tail] = pn;
            if (bf_w != nullptr) bf_w[tail] = __float2bfloat16_rn(pn);
        }
    } else {
        for (int i = base + tid; i < end; i += 256) {
            float gi = g[i] * gscale;
            float mi = beta1 * m[i] + ob1 * gi, vi = beta2 * v[i] + ob2 * gi * gi;
            m[i] = mi; v[i] = vi;
            float pi = p[i];
            float pn = pi - lr * ((mi * inv_bc1) / (sqrtf(vi * inv_bc2) + eps) + wd * pi);
            p[i] = pn;
            if (bf_w != nullptr) bf_w[i] = __float2bfloat16_rn(pn);
        }
    }
}

template <bool G_BF16, bool M_BF16>
__global__ void k_muon_nesterov_norm_batched_vec_ex(
    const void* const* __restrict__ g_ptrs, void* const* __restrict__ m_ptrs,
    float* __restrict__ x_all, float* __restrict__ norm_sq_arr, int n, float beta1,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm)
{
    int b = blockIdx.y;
    const void* g_raw = g_ptrs[b]; void* m_raw = m_ptrs[b]; float* x = x_all + (size_t)b * n;
    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    const float ob1 = 1.0f - beta1;
    float acc = 0.0f;
    uintptr_t g_mask = G_BF16 ? 7ULL : 15ULL;
    uintptr_t m_mask = M_BF16 ? 7ULL : 15ULL;
    if ((n & 3) == 0 && (((uintptr_t)g_raw & g_mask) == 0) && (((uintptr_t)m_raw & m_mask) == 0) && (((uintptr_t)x & 15ULL) == 0)) {
        int n4 = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(x);
        for (int i4 = blockIdx.x * blockDim.x + threadIdx.x; i4 < n4; i4 += gridDim.x * blockDim.x) {
            float4 gv, mv, xv;
            if constexpr (G_BF16) {
                uint2 u = reinterpret_cast<const uint2*>(g_raw)[i4];
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                gv = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                gv = reinterpret_cast<const float4*>(g_raw)[i4];
            }
            if constexpr (M_BF16) {
                uint2 u = reinterpret_cast<const uint2*>(m_raw)[i4];
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                mv = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                mv = reinterpret_cast<const float4*>(m_raw)[i4];
            }
            #define MN(L) do { float gi = gv.L * gscale; float mi = beta1 * mv.L + ob1 * gi; \
                mv.L = mi; float xi = beta1 * mi + ob1 * gi; xv.L = xi; acc += xi * xi; } while (0)
            MN(x); MN(y); MN(z); MN(w);
            #undef MN
            if constexpr (M_BF16) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(mv.x, mv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(mv.z, mv.w);
                reinterpret_cast<uint2*>(m_raw)[i4] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            } else {
                reinterpret_cast<float4*>(m_raw)[i4] = mv;
            }
            x4[i4] = xv;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            float gi = (G_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_raw)[i]) : reinterpret_cast<const float*>(g_raw)[i]) * gscale;
            float mp = M_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(m_raw)[i]) : reinterpret_cast<const float*>(m_raw)[i];
            float mi = beta1 * mp + ob1 * gi;
            if constexpr (M_BF16) reinterpret_cast<__nv_bfloat16*>(m_raw)[i] = __float2bfloat16_rn(mi);
            else reinterpret_cast<float*>(m_raw)[i] = mi;
            float xi = beta1 * mi + ob1 * gi; x[i] = xi; acc += xi * xi;
        }
    }
    float sum = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(&norm_sq_arr[b], sum);
}

__global__ void k_scale_to_bf16_batched_vec(
    const float* __restrict__ x_all, __nv_bfloat16* __restrict__ x_bf_all,
    const float* __restrict__ norm_sq_arr, int n)
{
    int b = blockIdx.y;
    float inv = rsqrtf(norm_sq_arr[b] + 1e-14f);
    const float* xb = x_all + (size_t)b * n;
    __nv_bfloat16* xbf = x_bf_all + (size_t)b * n;
    if ((n & 3) == 0 && (((uintptr_t)xb & 15ULL) == 0) && (((uintptr_t)xbf & 7ULL) == 0)) {
        int i4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 < (n >> 2)) {
            float4 v = reinterpret_cast<const float4*>(xb)[i4];
            __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x * inv, v.y * inv);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z * inv, v.w * inv);
            uint2 out = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            reinterpret_cast<uint2*>(xbf)[i4] = out;
        }
    } else {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) xbf[i] = __float2bfloat16_rn(xb[i] * inv);
    }
}

__global__ void k_normuon_apply_bf16_batched_vec(
    float* const* __restrict__ p_ptrs, const __nv_bfloat16* __restrict__ x_bf_all,
    float* const* __restrict__ v_ptrs, __nv_bfloat16* const* __restrict__ bf16_w_ptrs,
    int rows, int cols, float lr_eff, float beta2, float wd, float bc2)
{
    int r = blockIdx.x, b = blockIdx.y;
    if (r >= rows) return;
    size_t roff = (size_t)r * cols;
    float* p = p_ptrs[b] + roff;
    const __nv_bfloat16* x = x_bf_all + (size_t)b * rows * cols + roff;
    float* v_row = v_ptrs[b];
    __nv_bfloat16* bf_w = (bf16_w_ptrs && bf16_w_ptrs[b]) ? (bf16_w_ptrs[b] + roff) : nullptr;
    bool vec4 = ((cols & 3) == 0) && (((uintptr_t)p & 15ULL) == 0) && (((uintptr_t)x & 7ULL) == 0)
             && (bf_w == nullptr || (((uintptr_t)bf_w & 7ULL) == 0));

    float ss = 0.0f;
    if (vec4) {
        int cols4 = cols >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x);
        for (int c4 = threadIdx.x; c4 < cols4; c4 += blockDim.x) {
            uint2 u = x4[c4];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            ss += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) { float v = __bfloat162float(x[c]); ss += v * v; }
    }
    float row_ss = block_reduce_sum(ss);
    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        float vr = beta2 * v_row[r] + (1.0f - beta2) * (row_ss / (float)cols);
        v_row[r] = vr;
        s_scale = fminf(fmaxf(rsqrtf((float)cols) / sqrtf(fmaxf(vr / bc2, 1e-12f)), 0.25f), 4.0f);
    }
    __syncthreads();
    float sc = s_scale, decay = 1.0f - lr_eff * wd;
    if (vec4) {
        int cols4 = cols >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x);
        float4* p4 = reinterpret_cast<float4*>(p);
        uint2* w4 = bf_w ? reinterpret_cast<uint2*>(bf_w) : nullptr;
        for (int c4 = threadIdx.x; c4 < cols4; c4 += blockDim.x) {
            uint2 u = x4[c4];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float4 pv = p4[c4];
            pv.x = pv.x * decay - lr_eff * (f01.x * sc);
            pv.y = pv.y * decay - lr_eff * (f01.y * sc);
            pv.z = pv.z * decay - lr_eff * (f23.x * sc);
            pv.w = pv.w * decay - lr_eff * (f23.y * sc);
            p4[c4] = pv;
            if (w4) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(pv.x, pv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(pv.z, pv.w);
                w4[c4] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            }
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            float pn = p[c] * decay - lr_eff * (__bfloat162float(x[c]) * sc);
            p[c] = pn;
            if (bf_w) bf_w[c] = __float2bfloat16_rn(pn);
        }
    }
}

__global__ void k_normuon_small_rows_batched_ex(
    float* const* __restrict__ p_ptrs, const void* const* __restrict__ g_ptrs,
    void* const* __restrict__ m_ptrs, float* const* __restrict__ v_ptrs,
    __nv_bfloat16* const* __restrict__ bf16_w_ptrs,
    int rows, int cols, float lr_eff, float beta1, float beta2, float wd, float bc2,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm,
    int g_is_bf16, int m_is_bf16)
{
    int b = blockIdx.x, tid = threadIdx.x, n = rows * cols;
    float* p = p_ptrs[b]; const void* g_raw = g_ptrs[b]; void* m_raw = m_ptrs[b]; float* v_row = v_ptrs[b];
    __nv_bfloat16* bf_w = bf16_w_ptrs ? bf16_w_ptrs[b] : nullptr;
    __shared__ float s_X[8192], s_A[256], s_B[256], s_rscale[16], s_inv_n;

    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    float sq = 0.0f;
    for (int idx = tid; idx < n; idx += 256) {
        float gi = (g_is_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_raw)[idx]) : reinterpret_cast<const float*>(g_raw)[idx]) * gscale;
        float mp = m_is_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(m_raw)[idx]) : reinterpret_cast<const float*>(m_raw)[idx];
        float mi = beta1 * mp + (1.0f - beta1) * gi;
        if (m_is_bf16) reinterpret_cast<__nv_bfloat16*>(m_raw)[idx] = __float2bfloat16_rn(mi);
        else reinterpret_cast<float*>(m_raw)[idx] = mi;
        float ui = beta1 * mi + (1.0f - beta1) * gi; s_X[idx] = ui; sq += ui * ui;
    }
    float tot_sq = block_reduce_sum(sq);
    if (tid == 0) s_inv_n = 1.0f / (sqrtf(tot_sq) + 1e-7f);
    __syncthreads();
    for (int idx = tid; idx < n; idx += 256) s_X[idx] *= s_inv_n;
    __syncthreads();

    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;
    int rr = rows * rows;
    for (int it = 0; it < 5; ++it) {
        if (tid < rr) {
            int r = tid / rows, c = tid % rows; float acc = 0.0f;
            for (int k = 0; k < cols; ++k) acc += s_X[r * cols + k] * s_X[c * cols + k];
            s_A[tid] = acc;
        }
        __syncthreads();
        if (tid < rr) {
            int r = tid / rows, c = tid % rows; float a2 = 0.0f;
            for (int k = 0; k < rows; ++k) a2 += s_A[r * rows + k] * s_A[k * rows + c];
            s_B[tid] = b_c * s_A[tid] + c_c * a2;
        }
        __syncthreads();
        for (int col = tid; col < cols; col += 256) {
            float xc[16];
            for (int r = 0; r < rows; ++r) xc[r] = s_X[r * cols + col];
            for (int r = 0; r < rows; ++r) {
                float bx = 0.0f;
                for (int k = 0; k < rows; ++k) bx += s_B[r * rows + k] * xc[k];
                s_X[r * cols + col] = a_c * xc[r] + bx;
            }
        }
        __syncthreads();
    }
    if (tid < rows) {
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += s_X[tid * cols + c] * s_X[tid * cols + c];
        float vr = beta2 * v_row[tid] + (1.0f - beta2) * (acc / (float)cols);
        v_row[tid] = vr;
        s_rscale[tid] = fminf(fmaxf(rsqrtf((float)cols) / sqrtf(fmaxf(vr / bc2, 1e-12f)), 0.25f), 4.0f);
    }
    __syncthreads();
    float wd_mult = 1.0f - lr_eff * wd;
    for (int idx = tid; idx < n; idx += 256) {
        float pn = p[idx] * wd_mult - lr_eff * (s_X[idx] * s_rscale[idx / cols]);
        p[idx] = pn;
        if (bf_w) bf_w[idx] = __float2bfloat16_rn(pn);
    }
}

__global__ void k_muon_nesterov_norm_clipped_f32(
    const float* __restrict__ g, float* __restrict__ m, float* __restrict__ u,
    float* __restrict__ out_u_sq_dev, int n, float beta1,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm)
{
    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float gi = g[i] * gscale, mi = beta1 * m[i] + (1.0f - beta1) * gi;
        m[i] = mi; float ui = beta1 * mi + (1.0f - beta1) * gi; u[i] = ui; acc += ui * ui;
    }
    float bsum = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(out_u_sq_dev, bsum);
}

static inline void muon_bf16_bmm(
    cublasOperation_t opA, cublasOperation_t opB, int m, int n, int k,
    const __nv_bfloat16* A, int lda, long long sA, const __nv_bfloat16* B, int ldb, long long sB,
    __nv_bfloat16* C, int ldc, long long sC, int count)
{
    const float one = 1.0f, zero = 0.0f;
    if (count == 1) {
        cublasGemmEx(get_cublas(), opA, opB, m, n, k, &one, A, CUDA_R_16BF, lda,
                     B, CUDA_R_16BF, ldb, &zero, C, CUDA_R_16BF, ldc,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        cublasGemmStridedBatchedEx(get_cublas(), opA, opB, m, n, k, &one,
                                   A, CUDA_R_16BF, lda, sA, B, CUDA_R_16BF, ldb, sB, &zero,
                                   C, CUDA_R_16BF, ldc, sC, count,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

// =============================================================================
// RC-Muon: Rate- & Coherence-Aware Spectral Update (Zero Extra Tensor VRAM)
// =============================================================================

static float* g_rc_muon_telem_dev = nullptr;

__device__ __forceinline__ void rc_muon_clock_params(
    float raw_dtau, int rc_mode, float wd_base_lr, float aspect, float wd,
    float* out_dtau, float* out_beta1, float* out_beta2, float* out_decay)
{
    if (rc_mode == 5 || rc_mode == 6) {
        // Clamp-free continuous semigroup clock (only positive safety bound)
        float dt = fminf(fmaxf(raw_dtau, 1e-3f), 64.0f);
        float b = powf(0.95f, dt);
        float wd_step = fminf(fmaxf((wd_base_lr * aspect) * wd * dt, 0.0f), 0.5f);
        *out_dtau = dt;
        *out_beta1 = b;
        *out_beta2 = b;
        *out_decay = 1.0f - wd_step;
    } else {
        float dt = fminf(fmaxf(raw_dtau, 0.25f), 16.0f);
        *out_dtau = dt;
        *out_beta1 = fminf(fmaxf(powf(0.95f, dt), 0.65f), 0.97f);
        *out_beta2 = fminf(fmaxf(powf(0.95f, dt), 0.65f), 0.99f);
        float wd_step = fminf(fmaxf((wd_base_lr * aspect) * wd * dt, 0.0f), 0.05f);
        *out_decay = 1.0f - wd_step;
    }
}

__device__ __forceinline__ float rc_muon_eval_scale_mode(
    float nm_sq, float nmp_sq, float ng_sq, float dot_mg,
    float* v_meta, float dtau, float beta1_step, int rc_mode, float* out_bc2, float* telem_dev)
{
    float e_prev = v_meta[0];
    float tau_prev = v_meta[1];
    float tau_now = tau_prev + dtau;
    float e_now = beta1_step * e_prev + (1.0f - beta1_step) * ng_sq;
    v_meta[0] = e_now;
    v_meta[1] = tau_now;

    // Exact telescoping bias correction for time-varying dtau: 1 - beta_ref^(sum dtau_k)
    float bc = fmaxf(1.0f - powf(0.95f, tau_now), 1e-6f);
    *out_bc2 = bc;

    // Convexity-bounded Drift-to-Diffusion Coherence Ratio: rho^2 = ||M_hat||^2 / e_hat in [0, 1]
    float rho_sq = fminf(fmaxf(nm_sq / (bc * e_now + 1e-30f), 0.0f), 1.0f);
    float gamma = (1.0f - beta1_step) / (1.0f + beta1_step);
    float raw_csnr = fminf(fmaxf((rho_sq - gamma) / fmaxf(1.0f - gamma, 1e-5f), 0.0f), 1.0f);

    float denom = sqrtf(nmp_sq * ng_sq) + 1e-20f;
    float raw_cos = (nmp_sq > 0.0f && ng_sq > 0.0f) ? fminf(fmaxf(dot_mg / denom, -1.0f), 1.0f) : 0.0f;

    float warm = (rc_mode == 5 || rc_mode == 6)
        ? fmaxf(1.0f - powf(0.95f, tau_prev), 0.0f)
        : fminf(fmaxf(tau_prev * 0.25f, 0.0f), 1.0f);
    float c_snr = warm * raw_csnr;
    float cos_th = warm * raw_cos;

    float mult = 1.0f;
    if (rc_mode == 1) {
        // Mode 1: Continuous Data-Clock Only (beta1, beta2, bc, per-token WD, idle freeze), mult = 1.0
        mult = 1.0f;
    } else if (rc_mode == 2) {
        // Mode 2: Data-Clock + Classical Sqrt Rate (dtau^0.50)
        mult = sqrtf(fmaxf(dtau, 1e-3f));
    } else if (rc_mode == 3) {
        // Mode 3: Data-Clock + Fixed Quasi-Ballistic Exponent (dtau^0.74)
        mult = powf(fmaxf(dtau, 0.25f), 0.74f);
    } else if (rc_mode == 4) {
        // Mode 4: Data-Clock + SNR Exponent (dtau^(0.74 + 0.16*c_snr)), NO align_gate (exact dtau=1 degeneracy!)
        mult = powf(fmaxf(dtau, 0.25f), 0.74f + 0.16f * c_snr);
    } else if (rc_mode == 5) {
        // Mode 5: Zero-Constant Analytic RC-Muon: diffusive 0.5 -> ballistic 1.0 via natural 1 - 0.95^tau_prev ramp
        mult = powf(dtau, 0.50f + 0.50f * c_snr);
    } else if (rc_mode == 6) {
        // Mode 6: 1-Constant Analytic RC-Muon: 0.75 -> 1.00 ballistic ceiling, zero clamps/gates/offsets
        mult = powf(dtau, 0.75f + 0.25f * c_snr);
    } else {
        // Mode 0: Original Full RC-Muon (with NS5 -0.05 centered align_gate)
        float rate_mult = powf(fmaxf(dtau, 0.25f), 0.74f + 0.16f * c_snr);
        float cos_eff = cos_th + 0.05f * warm;
        float align_gate = (cos_eff >= 0.0f)
            ? (1.0f + 0.25f * cos_eff + 0.15f * c_snr)
            : (1.0f / (1.0f - 0.45f * cos_eff));
        float max_mult = fmaxf(1.45f, 1.15f * dtau);
        mult = fminf(fmaxf(rate_mult * align_gate, 0.55f), max_mult);
    }

    if (telem_dev != nullptr) {
        atomicAdd(&telem_dev[0], mult);
        atomicAdd(&telem_dev[1], c_snr);
        atomicAdd(&telem_dev[2], cos_th);
        atomicAdd(&telem_dev[3], 1.0f);
    }
    return mult;
}

__device__ __forceinline__ float rc_muon_eval_scale(
    float nm_sq, float nmp_sq, float ng_sq, float dot_mg,
    float* v_meta, float dtau, float beta1_step, float* out_bc2, float* telem_dev)
{
    return rc_muon_eval_scale_mode(nm_sq, nmp_sq, ng_sq, dot_mg, v_meta, dtau, beta1_step, 0, out_bc2, telem_dev);
}

template <bool G_BF16, bool M_BF16>
__global__ void k_rc_muon_nesterov_stats_batched_vec_ex(
    const void* const* __restrict__ g_ptrs, void* const* __restrict__ m_ptrs,
    float* __restrict__ x_all, float* __restrict__ stats_arr, int count, int n, float beta1,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm)
{
    int b = blockIdx.y;
    const void* g_raw = g_ptrs[b]; void* m_raw = m_ptrs[b]; float* x = x_all + (size_t)b * n;
    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    const float ob1 = 1.0f - beta1;
    float acc_x = 0.0f, acc_m = 0.0f, acc_mp = 0.0f, acc_g = 0.0f, acc_dot = 0.0f;
    uintptr_t g_mask = G_BF16 ? 7ULL : 15ULL;
    uintptr_t m_mask = M_BF16 ? 7ULL : 15ULL;
    if ((n & 3) == 0 && (((uintptr_t)g_raw & g_mask) == 0) && (((uintptr_t)m_raw & m_mask) == 0) && (((uintptr_t)x & 15ULL) == 0)) {
        int n4 = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(x);
        for (int i4 = blockIdx.x * blockDim.x + threadIdx.x; i4 < n4; i4 += gridDim.x * blockDim.x) {
            float4 gv, mv, xv;
            if constexpr (G_BF16) {
                uint2 u = reinterpret_cast<const uint2*>(g_raw)[i4];
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                gv = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                gv = reinterpret_cast<const float4*>(g_raw)[i4];
            }
            if constexpr (M_BF16) {
                uint2 u = reinterpret_cast<const uint2*>(m_raw)[i4];
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                mv = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                mv = reinterpret_cast<const float4*>(m_raw)[i4];
            }
            #define RCMN(L) do { \
                float gi = gv.L * gscale; \
                float mp = mv.L; \
                float mi = beta1 * mp + ob1 * gi; \
                mv.L = mi; \
                float xi = beta1 * mi + ob1 * gi; \
                xv.L = xi; \
                acc_x += xi * xi; \
                acc_m += mi * mi; \
                acc_mp += mp * mp; \
                acc_g += gi * gi; \
                acc_dot += mp * gi; \
            } while (0)
            RCMN(x); RCMN(y); RCMN(z); RCMN(w);
            #undef RCMN
            if constexpr (M_BF16) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(mv.x, mv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(mv.z, mv.w);
                reinterpret_cast<uint2*>(m_raw)[i4] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            } else {
                reinterpret_cast<float4*>(m_raw)[i4] = mv;
            }
            x4[i4] = xv;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            float gi = (G_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_raw)[i]) : reinterpret_cast<const float*>(g_raw)[i]) * gscale;
            float mp = M_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(m_raw)[i]) : reinterpret_cast<const float*>(m_raw)[i];
            float mi = beta1 * mp + ob1 * gi;
            if constexpr (M_BF16) reinterpret_cast<__nv_bfloat16*>(m_raw)[i] = __float2bfloat16_rn(mi);
            else reinterpret_cast<float*>(m_raw)[i] = mi;
            float xi = beta1 * mi + ob1 * gi; x[i] = xi;
            acc_x += xi * xi;
            acc_m += mi * mi;
            acc_mp += mp * mp;
            acc_g += gi * gi;
            acc_dot += mp * gi;
        }
    }
    __shared__ float sh[5][8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    acc_x = warp_reduce_sum(acc_x);
    acc_m = warp_reduce_sum(acc_m);
    acc_mp = warp_reduce_sum(acc_mp);
    acc_g = warp_reduce_sum(acc_g);
    acc_dot = warp_reduce_sum(acc_dot);
    if (lane == 0) {
        sh[0][wid] = acc_x;
        sh[1][wid] = acc_m;
        sh[2][wid] = acc_mp;
        sh[3][wid] = acc_g;
        sh[4][wid] = acc_dot;
    }
    __syncthreads();
    if (wid == 0) {
        float vx = (lane < nwarps) ? sh[0][lane] : 0.0f;
        float vm = (lane < nwarps) ? sh[1][lane] : 0.0f;
        float vmp = (lane < nwarps) ? sh[2][lane] : 0.0f;
        float vg = (lane < nwarps) ? sh[3][lane] : 0.0f;
        float vd = (lane < nwarps) ? sh[4][lane] : 0.0f;
        vx = warp_reduce_sum(vx);
        vm = warp_reduce_sum(vm);
        vmp = warp_reduce_sum(vmp);
        vg = warp_reduce_sum(vg);
        vd = warp_reduce_sum(vd);
        if (lane == 0) {
            atomicAdd(&stats_arr[b], vx);
            atomicAdd(&stats_arr[count + b], vm);
            atomicAdd(&stats_arr[2 * count + b], vmp);
            atomicAdd(&stats_arr[3 * count + b], vg);
            atomicAdd(&stats_arr[4 * count + b], vd);
        }
    }
}

__global__ void k_rc_muon_compute_scale(
    float* const* __restrict__ v_ptrs, const float* __restrict__ stats_arr,
    float* __restrict__ lr_out, float* __restrict__ bc2_out,
    int count, int rows, float lr_base, float dtau, float beta1_step, float* telem_dev)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    float nm_sq = stats_arr[count + b];
    float nmp_sq = stats_arr[2 * count + b];
    float ng_sq = stats_arr[3 * count + b];
    float dot_mg = stats_arr[4 * count + b];
    float bc2 = 1.0f;
    float mult = rc_muon_eval_scale(nm_sq, nmp_sq, ng_sq, dot_mg, v_ptrs[b] + rows, dtau, beta1_step, &bc2, telem_dev);
    lr_out[b] = lr_base * mult;
    bc2_out[b] = bc2;
}

__global__ void k_rc_muon_apply_bf16_batched_vec(
    float* const* __restrict__ p_ptrs, const __nv_bfloat16* __restrict__ x_bf_all,
    float* const* __restrict__ v_ptrs, __nv_bfloat16* const* __restrict__ bf16_w_ptrs,
    const float* __restrict__ lr_arr, const float* __restrict__ bc2_arr,
    int rows, int cols, float beta2, float decay)
{
    int r = blockIdx.x, b = blockIdx.y;
    if (r >= rows) return;
    size_t roff = (size_t)r * cols;
    float* p = p_ptrs[b] + roff;
    const __nv_bfloat16* x = x_bf_all + (size_t)b * rows * cols + roff;
    float* v_row = v_ptrs[b];
    __nv_bfloat16* bf_w = (bf16_w_ptrs && bf16_w_ptrs[b]) ? (bf16_w_ptrs[b] + roff) : nullptr;
    float lr_eff = lr_arr[b];
    float bc2 = bc2_arr[b];
    bool vec4 = ((cols & 3) == 0) && (((uintptr_t)p & 15ULL) == 0) && (((uintptr_t)x & 7ULL) == 0)
             && (bf_w == nullptr || (((uintptr_t)bf_w & 7ULL) == 0));

    float ss = 0.0f;
    if (vec4) {
        int cols4 = cols >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x);
        for (int c4 = threadIdx.x; c4 < cols4; c4 += blockDim.x) {
            uint2 u = x4[c4];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            ss += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) { float v = __bfloat162float(x[c]); ss += v * v; }
    }
    float row_ss = block_reduce_sum(ss);
    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        float vr = beta2 * v_row[r] + (1.0f - beta2) * (row_ss / (float)cols);
        v_row[r] = vr;
        s_scale = fminf(fmaxf(rsqrtf((float)cols) / sqrtf(fmaxf(vr / bc2, 1e-12f)), 0.25f), 4.0f);
    }
    __syncthreads();
    float sc = s_scale;
    if (vec4) {
        int cols4 = cols >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x);
        float4* p4 = reinterpret_cast<float4*>(p);
        uint2* w4 = bf_w ? reinterpret_cast<uint2*>(bf_w) : nullptr;
        for (int c4 = threadIdx.x; c4 < cols4; c4 += blockDim.x) {
            uint2 u = x4[c4];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float4 pv = p4[c4];
            pv.x = pv.x * decay - lr_eff * (f01.x * sc);
            pv.y = pv.y * decay - lr_eff * (f01.y * sc);
            pv.z = pv.z * decay - lr_eff * (f23.x * sc);
            pv.w = pv.w * decay - lr_eff * (f23.y * sc);
            p4[c4] = pv;
            if (w4) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(pv.x, pv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(pv.z, pv.w);
                w4[c4] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            }
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            float pn = p[c] * decay - lr_eff * (__bfloat162float(x[c]) * sc);
            p[c] = pn;
            if (bf_w) bf_w[c] = __float2bfloat16_rn(pn);
        }
    }
}

__global__ void k_rc_muon_small_rows_batched_ex(
    float* const* __restrict__ p_ptrs, const void* const* __restrict__ g_ptrs,
    void* const* __restrict__ m_ptrs, float* const* __restrict__ v_ptrs,
    __nv_bfloat16* const* __restrict__ bf16_w_ptrs,
    int rows, int cols, float lr_base, float beta1, float beta2, float decay, float dtau,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm,
    int g_is_bf16, int m_is_bf16, float* telem_dev)
{
    int b = blockIdx.x, tid = threadIdx.x, n = rows * cols;
    float* p = p_ptrs[b]; const void* g_raw = g_ptrs[b]; void* m_raw = m_ptrs[b]; float* v_row = v_ptrs[b];
    __nv_bfloat16* bf_w = bf16_w_ptrs ? bf16_w_ptrs[b] : nullptr;
    __shared__ float s_X[8192], s_A[256], s_B[256], s_rscale[16], s_inv_n, s_lr_eff, s_bc2;
    __shared__ float sh_red[5][8];

    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    float sq = 0.0f, acc_m = 0.0f, acc_mp = 0.0f, acc_g = 0.0f, acc_dot = 0.0f;
    for (int idx = tid; idx < n; idx += 256) {
        float gi = (g_is_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_raw)[idx]) : reinterpret_cast<const float*>(g_raw)[idx]) * gscale;
        float mp = m_is_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(m_raw)[idx]) : reinterpret_cast<const float*>(m_raw)[idx];
        float mi = beta1 * mp + (1.0f - beta1) * gi;
        if (m_is_bf16) reinterpret_cast<__nv_bfloat16*>(m_raw)[idx] = __float2bfloat16_rn(mi);
        else reinterpret_cast<float*>(m_raw)[idx] = mi;
        float ui = beta1 * mi + (1.0f - beta1) * gi;
        s_X[idx] = ui;
        sq += ui * ui;
        acc_m += mi * mi;
        acc_mp += mp * mp;
        acc_g += gi * gi;
        acc_dot += mp * gi;
    }
    int lane = tid & 31, wid = tid >> 5;
    sq = warp_reduce_sum(sq);
    acc_m = warp_reduce_sum(acc_m);
    acc_mp = warp_reduce_sum(acc_mp);
    acc_g = warp_reduce_sum(acc_g);
    acc_dot = warp_reduce_sum(acc_dot);
    if (lane == 0) {
        sh_red[0][wid] = sq;
        sh_red[1][wid] = acc_m;
        sh_red[2][wid] = acc_mp;
        sh_red[3][wid] = acc_g;
        sh_red[4][wid] = acc_dot;
    }
    __syncthreads();
    if (wid == 0) {
        float vx = (lane < 8) ? sh_red[0][lane] : 0.0f;
        float vm = (lane < 8) ? sh_red[1][lane] : 0.0f;
        float vmp = (lane < 8) ? sh_red[2][lane] : 0.0f;
        float vg = (lane < 8) ? sh_red[3][lane] : 0.0f;
        float vd = (lane < 8) ? sh_red[4][lane] : 0.0f;
        vx = warp_reduce_sum(vx);
        vm = warp_reduce_sum(vm);
        vmp = warp_reduce_sum(vmp);
        vg = warp_reduce_sum(vg);
        vd = warp_reduce_sum(vd);
        if (lane == 0) {
            s_inv_n = 1.0f / (sqrtf(vx) + 1e-7f);
            float bc2_loc = 1.0f;
            float mult = rc_muon_eval_scale(vm, vmp, vg, vd, v_row + rows, dtau, beta1, &bc2_loc, telem_dev);
            s_lr_eff = lr_base * mult;
            s_bc2 = bc2_loc;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n; idx += 256) s_X[idx] *= s_inv_n;
    __syncthreads();

    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;
    int rr = rows * rows;
    for (int it = 0; it < 5; ++it) {
        if (tid < rr) {
            int r = tid / rows, c = tid % rows; float acc = 0.0f;
            for (int k = 0; k < cols; ++k) acc += s_X[r * cols + k] * s_X[c * cols + k];
            s_A[tid] = acc;
        }
        __syncthreads();
        if (tid < rr) {
            int r = tid / rows, c = tid % rows; float a2 = 0.0f;
            for (int k = 0; k < rows; ++k) a2 += s_A[r * rows + k] * s_A[k * rows + c];
            s_B[tid] = b_c * s_A[tid] + c_c * a2;
        }
        __syncthreads();
        for (int col = tid; col < cols; col += 256) {
            float xc[16];
            for (int r = 0; r < rows; ++r) xc[r] = s_X[r * cols + col];
            for (int r = 0; r < rows; ++r) {
                float bx = 0.0f;
                for (int k = 0; k < rows; ++k) bx += s_B[r * rows + k] * xc[k];
                s_X[r * cols + col] = a_c * xc[r] + bx;
            }
        }
        __syncthreads();
    }
    if (tid < rows) {
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += s_X[tid * cols + c] * s_X[tid * cols + c];
        float vr = beta2 * v_row[tid] + (1.0f - beta2) * (acc / (float)cols);
        v_row[tid] = vr;
        s_rscale[tid] = fminf(fmaxf(rsqrtf((float)cols) / sqrtf(fmaxf(vr / s_bc2, 1e-12f)), 0.25f), 4.0f);
    }
    __syncthreads();
    float lr_eff = s_lr_eff;
    for (int idx = tid; idx < n; idx += 256) {
        float pn = p[idx] * decay - lr_eff * (s_X[idx] * s_rscale[idx / cols]);
        p[idx] = pn;
        if (bf_w) bf_w[idx] = __float2bfloat16_rn(pn);
    }
}

extern "C" {

void galois_cuda_multi_zero_f32(float* const* ptrs_host, const int* lens_host, int count) {
    if (count <= 0) return;
    MultiZeroDesc* h = static_cast<MultiZeroDesc*>(get_pinned_scratch((size_t)count * sizeof(MultiZeroDesc)));
    int vc = 0, blks = 0;
    for (int i = 0; i < count; ++i) {
        if (!ptrs_host[i] || lens_host[i] <= 0) continue;
        h[vc++] = {ptrs_host[i], lens_host[i], blks};
        blks += (lens_host[i] + MZERO_CHUNK - 1) / MZERO_CHUNK;
    }
    if (vc == 0) return;
    MultiZeroDesc* d = ensure_buf(g_mzero_dev, g_mzero_cap, (size_t)vc);
    cudaMemcpyAsync(d, h, (size_t)vc * sizeof(MultiZeroDesc), cudaMemcpyHostToDevice, 0);
    k_multi_zero_f32<<<blks, 256>>>(d, vc);
}

const float* galois_cuda_grad_norm2_dev_ptr() {
    if (!g_two_norm_sq_dev) {
        cudaMalloc(&g_two_norm_sq_dev, 2 * sizeof(float));
        cudaMemsetAsync(g_two_norm_sq_dev, 0, 2 * sizeof(float), 0);
    }
    return g_two_norm_sq_dev;
}

void galois_cuda_multi_grad_norm2_f32(
    const float* const* main_ptrs, const int* main_lens, int main_cnt,
    const float* const* aux_ptrs, const int* aux_lens, int aux_cnt, float* out_two_sq_dev)
{
    float* dst = out_two_sq_dev ? out_two_sq_dev : const_cast<float*>(galois_cuda_grad_norm2_dev_ptr());
    cudaMemsetAsync(dst, 0, 2 * sizeof(float), 0);
    int max_c = (main_cnt > 0 ? main_cnt : 0) + (aux_cnt > 0 ? aux_cnt : 0);
    if (max_c <= 0) return;
    MultiNormDesc* h = static_cast<MultiNormDesc*>(get_pinned_scratch((size_t)max_c * sizeof(MultiNormDesc)));
    int vc = 0, blks = 0;
    for (int i = 0; i < main_cnt; ++i) {
        if (!main_ptrs[i] || main_lens[i] == 0) continue;
        int is_bf16 = (main_lens[i] < 0) ? 1 : 0;
        int len = is_bf16 ? (-main_lens[i]) : main_lens[i];
        h[vc++] = {main_ptrs[i], len, blks, 0, is_bf16};
        blks += (len + MNORM_CHUNK - 1) / MNORM_CHUNK;
    }
    for (int i = 0; i < aux_cnt; ++i) {
        if (!aux_ptrs[i] || aux_lens[i] == 0) continue;
        int is_bf16 = (aux_lens[i] < 0) ? 1 : 0;
        int len = is_bf16 ? (-aux_lens[i]) : aux_lens[i];
        h[vc++] = {aux_ptrs[i], len, blks, 1, is_bf16};
        blks += (len + MNORM_CHUNK - 1) / MNORM_CHUNK;
    }
    if (vc == 0) return;
    MultiNormDesc* d = ensure_buf(g_mnorm_dev, g_mnorm_cap, (size_t)vc);
    cudaMemcpyAsync(d, h, (size_t)vc * sizeof(MultiNormDesc), cudaMemcpyHostToDevice, 0);
    k_multi_grad_norm2_f32<<<blks, 256>>>(d, vc, dst);
}

void galois_cuda_read_grad_norm2_f32(float* main_sq_out, float* aux_sq_out) {
    float h[2] = {0.0f, 0.0f};
    if (g_two_norm_sq_dev) {
        cudaMemcpy(h, g_two_norm_sq_dev, 2 * sizeof(float), cudaMemcpyDeviceToHost);
        reset_pinned_scratch();
    }
    if (main_sq_out) *main_sq_out = h[0];
    if (aux_sq_out) *aux_sq_out = h[1];
}

void galois_cuda_multi_adamw_f32(
    const AdamWDesc* descs_host, int count, const float* norm_sq_dev_ptr,
    float beta1, float beta2, float eps, float bc1, float bc2,
    float grad_scale, float max_grad_norm, float aux_weight, float aux_max_norm)
{
    if (count <= 0) return;
    ++g_wcache_epoch;
    AdamWDesc* h = static_cast<AdamWDesc*>(get_pinned_scratch((size_t)count * sizeof(AdamWDesc)));
    int vc = 0, blks = 0;
    for (int i = 0; i < count; ++i) {
        AdamWDesc d = descs_host[i];
        if (!d.p || !d.g || d.n <= 0) continue;
        if (!d.bf16_w) d.bf16_w = lookup_cached_w_bf16_buf(d.p);
        d.start_blk = blks; d._pad = 0;
        h[vc++] = d;
        blks += (d.n + MADAM_CHUNK - 1) / MADAM_CHUNK;
    }
    if (vc == 0) return;
    AdamWDesc* d = ensure_buf(g_madam_dev, g_madam_cap, (size_t)vc);
    cudaMemcpyAsync(d, h, (size_t)vc * sizeof(AdamWDesc), cudaMemcpyHostToDevice, 0);
    k_multi_adamw_f32<<<blks, 256>>>(d, vc, norm_sq_dev_ptr, beta1, beta2, eps,
                                     1.0f / bc1, 1.0f / bc2, grad_scale, max_grad_norm, aux_weight, aux_max_norm);
}

void galois_cuda_normuon_batched_clipped_ex(
    float* const* p_ptrs_host, const void* const* g_ptrs_host,
    void* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols, float lr, float beta1, float beta2, float wd, float bc2,
    const float* norm_sq_dev_ptr, float grad_scale, float max_grad_norm,
    int g_is_bf16, int m_is_bf16)
{
    if (count <= 0) return;
    const size_t max_batch_elems = 24ULL << 20; // cap sub-batch workspace at ~210 MiB (saves 2.0 GiB VRAM on 1B+ FFN stacks)
    if (g_use_fast_gemm && !(rows <= 16 && (size_t)rows * cols <= 8192) && count > 1 && (size_t)count * rows * cols > max_batch_elems) {
        int step_c = (int)(max_batch_elems / ((size_t)rows * cols));
        if (step_c < 1) step_c = 1;
        for (int off = 0; off < count; off += step_c) {
            int sub = (off + step_c <= count) ? step_c : (count - off);
            galois_cuda_normuon_batched_clipped_ex(
                p_ptrs_host + off, g_ptrs_host + off, m_ptrs_host + off, v_ptrs_host + off,
                sub, rows, cols, lr, beta1, beta2, wd, bc2, norm_sq_dev_ptr, grad_scale, max_grad_norm,
                g_is_bf16, m_is_bf16);
        }
        return;
    }
    ++g_wcache_epoch;
    int n = rows * cols;
    float lr_eff = lr * sqrtf(fmaxf(1.0f, (float)rows / (float)cols));
    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;

    if (!g_use_fast_gemm && !(rows <= 16 && n <= 8192) && !g_is_bf16 && !m_is_bf16) {
        int s = (rows <= cols) ? rows : cols;
        float* x = ensure_buf(g_muon_x, g_muon_x_cap, (size_t)n);
        float* am = ensure_buf(g_muon_a, g_muon_a_cap, (size_t)s * s);
        float* a2 = ensure_buf(g_muon_b, g_muon_b_cap, (size_t)s * s);
        float* bx = ensure_buf(g_muon_y, g_muon_y_cap, (size_t)n);
        if (!g_norm_sq_dev) cudaMalloc(&g_norm_sq_dev, sizeof(float));
        int nb = (n + 255) / 256; if (nb > 256) nb = 256;
        for (int i = 0; i < count; ++i) {
            invalidate_w_bf16(p_ptrs_host[i]);
            cudaMemsetAsync(g_norm_sq_dev, 0, sizeof(float), 0);
            k_muon_nesterov_norm_clipped_f32<<<nb, 256>>>(
                static_cast<const float*>(g_ptrs_host[i]), static_cast<float*>(m_ptrs_host[i]),
                x, g_norm_sq_dev, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
            k_scale_inplace_by_dev_sq_f32<<<(n + 255) / 256, 256>>>(x, n, g_norm_sq_dev);
            for (int it = 0; it < 5; ++it) {
                if (rows <= cols) {
                    muon_gemm_bf16(CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, x, cols, x, cols, am, rows, (size_t)n, (size_t)n);
                    muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, am, rows, am, rows, a2, rows, (size_t)s * s, (size_t)s * s);
                    k_ns_combine_b_f32<<<(rows * rows + 255) / 256, 256>>>(am, a2, a2, rows * rows, b_c, c_c);
                    muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, x, cols, a2, rows, bx, cols, (size_t)n, (size_t)s * s);
                } else {
                    muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, x, cols, x, cols, am, cols, (size_t)n, (size_t)n);
                    muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, am, cols, am, cols, a2, cols, (size_t)s * s, (size_t)s * s);
                    k_ns_combine_b_f32<<<(cols * cols + 255) / 256, 256>>>(am, a2, a2, cols * cols, b_c, c_c);
                    muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, a2, cols, x, cols, bx, cols, (size_t)s * s, (size_t)n);
                }
                k_ns_update_x_f32<<<(n + 255) / 256, 256>>>(x, bx, n, a_c);
            }
            k_normuon_apply_f32<<<rows, (cols < 256) ? 64 : 256>>>(p_ptrs_host[i], x, v_ptrs_host[i], rows, cols, lr_eff, beta2, wd, bc2);
        }
        return;
    }

    size_t p_bytes = (size_t)count * 5 * sizeof(void*), sq_bytes = (size_t)count * sizeof(float);
    char* hm = static_cast<char*>(get_pinned_scratch(p_bytes + sq_bytes));
    auto* hp = reinterpret_cast<float**>(hm);
    auto* hg = reinterpret_cast<const void**>(hm + (size_t)count * sizeof(void*));
    auto* hm_p = reinterpret_cast<void**>(hm + (size_t)count * 2 * sizeof(void*));
    auto* hv = reinterpret_cast<float**>(hm + (size_t)count * 3 * sizeof(void*));
    auto* hw = reinterpret_cast<__nv_bfloat16**>(hm + (size_t)count * 4 * sizeof(void*));
    memset(hm + p_bytes, 0, sq_bytes);
    for (int i = 0; i < count; ++i) {
        hp[i] = p_ptrs_host[i]; hg[i] = g_ptrs_host[i]; hm_p[i] = m_ptrs_host[i];
        hv[i] = v_ptrs_host[i]; hw[i] = lookup_cached_w_bf16_buf(p_ptrs_host[i]);
    }
    char* dm = ensure_buf(g_muon_meta_dev, g_muon_meta_cap, p_bytes + sq_bytes);
    cudaMemcpyAsync(dm, hm, p_bytes + sq_bytes, cudaMemcpyHostToDevice, 0);
    auto* pd = reinterpret_cast<float**>(dm);
    auto* gd = reinterpret_cast<const void**>(dm + (size_t)count * sizeof(void*));
    auto* md = reinterpret_cast<void**>(dm + (size_t)count * 2 * sizeof(void*));
    auto* vd = reinterpret_cast<float**>(dm + (size_t)count * 3 * sizeof(void*));
    auto* wd_bf = reinterpret_cast<__nv_bfloat16**>(dm + (size_t)count * 4 * sizeof(void*));
    auto* nsq = reinterpret_cast<float*>(dm + p_bytes);

    if (rows <= 16 && n <= 8192) {
        k_normuon_small_rows_batched_ex<<<count, 256>>>(
            pd, gd, md, vd, wd_bf, rows, cols, lr_eff, beta1, beta2, wd, bc2,
            norm_sq_dev_ptr, grad_scale, max_grad_norm, g_is_bf16, m_is_bf16);
        return;
    }

    int s = (rows <= cols) ? rows : cols;
    size_t tot_n = (size_t)count * n, tot_s2 = (size_t)count * s * s;
    float* x_all = ensure_buf(g_muon_x, g_muon_x_cap, tot_n);
    int n_units = ((n & 3) == 0) ? (n >> 2) : n;
    int nb = (n_units + 255) / 256; if (nb < 1) nb = 1; if (nb > 64) nb = 64;
    if (g_is_bf16) {
        if (m_is_bf16) k_muon_nesterov_norm_batched_vec_ex<true, true><<<dim3(nb, count), 256>>>(gd, md, x_all, nsq, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
        else           k_muon_nesterov_norm_batched_vec_ex<true, false><<<dim3(nb, count), 256>>>(gd, md, x_all, nsq, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
    } else {
        if (m_is_bf16) k_muon_nesterov_norm_batched_vec_ex<false, true><<<dim3(nb, count), 256>>>(gd, md, x_all, nsq, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
        else           k_muon_nesterov_norm_batched_vec_ex<false, false><<<dim3(nb, count), 256>>>(gd, md, x_all, nsq, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
    }

    __nv_bfloat16* x_bf  = ensure_buf(g_muon_xbf,  g_muon_xbf_cap,  tot_n);
    __nv_bfloat16* a_bf  = ensure_buf(g_muon_abf,  g_muon_abf_cap,  tot_s2);
    __nv_bfloat16* a2_bf = ensure_buf(g_muon_b_bf, g_muon_b_bf_cap, tot_s2);
    __nv_bfloat16* bx_bf = ensure_buf(g_muon_ybf,  g_muon_ybf_cap,  tot_n);
    k_scale_to_bf16_batched_vec<<<dim3((n_units + 255) / 256, count), 256>>>(x_all, x_bf, nsq, n);

    long long sx = (long long)n, sa = (long long)s * s;
    for (int it = 0; it < 5; ++it) {
        if (rows <= cols) {
            muon_bf16_bmm(CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, x_bf, cols, sx, x_bf, cols, sx, a_bf, rows, sa, count);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, a_bf, rows, sa, a_bf, rows, sa, a2_bf, rows, sa, count);
            launch_ns_combine_b_bf16(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, x_bf, cols, sx, a2_bf, rows, sa, bx_bf, cols, sx, count);
        } else {
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, x_bf, cols, sx, x_bf, cols, sx, a_bf, cols, sa, count);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, a_bf, cols, sa, a_bf, cols, sa, a2_bf, cols, sa, count);
            launch_ns_combine_b_bf16(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, a2_bf, cols, sa, x_bf, cols, sx, bx_bf, cols, sx, count);
        }
        launch_ns_update_x_bf16(x_bf, bx_bf, (int)tot_n, a_c);
    }
    k_normuon_apply_bf16_batched_vec<<<dim3(rows, count), (cols < 256) ? 64 : 256>>>(
        pd, x_bf, vd, wd_bf, rows, cols, lr_eff, beta2, wd, bc2);
}

void galois_cuda_normuon_batched_clipped_f32(
    float* const* p_ptrs_host, const float* const* g_ptrs_host,
    float* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols, float lr, float beta1, float beta2, float wd, float bc2,
    const float* norm_sq_dev_ptr, float grad_scale, float max_grad_norm)
{
    galois_cuda_normuon_batched_clipped_ex(
        p_ptrs_host, reinterpret_cast<const void* const*>(g_ptrs_host),
        reinterpret_cast<void* const*>(m_ptrs_host), v_ptrs_host,
        count, rows, cols, lr, beta1, beta2, wd, bc2, norm_sq_dev_ptr, grad_scale, max_grad_norm, 0, 0);
}

void galois_cuda_normuon_batched_f32(
    float* const* p_ptrs_host, const float* const* g_ptrs_host,
    float* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols,
    float lr, float beta1, float beta2, float wd, float bc2, float gscale)
{
    galois_cuda_normuon_batched_clipped_f32(
        p_ptrs_host, g_ptrs_host, m_ptrs_host, v_ptrs_host,
        count, rows, cols, lr, beta1, beta2, wd, bc2, nullptr, gscale, 0.0f);
}

void galois_cuda_rc_muon_reset_telemetry() {
    if (!g_rc_muon_telem_dev) cudaMalloc(&g_rc_muon_telem_dev, 4 * sizeof(float));
    cudaMemsetAsync(g_rc_muon_telem_dev, 0, 4 * sizeof(float), 0);
}

void galois_cuda_rc_muon_read_telemetry(float* out_mult, float* out_csnr, float* out_cos) {
    float h[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    if (g_rc_muon_telem_dev) {
        cudaMemcpy(h, g_rc_muon_telem_dev, 4 * sizeof(float), cudaMemcpyDeviceToHost);
    }
    float c = fmaxf(h[3], 1.0f);
    if (out_mult) *out_mult = (h[3] > 0.0f) ? (h[0] / c) : 1.0f;
    if (out_csnr) *out_csnr = (h[3] > 0.0f) ? (h[1] / c) : 0.0f;
    if (out_cos)  *out_cos  = (h[3] > 0.0f) ? (h[2] / c) : 0.0f;
}

void galois_cuda_rc_muon_batched_clipped_ex(
    float* const* p_ptrs_host, const void* const* g_ptrs_host,
    void* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols, float lr, float wd_base_lr, float wd, float dtau,
    const float* norm_sq_dev_ptr, float grad_scale, float max_grad_norm,
    int g_is_bf16, int m_is_bf16)
{
    if (count <= 0) return;
    if (!g_rc_muon_telem_dev) {
        cudaMalloc(&g_rc_muon_telem_dev, 4 * sizeof(float));
        cudaMemsetAsync(g_rc_muon_telem_dev, 0, 4 * sizeof(float), 0);
    }
    const size_t max_batch_elems = 24ULL << 20;
    if (!(rows <= 16 && (size_t)rows * cols <= 8192) && count > 1 && (size_t)count * rows * cols > max_batch_elems) {
        int step_c = (int)(max_batch_elems / ((size_t)rows * cols));
        if (step_c < 1) step_c = 1;
        for (int off = 0; off < count; off += step_c) {
            int sub = (off + step_c <= count) ? step_c : (count - off);
            galois_cuda_rc_muon_batched_clipped_ex(
                p_ptrs_host + off, g_ptrs_host + off, m_ptrs_host + off, v_ptrs_host + off,
                sub, rows, cols, lr, wd_base_lr, wd, dtau, norm_sq_dev_ptr, grad_scale, max_grad_norm,
                g_is_bf16, m_is_bf16);
        }
        return;
    }

    ++g_wcache_epoch;
    int n = rows * cols;
    float aspect = sqrtf(fmaxf(1.0f, (float)rows / (float)cols));
    float lr_base = lr * aspect;
    float dtau_clamped = fminf(fmaxf(dtau, 0.25f), 16.0f);
    // Token-clock continuous-time momentum & row-variance half-life
    float beta1 = fminf(fmaxf(powf(0.95f, dtau_clamped), 0.65f), 0.97f);
    float beta2 = fminf(fmaxf(powf(0.95f, dtau_clamped), 0.65f), 0.99f);
    // Decoupled data-clock weight decay (strictly invariant per MB of training data)
    float wd_step = fminf(fmaxf((wd_base_lr * aspect) * wd * dtau_clamped, 0.0f), 0.05f);
    float decay = 1.0f - wd_step;
    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;

    size_t p_bytes = (size_t)count * 5 * sizeof(void*);
    size_t sq_bytes = (size_t)count * 7 * sizeof(float);
    char* hm = static_cast<char*>(get_pinned_scratch(p_bytes + sq_bytes));
    auto* hp = reinterpret_cast<float**>(hm);
    auto* hg = reinterpret_cast<const void**>(hm + (size_t)count * sizeof(void*));
    auto* hm_p = reinterpret_cast<void**>(hm + (size_t)count * 2 * sizeof(void*));
    auto* hv = reinterpret_cast<float**>(hm + (size_t)count * 3 * sizeof(void*));
    auto* hw = reinterpret_cast<__nv_bfloat16**>(hm + (size_t)count * 4 * sizeof(void*));
    memset(hm + p_bytes, 0, sq_bytes);
    for (int i = 0; i < count; ++i) {
        hp[i] = p_ptrs_host[i]; hg[i] = g_ptrs_host[i]; hm_p[i] = m_ptrs_host[i];
        hv[i] = v_ptrs_host[i]; hw[i] = lookup_cached_w_bf16_buf(p_ptrs_host[i]);
    }
    char* dm = ensure_buf(g_muon_meta_dev, g_muon_meta_cap, p_bytes + sq_bytes);
    cudaMemcpyAsync(dm, hm, p_bytes + sq_bytes, cudaMemcpyHostToDevice, 0);
    auto* pd = reinterpret_cast<float**>(dm);
    auto* gd = reinterpret_cast<const void**>(dm + (size_t)count * sizeof(void*));
    auto* md = reinterpret_cast<void**>(dm + (size_t)count * 2 * sizeof(void*));
    auto* vd = reinterpret_cast<float**>(dm + (size_t)count * 3 * sizeof(void*));
    auto* wd_bf = reinterpret_cast<__nv_bfloat16**>(dm + (size_t)count * 4 * sizeof(void*));
    auto* stats = reinterpret_cast<float*>(dm + p_bytes);
    float* lr_arr = stats + 5 * count;
    float* bc2_arr = stats + 6 * count;

    if (rows <= 16 && n <= 8192) {
        k_rc_muon_small_rows_batched_ex<<<count, 256>>>(
            pd, gd, md, vd, wd_bf, rows, cols, lr_base, beta1, beta2, decay, dtau_clamped,
            norm_sq_dev_ptr, grad_scale, max_grad_norm, g_is_bf16, m_is_bf16, g_rc_muon_telem_dev);
        return;
    }

    int s = (rows <= cols) ? rows : cols;
    size_t tot_n = (size_t)count * n, tot_s2 = (size_t)count * s * s;
    float* x_all = ensure_buf(g_muon_x, g_muon_x_cap, tot_n);
    int n_units = ((n & 3) == 0) ? (n >> 2) : n;
    int nb = (n_units + 255) / 256; if (nb < 1) nb = 1; if (nb > 64) nb = 64;
    if (g_is_bf16) {
        if (m_is_bf16) k_rc_muon_nesterov_stats_batched_vec_ex<true, true><<<dim3(nb, count), 256>>>(gd, md, x_all, stats, count, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
        else           k_rc_muon_nesterov_stats_batched_vec_ex<true, false><<<dim3(nb, count), 256>>>(gd, md, x_all, stats, count, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
    } else {
        if (m_is_bf16) k_rc_muon_nesterov_stats_batched_vec_ex<false, true><<<dim3(nb, count), 256>>>(gd, md, x_all, stats, count, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
        else           k_rc_muon_nesterov_stats_batched_vec_ex<false, false><<<dim3(nb, count), 256>>>(gd, md, x_all, stats, count, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
    }

    k_rc_muon_compute_scale<<<(count + 63) / 64, 64>>>(
        vd, stats, lr_arr, bc2_arr, count, rows, lr_base, dtau_clamped, beta1, g_rc_muon_telem_dev);

    __nv_bfloat16* x_bf  = ensure_buf(g_muon_xbf,  g_muon_xbf_cap,  tot_n);
    __nv_bfloat16* a_bf  = ensure_buf(g_muon_abf,  g_muon_abf_cap,  tot_s2);
    __nv_bfloat16* a2_bf = ensure_buf(g_muon_b_bf, g_muon_b_bf_cap, tot_s2);
    __nv_bfloat16* bx_bf = ensure_buf(g_muon_ybf,  g_muon_ybf_cap,  tot_n);
    k_scale_to_bf16_batched_vec<<<dim3((n_units + 255) / 256, count), 256>>>(x_all, x_bf, stats, n);

    long long sx = (long long)n, sa = (long long)s * s;
    for (int it = 0; it < 5; ++it) {
        if (rows <= cols) {
            muon_bf16_bmm(CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, x_bf, cols, sx, x_bf, cols, sx, a_bf, rows, sa, count);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, a_bf, rows, sa, a_bf, rows, sa, a2_bf, rows, sa, count);
            launch_ns_combine_b_bf16(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, x_bf, cols, sx, a2_bf, rows, sa, bx_bf, cols, sx, count);
        } else {
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, x_bf, cols, sx, x_bf, cols, sx, a_bf, cols, sa, count);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, a_bf, cols, sa, a_bf, cols, sa, a2_bf, cols, sa, count);
            launch_ns_combine_b_bf16(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, a2_bf, cols, sa, x_bf, cols, sx, bx_bf, cols, sx, count);
        }
        launch_ns_update_x_bf16(x_bf, bx_bf, (int)tot_n, a_c);
    }
    k_rc_muon_apply_bf16_batched_vec<<<dim3(rows, count), (cols < 256) ? 64 : 256>>>(
        pd, x_bf, vd, wd_bf, lr_arr, bc2_arr, rows, cols, beta2, decay);
}

} // extern "C"
