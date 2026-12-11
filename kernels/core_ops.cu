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

__global__ void k_ns_update_x_bf16(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bx, int n, float a_coef) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = __float2bfloat16_rn(a_coef * __bfloat162float(x[i]) + __bfloat162float(bx[i]));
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


extern "C" {

void galois_cuda_embed_fwd_f32(const float* table, const int* tokens_host, float* out, int n_tokens, int dim) {
    int* d_tok = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)n_tokens);
    cudaMemcpyAsync(d_tok, tokens_host, (size_t)n_tokens * sizeof(int), cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_tokens * dim;
    k_embed_fwd_f32<<<(int)((total + 255) / 256), 256>>>(table, d_tok, out, n_tokens, dim);
}

void galois_cuda_embed_bwd_f32(const float* dout, const int* tokens_host, float* dtable, int n_tokens, int dim) {
    int* d_tok = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)n_tokens);
    cudaMemcpyAsync(d_tok, tokens_host, (size_t)n_tokens * sizeof(int), cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_tokens * dim;
    k_embed_bwd_f32<<<(int)((total + 255) / 256), 256>>>(dout, d_tok, dtable, n_tokens, dim);
}


void galois_cuda_linear_f32(const float* A, const float* B, float* C, int M, int K, int N) {
    const float alpha = 1.0f, beta = 0.0f;
    if (g_use_fast_gemm && (size_t)M * (size_t)K * (size_t)N >= 4000000ULL) {
        __nv_bfloat16* bf_b = get_or_cast_w_bf16(B, (size_t)N * K);
        __nv_bfloat16* bf_a = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * K);
        cast_f32_to_bf16(A, bf_a, (size_t)M * K);
        cublasGemmEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     bf_b, CUDA_R_16BF, K, bf_a, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        cublasSgemm(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, K, A, K, &beta, C, N);
    }
}

void galois_cuda_linear_bwd_f32(const float* dy, const float* x, const float* w, float* dx, float* dw, int M, int K, int N) {
    const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    if (g_use_fast_gemm && (size_t)M * (size_t)K * (size_t)N >= 4000000ULL) {
        __nv_bfloat16* bf_dy = ensure_buf(g_bf16_b, g_bf16_b_cap, (size_t)M * N);
        cast_f32_to_bf16(dy, bf_dy, (size_t)M * N);

        __nv_bfloat16* bf_w = get_or_cast_w_bf16(w, (size_t)N * K);
        cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha,
                     bf_w, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &beta0,
                     dx, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        __nv_bfloat16* bf_x = ensure_buf(g_bf16_a, g_bf16_a_cap, (size_t)M * K);
        cast_f32_to_bf16(x, bf_x, (size_t)M * K);
        cublasGemmEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha,
                     bf_x, CUDA_R_16BF, K, bf_dy, CUDA_R_16BF, N, &beta1,
                     dw, CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, w, K, dy, N, &beta0, dx, K);
        cublasSgemm(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha, x, K, dy, N, &beta1, dw, K);
    }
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
        bf_w = ensure_buf(g_bf16_w, g_bf16_w_cap, (size_t)vocab * dim);
        if (!g_bf16_w_valid || g_bf16_w_src != w_emb) {
            cast_f32_to_bf16(w_emb, bf_w, (size_t)vocab * dim);
            g_bf16_w_src = w_emb;
            g_bf16_w_valid = 1;
        }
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
    if (n_idx <= 0) return;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)n_idx);
    cudaMemcpyAsync(d_idx, indices_host, (size_t)n_idx * sizeof(int), cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_idx * dim;
    k_gather_rows_f32<<<(int)((total + 255) / 256), 256>>>(src, d_idx, dst, n_idx, dim);
}

void galois_cuda_scatter_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim) {
    if (n_idx <= 0) return;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)n_idx);
    cudaMemcpyAsync(d_idx, indices_host, (size_t)n_idx * sizeof(int), cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)n_idx * dim;
    k_scatter_rows_f32<<<(int)((total + 255) / 256), 256>>>(src, d_idx, dst, n_idx, dim);
}

void galois_cuda_scatter_add_rows_f32(const float* src, const int* indices_host, float* dst, int n_idx, int dim) {
    if (n_idx <= 0) return;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)n_idx);
    cudaMemcpyAsync(d_idx, indices_host, (size_t)n_idx * sizeof(int), cudaMemcpyHostToDevice, 0);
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

static float*   g_muon_norm_sq_arr = nullptr; static size_t g_muon_norm_sq_arr_cap = 0;
static float**  g_muon_p_ptrs_dev  = nullptr; static size_t g_muon_p_ptrs_cap = 0;
static float**  g_muon_g_ptrs_dev  = nullptr; static size_t g_muon_g_ptrs_cap = 0;
static float**  g_muon_m_ptrs_dev  = nullptr; static size_t g_muon_m_ptrs_cap = 0;
static float**  g_muon_v_ptrs_dev  = nullptr; static size_t g_muon_v_ptrs_cap = 0;

__global__ void k_muon_nesterov_norm_batched_f32(
    float* const* __restrict__ g_ptrs, float* const* __restrict__ m_ptrs,
    float* __restrict__ x_all, float* __restrict__ norm_sq_arr,
    int n, float beta1, float gscale)
{
    int b = blockIdx.y;
    const float* g = g_ptrs[b];
    float* m = m_ptrs[b];
    float* x = x_all + (size_t)b * n;
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float gi = g[i] * gscale;
        float mi = beta1 * m[i] + (1.0f - beta1) * gi;
        m[i] = mi;
        float xi = beta1 * mi + (1.0f - beta1) * gi;
        x[i] = xi;
        acc += xi * xi;
    }
    float sum = block_reduce_sum(acc);
    if (threadIdx.x == 0) atomicAdd(&norm_sq_arr[b], sum);
}

__global__ void k_scale_to_bf16_batched(
    const float* __restrict__ x_all, __nv_bfloat16* __restrict__ x_bf_all,
    const float* __restrict__ norm_sq_arr, int n)
{
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float inv = rsqrtf(norm_sq_arr[b] + 1e-14f);
        size_t idx = (size_t)b * n + i;
        x_bf_all[idx] = __float2bfloat16_rn(x_all[idx] * inv);
    }
}

__global__ void k_normuon_apply_bf16_batched(
    float* const* __restrict__ p_ptrs, const __nv_bfloat16* __restrict__ x_bf_all,
    float* const* __restrict__ v_ptrs, int rows, int cols,
    float lr_eff, float beta2, float wd, float bc2)
{
    int r = blockIdx.x;
    int b = blockIdx.y;
    if (r >= rows) return;
    int n = rows * cols;
    float* p = p_ptrs[b] + (size_t)r * cols;
    const __nv_bfloat16* x = x_bf_all + (size_t)b * n + (size_t)r * cols;
    float* v_row = v_ptrs[b];

    float ss = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __bfloat162float(x[c]);
        ss += v * v;
    }
    float row_ss = block_reduce_sum(ss);
    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        float mean_sq = row_ss / (float)cols;
        float vr = beta2 * v_row[r] + (1.0f - beta2) * mean_sq;
        v_row[r] = vr;
        float rms_after = sqrtf(fmaxf(vr / bc2, 1e-12f));
        float target_rms = rsqrtf((float)cols);
        s_scale = fminf(fmaxf(target_rms / rms_after, 0.25f), 4.0f);
    }
    __syncthreads();
    float sc = s_scale;
    float decay = 1.0f - lr_eff * wd;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float upd = __bfloat162float(x[c]) * sc;
        p[c] = p[c] * decay - lr_eff * upd;
    }
}

void galois_cuda_normuon_batched_f32(
    float* const* p_ptrs_host, const float* const* g_ptrs_host,
    float* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols,
    float lr, float beta1, float beta2, float wd, float bc2, float gscale)
{
    if (count <= 0) return;
    if (!g_use_fast_gemm || count == 1 || (rows <= 16 && rows * cols <= 8192)) {
        for (int i = 0; i < count; ++i) {
            galois_cuda_normuon_f32(p_ptrs_host[i], g_ptrs_host[i], m_ptrs_host[i], v_ptrs_host[i],
                                    rows, cols, lr, beta1, beta2, wd, bc2, gscale);
        }
        return;
    }
    for (int i = 0; i < count; ++i) invalidate_w_bf16(p_ptrs_host[i]);

    int n = rows * cols;
    size_t tot_n = (size_t)count * n;
    int s = (rows <= cols) ? rows : cols;
    size_t tot_s2 = (size_t)count * s * s;
    float aspect = sqrtf(fmaxf(1.0f, (float)rows / (float)cols));
    float lr_eff = lr * aspect;

    float** p_dev = ensure_buf(g_muon_p_ptrs_dev, g_muon_p_ptrs_cap, (size_t)count);
    float** g_dev = ensure_buf(g_muon_g_ptrs_dev, g_muon_g_ptrs_cap, (size_t)count);
    float** m_dev = ensure_buf(g_muon_m_ptrs_dev, g_muon_m_ptrs_cap, (size_t)count);
    float** v_dev = ensure_buf(g_muon_v_ptrs_dev, g_muon_v_ptrs_cap, (size_t)count);
    cudaMemcpyAsync(p_dev, p_ptrs_host, (size_t)count * sizeof(float*), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(g_dev, g_ptrs_host, (size_t)count * sizeof(float*), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(m_dev, m_ptrs_host, (size_t)count * sizeof(float*), cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(v_dev, v_ptrs_host, (size_t)count * sizeof(float*), cudaMemcpyHostToDevice, 0);

    float* norm_sq = ensure_buf(g_muon_norm_sq_arr, g_muon_norm_sq_arr_cap, (size_t)count);
    cudaMemsetAsync(norm_sq, 0, (size_t)count * sizeof(float), 0);

    float* x_all = ensure_buf(g_muon_x, g_muon_x_cap, tot_n);
    int nb = (n + 255) / 256;
    if (nb > 64) nb = 64;
    k_muon_nesterov_norm_batched_f32<<<dim3(nb, count), 256>>>(g_dev, m_dev, x_all, norm_sq, n, beta1, gscale);

    __nv_bfloat16* x_bf  = ensure_buf(g_muon_xbf,  g_muon_xbf_cap,  tot_n);
    __nv_bfloat16* a_bf  = ensure_buf(g_muon_abf,  g_muon_abf_cap,  tot_s2);
    __nv_bfloat16* a2_bf = ensure_buf(g_muon_b_bf, g_muon_b_bf_cap, tot_s2);
    __nv_bfloat16* bx_bf = ensure_buf(g_muon_ybf,  g_muon_ybf_cap,  tot_n);

    k_scale_to_bf16_batched<<<dim3((n + 255) / 256, count), 256>>>(x_all, x_bf, norm_sq, n);

    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;
    const float one = 1.0f, zero = 0.0f;
    long long stride_x = (long long)n;
    long long stride_a = (long long)s * s;

    for (int it = 0; it < 5; ++it) {
        if (rows <= cols) {
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, &one,
                                       x_bf, CUDA_R_16BF, cols, stride_x,
                                       x_bf, CUDA_R_16BF, cols, stride_x, &zero,
                                       a_bf, CUDA_R_16BF, rows, stride_a, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, &one,
                                       a_bf, CUDA_R_16BF, rows, stride_a,
                                       a_bf, CUDA_R_16BF, rows, stride_a, &zero,
                                       a2_bf, CUDA_R_16BF, rows, stride_a, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            k_ns_combine_b_bf16<<<(int)((tot_s2 + 255) / 256), 256>>>(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, &one,
                                       x_bf, CUDA_R_16BF, cols, stride_x,
                                       a2_bf, CUDA_R_16BF, rows, stride_a, &zero,
                                       bx_bf, CUDA_R_16BF, cols, stride_x, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, &one,
                                       x_bf, CUDA_R_16BF, cols, stride_x,
                                       x_bf, CUDA_R_16BF, cols, stride_x, &zero,
                                       a_bf, CUDA_R_16BF, cols, stride_a, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, &one,
                                       a_bf, CUDA_R_16BF, cols, stride_a,
                                       a_bf, CUDA_R_16BF, cols, stride_a, &zero,
                                       a2_bf, CUDA_R_16BF, cols, stride_a, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            k_ns_combine_b_bf16<<<(int)((tot_s2 + 255) / 256), 256>>>(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, &one,
                                       a2_bf, CUDA_R_16BF, cols, stride_a,
                                       x_bf, CUDA_R_16BF, cols, stride_x, &zero,
                                       bx_bf, CUDA_R_16BF, cols, stride_x, count,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        k_ns_update_x_bf16<<<(int)((tot_n + 255) / 256), 256>>>(x_bf, bx_bf, (int)tot_n, a_c);
    }

    k_normuon_apply_bf16_batched<<<dim3(rows, count), (cols < 256) ? 64 : 256>>>(
        p_dev, x_bf, v_dev, rows, cols, lr_eff, beta2, wd, bc2);
}


} // extern "C"
