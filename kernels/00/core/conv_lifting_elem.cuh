#pragma once
#include "00/common.cuh"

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
