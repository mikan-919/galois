#pragma once
#include "00/common.cuh"

extern "C" {
// =============================================================================
// 6. QAKS (Query-Aligned Key Shift) for Tri-Delta TPR (hd=16)
//    k_tilde[t] = L2Norm(cos(theta_h) * k[t] + sin(theta_h) * q[t-1]), t >= 1
//    k_tilde[0] = k[0]
//    theta_h = (pi/2) * sigmoid(theta_raw[h]) in (0, pi/2)
// =============================================================================

__global__ void qaks_shift_fwd_kernel(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ theta_raw,
    float* __restrict__ k_out,
    float* __restrict__ inv_norm,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int h = idx % H;
    int bt = idx / H;
    int t = bt % T;
    int base = idx * 16;

    if (t == 0) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            k_out[base + i] = k[base + i];
        }
        inv_norm[idx] = 1.0f;
        return;
    }

    float raw = theta_raw[h];
    float sig = 1.0f / (1.0f + expf(-raw));
    float theta = 1.5707963267948966f * sig;
    float c = cosf(theta);
    float s = sinf(theta);

    int prev_base = (idx - H) * 16;
    float u[16];
    float n2 = 1e-12f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float ui = c * k[base + i] + s * q[prev_base + i];
        u[i] = ui;
        n2 += ui * ui;
    }
    float inv = 1.0f / sqrtf(n2);
    inv_norm[idx] = inv;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        k_out[base + i] = u[i] * inv;
    }
}

__global__ void qaks_shift_bwd_kernel(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ k_out,
    const float* __restrict__ inv_norm,
    const float* __restrict__ theta_raw,
    const float* __restrict__ dk_out,
    float* __restrict__ dk,
    float* __restrict__ dq_accum,
    float* __restrict__ dtheta_raw,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int h = idx % H;
    int bt = idx / H;
    int t = bt % T;
    int base = idx * 16;

    if (t == 0) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dk[base + i] = dk_out[base + i];
        }
        return;
    }

    float raw = theta_raw[h];
    float sig = 1.0f / (1.0f + expf(-raw));
    float theta = 1.5707963267948966f * sig;
    float c = cosf(theta);
    float s = sinf(theta);
    float inv = inv_norm[idx];
    int prev_base = (idx - H) * 16;

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        dot += dk_out[base + i] * k_out[base + i];
    }

    float dtheta = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float dui = inv * (dk_out[base + i] - dot * k_out[base + i]);
        dk[base + i] = c * dui;
        // Each (b, t-1, h) is written by at most one thread (b, t, h) -> race-free accumulation
        dq_accum[prev_base + i] += s * dui;
        dtheta += dui * (-s * k[base + i] + c * q[prev_base + i]);
    }

    float dtheta_raw_val = dtheta * 1.5707963267948966f * sig * (1.0f - sig);
    atomicAdd(&dtheta_raw[h], dtheta_raw_val);
}

void galois_cuda_qaks_shift_fwd_f32(
    const float* k, const float* q, const float* theta_raw,
    float* k_out, float* inv_norm, int B, int T, int H
) {
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    qaks_shift_fwd_kernel<<<blocks, threads>>>(k, q, theta_raw, k_out, inv_norm, B, T, H);
}

void galois_cuda_qaks_shift_bwd_f32(
    const float* k, const float* q, const float* k_out, const float* inv_norm,
    const float* theta_raw, const float* dk_out,
    float* dk, float* dq_accum, float* dtheta_raw, int B, int T, int H
) {
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    qaks_shift_bwd_kernel<<<blocks, threads>>>(
        k, q, k_out, inv_norm, theta_raw, dk_out, dk, dq_accum, dtheta_raw, B, T, H
    );
}

// =============================================================================
// 7. Dynamic SwiGLU QAKS for Tri-Delta TPR (hd=16)
//    g = gv[bt, h, 0], v = gv[bt, h, 1]
//    z = SiLU(g) * (1.0 + v), theta = (pi/2) * tanh(z) in (-pi/2, pi/2)
//    k_tilde[t] = L2Norm(cos(theta) * k[t] + sin(theta) * q[t-1]), t >= 1
//    k_tilde[0] = k[0]
// =============================================================================

__global__ void qaks_swiglu_fwd_kernel(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ gv,
    const float* __restrict__ base_theta,
    float* __restrict__ k_out,
    float* __restrict__ inv_norm,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int bt = idx / H;
    int h = idx - bt * H;
    int t = bt % T;
    int base = idx * 16;

    if (t == 0) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            k_out[base + i] = k[base + i];
        }
        inv_norm[idx] = 1.0f;
        return;
    }

    float g = gv[idx * 2];
    float v = gv[idx * 2 + 1];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float b_val = (base_theta != nullptr) ? base_theta[h] : 0.0f;
    float z = b_val + silu * (1.0f + v);
    float th_t = tanhf(z);
    float theta = 1.5707963267948966f * th_t;
    float c = cosf(theta);
    float s = sinf(theta);

    int prev_base = (idx - H) * 16;
    float u[16];
    float n2 = 1e-12f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float ui = c * k[base + i] + s * q[prev_base + i];
        u[i] = ui;
        n2 += ui * ui;
    }
    float inv = 1.0f / sqrtf(n2);
    inv_norm[idx] = inv;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        k_out[base + i] = u[i] * inv;
    }
}

__global__ void qaks_swiglu_bwd_kernel(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ k_out,
    const float* __restrict__ inv_norm,
    const float* __restrict__ gv,
    const float* __restrict__ base_theta,
    const float* __restrict__ dk_out,
    float* __restrict__ dk,
    float* __restrict__ dq_accum,
    float* __restrict__ dgv,
    float* __restrict__ dbase_accum,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int bt = idx / H;
    int h = idx - bt * H;
    int t = bt % T;
    int base = idx * 16;

    if (t == 0) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dk[base + i] = dk_out[base + i];
        }
        dgv[idx * 2] = 0.0f;
        dgv[idx * 2 + 1] = 0.0f;
        return;
    }

    float g = gv[idx * 2];
    float v = gv[idx * 2 + 1];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float dsilu_dg = sig * (1.0f + g * (1.0f - sig));
    float vp = 1.0f + v;
    float b_val = (base_theta != nullptr) ? base_theta[h] : 0.0f;
    float z = b_val + silu * vp;
    float th_t = tanhf(z);
    float theta = 1.5707963267948966f * th_t;
    float c = cosf(theta);
    float s = sinf(theta);
    float inv = inv_norm[idx];
    int prev_base = (idx - H) * 16;

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        dot += dk_out[base + i] * k_out[base + i];
    }

    float dtheta = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float dui = inv * (dk_out[base + i] - dot * k_out[base + i]);
        dk[base + i] = c * dui;
        dq_accum[prev_base + i] += s * dui;
        dtheta += dui * (-s * k[base + i] + c * q[prev_base + i]);
    }

    float dz = dtheta * 1.5707963267948966f * (1.0f - th_t * th_t);
    dgv[idx * 2] = dz * dsilu_dg * vp;
    dgv[idx * 2 + 1] = dz * silu;
    if (dbase_accum != nullptr) {
        atomicAdd(&dbase_accum[h], dz);
    }
}

void galois_cuda_qaks_swiglu_fwd_f32(
    const float* k, const float* q, const float* gv, const float* base_theta,
    float* k_out, float* inv_norm, int B, int T, int H
) {
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    qaks_swiglu_fwd_kernel<<<blocks, threads>>>(k, q, gv, base_theta, k_out, inv_norm, B, T, H);
}

void galois_cuda_qaks_swiglu_bwd_f32(
    const float* k, const float* q, const float* k_out, const float* inv_norm,
    const float* gv, const float* base_theta, const float* dk_out,
    float* dk, float* dq_accum, float* dgv, float* dbase_accum, int B, int T, int H
) {
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    qaks_swiglu_bwd_kernel<<<blocks, threads>>>(
        k, q, k_out, inv_norm, gv, base_theta, dk_out, dk, dq_accum, dgv, dbase_accum, B, T, H
    );
}

// =============================================================================
// 8. QAKS (Static & Dynamic SwiGLU) for DeltaStream 2D Gated DeltaNet (hd=64)
//    Zero-spill 2-pass L2 normalization per (b, t, h).
// =============================================================================

__global__ void qaks_shift_hd64_fwd_kernel(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ theta_raw,
    float* __restrict__ k_out,
    float* __restrict__ inv_norm,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int h = idx % H;
    int bt = idx / H;
    int t = bt % T;
    int base = idx * 64;

    if (t == 0) {
        for (int i = 0; i < 64; ++i) {
            k_out[base + i] = k[base + i];
        }
        inv_norm[idx] = 1.0f;
        return;
    }

    float raw = theta_raw[h];
    float sig = 1.0f / (1.0f + expf(-raw));
    float theta = 1.5707963267948966f * sig;
    float c = cosf(theta);
    float s = sinf(theta);

    int prev_base = (idx - H) * 64;
    float n2 = 1e-12f;
    for (int i = 0; i < 64; ++i) {
        float ui = c * k[base + i] + s * q[prev_base + i];
        n2 += ui * ui;
    }
    float inv = rsqrtf(n2);
    inv_norm[idx] = inv;
    for (int i = 0; i < 64; ++i) {
        k_out[base + i] = (c * k[base + i] + s * q[prev_base + i]) * inv;
    }
}

__global__ void qaks_shift_hd64_bwd_kernel(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ k_out,
    const float* __restrict__ inv_norm,
    const float* __restrict__ theta_raw,
    const float* __restrict__ dk_out,
    float* __restrict__ dk,
    float* __restrict__ dq_accum,
    float* __restrict__ dtheta_raw,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int h = idx % H;
    int bt = idx / H;
    int t = bt % T;
    int base = idx * 64;

    if (t == 0) {
        for (int i = 0; i < 64; ++i) {
            dk[base + i] = dk_out[base + i];
        }
        return;
    }

    float raw = theta_raw[h];
    float sig = 1.0f / (1.0f + expf(-raw));
    float theta = 1.5707963267948966f * sig;
    float c = cosf(theta);
    float s = sinf(theta);
    float inv = inv_norm[idx];
    int prev_base = (idx - H) * 64;

    float dot = 0.0f;
    for (int i = 0; i < 64; ++i) {
        dot += dk_out[base + i] * k_out[base + i];
    }

    float dtheta = 0.0f;
    for (int i = 0; i < 64; ++i) {
        float dui = inv * (dk_out[base + i] - dot * k_out[base + i]);
        dk[base + i] = c * dui;
        dq_accum[prev_base + i] += s * dui;
        dtheta += dui * (-s * k[base + i] + c * q[prev_base + i]);
    }

    float dtheta_raw_val = dtheta * 1.5707963267948966f * sig * (1.0f - sig);
    atomicAdd(&dtheta_raw[h], dtheta_raw_val);
}

__global__ void qaks_swiglu_hd64_fwd_kernel(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ gv,
    float* __restrict__ k_out,
    float* __restrict__ inv_norm,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int bt = idx / H;
    int t = bt % T;
    int base = idx * 64;

    if (t == 0) {
        for (int i = 0; i < 64; ++i) {
            k_out[base + i] = k[base + i];
        }
        inv_norm[idx] = 1.0f;
        return;
    }

    float g = gv[idx * 2];
    float v = gv[idx * 2 + 1];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float z = silu * (1.0f + v);
    float th_t = tanhf(z);
    float theta = 1.5707963267948966f * th_t;
    float c = cosf(theta);
    float s = sinf(theta);

    int prev_base = (idx - H) * 64;
    float n2 = 1e-12f;
    for (int i = 0; i < 64; ++i) {
        float ui = c * k[base + i] + s * q[prev_base + i];
        n2 += ui * ui;
    }
    float inv = rsqrtf(n2);
    inv_norm[idx] = inv;
    for (int i = 0; i < 64; ++i) {
        k_out[base + i] = (c * k[base + i] + s * q[prev_base + i]) * inv;
    }
}

__global__ void qaks_swiglu_hd64_bwd_kernel(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ k_out,
    const float* __restrict__ inv_norm,
    const float* __restrict__ gv,
    const float* __restrict__ dk_out,
    float* __restrict__ dk,
    float* __restrict__ dq_accum,
    float* __restrict__ dgv,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int bt = idx / H;
    int t = bt % T;
    int base = idx * 64;

    if (t == 0) {
        for (int i = 0; i < 64; ++i) {
            dk[base + i] = dk_out[base + i];
        }
        dgv[idx * 2] = 0.0f;
        dgv[idx * 2 + 1] = 0.0f;
        return;
    }

    float g = gv[idx * 2];
    float v = gv[idx * 2 + 1];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float dsilu_dg = sig * (1.0f + g * (1.0f - sig));
    float vp = 1.0f + v;
    float z = silu * vp;
    float th_t = tanhf(z);
    float theta = 1.5707963267948966f * th_t;
    float c = cosf(theta);
    float s = sinf(theta);
    float inv = inv_norm[idx];
    int prev_base = (idx - H) * 64;

    float dot = 0.0f;
    for (int i = 0; i < 64; ++i) {
        dot += dk_out[base + i] * k_out[base + i];
    }

    float dtheta = 0.0f;
    for (int i = 0; i < 64; ++i) {
        float dui = inv * (dk_out[base + i] - dot * k_out[base + i]);
        dk[base + i] = c * dui;
        dq_accum[prev_base + i] += s * dui;
        dtheta += dui * (-s * k[base + i] + c * q[prev_base + i]);
    }

    float dz = dtheta * 1.5707963267948966f * (1.0f - th_t * th_t);
    dgv[idx * 2] = dz * dsilu_dg * vp;
    dgv[idx * 2 + 1] = dz * silu;
}

void galois_cuda_qaks_shift_hd64_fwd_f32(
    const float* k, const float* q, const float* theta_raw,
    float* k_out, float* inv_norm, int B, int T, int H
) {
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    qaks_shift_hd64_fwd_kernel<<<blocks, threads>>>(k, q, theta_raw, k_out, inv_norm, B, T, H);
}

void galois_cuda_qaks_shift_hd64_bwd_f32(
    const float* k, const float* q, const float* k_out, const float* inv_norm,
    const float* theta_raw, const float* dk_out,
    float* dk, float* dq_accum, float* dtheta_raw, int B, int T, int H
) {
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    qaks_shift_hd64_bwd_kernel<<<blocks, threads>>>(
        k, q, k_out, inv_norm, theta_raw, dk_out, dk, dq_accum, dtheta_raw, B, T, H
    );
}

void galois_cuda_qaks_swiglu_hd64_fwd_f32(
    const float* k, const float* q, const float* gv,
    float* k_out, float* inv_norm, int B, int T, int H
) {
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    qaks_swiglu_hd64_fwd_kernel<<<blocks, threads>>>(k, q, gv, k_out, inv_norm, B, T, H);
}

void galois_cuda_qaks_swiglu_hd64_bwd_f32(
    const float* k, const float* q, const float* k_out, const float* inv_norm,
    const float* gv, const float* dk_out,
    float* dk, float* dq_accum, float* dgv, int B, int T, int H
) {
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    qaks_swiglu_hd64_bwd_kernel<<<blocks, threads>>>(
        k, q, k_out, inv_norm, gv, dk_out, dk, dq_accum, dgv, B, T, H
    );
}

} // extern "C"
