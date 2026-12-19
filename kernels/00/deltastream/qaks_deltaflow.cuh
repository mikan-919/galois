#pragma once
#include "00/common.cuh"

namespace {

static constexpr int DS11_CHUNK = 16;
static constexpr int DS11_SLOTS = 64;
static constexpr int DS11_KW    = 4;

static float* g_ds11_scratch = nullptr;
static size_t g_ds11_scratch_cap = 0;

// =============================================================================
// 1. Generalized QAKS (Static & Dynamic SwiGLU) for HD = 32 or 64
// =============================================================================

template <int HD>
__global__ void k_ds11_qaks_shift_fwd(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ theta_raw,
    float* __restrict__ k_out,
    float* __restrict__ inv_norm,
    int B, int T, int H)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int h = idx % H;
    int bt = idx / H;
    int t = bt % T;
    size_t base = (size_t)idx * HD;

    if (t == 0) {
        #pragma unroll
        for (int i = 0; i < HD; ++i) k_out[base + i] = k[base + i];
        inv_norm[idx] = 1.0f;
        return;
    }

    float raw = theta_raw[h];
    float sig = 1.0f / (1.0f + expf(-raw));
    float theta = 1.5707963267948966f * sig;
    float c = cosf(theta);
    float s = sinf(theta);

    size_t prev_base = (size_t)(idx - H) * HD;
    float n2 = 1e-12f;
    #pragma unroll
    for (int i = 0; i < HD; ++i) {
        float ui = c * k[base + i] + s * q[prev_base + i];
        n2 += ui * ui;
    }
    float inv = rsqrtf(n2);
    inv_norm[idx] = inv;
    #pragma unroll
    for (int i = 0; i < HD; ++i) {
        k_out[base + i] = (c * k[base + i] + s * q[prev_base + i]) * inv;
    }
}

template <int HD>
__global__ void k_ds11_qaks_shift_bwd(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ k_out,
    const float* __restrict__ inv_norm,
    const float* __restrict__ theta_raw,
    const float* __restrict__ dk_out,
    float* __restrict__ dk,
    float* __restrict__ dq_accum,
    float* __restrict__ dtheta_raw,
    int B, int T, int H)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int h = idx % H;
    int bt = idx / H;
    int t = bt % T;
    size_t base = (size_t)idx * HD;

    if (t == 0) {
        #pragma unroll
        for (int i = 0; i < HD; ++i) dk[base + i] = dk_out[base + i];
        return;
    }

    float raw = theta_raw[h];
    float sig = 1.0f / (1.0f + expf(-raw));
    float theta = 1.5707963267948966f * sig;
    float c = cosf(theta);
    float s = sinf(theta);
    float inv = inv_norm[idx];
    size_t prev_base = (size_t)(idx - H) * HD;

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < HD; ++i) dot += dk_out[base + i] * k_out[base + i];

    float dtheta = 0.0f;
    #pragma unroll
    for (int i = 0; i < HD; ++i) {
        float dui = inv * (dk_out[base + i] - dot * k_out[base + i]);
        dk[base + i] = c * dui;
        dq_accum[prev_base + i] += s * dui;
        dtheta += dui * (-s * k[base + i] + c * q[prev_base + i]);
    }

    float dtheta_raw_val = dtheta * 1.5707963267948966f * sig * (1.0f - sig);
    atomicAdd(&dtheta_raw[h], dtheta_raw_val);
}

template <int HD>
__global__ void k_ds11_qaks_swiglu_fwd(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ gv,
    float* __restrict__ k_out,
    float* __restrict__ inv_norm,
    int B, int T, int H)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int bt = idx / H;
    int t = bt % T;
    size_t base = (size_t)idx * HD;

    if (t == 0) {
        #pragma unroll
        for (int i = 0; i < HD; ++i) k_out[base + i] = k[base + i];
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

    size_t prev_base = (size_t)(idx - H) * HD;
    float n2 = 1e-12f;
    #pragma unroll
    for (int i = 0; i < HD; ++i) {
        float ui = c * k[base + i] + s * q[prev_base + i];
        n2 += ui * ui;
    }
    float inv = rsqrtf(n2);
    inv_norm[idx] = inv;
    #pragma unroll
    for (int i = 0; i < HD; ++i) {
        k_out[base + i] = (c * k[base + i] + s * q[prev_base + i]) * inv;
    }
}

template <int HD>
__global__ void k_ds11_qaks_swiglu_bwd(
    const float* __restrict__ k,
    const float* __restrict__ q,
    const float* __restrict__ k_out,
    const float* __restrict__ inv_norm,
    const float* __restrict__ gv,
    const float* __restrict__ dk_out,
    float* __restrict__ dk,
    float* __restrict__ dq_accum,
    float* __restrict__ dgv,
    int B, int T, int H)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H;
    if (idx >= total) return;

    int bt = idx / H;
    int t = bt % T;
    size_t base = (size_t)idx * HD;

    if (t == 0) {
        #pragma unroll
        for (int i = 0; i < HD; ++i) dk[base + i] = dk_out[base + i];
        dgv[idx * 2] = 0.0f;
        dgv[idx * 2 + 1] = 0.0f;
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
    float inv = inv_norm[idx];
    size_t prev_base = (size_t)(idx - H) * HD;

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < HD; ++i) dot += dk_out[base + i] * k_out[base + i];

    float dtheta = 0.0f;
    #pragma unroll
    for (int i = 0; i < HD; ++i) {
        float dui = inv * (dk_out[base + i] - dot * k_out[base + i]);
        dk[base + i] = c * dui;
        dq_accum[prev_base + i] += s * dui;
        dtheta += dui * (-s * k[base + i] + c * q[prev_base + i]);
    }

    float dz = dtheta * 1.5707963267948966f * (1.0f - th_t * th_t);
    float dsilu_dg = sig * (1.0f + g * (1.0f - sig));
    dgv[idx * 2]     = dz * (1.0f + v) * dsilu_dg;
    dgv[idx * 2 + 1] = dz * silu;
}

// =============================================================================
// 2. Tier 1 — DeltaFlow v1.1 (beta in (0, 2*alpha] + StateFlow + ||e_t||_2)
// =============================================================================

template <int HD>
__global__ void k_ds11_deltaflow_fwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha_sig,
    const float* __restrict__ beta_sig,
    const float* __restrict__ prev_s_ckpt,
    const float* __restrict__ gamma_flow,
    float* __restrict__ out,
    float* __restrict__ s_ckpt,
    float* __restrict__ s_final,
    float* __restrict__ res_norm,
    int B, int T, int H, int n_ckpt)
{
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int i = threadIdx.x; // 0..HD-1 (row of S)

    __shared__ float s_k[HD];
    __shared__ float s_q[HD];
    __shared__ float s_err2[HD];

    float S[HD];
    #pragma unroll
    for (int j = 0; j < HD; ++j) S[j] = 0.0f;

    float gf = (prev_s_ckpt != nullptr && gamma_flow != nullptr) ? gamma_flow[h] : 0.0f;

    for (int c = 0; c < n_ckpt; ++c) {
        int t0 = c * DS11_CHUNK;
        int clen = min(DS11_CHUNK, T - t0);

        // Save pre-flow checkpoint at start of chunk c (= exact end-of-chunk c-1 state)
        if (s_ckpt != nullptr) {
            float* dst = s_ckpt + (((size_t)bh * n_ckpt + c) * HD + i) * HD;
            #pragma unroll
            for (int j = 0; j < HD; ++j) dst[j] = S[j];
        }

        // Strictly causal cross-layer StateFlow at chunk boundary c >= 1 (reads tokens < c*16 <= t)
        if (prev_s_ckpt != nullptr && c >= 1) {
            const float* ps = prev_s_ckpt + (((size_t)bh * n_ckpt + c) * HD + i) * HD;
            #pragma unroll
            for (int j = 0; j < HD; ++j) S[j] += gf * ps[j];
        }

        for (int u = 0; u < clen; ++u) {
            int t = t0 + u;
            size_t ab_idx = ((size_t)b * T + t) * H + h;
            size_t base = ab_idx * HD;

            s_k[i] = k[base + i];
            s_q[i] = q[base + i];
            float vi = v[base + i];
            float al = alpha_sig[ab_idx];
            float bs = beta_sig[ab_idx];
            float be = 2.0f * al * bs; // Theorem 1: beta in (0, 2*alpha]
            __syncthreads();

            float sk = 0.0f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) sk += S[j] * s_k[j];
            float err = vi - sk;
            s_err2[i] = err * err;
            __syncthreads();

            if (i == 0 && res_norm != nullptr) {
                float e2 = 1e-8f;
                #pragma unroll
                for (int r = 0; r < HD; ++r) e2 += s_err2[r];
                res_norm[ab_idx] = sqrtf(e2);
            }

            float be_err = be * err;
            float oi = 0.0f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) {
                float s_new = al * S[j] + be_err * s_k[j];
                S[j] = s_new;
                oi += s_new * s_q[j];
            }
            out[base + i] = oi;
            __syncthreads();
        }
    }

    if (s_final != nullptr) {
        float* sf = s_final + ((size_t)bh * HD + i) * HD;
        #pragma unroll
        for (int j = 0; j < HD; ++j) sf[j] = S[j];
    }
}

template <int HD>
__global__ void k_ds11_deltaflow_bwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha_sig,
    const float* __restrict__ beta_sig,
    const float* __restrict__ prev_s_ckpt,
    const float* __restrict__ gamma_flow,
    const float* __restrict__ s_ckpt,
    const float* __restrict__ res_norm,
    const float* __restrict__ dout,
    const float* __restrict__ dres_norm,
    const float* __restrict__ ds_final,
    const float* __restrict__ ds_ckpt_in,
    float* __restrict__ s_chunk_scratch,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dalpha_sig,
    float* __restrict__ dbeta_sig,
    float* __restrict__ dprev_s_ckpt,
    float* __restrict__ dgamma_flow,
    int B, int T, int H, int n_ckpt)
{
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int i = threadIdx.x; // 0..HD-1

    __shared__ float s_k[HD];
    __shared__ float s_q[HD];
    __shared__ float s_do[HD];
    __shared__ float s_err[HD];
    __shared__ float s_de[HD];
    __shared__ float s_red1[HD];
    __shared__ float s_red2[HD];
    __shared__ float s_dS[HD][HD + 1];
    __shared__ float s_Sp[HD][HD + 1];

    if (ds_final != nullptr) {
        const float* dsf = ds_final + ((size_t)bh * HD + i) * HD;
        #pragma unroll
        for (int j = 0; j < HD; ++j) s_dS[i][j] = dsf[j];
    } else {
        #pragma unroll
        for (int j = 0; j < HD; ++j) s_dS[i][j] = 0.0f;
    }
    __syncthreads();

    float gf = (prev_s_ckpt != nullptr && gamma_flow != nullptr) ? gamma_flow[h] : 0.0f;
    float* my_chunk = s_chunk_scratch + (size_t)bh * DS11_CHUNK * HD * HD;

    for (int c = n_ckpt - 1; c >= 0; --c) {
        if (ds_ckpt_in != nullptr && (c + 1) < n_ckpt) {
            const float* dsc = ds_ckpt_in + (((size_t)bh * n_ckpt + (c + 1)) * HD + i) * HD;
            #pragma unroll
            for (int j = 0; j < HD; ++j) s_dS[i][j] += dsc[j];
            __syncthreads();
        }

        int t0 = c * DS11_CHUNK;
        int clen = min(DS11_CHUNK, T - t0);

        // 1. Replay forward within chunk c
        float S[HD];
        const float* ck = s_ckpt + (((size_t)bh * n_ckpt + c) * HD + i) * HD;
        #pragma unroll
        for (int j = 0; j < HD; ++j) S[j] = ck[j];

        if (prev_s_ckpt != nullptr && c >= 1) {
            const float* ps = prev_s_ckpt + (((size_t)bh * n_ckpt + c) * HD + i) * HD;
            #pragma unroll
            for (int j = 0; j < HD; ++j) S[j] += gf * ps[j];
        }

        for (int u = 0; u < clen; ++u) {
            int t = t0 + u;
            float* dst = my_chunk + ((size_t)u * HD + i) * HD;
            #pragma unroll
            for (int j = 0; j < HD; ++j) dst[j] = S[j];

            size_t ab_idx = ((size_t)b * T + t) * H + h;
            size_t base = ab_idx * HD;
            s_k[i] = k[base + i];
            float vi = v[base + i];
            float al = alpha_sig[ab_idx];
            float be = 2.0f * al * beta_sig[ab_idx];
            __syncthreads();

            float sk = 0.0f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) sk += S[j] * s_k[j];
            float be_err = be * (vi - sk);
            #pragma unroll
            for (int j = 0; j < HD; ++j) S[j] = al * S[j] + be_err * s_k[j];
            __syncthreads();
        }

        // 2. Reverse within chunk c
        for (int u = clen - 1; u >= 0; --u) {
            int t = t0 + u;
            size_t ab_idx = ((size_t)b * T + t) * H + h;
            size_t base = ab_idx * HD;

            const float* sp = my_chunk + ((size_t)u * HD + i) * HD;
            #pragma unroll
            for (int j = 0; j < HD; ++j) s_Sp[i][j] = sp[j];

            s_k[i] = k[base + i];
            s_q[i] = q[base + i];
            s_do[i] = dout[base + i];
            float vi = v[base + i];
            float al = alpha_sig[ab_idx];
            float bs = beta_sig[ab_idx];
            float be = 2.0f * al * bs;
            __syncthreads();

            float sk = 0.0f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) sk += s_Sp[i][j] * s_k[j];
            float err = vi - sk;
            s_err[i] = err;

            float da_row = 0.0f;
            float w_i = 0.0f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) {
                float ds_ij = s_dS[i][j] + s_do[i] * s_q[j];
                s_dS[i][j] = ds_ij;
                da_row += ds_ij * s_Sp[i][j];
                w_i += ds_ij * s_k[j];
            }
            float dbe_row = err * w_i;
            float de_i = be * w_i;
            if (dres_norm != nullptr && res_norm != nullptr) {
                de_i += dres_norm[ab_idx] * (err / fmaxf(res_norm[ab_idx], 1e-12f));
            }
            s_de[i] = de_i;
            dv[base + i] = de_i;
            s_red1[i] = da_row;
            s_red2[i] = dbe_row;
            __syncthreads();

            // Column reductions (thread i acts as column j = i)
            float dq_col = 0.0f;
            float dk_col = 0.0f;
            #pragma unroll
            for (int r = 0; r < HD; ++r) {
                float st_rc = al * s_Sp[r][i] + (be * s_err[r]) * s_k[i];
                dq_col += st_rc * s_do[r];
                dk_col += s_dS[r][i] * (be * s_err[r]) - s_Sp[r][i] * s_de[r];
            }
            dq[base + i] = dq_col;
            dk[base + i] = dk_col;

            if (i == 0) {
                float da = 0.0f;
                float dbe = 0.0f;
                #pragma unroll
                for (int r = 0; r < HD; ++r) {
                    da += s_red1[r];
                    dbe += s_red2[r];
                }
                dalpha_sig[ab_idx] = da + 2.0f * bs * dbe;
                dbeta_sig[ab_idx]  = 2.0f * al * dbe;
            }
            __syncthreads();

            // Propagate s_dS to t - 1
            float dei = s_de[i];
            #pragma unroll
            for (int j = 0; j < HD; ++j) {
                s_dS[i][j] = al * s_dS[i][j] - dei * s_k[j];
            }
            __syncthreads();
        }

        // 3. Differentiate cross-layer StateFlow injection at start of chunk c
        if (prev_s_ckpt != nullptr && dprev_s_ckpt != nullptr) {
            float* dps = dprev_s_ckpt + (((size_t)bh * n_ckpt + c) * HD + i) * HD;
            if (c >= 1) {
                const float* ps = prev_s_ckpt + (((size_t)bh * n_ckpt + c) * HD + i) * HD;
                float dg_row = 0.0f;
                #pragma unroll
                for (int j = 0; j < HD; ++j) {
                    float ds_ij = s_dS[i][j];
                    dg_row += ds_ij * ps[j];
                    dps[j] = gf * ds_ij;
                }
                if (dgamma_flow != nullptr) {
                    atomicAdd(&dgamma_flow[h], dg_row);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < HD; ++j) dps[j] = 0.0f;
            }
            __syncthreads();
        }
    }
}


} // namespace
