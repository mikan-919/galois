// kernels/deltastream_v11.cu — DeltaStream v1.1 (Zenodo 25110505) Custom CUDA Kernels
//
// Implements all custom GPU primitives for DeltaStream v1.1 (HD = 32 & HD = 64):
//   1. Generalized QAKS (Static interior angle & Dynamic SwiGLU) with post-rotation L2 re-norm
//   2. Tier 1 — DeltaFlow v1.1: Spectral-stable Gated DeltaNet (beta in (0, 2*alpha])
//               + strictly causal cross-layer StateFlow + prediction residual norm ||e_t||_2
//   3. Tier 2 — SynapseCore: Chunkwise (C=16) strictly causal intra-chunk dual readout
//               + Frobenius-normalized 1-Step Newton-Schulz NS_1(G_hat) + Elastic Anchor W_0
//   4. Tier 3 — M_persist (AnchorVault v1.1): Zero-decay N_s=64 persistent slots with
//               chunk-level residual Top-K_w (K_w=4) extraction, occupancy-balanced competitive
//               Top-1 STE hard writes, and O(1)-per-event reverse-time Undo-Log backward
//               (0 B stack frame / 0 B local-memory spill verified via ptxas -v).

#include "common.cuh"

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

// =============================================================================
// 3. Tier 2 — SynapseCore (1-Step Newton-Schulz Elastic TTT, C = 16)
// =============================================================================

template <int HD>
__global__ void k_ds11_synapse_ttt_fwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha_sig,
    const float* __restrict__ eta_sig,
    const float* __restrict__ w0,
    float* __restrict__ out,
    float* __restrict__ w_ckpt,
    int B, int T, int H, int n_chunks)
{
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int i = threadIdx.x; // 0..HD-1 (row of fast-weight matrix W)

    __shared__ float s_K[DS11_CHUNK][HD + 1];
    __shared__ float s_Q[DS11_CHUNK][HD + 1];
    __shared__ float s_R[DS11_CHUNK][HD + 1];
    __shared__ float s_M[DS11_CHUNK][DS11_CHUNK];
    __shared__ float s_X[HD][HD + 1];
    __shared__ float s_A[HD][HD + 1];
    __shared__ float s_red[HD];

    float W[HD];
    const float* w0_row = w0 + ((size_t)h * HD + i) * HD;
    #pragma unroll
    for (int j = 0; j < HD; ++j) W[j] = w0_row[j];

    for (int c = 0; c < n_chunks; ++c) {
        int t0 = c * DS11_CHUNK;
        int clen = min(DS11_CHUNK, T - t0);

        if (w_ckpt != nullptr) {
            float* dst = w_ckpt + (((size_t)bh * n_chunks + c) * HD + i) * HD;
            #pragma unroll
            for (int j = 0; j < HD; ++j) dst[j] = W[j];
        }

        // Load chunk K and Q into SMEM
        for (int u = 0; u < clen; ++u) {
            size_t base = (((size_t)b * T + (t0 + u)) * H + h) * HD;
            s_K[u][i] = k[base + i];
            s_Q[u][i] = q[base + i];
        }
        __syncthreads();

        // Compute residuals r_{u,i} = (W k_u)_i - v_{u,i}
        for (int u = 0; u < clen; ++u) {
            size_t base = (((size_t)b * T + (t0 + u)) * H + h) * HD;
            float wk = 0.0f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) wk += W[j] * s_K[u][j];
            s_R[u][i] = wk - v[base + i];
        }

        // Strictly causal intra-chunk Gram matrix M[u][l] = <k_l, q_u> for l < u
        for (int idx = i; idx < clen * clen; idx += HD) {
            int u = idx / clen;
            int l = idx % clen;
            if (l < u) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < HD; ++d) dot += s_K[l][d] * s_Q[u][d];
                s_M[u][l] = dot;
            } else {
                s_M[u][l] = 0.0f;
            }
        }
        __syncthreads();

        // Strictly causal dual readout: o_u = W q_u - eta_u * sum_{l < u} r_l * M[u][l]
        float alpha_sum = 0.0f;
        float eta_sum = 0.0f;
        for (int u = 0; u < clen; ++u) {
            size_t ab_idx = ((size_t)b * T + (t0 + u)) * H + h;
            size_t base = ab_idx * HD;
            float al_u = alpha_sig[ab_idx];
            float et_u = 0.5f * eta_sig[ab_idx];
            alpha_sum += al_u;
            eta_sum += et_u;

            float wq = 0.0f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) wq += W[j] * s_Q[u][j];

            float corr = 0.0f;
            for (int l = 0; l < u; ++l) corr += s_R[l][i] * s_M[u][l];

            out[base + i] = wq - et_u * corr;
        }

        // End-of-chunk fast-weight update (needed if c + 1 < n_chunks)
        if (c + 1 < n_chunks) {
            float gn2_row = 0.0f;
            for (int j = 0; j < HD; ++j) {
                float g_ij = 0.0f;
                for (int u = 0; u < clen; ++u) g_ij += s_R[u][i] * s_K[u][j];
                s_X[i][j] = g_ij;
                gn2_row += g_ij * g_ij;
            }
            s_red[i] = gn2_row;
            __syncthreads();

            float gn2 = 1e-6f;
            #pragma unroll
            for (int r = 0; r < HD; ++r) gn2 += s_red[r];
            float rho = rsqrtf(gn2);

            for (int j = 0; j < HD; ++j) s_X[i][j] *= rho;
            __syncthreads();

            // A = X X^T
            for (int m = 0; m < HD; ++m) {
                float a_im = 0.0f;
                #pragma unroll 8
                for (int j = 0; j < HD; ++j) a_im += s_X[i][j] * s_X[m][j];
                s_A[i][m] = a_im;
            }
            __syncthreads();

            float inv_clen = 1.0f / (float)clen;
            float bar_al = alpha_sum * inv_clen;
            float bar_et = eta_sum * inv_clen;

            // NS_1(X) = 1.5 X - 0.5 A X; W_c = bar_al * W + (1 - bar_al) * W_0 - bar_et * NS_1(X)
            #pragma unroll
            for (int j = 0; j < HD; ++j) {
                float ax = 0.0f;
                for (int m = 0; m < HD; ++m) ax += s_A[i][m] * s_X[m][j];
                float ns_ij = 1.5f * s_X[i][j] - 0.5f * ax;
                W[j] = bar_al * W[j] + (1.0f - bar_al) * w0_row[j] - bar_et * ns_ij;
            }
            __syncthreads();
        }
    }
}

template <int HD>
__global__ void k_ds11_synapse_ttt_bwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha_sig,
    const float* __restrict__ eta_sig,
    const float* __restrict__ w0,
    const float* __restrict__ w_ckpt,
    const float* __restrict__ dout,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dalpha_sig,
    float* __restrict__ deta_sig,
    float* __restrict__ dw0,
    int B, int T, int H, int n_chunks)
{
    extern __shared__ float dyn_smem[];
    // Dynamic SMEM layout (for HD=64: 4*64*65 + 4*16*65 + 2*16*16 + 2*64 = 21,440 floats = 85,760 B < 99 KB)
    const int stride = HD + 1;
    float* s_X  = dyn_smem;                             // [HD * stride]
    float* s_D  = s_X + HD * stride;                    // [HD * stride]
    float* s_A  = s_D + HD * stride;                    // [HD * stride]
    float* s_W  = s_A + HD * stride;                    // [HD * stride]
    float* s_K  = s_W + HD * stride;                    // [16 * stride]
    float* s_Q  = s_K + DS11_CHUNK * stride;            // [16 * stride]
    float* s_R  = s_Q + DS11_CHUNK * stride;            // [16 * stride]
    float* s_DO = s_R + DS11_CHUNK * stride;            // [16 * stride]
    float* s_M  = s_DO + DS11_CHUNK * stride;           // [16 * 16]
    float* s_dM = s_M + DS11_CHUNK * DS11_CHUNK;        // [16 * 16]
    float* s_r1 = s_dM + DS11_CHUNK * DS11_CHUNK;       // [HD]
    float* s_r2 = s_r1 + HD;                            // [HD]

    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int i = threadIdx.x; // 0..HD-1

    const float* w0_row = w0 + ((size_t)h * HD + i) * HD;
    float* dw0_row = dw0 + ((size_t)h * HD + i) * HD;

    float dW[HD];
    #pragma unroll
    for (int j = 0; j < HD; ++j) dW[j] = 0.0f;

    for (int c = n_chunks - 1; c >= 0; --c) {
        int t0 = c * DS11_CHUNK;
        int clen = min(DS11_CHUNK, T - t0);

        const float* ck = w_ckpt + (((size_t)bh * n_chunks + c) * HD + i) * HD;
        for (int j = 0; j < HD; ++j) s_W[i * stride + j] = ck[j];

        for (int u = 0; u < clen; ++u) {
            size_t base = (((size_t)b * T + (t0 + u)) * H + h) * HD;
            s_K[u * stride + i]  = k[base + i];
            s_Q[u * stride + i]  = q[base + i];
            s_DO[u * stride + i] = dout[base + i];
        }
        __syncthreads();

        float alpha_sum = 0.0f;
        float eta_sum = 0.0f;
        for (int u = 0; u < clen; ++u) {
            size_t ab_idx = ((size_t)b * T + (t0 + u)) * H + h;
            size_t base = ab_idx * HD;
            alpha_sum += alpha_sig[ab_idx];
            eta_sum += 0.5f * eta_sig[ab_idx];

            float wk = 0.0f;
            #pragma unroll 8
            for (int j = 0; j < HD; ++j) wk += s_W[i * stride + j] * s_K[u * stride + j];
            s_R[u * stride + i] = wk - v[base + i];
        }

        for (int idx = i; idx < clen * clen; idx += HD) {
            int u = idx / clen;
            int l = idx % clen;
            if (l < u) {
                float dot = 0.0f;
                #pragma unroll 8
                for (int d = 0; d < HD; ++d) dot += s_K[l * stride + d] * s_Q[u * stride + d];
                s_M[u * DS11_CHUNK + l] = dot;
            } else {
                s_M[u * DS11_CHUNK + l] = 0.0f;
            }
            s_dM[u * DS11_CHUNK + l] = 0.0f;
        }
        __syncthreads();

        float dbar_al_each = 0.0f;
        float dbar_et_each = 0.0f;

        if (c + 1 < n_chunks) {
            float inv_clen = 1.0f / (float)clen;
            float bar_al = alpha_sum * inv_clen;
            float bar_et = eta_sum * inv_clen;

            float gn2_row = 0.0f;
            for (int j = 0; j < HD; ++j) {
                float g_ij = 0.0f;
                for (int u = 0; u < clen; ++u) g_ij += s_R[u * stride + i] * s_K[u * stride + j];
                s_X[i * stride + j] = g_ij;
                gn2_row += g_ij * g_ij;
            }
            s_r1[i] = gn2_row;
            __syncthreads();

            float gn2 = 1e-6f;
            #pragma unroll
            for (int r = 0; r < HD; ++r) gn2 += s_r1[r];
            float rho = rsqrtf(gn2);

            for (int j = 0; j < HD; ++j) s_X[i * stride + j] *= rho;
            __syncthreads();

            // s_A = X X^T
            for (int m = 0; m < HD; ++m) {
                float a_im = 0.0f;
                #pragma unroll 8
                for (int j = 0; j < HD; ++j) a_im += s_X[i * stride + j] * s_X[m * stride + j];
                s_A[i * stride + m] = a_im;
            }
            __syncthreads();

            float dal_row = 0.0f;
            float det_row = 0.0f;
            #pragma unroll
            for (int j = 0; j < HD; ++j) {
                float ax = 0.0f;
                for (int m = 0; m < HD; ++m) ax += s_A[i * stride + m] * s_X[m * stride + j];
                float ns_ij = 1.5f * s_X[i * stride + j] - 0.5f * ax;
                float dwn = dW[j];
                dW[j] = bar_al * dwn;
                atomicAdd(&dw0_row[j], (1.0f - bar_al) * dwn);
                dal_row += dwn * (s_W[i * stride + j] - w0_row[j]);
                det_row += -dwn * ns_ij;
                s_D[i * stride + j] = -bar_et * dwn; // D = d(NS_1)
            }
            s_r1[i] = dal_row;
            s_r2[i] = det_row;
            __syncthreads();

            float dal_tot = 0.0f;
            float det_tot = 0.0f;
            #pragma unroll
            for (int r = 0; r < HD; ++r) {
                dal_tot += s_r1[r];
                det_tot += s_r2[r];
            }
            dbar_al_each = dal_tot * inv_clen;
            dbar_et_each = det_tot * inv_clen;

            // Temporarily use s_W to store dX_part = 1.5 D - 0.5 A D (reload s_W from ck right after)
            for (int j = 0; j < HD; ++j) {
                float ad_ij = 0.0f;
                #pragma unroll 8
                for (int m = 0; m < HD; ++m) ad_ij += s_A[i * stride + m] * s_D[m * stride + j];
                s_W[i * stride + j] = 1.5f * s_D[i * stride + j] - 0.5f * ad_ij;
            }
            __syncthreads();

            // Overwrite s_A with symmetric B[i, m] = (D X^T + X D^T)[i, m]
            for (int m = 0; m < HD; ++m) {
                float b_im = 0.0f;
                #pragma unroll 8
                for (int j = 0; j < HD; ++j) {
                    b_im += s_D[i * stride + j] * s_X[m * stride + j] + s_X[i * stride + j] * s_D[m * stride + j];
                }
                s_A[i * stride + m] = b_im;
            }
            __syncthreads();

            float dot_dx_x_row = 0.0f;
            for (int j = 0; j < HD; ++j) {
                float bx_ij = 0.0f;
                #pragma unroll 8
                for (int m = 0; m < HD; ++m) bx_ij += s_A[i * stride + m] * s_X[m * stride + j];
                float dx_ij = s_W[i * stride + j] - 0.5f * bx_ij;
                s_W[i * stride + j] = dx_ij;
                dot_dx_x_row += dx_ij * s_X[i * stride + j];
            }
            s_r1[i] = dot_dx_x_row;
            __syncthreads();

            float dot_dx_x = 0.0f;
            #pragma unroll
            for (int r = 0; r < HD; ++r) dot_dx_x += s_r1[r];

            for (int j = 0; j < HD; ++j) {
                s_D[i * stride + j] = rho * (s_W[i * stride + j] - dot_dx_x * s_X[i * stride + j]);
                s_W[i * stride + j] = ck[j];
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int j = 0; j < HD; ++j) {
                dW[j] = 0.0f;
                s_D[i * stride + j] = 0.0f;
            }
            __syncthreads();
        }

        // Compute dM[u][l] = -eta_u * sum_r do_{u,r} * r_{l,r} for l < u, and deta_read[u]
        for (int u = 0; u < clen; ++u) {
            size_t ab_idx = ((size_t)b * T + (t0 + u)) * H + h;
            float corr_i = 0.0f;
            for (int l = 0; l < u; ++l) corr_i += s_R[l * stride + i] * s_M[u * DS11_CHUNK + l];
            s_r1[i] = -s_DO[u * stride + i] * corr_i;
            __syncthreads();
            if (i == 0) {
                float deta_u = dbar_et_each;
                #pragma unroll
                for (int r = 0; r < HD; ++r) deta_u += s_r1[r];
                dalpha_sig[ab_idx] = dbar_al_each;
                deta_sig[ab_idx]   = 0.5f * deta_u;
            }
            __syncthreads();
        }

        for (int idx = i; idx < clen * clen; idx += HD) {
            int u = idx / clen;
            int l = idx % clen;
            if (l < u) {
                size_t ab_idx = ((size_t)b * T + (t0 + u)) * H + h;
                float et_u = 0.5f * eta_sig[ab_idx];
                float dot_do_r = 0.0f;
                #pragma unroll 8
                for (int r = 0; r < HD; ++r) dot_do_r += s_DO[u * stride + r] * s_R[l * stride + r];
                s_dM[u * DS11_CHUNK + l] = -et_u * dot_do_r;
            }
        }
        __syncthreads();

        // Compute total dr[l][i], write dv, accumulate dW, store dr into s_A
        for (int l = 0; l < clen; ++l) {
            size_t base = (((size_t)b * T + (t0 + l)) * H + h) * HD;
            float dr_li = 0.0f;
            #pragma unroll 8
            for (int j = 0; j < HD; ++j) dr_li += s_D[i * stride + j] * s_K[l * stride + j];
            for (int u = l + 1; u < clen; ++u) {
                size_t ab_u = ((size_t)b * T + (t0 + u)) * H + h;
                float et_u = 0.5f * eta_sig[ab_u];
                dr_li -= et_u * s_DO[u * stride + i] * s_M[u * DS11_CHUNK + l];
            }
            dv[base + i] = -dr_li;

            float do_li = s_DO[l * stride + i];
            #pragma unroll
            for (int j = 0; j < HD; ++j) {
                dW[j] += do_li * s_Q[l * stride + j] + dr_li * s_K[l * stride + j];
            }
            s_A[l * stride + i] = dr_li;
        }
        __syncthreads();

        // Column reductions for dq and dk (thread i acts as feature col j = i)
        for (int l = 0; l < clen; ++l) {
            size_t base = (((size_t)b * T + (t0 + l)) * H + h) * HD;
            float dq_col = 0.0f;
            float dk_col = 0.0f;
            #pragma unroll 8
            for (int r = 0; r < HD; ++r) {
                float w_ri = s_W[r * stride + i];
                dq_col += w_ri * s_DO[l * stride + r];
                dk_col += s_D[r * stride + i] * s_R[l * stride + r] + w_ri * s_A[l * stride + r];
            }
            for (int m = 0; m < l; ++m) {
                dq_col += s_dM[l * DS11_CHUNK + m] * s_K[m * stride + i];
            }
            for (int u = l + 1; u < clen; ++u) {
                dk_col += s_dM[u * DS11_CHUNK + l] * s_Q[u * stride + i];
            }
            dq[base + i] = dq_col;
            dk[base + i] = dk_col;
        }
        __syncthreads();

        if (c == 0) {
            #pragma unroll
            for (int j = 0; j < HD; ++j) atomicAdd(&dw0_row[j], dW[j]);
        }
        __syncthreads();
    }
}

// =============================================================================
// 4. Tier 3 — M_persist (Zero-Spill Competitive Persistent Slots + Undo-Log)
//    64 threads/block: thread s in [0..63] owns slot s!
// =============================================================================

template <int HD>
__global__ void k_ds11_mpersist_fwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ k0,
    const float* __restrict__ v0,
    const float* __restrict__ w_surp,
    const float* __restrict__ b_surp,
    const float* __restrict__ p_anchor, // optional (nullptr in normal training; used for Stage-2 STE FD check)
    float* __restrict__ out,
    float* __restrict__ final_k,
    float* __restrict__ final_v,
    float* __restrict__ lse_read,
    float* __restrict__ surp_tape,
    int*   __restrict__ undo_slot,
    int*   __restrict__ undo_tok,
    float* __restrict__ undo_lse_route,
    float* __restrict__ undo_occ_pen,
    float* __restrict__ undo_k,
    float* __restrict__ undo_v,
    float* __restrict__ p_star_out,
    float ste_scale,
    int B, int T, int H, int n_chunks)
{
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int s = threadIdx.x; // 0..63 (1 thread per slot!)

    __shared__ float s_K[DS11_SLOTS][HD + 1];
    __shared__ float s_V[DS11_SLOTS][HD + 1];
    __shared__ float s_occ[DS11_SLOTS];
    __shared__ float s_q[HD];
    __shared__ float s_k[HD];
    __shared__ float s_v[HD];
    __shared__ float s_score[DS11_SLOTS];
    __shared__ float s_attn[DS11_SLOTS];
    __shared__ float s_err2[HD];
    __shared__ float s_surp[DS11_CHUNK];
    __shared__ int   s_top_u[DS11_KW];
    __shared__ int   s_mcnt;
    __shared__ int   s_winner;
    __shared__ float s_lse_val;

    const float inv_sqrt_hd = rsqrtf((float)HD);
    const float inv_tau     = 4.0f * inv_sqrt_hd; // tau_route = 0.25 * sqrt(HD)
    const float lambda_occ  = 0.5f;

    const float* k0_s = k0 + ((size_t)h * DS11_SLOTS + s) * HD;
    const float* v0_s = v0 + ((size_t)h * DS11_SLOTS + s) * HD;
    #pragma unroll
    for (int d = 0; d < HD; ++d) {
        s_K[s][d] = k0_s[d];
        s_V[s][d] = v0_s[d];
    }
    s_occ[s] = 0.0f;
    __syncthreads();

    float ws = w_surp[h];
    float bs = b_surp[h];
    int max_events = n_chunks * DS11_KW;

    for (int c = 0; c < n_chunks; ++c) {
        int t0 = c * DS11_CHUNK;
        int clen = min(DS11_CHUNK, T - t0);

        // Phase 1: Parallel strictly causal readout against chunk-start (s_K, s_V)
        for (int u = 0; u < clen; ++u) {
            int t = t0 + u;
            size_t ab_idx = ((size_t)b * T + t) * H + h;
            size_t base = ab_idx * HD;

            if (s < HD) {
                s_q[s] = q[base + s];
                s_v[s] = v[base + s];
            }
            __syncthreads();

            float z_s = 0.0f;
            #pragma unroll
            for (int d = 0; d < HD; ++d) z_s += s_q[d] * s_K[s][d];
            z_s *= inv_sqrt_hd;
            s_score[s] = z_s;
            __syncthreads();

            if (s == 0) {
                float mx = s_score[0];
                for (int sl = 1; sl < DS11_SLOTS; ++sl) mx = fmaxf(mx, s_score[sl]);
                float sm = 0.0f;
                for (int sl = 0; sl < DS11_SLOTS; ++sl) sm += expf(s_score[sl] - mx);
                float lse = mx + logf(fmaxf(sm, 1e-20f));
                s_lse_val = lse;
                lse_read[(size_t)bh * T + t] = lse;
            }
            __syncthreads();

            s_attn[s] = expf(z_s - s_lse_val);
            __syncthreads();

            if (s < HD) {
                float hv = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < DS11_SLOTS; ++sl) hv += s_attn[sl] * s_V[sl][s];
                out[base + s] = hv;
                float diff = s_v[s] - hv;
                s_err2[s] = diff * diff;
            }
            __syncthreads();

            if (s == 0) {
                float e2 = 1e-8f;
                #pragma unroll
                for (int d = 0; d < HD; ++d) e2 += s_err2[d];
                float sp = sqrtf(e2);
                s_surp[u] = sp;
                surp_tape[(size_t)bh * T + t] = sp;
            }
            __syncthreads();
        }

        // Phase 2: Chunk-level Top-K_w residual extraction (sorted chronologically)
        if (s == 0) {
            int mcnt = min(DS11_KW, clen);
            s_mcnt = mcnt;
            int picked_mask = 0;
            for (int m = 0; m < mcnt; ++m) {
                int best_u = -1;
                float best_val = -1e30f;
                for (int u = 0; u < clen; ++u) {
                    if ((picked_mask & (1 << u)) == 0 && s_surp[u] > best_val) {
                        best_val = s_surp[u];
                        best_u = u;
                    }
                }
                picked_mask |= (1 << best_u);
            }
            int ptr = 0;
            for (int u = 0; u < clen && ptr < mcnt; ++u) {
                if ((picked_mask & (1 << u)) != 0) {
                    s_top_u[ptr++] = u;
                }
            }
            for (int m = mcnt; m < DS11_KW; ++m) {
                size_t ev_g = (size_t)bh * max_events + (c * DS11_KW + m);
                undo_slot[ev_g] = -1;
                undo_tok[ev_g]  = -1;
            }
        }
        __syncthreads();

        // Phase 3: Competitive Top-1 STE hard write + Undo-Log recording
        int mcnt = s_mcnt;
        for (int m = 0; m < mcnt; ++m) {
            int u = s_top_u[m];
            int t = t0 + u;
            int ev = c * DS11_KW + m;
            size_t ev_g = (size_t)bh * max_events + ev;
            size_t base = (((size_t)b * T + t) * H + h) * HD;

            if (s < HD) {
                s_k[s] = k[base + s];
                s_v[s] = v[base + s];
            }
            __syncthreads();

            float occ_sum = 1e-6f;
            #pragma unroll
            for (int sl = 0; sl < DS11_SLOTS; ++sl) occ_sum += s_occ[sl];
            float occ_pen = lambda_occ * (s_occ[s] / occ_sum);
            undo_occ_pen[ev_g * DS11_SLOTS + s] = occ_pen;

            float dot_k = 0.0f;
            #pragma unroll
            for (int d = 0; d < HD; ++d) dot_k += s_k[d] * s_K[s][d];
            float rlogit = inv_tau * dot_k - occ_pen;
            s_score[s] = rlogit;
            __syncthreads();

            if (s == 0) {
                int win = 0;
                float mx = s_score[0];
                for (int sl = 1; sl < DS11_SLOTS; ++sl) {
                    if (s_score[sl] > mx) {
                        mx = s_score[sl];
                        win = sl;
                    }
                }
                float sm = 0.0f;
                for (int sl = 0; sl < DS11_SLOTS; ++sl) sm += expf(s_score[sl] - mx);
                float lse_r = mx + logf(fmaxf(sm, 1e-20f));
                s_lse_val = lse_r;
                s_winner = win;
                undo_slot[ev_g] = win;
                undo_tok[ev_g]  = t;
                undo_lse_route[ev_g] = lse_r;
            }
            __syncthreads();

            int win = s_winner;
            float p_win = expf(s_score[win] - s_lse_val);
            if (s == 0 && p_star_out != nullptr) {
                p_star_out[ev_g] = p_win;
            }

            // Record overwritten (K_win, V_win) in Undo-Log before mutation
            if (s < HD) {
                undo_k[ev_g * HD + s] = s_K[win][s];
                undo_v[ev_g * HD + s] = s_V[win][s];
            }
            __syncthreads();

            float g_t = 1.0f / (1.0f + expf(-(ws * s_surp[u] + bs)));
            float g_eff = (p_anchor != nullptr)
                ? (g_t * (1.0f + ste_scale * (p_win - p_anchor[ev_g])))
                : g_t;

            if (s < HD) {
                s_K[win][s] = (1.0f - g_eff) * s_K[win][s] + g_eff * s_k[s];
                s_V[win][s] = (1.0f - g_eff) * s_V[win][s] + g_eff * s_v[s];
            }
            if (s == win) {
                s_occ[win] += g_t; // stop_grad occupancy counter
            }
            __syncthreads();
        }
    }

    // Save final (s_K, s_V) for reverse-time Undo-Log backward & RTC Dual-Tier Z-Core
    float* fk = final_k + ((size_t)bh * DS11_SLOTS + s) * HD;
    float* fv = final_v + ((size_t)bh * DS11_SLOTS + s) * HD;
    #pragma unroll
    for (int d = 0; d < HD; ++d) {
        fk[d] = s_K[s][d];
        fv[d] = s_V[s][d];
    }
}

template <int HD>
__global__ void k_ds11_mpersist_bwd(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ w_surp,
    const float* __restrict__ b_surp,
    const float* __restrict__ p_anchor,
    const float* __restrict__ final_k,
    const float* __restrict__ final_v,
    const float* __restrict__ lse_read,
    const float* __restrict__ surp_tape,
    const int*   __restrict__ undo_slot,
    const int*   __restrict__ undo_tok,
    const float* __restrict__ undo_lse_route,
    const float* __restrict__ undo_occ_pen,
    const float* __restrict__ undo_k,
    const float* __restrict__ undo_v,
    const float* __restrict__ dout,
    const float* __restrict__ dfinal_k,
    const float* __restrict__ dfinal_v,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    float* __restrict__ dk0,
    float* __restrict__ dv0,
    float* __restrict__ dw_surp,
    float* __restrict__ db_surp,
    float ste_scale,
    int B, int T, int H, int n_chunks)
{
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int s = threadIdx.x; // 0..63 (1 thread per slot!)

    __shared__ float s_K[DS11_SLOTS][HD + 1];
    __shared__ float s_V[DS11_SLOTS][HD + 1];
    __shared__ float s_dk_acc[DS11_CHUNK][HD + 1];
    __shared__ float s_dv_acc[DS11_CHUNK][HD + 1];
    __shared__ float s_q[HD];
    __shared__ float s_k[HD];
    __shared__ float s_v[HD];
    __shared__ float s_dhat_v[HD];
    __shared__ float s_dk_slot[HD];
    __shared__ float s_dv_slot[HD];
    __shared__ float s_attn[DS11_SLOTS];
    __shared__ float s_da[DS11_SLOTS];
    __shared__ float s_dz[DS11_SLOTS];
    __shared__ float s_p[DS11_SLOTS];
    __shared__ float s_dlogit[DS11_SLOTS];
    __shared__ float s_dsurp[DS11_CHUNK];
    __shared__ float s_dg_eff;

    const float inv_sqrt_hd = rsqrtf((float)HD);
    const float inv_tau     = 4.0f * inv_sqrt_hd;

    const float* fk = final_k + ((size_t)bh * DS11_SLOTS + s) * HD;
    const float* fv = final_v + ((size_t)bh * DS11_SLOTS + s) * HD;

    float dK_reg[HD];
    float dV_reg[HD];
    #pragma unroll
    for (int d = 0; d < HD; ++d) {
        s_K[s][d] = fk[d];
        s_V[s][d] = fv[d];
        dK_reg[d] = (dfinal_k != nullptr) ? dfinal_k[((size_t)bh * DS11_SLOTS + s) * HD + d] : 0.0f;
        dV_reg[d] = (dfinal_v != nullptr) ? dfinal_v[((size_t)bh * DS11_SLOTS + s) * HD + d] : 0.0f;
    }
    __syncthreads();

    float ws = w_surp[h];
    float bs = b_surp[h];
    int max_events = n_chunks * DS11_KW;

    for (int c = n_chunks - 1; c >= 0; --c) {
        int t0 = c * DS11_CHUNK;
        int clen = min(DS11_CHUNK, T - t0);

        if (s < HD) {
            for (int u = 0; u < clen; ++u) {
                s_dk_acc[u][s] = 0.0f;
                s_dv_acc[u][s] = 0.0f;
            }
        }
        if (s < DS11_CHUNK) {
            s_dsurp[s] = 0.0f;
        }
        __syncthreads();

        // Step A: Pop Undo-Log in exact reverse chronological order (m = KW - 1 .. 0)
        for (int m = DS11_KW - 1; m >= 0; --m) {
            int ev = c * DS11_KW + m;
            size_t ev_g = (size_t)bh * max_events + ev;
            int win = undo_slot[ev_g];
            if (win < 0) continue;

            int t = undo_tok[ev_g];
            int u = t - t0;
            size_t base = (((size_t)b * T + t) * H + h) * HD;

            // Bit-exact restoration of overwritten (s_K[win], s_V[win]) before write ev
            if (s < HD) {
                s_K[win][s] = undo_k[ev_g * HD + s];
                s_V[win][s] = undo_v[ev_g * HD + s];
                s_k[s] = k[base + s];
                s_v[s] = v[base + s];
            }
            __syncthreads();

            float dot_k = 0.0f;
            #pragma unroll
            for (int d = 0; d < HD; ++d) dot_k += s_k[d] * s_K[s][d];
            float rlogit = inv_tau * dot_k - undo_occ_pen[ev_g * DS11_SLOTS + s];
            float p_s = expf(rlogit - undo_lse_route[ev_g]);
            s_p[s] = p_s;
            __syncthreads();

            float p_win = s_p[win];
            float surp_t = surp_tape[(size_t)bh * T + t];
            float g_t = 1.0f / (1.0f + expf(-(ws * surp_t + bs)));
            float ste_factor = (p_anchor != nullptr)
                ? (1.0f + ste_scale * (p_win - p_anchor[ev_g]))
                : 1.0f;
            float g_eff = g_t * ste_factor;

            if (s == win) {
                float dg = 0.0f;
                #pragma unroll
                for (int d = 0; d < HD; ++d) {
                    float dk_d = dK_reg[d];
                    float dv_d = dV_reg[d];
                    s_dk_slot[d] = dk_d;
                    s_dv_slot[d] = dv_d;
                    dg += dk_d * (s_k[d] - s_K[win][d]) + dv_d * (s_v[d] - s_V[win][d]);
                    dK_reg[d] = (1.0f - g_eff) * dk_d;
                    dV_reg[d] = (1.0f - g_eff) * dv_d;
                }
                s_dg_eff = dg;
            }
            __syncthreads();

            float dg_eff = s_dg_eff;
            if (s == 0) {
                float dg_t = dg_eff * ste_factor;
                float dz_surp = dg_t * g_t * (1.0f - g_t);
                atomicAdd(&dw_surp[h], dz_surp * surp_t);
                atomicAdd(&db_surp[h], dz_surp);
                s_dsurp[u] += dz_surp * ws;
            }

            float dp_win = dg_eff * g_t * ste_scale;
            float dlogit_s = dp_win * p_win * ((s == win ? 1.0f : 0.0f) - p_s);
            s_dlogit[s] = dlogit_s;
            __syncthreads();

            if (s < HD) {
                float dk_route = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < DS11_SLOTS; ++sl) dk_route += s_dlogit[sl] * s_K[sl][s];
                s_dk_acc[u][s] += g_eff * s_dk_slot[s] + inv_tau * dk_route;
                s_dv_acc[u][s] += g_eff * s_dv_slot[s];
            }

            // STE dg_K routing gradient into all 64 pre-write slot keys
            #pragma unroll
            for (int d = 0; d < HD; ++d) {
                dK_reg[d] += inv_tau * dlogit_s * s_k[d];
            }
            __syncthreads();
        }

        // Step B: Backprop chunk c's parallel readouts against restored chunk-start (s_K, s_V)
        for (int u = clen - 1; u >= 0; --u) {
            int t = t0 + u;
            size_t ab_idx = ((size_t)b * T + t) * H + h;
            size_t base = ab_idx * HD;

            if (s < HD) {
                s_q[s] = q[base + s];
                s_v[s] = v[base + s];
                dk[base + s] = s_dk_acc[u][s];
            }
            __syncthreads();

            float z_s = 0.0f;
            #pragma unroll
            for (int d = 0; d < HD; ++d) z_s += s_q[d] * s_K[s][d];
            z_s *= inv_sqrt_hd;
            float a_s = expf(z_s - lse_read[(size_t)bh * T + t]);
            s_attn[s] = a_s;
            __syncthreads();

            if (s < HD) {
                float hv = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < DS11_SLOTS; ++sl) hv += s_attn[sl] * s_V[sl][s];
                float err_d = s_v[s] - hv;
                float sp = fmaxf(surp_tape[(size_t)bh * T + t], 1e-12f);
                float de_d = s_dsurp[u] * (err_d / sp);
                dv[base + s] = s_dv_acc[u][s] + de_d;
                s_dhat_v[s]  = dout[base + s] - de_d;
            }
            __syncthreads();

            float da_s = 0.0f;
            #pragma unroll
            for (int d = 0; d < HD; ++d) {
                float dhv = s_dhat_v[d];
                dV_reg[d] += a_s * dhv;
                da_s += dhv * s_V[s][d];
            }
            s_da[s] = da_s;
            __syncthreads();

            float dot_a = 0.0f;
            #pragma unroll
            for (int sl = 0; sl < DS11_SLOTS; ++sl) dot_a += s_attn[sl] * s_da[sl];
            float dz_s = a_s * (da_s - dot_a) * inv_sqrt_hd;
            s_dz[s] = dz_s;
            __syncthreads();

            if (s < HD) {
                float dq_d = 0.0f;
                #pragma unroll
                for (int sl = 0; sl < DS11_SLOTS; ++sl) dq_d += s_dz[sl] * s_K[sl][s];
                dq[base + s] = dq_d;
            }

            #pragma unroll
            for (int d = 0; d < HD; ++d) {
                dK_reg[d] += dz_s * s_q[d];
            }
            __syncthreads();
        }
    }

    // Accumulate gradients into initial slot bank (K0, V0)
    float* dk0_s = dk0 + ((size_t)h * DS11_SLOTS + s) * HD;
    float* dv0_s = dv0 + ((size_t)h * DS11_SLOTS + s) * HD;
    #pragma unroll
    for (int d = 0; d < HD; ++d) {
        atomicAdd(&dk0_s[d], dK_reg[d]);
        atomicAdd(&dv0_s[d], dV_reg[d]);
    }
}

} // namespace

// =============================================================================
// C FFI Entry Points
// =============================================================================

extern "C" {

void galois_cuda_ds11_qaks_shift_fwd_f32(
    const float* k, const float* q, const float* theta_raw,
    float* k_out, float* inv_norm, int B, int T, int H, int HD)
{
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (HD == 32) {
        k_ds11_qaks_shift_fwd<32><<<blocks, threads>>>(k, q, theta_raw, k_out, inv_norm, B, T, H);
    } else {
        k_ds11_qaks_shift_fwd<64><<<blocks, threads>>>(k, q, theta_raw, k_out, inv_norm, B, T, H);
    }
}

void galois_cuda_ds11_qaks_shift_bwd_f32(
    const float* k, const float* q, const float* k_out, const float* inv_norm,
    const float* theta_raw, const float* dk_out,
    float* dk, float* dq_accum, float* dtheta_raw, int B, int T, int H, int HD)
{
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (HD == 32) {
        k_ds11_qaks_shift_bwd<32><<<blocks, threads>>>(
            k, q, k_out, inv_norm, theta_raw, dk_out, dk, dq_accum, dtheta_raw, B, T, H);
    } else {
        k_ds11_qaks_shift_bwd<64><<<blocks, threads>>>(
            k, q, k_out, inv_norm, theta_raw, dk_out, dk, dq_accum, dtheta_raw, B, T, H);
    }
}

void galois_cuda_ds11_qaks_swiglu_fwd_f32(
    const float* k, const float* q, const float* gv,
    float* k_out, float* inv_norm, int B, int T, int H, int HD)
{
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (HD == 32) {
        k_ds11_qaks_swiglu_fwd<32><<<blocks, threads>>>(k, q, gv, k_out, inv_norm, B, T, H);
    } else {
        k_ds11_qaks_swiglu_fwd<64><<<blocks, threads>>>(k, q, gv, k_out, inv_norm, B, T, H);
    }
}

void galois_cuda_ds11_qaks_swiglu_bwd_f32(
    const float* k, const float* q, const float* k_out, const float* inv_norm,
    const float* gv, const float* dk_out,
    float* dk, float* dq_accum, float* dgv, int B, int T, int H, int HD)
{
    int total = B * T * H;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (HD == 32) {
        k_ds11_qaks_swiglu_bwd<32><<<blocks, threads>>>(
            k, q, k_out, inv_norm, gv, dk_out, dk, dq_accum, dgv, B, T, H);
    } else {
        k_ds11_qaks_swiglu_bwd<64><<<blocks, threads>>>(
            k, q, k_out, inv_norm, gv, dk_out, dk, dq_accum, dgv, B, T, H);
    }
}

void galois_cuda_ds11_deltaflow_fwd_f32(
    const float* q, const float* k, const float* v,
    const float* alpha_sig, const float* beta_sig,
    const float* prev_s_ckpt, const float* gamma_flow,
    float* out, float* s_ckpt, float* s_final, float* res_norm,
    int B, int T, int H, int HD)
{
    int n_ckpt = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    if (HD == 32) {
        k_ds11_deltaflow_fwd<32><<<blocks, 32>>>(
            q, k, v, alpha_sig, beta_sig, prev_s_ckpt, gamma_flow,
            out, s_ckpt, s_final, res_norm, B, T, H, n_ckpt);
    } else {
        k_ds11_deltaflow_fwd<64><<<blocks, 64>>>(
            q, k, v, alpha_sig, beta_sig, prev_s_ckpt, gamma_flow,
            out, s_ckpt, s_final, res_norm, B, T, H, n_ckpt);
    }
}

void galois_cuda_ds11_deltaflow_bwd_f32(
    const float* q, const float* k, const float* v,
    const float* alpha_sig, const float* beta_sig,
    const float* prev_s_ckpt, const float* gamma_flow,
    const float* s_ckpt, const float* res_norm,
    const float* dout, const float* dres_norm,
    const float* ds_final, const float* ds_ckpt_in,
    float* dq, float* dk, float* dv,
    float* dalpha_sig, float* dbeta_sig,
    float* dprev_s_ckpt, float* dgamma_flow,
    int B, int T, int H, int HD)
{
    int n_ckpt = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    size_t scratch_elems = (size_t)blocks * DS11_CHUNK * HD * HD;
    float* scratch = ensure_buf(g_ds11_scratch, g_ds11_scratch_cap, scratch_elems);
    if (HD == 32) {
        k_ds11_deltaflow_bwd<32><<<blocks, 32>>>(
            q, k, v, alpha_sig, beta_sig, prev_s_ckpt, gamma_flow,
            s_ckpt, res_norm, dout, dres_norm, ds_final, ds_ckpt_in, scratch,
            dq, dk, dv, dalpha_sig, dbeta_sig, dprev_s_ckpt, dgamma_flow, B, T, H, n_ckpt);
    } else {
        k_ds11_deltaflow_bwd<64><<<blocks, 64>>>(
            q, k, v, alpha_sig, beta_sig, prev_s_ckpt, gamma_flow,
            s_ckpt, res_norm, dout, dres_norm, ds_final, ds_ckpt_in, scratch,
            dq, dk, dv, dalpha_sig, dbeta_sig, dprev_s_ckpt, dgamma_flow, B, T, H, n_ckpt);
    }
}

void galois_cuda_ds11_synapse_ttt_fwd_f32(
    const float* q, const float* k, const float* v,
    const float* alpha_sig, const float* eta_sig, const float* w0,
    float* out, float* w_ckpt, int B, int T, int H, int HD)
{
    int n_chunks = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    if (HD == 32) {
        k_ds11_synapse_ttt_fwd<32><<<blocks, 32>>>(
            q, k, v, alpha_sig, eta_sig, w0, out, w_ckpt, B, T, H, n_chunks);
    } else {
        k_ds11_synapse_ttt_fwd<64><<<blocks, 64>>>(
            q, k, v, alpha_sig, eta_sig, w0, out, w_ckpt, B, T, H, n_chunks);
    }
}

void galois_cuda_ds11_synapse_ttt_bwd_f32(
    const float* q, const float* k, const float* v,
    const float* alpha_sig, const float* eta_sig, const float* w0,
    const float* w_ckpt, const float* dout,
    float* dq, float* dk, float* dv,
    float* dalpha_sig, float* deta_sig, float* dw0,
    int B, int T, int H, int HD)
{
    int n_chunks = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    int stride = HD + 1;
    size_t smem_bytes = (size_t)(4 * HD * stride + 4 * DS11_CHUNK * stride + 2 * DS11_CHUNK * DS11_CHUNK + 2 * HD) * sizeof(float);
    if (HD == 32) {
        k_ds11_synapse_ttt_bwd<32><<<blocks, 32, smem_bytes>>>(
            q, k, v, alpha_sig, eta_sig, w0, w_ckpt, dout,
            dq, dk, dv, dalpha_sig, deta_sig, dw0, B, T, H, n_chunks);
    } else {
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(
                k_ds11_synapse_ttt_bwd<64>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)smem_bytes);
            attr_set = true;
        }
        k_ds11_synapse_ttt_bwd<64><<<blocks, 64, smem_bytes>>>(
            q, k, v, alpha_sig, eta_sig, w0, w_ckpt, dout,
            dq, dk, dv, dalpha_sig, deta_sig, dw0, B, T, H, n_chunks);
    }
}

void galois_cuda_ds11_mpersist_fwd_f32(
    const float* q, const float* k, const float* v,
    const float* k0, const float* v0,
    const float* w_surp, const float* b_surp, const float* p_anchor,
    float* out, float* final_k, float* final_v,
    float* lse_read, float* surp_tape,
    int* undo_slot, int* undo_tok, float* undo_lse_route, float* undo_occ_pen,
    float* undo_k, float* undo_v, float* p_star_out,
    float ste_scale, int B, int T, int H, int HD)
{
    int n_chunks = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    if (HD == 32) {
        k_ds11_mpersist_fwd<32><<<blocks, 64>>>(
            q, k, v, k0, v0, w_surp, b_surp, p_anchor,
            out, final_k, final_v, lse_read, surp_tape,
            undo_slot, undo_tok, undo_lse_route, undo_occ_pen,
            undo_k, undo_v, p_star_out, ste_scale, B, T, H, n_chunks);
    } else {
        k_ds11_mpersist_fwd<64><<<blocks, 64>>>(
            q, k, v, k0, v0, w_surp, b_surp, p_anchor,
            out, final_k, final_v, lse_read, surp_tape,
            undo_slot, undo_tok, undo_lse_route, undo_occ_pen,
            undo_k, undo_v, p_star_out, ste_scale, B, T, H, n_chunks);
    }
}

void galois_cuda_ds11_mpersist_bwd_f32(
    const float* q, const float* k, const float* v,
    const float* w_surp, const float* b_surp, const float* p_anchor,
    const float* final_k, const float* final_v,
    const float* lse_read, const float* surp_tape,
    const int* undo_slot, const int* undo_tok,
    const float* undo_lse_route, const float* undo_occ_pen,
    const float* undo_k, const float* undo_v,
    const float* dout, const float* dfinal_k, const float* dfinal_v,
    float* dq, float* dk, float* dv,
    float* dk0, float* dv0, float* dw_surp, float* db_surp,
    float ste_scale, int B, int T, int H, int HD)
{
    int n_chunks = (T + DS11_CHUNK - 1) / DS11_CHUNK;
    int blocks = B * H;
    if (HD == 32) {
        k_ds11_mpersist_bwd<32><<<blocks, 64>>>(
            q, k, v, w_surp, b_surp, p_anchor, final_k, final_v,
            lse_read, surp_tape, undo_slot, undo_tok, undo_lse_route, undo_occ_pen,
            undo_k, undo_v, dout, dfinal_k, dfinal_v,
            dq, dk, dv, dk0, dv0, dw_surp, db_surp, ste_scale, B, T, H, n_chunks);
    } else {
        k_ds11_mpersist_bwd<64><<<blocks, 64>>>(
            q, k, v, w_surp, b_surp, p_anchor, final_k, final_v,
            lse_read, surp_tape, undo_slot, undo_tok, undo_lse_route, undo_occ_pen,
            undo_k, undo_v, dout, dfinal_k, dfinal_v,
            dq, dk, dv, dk0, dv0, dw_surp, db_surp, ste_scale, B, T, H, n_chunks);
    }
}

} // extern "C"

// =============================================================================
// 5. 4-Expert Key-Query Aligned Memory MoE Router Kernels (`MESKV x2 + MESTPR x2`)
// =============================================================================

__global__ void k_moe4_prep_fwd(
    const float* __restrict__ z_fam_raw,
    const float* __restrict__ b_fam,
    const float* __restrict__ k_kv,
    const float* __restrict__ q_kv,
    const float* __restrict__ beta_kv_raw,
    const float* __restrict__ q1_tpr,
    const float* __restrict__ w_kv_sh,
    const float* __restrict__ w_tpr_sh,
    float* __restrict__ probs4_out,       // [rows, 4]: (pk, skw, skr, str_r)
    float* __restrict__ beta_kv_routed,   // [rows, h_kv]
    float* __restrict__ gates_sum4_accum, // [4] optional atomic accumulator
    float b_fam_bal, float b_kv_bal, float b_tpr_bal,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= rows) return;

    int hd_kv = d_kv / h_kv;
    int n_pairs = h_kv >> 1;
    int d_te = d_tpr >> 1;

    float pk = 1.0f / (1.0f + expf(-(z_fam_raw[n] + b_fam[0] + b_fam_bal)));
    float pt = 1.0f - pk;

    const float* kk = k_kv + (size_t)n * d_kv;
    const float* qk = q_kv + (size_t)n * d_kv;
    float dot_kw = b_kv_bal;
    float dot_qr = b_kv_bal;
    for (int p = 0; p < n_pairs; ++p) {
        int c_ev = (2 * p) * hd_kv;
        int c_od = (2 * p + 1) * hd_kv;
        int w_off = p * hd_kv;
        for (int m = 0; m < hd_kv; ++m) {
            float wks = w_kv_sh[w_off + m];
            dot_kw += (kk[c_ev + m] + kk[c_od + m]) * wks;
            dot_qr += (qk[c_ev + m] + qk[c_od + m]) * wks;
        }
    }
    float skw = 1.0f / (1.0f + expf(-dot_kw));
    float skr = 1.0f / (1.0f + expf(-dot_qr));

    const float* qt = q1_tpr + (size_t)n * d_tpr;
    float dot_tr = b_tpr_bal;
    for (int j = 0; j < d_te; ++j) {
        dot_tr += (qt[j] + qt[d_te + j]) * w_tpr_sh[j];
    }
    float str_r = 1.0f / (1.0f + expf(-dot_tr));

    probs4_out[n * 4 + 0] = pk;
    probs4_out[n * 4 + 1] = skw;
    probs4_out[n * 4 + 2] = skr;
    probs4_out[n * 4 + 3] = str_r;

    // Negative-only shard write attenuation: never boosts noise tokens above beta_kv_raw!
    // Even heads -> MESKV #0, Odd heads -> MESKV #1 (each expert gets symmetric zero-decay + recency heads).
    float att0 = -2.0f * (1.0f - skw);
    float att1 = -2.0f * skw;
    for (int h = 0; h < h_kv; ++h) {
        beta_kv_routed[n * h_kv + h] = beta_kv_raw[n * h_kv + h] + (((h & 1) == 0) ? att0 : att1);
    }

    if (gates_sum4_accum != nullptr) {
        atomicAdd(&gates_sum4_accum[0], pk * skr);
        atomicAdd(&gates_sum4_accum[1], pk * (1.0f - skr));
        atomicAdd(&gates_sum4_accum[2], pt * str_r);
        atomicAdd(&gates_sum4_accum[3], pt * (1.0f - str_r));
    }
}

__global__ void k_moe4_combine_fwd(
    const float* __restrict__ y_kv,
    const float* __restrict__ y_tpr,
    const float* __restrict__ probs4,
    float* __restrict__ y_comb,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    int d = d_kv + d_tpr;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * d) return;

    int n = (int)(idx / d);
    int c = (int)(idx % d);
    int hd_kv = d_kv / h_kv;
    int d_te = d_tpr >> 1;

    float pk = probs4[n * 4 + 0];
    float skr = probs4[n * 4 + 2];
    float str_r = probs4[n * 4 + 3];
    float pt = 1.0f - pk;

    float val;
    if (c < d_kv) {
        int h = c / hd_kv;
        float g_kv = ((h & 1) == 0) ? (4.0f * pk * skr) : (4.0f * pk * (1.0f - skr));
        val = g_kv * y_kv[(size_t)n * d_kv + c];
    } else if (c < d_kv + d_te) {
        val = (4.0f * pt * str_r) * y_tpr[(size_t)n * d_tpr + (c - d_kv)];
    } else {
        val = (4.0f * pt * (1.0f - str_r)) * y_tpr[(size_t)n * d_tpr + (c - d_kv)];
    }
    y_comb[idx] = val;
}

__global__ void k_moe4_split_dy(
    const float* __restrict__ dy_comb,
    const float* __restrict__ probs4,
    float* __restrict__ dy_kv,
    float* __restrict__ dy_tpr,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    int d = d_kv + d_tpr;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)rows * d) return;

    int n = (int)(idx / d);
    int c = (int)(idx % d);
    int hd_kv = d_kv / h_kv;
    int d_te = d_tpr >> 1;

    float pk = probs4[n * 4 + 0];
    float skr = probs4[n * 4 + 2];
    float str_r = probs4[n * 4 + 3];
    float pt = 1.0f - pk;
    float dy = dy_comb[idx];

    if (c < d_kv) {
        int h = c / hd_kv;
        float g_kv = ((h & 1) == 0) ? (4.0f * pk * skr) : (4.0f * pk * (1.0f - skr));
        dy_kv[(size_t)n * d_kv + c] = g_kv * dy;
    } else if (c < d_kv + d_te) {
        dy_tpr[(size_t)n * d_tpr + (c - d_kv)] = (4.0f * pt * str_r) * dy;
    } else {
        dy_tpr[(size_t)n * d_tpr + (c - d_kv)] = (4.0f * pt * (1.0f - str_r)) * dy;
    }
}

__global__ void k_moe4_router_bwd(
    const float* __restrict__ dy_comb,
    const float* __restrict__ y_kv,
    const float* __restrict__ y_tpr,
    const float* __restrict__ probs4,
    const float* __restrict__ k_kv,
    const float* __restrict__ q_kv,
    const float* __restrict__ q1_tpr,
    const float* __restrict__ dbeta_kv_routed,
    const float* __restrict__ w_kv_sh,
    const float* __restrict__ w_tpr_sh,
    float* __restrict__ dz_fam_out,
    float* __restrict__ db_fam_accum,
    float* __restrict__ dw_kv_sh_accum,
    float* __restrict__ dw_tpr_sh_accum,
    float* __restrict__ dq_kv_inout,
    float* __restrict__ dk_kv_inout,
    float* __restrict__ dq1_tpr_inout,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= rows) return;

    int d = d_kv + d_tpr;
    int hd_kv = d_kv / h_kv;
    int n_pairs = h_kv >> 1;
    int d_te = d_tpr >> 1;

    float pk = probs4[n * 4 + 0];
    float skw = probs4[n * 4 + 1];
    float skr = probs4[n * 4 + 2];
    float str_r = probs4[n * 4 + 3];
    float pt = 1.0f - pk;

    const float* dyc = dy_comb + (size_t)n * d;
    const float* yk = y_kv + (size_t)n * d_kv;
    const float* yt = y_tpr + (size_t)n * d_tpr;

    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    for (int h = 0; h < h_kv; ++h) {
        int base_h = h * hd_kv;
        float acc = 0.0f;
        for (int m = 0; m < hd_kv; ++m) {
            acc += dyc[base_h + m] * yk[base_h + m];
        }
        if ((h & 1) == 0) dot0 += acc;
        else dot1 += acc;
    }
    for (int j = 0; j < d_te; ++j) {
        dot2 += dyc[d_kv + j] * yt[j];
        dot3 += dyc[d_kv + d_te + j] * yt[d_te + j];
    }
    float dg0 = 4.0f * dot0;
    float dg1 = 4.0f * dot1;
    float dg2 = 4.0f * dot2;
    float dg3 = 4.0f * dot3;

    float dp_kv = dg0 * skr + dg1 * (1.0f - skr) - dg2 * str_r - dg3 * (1.0f - str_r);
    float ds_kv0_r = pk * (dg0 - dg1);
    float ds_tpr0_r = pt * (dg2 - dg3);

    float s_ev = 0.0f, s_od = 0.0f;
    for (int h = 0; h < h_kv; ++h) {
        if ((h & 1) == 0) s_ev += dbeta_kv_routed[n * h_kv + h];
        else s_od += dbeta_kv_routed[n * h_kv + h];
    }
    float ds_kv0_w = 2.0f * (s_ev - s_od);

    float dz_fam = dp_kv * pk * pt;
    dz_fam_out[n] = dz_fam;
    atomicAdd(&db_fam_accum[0], dz_fam);

    float dz_kr = ds_kv0_r * skr * (1.0f - skr);
    float dz_kw = ds_kv0_w * skw * (1.0f - skw);
    const float* kk = k_kv + (size_t)n * d_kv;
    const float* qk = q_kv + (size_t)n * d_kv;
    float* dqk = dq_kv_inout + (size_t)n * d_kv;
    float* dkk = dk_kv_inout + (size_t)n * d_kv;

    for (int p = 0; p < n_pairs; ++p) {
        int c_ev = (2 * p) * hd_kv;
        int c_od = (2 * p + 1) * hd_kv;
        int w_off = p * hd_kv;
        for (int m = 0; m < hd_kv; ++m) {
            float wks = w_kv_sh[w_off + m];
            float uqr = qk[c_ev + m] + qk[c_od + m];
            float ukw = kk[c_ev + m] + kk[c_od + m];
            atomicAdd(&dw_kv_sh_accum[w_off + m], dz_kr * uqr + dz_kw * ukw);
            float gq = dz_kr * wks;
            float gk = dz_kw * wks;
            dqk[c_ev + m] += gq;
            dqk[c_od + m] += gq;
            dkk[c_ev + m] += gk;
            dkk[c_od + m] += gk;
        }
    }

    float dz_tr = ds_tpr0_r * str_r * (1.0f - str_r);
    const float* qt = q1_tpr + (size_t)n * d_tpr;
    float* dqt = dq1_tpr_inout + (size_t)n * d_tpr;
    for (int j = 0; j < d_te; ++j) {
        float wts = w_tpr_sh[j];
        float uqt = qt[j] + qt[d_te + j];
        atomicAdd(&dw_tpr_sh_accum[j], dz_tr * uqt);
        float gqt = dz_tr * wts;
        dqt[j] += gqt;
        dqt[d_te + j] += gqt;
    }
}

extern "C" {

void galois_cuda_moe4_prep_fwd_f32(
    const float* z_fam_raw, const float* b_fam,
    const float* k_kv, const float* q_kv, const float* beta_kv_raw,
    const float* q1_tpr, const float* w_kv_sh, const float* w_tpr_sh,
    float* probs4_out, float* beta_kv_routed, float* gates_sum4_accum,
    float b_fam_bal, float b_kv_bal, float b_tpr_bal,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    k_moe4_prep_fwd<<<(rows + 255) / 256, 256>>>(
        z_fam_raw, b_fam, k_kv, q_kv, beta_kv_raw, q1_tpr, w_kv_sh, w_tpr_sh,
        probs4_out, beta_kv_routed, gates_sum4_accum,
        b_fam_bal, b_kv_bal, b_tpr_bal, rows, d_kv, h_kv, d_tpr);
}

void galois_cuda_moe4_combine_fwd_f32(
    const float* y_kv, const float* y_tpr, const float* probs4,
    float* y_comb, int rows, int d_kv, int h_kv, int d_tpr)
{
    size_t tot = (size_t)rows * (d_kv + d_tpr);
    k_moe4_combine_fwd<<<(int)((tot + 255) / 256), 256>>>(
        y_kv, y_tpr, probs4, y_comb, rows, d_kv, h_kv, d_tpr);
}

void galois_cuda_moe4_split_dy_f32(
    const float* dy_comb, const float* probs4,
    float* dy_kv, float* dy_tpr, int rows, int d_kv, int h_kv, int d_tpr)
{
    size_t tot = (size_t)rows * (d_kv + d_tpr);
    k_moe4_split_dy<<<(int)((tot + 255) / 256), 256>>>(
        dy_comb, probs4, dy_kv, dy_tpr, rows, d_kv, h_kv, d_tpr);
}

void galois_cuda_moe4_router_bwd_f32(
    const float* dy_comb, const float* y_kv, const float* y_tpr, const float* probs4,
    const float* k_kv, const float* q_kv, const float* q1_tpr,
    const float* dbeta_kv_routed, const float* w_kv_sh, const float* w_tpr_sh,
    float* dz_fam_out, float* db_fam_accum, float* dw_kv_sh_accum, float* dw_tpr_sh_accum,
    float* dq_kv_inout, float* dk_kv_inout, float* dq1_tpr_inout,
    int rows, int d_kv, int h_kv, int d_tpr)
{
    k_moe4_router_bwd<<<(rows + 255) / 256, 256>>>(
        dy_comb, y_kv, y_tpr, probs4, k_kv, q_kv, q1_tpr,
        dbeta_kv_routed, w_kv_sh, w_tpr_sh,
        dz_fam_out, db_fam_accum, dw_kv_sh_accum, dw_tpr_sh_accum,
        dq_kv_inout, dk_kv_inout, dq1_tpr_inout,
        rows, d_kv, h_kv, d_tpr);
}

} // extern "C"
