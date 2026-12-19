#pragma once
#include "00/common.cuh"

namespace {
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


} // namespace
