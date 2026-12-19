#pragma once
#include "00/common.cuh"

// =============================================================================

#define TPR_CHUNK 16
#define TPR_CKPT_EVERY 1

__device__ __forceinline__ void store_bf16_16(__nv_bfloat16* dst, const float* src) {
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    __nv_bfloat162 p[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = __floats2bfloat162_rn(src[2 * i], src[2 * i + 1]);
    }
    const uint4* p4 = reinterpret_cast<const uint4*>(p);
    dst4[0] = p4[0];
    dst4[1] = p4[1];
}

__device__ __forceinline__ void load_bf16_16(const __nv_bfloat16* src, float* dst) {
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4 u[2];
    u[0] = src4[0];
    u[1] = src4[1];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 f2 = __bfloat1622float2(p[i]);
        dst[2 * i]     = f2.x;
        dst[2 * i + 1] = f2.y;
    }
}

// =============================================================================
// 4. Tri-Delta TPR: High-Occupancy Split Chunkwise WY (hd=16, BF16 2-Chunk Ckpt)
//    - Forward: (m, a) half-warp layout, stores S_[c] in BF16 every 2 chunks
//    - Backward Pass 1 (scan): dS-only recurrence, stores dS in BF16 every 2 chunks
//    - Backward Pass 2 (grads): macro-chunk parallel (B*H*N_macro), ZERO atomics
// =============================================================================

__global__ void __launch_bounds__(256, 2) tri_delta_tpr_fwd_kernel(
    const float* __restrict__ r1,     // [B, T, H, 16] (L2-normalized)
    const float* __restrict__ r2,     // [B, T, H, 16] (L2-normalized)
    const float* __restrict__ q1,     // [B, T, H, 16] (L2-normalized)
    const float* __restrict__ q2,     // [B, T, H, 16] (L2-normalized)
    const float* __restrict__ f,      // [B, T, H, 16]
    const float* __restrict__ gamma,  // [B, T, H] in (0, 1)
    const float* __restrict__ beta,   // [B, T, H] in (0, 2)
    float* __restrict__ y,            // [B, T, H, 16]
    float* __restrict__ s_ckpt_f,     // [B*H, N_macro, 4096] packed bf16
    float* __restrict__ surp_out,     // optional [B, T, H] Delta-Residual surprisal (nullable)
    int B, int T, int H
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x; // 0..255
    int m = tid >> 4;      // 0..15 (also row i for 16x16 matrices)
    int a = tid & 15;      // 0..15 (also col j for 16x16 matrices)
    int D = H * 16;
    int n_c = (T + TPR_CHUNK - 1) / TPR_CHUNK;
    int n_macro = (n_c + TPR_CKPT_EVERY - 1) / TPR_CKPT_EVERY;
    __nv_bfloat16* s_ckpt = reinterpret_cast<__nv_bfloat16*>(s_ckpt_f);

    float s[16];
    #pragma unroll
    for (int bb = 0; bb < 16; ++bb) s[bb] = 0.0f;

    __shared__ float r1_s[16][16], r2_s[16][16], q1_s[16][16], q2_s[16][16], f_s[16][16];
    __shared__ float gam_s[16], bet_s[16], g_s[16], Gamma_s[16];
    __shared__ float P_s[16][16], H_s[16][16], U_s[16][16];
    __shared__ float D_s[16][16], L_s[16][16], Q_s[16][16];

    for (int c = 0; c < n_c; ++c) {
        int t0 = c * TPR_CHUNK;
        int clen = min(TPR_CHUNK, T - t0);

        // 1. Save BF16 checkpoint every TPR_CKPT_EVERY chunks in [a][m][bb] layout
        if ((c % TPR_CKPT_EVERY) == 0) {
            int mc = c / TPR_CKPT_EVERY;
            __nv_bfloat16* ck_base = s_ckpt + ((size_t)bh * n_macro + mc) * 4096;
            store_bf16_16(ck_base + (a * 16 + m) * 16, s);
        }

        // 2. Coalesced load of chunk inputs into SMEM
        if (m < clen) {
            size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
            r1_s[m][a] = r1[off];
            r2_s[m][a] = r2[off];
            q1_s[m][a] = q1[off];
            q2_s[m][a] = q2[off];
            f_s[m][a]  = f[off];
        }
        if (tid < clen) {
            size_t g_off = (size_t)(b * T + t0 + tid) * H + h;
            gam_s[tid] = gamma[g_off];
            bet_s[tid] = beta[g_off];
        }
        __syncthreads();

        // 3. Prefix log-decay + parallel S_[c] @ phi_k, S_[c] @ psi_k
        if (tid == 0) {
            float acc_g = 0.0f;
            for (int k = 0; k < clen; ++k) {
                acc_g += logf(fmaxf(gam_s[k], 1e-7f));
                g_s[k] = acc_g;
                Gamma_s[k] = expf(acc_g);
            }
        }
        for (int k = 0; k < clen; ++k) {
            float sr2 = 0.0f, sq2 = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < 16; ++bb) {
                sr2 += s[bb] * r2_s[k][bb];
                sq2 += s[bb] * q2_s[k][bb];
            }
            float vp = sr2 * r1_s[k][a];
            float vh = sq2 * q1_s[k][a];
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                vp += __shfl_down_sync(0xffffffff, vp, sh, 16);
                vh += __shfl_down_sync(0xffffffff, vh, sh, 16);
            }
            if (a == 0) {
                P_s[k][m] = vp;
                H_s[k][m] = vh;
            }
        }
        __syncthreads();

        // 4. 16x16 intra-chunk matrices D, L, Q
        if (m < clen && a < clen && a <= m) {
            float d_ij = (m == a) ? 1.0f : expf(g_s[m] - g_s[a]);
            D_s[m][a] = d_ij;
            float t1 = 0.0f, t2 = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                t1 += r1_s[a][d] * q1_s[m][d];
                t2 += r2_s[a][d] * q2_s[m][d];
            }
            Q_s[m][a] = t1 * t2;
            if (a < m) {
                float s1 = 0.0f, s2 = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    s1 += r1_s[a][d] * r1_s[m][d];
                    s2 += r2_s[a][d] * r2_s[m][d];
                }
                L_s[m][a] = bet_s[m] * d_ij * (s1 * s2);
            } else {
                L_s[m][a] = 1.0f;
            }
        } else {
            D_s[m][a] = 0.0f;
            L_s[m][a] = 0.0f;
            Q_s[m][a] = 0.0f;
        }
        __syncthreads();

        // 5. Lower-triangular forward substitution L U = B
        if (tid < 16) {
            for (int i = 0; i < clen; ++i) {
                float rhs = bet_s[i] * (f_s[i][tid] - Gamma_s[i] * P_s[i][tid]);
                for (int j = 0; j < i; ++j) {
                    rhs -= L_s[i][j] * U_s[j][tid];
                }
                U_s[i][tid] = rhs;
            }
        }
        __syncthreads();

        // 6. Parallel output readout Y (+ optional Delta-Residual surprisal)
        if (surp_out != nullptr) {
            float uv = (m < clen) ? U_s[m][a] : 0.0f;
            float fv = (m < clen) ? f_s[m][a] : 0.0f;
            float un2 = uv * uv;
            float fn2 = fv * fv;
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                un2 += __shfl_down_sync(0xffffffff, un2, sh, 16);
                fn2 += __shfl_down_sync(0xffffffff, fn2, sh, 16);
            }
            if (m < clen && a == 0) {
                surp_out[(size_t)(b * T + t0 + m) * H + h] = sqrtf(un2) / (sqrtf(fn2) + 1e-5f);
            }
        }
        if (m < clen) {
            float yv = Gamma_s[m] * H_s[m][a];
            for (int k = 0; k <= m; ++k) {
                yv += D_s[m][k] * Q_s[m][k] * U_s[k][a];
            }
            size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
            y[off] = yv;
        }

        // 7. Register-resident chunk state update S_[c+1]
        float g_last = Gamma_s[clen - 1];
        #pragma unroll
        for (int bb = 0; bb < 16; ++bb) s[bb] *= g_last;
        for (int k = 0; k < clen; ++k) {
            float coef = D_s[clen - 1][k] * U_s[k][m] * r1_s[k][a];
            #pragma unroll
            for (int bb = 0; bb < 16; ++bb) {
                s[bb] += coef * r2_s[k][bb];
            }
        }
        __syncthreads();
    }
}

