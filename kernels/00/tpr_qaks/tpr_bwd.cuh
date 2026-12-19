#pragma once
#include "00/common.cuh"

// Backward Pass 1: Lightweight dS-only reverse chunk recurrence (grid = B * H)
__global__ void __launch_bounds__(256, 2) tpr_bwd_scan_kernel(
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ dy,
    __nv_bfloat16* __restrict__ ds_ckpt, // [B*H, N_macro, 4096] in [a][m][bb] layout
    float* __restrict__ bwd_meta,        // [B*H, N_c, 1024] = dB(256), V(256), dP(256), dH(256)
    int B, int T, int H
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int m = tid >> 4;
    int a = tid & 15;
    int D = H * 16;
    int n_c = (T + TPR_CHUNK - 1) / TPR_CHUNK;
    int n_macro = (n_c + TPR_CKPT_EVERY - 1) / TPR_CKPT_EVERY;

    float ds[16];
    #pragma unroll
    for (int bb = 0; bb < 16; ++bb) ds[bb] = 0.0f;

    __shared__ float r1_s[16][16], r2_s[16][16], q1_s[16][16], q2_s[16][16], dy_s[16][16];
    __shared__ float gam_s[16], bet_s[16], g_s[16], Gamma_s[16];
    __shared__ float V_s[16][16], dU_s[16][16], dB_s[16][16], dP_s[16][16], dH_s[16][16];
    __shared__ float D_s[16][16], L_s[16][16], Q_s[16][16];

    for (int c = n_c - 1; c >= 0; --c) {
        int t0 = c * TPR_CHUNK;
        int clen = min(TPR_CHUNK, T - t0);
        size_t chunk_id = (size_t)bh * n_c + c;

        // 1. Save incoming dS_next at macro-chunk exit in BF16 [a][m][bb] layout
        if ((c % TPR_CKPT_EVERY) == (TPR_CKPT_EVERY - 1) || c == n_c - 1) {
            int mc = c / TPR_CKPT_EVERY;
            __nv_bfloat16* ds_base = ds_ckpt + ((size_t)bh * n_macro + mc) * 4096;
            store_bf16_16(ds_base + (a * 16 + m) * 16, ds);
        }

        // 2. Load chunk inputs
        if (m < clen) {
            size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
            r1_s[m][a] = r1[off];
            r2_s[m][a] = r2[off];
            q1_s[m][a] = q1[off];
            q2_s[m][a] = q2[off];
            dy_s[m][a] = dy[off];
        }
        if (tid < clen) {
            size_t g_off = (size_t)(b * T + t0 + tid) * H + h;
            gam_s[tid] = gamma[g_off];
            bet_s[tid] = beta[g_off];
        }
        __syncthreads();

        // 3. Prefix log-decay + V_s = dS_next @ phi
        if (tid == 0) {
            float acc_g = 0.0f;
            for (int k = 0; k < clen; ++k) {
                acc_g += logf(fmaxf(gam_s[k], 1e-7f));
                g_s[k] = acc_g;
                Gamma_s[k] = expf(acc_g);
            }
        }
        for (int k = 0; k < clen; ++k) {
            float dsr2 = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < 16; ++bb) dsr2 += ds[bb] * r2_s[k][bb];
            float vv = dsr2 * r1_s[k][a];
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) vv += __shfl_down_sync(0xffffffff, vv, sh, 16);
            if (a == 0) V_s[k][m] = vv;
        }
        __syncthreads();

        // 4. D_s, L_s, Q_s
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
            D_s[m][a] = 0.0f; L_s[m][a] = 0.0f; Q_s[m][a] = 0.0f;
        }
        __syncthreads();

        // 5. dU_s and dH_s
        if (m < clen) {
            float du = D_s[clen - 1][m] * V_s[m][a];
            for (int i = m; i < clen; ++i) du += D_s[i][m] * Q_s[i][m] * dy_s[i][a];
            dU_s[m][a] = du;
            dH_s[m][a] = Gamma_s[m] * dy_s[m][a];
        }
        __syncthreads();

        // 6. Upper-triangular solve L^T dB = dU
        if (tid < 16) {
            for (int i = clen - 1; i >= 0; --i) {
                float acc = dU_s[i][tid];
                for (int k = i + 1; k < clen; ++k) acc -= L_s[k][i] * dB_s[k][tid];
                dB_s[i][tid] = acc;
            }
        }
        __syncthreads();

        // 7. dP_s + write bwd_meta (dB, V, dP, dH)
        if (m < clen) {
            dP_s[m][a] = -bet_s[m] * Gamma_s[m] * dB_s[m][a];
        } else {
            dP_s[m][a] = 0.0f;
            dH_s[m][a] = 0.0f;
        }
        float* mb = bwd_meta + chunk_id * 1024;
        mb[0   + tid] = dB_s[m][a];
        mb[256 + tid] = V_s[m][a];
        mb[512 + tid] = dP_s[m][a];
        mb[768 + tid] = dH_s[m][a];
        __syncthreads();

        // 8. Update register-resident dS_[c]
        float g_last = Gamma_s[clen - 1];
        #pragma unroll
        for (int bb = 0; bb < 16; ++bb) ds[bb] *= g_last;
        for (int j = 0; j < clen; ++j) {
            float cp = dP_s[j][m] * r1_s[j][a];
            float ch = dH_s[j][m] * q1_s[j][a];
            #pragma unroll
            for (int bb = 0; bb < 16; ++bb) {
                ds[bb] += cp * r2_s[j][bb] + ch * q2_s[j][bb];
            }
        }
        __syncthreads();
    }
}

// Backward Pass 2: Macro-Chunk Parallel Zero-Atomic Gradient Kernel (grid = B * H * N_macro)
__global__ void tpr_bwd_grads_kernel(
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ f,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ s_ckpt_f,   // [B*H, N_macro, 4096] packed bf16
    const float* __restrict__ dy,
    const __nv_bfloat16* __restrict__ ds_ckpt, // [B*H, N_macro, 4096]
    const float* __restrict__ bwd_meta,        // [B*H, N_c, 1024]
    float* __restrict__ dr1,
    float* __restrict__ dr2,
    float* __restrict__ dq1,
    float* __restrict__ dq2,
    float* __restrict__ df,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int B, int T, int H
) {
    int n_c = (T + TPR_CHUNK - 1) / TPR_CHUNK;
    int n_macro = (n_c + TPR_CKPT_EVERY - 1) / TPR_CKPT_EVERY;
    int macro_id = blockIdx.x;
    int bh = macro_id / n_macro;
    int mc = macro_id % n_macro;
    int b = bh / H;
    int h = bh % H;
    int c0 = mc * TPR_CKPT_EVERY;
    int n_sub = min(TPR_CKPT_EVERY, n_c - c0);
    int tid = threadIdx.x;
    int m = tid >> 4;
    int a = tid & 15;
    int wid = tid >> 5;
    int lane = tid & 31;
    int D = H * 16;

    const __nv_bfloat16* s_ckpt_base = reinterpret_cast<const __nv_bfloat16*>(s_ckpt_f) + (size_t)macro_id * 4096;
    const __nv_bfloat16* ds_ckpt_base = ds_ckpt + (size_t)macro_id * 4096;

    __shared__ float r1_s[16][16], r2_s[16][16], q1_s[16][16], q2_s[16][16], f_s[16][16], dy_s[16][16];
    __shared__ float gam_s[16], bet_s[16], g_s[16], Gamma_s[16], dg_s[16], dbet_s[16];
    __shared__ float U_s[16][16], P_s[16][16], H_s[16][16], V_s[16][16];
    __shared__ float dB_s[16][16], dP_s[16][16], dH_s[16][16];
    __shared__ float D_s[16][16], L_s[16][16];
    __shared__ float dr1_s[16][16], dr2_s[16][16], dq1_s[16][16], dq2_s[16][16];
    __shared__ float warp_ds_dot[8];
#if TPR_CKPT_EVERY > 1
    __shared__ __nv_bfloat16 sub_state_bf16[4096]; // 8 KB: holds S_[c0+1] during k=1, then dS_[c0+1] during k=0
#endif

    __shared__ union {
        struct {
            float s1[16][16], s2[16][16], t1[16][16], t2[16][16];
            float Q[16][16], dL[16][16], dK[16][16], dQ[16][16];
        } gram;
        struct {
            float S_tile[8][16][16];
            float dS_tile[8][16][16];
        } tiles;
    } sm;

#if TPR_CKPT_EVERY > 1
    // If n_sub == 2, advance S_[c0] -> S_[c0+1] once and store into sub_state_bf16
    if (n_sub == 2) {
        int t0 = c0 * TPR_CHUNK;
        float s[16];
        load_bf16_16(s_ckpt_base + (a * 16 + m) * 16, s);

        size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
        r1_s[m][a] = r1[off];
        r2_s[m][a] = r2[off];
        f_s[m][a]  = f[off];
        if (tid < TPR_CHUNK) {
            size_t g_off = (size_t)(b * T + t0 + tid) * H + h;
            gam_s[tid] = gamma[g_off];
            bet_s[tid] = beta[g_off];
        }
        __syncthreads();

        if (tid == 0) {
            float acc_g = 0.0f;
            for (int k = 0; k < TPR_CHUNK; ++k) {
                acc_g += logf(fmaxf(gam_s[k], 1e-7f));
                g_s[k] = acc_g;
                Gamma_s[k] = expf(acc_g);
            }
        }
        for (int k = 0; k < TPR_CHUNK; ++k) {
            float sr2 = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < 16; ++bb) sr2 += s[bb] * r2_s[k][bb];
            float vp = sr2 * r1_s[k][a];
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) vp += __shfl_down_sync(0xffffffff, vp, sh, 16);
            if (a == 0) P_s[k][m] = vp;
        }
        __syncthreads();

        if (a <= m) {
            float d_ij = (m == a) ? 1.0f : expf(g_s[m] - g_s[a]);
            D_s[m][a] = d_ij;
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
            D_s[m][a] = 0.0f; L_s[m][a] = 0.0f;
        }
        __syncthreads();

        if (tid < 16) {
            for (int i = 0; i < TPR_CHUNK; ++i) {
                float rhs = bet_s[i] * (f_s[i][tid] - Gamma_s[i] * P_s[i][tid]);
                for (int j = 0; j < i; ++j) rhs -= L_s[i][j] * U_s[j][tid];
                U_s[i][tid] = rhs;
            }
        }
        __syncthreads();

        float g_last = Gamma_s[TPR_CHUNK - 1];
        #pragma unroll
        for (int bb = 0; bb < 16; ++bb) s[bb] *= g_last;
        for (int k = 0; k < TPR_CHUNK; ++k) {
            float coef = D_s[TPR_CHUNK - 1][k] * U_s[k][m] * r1_s[k][a];
            #pragma unroll
            for (int bb = 0; bb < 16; ++bb) s[bb] += coef * r2_s[k][bb];
        }
        store_bf16_16(sub_state_bf16 + (a * 16 + m) * 16, s);
        __syncthreads();
    }
#endif

    // Process sub-chunks k = n_sub - 1 down to 0
    for (int k = n_sub - 1; k >= 0; --k) {
        int c = c0 + k;
        int t0 = c * TPR_CHUNK;
        int clen = min(TPR_CHUNK, T - t0);
        size_t chunk_id = (size_t)bh * n_c + c;
        const float* mb = bwd_meta + chunk_id * 1024;
#if TPR_CKPT_EVERY > 1
        const __nv_bfloat16* s_src  = (k == 1) ? sub_state_bf16 : s_ckpt_base;
        const __nv_bfloat16* ds_src = (k == n_sub - 1) ? ds_ckpt_base : sub_state_bf16;
#else
        const __nv_bfloat16* s_src  = s_ckpt_base;
        const __nv_bfloat16* ds_src = ds_ckpt_base;
#endif

        // 1. Load chunk inputs + bwd_meta
        if (m < clen) {
            size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
            r1_s[m][a] = r1[off];
            r2_s[m][a] = r2[off];
            q1_s[m][a] = q1[off];
            q2_s[m][a] = q2[off];
            f_s[m][a]  = f[off];
            dy_s[m][a] = dy[off];
        }
        dB_s[m][a] = mb[0   + tid];
        V_s[m][a]  = mb[256 + tid];
        dP_s[m][a] = mb[512 + tid];
        dH_s[m][a] = mb[768 + tid];
        if (tid < clen) {
            size_t g_off = (size_t)(b * T + t0 + tid) * H + h;
            gam_s[tid] = gamma[g_off];
            bet_s[tid] = beta[g_off];
        }
        __syncthreads();

        // 2. Prefix log-decay + P_s, H_s from S_[c]
        if (tid == 0) {
            float acc_g = 0.0f;
            for (int i = 0; i < clen; ++i) {
                acc_g += logf(fmaxf(gam_s[i], 1e-7f));
                g_s[i] = acc_g;
                Gamma_s[i] = expf(acc_g);
            }
        }
        {
            float s[16];
            load_bf16_16(s_src + (a * 16 + m) * 16, s);
            __syncthreads();
            for (int i = 0; i < clen; ++i) {
                float sr2 = 0.0f, sq2 = 0.0f;
                #pragma unroll
                for (int bb = 0; bb < 16; ++bb) {
                    sr2 += s[bb] * r2_s[i][bb];
                    sq2 += s[bb] * q2_s[i][bb];
                }
                float vp = sr2 * r1_s[i][a];
                float vh = sq2 * q1_s[i][a];
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    vp += __shfl_down_sync(0xffffffff, vp, sh, 16);
                    vh += __shfl_down_sync(0xffffffff, vh, sh, 16);
                }
                if (a == 0) {
                    P_s[i][m] = vp;
                    H_s[i][m] = vh;
                }
            }
        }
        __syncthreads();

        // 3. Recompute D_s, L_s, U_s
        if (m < clen && a < clen && a <= m) {
            float d_ij = (m == a) ? 1.0f : expf(g_s[m] - g_s[a]);
            D_s[m][a] = d_ij;
            float t1 = 0.0f, t2 = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                t1 += r1_s[a][d] * q1_s[m][d];
                t2 += r2_s[a][d] * q2_s[m][d];
            }
            sm.gram.t1[m][a] = t1;
            sm.gram.t2[m][a] = t2;
            sm.gram.Q[m][a]  = t1 * t2;
            if (a < m) {
                float s1 = 0.0f, s2 = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    s1 += r1_s[a][d] * r1_s[m][d];
                    s2 += r2_s[a][d] * r2_s[m][d];
                }
                sm.gram.s1[m][a] = s1;
                sm.gram.s2[m][a] = s2;
                L_s[m][a] = bet_s[m] * d_ij * (s1 * s2);
            } else {
                sm.gram.s1[m][a] = 0.0f; sm.gram.s2[m][a] = 0.0f;
                L_s[m][a] = 1.0f;
            }
        } else {
            D_s[m][a] = 0.0f; L_s[m][a] = 0.0f;
            sm.gram.t1[m][a] = 0.0f; sm.gram.t2[m][a] = 0.0f; sm.gram.Q[m][a] = 0.0f;
            sm.gram.s1[m][a] = 0.0f; sm.gram.s2[m][a] = 0.0f;
        }
        __syncthreads();

        if (tid < 16) {
            for (int i = 0; i < clen; ++i) {
                float rhs = bet_s[i] * (f_s[i][tid] - Gamma_s[i] * P_s[i][tid]);
                for (int j = 0; j < i; ++j) rhs -= L_s[i][j] * U_s[j][tid];
                U_s[i][tid] = rhs;
            }
        }
        __syncthreads();

        // 4. Phase A: dQ, dL, dK, df
        if (m < clen && a < clen && a <= m) {
            float cij = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) cij += dy_s[m][d] * U_s[a][d];
            sm.gram.dQ[m][a] = D_s[m][a] * cij;
            if (a < m) {
                float dL_ij = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) dL_ij -= dB_s[m][d] * U_s[a][d];
                sm.gram.dL[m][a] = dL_ij;
                sm.gram.dK[m][a] = bet_s[m] * D_s[m][a] * dL_ij;
            } else {
                sm.gram.dL[m][a] = 0.0f; sm.gram.dK[m][a] = 0.0f;
            }
        } else {
            sm.gram.dQ[m][a] = 0.0f; sm.gram.dL[m][a] = 0.0f; sm.gram.dK[m][a] = 0.0f;
        }
        if (m < clen) {
            size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
            df[off] = bet_s[m] * dB_s[m][a];
        }
        __syncthreads();

        // 5. Base dg_s, dbet_s, and Gram -> dr1_s, dr2_s, dq1_s, dq2_s
        if (tid < clen) {
            int i = tid;
            float dg = 0.0f, db = 0.0f;
            if (i == clen - 1) {
                for (int j = 0; j < clen; ++j) {
                    float vu = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) vu += V_s[j][d] * U_s[j][d];
                    dg += D_s[clen - 1][j] * vu;
                }
            }
            {
                float vu = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) vu += V_s[i][d] * U_s[i][d];
                dg -= D_s[clen - 1][i] * vu;
            }
            float h_dy = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) h_dy += H_s[i][d] * dy_s[i][d];
            dg += Gamma_s[i] * h_dy;
            for (int j = 0; j <= i; ++j) dg += sm.gram.dQ[i][j] * sm.gram.Q[i][j];
            for (int k_i = i; k_i < clen; ++k_i) dg -= sm.gram.dQ[k_i][i] * sm.gram.Q[k_i][i];
            for (int j = 0; j < i; ++j) {
                float kij = sm.gram.s1[i][j] * sm.gram.s2[i][j];
                dg += sm.gram.dK[i][j] * kij;
                db += sm.gram.dL[i][j] * D_s[i][j] * kij;
            }
            for (int k_i = i + 1; k_i < clen; ++k_i) {
                dg -= sm.gram.dK[k_i][i] * (sm.gram.s1[k_i][i] * sm.gram.s2[k_i][i]);
            }
            float db_p = 0.0f, db_fp = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                db_p  += dB_s[i][d] * P_s[i][d];
                db_fp += dB_s[i][d] * (f_s[i][d] - Gamma_s[i] * P_s[i][d]);
            }
            dg -= bet_s[i] * Gamma_s[i] * db_p;
            db += db_fp;
            dg_s[i] = dg;
            dbet_s[i] = db;
        }

        if (m < clen) {
            float gr1 = 0.0f, gr2 = 0.0f, gq1 = 0.0f, gq2 = 0.0f;
            for (int j = 0; j < m; ++j) {
                float dk = sm.gram.dK[m][j];
                gr1 += dk * sm.gram.s2[m][j] * r1_s[j][a];
                gr2 += dk * sm.gram.s1[m][j] * r2_s[j][a];
            }
            for (int k_i = m + 1; k_i < clen; ++k_i) {
                float dk = sm.gram.dK[k_i][m];
                gr1 += dk * sm.gram.s2[k_i][m] * r1_s[k_i][a];
                gr2 += dk * sm.gram.s1[k_i][m] * r2_s[k_i][a];
            }
            for (int k_i = m; k_i < clen; ++k_i) {
                float dq = sm.gram.dQ[k_i][m];
                gr1 += dq * sm.gram.t2[k_i][m] * q1_s[k_i][a];
                gr2 += dq * sm.gram.t1[k_i][m] * q2_s[k_i][a];
            }
            for (int j = 0; j <= m; ++j) {
                float dq = sm.gram.dQ[m][j];
                gq1 += dq * sm.gram.t2[m][j] * r1_s[j][a];
                gq2 += dq * sm.gram.t1[m][j] * r2_s[j][a];
            }
            dr1_s[m][a] = gr1;
            dr2_s[m][a] = gr2;
            dq1_s[m][a] = gq1;
            dq2_s[m][a] = gq2;
        }
        __syncthreads();

        // 6. Phase B: ZERO-ATOMIC S_[c] and dS_next contractions (8 warps x 2 slices of a)
        int j_loc = lane & 15;
        int half = lane >> 4;
        float dr2_acc[8], dq2_acc[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { dr2_acc[i] = 0.0f; dq2_acc[i] = 0.0f; }
        float ds_dot_acc = 0.0f;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int a_idx = wid + pass * 8;
            // Cooperative vectorized BF16->FP32 load (1 uint4 = 8 bf16 per lane -> 256 elements)
            const uint4* s4  = reinterpret_cast<const uint4*>(s_src  + a_idx * 256);
            const uint4* ds4 = reinterpret_cast<const uint4*>(ds_src + a_idx * 256);
            uint4 su = s4[lane];
            uint4 du = ds4[lane];
            const __nv_bfloat162* sp2 = reinterpret_cast<const __nv_bfloat162*>(&su);
            const __nv_bfloat162* dp2 = reinterpret_cast<const __nv_bfloat162*>(&du);
            float* st_f  = &sm.tiles.S_tile[wid][0][0] + lane * 8;
            float* dst_f = &sm.tiles.dS_tile[wid][0][0] + lane * 8;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 sf = __bfloat1622float2(sp2[q]);
                float2 df2 = __bfloat1622float2(dp2[q]);
                st_f[2 * q]      = sf.x;  st_f[2 * q + 1]  = sf.y;
                dst_f[2 * q]     = df2.x; dst_f[2 * q + 1] = df2.y;
                ds_dot_acc += sf.x * df2.x + sf.y * df2.y;
            }
            __syncwarp();

            float dr1_p = 0.0f, dq1_p = 0.0f;
            if (j_loc < clen) {
                float g_phi[8], g_psi[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) { g_phi[i] = 0.0f; g_psi[i] = 0.0f; }
                float d_last = D_s[clen - 1][j_loc];
                for (int mm = 0; mm < 16; ++mm) {
                    float dp_jm = dP_s[j_loc][mm];
                    float du_jm = d_last * U_s[j_loc][mm];
                    float dh_jm = dH_s[j_loc][mm];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int bb = half * 8 + i;
                        float sv = sm.tiles.S_tile[wid][mm][bb];
                        g_phi[i] += dp_jm * sv + du_jm * sm.tiles.dS_tile[wid][mm][bb];
                        g_psi[i] += dh_jm * sv;
                    }
                }
                float r1_ja = r1_s[j_loc][a_idx];
                float q1_ja = q1_s[j_loc][a_idx];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int bb = half * 8 + i;
                    dr1_p += g_phi[i] * r2_s[j_loc][bb];
                    dq1_p += g_psi[i] * q2_s[j_loc][bb];
                    dr2_acc[i] += g_phi[i] * r1_ja;
                    dq2_acc[i] += g_psi[i] * q1_ja;
                }
            }
            dr1_p += __shfl_xor_sync(0xffffffff, dr1_p, 16);
            dq1_p += __shfl_xor_sync(0xffffffff, dq1_p, 16);
            if (half == 0 && j_loc < clen) {
                dr1_s[j_loc][a_idx] += dr1_p;
                dq1_s[j_loc][a_idx] += dq1_p;
            }
            __syncwarp();
        }

        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) ds_dot_acc += __shfl_down_sync(0xffffffff, ds_dot_acc, sh);
        if (lane == 0) warp_ds_dot[wid] = ds_dot_acc;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int bb = half * 8 + i;
            sm.tiles.S_tile[wid][j_loc][bb]  = dr2_acc[i];
            sm.tiles.dS_tile[wid][j_loc][bb] = dq2_acc[i];
        }
        __syncthreads();

        if (tid == 0) {
            float tot_ds_s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot_ds_s += warp_ds_dot[w];
            dg_s[clen - 1] += Gamma_s[clen - 1] * tot_ds_s;
        }
        __syncthreads();

        if (tid < clen) {
            float suf = 0.0f;
            for (int i = tid; i < clen; ++i) suf += dg_s[i];
            size_t g_off = (size_t)(b * T + t0 + tid) * H + h;
            dgamma[g_off] = suf / fmaxf(gam_s[tid], 1e-7f);
            dbeta[g_off]  = dbet_s[tid];
        }

        if (m < clen) {
            float gr2 = dr2_s[m][a];
            float gq2 = dq2_s[m][a];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                gr2 += sm.tiles.S_tile[w][m][a];
                gq2 += sm.tiles.dS_tile[w][m][a];
            }
            size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
            dr1[off] = dr1_s[m][a];
            dr2[off] = gr2;
            dq1[off] = dq1_s[m][a];
            dq2[off] = gq2;
        }

#if TPR_CKPT_EVERY > 1
        // If k == 1 (going to k == 0 next), step dS back through chunk c0+1 into sub_state_bf16
        if (k == 1) {
            float ds[16];
            load_bf16_16(ds_ckpt_base + (a * 16 + m) * 16, ds);
            float g_last = Gamma_s[clen - 1];
            #pragma unroll
            for (int bb = 0; bb < 16; ++bb) ds[bb] *= g_last;
            for (int j = 0; j < clen; ++j) {
                float cp = dP_s[j][m] * r1_s[j][a];
                float ch = dH_s[j][m] * q1_s[j][a];
                #pragma unroll
                for (int bb = 0; bb < 16; ++bb) {
                    ds[bb] += cp * r2_s[j][bb] + ch * q2_s[j][bb];
                }
            }
            store_bf16_16(sub_state_bf16 + (a * 16 + m) * 16, ds);
            __syncthreads();
        }
#endif
    }
}

extern "C" {
void galois_cuda_tri_delta_tpr_fwd_f32(
    const float* r1, const float* r2, const float* q1, const float* q2, const float* f,
    const float* gamma, const float* beta, float* y, float* s_ckpt,
    int B, int T, int H
) {
    tri_delta_tpr_fwd_kernel<<<B * H, 256>>>(r1, r2, q1, q2, f, gamma, beta, y, s_ckpt, nullptr, B, T, H);
}

void galois_cuda_tri_delta_tpr_fwd_surp_f32(
    const float* r1, const float* r2, const float* q1, const float* q2, const float* f,
    const float* gamma, const float* beta, float* y, float* s_ckpt, float* surp_out,
    int B, int T, int H
) {
    tri_delta_tpr_fwd_kernel<<<B * H, 256>>>(r1, r2, q1, q2, f, gamma, beta, y, s_ckpt, surp_out, B, T, H);
}

void galois_cuda_tri_delta_tpr_bwd_f32(
    const float* r1, const float* r2, const float* q1, const float* q2, const float* f,
    const float* gamma, const float* beta, const float* s_ckpt, const float* dy,
    float* dr1, float* dr2, float* dq1, float* dq2, float* df, float* dgamma, float* dbeta,
    int B, int T, int H
) {
    int n_c = (T + TPR_CHUNK - 1) / TPR_CHUNK;
    int n_macro = (n_c + TPR_CKPT_EVERY - 1) / TPR_CKPT_EVERY;
    size_t n_chunks = (size_t)B * H * n_c;
    size_t n_macros = (size_t)B * H * n_macro;
    size_t ds_f32_elems = (n_macros * 4096 + 1) / 2; // bf16 packed in f32 slots
    size_t meta_elems = n_chunks * 1024;
    float* scratch = ensure_buf(g_arena_scratch, g_arena_scratch_cap, ds_f32_elems + meta_elems);
    __nv_bfloat16* ds_ckpt = reinterpret_cast<__nv_bfloat16*>(scratch);
    float* bwd_meta = scratch + ds_f32_elems;
    tpr_bwd_scan_kernel<<<B * H, 256>>>(
        r1, r2, q1, q2, gamma, beta, dy, ds_ckpt, bwd_meta, B, T, H
    );
    tpr_bwd_grads_kernel<<<(int)n_macros, 256>>>(
        r1, r2, q1, q2, f, gamma, beta, s_ckpt, dy, ds_ckpt, bwd_meta,
        dr1, dr2, dq1, dq2, df, dgamma, dbeta, B, T, H
    );
}

} // extern "C"
