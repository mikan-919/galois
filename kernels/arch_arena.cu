// kernels/arch_arena.cu — Custom CUDA C++ kernels for the 5-Architecture Arena:
//   1. DPB-FA        : Dual-Polarity Bilinear FlashAttention (ReLU^2 +/- channels, zero exp)
//   2. CREA          : Causal Resolvent Equilibrium Attention (Exact Nilpotent Fixed-Point + IFT Adjoint)
//   3. ASQE          : Adaptive Slot-Query Equilibrium (Active-Token Masked SDPA + Contractive Halting)
//   4. Tri-Delta TPR : 3rd-Order Kronecker Delta-Rule TPR (hd=16, 16x256 Register-Resident State)
//   5. WS-DPS        : Warp-Shift Differentiable Pushdown Scan (D=32 Warp-Shuffle Stack)

#include "common.cuh"

// =============================================================================
// Shared Helper: Per-Head L2 Normalization (for Tri-Delta TPR & ASQE)
// Layout: [B*T*H, hd]
// =============================================================================

__global__ void l2_norm_hd_fwd_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    float* __restrict__ inv_norm,
    int N, int hd, float eps
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * hd;
    float* yr = y + (size_t)row * hd;

    float v = (tid < hd) ? xr[tid] : 0.0f;
    float ss = v * v;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    __shared__ float smem[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot += smem[w];
        smem[0] = rsqrtf(tot + eps);
        inv_norm[row] = smem[0];
    }
    __syncthreads();
    float inv = smem[0];
    if (tid < hd) yr[tid] = v * inv;
}

__global__ void l2_norm_hd_bwd_kernel(
    const float* __restrict__ y,
    const float* __restrict__ inv_norm,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int N, int hd
) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const float* yr = y + (size_t)row * hd;
    const float* dyr = dy + (size_t)row * hd;
    float* dxr = dx + (size_t)row * hd;

    float yv = (tid < hd) ? yr[tid] : 0.0f;
    float dyv = (tid < hd) ? dyr[tid] : 0.0f;
    float dot = yv * dyv;
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
    __shared__ float smem[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (tid == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float tot = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot += smem[w];
        smem[0] = tot;
    }
    __syncthreads();
    float d = smem[0];
    float inv = inv_norm[row];
    if (tid < hd) dxr[tid] = inv * (dyv - yv * d);
}

// =============================================================================
// 1. DPB-FA: Dual-Polarity Bilinear FlashAttention (Zero exp!)
//    Layout: Q, K, V, O, O_pos, O_neg: [B, T, H, hd]
//            gamma: [H, hd]
//            Z_pos, Z_neg: [B, H, T]
// =============================================================================

#define DPB_TILE 32
#define DPB_MAX_HD 64

__global__ void dpb_fa_fwd_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ gamma,
    float* __restrict__ O,
    float* __restrict__ O_pos,
    float* __restrict__ O_neg,
    float* __restrict__ Z_pos,
    float* __restrict__ Z_neg,
    int B, int T, int H, int hd, float scale, float eps
) {
    int i = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int D = H * hd;

    __shared__ float q_s[DPB_MAX_HD];
    __shared__ float K_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float V_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float pp_s[DPB_TILE];
    __shared__ float pn_s[DPB_TILE];

    size_t q_off = ((size_t)(b * T + i) * D) + h * hd;
    if (tid < hd) q_s[tid] = Q[q_off + tid];
    __syncthreads();

    float acc_p = 0.0f;
    float acc_n = 0.0f;
    float zp = eps;
    float zn = eps;

    for (int j0 = 0; j0 <= i; j0 += DPB_TILE) {
        int tile_len = min(DPB_TILE, i - j0 + 1);
        for (int jj = 0; jj < tile_len; ++jj) {
            size_t kv_off = ((size_t)(b * T + j0 + jj) * D) + h * hd;
            if (tid < hd) {
                K_tile[jj][tid] = K[kv_off + tid];
                V_tile[jj][tid] = V[kv_off + tid];
            }
        }
        __syncthreads();

        if (tid < DPB_TILE) {
            if (tid < tile_len) {
                float s = 0.0f;
                for (int c = 0; c < hd; ++c) s += q_s[c] * K_tile[tid][c];
                s *= scale;
                float sp = (s > 0.0f) ? s : 0.0f;
                float sn = (s < 0.0f) ? -s : 0.0f;
                pp_s[tid] = sp * sp;
                pn_s[tid] = sn * sn;
            } else {
                pp_s[tid] = 0.0f;
                pn_s[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (tid < hd) {
            for (int jj = 0; jj < tile_len; ++jj) {
                float v = V_tile[jj][tid];
                acc_p += pp_s[jj] * v;
                acc_n += pn_s[jj] * v;
            }
        }
        for (int jj = 0; jj < tile_len; ++jj) {
            zp += pp_s[jj];
            zn += pn_s[jj];
        }
        __syncthreads();
    }

    if (tid == 0) {
        Z_pos[(size_t)bh * T + i] = zp;
        Z_neg[(size_t)bh * T + i] = zn;
    }
    if (tid < hd) {
        float op = acc_p / zp;
        float on = acc_n / zn;
        float g = gamma[h * hd + tid];
        O_pos[q_off + tid] = op;
        O_neg[q_off + tid] = on;
        O[q_off + tid] = (op - on) + g * (op * on);
    }
}

__global__ void dpb_fa_bwd_dq_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ gamma,
    const float* __restrict__ O_pos,
    const float* __restrict__ O_neg,
    const float* __restrict__ Z_pos,
    const float* __restrict__ Z_neg,
    const float* __restrict__ dO,
    float* __restrict__ dQ,
    float* __restrict__ dgamma,
    float* __restrict__ D_pos_out,
    float* __restrict__ D_neg_out,
    int B, int T, int H, int hd, float scale
) {
    int i = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int D = H * hd;

    __shared__ float q_s[DPB_MAX_HD];
    __shared__ float dop_s[DPB_MAX_HD];
    __shared__ float don_s[DPB_MAX_HD];
    __shared__ float K_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float V_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float ds_s[DPB_TILE];
    __shared__ float red_p[4], red_n[4];

    size_t q_off = ((size_t)(b * T + i) * D) + h * hd;
    float qv = (tid < hd) ? Q[q_off + tid] : 0.0f;
    float op = (tid < hd) ? O_pos[q_off + tid] : 0.0f;
    float on = (tid < hd) ? O_neg[q_off + tid] : 0.0f;
    float dov = (tid < hd) ? dO[q_off + tid] : 0.0f;
    float g = (tid < hd) ? gamma[h * hd + tid] : 0.0f;

    float dop = dov * (1.0f + g * on);
    float don = dov * (-1.0f + g * op);
    if (tid < hd) {
        q_s[tid] = qv;
        dop_s[tid] = dop;
        don_s[tid] = don;
        atomicAdd(&dgamma[h * hd + tid], dov * op * on);
    }

    float dp_loc = (tid < hd) ? (dop * op) : 0.0f;
    float dn_loc = (tid < hd) ? (don * on) : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
        dp_loc += __shfl_down_sync(0xffffffff, dp_loc, off);
        dn_loc += __shfl_down_sync(0xffffffff, dn_loc, off);
    }
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { red_p[wid] = dp_loc; red_n[wid] = dn_loc; }
    __syncthreads();
    if (tid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float sp = 0.0f, sn = 0.0f;
        for (int w = 0; w < nw; ++w) { sp += red_p[w]; sn += red_n[w]; }
        red_p[0] = sp; red_n[0] = sn;
        D_pos_out[(size_t)bh * T + i] = sp;
        D_neg_out[(size_t)bh * T + i] = sn;
    }
    __syncthreads();
    float Dp = red_p[0];
    float Dn = red_n[0];
    float inv_zp = 1.0f / Z_pos[(size_t)bh * T + i];
    float inv_zn = 1.0f / Z_neg[(size_t)bh * T + i];

    float dq_acc = 0.0f;
    for (int j0 = 0; j0 <= i; j0 += DPB_TILE) {
        int tile_len = min(DPB_TILE, i - j0 + 1);
        for (int jj = 0; jj < tile_len; ++jj) {
            size_t kv_off = ((size_t)(b * T + j0 + jj) * D) + h * hd;
            if (tid < hd) {
                K_tile[jj][tid] = K[kv_off + tid];
                V_tile[jj][tid] = V[kv_off + tid];
            }
        }
        __syncthreads();

        if (tid < DPB_TILE) {
            if (tid < tile_len) {
                float s = 0.0f, vp = 0.0f, vn = 0.0f;
                for (int c = 0; c < hd; ++c) {
                    s += q_s[c] * K_tile[tid][c];
                    float vc = V_tile[tid][c];
                    vp += dop_s[c] * vc;
                    vn += don_s[c] * vc;
                }
                s *= scale;
                float dpp = (vp - Dp) * inv_zp;
                float dpn = (vn - Dn) * inv_zn;
                float ds = (s > 0.0f) ? (2.0f * s * dpp) : (2.0f * s * dpn); // note: if s<0, -2*(-s)*dpn = 2*s*dpn
                ds_s[tid] = ds;
            } else {
                ds_s[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (tid < hd) {
            for (int jj = 0; jj < tile_len; ++jj) {
                dq_acc += ds_s[jj] * K_tile[jj][tid];
            }
        }
        __syncthreads();
    }

    if (tid < hd) dQ[q_off + tid] = dq_acc * scale;
}

__global__ void dpb_fa_bwd_dkv_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ gamma,
    const float* __restrict__ O_pos,
    const float* __restrict__ O_neg,
    const float* __restrict__ Z_pos,
    const float* __restrict__ Z_neg,
    const float* __restrict__ D_pos,
    const float* __restrict__ D_neg,
    const float* __restrict__ dO,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int B, int T, int H, int hd, float scale
) {
    int j = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int D = H * hd;

    __shared__ float k_s[DPB_MAX_HD];
    __shared__ float v_s[DPB_MAX_HD];
    __shared__ float g_s[DPB_MAX_HD];
    __shared__ float Q_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float dOp_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float dOn_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float ds_s[DPB_TILE];
    __shared__ float wp_s[DPB_TILE];
    __shared__ float wn_s[DPB_TILE];

    size_t kv_off = ((size_t)(b * T + j) * D) + h * hd;
    if (tid < hd) {
        k_s[tid] = K[kv_off + tid];
        v_s[tid] = V[kv_off + tid];
        g_s[tid] = gamma[h * hd + tid];
    }
    __syncthreads();

    float dk_acc = 0.0f;
    float dv_acc = 0.0f;

    for (int i0 = j; i0 < T; i0 += DPB_TILE) {
        int tile_len = min(DPB_TILE, T - i0);
        for (int ii = 0; ii < tile_len; ++ii) {
            size_t q_off = ((size_t)(b * T + i0 + ii) * D) + h * hd;
            if (tid < hd) {
                Q_tile[ii][tid] = Q[q_off + tid];
                float dov = dO[q_off + tid];
                float op = O_pos[q_off + tid];
                float on = O_neg[q_off + tid];
                float g = g_s[tid];
                dOp_tile[ii][tid] = dov * (1.0f + g * on);
                dOn_tile[ii][tid] = dov * (-1.0f + g * op);
            }
        }
        __syncthreads();

        if (tid < DPB_TILE) {
            if (tid < tile_len) {
                int i = i0 + tid;
                float s = 0.0f, vp = 0.0f, vn = 0.0f;
                for (int c = 0; c < hd; ++c) {
                    s += Q_tile[tid][c] * k_s[c];
                    vp += dOp_tile[tid][c] * v_s[c];
                    vn += dOn_tile[tid][c] * v_s[c];
                }
                s *= scale;
                float inv_zp = 1.0f / Z_pos[(size_t)bh * T + i];
                float inv_zn = 1.0f / Z_neg[(size_t)bh * T + i];
                float dpp = (vp - D_pos[(size_t)bh * T + i]) * inv_zp;
                float dpn = (vn - D_neg[(size_t)bh * T + i]) * inv_zn;
                ds_s[tid] = (s > 0.0f) ? (2.0f * s * dpp) : (2.0f * s * dpn);
                float sp = (s > 0.0f) ? s : 0.0f;
                float sn = (s < 0.0f) ? -s : 0.0f;
                wp_s[tid] = (sp * sp) * inv_zp;
                wn_s[tid] = (sn * sn) * inv_zn;
            } else {
                ds_s[tid] = 0.0f; wp_s[tid] = 0.0f; wn_s[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (tid < hd) {
            for (int ii = 0; ii < tile_len; ++ii) {
                dk_acc += ds_s[ii] * Q_tile[ii][tid];
                dv_acc += wp_s[ii] * dOp_tile[ii][tid] + wn_s[ii] * dOn_tile[ii][tid];
            }
        }
        __syncthreads();
    }

    if (tid < hd) {
        dK[kv_off + tid] = dk_acc * scale;
        dV[kv_off + tid] = dv_acc;
    }
}

// =============================================================================
// 2. CREA: Causal Resolvent Equilibrium Attention
//    Strict lower-triangular A[b, h, t, j] (j < t), exact fixed-point solve:
//      u_t = sum_{j < t} A[t, j] * z_j + B_inj[t]
//      z_t = (1 - gamma_t) * v_t + gamma_t * tanh(u_t)
//    where gamma_t = 0.95 * sigmoid(gamma_raw_t).
//    Exact IFT upper-triangular adjoint backward in 1 pass (O(1) intermediate Z).
// =============================================================================

__global__ void crea_attn_weights_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    float* __restrict__ A, // [B*H, T, T]
    int B, int T, int H, int hd, float scale
) {
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int D = H * hd;
    float* Arow = A + ((size_t)bh * T + t) * T;

    if (t == 0) {
        for (int j = tid; j < T; j += blockDim.x) Arow[j] = 0.0f;
        return;
    }

    __shared__ float q_s[DPB_MAX_HD];
    size_t q_off = ((size_t)(b * T + t) * D) + h * hd;
    if (tid < hd) q_s[tid] = Q[q_off + tid];
    __syncthreads();

    float local_max = -1e30f;
    for (int j = tid; j < t; j += blockDim.x) {
        size_t k_off = ((size_t)(b * T + j) * D) + h * hd;
        float s = 0.0f;
        for (int c = 0; c < hd; ++c) s += q_s[c] * K[k_off + c];
        s *= scale;
        Arow[j] = s;
        if (s > local_max) local_max = s;
    }
    for (int j = t + tid; j < T; j += blockDim.x) Arow[j] = 0.0f;

    // Reduce max
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_down_sync(0xffffffff, local_max, off));
    __shared__ float sm[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = local_max;
    __syncthreads();
    if (tid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float m = -1e30f;
        for (int w = 0; w < nw; ++w) m = fmaxf(m, sm[w]);
        sm[0] = m;
    }
    __syncthreads();
    float row_max = sm[0];

    float local_sum = 0.0f;
    for (int j = tid; j < t; j += blockDim.x) {
        float e = expf(Arow[j] - row_max);
        Arow[j] = e;
        local_sum += e;
    }
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xffffffff, local_sum, off);
    if (lane == 0) sm[wid] = local_sum;
    __syncthreads();
    if (tid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int w = 0; w < nw; ++w) s += sm[w];
        sm[0] = 1.0f / (s + 1e-12f);
    }
    __syncthreads();
    float inv_sum = sm[0];
    for (int j = tid; j < t; j += blockDim.x) Arow[j] *= inv_sum;
}

__global__ void crea_solve_fwd_kernel(
    const float* __restrict__ A,        // [B*H, T, T]
    const float* __restrict__ V,        // [B, T, H, hd]
    const float* __restrict__ B_inj,    // [B, T, H, hd]
    const float* __restrict__ g_raw,    // [B, T, H]
    float* __restrict__ Z,              // [B, T, H, hd]
    float* __restrict__ H_tanh,         // [B, T, H, hd]
    int B, int T, int H, int hd
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int c = threadIdx.x;
    if (c >= hd) return;
    int D = H * hd;
    const float* Ah = A + (size_t)bh * T * T;

    for (int t = 0; t < T; ++t) {
        float acc = 0.0f;
        const float* Arow = Ah + (size_t)t * T;
        for (int j = 0; j < t; ++j) {
            size_t zj_off = ((size_t)(b * T + j) * D) + h * hd + c;
            acc += Arow[j] * Z[zj_off];
        }
        size_t off = ((size_t)(b * T + t) * D) + h * hd + c;
        float u = acc + B_inj[off];
        float ht = tanhf(u);
        float gr = g_raw[(size_t)(b * T + t) * H + h];
        float sig = 1.0f / (1.0f + expf(-gr));
        float gam = 0.95f * sig;
        float zt = (1.0f - gam) * V[off] + gam * ht;
        H_tanh[off] = ht;
        Z[off] = zt;
        __syncthreads();
    }
}

__global__ void crea_adjoint_bwd_kernel(
    const float* __restrict__ A,        // [B*H, T, T]
    const float* __restrict__ V,        // [B, T, H, hd]
    const float* __restrict__ H_tanh,   // [B, T, H, hd]
    const float* __restrict__ g_raw,    // [B, T, H]
    const float* __restrict__ dZ,       // [B, T, H, hd]
    float* __restrict__ lam_buf,        // [B*H, T, hd] scratch
    float* __restrict__ dU_out,         // [B, T, H, hd]
    float* __restrict__ dV,             // [B, T, H, hd]
    float* __restrict__ dB_inj,         // [B, T, H, hd]
    float* __restrict__ d_g_raw,        // [B, T, H]
    int B, int T, int H, int hd
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int c = threadIdx.x;
    int D = H * hd;
    const float* Ah = A + (size_t)bh * T * T;
    float* lam = lam_buf + (size_t)bh * T * hd;

    if (c < hd) {
        for (int t = 0; t < T; ++t) {
            size_t off = ((size_t)(b * T + t) * D) + h * hd + c;
            lam[(size_t)t * hd + c] = dZ[off];
        }
    }
    __syncthreads();

    __shared__ float sm[4];
    int lane = c & 31, wid = c >> 5;

    for (int t = T - 1; t >= 0; --t) {
        size_t off = ((size_t)(b * T + t) * D) + h * hd + c;
        float gr = g_raw[(size_t)(b * T + t) * H + h];
        float sig = 1.0f / (1.0f + expf(-gr));
        float gam = 0.95f * sig;

        float l = (c < hd) ? lam[(size_t)t * hd + c] : 0.0f;
        float ht = (c < hd) ? H_tanh[off] : 0.0f;
        float vt = (c < hd) ? V[off] : 0.0f;

        float dg_loc = (c < hd) ? l * (ht - vt) : 0.0f;
        for (int s = 16; s > 0; s >>= 1) dg_loc += __shfl_down_sync(0xffffffff, dg_loc, s);
        if (lane == 0) sm[wid] = dg_loc;
        __syncthreads();
        if (c == 0) {
            int nw = (blockDim.x + 31) >> 5;
            float tot = 0.0f;
            for (int w = 0; w < nw; ++w) tot += sm[w];
            d_g_raw[(size_t)(b * T + t) * H + h] = tot * 0.95f * sig * (1.0f - sig);
        }

        float du = 0.0f;
        if (c < hd) {
            dV[off] = (1.0f - gam) * l;
            du = gam * (1.0f - ht * ht) * l;
            dB_inj[off] = du;
            dU_out[off] = du;
            const float* Arow = Ah + (size_t)t * T;
            for (int j = 0; j < t; ++j) {
                lam[(size_t)j * hd + c] += Arow[j] * du;
            }
        }
        __syncthreads();
    }
}

__global__ void crea_bwd_ds_kernel(
    const float* __restrict__ A,   // [B*H, T, T]
    const float* __restrict__ Z,   // [B, T, H, hd]
    const float* __restrict__ dU,  // [B, T, H, hd]
    float* __restrict__ dS,        // [B*H, T, T]
    int B, int T, int H, int hd
) {
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int D = H * hd;
    const float* Arow = A + ((size_t)bh * T + t) * T;
    float* dSrow = dS + ((size_t)bh * T + t) * T;

    if (t == 0) {
        for (int j = tid; j < T; j += blockDim.x) dSrow[j] = 0.0f;
        return;
    }

    __shared__ float du_s[DPB_MAX_HD];
    size_t u_off = ((size_t)(b * T + t) * D) + h * hd;
    if (tid < hd) du_s[tid] = dU[u_off + tid];
    __syncthreads();

    float local_dot = 0.0f;
    for (int j = tid; j < t; j += blockDim.x) {
        size_t z_off = ((size_t)(b * T + j) * D) + h * hd;
        float da = 0.0f;
        for (int c = 0; c < hd; ++c) da += du_s[c] * Z[z_off + c];
        dSrow[j] = da;
        local_dot += Arow[j] * da;
    }
    for (int j = t + tid; j < T; j += blockDim.x) dSrow[j] = 0.0f;

    for (int off = 16; off > 0; off >>= 1) local_dot += __shfl_down_sync(0xffffffff, local_dot, off);
    __shared__ float sm[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = local_dot;
    __syncthreads();
    if (tid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int w = 0; w < nw; ++w) s += sm[w];
        sm[0] = s;
    }
    __syncthreads();
    float D_row = sm[0];
    for (int j = tid; j < t; j += blockDim.x) {
        dSrow[j] = Arow[j] * (dSrow[j] - D_row);
    }
}

__global__ void crea_bwd_dq_dk_kernel(
    const float* __restrict__ dS, // [B*H, T, T]
    const float* __restrict__ Q,  // [B, T, H, hd]
    const float* __restrict__ K,  // [B, T, H, hd]
    float* __restrict__ dQ,
    float* __restrict__ dK,
    int B, int T, int H, int hd, float scale
) {
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int c = threadIdx.x;
    if (c >= hd) return;
    int D = H * hd;
    const float* dSh = dS + (size_t)bh * T * T;

    float dq = 0.0f;
    const float* dSrow = dSh + (size_t)t * T;
    for (int j = 0; j < t; ++j) {
        size_t k_off = ((size_t)(b * T + j) * D) + h * hd + c;
        dq += dSrow[j] * K[k_off];
    }
    float dk = 0.0f;
    for (int i = t + 1; i < T; ++i) {
        size_t q_off = ((size_t)(b * T + i) * D) + h * hd + c;
        dk += dSh[(size_t)i * T + t] * Q[q_off];
    }
    size_t off = ((size_t)(b * T + t) * D) + h * hd + c;
    dQ[off] = dq * scale;
    dK[off] = dk * scale;
}

// =============================================================================
// 3. ASQE: Adaptive Slot-Query Equilibrium
//    3a. Active-Token Masked Causal SDPA (skips halted tokens completely!)
//    3b. Fused Contractive Update + Residual-Norm Halting
// =============================================================================

__global__ void masked_sdpa_fwd_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ active_mask, // [B, T] (1.0 or 0.0)
    float* __restrict__ O,
    float* __restrict__ LSE,               // [B, H, T]
    int B, int T, int H, int hd, float scale
) {
    int i = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int D = H * hd;
    size_t q_off = ((size_t)(b * T + i) * D) + h * hd;

    if (active_mask[b * T + i] < 0.5f) {
        if (tid < hd) O[q_off + tid] = 0.0f;
        if (tid == 0) LSE[(size_t)bh * T + i] = 0.0f;
        return;
    }

    __shared__ float q_s[DPB_MAX_HD];
    __shared__ float K_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float V_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float s_s[DPB_TILE];
    __shared__ float tile_meta[2];

    if (tid < hd) q_s[tid] = Q[q_off + tid];
    __syncthreads();

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int j0 = 0; j0 <= i; j0 += DPB_TILE) {
        int tile_len = min(DPB_TILE, i - j0 + 1);
        for (int jj = 0; jj < tile_len; ++jj) {
            size_t kv_off = ((size_t)(b * T + j0 + jj) * D) + h * hd;
            if (tid < hd) {
                K_tile[jj][tid] = K[kv_off + tid];
                V_tile[jj][tid] = V[kv_off + tid];
            }
        }
        __syncthreads();

        if (tid < DPB_TILE) {
            if (tid < tile_len) {
                float s = 0.0f;
                for (int c = 0; c < hd; ++c) s += q_s[c] * K_tile[tid][c];
                s_s[tid] = s * scale;
            } else {
                s_s[tid] = -1e30f;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float m_new = m_i;
            for (int jj = 0; jj < tile_len; ++jj) m_new = fmaxf(m_new, s_s[jj]);
            float alpha = expf(m_i - m_new);
            float l_new = l_i * alpha;
            for (int jj = 0; jj < tile_len; ++jj) {
                float p = expf(s_s[jj] - m_new);
                s_s[jj] = p;
                l_new += p;
            }
            tile_meta[0] = alpha;
            tile_meta[1] = m_new;
            m_i = m_new;
            l_i = l_new;
        }
        __syncthreads();

        float alpha = tile_meta[0];
        if (tid < hd) {
            acc *= alpha;
            for (int jj = 0; jj < tile_len; ++jj) acc += s_s[jj] * V_tile[jj][tid];
        }
        __syncthreads();
    }

    if (tid == 0) {
        LSE[(size_t)bh * T + i] = m_i + logf(l_i + 1e-12f);
        tile_meta[0] = 1.0f / (l_i + 1e-12f);
    }
    __syncthreads();
    if (tid < hd) O[q_off + tid] = acc * tile_meta[0];
}

__global__ void masked_sdpa_bwd_dq_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ O,
    const float* __restrict__ LSE,
    const float* __restrict__ dO,
    const float* __restrict__ active_mask,
    float* __restrict__ dQ,
    float* __restrict__ D_out,
    int B, int T, int H, int hd, float scale
) {
    int i = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int D = H * hd;
    size_t q_off = ((size_t)(b * T + i) * D) + h * hd;

    if (active_mask[b * T + i] < 0.5f) {
        if (tid < hd) dQ[q_off + tid] = 0.0f;
        if (tid == 0) D_out[(size_t)bh * T + i] = 0.0f;
        return;
    }

    __shared__ float q_s[DPB_MAX_HD];
    __shared__ float do_s[DPB_MAX_HD];
    __shared__ float K_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float V_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float ds_s[DPB_TILE];
    __shared__ float sm[4];

    float dov = (tid < hd) ? dO[q_off + tid] : 0.0f;
    float ov  = (tid < hd) ? O[q_off + tid] : 0.0f;
    if (tid < hd) { q_s[tid] = Q[q_off + tid]; do_s[tid] = dov; }

    float d_loc = dov * ov;
    for (int off = 16; off > 0; off >>= 1) d_loc += __shfl_down_sync(0xffffffff, d_loc, off);
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = d_loc;
    __syncthreads();
    if (tid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float s = 0.0f;
        for (int w = 0; w < nw; ++w) s += sm[w];
        sm[0] = s;
        D_out[(size_t)bh * T + i] = s;
    }
    __syncthreads();
    float Di = sm[0];
    float lse_i = LSE[(size_t)bh * T + i];

    float dq_acc = 0.0f;
    for (int j0 = 0; j0 <= i; j0 += DPB_TILE) {
        int tile_len = min(DPB_TILE, i - j0 + 1);
        for (int jj = 0; jj < tile_len; ++jj) {
            size_t kv_off = ((size_t)(b * T + j0 + jj) * D) + h * hd;
            if (tid < hd) {
                K_tile[jj][tid] = K[kv_off + tid];
                V_tile[jj][tid] = V[kv_off + tid];
            }
        }
        __syncthreads();

        if (tid < DPB_TILE) {
            if (tid < tile_len) {
                float s = 0.0f, dp = 0.0f;
                for (int c = 0; c < hd; ++c) {
                    s += q_s[c] * K_tile[tid][c];
                    dp += do_s[c] * V_tile[tid][c];
                }
                float p = expf(s * scale - lse_i);
                ds_s[tid] = p * (dp - Di);
            } else {
                ds_s[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (tid < hd) {
            for (int jj = 0; jj < tile_len; ++jj) dq_acc += ds_s[jj] * K_tile[jj][tid];
        }
        __syncthreads();
    }
    if (tid < hd) dQ[q_off + tid] = dq_acc * scale;
}

__global__ void masked_sdpa_bwd_dkv_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ LSE,
    const float* __restrict__ D_in,
    const float* __restrict__ dO,
    const float* __restrict__ active_mask,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int B, int T, int H, int hd, float scale
) {
    int j = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int D = H * hd;

    __shared__ float k_s[DPB_MAX_HD];
    __shared__ float v_s[DPB_MAX_HD];
    __shared__ float Q_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float dO_tile[DPB_TILE][DPB_MAX_HD + 1];
    __shared__ float p_s[DPB_TILE];
    __shared__ float ds_s[DPB_TILE];

    size_t kv_off = ((size_t)(b * T + j) * D) + h * hd;
    if (tid < hd) { k_s[tid] = K[kv_off + tid]; v_s[tid] = V[kv_off + tid]; }
    __syncthreads();

    float dk_acc = 0.0f;
    float dv_acc = 0.0f;

    for (int i0 = j; i0 < T; i0 += DPB_TILE) {
        int tile_len = min(DPB_TILE, T - i0);
        for (int ii = 0; ii < tile_len; ++ii) {
            size_t q_off = ((size_t)(b * T + i0 + ii) * D) + h * hd;
            if (tid < hd) {
                Q_tile[ii][tid] = Q[q_off + tid];
                dO_tile[ii][tid] = dO[q_off + tid];
            }
        }
        __syncthreads();

        if (tid < DPB_TILE) {
            if (tid < tile_len && active_mask[b * T + i0 + tid] >= 0.5f) {
                int i = i0 + tid;
                float s = 0.0f, dp = 0.0f;
                for (int c = 0; c < hd; ++c) {
                    s += Q_tile[tid][c] * k_s[c];
                    dp += dO_tile[tid][c] * v_s[c];
                }
                float p = expf(s * scale - LSE[(size_t)bh * T + i]);
                p_s[tid] = p;
                ds_s[tid] = p * (dp - D_in[(size_t)bh * T + i]);
            } else {
                p_s[tid] = 0.0f;
                ds_s[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (tid < hd) {
            for (int ii = 0; ii < tile_len; ++ii) {
                dk_acc += ds_s[ii] * Q_tile[ii][tid];
                dv_acc += p_s[ii] * dO_tile[ii][tid];
            }
        }
        __syncthreads();
    }
    if (tid < hd) {
        dK[kv_off + tid] += dk_acc * scale;
        dV[kv_off + tid] += dv_acc;
    }
}

__global__ void asqe_update_fwd_kernel(
    const float* __restrict__ s_in,       // [BT, D]
    const float* __restrict__ cand,       // [BT, D]
    const float* __restrict__ alpha_raw,  // [BT, H]
    const float* __restrict__ active_in,  // [BT]
    float* __restrict__ s_out,            // [BT, D]
    float* __restrict__ active_out,       // [BT]
    int BT, int H, int hd, float tau
) {
    int bt = blockIdx.x;
    if (bt >= BT) return;
    int D = H * hd;
    int tid = threadIdx.x;
    const float* sin_r = s_in + (size_t)bt * D;
    const float* cnd_r = cand + (size_t)bt * D;
    float* sout_r = s_out + (size_t)bt * D;

    if (active_in[bt] < 0.5f) {
        for (int c = tid; c < D; c += blockDim.x) sout_r[c] = sin_r[c];
        if (tid == 0) active_out[bt] = 0.0f;
        return;
    }

    float diff_sq = 0.0f;
    float norm_sq = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        int h = c / hd;
        float a = 1.0f / (1.0f + expf(-alpha_raw[(size_t)bt * H + h]));
        float si = sin_r[c];
        float so = (1.0f - a) * si + a * tanhf(cnd_r[c]);
        sout_r[c] = so;
        float d = so - si;
        diff_sq += d * d;
        norm_sq += si * si;
    }

    for (int off = 16; off > 0; off >>= 1) {
        diff_sq += __shfl_down_sync(0xffffffff, diff_sq, off);
        norm_sq += __shfl_down_sync(0xffffffff, norm_sq, off);
    }
    __shared__ float sm_d[8], sm_n[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { sm_d[wid] = diff_sq; sm_n[wid] = norm_sq; }
    __syncthreads();
    if (tid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float td = 0.0f, tn = 0.0f;
        for (int w = 0; w < nw; ++w) { td += sm_d[w]; tn += sm_n[w]; }
        float rel = sqrtf(td) / (sqrtf(tn) + 1e-6f);
        active_out[bt] = (rel >= tau) ? 1.0f : 0.0f;
    }
}

__global__ void asqe_update_bwd_kernel(
    const float* __restrict__ s_in,
    const float* __restrict__ cand,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ active_in,
    const float* __restrict__ ds_out,
    float* __restrict__ ds_in,
    float* __restrict__ dcand,
    float* __restrict__ dalpha_raw,
    int BT, int H, int hd
) {
    int bt = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int D = H * hd;
    size_t off = (size_t)bt * D + h * hd;

    if (active_in[bt] < 0.5f) {
        if (tid < hd) {
            ds_in[off + tid] = ds_out[off + tid];
            dcand[off + tid] = 0.0f;
        }
        if (tid == 0) dalpha_raw[(size_t)bt * H + h] = 0.0f;
        return;
    }

    float ar = alpha_raw[(size_t)bt * H + h];
    float a = 1.0f / (1.0f + expf(-ar));
    float da_loc = 0.0f;
    if (tid < hd) {
        float si = s_in[off + tid];
        float th = tanhf(cand[off + tid]);
        float dso = ds_out[off + tid];
        ds_in[off + tid] = (1.0f - a) * dso;
        dcand[off + tid] = a * (1.0f - th * th) * dso;
        da_loc = dso * (th - si);
    }
    for (int s = 16; s > 0; s >>= 1) da_loc += __shfl_down_sync(0xffffffff, da_loc, s);
    __shared__ float sm[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = da_loc;
    __syncthreads();
    if (tid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float tot = 0.0f;
        for (int w = 0; w < nw; ++w) tot += sm[w];
        dalpha_raw[(size_t)bt * H + h] = tot * a * (1.0f - a);
    }
}

// =============================================================================
// 4. Tri-Delta TPR: 3rd-Order Kronecker Delta-Rule TPR (hd=16, State 16x256)
//    1 Block = 1 (b, h), 256 threads (idx = a*16 + b -> owns S[0..15, idx] in registers!)
//    Zero HBM state traffic in forward; chunked C=16 checkpoint recompute in backward.
// =============================================================================

#define TPR_CHUNK 16

// =============================================================================
// 4. Tri-Delta TPR: Chunkwise WY Parallel 3rd-Order Kronecker Delta-Rule (hd=16)
//    Thread layout: tid = (m, a) in [0..15]x[0..15]; each thread holds s[0..15]
//    for b-axis in registers -> half-warp (width=16) reduction with ZERO
//    __syncthreads() inside contractions, and ZERO s_work HBM buffer in bwd!
// =============================================================================

__global__ void tri_delta_tpr_fwd_kernel(
    const float* __restrict__ r1,     // [B, T, H, 16] (L2-normalized)
    const float* __restrict__ r2,     // [B, T, H, 16] (L2-normalized)
    const float* __restrict__ q1,     // [B, T, H, 16] (L2-normalized)
    const float* __restrict__ q2,     // [B, T, H, 16] (L2-normalized)
    const float* __restrict__ f,      // [B, T, H, 16]
    const float* __restrict__ gamma,  // [B, T, H] in (0, 1)
    const float* __restrict__ beta,   // [B, T, H] in (0, 2)
    float* __restrict__ y,            // [B, T, H, 16]
    float* __restrict__ s_ckpt,       // [B*H, N_c, 256, 16]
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

        // 1. Vectorized checkpoint save of S_[c] (in (m, a, bb) layout)
        float4* dst4 = reinterpret_cast<float4*>(s_ckpt + (((size_t)bh * n_c + c) * 256 + tid) * 16);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            dst4[q] = make_float4(s[q * 4 + 0], s[q * 4 + 1], s[q * 4 + 2], s[q * 4 + 3]);
        }

        // 2. Coalesced load of chunk inputs into SMEM (m = token i, a = dim j)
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

        // 3. Prefix log-decay (tid == 0) + parallel S_[c] @ phi_k, S_[c] @ psi_k (all 256 threads)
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

        // 4. 16x16 intra-chunk matrices D, L, Q (256 threads = 1-to-1 (i=m, j=a))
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

        // 5. Lower-triangular forward substitution L U = B (16 parallel filler cols)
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

        // 6. Parallel output readout Y (i=m, filler_dim=a)
        if (m < clen) {
            float yv = Gamma_s[m] * H_s[m][a];
            for (int k = 0; k <= m; ++k) {
                yv += D_s[m][k] * Q_s[m][k] * U_s[k][a];
            }
            size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
            y[off] = yv;
        }

        // 7. Register-resident chunk state update S_[c+1] (all 256 threads (m, a))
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

__global__ void tri_delta_tpr_bwd_kernel(
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ f,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ s_ckpt,   // [B*H, N_c, 256, 16]
    const float* __restrict__ dy,       // [B, T, H, 16]
    float* __restrict__ dr1,
    float* __restrict__ dr2,
    float* __restrict__ dq1,
    float* __restrict__ dq2,
    float* __restrict__ df,
    float* __restrict__ dgamma,
    float* __restrict__ dbeta,
    int B, int T, int H
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x; // 0..255
    int m = tid >> 4;      // 0..15 (also i)
    int a = tid & 15;      // 0..15 (also j)
    int lane = tid & 31;
    int wid = tid >> 5;
    int D = H * 16;
    int n_c = (T + TPR_CHUNK - 1) / TPR_CHUNK;

    float ds[16];
    #pragma unroll
    for (int bb = 0; bb < 16; ++bb) ds[bb] = 0.0f;

    __shared__ float r1_s[16][16], r2_s[16][16], q1_s[16][16], q2_s[16][16], f_s[16][16], dy_s[16][16];
    __shared__ float gam_s[16], bet_s[16], g_s[16], Gamma_s[16], dg_s[16], dbet_s[16];
    __shared__ float P_s[16][16], H_s[16][16], U_s[16][16], V_s[16][16];
    __shared__ float dU_s[16][16], dB_s[16][16], dP_s[16][16], dH_s[16][16];
    __shared__ float s1_s[16][16], s2_s[16][16], t1_s[16][16], t2_s[16][16];
    __shared__ float D_s[16][16], L_s[16][16], Q_s[16][16], dK_s[16][16], dQ_s[16][16];
    __shared__ float dr1_s[16][16], dr2_s[16][16], dq1_s[16][16], dq2_s[16][16];
    __shared__ float warp_scalar[8];

    for (int c = n_c - 1; c >= 0; --c) {
        int t0 = c * TPR_CHUNK;
        int clen = min(TPR_CHUNK, T - t0);

        // 1. Vectorized load of S_[c] into registers (ZERO s_work HBM!)
        float s[16];
        const float4* ck4 = reinterpret_cast<const float4*>(s_ckpt + (((size_t)bh * n_c + c) * 256 + tid) * 16);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float4 v = ck4[q];
            s[q * 4 + 0] = v.x; s[q * 4 + 1] = v.y; s[q * 4 + 2] = v.z; s[q * 4 + 3] = v.w;
        }

        // 2. Coalesced load of chunk inputs + dy
        if (m < clen) {
            size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
            r1_s[m][a] = r1[off];
            r2_s[m][a] = r2[off];
            q1_s[m][a] = q1[off];
            q2_s[m][a] = q2[off];
            f_s[m][a]  = f[off];
            dy_s[m][a] = dy[off];
        }
        if (tid < clen) {
            size_t g_off = (size_t)(b * T + t0 + tid) * H + h;
            gam_s[tid] = gamma[g_off];
            bet_s[tid] = beta[g_off];
            dg_s[tid] = 0.0f;
            dbet_s[tid] = 0.0f;
        }
        __syncthreads();

        // 3. Recompute g, Gamma, P = S@phi, H = S@psi, V = dS_next@phi, and <dS_next, S>
        if (tid == 0) {
            float acc_g = 0.0f;
            for (int k = 0; k < clen; ++k) {
                acc_g += logf(fmaxf(gam_s[k], 1e-7f));
                g_s[k] = acc_g;
                Gamma_s[k] = expf(acc_g);
            }
        }
        float ds_dot_s = 0.0f;
        #pragma unroll
        for (int bb = 0; bb < 16; ++bb) ds_dot_s += ds[bb] * s[bb];
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) ds_dot_s += __shfl_down_sync(0xffffffff, ds_dot_s, sh);
        if (lane == 0) warp_scalar[wid] = ds_dot_s;

        for (int k = 0; k < clen; ++k) {
            float sr2 = 0.0f, sq2 = 0.0f, dsr2 = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < 16; ++bb) {
                sr2  += s[bb]  * r2_s[k][bb];
                sq2  += s[bb]  * q2_s[k][bb];
                dsr2 += ds[bb] * r2_s[k][bb];
            }
            float vp = sr2  * r1_s[k][a];
            float vh = sq2  * q1_s[k][a];
            float vv = dsr2 * r1_s[k][a];
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                vp += __shfl_down_sync(0xffffffff, vp, sh, 16);
                vh += __shfl_down_sync(0xffffffff, vh, sh, 16);
                vv += __shfl_down_sync(0xffffffff, vv, sh, 16);
            }
            if (a == 0) {
                P_s[k][m] = vp;
                H_s[k][m] = vh;
                V_s[k][m] = vv;
            }
        }
        __syncthreads();

        // 4. Recompute D, s1, s2, t1, t2, L, Q (256 threads 1-to-1)
        if (m < clen && a < clen && a <= m) {
            float d_ij = (m == a) ? 1.0f : expf(g_s[m] - g_s[a]);
            D_s[m][a] = d_ij;
            float t1 = 0.0f, t2 = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                t1 += r1_s[a][d] * q1_s[m][d];
                t2 += r2_s[a][d] * q2_s[m][d];
            }
            t1_s[m][a] = t1;
            t2_s[m][a] = t2;
            Q_s[m][a]  = t1 * t2;
            if (a < m) {
                float s1 = 0.0f, s2 = 0.0f;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    s1 += r1_s[a][d] * r1_s[m][d];
                    s2 += r2_s[a][d] * r2_s[m][d];
                }
                s1_s[m][a] = s1;
                s2_s[m][a] = s2;
                L_s[m][a]  = bet_s[m] * d_ij * (s1 * s2);
            } else {
                s1_s[m][a] = 0.0f;
                s2_s[m][a] = 0.0f;
                L_s[m][a]  = 1.0f;
            }
        } else {
            D_s[m][a] = 0.0f; L_s[m][a] = 0.0f; Q_s[m][a] = 0.0f;
            s1_s[m][a] = 0.0f; s2_s[m][a] = 0.0f; t1_s[m][a] = 0.0f; t2_s[m][a] = 0.0f;
        }
        __syncthreads();

        // 5. Recompute U via forward substitution L U = B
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

        // 6. Backprop Steps 7 & 6: dQ_s, dU_s, dH_s
        if (m < clen && a < clen && a <= m) {
            float cij = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) cij += dy_s[m][d] * U_s[a][d];
            dQ_s[m][a] = D_s[m][a] * cij;
        } else {
            dQ_s[m][a] = 0.0f;
        }
        if (m < clen) {
            // m = token j, a = filler dim
            float du = D_s[clen - 1][m] * V_s[m][a];
            for (int i = m; i < clen; ++i) {
                du += D_s[i][m] * Q_s[i][m] * dy_s[i][a];
            }
            dU_s[m][a] = du;
            dH_s[m][a] = Gamma_s[m] * dy_s[m][a];
        }
        __syncthreads();

        // 7. Backprop Step 5: Upper-triangular solve L^T dB = dU
        if (tid < 16) {
            for (int i = clen - 1; i >= 0; --i) {
                float acc = dU_s[i][tid];
                for (int k = i + 1; k < clen; ++k) {
                    acc -= L_s[k][i] * dB_s[k][tid];
                }
                dB_s[i][tid] = acc;
            }
        }
        __syncthreads();

        // 8. Backprop L, b_i -> dK_s, dL (reusing L_s), df, dP_s
        if (m < clen && a < clen && a < m) {
            float dL_ij = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) dL_ij -= dB_s[m][d] * U_s[a][d];
            L_s[m][a] = dL_ij; // overwrite L_s with dL_ij (L_s no longer needed)
            dK_s[m][a] = bet_s[m] * D_s[m][a] * dL_ij;
        } else {
            L_s[m][a] = 0.0f;
            dK_s[m][a] = 0.0f;
        }
        if (m < clen) {
            size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
            df[off] = bet_s[m] * dB_s[m][a];
            dP_s[m][a] = -bet_s[m] * Gamma_s[m] * dB_s[m][a];
        }
        __syncthreads();

        // 8b. Compute dg_s[i] and dbet_s[i] (16 parallel threads, zero atomics!)
        if (tid < clen) {
            int i = tid;
            float dg = 0.0f;
            float db = 0.0f;

            // Step 7: from S_[c+1]
            if (i == clen - 1) {
                float tot_ds_s = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot_ds_s += warp_scalar[w];
                dg += Gamma_s[clen - 1] * tot_ds_s;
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

            // Step 6: H_i and Q_{i,j}
            float h_dy = 0.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) h_dy += H_s[i][d] * dy_s[i][d];
            dg += Gamma_s[i] * h_dy;
            for (int j = 0; j <= i; ++j) dg += dQ_s[i][j] * Q_s[i][j];
            for (int k = i; k < clen; ++k) dg -= dQ_s[k][i] * Q_s[k][i];

            // Step 5: L_{i,j} and b_i
            for (int j = 0; j < i; ++j) {
                float kij = s1_s[i][j] * s2_s[i][j];
                dg += dK_s[i][j] * kij;
                db += L_s[i][j] * D_s[i][j] * kij;
            }
            for (int k = i + 1; k < clen; ++k) {
                dg -= dK_s[k][i] * (s1_s[k][i] * s2_s[k][i]);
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
        __syncthreads();

        // Reverse prefix sum of dg_s -> dgamma, dbeta
        if (tid < clen) {
            float suf = 0.0f;
            for (int i = tid; i < clen; ++i) suf += dg_s[i];
            size_t g_off = (size_t)(b * T + t0 + tid) * H + h;
            dgamma[g_off] = suf / fmaxf(gam_s[tid], 1e-7f);
            dbeta[g_off]  = dbet_s[tid];
        }

        // 9. Backprop Step 2 (Gram dK_s, dQ_s -> dr1_s, dr2_s, dq1_s, dq2_s)
        if (m < clen) {
            float gr1 = 0.0f, gr2 = 0.0f, gq1 = 0.0f, gq2 = 0.0f;
            for (int j = 0; j < m; ++j) {
                float dk = dK_s[m][j];
                gr1 += dk * s2_s[m][j] * r1_s[j][a];
                gr2 += dk * s1_s[m][j] * r2_s[j][a];
            }
            for (int k = m + 1; k < clen; ++k) {
                float dk = dK_s[k][m];
                gr1 += dk * s2_s[k][m] * r1_s[k][a];
                gr2 += dk * s1_s[k][m] * r2_s[k][a];
            }
            for (int k = m; k < clen; ++k) {
                float dq = dQ_s[k][m];
                gr1 += dq * t2_s[k][m] * q1_s[k][a];
                gr2 += dq * t1_s[k][m] * q2_s[k][a];
            }
            for (int j = 0; j <= m; ++j) {
                float dq = dQ_s[m][j];
                gq1 += dq * t2_s[m][j] * r1_s[j][a];
                gq2 += dq * t1_s[m][j] * r2_s[j][a];
            }
            dr1_s[m][a] = gr1;
            dr2_s[m][a] = gr2;
            dq1_s[m][a] = gq1;
            dq2_s[m][a] = gq2;
        }
        __syncthreads();

        // 10. Backprop Steps 4 & 7: S_[c] and dS_next contributions to dr1, dr2, dq1, dq2
        for (int j = 0; j < clen; ++j) {
            float sr2 = 0.0f, dsr2 = 0.0f, sq2 = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < 16; ++bb) {
                sr2  += s[bb]  * r2_s[j][bb];
                dsr2 += ds[bb] * r2_s[j][bb];
                sq2  += s[bb]  * q2_s[j][bb];
            }
            float du_last = D_s[clen - 1][j] * U_s[j][m];
            float c_r1 = dP_s[j][m] * sr2 + du_last * dsr2;
            float c_q1 = dH_s[j][m] * sq2;
            atomicAdd(&dr1_s[j][a], c_r1);
            atomicAdd(&dq1_s[j][a], c_q1);

            float coef_sr  = dP_s[j][m] * r1_s[j][a];
            float coef_dsr = du_last    * r1_s[j][a];
            float coef_sq  = dH_s[j][m] * q1_s[j][a];
            #pragma unroll
            for (int bb = 0; bb < 16; ++bb) {
                float vr2 = coef_sr * s[bb] + coef_dsr * ds[bb];
                float vq2 = coef_sq * s[bb];
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    vr2 += __shfl_down_sync(0xffffffff, vr2, sh, 16);
                    vq2 += __shfl_down_sync(0xffffffff, vq2, sh, 16);
                }
                if (a == 0) {
                    atomicAdd(&dr2_s[j][bb], vr2);
                    atomicAdd(&dq2_s[j][bb], vq2);
                }
            }
        }
        __syncthreads();

        // Coalesced write of dr1, dr2, dq1, dq2 to HBM
        if (m < clen) {
            size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
            dr1[off] = dr1_s[m][a];
            dr2[off] = dr2_s[m][a];
            dq1[off] = dq1_s[m][a];
            dq2[off] = dq2_s[m][a];
        }

        // 11. Update register-resident dS_[c] for previous chunk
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

// =============================================================================
// 5. WS-DPS: Warp-Shift Differentiable Pushdown Scan (D=32 Warp-Shuffle Stack)
//    1 Block = 1 (b, h), blockDim = (32, hd/8) or 1 warp = 32 stack slots!
//    Each thread (lane = stack depth k in 0..31, wy = channel group) owns 16 channels in registers!
// =============================================================================

#define DPS_CHUNK 32
#define DPS_DEPTH 32

__global__ void ws_dps_fwd_kernel(
    const float* __restrict__ V,         // [B, T, H, hd]
    const float* __restrict__ gates_raw, // [B, T, H, 3] (push, pop, stay logits)
    float* __restrict__ Y,               // [B, T, H, hd]
    float* __restrict__ S_ckpt,          // [B*H, N_c, 32, hd]
    int B, int T, int H, int hd
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int lane = threadIdx.x; // 0..31 = stack depth k
    int wy = threadIdx.y;   // channel warp index
    int n_wy = blockDim.y;
    int c_per_warp = (hd + n_wy - 1) / n_wy;
    int c0 = wy * c_per_warp;
    int c_cnt = min(c_per_warp, hd - c0);
    int D = H * hd;
    int n_c = (T + DPS_CHUNK - 1) / DPS_CHUNK;

    float s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = 0.0f;

    for (int t = 0; t < T; ++t) {
        if ((t % DPS_CHUNK) == 0) {
            int chk = t / DPS_CHUNK;
            float* dst = S_ckpt + (((size_t)bh * n_c + chk) * DPS_DEPTH + lane) * hd + c0;
            for (int i = 0; i < c_cnt; ++i) dst[i] = s[i];
        }

        size_t g_off = ((size_t)(b * T + t) * H + h) * 3;
        float g0 = gates_raw[g_off + 0];
        float g1 = gates_raw[g_off + 1];
        float g2 = gates_raw[g_off + 2];
        float gm = fmaxf(g0, fmaxf(g1, g2));
        float e0 = expf(g0 - gm), e1 = expf(g1 - gm), e2 = expf(g2 - gm);
        float inv = 1.0f / (e0 + e1 + e2);
        float u = e0 * inv;  // push
        float d = e1 * inv;  // pop
        float st = e2 * inv; // stay

        size_t v_off = ((size_t)(b * T + t) * D) + h * hd + c0;
        for (int i = 0; i < c_cnt; ++i) {
            float cur = s[i];
            float up = __shfl_up_sync(0xffffffff, cur, 1);
            float dn = __shfl_down_sync(0xffffffff, cur, 1);
            if (lane == 0) up = V[v_off + i];
            if (lane == 31) dn = 0.0f;
            float sn = u * up + st * cur + d * dn;
            s[i] = sn;
            if (lane == 0) Y[v_off + i] = sn;
        }
    }
}

__global__ void ws_dps_bwd_kernel(
    const float* __restrict__ V,
    const float* __restrict__ gates_raw,
    const float* __restrict__ S_ckpt,    // [B*H, N_c, 32, hd]
    const float* __restrict__ dY,        // [B, T, H, hd]
    float* __restrict__ S_work,          // [B*H, DPS_CHUNK, 32, hd] scratch
    float* __restrict__ dV,              // [B, T, H, hd]
    float* __restrict__ d_gates_raw,     // [B, T, H, 3]
    int B, int T, int H, int hd
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int lane = threadIdx.x; // 0..31
    int wy = threadIdx.y;
    int n_wy = blockDim.y;
    int c_per_warp = (hd + n_wy - 1) / n_wy;
    int c0 = wy * c_per_warp;
    int c_cnt = min(c_per_warp, hd - c0);
    int D = H * hd;
    int n_c = (T + DPS_CHUNK - 1) / DPS_CHUNK;
    float* sw = S_work + (size_t)bh * DPS_CHUNK * DPS_DEPTH * hd;

    float ds[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) ds[i] = 0.0f;

    __shared__ float g_red[8][3];

    for (int chk = n_c - 1; chk >= 0; --chk) {
        int t0 = chk * DPS_CHUNK;
        int clen = min(DPS_CHUNK, T - t0);

        // 1. Recompute S_prev for each step k in [0..clen-1] into sw[k]
        float s[16];
        const float* ck = S_ckpt + (((size_t)bh * n_c + chk) * DPS_DEPTH + lane) * hd + c0;
        for (int i = 0; i < c_cnt; ++i) s[i] = ck[i];

        for (int k = 0; k < clen; ++k) {
            float* dst = sw + ((size_t)k * DPS_DEPTH + lane) * hd + c0;
            for (int i = 0; i < c_cnt; ++i) dst[i] = s[i]; // S_{t-1}

            int t = t0 + k;
            size_t g_off = ((size_t)(b * T + t) * H + h) * 3;
            float g0 = gates_raw[g_off + 0], g1 = gates_raw[g_off + 1], g2 = gates_raw[g_off + 2];
            float gm = fmaxf(g0, fmaxf(g1, g2));
            float e0 = expf(g0 - gm), e1 = expf(g1 - gm), e2 = expf(g2 - gm);
            float inv = 1.0f / (e0 + e1 + e2);
            float u = e0 * inv, d = e1 * inv, st = e2 * inv;

            size_t v_off = ((size_t)(b * T + t) * D) + h * hd + c0;
            for (int i = 0; i < c_cnt; ++i) {
                float cur = s[i];
                float up = __shfl_up_sync(0xffffffff, cur, 1);
                float dn = __shfl_down_sync(0xffffffff, cur, 1);
                if (lane == 0) up = V[v_off + i];
                if (lane == 31) dn = 0.0f;
                s[i] = u * up + st * cur + d * dn;
            }
        }
        __syncthreads();

        // 2. Reverse scan
        for (int k = clen - 1; k >= 0; --k) {
            int t = t0 + k;
            size_t g_off = ((size_t)(b * T + t) * H + h) * 3;
            float g0 = gates_raw[g_off + 0], g1 = gates_raw[g_off + 1], g2 = gates_raw[g_off + 2];
            float gm = fmaxf(g0, fmaxf(g1, g2));
            float e0 = expf(g0 - gm), e1 = expf(g1 - gm), e2 = expf(g2 - gm);
            float inv = 1.0f / (e0 + e1 + e2);
            float u = e0 * inv, d = e1 * inv, st = e2 * inv;

            size_t v_off = ((size_t)(b * T + t) * D) + h * hd + c0;
            const float* sp_ptr = sw + ((size_t)k * DPS_DEPTH + lane) * hd + c0;

            float du_loc = 0.0f, dd_loc = 0.0f, dst_loc = 0.0f;
            for (int i = 0; i < c_cnt; ++i) {
                if (lane == 0) ds[i] += dY[v_off + i];
                float sp = sp_ptr[i];
                float up_p = __shfl_up_sync(0xffffffff, sp, 1);
                float dn_p = __shfl_down_sync(0xffffffff, sp, 1);
                if (lane == 0) up_p = V[v_off + i];
                if (lane == 31) dn_p = 0.0f;

                float dsc = ds[i];
                du_loc  += dsc * up_p;
                dd_loc  += dsc * dn_p;
                dst_loc += dsc * sp;

                if (lane == 0) dV[v_off + i] = u * dsc;

                // Adjoint warp shift: M^T * ds
                float ds_below = __shfl_down_sync(0xffffffff, dsc, 1); // shifted down by u -> adjoint comes from k+1
                float ds_above = __shfl_up_sync(0xffffffff, dsc, 1);   // shifted up by d -> adjoint comes from k-1
                if (lane == 31) ds_below = 0.0f;
                if (lane == 0)  ds_above = 0.0f;
                ds[i] = u * ds_below + st * dsc + d * ds_above;
            }

            for (int sh = 16; sh > 0; sh >>= 1) {
                du_loc  += __shfl_down_sync(0xffffffff, du_loc, sh);
                dd_loc  += __shfl_down_sync(0xffffffff, dd_loc, sh);
                dst_loc += __shfl_down_sync(0xffffffff, dst_loc, sh);
            }
            if (lane == 0) {
                g_red[wy][0] = du_loc;
                g_red[wy][1] = dd_loc;
                g_red[wy][2] = dst_loc;
            }
            __syncthreads();
            if (wy == 0 && lane == 0) {
                float du = 0.0f, dd = 0.0f, dst = 0.0f;
                for (int w = 0; w < n_wy; ++w) {
                    du  += g_red[w][0];
                    dd  += g_red[w][1];
                    dst += g_red[w][2];
                }
                float dot = u * du + d * dd + st * dst;
                d_gates_raw[g_off + 0] = u  * (du  - dot);
                d_gates_raw[g_off + 1] = d  * (dd  - dot);
                d_gates_raw[g_off + 2] = st * (dst - dot);
            }
            __syncthreads();
        }
    }
}

// =============================================================================
// C FFI Entrypoints
// =============================================================================

static float* g_arena_scratch = nullptr;
static size_t g_arena_scratch_cap = 0;

extern "C" {

void galois_cuda_l2_norm_hd_fwd_f32(const float* x, float* y, float* inv_norm, int N, int hd, float eps) {
    int threads = (hd <= 32) ? 32 : ((hd <= 64) ? 64 : 128);
    l2_norm_hd_fwd_kernel<<<N, threads>>>(x, y, inv_norm, N, hd, eps);
}

void galois_cuda_l2_norm_hd_bwd_f32(const float* y, const float* inv_norm, const float* dy, float* dx, int N, int hd) {
    int threads = (hd <= 32) ? 32 : ((hd <= 64) ? 64 : 128);
    l2_norm_hd_bwd_kernel<<<N, threads>>>(y, inv_norm, dy, dx, N, hd);
}

void galois_cuda_dpb_fa_fwd_f32(
    const float* Q, const float* K, const float* V, const float* gamma,
    float* O, float* O_pos, float* O_neg, float* Z_pos, float* Z_neg,
    int B, int T, int H, int hd, float scale, float eps
) {
    dim3 grid(T, B * H);
    int threads = (hd <= 32) ? 32 : ((hd <= 64) ? 64 : 128);
    dpb_fa_fwd_kernel<<<grid, threads>>>(Q, K, V, gamma, O, O_pos, O_neg, Z_pos, Z_neg, B, T, H, hd, scale, eps);
}

void galois_cuda_dpb_fa_bwd_f32(
    const float* Q, const float* K, const float* V, const float* gamma,
    const float* O_pos, const float* O_neg, const float* Z_pos, const float* Z_neg,
    const float* dO, float* dQ, float* dK, float* dV, float* dgamma,
    int B, int T, int H, int hd, float scale
) {
    size_t bht = (size_t)B * H * T;
    float* scratch = ensure_buf(g_arena_scratch, g_arena_scratch_cap, 2 * bht);
    float* D_pos = scratch;
    float* D_neg = scratch + bht;
    dim3 grid(T, B * H);
    int threads = (hd <= 32) ? 32 : ((hd <= 64) ? 64 : 128);
    dpb_fa_bwd_dq_kernel<<<grid, threads>>>(
        Q, K, V, gamma, O_pos, O_neg, Z_pos, Z_neg, dO, dQ, dgamma, D_pos, D_neg, B, T, H, hd, scale
    );
    dpb_fa_bwd_dkv_kernel<<<grid, threads>>>(
        Q, K, V, gamma, O_pos, O_neg, Z_pos, Z_neg, D_pos, D_neg, dO, dK, dV, B, T, H, hd, scale
    );
}

void galois_cuda_crea_fwd_f32(
    const float* Q, const float* K, const float* V, const float* B_inj, const float* g_raw,
    float* Z, float* H_tanh, float* A_mat,
    int B, int T, int H, int hd, float scale
) {
    dim3 grid_a(T, B * H);
    int th_a = (hd <= 64) ? 64 : 128;
    crea_attn_weights_kernel<<<grid_a, th_a>>>(Q, K, A_mat, B, T, H, hd, scale);
    crea_solve_fwd_kernel<<<B * H, hd>>>(A_mat, V, B_inj, g_raw, Z, H_tanh, B, T, H, hd);
}

void galois_cuda_crea_bwd_f32(
    const float* Q, const float* K, const float* V, const float* A_mat,
    const float* Z, const float* H_tanh, const float* g_raw, const float* dZ,
    float* dQ, float* dK, float* dV, float* dB_inj, float* d_g_raw,
    int B, int T, int H, int hd, float scale
) {
    size_t bh = (size_t)B * H;
    size_t lam_sz = bh * T * hd;
    size_t du_sz  = bh * T * hd;
    size_t ds_sz  = bh * T * T;
    float* scratch = ensure_buf(g_arena_scratch, g_arena_scratch_cap, lam_sz + du_sz + ds_sz);
    float* lam_buf = scratch;
    float* dU_buf  = scratch + lam_sz;
    float* dS_buf  = scratch + lam_sz + du_sz;

    int th_adj = (hd <= 32) ? 32 : ((hd <= 64) ? 64 : 128);
    crea_adjoint_bwd_kernel<<<bh, th_adj>>>(
        A_mat, V, H_tanh, g_raw, dZ, lam_buf, dU_buf, dV, dB_inj, d_g_raw, B, T, H, hd
    );
    dim3 grid_t(T, bh);
    crea_bwd_ds_kernel<<<grid_t, th_adj>>>(A_mat, Z, dU_buf, dS_buf, B, T, H, hd);
    crea_bwd_dq_dk_kernel<<<grid_t, hd>>>(dS_buf, Q, K, dQ, dK, B, T, H, hd, scale);
}

void galois_cuda_masked_sdpa_fwd_f32(
    const float* Q, const float* K, const float* V, const float* active_mask,
    float* O, float* LSE, int B, int T, int H, int hd, float scale
) {
    dim3 grid(T, B * H);
    int threads = (hd <= 32) ? 32 : ((hd <= 64) ? 64 : 128);
    masked_sdpa_fwd_kernel<<<grid, threads>>>(Q, K, V, active_mask, O, LSE, B, T, H, hd, scale);
}

void galois_cuda_masked_sdpa_bwd_f32(
    const float* Q, const float* K, const float* V, const float* O, const float* LSE,
    const float* dO, const float* active_mask,
    float* dQ, float* dK, float* dV, int B, int T, int H, int hd, float scale
) {
    size_t bht = (size_t)B * H * T;
    float* D_buf = ensure_buf(g_arena_scratch, g_arena_scratch_cap, bht);
    dim3 grid(T, B * H);
    int threads = (hd <= 32) ? 32 : ((hd <= 64) ? 64 : 128);
    masked_sdpa_bwd_dq_kernel<<<grid, threads>>>(
        Q, K, V, O, LSE, dO, active_mask, dQ, D_buf, B, T, H, hd, scale
    );
    masked_sdpa_bwd_dkv_kernel<<<grid, threads>>>(
        Q, K, V, LSE, D_buf, dO, active_mask, dK, dV, B, T, H, hd, scale
    );
}

void galois_cuda_asqe_update_fwd_f32(
    const float* s_in, const float* cand, const float* alpha_raw, const float* active_in,
    float* s_out, float* active_out, int BT, int H, int hd, float tau
) {
    int D = H * hd;
    int threads = (D <= 64) ? 64 : ((D <= 128) ? 128 : 256);
    asqe_update_fwd_kernel<<<BT, threads>>>(s_in, cand, alpha_raw, active_in, s_out, active_out, BT, H, hd, tau);
}

void galois_cuda_asqe_update_bwd_f32(
    const float* s_in, const float* cand, const float* alpha_raw, const float* active_in,
    const float* ds_out, float* ds_in, float* dcand, float* dalpha_raw,
    int BT, int H, int hd
) {
    dim3 grid(BT, H);
    int threads = (hd <= 32) ? 32 : ((hd <= 64) ? 64 : 128);
    asqe_update_bwd_kernel<<<grid, threads>>>(
        s_in, cand, alpha_raw, active_in, ds_out, ds_in, dcand, dalpha_raw, BT, H, hd
    );
}

__global__ void tpr_prep_fwd_kernel(
    const float* __restrict__ proj,      // [rows, 5 * D]
    const float* __restrict__ gates_raw, // [rows, 2 * H]
    float* __restrict__ r1, float* __restrict__ r1_inv,
    float* __restrict__ r2, float* __restrict__ r2_inv,
    float* __restrict__ q1, float* __restrict__ q1_inv,
    float* __restrict__ q2, float* __restrict__ q2_inv,
    float* __restrict__ f,
    float* __restrict__ gamma, float* __restrict__ beta,
    int rows, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int rh = idx >> 4;
    int d16 = idx & 15;
    if (rh >= rows * H) return;
    int row = rh / H;
    int h = rh % H;
    int D = H * 16;
    size_t out_off = (size_t)row * D + h * 16 + d16;
    size_t p_base = (size_t)row * 5 * D + h * 16 + d16;

    auto norm_store = [&](int k, float* out, float* inv_out) {
        float v = proj[p_base + (size_t)k * D];
        float sq = v * v;
        #pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, sh, 16);
        float inv = rsqrtf(sq + 1e-6f);
        out[out_off] = v * inv;
        if (d16 == 0) inv_out[rh] = inv;
    };
    norm_store(0, r1, r1_inv);
    norm_store(1, r2, r2_inv);
    norm_store(2, q1, q1_inv);
    norm_store(3, q2, q2_inv);
    f[out_off] = proj[p_base + (size_t)4 * D];

    if (d16 == 0) {
        float gr = gates_raw[(size_t)row * 2 * H + h];
        float br = gates_raw[(size_t)row * 2 * H + H + h];
        gamma[rh] = 1.0f / (1.0f + expf(-(gr + 2.0f)));
        beta[rh]  = 2.0f / (1.0f + expf(-br));
    }
}

__global__ void tpr_prep_bwd_kernel(
    const float* __restrict__ r1, const float* __restrict__ r1_inv,
    const float* __restrict__ r2, const float* __restrict__ r2_inv,
    const float* __restrict__ q1, const float* __restrict__ q1_inv,
    const float* __restrict__ q2, const float* __restrict__ q2_inv,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    const float* __restrict__ dr1_n, const float* __restrict__ dr2_n,
    const float* __restrict__ dq1_n, const float* __restrict__ dq2_n,
    const float* __restrict__ df,
    const float* __restrict__ dgam, const float* __restrict__ dbet,
    float* __restrict__ dproj, float* __restrict__ dgates_raw,
    int rows, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int rh = idx >> 4;
    int d16 = idx & 15;
    if (rh >= rows * H) return;
    int row = rh / H;
    int h = rh % H;
    int D = H * 16;
    size_t off = (size_t)row * D + h * 16 + d16;
    size_t p_base = (size_t)row * 5 * D + h * 16 + d16;

    auto norm_bwd = [&](int k, const float* y_buf, const float* inv_buf, const float* dy_buf) {
        float y = y_buf[off];
        float dy = dy_buf[off];
        float inv = inv_buf[rh];
        float dot = y * dy;
        #pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, sh, 16);
        dproj[p_base + (size_t)k * D] = (dy - y * dot) * inv;
    };
    norm_bwd(0, r1, r1_inv, dr1_n);
    norm_bwd(1, r2, r2_inv, dr2_n);
    norm_bwd(2, q1, q1_inv, dq1_n);
    norm_bwd(3, q2, q2_inv, dq2_n);
    dproj[p_base + (size_t)4 * D] = df[off];

    if (d16 == 0) {
        float g = gamma[rh];
        float s = beta[rh] * 0.5f;
        dgates_raw[(size_t)row * 2 * H + h]     = dgam[rh] * g * (1.0f - g);
        dgates_raw[(size_t)row * 2 * H + H + h] = dbet[rh] * 2.0f * s * (1.0f - s);
    }
}

void galois_cuda_tpr_prep_fwd_f32(
    const float* proj, const float* gates_raw,
    float* r1, float* r1_inv, float* r2, float* r2_inv,
    float* q1, float* q1_inv, float* q2, float* q2_inv,
    float* f, float* gamma, float* beta, int rows, int H
) {
    int total = rows * H * 16;
    int grid = (total + 255) / 256;
    tpr_prep_fwd_kernel<<<grid, 256>>>(
        proj, gates_raw, r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta, rows, H
    );
}

void galois_cuda_tpr_prep_bwd_f32(
    const float* r1, const float* r1_inv, const float* r2, const float* r2_inv,
    const float* q1, const float* q1_inv, const float* q2, const float* q2_inv,
    const float* gamma, const float* beta,
    const float* dr1_n, const float* dr2_n, const float* dq1_n, const float* dq2_n,
    const float* df, const float* dgam, const float* dbet,
    float* dproj, float* dgates_raw, int rows, int H
) {
    int total = rows * H * 16;
    int grid = (total + 255) / 256;
    tpr_prep_bwd_kernel<<<grid, 256>>>(
        r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, gamma, beta,
        dr1_n, dr2_n, dq1_n, dq2_n, df, dgam, dbet, dproj, dgates_raw, rows, H
    );
}

void galois_cuda_tri_delta_tpr_fwd_f32(
    const float* r1, const float* r2, const float* q1, const float* q2, const float* f,
    const float* gamma, const float* beta, float* y, float* s_ckpt,
    int B, int T, int H
) {
    tri_delta_tpr_fwd_kernel<<<B * H, 256>>>(r1, r2, q1, q2, f, gamma, beta, y, s_ckpt, B, T, H);
}

void galois_cuda_tri_delta_tpr_bwd_f32(
    const float* r1, const float* r2, const float* q1, const float* q2, const float* f,
    const float* gamma, const float* beta, const float* s_ckpt, const float* dy,
    float* dr1, float* dr2, float* dq1, float* dq2, float* df, float* dgamma, float* dbeta,
    int B, int T, int H
) {
    tri_delta_tpr_bwd_kernel<<<B * H, 256>>>(
        r1, r2, q1, q2, f, gamma, beta, s_ckpt, dy,
        dr1, dr2, dq1, dq2, df, dgamma, dbeta, B, T, H
    );
}

void galois_cuda_ws_dps_fwd_f32(
    const float* V, const float* gates_raw, float* Y, float* S_ckpt,
    int B, int T, int H, int hd
) {
    int n_wy = (hd + 15) / 16;
    if (n_wy > 8) n_wy = 8;
    dim3 block(32, n_wy);
    ws_dps_fwd_kernel<<<B * H, block>>>(V, gates_raw, Y, S_ckpt, B, T, H, hd);
}

void galois_cuda_ws_dps_bwd_f32(
    const float* V, const float* gates_raw, const float* S_ckpt, const float* dY,
    float* dV, float* d_gates_raw, int B, int T, int H, int hd
) {
    size_t work_sz = (size_t)B * H * DPS_CHUNK * DPS_DEPTH * hd;
    float* s_work = ensure_buf(g_arena_scratch, g_arena_scratch_cap, work_sz);
    int n_wy = (hd + 15) / 16;
    if (n_wy > 8) n_wy = 8;
    dim3 block(32, n_wy);
    ws_dps_bwd_kernel<<<B * H, block>>>(V, gates_raw, S_ckpt, dY, s_work, dV, d_gates_raw, B, T, H, hd);
}

} // extern "C"
