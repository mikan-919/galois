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
    int rows, int H, int r2_act, int topk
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

    auto norm_store = [&](int k, float* out, float* inv_out, int act) {
        float v = proj[p_base + (size_t)k * D];
        if (act == 1) {
            v = 1.0f / (1.0f + expf(-v));
        } else if (act == 2) {
            v = (v > 20.0f) ? v : log1pf(expf(v));
        }
        if (topk > 0 && topk < 16) {
            float rem_sc = (act == 0) ? fabsf(v) : v;
            bool keep = false;
            for (int kk = 0; kk < topk; ++kk) {
                float best_v = rem_sc;
                int best_l = d16;
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffff, best_v, sh, 16);
                    int ol = __shfl_xor_sync(0xffffffff, best_l, sh, 16);
                    if (ov > best_v || (ov == best_v && ol < best_l)) {
                        best_v = ov;
                        best_l = ol;
                    }
                }
                if (d16 == best_l) {
                    keep = true;
                    rem_sc = -1.0f;
                }
            }
            if (!keep) v = 0.0f;
        }
        float sq = v * v;
        #pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, sh, 16);
        float inv = rsqrtf(sq + 1e-6f);
        out[out_off] = v * inv;
        if (d16 == 0) inv_out[rh] = inv;
    };
    norm_store(0, r1, r1_inv, 0);
    norm_store(1, r2, r2_inv, r2_act);
    norm_store(2, q1, q1_inv, 0);
    norm_store(3, q2, q2_inv, r2_act);
    f[out_off] = proj[p_base + (size_t)4 * D];

    if (d16 == 0) {
        float gr = gates_raw[(size_t)row * 2 * H + h];
        float br = gates_raw[(size_t)row * 2 * H + H + h];
        float g_bias = (H > 1) ? (1.5f + 4.5f * ((float)h / (float)(H - 1))) : 2.0f;
        gamma[rh] = 1.0f / (1.0f + expf(-(gr + g_bias)));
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
    int rows, int H, int r2_act, int topk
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

    auto norm_bwd = [&](int k, const float* y_buf, const float* inv_buf, const float* dy_buf, int act) {
        float y = y_buf[off];
        float dy = dy_buf[off];
        float inv = inv_buf[rh];
        float dot = y * dy;
        #pragma unroll
        for (int sh = 8; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, sh, 16);
        float dz = 0.0f;
        if (!(topk > 0 && topk < 16 && y == 0.0f)) {
            dz = (dy - y * dot) * inv;
            if (act == 1) {
                float z = y / inv;
                dz *= z * (1.0f - z);
            } else if (act == 2) {
                float z = y / inv;
                dz *= -expm1f(-z);
            }
        }
        dproj[p_base + (size_t)k * D] = dz;
    };
    norm_bwd(0, r1, r1_inv, dr1_n, 0);
    norm_bwd(1, r2, r2_inv, dr2_n, r2_act);
    norm_bwd(2, q1, q1_inv, dq1_n, 0);
    norm_bwd(3, q2, q2_inv, dq2_n, r2_act);
    dproj[p_base + (size_t)4 * D] = df[off];

    if (d16 == 0) {
        float g = gamma[rh];
        float s = beta[rh] * 0.5f;
        dgates_raw[(size_t)row * 2 * H + h]     = dgam[rh] * g * (1.0f - g);
        dgates_raw[(size_t)row * 2 * H + H + h] = dbet[rh] * 2.0f * s * (1.0f - s);
    }
}

// =============================================================================
// 4b. Bi-Sparse Freeze Tri-Delta TPR (2-Axis Top-k <= 4 + Active-Only Decay)
//     Inactive (a, b) slots are completely frozen (gamma = 1, zero traffic).
// =============================================================================

#define BS_TPR_CHUNK 16
#define BS_TPR_MAXK 4

__global__ void __launch_bounds__(256, 2) bi_sparse_freeze_tpr_fwd_kernel(
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ f,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ y,
    float* __restrict__ s_ckpt_f, // [B*H, n_c, 4096] packed bf16
    int B, int T, int H
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int m = tid >> 4;
    int a = tid & 15;
    int D = H * 16;
    int n_c = (T + BS_TPR_CHUNK - 1) / BS_TPR_CHUNK;
    __nv_bfloat16* s_ckpt = reinterpret_cast<__nv_bfloat16*>(s_ckpt_f);

    float s[16];
    #pragma unroll
    for (int bb = 0; bb < 16; ++bb) s[bb] = 0.0f;

    __shared__ float r1_s[16][16], r2_s[16][16], q1_s[16][16], q2_s[16][16], f_s[16][16], y_s[16][16];
    __shared__ float gam_s[16], bet_s[16];
    __shared__ int r2_idx[16][BS_TPR_MAXK], q2_idx[16][BS_TPR_MAXK];
    __shared__ float r2_val[16][BS_TPR_MAXK], q2_val[16][BS_TPR_MAXK];
    __shared__ int r2_cnt[16], q2_cnt[16];

    for (int c = 0; c < n_c; ++c) {
        int t0 = c * BS_TPR_CHUNK;
        int clen = min(BS_TPR_CHUNK, T - t0);

        // Save BF16 checkpoint at chunk entry
        __nv_bfloat16* ck_base = s_ckpt + ((size_t)bh * n_c + c) * 4096;
        store_bf16_16(ck_base + (a * 16 + m) * 16, s);

        // Coalesced load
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

        // Extract sparse indices for r2 and q2 (up to BS_TPR_MAXK)
        if (tid < clen) {
            int rc = 0, qc = 0;
            for (int bb = 0; bb < 16; ++bb) {
                float rv = r2_s[tid][bb];
                if (rv != 0.0f && rc < BS_TPR_MAXK) {
                    r2_idx[tid][rc] = bb;
                    r2_val[tid][rc] = rv;
                    ++rc;
                }
                float qv = q2_s[tid][bb];
                if (qv != 0.0f && qc < BS_TPR_MAXK) {
                    q2_idx[tid][qc] = bb;
                    q2_val[tid][qc] = qv;
                    ++qc;
                }
            }
            r2_cnt[tid] = rc;
            q2_cnt[tid] = qc;
        }
        __syncthreads();

        // Zero-syncthreads sparse recurrence over chunk
        for (int t = 0; t < clen; ++t) {
            float r1a = r1_s[t][a];
            float p_part = 0.0f;
            int rc = r2_cnt[t];
            if (r1a != 0.0f) {
                float sr2 = 0.0f;
                for (int j = 0; j < rc; ++j) {
                    sr2 += s[r2_idx[t][j]] * r2_val[t][j];
                }
                p_part = sr2 * r1a;
            }
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                p_part += __shfl_xor_sync(0xffffffff, p_part, sh, 16);
            }
            float u_m = bet_s[t] * (f_s[t][m] - p_part);
            if (r1a != 0.0f) {
                float g = gam_s[t];
                float ur1 = u_m * r1a;
                for (int j = 0; j < rc; ++j) {
                    int bb = r2_idx[t][j];
                    s[bb] = g * s[bb] + ur1 * r2_val[t][j];
                }
            }
            float q1a = q1_s[t][a];
            float y_part = 0.0f;
            int qc = q2_cnt[t];
            if (q1a != 0.0f) {
                float sq2 = 0.0f;
                for (int j = 0; j < qc; ++j) {
                    sq2 += s[q2_idx[t][j]] * q2_val[t][j];
                }
                y_part = sq2 * q1a;
            }
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                y_part += __shfl_down_sync(0xffffffff, y_part, sh, 16);
            }
            if (a == 0) y_s[t][m] = y_part;
        }
        __syncthreads();

        if (m < clen) {
            size_t off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
            y[off] = y_s[m][a];
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) bi_sparse_freeze_tpr_bwd_kernel(
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ f,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ s_ckpt_f,
    const float* __restrict__ dy,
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
    int tid = threadIdx.x;
    int m = tid >> 4;
    int a = tid & 15;
    int D = H * 16;
    int n_c = (T + BS_TPR_CHUNK - 1) / BS_TPR_CHUNK;
    const __nv_bfloat16* s_ckpt = reinterpret_cast<const __nv_bfloat16*>(s_ckpt_f);

    float ds[16], s[16];
    #pragma unroll
    for (int bb = 0; bb < 16; ++bb) { ds[bb] = 0.0f; s[bb] = 0.0f; }

    __shared__ float r1_s[16][16], r2_s[16][16], q1_s[16][16], q2_s[16][16], f_s[16][16], dy_s[16][16];
    __shared__ float gam_s[16], bet_s[16], p_s[16][16], u_s[16][16];
    __shared__ float sprev_s[16][16][BS_TPR_MAXK][BS_TPR_MAXK]; // 16 KB
    __shared__ int8_t r1_pos[16][16];
    __shared__ int r2_idx[16][BS_TPR_MAXK], q2_idx[16][BS_TPR_MAXK];
    __shared__ float r2_val[16][BS_TPR_MAXK], q2_val[16][BS_TPR_MAXK];
    __shared__ int r2_cnt[16], q2_cnt[16];
    __shared__ float tmp1_s[16][16], tmp2_s[16][BS_TPR_MAXK], tmp_sc_s[16][2];

    for (int c = n_c - 1; c >= 0; --c) {
        int t0 = c * BS_TPR_CHUNK;
        int clen = min(BS_TPR_CHUNK, T - t0);

        const __nv_bfloat16* ck_base = s_ckpt + ((size_t)bh * n_c + c) * 4096;
        load_bf16_16(ck_base + (a * 16 + m) * 16, s);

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
        }
        __syncthreads();

        if (tid < clen) {
            int r1c = 0, rc = 0, qc = 0;
            for (int bb = 0; bb < 16; ++bb) {
                if (r1_s[tid][bb] != 0.0f && r1c < BS_TPR_MAXK) {
                    r1_pos[tid][bb] = (int8_t)(r1c++);
                } else {
                    r1_pos[tid][bb] = -1;
                }
                float rv = r2_s[tid][bb];
                if (rv != 0.0f && rc < BS_TPR_MAXK) {
                    r2_idx[tid][rc] = bb;
                    r2_val[tid][rc] = rv;
                    ++rc;
                }
                float qv = q2_s[tid][bb];
                if (qv != 0.0f && qc < BS_TPR_MAXK) {
                    q2_idx[tid][qc] = bb;
                    q2_val[tid][qc] = qv;
                    ++qc;
                }
            }
            r2_cnt[tid] = rc;
            q2_cnt[tid] = qc;
        }
        __syncthreads();

        // Forward replay within chunk, saving active S_{t-1} slots into sprev_s
        for (int t = 0; t < clen; ++t) {
            int i1 = (int)r1_pos[t][a];
            float r1a = r1_s[t][a];
            int rc = r2_cnt[t];
            float p_part = 0.0f;
            if (i1 >= 0) {
                float sr2 = 0.0f;
                for (int j = 0; j < rc; ++j) {
                    int bb = r2_idx[t][j];
                    float sv = s[bb];
                    sprev_s[t][m][i1][j] = sv;
                    sr2 += sv * r2_val[t][j];
                }
                p_part = sr2 * r1a;
            }
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                p_part += __shfl_xor_sync(0xffffffff, p_part, sh, 16);
            }
            float u_m = bet_s[t] * (f_s[t][m] - p_part);
            if (a == 0) {
                p_s[t][m] = p_part;
                u_s[t][m] = u_m;
            }
            if (i1 >= 0) {
                float g = gam_s[t];
                float ur1 = u_m * r1a;
                for (int j = 0; j < rc; ++j) {
                    int bb = r2_idx[t][j];
                    s[bb] = g * s[bb] + ur1 * r2_val[t][j];
                }
            }
        }
        __syncthreads();

        // Reverse walk t = clen-1 .. 0
        for (int t = clen - 1; t >= 0; --t) {
            size_t tok_off = ((size_t)(b * T + t0 + t) * D) + h * 16;
            size_t g_off = (size_t)(b * T + t0 + t) * H + h;
            float dy_m = dy_s[t][m];

            // 1. Query readout backward (s holds exact S_t)
            float q1a = q1_s[t][a];
            int qc = q2_cnt[t];
            float dq1_loc = 0.0f;
            if (q1a != 0.0f) {
                for (int j = 0; j < qc; ++j) {
                    int bb = q2_idx[t][j];
                    dq1_loc += dy_m * s[bb] * q2_val[t][j];
                }
            }
            for (int j = 0; j < qc; ++j) {
                int bb = q2_idx[t][j];
                float sq1 = (q1a != 0.0f) ? (s[bb] * q1a) : 0.0f;
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) sq1 += __shfl_down_sync(0xffffffff, sq1, sh, 16);
                if (a == 0) tmp2_s[m][j] = dy_m * sq1;
            }
            if (q1a != 0.0f) {
                float dy_q1 = dy_m * q1a;
                for (int j = 0; j < qc; ++j) {
                    int bb = q2_idx[t][j];
                    ds[bb] += dy_q1 * q2_val[t][j];
                }
            }
            tmp1_s[m][a] = dq1_loc;
            __syncthreads();

            if (m == 0) {
                float sum1 = 0.0f;
                #pragma unroll
                for (int mm = 0; mm < 16; ++mm) sum1 += tmp1_s[mm][a];
                dq1[tok_off + a] = sum1;
                if (q2_s[t][a] == 0.0f) dq2[tok_off + a] = 0.0f;
            } else if (m == 1 && a < qc) {
                float sum2 = 0.0f;
                #pragma unroll
                for (int mm = 0; mm < 16; ++mm) sum2 += tmp2_s[mm][a];
                dq2[tok_off + q2_idx[t][a]] = sum2;
            }
            __syncthreads();

            // 2. Restore exact S_{t-1} on active write slots
            int i1 = (int)r1_pos[t][a];
            int rc = r2_cnt[t];
            if (i1 >= 0) {
                for (int j = 0; j < rc; ++j) {
                    s[r2_idx[t][j]] = sprev_s[t][m][i1][j];
                }
            }

            // 3. State update backward (s holds exact S_{t-1}, ds holds dS_t)
            float r1a = r1_s[t][a];
            float du_part = 0.0f;
            float dgam_part = 0.0f;
            if (i1 >= 0) {
                float dsr2 = 0.0f;
                for (int j = 0; j < rc; ++j) {
                    int bb = r2_idx[t][j];
                    dsr2 += ds[bb] * r2_val[t][j];
                    dgam_part += ds[bb] * s[bb];
                }
                du_part = dsr2 * r1a;
            }
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                du_part += __shfl_xor_sync(0xffffffff, du_part, sh, 16);
                dgam_part += __shfl_down_sync(0xffffffff, dgam_part, sh, 16);
            }
            float bet = bet_s[t];
            float gam = gam_s[t];
            float dp_m = -bet * du_part;
            float u_m = u_s[t][m];
            if (a == 0) {
                df[tok_off + m] = bet * du_part;
                tmp_sc_s[m][0] = dgam_part;
                tmp_sc_s[m][1] = du_part * (f_s[t][m] - p_s[t][m]);
            }

            float dr1_loc = 0.0f;
            if (i1 >= 0) {
                for (int j = 0; j < rc; ++j) {
                    int bb = r2_idx[t][j];
                    dr1_loc += (ds[bb] * u_m + dp_m * s[bb]) * r2_val[t][j];
                }
            }
            for (int j = 0; j < rc; ++j) {
                int bb = r2_idx[t][j];
                float v2 = (i1 >= 0) ? ((ds[bb] * u_m + dp_m * s[bb]) * r1a) : 0.0f;
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, sh, 16);
                if (a == 0) tmp2_s[m][j] = v2;
            }
            if (i1 >= 0) {
                float dpr1 = dp_m * r1a;
                for (int j = 0; j < rc; ++j) {
                    int bb = r2_idx[t][j];
                    ds[bb] = gam * ds[bb] + dpr1 * r2_val[t][j];
                }
            }
            tmp1_s[m][a] = dr1_loc;
            __syncthreads();

            if (m == 0) {
                float sum1 = 0.0f;
                #pragma unroll
                for (int mm = 0; mm < 16; ++mm) sum1 += tmp1_s[mm][a];
                dr1[tok_off + a] = sum1;
                if (r2_s[t][a] == 0.0f) dr2[tok_off + a] = 0.0f;
            } else if (m == 1 && a < rc) {
                float sum2 = 0.0f;
                #pragma unroll
                for (int mm = 0; mm < 16; ++mm) sum2 += tmp2_s[mm][a];
                dr2[tok_off + r2_idx[t][a]] = sum2;
            }
            if (tid == 0) {
                float sg = 0.0f, sb = 0.0f;
                #pragma unroll
                for (int mm = 0; mm < 16; ++mm) {
                    sg += tmp_sc_s[mm][0];
                    sb += tmp_sc_s[mm][1];
                }
                dgamma[g_off] = sg;
                dbeta[g_off] = sb;
            }
            __syncthreads();
        }
    }
}

// =============================================================================
// 4c. MES-TPR: Delta-Residual Overflow Bank + Zero-Projection Kronecker Attn
//     O(1) ~ O(L) elastic memory sharing L2-normalized (r1, r2, q1, q2, f).
// =============================================================================

__global__ void kron_bank_select_kernel(
    const float* __restrict__ surp,  // [B, T, H]
    int* __restrict__ bank_pos,      // [B*H, T]
    int* __restrict__ prefix_cnt,    // [B*H, T]
    int* __restrict__ bank_len,      // [B*H]
    float tau, int B, int T, int H
) {
    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int cnt = 0;
    size_t bh_base = (size_t)bh * T;
    for (int t = 0; t < T; ++t) {
        float s = surp[(size_t)(b * T + t) * H + h];
        if (s > tau) {
            bank_pos[bh_base + cnt] = t;
            ++cnt;
        }
        prefix_cnt[bh_base + t] = cnt;
    }
    bank_len[bh] = cnt;
}

__global__ void __launch_bounds__(256, 2) kron_overflow_attn_fwd_kernel(
    const float* __restrict__ r1,        // [B, T, H, 16]
    const float* __restrict__ r2,        // [B, T, H, 16]
    const float* __restrict__ q1,        // [B, T, H, 16]
    const float* __restrict__ q2,        // [B, T, H, 16]
    const float* __restrict__ f,         // [B, T, H, 16]
    const float* __restrict__ y_base,    // [B, T, H, 16]
    const float* __restrict__ alpha_raw, // [B, T, H]
    const int* __restrict__ bank_pos,    // [B*H, T]
    const int* __restrict__ prefix_cnt,  // [B*H, T]
    float* __restrict__ y_out,           // [B, T, H, 16]
    float* __restrict__ o_bank,          // [B, T, H, 16]
    float* __restrict__ lse,             // [B, T, H]
    float alpha_bias, int cap, int B, int T, int H
) {
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int m = tid >> 4; // 0..15 query row
    int a = tid & 15; // 0..15 head dim
    int D = H * 16;
    int t0 = q_tile * 16;
    int qlen = min(16, T - t0);
    if (qlen <= 0) return;

    size_t bh_base = (size_t)bh * T;
    int blk_m_end = prefix_cnt[bh_base + (t0 + qlen - 1)];
    int first_end = prefix_cnt[bh_base + t0];
    int blk_m_start = (cap > 0 && first_end > cap) ? (first_end - cap) : 0;

    float q1_reg = 0.0f, q2_reg = 0.0f;
    int my_m_end = 0, my_m_start = 0;
    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
        q1_reg = q1[q_off];
        q2_reg = q2[q_off];
        my_m_end = prefix_cnt[bh_base + (t0 + m)];
        my_m_start = (cap > 0 && my_m_end > cap) ? (my_m_end - cap) : 0;
    }

    // Softmax-1 (virtual zero-sink at score=0, value=0)
    float m_max = 0.0f;
    float l_sum = 1.0f;
    float o_acc = 0.0f;

    __shared__ float r1_s[16][16], r2_s[16][16], f_s[16][16];

    for (int k0 = blk_m_start; k0 < blk_m_end; k0 += 16) {
        int klen = min(16, blk_m_end - k0);
        if (m < klen) {
            int pos = bank_pos[bh_base + (k0 + m)];
            size_t k_off = ((size_t)(b * T + pos) * D) + h * 16 + a;
            r1_s[m][a] = r1[k_off];
            r2_s[m][a] = r2[k_off];
            f_s[m][a]  = f[k_off];
        }
        __syncthreads();

        for (int k = 0; k < klen; ++k) {
            int j_idx = k0 + k;
            float c1 = q1_reg * r1_s[k][a];
            float c2 = q2_reg * r2_s[k][a];
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                c1 += __shfl_xor_sync(0xffffffff, c1, sh, 16);
                c2 += __shfl_xor_sync(0xffffffff, c2, sh, 16);
            }
            if (m < qlen && j_idx >= my_m_start && j_idx < my_m_end) {
                float score = 16.0f * c1 * c2;
                float m_new = fmaxf(m_max, score);
                float exp_old = expf(m_max - m_new);
                float exp_s = expf(score - m_new);
                l_sum = l_sum * exp_old + exp_s;
                o_acc = o_acc * exp_old + exp_s * f_s[k][a];
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
        size_t bth = (size_t)(b * T + t0 + m) * H + h;
        float o_val = o_acc / l_sum;
        float lse_val = m_max + logf(l_sum);
        float a_raw = alpha_raw[bth];
        float alpha = 1.0f / (1.0f + expf(-(a_raw + alpha_bias)));
        o_bank[q_off] = o_val;
        y_out[q_off] = y_base[q_off] + alpha * o_val;
        if (a == 0) {
            lse[bth] = lse_val;
        }
    }
}

__global__ void __launch_bounds__(256, 2) kron_overflow_attn_bwd_kernel(
    const float* __restrict__ r1,        // [B, T, H, 16]
    const float* __restrict__ r2,        // [B, T, H, 16]
    const float* __restrict__ q1,        // [B, T, H, 16]
    const float* __restrict__ q2,        // [B, T, H, 16]
    const float* __restrict__ f,         // [B, T, H, 16]
    const float* __restrict__ alpha_raw, // [B, T, H]
    const float* __restrict__ o_bank,    // [B, T, H, 16]
    const float* __restrict__ lse,       // [B, T, H]
    const int* __restrict__ bank_pos,    // [B*H, T]
    const int* __restrict__ prefix_cnt,  // [B*H, T]
    const float* __restrict__ dy,        // [B, T, H, 16]
    float* __restrict__ dr1,             // [B, T, H, 16] (accumulated via atomicAdd)
    float* __restrict__ dr2,             // [B, T, H, 16] (accumulated via atomicAdd)
    float* __restrict__ dq1,             // [B, T, H, 16] (accumulated in-place)
    float* __restrict__ dq2,             // [B, T, H, 16] (accumulated in-place)
    float* __restrict__ df,              // [B, T, H, 16] (accumulated via atomicAdd)
    float* __restrict__ dalpha_raw,      // [B, T, H] (written)
    float alpha_bias, int cap, int B, int T, int H
) {
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int m = tid >> 4;
    int a = tid & 15;
    int D = H * 16;
    int t0 = q_tile * 16;
    int qlen = min(16, T - t0);
    if (qlen <= 0) return;

    size_t bh_base = (size_t)bh * T;
    int blk_m_end = prefix_cnt[bh_base + (t0 + qlen - 1)];
    int first_end = prefix_cnt[bh_base + t0];
    int blk_m_start = (cap > 0 && first_end > cap) ? (first_end - cap) : 0;

    float q1_reg = 0.0f, q2_reg = 0.0f, do_reg = 0.0f;
    float lse_reg = 0.0f, D_reg = 0.0f, dalpha_val = 0.0f;
    int my_m_end = 0, my_m_start = 0;

    float dy_o_part = 0.0f;
    float alpha = 0.0f;
    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
        size_t bth = (size_t)(b * T + t0 + m) * H + h;
        q1_reg = q1[q_off];
        q2_reg = q2[q_off];
        float dy_v = dy[q_off];
        float o_v = o_bank[q_off];
        float a_raw = alpha_raw[bth];
        alpha = 1.0f / (1.0f + expf(-(a_raw + alpha_bias)));
        do_reg = alpha * dy_v;
        dy_o_part = dy_v * o_v;
        lse_reg = lse[bth];
        my_m_end = prefix_cnt[bh_base + (t0 + m)];
        my_m_start = (cap > 0 && my_m_end > cap) ? (my_m_end - cap) : 0;
    }
    #pragma unroll
    for (int sh = 8; sh > 0; sh >>= 1) {
        dy_o_part += __shfl_xor_sync(0xffffffff, dy_o_part, sh, 16);
    }
    if (m < qlen) {
        dalpha_val = dy_o_part * alpha * (1.0f - alpha);
        D_reg = alpha * dy_o_part;
    }

    float dq1_acc = 0.0f, dq2_acc = 0.0f;

    __shared__ float r1_s[16][16], r2_s[16][16], f_s[16][16];
    __shared__ float dr1_s[16][16], dr2_s[16][16], df_s[16][16];

    for (int k0 = blk_m_start; k0 < blk_m_end; k0 += 16) {
        int klen = min(16, blk_m_end - k0);
        if (m < klen) {
            int pos = bank_pos[bh_base + (k0 + m)];
            size_t k_off = ((size_t)(b * T + pos) * D) + h * 16 + a;
            r1_s[m][a] = r1[k_off];
            r2_s[m][a] = r2[k_off];
            f_s[m][a]  = f[k_off];
        }
        dr1_s[m][a] = 0.0f;
        dr2_s[m][a] = 0.0f;
        df_s[m][a]  = 0.0f;
        __syncthreads();

        for (int k = 0; k < klen; ++k) {
            int j_idx = k0 + k;
            float c1 = q1_reg * r1_s[k][a];
            float c2 = q2_reg * r2_s[k][a];
            float dof = do_reg * f_s[k][a];
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                c1  += __shfl_xor_sync(0xffffffff, c1,  sh, 16);
                c2  += __shfl_xor_sync(0xffffffff, c2,  sh, 16);
                dof += __shfl_xor_sync(0xffffffff, dof, sh, 16);
            }
            if (m < qlen && j_idx >= my_m_start && j_idx < my_m_end) {
                float score = 16.0f * c1 * c2;
                float p = expf(score - lse_reg);
                float ds = p * (dof - D_reg);
                float dc1 = 16.0f * ds * c2;
                float dc2 = 16.0f * ds * c1;
                dq1_acc += dc1 * r1_s[k][a];
                dq2_acc += dc2 * r2_s[k][a];
                atomicAdd(&dr1_s[k][a], dc1 * q1_reg);
                atomicAdd(&dr2_s[k][a], dc2 * q2_reg);
                atomicAdd(&df_s[k][a],  p * do_reg);
            }
        }
        __syncthreads();

        if (m < klen) {
            int pos = bank_pos[bh_base + (k0 + m)];
            size_t g_off = ((size_t)(b * T + pos) * D) + h * 16 + a;
            atomicAdd(&dr1[g_off], dr1_s[m][a]);
            atomicAdd(&dr2[g_off], dr2_s[m][a]);
            atomicAdd(&df[g_off],  df_s[m][a]);
        }
        __syncthreads();
    }

    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + t0 + m) * D) + h * 16 + a;
        dq1[q_off] += dq1_acc;
        dq2[q_off] += dq2_acc;
        if (a == 0) {
            dalpha_raw[(size_t)(b * T + t0 + m) * H + h] = dalpha_val;
        }
    }
}

// =============================================================================
// 4c. MES-TPR v2: Zero-Softmax Polynomial Attention + Strictly Causal 3D Kronecker Merge
//   attn_mode: 0 = Softmax-1, 1 = Zero-Softmax ReLU^2 (eps=0.05), 2 = Zero-Softmax ReLU^3 (eps=0.05)
//   merge_tau: <= 1.0 enables 3D Kronecker Rank-1 merge when (r1·r1_c)(r2·r2_c) > merge_tau;
//              > 1.0 disables merging (pure FIFO bounded/unbounded bank).
// =============================================================================

__global__ void kron_bank_merge_fwd_kernel(
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ f,
    const float* __restrict__ surp,
    const float* __restrict__ tau_surp_raw,
    const float* __restrict__ tau_merge_raw,
    float* __restrict__ mer_r1,
    float* __restrict__ mer_r2,
    float* __restrict__ mer_f,
    float* __restrict__ mer_r1_inv,
    float* __restrict__ mer_r2_inv,
    int* __restrict__ entry_t,
    int* __restrict__ superseded_at,
    int* __restrict__ parent,
    int* __restrict__ mass,
    int* __restrict__ prefix_cnt,
    int* __restrict__ min_active_e,
    int* __restrict__ bank_len,
    int* __restrict__ total_entries,
    float tau, float merge_tau, int cap, int B, int T, int H
) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int a = threadIdx.x; // 0..15
    int D = H * 16;

    size_t bh_t = (size_t)bh * T;
    size_t bh_v = (size_t)bh * T * 16;

    int e_cnt = 0;
    int active_cnt = 0;
    int min_act = 0;
    __shared__ int act_ids[512];
    int act_len = 0;

    float ema_mu = 0.0f;
    float ema_var = 0.01f;

    bool use_learn_ts = (tau_surp_raw != nullptr && tau < -5.0f);
    bool use_learn_tm = (tau_merge_raw != nullptr && merge_tau < -5.0f);
    float tau_s = 0.0f;
    if (use_learn_ts) {
        float raw_ts = tau_surp_raw[h];
        tau_s = (raw_ts > 20.0f) ? raw_ts : log1pf(expf(raw_ts));
    }
    float tau_m = 0.0f;
    if (use_learn_tm) {
        tau_m = 1.0f / (1.0f + expf(-tau_merge_raw[h]));
    }

    for (int t = 0; t < T; ++t) {
        float s = surp[(size_t)(b * T + t) * H + h];
        bool admit = false;
        float g_s = 1.0f;
        if (use_learn_ts) {
            admit = (s > tau_s);
            if (admit) {
                g_s = 1.0f / (1.0f + expf(-4.0f * (s - tau_s)));
            }
        } else if (tau >= 0.0f) {
            admit = (s > tau);
        } else {
            // Auto Z-score admission (strictly causal EMA): admit if s > mu + (-tau) * sigma
            if (t == 0) {
                ema_mu = s;
                ema_var = 0.01f;
                admit = true;
            } else {
                float sigma = sqrtf(ema_var + 1e-6f);
                admit = (s > ema_mu + (-tau) * sigma);
                float diff = s - ema_mu;
                ema_mu += 0.05f * diff;
                ema_var = 0.95f * (ema_var + 0.05f * diff * diff);
            }
        }
        if (admit) {
            size_t t_off = ((size_t)(b * T + t) * D) + h * 16 + a;
            float r1_t = r1[t_off];
            float r2_t = r2[t_off];
            float f_t  = f[t_off];

            int best_pos = -1;
            float best_sim = -2.0f;
            if ((use_learn_tm || merge_tau <= 1.0f) && act_len > 0) {
                for (int i = 0; i < act_len; ++i) {
                    int c = act_ids[i];
                    size_t c_off = bh_v + (size_t)c * 16 + a;
                    float c1 = r1_t * mer_r1[c_off];
                    float c2 = r2_t * mer_r2[c_off];
                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) {
                        c1 += __shfl_xor_sync(0x0000ffffu, c1, sh, 16);
                        c2 += __shfl_xor_sync(0x0000ffffu, c2, sh, 16);
                    }
                    float sim = c1 * c2;
                    if (sim > best_sim) {
                        best_sim = sim;
                        best_pos = i;
                    }
                }
            }

            bool do_merge = false;
            float g_m = 1.0f;
            if (use_learn_tm) {
                do_merge = (best_pos >= 0 && best_sim > tau_m);
                if (do_merge) {
                    g_m = 1.0f / (1.0f + expf(-6.0f * (best_sim - tau_m)));
                }
            } else if (merge_tau < 0.0f) {
                // Capacity-Triggered Auto 3D-Merge:
                // 1) Always collapse near-exact duplicates (sim > 0.985)
                // 2) When bank hits physical cap, merge into most similar positively-correlated slot
                bool near_exact = (best_pos >= 0 && best_sim > 0.985f);
                bool cap_full_merge = (cap > 0 && active_cnt >= cap && best_pos >= 0 && best_sim > 0.0f);
                do_merge = near_exact || cap_full_merge;
            } else if (merge_tau <= 1.0f) {
                do_merge = (best_pos >= 0 && best_sim > merge_tau);
            }

            int e = e_cnt;
            size_t e_off = bh_v + (size_t)e * 16 + a;
            if (do_merge) {
                int p = act_ids[best_pos];
                int m_new = mass[bh_t + p] + 1;
                float eta = g_m / (float)m_new;
                float one_m_eta = 1.0f - eta;
                size_t p_off = bh_v + (size_t)p * 16 + a;
                float u1 = one_m_eta * mer_r1[p_off] + eta * r1_t;
                float u2 = one_m_eta * mer_r2[p_off] + eta * r2_t;
                float uf = one_m_eta * mer_f[p_off]  + eta * (g_s * f_t);

                float n1 = u1 * u1;
                float n2 = u2 * u2;
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    n1 += __shfl_xor_sync(0x0000ffffu, n1, sh, 16);
                    n2 += __shfl_xor_sync(0x0000ffffu, n2, sh, 16);
                }
                float inv1 = rsqrtf(n1 + 1e-12f);
                float inv2 = rsqrtf(n2 + 1e-12f);
                mer_r1[e_off] = u1 * inv1;
                mer_r2[e_off] = u2 * inv2;
                mer_f[e_off]  = uf;
                if (a == 0) {
                    mer_r1_inv[bh_t + e] = inv1;
                    mer_r2_inv[bh_t + e] = inv2;
                    entry_t[bh_t + e] = t;
                    superseded_at[bh_t + e] = T;
                    superseded_at[bh_t + p] = t;
                    parent[bh_t + e] = p;
                    mass[bh_t + e] = m_new;
                    for (int i = best_pos; i < act_len - 1; ++i) act_ids[i] = act_ids[i + 1];
                    act_ids[act_len - 1] = e;
                }
            } else {
                mer_r1[e_off] = r1_t;
                mer_r2[e_off] = r2_t;
                mer_f[e_off]  = g_s * f_t;
                if (a == 0) {
                    mer_r1_inv[bh_t + e] = 1.0f;
                    mer_r2_inv[bh_t + e] = 1.0f;
                    entry_t[bh_t + e] = t;
                    superseded_at[bh_t + e] = T;
                    parent[bh_t + e] = -1;
                    mass[bh_t + e] = 1;
                }
                active_cnt++;
                if (cap > 0 && active_cnt > cap) {
                    if (a == 0 && act_len > 0) {
                        int old = act_ids[0];
                        superseded_at[bh_t + old] = t;
                        for (int i = 0; i < act_len - 1; ++i) act_ids[i] = act_ids[i + 1];
                        act_ids[act_len - 1] = e;
                    }
                    active_cnt--;
                } else {
                    if (act_len < 512) {
                        if (a == 0) act_ids[act_len] = e;
                        act_len++;
                    } else if (a == 0) {
                        for (int i = 0; i < 511; ++i) act_ids[i] = act_ids[i + 1];
                        act_ids[511] = e;
                    }
                }
            }
            e_cnt++;
            __syncwarp(0x0000ffffu);
            while (min_act < e_cnt && superseded_at[bh_t + min_act] <= t) {
                min_act++;
            }
        }
        if (a == 0) {
            prefix_cnt[bh_t + t] = e_cnt;
            min_active_e[bh_t + t] = min_act;
        }
    }
    if (a == 0) {
        bank_len[bh] = active_cnt;
        total_entries[bh] = e_cnt;
    }
}

// Fast SMEM-cached parallel active-slot scan for cap in [1, 64] (256 threads = 16 parallel slot workers x 16 lanes).
// Mathematically identical to kron_bank_merge_fwd_kernel (same tie-breaking via min slot_e, same FIFO eviction via min slot_e).
__global__ void __launch_bounds__(64, 6) kron_bank_merge_fwd_fast_kernel(
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ f,
    const float* __restrict__ surp,
    const float* __restrict__ tau_surp_raw,
    const float* __restrict__ tau_merge_raw,
    float* __restrict__ mer_r1,
    float* __restrict__ mer_r2,
    float* __restrict__ mer_f,
    float* __restrict__ mer_r1_inv,
    float* __restrict__ mer_r2_inv,
    int* __restrict__ entry_t,
    int* __restrict__ superseded_at,
    int* __restrict__ parent,
    int* __restrict__ mass,
    int* __restrict__ prefix_cnt,
    int* __restrict__ min_active_e,
    int* __restrict__ bank_len,
    int* __restrict__ total_entries,
    float tau, float merge_tau, int cap, int B, int T, int H
) {
    int bh = blockIdx.x;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int w = tid >> 4;   // 0..3 sub-warp (64 threads = 2 warps)
    int a = tid & 15;   // 0..15 dim lane
    int D = H * 16;

    size_t bh_t = (size_t)bh * T;
    size_t bh_v = (size_t)bh * T * 16;

    __shared__ float act_r1[64][16];
    __shared__ float act_r2[64][16];
    __shared__ float act_f[64][16];
    __shared__ int   slot_e[64];
    __shared__ int   slot_mass[64];
    __shared__ float red_sim[4];
    __shared__ int   red_slot[4];
    __shared__ int   red_e[4];
    __shared__ int   red_old_slot[4];
    __shared__ int   red_old_e[4];
    __shared__ int   s_do_merge;

    int e_cnt = 0;
    int active_cnt = 0;
    int act_len = 0;
    int min_act = 0;

    float ema_mu = 0.0f;
    float ema_var = 0.01f;

    bool use_learn_ts = (tau_surp_raw != nullptr && tau < -5.0f);
    bool use_learn_tm = (tau_merge_raw != nullptr && merge_tau < -5.0f);
    float tau_s = 0.0f;
    if (use_learn_ts) {
        float raw_ts = tau_surp_raw[h];
        tau_s = (raw_ts > 20.0f) ? raw_ts : log1pf(expf(raw_ts));
    }
    float tau_m = 0.0f;
    if (use_learn_tm) {
        tau_m = 1.0f / (1.0f + expf(-tau_merge_raw[h]));
    }
    bool need_sim = (use_learn_tm || merge_tau <= 1.0f);

    for (int t = 0; t < T; ++t) {
        float s = surp[(size_t)(b * T + t) * H + h];
        bool admit = false;
        float g_s = 1.0f;
        if (use_learn_ts) {
            admit = (s > tau_s);
            if (admit) {
                g_s = 1.0f / (1.0f + expf(-4.0f * (s - tau_s)));
            }
        } else if (tau >= 0.0f) {
            admit = (s > tau);
        } else {
            if (t == 0) {
                ema_mu = s;
                ema_var = 0.01f;
                admit = true;
            } else {
                float sigma = sqrtf(ema_var + 1e-6f);
                admit = (s > ema_mu + (-tau) * sigma);
                float diff = s - ema_mu;
                ema_mu += 0.05f * diff;
                ema_var = 0.95f * (ema_var + 0.05f * diff * diff);
            }
        }

        if (admit) {
            size_t t_off = ((size_t)(b * T + t) * D) + h * 16 + a;
            float r1_t = r1[t_off];
            float r2_t = r2[t_off];

            if (act_len > 0) {
                float my_best_sim = -2.0f;
                int my_best_slot = -1;
                int my_best_e = 0x7fffffff;
                int my_old_e = 0x7fffffff;
                int my_old_slot = -1;

                unsigned sub_mask = (w & 1) ? 0xffff0000u : 0x0000ffffu;
                for (int i = w; i < act_len; i += 4) {
                    int se = slot_e[i];
                    if (se < my_old_e) {
                        my_old_e = se;
                        my_old_slot = i;
                    }
                    if (need_sim) {
                        float c1 = r1_t * act_r1[i][a];
                        float c2 = r2_t * act_r2[i][a];
                        #pragma unroll
                        for (int sh = 8; sh > 0; sh >>= 1) {
                            c1 += __shfl_xor_sync(sub_mask, c1, sh, 16);
                            c2 += __shfl_xor_sync(sub_mask, c2, sh, 16);
                        }
                        float sim = c1 * c2;
                        if (sim > my_best_sim || (sim == my_best_sim && se < my_best_e)) {
                            my_best_sim = sim;
                            my_best_slot = i;
                            my_best_e = se;
                        }
                    }
                }
                if (a == 0) {
                    red_sim[w] = my_best_sim;
                    red_slot[w] = my_best_slot;
                    red_e[w] = my_best_e;
                    red_old_slot[w] = my_old_slot;
                    red_old_e[w] = my_old_e;
                }
                __syncthreads();
            }

            if (w == 0) {
                float best_sim = -2.0f;
                int best_slot = -1;
                int oldest_slot = -1;
                int oldest_e = 0x7fffffff;
                if (act_len > 0) {
                    int n_active_w = min(4, act_len);
                    bool valid_lane = (a < n_active_w);
                    float b_sim = (valid_lane && need_sim) ? red_sim[a] : -2.0f;
                    int b_slot  = (valid_lane && need_sim) ? red_slot[a] : -1;
                    int b_e     = (valid_lane && need_sim) ? red_e[a] : 0x7fffffff;
                    int o_e     = valid_lane ? red_old_e[a] : 0x7fffffff;
                    int o_slot  = valid_lane ? red_old_slot[a] : -1;
                    #pragma unroll
                    for (int sh = 2; sh > 0; sh >>= 1) {
                        float r_sim = __shfl_xor_sync(0x0000ffffu, b_sim, sh, 4);
                        int r_slot  = __shfl_xor_sync(0x0000ffffu, b_slot, sh, 4);
                        int r_e     = __shfl_xor_sync(0x0000ffffu, b_e, sh, 4);
                        if (r_sim > b_sim || (r_sim == b_sim && r_e < b_e)) {
                            b_sim = r_sim;
                            b_slot = r_slot;
                            b_e = r_e;
                        }
                        int ro_e    = __shfl_xor_sync(0x0000ffffu, o_e, sh, 4);
                        int ro_slot = __shfl_xor_sync(0x0000ffffu, o_slot, sh, 4);
                        if (ro_e < o_e) {
                            o_e = ro_e;
                            o_slot = ro_slot;
                        }
                    }
                    best_sim = __shfl_sync(0x0000ffffu, b_sim, 0, 16);
                    best_slot = __shfl_sync(0x0000ffffu, b_slot, 0, 16);
                    oldest_slot = __shfl_sync(0x0000ffffu, o_slot, 0, 16);
                    oldest_e = __shfl_sync(0x0000ffffu, o_e, 0, 16);
                }

                bool do_merge = false;
                float g_m = 1.0f;
                if (use_learn_tm) {
                    do_merge = (best_slot >= 0 && best_sim > tau_m);
                    if (do_merge) {
                        g_m = 1.0f / (1.0f + expf(-6.0f * (best_sim - tau_m)));
                    }
                } else if (merge_tau < 0.0f) {
                    bool near_exact = (best_slot >= 0 && best_sim > 0.985f);
                    bool cap_full_merge = (active_cnt >= cap && best_slot >= 0 && best_sim > 0.0f);
                    do_merge = near_exact || cap_full_merge;
                } else if (merge_tau <= 1.0f) {
                    do_merge = (best_slot >= 0 && best_sim > merge_tau);
                }

                float f_t = f[t_off];
                int e = e_cnt;
                size_t e_off = bh_v + (size_t)e * 16 + a;
                bool need_recompute_min = false;
                int next_act_len = act_len;
                if (do_merge) {
                    int p = slot_e[best_slot];
                    int m_new = slot_mass[best_slot] + 1;
                    float eta = g_m / (float)m_new;
                    float one_m_eta = 1.0f - eta;
                    float u1 = one_m_eta * act_r1[best_slot][a] + eta * r1_t;
                    float u2 = one_m_eta * act_r2[best_slot][a] + eta * r2_t;
                    float uf = one_m_eta * act_f[best_slot][a]  + eta * (g_s * f_t);

                    float n1 = u1 * u1;
                    float n2 = u2 * u2;
                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) {
                        n1 += __shfl_xor_sync(0x0000ffffu, n1, sh, 16);
                        n2 += __shfl_xor_sync(0x0000ffffu, n2, sh, 16);
                    }
                    float inv1 = rsqrtf(n1 + 1e-12f);
                    float inv2 = rsqrtf(n2 + 1e-12f);
                    float nr1 = u1 * inv1;
                    float nr2 = u2 * inv2;
                    mer_r1[e_off] = nr1;
                    mer_r2[e_off] = nr2;
                    mer_f[e_off]  = uf;
                    act_r1[best_slot][a] = nr1;
                    act_r2[best_slot][a] = nr2;
                    act_f[best_slot][a]  = uf;
                    if (a == 0) {
                        mer_r1_inv[bh_t + e] = inv1;
                        mer_r2_inv[bh_t + e] = inv2;
                        entry_t[bh_t + e] = t;
                        superseded_at[bh_t + e] = T;
                        superseded_at[bh_t + p] = t;
                        parent[bh_t + e] = p;
                        mass[bh_t + e] = m_new;
                        slot_e[best_slot] = e;
                        slot_mass[best_slot] = m_new;
                        s_do_merge = 1;
                    }
                    need_recompute_min = (best_slot == oldest_slot);
                    if (!need_recompute_min) min_act = oldest_e;
                } else {
                    float gf_t = g_s * f_t;
                    mer_r1[e_off] = r1_t;
                    mer_r2[e_off] = r2_t;
                    mer_f[e_off]  = gf_t;
                    if (a == 0) {
                        mer_r1_inv[bh_t + e] = 1.0f;
                        mer_r2_inv[bh_t + e] = 1.0f;
                        entry_t[bh_t + e] = t;
                        superseded_at[bh_t + e] = T;
                        parent[bh_t + e] = -1;
                        mass[bh_t + e] = 1;
                        s_do_merge = 0;
                    }
                    if (active_cnt + 1 > cap) {
                        int old = slot_e[oldest_slot];
                        act_r1[oldest_slot][a] = r1_t;
                        act_r2[oldest_slot][a] = r2_t;
                        act_f[oldest_slot][a]  = gf_t;
                        if (a == 0) {
                            superseded_at[bh_t + old] = t;
                            slot_e[oldest_slot] = e;
                            slot_mass[oldest_slot] = 1;
                        }
                        need_recompute_min = true;
                    } else {
                        act_r1[act_len][a] = r1_t;
                        act_r2[act_len][a] = r2_t;
                        act_f[act_len][a]  = gf_t;
                        if (a == 0) {
                            slot_e[act_len] = e;
                            slot_mass[act_len] = 1;
                        }
                        min_act = (act_len == 0) ? e : oldest_e;
                        next_act_len = act_len + 1;
                    }
                }
                if (need_recompute_min) {
                    __syncwarp(0x0000ffffu);
                    int my_m = 0x7fffffff;
                    for (int i = a; i < next_act_len; i += 16) {
                        int se = slot_e[i];
                        if (se < my_m) my_m = se;
                    }
                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1) {
                        int rm = __shfl_xor_sync(0x0000ffffu, my_m, sh, 16);
                        if (rm < my_m) my_m = rm;
                    }
                    min_act = my_m;
                }
            }
            __syncthreads();
            if (!s_do_merge && active_cnt + 1 <= cap) {
                active_cnt++;
                act_len++;
            }
            e_cnt++;
        }
        if (tid == 0) {
            prefix_cnt[bh_t + t] = e_cnt;
            min_active_e[bh_t + t] = min_act;
        }
    }
    if (tid == 0) {
        bank_len[bh] = active_cnt;
        total_entries[bh] = e_cnt;
    }
}

__global__ void kron_overflow_attn_fwd_kernel_v2(
    const float* __restrict__ mer_r1,
    const float* __restrict__ mer_r2,
    const float* __restrict__ mer_f,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ y_base,
    const float* __restrict__ alpha_raw,
    const int* __restrict__ superseded_at,
    const int* __restrict__ prefix_cnt,
    const int* __restrict__ min_active_e,
    float* __restrict__ y_out,
    float* __restrict__ o_bank,
    float* __restrict__ lse,
    float alpha_bias, int attn_mode, int B, int T, int H
) {
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int m = tid >> 4;
    int a = tid & 15;
    int t0 = q_tile * 16;
    if (t0 >= T) return;
    int qlen = min(16, T - t0);
    int D = H * 16;

    size_t bh_t = (size_t)bh * T;
    size_t bh_v = (size_t)bh * T * 16;
    int blk_e_start = min_active_e[bh_t + t0];
    int blk_e_end   = prefix_cnt[bh_t + (t0 + qlen - 1)];

    float q1_reg = 0.0f, q2_reg = 0.0f;
    int my_t = t0 + m;
    int my_e_end = 0;
    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + my_t) * D) + h * 16 + a;
        q1_reg = q1[q_off];
        q2_reg = q2[q_off];
        my_e_end = prefix_cnt[bh_t + my_t];
    }

    float m_val = 0.0f;
    float l_val = (attn_mode == 0) ? 1.0f : 0.05f;
    float o_acc = 0.0f;

    __shared__ float r1_s[16][16], r2_s[16][16], f_s[16][16];
    __shared__ int sup_s[16];

    for (int k0 = blk_e_start; k0 < blk_e_end; k0 += 16) {
        int klen = min(16, blk_e_end - k0);
        int sv = 0;
        if (m < klen) {
            sv = superseded_at[bh_t + (k0 + m)];
            if (a == 0) sup_s[m] = sv;
        }
        if (!__syncthreads_or(m < klen && sv > t0)) continue;
        if (m < klen && sv > t0) {
            size_t e_off = bh_v + (size_t)(k0 + m) * 16 + a;
            r1_s[m][a] = mer_r1[e_off];
            r2_s[m][a] = mer_r2[e_off];
            f_s[m][a]  = mer_f[e_off];
        }
        __syncthreads();

        for (int k = 0; k < klen; ++k) {
            if (sup_s[k] <= t0) continue;
            int e_idx = k0 + k;
            float c1 = q1_reg * r1_s[k][a];
            float c2 = q2_reg * r2_s[k][a];
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                c1 += __shfl_xor_sync(0xffffffff, c1, sh, 16);
                c2 += __shfl_xor_sync(0xffffffff, c2, sh, 16);
            }
            if (m < qlen && e_idx < my_e_end && my_t < sup_s[k]) {
                if (attn_mode == 0) {
                    float score = 16.0f * c1 * c2;
                    float m_new = fmaxf(m_val, score);
                    float scale_old = expf(m_val - m_new);
                    float w = expf(score - m_new);
                    l_val = l_val * scale_old + w;
                    o_acc = o_acc * scale_old + w * f_s[k][a];
                    m_val = m_new;
                } else {
                    float c = c1 * c2;
                    if (c > 0.0f) {
                        float w = (attn_mode == 1) ? (c * c) : (c * c * c);
                        l_val += w;
                        o_acc += w * f_s[k][a];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + my_t) * D) + h * 16 + a;
        size_t bth = (size_t)(b * T + my_t) * H + h;
        float o_val = o_acc / l_val;
        float a_raw = alpha_raw[bth];
        float alpha = 1.0f / (1.0f + expf(-(a_raw + alpha_bias)));
        o_bank[q_off] = o_val;
        y_out[q_off]  = y_base[q_off] + alpha * o_val;
        if (a == 0) {
            lse[bth] = (attn_mode == 0) ? (m_val + logf(l_val)) : l_val;
        }
    }
}

__global__ void kron_overflow_attn_bwd_kernel_v2(
    const float* __restrict__ mer_r1,
    const float* __restrict__ mer_r2,
    const float* __restrict__ mer_f,
    const float* __restrict__ q1,
    const float* __restrict__ q2,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ o_bank,
    const float* __restrict__ lse,
    const int* __restrict__ superseded_at,
    const int* __restrict__ prefix_cnt,
    const int* __restrict__ min_active_e,
    const float* __restrict__ dy,
    float* __restrict__ dmer_r1,
    float* __restrict__ dmer_r2,
    float* __restrict__ dmer_f,
    float* __restrict__ dq1,
    float* __restrict__ dq2,
    float* __restrict__ dalpha_raw,
    float alpha_bias, int attn_mode, int B, int T, int H
) {
    int q_tile = blockIdx.x;
    int bh = blockIdx.y;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int m = tid >> 4;
    int a = tid & 15;
    int t0 = q_tile * 16;
    if (t0 >= T) return;
    int qlen = min(16, T - t0);
    int D = H * 16;

    size_t bh_t = (size_t)bh * T;
    size_t bh_v = (size_t)bh * T * 16;
    int blk_e_start = min_active_e[bh_t + t0];
    int blk_e_end   = prefix_cnt[bh_t + (t0 + qlen - 1)];

    float q1_reg = 0.0f, q2_reg = 0.0f, do_reg = 0.0f;
    float lse_reg = 0.0f, D_reg = 0.0f, dalpha_val = 0.0f;
    int my_t = t0 + m;
    int my_e_end = 0;

    float dy_o_part = 0.0f;
    float alpha = 0.0f;
    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + my_t) * D) + h * 16 + a;
        size_t bth = (size_t)(b * T + my_t) * H + h;
        q1_reg = q1[q_off];
        q2_reg = q2[q_off];
        float dy_v = dy[q_off];
        float o_v = o_bank[q_off];
        float a_raw = alpha_raw[bth];
        alpha = 1.0f / (1.0f + expf(-(a_raw + alpha_bias)));
        do_reg = alpha * dy_v;
        dy_o_part = dy_v * o_v;
        lse_reg = lse[bth];
        my_e_end = prefix_cnt[bh_t + my_t];
    }
    #pragma unroll
    for (int sh = 8; sh > 0; sh >>= 1) {
        dy_o_part += __shfl_xor_sync(0xffffffff, dy_o_part, sh, 16);
    }
    if (m < qlen) {
        dalpha_val = dy_o_part * alpha * (1.0f - alpha);
        D_reg = alpha * dy_o_part;
    }

    float dq1_acc = 0.0f, dq2_acc = 0.0f;

    __shared__ float q1_s[16][16], q2_s[16][16], do_s[16][16];
    __shared__ float r1_s[16][16], r2_s[16][16], f_s[16][16];
    __shared__ float dc1_s[16][16], dc2_s[16][16], p_s[16][16];
    __shared__ int sup_s[16];

    q1_s[m][a] = q1_reg;
    q2_s[m][a] = q2_reg;
    do_s[m][a] = do_reg;

    for (int k0 = blk_e_start; k0 < blk_e_end; k0 += 16) {
        int klen = min(16, blk_e_end - k0);
        int sv = 0;
        if (m < klen) {
            sv = superseded_at[bh_t + (k0 + m)];
            if (a == 0) sup_s[m] = sv;
        }
        if (!__syncthreads_or(m < klen && sv > t0)) continue;
        if (m < klen && sv > t0) {
            size_t e_off = bh_v + (size_t)(k0 + m) * 16 + a;
            r1_s[m][a] = mer_r1[e_off];
            r2_s[m][a] = mer_r2[e_off];
            f_s[m][a]  = mer_f[e_off];
        }
        __syncthreads();

        for (int k = 0; k < klen; ++k) {
            if (sup_s[k] <= t0) continue;
            int e_idx = k0 + k;
            float c1 = q1_reg * r1_s[k][a];
            float c2 = q2_reg * r2_s[k][a];
            float dof = do_reg * f_s[k][a];
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                c1  += __shfl_xor_sync(0xffffffff, c1,  sh, 16);
                c2  += __shfl_xor_sync(0xffffffff, c2,  sh, 16);
                dof += __shfl_xor_sync(0xffffffff, dof, sh, 16);
            }
            float dc1_v = 0.0f, dc2_v = 0.0f, p_v = 0.0f;
            if (m < qlen && e_idx < my_e_end && my_t < sup_s[k]) {
                if (attn_mode == 0) {
                    float score = 16.0f * c1 * c2;
                    float p = expf(score - lse_reg);
                    float ds = p * (dof - D_reg);
                    dc1_v = 16.0f * ds * c2;
                    dc2_v = 16.0f * ds * c1;
                    p_v = p;
                    dq1_acc += dc1_v * r1_s[k][a];
                    dq2_acc += dc2_v * r2_s[k][a];
                } else {
                    float c = c1 * c2;
                    if (c > 0.0f) {
                        float w = (attn_mode == 1) ? (c * c) : (c * c * c);
                        float inv_z = 1.0f / lse_reg;
                        float p = w * inv_z;
                        float dw = (dof - D_reg) * inv_z;
                        float dc = dw * ((attn_mode == 1) ? (2.0f * c) : (3.0f * c * c));
                        dc1_v = dc * c2;
                        dc2_v = dc * c1;
                        p_v = p;
                        dq1_acc += dc1_v * r1_s[k][a];
                        dq2_acc += dc2_v * r2_s[k][a];
                    }
                }
            }
            if (a == 0) {
                dc1_s[m][k] = dc1_v;
                dc2_s[m][k] = dc2_v;
                p_s[m][k]   = p_v;
            }
        }
        __syncthreads();

        if (m < klen && sup_s[m] > t0) {
            float gr1 = 0.0f, gr2 = 0.0f, gf = 0.0f;
            #pragma unroll
            for (int q = 0; q < 16; ++q) {
                if (q < qlen) {
                    gr1 += dc1_s[q][m] * q1_s[q][a];
                    gr2 += dc2_s[q][m] * q2_s[q][a];
                    gf  += p_s[q][m]   * do_s[q][a];
                }
            }
            size_t e_off = bh_v + (size_t)(k0 + m) * 16 + a;
            atomicAdd(&dmer_r1[e_off], gr1);
            atomicAdd(&dmer_r2[e_off], gr2);
            atomicAdd(&dmer_f[e_off],  gf);
        }
        __syncthreads();
    }

    if (m < qlen) {
        size_t q_off = ((size_t)(b * T + my_t) * D) + h * 16 + a;
        dq1[q_off] += dq1_acc;
        dq2[q_off] += dq2_acc;
        if (a == 0) {
            dalpha_raw[(size_t)(b * T + my_t) * H + h] = dalpha_val;
        }
    }
}

__global__ void kron_bank_merge_bwd_kernel(
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ f,
    const float* __restrict__ surp,
    const float* __restrict__ tau_surp_raw,
    const float* __restrict__ tau_merge_raw,
    const float* __restrict__ mer_r1,
    const float* __restrict__ mer_r2,
    const float* __restrict__ mer_f,
    const float* __restrict__ mer_r1_inv,
    const float* __restrict__ mer_r2_inv,
    const int* __restrict__ entry_t,
    const int* __restrict__ parent,
    const int* __restrict__ mass,
    const int* __restrict__ total_entries,
    float* __restrict__ dmer_r1,
    float* __restrict__ dmer_r2,
    float* __restrict__ dmer_f,
    float* __restrict__ dr1,
    float* __restrict__ dr2,
    float* __restrict__ df,
    float* __restrict__ dtau_surp_raw,
    float* __restrict__ dtau_merge_raw,
    float tau, float merge_tau, int B, int T, int H
) {
    int sub_w = threadIdx.x >> 4;
    int a = threadIdx.x & 15; // 0..15
    int bh = blockIdx.x * 8 + sub_w;
    if (bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int D = H * 16;
    unsigned sub_mask = (sub_w & 1) ? 0xffff0000u : 0x0000ffffu;

    size_t bh_t = (size_t)bh * T;
    size_t bh_v = (size_t)bh * T * 16;
    int M = total_entries[bh];

    bool use_learn_ts = (tau_surp_raw != nullptr && tau < -5.0f);
    bool use_learn_tm = (tau_merge_raw != nullptr && merge_tau < -5.0f);
    float raw_ts = use_learn_ts ? tau_surp_raw[h] : 0.0f;
    float tau_s  = use_learn_ts ? ((raw_ts > 20.0f) ? raw_ts : log1pf(expf(raw_ts))) : 0.0f;
    float raw_tm = use_learn_tm ? tau_merge_raw[h] : 0.0f;
    float tau_m  = use_learn_tm ? (1.0f / (1.0f + expf(-raw_tm))) : 0.0f;
    float d_tau_s_acc = 0.0f;
    float d_tau_m_acc = 0.0f;

    for (int e = M - 1; e >= 0; --e) {
        size_t e_off = bh_v + (size_t)e * 16 + a;
        float gr1 = dmer_r1[e_off];
        float gr2 = dmer_r2[e_off];
        float gf  = dmer_f[e_off];
        int t = entry_t[bh_t + e];
        int p = parent[bh_t + e];
        size_t t_off = ((size_t)(b * T + t) * D) + h * 16 + a;

        float g_s = 1.0f;
        if (use_learn_ts) {
            float s = surp[(size_t)(b * T + t) * H + h];
            g_s = 1.0f / (1.0f + expf(-4.0f * (s - tau_s)));
        }

        if (p < 0) {
            dr1[t_off] += gr1;
            dr2[t_off] += gr2;
            df[t_off]  += g_s * gf;
            if (use_learn_ts) {
                float dg_s = gf * f[t_off];
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    dg_s += __shfl_xor_sync(sub_mask, dg_s, sh, 16);
                }
                if (a == 0) d_tau_s_acc += -4.0f * g_s * (1.0f - g_s) * dg_s;
            }
        } else {
            float y1 = mer_r1[e_off];
            float y2 = mer_r2[e_off];
            float dot1 = gr1 * y1;
            float dot2 = gr2 * y2;
            #pragma unroll
            for (int sh = 8; sh > 0; sh >>= 1) {
                dot1 += __shfl_xor_sync(sub_mask, dot1, sh, 16);
                dot2 += __shfl_xor_sync(sub_mask, dot2, sh, 16);
            }
            float inv1 = mer_r1_inv[bh_t + e];
            float inv2 = mer_r2_inv[bh_t + e];
            float du1 = inv1 * (gr1 - y1 * dot1);
            float du2 = inv2 * (gr2 - y2 * dot2);

            float m_new_f = (float)mass[bh_t + e];
            size_t p_off = bh_v + (size_t)p * 16 + a;
            float g_m = 1.0f;
            float c1 = 0.0f, c2 = 0.0f;
            float r1_t = 0.0f, r2_t = 0.0f, p_r1 = 0.0f, p_r2 = 0.0f;
            float f_t = (use_learn_ts || use_learn_tm) ? f[t_off] : 0.0f;
            if (use_learn_tm) {
                r1_t = r1[t_off];
                r2_t = r2[t_off];
                p_r1 = mer_r1[p_off];
                p_r2 = mer_r2[p_off];
                c1 = r1_t * p_r1;
                c2 = r2_t * p_r2;
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    c1 += __shfl_xor_sync(sub_mask, c1, sh, 16);
                    c2 += __shfl_xor_sync(sub_mask, c2, sh, 16);
                }
                float sim = c1 * c2;
                g_m = 1.0f / (1.0f + expf(-6.0f * (sim - tau_m)));
            }
            float eta = g_m / m_new_f;
            float one_m_eta = 1.0f - eta;
            dmer_r1[p_off] += one_m_eta * du1;
            dmer_r2[p_off] += one_m_eta * du2;
            dmer_f[p_off]  += one_m_eta * gf;
            dr1[t_off] += eta * du1;
            dr2[t_off] += eta * du2;
            df[t_off]  += (eta * g_s) * gf;

            if (use_learn_ts) {
                float dg_s = eta * gf * f_t;
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    dg_s += __shfl_xor_sync(sub_mask, dg_s, sh, 16);
                }
                if (a == 0) d_tau_s_acc += -4.0f * g_s * (1.0f - g_s) * dg_s;
            }
            if (use_learn_tm) {
                float p_f = mer_f[p_off];
                float d_eta = du1 * (r1_t - p_r1) + du2 * (r2_t - p_r2) + gf * (g_s * f_t - p_f);
                #pragma unroll
                for (int sh = 8; sh > 0; sh >>= 1) {
                    d_eta += __shfl_xor_sync(sub_mask, d_eta, sh, 16);
                }
                float d_margin_m = (d_eta / m_new_f) * 6.0f * g_m * (1.0f - g_m);
                if (a == 0) d_tau_m_acc += -d_margin_m;
                dr1[t_off]     += d_margin_m * c2 * p_r1;
                dmer_r1[p_off] += d_margin_m * c2 * r1_t;
                dr2[t_off]     += d_margin_m * c1 * p_r2;
                dmer_r2[p_off] += d_margin_m * c1 * r2_t;
            }
        }
    }
    if (a == 0) {
        if (use_learn_ts && dtau_surp_raw != nullptr) {
            float sig_ts = 1.0f / (1.0f + expf(-raw_ts));
            atomicAdd(&dtau_surp_raw[h], d_tau_s_acc * sig_ts);
        }
        if (use_learn_tm && dtau_merge_raw != nullptr) {
            atomicAdd(&dtau_merge_raw[h], d_tau_m_acc * tau_m * (1.0f - tau_m));
        }
    }
}

void galois_cuda_tpr_prep_fwd_f32(
    const float* proj, const float* gates_raw,
    float* r1, float* r1_inv, float* r2, float* r2_inv,
    float* q1, float* q1_inv, float* q2, float* q2_inv,
    float* f, float* gamma, float* beta, int rows, int H, int r2_act, int topk
) {
    int total = rows * H * 16;
    int grid = (total + 255) / 256;
    tpr_prep_fwd_kernel<<<grid, 256>>>(
        proj, gates_raw, r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta, rows, H, r2_act, topk
    );
}

void galois_cuda_tpr_prep_bwd_f32(
    const float* r1, const float* r1_inv, const float* r2, const float* r2_inv,
    const float* q1, const float* q1_inv, const float* q2, const float* q2_inv,
    const float* gamma, const float* beta,
    const float* dr1_n, const float* dr2_n, const float* dq1_n, const float* dq2_n,
    const float* df, const float* dgam, const float* dbet,
    float* dproj, float* dgates_raw, int rows, int H, int r2_act, int topk
) {
    int total = rows * H * 16;
    int grid = (total + 255) / 256;
    tpr_prep_bwd_kernel<<<grid, 256>>>(
        r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, gamma, beta,
        dr1_n, dr2_n, dq1_n, dq2_n, df, dgam, dbet, dproj, dgates_raw, rows, H, r2_act, topk
    );
}

void galois_cuda_bi_sparse_freeze_tpr_fwd_f32(
    const float* r1, const float* r2, const float* q1, const float* q2, const float* f,
    const float* gamma, const float* beta, float* y, float* s_ckpt,
    int B, int T, int H
) {
    bi_sparse_freeze_tpr_fwd_kernel<<<B * H, 256>>>(r1, r2, q1, q2, f, gamma, beta, y, s_ckpt, B, T, H);
}

void galois_cuda_bi_sparse_freeze_tpr_bwd_f32(
    const float* r1, const float* r2, const float* q1, const float* q2, const float* f,
    const float* gamma, const float* beta, const float* s_ckpt, const float* dy,
    float* dr1, float* dr2, float* dq1, float* dq2, float* df, float* dgamma, float* dbeta,
    int B, int T, int H
) {
    bi_sparse_freeze_tpr_bwd_kernel<<<B * H, 256>>>(
        r1, r2, q1, q2, f, gamma, beta, s_ckpt, dy,
        dr1, dr2, dq1, dq2, df, dgamma, dbeta, B, T, H
    );
}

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

void galois_cuda_kron_overflow_fwd_f32(
    const float* r1, const float* r2, const float* q1, const float* q2, const float* f,
    const float* y_base, const float* alpha_raw, const float* surp,
    float* y_out, float* o_bank, float* lse,
    int* bank_pos, int* prefix_cnt, int* bank_len,
    float tau, float alpha_bias, int cap, int B, int T, int H
) {
    kron_bank_select_kernel<<<B * H, 1>>>(surp, bank_pos, prefix_cnt, bank_len, tau, B, T, H);
    dim3 grid((T + 15) / 16, B * H);
    kron_overflow_attn_fwd_kernel<<<grid, 256>>>(
        r1, r2, q1, q2, f, y_base, alpha_raw, bank_pos, prefix_cnt,
        y_out, o_bank, lse, alpha_bias, cap, B, T, H
    );
}

void galois_cuda_kron_overflow_bwd_f32(
    const float* r1, const float* r2, const float* q1, const float* q2, const float* f,
    const float* alpha_raw, const float* o_bank, const float* lse,
    const int* bank_pos, const int* prefix_cnt, const float* dy,
    float* dr1, float* dr2, float* dq1, float* dq2, float* df, float* dalpha_raw,
    float alpha_bias, int cap, int B, int T, int H
) {
    dim3 grid((T + 15) / 16, B * H);
    kron_overflow_attn_bwd_kernel<<<grid, 256>>>(
        r1, r2, q1, q2, f, alpha_raw, o_bank, lse, bank_pos, prefix_cnt, dy,
        dr1, dr2, dq1, dq2, df, dalpha_raw, alpha_bias, cap, B, T, H
    );
}

void galois_cuda_kron_overflow_v2_fwd_f32(
    const float* r1, const float* r2, const float* q1, const float* q2, const float* f,
    const float* y_base, const float* alpha_raw, const float* surp,
    const float* tau_surp_raw, const float* tau_merge_raw,
    float* y_out, float* o_bank, float* lse,
    float* mer_r1, float* mer_r2, float* mer_f, float* mer_inv,
    int* meta_i32, int* bank_len,
    float tau, float merge_tau, float alpha_bias, int cap, int attn_mode,
    int B, int T, int H
) {
    size_t bhT = (size_t)B * H * T;
    float* mer_r1_inv = mer_inv;
    float* mer_r2_inv = mer_inv + bhT;
    int* entry_t       = meta_i32 + 0 * bhT;
    int* superseded_at = meta_i32 + 1 * bhT;
    int* parent        = meta_i32 + 2 * bhT;
    int* mass          = meta_i32 + 3 * bhT;
    int* prefix_cnt    = meta_i32 + 4 * bhT;
    int* min_active_e  = meta_i32 + 5 * bhT;
    int* total_entries = meta_i32 + 6 * bhT;

    if (cap > 0 && cap <= 64) {
        kron_bank_merge_fwd_fast_kernel<<<B * H, 64>>>(
            r1, r2, f, surp, tau_surp_raw, tau_merge_raw,
            mer_r1, mer_r2, mer_f, mer_r1_inv, mer_r2_inv,
            entry_t, superseded_at, parent, mass, prefix_cnt, min_active_e,
            bank_len, total_entries,
            tau, merge_tau, cap, B, T, H
        );
    } else {
        kron_bank_merge_fwd_kernel<<<B * H, 16>>>(
            r1, r2, f, surp, tau_surp_raw, tau_merge_raw,
            mer_r1, mer_r2, mer_f, mer_r1_inv, mer_r2_inv,
            entry_t, superseded_at, parent, mass, prefix_cnt, min_active_e,
            bank_len, total_entries,
            tau, merge_tau, cap, B, T, H
        );
    }
    dim3 grid((T + 15) / 16, B * H);
    kron_overflow_attn_fwd_kernel_v2<<<grid, 256>>>(
        mer_r1, mer_r2, mer_f, q1, q2, y_base, alpha_raw,
        superseded_at, prefix_cnt, min_active_e,
        y_out, o_bank, lse,
        alpha_bias, attn_mode, B, T, H
    );
}

void galois_cuda_kron_overflow_v2_bwd_f32(
    const float* r1, const float* r2, const float* f, const float* surp,
    const float* tau_surp_raw, const float* tau_merge_raw,
    const float* mer_r1, const float* mer_r2, const float* mer_f, const float* mer_inv,
    const float* q1, const float* q2, const float* alpha_raw,
    const float* o_bank, const float* lse, const int* meta_i32, const float* dy,
    float* dr1, float* dr2, float* dq1, float* dq2, float* df,
    float* dalpha_raw, float* dtau_surp_raw, float* dtau_merge_raw,
    float tau, float merge_tau, float alpha_bias, int attn_mode, int B, int T, int H
) {
    size_t bhT = (size_t)B * H * T;
    size_t vec_elems = bhT * 16;
    const float* mer_r1_inv = mer_inv;
    const float* mer_r2_inv = mer_inv + bhT;
    const int* entry_t       = meta_i32 + 0 * bhT;
    const int* superseded_at = meta_i32 + 1 * bhT;
    const int* parent        = meta_i32 + 2 * bhT;
    const int* mass          = meta_i32 + 3 * bhT;
    const int* prefix_cnt    = meta_i32 + 4 * bhT;
    const int* min_active_e  = meta_i32 + 5 * bhT;
    const int* total_entries = meta_i32 + 6 * bhT;

    float* scratch = ensure_buf(g_arena_scratch, g_arena_scratch_cap, 3 * vec_elems);
    cudaMemsetAsync(scratch, 0, 3 * vec_elems * sizeof(float), 0);
    float* dmer_r1 = scratch;
    float* dmer_r2 = scratch + vec_elems;
    float* dmer_f  = scratch + 2 * vec_elems;

    dim3 grid((T + 15) / 16, B * H);
    kron_overflow_attn_bwd_kernel_v2<<<grid, 256>>>(
        mer_r1, mer_r2, mer_f, q1, q2, alpha_raw, o_bank, lse,
        superseded_at, prefix_cnt, min_active_e, dy,
        dmer_r1, dmer_r2, dmer_f, dq1, dq2, dalpha_raw,
        alpha_bias, attn_mode, B, T, H
    );
    kron_bank_merge_bwd_kernel<<<(B * H + 7) / 8, 128>>>(
        r1, r2, f, surp, tau_surp_raw, tau_merge_raw,
        mer_r1, mer_r2, mer_f, mer_r1_inv, mer_r2_inv,
        entry_t, parent, mass, total_entries,
        dmer_r1, dmer_r2, dmer_f, dr1, dr2, df,
        dtau_surp_raw, dtau_merge_raw,
        tau, merge_tau, B, T, H
    );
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
