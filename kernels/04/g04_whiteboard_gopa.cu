// Galois-04 CUDA TU 2: Trunk Stage 1 — `GOPA Spin(4)` (`S^3` isometric block-4 rotation + Undo Rewind)
// & `O(1)` `128 KB` Chunked Gated-Delta Matrix Whiteboard `S` (`W = 32` WY Lower-Triangular Solve, BF16/FP32, NO FP8).
#include "00/common.cuh"

__device__ __forceinline__ void spin4_left_apply(
    float qw, float qx, float qy, float qz,
    float u0, float u1, float u2, float u3,
    float& o0, float& o1, float& o2, float& o3)
{
    o0 = qw * u0 - qx * u1 - qy * u2 - qz * u3;
    o1 = qw * u1 + qx * u0 - qy * u3 + qz * u2;
    o2 = qw * u2 + qx * u3 + qy * u0 - qz * u1;
    o3 = qw * u3 - qx * u2 + qy * u1 + qz * u0;
}

__device__ __forceinline__ void spin4_left_apply_t(
    float qw, float qx, float qy, float qz,
    float g0, float g1, float g2, float g3,
    float& du0, float& du1, float& du2, float& du3)
{
    du0 = qw * g0 + qx * g1 + qy * g2 + qz * g3;
    du1 = -qx * g0 + qw * g1 + qz * g2 - qy * g3;
    du2 = -qy * g0 - qz * g1 + qw * g2 + qx * g3;
    du3 = -qz * g0 + qy * g1 - qx * g2 + qw * g3;
}

static __global__ void k_g04_gopa_spin4_fwd_f32(
    const float* __restrict__ z_in,
    const float* __restrict__ quat_params,
    const float* __restrict__ branch_probs,
    float* __restrict__ z_rot_out,
    int rows,
    int dim,
    int k_hyp)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_blk4 = dim >> 2;
    int total_blk = rows * n_blk4;
    if (idx >= total_blk) return;

    int r = idx / n_blk4;
    int b = idx % n_blk4;
    const float* u = z_in + (size_t)r * dim + (b << 2);
    float u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];

    float qw = 0.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
    for (int k = 0; k < k_hyp; ++k) {
        float wk = branch_probs[(size_t)r * k_hyp + k];
        const float* qp = quat_params + ((size_t)k * n_blk4 + b) * 4;
        float pw = qp[0], px = qp[1], py = qp[2], pz = qp[3];
        float inv_p = rsqrtf(pw * pw + px * px + py * py + pz * pz + 1e-8f);
        qw += wk * (pw * inv_p);
        qx += wk * (px * inv_p);
        qy += wk * (py * inv_p);
        qz += wk * (pz * inv_p);
    }
    float inv_q = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-8f);
    qw *= inv_q;
    qx *= inv_q;
    qy *= inv_q;
    qz *= inv_q;

    float o0, o1, o2, o3;
    spin4_left_apply(qw, qx, qy, qz, u0, u1, u2, u3, o0, o1, o2, o3);
    float* out = z_rot_out + (size_t)r * dim + (b << 2);
    out[0] = o0;
    out[1] = o1;
    out[2] = o2;
    out[3] = o3;
}

static constexpr int G04_MAX_KHYP = 16;

// Zero-atomic per-row GOPA Spin(4) backward: computes `dz_in[r, :]` and block-reduces `d_branch_probs[r, 0..k_hyp]`.
static __global__ void k_g04_gopa_spin4_bwd_row_f32(
    const float* __restrict__ z_in,
    const float* __restrict__ quat_params,
    const float* __restrict__ branch_probs,
    const float* __restrict__ dz_rot,
    float* __restrict__ dz_in,
    float* __restrict__ d_branch_probs,
    int rows,
    int dim,
    int k_hyp)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    int n_blk4 = dim >> 2;

    float dwk_acc[G04_MAX_KHYP];
    for (int k = 0; k < k_hyp; ++k) dwk_acc[k] = 0.0f;

    for (int b = threadIdx.x; b < n_blk4; b += blockDim.x) {
        const float* u = z_in + (size_t)r * dim + (b << 2);
        const float* g = dz_rot + (size_t)r * dim + (b << 2);
        float u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];
        float g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3];

        float rw = 0.0f, rx = 0.0f, ry = 0.0f, rz = 0.0f;
        float nw_arr[G04_MAX_KHYP], nx_arr[G04_MAX_KHYP], ny_arr[G04_MAX_KHYP], nz_arr[G04_MAX_KHYP];
        for (int k = 0; k < k_hyp; ++k) {
            float wk = branch_probs[(size_t)r * k_hyp + k];
            const float* qp = quat_params + ((size_t)k * n_blk4 + b) * 4;
            float pw = qp[0], px = qp[1], py = qp[2], pz = qp[3];
            float inv_p = rsqrtf(pw * pw + px * px + py * py + pz * pz + 1e-8f);
            float nw = pw * inv_p, nx = px * inv_p, ny = py * inv_p, nz = pz * inv_p;
            nw_arr[k] = nw; nx_arr[k] = nx; ny_arr[k] = ny; nz_arr[k] = nz;
            rw += wk * nw;
            rx += wk * nx;
            ry += wk * ny;
            rz += wk * nz;
        }
        float inv_q = rsqrtf(rw * rw + rx * rx + ry * ry + rz * rz + 1e-8f);
        float qw = rw * inv_q, qx = rx * inv_q, qy = ry * inv_q, qz = rz * inv_q;

        float du0, du1, du2, du3;
        spin4_left_apply_t(qw, qx, qy, qz, g0, g1, g2, g3, du0, du1, du2, du3);
        float* du = dz_in + (size_t)r * dim + (b << 2);
        du[0] = du0;
        du[1] = du1;
        du[2] = du2;
        du[3] = du3;

        float dqw = g0 * u0 + g1 * u1 + g2 * u2 + g3 * u3;
        float dqx = -g0 * u1 + g1 * u0 + g2 * u3 - g3 * u2;
        float dqy = -g0 * u2 - g1 * u3 + g2 * u0 + g3 * u1;
        float dqz = -g0 * u3 + g1 * u2 - g2 * u1 + g3 * u0;

        float q_dot_dq = qw * dqw + qx * dqx + qy * dqy + qz * dqz;
        float drw = inv_q * (dqw - qw * q_dot_dq);
        float drx = inv_q * (dqx - qx * q_dot_dq);
        float dry = inv_q * (dqy - qy * q_dot_dq);
        float drz = inv_q * (dqz - qz * q_dot_dq);

        for (int k = 0; k < k_hyp; ++k) {
            dwk_acc[k] += drw * nw_arr[k] + drx * nx_arr[k] + dry * ny_arr[k] + drz * nz_arr[k];
        }
    }

    for (int k = 0; k < k_hyp; ++k) {
        float tot = block_reduce_sum(dwk_acc[k]);
        if (threadIdx.x == 0) {
            d_branch_probs[(size_t)r * k_hyp + k] = tot;
        }
        __syncthreads();
    }
}

// Zero-atomic per-block4 GOPA Spin(4) quaternion parameter gradient (`grid = n_blk4, block = 128`).
static __global__ void k_g04_gopa_spin4_bwd_quat_f32(
    const float* __restrict__ z_in,
    const float* __restrict__ quat_params,
    const float* __restrict__ branch_probs,
    const float* __restrict__ dz_rot,
    float* __restrict__ d_quat_params,
    int rows,
    int dim,
    int k_hyp)
{
    int b = blockIdx.x;
    int n_blk4 = dim >> 2;
    if (b >= n_blk4) return;

    float nw_b[G04_MAX_KHYP], nx_b[G04_MAX_KHYP], ny_b[G04_MAX_KHYP], nz_b[G04_MAX_KHYP], inv_p_b[G04_MAX_KHYP];
    float dnw_acc[G04_MAX_KHYP], dnx_acc[G04_MAX_KHYP], dny_acc[G04_MAX_KHYP], dnz_acc[G04_MAX_KHYP];
    for (int k = 0; k < k_hyp; ++k) {
        const float* qp = quat_params + ((size_t)k * n_blk4 + b) * 4;
        float pw = qp[0], px = qp[1], py = qp[2], pz = qp[3];
        float inv_p = rsqrtf(pw * pw + px * px + py * py + pz * pz + 1e-8f);
        inv_p_b[k] = inv_p;
        nw_b[k] = pw * inv_p;
        nx_b[k] = px * inv_p;
        ny_b[k] = py * inv_p;
        nz_b[k] = pz * inv_p;
        dnw_acc[k] = 0.0f;
        dnx_acc[k] = 0.0f;
        dny_acc[k] = 0.0f;
        dnz_acc[k] = 0.0f;
    }

    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        const float* u = z_in + (size_t)r * dim + (b << 2);
        const float* g = dz_rot + (size_t)r * dim + (b << 2);
        float u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];
        float g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3];

        float rw = 0.0f, rx = 0.0f, ry = 0.0f, rz = 0.0f;
        for (int k = 0; k < k_hyp; ++k) {
            float wk = branch_probs[(size_t)r * k_hyp + k];
            rw += wk * nw_b[k];
            rx += wk * nx_b[k];
            ry += wk * ny_b[k];
            rz += wk * nz_b[k];
        }
        float inv_q = rsqrtf(rw * rw + rx * rx + ry * ry + rz * rz + 1e-8f);
        float qw = rw * inv_q, qx = rx * inv_q, qy = ry * inv_q, qz = rz * inv_q;

        float dqw = g0 * u0 + g1 * u1 + g2 * u2 + g3 * u3;
        float dqx = -g0 * u1 + g1 * u0 + g2 * u3 - g3 * u2;
        float dqy = -g0 * u2 - g1 * u3 + g2 * u0 + g3 * u1;
        float dqz = -g0 * u3 + g1 * u2 - g2 * u1 + g3 * u0;

        float q_dot_dq = qw * dqw + qx * dqx + qy * dqy + qz * dqz;
        float drw = inv_q * (dqw - qw * q_dot_dq);
        float drx = inv_q * (dqx - qx * q_dot_dq);
        float dry = inv_q * (dqy - qy * q_dot_dq);
        float drz = inv_q * (dqz - qz * q_dot_dq);

        for (int k = 0; k < k_hyp; ++k) {
            float wk = branch_probs[(size_t)r * k_hyp + k];
            dnw_acc[k] += wk * drw;
            dnx_acc[k] += wk * drx;
            dny_acc[k] += wk * dry;
            dnz_acc[k] += wk * drz;
        }
    }

    for (int k = 0; k < k_hyp; ++k) {
        float dnw = block_reduce_sum(dnw_acc[k]);
        __syncthreads();
        float dnx = block_reduce_sum(dnx_acc[k]);
        __syncthreads();
        float dny = block_reduce_sum(dny_acc[k]);
        __syncthreads();
        float dnz = block_reduce_sum(dnz_acc[k]);
        __syncthreads();
        if (threadIdx.x == 0) {
            float nw = nw_b[k], nx = nx_b[k], ny = ny_b[k], nz = nz_b[k];
            float inv_p = inv_p_b[k];
            float n_dot_dn = nw * dnw + nx * dnx + ny * dny + nz * dnz;
            float* dqp = d_quat_params + ((size_t)k * n_blk4 + b) * 4;
            dqp[0] += inv_p * (dnw - nw * n_dot_dn);
            dqp[1] += inv_p * (dnx - nx * n_dot_dn);
            dqp[2] += inv_p * (dny - ny * n_dot_dn);
            dqp[3] += inv_p * (dnz - nz * n_dot_dn);
        }
    }
}

static __global__ void k_g04_wb_pack_bf16(
    const float* __restrict__ s_f32,
    uint32_t* __restrict__ s_bf16_packed,
    int n_pairs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;
    float a = s_f32[(idx << 1)];
    float b = s_f32[(idx << 1) + 1];
    s_bf16_packed[idx] = pack_bf16x2(a, b);
}

static __global__ void k_g04_wb_unpack_bf16(
    const uint32_t* __restrict__ s_bf16_packed,
    float* __restrict__ s_f32,
    int n_pairs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;
    uint32_t word = s_bf16_packed[idx];
    __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&word);
    float2 f = __bfloat1622float2(v);
    s_f32[(idx << 1)] = f.x;
    s_f32[(idx << 1) + 1] = f.y;
}

static __global__ void k_g04_wb_recurrent_seq_bf16(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ alpha_all,
    const float* __restrict__ beta_all,
    float* __restrict__ s_bank,
    float* __restrict__ mem_out,
    int seq_len,
    int n_heads,
    int head_dim)
{
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x;
    if (tid >= head_dim) return;

    __shared__ float k_s[64];
    __shared__ float q_s[64];
    __shared__ float v_s[64];

    float* s_h = s_bank + (size_t)h * head_dim * head_dim;

    for (int t = 0; t < seq_len; ++t) {
        size_t base_thd = ((size_t)t * n_heads + h) * head_dim;
        float q_raw = q_all[base_thd + tid];
        float k_raw = k_all[base_thd + tid];
        float v_raw = v_all[base_thd + tid];

        float k_sq = block_bcast_sum(k_raw * k_raw);
        float q_sq = block_bcast_sum(q_raw * q_raw);
        k_s[tid] = __bfloat162float(__float2bfloat16_rn(k_raw * rsqrtf(k_sq + 1e-6f)));
        q_s[tid] = __bfloat162float(__float2bfloat16_rn(q_raw * rsqrtf(q_sq + 1e-6f)));
        v_s[tid] = __bfloat162float(__float2bfloat16_rn(v_raw));
        __syncthreads();

        float alpha = alpha_all[(size_t)t * n_heads + h];
        float beta = beta_all[(size_t)t * n_heads + h];

        float* s_row = s_h + (size_t)tid * head_dim;
        float old_v = 0.0f;
        for (int k_idx = 0; k_idx < head_dim; ++k_idx) {
            old_v += (alpha * s_row[k_idx]) * k_s[k_idx];
        }
        float u_val = beta * (v_s[tid] - old_v);

        float out_v = 0.0f;
        for (int k_idx = 0; k_idx < head_dim; ++k_idx) {
            float s_new = alpha * s_row[k_idx] + u_val * k_s[k_idx];
            s_row[k_idx] = s_new;
            out_v += s_new * q_s[k_idx];
        }
        mem_out[base_thd + tid] = out_v;
        __syncthreads();
    }
}

static constexpr int G04_WY_W = 32;

// Static shared memory is strictly ~24.8 KiB (< 48 KiB default smem limit);
// per-feature `v_reg, u_reg, sk_reg, sq_reg` live in thread registers!
static __global__ void k_g04_wb_wy32_fwd_bf16(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ alpha_all,
    const float* __restrict__ beta_all,
    float* __restrict__ s_bank,
    float* __restrict__ s_ckpts,
    float* __restrict__ u_tape,
    float* __restrict__ mem_out,
    int seq_len,
    int n_heads,
    int head_dim)
{
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x;
    if (tid >= head_dim) return;

    __shared__ float q_c[G04_WY_W][64];
    __shared__ float k_c[G04_WY_W][64];
    __shared__ float lam_c[G04_WY_W];
    __shared__ float beta_c[G04_WY_W];
    __shared__ float l_mat[G04_WY_W][G04_WY_W];
    __shared__ float a_mat[G04_WY_W][G04_WY_W];
    __shared__ float smem_s[64][65];

    float v_reg[G04_WY_W];
    float u_reg[G04_WY_W];
    float sk_reg[G04_WY_W];
    float sq_reg[G04_WY_W];
    float s_row[64];

    float* s_h = s_bank + (size_t)h * head_dim * head_dim;
    for (int row = 0; row < head_dim; ++row) {
        smem_s[row][tid] = s_h[(size_t)row * head_dim + tid];
    }
    __syncthreads();
    for (int d = 0; d < head_dim; ++d) {
        s_row[d] = smem_s[tid][d];
    }
    __syncthreads();

    int n_chunks = (seq_len + G04_WY_W - 1) / G04_WY_W;

    for (int c = 0; c < n_chunks; ++c) {
        int t0 = c * G04_WY_W;
        int wc = seq_len - t0;
        if (wc > G04_WY_W) wc = G04_WY_W;

        if (s_ckpts != nullptr) {
            for (int d = 0; d < head_dim; ++d) {
                smem_s[tid][d] = s_row[d];
            }
            __syncthreads();
            float* ck_base = s_ckpts + ((size_t)c * n_heads + h) * head_dim * head_dim;
            for (int row = 0; row < head_dim; ++row) {
                ck_base[(size_t)row * head_dim + tid] = smem_s[row][tid];
            }
            __syncthreads();
        }

        for (int i = 0; i < wc; ++i) {
            size_t base_thd = ((size_t)(t0 + i) * n_heads + h) * head_dim;
            float qr = q_all[base_thd + tid];
            float kr = k_all[base_thd + tid];
            float vr = v_all[base_thd + tid];
            float k_sq = block_bcast_sum(kr * kr);
            float q_sq = block_bcast_sum(qr * qr);
            q_c[i][tid] = __bfloat162float(__float2bfloat16_rn(qr * rsqrtf(q_sq + 1e-6f)));
            k_c[i][tid] = __bfloat162float(__float2bfloat16_rn(kr * rsqrtf(k_sq + 1e-6f)));
            v_reg[i] = __bfloat162float(__float2bfloat16_rn(vr));
        }
        if (tid == 0) {
            float cum_log = 0.0f;
            for (int i = 0; i < wc; ++i) {
                float a = fmaxf(alpha_all[(size_t)(t0 + i) * n_heads + h], 1e-6f);
                cum_log += logf(a);
                lam_c[i] = cum_log;
                beta_c[i] = beta_all[(size_t)(t0 + i) * n_heads + h];
            }
        }
        __syncthreads();

        for (int i = 0; i < wc; ++i) {
            float acc_k = 0.0f;
            float acc_q = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float sv = s_row[d];
                acc_k += sv * k_c[i][d];
                acc_q += sv * q_c[i][d];
            }
            sk_reg[i] = acc_k;
            sq_reg[i] = acc_q;
        }

        for (int idx = tid; idx < wc * wc; idx += head_dim) {
            int i = idx / wc;
            int j = idx % wc;
            if (i >= j) {
                float kk = 0.0f;
                float kq = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    float kj = k_c[j][d];
                    kk += kj * k_c[i][d];
                    kq += kj * q_c[i][d];
                }
                float gamma_ij = (i == j) ? 1.0f : expf(lam_c[i] - lam_c[j]);
                a_mat[i][j] = gamma_ij * kq;
                l_mat[i][j] = (i > j) ? (beta_c[i] * gamma_ij * kk) : 0.0f;
            } else {
                a_mat[i][j] = 0.0f;
                l_mat[i][j] = 0.0f;
            }
        }
        __syncthreads();

        // Parallel WY forward substitution per feature column `tid`: (I + L) u_reg = R
        for (int i = 0; i < wc; ++i) {
            float g_init = expf(lam_c[i]);
            float rhs = beta_c[i] * (v_reg[i] - g_init * sk_reg[i]);
            for (int j = 0; j < i; ++j) {
                rhs -= l_mat[i][j] * u_reg[j];
            }
            u_reg[i] = rhs;
            if (u_tape != nullptr) {
                u_tape[((size_t)(t0 + i) * n_heads + h) * head_dim + tid] = rhs;
            }
        }

        // Intra-chunk readout for all W=32 steps
        for (int i = 0; i < wc; ++i) {
            float out_v = expf(lam_c[i]) * sq_reg[i];
            for (int j = 0; j <= i; ++j) {
                out_v += a_mat[i][j] * u_reg[j];
            }
            mem_out[((size_t)(t0 + i) * n_heads + h) * head_dim + tid] = out_v;
        }

        // Chunk-end state propagation (strictly in registers)
        float lam_end = lam_c[wc - 1];
        float g_end_init = expf(lam_end);
        for (int d = 0; d < head_dim; ++d) {
            float s_new = g_end_init * s_row[d];
            for (int j = 0; j < wc; ++j) {
                float g_end_j = (j == wc - 1) ? 1.0f : expf(lam_end - lam_c[j]);
                s_new += (g_end_j * u_reg[j]) * k_c[j][d];
            }
            s_row[d] = s_new;
        }
        __syncthreads();
    }

    for (int d = 0; d < head_dim; ++d) {
        smem_s[tid][d] = s_row[d];
    }
    __syncthreads();
    for (int row = 0; row < head_dim; ++row) {
        s_h[(size_t)row * head_dim + tid] = smem_s[row][tid];
    }
}

static __global__ void k_g04_wb_wy32_bwd_bf16(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ alpha_all,
    const float* __restrict__ beta_all,
    const float* __restrict__ s_ckpts,
    const float* __restrict__ d_mem_out,
    float* __restrict__ s_chunk_tape,
    float* __restrict__ dq_all,
    float* __restrict__ dk_all,
    float* __restrict__ dv_all,
    float* __restrict__ dalpha_all,
    float* __restrict__ dbeta_all,
    int seq_len,
    int n_heads,
    int head_dim)
{
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x;
    if (tid >= head_dim) return;

    __shared__ float q_hat[G04_WY_W][64];
    __shared__ float k_hat[G04_WY_W][64];
    __shared__ float q_inv_n[G04_WY_W];
    __shared__ float k_inv_n[G04_WY_W];
    __shared__ float smem_tr[64][65];

    float v_reg[G04_WY_W];
    float s_states_k_dot[G04_WY_W];
    float ds_row[64];
    for (int d = 0; d < head_dim; ++d) ds_row[d] = 0.0f;

    float* h_tape = s_chunk_tape + (size_t)h * (G04_WY_W + 1) * head_dim * head_dim;
    int n_chunks = (seq_len + G04_WY_W - 1) / G04_WY_W;

    for (int c = n_chunks - 1; c >= 0; --c) {
        int t0 = c * G04_WY_W;
        int wc = seq_len - t0;
        if (wc > G04_WY_W) wc = G04_WY_W;

        const float* ck_base = s_ckpts + ((size_t)c * n_heads + h) * head_dim * head_dim;
        for (int row = 0; row < head_dim; ++row) {
            smem_tr[row][tid] = ck_base[(size_t)row * head_dim + tid];
        }
        __syncthreads();

        float s_row[64];
        for (int d = 0; d < head_dim; ++d) {
            float sv = smem_tr[tid][d];
            s_row[d] = sv;
            h_tape[(size_t)d * head_dim + tid] = sv;
        }
        __syncthreads();

        for (int i = 0; i < wc; ++i) {
            size_t base_thd = ((size_t)(t0 + i) * n_heads + h) * head_dim;
            float qr = q_all[base_thd + tid];
            float kr = k_all[base_thd + tid];
            float vr = v_all[base_thd + tid];
            float k_sq = block_bcast_sum(kr * kr);
            float q_sq = block_bcast_sum(qr * qr);
            float kin = rsqrtf(k_sq + 1e-6f);
            float qin = rsqrtf(q_sq + 1e-6f);
            if (tid == 0) {
                k_inv_n[i] = kin;
                q_inv_n[i] = qin;
            }
            q_hat[i][tid] = __bfloat162float(__float2bfloat16_rn(qr * qin));
            k_hat[i][tid] = __bfloat162float(__float2bfloat16_rn(kr * kin));
            v_reg[i] = __bfloat162float(__float2bfloat16_rn(vr));
            __syncthreads();

            float alpha = alpha_all[(size_t)(t0 + i) * n_heads + h];
            float beta = beta_all[(size_t)(t0 + i) * n_heads + h];
            float sk = 0.0f;
            for (int d = 0; d < head_dim; ++d) sk += s_row[d] * k_hat[i][d];
            s_states_k_dot[i] = sk;
            float u_val = beta * (v_reg[i] - alpha * sk);
            float* tape_next = h_tape + (size_t)(i + 1) * head_dim * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                float sn = alpha * s_row[d] + u_val * k_hat[i][d];
                s_row[d] = sn;
                tape_next[(size_t)d * head_dim + tid] = sn;
            }
            __syncthreads();
        }

        for (int i = wc - 1; i >= 0; --i) {
            size_t base_thd = ((size_t)(t0 + i) * n_heads + h) * head_dim;
            float alpha = alpha_all[(size_t)(t0 + i) * n_heads + h];
            float beta = beta_all[(size_t)(t0 + i) * n_heads + h];
            float dm_tid = d_mem_out[base_thd + tid];

            const float* s_cur = h_tape + (size_t)(i + 1) * head_dim * head_dim;
            const float* s_prev = h_tape + (size_t)i * head_dim * head_dim;

            for (int d = 0; d < head_dim; ++d) {
                ds_row[d] += dm_tid * q_hat[i][d];
                smem_tr[tid][d] = s_cur[(size_t)d * head_dim + tid] * dm_tid;
            }
            __syncthreads();

            float dq_hat_tid = 0.0f;
            for (int v = 0; v < head_dim; ++v) {
                dq_hat_tid += smem_tr[v][tid];
            }
            float q_dot_dq = block_bcast_sum(q_hat[i][tid] * dq_hat_tid);
            dq_all[base_thd + tid] = q_inv_n[i] * (dq_hat_tid - q_hat[i][tid] * q_dot_dq);

            float sk_prev = s_states_k_dot[i];
            float err_tid = v_reg[i] - alpha * sk_prev;
            float u_tid = beta * err_tid;

            float du_tid = 0.0f;
            float dalpha_s = 0.0f;
            float s_prev_reg[64];
            for (int d = 0; d < head_dim; ++d) {
                float sp = s_prev[(size_t)d * head_dim + tid];
                s_prev_reg[d] = sp;
                du_tid += ds_row[d] * k_hat[i][d];
                dalpha_s += ds_row[d] * sp;
            }

            dv_all[base_thd + tid] = beta * du_tid;
            float dbeta_tot = block_bcast_sum(du_tid * err_tid);
            float dalpha_tot = block_bcast_sum(dalpha_s - du_tid * beta * sk_prev);
            if (tid == 0) {
                dbeta_all[(size_t)(t0 + i) * n_heads + h] = dbeta_tot;
                dalpha_all[(size_t)(t0 + i) * n_heads + h] = dalpha_tot;
            }

            float ab_du = alpha * beta * du_tid;
            for (int d = 0; d < head_dim; ++d) {
                smem_tr[tid][d] = ds_row[d] * u_tid - ab_du * s_prev_reg[d];
            }
            __syncthreads();
            float dk_hat_tid = 0.0f;
            for (int v = 0; v < head_dim; ++v) {
                dk_hat_tid += smem_tr[v][tid];
            }
            float k_dot_dk = block_bcast_sum(k_hat[i][tid] * dk_hat_tid);
            dk_all[base_thd + tid] = k_inv_n[i] * (dk_hat_tid - k_hat[i][tid] * k_dot_dk);

            for (int d = 0; d < head_dim; ++d) {
                ds_row[d] = alpha * (ds_row[d] - beta * du_tid * k_hat[i][d]);
            }
            __syncthreads();
        }
    }
}

static __global__ void k_g04_wb_wy32_varlen_fwd_bf16(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ alpha_all,
    const float* __restrict__ beta_all,
    const int32_t* __restrict__ seq_phrase_offs,
    const int32_t* __restrict__ seq_chunk_offs,
    float* __restrict__ s_bank,
    float* __restrict__ s_ckpts,
    float* __restrict__ u_tape,
    float* __restrict__ mem_out,
    int n_seqs,
    int n_heads,
    int head_dim)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads || b >= n_seqs) return;
    int tid = threadIdx.x;
    if (tid >= head_dim) return;

    int seq_start = seq_phrase_offs[b];
    int seq_len = seq_phrase_offs[b + 1] - seq_start;
    if (seq_len <= 0) return;
    int chunk_base = seq_chunk_offs[b];

    __shared__ float q_c[G04_WY_W][64];
    __shared__ float k_c[G04_WY_W][64];
    __shared__ float lam_c[G04_WY_W];
    __shared__ float beta_c[G04_WY_W];
    __shared__ float l_mat[G04_WY_W][G04_WY_W];
    __shared__ float a_mat[G04_WY_W][G04_WY_W];
    __shared__ float smem_s[64][65];

    float v_reg[G04_WY_W];
    float u_reg[G04_WY_W];
    float sk_reg[G04_WY_W];
    float sq_reg[G04_WY_W];
    float s_row[64];

    float* s_h = s_bank + ((size_t)b * n_heads + h) * head_dim * head_dim;
    for (int row = 0; row < head_dim; ++row) {
        smem_s[row][tid] = s_h[(size_t)row * head_dim + tid];
    }
    __syncthreads();
    for (int d = 0; d < head_dim; ++d) {
        s_row[d] = smem_s[tid][d];
    }
    __syncthreads();

    int n_chunks = (seq_len + G04_WY_W - 1) / G04_WY_W;

    for (int c = 0; c < n_chunks; ++c) {
        int t0_local = c * G04_WY_W;
        int wc = seq_len - t0_local;
        if (wc > G04_WY_W) wc = G04_WY_W;
        int t0 = seq_start + t0_local;

        if (s_ckpts != nullptr) {
            int c_global = chunk_base + c;
            for (int d = 0; d < head_dim; ++d) {
                smem_s[tid][d] = s_row[d];
            }
            __syncthreads();
            float* ck_base = s_ckpts + ((size_t)c_global * n_heads + h) * head_dim * head_dim;
            for (int row = 0; row < head_dim; ++row) {
                ck_base[(size_t)row * head_dim + tid] = smem_s[row][tid];
            }
            __syncthreads();
        }

        for (int i = 0; i < wc; ++i) {
            size_t base_thd = ((size_t)(t0 + i) * n_heads + h) * head_dim;
            float qr = q_all[base_thd + tid];
            float kr = k_all[base_thd + tid];
            float vr = v_all[base_thd + tid];
            float k_sq = block_bcast_sum(kr * kr);
            float q_sq = block_bcast_sum(qr * qr);
            q_c[i][tid] = __bfloat162float(__float2bfloat16_rn(qr * rsqrtf(q_sq + 1e-6f)));
            k_c[i][tid] = __bfloat162float(__float2bfloat16_rn(kr * rsqrtf(k_sq + 1e-6f)));
            v_reg[i] = __bfloat162float(__float2bfloat16_rn(vr));
        }
        if (tid == 0) {
            float cum_log = 0.0f;
            for (int i = 0; i < wc; ++i) {
                float a = fmaxf(alpha_all[(size_t)(t0 + i) * n_heads + h], 1e-6f);
                cum_log += logf(a);
                lam_c[i] = cum_log;
                beta_c[i] = beta_all[(size_t)(t0 + i) * n_heads + h];
            }
        }
        __syncthreads();

        for (int i = 0; i < wc; ++i) {
            float acc_k = 0.0f;
            float acc_q = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float sv = s_row[d];
                acc_k += sv * k_c[i][d];
                acc_q += sv * q_c[i][d];
            }
            sk_reg[i] = acc_k;
            sq_reg[i] = acc_q;
        }

        for (int idx = tid; idx < wc * wc; idx += head_dim) {
            int i = idx / wc;
            int j = idx % wc;
            if (i >= j) {
                float kk = 0.0f;
                float kq = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    float kj = k_c[j][d];
                    kk += kj * k_c[i][d];
                    kq += kj * q_c[i][d];
                }
                float gamma_ij = (i == j) ? 1.0f : expf(lam_c[i] - lam_c[j]);
                a_mat[i][j] = gamma_ij * kq;
                l_mat[i][j] = (i > j) ? (beta_c[i] * gamma_ij * kk) : 0.0f;
            } else {
                a_mat[i][j] = 0.0f;
                l_mat[i][j] = 0.0f;
            }
        }
        __syncthreads();

        for (int i = 0; i < wc; ++i) {
            float g_init = expf(lam_c[i]);
            float rhs = beta_c[i] * (v_reg[i] - g_init * sk_reg[i]);
            for (int j = 0; j < i; ++j) {
                rhs -= l_mat[i][j] * u_reg[j];
            }
            u_reg[i] = rhs;
            if (u_tape != nullptr) {
                u_tape[((size_t)(t0 + i) * n_heads + h) * head_dim + tid] = rhs;
            }
        }

        for (int i = 0; i < wc; ++i) {
            float out_v = expf(lam_c[i]) * sq_reg[i];
            for (int j = 0; j <= i; ++j) {
                out_v += a_mat[i][j] * u_reg[j];
            }
            mem_out[((size_t)(t0 + i) * n_heads + h) * head_dim + tid] = out_v;
        }

        float lam_end = lam_c[wc - 1];
        float g_end_init = expf(lam_end);
        for (int d = 0; d < head_dim; ++d) {
            float s_new = g_end_init * s_row[d];
            for (int j = 0; j < wc; ++j) {
                float g_end_j = (j == wc - 1) ? 1.0f : expf(lam_end - lam_c[j]);
                s_new += (g_end_j * u_reg[j]) * k_c[j][d];
            }
            s_row[d] = s_new;
        }
        __syncthreads();
    }

    for (int d = 0; d < head_dim; ++d) {
        smem_s[tid][d] = s_row[d];
    }
    __syncthreads();
    for (int row = 0; row < head_dim; ++row) {
        s_h[(size_t)row * head_dim + tid] = smem_s[row][tid];
    }
}

static __global__ void k_g04_wb_wy32_varlen_bwd_bf16(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ alpha_all,
    const float* __restrict__ beta_all,
    const int32_t* __restrict__ seq_phrase_offs,
    const int32_t* __restrict__ seq_chunk_offs,
    const float* __restrict__ s_ckpts,
    const float* __restrict__ d_mem_out,
    float* __restrict__ s_chunk_tape,
    float* __restrict__ dq_all,
    float* __restrict__ dk_all,
    float* __restrict__ dv_all,
    float* __restrict__ dalpha_all,
    float* __restrict__ dbeta_all,
    int n_seqs,
    int n_heads,
    int head_dim)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_heads || b >= n_seqs) return;
    int tid = threadIdx.x;
    if (tid >= head_dim) return;

    int seq_start = seq_phrase_offs[b];
    int seq_len = seq_phrase_offs[b + 1] - seq_start;
    if (seq_len <= 0) return;
    int chunk_base = seq_chunk_offs[b];

    __shared__ float q_hat[G04_WY_W][64];
    __shared__ float k_hat[G04_WY_W][64];
    __shared__ float q_inv_n[G04_WY_W];
    __shared__ float k_inv_n[G04_WY_W];
    __shared__ float smem_tr[64][65];

    float v_reg[G04_WY_W];
    float s_states_k_dot[G04_WY_W];
    float ds_row[64];
    for (int d = 0; d < head_dim; ++d) ds_row[d] = 0.0f;

    float* h_tape = s_chunk_tape + ((size_t)b * n_heads + h) * (G04_WY_W + 1) * head_dim * head_dim;
    int n_chunks = (seq_len + G04_WY_W - 1) / G04_WY_W;

    for (int c = n_chunks - 1; c >= 0; --c) {
        int t0_local = c * G04_WY_W;
        int wc = seq_len - t0_local;
        if (wc > G04_WY_W) wc = G04_WY_W;
        int t0 = seq_start + t0_local;
        int c_global = chunk_base + c;

        const float* ck_base = s_ckpts + ((size_t)c_global * n_heads + h) * head_dim * head_dim;
        for (int row = 0; row < head_dim; ++row) {
            smem_tr[row][tid] = ck_base[(size_t)row * head_dim + tid];
        }
        __syncthreads();

        float s_row[64];
        for (int d = 0; d < head_dim; ++d) {
            float sv = smem_tr[tid][d];
            s_row[d] = sv;
            h_tape[(size_t)d * head_dim + tid] = sv;
        }
        __syncthreads();

        for (int i = 0; i < wc; ++i) {
            size_t base_thd = ((size_t)(t0 + i) * n_heads + h) * head_dim;
            float qr = q_all[base_thd + tid];
            float kr = k_all[base_thd + tid];
            float vr = v_all[base_thd + tid];
            float k_sq = block_bcast_sum(kr * kr);
            float q_sq = block_bcast_sum(qr * qr);
            float kin = rsqrtf(k_sq + 1e-6f);
            float qin = rsqrtf(q_sq + 1e-6f);
            if (tid == 0) {
                k_inv_n[i] = kin;
                q_inv_n[i] = qin;
            }
            q_hat[i][tid] = __bfloat162float(__float2bfloat16_rn(qr * qin));
            k_hat[i][tid] = __bfloat162float(__float2bfloat16_rn(kr * kin));
            v_reg[i] = __bfloat162float(__float2bfloat16_rn(vr));
            __syncthreads();

            float alpha = alpha_all[(size_t)(t0 + i) * n_heads + h];
            float beta = beta_all[(size_t)(t0 + i) * n_heads + h];
            float sk = 0.0f;
            for (int d = 0; d < head_dim; ++d) sk += s_row[d] * k_hat[i][d];
            s_states_k_dot[i] = sk;
            float u_val = beta * (v_reg[i] - alpha * sk);
            float* tape_next = h_tape + (size_t)(i + 1) * head_dim * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                float sn = alpha * s_row[d] + u_val * k_hat[i][d];
                s_row[d] = sn;
                tape_next[(size_t)d * head_dim + tid] = sn;
            }
            __syncthreads();
        }

        for (int i = wc - 1; i >= 0; --i) {
            size_t base_thd = ((size_t)(t0 + i) * n_heads + h) * head_dim;
            float alpha = alpha_all[(size_t)(t0 + i) * n_heads + h];
            float beta = beta_all[(size_t)(t0 + i) * n_heads + h];
            float dm_tid = d_mem_out[base_thd + tid];

            const float* s_cur = h_tape + (size_t)(i + 1) * head_dim * head_dim;
            const float* s_prev = h_tape + (size_t)i * head_dim * head_dim;

            for (int d = 0; d < head_dim; ++d) {
                ds_row[d] += dm_tid * q_hat[i][d];
                smem_tr[tid][d] = s_cur[(size_t)d * head_dim + tid] * dm_tid;
            }
            __syncthreads();

            float dq_hat_tid = 0.0f;
            for (int v = 0; v < head_dim; ++v) {
                dq_hat_tid += smem_tr[v][tid];
            }
            float q_dot_dq = block_bcast_sum(q_hat[i][tid] * dq_hat_tid);
            dq_all[base_thd + tid] = q_inv_n[i] * (dq_hat_tid - q_hat[i][tid] * q_dot_dq);

            float sk_prev = s_states_k_dot[i];
            float err_tid = v_reg[i] - alpha * sk_prev;
            float u_tid = beta * err_tid;

            float du_tid = 0.0f;
            float dalpha_s = 0.0f;
            float s_prev_reg[64];
            for (int d = 0; d < head_dim; ++d) {
                float sp = s_prev[(size_t)d * head_dim + tid];
                s_prev_reg[d] = sp;
                du_tid += ds_row[d] * k_hat[i][d];
                dalpha_s += ds_row[d] * sp;
            }

            dv_all[base_thd + tid] = beta * du_tid;
            float dbeta_tot = block_bcast_sum(du_tid * err_tid);
            float dalpha_tot = block_bcast_sum(dalpha_s - du_tid * beta * sk_prev);
            if (tid == 0) {
                dbeta_all[(size_t)(t0 + i) * n_heads + h] = dbeta_tot;
                dalpha_all[(size_t)(t0 + i) * n_heads + h] = dalpha_tot;
            }

            float ab_du = alpha * beta * du_tid;
            for (int d = 0; d < head_dim; ++d) {
                smem_tr[tid][d] = ds_row[d] * u_tid - ab_du * s_prev_reg[d];
            }
            __syncthreads();
            float dk_hat_tid = 0.0f;
            for (int v = 0; v < head_dim; ++v) {
                dk_hat_tid += smem_tr[v][tid];
            }
            float k_dot_dk = block_bcast_sum(k_hat[i][tid] * dk_hat_tid);
            dk_all[base_thd + tid] = k_inv_n[i] * (dk_hat_tid - k_hat[i][tid] * k_dot_dk);

            for (int d = 0; d < head_dim; ++d) {
                ds_row[d] = alpha * (ds_row[d] - beta * du_tid * k_hat[i][d]);
            }
            __syncthreads();
        }
    }
}

static __global__ void k_g04_rowwise_softmax_fwd_f32(
    const float* __restrict__ logits,
    float* __restrict__ probs,
    int rows,
    int cols)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* lr = logits + (size_t)r * cols;
    float* pr = probs + (size_t)r * cols;
    float mx = -1e30f;
    for (int c = 0; c < cols; ++c) mx = fmaxf(mx, lr[c]);
    float s = 0.0f;
    for (int c = 0; c < cols; ++c) {
        float e = expf(lr[c] - mx);
        pr[c] = e;
        s += e;
    }
    float inv = 1.0f / fmaxf(s, 1e-12f);
    for (int c = 0; c < cols; ++c) pr[c] *= inv;
}

static __global__ void k_g04_rowwise_softmax_bwd_f32(
    const float* __restrict__ probs,
    const float* __restrict__ d_probs,
    float* __restrict__ d_logits,
    int rows,
    int cols)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* pr = probs + (size_t)r * cols;
    const float* dpr = d_probs + (size_t)r * cols;
    float* dlr = d_logits + (size_t)r * cols;
    float dot = 0.0f;
    for (int c = 0; c < cols; ++c) dot += pr[c] * dpr[c];
    for (int c = 0; c < cols; ++c) dlr[c] = pr[c] * (dpr[c] - dot);
}

extern "C" {

int g04_whiteboard_gopa_tu_ready(void) {
    return 1;
}

void g04_rowwise_softmax_fwd_f32(const float* logits, float* probs, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    k_g04_rowwise_softmax_fwd_f32<<<(rows + 127) / 128, 128>>>(logits, probs, rows, cols);
}

void g04_rowwise_softmax_bwd_f32(
    const float* probs,
    const float* d_probs,
    float* d_logits,
    int rows,
    int cols)
{
    if (rows <= 0 || cols <= 0) return;
    k_g04_rowwise_softmax_bwd_f32<<<(rows + 127) / 128, 128>>>(probs, d_probs, d_logits, rows, cols);
}

void g04_gopa_spin4_fwd_f32(
    const float* z_in,
    const float* quat_params,
    const float* branch_probs,
    float* z_rot_out,
    int rows,
    int dim,
    int k_hyp)
{
    int total_blk = rows * (dim >> 2);
    if (total_blk <= 0) return;
    k_g04_gopa_spin4_fwd_f32<<<(total_blk + 255) / 256, 256>>>(
        z_in, quat_params, branch_probs, z_rot_out, rows, dim, k_hyp);
}

void g04_gopa_spin4_bwd_f32(
    const float* z_in,
    const float* quat_params,
    const float* branch_probs,
    const float* dz_rot,
    float* dz_in,
    float* d_quat_params,
    float* d_branch_probs,
    int rows,
    int dim,
    int k_hyp)
{
    int n_blk4 = dim >> 2;
    if (rows <= 0 || n_blk4 <= 0 || k_hyp <= 0 || k_hyp > G04_MAX_KHYP) return;
    k_g04_gopa_spin4_bwd_row_f32<<<rows, 128>>>(
        z_in, quat_params, branch_probs, dz_rot, dz_in, d_branch_probs, rows, dim, k_hyp);
    k_g04_gopa_spin4_bwd_quat_f32<<<n_blk4, 128>>>(
        z_in, quat_params, branch_probs, dz_rot, d_quat_params, rows, dim, k_hyp);
}

void g04_wb_pack_bf16(const float* s_f32, void* s_bf16_packed, int n_elems) {
    int n_pairs = n_elems >> 1;
    if (n_pairs <= 0) return;
    k_g04_wb_pack_bf16<<<(n_pairs + 255) / 256, 256>>>(
        s_f32, static_cast<uint32_t*>(s_bf16_packed), n_pairs);
}

void g04_wb_unpack_bf16(const void* s_bf16_packed, float* s_f32, int n_elems) {
    int n_pairs = n_elems >> 1;
    if (n_pairs <= 0) return;
    k_g04_wb_unpack_bf16<<<(n_pairs + 255) / 256, 256>>>(
        static_cast<const uint32_t*>(s_bf16_packed), s_f32, n_pairs);
}

void g04_wb_recurrent_seq_bf16(
    const float* q_all,
    const float* k_all,
    const float* v_all,
    const float* alpha_all,
    const float* beta_all,
    float* s_bank,
    float* mem_out,
    int seq_len,
    int n_heads,
    int head_dim)
{
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0) return;
    k_g04_wb_recurrent_seq_bf16<<<n_heads, head_dim>>>(
        q_all, k_all, v_all, alpha_all, beta_all, s_bank, mem_out, seq_len, n_heads, head_dim);
}

void g04_wb_wy32_fwd_bf16(
    const float* q_all,
    const float* k_all,
    const float* v_all,
    const float* alpha_all,
    const float* beta_all,
    float* s_bank,
    float* s_ckpts,
    float* u_tape,
    float* mem_out,
    int seq_len,
    int n_heads,
    int head_dim)
{
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0) return;
    k_g04_wb_wy32_fwd_bf16<<<n_heads, head_dim>>>(
        q_all, k_all, v_all, alpha_all, beta_all, s_bank, s_ckpts, u_tape, mem_out, seq_len, n_heads, head_dim);
}

void g04_wb_wy32_bwd_bf16(
    const float* q_all,
    const float* k_all,
    const float* v_all,
    const float* alpha_all,
    const float* beta_all,
    const float* s_ckpts,
    const float* d_mem_out,
    float* dq_all,
    float* dk_all,
    float* dv_all,
    float* dalpha_all,
    float* dbeta_all,
    int seq_len,
    int n_heads,
    int head_dim)
{
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0) return;
    size_t tape_bytes = (size_t)n_heads * (G04_WY_W + 1) * head_dim * head_dim * sizeof(float);
    float* s_chunk_tape = static_cast<float*>(pool_alloc(tape_bytes));
    k_g04_wb_wy32_bwd_bf16<<<n_heads, head_dim>>>(
        q_all, k_all, v_all, alpha_all, beta_all, s_ckpts, d_mem_out, s_chunk_tape,
        dq_all, dk_all, dv_all, dalpha_all, dbeta_all, seq_len, n_heads, head_dim);
    pool_free(s_chunk_tape);
}

void g04_wb_wy32_varlen_fwd_bf16(
    const float* q_all,
    const float* k_all,
    const float* v_all,
    const float* alpha_all,
    const float* beta_all,
    const int32_t* seq_phrase_offs_dev,
    const int32_t* seq_chunk_offs_dev,
    float* s_bank,
    float* s_ckpts,
    float* u_tape,
    float* mem_out,
    int n_seqs,
    int n_heads,
    int head_dim)
{
    if (n_seqs <= 0 || n_heads <= 0 || head_dim <= 0) return;
    dim3 grid(n_heads, n_seqs);
    k_g04_wb_wy32_varlen_fwd_bf16<<<grid, head_dim>>>(
        q_all, k_all, v_all, alpha_all, beta_all, seq_phrase_offs_dev, seq_chunk_offs_dev,
        s_bank, s_ckpts, u_tape, mem_out, n_seqs, n_heads, head_dim);
}

void g04_wb_wy32_varlen_bwd_bf16(
    const float* q_all,
    const float* k_all,
    const float* v_all,
    const float* alpha_all,
    const float* beta_all,
    const int32_t* seq_phrase_offs_dev,
    const int32_t* seq_chunk_offs_dev,
    const float* s_ckpts,
    const float* d_mem_out,
    float* dq_all,
    float* dk_all,
    float* dv_all,
    float* dalpha_all,
    float* dbeta_all,
    int n_seqs,
    int n_heads,
    int head_dim)
{
    if (n_seqs <= 0 || n_heads <= 0 || head_dim <= 0) return;
    size_t tape_bytes = (size_t)n_seqs * n_heads * (G04_WY_W + 1) * head_dim * head_dim * sizeof(float);
    float* s_chunk_tape = static_cast<float*>(pool_alloc(tape_bytes));
    dim3 grid(n_heads, n_seqs);
    k_g04_wb_wy32_varlen_bwd_bf16<<<grid, head_dim>>>(
        q_all, k_all, v_all, alpha_all, beta_all, seq_phrase_offs_dev, seq_chunk_offs_dev,
        s_ckpts, d_mem_out, s_chunk_tape,
        dq_all, dk_all, dv_all, dalpha_all, dbeta_all, n_seqs, n_heads, head_dim);
    pool_free(s_chunk_tape);
}

static constexpr int G04_READOUT_TILE_Q = 32;

static __global__ void k_g04_wb_causal_step_readout_fwd_bf16(
    const float* __restrict__ s_ckpts,
    const float* __restrict__ k_all,
    const float* __restrict__ alpha_all,
    const float* __restrict__ u_tape,
    const int32_t* __restrict__ phrase_chunk_ids,
    const int32_t* __restrict__ phrase_chunk_pos,
    const float* __restrict__ q_rows,
    const int32_t* __restrict__ query_phrase_ids,
    float* __restrict__ mem_out,
    int n_queries,
    int n_heads,
    int head_dim)
{
    int h = blockIdx.x;
    int r_base = blockIdx.y * G04_READOUT_TILE_Q;
    if (h >= n_heads || r_base >= n_queries) return;
    int tid = threadIdx.x;
    if (tid >= head_dim) return;

    int tile_q = n_queries - r_base;
    if (tile_q > G04_READOUT_TILE_Q) tile_q = G04_READOUT_TILE_Q;

    __shared__ float s_sh[64][65];
    __shared__ float k_sh[G04_WY_W][65];
    __shared__ float u_sh[G04_WY_W][65];
    __shared__ float lam_c[G04_WY_W];
    __shared__ float vec_sh[64];
    __shared__ float coeff_sh[G04_WY_W];

    int cached_c = -1;
    int cached_loaded = 0;

    for (int qi = 0; qi < tile_q; ++qi) {
        int r = r_base + qi;
        size_t out_off = ((size_t)r * n_heads + h) * head_dim;
        int p = query_phrase_ids[r];
        if (p < 0) {
            mem_out[out_off + tid] = 0.0f;
            continue;
        }

        int c_global = phrase_chunk_ids[p];
        int i_local = phrase_chunk_pos[p];
        int t0 = p - i_local;

        if (c_global != cached_c) {
            const float* ck_base = s_ckpts + ((size_t)c_global * n_heads + h) * head_dim * head_dim;
            for (int row = 0; row < head_dim; ++row) {
                s_sh[row][tid] = ck_base[(size_t)row * head_dim + tid];
            }
            cached_c = c_global;
            cached_loaded = 0;
            __syncthreads();
        }

        if (cached_loaded <= i_local) {
            for (int j = cached_loaded; j <= i_local; ++j) {
                size_t base_j = ((size_t)(t0 + j) * n_heads + h) * head_dim;
                float kr = k_all[base_j + tid];
                float k_sq = block_bcast_sum(kr * kr);
                k_sh[j][tid] = __bfloat162float(__float2bfloat16_rn(kr * rsqrtf(k_sq + 1e-6f)));
                u_sh[j][tid] = u_tape[base_j + tid];
                if (tid == 0) {
                    float prev_lam = (j == 0) ? 0.0f : lam_c[j - 1];
                    float a = fmaxf(alpha_all[(size_t)(t0 + j) * n_heads + h], 1e-6f);
                    lam_c[j] = prev_lam + logf(a);
                }
            }
            cached_loaded = i_local + 1;
            __syncthreads();
        }

        float qr = q_rows[out_off + tid];
        float q_sq = block_bcast_sum(qr * qr);
        float qh = __bfloat162float(__float2bfloat16_rn(qr * rsqrtf(q_sq + 1e-6f)));
        vec_sh[tid] = qh;
        __syncthreads();

        float sq = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            sq += s_sh[tid][d] * vec_sh[d];
        }

        float lam_i = lam_c[i_local];
        for (int j = tid; j <= i_local; j += head_dim) {
            float kq = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                kq += k_sh[j][d] * vec_sh[d];
            }
            float gamma = (j == i_local) ? 1.0f : expf(lam_i - lam_c[j]);
            coeff_sh[j] = gamma * kq;
        }
        __syncthreads();

        float out_v = expf(lam_i) * sq;
        for (int j = 0; j <= i_local; ++j) {
            out_v += coeff_sh[j] * u_sh[j][tid];
        }
        mem_out[out_off + tid] = out_v;
        __syncthreads();
    }
}

static __global__ void k_g04_wb_causal_step_readout_bwd_bf16(
    const float* __restrict__ s_ckpts,
    const float* __restrict__ k_all,
    const float* __restrict__ alpha_all,
    const float* __restrict__ u_tape,
    const int32_t* __restrict__ phrase_chunk_ids,
    const int32_t* __restrict__ phrase_chunk_pos,
    const float* __restrict__ q_rows,
    const float* __restrict__ d_mem,
    const int32_t* __restrict__ query_phrase_ids,
    float* __restrict__ dq_rows,
    int n_queries,
    int n_heads,
    int head_dim)
{
    int h = blockIdx.x;
    int r_base = blockIdx.y * G04_READOUT_TILE_Q;
    if (h >= n_heads || r_base >= n_queries) return;
    int tid = threadIdx.x;
    if (tid >= head_dim) return;

    int tile_q = n_queries - r_base;
    if (tile_q > G04_READOUT_TILE_Q) tile_q = G04_READOUT_TILE_Q;

    __shared__ float s_sh[64][65];
    __shared__ float k_sh[G04_WY_W][65];
    __shared__ float u_sh[G04_WY_W][65];
    __shared__ float lam_c[G04_WY_W];
    __shared__ float vec_sh[64];
    __shared__ float coeff_sh[G04_WY_W];

    int cached_c = -1;
    int cached_loaded = 0;

    for (int qi = 0; qi < tile_q; ++qi) {
        int r = r_base + qi;
        size_t out_off = ((size_t)r * n_heads + h) * head_dim;
        int p = query_phrase_ids[r];
        if (p < 0) {
            dq_rows[out_off + tid] = 0.0f;
            continue;
        }

        int c_global = phrase_chunk_ids[p];
        int i_local = phrase_chunk_pos[p];
        int t0 = p - i_local;

        if (c_global != cached_c) {
            const float* ck_base = s_ckpts + ((size_t)c_global * n_heads + h) * head_dim * head_dim;
            for (int row = 0; row < head_dim; ++row) {
                s_sh[row][tid] = ck_base[(size_t)row * head_dim + tid];
            }
            cached_c = c_global;
            cached_loaded = 0;
            __syncthreads();
        }

        if (cached_loaded <= i_local) {
            for (int j = cached_loaded; j <= i_local; ++j) {
                size_t base_j = ((size_t)(t0 + j) * n_heads + h) * head_dim;
                float kr = k_all[base_j + tid];
                float k_sq = block_bcast_sum(kr * kr);
                k_sh[j][tid] = __bfloat162float(__float2bfloat16_rn(kr * rsqrtf(k_sq + 1e-6f)));
                u_sh[j][tid] = u_tape[base_j + tid];
                if (tid == 0) {
                    float prev_lam = (j == 0) ? 0.0f : lam_c[j - 1];
                    float a = fmaxf(alpha_all[(size_t)(t0 + j) * n_heads + h], 1e-6f);
                    lam_c[j] = prev_lam + logf(a);
                }
            }
            cached_loaded = i_local + 1;
            __syncthreads();
        }

        float qr = q_rows[out_off + tid];
        float q_sq = block_bcast_sum(qr * qr);
        float qin = rsqrtf(q_sq + 1e-6f);
        float qh = __bfloat162float(__float2bfloat16_rn(qr * qin));
        float dm_tid = d_mem[out_off + tid];
        vec_sh[tid] = dm_tid;
        __syncthreads();

        float lam_i = lam_c[i_local];
        for (int j = tid; j <= i_local; j += head_dim) {
            float u_dot_dm = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                u_dot_dm += u_sh[j][d] * vec_sh[d];
            }
            float gamma = (j == i_local) ? 1.0f : expf(lam_i - lam_c[j]);
            coeff_sh[j] = gamma * u_dot_dm;
        }
        __syncthreads();

        float dq_hat = 0.0f;
        for (int v = 0; v < head_dim; ++v) {
            dq_hat += s_sh[v][tid] * vec_sh[v];
        }
        dq_hat *= expf(lam_i);

        for (int j = 0; j <= i_local; ++j) {
            dq_hat += coeff_sh[j] * k_sh[j][tid];
        }

        float q_dot_dq = block_bcast_sum(qh * dq_hat);
        dq_rows[out_off + tid] = qin * (dq_hat - qh * q_dot_dq);
    }
}

void g04_wb_causal_step_readout_fwd_bf16(
    const float* s_ckpts,
    const float* k_all,
    const float* alpha_all,
    const float* u_tape,
    const int32_t* phrase_chunk_ids_dev,
    const int32_t* phrase_chunk_pos_dev,
    const float* q_rows,
    const int32_t* query_phrase_ids_dev,
    float* mem_out,
    int n_queries,
    int n_heads,
    int head_dim)
{
    if (n_queries <= 0 || n_heads <= 0 || head_dim <= 0) return;
    const int max_batch = 32768 * G04_READOUT_TILE_Q;
    for (int off = 0; off < n_queries; off += max_batch) {
        int cur = n_queries - off;
        if (cur > max_batch) cur = max_batch;
        size_t row_elems = (size_t)off * n_heads * head_dim;
        int n_tiles = (cur + G04_READOUT_TILE_Q - 1) / G04_READOUT_TILE_Q;
        dim3 grid(n_heads, n_tiles);
        k_g04_wb_causal_step_readout_fwd_bf16<<<grid, head_dim>>>(
            s_ckpts, k_all, alpha_all, u_tape,
            phrase_chunk_ids_dev, phrase_chunk_pos_dev,
            q_rows + row_elems,
            query_phrase_ids_dev + off,
            mem_out + row_elems,
            cur, n_heads, head_dim);
    }
}

void g04_wb_causal_step_readout_bwd_bf16(
    const float* s_ckpts,
    const float* k_all,
    const float* alpha_all,
    const float* u_tape,
    const int32_t* phrase_chunk_ids_dev,
    const int32_t* phrase_chunk_pos_dev,
    const float* q_rows,
    const float* d_mem,
    const int32_t* query_phrase_ids_dev,
    float* dq_rows,
    int n_queries,
    int n_heads,
    int head_dim)
{
    if (n_queries <= 0 || n_heads <= 0 || head_dim <= 0) return;
    const int max_batch = 32768 * G04_READOUT_TILE_Q;
    for (int off = 0; off < n_queries; off += max_batch) {
        int cur = n_queries - off;
        if (cur > max_batch) cur = max_batch;
        size_t row_elems = (size_t)off * n_heads * head_dim;
        int n_tiles = (cur + G04_READOUT_TILE_Q - 1) / G04_READOUT_TILE_Q;
        dim3 grid(n_heads, n_tiles);
        k_g04_wb_causal_step_readout_bwd_bf16<<<grid, head_dim>>>(
            s_ckpts, k_all, alpha_all, u_tape,
            phrase_chunk_ids_dev, phrase_chunk_pos_dev,
            q_rows + row_elems,
            d_mem + row_elems,
            query_phrase_ids_dev + off,
            dq_rows + row_elems,
            cur, n_heads, head_dim);
    }
}

} // extern "C"

// ============================================================================
// Galois-04 V3: O(1) Constant-Memory W_LOC = 32 Local Softmax Sliding-Window
// Attention (`SWA32`) — Shared across Phrase-SWA32 (Trunk Stage 1 & CausalTape)
// and Word-SWA32 (De-ICE 2 Causal Previous-Word Cross-Attention).
// Keeps `global_kv_cache_bytes == 0` and `whiteboard_s_bytes == 128 KiB/blk`.
// ============================================================================

static constexpr int G04_SWA_WIN = 32;
static constexpr int G04_SWA_FWD_TILE = 16;
static constexpr int G04_SWA_BWD_TILE = 8;

static __global__ void k_g04_swa32_varlen_fwd_f32(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ log_tau,
    const float* __restrict__ alibi_raw,
    const float* __restrict__ head_scale,
    const int32_t* __restrict__ row_seq_ids_dev,
    float* __restrict__ out,
    int total_rows,
    int n_heads,
    int head_dim,
    int accum_out)
{
    int tile_idx = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int r_base = tile_idx * G04_SWA_FWD_TILE;
    if (r_base >= total_rows || h >= n_heads || tid >= head_dim) return;
    int r_cnt = total_rows - r_base;
    if (r_cnt > G04_SWA_FWD_TILE) r_cnt = G04_SWA_FWD_TILE;

    int k_start = (r_base >= (G04_SWA_WIN - 1)) ? (r_base - (G04_SWA_WIN - 1)) : 0;
    int k_cnt = (r_base + r_cnt) - k_start;

    __shared__ float k_sh[48][64];
    __shared__ float v_sh[48][64];
    __shared__ int32_t seq_sh[48];
    __shared__ float q_vec_sh[64];
    __shared__ float prob_sh[32];

    for (int m = 0; m < k_cnt; ++m) {
        int j = k_start + m;
        size_t base_j = ((size_t)j * n_heads + h) * head_dim;
        float kr = k_all[base_j + tid];
        float k_sq = block_bcast_sum(kr * kr);
        k_sh[m][tid] = kr * rsqrtf(k_sq + 1e-6f);
        v_sh[m][tid] = v_all[base_j + tid];
        if (tid == 0) {
            seq_sh[m] = (row_seq_ids_dev != nullptr) ? row_seq_ids_dev[j] : 0;
        }
    }
    __syncthreads();

    float lt = fminf(fmaxf(log_tau[h], -2.0f), 4.0f);
    float tau = expf(lt);
    float ar = alibi_raw[h];
    float slope = (ar >= 10.0f) ? ar : log1pf(expf(ar));
    float scale_h = (head_scale != nullptr) ? head_scale[h] : 1.0f;

    for (int i = 0; i < r_cnt; ++i) {
        int r = r_base + i;
        int m_r = r - k_start;
        size_t q_base = ((size_t)r * n_heads + h) * head_dim;
        float qr = q_all[q_base + tid];
        float q_sq = block_bcast_sum(qr * qr);
        q_vec_sh[tid] = qr * rsqrtf(q_sq + 1e-6f);
        __syncthreads();

        if (tid < 32) {
            int j = r - tid;
            int my_seq = seq_sh[m_r];
            bool valid = (j >= k_start) && (seq_sh[j - k_start] == my_seq);
            float score = -1e30f;
            if (valid) {
                int m = j - k_start;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_vec_sh[d] * k_sh[m][d];
                }
                score = tau * dot - slope * (float)tid;
            }
            float mx = score;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, mask));
            }
            float e = valid ? expf(score - mx) : 0.0f;
            float sm = e;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                sm += __shfl_xor_sync(0xffffffffu, sm, mask);
            }
            prob_sh[tid] = valid ? (e / fmaxf(sm, 1e-30f)) : 0.0f;
        }
        __syncthreads();

        int max_lag = (m_r < (G04_SWA_WIN - 1)) ? m_r : (G04_SWA_WIN - 1);
        float acc = 0.0f;
        for (int lag = 0; lag <= max_lag; ++lag) {
            acc += prob_sh[lag] * v_sh[m_r - lag][tid];
        }
        if (accum_out != 0) {
            out[q_base + tid] += scale_h * acc;
        } else {
            out[q_base + tid] = scale_h * acc;
        }
        __syncthreads();
    }
}

static __global__ void k_g04_swa32_varlen_bwd_f32(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ log_tau,
    const float* __restrict__ alibi_raw,
    const float* __restrict__ head_scale,
    const float* __restrict__ d_out,
    const int32_t* __restrict__ row_seq_ids_dev,
    float* __restrict__ dq_all,
    float* __restrict__ dk_all,
    float* __restrict__ dv_all,
    float* __restrict__ d_log_tau,
    float* __restrict__ d_alibi_raw,
    float* __restrict__ d_head_scale,
    int total_rows,
    int n_heads,
    int head_dim,
    int accum_dq)
{
    int tile_idx = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    int r_base = tile_idx * G04_SWA_BWD_TILE;
    if (r_base >= total_rows || h >= n_heads || tid >= head_dim) return;
    int r_cnt = total_rows - r_base;
    if (r_cnt > G04_SWA_BWD_TILE) r_cnt = G04_SWA_BWD_TILE;

    int k_start = (r_base >= (G04_SWA_WIN - 1)) ? (r_base - (G04_SWA_WIN - 1)) : 0;
    int k_cnt = (r_base + r_cnt) - k_start;

    __shared__ float k_sh[40][64];
    __shared__ float v_sh[40][64];
    __shared__ float dk_sh[40][64];
    __shared__ float dv_sh[40][64];
    __shared__ float k_inv_sh[40];
    __shared__ int32_t seq_sh[40];
    __shared__ float q_vec_sh[64];
    __shared__ float dm_vec_sh[64];
    __shared__ float prob_scaled_sh[32];
    __shared__ float ds_tau_sh[32];

    for (int m = 0; m < k_cnt; ++m) {
        int j = k_start + m;
        size_t base_j = ((size_t)j * n_heads + h) * head_dim;
        float kr = k_all[base_j + tid];
        float k_sq = block_bcast_sum(kr * kr);
        float kin = rsqrtf(k_sq + 1e-6f);
        k_sh[m][tid] = kr * kin;
        v_sh[m][tid] = v_all[base_j + tid];
        dk_sh[m][tid] = 0.0f;
        dv_sh[m][tid] = 0.0f;
        if (tid == 0) {
            k_inv_sh[m] = kin;
            seq_sh[m] = (row_seq_ids_dev != nullptr) ? row_seq_ids_dev[j] : 0;
        }
    }
    __syncthreads();

    float lt_raw = log_tau[h];
    float lt = fminf(fmaxf(lt_raw, -2.0f), 4.0f);
    float tau = expf(lt);
    float lt_active = (lt_raw > -2.0f && lt_raw < 4.0f) ? 1.0f : 0.0f;
    float ar = alibi_raw[h];
    float slope = (ar >= 10.0f) ? ar : log1pf(expf(ar));
    float dslope_dar = (ar >= 10.0f) ? 1.0f : (1.0f / (1.0f + expf(-ar)));
    float scale_h = (head_scale != nullptr) ? head_scale[h] : 1.0f;

    float d_lt_acc = 0.0f;
    float d_ar_acc = 0.0f;
    float d_sc_acc = 0.0f;

    for (int i = 0; i < r_cnt; ++i) {
        int r = r_base + i;
        int m_r = r - k_start;
        size_t q_base = ((size_t)r * n_heads + h) * head_dim;
        float qr = q_all[q_base + tid];
        float q_sq = block_bcast_sum(qr * qr);
        float qin = rsqrtf(q_sq + 1e-6f);
        float qh = qr * qin;
        float dm = d_out[q_base + tid];
        q_vec_sh[tid] = qh;
        dm_vec_sh[tid] = dm;
        __syncthreads();

        if (tid < 32) {
            int j = r - tid;
            int my_seq = seq_sh[m_r];
            bool valid = (j >= k_start) && (seq_sh[j - k_start] == my_seq);
            float qk_dot = 0.0f;
            float dv_dot = 0.0f;
            float score = -1e30f;
            if (valid) {
                int m = j - k_start;
                for (int d = 0; d < head_dim; ++d) {
                    qk_dot += q_vec_sh[d] * k_sh[m][d];
                    dv_dot += dm_vec_sh[d] * v_sh[m][d];
                }
                score = tau * qk_dot - slope * (float)tid;
            }
            float mx = score;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, mask));
            }
            float e = valid ? expf(score - mx) : 0.0f;
            float sm = e;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                sm += __shfl_xor_sync(0xffffffffu, sm, mask);
            }
            float p = valid ? (e / fmaxf(sm, 1e-30f)) : 0.0f;
            float p_dv = p * dv_dot;
            float row_dscale = p_dv;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                row_dscale += __shfl_xor_sync(0xffffffffu, row_dscale, mask);
            }
            float dp = scale_h * dv_dot;
            float p_dot_dp = scale_h * row_dscale;
            float dscore = valid ? (p * (dp - p_dot_dp)) : 0.0f;

            float d_lt_lane = dscore * tau * qk_dot * lt_active;
            float d_ar_lane = dscore * (-(float)tid) * dslope_dar;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                d_lt_lane += __shfl_xor_sync(0xffffffffu, d_lt_lane, mask);
                d_ar_lane += __shfl_xor_sync(0xffffffffu, d_ar_lane, mask);
            }
            if (tid == 0) {
                d_lt_acc += d_lt_lane;
                d_ar_acc += d_ar_lane;
                d_sc_acc += row_dscale;
            }
            prob_scaled_sh[tid] = scale_h * p;
            ds_tau_sh[tid] = dscore * tau;
        }
        __syncthreads();

        int max_lag = (m_r < (G04_SWA_WIN - 1)) ? m_r : (G04_SWA_WIN - 1);
        float dq_hat = 0.0f;
        for (int lag = 0; lag <= max_lag; ++lag) {
            int m = m_r - lag;
            float ds_t = ds_tau_sh[lag];
            float sp = prob_scaled_sh[lag];
            dq_hat += ds_t * k_sh[m][tid];
            dk_sh[m][tid] += ds_t * qh;
            dv_sh[m][tid] += sp * dm;
        }
        float q_dot_dq = block_bcast_sum(qh * dq_hat);
        float dq_val = qin * (dq_hat - qh * q_dot_dq);
        if (accum_dq != 0) {
            dq_all[q_base + tid] += dq_val;
        } else {
            dq_all[q_base + tid] = dq_val;
        }
        __syncthreads();
    }

    for (int m = 0; m < k_cnt; ++m) {
        int j = k_start + m;
        size_t base_j = ((size_t)j * n_heads + h) * head_dim;
        float kh = k_sh[m][tid];
        float dkh = dk_sh[m][tid];
        float k_dot_dk = block_bcast_sum(kh * dkh);
        float dk_val = k_inv_sh[m] * (dkh - kh * k_dot_dk);
        atomicAdd(&dk_all[base_j + tid], dk_val);
        atomicAdd(&dv_all[base_j + tid], dv_sh[m][tid]);
    }
    if (tid == 0) {
        if (d_log_tau != nullptr) atomicAdd(&d_log_tau[h], d_lt_acc);
        if (d_alibi_raw != nullptr) atomicAdd(&d_alibi_raw[h], d_ar_acc);
        if (d_head_scale != nullptr) atomicAdd(&d_head_scale[h], d_sc_acc);
    }
}

static __global__ void k_g04_swa32_indexed_readout_fwd_f32(
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ log_tau,
    const float* __restrict__ alibi_raw,
    const float* __restrict__ head_scale,
    const int32_t* __restrict__ kv_seq_ids_dev,
    const float* __restrict__ q_rows,
    const int32_t* __restrict__ query_kv_ids_dev,
    float* __restrict__ mem_out,
    int total_kv_rows,
    int n_queries,
    int n_heads,
    int head_dim,
    int accum_out)
{
    int q_idx = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    if (q_idx >= n_queries || h >= n_heads || tid >= head_dim) return;

    size_t out_off = ((size_t)q_idx * n_heads + h) * head_dim;
    int p = query_kv_ids_dev[q_idx];
    if (p < 0 || p >= total_kv_rows) {
        if (accum_out == 0) {
            mem_out[out_off + tid] = 0.0f;
        }
        return;
    }

    __shared__ float v_win_sh[32][64];
    __shared__ float score_sh[32];

    float lt = fminf(fmaxf(log_tau[h], -2.0f), 4.0f);
    float tau = expf(lt);
    float ar = alibi_raw[h];
    float slope = (ar >= 10.0f) ? ar : log1pf(expf(ar));
    float scale_h = (head_scale != nullptr) ? head_scale[h] : 1.0f;

    float qr = q_rows[out_off + tid];
    float q_sq = block_bcast_sum(qr * qr);
    float qh = qr * rsqrtf(q_sq + 1e-6f);

    int my_seq = (kv_seq_ids_dev != nullptr) ? kv_seq_ids_dev[p] : 0;
    int max_lag = (p < (G04_SWA_WIN - 1)) ? p : (G04_SWA_WIN - 1);
    int valid_lags = 0;
    for (int lag = 0; lag <= max_lag; ++lag) {
        int j = p - lag;
        if (kv_seq_ids_dev != nullptr && kv_seq_ids_dev[j] != my_seq) {
            break;
        }
        size_t base_j = ((size_t)j * n_heads + h) * head_dim;
        float kr = k_all[base_j + tid];
        float k_sq = block_bcast_sum(kr * kr);
        float kh = kr * rsqrtf(k_sq + 1e-6f);
        float qk = block_bcast_sum(qh * kh);
        v_win_sh[lag][tid] = v_all[base_j + tid];
        if (tid == 0) {
            score_sh[lag] = tau * qk - slope * (float)lag;
        }
        valid_lags = lag + 1;
    }
    if (tid == 0) {
        float mx = -1e30f;
        for (int lag = 0; lag < valid_lags; ++lag) {
            mx = fmaxf(mx, score_sh[lag]);
        }
        float sm = 0.0f;
        for (int lag = 0; lag < valid_lags; ++lag) {
            float e = expf(score_sh[lag] - mx);
            score_sh[lag] = e;
            sm += e;
        }
        float inv_sm = 1.0f / fmaxf(sm, 1e-30f);
        for (int lag = 0; lag < valid_lags; ++lag) {
            score_sh[lag] *= inv_sm;
        }
    }
    __syncthreads();

    float acc = 0.0f;
    for (int lag = 0; lag < valid_lags; ++lag) {
        acc += score_sh[lag] * v_win_sh[lag][tid];
    }
    if (accum_out != 0) {
        mem_out[out_off + tid] += scale_h * acc;
    } else {
        mem_out[out_off + tid] = scale_h * acc;
    }
}

static __global__ void k_g04_swa32_indexed_readout_bwd_f32(
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ log_tau,
    const float* __restrict__ alibi_raw,
    const float* __restrict__ head_scale,
    const int32_t* __restrict__ kv_seq_ids_dev,
    const float* __restrict__ q_rows,
    const float* __restrict__ d_mem,
    const int32_t* __restrict__ query_kv_ids_dev,
    float* __restrict__ dq_rows,
    int total_kv_rows,
    int n_queries,
    int n_heads,
    int head_dim,
    int accum_dq)
{
    int q_idx = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    if (q_idx >= n_queries || h >= n_heads || tid >= head_dim) return;

    size_t out_off = ((size_t)q_idx * n_heads + h) * head_dim;
    int p = query_kv_ids_dev[q_idx];
    if (p < 0 || p >= total_kv_rows) {
        if (accum_dq == 0) {
            dq_rows[out_off + tid] = 0.0f;
        }
        return;
    }

    __shared__ float k_win_sh[32][64];
    __shared__ float score_sh[32];
    __shared__ float dp_sh[32];

    float lt = fminf(fmaxf(log_tau[h], -2.0f), 4.0f);
    float tau = expf(lt);
    float ar = alibi_raw[h];
    float slope = (ar >= 10.0f) ? ar : log1pf(expf(ar));
    float scale_h = (head_scale != nullptr) ? head_scale[h] : 1.0f;

    float qr = q_rows[out_off + tid];
    float q_sq = block_bcast_sum(qr * qr);
    float qin = rsqrtf(q_sq + 1e-6f);
    float qh = qr * qin;
    float dm = d_mem[out_off + tid];

    int my_seq = (kv_seq_ids_dev != nullptr) ? kv_seq_ids_dev[p] : 0;
    int max_lag = (p < (G04_SWA_WIN - 1)) ? p : (G04_SWA_WIN - 1);
    int valid_lags = 0;
    for (int lag = 0; lag <= max_lag; ++lag) {
        int j = p - lag;
        if (kv_seq_ids_dev != nullptr && kv_seq_ids_dev[j] != my_seq) {
            break;
        }
        size_t base_j = ((size_t)j * n_heads + h) * head_dim;
        float kr = k_all[base_j + tid];
        float vr = v_all[base_j + tid];
        float k_sq = block_bcast_sum(kr * kr);
        float kh = kr * rsqrtf(k_sq + 1e-6f);
        float qk = block_bcast_sum(qh * kh);
        float dv_dot = block_bcast_sum(dm * vr);
        k_win_sh[lag][tid] = kh;
        if (tid == 0) {
            score_sh[lag] = tau * qk - slope * (float)lag;
            dp_sh[lag] = scale_h * dv_dot;
        }
        valid_lags = lag + 1;
    }
    if (tid == 0) {
        float mx = -1e30f;
        for (int lag = 0; lag < valid_lags; ++lag) {
            mx = fmaxf(mx, score_sh[lag]);
        }
        float sm = 0.0f;
        for (int lag = 0; lag < valid_lags; ++lag) {
            float e = expf(score_sh[lag] - mx);
            score_sh[lag] = e;
            sm += e;
        }
        float inv_sm = 1.0f / fmaxf(sm, 1e-30f);
        float p_dot_dp = 0.0f;
        for (int lag = 0; lag < valid_lags; ++lag) {
            score_sh[lag] *= inv_sm;
            p_dot_dp += score_sh[lag] * dp_sh[lag];
        }
        for (int lag = 0; lag < valid_lags; ++lag) {
            score_sh[lag] = score_sh[lag] * (dp_sh[lag] - p_dot_dp) * tau;
        }
    }
    __syncthreads();

    float dq_hat = 0.0f;
    for (int lag = 0; lag < valid_lags; ++lag) {
        dq_hat += score_sh[lag] * k_win_sh[lag][tid];
    }
    float q_dot_dq = block_bcast_sum(qh * dq_hat);
    float dq_val = qin * (dq_hat - qh * q_dot_dq);
    if (accum_dq != 0) {
        dq_rows[out_off + tid] += dq_val;
    } else {
        dq_rows[out_off + tid] = dq_val;
    }
}

extern "C" {

void g04_swa32_varlen_fwd_f32(
    const float* q_all,
    const float* k_all,
    const float* v_all,
    const float* log_tau,
    const float* alibi_raw,
    const float* head_scale,
    const int32_t* row_seq_ids_dev,
    float* out,
    int total_rows,
    int n_heads,
    int head_dim,
    int accum_out)
{
    if (total_rows <= 0 || n_heads <= 0 || head_dim <= 0) return;
    int n_tiles = (total_rows + G04_SWA_FWD_TILE - 1) / G04_SWA_FWD_TILE;
    dim3 grid(n_tiles, n_heads);
    k_g04_swa32_varlen_fwd_f32<<<grid, head_dim>>>(
        q_all, k_all, v_all, log_tau, alibi_raw, head_scale, row_seq_ids_dev,
        out, total_rows, n_heads, head_dim, accum_out);
}

void g04_swa32_varlen_bwd_f32(
    const float* q_all,
    const float* k_all,
    const float* v_all,
    const float* log_tau,
    const float* alibi_raw,
    const float* head_scale,
    const float* d_out,
    const int32_t* row_seq_ids_dev,
    float* dq_all,
    float* dk_all,
    float* dv_all,
    float* d_log_tau,
    float* d_alibi_raw,
    float* d_head_scale,
    int total_rows,
    int n_heads,
    int head_dim,
    int accum_dq)
{
    if (total_rows <= 0 || n_heads <= 0 || head_dim <= 0) return;
    int n_tiles = (total_rows + G04_SWA_BWD_TILE - 1) / G04_SWA_BWD_TILE;
    dim3 grid(n_tiles, n_heads);
    k_g04_swa32_varlen_bwd_f32<<<grid, head_dim>>>(
        q_all, k_all, v_all, log_tau, alibi_raw, head_scale, d_out, row_seq_ids_dev,
        dq_all, dk_all, dv_all, d_log_tau, d_alibi_raw, d_head_scale,
        total_rows, n_heads, head_dim, accum_dq);
}

void g04_swa32_indexed_readout_fwd_f32(
    const float* k_all,
    const float* v_all,
    const float* log_tau,
    const float* alibi_raw,
    const float* head_scale,
    const int32_t* kv_seq_ids_dev,
    const float* q_rows,
    const int32_t* query_kv_ids_dev,
    float* mem_out,
    int total_kv_rows,
    int n_queries,
    int n_heads,
    int head_dim,
    int accum_out)
{
    if (n_queries <= 0 || n_heads <= 0 || head_dim <= 0) return;
    const int max_batch = 65535;
    for (int off = 0; off < n_queries; off += max_batch) {
        int cur = n_queries - off;
        if (cur > max_batch) cur = max_batch;
        size_t row_elems = (size_t)off * n_heads * head_dim;
        dim3 grid(cur, n_heads);
        k_g04_swa32_indexed_readout_fwd_f32<<<grid, head_dim>>>(
            k_all, v_all, log_tau, alibi_raw, head_scale, kv_seq_ids_dev,
            q_rows + row_elems, query_kv_ids_dev + off, mem_out + row_elems,
            total_kv_rows, cur, n_heads, head_dim, accum_out);
    }
}

void g04_swa32_indexed_readout_bwd_f32(
    const float* k_all,
    const float* v_all,
    const float* log_tau,
    const float* alibi_raw,
    const float* head_scale,
    const int32_t* kv_seq_ids_dev,
    const float* q_rows,
    const float* d_mem,
    const int32_t* query_kv_ids_dev,
    float* dq_rows,
    int total_kv_rows,
    int n_queries,
    int n_heads,
    int head_dim,
    int accum_dq)
{
    if (n_queries <= 0 || n_heads <= 0 || head_dim <= 0) return;
    const int max_batch = 65535;
    for (int off = 0; off < n_queries; off += max_batch) {
        int cur = n_queries - off;
        if (cur > max_batch) cur = max_batch;
        size_t row_elems = (size_t)off * n_heads * head_dim;
        dim3 grid(cur, n_heads);
        k_g04_swa32_indexed_readout_bwd_f32<<<grid, head_dim>>>(
            k_all, v_all, log_tau, alibi_raw, head_scale, kv_seq_ids_dev,
            q_rows + row_elems, d_mem + row_elems, query_kv_ids_dev + off, dq_rows + row_elems,
            total_kv_rows, cur, n_heads, head_dim, accum_dq);
    }
}

} // extern "C"
