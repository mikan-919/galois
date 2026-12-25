#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// ARL (Adaptive Reasoning Loop) CUDA Kernels:
//   1. Exact Per-Word BPB Oracle Extractor (`k_arl_per_word_nll_from_lp256_f32`)
//   2. Active-Row Gather / Scatter-Add Compaction (`k_arl_gather_rows_f32`, `k_arl_scatter_add_rows_f32`)
//   3. SiLU Bridge Activation (`k_arl_silu_{fwd,bwd}_f32`)
//   4. Working-Thought Gated Update (`k_arl_z_update_{fwd,bwd}_f32`)
//   5. Write-on-Ready Token-Wise Commit Gate (`k_arl_commit_{fwd,bwd}_f32`)
//   6. Reducible-Loss (`\Delta_r`) Router & Smooth-L1 Oracle Adjoint (`k_arl_router_{fwd,loss_bwd}_f32`)
// =============================================================================

__global__ void k_arl_norm_word_bpb_f32(
    const float* __restrict__ word_nll,
    const int32_t* __restrict__ word_cnt,
    float* __restrict__ word_bpb,
    int nw)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nw) return;
    int c = word_cnt[i];
    const float inv_ln2 = 1.4426950408889634f;
    word_bpb[i] = (c > 0) ? (word_nll[i] * inv_ln2 / (float)c) : 0.0f;
}

__global__ void k_arl_per_word_nll_from_lp256_f32(
    const float* __restrict__ logprobs256,    // [nb, 256]
    const uint8_t* __restrict__ targets,      // [nb]
    const int32_t* __restrict__ byte_to_word, // [nb]
    float* __restrict__ word_nll,             // [nw]
    int32_t* __restrict__ word_cnt,           // [nw]
    int nb,
    int nw)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb) return;
    int w = byte_to_word[i];
    if (w >= 0 && w < nw) {
        uint8_t tgt = targets[i];
        float nll = -logprobs256[(size_t)i * 256 + (size_t)tgt];
        atomicAdd(&word_nll[w], nll);
        atomicAdd(&word_cnt[w], 1);
    }
}

__global__ void k_arl_scale_inplace_f32(float* __restrict__ buf, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        buf[i] *= scale;
    }
}

__global__ void k_arl_gather_rows_f32(
    const float* __restrict__ src,     // [n_pad, dim]
    const int32_t* __restrict__ idx,   // [n_act]
    float* __restrict__ dst,           // [n_act, dim]
    int n_act,
    int dim)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_act * dim;
    if (tid >= total) return;
    int a = tid / dim;
    int d = tid % dim;
    int row = idx[a];
    dst[tid] = src[(size_t)row * dim + d];
}

__global__ void k_arl_scatter_add_rows_f32(
    const float* __restrict__ src,     // [n_act, dim]
    const int32_t* __restrict__ idx,   // [n_act]
    float* __restrict__ dst,           // [n_pad, dim] (in-place +=)
    int n_act,
    int dim)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_act * dim;
    if (tid >= total) return;
    int a = tid / dim;
    int d = tid % dim;
    int row = idx[a];
    dst[(size_t)row * dim + d] += src[tid];
}

__global__ void k_arl_silu_fwd_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float s = 1.0f / (1.0f + expf(-v));
    y[i] = v * s;
}

__global__ void k_arl_silu_bwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float s = 1.0f / (1.0f + expf(-v));
    dx[i] = dy[i] * s * (1.0f + v * (1.0f - s));
}

// Working-Thought Gated Delta & State Update:
//   g_z = 0.15 + 0.85 * sigmoid(alpha_z[r])
//   dz_step[i, d] = surv[i] * g_z * (z_core[i, d] - z_prev[i, d])
//   z_new[i, d]   = z_prev[i, d] + dz_step[i, d]
__global__ void k_arl_z_update_fwd_f32(
    const float* __restrict__ z_prev,  // [n_pad, d3]
    const float* __restrict__ z_core,  // [n_pad, d3]
    const float* __restrict__ surv,    // [n_pad]
    const float* __restrict__ alpha_z, // [MAX_LOOPS]
    int r_idx,
    float* __restrict__ z_new,         // [n_pad, d3]
    float* __restrict__ dz_step_out,   // [n_pad, d3]
    int n_pad,
    int d3)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_pad * d3;
    if (tid >= total) return;
    int row = tid / d3;
    float a = alpha_z[r_idx];
    float sig = 1.0f / (1.0f + expf(-a));
    float gz = 0.15f + 0.85f * sig;
    float m = surv[row] * gz;
    float zp = z_prev[tid];
    float dz = m * (z_core[tid] - zp);
    dz_step_out[tid] = dz;
    z_new[tid] = zp + dz;
}

// Backward of `z_new = z_prev + dz_step`, given `dz_new_tot` (gradient on z_new) and `ddz_ext` (`dp` from `p = dz_step + adapter(z_new)`):
//   ddz_tot = dz_new_tot + ddz_ext
//   dz_core = m * ddz_tot
//   dz_bypass = dz_new_tot - m * ddz_tot
__global__ void k_arl_z_update_bwd_f32(
    const float* __restrict__ dz_new_tot, // [n_pad, d3]
    const float* __restrict__ ddz_ext,    // [n_pad, d3]
    const float* __restrict__ z_prev,     // [n_pad, d3]
    const float* __restrict__ z_core,     // [n_pad, d3]
    const float* __restrict__ surv,       // [n_pad]
    const float* __restrict__ alpha_z,    // [MAX_LOOPS]
    int r_idx,
    float* __restrict__ dz_bypass,        // [n_pad, d3]
    float* __restrict__ dz_core,          // [n_pad, d3]
    float* __restrict__ dalpha_z,         // [MAX_LOOPS] atomicAdd
    int n_pad,
    int d3)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int total = n_pad * d3;

    float a = alpha_z[r_idx];
    float sig = 1.0f / (1.0f + expf(-a));
    float gz = 0.15f + 0.85f * sig;
    float dgz_da = 0.85f * sig * (1.0f - sig);

    float local_da = 0.0f;
    if (tid < total) {
        int row = tid / d3;
        float sv = surv[row];
        float m = sv * gz;
        float g_znew = dz_new_tot[tid];
        float g_ddz = g_znew + ddz_ext[tid];
        dz_core[tid] = m * g_ddz;
        dz_bypass[tid] = g_znew - m * g_ddz;
        local_da = g_ddz * sv * (z_core[tid] - z_prev[tid]) * dgz_da;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_da += __shfl_xor_sync(0xffffffffu, local_da, off);
    }
    if (lane == 0 && local_da != 0.0f) {
        atomicAdd(&dalpha_z[r_idx], local_da);
    }
}

// Additive Write-on-Ready Token-Wise Commit Bus (reduces identically to Galois-02 v5 when `c = 1, adapter = 0`!):
//   v_i = inv_sqrt_d * sum_d (w_p[r, d] * p[i, d] + w_delta[r, d] * (z_new[i, d] - y_prev[i, d])) + b_commit[r]
//   sig = sigmoid(v_i),  c = surv[i] * sig
//   y_new[i, d] = y_prev[i, d] + c * p[i, d]
__global__ void k_arl_commit_fwd_f32(
    const float* __restrict__ y_prev,      // [bsz * w_max, d3]
    const float* __restrict__ z_new,       // [bsz * w_max, d3]
    const float* __restrict__ p_in,        // [bsz * w_max, d3] (`dz_step + adapter(z_new)`)
    const float* __restrict__ surv,        // [bsz * w_max]
    const float* __restrict__ w_commit_p,  // [MAX_LOOPS, d3]
    const float* __restrict__ w_commit_d,  // [MAX_LOOPS, d3]
    const float* __restrict__ b_commit,    // [MAX_LOOPS]
    const int32_t* __restrict__ seq_offs,  // [bsz + 1]
    int r_idx,
    float* __restrict__ y_new,             // [bsz * w_max, d3]
    float* __restrict__ c_tilde_out,       // [bsz * w_max]
    int bsz,
    int w_max,
    int d3)
{
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n_pad = bsz * w_max;
    if (row >= n_pad) return;

    int b = row / w_max;
    int t = row % w_max;
    int w_len = seq_offs[b + 1] - seq_offs[b];
    bool valid = (t < w_len);

    const float* yp = y_prev + (size_t)row * d3;
    const float* zn = z_new + (size_t)row * d3;
    const float* pi = p_in + (size_t)row * d3;
    float* yn = y_new + (size_t)row * d3;

    if (!valid) {
        for (int d = lane; d < d3; d += 32) {
            yn[d] = 0.0f;
        }
        if (lane == 0) c_tilde_out[row] = 0.0f;
        return;
    }

    const float* wp = w_commit_p + (size_t)r_idx * d3;
    const float* wd = w_commit_d + (size_t)r_idx * d3;
    float acc = 0.0f;
    for (int d = lane; d < d3; d += 32) {
        acc += wp[d] * pi[d] + wd[d] * (zn[d] - yp[d]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }

    float inv_sd = rsqrtf((float)d3);
    float v = acc * inv_sd + b_commit[r_idx];
    float sig = 1.0f / (1.0f + expf(-v));
    float c = surv[row] * sig;

    if (lane == 0) {
        c_tilde_out[row] = sig;
    }
    for (int d = lane; d < d3; d += 32) {
        yn[d] = yp[d] + c * pi[d];
    }
}

__global__ void k_arl_commit_bwd_f32(
    const float* __restrict__ dy_new,      // [bsz * w_max, d3]
    const float* __restrict__ y_prev,      // [bsz * w_max, d3]
    const float* __restrict__ z_new,       // [bsz * w_max, d3]
    const float* __restrict__ p_in,        // [bsz * w_max, d3]
    const float* __restrict__ surv,        // [bsz * w_max]
    const float* __restrict__ c_tilde_in,  // [bsz * w_max]
    const float* __restrict__ w_commit_p,  // [MAX_LOOPS, d3]
    const float* __restrict__ w_commit_d,  // [MAX_LOOPS, d3]
    const int32_t* __restrict__ seq_offs,  // [bsz + 1]
    int r_idx,
    float* __restrict__ dy_prev,           // [bsz * w_max, d3]
    float* __restrict__ dp_out,            // [bsz * w_max, d3]
    float* __restrict__ dz_from_v,         // [bsz * w_max, d3]
    float* __restrict__ dw_commit_p,       // [MAX_LOOPS, d3] atomicAdd
    float* __restrict__ dw_commit_d,       // [MAX_LOOPS, d3] atomicAdd
    float* __restrict__ db_commit,         // [MAX_LOOPS] atomicAdd
    int bsz,
    int w_max,
    int d3)
{
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n_pad = bsz * w_max;
    if (row >= n_pad) return;

    int b = row / w_max;
    int t = row % w_max;
    int w_len = seq_offs[b + 1] - seq_offs[b];
    bool valid = (t < w_len);

    float* dyp = dy_prev + (size_t)row * d3;
    float* dpi = dp_out + (size_t)row * d3;
    float* dzv = dz_from_v + (size_t)row * d3;

    if (!valid) {
        for (int d = lane; d < d3; d += 32) {
            dyp[d] = 0.0f;
            dpi[d] = 0.0f;
            dzv[d] = 0.0f;
        }
        return;
    }

    const float* dyn = dy_new + (size_t)row * d3;
    const float* yp = y_prev + (size_t)row * d3;
    const float* zn = z_new + (size_t)row * d3;
    const float* pi = p_in + (size_t)row * d3;
    const float* wp = w_commit_p + (size_t)r_idx * d3;
    const float* wd = w_commit_d + (size_t)r_idx * d3;
    float* dwp = dw_commit_p + (size_t)r_idx * d3;
    float* dwd = dw_commit_d + (size_t)r_idx * d3;

    float dc = 0.0f;
    for (int d = lane; d < d3; d += 32) {
        dc += dyn[d] * pi[d];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dc += __shfl_xor_sync(0xffffffffu, dc, off);
    }

    float sv = surv[row];
    float sig = c_tilde_in[row];
    float c = sv * sig;
    float dv = dc * sv * sig * (1.0f - sig);
    float inv_sd = rsqrtf((float)d3);
    float dv_scaled = dv * inv_sd;

    if (lane == 0 && dv != 0.0f) {
        atomicAdd(&db_commit[r_idx], dv);
    }

    for (int d = lane; d < d3; d += 32) {
        float g = dyn[d];
        float pv = pi[d];
        float gap = zn[d] - yp[d];
        float wpd = wp[d];
        float wdd = wd[d];

        dpi[d] = c * g + dv_scaled * wpd;
        dyp[d] = g - dv_scaled * wdd;
        dzv[d] = dv_scaled * wdd;

        if (dv_scaled != 0.0f) {
            atomicAdd(&dwp[d], dv_scaled * pv);
            atomicAdd(&dwd[d], dv_scaled * gap);
        }
    }
}

// Reducible-Loss Router (1 warp per padded token row `row = b * w_max + t`):
// Inputs `z_prev`, `y_prev` are treated as stop_grad (`0` adjoint back into trunk!).
//   rms_z = sqrt(mean(z_prev^2) + 1e-6)
//   rms_gap = sqrt(mean((z_prev - y_prev)^2) + 1e-6)
//   q = (1 / (sqrt(d3) * rms_z)) * sum_d (w_z[r, d] * z_prev[d] + w_gap[r, d] * (z_prev[d] - y_prev[d]))
//       + scale_gap[r] * (rms_gap / rms_z) + bias_route[r]
//   delta_hat = 0.25 * log(1 + exp(4 * q))   (predicted future reducible BPB >= 0)
__global__ void k_arl_router_fwd_f32(
    const float* __restrict__ z_prev,      // [bsz * w_max, d3]
    const float* __restrict__ y_prev,      // [bsz * w_max, d3]
    const float* __restrict__ w_route_z,   // [MAX_LOOPS, d3]
    const float* __restrict__ w_route_gap, // [MAX_LOOPS, d3]
    const float* __restrict__ scale_gap,   // [MAX_LOOPS]
    const float* __restrict__ bias_route,  // [MAX_LOOPS]
    const int32_t* __restrict__ seq_offs,  // [bsz + 1]
    int r_idx,
    float* __restrict__ q_out,             // [bsz * w_max]
    float* __restrict__ delta_hat_out,     // [bsz * w_max]
    int bsz,
    int w_max,
    int d3)
{
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n_pad = bsz * w_max;
    if (row >= n_pad) return;

    int b = row / w_max;
    int t = row % w_max;
    int w_len = seq_offs[b + 1] - seq_offs[b];
    if (t >= w_len) {
        if (lane == 0) {
            q_out[row] = -10.0f;
            delta_hat_out[row] = 0.0f;
        }
        return;
    }

    const float* zp = z_prev + (size_t)row * d3;
    const float* yp = y_prev + (size_t)row * d3;
    const float* wz = w_route_z + (size_t)r_idx * d3;
    const float* wg = w_route_gap + (size_t)r_idx * d3;

    float sq_z = 0.0f;
    float sq_g = 0.0f;
    float dot = 0.0f;
    for (int d = lane; d < d3; d += 32) {
        float zv = zp[d];
        float gv = zv - yp[d];
        sq_z += zv * zv;
        sq_g += gv * gv;
        dot += wz[d] * zv + wg[d] * gv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_z += __shfl_xor_sync(0xffffffffu, sq_z, off);
        sq_g += __shfl_xor_sync(0xffffffffu, sq_g, off);
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }

    if (lane == 0) {
        float inv_d = 1.0f / (float)d3;
        float rms_z = sqrtf(sq_z * inv_d + 1e-6f);
        float rms_g = sqrtf(sq_g * inv_d + 1e-6f);
        float inv_norm = rsqrtf((float)d3) / rms_z;
        float q = dot * inv_norm + scale_gap[r_idx] * (rms_g / rms_z) + bias_route[r_idx];
        q_out[row] = q;
        float bq = 4.0f * q;
        float sp = (bq > 15.0f) ? q : (0.25f * log1pf(expf(bq)));
        delta_hat_out[row] = sp;
    }
}

// Exact Smooth-L1 (Huber, beta = 0.25 BPB) loss + analytical parameter gradient for Reducible-Loss Router:
//   L_route = loss_scale * (1 / n_valid) * sum_{valid row} Huber_{0.25}(delta_hat[row] - target_pad[row])
__global__ void k_arl_router_loss_bwd_f32(
    const float* __restrict__ z_prev,      // [bsz * w_max, d3]
    const float* __restrict__ y_prev,      // [bsz * w_max, d3]
    const float* __restrict__ q_in,        // [bsz * w_max]
    const float* __restrict__ delta_hat,   // [bsz * w_max]
    const float* __restrict__ target_pad,  // [bsz * w_max] (`\Delta^\star >= 0`)
    const int32_t* __restrict__ seq_offs,  // [bsz + 1]
    int r_idx,
    float loss_scale,                      // `beta_route / max(1, n_words)`
    float* __restrict__ dw_route_z,        // [MAX_LOOPS, d3] atomicAdd
    float* __restrict__ dw_route_gap,      // [MAX_LOOPS, d3] atomicAdd
    float* __restrict__ dscale_gap,        // [MAX_LOOPS] atomicAdd
    float* __restrict__ dbias_route,       // [MAX_LOOPS] atomicAdd
    double* __restrict__ loss_accum,       // [1] atomicAdd
    int bsz,
    int w_max,
    int d3)
{
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n_pad = bsz * w_max;
    if (row >= n_pad) return;

    int b = row / w_max;
    int t = row % w_max;
    int w_len = seq_offs[b + 1] - seq_offs[b];
    if (t >= w_len) return;

    const float* zp = z_prev + (size_t)row * d3;
    const float* yp = y_prev + (size_t)row * d3;

    float sq_z = 0.0f;
    float sq_g = 0.0f;
    for (int d = lane; d < d3; d += 32) {
        float zv = zp[d];
        float gv = zv - yp[d];
        sq_z += zv * zv;
        sq_g += gv * gv;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_z += __shfl_xor_sync(0xffffffffu, sq_z, off);
        sq_g += __shfl_xor_sync(0xffffffffu, sq_g, off);
    }

    float inv_d = 1.0f / (float)d3;
    float rms_z = sqrtf(sq_z * inv_d + 1e-6f);
    float rms_g = sqrtf(sq_g * inv_d + 1e-6f);
    float inv_norm = rsqrtf((float)d3) / rms_z;

    float dh = delta_hat[row];
    float tgt = target_pad[row];
    float diff = dh - tgt;
    const float huber_beta = 0.25f;
    float abs_diff = fabsf(diff);
    float loss_i = (abs_diff < huber_beta)
        ? (0.5f * diff * diff / huber_beta)
        : (abs_diff - 0.5f * huber_beta);
    float dloss_ddh = (abs_diff < huber_beta)
        ? (diff / huber_beta)
        : ((diff >= 0.0f) ? 1.0f : -1.0f);

    float q = q_in[row];
    float bq = 4.0f * q;
    float ddh_dq = (bq > 15.0f) ? 1.0f : (1.0f / (1.0f + expf(-bq)));
    float dq = loss_scale * dloss_ddh * ddh_dq;

    if (lane == 0) {
        atomicAdd(loss_accum, (double)(loss_scale * loss_i));
        if (dq != 0.0f) {
            atomicAdd(&dbias_route[r_idx], dq);
            atomicAdd(&dscale_gap[r_idx], dq * (rms_g / rms_z));
        }
    }

    if (dq != 0.0f) {
        float* dwz = dw_route_z + (size_t)r_idx * d3;
        float* dwg = dw_route_gap + (size_t)r_idx * d3;
        float s = dq * inv_norm;
        for (int d = lane; d < d3; d += 32) {
            float zv = zp[d];
            float gv = zv - yp[d];
            atomicAdd(&dwz[d], s * zv);
            atomicAdd(&dwg[d], s * gv);
        }
    }
}
