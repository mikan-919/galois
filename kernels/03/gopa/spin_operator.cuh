#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// GOPA: Spin(4) = SU(2)_L x SU(2)_R Multi-Mode Gauge-Operator Kernels
//   1. Ragged Clause Causal Attention Pooling (2..5 Words -> d2)
//   2. Quaternion-Block Sphere Normalization (H^B -> (S^3_2)^B, radius 2)
//   3. Multi-Hypothesis Spin(4) Gauge-Operator Action + Tangent Innovation
//   4. Soft-Minimum vMF Mixture Energy L_op + Mode Load-Balance Loss L_bal
// =============================================================================

struct GopaQuatD {
    double w, x, y, z;
};

__device__ __forceinline__ GopaQuatD gopa_q_conj(GopaQuatD a) {
    return {a.w, -a.x, -a.y, -a.z};
}

__device__ __forceinline__ GopaQuatD gopa_q_mul(GopaQuatD a, GopaQuatD b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

// Smooth C^inf SU(2) exponential map exp(wx*i + wy*j + wz*k) in IEEE double
// so unit-norm isometry holds to < 1e-7 even under nvcc --use_fast_math.
__device__ __forceinline__ GopaQuatD gopa_q_exp_su2(double wx, double wy, double wz) {
    double phi2 = wx * wx + wy * wy + wz * wz;
    double cs, sinc;
    if (phi2 < 1e-8) {
        cs = 1.0 - 0.5 * phi2 + (1.0 / 24.0) * phi2 * phi2;
        sinc = 1.0 - (1.0 / 6.0) * phi2 + (1.0 / 120.0) * phi2 * phi2;
    } else {
        double phi = sqrt(phi2);
        cs = cos(phi);
        sinc = sin(phi) / phi;
    }
    return {cs, sinc * wx, sinc * wy, sinc * wz};
}

__device__ __forceinline__ void gopa_q_exp_su2_bwd(
    double wx, double wy, double wz, GopaQuatD dg,
    double& dwx, double& dwy, double& dwz)
{
    double phi2 = wx * wx + wy * wy + wz * wz;
    double sinc, dsinc_over_phi;
    if (phi2 < 1e-8) {
        sinc = 1.0 - (1.0 / 6.0) * phi2 + (1.0 / 120.0) * phi2 * phi2;
        dsinc_over_phi = -(1.0 / 3.0) + (1.0 / 30.0) * phi2 - (1.0 / 840.0) * phi2 * phi2;
    } else {
        double phi = sqrt(phi2);
        double sn = sin(phi);
        double cs = cos(phi);
        sinc = sn / phi;
        dsinc_over_phi = (phi * cs - sn) / (phi2 * phi);
    }
    double w_dot_dgv = wx * dg.x + wy * dg.y + wz * dg.z;
    double radial = -sinc * dg.w + dsinc_over_phi * w_dot_dgv;
    dwx = sinc * dg.x + radial * wx;
    dwy = sinc * dg.y + radial * wy;
    dwz = sinc * dg.z + radial * wz;
}

__device__ __forceinline__ double gopa_warp_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int hi = __double2hiint(v);
        int lo = __double2loint(v);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

struct GopaQuatF {
    float w, x, y, z;
};

__device__ __forceinline__ GopaQuatF gopa_q_conj_f(GopaQuatF a) {
    return {a.w, -a.x, -a.y, -a.z};
}

__device__ __forceinline__ GopaQuatF gopa_q_mul_f(GopaQuatF a, GopaQuatF b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

__device__ __forceinline__ GopaQuatF gopa_q_exp_su2_f(float wx, float wy, float wz) {
    float phi2 = wx * wx + wy * wy + wz * wz;
    float cs, sinc;
    if (phi2 < 1e-5f) {
        cs = 1.0f - 0.5f * phi2 + (1.0f / 24.0f) * phi2 * phi2;
        sinc = 1.0f - (1.0f / 6.0f) * phi2 + (1.0f / 120.0f) * phi2 * phi2;
    } else {
        float phi = sqrtf(phi2);
        float sn;
        __sincosf(phi, &sn, &cs);
        sinc = sn / phi;
    }
    return {cs, sinc * wx, sinc * wy, sinc * wz};
}

__device__ __forceinline__ void gopa_q_exp_su2_bwd_f(
    float wx, float wy, float wz, GopaQuatF dg,
    float& dwx, float& dwy, float& dwz)
{
    float phi2 = wx * wx + wy * wy + wz * wz;
    float sinc, dsinc_over_phi;
    if (phi2 < 1e-4f) {
        sinc = 1.0f - (1.0f / 6.0f) * phi2 + (1.0f / 120.0f) * phi2 * phi2;
        dsinc_over_phi = -(1.0f / 3.0f) + (1.0f / 30.0f) * phi2 - (1.0f / 840.0f) * phi2 * phi2;
    } else {
        float phi = sqrtf(phi2);
        float sn, cs;
        __sincosf(phi, &sn, &cs);
        float inv_phi = 1.0f / phi;
        sinc = sn * inv_phi;
        dsinc_over_phi = (phi * cs - sn) * (inv_phi * inv_phi * inv_phi);
    }
    float w_dot_dgv = wx * dg.x + wy * dg.y + wz * dg.z;
    float radial = -sinc * dg.w + dsinc_over_phi * w_dot_dgv;
    dwx = sinc * dg.x + radial * wx;
    dwy = sinc * dg.y + radial * wy;
    dwz = sinc * dg.z + radial * wz;
}

__device__ __forceinline__ float gopa_warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// -----------------------------------------------------------------------------
// 1. Clause Attention Pooling: {w_{M,1} .. w_{M,L_M}} -> p_M in R^{d2}
//    1 warp (32 lanes) per macro-clause M in [0, n_macros).
// -----------------------------------------------------------------------------

__global__ void k_gopa_clause_attn_pool_fwd_f32(
    const float* __restrict__ w_in,            // [n_words, d2]
    const float* __restrict__ q_pool,          // [d2]
    const float* __restrict__ b_slot,          // [5]
    const int32_t* __restrict__ macro_word_offs, // [n_macros + 1]
    const int32_t* __restrict__ word_slot,     // [n_words]
    float* __restrict__ pooled_out,            // [n_macros, d2]
    float* __restrict__ alpha_out,             // [n_words]
    int n_macros,
    int d2)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_macros) return;

    int w0 = macro_word_offs[warp_id];
    int w1 = macro_word_offs[warp_id + 1];
    int len = w1 - w0;
    if (len <= 0) {
        for (int d = lane; d < d2; d += 32) {
            pooled_out[(size_t)warp_id * d2 + d] = 0.0f;
        }
        return;
    }

    double inv_sqrt_d2 = 1.0 / sqrt((double)d2);
    double scores[8];
    double s_max = -1e300;
    for (int j = 0; j < len && j < 8; ++j) {
        int w_idx = w0 + j;
        double part = 0.0;
        for (int d = lane; d < d2; d += 32) {
            part += (double)w_in[(size_t)w_idx * d2 + d] * (double)q_pool[d];
        }
        double dot = gopa_warp_sum_f64(part);
        int sl = word_slot[w_idx];
        if (sl < 0) sl = 0;
        if (sl > 4) sl = 4;
        double sc = dot * inv_sqrt_d2 + (double)b_slot[sl];
        scores[j] = sc;
        if (sc > s_max) s_max = sc;
    }

    double alphas[8];
    double sum_exp = 0.0;
    for (int j = 0; j < len && j < 8; ++j) {
        double ex = exp(scores[j] - s_max);
        alphas[j] = ex;
        sum_exp += ex;
    }
    double inv_sum = 1.0 / fmax(sum_exp, 1e-30);
    for (int j = 0; j < len && j < 8; ++j) {
        alphas[j] *= inv_sum;
        if (lane == 0 && alpha_out != nullptr) {
            alpha_out[w0 + j] = (float)alphas[j];
        }
    }

    for (int d = lane; d < d2; d += 32) {
        double acc = 0.0;
        for (int j = 0; j < len && j < 8; ++j) {
            acc += alphas[j] * (double)w_in[(size_t)(w0 + j) * d2 + d];
        }
        pooled_out[(size_t)warp_id * d2 + d] = (float)acc;
    }
}

__global__ void k_gopa_clause_attn_pool_bwd_f32(
    const float* __restrict__ dpooled,         // [n_macros, d2]
    const float* __restrict__ w_in,            // [n_words, d2]
    const float* __restrict__ q_pool,          // [d2]
    const float* __restrict__ alpha_in,        // [n_words]
    const int32_t* __restrict__ macro_word_offs, // [n_macros + 1]
    const int32_t* __restrict__ word_slot,     // [n_words]
    float* __restrict__ dw_in,                 // [n_words, d2]
    float* __restrict__ dq_pool,               // [d2] atomicAdd
    float* __restrict__ db_slot,               // [5] atomicAdd
    int n_macros,
    int d2)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_macros) return;

    int w0 = macro_word_offs[warp_id];
    int w1 = macro_word_offs[warp_id + 1];
    int len = w1 - w0;
    if (len <= 0) return;

    double inv_sqrt_d2 = 1.0 / sqrt((double)d2);
    double alphas[8];
    double dalphas[8];
    double sum_a_da = 0.0;

    for (int j = 0; j < len && j < 8; ++j) {
        int w_idx = w0 + j;
        double a_j = (double)alpha_in[w_idx];
        alphas[j] = a_j;

        double part = 0.0;
        for (int d = lane; d < d2; d += 32) {
            part += (double)dpooled[(size_t)warp_id * d2 + d] * (double)w_in[(size_t)w_idx * d2 + d];
        }
        double da_j = gopa_warp_sum_f64(part);
        dalphas[j] = da_j;
        sum_a_da += a_j * da_j;
    }

    for (int j = 0; j < len && j < 8; ++j) {
        int w_idx = w0 + j;
        double a_j = alphas[j];
        double ds_j = a_j * (dalphas[j] - sum_a_da);
        if (lane == 0) {
            int sl = word_slot[w_idx];
            if (sl < 0) sl = 0;
            if (sl > 4) sl = 4;
            atomicAdd(&db_slot[sl], (float)ds_j);
        }
        double scale_j = ds_j * inv_sqrt_d2;
        for (int d = lane; d < d2; d += 32) {
            double dp = (double)dpooled[(size_t)warp_id * d2 + d];
            double wv = (double)w_in[(size_t)w_idx * d2 + d];
            double qv = (double)q_pool[d];
            dw_in[(size_t)w_idx * d2 + d] = (float)(a_j * dp + scale_j * qv);
            atomicAdd(&dq_pool[d], (float)(scale_j * wv));
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Quaternion-Block Sphere Normalization: e_{n,b} = 2 u_{n,b} / sqrt(||u||^2 + eps)
// -----------------------------------------------------------------------------

static constexpr double GOPA_SPHERE_EPS = 1e-12;

__global__ void k_gopa_sphere2_norm_fwd_f32(
    const float* __restrict__ u_in,  // [n_blocks_tot * 4]
    float* __restrict__ e_out,       // [n_blocks_tot * 4]
    int n_blocks_tot)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_blocks_tot) return;
    size_t off = (size_t)idx * 4;
    double u0 = (double)u_in[off + 0];
    double u1 = (double)u_in[off + 1];
    double u2 = (double)u_in[off + 2];
    double u3 = (double)u_in[off + 3];
    double r2 = u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3 + GOPA_SPHERE_EPS;
    double scale = 2.0 / sqrt(r2);
    e_out[off + 0] = (float)(scale * u0);
    e_out[off + 1] = (float)(scale * u1);
    e_out[off + 2] = (float)(scale * u2);
    e_out[off + 3] = (float)(scale * u3);
}

__global__ void k_gopa_sphere2_norm_bwd_f32(
    const float* __restrict__ u_in,  // [n_blocks_tot * 4]
    const float* __restrict__ de_in, // [n_blocks_tot * 4]
    float* __restrict__ du_out,      // [n_blocks_tot * 4]
    int n_blocks_tot)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_blocks_tot) return;
    size_t off = (size_t)idx * 4;
    double u0 = (double)u_in[off + 0];
    double u1 = (double)u_in[off + 1];
    double u2 = (double)u_in[off + 2];
    double u3 = (double)u_in[off + 3];
    double g0 = (double)de_in[off + 0];
    double g1 = (double)de_in[off + 1];
    double g2 = (double)de_in[off + 2];
    double g3 = (double)de_in[off + 3];
    double r2 = u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3 + GOPA_SPHERE_EPS;
    double scale = 2.0 / sqrt(r2);
    double dot_over_r2 = (g0 * u0 + g1 * u1 + g2 * u2 + g3 * u3) / r2;
    du_out[off + 0] = (float)(scale * (g0 - dot_over_r2 * u0));
    du_out[off + 1] = (float)(scale * (g1 - dot_over_r2 * u1));
    du_out[off + 2] = (float)(scale * (g2 - dot_over_r2 * u2));
    du_out[off + 3] = (float)(scale * (g3 - dot_over_r2 * u3));
}

__global__ void k_gopa_sphere2_norm_fwd_fast_f32(
    const float* __restrict__ u_in,
    float* __restrict__ e_out,
    int n_blocks_tot)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_blocks_tot) return;
    size_t off = (size_t)idx * 4;
    float u0 = u_in[off + 0], u1 = u_in[off + 1], u2 = u_in[off + 2], u3 = u_in[off + 3];
    float scale = 2.0f * rsqrtf(u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3 + 1e-12f);
    e_out[off + 0] = scale * u0;
    e_out[off + 1] = scale * u1;
    e_out[off + 2] = scale * u2;
    e_out[off + 3] = scale * u3;
}

__global__ void k_gopa_sphere2_norm_bwd_fast_f32(
    const float* __restrict__ u_in,
    const float* __restrict__ de_in,
    float* __restrict__ du_out,
    int n_blocks_tot)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_blocks_tot) return;
    size_t off = (size_t)idx * 4;
    float u0 = u_in[off + 0], u1 = u_in[off + 1], u2 = u_in[off + 2], u3 = u_in[off + 3];
    float g0 = de_in[off + 0], g1 = de_in[off + 1], g2 = de_in[off + 2], g3 = de_in[off + 3];
    float r2 = u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3 + 1e-12f;
    float inv_r = rsqrtf(r2);
    float scale = 2.0f * inv_r;
    float dot_over_r2 = (g0 * u0 + g1 * u1 + g2 * u2 + g3 * u3) * (inv_r * inv_r);
    du_out[off + 0] = scale * (g0 - dot_over_r2 * u0);
    du_out[off + 1] = scale * (g1 - dot_over_r2 * u1);
    du_out[off + 2] = scale * (g2 - dot_over_r2 * u2);
    du_out[off + 3] = scale * (g3 - dot_over_r2 * u3);
}

// -----------------------------------------------------------------------------
// 3. Multi-Mode Spin(4) Gauge-Operator Action:
//    e_tilde_{n,k,b} = exp(w_L) * z_{n,b} * conj(exp(w_R)) + gamma_{k,b} * dv_{n,k,b}
//    e_hat_{n,k,b}   = 2 * e_tilde / sqrt(||e_tilde||^2 + eps)
//
//    1 thread per (n, b) in [0, n_rows * n_blocks), looping over k = 0..k_hyp-1
//    so dz_in[n, b] accumulates deterministically in registers without atomics.
// -----------------------------------------------------------------------------

__global__ void k_gopa_spin4_operator_fwd_f32(
    const float* __restrict__ z_in,     // [n_rows, n_blocks * 4]
    const float* __restrict__ op_raw,   // [n_rows, k_hyp * n_blocks * 10]
    const float* __restrict__ gamma,    // [k_hyp * n_blocks]
    float* __restrict__ e_hat_out,      // [n_rows, k_hyp * n_blocks * 4]
    int n_rows,
    int k_hyp,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_nb = n_rows * n_blocks;
    if (idx >= total_nb) return;

    int n = idx / n_blocks;
    int b = idx % n_blocks;

    size_t z_off = ((size_t)n * n_blocks + b) * 4;
    GopaQuatD z = {
        (double)z_in[z_off + 0],
        (double)z_in[z_off + 1],
        (double)z_in[z_off + 2],
        (double)z_in[z_off + 3]
    };

    for (int k = 0; k < k_hyp; ++k) {
        size_t raw_off = (((size_t)n * k_hyp + k) * n_blocks + b) * 10;
        double wLx = (double)op_raw[raw_off + 0];
        double wLy = (double)op_raw[raw_off + 1];
        double wLz = (double)op_raw[raw_off + 2];
        double wRx = (double)op_raw[raw_off + 3];
        double wRy = (double)op_raw[raw_off + 4];
        double wRz = (double)op_raw[raw_off + 5];
        double dv0 = (double)op_raw[raw_off + 6];
        double dv1 = (double)op_raw[raw_off + 7];
        double dv2 = (double)op_raw[raw_off + 8];
        double dv3 = (double)op_raw[raw_off + 9];

        GopaQuatD uL = gopa_q_exp_su2(wLx, wLy, wLz);
        GopaQuatD uR = gopa_q_exp_su2(wRx, wRy, wRz);
        GopaQuatD m = gopa_q_mul(uL, z);
        GopaQuatD rot = gopa_q_mul(m, gopa_q_conj(uR));

        double gam = (double)gamma[k * n_blocks + b];
        double t0 = rot.w + gam * dv0;
        double t1 = rot.x + gam * dv1;
        double t2 = rot.y + gam * dv2;
        double t3 = rot.z + gam * dv3;

        double r2 = t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3 + GOPA_SPHERE_EPS;
        double sc = 2.0 / sqrt(r2);

        size_t out_off = (((size_t)n * k_hyp + k) * n_blocks + b) * 4;
        e_hat_out[out_off + 0] = (float)(sc * t0);
        e_hat_out[out_off + 1] = (float)(sc * t1);
        e_hat_out[out_off + 2] = (float)(sc * t2);
        e_hat_out[out_off + 3] = (float)(sc * t3);
    }
}

__global__ void k_gopa_spin4_operator_bwd_f32(
    const float* __restrict__ z_in,      // [n_rows, n_blocks * 4]
    const float* __restrict__ op_raw,    // [n_rows, k_hyp * n_blocks * 10]
    const float* __restrict__ gamma,     // [k_hyp * n_blocks]
    const float* __restrict__ de_hat,    // [n_rows, k_hyp * n_blocks * 4]
    float* __restrict__ dz_in,           // [n_rows, n_blocks * 4]
    float* __restrict__ dop_raw,         // [n_rows, k_hyp * n_blocks * 10]
    float* __restrict__ dgamma,          // [k_hyp * n_blocks] atomicAdd
    int n_rows,
    int k_hyp,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_nb = n_rows * n_blocks;
    if (idx >= total_nb) return;

    int n = idx / n_blocks;
    int b = idx % n_blocks;

    size_t z_off = ((size_t)n * n_blocks + b) * 4;
    GopaQuatD z = {
        (double)z_in[z_off + 0],
        (double)z_in[z_off + 1],
        (double)z_in[z_off + 2],
        (double)z_in[z_off + 3]
    };
    GopaQuatD z_conj = gopa_q_conj(z);
    double dz_w = 0.0, dz_x = 0.0, dz_y = 0.0, dz_z = 0.0;

    for (int k = 0; k < k_hyp; ++k) {
        size_t raw_off = (((size_t)n * k_hyp + k) * n_blocks + b) * 10;
        double wLx = (double)op_raw[raw_off + 0];
        double wLy = (double)op_raw[raw_off + 1];
        double wLz = (double)op_raw[raw_off + 2];
        double wRx = (double)op_raw[raw_off + 3];
        double wRy = (double)op_raw[raw_off + 4];
        double wRz = (double)op_raw[raw_off + 5];
        double dv0 = (double)op_raw[raw_off + 6];
        double dv1 = (double)op_raw[raw_off + 7];
        double dv2 = (double)op_raw[raw_off + 8];
        double dv3 = (double)op_raw[raw_off + 9];

        GopaQuatD uL = gopa_q_exp_su2(wLx, wLy, wLz);
        GopaQuatD uR = gopa_q_exp_su2(wRx, wRy, wRz);
        GopaQuatD m = gopa_q_mul(uL, z);
        GopaQuatD rot = gopa_q_mul(m, gopa_q_conj(uR));

        double gam = (double)gamma[k * n_blocks + b];
        double t0 = rot.w + gam * dv0;
        double t1 = rot.x + gam * dv1;
        double t2 = rot.y + gam * dv2;
        double t3 = rot.z + gam * dv3;

        size_t eh_off = (((size_t)n * k_hyp + k) * n_blocks + b) * 4;
        double g0 = (double)de_hat[eh_off + 0];
        double g1 = (double)de_hat[eh_off + 1];
        double g2 = (double)de_hat[eh_off + 2];
        double g3 = (double)de_hat[eh_off + 3];

        double r2 = t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3 + GOPA_SPHERE_EPS;
        double sc = 2.0 / sqrt(r2);
        double dot_over_r2 = (g0 * t0 + g1 * t1 + g2 * t2 + g3 * t3) / r2;

        GopaQuatD dt = {
            sc * (g0 - dot_over_r2 * t0),
            sc * (g1 - dot_over_r2 * t1),
            sc * (g2 - dot_over_r2 * t2),
            sc * (g3 - dot_over_r2 * t3)
        };

        double dgam = dt.w * dv0 + dt.x * dv1 + dt.y * dv2 + dt.z * dv3;
        atomicAdd(&dgamma[k * n_blocks + b], (float)dgam);

        // r = m * conj(uR), m = uL * z
        GopaQuatD dm = gopa_q_mul(dt, uR);
        GopaQuatD duR = gopa_q_conj(gopa_q_mul(gopa_q_conj(m), dt));
        GopaQuatD duL = gopa_q_mul(dm, z_conj);
        GopaQuatD dz_k = gopa_q_mul(gopa_q_conj(uL), dm);

        dz_w += dz_k.w;
        dz_x += dz_k.x;
        dz_y += dz_k.y;
        dz_z += dz_k.z;

        double dwLx, dwLy, dwLz, dwRx, dwRy, dwRz;
        gopa_q_exp_su2_bwd(wLx, wLy, wLz, duL, dwLx, dwLy, dwLz);
        gopa_q_exp_su2_bwd(wRx, wRy, wRz, duR, dwRx, dwRy, dwRz);

        dop_raw[raw_off + 0] = (float)dwLx;
        dop_raw[raw_off + 1] = (float)dwLy;
        dop_raw[raw_off + 2] = (float)dwLz;
        dop_raw[raw_off + 3] = (float)dwRx;
        dop_raw[raw_off + 4] = (float)dwRy;
        dop_raw[raw_off + 5] = (float)dwRz;
        dop_raw[raw_off + 6] = (float)(gam * dt.w);
        dop_raw[raw_off + 7] = (float)(gam * dt.x);
        dop_raw[raw_off + 8] = (float)(gam * dt.y);
        dop_raw[raw_off + 9] = (float)(gam * dt.z);
    }

    dz_in[z_off + 0] = (float)dz_w;
    dz_in[z_off + 1] = (float)dz_x;
    dz_in[z_off + 2] = (float)dz_y;
    dz_in[z_off + 3] = (float)dz_z;
}

__global__ void k_gopa_spin4_operator_fwd_fast_f32(
    const float* __restrict__ z_in,
    const float* __restrict__ op_raw,
    const float* __restrict__ gamma,
    float* __restrict__ e_hat_out,
    int n_rows,
    int k_hyp,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_nb = n_rows * n_blocks;
    if (idx >= total_nb) return;

    int n = idx / n_blocks;
    int b = idx % n_blocks;
    size_t z_off = ((size_t)n * n_blocks + b) * 4;
    GopaQuatF z = { z_in[z_off + 0], z_in[z_off + 1], z_in[z_off + 2], z_in[z_off + 3] };

    for (int k = 0; k < k_hyp; ++k) {
        size_t raw_off = (((size_t)n * k_hyp + k) * n_blocks + b) * 10;
        float wLx = op_raw[raw_off + 0], wLy = op_raw[raw_off + 1], wLz = op_raw[raw_off + 2];
        float wRx = op_raw[raw_off + 3], wRy = op_raw[raw_off + 4], wRz = op_raw[raw_off + 5];
        float dv0 = op_raw[raw_off + 6], dv1 = op_raw[raw_off + 7];
        float dv2 = op_raw[raw_off + 8], dv3 = op_raw[raw_off + 9];

        GopaQuatF uL = gopa_q_exp_su2_f(wLx, wLy, wLz);
        GopaQuatF uR = gopa_q_exp_su2_f(wRx, wRy, wRz);
        GopaQuatF m = gopa_q_mul_f(uL, z);
        GopaQuatF rot = gopa_q_mul_f(m, gopa_q_conj_f(uR));

        float gam = gamma[k * n_blocks + b];
        float t0 = rot.w + gam * dv0;
        float t1 = rot.x + gam * dv1;
        float t2 = rot.y + gam * dv2;
        float t3 = rot.z + gam * dv3;

        float sc = 2.0f * rsqrtf(t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3 + 1e-12f);
        size_t out_off = (((size_t)n * k_hyp + k) * n_blocks + b) * 4;
        e_hat_out[out_off + 0] = sc * t0;
        e_hat_out[out_off + 1] = sc * t1;
        e_hat_out[out_off + 2] = sc * t2;
        e_hat_out[out_off + 3] = sc * t3;
    }
}

__global__ void k_gopa_spin4_operator_bwd_fast_f32(
    const float* __restrict__ z_in,
    const float* __restrict__ op_raw,
    const float* __restrict__ gamma,
    const float* __restrict__ de_hat,
    float* __restrict__ dz_in,
    float* __restrict__ dop_raw,
    float* __restrict__ dgamma,
    int n_rows,
    int k_hyp,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_nb = n_rows * n_blocks;
    if (idx >= total_nb) return;

    int n = idx / n_blocks;
    int b = idx % n_blocks;
    size_t z_off = ((size_t)n * n_blocks + b) * 4;
    GopaQuatF z = { z_in[z_off + 0], z_in[z_off + 1], z_in[z_off + 2], z_in[z_off + 3] };
    GopaQuatF z_conj = gopa_q_conj_f(z);
    float dz_w = 0.0f, dz_x = 0.0f, dz_y = 0.0f, dz_z = 0.0f;

    for (int k = 0; k < k_hyp; ++k) {
        size_t raw_off = (((size_t)n * k_hyp + k) * n_blocks + b) * 10;
        float wLx = op_raw[raw_off + 0], wLy = op_raw[raw_off + 1], wLz = op_raw[raw_off + 2];
        float wRx = op_raw[raw_off + 3], wRy = op_raw[raw_off + 4], wRz = op_raw[raw_off + 5];
        float dv0 = op_raw[raw_off + 6], dv1 = op_raw[raw_off + 7];
        float dv2 = op_raw[raw_off + 8], dv3 = op_raw[raw_off + 9];

        GopaQuatF uL = gopa_q_exp_su2_f(wLx, wLy, wLz);
        GopaQuatF uR = gopa_q_exp_su2_f(wRx, wRy, wRz);
        GopaQuatF m = gopa_q_mul_f(uL, z);
        GopaQuatF rot = gopa_q_mul_f(m, gopa_q_conj_f(uR));

        float gam = gamma[k * n_blocks + b];
        float t0 = rot.w + gam * dv0;
        float t1 = rot.x + gam * dv1;
        float t2 = rot.y + gam * dv2;
        float t3 = rot.z + gam * dv3;

        size_t eh_off = (((size_t)n * k_hyp + k) * n_blocks + b) * 4;
        float g0 = de_hat[eh_off + 0], g1 = de_hat[eh_off + 1];
        float g2 = de_hat[eh_off + 2], g3 = de_hat[eh_off + 3];

        float r2 = t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3 + 1e-12f;
        float inv_r = rsqrtf(r2);
        float sc = 2.0f * inv_r;
        float dot_over_r2 = (g0 * t0 + g1 * t1 + g2 * t2 + g3 * t3) * (inv_r * inv_r);

        GopaQuatF dt = {
            sc * (g0 - dot_over_r2 * t0),
            sc * (g1 - dot_over_r2 * t1),
            sc * (g2 - dot_over_r2 * t2),
            sc * (g3 - dot_over_r2 * t3)
        };

        float dgam = dt.w * dv0 + dt.x * dv1 + dt.y * dv2 + dt.z * dv3;
        atomicAdd(&dgamma[k * n_blocks + b], dgam);

        GopaQuatF dm = gopa_q_mul_f(dt, uR);
        GopaQuatF duR = gopa_q_conj_f(gopa_q_mul_f(gopa_q_conj_f(m), dt));
        GopaQuatF duL = gopa_q_mul_f(dm, z_conj);
        GopaQuatF dz_k = gopa_q_mul_f(gopa_q_conj_f(uL), dm);

        dz_w += dz_k.w; dz_x += dz_k.x; dz_y += dz_k.y; dz_z += dz_k.z;

        float dwLx, dwLy, dwLz, dwRx, dwRy, dwRz;
        gopa_q_exp_su2_bwd_f(wLx, wLy, wLz, duL, dwLx, dwLy, dwLz);
        gopa_q_exp_su2_bwd_f(wRx, wRy, wRz, duR, dwRx, dwRy, dwRz);

        dop_raw[raw_off + 0] = dwLx;
        dop_raw[raw_off + 1] = dwLy;
        dop_raw[raw_off + 2] = dwLz;
        dop_raw[raw_off + 3] = dwRx;
        dop_raw[raw_off + 4] = dwRy;
        dop_raw[raw_off + 5] = dwRz;
        dop_raw[raw_off + 6] = gam * dt.w;
        dop_raw[raw_off + 7] = gam * dt.x;
        dop_raw[raw_off + 8] = gam * dt.y;
        dop_raw[raw_off + 9] = gam * dt.z;
    }

    dz_in[z_off + 0] = dz_w;
    dz_in[z_off + 1] = dz_x;
    dz_in[z_off + 2] = dz_y;
    dz_in[z_off + 3] = dz_z;
}

// -----------------------------------------------------------------------------
// 4. Multi-Mode Soft-Min Energy Loss L_op + Mode Balance Loss L_bal (K_hyp <= 8)
//    Pass 1: Per-row distances d^2_{n,k}, prior pi_{n,k}, posterior r_{n,k},
//            accumulate L_op and batch mean pi_bar[k] in double.
//    Pass 2: Finalize L_bal and emit exact de_hat + dmode_logits.
// -----------------------------------------------------------------------------

__global__ void k_gopa_mixture_pass1_f32(
    const float* __restrict__ e_hat,       // [n_rows, k_hyp, d3]
    const float* __restrict__ e_target,    // [n_rows, d3] (sg)
    const float* __restrict__ mode_logits, // [n_rows, k_hyp]
    const float* __restrict__ valid_mask,  // [n_rows]
    float tau_op,
    float* __restrict__ pi_out,            // [n_rows, k_hyp]
    float* __restrict__ resp_out,          // [n_rows, k_hyp]
    double* __restrict__ d_stats,          // [2 + k_hyp]: [sum_lop, sum_valid, sum_pi[0..k_hyp]]
    int n_rows,
    int k_hyp,
    int d3)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    int n_blocks = d3 >> 2;
    double inv_b = 1.0 / (double)n_blocks;
    double tau = (double)tau_op;

    double logits[8];
    double d2[8];
    double l_max = -1e300;

    for (int k = 0; k < k_hyp && k < 8; ++k) {
        double lv = (double)mode_logits[(size_t)warp_id * k_hyp + k];
        logits[k] = lv;
        if (lv > l_max) l_max = lv;

        double sq_part = 0.0;
        size_t eh_base = ((size_t)warp_id * k_hyp + k) * d3;
        size_t tg_base = (size_t)warp_id * d3;
        for (int d = lane; d < d3; d += 32) {
            double diff = (double)e_hat[eh_base + d] - (double)e_target[tg_base + d];
            sq_part += diff * diff;
        }
        d2[k] = gopa_warp_sum_f64(sq_part) * inv_b;
    }

    double sum_exp_l = 0.0;
    for (int k = 0; k < k_hyp && k < 8; ++k) {
        sum_exp_l += exp(logits[k] - l_max);
    }
    double lse_l = l_max + log(fmax(sum_exp_l, 1e-300));

    double u[8];
    double u_max = -1e300;
    for (int k = 0; k < k_hyp && k < 8; ++k) {
        u[k] = logits[k] - d2[k] / tau;
        if (u[k] > u_max) u_max = u[k];
    }
    double sum_exp_u = 0.0;
    for (int k = 0; k < k_hyp && k < 8; ++k) {
        sum_exp_u += exp(u[k] - u_max);
    }
    double lse_u = u_max + log(fmax(sum_exp_u, 1e-300));

    double l_op_n = (k_hyp == 1) ? d2[0] : (tau * (lse_l - lse_u));
    double vmask = (valid_mask != nullptr) ? (double)valid_mask[warp_id] : 1.0;

    if (lane == 0) {
        for (int k = 0; k < k_hyp && k < 8; ++k) {
            double pi_k = (k_hyp == 1) ? 1.0 : exp(logits[k] - lse_l);
            double r_k = (k_hyp == 1) ? 1.0 : exp(u[k] - lse_u);
            pi_out[(size_t)warp_id * k_hyp + k] = (float)pi_k;
            resp_out[(size_t)warp_id * k_hyp + k] = (float)r_k;
            if (vmask > 0.5) {
                atomicAdd(&d_stats[2 + k], pi_k * vmask);
            }
        }
        if (vmask > 0.5) {
            atomicAdd(&d_stats[0], l_op_n * vmask);
            atomicAdd(&d_stats[1], vmask);
        }
    }
}

__global__ void k_gopa_mixture_pass2_bwd_f32(
    const float* __restrict__ e_hat,       // [n_rows, k_hyp, d3]
    const float* __restrict__ e_target,    // [n_rows, d3]
    const float* __restrict__ pi_in,       // [n_rows, k_hyp]
    const float* __restrict__ resp_in,     // [n_rows, k_hyp]
    const float* __restrict__ valid_mask,  // [n_rows]
    const double* __restrict__ d_stats,    // [2 + k_hyp]
    float tau_op,
    float bal_weight,
    float loss_scale,
    float* __restrict__ de_hat,            // [n_rows, k_hyp, d3]
    float* __restrict__ dmode_logits,      // [n_rows, k_hyp]
    int n_rows,
    int k_hyp,
    int d3)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    double vmask = (valid_mask != nullptr) ? (double)valid_mask[warp_id] : 1.0;
    double n_valid = fmax(d_stats[1], 1.0);
    int n_blocks = d3 >> 2;

    if (vmask <= 0.5) {
        if (lane == 0) {
            for (int k = 0; k < k_hyp; ++k) {
                dmode_logits[(size_t)warp_id * k_hyp + k] = 0.0f;
            }
        }
        for (int k = 0; k < k_hyp; ++k) {
            size_t eh_base = ((size_t)warp_id * k_hyp + k) * d3;
            for (int d = lane; d < d3; d += 32) {
                de_hat[eh_base + d] = 0.0f;
            }
        }
        return;
    }

    double scale_n = ((double)loss_scale * vmask) / n_valid;
    double inv_b = 1.0 / (double)n_blocks;

    for (int k = 0; k < k_hyp && k < 8; ++k) {
        double r_k = (double)resp_in[(size_t)warp_id * k_hyp + k];
        double coeff = scale_n * 2.0 * r_k * inv_b;
        size_t eh_base = ((size_t)warp_id * k_hyp + k) * d3;
        size_t tg_base = (size_t)warp_id * d3;
        for (int d = lane; d < d3; d += 32) {
            double diff = (double)e_hat[eh_base + d] - (double)e_target[tg_base + d];
            de_hat[eh_base + d] = (float)(coeff * diff);
        }
    }

    if (lane == 0) {
        if (k_hyp <= 1) {
            dmode_logits[(size_t)warp_id * k_hyp + 0] = 0.0f;
        } else {
            double g_pi[8];
            double sum_pi_g = 0.0;
            double kd = (double)k_hyp;
            for (int k = 0; k < k_hyp && k < 8; ++k) {
                double pi_bar_k = d_stats[2 + k] / n_valid;
                double kp = kd * pi_bar_k;
                double dbal_dpibar = kd * (log(kp + 1e-12) + kp / (kp + 1e-12));
                double pi_k = (double)pi_in[(size_t)warp_id * k_hyp + k];
                g_pi[k] = (double)loss_scale * (double)bal_weight * (vmask / n_valid) * dbal_dpibar;
                sum_pi_g += pi_k * g_pi[k];
            }
            for (int k = 0; k < k_hyp && k < 8; ++k) {
                double pi_k = (double)pi_in[(size_t)warp_id * k_hyp + k];
                double r_k = (double)resp_in[(size_t)warp_id * k_hyp + k];
                double dl_op = scale_n * (double)tau_op * (pi_k - r_k);
                double dl_bal = pi_k * (g_pi[k] - sum_pi_g);
                dmode_logits[(size_t)warp_id * k_hyp + k] = (float)(dl_op + dl_bal);
            }
        }
    }
}

__global__ void k_gopa_mixture_pass1_fast_f32(
    const float* __restrict__ e_hat,
    const float* __restrict__ e_target,
    const float* __restrict__ mode_logits,
    const float* __restrict__ valid_mask,
    float tau_op,
    float* __restrict__ pi_out,
    float* __restrict__ resp_out,
    double* __restrict__ d_stats,
    int n_rows,
    int k_hyp,
    int d3)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    int n_blocks = d3 >> 2;
    float inv_b = 1.0f / (float)n_blocks;
    float inv_tau = 1.0f / tau_op;

    float logits[8];
    float d2[8];
    float l_max = -1e30f;

    for (int k = 0; k < k_hyp && k < 8; ++k) {
        float lv = mode_logits[(size_t)warp_id * k_hyp + k];
        logits[k] = lv;
        if (lv > l_max) l_max = lv;

        float sq_part = 0.0f;
        size_t eh_base = ((size_t)warp_id * k_hyp + k) * d3;
        size_t tg_base = (size_t)warp_id * d3;
        for (int d = lane; d < d3; d += 32) {
            float diff = e_hat[eh_base + d] - e_target[tg_base + d];
            sq_part += diff * diff;
        }
        d2[k] = gopa_warp_sum_f32(sq_part) * inv_b;
    }

    float sum_exp_l = 0.0f;
    for (int k = 0; k < k_hyp && k < 8; ++k) {
        sum_exp_l += expf(logits[k] - l_max);
    }
    float lse_l = l_max + logf(fmaxf(sum_exp_l, 1e-30f));

    float u[8];
    float u_max = -1e30f;
    for (int k = 0; k < k_hyp && k < 8; ++k) {
        u[k] = logits[k] - d2[k] * inv_tau;
        if (u[k] > u_max) u_max = u[k];
    }
    float sum_exp_u = 0.0f;
    for (int k = 0; k < k_hyp && k < 8; ++k) {
        sum_exp_u += expf(u[k] - u_max);
    }
    float lse_u = u_max + logf(fmaxf(sum_exp_u, 1e-30f));

    float l_op_n = (k_hyp == 1) ? d2[0] : (tau_op * (lse_l - lse_u));
    float vmask = (valid_mask != nullptr) ? valid_mask[warp_id] : 1.0f;

    if (lane == 0) {
        for (int k = 0; k < k_hyp && k < 8; ++k) {
            float pi_k = (k_hyp == 1) ? 1.0f : expf(logits[k] - lse_l);
            float r_k = (k_hyp == 1) ? 1.0f : expf(u[k] - lse_u);
            pi_out[(size_t)warp_id * k_hyp + k] = pi_k;
            resp_out[(size_t)warp_id * k_hyp + k] = r_k;
            if (vmask > 0.5f) {
                atomicAdd(&d_stats[2 + k], (double)(pi_k * vmask));
            }
        }
        if (vmask > 0.5f) {
            atomicAdd(&d_stats[0], (double)(l_op_n * vmask));
            atomicAdd(&d_stats[1], (double)vmask);
        }
    }
}

__global__ void k_gopa_mixture_pass2_bwd_fast_f32(
    const float* __restrict__ e_hat,
    const float* __restrict__ e_target,
    const float* __restrict__ pi_in,
    const float* __restrict__ resp_in,
    const float* __restrict__ valid_mask,
    const double* __restrict__ d_stats,
    float tau_op,
    float bal_weight,
    float loss_scale,
    float* __restrict__ de_hat,
    float* __restrict__ dmode_logits,
    int n_rows,
    int k_hyp,
    int d3)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    float vmask = (valid_mask != nullptr) ? valid_mask[warp_id] : 1.0f;
    float n_valid = fmaxf((float)d_stats[1], 1.0f);
    int n_blocks = d3 >> 2;

    if (vmask <= 0.5f) {
        if (lane == 0) {
            for (int k = 0; k < k_hyp; ++k) {
                dmode_logits[(size_t)warp_id * k_hyp + k] = 0.0f;
            }
        }
        for (int k = 0; k < k_hyp; ++k) {
            size_t eh_base = ((size_t)warp_id * k_hyp + k) * d3;
            for (int d = lane; d < d3; d += 32) {
                de_hat[eh_base + d] = 0.0f;
            }
        }
        return;
    }

    float scale_n = (loss_scale * vmask) / n_valid;
    float inv_b = 1.0f / (float)n_blocks;

    for (int k = 0; k < k_hyp && k < 8; ++k) {
        float r_k = resp_in[(size_t)warp_id * k_hyp + k];
        float coeff = scale_n * 2.0f * r_k * inv_b;
        size_t eh_base = ((size_t)warp_id * k_hyp + k) * d3;
        size_t tg_base = (size_t)warp_id * d3;
        for (int d = lane; d < d3; d += 32) {
            de_hat[eh_base + d] = coeff * (e_hat[eh_base + d] - e_target[tg_base + d]);
        }
    }

    if (lane == 0) {
        if (k_hyp <= 1) {
            dmode_logits[(size_t)warp_id * k_hyp + 0] = 0.0f;
        } else {
            float g_pi[8];
            float sum_pi_g = 0.0f;
            float kd = (float)k_hyp;
            for (int k = 0; k < k_hyp && k < 8; ++k) {
                float pi_bar_k = (float)d_stats[2 + k] / n_valid;
                float kp = kd * pi_bar_k;
                float dbal_dpibar = kd * (logf(kp + 1e-12f) + kp / (kp + 1e-12f));
                float pi_k = pi_in[(size_t)warp_id * k_hyp + k];
                g_pi[k] = loss_scale * bal_weight * (vmask / n_valid) * dbal_dpibar;
                sum_pi_g += pi_k * g_pi[k];
            }
            for (int k = 0; k < k_hyp && k < 8; ++k) {
                float pi_k = pi_in[(size_t)warp_id * k_hyp + k];
                float r_k = resp_in[(size_t)warp_id * k_hyp + k];
                float dl_op = scale_n * tau_op * (pi_k - r_k);
                float dl_bal = pi_k * (g_pi[k] - sum_pi_g);
                dmode_logits[(size_t)warp_id * k_hyp + k] = dl_op + dl_bal;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Zero-Sync GPU Mode Fiber Mixing & Row Mask/Blend Helpers
// -----------------------------------------------------------------------------

__global__ void k_gopa_mode_mix_fwd_f32(
    const float* __restrict__ e_hat,   // [n_rows, k_hyp, d3]
    const float* __restrict__ weights, // [n_rows, k_hyp]
    float* __restrict__ u_mix_out,     // [n_rows, d3]
    int n_rows,
    int k_hyp,
    int d3)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = n_rows * d3;
    if (idx >= tot) return;
    int n = idx / d3;
    int d = idx % d3;
    double acc = 0.0;
    for (int k = 0; k < k_hyp; ++k) {
        double wk = (double)weights[(size_t)n * k_hyp + k];
        acc += wk * (double)e_hat[((size_t)n * k_hyp + k) * d3 + d];
    }
    u_mix_out[idx] = (float)acc;
}

__global__ void k_gopa_mode_mix_bwd_f32(
    const float* __restrict__ du_mix,      // [n_rows, d3]
    const float* __restrict__ e_hat,       // [n_rows, k_hyp, d3]
    const float* __restrict__ weights,     // [n_rows, k_hyp]
    const float* __restrict__ e_target_sg, // [n_rows, d3] or nullptr
    int is_posterior,
    float tau_op,
    float* __restrict__ de_hat_inout,      // [n_rows, k_hyp, d3]
    float* __restrict__ dlogits_inout,     // [n_rows, k_hyp]
    int n_rows,
    int k_hyp,
    int d3)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    if (k_hyp <= 1) {
        size_t base = (size_t)warp_id * d3;
        for (int d = lane; d < d3; d += 32) {
            de_hat_inout[base + d] += du_mix[base + d];
        }
        return;
    }

    double wk_arr[8];
    double dw_arr[8];
    double sum_w_dw = 0.0;
    size_t du_base = (size_t)warp_id * d3;

    for (int k = 0; k < k_hyp && k < 8; ++k) {
        double wk = (double)weights[(size_t)warp_id * k_hyp + k];
        wk_arr[k] = wk;
        size_t eh_base = ((size_t)warp_id * k_hyp + k) * d3;
        double dot_part = 0.0;
        for (int d = lane; d < d3; d += 32) {
            double g = (double)du_mix[du_base + d];
            de_hat_inout[eh_base + d] += (float)(wk * g);
            dot_part += g * (double)e_hat[eh_base + d];
        }
        double dot = gopa_warp_sum_f64(dot_part);
        dw_arr[k] = dot;
        sum_w_dw += wk * dot;
    }

    double inv_tau_b = 1.0 / ((double)tau_op * (double)(d3 >> 2));
    for (int k = 0; k < k_hyp && k < 8; ++k) {
        double du_k = wk_arr[k] * (dw_arr[k] - sum_w_dw);
        if (lane == 0) {
            dlogits_inout[(size_t)warp_id * k_hyp + k] += (float)du_k;
        }
        if (is_posterior && e_target_sg != nullptr) {
            double coeff = -2.0 * du_k * inv_tau_b;
            size_t eh_base = ((size_t)warp_id * k_hyp + k) * d3;
            for (int d = lane; d < d3; d += 32) {
                double diff = (double)e_hat[eh_base + d] - (double)e_target_sg[du_base + d];
                de_hat_inout[eh_base + d] += (float)(coeff * diff);
            }
        }
    }
}

__global__ void k_gopa_mode_mix_fwd_fast_f32(
    const float* __restrict__ e_hat,
    const float* __restrict__ weights,
    float* __restrict__ u_mix_out,
    int n_rows,
    int k_hyp,
    int d3)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = n_rows * d3;
    if (idx >= tot) return;
    int n = idx / d3;
    int d = idx % d3;
    float acc = 0.0f;
    for (int k = 0; k < k_hyp; ++k) {
        acc += weights[(size_t)n * k_hyp + k] * e_hat[((size_t)n * k_hyp + k) * d3 + d];
    }
    u_mix_out[idx] = acc;
}

__global__ void k_gopa_mode_mix_bwd_fast_f32(
    const float* __restrict__ du_mix,
    const float* __restrict__ e_hat,
    const float* __restrict__ weights,
    const float* __restrict__ e_target_sg,
    int is_posterior,
    float tau_op,
    float* __restrict__ de_hat_inout,
    float* __restrict__ dlogits_inout,
    int n_rows,
    int k_hyp,
    int d3)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    if (k_hyp <= 1) {
        size_t base = (size_t)warp_id * d3;
        for (int d = lane; d < d3; d += 32) {
            de_hat_inout[base + d] += du_mix[base + d];
        }
        return;
    }

    float wk_arr[8];
    float dw_arr[8];
    float sum_w_dw = 0.0f;
    size_t du_base = (size_t)warp_id * d3;

    for (int k = 0; k < k_hyp && k < 8; ++k) {
        float wk = weights[(size_t)warp_id * k_hyp + k];
        wk_arr[k] = wk;
        size_t eh_base = ((size_t)warp_id * k_hyp + k) * d3;
        float dot_part = 0.0f;
        for (int d = lane; d < d3; d += 32) {
            float g = du_mix[du_base + d];
            de_hat_inout[eh_base + d] += wk * g;
            dot_part += g * e_hat[eh_base + d];
        }
        float dot = gopa_warp_sum_f32(dot_part);
        dw_arr[k] = dot;
        sum_w_dw += wk * dot;
    }

    float inv_tau_b = 1.0f / (tau_op * (float)(d3 >> 2));
    for (int k = 0; k < k_hyp && k < 8; ++k) {
        float du_k = wk_arr[k] * (dw_arr[k] - sum_w_dw);
        if (lane == 0) {
            dlogits_inout[(size_t)warp_id * k_hyp + k] += du_k;
        }
        if (is_posterior && e_target_sg != nullptr) {
            float coeff = -2.0f * du_k * inv_tau_b;
            size_t eh_base = ((size_t)warp_id * k_hyp + k) * d3;
            for (int d = lane; d < d3; d += 32) {
                de_hat_inout[eh_base + d] += coeff * (e_hat[eh_base + d] - e_target_sg[du_base + d]);
            }
        }
    }
}

__global__ void k_gopa_scale_rows_f32(
    const float* __restrict__ x_in,
    const float* __restrict__ row_scales,
    float* __restrict__ y_out,
    int n_rows,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = n_rows * dim;
    if (idx >= tot) return;
    int r = idx / dim;
    y_out[idx] = x_in[idx] * row_scales[r];
}

__global__ void k_gopa_blend_rows_f32(
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ choose_b, // [n_rows]: 1.0 -> b_in, 0.0 -> a_in
    float* __restrict__ y_out,
    int n_rows,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = n_rows * dim;
    if (idx >= tot) return;
    int r = idx / dim;
    float wb = choose_b[r];
    y_out[idx] = (1.0f - wb) * a_in[idx] + wb * b_in[idx];
}

// -----------------------------------------------------------------------------
// 6. GOPA v0.2: Discrete Straight-Through 1-Hot Mode Commitment &
//    Contrastive Transition-Consistency Verifier InfoNCE Kernel
// -----------------------------------------------------------------------------

__global__ void k_gopa_mode_st1hot_fwd_f32(
    const float* __restrict__ e_hat,   // [n_rows, k_hyp, d3]
    const float* __restrict__ weights, // [n_rows, k_hyp]
    float* __restrict__ z_hard_out,    // [n_rows, d3]
    int n_rows,
    int k_hyp,
    int d3)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = n_rows * d3;
    if (idx >= tot) return;
    int n = idx / d3;
    int d = idx % d3;

    int best_k = 0;
    float best_w = weights[(size_t)n * k_hyp];
    for (int k = 1; k < k_hyp; ++k) {
        float wk = weights[(size_t)n * k_hyp + k];
        if (wk > best_w) {
            best_w = wk;
            best_k = k;
        }
    }
    z_hard_out[idx] = e_hat[((size_t)n * k_hyp + best_k) * d3 + d];
}

__device__ __forceinline__ double gopa_warp_max_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int hi = __double2hiint(v);
        int lo = __double2loint(v);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        double other = __hiloint2double(hi, lo);
        if (other > v) v = other;
    }
    return v;
}

__global__ void k_gopa_verifier_infonce_pass1_f32(
    const float* __restrict__ gram,       // [n_rows, n_rows] (<q_ver[m], e_sg[n]>)
    const float* __restrict__ valid_mask, // [n_rows] or nullptr
    double inv_tau_d3,
    double* __restrict__ d_stats,         // [2]: [sum_loss, sum_valid]
    int n_rows)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    double local_max = -1e300;
    size_t row_off = (size_t)warp_id * n_rows;
    for (int j = lane; j < n_rows; j += 32) {
        double s = (double)gram[row_off + j] * inv_tau_d3;
        if (s > local_max) local_max = s;
    }
    double s_max = gopa_warp_max_f64(local_max);

    double local_sum = 0.0;
    for (int j = lane; j < n_rows; j += 32) {
        double s = (double)gram[row_off + j] * inv_tau_d3;
        local_sum += exp(s - s_max);
    }
    double sum_exp = gopa_warp_sum_f64(local_sum);
    double lse = s_max + log(fmax(sum_exp, 1e-300));
    double s_pos = (double)gram[row_off + warp_id] * inv_tau_d3;
    double vmask = (valid_mask != nullptr) ? (double)valid_mask[warp_id] : 1.0;

    if (lane == 0) {
        atomicAdd(&d_stats[0], vmask * (lse - s_pos));
        atomicAdd(&d_stats[1], vmask);
    }
}

__global__ void k_gopa_verifier_infonce_pass2_f32(
    const float* __restrict__ gram,       // [n_rows, n_rows]
    const float* __restrict__ valid_mask, // [n_rows] or nullptr
    const double* __restrict__ d_stats,   // [2]: [sum_loss, sum_valid]
    double inv_tau_d3,
    double loss_scale,
    float* __restrict__ dgram_out,        // [n_rows, n_rows]
    int n_rows)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    double n_valid = fmax(d_stats[1], 1.0);
    double vmask = (valid_mask != nullptr) ? (double)valid_mask[warp_id] : 1.0;
    double coeff = (loss_scale * vmask / n_valid) * inv_tau_d3;

    double local_max = -1e300;
    size_t row_off = (size_t)warp_id * n_rows;
    for (int j = lane; j < n_rows; j += 32) {
        double s = (double)gram[row_off + j] * inv_tau_d3;
        if (s > local_max) local_max = s;
    }
    double s_max = gopa_warp_max_f64(local_max);

    double local_sum = 0.0;
    for (int j = lane; j < n_rows; j += 32) {
        double s = (double)gram[row_off + j] * inv_tau_d3;
        local_sum += exp(s - s_max);
    }
    double sum_exp = gopa_warp_sum_f64(local_sum);
    double lse = s_max + log(fmax(sum_exp, 1e-300));

    for (int j = lane; j < n_rows; j += 32) {
        double s = (double)gram[row_off + j] * inv_tau_d3;
        double p = exp(s - lse);
        double target = (j == warp_id) ? 1.0 : 0.0;
        dgram_out[row_off + j] = (float)(coeff * (p - target));
    }
}
