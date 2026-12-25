#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// Bi-UICE:
//   1. Confidence-Damped Spin(4) Geodesic Update (Section 3.3, Eq. 5-6) + BCE Loss L_conf
//   2. Read-Only Past Shared-Bank Query & Post-Convergence Block Causal Commit (Section 2.1, Invariant II)
//   3. Clause-Boundary-Reset Surface Decoder Helpers (Section 2.1, Invariant I)
// =============================================================================

static constexpr double BIUICE_SPHERE_EPS = 1e-12;

struct BiQuatD {
    double w, x, y, z;
};

__device__ __forceinline__ BiQuatD bi_q_conj(BiQuatD a) {
    return {a.w, -a.x, -a.y, -a.z};
}

__device__ __forceinline__ BiQuatD bi_q_mul(BiQuatD a, BiQuatD b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

__device__ __forceinline__ BiQuatD bi_q_exp_su2(double wx, double wy, double wz) {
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

__device__ __forceinline__ void bi_q_exp_su2_bwd(
    double wx, double wy, double wz, BiQuatD dg,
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

__device__ __forceinline__ double bi_warp_sum_f64(double v) {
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

// -----------------------------------------------------------------------------
// 1. Confidence-Damped Spin(4) Geodesic Update (Eq. 5-6):
//    Given z_prev [n_rows, B*4], c_prev [n_rows] in [0, 1] (with c_prev = 1 for clamped anchors!),
//    op_raw [n_rows, B*10] = (w_L[3], w_R[3], dv[4]), and step innovation scale eta_s [B]:
//      damp_m = 1 - c_prev[m]
//      w_tilde_L = damp_m * w_L,   w_tilde_R = damp_m * w_R
//      z_tilde = exp(w_tilde_L) * z_prev * conj(exp(w_tilde_R)) + damp_m * eta_b * dv
//      z_next  = 2 * z_tilde / sqrt(||z_tilde||^2 + eps)
//
//    Notice: when c_prev[m] == 1.0 (clamped anchor or locked slot), damp_m == 0 =>
//    exp(0) * z_prev * conj(exp(0)) + 0 == z_prev (radius 2), so z_next == z_prev identically!
// -----------------------------------------------------------------------------

__global__ void k_biuice_damped_spin4_fwd_f32(
    const float* __restrict__ z_prev,   // [n_rows, n_blocks * 4]
    const float* __restrict__ c_prev,   // [n_rows] in [0, 1]
    const float* __restrict__ op_raw,   // [n_rows, n_blocks * 10]
    const float* __restrict__ eta_vec,  // [n_blocks]
    float* __restrict__ z_next_out,     // [n_rows, n_blocks * 4]
    int n_rows,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * n_blocks;
    if (idx >= total) return;

    int n = idx / n_blocks;
    int b = idx % n_blocks;

    double damp = 1.0 - (double)c_prev[n];
    if (damp < 0.0) damp = 0.0;
    if (damp > 1.0) damp = 1.0;

    size_t z_off = ((size_t)n * n_blocks + b) * 4;
    BiQuatD z = {
        (double)z_prev[z_off + 0],
        (double)z_prev[z_off + 1],
        (double)z_prev[z_off + 2],
        (double)z_prev[z_off + 3]
    };

    size_t raw_off = ((size_t)n * n_blocks + b) * 10;
    double wLx = damp * (double)op_raw[raw_off + 0];
    double wLy = damp * (double)op_raw[raw_off + 1];
    double wLz = damp * (double)op_raw[raw_off + 2];
    double wRx = damp * (double)op_raw[raw_off + 3];
    double wRy = damp * (double)op_raw[raw_off + 4];
    double wRz = damp * (double)op_raw[raw_off + 5];
    double dv0 = (double)op_raw[raw_off + 6];
    double dv1 = (double)op_raw[raw_off + 7];
    double dv2 = (double)op_raw[raw_off + 8];
    double dv3 = (double)op_raw[raw_off + 9];

    BiQuatD uL = bi_q_exp_su2(wLx, wLy, wLz);
    BiQuatD uR = bi_q_exp_su2(wRx, wRy, wRz);
    BiQuatD m = bi_q_mul(uL, z);
    BiQuatD rot = bi_q_mul(m, bi_q_conj(uR));

    double eta = damp * (double)eta_vec[b];
    double t0 = rot.w + eta * dv0;
    double t1 = rot.x + eta * dv1;
    double t2 = rot.y + eta * dv2;
    double t3 = rot.z + eta * dv3;

    double r2 = t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3 + BIUICE_SPHERE_EPS;
    double sc = 2.0 / sqrt(r2);

    z_next_out[z_off + 0] = (float)(sc * t0);
    z_next_out[z_off + 1] = (float)(sc * t1);
    z_next_out[z_off + 2] = (float)(sc * t2);
    z_next_out[z_off + 3] = (float)(sc * t3);
}

__global__ void k_biuice_damped_spin4_bwd_f32(
    const float* __restrict__ z_prev,
    const float* __restrict__ c_prev,
    const float* __restrict__ op_raw,
    const float* __restrict__ eta_vec,
    const float* __restrict__ dz_next,
    float* __restrict__ dz_prev_out,    // [n_rows, n_blocks * 4]
    float* __restrict__ dc_prev_out,    // [n_rows] atomicAdd
    float* __restrict__ dop_raw_out,    // [n_rows, n_blocks * 10]
    float* __restrict__ deta_vec_out,   // [n_blocks] atomicAdd
    int n_rows,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * n_blocks;
    if (idx >= total) return;

    int n = idx / n_blocks;
    int b = idx % n_blocks;

    double c_val = (double)c_prev[n];
    bool clamped = (c_val <= 0.0 || c_val >= 1.0);
    double damp = 1.0 - c_val;
    if (damp < 0.0) damp = 0.0;
    if (damp > 1.0) damp = 1.0;

    size_t z_off = ((size_t)n * n_blocks + b) * 4;
    BiQuatD z = {
        (double)z_prev[z_off + 0],
        (double)z_prev[z_off + 1],
        (double)z_prev[z_off + 2],
        (double)z_prev[z_off + 3]
    };

    size_t raw_off = ((size_t)n * n_blocks + b) * 10;
    double rawLx = (double)op_raw[raw_off + 0];
    double rawLy = (double)op_raw[raw_off + 1];
    double rawLz = (double)op_raw[raw_off + 2];
    double rawRx = (double)op_raw[raw_off + 3];
    double rawRy = (double)op_raw[raw_off + 4];
    double rawRz = (double)op_raw[raw_off + 5];
    double dv0 = (double)op_raw[raw_off + 6];
    double dv1 = (double)op_raw[raw_off + 7];
    double dv2 = (double)op_raw[raw_off + 8];
    double dv3 = (double)op_raw[raw_off + 9];

    double wLx = damp * rawLx;
    double wLy = damp * rawLy;
    double wLz = damp * rawLz;
    double wRx = damp * rawRx;
    double wRy = damp * rawRy;
    double wRz = damp * rawRz;

    BiQuatD uL = bi_q_exp_su2(wLx, wLy, wLz);
    BiQuatD uR = bi_q_exp_su2(wRx, wRy, wRz);
    BiQuatD m = bi_q_mul(uL, z);
    BiQuatD rot = bi_q_mul(m, bi_q_conj(uR));

    double eta_b = (double)eta_vec[b];
    double eta = damp * eta_b;
    double t0 = rot.w + eta * dv0;
    double t1 = rot.x + eta * dv1;
    double t2 = rot.y + eta * dv2;
    double t3 = rot.z + eta * dv3;

    double g0 = (double)dz_next[z_off + 0];
    double g1 = (double)dz_next[z_off + 1];
    double g2 = (double)dz_next[z_off + 2];
    double g3 = (double)dz_next[z_off + 3];

    double r2 = t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3 + BIUICE_SPHERE_EPS;
    double sc = 2.0 / sqrt(r2);
    double dot_over_r2 = (g0 * t0 + g1 * t1 + g2 * t2 + g3 * t3) / r2;

    BiQuatD dt = {
        sc * (g0 - dot_over_r2 * t0),
        sc * (g1 - dot_over_r2 * t1),
        sc * (g2 - dot_over_r2 * t2),
        sc * (g3 - dot_over_r2 * t3)
    };

    double dt_dot_dv = dt.w * dv0 + dt.x * dv1 + dt.y * dv2 + dt.z * dv3;
    if (deta_vec_out != nullptr) {
        atomicAdd(&deta_vec_out[b], (float)(damp * dt_dot_dv));
    }

    BiQuatD dm = bi_q_mul(dt, uR);
    BiQuatD duR = bi_q_conj(bi_q_mul(bi_q_conj(m), dt));
    BiQuatD duL = bi_q_mul(dm, bi_q_conj(z));
    BiQuatD dz = bi_q_mul(bi_q_conj(uL), dm);

    dz_prev_out[z_off + 0] = (float)dz.w;
    dz_prev_out[z_off + 1] = (float)dz.x;
    dz_prev_out[z_off + 2] = (float)dz.y;
    dz_prev_out[z_off + 3] = (float)dz.z;

    double dwLx, dwLy, dwLz, dwRx, dwRy, dwRz;
    bi_q_exp_su2_bwd(wLx, wLy, wLz, duL, dwLx, dwLy, dwLz);
    bi_q_exp_su2_bwd(wRx, wRy, wRz, duR, dwRx, dwRy, dwRz);

    dop_raw_out[raw_off + 0] = (float)(damp * dwLx);
    dop_raw_out[raw_off + 1] = (float)(damp * dwLy);
    dop_raw_out[raw_off + 2] = (float)(damp * dwLz);
    dop_raw_out[raw_off + 3] = (float)(damp * dwRx);
    dop_raw_out[raw_off + 4] = (float)(damp * dwRy);
    dop_raw_out[raw_off + 5] = (float)(damp * dwRz);
    dop_raw_out[raw_off + 6] = (float)(eta * dt.w);
    dop_raw_out[raw_off + 7] = (float)(eta * dt.x);
    dop_raw_out[raw_off + 8] = (float)(eta * dt.y);
    dop_raw_out[raw_off + 9] = (float)(eta * dt.z);

    if (dc_prev_out != nullptr && !clamped) {
        double ddamp = dwLx * rawLx + dwLy * rawLy + dwLz * rawLz
                     + dwRx * rawRx + dwRy * rawRy + dwRz * rawRz
                     + eta_b * dt_dot_dv;
        atomicAdd(&dc_prev_out[n], (float)(-ddamp));
    }
}

struct BiQuatF {
    float w, x, y, z;
};

__device__ __forceinline__ BiQuatF bi_q_conj_f(BiQuatF a) {
    return {a.w, -a.x, -a.y, -a.z};
}

__device__ __forceinline__ BiQuatF bi_q_mul_f(BiQuatF a, BiQuatF b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

__device__ __forceinline__ BiQuatF bi_q_exp_su2_f(float wx, float wy, float wz) {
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

__device__ __forceinline__ void bi_q_exp_su2_bwd_f(
    float wx, float wy, float wz, BiQuatF dg,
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

__global__ void k_biuice_damped_spin4_fwd_fast_f32(
    const float* __restrict__ z_prev,
    const float* __restrict__ c_prev,
    const float* __restrict__ op_raw,
    const float* __restrict__ eta_vec,
    float* __restrict__ z_next_out,
    int n_rows,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * n_blocks;
    if (idx >= total) return;

    int n = idx / n_blocks;
    int b = idx % n_blocks;

    float damp = fminf(fmaxf(1.0f - c_prev[n], 0.0f), 1.0f);
    size_t z_off = ((size_t)n * n_blocks + b) * 4;
    BiQuatF z = { z_prev[z_off + 0], z_prev[z_off + 1], z_prev[z_off + 2], z_prev[z_off + 3] };

    size_t raw_off = ((size_t)n * n_blocks + b) * 10;
    float wLx = damp * op_raw[raw_off + 0], wLy = damp * op_raw[raw_off + 1], wLz = damp * op_raw[raw_off + 2];
    float wRx = damp * op_raw[raw_off + 3], wRy = damp * op_raw[raw_off + 4], wRz = damp * op_raw[raw_off + 5];
    float dv0 = op_raw[raw_off + 6], dv1 = op_raw[raw_off + 7];
    float dv2 = op_raw[raw_off + 8], dv3 = op_raw[raw_off + 9];

    BiQuatF uL = bi_q_exp_su2_f(wLx, wLy, wLz);
    BiQuatF uR = bi_q_exp_su2_f(wRx, wRy, wRz);
    BiQuatF m = bi_q_mul_f(uL, z);
    BiQuatF rot = bi_q_mul_f(m, bi_q_conj_f(uR));

    float eta = damp * eta_vec[b];
    float t0 = rot.w + eta * dv0;
    float t1 = rot.x + eta * dv1;
    float t2 = rot.y + eta * dv2;
    float t3 = rot.z + eta * dv3;

    float sc = 2.0f * rsqrtf(t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3 + 1e-12f);
    z_next_out[z_off + 0] = sc * t0;
    z_next_out[z_off + 1] = sc * t1;
    z_next_out[z_off + 2] = sc * t2;
    z_next_out[z_off + 3] = sc * t3;
}

__global__ void k_biuice_damped_spin4_bwd_fast_f32(
    const float* __restrict__ z_prev,
    const float* __restrict__ c_prev,
    const float* __restrict__ op_raw,
    const float* __restrict__ eta_vec,
    const float* __restrict__ dz_next,
    float* __restrict__ dz_prev_out,
    float* __restrict__ dc_prev_out,
    float* __restrict__ dop_raw_out,
    float* __restrict__ deta_vec_out,
    int n_rows,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * n_blocks;
    if (idx >= total) return;

    int n = idx / n_blocks;
    int b = idx % n_blocks;

    float c_val = c_prev[n];
    bool clamped = (c_val <= 0.0f || c_val >= 1.0f);
    float damp = fminf(fmaxf(1.0f - c_val, 0.0f), 1.0f);

    size_t z_off = ((size_t)n * n_blocks + b) * 4;
    BiQuatF z = { z_prev[z_off + 0], z_prev[z_off + 1], z_prev[z_off + 2], z_prev[z_off + 3] };

    size_t raw_off = ((size_t)n * n_blocks + b) * 10;
    float rawLx = op_raw[raw_off + 0], rawLy = op_raw[raw_off + 1], rawLz = op_raw[raw_off + 2];
    float rawRx = op_raw[raw_off + 3], rawRy = op_raw[raw_off + 4], rawRz = op_raw[raw_off + 5];
    float dv0 = op_raw[raw_off + 6], dv1 = op_raw[raw_off + 7];
    float dv2 = op_raw[raw_off + 8], dv3 = op_raw[raw_off + 9];

    float wLx = damp * rawLx, wLy = damp * rawLy, wLz = damp * rawLz;
    float wRx = damp * rawRx, wRy = damp * rawRy, wRz = damp * rawRz;

    BiQuatF uL = bi_q_exp_su2_f(wLx, wLy, wLz);
    BiQuatF uR = bi_q_exp_su2_f(wRx, wRy, wRz);
    BiQuatF m = bi_q_mul_f(uL, z);
    BiQuatF rot = bi_q_mul_f(m, bi_q_conj_f(uR));

    float eta_b = eta_vec[b];
    float eta = damp * eta_b;
    float t0 = rot.w + eta * dv0;
    float t1 = rot.x + eta * dv1;
    float t2 = rot.y + eta * dv2;
    float t3 = rot.z + eta * dv3;

    float g0 = dz_next[z_off + 0], g1 = dz_next[z_off + 1];
    float g2 = dz_next[z_off + 2], g3 = dz_next[z_off + 3];

    float r2 = t0 * t0 + t1 * t1 + t2 * t2 + t3 * t3 + 1e-12f;
    float inv_r = rsqrtf(r2);
    float sc = 2.0f * inv_r;
    float dot_over_r2 = (g0 * t0 + g1 * t1 + g2 * t2 + g3 * t3) * (inv_r * inv_r);

    BiQuatF dt = {
        sc * (g0 - dot_over_r2 * t0),
        sc * (g1 - dot_over_r2 * t1),
        sc * (g2 - dot_over_r2 * t2),
        sc * (g3 - dot_over_r2 * t3)
    };

    float dt_dot_dv = dt.w * dv0 + dt.x * dv1 + dt.y * dv2 + dt.z * dv3;
    if (deta_vec_out != nullptr) {
        atomicAdd(&deta_vec_out[b], damp * dt_dot_dv);
    }

    BiQuatF dm = bi_q_mul_f(dt, uR);
    BiQuatF duR = bi_q_conj_f(bi_q_mul_f(bi_q_conj_f(m), dt));
    BiQuatF duL = bi_q_mul_f(dm, bi_q_conj_f(z));
    BiQuatF dz = bi_q_mul_f(bi_q_conj_f(uL), dm);

    dz_prev_out[z_off + 0] = dz.w;
    dz_prev_out[z_off + 1] = dz.x;
    dz_prev_out[z_off + 2] = dz.y;
    dz_prev_out[z_off + 3] = dz.z;

    float dwLx, dwLy, dwLz, dwRx, dwRy, dwRz;
    bi_q_exp_su2_bwd_f(wLx, wLy, wLz, duL, dwLx, dwLy, dwLz);
    bi_q_exp_su2_bwd_f(wRx, wRy, wRz, duR, dwRx, dwRy, dwRz);

    dop_raw_out[raw_off + 0] = damp * dwLx;
    dop_raw_out[raw_off + 1] = damp * dwLy;
    dop_raw_out[raw_off + 2] = damp * dwLz;
    dop_raw_out[raw_off + 3] = damp * dwRx;
    dop_raw_out[raw_off + 4] = damp * dwRy;
    dop_raw_out[raw_off + 5] = damp * dwRz;
    dop_raw_out[raw_off + 6] = eta * dt.w;
    dop_raw_out[raw_off + 7] = eta * dt.x;
    dop_raw_out[raw_off + 8] = eta * dt.y;
    dop_raw_out[raw_off + 9] = eta * dt.z;

    if (dc_prev_out != nullptr && !clamped) {
        float ddamp = dwLx * rawLx + dwLy * rawLy + dwLz * rawLz
                    + dwRx * rawRx + dwRy * rawRy + dwRz * rawRz
                    + eta_b * dt_dot_dv;
        atomicAdd(&dc_prev_out[n], -ddamp);
    }
}

// -----------------------------------------------------------------------------
// 2. Confidence Binary Cross-Entropy Loss L_conf (Section 4.1):
//    Target y_m = 1 if d_H(z_pred_m, sg(e_m))^2 < delta_ok else 0
//    (where d_H^2 = (1 / B) sum_{d=0}^{d3-1} (z_pred[d] - e_true[d])^2).
//    L_conf = mean_{m: mask_m > 0} BCE_with_logits(conf_logit_m, y_m).
// -----------------------------------------------------------------------------

__global__ void k_biuice_conf_bce_fwd_bwd_f32(
    const float* __restrict__ z_pred_sg,   // [n_rows, d3]
    const float* __restrict__ e_target_sg, // [n_rows, d3]
    const float* __restrict__ conf_logits, // [n_rows]
    const float* __restrict__ valid_mask,  // [n_rows] or nullptr
    float delta_ok,
    float loss_scale,
    int compute_grad,
    float* __restrict__ conf_prob_out,     // [n_rows]
    float* __restrict__ dconf_logits_out,  // [n_rows] or nullptr
    double* __restrict__ d_stats,          // [2]: [sum_loss, sum_valid]
    int n_rows,
    int d3)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    int n_blocks = d3 >> 2;
    double inv_b = 1.0 / (double)n_blocks;
    double sq = 0.0;
    size_t base = (size_t)warp_id * d3;
    for (int d = lane; d < d3; d += 32) {
        double diff = (double)z_pred_sg[base + d] - (double)e_target_sg[base + d];
        sq += diff * diff;
    }
    double d2 = bi_warp_sum_f64(sq) * inv_b;

    if (lane == 0) {
        double logit = (double)conf_logits[warp_id];
        double prob = 1.0 / (1.0 + exp(-logit));
        conf_prob_out[warp_id] = (float)prob;

        double vmask = (valid_mask != nullptr) ? (double)valid_mask[warp_id] : 1.0;
        // Target y = 1 if d2 < delta_ok else 0
        double y = (d2 < (double)delta_ok) ? 1.0 : 0.0;
        // Numerically stable BCE with logits: max(logit, 0) - logit * y + log(1 + exp(-|logit|))
        double mx = (logit > 0.0) ? logit : 0.0;
        double bce = mx - logit * y + log(1.0 + exp(-fabs(logit)));

        if (vmask > 0.5) {
            atomicAdd(&d_stats[0], bce * vmask);
            atomicAdd(&d_stats[1], vmask);
        }
        if (compute_grad && dconf_logits_out != nullptr) {
            // Store unnormalized (prob - y) * vmask; Pass 2 divides by sum_valid!
            dconf_logits_out[warp_id] = (float)((prob - y) * vmask);
        }
    }
}

__global__ void k_biuice_conf_bce_scale_grad_f32(
    float* __restrict__ dconf_logits,
    const double* __restrict__ d_stats,
    float loss_scale,
    int n_rows)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows) return;
    double n_val = fmax(d_stats[1], 1.0);
    dconf_logits[i] = (float)(((double)dconf_logits[i] * (double)loss_scale) / n_val);
}

// -----------------------------------------------------------------------------
// 3. Past O(1) Shared-Bank Block-Boundary Snapshot, Read-Only Query, & Causal Commit
//    (Invariant II: During S_rev intra-block bidirectional sweeps, past bank M_{<M_g}
//     is strictly READ-ONLY (`const float*`). Zero mutation of past bank!)
//
//    Bank layout per sequence b in [0, bsz) and block g in [0, n_blks_per_seq):
//      Each head h in [0, n_heads) holds 4 experts x 16x16 (`4 * 256` floats):
//      `[MES-KV Fast, MES-KV Slow, MES-TPR Fast, MES-TPR Slow]`.
//
//    `k_biuice_past_bank_commit_blocks_f32`:
//      Runs ONCE over the clean/converged sequence blocks g = 0 .. n_blks_per_seq - 1,
//      recording the pre-block Read-Only snapshot `past_snaps[b, g, h, 4, 256]` = M_{<M_g}
//      BEFORE causally committing block g's valid clauses j = 0 .. vlen-1 into M_{<M_{g+1}}!
//
//    `k_biuice_past_bank_ro_query_f32`:
//      Queries `const float* past_snaps` (strictly const, zero writes to bank!) for all
//      slots j = 0 .. w_blk - 1 inside every active block.
// -----------------------------------------------------------------------------

__global__ void k_biuice_past_bank_commit_blocks_f32(
    const float* __restrict__ k_in,             // [n_blks_tot, w_blk, n_heads, 16]
    const float* __restrict__ v_in,             // [n_blks_tot, w_blk, n_heads, 16]
    const float* __restrict__ q_qaks_in,        // [n_blks_tot, w_blk, n_heads, 16]
    const float* __restrict__ theta_qaks,       // [n_heads]
    const float* __restrict__ router_logits,    // [n_blks_tot, w_blk, 4]
    const float* __restrict__ write_raw,        // [n_blks_tot, w_blk, n_heads]
    const float* __restrict__ beta_write,       // [4]
    const float* __restrict__ init_bank,        // [bsz, n_heads, 4, 256] or nullptr (zeros)
    const int32_t* __restrict__ blk_valid_len,  // [n_blks_tot]
    float* __restrict__ past_snaps_out,         // [n_blks_tot, n_heads, 4, 256] (Snapshot M_{<M_g} BEFORE block g!)
    float* __restrict__ final_bank_out,         // [bsz, n_heads, 4, 256] or nullptr (Snapshot after last block)
    int bsz,
    int blks_per_seq,
    int w_blk,
    int n_heads)
{
    int bh = blockIdx.x;
    if (bh >= bsz * n_heads) return;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int tid = threadIdx.x; // 0..255
    int row_i = tid >> 4;
    int col_j = tid & 15;

    float c_qaks = tanhf(theta_qaks[h]);
    float bw0 = beta_write[0];
    float bw1 = beta_write[1];
    float bw2 = beta_write[2];
    float bw3 = beta_write[3];

    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (init_bank != nullptr) {
        size_t ib = (((size_t)b * n_heads + h) * 4) * 256 + tid;
        b0 = init_bank[ib + 0 * 256];
        b1 = init_bank[ib + 1 * 256];
        b2 = init_bank[ib + 2 * 256];
        b3 = init_bank[ib + 3 * 256];
    }

    __shared__ float sm_k[16];
    __shared__ float sm_v[16];
    __shared__ float sm_p[4];
    __shared__ float sm_wraw;

    const float a0 = 0.860f;
    const float a1 = 0.985f;
    const float a2 = 0.880f;
    const float a3 = 0.990f;

    for (int g_loc = 0; g_loc < blks_per_seq; ++g_loc) {
        int g = b * blks_per_seq + g_loc;

        // 1. Snapshot Read-Only Past Bank M_{<M_g} strictly BEFORE touching block g!
        if (past_snaps_out != nullptr) {
            size_t so = (((size_t)g * n_heads + h) * 4) * 256 + tid;
            past_snaps_out[so + 0 * 256] = b0;
            past_snaps_out[so + 1 * 256] = b1;
            past_snaps_out[so + 2 * 256] = b2;
            past_snaps_out[so + 3 * 256] = b3;
        }

        int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
        if (vlen > w_blk) vlen = w_blk;

        // 2. Causally commit block g's clauses j = 0 .. vlen - 1 into M_{<M_{g+1}}
        for (int j = 0; j < vlen; ++j) {
            size_t slot = (size_t)g * w_blk + j;
            size_t vec_off = (slot * n_heads + h) * 16;
            if (tid < 16) {
                float qd = q_qaks_in[vec_off + tid];
                float kd = k_in[vec_off + tid];
                float vd = v_in[vec_off + tid];
                float ud = kd + c_qaks * qd;
                float sq = ud * ud;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    sq += __shfl_xor_sync(0x0000ffffu, sq, off);
                }
                float inv = rsqrtf(sq + 1e-6f);
                sm_k[tid] = ud * inv;
                sm_v[tid] = vd;
            }
            if (tid == 0) {
                float rl0 = router_logits[slot * 4 + 0];
                float rl1 = router_logits[slot * 4 + 1];
                float rl2 = router_logits[slot * 4 + 2];
                float rl3 = router_logits[slot * 4 + 3];
                float mx = fmaxf(fmaxf(rl0, rl1), fmaxf(rl2, rl3));
                float e0 = expf(rl0 - mx);
                float e1 = expf(rl1 - mx);
                float e2 = expf(rl2 - mx);
                float e3 = expf(rl3 - mx);
                float inv_s = 1.0f / (e0 + e1 + e2 + e3);
                sm_p[0] = e0 * inv_s;
                sm_p[1] = e1 * inv_s;
                sm_p[2] = e2 * inv_s;
                sm_p[3] = e3 * inv_s;
                sm_wraw = write_raw[slot * n_heads + h];
            }
            __syncthreads();

            float kj = sm_k[col_j];
            float vi = sm_v[row_i];
            float p0 = sm_p[0], p1 = sm_p[1], p2 = sm_p[2], p3 = sm_p[3];
            float wraw = sm_wraw;

            float eta0 = (1.0f / (1.0f + expf(-(wraw + bw0)))) * (0.25f + 0.75f * p0);
            float eta1 = (1.0f / (1.0f + expf(-(wraw + bw1)))) * (0.25f + 0.75f * p1);
            float eta2 = (1.0f / (1.0f + expf(-(wraw + bw2)))) * (0.25f + 0.75f * p2);
            float eta3 = (1.0f / (1.0f + expf(-(wraw + bw3)))) * (0.25f + 0.75f * p3);

            float vhat2_i = b2 * kj;
            float vhat3_i = b3 * kj;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                vhat2_i += __shfl_xor_sync(0xffffffffu, vhat2_i, off);
                vhat3_i += __shfl_xor_sync(0xffffffffu, vhat3_i, off);
            }
            float err2_i = vi - vhat2_i;
            float err3_i = vi - vhat3_i;

            b0 = a0 * b0 + eta0 * vi * kj;
            b1 = a1 * b1 + eta1 * vi * kj;
            b2 = a2 * b2 + eta2 * err2_i * kj;
            b3 = a3 * b3 + eta3 * err3_i * kj;
            __syncthreads();
        }
    }

    if (final_bank_out != nullptr) {
        size_t fb = (((size_t)b * n_heads + h) * 4) * 256 + tid;
        final_bank_out[fb + 0 * 256] = b0;
        final_bank_out[fb + 1 * 256] = b1;
        final_bank_out[fb + 2 * 256] = b2;
        final_bank_out[fb + 3 * 256] = b3;
    }
}

// Strictly Read-Only Query of `const float* past_snaps` (`M_{<M_g}` is `const`, impossible to mutate!):
//   Grid: dim3(n_blks_tot * n_heads), Block: 256 threads (16 x 16).
__global__ void k_biuice_past_bank_ro_query_fwd_f32(
    const float* __restrict__ q_in,             // [n_blks_tot, w_blk, n_heads, 16]
    const float* __restrict__ router_logits,    // [n_blks_tot, w_blk, 4]
    const float* __restrict__ past_snaps,       // [n_blks_tot, n_heads, 4, 256] (STRICTLY CONST!)
    const int32_t* __restrict__ blk_valid_len,  // [n_blks_tot]
    float* __restrict__ y_out,                  // [n_blks_tot, w_blk, n_heads, 16]
    float* __restrict__ probs4_out,             // [n_blks_tot, w_blk, 4]
    int n_blks_tot,
    int w_blk,
    int n_heads)
{
    int gh = blockIdx.x;
    if (gh >= n_blks_tot * n_heads) return;
    int g = gh / n_heads;
    int h = gh % n_heads;

    int tid = threadIdx.x; // 0..255
    int row_i = tid >> 4;
    int col_j = tid & 15;

    size_t so = (((size_t)g * n_heads + h) * 4) * 256 + tid;
    const float tb0 = past_snaps[so + 0 * 256];
    const float tb1 = past_snaps[so + 1 * 256];
    const float tb2 = past_snaps[so + 2 * 256];
    const float tb3 = past_snaps[so + 3 * 256];

    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;

    __shared__ float sm_q[16];
    __shared__ float sm_p[4];

    for (int j = 0; j < w_blk; ++j) {
        size_t slot = (size_t)g * w_blk + j;
        size_t vec_off = (slot * n_heads + h) * 16;
        if (j >= vlen) {
            if (col_j == 0) y_out[vec_off + row_i] = 0.0f;
            if (h == 0 && tid < 4 && probs4_out != nullptr) probs4_out[slot * 4 + tid] = 0.25f;
            continue;
        }
        if (tid < 16) {
            sm_q[tid] = q_in[vec_off + tid];
        }
        if (tid == 0) {
            float rl0 = router_logits[slot * 4 + 0];
            float rl1 = router_logits[slot * 4 + 1];
            float rl2 = router_logits[slot * 4 + 2];
            float rl3 = router_logits[slot * 4 + 3];
            float mx = fmaxf(fmaxf(rl0, rl1), fmaxf(rl2, rl3));
            float e0 = expf(rl0 - mx);
            float e1 = expf(rl1 - mx);
            float e2 = expf(rl2 - mx);
            float e3 = expf(rl3 - mx);
            float inv_s = 1.0f / (e0 + e1 + e2 + e3);
            sm_p[0] = e0 * inv_s;
            sm_p[1] = e1 * inv_s;
            sm_p[2] = e2 * inv_s;
            sm_p[3] = e3 * inv_s;
            if (h == 0 && probs4_out != nullptr) {
                probs4_out[slot * 4 + 0] = sm_p[0];
                probs4_out[slot * 4 + 1] = sm_p[1];
                probs4_out[slot * 4 + 2] = sm_p[2];
                probs4_out[slot * 4 + 3] = sm_p[3];
            }
        }
        __syncthreads();

        float qj = sm_q[col_j];
        float y0_i = tb0 * qj;
        float y1_i = tb1 * qj;
        float y2_i = tb2 * qj;
        float y3_i = tb3 * qj;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            y0_i += __shfl_xor_sync(0xffffffffu, y0_i, off);
            y1_i += __shfl_xor_sync(0xffffffffu, y1_i, off);
            y2_i += __shfl_xor_sync(0xffffffffu, y2_i, off);
            y3_i += __shfl_xor_sync(0xffffffffu, y3_i, off);
        }
        if (col_j == 0) {
            y_out[vec_off + row_i] = sm_p[0] * y0_i + sm_p[1] * y1_i + sm_p[2] * y2_i + sm_p[3] * y3_i;
        }
        __syncthreads();
    }
}

__global__ void k_biuice_past_bank_ro_query_bwd_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ probs4,
    const float* __restrict__ past_snaps,
    const float* __restrict__ dy_out,
    const int32_t* __restrict__ blk_valid_len,
    float* __restrict__ dq_out,
    float* __restrict__ drouter_logits_out, // [n_blks_tot, w_blk, 4] atomicAdd across heads
    float* __restrict__ dpast_snaps_out,    // optional [n_blks_tot, n_heads, 4, 256] or nullptr
    int n_blks_tot,
    int w_blk,
    int n_heads)
{
    int gh = blockIdx.x;
    if (gh >= n_blks_tot * n_heads) return;
    int g = gh / n_heads;
    int h = gh % n_heads;

    int tid = threadIdx.x;
    int row_i = tid >> 4;
    int col_j = tid & 15;

    size_t so = (((size_t)g * n_heads + h) * 4) * 256 + tid;
    const float tb0 = past_snaps[so + 0 * 256];
    const float tb1 = past_snaps[so + 1 * 256];
    const float tb2 = past_snaps[so + 2 * 256];
    const float tb3 = past_snaps[so + 3 * 256];

    float dtb0_acc = 0.0f, dtb1_acc = 0.0f, dtb2_acc = 0.0f, dtb3_acc = 0.0f;

    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;

    __shared__ float sm_q[16];
    __shared__ float sm_dy[16];
    __shared__ float sm_p[4];
    __shared__ float sm_mat[16][17];
    __shared__ float sm_rp[4][16];

    for (int j = 0; j < w_blk; ++j) {
        size_t slot = (size_t)g * w_blk + j;
        size_t vec_off = (slot * n_heads + h) * 16;
        if (j >= vlen) {
            if (tid < 16) dq_out[vec_off + tid] = 0.0f;
            continue;
        }
        if (tid < 16) {
            sm_q[tid] = q_in[vec_off + tid];
            sm_dy[tid] = dy_out[vec_off + tid];
        }
        if (tid < 4) {
            sm_p[tid] = probs4[slot * 4 + tid];
        }
        __syncthreads();

        float qj = sm_q[col_j];
        float dyi = sm_dy[row_i];
        float p0 = sm_p[0], p1 = sm_p[1], p2 = sm_p[2], p3 = sm_p[3];

        float dy0_i = p0 * dyi;
        float dy1_i = p1 * dyi;
        float dy2_i = p2 * dyi;
        float dy3_i = p3 * dyi;

        dtb0_acc += dy0_i * qj;
        dtb1_acc += dy1_i * qj;
        dtb2_acc += dy2_i * qj;
        dtb3_acc += dy3_i * qj;

        // dq[col_j] = sum_{row_i} (tb0 * dy0_i + tb1 * dy1_i + tb2 * dy2_i + tb3 * dy3_i)
        sm_mat[row_i][col_j] = tb0 * dy0_i + tb1 * dy1_i + tb2 * dy2_i + tb3 * dy3_i;

        float y0_i = tb0 * qj;
        float y1_i = tb1 * qj;
        float y2_i = tb2 * qj;
        float y3_i = tb3 * qj;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            y0_i += __shfl_xor_sync(0xffffffffu, y0_i, off);
            y1_i += __shfl_xor_sync(0xffffffffu, y1_i, off);
            y2_i += __shfl_xor_sync(0xffffffffu, y2_i, off);
            y3_i += __shfl_xor_sync(0xffffffffu, y3_i, off);
        }
        if (col_j == 0) {
            sm_rp[0][row_i] = dyi * y0_i;
            sm_rp[1][row_i] = dyi * y1_i;
            sm_rp[2][row_i] = dyi * y2_i;
            sm_rp[3][row_i] = dyi * y3_i;
        }
        __syncthreads();

        if (tid < 16) {
            float dq_d = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) dq_d += sm_mat[r][tid];
            dq_out[vec_off + tid] = dq_d;
        }
        if (tid == 0) {
            float dp0 = 0.0f, dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                dp0 += sm_rp[0][r];
                dp1 += sm_rp[1][r];
                dp2 += sm_rp[2][r];
                dp3 += sm_rp[3][r];
            }
            float sum_pdp = p0 * dp0 + p1 * dp1 + p2 * dp2 + p3 * dp3;
            atomicAdd(&drouter_logits_out[slot * 4 + 0], p0 * (dp0 - sum_pdp));
            atomicAdd(&drouter_logits_out[slot * 4 + 1], p1 * (dp1 - sum_pdp));
            atomicAdd(&drouter_logits_out[slot * 4 + 2], p2 * (dp2 - sum_pdp));
            atomicAdd(&drouter_logits_out[slot * 4 + 3], p3 * (dp3 - sum_pdp));
        }
        __syncthreads();
    }

    if (dpast_snaps_out != nullptr) {
        dpast_snaps_out[so + 0 * 256] += dtb0_acc;
        dpast_snaps_out[so + 1 * 256] += dtb1_acc;
        dpast_snaps_out[so + 2 * 256] += dtb2_acc;
        dpast_snaps_out[so + 3 * 256] += dtb3_acc;
    }
}
