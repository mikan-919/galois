#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// Bi-UICE Turbo (v0.2):
//   1. Exact SU(2)^B / (S^3_2)^B Riemannian Geodesic SLERP & Spin-Shortcut Self-Distillation
//   2. Parallel Elastic Intra-Clause Discrete Byte Diffusion (`MAX_CLAUSE_BYTES = 32`):
//      - 8-Subslot Macro-Fiber Canvas Embedder (`[n_clauses, 32, d1]`)
//      - 1-Warp-Per-(Clause, Head) Register-Resident Fused RoPE + 32x32 Unmasked Bi-Attention
//      - 100% GPU Masked Byte Diffusion Cross-Entropy (256-way) & Length Cross-Entropy (32-way)
//      - Stateful O(1) 128-Slot Clause U-MES-KV Inference Read & Commit
//      - Fused GPU Low-Confidence + RFC-3629 `Utf8Dfa` Remasking & Elastic UTF-8 Codepoint Decode
// =============================================================================

static constexpr int BI_TURBO_CLAUSE_MAX = 32;
static constexpr int BI_TURBO_SUBSLOTS = 8;
static constexpr int BI_TURBO_HD = 32;

// -----------------------------------------------------------------------------
// 0. Exact RFC-3629 8-State UTF-8 DFA in Registers (Bit-Exact Match with `cutter.rs`)
//    States:
//      0: ground / complete codepoint (req_rem = 0)
//      1: 1 continuation byte `0x80..0xBF` remaining (req_rem = 1)
//      2: 2 continuation bytes `0x80..0xBF` remaining (req_rem = 2)
//      3: 3 continuation bytes `0x80..0xBF` remaining (req_rem = 3)
//      4: lead `0xE0` seen -> needs `0xA0..0xBF` -> 1 (req_rem = 2)
//      5: lead `0xED` seen -> needs `0x80..0x9F` -> 1 (req_rem = 2)
//      6: lead `0xF0` seen -> needs `0x90..0xBF` -> 2 (req_rem = 3)
//      7: lead `0xF4` seen -> needs `0x80..0x8F` -> 2 (req_rem = 3)
//    Returns -1 on invalid transition, else next state in 0..=7.
// -----------------------------------------------------------------------------

__device__ __forceinline__ int bi_turbo_utf8_dfa_next(int state, int b) {
    if (b < 0 || b > 255) return -1;
    switch (state & 7) {
        case 0:
            if (b < 0x80) return 0;
            if (b >= 0xC2 && b < 0xE0) return 1;
            if (b == 0xE0) return 4;
            if (b == 0xED) return 5;
            if (b > 0xE0 && b < 0xF0) return 2;
            if (b == 0xF0) return 6;
            if (b == 0xF4) return 7;
            if (b > 0xF0 && b < 0xF4) return 3;
            return -1;
        case 1:
            return (b >= 0x80 && b < 0xC0) ? 0 : -1;
        case 2:
            return (b >= 0x80 && b < 0xC0) ? 1 : -1;
        case 3:
            return (b >= 0x80 && b < 0xC0) ? 2 : -1;
        case 4:
            return (b >= 0xA0 && b < 0xC0) ? 1 : -1;
        case 5:
            return (b >= 0x80 && b < 0xA0) ? 1 : -1;
        case 6:
            return (b >= 0x90 && b < 0xC0) ? 2 : -1;
        case 7:
            return (b >= 0x80 && b < 0x90) ? 2 : -1;
    }
    return -1;
}

__device__ __forceinline__ int bi_turbo_utf8_req_rem(int state) {
    switch (state & 7) {
        case 0: return 0;
        case 1: return 1;
        case 2:
        case 4:
        case 5: return 2;
        default: return 3; // 3, 6, 7
    }
}

__device__ __forceinline__ uint64_t bi_turbo_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// -----------------------------------------------------------------------------
// 1. Exact Riemannian Geodesic SLERP on Radius-2 Quaternion Blocks (S^3_2)^B
//    For a, b in (S^3_2)^B (||a||_2 = ||b||_2 = 2) and alpha in [0, 1]:
//      alpha = 0 => a,   alpha = 1 => b,   ||slerp2(a, b; alpha)||_2 == 2.
// -----------------------------------------------------------------------------

__device__ __forceinline__ void bi_slerp_weights_near0_u(
    double beta,
    double u,
    double& w_out,
    double& dw_du_out)
{
    // Kahan-stable chordal parameter u = ||a - b||^2 / 8 = 1 - cos(theta) >= 0 (zero cancellation!)
    // theta^2 = 2*u + (1/3)*u^2 + (4/45)*u^3
    double th2 = u * (2.0 + u * ((1.0 / 3.0) + u * (4.0 / 45.0)));
    double dth2_du = 2.0 + u * ((2.0 / 3.0) + u * (4.0 / 15.0));
    double b2 = beta * beta;
    double k1 = (beta * (1.0 - b2)) / 6.0;
    double k2 = (beta * (1.0 - b2) * (7.0 - 3.0 * b2)) / 360.0;
    w_out = beta + th2 * (k1 + th2 * k2);
    double dw_dth2 = k1 + 2.0 * k2 * th2;
    dw_du_out = dw_dth2 * dth2_du;
}

__global__ void k_biuice_slerp2_fwd_f32(
    const float* __restrict__ a_in,     // [n_rows, n_blocks * 4] on (S^3_2)^B
    const float* __restrict__ b_in,     // [n_rows, n_blocks * 4] on (S^3_2)^B
    const float* __restrict__ alpha_in, // [n_rows] in [0, 1]
    float* __restrict__ out,            // [n_rows, n_blocks * 4] on (S^3_2)^B
    int n_rows,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * n_blocks;
    if (idx >= total) return;

    int n = idx / n_blocks;
    double alpha = (double)alpha_in[n];
    if (alpha < 0.0) alpha = 0.0;
    if (alpha > 1.0) alpha = 1.0;

    size_t off = (size_t)idx * 4;
    double a0 = (double)a_in[off + 0];
    double a1 = (double)a_in[off + 1];
    double a2 = (double)a_in[off + 2];
    double a3 = (double)a_in[off + 3];

    double b0 = (double)b_in[off + 0];
    double b1 = (double)b_in[off + 1];
    double b2 = (double)b_in[off + 2];
    double b3 = (double)b_in[off + 3];

    double df0 = a0 - b0;
    double df1 = a1 - b1;
    double df2 = a2 - b2;
    double df3 = a3 - b3;
    // u = ||a - b||^2 / 8 == 1 - cos(theta) in [0, 2] on (S^3_2)^B
    double u = 0.125 * (df0 * df0 + df1 * df1 + df2 * df2 + df3 * df3);

    double z0, z1, z2, z3;
    if (u < 1.0e-3) {
        double wa, dwa_du, wb, dwb_du;
        bi_slerp_weights_near0_u(1.0 - alpha, u, wa, dwa_du);
        bi_slerp_weights_near0_u(alpha, u, wb, dwb_du);
        z0 = wa * a0 + wb * b0;
        z1 = wa * a1 + wb * b1;
        z2 = wa * a2 + wb * b2;
        z3 = wa * a3 + wb * b3;
    } else if (u > 1.9995) {
        // Parallelizable S^3 orthogonal frame v = i * a = (-a1, a0, -a3, a2), ||v||_2 == ||a||_2 == 2
        const double pi = 3.14159265358979323846;
        double cs = cos(alpha * pi);
        double sn = sin(alpha * pi);
        z0 = cs * a0 - sn * a1;
        z1 = cs * a1 + sn * a0;
        z2 = cs * a2 - sn * a3;
        z3 = cs * a3 + sn * a2;
    } else {
        double c = 1.0 - u;
        double theta = acos(c);
        double inv_sin = 1.0 / sin(theta);
        double wa = sin((1.0 - alpha) * theta) * inv_sin;
        double wb = sin(alpha * theta) * inv_sin;
        z0 = wa * a0 + wb * b0;
        z1 = wa * a1 + wb * b1;
        z2 = wa * a2 + wb * b2;
        z3 = wa * a3 + wb * b3;
    }

    out[off + 0] = (float)z0;
    out[off + 1] = (float)z1;
    out[off + 2] = (float)z2;
    out[off + 3] = (float)z3;
}

__global__ void k_biuice_slerp2_bwd_f32(
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ alpha_in,
    const float* __restrict__ dout,
    float* __restrict__ da_out, // [n_rows, n_blocks * 4] or nullptr
    float* __restrict__ db_out, // [n_rows, n_blocks * 4] or nullptr
    int n_rows,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * n_blocks;
    if (idx >= total) return;

    int n = idx / n_blocks;
    double alpha = (double)alpha_in[n];
    if (alpha < 0.0) alpha = 0.0;
    if (alpha > 1.0) alpha = 1.0;

    size_t off = (size_t)idx * 4;
    double a0 = (double)a_in[off + 0];
    double a1 = (double)a_in[off + 1];
    double a2 = (double)a_in[off + 2];
    double a3 = (double)a_in[off + 3];

    double b0 = (double)b_in[off + 0];
    double b1 = (double)b_in[off + 1];
    double b2 = (double)b_in[off + 2];
    double b3 = (double)b_in[off + 3];

    double g0 = (double)dout[off + 0];
    double g1 = (double)dout[off + 1];
    double g2 = (double)dout[off + 2];
    double g3 = (double)dout[off + 3];

    double df0 = a0 - b0;
    double df1 = a1 - b1;
    double df2 = a2 - b2;
    double df3 = a3 - b3;
    double u = 0.125 * (df0 * df0 + df1 * df1 + df2 * df2 + df3 * df3);

    double da0 = 0.0, da1 = 0.0, da2 = 0.0, da3 = 0.0;
    double db0 = 0.0, db1 = 0.0, db2 = 0.0, db3 = 0.0;

    if (u < 1.0e-3) {
        double wa, dwa_du, wb, dwb_du;
        bi_slerp_weights_near0_u(1.0 - alpha, u, wa, dwa_du);
        bi_slerp_weights_near0_u(alpha, u, wb, dwb_du);
        double dwa = g0 * a0 + g1 * a1 + g2 * a2 + g3 * a3;
        double dwb = g0 * b0 + g1 * b1 + g2 * b2 + g3 * b3;
        // du / da_k = +0.25 * (a_k - b_k), du / db_k = -0.25 * (a_k - b_k)
        double q_du = 0.25 * (dwa * dwa_du + dwb * dwb_du);
        da0 = wa * g0 + q_du * df0;
        da1 = wa * g1 + q_du * df1;
        da2 = wa * g2 + q_du * df2;
        da3 = wa * g3 + q_du * df3;
        db0 = wb * g0 - q_du * df0;
        db1 = wb * g1 - q_du * df1;
        db2 = wb * g2 - q_du * df2;
        db3 = wb * g3 - q_du * df3;
    } else if (u > 1.9995) {
        const double pi = 3.14159265358979323846;
        double cs = cos(alpha * pi);
        double sn = sin(alpha * pi);
        da0 = cs * g0 + sn * g1;
        da1 = cs * g1 - sn * g0;
        da2 = cs * g2 + sn * g3;
        da3 = cs * g3 - sn * g2;
    } else {
        double c = 1.0 - u;
        double theta = acos(c);
        double sn = sin(theta);
        double cs = cos(theta);
        double inv_sn = 1.0 / sn;
        double inv_sn2 = inv_sn * inv_sn;
        double b_a = 1.0 - alpha;
        double sa = sin(b_a * theta);
        double ca = cos(b_a * theta);
        double sb = sin(alpha * theta);
        double cb = cos(alpha * theta);

        double wa = sa * inv_sn;
        double wb = sb * inv_sn;
        double dwa_dth = (b_a * ca * sn - sa * cs) * inv_sn2;
        double dwb_dth = (alpha * cb * sn - sb * cs) * inv_sn2;

        double dwa = g0 * a0 + g1 * a1 + g2 * a2 + g3 * a3;
        double dwb = g0 * b0 + g1 * b1 + g2 * b2 + g3 * b3;
        // dtheta / du = +1 / sin(theta); du / da_k = +0.25 * df_k
        double q_du = 0.25 * (dwa * dwa_dth + dwb * dwb_dth) * inv_sn;

        da0 = wa * g0 + q_du * df0;
        da1 = wa * g1 + q_du * df1;
        da2 = wa * g2 + q_du * df2;
        da3 = wa * g3 + q_du * df3;
        db0 = wb * g0 - q_du * df0;
        db1 = wb * g1 - q_du * df1;
        db2 = wb * g2 - q_du * df2;
        db3 = wb * g3 - q_du * df3;
    }

    if (da_out != nullptr) {
        da_out[off + 0] = (float)da0;
        da_out[off + 1] = (float)da1;
        da_out[off + 2] = (float)da2;
        da_out[off + 3] = (float)da3;
    }
    if (db_out != nullptr) {
        db_out[off + 0] = (float)db0;
        db_out[off + 1] = (float)db1;
        db_out[off + 2] = (float)db2;
        db_out[off + 3] = (float)db3;
    }
}

__device__ __forceinline__ void bi_slerp_weights_near0_u_f(
    float beta,
    float u,
    float& w_out,
    float& dw_du_out)
{
    float th2 = u * (2.0f + u * ((1.0f / 3.0f) + u * (4.0f / 45.0f)));
    float dth2_du = 2.0f + u * ((2.0f / 3.0f) + u * (4.0f / 15.0f));
    float b2 = beta * beta;
    float k1 = (beta * (1.0f - b2)) * (1.0f / 6.0f);
    float k2 = (beta * (1.0f - b2) * (7.0f - 3.0f * b2)) * (1.0f / 360.0f);
    w_out = beta + th2 * (k1 + th2 * k2);
    dw_du_out = (k1 + 2.0f * k2 * th2) * dth2_du;
}

__global__ void k_biuice_slerp2_fwd_fast_f32(
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ alpha_in,
    float* __restrict__ out,
    int n_rows,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * n_blocks;
    if (idx >= total) return;

    int n = idx / n_blocks;
    float alpha = fminf(fmaxf(alpha_in[n], 0.0f), 1.0f);
    size_t off = (size_t)idx * 4;
    float a0 = a_in[off + 0], a1 = a_in[off + 1], a2 = a_in[off + 2], a3 = a_in[off + 3];
    float b0 = b_in[off + 0], b1 = b_in[off + 1], b2 = b_in[off + 2], b3 = b_in[off + 3];

    float df0 = a0 - b0, df1 = a1 - b1, df2 = a2 - b2, df3 = a3 - b3;
    float u = 0.125f * (df0 * df0 + df1 * df1 + df2 * df2 + df3 * df3);

    float z0, z1, z2, z3;
    if (u < 1.0e-3f) {
        float wa, dwa_du, wb, dwb_du;
        bi_slerp_weights_near0_u_f(1.0f - alpha, u, wa, dwa_du);
        bi_slerp_weights_near0_u_f(alpha, u, wb, dwb_du);
        z0 = wa * a0 + wb * b0;
        z1 = wa * a1 + wb * b1;
        z2 = wa * a2 + wb * b2;
        z3 = wa * a3 + wb * b3;
    } else if (u > 1.9995f) {
        float sn, cs;
        __sincosf(alpha * 3.14159265358979323846f, &sn, &cs);
        z0 = cs * a0 - sn * a1;
        z1 = cs * a1 + sn * a0;
        z2 = cs * a2 - sn * a3;
        z3 = cs * a3 + sn * a2;
    } else {
        float theta = acosf(fminf(fmaxf(1.0f - u, -1.0f), 1.0f));
        float inv_sin = 1.0f / sinf(theta);
        float wa = sinf((1.0f - alpha) * theta) * inv_sin;
        float wb = sinf(alpha * theta) * inv_sin;
        z0 = wa * a0 + wb * b0;
        z1 = wa * a1 + wb * b1;
        z2 = wa * a2 + wb * b2;
        z3 = wa * a3 + wb * b3;
    }
    out[off + 0] = z0;
    out[off + 1] = z1;
    out[off + 2] = z2;
    out[off + 3] = z3;
}

__global__ void k_biuice_slerp2_bwd_fast_f32(
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ alpha_in,
    const float* __restrict__ dout,
    float* __restrict__ da_out,
    float* __restrict__ db_out,
    int n_rows,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * n_blocks;
    if (idx >= total) return;

    int n = idx / n_blocks;
    float alpha = fminf(fmaxf(alpha_in[n], 0.0f), 1.0f);
    size_t off = (size_t)idx * 4;
    float a0 = a_in[off + 0], a1 = a_in[off + 1], a2 = a_in[off + 2], a3 = a_in[off + 3];
    float b0 = b_in[off + 0], b1 = b_in[off + 1], b2 = b_in[off + 2], b3 = b_in[off + 3];
    float g0 = dout[off + 0], g1 = dout[off + 1], g2 = dout[off + 2], g3 = dout[off + 3];

    float df0 = a0 - b0, df1 = a1 - b1, df2 = a2 - b2, df3 = a3 - b3;
    float u = 0.125f * (df0 * df0 + df1 * df1 + df2 * df2 + df3 * df3);

    float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
    float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;

    if (u < 1.0e-3f) {
        float wa, dwa_du, wb, dwb_du;
        bi_slerp_weights_near0_u_f(1.0f - alpha, u, wa, dwa_du);
        bi_slerp_weights_near0_u_f(alpha, u, wb, dwb_du);
        float dwa = g0 * a0 + g1 * a1 + g2 * a2 + g3 * a3;
        float dwb = g0 * b0 + g1 * b1 + g2 * b2 + g3 * b3;
        float q_du = 0.25f * (dwa * dwa_du + dwb * dwb_du);
        da0 = wa * g0 + q_du * df0;
        da1 = wa * g1 + q_du * df1;
        da2 = wa * g2 + q_du * df2;
        da3 = wa * g3 + q_du * df3;
        db0 = wb * g0 - q_du * df0;
        db1 = wb * g1 - q_du * df1;
        db2 = wb * g2 - q_du * df2;
        db3 = wb * g3 - q_du * df3;
    } else if (u > 1.9995f) {
        float sn, cs;
        __sincosf(alpha * 3.14159265358979323846f, &sn, &cs);
        da0 = cs * g0 + sn * g1;
        da1 = cs * g1 - sn * g0;
        da2 = cs * g2 + sn * g3;
        da3 = cs * g3 - sn * g2;
    } else {
        float theta = acosf(fminf(fmaxf(1.0f - u, -1.0f), 1.0f));
        float sn, cs;
        __sincosf(theta, &sn, &cs);
        float inv_sn = 1.0f / sn;
        float inv_sn2 = inv_sn * inv_sn;
        float b_a = 1.0f - alpha;
        float sa, ca, sb, cb;
        __sincosf(b_a * theta, &sa, &ca);
        __sincosf(alpha * theta, &sb, &cb);

        float wa = sa * inv_sn;
        float wb = sb * inv_sn;
        float dwa_dth = (b_a * ca * sn - sa * cs) * inv_sn2;
        float dwb_dth = (alpha * cb * sn - sb * cs) * inv_sn2;

        float dwa = g0 * a0 + g1 * a1 + g2 * a2 + g3 * a3;
        float dwb = g0 * b0 + g1 * b1 + g2 * b2 + g3 * b3;
        float q_du = 0.25f * (dwa * dwa_dth + dwb * dwb_dth) * inv_sn;

        da0 = wa * g0 + q_du * df0;
        da1 = wa * g1 + q_du * df1;
        da2 = wa * g2 + q_du * df2;
        da3 = wa * g3 + q_du * df3;
        db0 = wb * g0 - q_du * df0;
        db1 = wb * g1 - q_du * df1;
        db2 = wb * g2 - q_du * df2;
        db3 = wb * g3 - q_du * df3;
    }

    if (da_out != nullptr) {
        da_out[off + 0] = da0; da_out[off + 1] = da1; da_out[off + 2] = da2; da_out[off + 3] = da3;
    }
    if (db_out != nullptr) {
        db_out[off + 0] = db0; db_out[off + 1] = db1; db_out[off + 2] = db2; db_out[off + 3] = db3;
    }
}

// -----------------------------------------------------------------------------
// 2. Spin-Shortcut Geodesic Consistency Loss L_shortcut:
//    L_sc = (1 / sum_n w_n) * sum_n w_n * (1 / B) || z_pred[n] - sg(z_two_half[n]) ||_2^2
// -----------------------------------------------------------------------------

__global__ void k_biuice_shortcut_loss_fwd_bwd_f32(
    const float* __restrict__ z_pred,      // [n_rows, d3]
    const float* __restrict__ z_target_sg, // [n_rows, d3]
    const float* __restrict__ weight_mask, // [n_rows]
    int compute_grad,
    float* __restrict__ dz_pred_unnorm,    // [n_rows, d3] or nullptr
    double* __restrict__ d_stats,          // [2]: [sum_weighted_d2, sum_weight]
    int n_rows,
    int d3)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_rows) return;

    double w = (weight_mask != nullptr) ? (double)weight_mask[warp_id] : 1.0;
    int n_blocks = d3 >> 2;
    double inv_b = 1.0 / (double)n_blocks;
    size_t base = (size_t)warp_id * d3;

    double sq = 0.0;
    for (int d = lane; d < d3; d += 32) {
        double diff = (double)z_pred[base + d] - (double)z_target_sg[base + d];
        sq += diff * diff;
        if (compute_grad && dz_pred_unnorm != nullptr) {
            dz_pred_unnorm[base + d] = (float)(2.0 * w * inv_b * diff);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int hi = __double2hiint(sq);
        int lo = __double2loint(sq);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        sq += __hiloint2double(hi, lo);
    }

    if (lane == 0 && w > 0.0) {
        atomicAdd(&d_stats[0], w * sq * inv_b);
        atomicAdd(&d_stats[1], w);
    }
}

__global__ void k_biuice_scale_grad_by_stat_f32(
    float* __restrict__ grad,
    const double* __restrict__ d_stats,
    int stat_denom_idx,
    float loss_scale,
    size_t total_elems)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_elems) return;
    double denom = fmax(d_stats[stat_denom_idx], 1.0);
    grad[i] = (float)(((double)grad[i] * (double)loss_scale) / denom);
}

// -----------------------------------------------------------------------------
// 3. Parallel Elastic Intra-Clause 32-Byte Canvas Embedder (`[n_clauses * 32, d1]`)
//    For clause `m in [0, n_clauses)` and slot `b in [0, 32)`:
//      if `b >= clause_lens[m]`: `x[m, b, :] = 0`
//      else:
//        `x[m, b, :] = tok_emb[tok_id] + pos_emb[b] + len_emb[L_m - 1]`
//                    `+ z_subslots[m, b >> 2, :] + z_global[m, :]`
//                    `+ (b == 0 ? seam_emb0[seam[m,0]] + seam_emb1[seam[m,1]] + seam_emb2[seam[m,2]] : 0)`
// -----------------------------------------------------------------------------

__global__ void k_biuice_clause32_embed_fwd_f32(
    const uint16_t* __restrict__ tok_ids_u16,   // [n_clauses * 32] in 0..=256
    const int32_t* __restrict__ clause_lens,    // [n_clauses] in 1..=32
    const uint16_t* __restrict__ seam_prev3_u16,// [n_clauses * 3] in 0..=256
    const float* __restrict__ tok_emb,          // [257, d1]
    const float* __restrict__ pos_emb,          // [32, d1]
    const float* __restrict__ len_emb,          // [32, d1]
    const float* __restrict__ z_subslots,       // [n_clauses, 8 * d1]
    const float* __restrict__ z_global,         // [n_clauses, d1]
    const float* __restrict__ seam_emb0,        // [257, d1]
    const float* __restrict__ seam_emb1,        // [257, d1]
    const float* __restrict__ seam_emb2,        // [257, d1]
    float* __restrict__ x_out,                  // [n_clauses * 32, d1]
    int n_clauses,
    int d1)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_clauses * BI_TURBO_CLAUSE_MAX * d1;
    if (idx >= total) return;

    int d = (int)(idx % d1);
    size_t slot_flat = idx / d1;
    int b = (int)(slot_flat & 31);
    int m = (int)(slot_flat >> 5);

    int L = clause_lens[m];
    if (L < 1) L = 1;
    if (L > BI_TURBO_CLAUSE_MAX) L = BI_TURBO_CLAUSE_MAX;
    if (b >= L) {
        x_out[idx] = 0.0f;
        return;
    }

    int tid = (int)tok_ids_u16[slot_flat];
    if (tid > 256) tid = 256;
    int sub = b >> 2; // 0..7

    float val = tok_emb[(size_t)tid * d1 + d]
              + pos_emb[(size_t)b * d1 + d]
              + len_emb[(size_t)(L - 1) * d1 + d]
              + z_subslots[((size_t)m * BI_TURBO_SUBSLOTS + sub) * d1 + d]
              + z_global[(size_t)m * d1 + d];

    if (b == 0 && seam_prev3_u16 != nullptr) {
        int s0 = (int)seam_prev3_u16[(size_t)m * 3 + 0];
        int s1 = (int)seam_prev3_u16[(size_t)m * 3 + 1];
        int s2 = (int)seam_prev3_u16[(size_t)m * 3 + 2];
        if (s0 > 256) s0 = 256;
        if (s1 > 256) s1 = 256;
        if (s2 > 256) s2 = 256;
        val += seam_emb0[(size_t)s0 * d1 + d]
             + seam_emb1[(size_t)s1 * d1 + d]
             + seam_emb2[(size_t)s2 * d1 + d];
    }

    x_out[idx] = val;
}

__global__ void k_biuice_clause32_embed_bwd_f32(
    const uint16_t* __restrict__ tok_ids_u16,
    const int32_t* __restrict__ clause_lens,
    const uint16_t* __restrict__ seam_prev3_u16,
    const float* __restrict__ dx_out,          // [n_clauses * 32, d1]
    float* __restrict__ dtok_emb,              // [257, d1] atomicAdd
    float* __restrict__ dpos_emb,              // [32, d1] atomicAdd
    float* __restrict__ dlen_emb,              // [32, d1] atomicAdd
    float* __restrict__ dz_subslots,           // [n_clauses, 8 * d1] exact 4-slot sum!
    float* __restrict__ dz_global,             // [n_clauses, d1] exact L-slot sum!
    float* __restrict__ dseam_emb0,            // [257, d1] atomicAdd
    float* __restrict__ dseam_emb1,            // [257, d1] atomicAdd
    float* __restrict__ dseam_emb2,            // [257, d1] atomicAdd
    int n_clauses,
    int d1)
{
    // Each thread handles 1 (clause m, dim d) across all 32 byte slots -> ZERO atomics on dz_subslots & dz_global!
    size_t md = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_md = (size_t)n_clauses * d1;
    if (md >= total_md) return;

    int m = (int)(md / d1);
    int d = (int)(md % d1);
    int L = clause_lens[m];
    if (L < 1) L = 1;
    if (L > BI_TURBO_CLAUSE_MAX) L = BI_TURBO_CLAUSE_MAX;

    float g_acc = 0.0f;
    #pragma unroll
    for (int sub = 0; sub < BI_TURBO_SUBSLOTS; ++sub) {
        float sub_acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int b = (sub << 2) + k;
            if (b < L) {
                size_t slot_flat = ((size_t)m << 5) + b;
                float g = dx_out[slot_flat * d1 + d];
                sub_acc += g;
                g_acc += g;
                int tid = (int)tok_ids_u16[slot_flat];
                if (tid > 256) tid = 256;
                atomicAdd(&dtok_emb[(size_t)tid * d1 + d], g);
                atomicAdd(&dpos_emb[(size_t)b * d1 + d], g);
                if (b == 0 && seam_prev3_u16 != nullptr) {
                    int s0 = (int)seam_prev3_u16[(size_t)m * 3 + 0];
                    int s1 = (int)seam_prev3_u16[(size_t)m * 3 + 1];
                    int s2 = (int)seam_prev3_u16[(size_t)m * 3 + 2];
                    if (s0 > 256) s0 = 256;
                    if (s1 > 256) s1 = 256;
                    if (s2 > 256) s2 = 256;
                    atomicAdd(&dseam_emb0[(size_t)s0 * d1 + d], g);
                    atomicAdd(&dseam_emb1[(size_t)s1 * d1 + d], g);
                    atomicAdd(&dseam_emb2[(size_t)s2 * d1 + d], g);
                }
            }
        }
        dz_subslots[((size_t)m * BI_TURBO_SUBSLOTS + sub) * d1 + d] = sub_acc;
    }
    dz_global[(size_t)m * d1 + d] = g_acc;
    atomicAdd(&dlen_emb[(size_t)(L - 1) * d1 + d], g_acc);
}

// -----------------------------------------------------------------------------
// 3B. Active-Byte Compacted Embedder & Adjoint (`[n_act_pad, d1]`, 0 Padding GEMM Rows!)
//     `compact_meta_i32[r]`: `< 0` for tail alignment pad rows, else `(m << 10) | ((L - 1) << 5) | b`.
// -----------------------------------------------------------------------------

__global__ void k_biuice_clause_compact_embed_fwd_f32(
    const int32_t* __restrict__ compact_meta_i32, // [n_act_pad]
    const uint16_t* __restrict__ compact_tok_u16, // [n_act_pad] in 0..=256
    const uint16_t* __restrict__ seam_prev3_u16,  // [n_clauses * 3] in 0..=256
    const float* __restrict__ tok_emb,            // [257, d1]
    const float* __restrict__ pos_emb,            // [32, d1]
    const float* __restrict__ len_emb,            // [32, d1]
    const float* __restrict__ z_subslots,         // [n_clauses, 8 * d1]
    const float* __restrict__ z_global,           // [n_clauses, d1]
    const float* __restrict__ seam_emb0,          // [257, d1]
    const float* __restrict__ seam_emb1,          // [257, d1]
    const float* __restrict__ seam_emb2,          // [257, d1]
    float* __restrict__ x_out,                    // [n_act_pad, d1]
    int n_act_pad,
    int d1)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_act_pad * d1;
    if (idx >= total) return;

    int d = (int)(idx % d1);
    size_t r = idx / d1;
    int32_t meta = compact_meta_i32[r];
    if (meta < 0) {
        x_out[idx] = 0.0f;
        return;
    }

    int b = (int)(meta & 31);
    int lm1 = (int)((meta >> 5) & 31);
    int m = (int)(meta >> 10);

    int tid = (int)compact_tok_u16[r];
    if (tid > 256) tid = 256;
    int sub = b >> 2;

    float val = tok_emb[(size_t)tid * d1 + d]
              + pos_emb[(size_t)b * d1 + d]
              + len_emb[(size_t)lm1 * d1 + d]
              + z_subslots[((size_t)m * BI_TURBO_SUBSLOTS + sub) * d1 + d]
              + z_global[(size_t)m * d1 + d];

    if (b == 0 && seam_prev3_u16 != nullptr) {
        int s0 = (int)seam_prev3_u16[(size_t)m * 3 + 0];
        int s1 = (int)seam_prev3_u16[(size_t)m * 3 + 1];
        int s2 = (int)seam_prev3_u16[(size_t)m * 3 + 2];
        if (s0 > 256) s0 = 256;
        if (s1 > 256) s1 = 256;
        if (s2 > 256) s2 = 256;
        val += seam_emb0[(size_t)s0 * d1 + d]
             + seam_emb1[(size_t)s1 * d1 + d]
             + seam_emb2[(size_t)s2 * d1 + d];
    }

    x_out[idx] = val;
}

__global__ void k_biuice_clause_compact_embed_bwd_f32(
    const uint16_t* __restrict__ compact_tok_u16, // [n_act_pad]
    const int32_t* __restrict__ clause_b_offs,    // [n_clauses + 1]
    const uint16_t* __restrict__ seam_prev3_u16,  // [n_clauses * 3]
    const float* __restrict__ dx_out,             // [n_act_pad, d1]
    float* __restrict__ dtok_emb,                 // [257, d1]
    float* __restrict__ dpos_emb,                 // [32, d1]
    float* __restrict__ dlen_emb,                 // [32, d1]
    float* __restrict__ dz_subslots,              // [n_clauses, 8 * d1]
    float* __restrict__ dz_global,                // [n_clauses, d1]
    float* __restrict__ dseam_emb0,               // [257, d1]
    float* __restrict__ dseam_emb1,               // [257, d1]
    float* __restrict__ dseam_emb2,               // [257, d1]
    int n_clauses,
    int d1)
{
    size_t md = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_md = (size_t)n_clauses * d1;
    if (md >= total_md) return;

    int m = (int)(md / d1);
    int d = (int)(md % d1);
    int b0 = clause_b_offs[m];
    int L = clause_b_offs[m + 1] - b0;
    if (L < 1) L = 1;
    if (L > BI_TURBO_CLAUSE_MAX) L = BI_TURBO_CLAUSE_MAX;

    float g_acc = 0.0f;
    #pragma unroll
    for (int sub = 0; sub < BI_TURBO_SUBSLOTS; ++sub) {
        float sub_acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int b = (sub << 2) + k;
            if (b < L) {
                size_t row = (size_t)(b0 + b);
                float g = dx_out[row * d1 + d];
                sub_acc += g;
                g_acc += g;
                int tid = (int)compact_tok_u16[row];
                if (tid > 256) tid = 256;
                atomicAdd(&dtok_emb[(size_t)tid * d1 + d], g);
                atomicAdd(&dpos_emb[(size_t)b * d1 + d], g);
                if (b == 0 && seam_prev3_u16 != nullptr) {
                    int s0 = (int)seam_prev3_u16[(size_t)m * 3 + 0];
                    int s1 = (int)seam_prev3_u16[(size_t)m * 3 + 1];
                    int s2 = (int)seam_prev3_u16[(size_t)m * 3 + 2];
                    if (s0 > 256) s0 = 256;
                    if (s1 > 256) s1 = 256;
                    if (s2 > 256) s2 = 256;
                    atomicAdd(&dseam_emb0[(size_t)s0 * d1 + d], g);
                    atomicAdd(&dseam_emb1[(size_t)s1 * d1 + d], g);
                    atomicAdd(&dseam_emb2[(size_t)s2 * d1 + d], g);
                }
            }
        }
        dz_subslots[((size_t)m * BI_TURBO_SUBSLOTS + sub) * d1 + d] = sub_acc;
    }
    dz_global[(size_t)m * d1 + d] = g_acc;
    atomicAdd(&dlen_emb[(size_t)(L - 1) * d1 + d], g_acc);
}

// -----------------------------------------------------------------------------
// 4. 1-Warp-Per-(Clause, Head) Register-Resident Fused RoPE + 32x32 Unmasked Bi-Attention
//    - 1 warp (32 lanes, `lane = b in 0..31`) owns ALL 32 byte slots of `(clause m, head h)`!
//    - Reads packed `qkv [n_clauses * 32, 3 * d1]` (`d1 = n_heads * 32`) directly into registers!
//    - Applies Rotary Position Embedding (`RoPE`) in registers, broadcasts keys/values via
//      `__shfl_sync` with ZERO shared memory & ZERO intermediate global buffers!
// -----------------------------------------------------------------------------

__global__ void k_biuice_warp32x32_bi_attn_fwd_f32(
    const float* __restrict__ qkv,           // [n_clauses * 32 or n_act_pad, 3 * d1]
    const int32_t* __restrict__ clause_lens, // [n_clauses] or nullptr
    const int32_t* __restrict__ clause_b_offs,// [n_clauses + 1] or nullptr (compacted layout!)
    float* __restrict__ out,                 // [n_clauses * 32 or n_act_pad, d1]
    float* __restrict__ lse_out,             // [n_clauses * 32 or n_act_pad, n_heads]
    int n_clauses,
    int n_heads,
    float rope_base)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31; // byte slot `b in 0..31`
    int total_warps = n_clauses * n_heads;
    if (warp_id >= total_warps) return;

    int m = warp_id / n_heads;
    int h = warp_id % n_heads;
    int d1 = n_heads * BI_TURBO_HD;

    int base_row = (clause_b_offs != nullptr) ? clause_b_offs[m] : (m << 5);
    int vlen = (clause_b_offs != nullptr)
        ? (clause_b_offs[m + 1] - base_row)
        : ((clause_lens != nullptr) ? clause_lens[m] : BI_TURBO_CLAUSE_MAX);
    if (vlen < 0) vlen = 0;
    if (vlen > BI_TURBO_CLAUSE_MAX) vlen = BI_TURBO_CLAUSE_MAX;

    size_t row = (size_t)base_row + (size_t)lane;
    size_t q_off = row * (3 * (size_t)d1) + (size_t)h * BI_TURBO_HD;
    size_t k_off = q_off + (size_t)d1;
    size_t v_off = q_off + 2 * (size_t)d1;

    float qr[BI_TURBO_HD];
    float kr[BI_TURBO_HD];
    float vr[BI_TURBO_HD];
    float acc[BI_TURBO_HD];

    if (lane < vlen) {
        const float log2_rb = log2f(rope_base);
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            float inv_freq = exp2f(log2_rb * (-0.0625f * (float)p));
            float ang = (float)lane * inv_freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);

            float q0 = qkv[q_off + 2 * p];
            float q1 = qkv[q_off + 2 * p + 1];
            qr[2 * p]     = q0 * cs - q1 * sn;
            qr[2 * p + 1] = q0 * sn + q1 * cs;

            float k0 = qkv[k_off + 2 * p];
            float k1 = qkv[k_off + 2 * p + 1];
            kr[2 * p]     = k0 * cs - k1 * sn;
            kr[2 * p + 1] = k0 * sn + k1 * cs;

            vr[2 * p]     = qkv[v_off + 2 * p];
            vr[2 * p + 1] = qkv[v_off + 2 * p + 1];
        }
    } else {
        #pragma unroll
        for (int d = 0; d < BI_TURBO_HD; ++d) {
            qr[d] = 0.0f;
            kr[d] = 0.0f;
            vr[d] = 0.0f;
        }
    }

    #pragma unroll
    for (int d = 0; d < BI_TURBO_HD; ++d) acc[d] = 0.0f;

    const float scale = rsqrtf(32.0f);
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int j = 0; j < vlen; ++j) {
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < BI_TURBO_HD; ++d) {
            dot += qr[d] * __shfl_sync(0xffffffffu, kr[d], j);
        }
        float score = dot * scale;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (int d = 0; d < BI_TURBO_HD; ++d) {
            acc[d] = acc[d] * alpha + p * __shfl_sync(0xffffffffu, vr[d], j);
        }
        m_max = m_new;
    }

    size_t out_off = row * (size_t)d1 + (size_t)h * BI_TURBO_HD;
    size_t lse_idx = row * (size_t)n_heads + (size_t)h;
    if (lane < vlen && vlen > 0 && l_sum > 0.0f) {
        float inv_l = 1.0f / l_sum;
        #pragma unroll
        for (int d = 0; d < BI_TURBO_HD; ++d) {
            out[out_off + d] = acc[d] * inv_l;
        }
        if (lse_out != nullptr) {
            lse_out[lse_idx] = m_max + logf(fmaxf(l_sum, 1e-30f));
        }
    } else if (clause_b_offs == nullptr) {
        #pragma unroll
        for (int d = 0; d < BI_TURBO_HD; ++d) {
            out[out_off + d] = 0.0f;
        }
        if (lse_out != nullptr) {
            lse_out[lse_idx] = -1e30f;
        }
    }
}

__global__ void k_biuice_warp32x32_bi_attn_bwd_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ out,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    const int32_t* __restrict__ clause_lens,
    const int32_t* __restrict__ clause_b_offs,
    float* __restrict__ dqkv_out, // [n_clauses * 32 or n_act_pad, 3 * d1]
    int n_clauses,
    int n_heads,
    float rope_base)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = n_clauses * n_heads;
    if (warp_id >= total_warps) return;

    int m = warp_id / n_heads;
    int h = warp_id % n_heads;
    int d1 = n_heads * BI_TURBO_HD;

    int base_row = (clause_b_offs != nullptr) ? clause_b_offs[m] : (m << 5);
    int vlen = (clause_b_offs != nullptr)
        ? (clause_b_offs[m + 1] - base_row)
        : ((clause_lens != nullptr) ? clause_lens[m] : BI_TURBO_CLAUSE_MAX);
    if (vlen < 0) vlen = 0;
    if (vlen > BI_TURBO_CLAUSE_MAX) vlen = BI_TURBO_CLAUSE_MAX;

    size_t row = (size_t)base_row + (size_t)lane;
    size_t q_off = row * (3 * (size_t)d1) + (size_t)h * BI_TURBO_HD;
    size_t k_off = q_off + (size_t)d1;
    size_t v_off = q_off + 2 * (size_t)d1;
    size_t out_off = row * (size_t)d1 + (size_t)h * BI_TURBO_HD;
    size_t lse_idx = row * (size_t)n_heads + (size_t)h;

    float qr[BI_TURBO_HD];
    float kr[BI_TURBO_HD];
    float vr[BI_TURBO_HD];
    float dor[BI_TURBO_HD];

    float d_i = 0.0f;
    float lse_i = (lane < vlen && vlen > 0) ? lse[lse_idx] : -1e30f;
    const float log2_rb = log2f(rope_base);

    if (lane < vlen && vlen > 0) {
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            float inv_freq = exp2f(log2_rb * (-0.0625f * (float)p));
            float sn, cs;
            __sincosf((float)lane * inv_freq, &sn, &cs);
            float q0 = qkv[q_off + 2 * p];
            float q1 = qkv[q_off + 2 * p + 1];
            qr[2 * p]     = q0 * cs - q1 * sn;
            qr[2 * p + 1] = q0 * sn + q1 * cs;

            float k0 = qkv[k_off + 2 * p];
            float k1 = qkv[k_off + 2 * p + 1];
            kr[2 * p]     = k0 * cs - k1 * sn;
            kr[2 * p + 1] = k0 * sn + k1 * cs;

            vr[2 * p]     = qkv[v_off + 2 * p];
            vr[2 * p + 1] = qkv[v_off + 2 * p + 1];

            float do0 = dout[out_off + 2 * p];
            float do1 = dout[out_off + 2 * p + 1];
            dor[2 * p]     = do0;
            dor[2 * p + 1] = do1;
            d_i += do0 * out[out_off + 2 * p] + do1 * out[out_off + 2 * p + 1];
        }
    } else {
        #pragma unroll
        for (int d = 0; d < BI_TURBO_HD; ++d) {
            qr[d] = 0.0f;
            kr[d] = 0.0f;
            vr[d] = 0.0f;
            dor[d] = 0.0f;
        }
    }

    const float scale = rsqrtf(32.0f);

    // Phase 1: accumulate dqr[32] and immediately retire to HBM before dkr/dvr live range starts
    {
        float dqr[BI_TURBO_HD];
        #pragma unroll
        for (int d = 0; d < BI_TURBO_HD; ++d) dqr[d] = 0.0f;

        for (int j = 0; j < vlen; ++j) {
            float dot_qk = 0.0f;
            float dot_dov = 0.0f;
            #pragma unroll
            for (int d = 0; d < BI_TURBO_HD; ++d) {
                dot_qk  += qr[d]  * __shfl_sync(0xffffffffu, kr[d], j);
                dot_dov += dor[d] * __shfl_sync(0xffffffffu, vr[d], j);
            }
            float p_ij = (lane < vlen) ? expf(dot_qk * scale - lse_i) : 0.0f;
            float ds_ij = p_ij * (dot_dov - d_i) * scale;
            #pragma unroll
            for (int d = 0; d < BI_TURBO_HD; ++d) {
                dqr[d] += ds_ij * __shfl_sync(0xffffffffu, kr[d], j);
            }
        }

        if (lane < vlen && vlen > 0) {
            #pragma unroll
            for (int p = 0; p < 16; ++p) {
                float inv_freq = exp2f(log2_rb * (-0.0625f * (float)p));
                float sn, cs;
                __sincosf((float)lane * inv_freq, &sn, &cs);
                float dq0 = dqr[2 * p];
                float dq1 = dqr[2 * p + 1];
                dqkv_out[q_off + 2 * p]     =  dq0 * cs + dq1 * sn;
                dqkv_out[q_off + 2 * p + 1] = -dq0 * sn + dq1 * cs;
            }
        } else if (clause_b_offs == nullptr) {
            #pragma unroll
            for (int d = 0; d < BI_TURBO_HD; ++d) {
                dqkv_out[q_off + d] = 0.0f;
            }
        }
    }

    // Phase 2: accumulate dkr[32], dvr[32] with zero register spilling (< 220 live regs)
    float dkr[BI_TURBO_HD];
    float dvr[BI_TURBO_HD];
    #pragma unroll
    for (int d = 0; d < BI_TURBO_HD; ++d) {
        dkr[d] = 0.0f;
        dvr[d] = 0.0f;
    }

    for (int qi = 0; qi < vlen; ++qi) {
        float lse_q = __shfl_sync(0xffffffffu, lse_i, qi);
        float d_q   = __shfl_sync(0xffffffffu, d_i, qi);
        float dot_qk = 0.0f;
        float dot_dov = 0.0f;
        #pragma unroll
        for (int d = 0; d < BI_TURBO_HD; ++d) {
            dot_qk  += __shfl_sync(0xffffffffu, qr[d], qi)  * kr[d];
            dot_dov += __shfl_sync(0xffffffffu, dor[d], qi) * vr[d];
        }
        float p_qi = (lane < vlen) ? expf(dot_qk * scale - lse_q) : 0.0f;
        float ds_qi = p_qi * (dot_dov - d_q) * scale;
        #pragma unroll
        for (int d = 0; d < BI_TURBO_HD; ++d) {
            dkr[d] += ds_qi * __shfl_sync(0xffffffffu, qr[d], qi);
            dvr[d] += p_qi  * __shfl_sync(0xffffffffu, dor[d], qi);
        }
    }

    if (lane < vlen && vlen > 0) {
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            float inv_freq = exp2f(log2_rb * (-0.0625f * (float)p));
            float sn, cs;
            __sincosf((float)lane * inv_freq, &sn, &cs);
            float dk0 = dkr[2 * p];
            float dk1 = dkr[2 * p + 1];
            dqkv_out[k_off + 2 * p]     =  dk0 * cs + dk1 * sn;
            dqkv_out[k_off + 2 * p + 1] = -dk0 * sn + dk1 * cs;

            dqkv_out[v_off + 2 * p]     = dvr[2 * p];
            dqkv_out[v_off + 2 * p + 1] = dvr[2 * p + 1];
        }
    } else if (clause_b_offs == nullptr) {
        #pragma unroll
        for (int d = 0; d < BI_TURBO_HD; ++d) {
            dqkv_out[k_off + d] = 0.0f;
            dqkv_out[v_off + d] = 0.0f;
        }
    }
}

// -----------------------------------------------------------------------------
// 5. 100% GPU Masked Discrete Byte Diffusion Cross-Entropy (`256`-way) &
//    Elastic Clause Byte-Length Cross-Entropy (`32`-way)
// -----------------------------------------------------------------------------

__global__ void k_biuice_masked_byte_ce_fwd_bwd_f32(
    const float* __restrict__ logits256,   // [total_slots, 256]
    const uint8_t* __restrict__ targets_u8,// [total_slots]
    const float* __restrict__ slot_weights,// [total_slots] (>0 on masked active slots, 0 on unmasked/padded)
    int compute_grad,
    float* __restrict__ dlogits_unnorm,    // [total_slots, 256] or nullptr
    double* __restrict__ d_stats,          // [4]: [sum_weighted_nll, sum_weight, sum_raw_nll, cnt_masked]
    int total_slots)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= total_slots) return;

    double w = (double)slot_weights[warp_id];
    size_t base = (size_t)warp_id * 256;
    if (w <= 0.0) {
        if (compute_grad && dlogits_unnorm != nullptr) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                dlogits_unnorm[base + lane + k * 32] = 0.0f;
            }
        }
        return;
    }

    int tgt = (int)targets_u8[warp_id];
    double lg[8];
    double mx = -1e300;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double v = (double)logits256[base + lane + k * 32];
        lg[k] = v;
        if (v > mx) mx = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int hi = __double2hiint(mx);
        int lo = __double2loint(mx);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        double o = __hiloint2double(hi, lo);
        if (o > mx) mx = o;
    }

    double sum_e = 0.0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        sum_e += exp(lg[k] - mx);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int hi = __double2hiint(sum_e);
        int lo = __double2loint(sum_e);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        sum_e += __hiloint2double(hi, lo);
    }

    double lse = mx + log(fmax(sum_e, 1e-300));
    if (lane == 0) {
        double nll = lse - (double)logits256[base + tgt];
        atomicAdd(&d_stats[0], w * nll);
        atomicAdd(&d_stats[1], w);
        atomicAdd(&d_stats[2], nll);
        atomicAdd(&d_stats[3], 1.0);
    }

    if (compute_grad && dlogits_unnorm != nullptr) {
        double inv_sum = 1.0 / fmax(sum_e, 1e-300);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = lane + k * 32;
            double prob = exp(lg[k] - mx) * inv_sum;
            double ind = (c == tgt) ? 1.0 : 0.0;
            dlogits_unnorm[base + c] = (float)(w * (prob - ind));
        }
    }
}

__global__ void k_biuice_len32_ce_fwd_bwd_f32(
    const float* __restrict__ len_logits32, // [n_clauses, 32]
    const int32_t* __restrict__ target_lens,// [n_clauses] in 1..=32
    const float* __restrict__ valid_mask,   // [n_clauses] or nullptr
    int compute_grad,
    float* __restrict__ dlen_unnorm,        // [n_clauses, 32] or nullptr
    double* __restrict__ d_stats,           // [2]: [sum_nll, sum_valid]
    int n_clauses)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_clauses) return;

    double vm = (valid_mask != nullptr) ? (double)valid_mask[warp_id] : 1.0;
    size_t base = (size_t)warp_id * 32;
    if (vm <= 0.0) {
        if (compute_grad && dlen_unnorm != nullptr) {
            dlen_unnorm[base + lane] = 0.0f;
        }
        return;
    }

    int tgt = target_lens[warp_id] - 1;
    if (tgt < 0) tgt = 0;
    if (tgt > 31) tgt = 31;

    double val = (double)len_logits32[base + lane];
    double mx = val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int hi = __double2hiint(mx);
        int lo = __double2loint(mx);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        double o = __hiloint2double(hi, lo);
        if (o > mx) mx = o;
    }
    double ex = exp(val - mx);
    double sum_e = ex;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int hi = __double2hiint(sum_e);
        int lo = __double2loint(sum_e);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        sum_e += __hiloint2double(hi, lo);
    }

    if (lane == 0) {
        double lse = mx + log(fmax(sum_e, 1e-300));
        double nll = lse - (double)len_logits32[base + tgt];
        atomicAdd(&d_stats[0], vm * nll);
        atomicAdd(&d_stats[1], vm);
    }
    if (compute_grad && dlen_unnorm != nullptr) {
        double prob = ex / fmax(sum_e, 1e-300);
        double ind = (lane == tgt) ? 1.0 : 0.0;
        dlen_unnorm[base + lane] = (float)(vm * (prob - ind));
    }
}

// -----------------------------------------------------------------------------
// 6. Stateful O(1) 128-Slot Clause U-MES-KV Inference Read & Causal Block Commit
// -----------------------------------------------------------------------------

__global__ void k_biuice_umes_state_read_f32(
    const float* __restrict__ q_read,   // [bsz * w_blk, 64]
    const float* __restrict__ state_k,  // [bsz, 4, 32, 16]
    const float* __restrict__ state_v,  // [bsz, 4, 32, 16]
    float* __restrict__ y_out,          // [bsz * w_blk, 64]
    int bsz,
    int w_blk)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = bsz * 4;
    if (warp_id >= total_warps) return;

    int b = warp_id >> 2;
    int h = warp_id & 3;
    size_t st_base = (((size_t)b * 4 + h) * 32 + lane) * 16;

    float ks[16];
    float vs[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        ks[d] = state_k[st_base + d];
        vs[d] = state_v[st_base + d];
    }

    const float inv_sqrt_hd = 0.25f;
    for (int j = 0; j < w_blk; ++j) {
        size_t row = (size_t)b * w_blk + j;
        const float* qr = q_read + row * 64 + h * 16;
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) dot += qr[d] * ks[d];
        float score = dot * inv_sqrt_hd;
        float mx = score;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        float ex = expf(score - mx);
        float sm = ex;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, off);
        float alpha = ex / sm;

        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            float val = alpha * vs[d];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffffu, val, off);
            if (lane == d) {
                y_out[row * 64 + h * 16 + d] = val;
            }
        }
    }
}

__global__ void k_biuice_umes_state_commit_f32(
    const float* __restrict__ k_write,       // [bsz * w_blk, 64]
    const float* __restrict__ v_write,       // [bsz * w_blk, 64]
    const float* __restrict__ beta_raw,      // [bsz * w_blk, 4]
    const float* __restrict__ slot_proto,    // [4, 32, 16]
    const int32_t* __restrict__ blk_valid_len,// [bsz] or nullptr
    float* __restrict__ state_k,             // [bsz, 4, 32, 16] in/out
    float* __restrict__ state_v,             // [bsz, 4, 32, 16] in/out
    int bsz,
    int w_blk)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = bsz * 4;
    if (warp_id >= total_warps) return;

    int b = warp_id >> 2;
    int h = warp_id & 3;
    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[b] : w_blk;
    if (vlen > w_blk) vlen = w_blk;

    size_t st_base = (((size_t)b * 4 + h) * 32 + lane) * 16;
    size_t pr_base = ((size_t)h * 32 + lane) * 16;

    float ks[16];
    float vs[16];
    float pr[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        ks[d] = state_k[st_base + d];
        vs[d] = state_v[st_base + d];
        pr[d] = slot_proto[pr_base + d];
    }

    const float inv_sqrt_hd = 0.25f;
    for (int j = 0; j < vlen; ++j) {
        size_t row = (size_t)b * w_blk + j;
        const float* kw = k_write + row * 64 + h * 16;
        const float* vw = v_write + row * 64 + h * 16;
        float beta = 1.0f / (1.0f + expf(-beta_raw[row * 4 + h]));

        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) dot += pr[d] * kw[d];
        float logit = dot * inv_sqrt_hd;
        float mx = logit;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        float ex = expf(logit - mx);
        float sm = ex;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, off);
        float eta = beta * (ex / sm);
        float keep = 1.0f - eta;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            ks[d] = keep * ks[d] + eta * kw[d];
            vs[d] = keep * vs[d] + eta * vw[d];
        }
    }

    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        state_k[st_base + d] = ks[d];
        state_v[st_base + d] = vs[d];
    }
}

// -----------------------------------------------------------------------------
// 7. 100% GPU Zero-Sync Parallel Length Prediction, Low-Confidence + `Utf8Dfa`
//    Remasking (Sweep 1 -> Sweep 2), and Final RFC-3629 `Utf8Dfa` Codepoint Decode!
// -----------------------------------------------------------------------------

__global__ void k_biuice_predict_clause_lens_f32(
    const float* __restrict__ len_logits32,   // [n_clauses, 32]
    const int32_t* __restrict__ pinned_lens,  // [n_clauses] (>0 overrides prediction) or nullptr
    int32_t* __restrict__ out_lens,           // [n_clauses] in [min_len, max_len]
    uint16_t* __restrict__ init_tok_ids_u16,  // [n_clauses * 32] initialized to 256 ([MASK])
    int min_len,
    int max_len,
    int n_clauses)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_clauses) return;

    init_tok_ids_u16[((size_t)warp_id << 5) + lane] = 256u;

    int forced = (pinned_lens != nullptr) ? pinned_lens[warp_id] : 0;
    if (forced > 0) {
        if (lane == 0) {
            int L = forced;
            if (L < 1) L = 1;
            if (L > 32) L = 32;
            out_lens[warp_id] = L;
        }
        return;
    }

    float v = (lane + 1 >= min_len && lane + 1 <= max_len)
        ? len_logits32[(size_t)warp_id * 32 + lane]
        : -1e30f;

    float best_v = v;
    int best_l = lane + 1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int ol   = __shfl_xor_sync(0xffffffffu, best_l, off);
        if (ov > best_v || (ov == best_v && ol < best_l)) {
            best_v = ov;
            best_l = ol;
        }
    }
    if (lane == 0) {
        out_lens[warp_id] = best_l;
    }
}

// 1 warp (32 lanes, `lane = b in 0..31`) per clause `m`:
//   - Enforces MDLM SUBS monotonic carry-over (`prev_tok < 256` stays locked) AND
//     Intra-Codepoint UTF-8 Phase Causality (`Lead -> Cont1 -> Cont2`: a continuation byte
//     is only eligible to lock once its immediately preceding byte was locked in a prior sweep!).
//   - Uses `__ballot_sync` + `__ffs` to bound `max_rem` before any downstream locked lead/ASCII byte,
//     guaranteeing 100% RFC-3629 UTF-8 validity across all intermediate sweeps!
//   - Propagates clause `m`'s tail 3 draft bytes to `seam_prev3_u16[m + 1]` within each `clauses_per_seq` chunk!
__global__ void k_biuice_low_conf_remask_f32(
    const float* __restrict__ logits256,      // [n_clauses * 32, 256]
    const int32_t* __restrict__ clause_lens,  // [n_clauses]
    float remask_ratio,                       // e.g. 0.65 -> 0.32
    float temperature,                        // 0.0 = greedy, >0 = Gumbel min_p
    uint64_t seed,
    int clauses_per_seq,                      // e.g. w_blk (so seam never crosses independent sequences!)
    uint16_t* __restrict__ tok_ids_u16,       // [n_clauses * 32] in/out
    uint16_t* __restrict__ seam_prev3_u16,    // [n_clauses * 3] in/out (slot 0 of seq preserved!)
    int n_clauses)
{
    int m = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (m >= n_clauses) return;

    int L = clause_lens[m];
    if (L < 1) L = 1;
    if (L > 32) L = 32;

    size_t slot_flat = ((size_t)m << 5) + lane;
    uint16_t my_prev_tok = (lane < L) ? tok_ids_u16[slot_flat] : 256u;
    bool is_locked_lead = (lane < L) && (my_prev_tok < 256u) && ((my_prev_tok & 0xC0u) != 0x80u);
    uint32_t locked_lead_mask = __ballot_sync(0xffffffffu, is_locked_lead);

    int dfa_state = 0;
    bool prev_byte_was_locked = false;
    int my_chosen_b = 0x20;
    float my_rank_score = -2.0f;

    for (int b = 0; b < L; ++b) {
        uint32_t after_b = (b < 31) ? (locked_lead_mask >> (b + 1)) : 0u;
        int next_locked_lead = (after_b != 0u) ? (b + 1 + (__ffs(after_b) - 1)) : L;
        int max_rem = (next_locked_lead - 1) - b;
        if (max_rem < 0) max_rem = 0;

        uint16_t prev_b = (uint16_t)__shfl_sync(0xffffffffu, (int)my_prev_tok, b);
        if (prev_b < 256u) {
            int ns = bi_turbo_utf8_dfa_next(dfa_state, (int)prev_b);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                dfa_state = ns;
                prev_byte_was_locked = true;
                if (lane == b) {
                    my_chosen_b = (int)prev_b;
                    my_rank_score = 10.0f; // Monotonic LLaDA/SUBS carry-over lock!
                }
                continue;
            }
        }

        bool phase_ready = (dfa_state == 0) || prev_byte_was_locked;
        const float* row = logits256 + (((size_t)m << 5) + b) * 256;

        float row_mx = -1e34f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = lane + (k << 5);
            int ns = bi_turbo_utf8_dfa_next(dfa_state, c);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                row_mx = fmaxf(row_mx, row[c]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            row_mx = fmaxf(row_mx, __shfl_xor_sync(0xffffffffu, row_mx, off));
        }
        const float min_logit_cut = row_mx - 3.2f;

        float sum_exp = 0.0f;
        float best_sc = -1e34f;
        int best_c = 0x20;
        float best_raw_l = -1e34f;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = lane + (k << 5);
            int ns = bi_turbo_utf8_dfa_next(dfa_state, c);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                float raw_l = row[c];
                sum_exp += expf(raw_l - row_mx);
                if (temperature <= 1e-4f || raw_l >= min_logit_cut) {
                    float sc = raw_l;
                    if (temperature > 1e-4f) {
                        uint64_t h = bi_turbo_splitmix64(
                            seed ^ ((uint64_t)m * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)b * 257ULL + (uint64_t)c)
                        );
                        float u = ((float)((h >> 16) & 0xFFFFFFULL) + 0.5f) / 16777216.0f;
                        float gumbel = -logf(-logf(fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f)));
                        sc = (raw_l / fmaxf(temperature, 0.05f)) + gumbel;
                    }
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_c = c;
                        best_raw_l = raw_l;
                    }
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, off);
            float osc  = __shfl_xor_sync(0xffffffffu, best_sc, off);
            int oc     = __shfl_xor_sync(0xffffffffu, best_c, off);
            float oraw = __shfl_xor_sync(0xffffffffu, best_raw_l, off);
            if (osc > best_sc || (osc == best_sc && oc < best_c)) {
                best_sc = osc;
                best_c = oc;
                best_raw_l = oraw;
            }
        }

        float p_conf = expf(best_raw_l - row_mx) / fmaxf(sum_exp, 1.0f);
        int next_st = bi_turbo_utf8_dfa_next(dfa_state, best_c);
        if (next_st < 0) {
            best_c = 0x20;
            next_st = 0;
            p_conf = 0.0f;
        }
        dfa_state = next_st;
        prev_byte_was_locked = false;

        if (lane == b) {
            my_chosen_b = best_c;
            my_rank_score = phase_ready ? p_conf : -1.0f;
        }
    }

    int num_remask = (int)ceilf(remask_ratio * (float)L);
    if (num_remask >= L) num_remask = L - 1;
    if (num_remask < 0) num_remask = 0;

    int lower_cnt = 0;
    for (int j = 0; j < L; ++j) {
        float rj = __shfl_sync(0xffffffffu, my_rank_score, j);
        if (rj < my_rank_score || (rj == my_rank_score && j < lane)) {
            lower_cnt += 1;
        }
    }

    if (lane >= L || my_rank_score < 0.0f || lower_cnt < num_remask) {
        tok_ids_u16[slot_flat] = 256u; // [MASK]
    } else {
        tok_ids_u16[slot_flat] = (uint16_t)my_chosen_b;
    }

    // Propagate tail 3 draft bytes to clause `m + 1` if inside the same sequence chunk!
    if (seam_prev3_u16 != nullptr && clauses_per_seq > 1 && ((m + 1) % clauses_per_seq) != 0 && (m + 1) < n_clauses) {
        int b_m1 = __shfl_sync(0xffffffffu, my_chosen_b, L - 1);
        int b_m2 = (L >= 2) ? __shfl_sync(0xffffffffu, my_chosen_b, L - 2) : 256;
        int b_m3 = (L >= 3) ? __shfl_sync(0xffffffffu, my_chosen_b, L - 3) : 256;
        if (lane == 0) {
            seam_prev3_u16[(size_t)(m + 1) * 3 + 0] = (uint16_t)b_m1;
            seam_prev3_u16[(size_t)(m + 1) * 3 + 1] = (uint16_t)b_m2;
            seam_prev3_u16[(size_t)(m + 1) * 3 + 2] = (uint16_t)b_m3;
        }
    }
}

// Final 100% GPU RFC-3629 `Utf8Dfa` Codepoint Projection & MDLM SUBS Carry-Over Completion:
//   - 1 warp (32 threads) decodes 1 clause `m` (`8` candidate bytes per lane -> 256 candidates in parallel!).
//   - Preserves already-unmasked valid tokens `tok_ids_u16[m, b] < 256` verbatim (`SUBS carry-over`!)
//     instead of resampling unsupervised logits at unmasked positions!
//   - Guarantees `dfa_state == 0` at start AND `dfa_state == 0` at `out_eff_lens[m]` (`1 <= eff_len <= 32`)!
__global__ void k_biuice_utf8_clause_decode_f32(
    const float* __restrict__ logits256,         // [n_clauses * 32, 256]
    const int32_t* __restrict__ clause_lens,     // [n_clauses]
    const uint16_t* __restrict__ tok_ids_u16,    // [n_clauses * 32] or nullptr
    const uint8_t* __restrict__ pinned_bytes32,  // [n_clauses * 32] or nullptr
    const uint8_t* __restrict__ is_pinned_clause,// [n_clauses] (1 = copy pinned_bytes32 verbatim) or nullptr
    float temperature,
    uint64_t seed,
    uint8_t* __restrict__ out_bytes32,           // [n_clauses * 32]
    int32_t* __restrict__ out_eff_lens,          // [n_clauses]
    int n_clauses)
{
    int m = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (m >= n_clauses) return;

    int eff_len = clause_lens[m];
    if (eff_len < 1) eff_len = 1;
    if (eff_len > 32) eff_len = 32;

    if (is_pinned_clause != nullptr && is_pinned_clause[m] != 0 && pinned_bytes32 != nullptr) {
        out_bytes32[((size_t)m << 5) + lane] = (lane < eff_len) ? pinned_bytes32[((size_t)m << 5) + lane] : 0u;
        if (lane == 0) out_eff_lens[m] = eff_len;
        return;
    }

    uint16_t my_prev_tok = (lane < eff_len && tok_ids_u16 != nullptr)
        ? tok_ids_u16[((size_t)m << 5) + lane]
        : 256u;
    bool is_locked_lead = (lane < eff_len) && (my_prev_tok < 256u) && ((my_prev_tok & 0xC0u) != 0x80u);
    uint32_t locked_lead_mask = __ballot_sync(0xffffffffu, is_locked_lead);

    int dfa_state = 0;
    uint8_t my_out_byte = 0u;

    for (int b = 0; b < eff_len; ++b) {
        uint32_t after_b = (b < 31) ? (locked_lead_mask >> (b + 1)) : 0u;
        int next_locked_lead = (after_b != 0u) ? (b + 1 + (__ffs(after_b) - 1)) : eff_len;
        int max_rem = (next_locked_lead - 1) - b;
        if (max_rem < 0) max_rem = 0;

        uint16_t prev_b = (uint16_t)__shfl_sync(0xffffffffu, (int)my_prev_tok, b);
        if (prev_b < 256u) {
            int ns = bi_turbo_utf8_dfa_next(dfa_state, (int)prev_b);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                dfa_state = ns;
                if (lane == b) {
                    my_out_byte = (uint8_t)prev_b;
                }
                continue;
            }
        }

        const float* row = logits256 + (((size_t)m << 5) + b) * 256;

        // First find warp-wide max raw logit among DFA-valid bytes for min_p nucleus truncation!
        float row_mx = -1e34f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = lane + (k << 5);
            int ns = bi_turbo_utf8_dfa_next(dfa_state, c);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                row_mx = fmaxf(row_mx, row[c]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            row_mx = fmaxf(row_mx, __shfl_xor_sync(0xffffffffu, row_mx, off));
        }
        const float min_logit_cut = row_mx - 3.2f; // min_p ~= exp(-3.2) = 0.041

        float best_sc = -1e34f;
        int best_c = 0x20; // safe ASCII fallback (' ')

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = lane + (k << 5);
            int ns = bi_turbo_utf8_dfa_next(dfa_state, c);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                float raw_l = row[c];
                if (temperature <= 1e-4f || raw_l >= min_logit_cut) {
                    float sc = raw_l;
                    if (temperature > 1e-4f) {
                        uint64_t h = bi_turbo_splitmix64(
                            seed ^ ((uint64_t)m * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)b * 257ULL + (uint64_t)c)
                        );
                        float u = ((float)((h >> 16) & 0xFFFFFFULL) + 0.5f) / 16777216.0f;
                        float gumbel = -logf(-logf(fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f)));
                        sc = (raw_l / fmaxf(temperature, 0.05f)) + gumbel;
                    }
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_c = c;
                    }
                }
            }
        }

        // Warp argmax across all 32 lanes
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float osc = __shfl_xor_sync(0xffffffffu, best_sc, off);
            int oc    = __shfl_xor_sync(0xffffffffu, best_c, off);
            if (osc > best_sc || (osc == best_sc && oc < best_c)) {
                best_sc = osc;
                best_c = oc;
            }
        }

        int next_st = bi_turbo_utf8_dfa_next(dfa_state, best_c);
        if (next_st < 0) {
            best_c = 0x20;
            next_st = 0;
        }
        dfa_state = next_st;
        if (lane == b) {
            my_out_byte = (uint8_t)best_c;
        }
    }

    out_bytes32[((size_t)m << 5) + lane] = my_out_byte;
    if (lane == 0) {
        out_eff_lens[m] = eff_len;
    }
}

// -----------------------------------------------------------------------------
// 8. Zero-Sync GPU Inference Helpers (0 Host Roundtrips Across All Sweeps & Blocks!)
// -----------------------------------------------------------------------------

__global__ void k_biuice_turbo_fourier_td_f32(
    const float* __restrict__ t_in,     // [n_rows]
    const float* __restrict__ d_in,     // [n_rows]
    float* __restrict__ feats_out,      // [n_rows, 16]
    int n_rows)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;

    float t = fminf(fmaxf(t_in[r], 0.0f), 1.0f);
    float d = fminf(fmaxf(d_in[r], 0.0f), 1.0f);
    size_t base = (size_t)r * 16;

    if (t <= 1e-6f) {
        #pragma unroll
        for (int k = 0; k < 16; ++k) feats_out[base + k] = 0.0f;
        return;
    }

    const float pi = 3.14159265358979323846f;
    feats_out[base + 0]  = t;
    feats_out[base + 1]  = d;
    feats_out[base + 2]  = __sinf(pi * t);
    feats_out[base + 3]  = __cosf(pi * t);
    feats_out[base + 4]  = __sinf(2.0f * pi * t);
    feats_out[base + 5]  = __cosf(2.0f * pi * t);
    feats_out[base + 6]  = __sinf(4.0f * pi * t);
    feats_out[base + 7]  = __cosf(4.0f * pi * t);
    feats_out[base + 8]  = __sinf(pi * d);
    feats_out[base + 9]  = __cosf(pi * d);
    feats_out[base + 10] = __sinf(2.0f * pi * d);
    feats_out[base + 11] = __cosf(2.0f * pi * d);
    feats_out[base + 12] = __sinf(4.0f * pi * d);
    feats_out[base + 13] = __cosf(4.0f * pi * d);
    feats_out[base + 14] = t * (1.0f - t);
    feats_out[base + 15] = t - d;
}

__global__ void k_biuice_turbo_mode_softmax_f32(
    const float* __restrict__ logits, // [n_rows, k_hyp]
    float* __restrict__ probs_out,    // [n_rows, k_hyp]
    int n_rows,
    int k_hyp)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;
    size_t base = (size_t)r * k_hyp;
    float mx = -1e30f;
    for (int k = 0; k < k_hyp; ++k) {
        float v = logits[base + k];
        if (v > mx) mx = v;
    }
    float sm = 0.0f;
    for (int k = 0; k < k_hyp; ++k) {
        float e = expf(logits[base + k] - mx);
        probs_out[base + k] = e;
        sm += e;
    }
    float inv = 1.0f / fmaxf(sm, 1e-20f);
    for (int k = 0; k < k_hyp; ++k) {
        probs_out[base + k] *= inv;
    }
}

__global__ void k_biuice_turbo_mode_one_hot_f32(
    const float* __restrict__ logits,   // [n_rows, k_hyp]
    float* __restrict__ one_hot_out,    // [n_rows, k_hyp]
    float temperature,
    uint64_t seed,
    int n_rows,
    int k_hyp)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;
    size_t base = (size_t)r * k_hyp;
    float mx = -1e30f;
    for (int k = 0; k < k_hyp; ++k) {
        float v = logits[base + k];
        if (v > mx) mx = v;
    }
    const float min_cut = mx - 2.5f; // min_p ~= 0.082 mode nucleus filter
    int best_k = 0;
    float best_sc = -1e34f;
    for (int k = 0; k < k_hyp; ++k) {
        float raw_l = logits[base + k];
        if (temperature <= 1e-4f || raw_l >= min_cut) {
            float sc = raw_l;
            if (temperature > 1e-4f) {
                uint64_t h = bi_turbo_splitmix64(
                    seed ^ ((uint64_t)r * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)k * 0xBF58476D1CE4E5B9ULL)
                );
                float u = ((float)((h >> 16) & 0xFFFFFFULL) + 0.5f) / 16777216.0f;
                float gumbel = -logf(-logf(fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f)));
                sc = (raw_l / fmaxf(temperature, 0.05f)) + gumbel;
            }
            if (sc > best_sc) {
                best_sc = sc;
                best_k = k;
            }
        }
        one_hot_out[base + k] = 0.0f;
    }
    one_hot_out[base + best_k] = 1.0f;
}

// Updates unlocked/locked state on GPU after sweep `sw` (`0` host syncs!):
//   - Pinned or already-locked slots (`t_cur[r] <= 1e-6`): keep `z_in` & `z_sc` untouched!
//   - If `is_last_sweep != 0` OR `sigmoid(conf_logit[r]) >= lock_conf_thresh`:
//       lock slot `r`: `z_in[r] = e0_pred[r]`, `z_sc[r] = e0_pred[r]`, `t_cur[r] = 0`, `c_cur[r] = 1`!
//   - Else (still-unlocked slot on intermediate sweep):
//       keep `z_in[r]` at clean base anchor `\mu_j` (`0` Spin(4) overshoot!),
//       smoothly update `z_sc[r] = slerp2(z_sc_prev, e0_pred; sc_blend)` on `(S^3_2)^B`,
//       and advance `t_cur[r] = fmaxf(t_cur[r] - d_step, d_step)`, `c_cur[r] = 0.0f` (matching training Pass 2!).
__global__ void k_biuice_turbo_sweep_update_f32(
    const float* __restrict__ e0_pred,     // [n_rows, n_blocks * 4]
    const float* __restrict__ conf_logits, // [n_rows]
    float* __restrict__ z_in_inout,        // [n_rows, n_blocks * 4]
    float* __restrict__ z_sc_inout,        // [n_rows, n_blocks * 4]
    float* __restrict__ t_cur_inout,       // [n_rows]
    float* __restrict__ d_cur_out,         // [n_rows]
    float* __restrict__ c_cur_inout,       // [n_rows]
    float d_step,
    float lock_conf_thresh,
    int has_prev_sc,
    int is_last_sweep,
    int n_rows,
    int n_blocks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * n_blocks;
    if (idx >= total) return;

    int r = idx / n_blocks;
    int b = idx % n_blocks;
    size_t off = (size_t)idx * 4;

    float t_old = t_cur_inout[r];
    if (t_old <= 1e-6f) {
        if (b == 0) {
            d_cur_out[r] = 0.0f;
            c_cur_inout[r] = 1.0f;
        }
        return;
    }

    float cf = 1.0f / (1.0f + expf(-conf_logits[r]));
    bool do_lock = (is_last_sweep != 0) || (cf >= lock_conf_thresh);

    if (do_lock) {
        z_in_inout[off + 0] = e0_pred[off + 0];
        z_in_inout[off + 1] = e0_pred[off + 1];
        z_in_inout[off + 2] = e0_pred[off + 2];
        z_in_inout[off + 3] = e0_pred[off + 3];
        z_sc_inout[off + 0] = e0_pred[off + 0];
        z_sc_inout[off + 1] = e0_pred[off + 1];
        z_sc_inout[off + 2] = e0_pred[off + 2];
        z_sc_inout[off + 3] = e0_pred[off + 3];
        if (b == 0) {
            t_cur_inout[r] = 0.0f;
            d_cur_out[r] = 0.0f;
            c_cur_inout[r] = 1.0f;
        }
    } else {
        if (!has_prev_sc) {
            z_sc_inout[off + 0] = e0_pred[off + 0];
            z_sc_inout[off + 1] = e0_pred[off + 1];
            z_sc_inout[off + 2] = e0_pred[off + 2];
            z_sc_inout[off + 3] = e0_pred[off + 3];
        } else {
            // Geodesic SLERP blend on (S^3_2)^B between previous self-cond draft and new prediction
            double a0 = (double)z_sc_inout[off + 0];
            double a1 = (double)z_sc_inout[off + 1];
            double a2 = (double)z_sc_inout[off + 2];
            double a3 = (double)z_sc_inout[off + 3];
            double b0 = (double)e0_pred[off + 0];
            double b1 = (double)e0_pred[off + 1];
            double b2 = (double)e0_pred[off + 2];
            double b3 = (double)e0_pred[off + 3];
            double u = 0.125 * ((a0-b0)*(a0-b0) + (a1-b1)*(a1-b1) + (a2-b2)*(a2-b2) + (a3-b3)*(a3-b3));
            const double alpha = 0.65;
            double z0, z1, z2, z3;
            if (u < 1.0e-3 || u > 1.9995) {
                double u0 = (1.0 - alpha) * a0 + alpha * b0;
                double u1 = (1.0 - alpha) * a1 + alpha * b1;
                double u2 = (1.0 - alpha) * a2 + alpha * b2;
                double u3 = (1.0 - alpha) * a3 + alpha * b3;
                double sc = 2.0 / sqrt(u0*u0 + u1*u1 + u2*u2 + u3*u3 + 1e-12);
                z0 = sc * u0; z1 = sc * u1; z2 = sc * u2; z3 = sc * u3;
            } else {
                double theta = acos(1.0 - u);
                double inv_s = 1.0 / sin(theta);
                double wa = sin((1.0 - alpha) * theta) * inv_s;
                double wb = sin(alpha * theta) * inv_s;
                z0 = wa * a0 + wb * b0;
                z1 = wa * a1 + wb * b1;
                z2 = wa * a2 + wb * b2;
                z3 = wa * a3 + wb * b3;
            }
            z_sc_inout[off + 0] = (float)z0;
            z_sc_inout[off + 1] = (float)z1;
            z_sc_inout[off + 2] = (float)z2;
            z_sc_inout[off + 3] = (float)z3;
        }
        if (b == 0) {
            float t_next = fmaxf(t_old - d_step, d_step);
            t_cur_inout[r] = t_next;
            d_cur_out[r] = fminf(d_step, t_next);
            c_cur_inout[r] = 0.0f;
        }
    }
}

__global__ void k_biuice_extract_block_tails_f32(
    const float* __restrict__ z_blk, // [bsz, w_blk, d3]
    float* __restrict__ f_init_out,  // [bsz, d3]
    int bsz,
    int w_blk,
    int d3)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = bsz * d3;
    if (idx >= tot) return;
    int b = idx / d3;
    int d = idx % d3;
    f_init_out[idx] = z_blk[((size_t)b * w_blk + (w_blk - 1)) * d3 + d];
}

// Builds `z_prev_blk [bsz, w_blk, d3]` = `[f_init[b], z_blk[b, 0..w_blk-1]]` directly on GPU (`0` CPU offsets upload!)
__global__ void k_biuice_shift_block_prev_f32(
    const float* __restrict__ z_blk,  // [bsz, w_blk, d3]
    const float* __restrict__ f_init, // [bsz, d3]
    float* __restrict__ z_prev_out,   // [bsz, w_blk, d3]
    int bsz,
    int w_blk,
    int d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)bsz * w_blk * d3;
    if (idx >= tot) return;
    int d = (int)(idx % d3);
    size_t slot = idx / d3;
    int j = (int)(slot % w_blk);
    int b = (int)(slot / w_blk);
    if (j == 0) {
        z_prev_out[idx] = f_init[(size_t)b * d3 + d];
    } else {
        z_prev_out[idx] = z_blk[(slot - 1) * d3 + d];
    }
}

// -----------------------------------------------------------------------------
// 9. Zero-Sync GPU Training Routing Kernels (`0` Mid-Step Host<->Device Syncs!)
// -----------------------------------------------------------------------------

__global__ void k_biuice_pack_flat_to_canvas_f32(
    const float* __restrict__ e_src,          // [nm, d3]
    const int32_t* __restrict__ flat_to_slot, // [nm]
    float* __restrict__ e_canvas_out,         // [n_rows_canvas, d3] (pre-zeroed)
    int nm,
    int d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nm * d3;
    if (idx >= tot) return;
    int m = (int)(idx / d3);
    int d = (int)(idx % d3);
    int slot = flat_to_slot[m];
    e_canvas_out[(size_t)slot * d3 + d] = e_src[idx];
}

__global__ void k_biuice_build_finit_from_canvas_f32(
    const float* __restrict__ e_canvas,       // [bsz * blks_per_seq * w_blk, d3]
    const float* __restrict__ z_bos,          // [d3]
    const int32_t* __restrict__ blk_valid_len,// [bsz * blks_per_seq]
    float* __restrict__ f_init_out,           // [bsz * blks_per_seq, d3]
    int bsz,
    int blks_per_seq,
    int w_blk,
    int d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int n_blks_tot = bsz * blks_per_seq;
    size_t tot = (size_t)n_blks_tot * d3;
    if (idx >= tot) return;
    int g = (int)(idx / d3);
    int d = (int)(idx % d3);
    int g_loc = g % blks_per_seq;
    if (g_loc == 0) {
        f_init_out[idx] = z_bos[d];
    } else if (blk_valid_len[g - 1] >= w_blk) {
        size_t tail_slot = (size_t)(g - 1) * w_blk + (size_t)(w_blk - 1);
        f_init_out[idx] = e_canvas[tail_slot * d3 + d];
    } else {
        f_init_out[idx] = 0.0f;
    }
}

__global__ void k_biuice_tile_mu_canvas_f32(
    const float* __restrict__ mu_sph,        // [BI_MAX_W_BLK, d3]
    float* __restrict__ mu_canvas_out,       // [n_blks_tot * w_blk, d3]
    int n_blks_tot,
    int w_blk,
    int d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)n_blks_tot * w_blk * d3;
    if (idx >= tot) return;
    int d = (int)(idx % d3);
    size_t slot = idx / d3;
    int j = (int)(slot % w_blk);
    mu_canvas_out[idx] = mu_sph[(size_t)j * d3 + d];
}

__global__ void k_biuice_gather_z_surf_fwd_f32(
    const float* __restrict__ z_sel_canvas,   // [n_rows_canvas, d3]
    const float* __restrict__ e_true,         // [nm, d3]
    const float* __restrict__ loss_w,         // [n_rows_canvas]
    const int32_t* __restrict__ flat_to_slot, // [nm]
    float* __restrict__ z_surf_out,           // [nm, d3]
    int nm,
    int d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nm * d3;
    if (idx >= tot) return;
    int m = (int)(idx / d3);
    int d = (int)(idx % d3);
    int slot = flat_to_slot[m];
    z_surf_out[idx] = (loss_w[slot] > 0.0f)
        ? z_sel_canvas[(size_t)slot * d3 + d]
        : e_true[idx];
}

__global__ void k_biuice_scatter_dz_surf_bwd_f32(
    const float* __restrict__ dz_surf_tot,    // [nm, d3]
    const float* __restrict__ loss_w,         // [n_rows_canvas]
    const int32_t* __restrict__ flat_to_slot, // [nm]
    float* __restrict__ dz_sel_canvas_out,    // [n_rows_canvas, d3] (pre-zeroed)
    float* __restrict__ de_true_out,          // [nm, d3]
    int nm,
    int d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nm * d3;
    if (idx >= tot) return;
    int m = (int)(idx / d3);
    int d = (int)(idx % d3);
    int slot = flat_to_slot[m];
    float g = dz_surf_tot[idx];
    if (loss_w[slot] > 0.0f) {
        dz_sel_canvas_out[(size_t)slot * d3 + d] = g;
        de_true_out[idx] = 0.0f;
    } else {
        de_true_out[idx] = g;
    }
}

__global__ void k_biuice_unpack_canvas_add_f32(
    const float* __restrict__ da_canvas,      // [n_rows_canvas, d3]
    const int32_t* __restrict__ flat_to_slot, // [nm]
    float* __restrict__ de_true_inout,        // [nm, d3]
    int nm,
    int d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nm * d3;
    if (idx >= tot) return;
    int m = (int)(idx / d3);
    int d = (int)(idx % d3);
    int slot = flat_to_slot[m];
    de_true_inout[idx] += da_canvas[(size_t)slot * d3 + d];
}

__global__ void k_biuice_reduce_dmu_blocks_f32(
    const float* __restrict__ dmu_canvas,     // [n_blks_tot * w_blk, d3]
    float* __restrict__ dmu_sph_out,          // [max_w_blk, d3] (pre-zeroed)
    int n_blks_tot,
    int w_blk,
    int d3)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = w_blk * d3;
    if (idx >= tot) return;
    int j = idx / d3;
    int d = idx % d3;
    float acc = 0.0f;
    for (int g = 0; g < n_blks_tot; ++g) {
        acc += dmu_canvas[((size_t)g * w_blk + j) * d3 + d];
    }
    dmu_sph_out[(size_t)j * d3 + d] = acc;
}

// =============================================================================
// 8. Zero-Sync General-Vocab Block-Discrete BPE Diffusion (`BD3-BPE`) Kernels
//    Gives the BPE Diffusion competitor 100% GPU embedding, 100% GPU masked
//    cross-entropy (`V <= 32768`, SUBS `p([MASK]) = 0`), and 100% GPU parallel
//    confidence-guided SUBS unmasking with zero PCIe logits transfers!
// =============================================================================

__global__ void k_biuice_bpe_embed_fwd_f32(
    const uint16_t* __restrict__ tok_ids_u16,   // [n_blks * w_blk], 0..V-1 or >= V for [MASK]
    const int32_t* __restrict__ blk_valid_len,  // [n_blks] or nullptr
    const float* __restrict__ tok_emb,          // [V, dim] (weight-tied with LM head!)
    const float* __restrict__ mask_emb,         // [dim]
    const float* __restrict__ pos_emb,          // [w_blk, dim]
    float* __restrict__ x_out,                  // [n_blks * w_blk, dim]
    int n_blks,
    int w_blk,
    int vocab_size,
    int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)n_blks * w_blk * dim;
    if (idx >= tot) return;

    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int j = (int)(row % w_blk);
    int g = (int)(row / w_blk);
    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (j >= vlen) {
        x_out[idx] = 0.0f;
        return;
    }

    int tid = (int)tok_ids_u16[row];
    float te = (tid < vocab_size)
        ? tok_emb[(size_t)tid * dim + d]
        : mask_emb[d];
    x_out[idx] = te + pos_emb[(size_t)j * dim + d];
}

__global__ void k_biuice_bpe_embed_bwd_f32(
    const uint16_t* __restrict__ tok_ids_u16,   // [n_blks * w_blk]
    const int32_t* __restrict__ blk_valid_len,  // [n_blks] or nullptr
    const float* __restrict__ dx_out,           // [n_blks * w_blk, dim]
    float* __restrict__ dtok_emb,               // [V, dim] atomicAdd
    float* __restrict__ dmask_emb,              // [dim] atomicAdd
    float* __restrict__ dpos_emb,               // [w_blk, dim] atomicAdd
    int n_blks,
    int w_blk,
    int vocab_size,
    int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)n_blks * w_blk * dim;
    if (idx >= tot) return;

    int d = (int)(idx % dim);
    size_t row = idx / dim;
    int j = (int)(row % w_blk);
    int g = (int)(row / w_blk);
    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (j >= vlen) return;

    float gval = dx_out[idx];
    int tid = (int)tok_ids_u16[row];
    if (tid < vocab_size) {
        atomicAdd(&dtok_emb[(size_t)tid * dim + d], gval);
    } else {
        atomicAdd(&dmask_emb[d], gval);
    }
    atomicAdd(&dpos_emb[(size_t)j * dim + d], gval);
}

// 1 block (128 threads = 4 warps) per slot `r in [0, total_slots)`.
__global__ void k_biuice_vocab_masked_ce_fwd_bwd_f32(
    const float* __restrict__ logits,          // [total_slots, vocab_size]
    const uint16_t* __restrict__ targets_u16,  // [total_slots] in 0..vocab_size-1
    const float* __restrict__ slot_weights,    // [total_slots] (0 on unmasked/pad slots)
    int compute_grad,
    float* __restrict__ dlogits_unnorm,        // [total_slots, vocab_size] or nullptr
    double* __restrict__ d_stats,              // [4]: [sum_weighted_nll, sum_weight, sum_raw_nll, cnt_masked]
    int total_slots,
    int vocab_size)
{
    int r = blockIdx.x;
    int tid = threadIdx.x;
    if (r >= total_slots) return;

    size_t base = (size_t)r * vocab_size;
    float w = slot_weights[r];
    if (w <= 0.0f) {
        if (compute_grad && dlogits_unnorm != nullptr) {
            for (int c = tid; c < vocab_size; c += 128) {
                dlogits_unnorm[base + c] = 0.0f;
            }
        }
        return;
    }

    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ float smem_mx[4];
    __shared__ double smem_sum[4];

    float local_mx = -1e30f;
    for (int c = tid; c < vocab_size; c += 128) {
        local_mx = fmaxf(local_mx, logits[base + c]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_mx = fmaxf(local_mx, __shfl_xor_sync(0xffffffffu, local_mx, off));
    }
    if (lane == 0) smem_mx[wid] = local_mx;
    __syncthreads();

    float mx = fmaxf(fmaxf(smem_mx[0], smem_mx[1]), fmaxf(smem_mx[2], smem_mx[3]));

    double local_sum = 0.0;
    for (int c = tid; c < vocab_size; c += 128) {
        local_sum += exp((double)logits[base + c] - (double)mx);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int hi = __double2hiint(local_sum);
        int lo = __double2loint(local_sum);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        local_sum += __hiloint2double(hi, lo);
    }
    if (lane == 0) smem_sum[wid] = local_sum;
    __syncthreads();

    double tot_sum = smem_sum[0] + smem_sum[1] + smem_sum[2] + smem_sum[3];
    double lse = (double)mx + log(fmax(tot_sum, 1e-30));

    int tgt = (int)targets_u16[r];
    if (tgt < 0) tgt = 0;
    if (tgt >= vocab_size) tgt = vocab_size - 1;

    if (tid == 0) {
        double nll = lse - (double)logits[base + tgt];
        atomicAdd(&d_stats[0], (double)w * nll);
        atomicAdd(&d_stats[1], (double)w);
        atomicAdd(&d_stats[2], nll);
        atomicAdd(&d_stats[3], 1.0);
    }

    if (compute_grad && dlogits_unnorm != nullptr) {
        for (int c = tid; c < vocab_size; c += 128) {
            double p = exp((double)logits[base + c] - lse);
            double ind = (c == tgt) ? 1.0 : 0.0;
            dlogits_unnorm[base + c] = (float)((double)w * (p - ind));
        }
    }
}

// 100%-GPU MDLM SUBS Slot Candidate Selector (`1 block of 128 threads` per slot `r`):
//   - If `tok_ids_u16[r] < vocab_size` (already unmasked/pinned): preserves verbatim (SUBS Carry-Over!).
//   - If `tok_ids_u16[r] >= vocab_size` (`[MASK]`): samples/argmaxes candidate token in `0..vocab_size-1`
//     with `min_p` truncation (`logit >= mx - 3.0f`) and records its softmax confidence `cand_conf[r]`.
__global__ void k_biuice_bpe_slot_best_f32(
    const float* __restrict__ logits,           // [total_slots, vocab_size]
    const uint16_t* __restrict__ tok_ids_u16,   // [total_slots]
    uint16_t* __restrict__ cand_tok_out,        // [total_slots]
    float* __restrict__ cand_conf_out,          // [total_slots]
    float temperature,
    uint64_t seed,
    int total_slots,
    int vocab_size)
{
    int r = blockIdx.x;
    int tid = threadIdx.x;
    if (r >= total_slots) return;

    uint16_t cur_tok = tok_ids_u16[r];
    if ((int)cur_tok < vocab_size) {
        if (tid == 0) {
            cand_tok_out[r] = cur_tok;
            cand_conf_out[r] = 1.0e30f;
        }
        return;
    }

    size_t base = (size_t)r * vocab_size;
    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ float smem_mx[4];
    __shared__ float smem_sum[4];
    __shared__ float smem_best_sc[4];
    __shared__ int smem_best_id[4];

    float local_mx = -1e30f;
    for (int c = tid; c < vocab_size; c += 128) {
        local_mx = fmaxf(local_mx, logits[base + c]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_mx = fmaxf(local_mx, __shfl_xor_sync(0xffffffffu, local_mx, off));
    }
    if (lane == 0) smem_mx[wid] = local_mx;
    __syncthreads();
    float mx = fmaxf(fmaxf(smem_mx[0], smem_mx[1]), fmaxf(smem_mx[2], smem_mx[3]));

    float local_sum = 0.0f;
    float best_sc = -1e30f;
    int best_c = 0;
    float min_p_floor = mx - 3.0f;

    for (int c = tid; c < vocab_size; c += 128) {
        float lv = logits[base + c];
        local_sum += expf(lv - mx);
        float sc;
        if (temperature <= 1e-4f) {
            sc = lv;
        } else if (lv < min_p_floor) {
            sc = -1e30f;
        } else {
            uint64_t h = seed ^ ((uint64_t)r * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)c * 0xBF58476D1CE4E5B9ULL);
            h ^= h >> 30;
            h *= 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 27;
            h *= 0x94D049BB133111EBULL;
            h ^= h >> 31;
            float u = fminf(fmaxf((float)(h >> 40) * (1.0f / 16777216.0f), 1e-6f), 1.0f - 1e-6f);
            float gumbel = -logf(-logf(u));
            sc = (lv / temperature) + gumbel;
        }
        if (sc > best_sc) {
            best_sc = sc;
            best_c = c;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
        float osc = __shfl_xor_sync(0xffffffffu, best_sc, off);
        int oc = __shfl_xor_sync(0xffffffffu, best_c, off);
        if (osc > best_sc || (osc == best_sc && oc < best_c)) {
            best_sc = osc;
            best_c = oc;
        }
    }
    if (lane == 0) {
        smem_sum[wid] = local_sum;
        smem_best_sc[wid] = best_sc;
        smem_best_id[wid] = best_c;
    }
    __syncthreads();

    if (tid == 0) {
        float tot_sum = fmaxf(smem_sum[0] + smem_sum[1] + smem_sum[2] + smem_sum[3], 1e-20f);
        float win_sc = smem_best_sc[0];
        int win_id = smem_best_id[0];
        for (int w = 1; w < 4; ++w) {
            if (smem_best_sc[w] > win_sc || (smem_best_sc[w] == win_sc && smem_best_id[w] < win_id)) {
                win_sc = smem_best_sc[w];
                win_id = smem_best_id[w];
            }
        }
        cand_tok_out[r] = (uint16_t)win_id;
        cand_conf_out[r] = expf(logits[base + win_id] - mx) / tot_sum;
    }
}

// 1 thread-block (64 threads) per block `g in [0, n_blks)` (`w_blk <= 64`):
// Commits the top-confidence `quota` remaining `[MASK]` tokens in parallel on GPU!
__global__ void k_biuice_bpe_block_commit_quota_f32(
    uint16_t* __restrict__ tok_ids_u16,         // [n_blks * w_blk] in-place update!
    const uint16_t* __restrict__ cand_tok,      // [n_blks * w_blk]
    const float* __restrict__ cand_conf,        // [n_blks * w_blk]
    const int32_t* __restrict__ blk_valid_len,  // [n_blks] or nullptr
    int steps_remaining,                        // >= 1 (1 = commit all remaining masked slots!)
    int n_blks,
    int w_blk,
    int vocab_size)
{
    int g = blockIdx.x;
    int j = threadIdx.x;
    if (g >= n_blks || j >= 64) return;

    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;
    if (vlen > 64) vlen = 64;

    __shared__ float s_conf[64];
    __shared__ int s_masked[64];

    size_t r = (size_t)g * w_blk + j;
    int is_m = (j < vlen && (int)tok_ids_u16[r] >= vocab_size) ? 1 : 0;
    s_masked[j] = is_m;
    s_conf[j] = is_m ? cand_conf[r] : -1.0e30f;
    __syncthreads();

    if (is_m == 0) return;

    int m_rem = 0;
    for (int k = 0; k < vlen; ++k) m_rem += s_masked[k];
    int s_left = (steps_remaining > 1) ? steps_remaining : 1;
    int quota = (s_left <= 1) ? m_rem : ((m_rem + s_left - 1) / s_left);
    if (quota < 1) quota = 1;

    float my_c = s_conf[j];
    int higher = 0;
    for (int k = 0; k < vlen; ++k) {
        if (s_masked[k]) {
            float kc = s_conf[k];
            if (kc > my_c || (kc == my_c && k < j)) {
                higher += 1;
            }
        }
    }
    if (higher < quota) {
        tok_ids_u16[r] = cand_tok[r];
    }
}

// =============================================================================
// 9. Bi-UICE Turbo v0.5: Zero-Leakage Masked-Byte Bottom-Up Evidence Pooler
//    Strictly reads ONLY `compact_tok_u16` (`< 256` visible bytes; `>= 256` [MASK]
//    is skipped with 0 target access!) so partially unmasked byte canvases
//    condition Tier-3 macro latents bidirectionally across the 32-clause block.
// =============================================================================

__global__ void k_biuice_masked_evidence_pool_fwd_f32(
    const uint16_t* __restrict__ compact_tok_u16, // [n_act_pad], 0..255 visible, 256 = [MASK]
    const int32_t* __restrict__ clause_b_offs,    // [n_clauses + 1]
    const float* __restrict__ obs_tok_emb,        // [256, d1]
    const float* __restrict__ obs_pos_emb,        // [32, d1]
    float* __restrict__ h_obs_out,                // [n_clauses, d1]
    float* __restrict__ vis_frac_out,             // [n_clauses]
    int n_clauses,
    int d1)
{
    size_t md = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_md = (size_t)n_clauses * d1;
    if (md >= total_md) return;

    int m = (int)(md / d1);
    int d = (int)(md % d1);
    int b0 = clause_b_offs[m];
    int len_m = clause_b_offs[m + 1] - b0;
    if (len_m < 1) len_m = 1;
    if (len_m > BI_TURBO_CLAUSE_MAX) len_m = BI_TURBO_CLAUSE_MAX;

    float sum_val = 0.0f;
    int vis_cnt = 0;
    for (int b = 0; b < len_m; ++b) {
        int tid = (int)compact_tok_u16[b0 + b];
        if (tid < 256) {
            sum_val += obs_tok_emb[(size_t)tid * d1 + d]
                     + obs_pos_emb[(size_t)b * d1 + d];
            vis_cnt += 1;
        }
    }

    h_obs_out[md] = (vis_cnt > 0) ? (sum_val / (float)vis_cnt) : 0.0f;
    if (d == 0) {
        vis_frac_out[m] = (float)vis_cnt / (float)len_m;
    }
}

__global__ void k_biuice_masked_evidence_pool_bwd_f32(
    const uint16_t* __restrict__ compact_tok_u16, // [n_act_pad]
    const int32_t* __restrict__ clause_b_offs,    // [n_clauses + 1]
    const float* __restrict__ dh_obs,             // [n_clauses, d1]
    float* __restrict__ dobs_tok_emb,             // [256, d1] atomicAdd
    float* __restrict__ dobs_pos_emb,             // [32, d1] atomicAdd
    int n_clauses,
    int d1)
{
    size_t md = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_md = (size_t)n_clauses * d1;
    if (md >= total_md) return;

    int m = (int)(md / d1);
    int d = (int)(md % d1);
    int b0 = clause_b_offs[m];
    int len_m = clause_b_offs[m + 1] - b0;
    if (len_m < 1) len_m = 1;
    if (len_m > BI_TURBO_CLAUSE_MAX) len_m = BI_TURBO_CLAUSE_MAX;

    int vis_cnt = 0;
    for (int b = 0; b < len_m; ++b) {
        if ((int)compact_tok_u16[b0 + b] < 256) {
            vis_cnt += 1;
        }
    }
    if (vis_cnt <= 0) return;

    float g = dh_obs[md] / (float)vis_cnt;
    for (int b = 0; b < len_m; ++b) {
        int tid = (int)compact_tok_u16[b0 + b];
        if (tid < 256) {
            atomicAdd(&dobs_tok_emb[(size_t)tid * d1 + d], g);
            atomicAdd(&dobs_pos_emb[(size_t)b * d1 + d], g);
        }
    }
}

__global__ void k_biuice_init_evidence_canvas_f32(
    const float* __restrict__ mu_canvas,  // [n_rows_canvas, d3]
    float* __restrict__ e_obs_canvas_out, // [n_rows_canvas, d3]
    float* __restrict__ alpha_out,        // [n_rows_canvas]
    float* __restrict__ t_out,            // [n_rows_canvas]
    float* __restrict__ d_out,            // [n_rows_canvas]
    float* __restrict__ c_out,            // [n_rows_canvas]
    float* __restrict__ loss_w_out,       // [n_rows_canvas]
    float* __restrict__ valid_out,        // [n_rows_canvas]
    int n_rows_canvas,
    int d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)n_rows_canvas * d3;
    if (idx >= tot) return;
    e_obs_canvas_out[idx] = mu_canvas[idx];
    if ((idx % d3) == 0) {
        size_t r = idx / d3;
        alpha_out[r] = 0.0f;
        t_out[r] = 1.0f;
        d_out[r] = 1.0f;
        c_out[r] = 0.0f;
        loss_w_out[r] = 0.0f;
        valid_out[r] = 0.0f;
    }
}

__global__ void k_biuice_scatter_evidence_canvas_f32(
    const float* __restrict__ e_obs,          // [nm, d3]
    const float* __restrict__ vis_frac,       // [nm]
    const int32_t* __restrict__ flat_to_slot, // [nm]
    float max_alpha,
    float inv_sweeps,
    float* __restrict__ e_obs_canvas_out,     // [n_rows_canvas, d3]
    float* __restrict__ alpha_out,            // [n_rows_canvas]
    float* __restrict__ t_out,                // [n_rows_canvas]
    float* __restrict__ d_out,                // [n_rows_canvas]
    float* __restrict__ c_out,                // [n_rows_canvas]
    float* __restrict__ loss_w_out,           // [n_rows_canvas]
    float* __restrict__ valid_out,            // [n_rows_canvas]
    int nm,
    int d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nm * d3;
    if (idx >= tot) return;
    int m = (int)(idx / d3);
    int d = (int)(idx % d3);
    int slot = flat_to_slot[m];
    e_obs_canvas_out[(size_t)slot * d3 + d] = e_obs[idx];
    if (d == 0) {
        float vf = fminf(fmaxf(vis_frac[m], 0.0f), 1.0f);
        float alpha = max_alpha * vf;
        float rem_t = fmaxf(1.0f - alpha, 0.0f);
        alpha_out[slot] = alpha;
        t_out[slot] = rem_t;
        d_out[slot] = rem_t * inv_sweeps;
        c_out[slot] = alpha;
        loss_w_out[slot] = 1.0f;
        valid_out[slot] = 1.0f;
    }
}

__global__ void k_biuice_gather_evidence_canvas_bwd_f32(
    const float* __restrict__ de_obs_canvas,  // [n_rows_canvas, d3]
    const int32_t* __restrict__ flat_to_slot, // [nm]
    float* __restrict__ de_obs_out,           // [nm, d3]
    int nm,
    int d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)nm * d3;
    if (idx >= tot) return;
    int m = (int)(idx / d3);
    int d = (int)(idx % d3);
    int slot = flat_to_slot[m];
    de_obs_out[idx] = de_obs_canvas[(size_t)slot * d3 + d];
}

// =============================================================================
// 11. Bi-UICE Turbo v0.6: 4-Byte Micro-Slot Causal Bilinear FiLM Head (`k = b & 3`)
//     Eliminates the UTF-8 Intra-Codepoint Byte Factorization Tax with ZERO BPE
//     vocabulary (`772 = 4 + 3 * 256` rows) and ZERO cross-slot / non-causal leak.
// =============================================================================

__global__ void k_biuice_phase4_film_fwd_f32(
    const float* __restrict__ h_base,          // [total_rows, d1]
    const uint8_t* __restrict__ targets_u8,    // [total_rows]
    const int32_t* __restrict__ compact_meta,  // [total_rows] (or nullptr for uncompacted [nm*32])
    const int32_t* __restrict__ clause_lens,   // [n_clauses] (used when compact_meta == nullptr)
    const float* __restrict__ gate_emb,        // [772, d1]
    const float* __restrict__ shift_emb,       // [772, d1]
    float* __restrict__ h_coupled_out,         // [total_rows, d1]
    float* __restrict__ tanh_g_out,            // [total_rows, d1] or nullptr
    int total_rows,
    int d1)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)total_rows * d1;
    if (idx >= tot) return;

    int row = (int)(idx / d1);
    int d = (int)(idx % d1);
    int b = 0;
    if (compact_meta != nullptr) {
        int meta = compact_meta[row];
        if (meta < 0) {
            h_coupled_out[idx] = 0.0f;
            if (tanh_g_out != nullptr) tanh_g_out[idx] = 0.0f;
            return;
        }
        b = meta & 31;
    } else {
        int m = row >> 5;
        b = row & 31;
        int vlen = (clause_lens != nullptr) ? clause_lens[m] : 32;
        if (b >= vlen) {
            h_coupled_out[idx] = 0.0f;
            if (tanh_g_out != nullptr) tanh_g_out[idx] = 0.0f;
            return;
        }
    }

    int k = b & 3;
    float g = gate_emb[(size_t)k * d1 + d];
    float s = shift_emb[(size_t)k * d1 + d];
    if (k >= 1) {
        int x1 = (int)targets_u8[row - 1];
        g += gate_emb[(size_t)(4 + x1) * d1 + d];
        s += shift_emb[(size_t)(4 + x1) * d1 + d];
    }
    if (k >= 2) {
        int x2 = (int)targets_u8[row - 2];
        g += gate_emb[(size_t)(260 + x2) * d1 + d];
        s += shift_emb[(size_t)(260 + x2) * d1 + d];
    }
    if (k >= 3) {
        int x3 = (int)targets_u8[row - 3];
        g += gate_emb[(size_t)(516 + x3) * d1 + d];
        s += shift_emb[(size_t)(516 + x3) * d1 + d];
    }

    float th = tanhf(g);
    if (tanh_g_out != nullptr) {
        tanh_g_out[idx] = th;
    }
    h_coupled_out[idx] = h_base[idx] * (1.0f + th) + s;
}

__global__ void k_biuice_phase4_film_bwd_f32(
    const float* __restrict__ dh_coupled,      // [total_rows, d1]
    const float* __restrict__ h_base,          // [total_rows, d1]
    const float* __restrict__ tanh_g,          // [total_rows, d1]
    const uint8_t* __restrict__ targets_u8,    // [total_rows]
    const int32_t* __restrict__ compact_meta,  // [total_rows] or nullptr
    const int32_t* __restrict__ clause_lens,   // [n_clauses] or nullptr
    float* __restrict__ dh_base_out,           // [total_rows, d1]
    float* __restrict__ dgate_emb,             // [772, d1] atomicAdd
    float* __restrict__ dshift_emb,            // [772, d1] atomicAdd
    int total_rows,
    int d1)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)total_rows * d1;
    if (idx >= tot) return;

    int row = (int)(idx / d1);
    int d = (int)(idx % d1);
    int b = 0;
    if (compact_meta != nullptr) {
        int meta = compact_meta[row];
        if (meta < 0) {
            dh_base_out[idx] = 0.0f;
            return;
        }
        b = meta & 31;
    } else {
        int m = row >> 5;
        b = row & 31;
        int vlen = (clause_lens != nullptr) ? clause_lens[m] : 32;
        if (b >= vlen) {
            dh_base_out[idx] = 0.0f;
            return;
        }
    }

    float dy = dh_coupled[idx];
    float th = tanh_g[idx];
    dh_base_out[idx] = dy * (1.0f + th);
    float dg = dy * h_base[idx] * (1.0f - th * th);
    float ds = dy;

    int k = b & 3;
    atomicAdd(&dgate_emb[(size_t)k * d1 + d], dg);
    atomicAdd(&dshift_emb[(size_t)k * d1 + d], ds);
    if (k >= 1) {
        int x1 = (int)targets_u8[row - 1];
        atomicAdd(&dgate_emb[(size_t)(4 + x1) * d1 + d], dg);
        atomicAdd(&dshift_emb[(size_t)(4 + x1) * d1 + d], ds);
    }
    if (k >= 2) {
        int x2 = (int)targets_u8[row - 2];
        atomicAdd(&dgate_emb[(size_t)(260 + x2) * d1 + d], dg);
        atomicAdd(&dshift_emb[(size_t)(260 + x2) * d1 + d], ds);
    }
    if (k >= 3) {
        int x3 = (int)targets_u8[row - 3];
        atomicAdd(&dgate_emb[(size_t)(516 + x3) * d1 + d], dg);
        atomicAdd(&dshift_emb[(size_t)(516 + x3) * d1 + d], ds);
    }
}

__global__ void k_biuice_phase4_low_conf_remask_f32(
    const float* __restrict__ h_base,            // [n_clauses * 32, d1]
    const float* __restrict__ gate_emb,          // [772, d1]
    const float* __restrict__ shift_emb,         // [772, d1]
    const float* __restrict__ w_byte_head,       // [256, d1]
    const int32_t* __restrict__ clause_lens,     // [n_clauses]
    float remask_ratio,
    float temperature,
    uint64_t seed,
    int clauses_per_seq,
    uint16_t* __restrict__ tok_ids_u16,          // [n_clauses * 32] in/out
    uint16_t* __restrict__ seam_prev3_u16,       // [n_clauses * 3] in/out or nullptr
    int n_clauses,
    int d1)
{
    extern __shared__ float smem_all[];
    int warp_local = threadIdx.x >> 5;
    float* smem_h = smem_all + (size_t)warp_local * d1;

    int m = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (m >= n_clauses) return;

    int L = clause_lens[m];
    if (L < 1) L = 1;
    if (L > 32) L = 32;

    size_t slot_flat = ((size_t)m << 5) + lane;
    uint16_t my_prev_tok = (lane < L) ? tok_ids_u16[slot_flat] : 256u;
    bool is_locked_lead = (lane < L) && (my_prev_tok < 256u) && ((my_prev_tok & 0xC0u) != 0x80u);
    uint32_t locked_lead_mask = __ballot_sync(0xffffffffu, is_locked_lead);

    int dfa_state = 0;
    int my_chosen_b = 0x20;
    float my_byte_conf = 0.0f;

    for (int b = 0; b < L; ++b) {
        uint32_t after_b = (b < 31) ? (locked_lead_mask >> (b + 1)) : 0u;
        int next_locked_lead = (after_b != 0u) ? (b + 1 + (__ffs(after_b) - 1)) : L;
        int max_rem = (next_locked_lead - 1) - b;
        if (max_rem < 0) max_rem = 0;

        uint16_t prev_b = (uint16_t)__shfl_sync(0xffffffffu, (int)my_prev_tok, b);
        if (prev_b < 256u) {
            int ns = bi_turbo_utf8_dfa_next(dfa_state, (int)prev_b);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                dfa_state = ns;
                if (lane == b) {
                    my_chosen_b = (int)prev_b;
                    my_byte_conf = 10.0f;
                }
                continue;
            }
        }

        int ph_k = b & 3;
        int x1 = (ph_k >= 1) ? __shfl_sync(0xffffffffu, my_chosen_b, b - 1) : 0;
        int x2 = (ph_k >= 2) ? __shfl_sync(0xffffffffu, my_chosen_b, b - 2) : 0;
        int x3 = (ph_k >= 3) ? __shfl_sync(0xffffffffu, my_chosen_b, b - 3) : 0;
        const float* hb_row = h_base + (((size_t)m << 5) + b) * d1;
        for (int d = lane; d < d1; d += 32) {
            float g = gate_emb[(size_t)ph_k * d1 + d];
            float s = shift_emb[(size_t)ph_k * d1 + d];
            if (ph_k >= 1) {
                g += gate_emb[(size_t)(4 + x1) * d1 + d];
                s += shift_emb[(size_t)(4 + x1) * d1 + d];
            }
            if (ph_k >= 2) {
                g += gate_emb[(size_t)(260 + x2) * d1 + d];
                s += shift_emb[(size_t)(260 + x2) * d1 + d];
            }
            if (ph_k >= 3) {
                g += gate_emb[(size_t)(516 + x3) * d1 + d];
                s += shift_emb[(size_t)(516 + x3) * d1 + d];
            }
            smem_h[d] = hb_row[d] * (1.0f + tanhf(g)) + s;
        }
        __syncwarp();

        float raw_vals[8];
        float row_mx = -1e34f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int c = lane + (r << 5);
            const float* wh = w_byte_head + (size_t)c * d1;
            float acc = 0.0f;
            for (int d = 0; d < d1; ++d) {
                acc += wh[d] * smem_h[d];
            }
            raw_vals[r] = acc;
            int ns = bi_turbo_utf8_dfa_next(dfa_state, c);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                row_mx = fmaxf(row_mx, acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            row_mx = fmaxf(row_mx, __shfl_xor_sync(0xffffffffu, row_mx, off));
        }
        const float min_logit_cut = row_mx - 3.2f;

        float sum_exp = 0.0f;
        float best_sc = -1e34f;
        int best_c = 0x20;
        float best_raw_l = -1e34f;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int c = lane + (r << 5);
            int ns = bi_turbo_utf8_dfa_next(dfa_state, c);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                float raw_l = raw_vals[r];
                sum_exp += expf(raw_l - row_mx);
                if (temperature <= 1e-4f || raw_l >= min_logit_cut) {
                    float sc = raw_l;
                    if (temperature > 1e-4f) {
                        uint64_t h = bi_turbo_splitmix64(
                            seed ^ ((uint64_t)m * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)b * 257ULL + (uint64_t)c)
                        );
                        float u = ((float)((h >> 16) & 0xFFFFFFULL) + 0.5f) / 16777216.0f;
                        float gumbel = -logf(-logf(fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f)));
                        sc = (raw_l / fmaxf(temperature, 0.05f)) + gumbel;
                    }
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_c = c;
                        best_raw_l = raw_l;
                    }
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, off);
            float osc  = __shfl_xor_sync(0xffffffffu, best_sc, off);
            int oc     = __shfl_xor_sync(0xffffffffu, best_c, off);
            float oraw = __shfl_xor_sync(0xffffffffu, best_raw_l, off);
            if (osc > best_sc || (osc == best_sc && oc < best_c)) {
                best_sc = osc;
                best_c = oc;
                best_raw_l = oraw;
            }
        }

        float p_conf = expf(best_raw_l - row_mx) / fmaxf(sum_exp, 1.0f);
        int next_st = bi_turbo_utf8_dfa_next(dfa_state, best_c);
        if (next_st < 0) {
            best_c = 0x20;
            next_st = 0;
            p_conf = 0.0f;
        }
        dfa_state = next_st;
        if (lane == b) {
            my_chosen_b = best_c;
            my_byte_conf = p_conf;
        }
        __syncwarp();
    }

    // 4-Byte Micro-Slot Atomic Remasking (aligns inference remasking 1-to-1 with 4-byte micro-slot MDLM!)
    int n_slots = (L + 3) >> 2;
    int my_q = lane >> 2;
    float my_slot_conf = -1.0f;
    if (my_q < n_slots) {
        int b0 = my_q << 2;
        int b1 = (b0 + 4 < L) ? (b0 + 4) : L;
        float c_acc = 0.0f;
        for (int j = b0; j < b1; ++j) {
            c_acc += __shfl_sync(0xffffffffu, my_byte_conf, j);
        }
        my_slot_conf = c_acc / (float)(b1 - b0);
    }

    int num_remask_q = (int)ceilf(remask_ratio * (float)n_slots);
    if (num_remask_q >= n_slots) num_remask_q = n_slots - 1;
    if (num_remask_q < 0) num_remask_q = 0;

    int lower_q_cnt = 0;
    for (int q = 0; q < n_slots; ++q) {
        float rq = __shfl_sync(0xffffffffu, my_slot_conf, q << 2);
        if (rq < my_slot_conf || (rq == my_slot_conf && q < my_q)) {
            lower_q_cnt += 1;
        }
    }

    uint16_t final_tok = 256u;
    if (lane < L && my_slot_conf >= 0.0f && lower_q_cnt >= num_remask_q) {
        final_tok = (uint16_t)my_chosen_b;
    }
    tok_ids_u16[slot_flat] = final_tok;

    // Propagate tail 3 committed bytes to clause `m + 1` ONLY where committed (`256` if remasked!)
    if (seam_prev3_u16 != nullptr && clauses_per_seq > 1 && ((m + 1) % clauses_per_seq) != 0 && (m + 1) < n_clauses) {
        int t_m1 = __shfl_sync(0xffffffffu, (int)final_tok, L - 1);
        int t_m2 = (L >= 2) ? __shfl_sync(0xffffffffu, (int)final_tok, L - 2) : 256;
        int t_m3 = (L >= 3) ? __shfl_sync(0xffffffffu, (int)final_tok, L - 3) : 256;
        if (lane == 0) {
            seam_prev3_u16[(size_t)(m + 1) * 3 + 0] = (uint16_t)t_m1;
            seam_prev3_u16[(size_t)(m + 1) * 3 + 1] = (uint16_t)t_m2;
            seam_prev3_u16[(size_t)(m + 1) * 3 + 2] = (uint16_t)t_m3;
        }
    }
}

__global__ void k_biuice_phase4_utf8_decode_f32(
    const float* __restrict__ h_base,            // [n_clauses * 32, d1]
    const float* __restrict__ gate_emb,          // [772, d1]
    const float* __restrict__ shift_emb,         // [772, d1]
    const float* __restrict__ w_byte_head,       // [256, d1]
    const int32_t* __restrict__ clause_lens,     // [n_clauses]
    const uint16_t* __restrict__ tok_ids_u16,    // [n_clauses * 32] or nullptr
    const uint8_t* __restrict__ pinned_bytes32,  // [n_clauses * 32] or nullptr
    const uint8_t* __restrict__ is_pinned_clause,// [n_clauses] or nullptr
    float temperature,
    uint64_t seed,
    uint8_t* __restrict__ out_bytes32,           // [n_clauses * 32]
    int32_t* __restrict__ out_eff_lens,          // [n_clauses]
    int n_clauses,
    int d1)
{
    extern __shared__ float smem_all[];
    int warp_local = threadIdx.x >> 5;
    float* smem_h = smem_all + (size_t)warp_local * d1;

    int m = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (m >= n_clauses) return;

    int eff_len = clause_lens[m];
    if (eff_len < 1) eff_len = 1;
    if (eff_len > 32) eff_len = 32;

    if (is_pinned_clause != nullptr && is_pinned_clause[m] != 0 && pinned_bytes32 != nullptr) {
        out_bytes32[((size_t)m << 5) + lane] = (lane < eff_len) ? pinned_bytes32[((size_t)m << 5) + lane] : 0u;
        if (lane == 0) out_eff_lens[m] = eff_len;
        return;
    }

    uint16_t my_prev_tok = (lane < eff_len && tok_ids_u16 != nullptr)
        ? tok_ids_u16[((size_t)m << 5) + lane]
        : 256u;
    bool is_locked_lead = (lane < eff_len) && (my_prev_tok < 256u) && ((my_prev_tok & 0xC0u) != 0x80u);
    uint32_t locked_lead_mask = __ballot_sync(0xffffffffu, is_locked_lead);

    int dfa_state = 0;
    uint8_t my_out_byte = 0u;

    for (int b = 0; b < eff_len; ++b) {
        uint32_t after_b = (b < 31) ? (locked_lead_mask >> (b + 1)) : 0u;
        int next_locked_lead = (after_b != 0u) ? (b + 1 + (__ffs(after_b) - 1)) : eff_len;
        int max_rem = (next_locked_lead - 1) - b;
        if (max_rem < 0) max_rem = 0;

        uint16_t prev_b = (uint16_t)__shfl_sync(0xffffffffu, (int)my_prev_tok, b);
        if (prev_b < 256u) {
            int ns = bi_turbo_utf8_dfa_next(dfa_state, (int)prev_b);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                dfa_state = ns;
                if (lane == b) {
                    my_out_byte = (uint8_t)prev_b;
                }
                continue;
            }
        }

        int ph_k = b & 3;
        int x1 = (ph_k >= 1) ? (int)__shfl_sync(0xffffffffu, (int)my_out_byte, b - 1) : 0;
        int x2 = (ph_k >= 2) ? (int)__shfl_sync(0xffffffffu, (int)my_out_byte, b - 2) : 0;
        int x3 = (ph_k >= 3) ? (int)__shfl_sync(0xffffffffu, (int)my_out_byte, b - 3) : 0;
        const float* hb_row = h_base + (((size_t)m << 5) + b) * d1;
        for (int d = lane; d < d1; d += 32) {
            float g = gate_emb[(size_t)ph_k * d1 + d];
            float s = shift_emb[(size_t)ph_k * d1 + d];
            if (ph_k >= 1) {
                g += gate_emb[(size_t)(4 + x1) * d1 + d];
                s += shift_emb[(size_t)(4 + x1) * d1 + d];
            }
            if (ph_k >= 2) {
                g += gate_emb[(size_t)(260 + x2) * d1 + d];
                s += shift_emb[(size_t)(260 + x2) * d1 + d];
            }
            if (ph_k >= 3) {
                g += gate_emb[(size_t)(516 + x3) * d1 + d];
                s += shift_emb[(size_t)(516 + x3) * d1 + d];
            }
            smem_h[d] = hb_row[d] * (1.0f + tanhf(g)) + s;
        }
        __syncwarp();

        float raw_vals[8];
        float row_mx = -1e34f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int c = lane + (r << 5);
            const float* wh = w_byte_head + (size_t)c * d1;
            float acc = 0.0f;
            for (int d = 0; d < d1; ++d) {
                acc += wh[d] * smem_h[d];
            }
            raw_vals[r] = acc;
            int ns = bi_turbo_utf8_dfa_next(dfa_state, c);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                row_mx = fmaxf(row_mx, acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            row_mx = fmaxf(row_mx, __shfl_xor_sync(0xffffffffu, row_mx, off));
        }
        const float min_logit_cut = row_mx - 3.2f;

        float best_sc = -1e34f;
        int best_c = 0x20;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int c = lane + (r << 5);
            int ns = bi_turbo_utf8_dfa_next(dfa_state, c);
            if (ns >= 0 && bi_turbo_utf8_req_rem(ns) <= max_rem) {
                float raw_l = raw_vals[r];
                if (temperature <= 1e-4f || raw_l >= min_logit_cut) {
                    float sc = raw_l;
                    if (temperature > 1e-4f) {
                        uint64_t h = bi_turbo_splitmix64(
                            seed ^ ((uint64_t)m * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)b * 257ULL + (uint64_t)c)
                        );
                        float u = ((float)((h >> 16) & 0xFFFFFFULL) + 0.5f) / 16777216.0f;
                        float gumbel = -logf(-logf(fminf(fmaxf(u, 1e-7f), 1.0f - 1e-7f)));
                        sc = (raw_l / fmaxf(temperature, 0.05f)) + gumbel;
                    }
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_c = c;
                    }
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float osc = __shfl_xor_sync(0xffffffffu, best_sc, off);
            int oc    = __shfl_xor_sync(0xffffffffu, best_c, off);
            if (osc > best_sc || (osc == best_sc && oc < best_c)) {
                best_sc = osc;
                best_c = oc;
            }
        }

        int next_st = bi_turbo_utf8_dfa_next(dfa_state, best_c);
        if (next_st < 0) {
            best_c = 0x20;
            next_st = 0;
        }
        dfa_state = next_st;
        if (lane == b) {
            my_out_byte = (uint8_t)best_c;
        }
        __syncwarp();
    }

    // Backtrack any incomplete trailing codepoint (`dfa_state != 0`) just like `k_biuice_utf8_clause_decode_f32`!
    int final_eff = eff_len;
    if (dfa_state != 0) {
        while (final_eff > 1) {
            uint8_t tail_b = (uint8_t)__shfl_sync(0xffffffffu, (int)my_out_byte, final_eff - 1);
            final_eff -= 1;
            if ((tail_b & 0xC0u) != 0x80u) {
                break;
            }
        }
        if (final_eff == 1) {
            uint8_t b0 = (uint8_t)__shfl_sync(0xffffffffu, (int)my_out_byte, 0);
            if ((b0 & 0x80u) != 0u) {
                if (lane == 0) my_out_byte = 0x20u;
            }
        }
    }

    out_bytes32[((size_t)m << 5) + lane] = (lane < final_eff) ? my_out_byte : 0u;
    if (lane == 0) {
        out_eff_lens[m] = final_eff;
    }
}
