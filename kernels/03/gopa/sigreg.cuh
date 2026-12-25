#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// GOPA SIGReg: Epps-Pulley 17-Point Characteristic Function Quadrature Kernel
//
// Projects clause fibers X in R^{N x d3} onto D_u = 128 unit directions
// u_j in S^{d3 - 1} (a_{n,j} = x_n^T u_j) and matches the empirical 1D
// characteristic function against N(0, 1) (phi_0(t) = exp(-t^2 / 2)) using
// 17-node Epps-Pulley Gaussian-weighted quadrature on [0, 3.0].
// =============================================================================

static constexpr int GOPA_SIGREG_NODES = 17;
static constexpr double GOPA_SIGREG_TMAX = 3.0;

__global__ void k_gopa_sigreg_ep17_fwd_bwd_f32(
    const float* __restrict__ proj_a,     // [n_rows, d_u]
    const float* __restrict__ valid_mask, // [n_rows] or nullptr
    float loss_scale,
    int compute_grad,
    float* __restrict__ dproj_a,          // [n_rows, d_u] or nullptr
    double* __restrict__ d_loss_out,      // [1] atomicAdd
    int n_rows,
    int d_u)
{
    int j = blockIdx.x;
    if (j >= d_u) return;
    int tid = threadIdx.x; // 0..127

    const double dt = GOPA_SIGREG_TMAX / (double)(GOPA_SIGREG_NODES - 1);

    double loc_c[GOPA_SIGREG_NODES];
    double loc_s[GOPA_SIGREG_NODES];
    #pragma unroll
    for (int q = 0; q < GOPA_SIGREG_NODES; ++q) {
        loc_c[q] = 0.0;
        loc_s[q] = 0.0;
    }
    double loc_n = 0.0;

    for (int n = tid; n < n_rows; n += blockDim.x) {
        double vm = (valid_mask != nullptr) ? (double)valid_mask[n] : 1.0;
        if (vm <= 0.5) continue;
        loc_n += vm;
        double a = (double)proj_a[(size_t)n * d_u + j];
        #pragma unroll
        for (int q = 0; q < GOPA_SIGREG_NODES; ++q) {
            double tq = (double)q * dt;
            double ang = tq * a;
            loc_c[q] += vm * cos(ang);
            loc_s[q] += vm * sin(ang);
        }
    }

    // Warp + 4-warp block reduction in double
    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ double sm_warp_c[4][GOPA_SIGREG_NODES];
    __shared__ double sm_warp_s[4][GOPA_SIGREG_NODES];
    __shared__ double sm_warp_n[4];

    double wn = loc_n;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int hi = __double2hiint(wn), lo = __double2loint(wn);
        hi = __shfl_xor_sync(0xffffffffu, hi, off);
        lo = __shfl_xor_sync(0xffffffffu, lo, off);
        wn += __hiloint2double(hi, lo);
    }
    if (lane == 0) sm_warp_n[wid] = wn;

    #pragma unroll
    for (int q = 0; q < GOPA_SIGREG_NODES; ++q) {
        double wc = loc_c[q];
        double ws = loc_s[q];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            int hic = __double2hiint(wc), loc = __double2loint(wc);
            hic = __shfl_xor_sync(0xffffffffu, hic, off);
            loc = __shfl_xor_sync(0xffffffffu, loc, off);
            wc += __hiloint2double(hic, loc);

            int his = __double2hiint(ws), los = __double2loint(ws);
            his = __shfl_xor_sync(0xffffffffu, his, off);
            los = __shfl_xor_sync(0xffffffffu, los, off);
            ws += __hiloint2double(his, los);
        }
        if (lane == 0) {
            sm_warp_c[wid][q] = wc;
            sm_warp_s[wid][q] = ws;
        }
    }
    __syncthreads();

    __shared__ double sm_diff_c[GOPA_SIGREG_NODES];
    __shared__ double sm_mean_s[GOPA_SIGREG_NODES];
    __shared__ double sm_omega[GOPA_SIGREG_NODES];
    __shared__ double sm_n_valid;

    if (tid == 0) {
        double n_val = fmax(sm_warp_n[0] + sm_warp_n[1] + sm_warp_n[2] + sm_warp_n[3], 1.0);
        sm_n_valid = n_val;
        double loss_j = 0.0;
        for (int q = 0; q < GOPA_SIGREG_NODES; ++q) {
            double tq = (double)q * dt;
            double beta_q = (q == 0 || q == GOPA_SIGREG_NODES - 1) ? (0.5 * dt) : dt;
            double phi0 = exp(-0.5 * tq * tq);
            double om_q = beta_q * phi0;
            double c_mean = (sm_warp_c[0][q] + sm_warp_c[1][q] + sm_warp_c[2][q] + sm_warp_c[3][q]) / n_val;
            double s_mean = (sm_warp_s[0][q] + sm_warp_s[1][q] + sm_warp_s[2][q] + sm_warp_s[3][q]) / n_val;
            double dc = c_mean - phi0;
            sm_diff_c[q] = dc;
            sm_mean_s[q] = s_mean;
            sm_omega[q] = om_q;
            loss_j += om_q * (dc * dc + s_mean * s_mean);
        }
        atomicAdd(d_loss_out, loss_j / (double)d_u);
    }
    __syncthreads();

    if (compute_grad && dproj_a != nullptr) {
        double n_val = sm_n_valid;
        double pref = (2.0 * (double)loss_scale) / ((double)d_u * n_val);
        for (int n = tid; n < n_rows; n += blockDim.x) {
            double vm = (valid_mask != nullptr) ? (double)valid_mask[n] : 1.0;
            if (vm <= 0.5) {
                dproj_a[(size_t)n * d_u + j] = 0.0f;
                continue;
            }
            double a = (double)proj_a[(size_t)n * d_u + j];
            double g_acc = 0.0;
            #pragma unroll
            for (int q = 1; q < GOPA_SIGREG_NODES; ++q) {
                double tq = (double)q * dt;
                double ang = tq * a;
                double dc = sm_diff_c[q];
                double ms = sm_mean_s[q];
                double om = sm_omega[q];
                g_acc += om * tq * (-dc * sin(ang) + ms * cos(ang));
            }
            dproj_a[(size_t)n * d_u + j] = (float)(pref * vm * g_acc);
        }
    }
}

__global__ void k_gopa_sigreg_ep17_fwd_bwd_fast_f32(
    const float* __restrict__ proj_a,     // [n_rows, d_u]
    const float* __restrict__ valid_mask, // [n_rows] or nullptr
    float loss_scale,
    int compute_grad,
    float* __restrict__ dproj_a,          // [n_rows, d_u] or nullptr
    double* __restrict__ d_loss_out,      // [1] atomicAdd
    int n_rows,
    int d_u)
{
    int j = blockIdx.x;
    if (j >= d_u) return;
    int tid = threadIdx.x; // 0..127

    const float dt = (float)(GOPA_SIGREG_TMAX / (double)(GOPA_SIGREG_NODES - 1));

    float loc_c[GOPA_SIGREG_NODES];
    float loc_s[GOPA_SIGREG_NODES];
    #pragma unroll
    for (int q = 0; q < GOPA_SIGREG_NODES; ++q) {
        loc_c[q] = 0.0f;
        loc_s[q] = 0.0f;
    }
    float loc_n = 0.0f;

    for (int n = tid; n < n_rows; n += blockDim.x) {
        float vm = (valid_mask != nullptr) ? valid_mask[n] : 1.0f;
        if (vm <= 0.5f) continue;
        loc_n += vm;
        float a = proj_a[(size_t)n * d_u + j];
        loc_c[0] += vm;
        #pragma unroll
        for (int q = 1; q < GOPA_SIGREG_NODES; ++q) {
            float sn, cs;
            __sincosf(((float)q * dt) * a, &sn, &cs);
            loc_c[q] += vm * cs;
            loc_s[q] += vm * sn;
        }
    }

    int lane = tid & 31;
    int wid = tid >> 5;
    __shared__ float sm_warp_c[4][GOPA_SIGREG_NODES];
    __shared__ float sm_warp_s[4][GOPA_SIGREG_NODES];
    __shared__ float sm_warp_n[4];

    float wn = loc_n;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wn += __shfl_xor_sync(0xffffffffu, wn, off);
    }
    if (lane == 0) sm_warp_n[wid] = wn;

    #pragma unroll
    for (int q = 0; q < GOPA_SIGREG_NODES; ++q) {
        float wc = loc_c[q];
        float ws = loc_s[q];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wc += __shfl_xor_sync(0xffffffffu, wc, off);
            ws += __shfl_xor_sync(0xffffffffu, ws, off);
        }
        if (lane == 0) {
            sm_warp_c[wid][q] = wc;
            sm_warp_s[wid][q] = ws;
        }
    }
    __syncthreads();

    __shared__ float sm_w_sin[GOPA_SIGREG_NODES];
    __shared__ float sm_w_cos[GOPA_SIGREG_NODES];
    __shared__ float sm_n_valid;

    if (tid == 0) {
        float n_val = fmaxf(sm_warp_n[0] + sm_warp_n[1] + sm_warp_n[2] + sm_warp_n[3], 1.0f);
        sm_n_valid = n_val;
        float inv_n = 1.0f / n_val;
        double loss_j = 0.0;
        for (int q = 0; q < GOPA_SIGREG_NODES; ++q) {
            float tq = (float)q * dt;
            float beta_q = (q == 0 || q == GOPA_SIGREG_NODES - 1) ? (0.5f * dt) : dt;
            float phi0 = expf(-0.5f * tq * tq);
            float om_q = beta_q * phi0;
            float c_mean = (sm_warp_c[0][q] + sm_warp_c[1][q] + sm_warp_c[2][q] + sm_warp_c[3][q]) * inv_n;
            float s_mean = (sm_warp_s[0][q] + sm_warp_s[1][q] + sm_warp_s[2][q] + sm_warp_s[3][q]) * inv_n;
            float dc = c_mean - phi0;
            float om_tq = om_q * tq;
            sm_w_sin[q] = -om_tq * dc;
            sm_w_cos[q] =  om_tq * s_mean;
            loss_j += (double)om_q * ((double)dc * (double)dc + (double)s_mean * (double)s_mean);
        }
        atomicAdd(d_loss_out, loss_j / (double)d_u);
    }
    __syncthreads();

    if (compute_grad && dproj_a != nullptr) {
        float pref = (2.0f * loss_scale) / ((float)d_u * sm_n_valid);
        for (int n = tid; n < n_rows; n += blockDim.x) {
            float vm = (valid_mask != nullptr) ? valid_mask[n] : 1.0f;
            if (vm <= 0.5f) {
                dproj_a[(size_t)n * d_u + j] = 0.0f;
                continue;
            }
            float a = proj_a[(size_t)n * d_u + j];
            float g_acc = 0.0f;
            #pragma unroll
            for (int q = 1; q < GOPA_SIGREG_NODES; ++q) {
                float sn, cs;
                __sincosf(((float)q * dt) * a, &sn, &cs);
                g_acc += sm_w_sin[q] * sn + sm_w_cos[q] * cs;
            }
            dproj_a[(size_t)n * d_u + j] = pref * vm * g_acc;
        }
    }
}

__global__ void k_gopa_sigreg_proj_fwd_f32(
    const float* __restrict__ x_in,  // [n_rows, d3]
    const float* __restrict__ u_mat, // [d_u, d3]
    float* __restrict__ proj_a,      // [n_rows, d_u]
    int n_rows,
    int d3,
    int d_u)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * d_u;
    if (idx >= total) return;
    int n = idx / d_u;
    int j = idx % d_u;
    const float* xr = x_in + (size_t)n * d3;
    const float* ur = u_mat + (size_t)j * d3;
    double acc = 0.0;
    for (int d = 0; d < d3; ++d) {
        acc += (double)xr[d] * (double)ur[d];
    }
    proj_a[idx] = (float)acc;
}

__global__ void k_gopa_sigreg_backproj_add_f32(
    const float* __restrict__ dproj_a, // [n_rows, d_u]
    const float* __restrict__ u_mat,   // [d_u, d3]
    float* __restrict__ dx_inout,      // [n_rows, d3] (+=)
    int n_rows,
    int d3,
    int d_u)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_rows * d3;
    if (idx >= total) return;
    int n = idx / d3;
    int d = idx % d3;
    const float* gr = dproj_a + (size_t)n * d_u;
    double acc = 0.0;
    for (int j = 0; j < d_u; ++j) {
        acc += (double)gr[j] * (double)u_mat[(size_t)j * d3 + d];
    }
    dx_inout[idx] += (float)acc;
}
