#pragma once
#include "00/common.cuh"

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

} // extern "C"
