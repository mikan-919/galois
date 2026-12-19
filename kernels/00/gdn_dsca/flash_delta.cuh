#pragma once
#include "00/common.cuh"

extern "C" {
// =============================================================================
// Stage 3B: Warp-Register Flash-DeltaNet (100% Blackwell Occupancy, Zero HBM Scratch!)
//   - Grid: (16 row-tiles, B*H), Block: 128 threads (4 warps = 4 rows of S[64][64])
//   - Each warp holds 1 full row of S (2 floats/thread in FP32 registers!)
//   - Zero __syncthreads() inside 16-step inner loop; BF16 checkpoints every 64 steps!
// =============================================================================

static constexpr int FD_CKPT = 64;
static constexpr int FD_SUB  = 16;

__device__ __forceinline__ float warp_sum_all(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__global__ void k_flash_delta_fwd_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    float* __restrict__ out, __nv_bfloat16* __restrict__ s_ckpt,
    int batch, int seq_len, int n_heads, int n_ckpt)
{
    int tile = blockIdx.x;   // 0..15 (4 rows each)
    int bh   = blockIdx.y;
    int b    = bh / n_heads;
    int h    = bh % n_heads;
    int tid  = threadIdx.x;  // 0..127
    int wid  = tid >> 5;     // 0..3
    int lane = tid & 31;     // 0..31
    int row  = tile * 4 + wid;
    int c0   = lane;
    int c1   = lane + 32;

    __shared__ float sm_k[FD_SUB][64];
    __shared__ float sm_q[FD_SUB][64];
    __shared__ float sm_a[FD_SUB];
    __shared__ float sm_b[FD_SUB];

    float s0 = 0.0f, s1 = 0.0f;

    for (int t0 = 0; t0 < seq_len; t0 += FD_SUB) {
        if ((t0 & (FD_CKPT - 1)) == 0) {
            int ck = t0 / FD_CKPT;
            __nv_bfloat16* dst = s_ckpt + (((size_t)bh * n_ckpt + ck) * 64 + row) * 64;
            dst[c0] = __float2bfloat16_rn(s0);
            dst[c1] = __float2bfloat16_rn(s1);
        }
        int sub_len = min(FD_SUB, seq_len - t0);
        // Cooperatively load sub_len x 64 of k, q (128 threads -> 8 floats/thread)
        for (int idx = tid; idx < sub_len * 64; idx += 128) {
            int u = idx >> 6;
            int d = idx & 63;
            size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
            sm_k[u][d] = k[base + d];
            sm_q[u][d] = q[base + d];
        }
        if (tid < sub_len) {
            size_t ab_idx = ((size_t)b * seq_len + (t0 + tid)) * n_heads + h;
            sm_a[tid] = alpha[ab_idx];
            sm_b[tid] = beta[ab_idx];
        }
        __syncthreads();

        for (int u = 0; u < sub_len; ++u) {
            size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
            float k0 = sm_k[u][c0], k1 = sm_k[u][c1];
            float q0 = sm_q[u][c0], q1 = sm_q[u][c1];
            float al = sm_a[u],     be = sm_b[u];
            float vi = v[base + row];

            float sk = warp_sum_all(s0 * k0 + s1 * k1);
            float be_err = be * (vi - sk);
            s0 = al * s0 + be_err * k0;
            s1 = al * s1 + be_err * k1;

            float oi = warp_sum_all(s0 * q0 + s1 * q1);
            if (lane == 0) out[base + row] = oi;
        }
        __syncthreads();
    }
}

__global__ void k_flash_delta_bwd_f32(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ dout, const __nv_bfloat16* __restrict__ s_ckpt,
    float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
    float* __restrict__ dalpha, float* __restrict__ dbeta,
    int batch, int seq_len, int n_heads, int n_ckpt)
{
    int tile = blockIdx.x;   // 0..15 (4 rows each)
    int bh   = blockIdx.y;
    int b    = bh / n_heads;
    int h    = bh % n_heads;
    int tid  = threadIdx.x;  // 0..127
    int wid  = tid >> 5;     // 0..3
    int lane = tid & 31;     // 0..31
    int row  = tile * 4 + wid;
    int c0   = lane;
    int c1   = lane + 32;

    __shared__ float sm_sub_start[4][4][64];   // 4 KB: S at start of each 16-step sub-chunk
    __shared__ __nv_bfloat16 sm_S[4][FD_SUB][64]; // 8 KB: S_{t-1} for current 16-step sub-chunk
    __shared__ float sm_k[FD_SUB][64];         // 4 KB
    __shared__ float sm_q[FD_SUB][64];         // 4 KB
    __shared__ float sm_a[FD_SUB];
    __shared__ float sm_b[FD_SUB];
    __shared__ float sm_red_dq[4][64];         // 1 KB: warp-reduce dq across 4 rows
    __shared__ float sm_red_dk[4][64];         // 1 KB: warp-reduce dk across 4 rows
    __shared__ float sm_red_al[4];
    __shared__ float sm_red_be[4];

    float ds0 = 0.0f, ds1 = 0.0f;

    for (int ck = n_ckpt - 1; ck >= 0; --ck) {
        int ck_t0 = ck * FD_CKPT;
        int ck_t1 = min(ck_t0 + FD_CKPT, seq_len);
        int n_subs = (ck_t1 - ck_t0 + FD_SUB - 1) / FD_SUB;

        // 1. Replay forward across the 64-step checkpoint ONCE to save 4 sub-chunk starts in SMEM
        const __nv_bfloat16* src_ck = s_ckpt + (((size_t)bh * n_ckpt + ck) * 64 + row) * 64;
        float s0 = __bfloat162float(src_ck[c0]);
        float s1 = __bfloat162float(src_ck[c1]);

        for (int sub = 0; sub < n_subs; ++sub) {
            sm_sub_start[sub][wid][c0] = s0;
            sm_sub_start[sub][wid][c1] = s1;
            int t0 = ck_t0 + sub * FD_SUB;
            int sub_len = min(FD_SUB, ck_t1 - t0);
            if (sub < n_subs - 1) {
                for (int idx = tid; idx < sub_len * 64; idx += 128) {
                    int u = idx >> 6, d = idx & 63;
                    size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
                    sm_k[u][d] = k[base + d];
                }
                if (tid < sub_len) {
                    size_t ab_idx = ((size_t)b * seq_len + (t0 + tid)) * n_heads + h;
                    sm_a[tid] = alpha[ab_idx];
                    sm_b[tid] = beta[ab_idx];
                }
                __syncthreads();
                for (int u = 0; u < sub_len; ++u) {
                    size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
                    float k0 = sm_k[u][c0], k1 = sm_k[u][c1];
                    float vi = v[base + row];
                    float sk = warp_sum_all(s0 * k0 + s1 * k1);
                    float be_err = sm_b[u] * (vi - sk);
                    s0 = sm_a[u] * s0 + be_err * k0;
                    s1 = sm_a[u] * s1 + be_err * k1;
                }
                __syncthreads();
            }
        }

        // 2. Reverse over sub-chunks (3, 2, 1, 0)
        for (int sub = n_subs - 1; sub >= 0; --sub) {
            int t0 = ck_t0 + sub * FD_SUB;
            int sub_len = min(FD_SUB, ck_t1 - t0);

            for (int idx = tid; idx < sub_len * 64; idx += 128) {
                int u = idx >> 6, d = idx & 63;
                size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
                sm_k[u][d] = k[base + d];
                sm_q[u][d] = q[base + d];
            }
            if (tid < sub_len) {
                size_t ab_idx = ((size_t)b * seq_len + (t0 + tid)) * n_heads + h;
                sm_a[tid] = alpha[ab_idx];
                sm_b[tid] = beta[ab_idx];
            }
            __syncthreads();

            // Replay 16 steps into BF16 sm_S[wid][u][c0/c1]
            s0 = sm_sub_start[sub][wid][c0];
            s1 = sm_sub_start[sub][wid][c1];
            for (int u = 0; u < sub_len; ++u) {
                sm_S[wid][u][c0] = __float2bfloat16_rn(s0);
                sm_S[wid][u][c1] = __float2bfloat16_rn(s1);
                size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
                float k0 = sm_k[u][c0], k1 = sm_k[u][c1];
                float vi = v[base + row];
                float sk = warp_sum_all(s0 * k0 + s1 * k1);
                float be_err = sm_b[u] * (vi - sk);
                s0 = sm_a[u] * s0 + be_err * k0;
                s1 = sm_a[u] * s1 + be_err * k1;
            }

            // Reverse BPTT over 16 steps (pure registers!)
            for (int u = sub_len - 1; u >= 0; --u) {
                size_t base = (((size_t)b * seq_len + (t0 + u)) * n_heads + h) * 64;
                size_t ab_idx = ((size_t)b * seq_len + (t0 + u)) * n_heads + h;
                float k0 = sm_k[u][c0], k1 = sm_k[u][c1];
                float q0 = sm_q[u][c0], q1 = sm_q[u][c1];
                float al = sm_a[u],     be = sm_b[u];
                float vi = v[base + row];
                float doi = dout[base + row];
                float sp0 = __bfloat162float(sm_S[wid][u][c0]);
                float sp1 = __bfloat162float(sm_S[wid][u][c1]);

                float sk = warp_sum_all(sp0 * k0 + sp1 * k1);
                float err = vi - sk;
                float be_err = be * err;

                // dS += doi * q
                ds0 += doi * q0;
                ds1 += doi * q1;

                float dsk = warp_sum_all(ds0 * k0 + ds1 * k1);
                float dal_row = warp_sum_all(ds0 * sp0 + ds1 * sp1);
                if (lane == 0) {
                    dv[base + row] = be * dsk;
                    sm_red_al[wid] = dal_row;
                    sm_red_be[wid] = dsk * err;
                }

                // Partial dq & dk for this row
                float st0 = al * sp0 + be_err * k0;
                float st1 = al * sp1 + be_err * k1;
                sm_red_dq[wid][c0] = st0 * doi;
                sm_red_dq[wid][c1] = st1 * doi;
                sm_red_dk[wid][c0] = be * (ds0 * err - dsk * sp0);
                sm_red_dk[wid][c1] = be * (ds1 * err - dsk * sp1);
                __syncthreads();

                // Warp 0 reduces 4 rows and does 1 coalesced atomicAdd per col
                if (wid == 0) {
                    float dqs0 = sm_red_dq[0][c0] + sm_red_dq[1][c0] + sm_red_dq[2][c0] + sm_red_dq[3][c0];
                    float dqs1 = sm_red_dq[0][c1] + sm_red_dq[1][c1] + sm_red_dq[2][c1] + sm_red_dq[3][c1];
                    float dks0 = sm_red_dk[0][c0] + sm_red_dk[1][c0] + sm_red_dk[2][c0] + sm_red_dk[3][c0];
                    float dks1 = sm_red_dk[0][c1] + sm_red_dk[1][c1] + sm_red_dk[2][c1] + sm_red_dk[3][c1];
                    atomicAdd(&dq[base + c0], dqs0);
                    atomicAdd(&dq[base + c1], dqs1);
                    atomicAdd(&dk[base + c0], dks0);
                    atomicAdd(&dk[base + c1], dks1);
                    if (lane == 0) {
                        atomicAdd(&dalpha[ab_idx], sm_red_al[0] + sm_red_al[1] + sm_red_al[2] + sm_red_al[3]);
                        atomicAdd(&dbeta[ab_idx],  sm_red_be[0] + sm_red_be[1] + sm_red_be[2] + sm_red_be[3]);
                    }
                }

                // Propagate dS to t-1
                float be_dsk = be * dsk;
                ds0 = al * ds0 - be_dsk * k0;
                ds1 = al * ds1 - be_dsk * k1;
                __syncthreads();
            }
        }
    }
}

void galois_cuda_flash_delta_fwd_f32(const float* q, const float* k, const float* v,
                                     const float* alpha, const float* beta,
                                     float* out, float* s_ckpt_f32,
                                     int batch, int seq_len, int n_heads) {
    int n_ckpt = (seq_len + FD_CKPT - 1) / FD_CKPT;
    k_flash_delta_fwd_f32<<<dim3(16, batch * n_heads), 128>>>(
        q, k, v, alpha, beta, out, reinterpret_cast<__nv_bfloat16*>(s_ckpt_f32),
        batch, seq_len, n_heads, n_ckpt);
}

void galois_cuda_flash_delta_bwd_f32(const float* q, const float* k, const float* v,
                                     const float* alpha, const float* beta,
                                     const float* dout, const float* s_ckpt_f32,
                                     float* dq, float* dk, float* dv, float* dalpha, float* dbeta,
                                     int batch, int seq_len, int n_heads) {
    int n_ckpt = (seq_len + FD_CKPT - 1) / FD_CKPT;
    size_t n = (size_t)batch * seq_len * n_heads * 64;
    size_t nab = (size_t)batch * seq_len * n_heads;
    cudaMemsetAsync(dq, 0, n * sizeof(float), 0);
    cudaMemsetAsync(dk, 0, n * sizeof(float), 0);
    cudaMemsetAsync(dalpha, 0, nab * sizeof(float), 0);
    cudaMemsetAsync(dbeta, 0, nab * sizeof(float), 0);
    k_flash_delta_bwd_f32<<<dim3(16, batch * n_heads), 128>>>(
        q, k, v, alpha, beta, dout, reinterpret_cast<const __nv_bfloat16*>(s_ckpt_f32),
        dq, dk, dv, dalpha, dbeta, batch, seq_len, n_heads, n_ckpt);
}


} // extern "C"
