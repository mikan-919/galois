// kernels/01/primitives/embed_ce.cuh — Galois-01 Shared 4-Tap Byte-Conv Embedding & Weighted 256-CE
#pragma once
#include "00/common.cuh"

namespace g01_prim {

__device__ __forceinline__ float warp_allreduce_sum32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__global__ void k_shared_embed_conv4_fwd_f32(
    const float* __restrict__ tokens,
    const float* __restrict__ emb,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_b,
    const float* __restrict__ role_vec,
    float* __restrict__ out,
    int N_seq, int T, int D)
{
    int row = blockIdx.x;
    if (row >= N_seq * T) return;
    int s = row / T;
    int t = row - s * T;
    const float* tok_s = tokens + (size_t)s * T;
    float* out_r = out + (size_t)row * D;

    int tk0 = ((int)tok_s[t]) & 255;
    int tk1 = (t >= 1) ? (((int)tok_s[t - 1]) & 255) : -1;
    int tk2 = (t >= 2) ? (((int)tok_s[t - 2]) & 255) : -1;
    int tk3 = (t >= 3) ? (((int)tok_s[t - 3]) & 255) : -1;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = emb[tk0 * D + d] * (1.0f + conv_w[0 * D + d]) + conv_b[d] + role_vec[d];
        if (tk1 >= 0) acc += conv_w[1 * D + d] * emb[tk1 * D + d];
        if (tk2 >= 0) acc += conv_w[2 * D + d] * emb[tk2 * D + d];
        if (tk3 >= 0) acc += conv_w[3 * D + d] * emb[tk3 * D + d];
        out_r[d] = acc;
    }
}

__global__ void k_shared_embed_conv4_bwd_f32(
    const float* __restrict__ tokens,
    const float* __restrict__ emb,
    const float* __restrict__ conv_w,
    const float* __restrict__ dy,
    float* __restrict__ demb,
    float* __restrict__ dconv_w,
    float* __restrict__ dconv_b,
    float* __restrict__ drole_vec,
    int N_seq, int T, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    int s_tiles = gridDim.y;
    int s_tid = blockIdx.y;
    int s_begin = (N_seq * s_tid) / s_tiles;
    int s_end = (N_seq * (s_tid + 1)) / s_tiles;
    if (s_begin >= s_end) return;

    float w0 = 1.0f + conv_w[0 * D + d];
    float w1 = conv_w[1 * D + d];
    float w2 = conv_w[2 * D + d];
    float w3 = conv_w[3 * D + d];
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f, db = 0.0f;

    for (int s = s_begin; s < s_end; ++s) {
        const float* tok_s = tokens + (size_t)s * T;
        const float* dy_s = dy + (size_t)(s * T) * D;
        for (int t = 0; t < T; ++t) {
            float g0 = dy_s[(size_t)t * D + d];
            int tk0 = ((int)tok_s[t]) & 255;
            db += g0;
            dw0 += g0 * emb[tk0 * D + d];
            if (t >= 1) dw1 += g0 * emb[(((int)tok_s[t - 1]) & 255) * D + d];
            if (t >= 2) dw2 += g0 * emb[(((int)tok_s[t - 2]) & 255) * D + d];
            if (t >= 3) dw3 += g0 * emb[(((int)tok_s[t - 3]) & 255) * D + d];

            float de = g0 * w0;
            if (t + 1 < T) de += dy_s[(size_t)(t + 1) * D + d] * w1;
            if (t + 2 < T) de += dy_s[(size_t)(t + 2) * D + d] * w2;
            if (t + 3 < T) de += dy_s[(size_t)(t + 3) * D + d] * w3;
            atomicAdd(&demb[tk0 * D + d], de);
        }
    }
    atomicAdd(&dconv_w[0 * D + d], dw0);
    atomicAdd(&dconv_w[1 * D + d], dw1);
    atomicAdd(&dconv_w[2 * D + d], dw2);
    atomicAdd(&dconv_w[3 * D + d], dw3);
    atomicAdd(&dconv_b[d], db);
    atomicAdd(&drole_vec[d], db);
}

__global__ void k_weighted_ce_256_f32(
    const float* __restrict__ logits,
    const float* __restrict__ targets,
    const float* __restrict__ row_weights,
    float* __restrict__ per_row_nll_out,
    float* __restrict__ dlogits_out,
    double* __restrict__ loss_acc_out,
    int rows, int vocab, float inv_rows, float grad_scale)
{
    int r = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (r >= rows) return;

    const float* lr = logits + (size_t)r * vocab;
    int tgt = ((int)targets[r]) & 255;
    float rw = (row_weights != nullptr) ? row_weights[r] : 1.0f;

    float mx = -1e30f;
    for (int j = lane; j < 256; j += 32) {
        mx = fmaxf(mx, lr[j]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    }

    float sm = 0.0f;
    for (int j = lane; j < 256; j += 32) {
        sm += expf(lr[j] - mx);
    }
    sm = warp_allreduce_sum32(sm);

    float nll = (mx + logf(fmaxf(sm, 1e-20f))) - lr[tgt];
    if (lane == 0) {
        if (per_row_nll_out != nullptr) {
            per_row_nll_out[r] = nll;
        }
        if (loss_acc_out != nullptr) {
            atomicAdd(loss_acc_out, (double)(nll * rw) * (double)inv_rows);
        }
    }

    if (dlogits_out != nullptr) {
        float* dr = dlogits_out + (size_t)r * vocab;
        float inv_s = 1.0f / fmaxf(sm, 1e-20f);
        float mult = rw * inv_rows * grad_scale;
        for (int j = lane; j < vocab; j += 32) {
            if (j < 256) {
                float p = expf(lr[j] - mx) * inv_s;
                float g = (j == tgt) ? (p - 1.0f) : p;
                dr[j] = g * mult;
            } else {
                dr[j] = 0.0f;
            }
        }
    }
}

} // namespace g01_prim
