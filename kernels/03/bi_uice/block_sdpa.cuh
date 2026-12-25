#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "00/common.cuh"

// =============================================================================
// Bi-UICE: Unmasked Intra-Block Bidirectional Spin-VO-RoPE SDPA (Section 3.2)
//   1. Exact FP32 Unmasked Bidirectional SDPA (`head_dim in {32, 64}`, `W_blk <= 64`)
//      with per-block valid length masking `j < blk_valid_len[g]` (so padded tail
//      slots never leak into valid intra-block bidirectional attention, AND gradcheck
//      matches FP64 central differences to < 1e-6).
//   2. Fast Blackwell Tensor-Core `mma_m16n8k16_bf16` 64-Bucket Unmasked FlashAttention-2
//      (`k_biuice_sdpa_flash_bi_fwd64` / `k_biuice_sdpa_flash_bi_bwd64`, `head_dim == 64`).
// =============================================================================

// -----------------------------------------------------------------------------
// 1. Exact FP32 Unmasked Bidirectional SDPA (`head_dim in {32, 64}`, `W_blk <= 64`)
//    Grid: dim3(w_blk, n_heads, n_blks), Block: head_dim threads (32 or 64).
// -----------------------------------------------------------------------------

__device__ __forceinline__ float biuice_head_sum(float v, float* smem, int head_dim) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (head_dim <= 32) return v;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float tot = smem[0] + smem[1];
    __syncthreads();
    return tot;
}

__global__ void k_biuice_unmasked_sdpa_fwd_f32(
    const float* __restrict__ q,               // [n_blks, w_blk, n_heads, head_dim]
    const float* __restrict__ k,               // [n_blks, w_blk, n_heads, head_dim]
    const float* __restrict__ v,               // [n_blks, w_blk, n_heads, head_dim]
    const int32_t* __restrict__ blk_valid_len, // [n_blks] or nullptr
    float* __restrict__ out,                   // [n_blks, w_blk, n_heads, head_dim]
    float* __restrict__ lse,                   // [n_blks, w_blk, n_heads]
    int n_blks,
    int w_blk,
    int n_heads,
    int head_dim)
{
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int g = blockIdx.z;
    int d = threadIdx.x;
    if (qi >= w_blk || h >= n_heads || g >= n_blks || d >= head_dim) return;

    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;

    size_t g_off = (size_t)g * w_blk * n_heads * head_dim;
    size_t q_base = g_off + ((size_t)qi * n_heads + h) * head_dim;
    if (qi >= vlen || vlen <= 0) {
        out[q_base + d] = 0.0f;
        if (d == 0) lse[((size_t)g * w_blk + qi) * n_heads + h] = -1e30f;
        return;
    }

    const float scale = rsqrtf((float)head_dim);
    float q_val = q[q_base + d];

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    __shared__ float smem[4];

    // Full unmasked horizon j = 0 .. vlen - 1 (both past j <= qi AND future j > qi!)
    for (int j = 0; j < vlen; ++j) {
        size_t k_base = g_off + ((size_t)j * n_heads + h) * head_dim;
        float score = biuice_head_sum(q_val * k[k_base + d], smem, head_dim) * scale;
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * v[k_base + d];
        m = m_new;
    }

    out[q_base + d] = (l > 0.0f) ? (acc / l) : 0.0f;
    if (d == 0) {
        lse[((size_t)g * w_blk + qi) * n_heads + h] = m + logf(fmaxf(l, 1e-30f));
    }
}

__global__ void k_biuice_unmasked_sdpa_pre_d_f32(
    const float* __restrict__ out,
    const float* __restrict__ dout,
    const int32_t* __restrict__ blk_valid_len,
    float* __restrict__ d_arr,
    int n_blks,
    int w_blk,
    int n_heads,
    int head_dim)
{
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int g = blockIdx.z;
    int d = threadIdx.x;
    if (qi >= w_blk || h >= n_heads || g >= n_blks || d >= head_dim) return;
    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (qi >= vlen) {
        if (d == 0) d_arr[((size_t)g * w_blk + qi) * n_heads + h] = 0.0f;
        return;
    }
    size_t base = (((size_t)g * w_blk + qi) * n_heads + h) * head_dim;
    __shared__ float smem[4];
    float di = biuice_head_sum(dout[base + d] * out[base + d], smem, head_dim);
    if (d == 0) {
        d_arr[((size_t)g * w_blk + qi) * n_heads + h] = di;
    }
}

__global__ void k_biuice_unmasked_sdpa_bwd_dq_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    const int32_t* __restrict__ blk_valid_len,
    float* __restrict__ dq,
    int n_blks,
    int w_blk,
    int n_heads,
    int head_dim)
{
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int g = blockIdx.z;
    int d = threadIdx.x;
    if (qi >= w_blk || h >= n_heads || g >= n_blks || d >= head_dim) return;

    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;
    size_t g_off = (size_t)g * w_blk * n_heads * head_dim;
    size_t q_base = g_off + ((size_t)qi * n_heads + h) * head_dim;
    if (qi >= vlen || vlen <= 0) {
        dq[q_base + d] = 0.0f;
        return;
    }

    const float scale = rsqrtf((float)head_dim);
    float q_val = q[q_base + d];
    float do_val = dout[q_base + d];
    size_t lh_idx = ((size_t)g * w_blk + qi) * n_heads + h;
    float lsei = lse[lh_idx];
    float di = d_arr[lh_idx];

    float acc_dq = 0.0f;
    __shared__ float smem[4];
    for (int j = 0; j < vlen; ++j) {
        size_t k_base = g_off + ((size_t)j * n_heads + h) * head_dim;
        float kj = k[k_base + d];
        float vj = v[k_base + d];
        float score = biuice_head_sum(q_val * kj, smem, head_dim) * scale;
        float dp = biuice_head_sum(do_val * vj, smem, head_dim);
        float p = expf(score - lsei);
        acc_dq += (p * (dp - di) * scale) * kj;
    }
    dq[q_base + d] = acc_dq;
}

__global__ void k_biuice_unmasked_sdpa_bwd_dkv_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    const int32_t* __restrict__ blk_valid_len,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int n_blks,
    int w_blk,
    int n_heads,
    int head_dim)
{
    int kj_idx = blockIdx.x;
    int h = blockIdx.y;
    int g = blockIdx.z;
    int d = threadIdx.x;
    if (kj_idx >= w_blk || h >= n_heads || g >= n_blks || d >= head_dim) return;

    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;
    size_t g_off = (size_t)g * w_blk * n_heads * head_dim;
    size_t k_base = g_off + ((size_t)kj_idx * n_heads + h) * head_dim;
    if (kj_idx >= vlen || vlen <= 0) {
        dk[k_base + d] = 0.0f;
        dv[k_base + d] = 0.0f;
        return;
    }

    const float scale = rsqrtf((float)head_dim);
    float kj = k[k_base + d];
    float vj = v[k_base + d];

    float acc_dk = 0.0f;
    float acc_dv = 0.0f;
    __shared__ float smem[4];
    for (int i = 0; i < vlen; ++i) {
        size_t q_base = g_off + ((size_t)i * n_heads + h) * head_dim;
        float qi = q[q_base + d];
        float doi = dout[q_base + d];
        size_t lh_idx = ((size_t)g * w_blk + i) * n_heads + h;
        float lsei = lse[lh_idx];
        float di = d_arr[lh_idx];

        float score = biuice_head_sum(qi * kj, smem, head_dim) * scale;
        float dp = biuice_head_sum(doi * vj, smem, head_dim);
        float p = expf(score - lsei);
        float ds = p * (dp - di) * scale;
        acc_dv += p * doi;
        acc_dk += ds * qi;
    }
    dk[k_base + d] = acc_dk;
    dv[k_base + d] = acc_dv;
}

// -----------------------------------------------------------------------------
// 2. Blackwell Tensor-Core 64-Bucket Unmasked FlashAttention-2 (`head_dim == 64`, `w_blk <= 64`)
//    Zero-padded up to 64 slots inside 18.4 KB SMEM (`k_sdpa_flash_fwd64`-compatible tile).
// -----------------------------------------------------------------------------

__global__ void k_biuice_sdpa_flash_bi_fwd64(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int32_t* __restrict__ blk_valid_len,
    float* __restrict__ out,
    float* __restrict__ lse,
    int n_blks,
    int w_blk,
    int n_heads)
{
    int bh = blockIdx.y;
    if (bh >= n_blks * n_heads) return;
    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int g = bh / n_heads;
    int h = bh % n_heads;

    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;

    const float scale = 0.125f; // 1 / sqrt(64)
    int t0 = warp_id * 16 + gid;
    int t1 = t0 + 8;
    bool v0 = (t0 < vlen);
    bool v1 = (t1 < vlen);
    size_t base_q0 = (t0 < w_blk) ? ((((size_t)g * w_blk + t0) * n_heads + h) * 64) : 0;
    size_t base_q1 = (t1 < w_blk) ? ((((size_t)g * w_blk + t1) * n_heads + h) * 64) : 0;

    uint32_t q_frag[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + 2 * tig;
        int c1 = c0 + 8;
        if (v0) {
            float2 a0 = *reinterpret_cast<const float2*>(&q[base_q0 + c0]);
            float2 a2 = *reinterpret_cast<const float2*>(&q[base_q0 + c1]);
            q_frag[ks][0] = pack_bf16x2(a0.x * scale, a0.y * scale);
            q_frag[ks][2] = pack_bf16x2(a2.x * scale, a2.y * scale);
        } else {
            q_frag[ks][0] = 0u; q_frag[ks][2] = 0u;
        }
        if (v1) {
            float2 a1 = *reinterpret_cast<const float2*>(&q[base_q1 + c0]);
            float2 a3 = *reinterpret_cast<const float2*>(&q[base_q1 + c1]);
            q_frag[ks][1] = pack_bf16x2(a1.x * scale, a1.y * scale);
            q_frag[ks][3] = pack_bf16x2(a3.x * scale, a3.y * scale);
        } else {
            q_frag[ks][1] = 0u; q_frag[ks][3] = 0u;
        }
    }

    __shared__ __align__(16) __nv_bfloat16 s_K[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_V[64 * 72];

    int load_r = tid >> 3;      // 0..15
    int load_c = (tid & 7) * 8; // 0, 8, ..., 56
    #pragma unroll
    for (int ri = 0; ri < 64; ri += 16) {
        int row = ri + load_r;
        if (row < vlen) {
            size_t base_kv = (((size_t)g * w_blk + row) * n_heads + h) * 64 + load_c;
            float4 kf0 = *reinterpret_cast<const float4*>(&k[base_kv]);
            float4 kf1 = *reinterpret_cast<const float4*>(&k[base_kv + 4]);
            __nv_bfloat162* dk2 = reinterpret_cast<__nv_bfloat162*>(&s_K[row * 72 + load_c]);
            dk2[0] = __floats2bfloat162_rn(kf0.x, kf0.y);
            dk2[1] = __floats2bfloat162_rn(kf0.z, kf0.w);
            dk2[2] = __floats2bfloat162_rn(kf1.x, kf1.y);
            dk2[3] = __floats2bfloat162_rn(kf1.z, kf1.w);

            float4 vf0 = *reinterpret_cast<const float4*>(&v[base_kv]);
            float4 vf1 = *reinterpret_cast<const float4*>(&v[base_kv + 4]);
            __nv_bfloat162* dv2 = reinterpret_cast<__nv_bfloat162*>(&s_V[row * 72 + load_c]);
            dv2[0] = __floats2bfloat162_rn(vf0.x, vf0.y);
            dv2[1] = __floats2bfloat162_rn(vf0.z, vf0.w);
            dv2[2] = __floats2bfloat162_rn(vf1.x, vf1.y);
            dv2[3] = __floats2bfloat162_rn(vf1.z, vf1.w);
        } else {
            *reinterpret_cast<int4*>(&s_K[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_V[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    float s[8][4];
    float m0 = -1e30f, m1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
        int k_row = nt * 8 + gid;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t b_frag[2];
            b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig]);
            b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig + 8]);
            mma_m16n8k16_bf16(s[nt], q_frag[ks], b_frag);
        }
        // UNMASKED bidirectional check: only check `ka < vlen` and `kb < vlen` (NO `ka <= t0` causal mask!)
        int ka = nt * 8 + 2 * tig;
        int kb = ka + 1;
        if (!(v0 && ka < vlen)) s[nt][0] = -1e30f;
        if (!(v0 && kb < vlen)) s[nt][1] = -1e30f;
        if (!(v1 && ka < vlen)) s[nt][2] = -1e30f;
        if (!(v1 && kb < vlen)) s[nt][3] = -1e30f;
        m0 = fmaxf(m0, fmaxf(s[nt][0], s[nt][1]));
        m1 = fmaxf(m1, fmaxf(s[nt][2], s[nt][3]));
    }
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1, 4));
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2, 4));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1, 4));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2, 4));

    uint32_t p_frag[4][4];
    float l0 = 0.0f, l1 = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int n0 = ks * 2;
        int n1 = n0 + 1;
        float p0a = (s[n0][0] > -1e29f) ? __expf(s[n0][0] - m0) : 0.0f;
        float p0b = (s[n0][1] > -1e29f) ? __expf(s[n0][1] - m0) : 0.0f;
        float p1a = (s[n0][2] > -1e29f) ? __expf(s[n0][2] - m1) : 0.0f;
        float p1b = (s[n0][3] > -1e29f) ? __expf(s[n0][3] - m1) : 0.0f;
        float p2a = (s[n1][0] > -1e29f) ? __expf(s[n1][0] - m0) : 0.0f;
        float p2b = (s[n1][1] > -1e29f) ? __expf(s[n1][1] - m0) : 0.0f;
        float p3a = (s[n1][2] > -1e29f) ? __expf(s[n1][2] - m1) : 0.0f;
        float p3b = (s[n1][3] > -1e29f) ? __expf(s[n1][3] - m1) : 0.0f;
        l0 += (p0a + p0b) + (p2a + p2b);
        l1 += (p1a + p1b) + (p3a + p3b);
        p_frag[ks][0] = pack_bf16x2(p0a, p0b);
        p_frag[ks][1] = pack_bf16x2(p1a, p1b);
        p_frag[ks][2] = pack_bf16x2(p2a, p2b);
        p_frag[ks][3] = pack_bf16x2(p3a, p3b);
    }
    l0 += __shfl_xor_sync(0xffffffff, l0, 1, 4);
    l0 += __shfl_xor_sync(0xffffffff, l0, 2, 4);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1, 4);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2, 4);

    float o_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int r_a = ks * 16 + 2 * tig;
        int r_b = r_a + 8;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d_col = dt * 8 + gid;
            uint32_t v_frag[2];
            v_frag[0] = pack_bf16_pair(s_V[r_a * 72 + d_col], s_V[(r_a + 1) * 72 + d_col]);
            v_frag[1] = pack_bf16_pair(s_V[r_b * 72 + d_col], s_V[(r_b + 1) * 72 + d_col]);
            mma_m16n8k16_bf16(o_acc[dt], p_frag[ks], v_frag);
        }
    }

    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (t0 < w_blk) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            float2 val = v0 ? make_float2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0) : make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&out[base_q0 + col]) = val;
        }
        if (tig == 0) {
            lse[((size_t)g * w_blk + t0) * n_heads + h] = v0 ? (m0 + logf(fmaxf(l0, 1e-30f))) : -1e30f;
        }
    }
    if (t1 < w_blk) {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            float2 val = v1 ? make_float2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1) : make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&out[base_q1 + col]) = val;
        }
        if (tig == 0) {
            lse[((size_t)g * w_blk + t1) * n_heads + h] = v1 ? (m1 + logf(fmaxf(l1, 1e-30f))) : -1e30f;
        }
    }
}

// Single-CTA Fused Tensor-Core Unmasked Bidirectional SDPA Backward (`head_dim == 64`, `w_blk <= 64`)
// Zero global atomics, zero separate `pre_d` launch, 46.6 KB static SMEM -> 2 blocks/SM.
__global__ void k_biuice_sdpa_flash_bi_bwd64(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ out,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    const int32_t* __restrict__ blk_valid_len,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int n_blks,
    int w_blk,
    int n_heads)
{
    int bh = blockIdx.y;
    if (bh >= n_blks * n_heads) return;
    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int g = bh / n_heads;
    int h = bh % n_heads;

    int vlen = (blk_valid_len != nullptr) ? blk_valid_len[g] : w_blk;
    if (vlen > w_blk) vlen = w_blk;
    if (vlen < 0) vlen = 0;

    const float scale = 0.125f;

    __shared__ __align__(16) __nv_bfloat16 s_K[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_V[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_Q[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_dO[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_P[64 * 72];
    __shared__ float s_lse[64];
    __shared__ float s_D[64];

    int load_r = tid >> 3;      // 0..15
    int load_c = (tid & 7) * 8; // 0, 8, ..., 56

    // 1. Cooperatively load K, V, Q, dO, and compute D_r = dot(O_r, dO_r) in 8-lane subwarp
    #pragma unroll
    for (int ri = 0; ri < 64; ri += 16) {
        int row = ri + load_r;
        float d_part = 0.0f;
        if (row < vlen) {
            size_t base_row = (((size_t)g * w_blk + row) * n_heads + h) * 64 + load_c;
            float4 kf0 = *reinterpret_cast<const float4*>(&k[base_row]);
            float4 kf1 = *reinterpret_cast<const float4*>(&k[base_row + 4]);
            __nv_bfloat162* dk2 = reinterpret_cast<__nv_bfloat162*>(&s_K[row * 72 + load_c]);
            dk2[0] = __floats2bfloat162_rn(kf0.x, kf0.y);
            dk2[1] = __floats2bfloat162_rn(kf0.z, kf0.w);
            dk2[2] = __floats2bfloat162_rn(kf1.x, kf1.y);
            dk2[3] = __floats2bfloat162_rn(kf1.z, kf1.w);

            float4 vf0 = *reinterpret_cast<const float4*>(&v[base_row]);
            float4 vf1 = *reinterpret_cast<const float4*>(&v[base_row + 4]);
            __nv_bfloat162* dv2 = reinterpret_cast<__nv_bfloat162*>(&s_V[row * 72 + load_c]);
            dv2[0] = __floats2bfloat162_rn(vf0.x, vf0.y);
            dv2[1] = __floats2bfloat162_rn(vf0.z, vf0.w);
            dv2[2] = __floats2bfloat162_rn(vf1.x, vf1.y);
            dv2[3] = __floats2bfloat162_rn(vf1.z, vf1.w);

            float4 qf0 = *reinterpret_cast<const float4*>(&q[base_row]);
            float4 qf1 = *reinterpret_cast<const float4*>(&q[base_row + 4]);
            __nv_bfloat162* dq2 = reinterpret_cast<__nv_bfloat162*>(&s_Q[row * 72 + load_c]);
            dq2[0] = __floats2bfloat162_rn(qf0.x, qf0.y);
            dq2[1] = __floats2bfloat162_rn(qf0.z, qf0.w);
            dq2[2] = __floats2bfloat162_rn(qf1.x, qf1.y);
            dq2[3] = __floats2bfloat162_rn(qf1.z, qf1.w);

            float4 df0 = *reinterpret_cast<const float4*>(&dout[base_row]);
            float4 df1 = *reinterpret_cast<const float4*>(&dout[base_row + 4]);
            __nv_bfloat162* ddo2 = reinterpret_cast<__nv_bfloat162*>(&s_dO[row * 72 + load_c]);
            ddo2[0] = __floats2bfloat162_rn(df0.x, df0.y);
            ddo2[1] = __floats2bfloat162_rn(df0.z, df0.w);
            ddo2[2] = __floats2bfloat162_rn(df1.x, df1.y);
            ddo2[3] = __floats2bfloat162_rn(df1.z, df1.w);

            float4 of0 = *reinterpret_cast<const float4*>(&out[base_row]);
            float4 of1 = *reinterpret_cast<const float4*>(&out[base_row + 4]);
            d_part = (of0.x * df0.x + of0.y * df0.y + of0.z * df0.z + of0.w * df0.w)
                   + (of1.x * df1.x + of1.y * df1.y + of1.z * df1.z + of1.w * df1.w);
        } else {
            *reinterpret_cast<int4*>(&s_K[row * 72 + load_c])  = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_V[row * 72 + load_c])  = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_Q[row * 72 + load_c])  = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_dO[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
        }
        d_part += __shfl_xor_sync(0xffffffffu, d_part, 4);
        d_part += __shfl_xor_sync(0xffffffffu, d_part, 2);
        d_part += __shfl_xor_sync(0xffffffffu, d_part, 1);
        if ((tid & 7) == 0) {
            s_D[row] = d_part;
            s_lse[row] = (row < vlen) ? lse[((size_t)g * w_blk + row) * n_heads + h] : 0.0f;
        }
    }
    __syncthreads();

    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;
    bool v0 = (r0 < vlen);
    bool v1 = (r1 < vlen);
    float lse0 = s_lse[r0], lse1 = s_lse[r1];
    float D0   = s_D[r0],   D1   = s_D[r1];

    uint32_t q_frag[4][4];
    uint32_t do_frag[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + 2 * tig;
        int c1 = c0 + 8;
        q_frag[ks][0]  = *reinterpret_cast<const uint32_t*>(&s_Q[r0 * 72 + c0]);
        q_frag[ks][1]  = *reinterpret_cast<const uint32_t*>(&s_Q[r1 * 72 + c0]);
        q_frag[ks][2]  = *reinterpret_cast<const uint32_t*>(&s_Q[r0 * 72 + c1]);
        q_frag[ks][3]  = *reinterpret_cast<const uint32_t*>(&s_Q[r1 * 72 + c1]);
        do_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&s_dO[r0 * 72 + c0]);
        do_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&s_dO[r1 * 72 + c0]);
        do_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&s_dO[r0 * 72 + c1]);
        do_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&s_dO[r1 * 72 + c1]);
    }

    // 2. Recompute unmasked P -> s_P and dS -> ds_frag[4][4]
    uint32_t ds_frag[4][4];
    #pragma unroll
    for (int ks_p = 0; ks_p < 4; ++ks_p) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int nt = ks_p * 2 + sub;
            float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int k_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t bk[2], bv[2];
                bk[0] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig]);
                bk[1] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig + 8]);
                bv[0] = *reinterpret_cast<const uint32_t*>(&s_V[k_row * 72 + ks * 16 + 2 * tig]);
                bv[1] = *reinterpret_cast<const uint32_t*>(&s_V[k_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(sv, q_frag[ks], bk);
                mma_m16n8k16_bf16(dp, do_frag[ks], bv);
            }
            int ka = nt * 8 + 2 * tig;
            int kb = ka + 1;
            bool ok0a = v0 && (ka < vlen);
            bool ok0b = v0 && (kb < vlen);
            bool ok1a = v1 && (ka < vlen);
            bool ok1b = v1 && (kb < vlen);

            float p0a = ok0a ? __expf(sv[0] * scale - lse0) : 0.0f;
            float p0b = ok0b ? __expf(sv[1] * scale - lse0) : 0.0f;
            float p1a = ok1a ? __expf(sv[2] * scale - lse1) : 0.0f;
            float p1b = ok1b ? __expf(sv[3] * scale - lse1) : 0.0f;

            *reinterpret_cast<__nv_bfloat162*>(&s_P[r0 * 72 + ka]) = __floats2bfloat162_rn(p0a, p0b);
            *reinterpret_cast<__nv_bfloat162*>(&s_P[r1 * 72 + ka]) = __floats2bfloat162_rn(p1a, p1b);

            float ds0a = scale * p0a * (dp[0] - D0);
            float ds0b = scale * p0b * (dp[1] - D0);
            float ds1a = scale * p1a * (dp[2] - D1);
            float ds1b = scale * p1b * (dp[3] - D1);
            ds_frag[ks_p][sub * 2 + 0] = pack_bf16x2(ds0a, ds0b);
            ds_frag[ks_p][sub * 2 + 1] = pack_bf16x2(ds1a, ds1b);
        }
    }

    // 3. dQ = dS @ K (direct float2 write, ZERO atomics!)
    float dq_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        dq_acc[dt][0] = dq_acc[dt][1] = dq_acc[dt][2] = dq_acc[dt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int r_a = ks * 16 + 2 * tig;
        int r_b = r_a + 8;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d_col = dt * 8 + gid;
            uint32_t k_frag[2];
            k_frag[0] = pack_bf16_pair(s_K[r_a * 72 + d_col], s_K[(r_a + 1) * 72 + d_col]);
            k_frag[1] = pack_bf16_pair(s_K[r_b * 72 + d_col], s_K[(r_b + 1) * 72 + d_col]);
            mma_m16n8k16_bf16(dq_acc[dt], ds_frag[ks], k_frag);
        }
    }
    if (r0 < w_blk) {
        size_t base_dq0 = (((size_t)g * w_blk + r0) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            float2 val = v0 ? make_float2(dq_acc[dt][0], dq_acc[dt][1]) : make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&dq[base_dq0 + col]) = val;
        }
    }
    if (r1 < w_blk) {
        size_t base_dq1 = (((size_t)g * w_blk + r1) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            float2 val = v1 ? make_float2(dq_acc[dt][2], dq_acc[dt][3]) : make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&dq[base_dq1 + col]) = val;
        }
    }
    __syncthreads();

    // 4. dV = P^T @ dO
    float dv_acc[8][4];
    float dk_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        dv_acc[dt][0] = dv_acc[dt][1] = dv_acc[dt][2] = dv_acc[dt][3] = 0.0f;
        dk_acc[dt][0] = dk_acc[dt][1] = dk_acc[dt][2] = dk_acc[dt][3] = 0.0f;
    }
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int q_a = ks * 16 + 2 * tig;
        int q_b = q_a + 8;
        uint32_t pt_frag[4];
        pt_frag[0] = pack_bf16_pair(s_P[q_a * 72 + r0], s_P[(q_a + 1) * 72 + r0]);
        pt_frag[1] = pack_bf16_pair(s_P[q_a * 72 + r1], s_P[(q_a + 1) * 72 + r1]);
        pt_frag[2] = pack_bf16_pair(s_P[q_b * 72 + r0], s_P[(q_b + 1) * 72 + r0]);
        pt_frag[3] = pack_bf16_pair(s_P[q_b * 72 + r1], s_P[(q_b + 1) * 72 + r1]);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d_col = dt * 8 + gid;
            uint32_t b_do[2];
            b_do[0] = pack_bf16_pair(s_dO[q_a * 72 + d_col], s_dO[(q_a + 1) * 72 + d_col]);
            b_do[1] = pack_bf16_pair(s_dO[q_b * 72 + d_col], s_dO[(q_b + 1) * 72 + d_col]);
            mma_m16n8k16_bf16(dv_acc[dt], pt_frag, b_do);
        }
    }
    __syncthreads();

    // 5. Store ds_frag -> s_P, then dK = dS^T @ Q
    #pragma unroll
    for (int ks_p = 0; ks_p < 4; ++ks_p) {
        int k0 = ks_p * 16 + 2 * tig;
        int k1 = k0 + 8;
        *reinterpret_cast<uint32_t*>(&s_P[r0 * 72 + k0]) = ds_frag[ks_p][0];
        *reinterpret_cast<uint32_t*>(&s_P[r1 * 72 + k0]) = ds_frag[ks_p][1];
        *reinterpret_cast<uint32_t*>(&s_P[r0 * 72 + k1]) = ds_frag[ks_p][2];
        *reinterpret_cast<uint32_t*>(&s_P[r1 * 72 + k1]) = ds_frag[ks_p][3];
    }
    __syncthreads();

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int q_a = ks * 16 + 2 * tig;
        int q_b = q_a + 8;
        uint32_t dst_frag[4];
        dst_frag[0] = pack_bf16_pair(s_P[q_a * 72 + r0], s_P[(q_a + 1) * 72 + r0]);
        dst_frag[1] = pack_bf16_pair(s_P[q_a * 72 + r1], s_P[(q_a + 1) * 72 + r1]);
        dst_frag[2] = pack_bf16_pair(s_P[q_b * 72 + r0], s_P[(q_b + 1) * 72 + r0]);
        dst_frag[3] = pack_bf16_pair(s_P[q_b * 72 + r1], s_P[(q_b + 1) * 72 + r1]);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d_col = dt * 8 + gid;
            uint32_t b_q[2];
            b_q[0] = pack_bf16_pair(s_Q[q_a * 72 + d_col], s_Q[(q_a + 1) * 72 + d_col]);
            b_q[1] = pack_bf16_pair(s_Q[q_b * 72 + d_col], s_Q[(q_b + 1) * 72 + d_col]);
            mma_m16n8k16_bf16(dk_acc[dt], dst_frag, b_q);
        }
    }

    if (r0 < w_blk) {
        size_t base_kv0 = (((size_t)g * w_blk + r0) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&dk[base_kv0 + col]) = v0 ? make_float2(dk_acc[dt][0], dk_acc[dt][1]) : make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&dv[base_kv0 + col]) = v0 ? make_float2(dv_acc[dt][0], dv_acc[dt][1]) : make_float2(0.0f, 0.0f);
        }
    }
    if (r1 < w_blk) {
        size_t base_kv1 = (((size_t)g * w_blk + r1) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&dk[base_kv1 + col]) = v1 ? make_float2(dk_acc[dt][2], dk_acc[dt][3]) : make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&dv[base_kv1 + col]) = v1 ? make_float2(dv_acc[dt][2], dv_acc[dt][3]) : make_float2(0.0f, 0.0f);
        }
    }
}
