#pragma once
#include "00/common.cuh"

extern "C" {
// Fused Tensor-Core FlashAttention-style MES-KV forward for head_dim == 64, bank_cap <= 256.
// Eliminates q_pad, s_buf, p_buf, o_pad, 2x cuBLAS launches, k_mes_softmax_fwd, and 98% of udelta atomics.
// Grid: dim3((chunk_sz + 63) / 64, bh), Block: 128 threads (4 warps x 16 queries = 64 queries/block)
// SMEM: 43 KB (in-place BF16 s_SP[64*256]=32KB + s_KV[64*72]=9.2KB + s_ud[256]=1KB) -> 2 blocks/SM (8 warps/SM)
__global__ void k_mes_flash_fwd64(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ bk16,
    const __nv_bfloat16* __restrict__ bv16,
    const float* __restrict__ bmass,
    const unsigned short* __restrict__ bpos,
    float* __restrict__ out,
    float* __restrict__ lse,
    float* __restrict__ udelta,
    int seq_len, int n_heads, int chunk_sz, int bank_cap, int c, int m_cap)
{
    int q_blk = blockIdx.x * 64;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int b = bh / n_heads;
    int h = bh % n_heads;
    int t_chunk = c * chunk_sz;

    // Chunk 0: zero output and set lse = -1e30f directly (no bank slots yet)
    if (c == 0 || m_cap <= 0) {
        for (int r = warp_id; r < 64; r += 4) {
            int ql = q_blk + r;
            int t = t_chunk + ql;
            if (ql < chunk_sz && t < seq_len) {
                size_t base_o = (((size_t)b * seq_len + t) * n_heads + h) * 64;
                *reinterpret_cast<float2*>(&out[base_o + lane * 2]) = make_float2(0.0f, 0.0f);
                if (lane == 0) lse[(size_t)bh * seq_len + t] = -1e30f;
            }
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 s_SP[64 * 256]; // 32768 B (S -> in-place P, matches cuBLAS BF16 s_buf)
    __shared__ __align__(16) __nv_bfloat16 s_KV[64 * 72];  //  9216 B (16B-aligned rows, 0 bank conflicts)
    __shared__ float s_mass[64];
    __shared__ unsigned short s_bp[64];
    __shared__ float s_ud[4][256];                         //  4096 B (warp-local udelta, zero SMEM atomics)

    const __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 64;
    const __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 64;
    const float* my_mass = bmass + (size_t)bh * bank_cap;
    const unsigned short* my_bp = bpos + (size_t)bh * bank_cap;
    float* my_ud = udelta + (size_t)bh * bank_cap;
    float rec_slope = (h < (n_heads >> 1)) ? 0.0f : 0.08f;
    const float scale = 0.125f; // 1 / sqrt(64)

    // 1. Load Q[64 x 64] into warp registers (pre-scaled by 1/sqrt(64) = 0.125)
    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;
    int ql0 = q_blk + r0, ql1 = q_blk + r1;
    int t0 = t_chunk + ql0, t1 = t_chunk + ql1;
    bool v0 = (ql0 < chunk_sz && t0 < seq_len);
    bool v1 = (ql1 < chunk_sz && t1 < seq_len);
    size_t base_q0 = v0 ? ((((size_t)b * seq_len + t0) * n_heads + h) * 64) : 0;
    size_t base_q1 = v1 ? ((((size_t)b * seq_len + t1) * n_heads + h) * 64) : 0;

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

    // 2. Phase 1: S = (scale * Q) @ K_bank^T -> s_SP[64 x 256] (BF16)
    int load_row = tid >> 3;       // 0..15 (16 rows per iter)
    int load_col = (tid & 7) * 8;  // 0, 8, ..., 56
    for (int n_base = 0; n_base < m_cap; n_base += 64) {
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 val = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bk16[(size_t)gm * 64 + load_col])
                : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_KV[s_loc * 72 + load_col]) = val;
        }
        if (tid < 64) {
            int gm_tid = n_base + tid;
            s_mass[tid] = (gm_tid < m_cap) ? my_mass[gm_tid] : 0.0f;
            s_bp[tid]   = (gm_tid < m_cap) ? my_bp[gm_tid] : 0;
        }
        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int k_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(d, q_frag[ks], b_frag);
            }
            int m_a = nt * 8 + 2 * tig;
            int m_b = m_a + 1;
            int gm_a = n_base + m_a;
            int gm_b = n_base + m_b;
            bool ok_a = (gm_a < m_cap && s_mass[m_a] > 0.0f);
            bool ok_b = (gm_b < m_cap && s_mass[m_b] > 0.0f);
            int bp_a = (int)s_bp[m_a];
            int bp_b = (int)s_bp[m_b];

            float s0a = (v0 && ok_a) ? (d[0] - rec_slope * __logf(1.0f + (float)(t0 - bp_a))) : -1e30f;
            float s0b = (v0 && ok_b) ? (d[1] - rec_slope * __logf(1.0f + (float)(t0 - bp_b))) : -1e30f;
            float s1a = (v1 && ok_a) ? (d[2] - rec_slope * __logf(1.0f + (float)(t1 - bp_a))) : -1e30f;
            float s1b = (v1 && ok_b) ? (d[3] - rec_slope * __logf(1.0f + (float)(t1 - bp_b))) : -1e30f;

            if (gm_a < m_cap) {
                *reinterpret_cast<__nv_bfloat162*>(&s_SP[r0 * 256 + gm_a]) = __floats2bfloat162_rn(s0a, s0b);
                *reinterpret_cast<__nv_bfloat162*>(&s_SP[r1 * 256 + gm_a]) = __floats2bfloat162_rn(s1a, s1b);
            }
        }
        __syncthreads();
    }

    // 3. Phase 2: Exact Softmax + lse + warp-local udelta -> in-place s_SP[64 x 256] (BF16)
    for (int m = lane; m < m_cap; m += 32) s_ud[warp_id][m] = 0.0f;
    int r_start = warp_id * 16;
    int n_it = (m_cap + 31) >> 5;
    for (int ri = 0; ri < 16; ++ri) {
        int r = r_start + ri;
        int ql = q_blk + r;
        int t = t_chunk + ql;
        if (ql >= chunk_sz || t >= seq_len) {
            for (int m = lane; m < m_cap; m += 32) s_SP[r * 256 + m] = __float2bfloat16(0.0f);
            continue;
        }
        float vals[8];
        float lmax = -1e30f;
        for (int it = 0; it < n_it; ++it) {
            int m = it * 32 + lane;
            float v = (m < m_cap) ? __bfloat162float(s_SP[r * 256 + m]) : -1e30f;
            vals[it] = v;
            if (v > lmax) lmax = v;
        }
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_xor_sync(0xffffffff, lmax, off);
            if (o > lmax) lmax = o;
        }
        if (lmax < -1e20f) {
            for (int m = lane; m < m_cap; m += 32) s_SP[r * 256 + m] = __float2bfloat16(0.0f);
            if (lane == 0) lse[(size_t)bh * seq_len + t] = -1e30f;
            continue;
        }
        float lsum = 0.0f;
        for (int it = 0; it < n_it; ++it) {
            float e = (vals[it] > -1e20f) ? __expf(vals[it] - lmax) : 0.0f;
            vals[it] = e;
            lsum += e;
        }
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffff, lsum, off);
        float inv_sum = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        if (lane == 0) lse[(size_t)bh * seq_len + t] = lmax + __logf(fmaxf(lsum, 1e-30f));

        for (int it = 0; it < n_it; ++it) {
            int m = it * 32 + lane;
            if (m < m_cap) {
                float p = vals[it] * inv_sum;
                s_SP[r * 256 + m] = __float2bfloat16(p);
                if (p > 1e-4f) s_ud[warp_id][m] += p;
            }
        }
    }
    __syncthreads();

    // Flush block-accumulated udelta once per block (2 atomics/chunk instead of 128!)
    for (int m = tid; m < m_cap; m += 128) {
        float u_tot = s_ud[0][m] + s_ud[1][m] + s_ud[2][m] + s_ud[3][m];
        if (u_tot > 0.0f) atomicAdd(&my_ud[m], u_tot);
    }

    // 4. Phase 3: O = P @ V_bank -> out (direct store, zero o_pad!)
    float o_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    for (int n_base = 0; n_base < m_cap; n_base += 64) {
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 raw = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bv16[(size_t)gm * 64 + load_col])
                : make_int4(0, 0, 0, 0);
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_KV[(load_col + k) * 72 + s_loc] = vp[k];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int k_base = n_base + ks * 16;
            if (k_base >= m_cap) break;
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(&s_SP[r0 * 256 + k_base + 2 * tig]);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(&s_SP[r1 * 256 + k_base + 2 * tig]);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(&s_SP[r0 * 256 + k_base + 2 * tig + 8]);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(&s_SP[r1 * 256 + k_base + 2 * tig + 8]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_row = dt * 8 + gid;
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(o_acc[dt], a_frag, b_frag);
            }
        }
        __syncthreads();
    }

    // Store O directly to out[b, t, h, d]
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int col = dt * 8 + 2 * tig;
        if (v0) *reinterpret_cast<float2*>(&out[base_q0 + col]) = make_float2(o_acc[dt][0], o_acc[dt][1]);
        if (v1) *reinterpret_cast<float2*>(&out[base_q1 + col]) = make_float2(o_acc[dt][2], o_acc[dt][3]);
    }
}

// Fused Tensor-Core FlashAttention-style MES-KV forward for head_dim == 32, bank_cap <= 256.
// Eliminates q_pad, s_buf, p_buf, o_pad, 2x cuBLAS launches, and k_mes_softmax_fwd per chunk for Hourglass-V2 & U-MES-KV.
__global__ void k_mes_flash_fwd32(
    const float* __restrict__ q,
    const __nv_bfloat16* __restrict__ bk16,
    const __nv_bfloat16* __restrict__ bv16,
    const float* __restrict__ bmass,
    const unsigned short* __restrict__ bpos,
    float* __restrict__ out,
    float* __restrict__ lse,
    float* __restrict__ udelta,
    int seq_len, int n_heads, int chunk_sz, int bank_cap, int c, int m_cap)
{
    int q_blk = blockIdx.x * 64;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int b = bh / n_heads;
    int h = bh % n_heads;
    int t_chunk = c * chunk_sz;

    if (c == 0 || m_cap <= 0) {
        for (int r = warp_id; r < 64; r += 4) {
            int ql = q_blk + r;
            int t = t_chunk + ql;
            if (ql < chunk_sz && t < seq_len) {
                size_t base_o = (((size_t)b * seq_len + t) * n_heads + h) * 32;
                if (lane < 16) {
                    *reinterpret_cast<float2*>(&out[base_o + lane * 2]) = make_float2(0.0f, 0.0f);
                }
                if (lane == 0) lse[(size_t)bh * seq_len + t] = -1e30f;
            }
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 s_SP[64 * 256]; // 32768 B
    __shared__ __align__(16) __nv_bfloat16 s_KV[64 * 72];  //  9216 B (holds both [64x32] and transposed [32x64])
    __shared__ float s_mass[64];
    __shared__ unsigned short s_bp[64];
    __shared__ float s_ud[4][256];

    const __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 32;
    const __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 32;
    const float* my_mass = bmass + (size_t)bh * bank_cap;
    const unsigned short* my_bp = bpos + (size_t)bh * bank_cap;
    float* my_ud = udelta + (size_t)bh * bank_cap;
    float rec_slope = (h < (n_heads >> 1)) ? 0.0f : 0.08f;
    const float scale = 0.1767766953f; // 1 / sqrt(32)

    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;
    int ql0 = q_blk + r0, ql1 = q_blk + r1;
    int t0 = t_chunk + ql0, t1 = t_chunk + ql1;
    bool v0 = (ql0 < chunk_sz && t0 < seq_len);
    bool v1 = (ql1 < chunk_sz && t1 < seq_len);
    size_t base_q0 = v0 ? ((((size_t)b * seq_len + t0) * n_heads + h) * 32) : 0;
    size_t base_q1 = v1 ? ((((size_t)b * seq_len + t1) * n_heads + h) * 32) : 0;

    uint32_t q_frag[2][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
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

    int load_row = tid >> 2;       // 0..31 (32 rows per iter)
    int load_col = (tid & 3) * 8;  // 0, 8, 16, 24
    for (int n_base = 0; n_base < m_cap; n_base += 64) {
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 32) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 val = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bk16[(size_t)gm * 32 + load_col])
                : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_KV[s_loc * 72 + load_col]) = val;
        }
        if (tid < 64) {
            int gm_tid = n_base + tid;
            s_mass[tid] = (gm_tid < m_cap) ? my_mass[gm_tid] : 0.0f;
            s_bp[tid]   = (gm_tid < m_cap) ? my_bp[gm_tid] : 0;
        }
        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int k_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(d, q_frag[ks], b_frag);
            }
            int m_a = nt * 8 + 2 * tig;
            int m_b = m_a + 1;
            int gm_a = n_base + m_a;
            int gm_b = n_base + m_b;
            bool ok_a = (gm_a < m_cap && s_mass[m_a] > 0.0f);
            bool ok_b = (gm_b < m_cap && s_mass[m_b] > 0.0f);
            int bp_a = (int)s_bp[m_a];
            int bp_b = (int)s_bp[m_b];

            float s0a = (v0 && ok_a) ? (d[0] - rec_slope * __logf(1.0f + (float)(t0 - bp_a))) : -1e30f;
            float s0b = (v0 && ok_b) ? (d[1] - rec_slope * __logf(1.0f + (float)(t0 - bp_b))) : -1e30f;
            float s1a = (v1 && ok_a) ? (d[2] - rec_slope * __logf(1.0f + (float)(t1 - bp_a))) : -1e30f;
            float s1b = (v1 && ok_b) ? (d[3] - rec_slope * __logf(1.0f + (float)(t1 - bp_b))) : -1e30f;

            if (gm_a < m_cap) {
                *reinterpret_cast<__nv_bfloat162*>(&s_SP[r0 * 256 + gm_a]) = __floats2bfloat162_rn(s0a, s0b);
                *reinterpret_cast<__nv_bfloat162*>(&s_SP[r1 * 256 + gm_a]) = __floats2bfloat162_rn(s1a, s1b);
            }
        }
        __syncthreads();
    }

    for (int m = lane; m < m_cap; m += 32) s_ud[warp_id][m] = 0.0f;
    int r_start = warp_id * 16;
    int n_it = (m_cap + 31) >> 5;
    for (int ri = 0; ri < 16; ++ri) {
        int r = r_start + ri;
        int ql = q_blk + r;
        int t = t_chunk + ql;
        if (ql >= chunk_sz || t >= seq_len) {
            for (int m = lane; m < m_cap; m += 32) s_SP[r * 256 + m] = __float2bfloat16(0.0f);
            continue;
        }
        float vals[8];
        float lmax = -1e30f;
        for (int it = 0; it < n_it; ++it) {
            int m = it * 32 + lane;
            float v = (m < m_cap) ? __bfloat162float(s_SP[r * 256 + m]) : -1e30f;
            vals[it] = v;
            if (v > lmax) lmax = v;
        }
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_xor_sync(0xffffffff, lmax, off);
            if (o > lmax) lmax = o;
        }
        if (lmax < -1e20f) {
            for (int m = lane; m < m_cap; m += 32) s_SP[r * 256 + m] = __float2bfloat16(0.0f);
            if (lane == 0) lse[(size_t)bh * seq_len + t] = -1e30f;
            continue;
        }
        float lsum = 0.0f;
        for (int it = 0; it < n_it; ++it) {
            float e = (vals[it] > -1e20f) ? __expf(vals[it] - lmax) : 0.0f;
            vals[it] = e;
            lsum += e;
        }
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffff, lsum, off);
        float inv_sum = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        if (lane == 0) lse[(size_t)bh * seq_len + t] = lmax + __logf(fmaxf(lsum, 1e-30f));

        for (int it = 0; it < n_it; ++it) {
            int m = it * 32 + lane;
            if (m < m_cap) {
                float p = vals[it] * inv_sum;
                s_SP[r * 256 + m] = __float2bfloat16(p);
                if (p > 1e-4f) s_ud[warp_id][m] += p;
            }
        }
    }
    __syncthreads();

    for (int m = tid; m < m_cap; m += 128) {
        float u_tot = s_ud[0][m] + s_ud[1][m] + s_ud[2][m] + s_ud[3][m];
        if (u_tot > 0.0f) atomicAdd(&my_ud[m], u_tot);
    }

    float o_acc[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    for (int n_base = 0; n_base < m_cap; n_base += 64) {
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 32) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 raw = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bv16[(size_t)gm * 32 + load_col])
                : make_int4(0, 0, 0, 0);
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_KV[(load_col + k) * 72 + s_loc] = vp[k];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int k_base = n_base + ks * 16;
            if (k_base >= m_cap) break;
            uint32_t a_frag[4];
            a_frag[0] = *reinterpret_cast<const uint32_t*>(&s_SP[r0 * 256 + k_base + 2 * tig]);
            a_frag[1] = *reinterpret_cast<const uint32_t*>(&s_SP[r1 * 256 + k_base + 2 * tig]);
            a_frag[2] = *reinterpret_cast<const uint32_t*>(&s_SP[r0 * 256 + k_base + 2 * tig + 8]);
            a_frag[3] = *reinterpret_cast<const uint32_t*>(&s_SP[r1 * 256 + k_base + 2 * tig + 8]);
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                int d_row = dt * 8 + gid;
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(o_acc[dt], a_frag, b_frag);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        int col = dt * 8 + 2 * tig;
        if (v0) *reinterpret_cast<float2*>(&out[base_q0 + col]) = make_float2(o_acc[dt][0], o_acc[dt][1]);
        if (v1) *reinterpret_cast<float2*>(&out[base_q1 + col]) = make_float2(o_acc[dt][2], o_acc[dt][3]);
    }
}

void galois_cuda_mes_kv_fwd_f32(
    const float* q, const float* k, const float* v, const float* beta_logit,
    int* assign_out, unsigned short* k_old_out, unsigned short* v_old_out, float* mass_old_out,
    float* hist_mass_out, unsigned short* hist_bp_out, int* hist_act_out,
    float* final_bk_out, float* final_bv_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bank = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    // Write directly into final_bk_out / final_bv_out (eliminates end-of-fwd D2D memcpy)
    float* bk     = final_bk_out;
    float* bv     = final_bv_out;
    float* bmass  = ensure_buf(g_mes_bmass,  g_mes_bmass_cap,  total_m_bank);
    float* butil  = ensure_buf(g_mes_butil,  g_mes_butil_cap,  total_m_bank);
    float* udelta = ensure_buf(g_mes_udelta, g_mes_udelta_cap, total_m_bank);
    unsigned short* bpos = ensure_buf(g_mes_bpos, g_mes_bpos_cap, total_m_bank);
    int* cur_act  = ensure_buf(g_mes_act,    g_mes_act_cap,    (size_t)bh);

    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_bank);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_bank);
    const bool use_flash64 = (head_dim == 64 && bank_cap <= 256);
    const bool use_flash32 = (head_dim == 32 && bank_cap <= 256);
    const bool use_flash = use_flash64 || use_flash32;
    __nv_bfloat16* q_pad = nullptr;
    __nv_bfloat16* s_buf = nullptr;
    __nv_bfloat16* p_buf = nullptr;
    float* o_pad         = nullptr;
    if (!use_flash) {
        q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
        s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
        p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
        o_pad = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);
    }

    static int mes_prof = -1;
    if (mes_prof < 0) mes_prof = (getenv("MES_PROF") != nullptr) ? 1 : 0;
    cudaEvent_t ev0, ev1;
    float t_init = 0, t_qk = 0, t_sm = 0, t_pv = 0, t_upd = 0, t_out = 0;
    if (mes_prof) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventRecord(ev0); }

    size_t init_n = total_kv_bank;
    size_t tot_o0 = use_flash ? 0 : ((size_t)bh * chunk_sz * head_dim);
    if (tot_o0 > init_n) init_n = tot_o0;
    k_mes_init_zero<<<(int)((init_n + 255) / 256), 256>>>(
        bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
        hist_mass_out, hist_bp_out, hist_act_out, use_flash ? nullptr : o_pad, lse,
        bh, n_chunks, chunk_sz, seq_len, use_flash ? 0 : pad_len, bank_cap, head_dim);
    if (!use_flash) {
        k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
            q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    }
    if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_init += d; }

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = 0; c < n_chunks; ++c) {
        if (use_flash64) {
            int m_cap = c * chunk_sz;
            if (m_cap > bank_cap) m_cap = bank_cap;
            if (mes_prof) cudaEventRecord(ev0);
            k_mes_flash_fwd64<<<dim3((chunk_sz + 63) / 64, bh), 128>>>(
                q, bk16, bv16, bmass, bpos, out, lse, udelta,
                seq_len, n_heads, chunk_sz, bank_cap, c, m_cap);
            if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_qk += d; }
        } else if (use_flash32) {
            int m_cap = c * chunk_sz;
            if (m_cap > bank_cap) m_cap = bank_cap;
            if (mes_prof) cudaEventRecord(ev0);
            k_mes_flash_fwd32<<<dim3((chunk_sz + 63) / 64, bh), 128>>>(
                q, bk16, bv16, bmass, bpos, out, lse, udelta,
                seq_len, n_heads, chunk_sz, bank_cap, c, m_cap);
            if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_qk += d; }
        } else if (c > 0) {
            int m_cap = c * chunk_sz;
            if (m_cap > bank_cap) m_cap = bank_cap;
            if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
            if (m_cap > bank_cap) m_cap = bank_cap;
            long long str_s = (long long)chunk_sz * m_cap;

            if (mes_prof) cudaEventRecord(ev0);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_qk += d; cudaEventRecord(ev0); }

            k_mes_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, bmass, bpos, p_buf, lse, udelta, n_heads, seq_len, chunk_sz, bank_cap, c, m_cap);
            if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_sm += d; cudaEventRecord(ev0); }

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_k,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_pv += d; }
        }

        // Update bank (FP32 + BF16) and snapshot hist[c+1] in one fused kernel
        if (c < n_chunks - 1) {
            if (mes_prof) cudaEventRecord(ev0);
            if (head_dim == 32 && bank_cap <= 256 && chunk_sz <= 64) {
                k_mes_update_chunk_smem<<<bh, 256>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, n_chunks, chunk_sz, c, bank_cap, tau);
            } else if (head_dim == 64 && bank_cap <= 256 && chunk_sz <= 128) {
                static bool smem64_init = false;
                if (!smem64_init) {
                    cudaFuncSetAttribute(k_mes_update_chunk_smem64, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
                    smem64_init = true;
                }
                k_mes_update_chunk_smem64<<<bh, 256, 65536>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, n_chunks, chunk_sz, c, bank_cap, tau);
            } else {
                k_mes_update_chunk<<<bh, 256>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, head_dim, n_chunks, chunk_sz, c, bank_cap, tau);
            }
            if (mes_prof) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_upd += d; }
        }
    }

    if (mes_prof) cudaEventRecord(ev0);
    if (!use_flash) {
        size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
        k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
            o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
    }
    if (mes_prof) {
        cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_out += d;
        static int cnt_f = 0;
        if (++cnt_f == 5) {
            printf("  [MES_PROF FWD] init=%.3f qk=%.3f sm=%.3f pv=%.3f upd=%.3f out=%.3f | sum=%.3f ms\n",
                   t_init, t_qk, t_sm, t_pv, t_upd, t_out, t_init+t_qk+t_sm+t_pv+t_upd+t_out);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
}


} // extern "C"
