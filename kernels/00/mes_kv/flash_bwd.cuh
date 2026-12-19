#pragma once
#include "00/common.cuh"

extern "C" {
// Fused Tensor-Core FlashAttention-style MES-KV backward for head_dim == 64, bank_cap <= 256.
// Replaces 5x cuBLAS GEMMs + k_mes_bwd_p_ds + q_pad/do_pad/dq_pad transposes with 1 fused kernel per chunk.
// Grid: dim3((chunk_sz + 63) / 64, bh), Block: 128 threads (4 warps x 16 queries = 64 queries/block)
// SMEM: ~47 KB static (5 x 64*72 BF16 = 46080 B + small metadata) -> 2 blocks/SM (8 warps/SM)
__global__ void k_mes_flash_bwd64(
    const float* __restrict__ q,
    const float* __restrict__ dout,
    const __nv_bfloat16* __restrict__ bk16,
    const __nv_bfloat16* __restrict__ bv16,
    const float* __restrict__ hist_mass,
    const unsigned short* __restrict__ hist_bp,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    float* __restrict__ dq,
    float* __restrict__ gk,
    float* __restrict__ gv,
    int seq_len, int n_heads, int n_chunks, int chunk_sz, int bank_cap, int c, int m_cap)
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
                size_t base_dq = (((size_t)b * seq_len + t) * n_heads + h) * 64;
                *reinterpret_cast<float2*>(&dq[base_dq + lane * 2]) = make_float2(0.0f, 0.0f);
            }
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 s_Q_t[64 * 72];  // 9216 B: [d][q_loc] (unscaled Q)
    __shared__ __align__(16) __nv_bfloat16 s_dO_t[64 * 72]; // 9216 B: [d][q_loc]
    __shared__ __align__(16) __nv_bfloat16 s_KV[64 * 72];   // 9216 B: reused for K, V, K^T
    __shared__ __align__(16) __nv_bfloat16 s_P_t[64 * 72];  // 9216 B: [s_loc][q_loc]
    __shared__ __align__(16) __nv_bfloat16 s_dS_t[64 * 72]; // 9216 B: [s_loc][q_loc]
    __shared__ float s_lse[64];
    __shared__ float s_D[64];
    __shared__ float s_hm[64];
    __shared__ unsigned short s_hbp[64];

    const __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 64;
    const __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 64;
    float* my_gk = gk + (size_t)bh * bank_cap * 64;
    float* my_gv = gv + (size_t)bh * bank_cap * 64;
    size_t hist_base = ((size_t)bh * n_chunks + c) * bank_cap;
    const float* hm_row = hist_mass + hist_base;
    const unsigned short* hbp_row = hist_bp + hist_base;
    float rec_slope = (h < (n_heads >> 1)) ? 0.0f : 0.08f;
    const float scale = 0.125f;

    // 1. Preload s_lse, s_D, s_Q_t, s_dO_t (once for all n_base tiles)
    if (tid < 64) {
        int ql = q_blk + tid;
        int t = t_chunk + ql;
        if (ql < chunk_sz && t < seq_len) {
            s_lse[tid] = lse[(size_t)bh * seq_len + t];
            s_D[tid]   = d_arr[((size_t)b * seq_len + t) * n_heads + h];
        } else {
            s_lse[tid] = -1e30f;
            s_D[tid]   = 0.0f;
        }
    }
    int load_row = tid >> 3;       // 0..15
    int load_col = (tid & 7) * 8;  // 0, 8, ..., 56
    #pragma unroll
    for (int ri = 0; ri < 64; ri += 16) {
        int r = ri + load_row;
        int ql = q_blk + r;
        int t = t_chunk + ql;
        bool valid = (ql < chunk_sz && t < seq_len);
        size_t base = valid ? ((((size_t)b * seq_len + t) * n_heads + h) * 64 + load_col) : 0;
        #pragma unroll
        for (int k = 0; k < 8; k += 2) {
            float2 qv = valid ? *reinterpret_cast<const float2*>(&q[base + k]) : make_float2(0.0f, 0.0f);
            float2 ov = valid ? *reinterpret_cast<const float2*>(&dout[base + k]) : make_float2(0.0f, 0.0f);
            s_Q_t[(load_col + k) * 72 + r]      = __float2bfloat16(qv.x);
            s_Q_t[(load_col + k + 1) * 72 + r]  = __float2bfloat16(qv.y);
            s_dO_t[(load_col + k) * 72 + r]     = __float2bfloat16(ov.x);
            s_dO_t[(load_col + k + 1) * 72 + r] = __float2bfloat16(ov.y);
        }
    }

    // Load scaled Q and dO into warp registers for S = (scale*Q)@K^T and dP = dO@V^T
    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;
    int ql0 = q_blk + r0, ql1 = q_blk + r1;
    int t0 = t_chunk + ql0, t1 = t_chunk + ql1;
    bool v0 = (ql0 < chunk_sz && t0 < seq_len);
    bool v1 = (ql1 < chunk_sz && t1 < seq_len);
    size_t base_q0 = v0 ? ((((size_t)b * seq_len + t0) * n_heads + h) * 64) : 0;
    size_t base_q1 = v1 ? ((((size_t)b * seq_len + t1) * n_heads + h) * 64) : 0;

    uint32_t q_frag[4][4], do_frag[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + 2 * tig;
        int c1 = c0 + 8;
        if (v0) {
            float2 q0 = *reinterpret_cast<const float2*>(&q[base_q0 + c0]);
            float2 q2 = *reinterpret_cast<const float2*>(&q[base_q0 + c1]);
            q_frag[ks][0] = pack_bf16x2(q0.x * scale, q0.y * scale);
            q_frag[ks][2] = pack_bf16x2(q2.x * scale, q2.y * scale);
            float2 o0 = *reinterpret_cast<const float2*>(&dout[base_q0 + c0]);
            float2 o2 = *reinterpret_cast<const float2*>(&dout[base_q0 + c1]);
            do_frag[ks][0] = pack_bf16x2(o0.x, o0.y);
            do_frag[ks][2] = pack_bf16x2(o2.x, o2.y);
        } else {
            q_frag[ks][0] = 0u; q_frag[ks][2] = 0u;
            do_frag[ks][0] = 0u; do_frag[ks][2] = 0u;
        }
        if (v1) {
            float2 q1 = *reinterpret_cast<const float2*>(&q[base_q1 + c0]);
            float2 q3 = *reinterpret_cast<const float2*>(&q[base_q1 + c1]);
            q_frag[ks][1] = pack_bf16x2(q1.x * scale, q1.y * scale);
            q_frag[ks][3] = pack_bf16x2(q3.x * scale, q3.y * scale);
            float2 o1 = *reinterpret_cast<const float2*>(&dout[base_q1 + c0]);
            float2 o3 = *reinterpret_cast<const float2*>(&dout[base_q1 + c1]);
            do_frag[ks][1] = pack_bf16x2(o1.x, o1.y);
            do_frag[ks][3] = pack_bf16x2(o3.x, o3.y);
        } else {
            q_frag[ks][1] = 0u; q_frag[ks][3] = 0u;
            do_frag[ks][1] = 0u; do_frag[ks][3] = 0u;
        }
    }
    __syncthreads();

    float lse0 = s_lse[r0], lse1 = s_lse[r1];
    float D0   = s_D[r0],   D1   = s_D[r1];
    bool ok_q0 = v0 && (lse0 > -1e20f);
    bool ok_q1 = v1 && (lse1 > -1e20f);

    float dq_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;
    }

    // 2. Loop over bank slots in tiles of 64
    for (int n_base = 0; n_base < m_cap; n_base += 64) {
        // 2a. Load K_tile[n_base..+64] row-major into s_KV + metadata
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
            int gm = n_base + tid;
            s_hm[tid]  = (gm < m_cap) ? hm_row[gm] : 0.0f;
            s_hbp[tid] = (gm < m_cap) ? hbp_row[gm] : 0;
        }
        __syncthreads();

        // Compute S = (scale*Q)@K^T -> P = exp(S - lse) -> store into s_P_t[s_loc][q_loc]
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int k_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(s, q_frag[ks], b_frag);
            }
            int m_a = nt * 8 + 2 * tig;
            int m_b = m_a + 1;
            bool ok_a = ((n_base + m_a) < m_cap && s_hm[m_a] > 0.0f);
            bool ok_b = ((n_base + m_b) < m_cap && s_hm[m_b] > 0.0f);
            int bp_a = (int)s_hbp[m_a];
            int bp_b = (int)s_hbp[m_b];

            float p0a = (ok_q0 && ok_a) ? __expf((s[0] - rec_slope * __logf(1.0f + (float)(t0 - bp_a))) - lse0) : 0.0f;
            float p0b = (ok_q0 && ok_b) ? __expf((s[1] - rec_slope * __logf(1.0f + (float)(t0 - bp_b))) - lse0) : 0.0f;
            float p1a = (ok_q1 && ok_a) ? __expf((s[2] - rec_slope * __logf(1.0f + (float)(t1 - bp_a))) - lse1) : 0.0f;
            float p1b = (ok_q1 && ok_b) ? __expf((s[3] - rec_slope * __logf(1.0f + (float)(t1 - bp_b))) - lse1) : 0.0f;

            s_P_t[m_a * 72 + r0] = __float2bfloat16(p0a);
            s_P_t[m_b * 72 + r0] = __float2bfloat16(p0b);
            s_P_t[m_a * 72 + r1] = __float2bfloat16(p1a);
            s_P_t[m_b * 72 + r1] = __float2bfloat16(p1b);
        }
        __syncthreads();

        // 2b. Load V_tile[n_base..+64] row-major into s_KV
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 val = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bv16[(size_t)gm * 64 + load_col])
                : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_KV[s_loc * 72 + load_col]) = val;
        }
        __syncthreads();

        // Compute dP = dO@V^T -> dS = P*(dP - D)*scale -> store s_dS_t + keep ds_reg for dQ!
        float ds_reg[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float dp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int v_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[v_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[v_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dp, do_frag[ks], b_frag);
            }
            int m_a = nt * 8 + 2 * tig;
            int m_b = m_a + 1;
            float p0a = __bfloat162float(s_P_t[m_a * 72 + r0]);
            float p0b = __bfloat162float(s_P_t[m_b * 72 + r0]);
            float p1a = __bfloat162float(s_P_t[m_a * 72 + r1]);
            float p1b = __bfloat162float(s_P_t[m_b * 72 + r1]);

            float ds0a = p0a * (dp[0] - D0) * scale;
            float ds0b = p0b * (dp[1] - D0) * scale;
            float ds1a = p1a * (dp[2] - D1) * scale;
            float ds1b = p1b * (dp[3] - D1) * scale;

            ds_reg[nt][0] = ds0a; ds_reg[nt][1] = ds0b;
            ds_reg[nt][2] = ds1a; ds_reg[nt][3] = ds1b;

            s_dS_t[m_a * 72 + r0] = __float2bfloat16(ds0a);
            s_dS_t[m_b * 72 + r0] = __float2bfloat16(ds0b);
            s_dS_t[m_a * 72 + r1] = __float2bfloat16(ds1a);
            s_dS_t[m_b * 72 + r1] = __float2bfloat16(ds1b);
        }
        __syncthreads();

        // 2c. Load K_tile transposed into s_KV[d][s_loc] for dQ += dS @ K_tile
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 raw = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bk16[(size_t)gm * 64 + load_col])
                : make_int4(0, 0, 0, 0);
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_KV[(load_col + k) * 72 + s_loc] = kp[k];
            }
        }
        __syncthreads();

        // dQ += ds_reg @ K_tile (zero SMEM reads for dS!)
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a_frag[4];
            a_frag[0] = pack_bf16x2(ds_reg[2 * ks][0],     ds_reg[2 * ks][1]);
            a_frag[1] = pack_bf16x2(ds_reg[2 * ks][2],     ds_reg[2 * ks][3]);
            a_frag[2] = pack_bf16x2(ds_reg[2 * ks + 1][0], ds_reg[2 * ks + 1][1]);
            a_frag[3] = pack_bf16x2(ds_reg[2 * ks + 1][2], ds_reg[2 * ks + 1][3]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_row = dt * 8 + gid;
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dq_acc[dt], a_frag, b_frag);
            }
        }

        // 2d. dV_tile = s_P_t @ s_dO_t^T (each warp owns 16 slots: s0 = warp_id*16 + gid, s1 = s0 + 8)
        int s0 = warp_id * 16 + gid;
        int s1 = s0 + 8;
        int gs0 = n_base + s0, gs1 = n_base + s1;
        float dv_acc[8][4], dk_acc[8][4];
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;
            dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t ap[4], ads[4];
            ap[0]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s0 * 72 + ks * 16 + 2 * tig]);
            ap[1]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s1 * 72 + ks * 16 + 2 * tig]);
            ap[2]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s0 * 72 + ks * 16 + 2 * tig + 8]);
            ap[3]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s1 * 72 + ks * 16 + 2 * tig + 8]);
            ads[0] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s0 * 72 + ks * 16 + 2 * tig]);
            ads[1] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s1 * 72 + ks * 16 + 2 * tig]);
            ads[2] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s0 * 72 + ks * 16 + 2 * tig + 8]);
            ads[3] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s1 * 72 + ks * 16 + 2 * tig + 8]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_row = dt * 8 + gid;
                uint32_t b_do[2], b_q[2];
                b_do[0] = *reinterpret_cast<const uint32_t*>(&s_dO_t[d_row * 72 + ks * 16 + 2 * tig]);
                b_do[1] = *reinterpret_cast<const uint32_t*>(&s_dO_t[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dv_acc[dt], ap, b_do);
                b_q[0]  = *reinterpret_cast<const uint32_t*>(&s_Q_t[d_row * 72 + ks * 16 + 2 * tig]);
                b_q[1]  = *reinterpret_cast<const uint32_t*>(&s_Q_t[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dk_acc[dt], ads, b_q);
            }
        }
        // Accumulate dV and dK into global gv/gk (only 2 blocks/chunk -> minimal atomicAdd contention)
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            if (gs0 < m_cap) {
                atomicAdd(&my_gv[(size_t)gs0 * 64 + col],     dv_acc[dt][0]);
                atomicAdd(&my_gv[(size_t)gs0 * 64 + col + 1], dv_acc[dt][1]);
                atomicAdd(&my_gk[(size_t)gs0 * 64 + col],     dk_acc[dt][0]);
                atomicAdd(&my_gk[(size_t)gs0 * 64 + col + 1], dk_acc[dt][1]);
            }
            if (gs1 < m_cap) {
                atomicAdd(&my_gv[(size_t)gs1 * 64 + col],     dv_acc[dt][2]);
                atomicAdd(&my_gv[(size_t)gs1 * 64 + col + 1], dv_acc[dt][3]);
                atomicAdd(&my_gk[(size_t)gs1 * 64 + col],     dk_acc[dt][2]);
                atomicAdd(&my_gk[(size_t)gs1 * 64 + col + 1], dk_acc[dt][3]);
            }
        }
        __syncthreads();
    }

    // 3. Store dQ directly to dq[b, t, h, d]
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int col = dt * 8 + 2 * tig;
        if (v0) *reinterpret_cast<float2*>(&dq[base_q0 + col]) = make_float2(dq_acc[dt][0], dq_acc[dt][1]);
        if (v1) *reinterpret_cast<float2*>(&dq[base_q1 + col]) = make_float2(dq_acc[dt][2], dq_acc[dt][3]);
    }
}

// Fused Tensor-Core FlashAttention-style MES-KV backward for head_dim == 32, bank_cap <= 256.
// Replaces 5x cuBLAS GEMMs + k_mes_bwd_p_ds + q_pad/do_pad/dq_pad transposes with 1 fused kernel per chunk.
__global__ void k_mes_flash_bwd32(
    const float* __restrict__ q,
    const float* __restrict__ dout,
    const __nv_bfloat16* __restrict__ bk16,
    const __nv_bfloat16* __restrict__ bv16,
    const float* __restrict__ hist_mass,
    const unsigned short* __restrict__ hist_bp,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    float* __restrict__ dq,
    float* __restrict__ gk,
    float* __restrict__ gv,
    int seq_len, int n_heads, int n_chunks, int chunk_sz, int bank_cap, int c, int m_cap)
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
                size_t base_dq = (((size_t)b * seq_len + t) * n_heads + h) * 32;
                if (lane < 16) {
                    *reinterpret_cast<float2*>(&dq[base_dq + lane * 2]) = make_float2(0.0f, 0.0f);
                }
            }
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 s_Q_t[32 * 72];  // 4608 B: [d][q_loc]
    __shared__ __align__(16) __nv_bfloat16 s_dO_t[32 * 72]; // 4608 B: [d][q_loc]
    __shared__ __align__(16) __nv_bfloat16 s_KV[64 * 72];   // 9216 B: K, V, K^T
    __shared__ __align__(16) __nv_bfloat16 s_P_t[64 * 72];  // 9216 B: [s_loc][q_loc]
    __shared__ __align__(16) __nv_bfloat16 s_dS_t[64 * 72]; // 9216 B: [s_loc][q_loc]
    __shared__ float s_lse[64];
    __shared__ float s_D[64];
    __shared__ float s_hm[64];
    __shared__ unsigned short s_hbp[64];

    const __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 32;
    const __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 32;
    float* my_gk = gk + (size_t)bh * bank_cap * 32;
    float* my_gv = gv + (size_t)bh * bank_cap * 32;
    size_t hist_base = ((size_t)bh * n_chunks + c) * bank_cap;
    const float* hm_row = hist_mass + hist_base;
    const unsigned short* hbp_row = hist_bp + hist_base;
    float rec_slope = (h < (n_heads >> 1)) ? 0.0f : 0.08f;
    const float scale = 0.1767766953f; // 1 / sqrt(32)

    if (tid < 64) {
        int ql = q_blk + tid;
        int t = t_chunk + ql;
        if (ql < chunk_sz && t < seq_len) {
            s_lse[tid] = lse[(size_t)bh * seq_len + t];
            s_D[tid]   = d_arr[((size_t)b * seq_len + t) * n_heads + h];
        } else {
            s_lse[tid] = -1e30f;
            s_D[tid]   = 0.0f;
        }
    }
    int load_row = tid >> 2;       // 0..31
    int load_col = (tid & 3) * 8;  // 0, 8, 16, 24
    #pragma unroll
    for (int ri = 0; ri < 64; ri += 32) {
        int r = ri + load_row;
        int ql = q_blk + r;
        int t = t_chunk + ql;
        bool valid = (ql < chunk_sz && t < seq_len);
        size_t base = valid ? ((((size_t)b * seq_len + t) * n_heads + h) * 32 + load_col) : 0;
        #pragma unroll
        for (int k = 0; k < 8; k += 2) {
            float2 qv = valid ? *reinterpret_cast<const float2*>(&q[base + k]) : make_float2(0.0f, 0.0f);
            float2 ov = valid ? *reinterpret_cast<const float2*>(&dout[base + k]) : make_float2(0.0f, 0.0f);
            s_Q_t[(load_col + k) * 72 + r]      = __float2bfloat16(qv.x);
            s_Q_t[(load_col + k + 1) * 72 + r]  = __float2bfloat16(qv.y);
            s_dO_t[(load_col + k) * 72 + r]     = __float2bfloat16(ov.x);
            s_dO_t[(load_col + k + 1) * 72 + r] = __float2bfloat16(ov.y);
        }
    }

    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;
    int ql0 = q_blk + r0, ql1 = q_blk + r1;
    int t0 = t_chunk + ql0, t1 = t_chunk + ql1;
    bool v0 = (ql0 < chunk_sz && t0 < seq_len);
    bool v1 = (ql1 < chunk_sz && t1 < seq_len);
    size_t base_q0 = v0 ? ((((size_t)b * seq_len + t0) * n_heads + h) * 32) : 0;
    size_t base_q1 = v1 ? ((((size_t)b * seq_len + t1) * n_heads + h) * 32) : 0;

    uint32_t q_frag[2][4], do_frag[2][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        int c0 = ks * 16 + 2 * tig;
        int c1 = c0 + 8;
        if (v0) {
            float2 q0 = *reinterpret_cast<const float2*>(&q[base_q0 + c0]);
            float2 q2 = *reinterpret_cast<const float2*>(&q[base_q0 + c1]);
            q_frag[ks][0] = pack_bf16x2(q0.x * scale, q0.y * scale);
            q_frag[ks][2] = pack_bf16x2(q2.x * scale, q2.y * scale);
            float2 o0 = *reinterpret_cast<const float2*>(&dout[base_q0 + c0]);
            float2 o2 = *reinterpret_cast<const float2*>(&dout[base_q0 + c1]);
            do_frag[ks][0] = pack_bf16x2(o0.x, o0.y);
            do_frag[ks][2] = pack_bf16x2(o2.x, o2.y);
        } else {
            q_frag[ks][0] = 0u; q_frag[ks][2] = 0u;
            do_frag[ks][0] = 0u; do_frag[ks][2] = 0u;
        }
        if (v1) {
            float2 q1 = *reinterpret_cast<const float2*>(&q[base_q1 + c0]);
            float2 q3 = *reinterpret_cast<const float2*>(&q[base_q1 + c1]);
            q_frag[ks][1] = pack_bf16x2(q1.x * scale, q1.y * scale);
            q_frag[ks][3] = pack_bf16x2(q3.x * scale, q3.y * scale);
            float2 o1 = *reinterpret_cast<const float2*>(&dout[base_q1 + c0]);
            float2 o3 = *reinterpret_cast<const float2*>(&dout[base_q1 + c1]);
            do_frag[ks][1] = pack_bf16x2(o1.x, o1.y);
            do_frag[ks][3] = pack_bf16x2(o3.x, o3.y);
        } else {
            q_frag[ks][1] = 0u; q_frag[ks][3] = 0u;
            do_frag[ks][1] = 0u; do_frag[ks][3] = 0u;
        }
    }
    __syncthreads();

    float lse0 = s_lse[r0], lse1 = s_lse[r1];
    float D0   = s_D[r0],   D1   = s_D[r1];
    bool ok_q0 = v0 && (lse0 > -1e20f);
    bool ok_q1 = v1 && (lse1 > -1e20f);

    float dq_acc[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;
    }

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
            int gm = n_base + tid;
            s_hm[tid]  = (gm < m_cap) ? hm_row[gm] : 0.0f;
            s_hbp[tid] = (gm < m_cap) ? hbp_row[gm] : 0;
        }
        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int k_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[k_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(s, q_frag[ks], b_frag);
            }
            int m_a = nt * 8 + 2 * tig;
            int m_b = m_a + 1;
            bool ok_a = ((n_base + m_a) < m_cap && s_hm[m_a] > 0.0f);
            bool ok_b = ((n_base + m_b) < m_cap && s_hm[m_b] > 0.0f);
            int bp_a = (int)s_hbp[m_a];
            int bp_b = (int)s_hbp[m_b];

            float p0a = (ok_q0 && ok_a) ? __expf((s[0] - rec_slope * __logf(1.0f + (float)(t0 - bp_a))) - lse0) : 0.0f;
            float p0b = (ok_q0 && ok_b) ? __expf((s[1] - rec_slope * __logf(1.0f + (float)(t0 - bp_b))) - lse0) : 0.0f;
            float p1a = (ok_q1 && ok_a) ? __expf((s[2] - rec_slope * __logf(1.0f + (float)(t1 - bp_a))) - lse1) : 0.0f;
            float p1b = (ok_q1 && ok_b) ? __expf((s[3] - rec_slope * __logf(1.0f + (float)(t1 - bp_b))) - lse1) : 0.0f;

            s_P_t[m_a * 72 + r0] = __float2bfloat16(p0a);
            s_P_t[m_b * 72 + r0] = __float2bfloat16(p0b);
            s_P_t[m_a * 72 + r1] = __float2bfloat16(p1a);
            s_P_t[m_b * 72 + r1] = __float2bfloat16(p1b);
        }
        __syncthreads();

        #pragma unroll
        for (int ri = 0; ri < 64; ri += 32) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 val = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bv16[(size_t)gm * 32 + load_col])
                : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_KV[s_loc * 72 + load_col]) = val;
        }
        __syncthreads();

        float ds_reg[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float dp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int v_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[v_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[v_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dp, do_frag[ks], b_frag);
            }
            int m_a = nt * 8 + 2 * tig;
            int m_b = m_a + 1;
            float p0a = __bfloat162float(s_P_t[m_a * 72 + r0]);
            float p0b = __bfloat162float(s_P_t[m_b * 72 + r0]);
            float p1a = __bfloat162float(s_P_t[m_a * 72 + r1]);
            float p1b = __bfloat162float(s_P_t[m_b * 72 + r1]);

            float ds0a = p0a * (dp[0] - D0) * scale;
            float ds0b = p0b * (dp[1] - D0) * scale;
            float ds1a = p1a * (dp[2] - D1) * scale;
            float ds1b = p1b * (dp[3] - D1) * scale;

            ds_reg[nt][0] = ds0a; ds_reg[nt][1] = ds0b;
            ds_reg[nt][2] = ds1a; ds_reg[nt][3] = ds1b;

            s_dS_t[m_a * 72 + r0] = __float2bfloat16(ds0a);
            s_dS_t[m_b * 72 + r0] = __float2bfloat16(ds0b);
            s_dS_t[m_a * 72 + r1] = __float2bfloat16(ds1a);
            s_dS_t[m_b * 72 + r1] = __float2bfloat16(ds1b);
        }
        __syncthreads();

        #pragma unroll
        for (int ri = 0; ri < 64; ri += 32) {
            int s_loc = ri + load_row;
            int gm = n_base + s_loc;
            int4 raw = (gm < m_cap)
                ? *reinterpret_cast<const int4*>(&my_bk16[(size_t)gm * 32 + load_col])
                : make_int4(0, 0, 0, 0);
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_KV[(load_col + k) * 72 + s_loc] = kp[k];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a_frag[4];
            a_frag[0] = pack_bf16x2(ds_reg[2 * ks][0],     ds_reg[2 * ks][1]);
            a_frag[1] = pack_bf16x2(ds_reg[2 * ks][2],     ds_reg[2 * ks][3]);
            a_frag[2] = pack_bf16x2(ds_reg[2 * ks + 1][0], ds_reg[2 * ks + 1][1]);
            a_frag[3] = pack_bf16x2(ds_reg[2 * ks + 1][2], ds_reg[2 * ks + 1][3]);
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                int d_row = dt * 8 + gid;
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_KV[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dq_acc[dt], a_frag, b_frag);
            }
        }

        int s0 = warp_id * 16 + gid;
        int s1 = s0 + 8;
        int gs0 = n_base + s0, gs1 = n_base + s1;
        float dv_acc[4][4], dk_acc[4][4];
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;
            dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t ap[4], ads[4];
            ap[0]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s0 * 72 + ks * 16 + 2 * tig]);
            ap[1]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s1 * 72 + ks * 16 + 2 * tig]);
            ap[2]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s0 * 72 + ks * 16 + 2 * tig + 8]);
            ap[3]  = *reinterpret_cast<const uint32_t*>(&s_P_t[s1 * 72 + ks * 16 + 2 * tig + 8]);
            ads[0] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s0 * 72 + ks * 16 + 2 * tig]);
            ads[1] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s1 * 72 + ks * 16 + 2 * tig]);
            ads[2] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s0 * 72 + ks * 16 + 2 * tig + 8]);
            ads[3] = *reinterpret_cast<const uint32_t*>(&s_dS_t[s1 * 72 + ks * 16 + 2 * tig + 8]);
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                int d_row = dt * 8 + gid;
                uint32_t b_do[2], b_q[2];
                b_do[0] = *reinterpret_cast<const uint32_t*>(&s_dO_t[d_row * 72 + ks * 16 + 2 * tig]);
                b_do[1] = *reinterpret_cast<const uint32_t*>(&s_dO_t[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dv_acc[dt], ap, b_do);
                b_q[0]  = *reinterpret_cast<const uint32_t*>(&s_Q_t[d_row * 72 + ks * 16 + 2 * tig]);
                b_q[1]  = *reinterpret_cast<const uint32_t*>(&s_Q_t[d_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(dk_acc[dt], ads, b_q);
            }
        }
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            int col = dt * 8 + 2 * tig;
            if (gs0 < m_cap) {
                atomicAdd(&my_gv[(size_t)gs0 * 32 + col],     dv_acc[dt][0]);
                atomicAdd(&my_gv[(size_t)gs0 * 32 + col + 1], dv_acc[dt][1]);
                atomicAdd(&my_gk[(size_t)gs0 * 32 + col],     dk_acc[dt][0]);
                atomicAdd(&my_gk[(size_t)gs0 * 32 + col + 1], dk_acc[dt][1]);
            }
            if (gs1 < m_cap) {
                atomicAdd(&my_gv[(size_t)gs1 * 32 + col],     dv_acc[dt][2]);
                atomicAdd(&my_gv[(size_t)gs1 * 32 + col + 1], dv_acc[dt][3]);
                atomicAdd(&my_gk[(size_t)gs1 * 32 + col],     dk_acc[dt][2]);
                atomicAdd(&my_gk[(size_t)gs1 * 32 + col + 1], dk_acc[dt][3]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        int col = dt * 8 + 2 * tig;
        if (v0) *reinterpret_cast<float2*>(&dq[base_q0 + col]) = make_float2(dq_acc[dt][0], dq_acc[dt][1]);
        if (v1) *reinterpret_cast<float2*>(&dq[base_q1 + col]) = make_float2(dq_acc[dt][2], dq_acc[dt][3]);
    }
}

void galois_cuda_mes_kv_bwd_f32(
    const float* q, const float* k, const float* v, const float* beta_logit,
    const int* assign, const unsigned short* k_old_in, const unsigned short* v_old_in, const float* mass_old_in,
    const float* hist_mass, const unsigned short* hist_bp, const int* hist_act,
    const float* final_bk, const float* final_bv,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc, float* dbeta_logit_out,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, float tau)
{
    (void)hist_act;
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bank = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    if (n_chunks <= 1) {
        cudaMemsetAsync(dbeta_logit_out, 0, (size_t)bh * seq_len * sizeof(float), 0);
        cudaMemsetAsync(dq, 0, total_kv_in * sizeof(float), 0);
        return;
    }

    float* bk = ensure_buf(g_mes_bk, g_mes_bk_cap, total_kv_bank);
    float* bv = ensure_buf(g_mes_bv, g_mes_bv_cap, total_kv_bank);
    float* gk = ensure_buf(g_mes_gk, g_mes_gk_cap, total_kv_bank);
    float* gv = ensure_buf(g_mes_gv, g_mes_gv_cap, total_kv_bank);
    float* gmass = ensure_buf(g_mes_gmass, g_mes_gmass_cap, total_m_bank);
    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_bank);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_bank);

    static int mes_prof_b = -1;
    if (mes_prof_b < 0) mes_prof_b = (getenv("MES_PROF") != nullptr) ? 1 : 0;
    cudaEvent_t ev0, ev1;
    float t_init = 0, t_sdp = 0, t_pds = 0, t_gkvq = 0, t_rew = 0, t_out = 0;
    if (mes_prof_b) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventRecord(ev0); }

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    const bool use_flash_bwd64 = (head_dim == 64 && bank_cap <= 256);
    const bool use_flash_bwd32 = (head_dim == 32 && bank_cap <= 256);
    const bool use_flash_bwd = use_flash_bwd64 || use_flash_bwd32;
    __nv_bfloat16* q_pad  = nullptr;
    __nv_bfloat16* do_pad = nullptr;
    __nv_bfloat16* s_buf  = nullptr;
    __nv_bfloat16* dp_buf = nullptr;
    __nv_bfloat16* p_buf  = nullptr;
    __nv_bfloat16* ds_buf = nullptr;
    float* dq_pad         = nullptr;
    if (!use_flash_bwd) {
        q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
        do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
        s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
        dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
        p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
        ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
        dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);
    }

    size_t bwd_init_n = total_kv_bank;
    size_t tot_dq0 = use_flash_bwd ? 0 : ((size_t)bh * chunk_sz * head_dim);
    size_t tot_bl = (size_t)bh * seq_len;
    if (tot_dq0 > bwd_init_n) bwd_init_n = tot_dq0;
    if (tot_bl > bwd_init_n) bwd_init_n = tot_bl;
    k_mes_bwd_init<<<(int)((bwd_init_n + 255) / 256), 256>>>(
        final_bk, final_bv, hist_mass, bk, bv, bk16, bv16, gk, gv, gmass,
        use_flash_bwd ? nullptr : dq_pad, dbeta_logit_out,
        bh, n_chunks, chunk_sz, seq_len, use_flash_bwd ? 0 : pad_len, bank_cap, head_dim);

    if (use_flash_bwd64) {
        k_mes_flash_bwd64<<<dim3((chunk_sz + 63) / 64, bh), 128>>>(
            q, dout, bk16, bv16, hist_mass, hist_bp, lse, d_arr, dq, gk, gv,
            seq_len, n_heads, n_chunks, chunk_sz, bank_cap, 0, 0);
    } else if (use_flash_bwd32) {
        k_mes_flash_bwd32<<<dim3((chunk_sz + 63) / 64, bh), 128>>>(
            q, dout, bk16, bv16, hist_mass, hist_bp, lse, d_arr, dq, gk, gv,
            seq_len, n_heads, n_chunks, chunk_sz, bank_cap, 0, 0);
    } else {
        k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
            q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
        k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
            dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);
    }
    if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_init += d; }

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = n_chunks - 1; c >= 1; --c) {
        int m_cap = c * chunk_sz;
        if (m_cap > bank_cap) m_cap = bank_cap;

        if (use_flash_bwd64) {
            if (mes_prof_b) cudaEventRecord(ev0);
            k_mes_flash_bwd64<<<dim3((chunk_sz + 63) / 64, bh), 128>>>(
                q, dout, bk16, bv16, hist_mass, hist_bp, lse, d_arr, dq, gk, gv,
                seq_len, n_heads, n_chunks, chunk_sz, bank_cap, c, m_cap);
            if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_sdp += d; cudaEventRecord(ev0); }
        } else if (use_flash_bwd32) {
            if (mes_prof_b) cudaEventRecord(ev0);
            k_mes_flash_bwd32<<<dim3((chunk_sz + 63) / 64, bh), 128>>>(
                q, dout, bk16, bv16, hist_mass, hist_bp, lse, d_arr, dq, gk, gv,
                seq_len, n_heads, n_chunks, chunk_sz, bank_cap, c, m_cap);
            if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_sdp += d; cudaEventRecord(ev0); }
        } else {
            if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
            if (m_cap > bank_cap) m_cap = bank_cap;
            long long str_s = (long long)chunk_sz * m_cap;
            size_t s_elems = (size_t)bh * chunk_sz * m_cap;

            if (mes_prof_b) cudaEventRecord(ev0);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_k,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_sdp += d; cudaEventRecord(ev0); }

            k_mes_bwd_p_ds<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, dp_buf, hist_mass, hist_bp, lse, d_arr, p_buf, ds_buf, gmass,
                n_heads, n_chunks, chunk_sz, seq_len, bank_cap, c, m_cap, s_elems, scale);
            if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_pds += d; cudaEventRecord(ev0); }

            // Direct in-place accumulation (beta = 1.0) into gv and gk — eliminates k_mes_acc_gkv!
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &one, gv, CUDA_R_32F, head_dim, str_k,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &one, gk, CUDA_R_32F, head_dim, str_k,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_gkvq += d; cudaEventRecord(ev0); }
        }

        if (head_dim == 32 && bank_cap <= 1024 && chunk_sz <= 256) {
            k_mes_rewind_chunk_bwd_waves<<<bh, 256>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, chunk_sz, bank_cap, c - 1, tau);
        } else if (head_dim == 64 && bank_cap <= 1024 && chunk_sz <= 256) {
            k_mes_rewind_chunk_bwd_waves64<<<bh, 256>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, chunk_sz, bank_cap, c - 1, tau);
        } else {
            k_mes_rewind_chunk_bwd<<<bh, head_dim>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk, bv, bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, c - 1, tau);
        }
        if (mes_prof_b) { cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_rew += d; }
    }

    if (mes_prof_b) cudaEventRecord(ev0);
    if (!use_flash_bwd) {
        k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_kv_in + 255) / 256), 256>>>(
            dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
    }
    if (mes_prof_b) {
        cudaEventRecord(ev1); cudaEventSynchronize(ev1); float d; cudaEventElapsedTime(&d, ev0, ev1); t_out += d;
        static int cnt_b = 0;
        if (++cnt_b == 5) {
            printf("  [MES_PROF BWD] init=%.3f s_dp=%.3f p_ds=%.3f gkvq=%.3f rew=%.3f out=%.3f | sum=%.3f ms\n",
                   t_init, t_sdp, t_pds, t_gkvq, t_rew, t_out, t_init+t_sdp+t_pds+t_gkvq+t_rew+t_out);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
}


} // extern "C"
