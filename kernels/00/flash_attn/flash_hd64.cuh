#pragma once
#include "00/common.cuh"

extern "C" {

void galois_cuda_online_sdpa_f32(const float* q, const float* k, const float* v, float* out,
                                 int lq, int lk, int n_heads, int head_dim, int q_offset, int k_start_logical, int window_size) {
    k_online_sdpa_f32<<<dim3(lq, n_heads), head_dim>>>(q, k, v, out, lq, lk, n_heads, head_dim, q_offset, k_start_logical, window_size);
}

// =============================================================================
// Fused Tensor-Core FlashAttention-2 (head_dim == 64) for FullCausal & SWA
// Eliminates BHLD transposes, S/P/dP/dS HBM buffers, and 26-79 launches/layer.
// =============================================================================

// (mma_m16n8k16_bf16, pack_bf16x2, pack_bf16_pair moved to common.cuh)

// Grid: dim3((seq_len + 63) / 64, batch * n_heads), Block: 128 threads (4 warps x 16 queries = 64 queries/block)
// SMEM: 18.4 KB static (s_K[64*72] + s_V[64*72]) -> high occupancy (4+ blocks/SM)
__global__ void k_sdpa_flash_fwd64(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    float* __restrict__ lse,
    int seq_len, int n_heads, int window_size)
{
    int q_blk = blockIdx.x * 64;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int b = bh / n_heads;
    int h = bh % n_heads;

    const float scale = 0.125f; // 1/sqrt(64)
    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;
    int t0 = q_blk + r0;
    int t1 = q_blk + r1;
    bool v0 = (t0 < seq_len);
    bool v1 = (t1 < seq_len);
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

    __shared__ __align__(16) __nv_bfloat16 s_K[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_V[64 * 72];

    float o_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    int q_end = (q_blk + 64 < seq_len) ? (q_blk + 64) : seq_len;
    int k_begin = (window_size > 0 && q_blk - window_size + 1 > 0) ? ((q_blk - window_size + 1) & ~63) : 0;
    int load_r = tid >> 3;      // 0..15
    int load_c = (tid & 7) * 8; // 0, 8, ..., 56

    for (int k_blk = k_begin; k_blk < q_end; k_blk += 64) {
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int row = ri + load_r;
            int tk = k_blk + row;
            if (tk < seq_len) {
                size_t base_kv = (((size_t)b * seq_len + tk) * n_heads + h) * 64 + load_c;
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

        // 1. S = (scale * Q) @ K^T -> registers s[8][4]
        float s[8][4];
        float m_new0 = m0, m_new1 = m1;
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
            int ka = k_blk + nt * 8 + 2 * tig;
            int kb = ka + 1;
            bool ok0a = v0 && (ka <= t0) && (window_size <= 0 || t0 - ka < window_size);
            bool ok0b = v0 && (kb <= t0) && (window_size <= 0 || t0 - kb < window_size);
            bool ok1a = v1 && (ka <= t1) && (window_size <= 0 || t1 - ka < window_size);
            bool ok1b = v1 && (kb <= t1) && (window_size <= 0 || t1 - kb < window_size);
            if (!ok0a) s[nt][0] = -1e30f;
            if (!ok0b) s[nt][1] = -1e30f;
            if (!ok1a) s[nt][2] = -1e30f;
            if (!ok1b) s[nt][3] = -1e30f;
            m_new0 = fmaxf(m_new0, fmaxf(s[nt][0], s[nt][1]));
            m_new1 = fmaxf(m_new1, fmaxf(s[nt][2], s[nt][3]));
        }
        m_new0 = fmaxf(m_new0, __shfl_xor_sync(0xffffffff, m_new0, 1, 4));
        m_new0 = fmaxf(m_new0, __shfl_xor_sync(0xffffffff, m_new0, 2, 4));
        m_new1 = fmaxf(m_new1, __shfl_xor_sync(0xffffffff, m_new1, 1, 4));
        m_new1 = fmaxf(m_new1, __shfl_xor_sync(0xffffffff, m_new1, 2, 4));

        float alpha0 = (m0 > -1e29f) ? __expf(m0 - m_new0) : 0.0f;
        float alpha1 = (m1 > -1e29f) ? __expf(m1 - m_new1) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }
        l0 *= alpha0; l1 *= alpha1;
        m0 = m_new0;  m1 = m_new1;

        // 2. Online exp & direct register-to-MMA packing of P[16 x 64] -> p_frag[4][4]
        uint32_t p_frag[4][4];
        float l_add0 = 0.0f, l_add1 = 0.0f;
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
            l_add0 += (p0a + p0b) + (p2a + p2b);
            l_add1 += (p1a + p1b) + (p3a + p3b);
            p_frag[ks][0] = pack_bf16x2(p0a, p0b);
            p_frag[ks][1] = pack_bf16x2(p1a, p1b);
            p_frag[ks][2] = pack_bf16x2(p2a, p2b);
            p_frag[ks][3] = pack_bf16x2(p3a, p3b);
        }
        l_add0 += __shfl_xor_sync(0xffffffff, l_add0, 1, 4);
        l_add0 += __shfl_xor_sync(0xffffffff, l_add0, 2, 4);
        l_add1 += __shfl_xor_sync(0xffffffff, l_add1, 1, 4);
        l_add1 += __shfl_xor_sync(0xffffffff, l_add1, 2, 4);
        l0 += l_add0;
        l1 += l_add1;

        // 3. O += P @ V via Tensor Core MMA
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
        __syncthreads();
    }

    // 4. Write normalized O and lse directly to [B, L, H, 64]
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (v0) {
        size_t base_o0 = (((size_t)b * seq_len + t0) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&out[base_o0 + col]) = make_float2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
        if (tig == 0) {
            lse[((size_t)b * seq_len + t0) * n_heads + h] = m0 + logf(fmaxf(l0, 1e-30f));
        }
    }
    if (v1) {
        size_t base_o1 = (((size_t)b * seq_len + t1) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&out[base_o1 + col]) = make_float2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
        if (tig == 0) {
            lse[((size_t)b * seq_len + t1) * n_heads + h] = m1 + logf(fmaxf(l1, 1e-30f));
        }
    }
}

// Fused Tensor-Core FlashAttention-2 Backward (head_dim == 64) for FullCausal & SWA
// Grid: dim3((seq_len + 63) / 64, batch * n_heads), Block: 128 threads (4 warps x 16 rows)
// Each block owns 1 KV tile [kv_blk..kv_blk+63], accumulates dK & dV in registers (zero atomics!),
// and loops strictly over causal/SWA-valid Q tiles, atomicAdding dQ.
// SMEM: 46.6 KB static (5 x 64*72 BF16 + 2 x 64 float) -> 2 blocks/SM (8 warps/SM)
__global__ void k_sdpa_flash_bwd64(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int seq_len, int n_heads, int window_size)
{
    int kv_blk = blockIdx.x * 64;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int b = bh / n_heads;
    int h = bh % n_heads;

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

    // 1. Load K[kv_blk..kv_blk+63] and V[kv_blk..kv_blk+63] once into SMEM
    #pragma unroll
    for (int ri = 0; ri < 64; ri += 16) {
        int row = ri + load_r;
        int tk = kv_blk + row;
        if (tk < seq_len) {
            size_t base_kv = (((size_t)b * seq_len + tk) * n_heads + h) * 64 + load_c;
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

    float dk_acc[8][4];
    float dv_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        dk_acc[dt][0] = dk_acc[dt][1] = dk_acc[dt][2] = dk_acc[dt][3] = 0.0f;
        dv_acc[dt][0] = dv_acc[dt][1] = dv_acc[dt][2] = dv_acc[dt][3] = 0.0f;
    }

    int q_end = seq_len;
    if (window_size > 0) {
        int q_lim = kv_blk + 63 + window_size;
        if (q_lim < q_end) q_end = q_lim;
    }

    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;

    for (int q_blk = kv_blk; q_blk < q_end; q_blk += 64) {
        // 2. Cooperatively load Q, dO, lse, D for this Q tile
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int row = ri + load_r;
            int tq = q_blk + row;
            if (tq < seq_len) {
                size_t base_q = (((size_t)b * seq_len + tq) * n_heads + h) * 64 + load_c;
                float4 qf0 = *reinterpret_cast<const float4*>(&q[base_q]);
                float4 qf1 = *reinterpret_cast<const float4*>(&q[base_q + 4]);
                __nv_bfloat162* dq2 = reinterpret_cast<__nv_bfloat162*>(&s_Q[row * 72 + load_c]);
                dq2[0] = __floats2bfloat162_rn(qf0.x, qf0.y);
                dq2[1] = __floats2bfloat162_rn(qf0.z, qf0.w);
                dq2[2] = __floats2bfloat162_rn(qf1.x, qf1.y);
                dq2[3] = __floats2bfloat162_rn(qf1.z, qf1.w);

                float4 df0 = *reinterpret_cast<const float4*>(&dout[base_q]);
                float4 df1 = *reinterpret_cast<const float4*>(&dout[base_q + 4]);
                __nv_bfloat162* ddo2 = reinterpret_cast<__nv_bfloat162*>(&s_dO[row * 72 + load_c]);
                ddo2[0] = __floats2bfloat162_rn(df0.x, df0.y);
                ddo2[1] = __floats2bfloat162_rn(df0.z, df0.w);
                ddo2[2] = __floats2bfloat162_rn(df1.x, df1.y);
                ddo2[3] = __floats2bfloat162_rn(df1.z, df1.w);
            } else {
                *reinterpret_cast<int4*>(&s_Q[row * 72 + load_c])  = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&s_dO[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
            }
        }
        if (tid < 64) {
            int tq = q_blk + tid;
            if (tq < seq_len) {
                size_t idx = ((size_t)b * seq_len + tq) * n_heads + h;
                s_lse[tid] = lse[idx];
                s_D[tid]   = d_arr[idx];
            } else {
                s_lse[tid] = 0.0f;
                s_D[tid]   = 0.0f;
            }
        }
        __syncthreads();

        int t0 = q_blk + r0;
        int t1 = q_blk + r1;
        bool v0 = (t0 < seq_len);
        bool v1 = (t1 < seq_len);
        float lse0 = s_lse[r0], lse1 = s_lse[r1];
        float D0   = s_D[r0],   D1   = s_D[r1];

        // Load Q and dO fragments for this warp's 16 queries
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

        // 3. Recompute P -> s_P, compute dS -> ds_frag[4][4], and accumulate dQ = dS @ K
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
                int k_loc = nt * 8 + 2 * tig;
                int ka = kv_blk + k_loc;
                int kb = ka + 1;
                bool ok0a = v0 && (ka <= t0) && (window_size <= 0 || t0 - ka < window_size);
                bool ok0b = v0 && (kb <= t0) && (window_size <= 0 || t0 - kb < window_size);
                bool ok1a = v1 && (ka <= t1) && (window_size <= 0 || t1 - ka < window_size);
                bool ok1b = v1 && (kb <= t1) && (window_size <= 0 || t1 - kb < window_size);

                float p0a = ok0a ? __expf(sv[0] * scale - lse0) : 0.0f;
                float p0b = ok0b ? __expf(sv[1] * scale - lse0) : 0.0f;
                float p1a = ok1a ? __expf(sv[2] * scale - lse1) : 0.0f;
                float p1b = ok1b ? __expf(sv[3] * scale - lse1) : 0.0f;

                *reinterpret_cast<__nv_bfloat162*>(&s_P[r0 * 72 + k_loc]) = __floats2bfloat162_rn(p0a, p0b);
                *reinterpret_cast<__nv_bfloat162*>(&s_P[r1 * 72 + k_loc]) = __floats2bfloat162_rn(p1a, p1b);

                float ds0a = scale * p0a * (dp[0] - D0);
                float ds0b = scale * p0b * (dp[1] - D0);
                float ds1a = scale * p1a * (dp[2] - D1);
                float ds1b = scale * p1b * (dp[3] - D1);
                ds_frag[ks_p][sub * 2 + 0] = pack_bf16x2(ds0a, ds0b);
                ds_frag[ks_p][sub * 2 + 1] = pack_bf16x2(ds1a, ds1b);
            }
        }

        // 4. dQ_part = dS @ K (directly from ds_frag registers!) -> atomicAdd to dq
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
        if (v0) {
            size_t base_dq0 = (((size_t)b * seq_len + t0) * n_heads + h) * 64;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int col = dt * 8 + 2 * tig;
                atomicAdd(&dq[base_dq0 + col],     dq_acc[dt][0]);
                atomicAdd(&dq[base_dq0 + col + 1], dq_acc[dt][1]);
            }
        }
        if (v1) {
            size_t base_dq1 = (((size_t)b * seq_len + t1) * n_heads + h) * 64;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int col = dt * 8 + 2 * tig;
                atomicAdd(&dq[base_dq1 + col],     dq_acc[dt][2]);
                atomicAdd(&dq[base_dq1 + col + 1], dq_acc[dt][3]);
            }
        }
        __syncthreads();

        // 5. dV += P^T @ dO (warp_id owns KV rows r0, r1)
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

        // 6. Store ds_frag into s_P (reusing SMEM!), then dK += dS^T @ Q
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
        __syncthreads();
    }

    // 7. Write final dK and dV once with ZERO atomics!
    int tk0 = kv_blk + r0;
    int tk1 = kv_blk + r1;
    if (tk0 < seq_len) {
        size_t base_kv0 = (((size_t)b * seq_len + tk0) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&dk[base_kv0 + col]) = make_float2(dk_acc[dt][0], dk_acc[dt][1]);
            *reinterpret_cast<float2*>(&dv[base_kv0 + col]) = make_float2(dv_acc[dt][0], dv_acc[dt][1]);
        }
    }
    if (tk1 < seq_len) {
        size_t base_kv1 = (((size_t)b * seq_len + tk1) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&dk[base_kv1 + col]) = make_float2(dk_acc[dt][2], dk_acc[dt][3]);
            *reinterpret_cast<float2*>(&dv[base_kv1 + col]) = make_float2(dv_acc[dt][2], dv_acc[dt][3]);
        }
    }
}


} // extern "C"
