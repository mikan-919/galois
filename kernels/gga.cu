// kernels/gga.cu — Galois-Gauge Attention (GGA): Non-Abelian SO(8) 2-Householder Parallel Transport
//
// For each (b, t, g) where g in 0..G-1 (G = dim / 8):
//   v1 = a_t + e_0,  v2 = v1 + delta_t    (Identity init at a_t=0, delta_t=0 => G_t = I_8)
//   u1 = v1 / sqrt(||v1||^2 + eps),  u2 = v2 / sqrt(||v2||^2 + eps)
//   G_t = H(u1) H(u2) in SO(8),  U_t = G_t U_{t-1} (U_{-1} = I_8)
//   q_tilde = U_t^T q,  k_tilde = U_t^T k,  v_tilde = U_t^T v
//   o = U_t o_tilde   (after standard FA2 or MES-KV on q_tilde, k_tilde, v_tilde)
//
// 8-lane sub-warp register-resident implementation (zero SMEM, zero __syncthreads).
#include "common.cuh"

__device__ __forceinline__ float gga_subwarp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__global__ void k_gga_fwd_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ u_raw, // [B, T, G, 2, 8]
    float* __restrict__ q_tilde,
    float* __restrict__ k_tilde,
    float* __restrict__ v_tilde,
    float* __restrict__ U_all,       // [B, T, G, 8, 8]
    int B, int T, int G)
{
    int sw_id = blockIdx.x * 32 + (threadIdx.x >> 3);
    int r = threadIdx.x & 7;
    bool active = (sw_id < B * G);
    int b = active ? (sw_id / G) : 0;
    int g = active ? (sw_id % G) : 0;

    float U[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        U[c] = (c == r) ? 1.0f : 0.0f;
    }

    for (int t = 0; t < T; ++t) {
        size_t btg = (size_t)(b * T + t) * G + g;
        size_t vec_off = btg * 8;
        size_t u_off = btg * 16;

        float a_r = active ? u_raw[u_off + r] : 0.0f;
        float d_r = active ? u_raw[u_off + 8 + r] : 0.0f;
        float v1_r = a_r + ((r == 0) ? 1.0f : 0.0f);
        float v2_r = v1_r + d_r;

        float n1_sq = gga_subwarp8_sum(v1_r * v1_r);
        float n2_sq = gga_subwarp8_sum(v2_r * v2_r);
        float inv_s1 = rsqrtf(n1_sq + 1e-8f);
        float inv_s2 = rsqrtf(n2_sq + 1e-8f);
        float u1_r = v1_r * inv_s1;
        float u2_r = v2_r * inv_s2;

        // U <- H(u2) U
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float w_c = gga_subwarp8_sum(u2_r * U[c]);
            U[c] -= 2.0f * u2_r * w_c;
        }
        // U <- H(u1) U
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float w_c = gga_subwarp8_sum(u1_r * U[c]);
            U[c] -= 2.0f * u1_r * w_c;
        }

        if (active) {
            size_t u_mat_off = btg * 64 + (size_t)r * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                U_all[u_mat_off + c] = U[c];
            }
        }

        // Pullback: q_tilde = U^T q, k_tilde = U^T k, v_tilde = U^T v
        float q_r = active ? q[vec_off + r] : 0.0f;
        float k_r = active ? k[vec_off + r] : 0.0f;
        float v_r = active ? v[vec_off + r] : 0.0f;
        float qt_r = 0.0f, kt_r = 0.0f, vt_r = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float sq = gga_subwarp8_sum(U[c] * q_r);
            float sk = gga_subwarp8_sum(U[c] * k_r);
            float sv = gga_subwarp8_sum(U[c] * v_r);
            if (r == c) {
                qt_r = sq;
                kt_r = sk;
                vt_r = sv;
            }
        }
        if (active) {
            q_tilde[vec_off + r] = qt_r;
            k_tilde[vec_off + r] = kt_r;
            v_tilde[vec_off + r] = vt_r;
        }
    }
}

// Pushforward: o = U * o_tilde  (parallel across all B * T * G * 8 elements)
__global__ void k_gga_push_fwd_f32(
    const float* __restrict__ U_all,
    const float* __restrict__ o_tilde,
    float* __restrict__ o,
    size_t total_elems)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    size_t btg = idx >> 3;
    int r = (int)(idx & 7);
    const float* u_row = U_all + btg * 64 + (size_t)r * 8;
    const float* ot = o_tilde + btg * 8;
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        acc += u_row[c] * ot[c];
    }
    o[idx] = acc;
}

// Pushforward backward: do_tilde = U^T * do  (parallel across all B * T * G * 8 elements)
__global__ void k_gga_push_bwd_f32(
    const float* __restrict__ U_all,
    const float* __restrict__ d_o,
    float* __restrict__ d_o_tilde,
    size_t total_elems)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    size_t btg = idx >> 3;
    int c = (int)(idx & 7);
    const float* u_mat = U_all + btg * 64;
    const float* do_vec = d_o + btg * 8;
    float acc = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc += u_mat[r * 8 + c] * do_vec[r];
    }
    d_o_tilde[idx] = acc;
}

// Exact reverse adjoint scan for GGA backward
__global__ void k_gga_bwd_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ o_tilde,
    const float* __restrict__ u_raw,
    const float* __restrict__ U_all,
    const float* __restrict__ d_o,
    const float* __restrict__ d_q_tilde,
    const float* __restrict__ d_k_tilde,
    const float* __restrict__ d_v_tilde,
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    float* __restrict__ d_v,
    float* __restrict__ d_u_raw,
    int B, int T, int G)
{
    int sw_id = blockIdx.x * 32 + (threadIdx.x >> 3);
    int r = threadIdx.x & 7;
    int sw_base = (threadIdx.x & 31) & ~7;
    bool active = (sw_id < B * G);
    int b = active ? (sw_id / G) : 0;
    int g = active ? (sw_id % G) : 0;

    float dU[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) dU[c] = 0.0f;

    for (int t = T - 1; t >= 0; --t) {
        size_t btg = (size_t)(b * T + t) * G + g;
        size_t vec_off = btg * 8;
        size_t u_off = btg * 16;

        float U_t[8], U_prev[8];
        if (active) {
            size_t u_mat_off = btg * 64 + (size_t)r * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) U_t[c] = U_all[u_mat_off + c];
            if (t > 0) {
                size_t prev_off = ((size_t)(b * T + (t - 1)) * G + g) * 64 + (size_t)r * 8;
                #pragma unroll
                for (int c = 0; c < 8; ++c) U_prev[c] = U_all[prev_off + c];
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) U_prev[c] = (c == r) ? 1.0f : 0.0f;
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                U_t[c] = 0.0f;
                U_prev[c] = 0.0f;
            }
        }

        float q_r   = active ? q[vec_off + r] : 0.0f;
        float k_r   = active ? k[vec_off + r] : 0.0f;
        float v_r   = active ? v[vec_off + r] : 0.0f;
        float ot_r  = active ? o_tilde[vec_off + r] : 0.0f;
        float do_r  = active ? d_o[vec_off + r] : 0.0f;
        float dqt_r = active ? d_q_tilde[vec_off + r] : 0.0f;
        float dkt_r = active ? d_k_tilde[vec_off + r] : 0.0f;
        float dvt_r = active ? d_v_tilde[vec_off + r] : 0.0f;

        float dq_r = 0.0f, dk_r = 0.0f, dv_r = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float dqt_c = __shfl_sync(0xffffffff, dqt_r, sw_base + c);
            float dkt_c = __shfl_sync(0xffffffff, dkt_r, sw_base + c);
            float dvt_c = __shfl_sync(0xffffffff, dvt_r, sw_base + c);
            float ot_c  = __shfl_sync(0xffffffff, ot_r,  sw_base + c);
            dq_r += U_t[c] * dqt_c;
            dk_r += U_t[c] * dkt_c;
            dv_r += U_t[c] * dvt_c;
            dU[c] += q_r * dqt_c + k_r * dkt_c + v_r * dvt_c + do_r * ot_c;
        }
        if (active) {
            d_q[vec_off + r] = dq_r;
            d_k[vec_off + r] = dk_r;
            d_v[vec_off + r] = dv_r;
        }

        float a_r = active ? u_raw[u_off + r] : 0.0f;
        float d_r = active ? u_raw[u_off + 8 + r] : 0.0f;
        float v1_r = a_r + ((r == 0) ? 1.0f : 0.0f);
        float v2_r = v1_r + d_r;
        float n1_sq = gga_subwarp8_sum(v1_r * v1_r);
        float n2_sq = gga_subwarp8_sum(v2_r * v2_r);
        float inv_s1 = rsqrtf(n1_sq + 1e-8f);
        float inv_s2 = rsqrtf(n2_sq + 1e-8f);
        float u1_r = v1_r * inv_s1;
        float u2_r = v2_r * inv_s2;

        // Recompute W = H(u2) U_prev
        float W[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float w_c = gga_subwarp8_sum(u2_r * U_prev[c]);
            W[c] = U_prev[c] - 2.0f * u2_r * w_c;
        }

        // Backprop through U_t = H(u1) W
        float du1_r = 0.0f;
        float dW[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float p1_c = gga_subwarp8_sum(u1_r * W[c]);
            float r1_c = gga_subwarp8_sum(u1_r * dU[c]);
            du1_r += -2.0f * (dU[c] * p1_c + W[c] * r1_c);
            dW[c] = dU[c] - 2.0f * u1_r * r1_c;
        }

        // Backprop through W = H(u2) U_prev
        float du2_r = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float p2_c = gga_subwarp8_sum(u2_r * U_prev[c]);
            float r2_c = gga_subwarp8_sum(u2_r * dW[c]);
            du2_r += -2.0f * (dW[c] * p2_c + U_prev[c] * r2_c);
            dU[c] = dW[c] - 2.0f * u2_r * r2_c;
        }

        float dot1 = gga_subwarp8_sum(u1_r * du1_r);
        float dot2 = gga_subwarp8_sum(u2_r * du2_r);
        float dv1_r = (du1_r - u1_r * dot1) * inv_s1;
        float dv2_r = (du2_r - u2_r * dot2) * inv_s2;

        if (active) {
            d_u_raw[u_off + r]     = dv1_r + dv2_r;
            d_u_raw[u_off + 8 + r] = dv2_r;
        }
    }
}

extern "C" {

void galois_cuda_gga_fwd_f32(
    const float* q, const float* k, const float* v, const float* u_raw,
    float* q_tilde, float* k_tilde, float* v_tilde, float* U_all,
    int B, int T, int G)
{
    int n_sw = B * G;
    int blocks = (n_sw + 31) / 32;
    k_gga_fwd_f32<<<blocks, 256>>>(q, k, v, u_raw, q_tilde, k_tilde, v_tilde, U_all, B, T, G);
}

void galois_cuda_gga_push_fwd_f32(
    const float* U_all, const float* o_tilde, float* o,
    int B, int T, int G)
{
    size_t total = (size_t)B * T * G * 8;
    int blocks = (int)((total + 255) / 256);
    k_gga_push_fwd_f32<<<blocks, 256>>>(U_all, o_tilde, o, total);
}

void galois_cuda_gga_push_bwd_f32(
    const float* U_all, const float* d_o, float* d_o_tilde,
    int B, int T, int G)
{
    size_t total = (size_t)B * T * G * 8;
    int blocks = (int)((total + 255) / 256);
    k_gga_push_bwd_f32<<<blocks, 256>>>(U_all, d_o, d_o_tilde, total);
}

void galois_cuda_gga_bwd_f32(
    const float* q, const float* k, const float* v, const float* o_tilde,
    const float* u_raw, const float* U_all,
    const float* d_o, const float* d_q_tilde, const float* d_k_tilde, const float* d_v_tilde,
    float* d_q, float* d_k, float* d_v, float* d_u_raw,
    int B, int T, int G)
{
    int n_sw = B * G;
    int blocks = (n_sw + 31) / 32;
    k_gga_bwd_f32<<<blocks, 256>>>(
        q, k, v, o_tilde, u_raw, U_all,
        d_o, d_q_tilde, d_k_tilde, d_v_tilde,
        d_q, d_k, d_v, d_u_raw,
        B, T, G);
}

} // extern "C"
