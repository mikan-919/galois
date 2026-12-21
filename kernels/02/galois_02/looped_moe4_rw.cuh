#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// Galois-02 Shared-Bank Read/Write 4-Expert Looped Memory MoE (2D Causal Lattice)
//   - Exact FP32 path (`g_use_fast_gemm == 0`, used by Gate-3 finite-diff gradcheck)
//   - Ragged Per-Sequence Length (`d_seq_offs`) + Compact Ragged `uint2` BF16 Bank
//     (`0` dead padding tokens computed or streamed to HBM; fixed `cap_words` slab!)
//   - 8-Warps-Per-Head (`2` Rows/Warp = `256` threads/CTA = `1,024..3,072` warps,
//     `4` scalar state regs/thread = `0` register spill, `0` barriers in FWD,
//     `1` double-buffered barrier/token in BWD!)
// =============================================================================

static constexpr int G02_MOE_HD = 16;
static constexpr float G02_MOE_EPS = 1e-6f;

__device__ __forceinline__ float g02_halfwarp_sum16(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float g02_low16_sum16(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0x0000ffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint2 g02_pack4_bf16(float b0, float b1, float b2, float b3) {
    __nv_bfloat162 p01 = __floats2bfloat162_rn(b0, b1);
    __nv_bfloat162 p23 = __floats2bfloat162_rn(b2, b3);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&p01);
    u.y = *reinterpret_cast<const uint32_t*>(&p23);
    return u;
}

__device__ __forceinline__ void g02_unpack4_bf16(uint2 u, float& b0, float& b1, float& b2, float& b3) {
    float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    b0 = f01.x;
    b1 = f01.y;
    b2 = f23.x;
    b3 = f23.y;
}

template <bool BF16_BANK>
__global__ void k_g02_looped_moe4_rw_fwd_impl(
    const float* __restrict__ q_in,            // [B, T, H, 16]
    const float* __restrict__ k_in,            // [B, T, H, 16]
    const float* __restrict__ v_in,            // [B, T, H, 16]
    const float* __restrict__ theta_qaks,      // [H]
    const float* __restrict__ router_logits,   // [B, T, 4]
    const float* __restrict__ write_raw,       // [B, T, H]
    const float* __restrict__ beta_write_loop, // [4]
    const void* __restrict__ prev_step_bank,   // FP32: [N_tok,H,4,256] | BF16: uint2 [N_tok,H,256]
    const float* __restrict__ init_stream_bank,// [B, H, 4, 256]
    const float* __restrict__ d_lambda_raw,    // [1]
    const int32_t* __restrict__ d_seq_offs,    // optional [B + 1] ragged word offsets
    float* __restrict__ y_out,                 // [B, T, H, 16]
    float* __restrict__ probs4_out,            // [B, T, 4]
    void* __restrict__ bank_out,               // FP32: [N_tok,H,4,256] | BF16: uint2 [N_tok,H,256]
    float* __restrict__ final_stream_bank,     // [B, H, 4, 256]
    int batch,
    int seq_len,
    int n_heads)
{
    int bh = blockIdx.x;
    if (bh >= batch * n_heads) return;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int tid = threadIdx.x; // 0..255
    int row_i = tid >> 4;  // 0..15
    int col_j = tid & 15;  // 0..15

    int s0 = (d_seq_offs != nullptr) ? d_seq_offs[b] : (b * seq_len);
    int t_end = (d_seq_offs != nullptr) ? (d_seq_offs[b + 1] - s0) : seq_len;
    if (t_end > seq_len) t_end = seq_len;

    float c_qaks = tanhf(theta_qaks[h]);
    float lambda_raw = (d_lambda_raw != nullptr) ? (*d_lambda_raw) : 0.65f;
    float lam = (prev_step_bank != nullptr) ? (1.0f / (1.0f + expf(-lambda_raw))) : 0.0f;
    float one_m_lam = 1.0f - lam;

    float bw0 = beta_write_loop[0];
    float bw1 = beta_write_loop[1];
    float bw2 = beta_write_loop[2];
    float bw3 = beta_write_loop[3];

    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (init_stream_bank != nullptr) {
        size_t ib = (((size_t)b * n_heads + h) * 4) * 256 + tid;
        b0 = init_stream_bank[ib + 0 * 256];
        b1 = init_stream_bank[ib + 1 * 256];
        b2 = init_stream_bank[ib + 2 * 256];
        b3 = init_stream_bank[ib + 3 * 256];
    }

    __shared__ float sm_q[16];
    __shared__ float sm_k[16];
    __shared__ float sm_v[16];
    __shared__ float sm_p[4];
    __shared__ float sm_wraw;

    const float a0 = 0.860f;
    const float a1 = 0.985f;
    const float a2 = 0.880f;
    const float a3 = 0.990f;

    const float* prev_f32 = static_cast<const float*>(prev_step_bank);
    const uint2* prev_u2  = static_cast<const uint2*>(prev_step_bank);
    float* out_f32 = static_cast<float*>(bank_out);
    uint2* out_u2  = static_cast<uint2*>(bank_out);

    for (int t = 0; t < t_end; ++t) {
        size_t bt = (size_t)b * seq_len + t;
        size_t bth = bt * n_heads + h;
        size_t bank_bth = ((size_t)(s0 + t)) * n_heads + h;
        size_t vec_off = bth * 16;

        if (tid < 16) {
            float qd = q_in[vec_off + tid];
            float kd = k_in[vec_off + tid];
            float vd = v_in[vec_off + tid];
            float ud = kd + c_qaks * qd;
            float sq = g02_low16_sum16(ud * ud);
            float inv = rsqrtf(sq + G02_MOE_EPS);
            sm_q[tid] = qd;
            sm_k[tid] = ud * inv;
            sm_v[tid] = vd;
        }
        if (tid == 0) {
            float rl0 = router_logits[bt * 4 + 0];
            float rl1 = router_logits[bt * 4 + 1];
            float rl2 = router_logits[bt * 4 + 2];
            float rl3 = router_logits[bt * 4 + 3];
            float mx = fmaxf(fmaxf(rl0, rl1), fmaxf(rl2, rl3));
            float e0 = expf(rl0 - mx);
            float e1 = expf(rl1 - mx);
            float e2 = expf(rl2 - mx);
            float e3 = expf(rl3 - mx);
            float inv_s = 1.0f / (e0 + e1 + e2 + e3);
            sm_p[0] = e0 * inv_s;
            sm_p[1] = e1 * inv_s;
            sm_p[2] = e2 * inv_s;
            sm_p[3] = e3 * inv_s;
            sm_wraw = write_raw[bth];
            if (h == 0 && probs4_out != nullptr) {
                probs4_out[bt * 4 + 0] = sm_p[0];
                probs4_out[bt * 4 + 1] = sm_p[1];
                probs4_out[bt * 4 + 2] = sm_p[2];
                probs4_out[bt * 4 + 3] = sm_p[3];
            }
        }
        __syncthreads();

        float tb0 = b0, tb1 = b1, tb2 = b2, tb3 = b3;
        if (prev_step_bank != nullptr) {
            float ps0, ps1, ps2, ps3;
            if constexpr (BF16_BANK) {
                g02_unpack4_bf16(prev_u2[bank_bth * 256 + tid], ps0, ps1, ps2, ps3);
            } else {
                size_t pb = (bank_bth * 4) * 256 + tid;
                ps0 = prev_f32[pb + 0 * 256];
                ps1 = prev_f32[pb + 1 * 256];
                ps2 = prev_f32[pb + 2 * 256];
                ps3 = prev_f32[pb + 3 * 256];
            }
            tb0 = one_m_lam * b0 + lam * ps0;
            tb1 = one_m_lam * b1 + lam * ps1;
            tb2 = one_m_lam * b2 + lam * ps2;
            tb3 = one_m_lam * b3 + lam * ps3;
        }

        float qj = sm_q[col_j];
        float kj = sm_k[col_j];
        float vi = sm_v[row_i];
        float p0 = sm_p[0], p1 = sm_p[1], p2 = sm_p[2], p3 = sm_p[3];
        float wraw = sm_wraw;

        float y0_i = g02_halfwarp_sum16(tb0 * qj);
        float y1_i = g02_halfwarp_sum16(tb1 * qj);
        float y2_i = g02_halfwarp_sum16(tb2 * qj);
        float y3_i = g02_halfwarp_sum16(tb3 * qj);

        if (col_j == 0) {
            y_out[vec_off + row_i] = p0 * y0_i + p1 * y1_i + p2 * y2_i + p3 * y3_i;
        }

        float eta0 = (1.0f / (1.0f + expf(-(wraw + bw0)))) * (0.25f + 0.75f * p0);
        float eta1 = (1.0f / (1.0f + expf(-(wraw + bw1)))) * (0.25f + 0.75f * p1);
        float eta2 = (1.0f / (1.0f + expf(-(wraw + bw2)))) * (0.25f + 0.75f * p2);
        float eta3 = (1.0f / (1.0f + expf(-(wraw + bw3)))) * (0.25f + 0.75f * p3);

        float vhat2_i = g02_halfwarp_sum16(tb2 * kj);
        float vhat3_i = g02_halfwarp_sum16(tb3 * kj);
        float err2_i = vi - vhat2_i;
        float err3_i = vi - vhat3_i;

        b0 = a0 * tb0 + eta0 * vi * kj;
        b1 = a1 * tb1 + eta1 * vi * kj;
        b2 = a2 * tb2 + eta2 * err2_i * kj;
        b3 = a3 * tb3 + eta3 * err3_i * kj;

        if (bank_out != nullptr) {
            if constexpr (BF16_BANK) {
                uint2 packed = g02_pack4_bf16(b0, b1, b2, b3);
                out_u2[bank_bth * 256 + tid] = packed;
                g02_unpack4_bf16(packed, b0, b1, b2, b3);
            } else {
                size_t bo = (bank_bth * 4) * 256 + tid;
                out_f32[bo + 0 * 256] = b0;
                out_f32[bo + 1 * 256] = b1;
                out_f32[bo + 2 * 256] = b2;
                out_f32[bo + 3 * 256] = b3;
            }
        }
        __syncthreads();
    }

    if (final_stream_bank != nullptr) {
        size_t fb = (((size_t)b * n_heads + h) * 4) * 256 + tid;
        final_stream_bank[fb + 0 * 256] = b0;
        final_stream_bank[fb + 1 * 256] = b1;
        final_stream_bank[fb + 2 * 256] = b2;
        final_stream_bank[fb + 3 * 256] = b3;
    }
}

template <bool BF16_BANK>
__global__ void k_g02_looped_moe4_rw_bwd_impl(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ theta_qaks,
    const float* __restrict__ probs4,
    const float* __restrict__ write_raw,
    const float* __restrict__ beta_write_loop,
    const void* __restrict__ prev_step_bank,
    const float* __restrict__ init_stream_bank,
    const void* __restrict__ bank_out,
    const float* __restrict__ dy_out,
    const void* __restrict__ dbank_ext,
    const float* __restrict__ d_lambda_raw,
    const int32_t* __restrict__ d_seq_offs,
    float* __restrict__ dq_in,
    float* __restrict__ dk_in,
    float* __restrict__ dv_in,
    float* __restrict__ dtheta_qaks,
    float* __restrict__ drouter_logits,
    float* __restrict__ dwrite_raw,
    float* __restrict__ dbeta_write_loop,
    void* __restrict__ dprev_step_bank,
    float* __restrict__ dlambda_raw,
    int batch,
    int seq_len,
    int n_heads)
{
    int bh = blockIdx.x;
    if (bh >= batch * n_heads) return;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int tid = threadIdx.x; // 0..255
    int row_i = tid >> 4;  // 0..15
    int col_j = tid & 15;  // 0..15

    int s0 = (d_seq_offs != nullptr) ? d_seq_offs[b] : (b * seq_len);
    int t_end = (d_seq_offs != nullptr) ? (d_seq_offs[b + 1] - s0) : seq_len;
    if (t_end > seq_len) t_end = seq_len;

    float c_qaks = tanhf(theta_qaks[h]);
    float lambda_raw = (d_lambda_raw != nullptr) ? (*d_lambda_raw) : 0.65f;
    float lam = (prev_step_bank != nullptr) ? (1.0f / (1.0f + expf(-lambda_raw))) : 0.0f;
    float one_m_lam = 1.0f - lam;

    float bw0 = beta_write_loop[0];
    float bw1 = beta_write_loop[1];
    float bw2 = beta_write_loop[2];
    float bw3 = beta_write_loop[3];

    const float a0 = 0.860f;
    const float a1 = 0.985f;
    const float a2 = 0.880f;
    const float a3 = 0.990f;

    float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;
    float dtheta_acc = 0.0f;
    float dbw0_acc = 0.0f, dbw1_acc = 0.0f, dbw2_acc = 0.0f, dbw3_acc = 0.0f;
    float dlam_acc = 0.0f;

    __shared__ float sm_q[16];
    __shared__ float sm_keff[16];
    __shared__ float sm_kinv[16];
    __shared__ float sm_v[16];
    __shared__ float sm_dy[16];
    __shared__ float sm_p[4];
    __shared__ float sm_wraw;

    __shared__ float sm_dk[16][17];
    __shared__ float sm_dq[16][17];
    __shared__ float sm_gate[8][17];
    __shared__ float sm_red[8];

    const float* prev_f32 = static_cast<const float*>(prev_step_bank);
    const uint2* prev_u2  = static_cast<const uint2*>(prev_step_bank);
    const float* bout_f32 = static_cast<const float*>(bank_out);
    const uint2* bout_u2  = static_cast<const uint2*>(bank_out);
    const float* dext_f32 = static_cast<const float*>(dbank_ext);
    const uint2* dext_u2  = static_cast<const uint2*>(dbank_ext);
    float* dprev_f32      = static_cast<float*>(dprev_step_bank);
    uint2* dprev_u2       = static_cast<uint2*>(dprev_step_bank);

    for (int t = t_end - 1; t >= 0; --t) {
        size_t bt = (size_t)b * seq_len + t;
        size_t bth = bt * n_heads + h;
        size_t bank_bth = ((size_t)(s0 + t)) * n_heads + h;
        size_t vec_off = bth * 16;

        if (dbank_ext != nullptr) {
            float e0, e1, e2, e3;
            if constexpr (BF16_BANK) {
                g02_unpack4_bf16(dext_u2[bank_bth * 256 + tid], e0, e1, e2, e3);
            } else {
                size_t eb = (bank_bth * 4) * 256 + tid;
                e0 = dext_f32[eb + 0 * 256];
                e1 = dext_f32[eb + 1 * 256];
                e2 = dext_f32[eb + 2 * 256];
                e3 = dext_f32[eb + 3 * 256];
            }
            db0 += e0;
            db1 += e1;
            db2 += e2;
            db3 += e3;
        }

        if (tid < 16) {
            float qd = q_in[vec_off + tid];
            float kd = k_in[vec_off + tid];
            float vd = v_in[vec_off + tid];
            float ud = kd + c_qaks * qd;
            float sq = g02_low16_sum16(ud * ud);
            float inv = rsqrtf(sq + G02_MOE_EPS);
            sm_q[tid] = qd;
            sm_keff[tid] = ud * inv;
            sm_kinv[tid] = inv;
            sm_v[tid] = vd;
            sm_dy[tid] = dy_out[vec_off + tid];
        }
        if (tid < 4) {
            sm_p[tid] = probs4[bt * 4 + tid];
        }
        if (tid == 0) {
            sm_wraw = write_raw[bth];
        }
        __syncthreads();

        float bp_tok0 = 0.0f, bp_tok1 = 0.0f, bp_tok2 = 0.0f, bp_tok3 = 0.0f;
        if (t > 0) {
            size_t prev_bth = ((size_t)(s0 + t - 1)) * n_heads + h;
            if constexpr (BF16_BANK) {
                g02_unpack4_bf16(bout_u2[prev_bth * 256 + tid], bp_tok0, bp_tok1, bp_tok2, bp_tok3);
            } else {
                size_t prev_bo = (prev_bth * 4) * 256 + tid;
                bp_tok0 = bout_f32[prev_bo + 0 * 256];
                bp_tok1 = bout_f32[prev_bo + 1 * 256];
                bp_tok2 = bout_f32[prev_bo + 2 * 256];
                bp_tok3 = bout_f32[prev_bo + 3 * 256];
            }
        } else if (init_stream_bank != nullptr) {
            size_t ib = (((size_t)b * n_heads + h) * 4) * 256 + tid;
            bp_tok0 = init_stream_bank[ib + 0 * 256];
            bp_tok1 = init_stream_bank[ib + 1 * 256];
            bp_tok2 = init_stream_bank[ib + 2 * 256];
            bp_tok3 = init_stream_bank[ib + 3 * 256];
        }

        float bp_step0 = 0.0f, bp_step1 = 0.0f, bp_step2 = 0.0f, bp_step3 = 0.0f;
        float tb0 = bp_tok0, tb1 = bp_tok1, tb2 = bp_tok2, tb3 = bp_tok3;
        if (prev_step_bank != nullptr) {
            if constexpr (BF16_BANK) {
                g02_unpack4_bf16(prev_u2[bank_bth * 256 + tid], bp_step0, bp_step1, bp_step2, bp_step3);
            } else {
                size_t pb = (bank_bth * 4) * 256 + tid;
                bp_step0 = prev_f32[pb + 0 * 256];
                bp_step1 = prev_f32[pb + 1 * 256];
                bp_step2 = prev_f32[pb + 2 * 256];
                bp_step3 = prev_f32[pb + 3 * 256];
            }
            tb0 = one_m_lam * bp_tok0 + lam * bp_step0;
            tb1 = one_m_lam * bp_tok1 + lam * bp_step1;
            tb2 = one_m_lam * bp_tok2 + lam * bp_step2;
            tb3 = one_m_lam * bp_tok3 + lam * bp_step3;
        }

        float qj = sm_q[col_j];
        float kj = sm_keff[col_j];
        float vi = sm_v[row_i];
        float dyi = sm_dy[row_i];
        float p0 = sm_p[0], p1 = sm_p[1], p2 = sm_p[2], p3 = sm_p[3];
        float wraw = sm_wraw;

        float sig0 = 1.0f / (1.0f + expf(-(wraw + bw0)));
        float sig1 = 1.0f / (1.0f + expf(-(wraw + bw1)));
        float sig2 = 1.0f / (1.0f + expf(-(wraw + bw2)));
        float sig3 = 1.0f / (1.0f + expf(-(wraw + bw3)));
        float g0 = 0.25f + 0.75f * p0;
        float g1 = 0.25f + 0.75f * p1;
        float g2 = 0.25f + 0.75f * p2;
        float g3 = 0.25f + 0.75f * p3;
        float eta0 = sig0 * g0;
        float eta1 = sig1 * g1;
        float eta2 = sig2 * g2;
        float eta3 = sig3 * g3;

        float vhat2_i = g02_halfwarp_sum16(tb2 * kj);
        float vhat3_i = g02_halfwarp_sum16(tb3 * kj);
        float err2_i = vi - vhat2_i;
        float err3_i = vi - vhat3_i;

        float a0_i = g02_halfwarp_sum16(db0 * kj);
        float a1_i = g02_halfwarp_sum16(db1 * kj);
        float a2_i = g02_halfwarp_sum16(db2 * kj);
        float a3_i = g02_halfwarp_sum16(db3 * kj);

        float dv_i = eta0 * a0_i + eta1 * a1_i + eta2 * a2_i + eta3 * a3_i;
        if (col_j == 0) {
            dv_in[vec_off + row_i] = dv_i;
        }

        float dy0_i = p0 * dyi;
        float dy1_i = p1 * dyi;
        float dy2_i = p2 * dyi;
        float dy3_i = p3 * dyi;

        float dvhat2_i = -eta2 * a2_i;
        float dvhat3_i = -eta3 * a3_i;

        float dtb0 = a0 * db0 + dy0_i * qj;
        float dtb1 = a1 * db1 + dy1_i * qj;
        float dtb2 = a2 * db2 + dvhat2_i * kj + dy2_i * qj;
        float dtb3 = a3 * db3 + dvhat3_i * kj + dy3_i * qj;

        float y0_i = g02_halfwarp_sum16(tb0 * qj);
        float y1_i = g02_halfwarp_sum16(tb1 * qj);
        float y2_i = g02_halfwarp_sum16(tb2 * qj);
        float y3_i = g02_halfwarp_sum16(tb3 * qj);

        sm_dk[row_i][col_j] = eta0 * db0 * vi + eta1 * db1 * vi
                            + eta2 * db2 * err2_i + tb2 * dvhat2_i
                            + eta3 * db3 * err3_i + tb3 * dvhat3_i;
        sm_dq[row_i][col_j] = tb0 * dy0_i + tb1 * dy1_i + tb2 * dy2_i + tb3 * dy3_i;
        if (col_j == 0) {
            sm_gate[0][row_i] = vi * a0_i;
            sm_gate[1][row_i] = vi * a1_i;
            sm_gate[2][row_i] = err2_i * a2_i;
            sm_gate[3][row_i] = err3_i * a3_i;
            sm_gate[4][row_i] = dyi * y0_i;
            sm_gate[5][row_i] = dyi * y1_i;
            sm_gate[6][row_i] = dyi * y2_i;
            sm_gate[7][row_i] = dyi * y3_i;
        }
        __syncthreads();

        if (tid < 16) {
            float dkeff_d = 0.0f;
            float dqr_d = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                dkeff_d += sm_dk[r][tid];
                dqr_d   += sm_dq[r][tid];
            }
            float ke_d = sm_keff[tid];
            float inv = sm_kinv[0];
            float dot_ke = g02_low16_sum16(dkeff_d * ke_d);
            float du_d = inv * (dkeff_d - ke_d * dot_ke);
            dk_in[vec_off + tid] = du_d;
            dq_in[vec_off + tid] = dqr_d + c_qaks * du_d;
            float dth = g02_low16_sum16(du_d * sm_q[tid]) * (1.0f - c_qaks * c_qaks);
            if (tid == 0) {
                dtheta_acc += dth;
            }
        } else if (tid < 24) {
            int g = tid - 16;
            float s = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) s += sm_gate[g][r];
            float deta0 = __shfl_sync(0x00ff0000u, s, 16);
            float deta1 = __shfl_sync(0x00ff0000u, s, 17);
            float deta2 = __shfl_sync(0x00ff0000u, s, 18);
            float deta3 = __shfl_sync(0x00ff0000u, s, 19);
            float s4    = __shfl_sync(0x00ff0000u, s, 20);
            float s5    = __shfl_sync(0x00ff0000u, s, 21);
            float s6    = __shfl_sync(0x00ff0000u, s, 22);
            float s7    = __shfl_sync(0x00ff0000u, s, 23);

            if (tid == 16) {
                float dl0 = deta0 * g0 * sig0 * (1.0f - sig0);
                float dl1 = deta1 * g1 * sig1 * (1.0f - sig1);
                float dl2 = deta2 * g2 * sig2 * (1.0f - sig2);
                float dl3 = deta3 * g3 * sig3 * (1.0f - sig3);

                dwrite_raw[bth] = dl0 + dl1 + dl2 + dl3;
                dbw0_acc += dl0;
                dbw1_acc += dl1;
                dbw2_acc += dl2;
                dbw3_acc += dl3;

                float dp0 = s4 + 0.75f * deta0 * sig0;
                float dp1 = s5 + 0.75f * deta1 * sig1;
                float dp2 = s6 + 0.75f * deta2 * sig2;
                float dp3 = s7 + 0.75f * deta3 * sig3;
                float sum_pdp = p0 * dp0 + p1 * dp1 + p2 * dp2 + p3 * dp3;
                atomicAdd(&drouter_logits[bt * 4 + 0], p0 * (dp0 - sum_pdp));
                atomicAdd(&drouter_logits[bt * 4 + 1], p1 * (dp1 - sum_pdp));
                atomicAdd(&drouter_logits[bt * 4 + 2], p2 * (dp2 - sum_pdp));
                atomicAdd(&drouter_logits[bt * 4 + 3], p3 * (dp3 - sum_pdp));
            }
        }

        if (prev_step_bank != nullptr) {
            if (dprev_step_bank != nullptr) {
                if constexpr (BF16_BANK) {
                    dprev_u2[bank_bth * 256 + tid] = g02_pack4_bf16(
                        lam * dtb0, lam * dtb1, lam * dtb2, lam * dtb3
                    );
                } else {
                    size_t pb = (bank_bth * 4) * 256 + tid;
                    dprev_f32[pb + 0 * 256] = lam * dtb0;
                    dprev_f32[pb + 1 * 256] = lam * dtb1;
                    dprev_f32[pb + 2 * 256] = lam * dtb2;
                    dprev_f32[pb + 3 * 256] = lam * dtb3;
                }
            }
            dlam_acc += dtb0 * (bp_step0 - bp_tok0)
                      + dtb1 * (bp_step1 - bp_tok1)
                      + dtb2 * (bp_step2 - bp_tok2)
                      + dtb3 * (bp_step3 - bp_tok3);
        }

        db0 = one_m_lam * dtb0;
        db1 = one_m_lam * dtb1;
        db2 = one_m_lam * dtb2;
        db3 = one_m_lam * dtb3;
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&dtheta_qaks[h], dtheta_acc);
    }
    if (tid == 16) {
        atomicAdd(&dbeta_write_loop[0], dbw0_acc);
        atomicAdd(&dbeta_write_loop[1], dbw1_acc);
        atomicAdd(&dbeta_write_loop[2], dbw2_acc);
        atomicAdd(&dbeta_write_loop[3], dbw3_acc);
    }

    if (prev_step_bank != nullptr && dlambda_raw != nullptr) {
        float wsum = dlam_acc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
        }
        int wid = tid >> 5;
        if ((tid & 31) == 0) {
            sm_red[wid] = wsum;
        }
        __syncthreads();
        if (tid == 0) {
            float bsum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) bsum += sm_red[w];
            atomicAdd(dlambda_raw, bsum * lam * (1.0f - lam));
        }
    }
}

// =============================================================================
// 8-Warps-Per-Head (`256` Threads = `8` Independent Warps x `2` Rows/Warp)
// Ragged-Length + Coalesced `uint2` BF16 2D-Lattice Forward & Backward Kernels
//   - FWD: `0` `__syncthreads()`, `0` SMEM, `4` state regs/thread (`100%` occupancy!)
//   - BWD: `1` double-buffered `__syncthreads()`/token, `2.3 KB` SMEM, `4` state regs/thread!
// =============================================================================

__global__ void __launch_bounds__(256, 4) k_g02_looped_moe4_rw_fwd_8warp_bf16(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ theta_qaks,
    const float* __restrict__ router_logits,
    const float* __restrict__ write_raw,
    const float* __restrict__ beta_write_loop,
    const void* __restrict__ prev_step_bank,
    const float* __restrict__ init_stream_bank,
    const float* __restrict__ d_lambda_raw,
    const int32_t* __restrict__ d_seq_offs,
    float* __restrict__ y_out,
    float* __restrict__ probs4_out,
    void* __restrict__ bank_out,
    float* __restrict__ final_stream_bank,
    int batch,
    int seq_len,
    int n_heads)
{
    int bh = blockIdx.x;
    if (bh >= batch * n_heads) return;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int tid = threadIdx.x; // 0..255
    int row_i = tid >> 4;  // 0..15 (independent across rows!)
    int col_j = tid & 15;  // 0..15

    int s0 = (d_seq_offs != nullptr) ? d_seq_offs[b] : (b * seq_len);
    int t_end = (d_seq_offs != nullptr) ? (d_seq_offs[b + 1] - s0) : seq_len;
    if (t_end > seq_len) t_end = seq_len;

    float c_qaks = tanhf(theta_qaks[h]);
    float lambda_raw = (d_lambda_raw != nullptr) ? (*d_lambda_raw) : 0.65f;
    float lam = (prev_step_bank != nullptr) ? (1.0f / (1.0f + expf(-lambda_raw))) : 0.0f;
    float one_m_lam = 1.0f - lam;

    float bw0 = beta_write_loop[0];
    float bw1 = beta_write_loop[1];
    float bw2 = beta_write_loop[2];
    float bw3 = beta_write_loop[3];

    const float a0 = 0.860f, a1 = 0.985f, a2 = 0.880f, a3 = 0.990f;

    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (init_stream_bank != nullptr) {
        size_t ib = (((size_t)b * n_heads + h) * 4) * 256 + tid;
        b0 = init_stream_bank[ib + 0 * 256];
        b1 = init_stream_bank[ib + 1 * 256];
        b2 = init_stream_bank[ib + 2 * 256];
        b3 = init_stream_bank[ib + 3 * 256];
    }

    const uint2* prev_u2 = static_cast<const uint2*>(prev_step_bank);
    uint2* out_u2 = static_cast<uint2*>(bank_out);

    for (int t = 0; t < t_end; ++t) {
        size_t bt = (size_t)b * seq_len + t;
        size_t bth = bt * n_heads + h;
        size_t vec_off = bth * 16;
        size_t bank_base = (((size_t)(s0 + t)) * n_heads + h) * 256;

        float qj = q_in[vec_off + col_j];
        float kd = k_in[vec_off + col_j];
        float v_col = v_in[vec_off + col_j];
        float vi = __shfl_sync(0xffffffffu, v_col, row_i);

        float ud = kd + c_qaks * qj;
        float kj = ud * rsqrtf(g02_halfwarp_sum16(ud * ud) + G02_MOE_EPS);

        float4 rl = *reinterpret_cast<const float4*>(&router_logits[bt * 4]);
        float mx = fmaxf(fmaxf(rl.x, rl.y), fmaxf(rl.z, rl.w));
        float e0 = __expf(rl.x - mx);
        float e1 = __expf(rl.y - mx);
        float e2 = __expf(rl.z - mx);
        float e3 = __expf(rl.w - mx);
        float inv_s = 1.0f / (e0 + e1 + e2 + e3);
        float p0 = e0 * inv_s, p1 = e1 * inv_s, p2 = e2 * inv_s, p3 = e3 * inv_s;
        if (h == 0 && tid == 0 && probs4_out != nullptr) {
            *reinterpret_cast<float4*>(&probs4_out[bt * 4]) = make_float4(p0, p1, p2, p3);
        }

        float wraw = write_raw[bth];
        float eta0 = (1.0f / (1.0f + __expf(-(wraw + bw0)))) * (0.25f + 0.75f * p0);
        float eta1 = (1.0f / (1.0f + __expf(-(wraw + bw1)))) * (0.25f + 0.75f * p1);
        float eta2 = (1.0f / (1.0f + __expf(-(wraw + bw2)))) * (0.25f + 0.75f * p2);
        float eta3 = (1.0f / (1.0f + __expf(-(wraw + bw3)))) * (0.25f + 0.75f * p3);

        float tb0 = b0, tb1 = b1, tb2 = b2, tb3 = b3;
        if (prev_u2 != nullptr) {
            float ps0, ps1, ps2, ps3;
            g02_unpack4_bf16(prev_u2[bank_base + tid], ps0, ps1, ps2, ps3);
            tb0 = one_m_lam * tb0 + lam * ps0;
            tb1 = one_m_lam * tb1 + lam * ps1;
            tb2 = one_m_lam * tb2 + lam * ps2;
            tb3 = one_m_lam * tb3 + lam * ps3;
        }

        float y0_i = g02_halfwarp_sum16(tb0 * qj);
        float y1_i = g02_halfwarp_sum16(tb1 * qj);
        float y2_i = g02_halfwarp_sum16(tb2 * qj);
        float y3_i = g02_halfwarp_sum16(tb3 * qj);
        if (col_j == 0) {
            y_out[vec_off + row_i] = p0 * y0_i + p1 * y1_i + p2 * y2_i + p3 * y3_i;
        }

        float vhat2_i = g02_halfwarp_sum16(tb2 * kj);
        float vhat3_i = g02_halfwarp_sum16(tb3 * kj);

        b0 = a0 * tb0 + eta0 * vi * kj;
        b1 = a1 * tb1 + eta1 * vi * kj;
        b2 = a2 * tb2 + eta2 * (vi - vhat2_i) * kj;
        b3 = a3 * tb3 + eta3 * (vi - vhat3_i) * kj;

        if (out_u2 != nullptr) {
            uint2 packed = g02_pack4_bf16(b0, b1, b2, b3);
            out_u2[bank_base + tid] = packed;
            g02_unpack4_bf16(packed, b0, b1, b2, b3);
        }
    }

    if (d_seq_offs != nullptr && t_end < seq_len) {
        int wid = tid >> 5;
        int lane = tid & 31;
        for (int t = t_end + wid; t < seq_len; t += 8) {
            size_t bt = (size_t)b * seq_len + t;
            if (lane < 16) {
                y_out[(bt * n_heads + h) * 16 + lane] = 0.0f;
            }
            if (h == 0 && lane == 0 && probs4_out != nullptr) {
                *reinterpret_cast<float4*>(&probs4_out[bt * 4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }

    if (final_stream_bank != nullptr) {
        size_t fb = (((size_t)b * n_heads + h) * 4) * 256 + tid;
        final_stream_bank[fb + 0 * 256] = b0;
        final_stream_bank[fb + 1 * 256] = b1;
        final_stream_bank[fb + 2 * 256] = b2;
        final_stream_bank[fb + 3 * 256] = b3;
    }
}

__global__ void __launch_bounds__(256, 4) k_g02_looped_moe4_rw_bwd_8warp_bf16(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ theta_qaks,
    const float* __restrict__ probs4,
    const float* __restrict__ write_raw,
    const float* __restrict__ beta_write_loop,
    const void* __restrict__ prev_step_bank,
    const float* __restrict__ init_stream_bank,
    const void* __restrict__ bank_out,
    const float* __restrict__ dy_out,
    const void* __restrict__ dbank_ext,
    const float* __restrict__ d_lambda_raw,
    const int32_t* __restrict__ d_seq_offs,
    float* __restrict__ dq_in,
    float* __restrict__ dk_in,
    float* __restrict__ dv_in,
    float* __restrict__ dtheta_qaks,
    float* __restrict__ drouter_logits,
    float* __restrict__ dwrite_raw,
    float* __restrict__ dbeta_write_loop,
    void* __restrict__ dprev_step_bank,
    float* __restrict__ dlambda_raw,
    int batch,
    int seq_len,
    int n_heads)
{
    int bh = blockIdx.x;
    if (bh >= batch * n_heads) return;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int tid = threadIdx.x;         // 0..255
    int wid = tid >> 5;            // 0..7
    int lane = tid & 31;           // 0..31
    int row_i = tid >> 4;          // 0..15
    int col_j = tid & 15;          // 0..15
    int half = (tid >> 4) & 1;     // 0 or 1

    int s0 = (d_seq_offs != nullptr) ? d_seq_offs[b] : (b * seq_len);
    int t_end = (d_seq_offs != nullptr) ? (d_seq_offs[b + 1] - s0) : seq_len;
    if (t_end > seq_len) t_end = seq_len;

    float c_qaks = tanhf(theta_qaks[h]);
    float lambda_raw = (d_lambda_raw != nullptr) ? (*d_lambda_raw) : 0.65f;
    float lam = (prev_step_bank != nullptr) ? (1.0f / (1.0f + expf(-lambda_raw))) : 0.0f;
    float one_m_lam = 1.0f - lam;

    float bw0 = beta_write_loop[0];
    float bw1 = beta_write_loop[1];
    float bw2 = beta_write_loop[2];
    float bw3 = beta_write_loop[3];

    const float a0 = 0.860f, a1 = 0.985f, a2 = 0.880f, a3 = 0.990f;

    float db0 = 0.0f, db1 = 0.0f, db2 = 0.0f, db3 = 0.0f;
    float dtheta_acc = 0.0f;
    float dbw0_acc = 0.0f, dbw1_acc = 0.0f, dbw2_acc = 0.0f, dbw3_acc = 0.0f;
    float dlam_acc = 0.0f;

    // Double-buffered warp partial reductions -> ONLY 1 `__syncthreads()` per token!
    __shared__ float sm_dk[2][8][16];
    __shared__ float sm_dq[2][8][16];
    __shared__ float sm_sc[2][8][8];
    __shared__ float sm_lam[8];

    const uint2* prev_u2 = static_cast<const uint2*>(prev_step_bank);
    const uint2* bout_u2 = static_cast<const uint2*>(bank_out);
    const uint2* dext_u2 = static_cast<const uint2*>(dbank_ext);
    uint2* dprev_u2      = static_cast<uint2*>(dprev_step_bank);

    size_t ib_base = (((size_t)b * n_heads + h) * 4) * 256;

    for (int t = t_end - 1; t >= 0; --t) {
        int buf = t & 1;
        size_t bt = (size_t)b * seq_len + t;
        size_t bth = bt * n_heads + h;
        size_t vec_off = bth * 16;
        size_t bank_base = (((size_t)(s0 + t)) * n_heads + h) * 256;

        if (dext_u2 != nullptr) {
            float e0, e1, e2, e3;
            g02_unpack4_bf16(dext_u2[bank_base + tid], e0, e1, e2, e3);
            db0 += e0; db1 += e1; db2 += e2; db3 += e3;
        }

        float bp_tok0 = 0.0f, bp_tok1 = 0.0f, bp_tok2 = 0.0f, bp_tok3 = 0.0f;
        if (t > 0) {
            size_t prev_tok_base = (((size_t)(s0 + t - 1)) * n_heads + h) * 256;
            g02_unpack4_bf16(bout_u2[prev_tok_base + tid], bp_tok0, bp_tok1, bp_tok2, bp_tok3);
        } else if (init_stream_bank != nullptr) {
            bp_tok0 = init_stream_bank[ib_base + 0 * 256 + tid];
            bp_tok1 = init_stream_bank[ib_base + 1 * 256 + tid];
            bp_tok2 = init_stream_bank[ib_base + 2 * 256 + tid];
            bp_tok3 = init_stream_bank[ib_base + 3 * 256 + tid];
        }

        float bp_step0 = 0.0f, bp_step1 = 0.0f, bp_step2 = 0.0f, bp_step3 = 0.0f;
        float tb0 = bp_tok0, tb1 = bp_tok1, tb2 = bp_tok2, tb3 = bp_tok3;
        if (prev_u2 != nullptr) {
            g02_unpack4_bf16(prev_u2[bank_base + tid], bp_step0, bp_step1, bp_step2, bp_step3);
            tb0 = one_m_lam * bp_tok0 + lam * bp_step0;
            tb1 = one_m_lam * bp_tok1 + lam * bp_step1;
            tb2 = one_m_lam * bp_tok2 + lam * bp_step2;
            tb3 = one_m_lam * bp_tok3 + lam * bp_step3;
        }

        float qj = q_in[vec_off + col_j];
        float kd = k_in[vec_off + col_j];
        float v_col = v_in[vec_off + col_j];
        float dy_col = dy_out[vec_off + col_j];
        float vi = __shfl_sync(0xffffffffu, v_col, row_i);
        float dyi = __shfl_sync(0xffffffffu, dy_col, row_i);

        float ud = kd + c_qaks * qj;
        float inv = rsqrtf(g02_halfwarp_sum16(ud * ud) + G02_MOE_EPS);
        float kj = ud * inv;

        float4 pr = *reinterpret_cast<const float4*>(&probs4[bt * 4]);
        float p0 = pr.x, p1 = pr.y, p2 = pr.z, p3 = pr.w;
        float wraw = write_raw[bth];

        float sig0 = 1.0f / (1.0f + __expf(-(wraw + bw0)));
        float sig1 = 1.0f / (1.0f + __expf(-(wraw + bw1)));
        float sig2 = 1.0f / (1.0f + __expf(-(wraw + bw2)));
        float sig3 = 1.0f / (1.0f + __expf(-(wraw + bw3)));
        float g0 = 0.25f + 0.75f * p0;
        float g1 = 0.25f + 0.75f * p1;
        float g2 = 0.25f + 0.75f * p2;
        float g3 = 0.25f + 0.75f * p3;
        float eta0 = sig0 * g0, eta1 = sig1 * g1, eta2 = sig2 * g2, eta3 = sig3 * g3;

        float vhat2_i = g02_halfwarp_sum16(tb2 * kj);
        float vhat3_i = g02_halfwarp_sum16(tb3 * kj);
        float err2_i = vi - vhat2_i;
        float err3_i = vi - vhat3_i;

        float a0_i = g02_halfwarp_sum16(db0 * kj);
        float a1_i = g02_halfwarp_sum16(db1 * kj);
        float a2_i = g02_halfwarp_sum16(db2 * kj);
        float a3_i = g02_halfwarp_sum16(db3 * kj);

        if (col_j == 0) {
            dv_in[vec_off + row_i] = eta0 * a0_i + eta1 * a1_i + eta2 * a2_i + eta3 * a3_i;
        }

        float dy0_i = p0 * dyi, dy1_i = p1 * dyi, dy2_i = p2 * dyi, dy3_i = p3 * dyi;
        float dvhat2_i = -eta2 * a2_i;
        float dvhat3_i = -eta3 * a3_i;

        float dtb0 = a0 * db0 + dy0_i * qj;
        float dtb1 = a1 * db1 + dy1_i * qj;
        float dtb2 = a2 * db2 + dvhat2_i * kj + dy2_i * qj;
        float dtb3 = a3 * db3 + dvhat3_i * kj + dy3_i * qj;

        float y0_i = g02_halfwarp_sum16(tb0 * qj);
        float y1_i = g02_halfwarp_sum16(tb1 * qj);
        float y2_i = g02_halfwarp_sum16(tb2 * qj);
        float y3_i = g02_halfwarp_sum16(tb3 * qj);

        float dkeff_ij = eta0 * db0 * vi + eta1 * db1 * vi
                       + eta2 * db2 * err2_i + tb2 * dvhat2_i
                       + eta3 * db3 * err3_i + tb3 * dvhat3_i;
        float dqr_ij   = tb0 * dy0_i + tb1 * dy1_i + tb2 * dy2_i + tb3 * dy3_i;

        if (prev_u2 != nullptr) {
            if (dprev_u2 != nullptr) {
                dprev_u2[bank_base + tid] = g02_pack4_bf16(
                    lam * dtb0, lam * dtb1, lam * dtb2, lam * dtb3
                );
            }
            dlam_acc += dtb0 * (bp_step0 - bp_tok0)
                      + dtb1 * (bp_step1 - bp_tok1)
                      + dtb2 * (bp_step2 - bp_tok2)
                      + dtb3 * (bp_step3 - bp_tok3);
        }

        db0 = one_m_lam * dtb0;
        db1 = one_m_lam * dtb1;
        db2 = one_m_lam * dtb2;
        db3 = one_m_lam * dtb3;

        // Reduce 2 rows within each warp via 16-lane xor shuffle
        float dkeff_w = dkeff_ij + __shfl_xor_sync(0xffffffffu, dkeff_ij, 16);
        float dqr_w   = dqr_ij   + __shfl_xor_sync(0xffffffffu, dqr_ij,   16);

        float g_sc = 0.0f;
        if (col_j == 0)      g_sc = vi * a0_i;
        else if (col_j == 1) g_sc = vi * a1_i;
        else if (col_j == 2) g_sc = err2_i * a2_i;
        else if (col_j == 3) g_sc = err3_i * a3_i;
        else if (col_j == 4) g_sc = dyi * y0_i;
        else if (col_j == 5) g_sc = dyi * y1_i;
        else if (col_j == 6) g_sc = dyi * y2_i;
        else if (col_j == 7) g_sc = dyi * y3_i;
        g_sc += __shfl_xor_sync(0xffffffffu, g_sc, 16);

        if (half == 0) {
            sm_dk[buf][wid][col_j] = dkeff_w;
            sm_dq[buf][wid][col_j] = dqr_w;
            if (col_j < 8) {
                sm_sc[buf][wid][col_j] = g_sc;
            }
        }
        __syncthreads();

        if (wid == 0 && lane < 16) {
            float dkeff_d = 0.0f;
            float dqr_d = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                dkeff_d += sm_dk[buf][w][lane];
                dqr_d   += sm_dq[buf][w][lane];
            }
            float dot_ke = g02_low16_sum16(dkeff_d * kj);
            float du_d = inv * (dkeff_d - kj * dot_ke);
            dk_in[vec_off + lane] = du_d;
            dq_in[vec_off + lane] = dqr_d + c_qaks * du_d;
            float dth = g02_low16_sum16(du_d * qj) * (1.0f - c_qaks * c_qaks);
            if (lane == 0) {
                dtheta_acc += dth;
            }
        } else if (wid == 1 && lane < 8) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                s += sm_sc[buf][w][lane];
            }
            float deta0 = __shfl_sync(0x000000ffu, s, 0);
            float deta1 = __shfl_sync(0x000000ffu, s, 1);
            float deta2 = __shfl_sync(0x000000ffu, s, 2);
            float deta3 = __shfl_sync(0x000000ffu, s, 3);
            float s4    = __shfl_sync(0x000000ffu, s, 4);
            float s5    = __shfl_sync(0x000000ffu, s, 5);
            float s6    = __shfl_sync(0x000000ffu, s, 6);
            float s7    = __shfl_sync(0x000000ffu, s, 7);

            if (lane == 0) {
                float dl0 = deta0 * g0 * sig0 * (1.0f - sig0);
                float dl1 = deta1 * g1 * sig1 * (1.0f - sig1);
                float dl2 = deta2 * g2 * sig2 * (1.0f - sig2);
                float dl3 = deta3 * g3 * sig3 * (1.0f - sig3);

                dwrite_raw[bth] = dl0 + dl1 + dl2 + dl3;
                dbw0_acc += dl0;
                dbw1_acc += dl1;
                dbw2_acc += dl2;
                dbw3_acc += dl3;

                float dp0 = s4 + 0.75f * deta0 * sig0;
                float dp1 = s5 + 0.75f * deta1 * sig1;
                float dp2 = s6 + 0.75f * deta2 * sig2;
                float dp3 = s7 + 0.75f * deta3 * sig3;
                float sum_pdp = p0 * dp0 + p1 * dp1 + p2 * dp2 + p3 * dp3;
                atomicAdd(&drouter_logits[bt * 4 + 0], p0 * (dp0 - sum_pdp));
                atomicAdd(&drouter_logits[bt * 4 + 1], p1 * (dp1 - sum_pdp));
                atomicAdd(&drouter_logits[bt * 4 + 2], p2 * (dp2 - sum_pdp));
                atomicAdd(&drouter_logits[bt * 4 + 3], p3 * (dp3 - sum_pdp));
            }
        }
    }

    if (d_seq_offs != nullptr && t_end < seq_len) {
        for (int t = t_end + wid; t < seq_len; t += 8) {
            size_t bt = (size_t)b * seq_len + t;
            size_t bth = bt * n_heads + h;
            if (lane < 16) {
                size_t vo = bth * 16 + lane;
                dq_in[vo] = 0.0f;
                dk_in[vo] = 0.0f;
                dv_in[vo] = 0.0f;
            }
            if (lane == 0) {
                dwrite_raw[bth] = 0.0f;
            }
        }
    }

    if (tid == 0) {
        atomicAdd(&dtheta_qaks[h], dtheta_acc);
    }
    if (tid == 32) {
        atomicAdd(&dbeta_write_loop[0], dbw0_acc);
        atomicAdd(&dbeta_write_loop[1], dbw1_acc);
        atomicAdd(&dbeta_write_loop[2], dbw2_acc);
        atomicAdd(&dbeta_write_loop[3], dbw3_acc);
    }
    if (prev_u2 != nullptr && dlambda_raw != nullptr) {
        float wsum = dlam_acc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
        }
        if (lane == 0) {
            sm_lam[wid] = wsum;
        }
        __syncthreads();
        if (tid == 0) {
            float bsum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) bsum += sm_lam[w];
            atomicAdd(dlambda_raw, bsum * lam * (1.0f - lam));
        }
    }
}
