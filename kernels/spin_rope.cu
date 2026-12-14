// kernels/spin_rope.cu — Scale-Equivariant Spin-Gauge RoPE:
// Spin(4) = SU(2)_L x SU(2)_R Fiber-Bundle Parallel Transport + Proper-Time Metric RoPE.
//
// Scale-Equivariant Lie Connection Principle:
//   Each 4D block `blk` has characteristic RoPE frequency scale theta_blk = sqrt(theta_{2b} * theta_{2b+1}).
//   Non-Abelian fiber curvature scales proportionally to theta_blk * pi * tanh(raw):
//     - Short-wavelength blocks (blk=0: theta ~ 1.0) have +-pi rad/step full SO(4) holonomy for syntax/group tracking.
//     - Long-wavelength blocks (blk=15: theta ~ 1.5e-4) stay phase-coherent across 10K+ tokens with zero AdamW phase noise!

#include "common.cuh"

struct Quat4 {
    float w, x, y, z;
};

__device__ __forceinline__ Quat4 q_ident() {
    return {1.0f, 0.0f, 0.0f, 0.0f};
}

__device__ __forceinline__ Quat4 q_conj(Quat4 a) {
    return {a.w, -a.x, -a.y, -a.z};
}

__device__ __forceinline__ Quat4 q_add(Quat4 a, Quat4 b) {
    return {a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
}

__device__ __forceinline__ Quat4 q_mul(Quat4 a, Quat4 b) {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

__device__ __forceinline__ Quat4 q_normalize(Quat4 a) {
    float n2 = a.w * a.w + a.x * a.x + a.y * a.y + a.z * a.z;
    float inv = rsqrtf(fmaxf(n2, 1e-30f));
    return {a.w * inv, a.x * inv, a.y * inv, a.z * inv};
}

__device__ __forceinline__ Quat4 q_exp_su2(float wx, float wy, float wz) {
    float phi2 = wx * wx + wy * wy + wz * wz;
    float cs, sinc;
    if (phi2 < 1e-6f) {
        cs = 1.0f - 0.5f * phi2 + (1.0f / 24.0f) * phi2 * phi2;
        sinc = 1.0f - (1.0f / 6.0f) * phi2 + (1.0f / 120.0f) * phi2 * phi2;
    } else {
        float phi = sqrtf(phi2);
        float sn;
        __sincosf(phi, &sn, &cs);
        sinc = sn / phi;
    }
    return {cs, sinc * wx, sinc * wy, sinc * wz};
}

__device__ __forceinline__ void q_exp_su2_bwd(
    float wx, float wy, float wz, Quat4 dg,
    float& dwx, float& dwy, float& dwz)
{
    float phi2 = wx * wx + wy * wy + wz * wz;
    float sinc, dsinc_over_phi;
    if (phi2 < 1e-6f) {
        sinc = 1.0f - (1.0f / 6.0f) * phi2 + (1.0f / 120.0f) * phi2 * phi2;
        dsinc_over_phi = -(1.0f / 3.0f) + (1.0f / 30.0f) * phi2 - (1.0f / 840.0f) * phi2 * phi2;
    } else {
        float phi = sqrtf(phi2);
        float sn, cs;
        __sincosf(phi, &sn, &cs);
        sinc = sn / phi;
        dsinc_over_phi = (phi * cs - sn) / (phi2 * phi);
    }
    float w_dot_dgv = wx * dg.x + wy * dg.y + wz * dg.z;
    float radial = -sinc * dg.w + dsinc_over_phi * w_dot_dgv;
    dwx = sinc * dg.x + radial * wx;
    dwy = sinc * dg.y + radial * wy;
    dwz = sinc * dg.z + radial * wz;
}

__device__ __forceinline__ float fiber_freq_scale(float theta0, float theta1, int use_base_clock) {
    // Smooth C^inf scale-equivariant bound:
    // Short-wavelength syntactic blocks (th -> 1) reach ~1.60 rad (> pi/3 single-axis, > pi multi-axis)
    // for discrete non-Abelian group tracking (Z_2, S_3), while medium/long-wavelength blocks decay as
    // 0.75 * th to eliminate phase wrap across multi-kilobyte code indentation & 8x extrapolation.
    if (!use_base_clock) return 1.5707963f;
    float th = sqrtf(theta0 * theta1);
    return 0.75f * th + 0.85f * th * th * th;
}

__device__ __forceinline__ void spin4_decode_omega8(
    const float* raw8, float theta0, float theta1, int use_base_clock, float na_scale,
    float& wLx_qk, float& wLy_qk, float& wLz_qk,
    float& wRx_qk, float& wRy_qk, float& wRz_qk,
    float& eLx, float& eLy, float& eLz,
    float& eRx, float& eRy, float& eRz)
{
    float fsc = na_scale * fiber_freq_scale(theta0, theta1, use_base_clock);
    eLx = fsc * tanhf(raw8[2]);
    eLy = fsc * tanhf(raw8[3]);
    eLz = fsc * tanhf(raw8[4]);
    eRx = fsc * tanhf(raw8[5]);
    eRy = fsc * tanhf(raw8[6]);
    eRz = fsc * tanhf(raw8[7]);

    float cLx = 0.0f, cRx = 0.0f;
    if (use_base_clock) {
        float tau0 = 2.0f / (1.0f + __expf(-raw8[0]));
        float tau1 = 2.0f / (1.0f + __expf(-raw8[1]));
        float a0 = tau0 * theta0;
        float a1 = tau1 * theta1;
        cLx = 0.5f * (a1 + a0);
        cRx = 0.5f * (a1 - a0);
    }
    wLx_qk = cLx + eLx;
    wLy_qk = eLy;
    wLz_qk = eLz;
    wRx_qk = cRx + eRx;
    wRy_qk = eRy;
    wRz_qk = eRz;
}

__global__ void k_spin_qkv_fwd_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ omega_raw,   // [B, T, om_heads, B4, 8]
    const float* __restrict__ init_state,  // optional [B, H, B4, 16] or nullptr
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ tape_state,        // [B, T, H, B4, 16]
    float* __restrict__ final_state,       // optional [B, H, B4, 16] or nullptr
    int batch, int seq_len, int n_heads, int om_heads, int head_dim,
    float rope_base, int use_base_clock, float na_scale, int transport_v)
{
    int b4_cnt = head_dim >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_chains = (size_t)batch * n_heads * b4_cnt;
    if (idx >= total_chains) return;

    int blk = (int)(idx % b4_cnt);
    size_t tmp = idx / b4_cnt;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);
    int oh = (om_heads == 1) ? 0 : (h % om_heads);

    int pair0 = blk << 1;
    int pair1 = pair0 + 1;
    float log_base = __logf(rope_base);
    float theta0 = __expf((-2.0f * (float)pair0 / (float)head_dim) * log_base);
    float theta1 = __expf((-2.0f * (float)pair1 / (float)head_dim) * log_base);

    Quat4 qL, qR, pL, pR;
    if (init_state != nullptr) {
        size_t st_off = (((size_t)b * n_heads + h) * b4_cnt + blk) * 16;
        qL = {init_state[st_off + 0],  init_state[st_off + 1],  init_state[st_off + 2],  init_state[st_off + 3]};
        qR = {init_state[st_off + 4],  init_state[st_off + 5],  init_state[st_off + 6],  init_state[st_off + 7]};
        pL = {init_state[st_off + 8],  init_state[st_off + 9],  init_state[st_off + 10], init_state[st_off + 11]};
        pR = {init_state[st_off + 12], init_state[st_off + 13], init_state[st_off + 14], init_state[st_off + 15]};
    } else {
        if (use_base_clock) {
            float wLx0 = 0.5f * (theta1 + theta0);
            float wRx0 = 0.5f * (theta1 - theta0);
            qL = q_exp_su2(-wLx0, 0.0f, 0.0f);
            qR = q_exp_su2(-wRx0, 0.0f, 0.0f);
        } else {
            qL = q_ident();
            qR = q_ident();
        }
        pL = q_ident();
        pR = q_ident();
    }

    for (int t = 0; t < seq_len; ++t) {
        size_t om_off = ((((size_t)b * seq_len + t) * om_heads + oh) * b4_cnt + blk) * 8;
        float wLx, wLy, wLz, wRx, wRy, wRz, eLx, eLy, eLz, eRx, eRy, eRz;
        spin4_decode_omega8(omega_raw + om_off, theta0, theta1, use_base_clock, na_scale,
                            wLx, wLy, wLz, wRx, wRy, wRz, eLx, eLy, eLz, eRx, eRy, eRz);

        Quat4 gL = q_exp_su2(wLx, wLy, wLz);
        Quat4 gR = q_exp_su2(wRx, wRy, wRz);
        qL = q_mul(qL, gL);
        qR = q_mul(qR, gR);

        if (transport_v && na_scale != 0.0f) {
            Quat4 hL = q_exp_su2(eLx, eLy, eLz);
            Quat4 hR = q_exp_su2(eRx, eRy, eRz);
            pL = q_mul(pL, hL);
            pR = q_mul(pR, hR);
        }

        if (((t + 1) & 1023) == 0) {
            qL = q_normalize(qL);
            qR = q_normalize(qR);
            pL = q_normalize(pL);
            pR = q_normalize(pR);
        }

        size_t tp_off = ((((size_t)b * seq_len + t) * n_heads + h) * b4_cnt + blk) * 16;
        tape_state[tp_off + 0]  = qL.w; tape_state[tp_off + 1]  = qL.x; tape_state[tp_off + 2]  = qL.y; tape_state[tp_off + 3]  = qL.z;
        tape_state[tp_off + 4]  = qR.w; tape_state[tp_off + 5]  = qR.x; tape_state[tp_off + 6]  = qR.y; tape_state[tp_off + 7]  = qR.z;
        tape_state[tp_off + 8]  = pL.w; tape_state[tp_off + 9]  = pL.x; tape_state[tp_off + 10] = pL.y; tape_state[tp_off + 11] = pL.z;
        tape_state[tp_off + 12] = pR.w; tape_state[tp_off + 13] = pR.x; tape_state[tp_off + 14] = pR.y; tape_state[tp_off + 15] = pR.z;

        Quat4 qR_c = q_conj(qR);
        size_t v_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (blk << 2);

        Quat4 qv = {q_in[v_off + 0], q_in[v_off + 1], q_in[v_off + 2], q_in[v_off + 3]};
        Quat4 q_rot = q_mul(q_mul(qL, qv), qR_c);
        q_out[v_off + 0] = q_rot.w; q_out[v_off + 1] = q_rot.x;
        q_out[v_off + 2] = q_rot.y; q_out[v_off + 3] = q_rot.z;

        Quat4 kv = {k_in[v_off + 0], k_in[v_off + 1], k_in[v_off + 2], k_in[v_off + 3]};
        Quat4 k_rot = q_mul(q_mul(qL, kv), qR_c);
        k_out[v_off + 0] = k_rot.w; k_out[v_off + 1] = k_rot.x;
        k_out[v_off + 2] = k_rot.y; k_out[v_off + 3] = k_rot.z;

        if (v_in != nullptr && v_out != nullptr) {
            Quat4 vv = {v_in[v_off + 0], v_in[v_off + 1], v_in[v_off + 2], v_in[v_off + 3]};
            Quat4 v_rot = (transport_v && na_scale != 0.0f) ? q_mul(q_mul(pL, vv), q_conj(pR)) : vv;
            v_out[v_off + 0] = v_rot.w; v_out[v_off + 1] = v_rot.x;
            v_out[v_off + 2] = v_rot.y; v_out[v_off + 3] = v_rot.z;
        }
    }

    if (final_state != nullptr) {
        size_t st_off = (((size_t)b * n_heads + h) * b4_cnt + blk) * 16;
        final_state[st_off + 0]  = qL.w; final_state[st_off + 1]  = qL.x; final_state[st_off + 2]  = qL.y; final_state[st_off + 3]  = qL.z;
        final_state[st_off + 4]  = qR.w; final_state[st_off + 5]  = qR.x; final_state[st_off + 6]  = qR.y; final_state[st_off + 7]  = qR.z;
        final_state[st_off + 8]  = pL.w; final_state[st_off + 9]  = pL.x; final_state[st_off + 10] = pL.y; final_state[st_off + 11] = pL.z;
        final_state[st_off + 12] = pR.w; final_state[st_off + 13] = pR.x; final_state[st_off + 14] = pR.y; final_state[st_off + 15] = pR.z;
    }
}

__global__ void k_spin_o_pullback_fwd_f32(
    const float* __restrict__ o_attn,
    const float* __restrict__ tape_state,
    float* __restrict__ o_out,
    size_t total_blocks4)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blocks4) return;
    size_t v_off = idx << 2;
    size_t tp_off = idx << 4;
    Quat4 pL = {tape_state[tp_off + 8],  tape_state[tp_off + 9],  tape_state[tp_off + 10], tape_state[tp_off + 11]};
    Quat4 pR = {tape_state[tp_off + 12], tape_state[tp_off + 13], tape_state[tp_off + 14], tape_state[tp_off + 15]};
    Quat4 ov = {o_attn[v_off + 0], o_attn[v_off + 1], o_attn[v_off + 2], o_attn[v_off + 3]};
    Quat4 res = q_mul(q_mul(q_conj(pL), ov), pR);
    o_out[v_off + 0] = res.w; o_out[v_off + 1] = res.x;
    o_out[v_off + 2] = res.y; o_out[v_off + 3] = res.z;
}

__global__ void k_spin_o_pullback_bwd_pre_f32(
    const float* __restrict__ do_out,
    const float* __restrict__ tape_state,
    float* __restrict__ do_attn,
    size_t total_blocks4)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_blocks4) return;
    size_t v_off = idx << 2;
    size_t tp_off = idx << 4;
    Quat4 pL = {tape_state[tp_off + 8],  tape_state[tp_off + 9],  tape_state[tp_off + 10], tape_state[tp_off + 11]};
    Quat4 pR = {tape_state[tp_off + 12], tape_state[tp_off + 13], tape_state[tp_off + 14], tape_state[tp_off + 15]};
    Quat4 dv = {do_out[v_off + 0], do_out[v_off + 1], do_out[v_off + 2], do_out[v_off + 3]};
    Quat4 res = q_mul(pL, q_mul(dv, q_conj(pR)));
    do_attn[v_off + 0] = res.w; do_attn[v_off + 1] = res.x;
    do_attn[v_off + 2] = res.y; do_attn[v_off + 3] = res.z;
}

__global__ void k_spin_qkv_bwd_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ o_attn,
    const float* __restrict__ do_out,
    const float* __restrict__ omega_raw,
    const float* __restrict__ init_state,
    const float* __restrict__ tape_state,
    const float* __restrict__ dq_out,
    const float* __restrict__ dk_out,
    const float* __restrict__ dv_out,
    float* __restrict__ dq_in,
    float* __restrict__ dk_in,
    float* __restrict__ dv_in,
    float* __restrict__ domega_raw,        // pre-zeroed when om_heads < n_heads
    int batch, int seq_len, int n_heads, int om_heads, int head_dim,
    float rope_base, int use_base_clock, float na_scale, int transport_v)
{
    int b4_cnt = head_dim >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_chains = (size_t)batch * n_heads * b4_cnt;
    if (idx >= total_chains) return;

    int blk = (int)(idx % b4_cnt);
    size_t tmp = idx / b4_cnt;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);
    int oh = (om_heads == 1) ? 0 : (h % om_heads);
    bool use_atomic = (om_heads < n_heads);

    int pair0 = blk << 1;
    int pair1 = pair0 + 1;
    float log_base = __logf(rope_base);
    float theta0 = __expf((-2.0f * (float)pair0 / (float)head_dim) * log_base);
    float theta1 = __expf((-2.0f * (float)pair1 / (float)head_dim) * log_base);
    float fsc = na_scale * fiber_freq_scale(theta0, theta1, use_base_clock);

    Quat4 qL_init, qR_init, pL_init, pR_init;
    if (init_state != nullptr) {
        size_t st_off = (((size_t)b * n_heads + h) * b4_cnt + blk) * 16;
        qL_init = {init_state[st_off + 0],  init_state[st_off + 1],  init_state[st_off + 2],  init_state[st_off + 3]};
        qR_init = {init_state[st_off + 4],  init_state[st_off + 5],  init_state[st_off + 6],  init_state[st_off + 7]};
        pL_init = {init_state[st_off + 8],  init_state[st_off + 9],  init_state[st_off + 10], init_state[st_off + 11]};
        pR_init = {init_state[st_off + 12], init_state[st_off + 13], init_state[st_off + 14], init_state[st_off + 15]};
    } else {
        if (use_base_clock) {
            float wLx0 = 0.5f * (theta1 + theta0);
            float wRx0 = 0.5f * (theta1 - theta0);
            qL_init = q_exp_su2(-wLx0, 0.0f, 0.0f);
            qR_init = q_exp_su2(-wRx0, 0.0f, 0.0f);
        } else {
            qL_init = q_ident();
            qR_init = q_ident();
        }
        pL_init = q_ident();
        pR_init = q_ident();
    }

    Quat4 dqL_carry = {0.0f, 0.0f, 0.0f, 0.0f};
    Quat4 dqR_carry = {0.0f, 0.0f, 0.0f, 0.0f};
    Quat4 dpL_carry = {0.0f, 0.0f, 0.0f, 0.0f};
    Quat4 dpR_carry = {0.0f, 0.0f, 0.0f, 0.0f};
    bool active_v = (transport_v != 0) && (na_scale != 0.0f) && (v_in != nullptr);

    for (int t = seq_len - 1; t >= 0; --t) {
        size_t tp_off = ((((size_t)b * seq_len + t) * n_heads + h) * b4_cnt + blk) * 16;
        Quat4 qL = {tape_state[tp_off + 0],  tape_state[tp_off + 1],  tape_state[tp_off + 2],  tape_state[tp_off + 3]};
        Quat4 qR = {tape_state[tp_off + 4],  tape_state[tp_off + 5],  tape_state[tp_off + 6],  tape_state[tp_off + 7]};
        Quat4 pL = {tape_state[tp_off + 8],  tape_state[tp_off + 9],  tape_state[tp_off + 10], tape_state[tp_off + 11]};
        Quat4 pR = {tape_state[tp_off + 12], tape_state[tp_off + 13], tape_state[tp_off + 14], tape_state[tp_off + 15]};

        size_t v_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + (blk << 2);
        Quat4 qv  = {q_in[v_off + 0],  q_in[v_off + 1],  q_in[v_off + 2],  q_in[v_off + 3]};
        Quat4 kv  = {k_in[v_off + 0],  k_in[v_off + 1],  k_in[v_off + 2],  k_in[v_off + 3]};
        Quat4 dqo = {dq_out[v_off + 0], dq_out[v_off + 1], dq_out[v_off + 2], dq_out[v_off + 3]};
        Quat4 dko = {dk_out[v_off + 0], dk_out[v_off + 1], dk_out[v_off + 2], dk_out[v_off + 3]};

        Quat4 qL_c = q_conj(qL);
        Quat4 dm_q = q_mul(dqo, qR);
        Quat4 dq_v = q_mul(qL_c, dm_q);
        dq_in[v_off + 0] = dq_v.w; dq_in[v_off + 1] = dq_v.x;
        dq_in[v_off + 2] = dq_v.y; dq_in[v_off + 3] = dq_v.z;

        Quat4 dm_k = q_mul(dko, qR);
        Quat4 dk_v = q_mul(qL_c, dm_k);
        dk_in[v_off + 0] = dk_v.w; dk_in[v_off + 1] = dk_v.x;
        dk_in[v_off + 2] = dk_v.y; dk_in[v_off + 3] = dk_v.z;

        Quat4 dqL = q_add(q_add(q_mul(dm_q, q_conj(qv)), q_mul(dm_k, q_conj(kv))), dqL_carry);
        Quat4 dqR = q_add(q_add(q_mul(q_conj(dqo), q_mul(qL, qv)), q_mul(q_conj(dko), q_mul(qL, kv))), dqR_carry);

        Quat4 dpL = dpL_carry;
        Quat4 dpR = dpR_carry;

        if (v_in != nullptr && dv_out != nullptr && dv_in != nullptr) {
            Quat4 dvo = {dv_out[v_off + 0], dv_out[v_off + 1], dv_out[v_off + 2], dv_out[v_off + 3]};
            if (active_v) {
                Quat4 vv = {v_in[v_off + 0], v_in[v_off + 1], v_in[v_off + 2], v_in[v_off + 3]};
                Quat4 dm_v = q_mul(dvo, pR);
                Quat4 dv_v = q_mul(q_conj(pL), dm_v);
                dv_in[v_off + 0] = dv_v.w; dv_in[v_off + 1] = dv_v.x;
                dv_in[v_off + 2] = dv_v.y; dv_in[v_off + 3] = dv_v.z;

                dpL = q_add(dpL, q_mul(dm_v, q_conj(vv)));
                dpR = q_add(dpR, q_mul(q_conj(dvo), q_mul(pL, vv)));

                if (o_attn != nullptr && do_out != nullptr) {
                    Quat4 oa = {o_attn[v_off + 0], o_attn[v_off + 1], o_attn[v_off + 2], o_attn[v_off + 3]};
                    Quat4 doo = {do_out[v_off + 0], do_out[v_off + 1], do_out[v_off + 2], do_out[v_off + 3]};
                    Quat4 u = q_mul(q_conj(pL), oa);
                    Quat4 du = q_mul(doo, q_conj(pR));
                    dpR = q_add(dpR, q_mul(q_conj(u), doo));
                    dpL = q_add(dpL, q_mul(oa, q_conj(du)));
                }
            } else {
                dv_in[v_off + 0] = dvo.w; dv_in[v_off + 1] = dvo.x;
                dv_in[v_off + 2] = dvo.y; dv_in[v_off + 3] = dvo.z;
            }
        }

        if (((t + 1) & 1023) == 0) {
            float dotL = qL.w * dqL.w + qL.x * dqL.x + qL.y * dqL.y + qL.z * dqL.z;
            dqL = {dqL.w - dotL * qL.w, dqL.x - dotL * qL.x, dqL.y - dotL * qL.y, dqL.z - dotL * qL.z};
            float dotR = qR.w * dqR.w + qR.x * dqR.x + qR.y * dqR.y + qR.z * dqR.z;
            dqR = {dqR.w - dotR * qR.w, dqR.x - dotR * qR.x, dqR.y - dotR * qR.y, dqR.z - dotR * qR.z};
            float dpl = pL.w * dpL.w + pL.x * dpL.x + pL.y * dpL.y + pL.z * dpL.z;
            dpL = {dpL.w - dpl * pL.w, dpL.x - dpl * pL.x, dpL.y - dpl * pL.y, dpL.z - dpl * pL.z};
            float dpr = pR.w * dpR.w + pR.x * dpR.x + pR.y * dpR.y + pR.z * dpR.z;
            dpR = {dpR.w - dpr * pR.w, dpR.x - dpr * pR.x, dpR.y - dpr * pR.y, dpR.z - dpr * pR.z};
        }

        Quat4 qL_prev, qR_prev, pL_prev, pR_prev;
        if (t > 0) {
            size_t prev_off = ((((size_t)b * seq_len + (t - 1)) * n_heads + h) * b4_cnt + blk) * 16;
            qL_prev = {tape_state[prev_off + 0],  tape_state[prev_off + 1],  tape_state[prev_off + 2],  tape_state[prev_off + 3]};
            qR_prev = {tape_state[prev_off + 4],  tape_state[prev_off + 5],  tape_state[prev_off + 6],  tape_state[prev_off + 7]};
            pL_prev = {tape_state[prev_off + 8],  tape_state[prev_off + 9],  tape_state[prev_off + 10], tape_state[prev_off + 11]};
            pR_prev = {tape_state[prev_off + 12], tape_state[prev_off + 13], tape_state[prev_off + 14], tape_state[prev_off + 15]};
        } else {
            qL_prev = qL_init; qR_prev = qR_init;
            pL_prev = pL_init; pR_prev = pR_init;
        }

        size_t om_off = ((((size_t)b * seq_len + t) * om_heads + oh) * b4_cnt + blk) * 8;
        const float* raw8 = omega_raw + om_off;
        float wLx, wLy, wLz, wRx, wRy, wRz, eLx, eLy, eLz, eRx, eRy, eRz;
        spin4_decode_omega8(raw8, theta0, theta1, use_base_clock, na_scale,
                            wLx, wLy, wLz, wRx, wRy, wRz, eLx, eLy, eLz, eRx, eRy, eRz);

        Quat4 gL = q_exp_su2(wLx, wLy, wLz);
        Quat4 gR = q_exp_su2(wRx, wRy, wRz);
        Quat4 dgL = q_mul(q_conj(qL_prev), dqL);
        Quat4 dgR = q_mul(q_conj(qR_prev), dqR);
        dqL_carry = q_mul(dqL, q_conj(gL));
        dqR_carry = q_mul(dqR, q_conj(gR));

        float dwLx, dwLy, dwLz, dwRx, dwRy, dwRz;
        q_exp_su2_bwd(wLx, wLy, wLz, dgL, dwLx, dwLy, dwLz);
        q_exp_su2_bwd(wRx, wRy, wRz, dgR, dwRx, dwRy, dwRz);

        float deLx = dwLx, deLy = dwLy, deLz = dwLz;
        float deRx = dwRx, deRy = dwRy, deRz = dwRz;

        if (active_v) {
            Quat4 hL = q_exp_su2(eLx, eLy, eLz);
            Quat4 hR = q_exp_su2(eRx, eRy, eRz);
            Quat4 dhL = q_mul(q_conj(pL_prev), dpL);
            Quat4 dhR = q_mul(q_conj(pR_prev), dpR);
            dpL_carry = q_mul(dpL, q_conj(hL));
            dpR_carry = q_mul(dpR, q_conj(hR));

            float veLx, veLy, veLz, veRx, veRy, veRz;
            q_exp_su2_bwd(eLx, eLy, eLz, dhL, veLx, veLy, veLz);
            q_exp_su2_bwd(eRx, eRy, eRz, dhR, veRx, veRy, veRz);
            deLx += veLx; deLy += veLy; deLz += veLz;
            deRx += veRx; deRy += veRy; deRz += veRz;
        }

        float g0 = 0.0f, g1 = 0.0f;
        if (use_base_clock) {
            float da1 = 0.5f * (dwLx + dwRx);
            float da0 = 0.5f * (dwLx - dwRx);
            float sig0 = 1.0f / (1.0f + __expf(-raw8[0]));
            float sig1 = 1.0f / (1.0f + __expf(-raw8[1]));
            g0 = da0 * theta0 * 2.0f * sig0 * (1.0f - sig0);
            g1 = da1 * theta1 * 2.0f * sig1 * (1.0f - sig1);
        }
        float th2 = tanhf(raw8[2]), th3 = tanhf(raw8[3]), th4 = tanhf(raw8[4]);
        float th5 = tanhf(raw8[5]), th6 = tanhf(raw8[6]), th7 = tanhf(raw8[7]);
        float g2 = fsc * (1.0f - th2 * th2) * deLx;
        float g3 = fsc * (1.0f - th3 * th3) * deLy;
        float g4 = fsc * (1.0f - th4 * th4) * deLz;
        float g5 = fsc * (1.0f - th5 * th5) * deRx;
        float g6 = fsc * (1.0f - th6 * th6) * deRy;
        float g7 = fsc * (1.0f - th7 * th7) * deRz;

        float* draw8 = domega_raw + om_off;
        if (use_atomic) {
            atomicAdd(&draw8[0], g0); atomicAdd(&draw8[1], g1);
            atomicAdd(&draw8[2], g2); atomicAdd(&draw8[3], g3); atomicAdd(&draw8[4], g4);
            atomicAdd(&draw8[5], g5); atomicAdd(&draw8[6], g6); atomicAdd(&draw8[7], g7);
        } else {
            draw8[0] = g0; draw8[1] = g1;
            draw8[2] = g2; draw8[3] = g3; draw8[4] = g4;
            draw8[5] = g5; draw8[6] = g6; draw8[7] = g7;
        }
    }
}

extern "C" {

void galois_cuda_spin_qkv_fwd_f32(
    const float* q_in, const float* k_in, const float* v_in,
    const float* omega_raw, const float* init_state,
    float* q_out, float* k_out, float* v_out,
    float* tape_state, float* final_state,
    int batch, int seq_len, int n_heads, int om_heads, int head_dim,
    float rope_base, int use_base_clock, float na_scale, int transport_v)
{
    size_t total = (size_t)batch * n_heads * (head_dim >> 2);
    int threads = 128;
    int blocks = (int)((total + threads - 1) / threads);
    k_spin_qkv_fwd_f32<<<blocks, threads>>>(
        q_in, k_in, v_in, omega_raw, init_state,
        q_out, k_out, v_out, tape_state, final_state,
        batch, seq_len, n_heads, om_heads, head_dim, rope_base, use_base_clock, na_scale, transport_v
    );
}

void galois_cuda_spin_o_pullback_fwd_f32(
    const float* o_attn, const float* tape_state, float* o_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim >> 2);
    k_spin_o_pullback_fwd_f32<<<(int)((total + 255) / 256), 256>>>(o_attn, tape_state, o_out, total);
}

void galois_cuda_spin_o_pullback_bwd_pre_f32(
    const float* do_out, const float* tape_state, float* do_attn,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t total = (size_t)batch * seq_len * n_heads * (head_dim >> 2);
    k_spin_o_pullback_bwd_pre_f32<<<(int)((total + 255) / 256), 256>>>(do_out, tape_state, do_attn, total);
}

void galois_cuda_spin_qkv_bwd_f32(
    const float* q_in, const float* k_in, const float* v_in,
    const float* o_attn, const float* do_out,
    const float* omega_raw, const float* init_state, const float* tape_state,
    const float* dq_out, const float* dk_out, const float* dv_out,
    float* dq_in, float* dk_in, float* dv_in, float* domega_raw,
    int batch, int seq_len, int n_heads, int om_heads, int head_dim,
    float rope_base, int use_base_clock, float na_scale, int transport_v)
{
    size_t total = (size_t)batch * n_heads * (head_dim >> 2);
    int threads = 128;
    int blocks = (int)((total + threads - 1) / threads);
    k_spin_qkv_bwd_f32<<<blocks, threads>>>(
        q_in, k_in, v_in, o_attn, do_out, omega_raw, init_state, tape_state,
        dq_out, dk_out, dv_out, dq_in, dk_in, dv_in, domega_raw,
        batch, seq_len, n_heads, om_heads, head_dim, rope_base, use_base_clock, na_scale, transport_v
    );
}

} // extern "C"
