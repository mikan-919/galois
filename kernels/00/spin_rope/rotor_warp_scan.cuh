#pragma once
#include "00/spin_rope/rotor_elementwise.cuh"

__device__ __forceinline__ Quat4 warp_quat_bcast(Quat4 q, int src_lane) {
    return {
        __shfl_sync(0xffffffff, q.w, src_lane),
        __shfl_sync(0xffffffff, q.x, src_lane),
        __shfl_sync(0xffffffff, q.y, src_lane),
        __shfl_sync(0xffffffff, q.z, src_lane)
    };
}

__device__ __forceinline__ Quat4 warp_quat_shfl_up1(Quat4 q) {
    return {
        __shfl_up_sync(0xffffffff, q.w, 1),
        __shfl_up_sync(0xffffffff, q.x, 1),
        __shfl_up_sync(0xffffffff, q.y, 1),
        __shfl_up_sync(0xffffffff, q.z, 1)
    };
}

__device__ __forceinline__ Quat4 warp_quat_prefix_mul(Quat4 p, int lane) {
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        Quat4 left = {
            __shfl_up_sync(0xffffffff, p.w, offset),
            __shfl_up_sync(0xffffffff, p.x, offset),
            __shfl_up_sync(0xffffffff, p.y, offset),
            __shfl_up_sync(0xffffffff, p.z, offset)
        };
        if (lane >= offset) {
            p = q_mul(left, p);
        }
    }
    return p;
}

__device__ __forceinline__ Quat4 warp_quat_suffix_add(Quat4 m, int lane) {
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        Quat4 right = {
            __shfl_down_sync(0xffffffff, m.w, offset),
            __shfl_down_sync(0xffffffff, m.x, offset),
            __shfl_down_sync(0xffffffff, m.y, offset),
            __shfl_down_sync(0xffffffff, m.z, offset)
        };
        if (lane + offset < 32) {
            m = q_add(m, right);
        }
    }
    return m;
}

__global__ void k_spin_qkv_warp_fwd_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ omega_raw,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ tape_state,
    float* __restrict__ final_state,
    int batch, int seq_len, int n_heads, int om_heads, int head_dim,
    float rope_base, int use_base_clock, float na_scale, int transport_v)
{
    int b4_cnt = head_dim >> 2;
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_chains = (size_t)batch * n_heads * b4_cnt;
    if (warp_id >= total_chains) return;

    int blk = (int)(warp_id % b4_cnt);
    size_t tmp = warp_id / b4_cnt;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);
    int oh = (om_heads == 1) ? 0 : (h % om_heads);

    int pair0 = blk << 1;
    int pair1 = pair0 + 1;
    float log_base = __logf(rope_base);
    float theta0 = __expf((-2.0f * (float)pair0 / (float)head_dim) * log_base);
    float theta1 = __expf((-2.0f * (float)pair1 / (float)head_dim) * log_base);

    bool scan_q = (transport_v != 3);
    bool scan_p = ((transport_v == 1) || (transport_v == 3)) && (na_scale != 0.0f);
    bool share_qp = (transport_v == 2);
    bool rotate_v = share_qp || scan_p;

    Quat4 qL_carry, qR_carry;
    if (use_base_clock || transport_v == 3) {
        qL_carry = q_exp_su2(-0.5f * (theta1 + theta0), 0.0f, 0.0f);
        qR_carry = q_exp_su2(-0.5f * (theta1 - theta0), 0.0f, 0.0f);
    } else {
        qL_carry = q_ident();
        qR_carry = q_ident();
    }
    Quat4 pL_carry = q_ident();
    Quat4 pR_carry = q_ident();

    for (int t_base = 0; t_base < seq_len; t_base += 32) {
        int t = t_base + lane;
        bool valid = (t < seq_len);

        Quat4 gL = q_ident(), gR = q_ident();
        Quat4 hL = q_ident(), hR = q_ident();
        if (valid) {
            size_t om_off = ((((size_t)b * seq_len + t) * om_heads + oh) * b4_cnt + blk) * 8;
            float wLx, wLy, wLz, wRx, wRy, wRz, eLx, eLy, eLz, eRx, eRy, eRz;
            spin4_decode_omega8(omega_raw + om_off, theta0, theta1, use_base_clock, na_scale,
                                wLx, wLy, wLz, wRx, wRy, wRz, eLx, eLy, eLz, eRx, eRy, eRz);
            if (scan_q) {
                gL = q_exp_su2(wLx, wLy, wLz);
                gR = q_exp_su2(wRx, wRy, wRz);
            }
            if (scan_p) {
                hL = q_exp_su2(eLx, eLy, eLz);
                hR = q_exp_su2(eRx, eRy, eRz);
            }
        }

        Quat4 qL, qR;
        if (scan_q) {
            Quat4 prefL = warp_quat_prefix_mul(gL, lane);
            Quat4 prefR = warp_quat_prefix_mul(gR, lane);
            qL = q_mul(qL_carry, prefL);
            qR = q_mul(qR_carry, prefR);
            if (valid && (((t + 1) & 1023) == 0)) {
                qL = q_normalize(qL);
                qR = q_normalize(qR);
            }
            qL_carry = warp_quat_bcast(qL, 31);
            qR_carry = warp_quat_bcast(qR, 31);
        } else {
            float ft = (float)(valid ? t : (seq_len - 1));
            qL = q_exp_su2(0.5f * (theta1 + theta0) * ft, 0.0f, 0.0f);
            qR = q_exp_su2(0.5f * (theta1 - theta0) * ft, 0.0f, 0.0f);
            qL_carry = warp_quat_bcast(qL, 31);
            qR_carry = warp_quat_bcast(qR, 31);
        }

        Quat4 pL, pR;
        if (scan_p) {
            Quat4 pref_pL = warp_quat_prefix_mul(hL, lane);
            Quat4 pref_pR = warp_quat_prefix_mul(hR, lane);
            pL = q_mul(pL_carry, pref_pL);
            pR = q_mul(pR_carry, pref_pR);
            if (valid && (((t + 1) & 1023) == 0)) {
                pL = q_normalize(pL);
                pR = q_normalize(pR);
            }
            pL_carry = warp_quat_bcast(pL, 31);
            pR_carry = warp_quat_bcast(pR, 31);
        } else if (share_qp) {
            pL = qL;
            pR = qR;
            pL_carry = qL_carry;
            pR_carry = qR_carry;
        } else {
            pL = q_ident();
            pR = q_ident();
        }

        if (valid) {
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
                Quat4 v_rot = rotate_v ? q_mul(q_mul(pL, vv), q_conj(pR)) : vv;
                v_out[v_off + 0] = v_rot.w; v_out[v_off + 1] = v_rot.x;
                v_out[v_off + 2] = v_rot.y; v_out[v_off + 3] = v_rot.z;
            }
        }
    }

    if (final_state != nullptr && lane == 0) {
        size_t st_off = (((size_t)b * n_heads + h) * b4_cnt + blk) * 16;
        final_state[st_off + 0]  = qL_carry.w; final_state[st_off + 1]  = qL_carry.x; final_state[st_off + 2]  = qL_carry.y; final_state[st_off + 3]  = qL_carry.z;
        final_state[st_off + 4]  = qR_carry.w; final_state[st_off + 5]  = qR_carry.x; final_state[st_off + 6]  = qR_carry.y; final_state[st_off + 7]  = qR_carry.z;
        final_state[st_off + 8]  = pL_carry.w; final_state[st_off + 9]  = pL_carry.x; final_state[st_off + 10] = pL_carry.y; final_state[st_off + 11] = pL_carry.z;
        final_state[st_off + 12] = pR_carry.w; final_state[st_off + 13] = pR_carry.x; final_state[st_off + 14] = pR_carry.y; final_state[st_off + 15] = pR_carry.z;
    }
}

__global__ void k_spin_qkv_warp_bwd_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ o_attn,
    const float* __restrict__ do_out,
    const float* __restrict__ omega_raw,
    const float* __restrict__ tape_state,
    const float* __restrict__ dq_out,
    const float* __restrict__ dk_out,
    const float* __restrict__ dv_out,
    float* __restrict__ dq_in,
    float* __restrict__ dk_in,
    float* __restrict__ dv_in,
    float* __restrict__ domega_raw,
    int batch, int seq_len, int n_heads, int om_heads, int head_dim,
    float rope_base, int use_base_clock, float na_scale, int transport_v)
{
    int b4_cnt = head_dim >> 2;
    size_t warp_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_chains = (size_t)batch * n_heads * b4_cnt;
    if (warp_id >= total_chains) return;

    int blk = (int)(warp_id % b4_cnt);
    size_t tmp = warp_id / b4_cnt;
    int h = (int)(tmp % n_heads);
    int b = (int)(tmp / n_heads);
    int oh = (om_heads == 1) ? 0 : (h % om_heads);
    bool use_atomic = (om_heads < n_heads);

    int pair0 = blk << 1;
    int pair1 = pair0 + 1;
    float log_base = __logf(rope_base);
    float theta0 = __expf((-2.0f * (float)pair0 / (float)head_dim) * log_base);
    float theta1 = __expf((-2.0f * (float)pair1 / (float)head_dim) * log_base);
    float fsc_base = na_scale * fiber_freq_scale(theta0, theta1, use_base_clock != 0);

    Quat4 qL_init, qR_init;
    if (use_base_clock || transport_v == 3) {
        qL_init = q_exp_su2(-0.5f * (theta1 + theta0), 0.0f, 0.0f);
        qR_init = q_exp_su2(-0.5f * (theta1 - theta0), 0.0f, 0.0f);
    } else {
        qL_init = q_ident();
        qR_init = q_ident();
    }
    Quat4 pL_init = q_ident();
    Quat4 pR_init = q_ident();

    bool scan_q = (transport_v != 3);
    bool scan_p = ((transport_v == 1) || (transport_v == 3)) && (na_scale != 0.0f);
    bool share_qp = (transport_v == 2);
    bool active_v = (share_qp || scan_p) && (v_in != nullptr);

    Quat4 m_qL_carry = {0.0f, 0.0f, 0.0f, 0.0f};
    Quat4 m_qR_carry = {0.0f, 0.0f, 0.0f, 0.0f};
    Quat4 m_pL_carry = {0.0f, 0.0f, 0.0f, 0.0f};
    Quat4 m_pR_carry = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int t_base = ((seq_len - 1) & ~31); t_base >= 0; t_base -= 32) {
        int t = t_base + lane;
        bool valid = (t < seq_len);

        Quat4 qL = q_ident(), qR = q_ident(), pL = q_ident(), pR = q_ident();
        Quat4 alpha_qL = {0.0f, 0.0f, 0.0f, 0.0f};
        Quat4 alpha_qR = {0.0f, 0.0f, 0.0f, 0.0f};
        Quat4 alpha_pL = {0.0f, 0.0f, 0.0f, 0.0f};
        Quat4 alpha_pR = {0.0f, 0.0f, 0.0f, 0.0f};

        if (valid) {
            size_t tp_off = ((((size_t)b * seq_len + t) * n_heads + h) * b4_cnt + blk) * 16;
            qL = {tape_state[tp_off + 0],  tape_state[tp_off + 1],  tape_state[tp_off + 2],  tape_state[tp_off + 3]};
            qR = {tape_state[tp_off + 4],  tape_state[tp_off + 5],  tape_state[tp_off + 6],  tape_state[tp_off + 7]};
            pL = {tape_state[tp_off + 8],  tape_state[tp_off + 9],  tape_state[tp_off + 10], tape_state[tp_off + 11]};
            pR = {tape_state[tp_off + 12], tape_state[tp_off + 13], tape_state[tp_off + 14], tape_state[tp_off + 15]};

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

            if (scan_q) {
                alpha_qL = q_add(q_mul(dm_q, q_conj(qv)), q_mul(dm_k, q_conj(kv)));
                alpha_qR = q_add(q_mul(q_conj(dqo), q_mul(qL, qv)), q_mul(q_conj(dko), q_mul(qL, kv)));
            }

            if (v_in != nullptr && dv_out != nullptr && dv_in != nullptr) {
                Quat4 dvo = {dv_out[v_off + 0], dv_out[v_off + 1], dv_out[v_off + 2], dv_out[v_off + 3]};
                if (active_v) {
                    Quat4 vv = {v_in[v_off + 0], v_in[v_off + 1], v_in[v_off + 2], v_in[v_off + 3]};
                    Quat4 dm_v = q_mul(dvo, pR);
                    Quat4 dv_v = q_mul(q_conj(pL), dm_v);
                    dv_in[v_off + 0] = dv_v.w; dv_in[v_off + 1] = dv_v.x;
                    dv_in[v_off + 2] = dv_v.y; dv_in[v_off + 3] = dv_v.z;

                    Quat4 addL = q_mul(dm_v, q_conj(vv));
                    Quat4 addR = q_mul(q_conj(dvo), q_mul(pL, vv));

                    if (o_attn != nullptr && do_out != nullptr) {
                        Quat4 oa = {o_attn[v_off + 0], o_attn[v_off + 1], o_attn[v_off + 2], o_attn[v_off + 3]};
                        Quat4 doo = {do_out[v_off + 0], do_out[v_off + 1], do_out[v_off + 2], do_out[v_off + 3]};
                        Quat4 u = q_mul(q_conj(pL), oa);
                        Quat4 du = q_mul(doo, q_conj(pR));
                        addR = q_add(addR, q_mul(q_conj(u), doo));
                        addL = q_add(addL, q_mul(oa, q_conj(du)));
                    }
                    if (share_qp) {
                        alpha_qL = q_add(alpha_qL, addL);
                        alpha_qR = q_add(alpha_qR, addR);
                    } else {
                        alpha_pL = addL;
                        alpha_pR = addR;
                    }
                } else {
                    dv_in[v_off + 0] = dvo.w; dv_in[v_off + 1] = dvo.x;
                    dv_in[v_off + 2] = dvo.y; dv_in[v_off + 3] = dvo.z;
                }
            }
        }

        Quat4 qL_prev = warp_quat_shfl_up1(qL);
        Quat4 qR_prev = warp_quat_shfl_up1(qR);
        Quat4 pL_prev = warp_quat_shfl_up1(pL);
        Quat4 pR_prev = warp_quat_shfl_up1(pR);
        if (lane == 0) {
            if (t_base > 0) {
                size_t prev_off = ((((size_t)b * seq_len + (t_base - 1)) * n_heads + h) * b4_cnt + blk) * 16;
                qL_prev = {tape_state[prev_off + 0],  tape_state[prev_off + 1],  tape_state[prev_off + 2],  tape_state[prev_off + 3]};
                qR_prev = {tape_state[prev_off + 4],  tape_state[prev_off + 5],  tape_state[prev_off + 6],  tape_state[prev_off + 7]};
                pL_prev = {tape_state[prev_off + 8],  tape_state[prev_off + 9],  tape_state[prev_off + 10], tape_state[prev_off + 11]};
                pR_prev = {tape_state[prev_off + 12], tape_state[prev_off + 13], tape_state[prev_off + 14], tape_state[prev_off + 15]};
            } else {
                qL_prev = qL_init; qR_prev = qR_init;
                pL_prev = pL_init; pR_prev = pR_init;
            }
        }

        Quat4 m_qL = {0.0f, 0.0f, 0.0f, 0.0f};
        Quat4 m_qR = {0.0f, 0.0f, 0.0f, 0.0f};
        if (scan_q) {
            if (valid) {
                m_qL = q_mul(alpha_qL, q_conj(qL));
                m_qR = q_mul(alpha_qR, q_conj(qR));
            }
            if (lane == 31) {
                m_qL = q_add(m_qL, m_qL_carry);
                m_qR = q_add(m_qR, m_qR_carry);
                if (valid && (((t + 1) & 1023) == 0)) {
                    m_qL.w = 0.0f;
                    m_qR.w = 0.0f;
                }
            }
            m_qL = warp_quat_suffix_add(m_qL, lane);
            m_qR = warp_quat_suffix_add(m_qR, lane);
            m_qL_carry = warp_quat_bcast(m_qL, 0);
            m_qR_carry = warp_quat_bcast(m_qR, 0);
        }

        Quat4 m_pL = {0.0f, 0.0f, 0.0f, 0.0f};
        Quat4 m_pR = {0.0f, 0.0f, 0.0f, 0.0f};
        if (scan_p) {
            if (valid) {
                m_pL = q_mul(alpha_pL, q_conj(pL));
                m_pR = q_mul(alpha_pR, q_conj(pR));
            }
            if (lane == 31) {
                m_pL = q_add(m_pL, m_pL_carry);
                m_pR = q_add(m_pR, m_pR_carry);
                if (valid && (((t + 1) & 1023) == 0)) {
                    m_pL.w = 0.0f;
                    m_pR.w = 0.0f;
                }
            }
            m_pL = warp_quat_suffix_add(m_pL, lane);
            m_pR = warp_quat_suffix_add(m_pR, lane);
            m_pL_carry = warp_quat_bcast(m_pL, 0);
            m_pR_carry = warp_quat_bcast(m_pR, 0);
        }

        if (valid) {
            size_t om_off = ((((size_t)b * seq_len + t) * om_heads + oh) * b4_cnt + blk) * 8;
            const float* raw8 = omega_raw + om_off;
            float wLx, wLy, wLz, wRx, wRy, wRz, eLx, eLy, eLz, eRx, eRy, eRz;
            spin4_decode_omega8(raw8, theta0, theta1, use_base_clock, na_scale,
                                wLx, wLy, wLz, wRx, wRy, wRz, eLx, eLy, eLz, eRx, eRy, eRz);

            float dwLx = 0.0f, dwLy = 0.0f, dwLz = 0.0f;
            float dwRx = 0.0f, dwRy = 0.0f, dwRz = 0.0f;
            if (scan_q) {
                Quat4 dqL = q_mul(m_qL, qL);
                Quat4 dqR = q_mul(m_qR, qR);
                Quat4 dgL = q_mul(q_conj(qL_prev), dqL);
                Quat4 dgR = q_mul(q_conj(qR_prev), dqR);
                q_exp_su2_bwd(wLx, wLy, wLz, dgL, dwLx, dwLy, dwLz);
                q_exp_su2_bwd(wRx, wRy, wRz, dgR, dwRx, dwRy, dwRz);
            }

            float deLx = dwLx, deLy = dwLy, deLz = dwLz;
            float deRx = dwRx, deRy = dwRy, deRz = dwRz;

            if (scan_p) {
                Quat4 dpL = q_mul(m_pL, pL);
                Quat4 dpR = q_mul(m_pR, pR);
                Quat4 dhL = q_mul(q_conj(pL_prev), dpL);
                Quat4 dhR = q_mul(q_conj(pR_prev), dpR);
                float veLx, veLy, veLz, veRx, veRy, veRz;
                q_exp_su2_bwd(eLx, eLy, eLz, dhL, veLx, veLy, veLz);
                q_exp_su2_bwd(eRx, eRy, eRz, dhR, veRx, veRy, veRz);
                deLx += veLx; deLy += veLy; deLz += veLz;
                deRx += veRx; deRy += veRy; deRz += veRz;
            }

            float th2 = tanhf(raw8[2]), th3 = tanhf(raw8[3]), th4 = tanhf(raw8[4]);
            float th5 = tanhf(raw8[5]), th6 = tanhf(raw8[6]), th7 = tanhf(raw8[7]);
            float g0 = 0.0f, g1 = 0.0f;
            float tau_bar = 1.0f;
            if (use_base_clock) {
                float da1 = 0.5f * (dwLx + dwRx);
                float da0 = 0.5f * (dwLx - dwRx);
                float sig0 = 1.0f / (1.0f + __expf(-raw8[0]));
                float sig1 = 1.0f / (1.0f + __expf(-raw8[1]));
                float dtau0 = da0 * theta0;
                float dtau1 = da1 * theta1;
                if (use_base_clock == 2) {
                    tau_bar = sig0 + sig1;
                    float dtau_bar = fsc_base * (
                        th2 * deLx + th3 * deLy + th4 * deLz +
                        th5 * deRx + th6 * deRy + th7 * deRz
                    );
                    dtau0 += 0.5f * dtau_bar;
                    dtau1 += 0.5f * dtau_bar;
                }
                g0 = dtau0 * 2.0f * sig0 * (1.0f - sig0);
                g1 = dtau1 * 2.0f * sig1 * (1.0f - sig1);
            }
            float fsc = fsc_base * tau_bar;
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
    if (seq_len >= 32 && init_state == nullptr) {
        int threads = 256; // 8 warps/block
        int blocks = (int)((total * 32 + threads - 1) / threads);
        k_spin_qkv_warp_fwd_f32<<<blocks, threads>>>(
            q_in, k_in, v_in, omega_raw,
            q_out, k_out, v_out, tape_state, final_state,
            batch, seq_len, n_heads, om_heads, head_dim, rope_base, use_base_clock, na_scale, transport_v
        );
    } else {
        int threads = 128;
        int blocks = (int)((total + threads - 1) / threads);
        k_spin_qkv_fwd_f32<<<blocks, threads>>>(
            q_in, k_in, v_in, omega_raw, init_state,
            q_out, k_out, v_out, tape_state, final_state,
            batch, seq_len, n_heads, om_heads, head_dim, rope_base, use_base_clock, na_scale, transport_v
        );
    }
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
    if (seq_len >= 32 && init_state == nullptr) {
        int threads = 256;
        int blocks = (int)((total * 32 + threads - 1) / threads);
        k_spin_qkv_warp_bwd_f32<<<blocks, threads>>>(
            q_in, k_in, v_in, o_attn, do_out, omega_raw, tape_state,
            dq_out, dk_out, dv_out, dq_in, dk_in, dv_in, domega_raw,
            batch, seq_len, n_heads, om_heads, head_dim, rope_base, use_base_clock, na_scale, transport_v
        );
    } else {
        int threads = 128;
        int blocks = (int)((total + threads - 1) / threads);
        k_spin_qkv_bwd_f32<<<blocks, threads>>>(
            q_in, k_in, v_in, o_attn, do_out, omega_raw, init_state, tape_state,
            dq_out, dk_out, dv_out, dq_in, dk_in, dv_in, domega_raw,
            batch, seq_len, n_heads, om_heads, head_dim, rope_base, use_base_clock, na_scale, transport_v
        );
    }
}

} // extern "C" (part 1)
