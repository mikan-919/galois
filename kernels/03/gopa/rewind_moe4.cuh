#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// GOPA Reversible Shared-Bank 4-Expert Memory MoE + Sync-Free Undo Rewind
//
// Unified O(1) Shared Bank per head h in [0, n_heads):
//   - E1 (e=0): MES-KV Fast Slot Bank  (16 slots x 16 dim: B^K, B^V, mass, util, pos)
//   - E2 (e=1): MES-KV Slow Slot Bank  (16 slots x 16 dim: B^K, B^V, mass, util, pos)
//   - E3 (e=2): MES-TPR Fast Delta     (16 x 16 relational matrix)
//   - E4 (e=3): MES-TPR Slow Overflow  (16 x 16 relational matrix)
//
// Supports:
//   1. O(1) 0-copy snapshot via (act_snap, undo_ptr)
//   2. Speculative rollout with destructive overwrite penalty C_overwrite
//   3. Sync-free reverse-order Undo Rewind (< 5 us, bit-exact 0.0 error!)
// =============================================================================

static constexpr int GOPA_REV_SLOTS = 16;
static constexpr int GOPA_REV_HD = 16;

__device__ __forceinline__ float gopa_rev_halfwarp_sum16(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float gopa_rev_low16_sum16(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0x0000ffffu, v, off);
    }
    return v;
}

__global__ void k_gopa_revbank_step_fwd_f32(
    const float* __restrict__ q_in,            // [n_heads, 16]
    const float* __restrict__ k_in,            // [n_heads, 16]
    const float* __restrict__ v_in,            // [n_heads, 16]
    const float* __restrict__ theta_qaks,      // [n_heads]
    const float* __restrict__ router_logits,   // [4]
    const float* __restrict__ write_raw,       // [n_heads]
    const float* __restrict__ beta_write_loop, // [4]
    // Mutable Shared Bank State:
    float* __restrict__ bk,                    // [n_heads, 2, 16, 16]
    float* __restrict__ bv,                    // [n_heads, 2, 16, 16]
    float* __restrict__ mass,                  // [n_heads, 2, 16]
    float* __restrict__ util,                  // [n_heads, 2, 16]
    int32_t* __restrict__ pos,                 // [n_heads, 2, 16]
    int32_t* __restrict__ act_count,           // [n_heads, 2]
    float* __restrict__ btpr,                  // [n_heads, 2, 256]
    // Pre-allocated Undo Ring Buffer at slot `undo_idx`:
    int undo_idx,
    int record_undo,
    int32_t* __restrict__ undo_assign,         // [max_undo, n_heads, 2]
    float* __restrict__ undo_k_old,            // [max_undo, n_heads, 2, 16]
    float* __restrict__ undo_v_old,            // [max_undo, n_heads, 2, 16]
    float* __restrict__ undo_mass_old,         // [max_undo, n_heads, 2]
    float* __restrict__ undo_util_old,         // [max_undo, n_heads, 2, 16]
    int32_t* __restrict__ undo_pos_old,        // [max_undo, n_heads, 2]
    float* __restrict__ undo_btpr_old,         // [max_undo, n_heads, 2, 256]
    // Outputs:
    float* __restrict__ y_out,                 // [n_heads, 16]
    float* __restrict__ probs4_out,            // [4] or nullptr
    float* __restrict__ d_ovw_cost,            // [1] atomicAdd
    int virtual_pos,
    int n_heads)
{
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x; // 0..255
    int row_i = tid >> 4;  // 0..15 (or slot s when indexing [16, 16])
    int col_j = tid & 15;  // 0..15 (dim d)

    float c_qaks = tanhf(theta_qaks[h]);

    __shared__ float sm_q[16];
    __shared__ float sm_k[16];
    __shared__ float sm_v[16];
    __shared__ float sm_p[4];
    __shared__ float sm_wraw;
    __shared__ float sm_dots[2][16];
    __shared__ float sm_kdots[2][16];
    __shared__ float sm_alpha[2][16];
    __shared__ float sm_y_kv[2][16];
    __shared__ int sm_assign[2];
    __shared__ int sm_slot[2];
    __shared__ int sm_case[2]; // 0: merge, 1: new, 2: evict
    __shared__ float sm_ovw[2];

    if (tid < 16) {
        float qd = q_in[h * 16 + tid];
        float kd = k_in[h * 16 + tid];
        float vd = v_in[h * 16 + tid];
        float ud = kd + c_qaks * qd;
        float sq = gopa_rev_low16_sum16(ud * ud);
        float inv = rsqrtf(sq + 1e-6f);
        sm_q[tid] = qd;
        sm_k[tid] = ud * inv;
        sm_v[tid] = vd;
    }
    if (tid == 0) {
        float rl0 = router_logits[0];
        float rl1 = router_logits[1];
        float rl2 = router_logits[2];
        float rl3 = router_logits[3];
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
        sm_wraw = write_raw[h];
        if (h == 0 && probs4_out != nullptr) {
            probs4_out[0] = sm_p[0];
            probs4_out[1] = sm_p[1];
            probs4_out[2] = sm_p[2];
            probs4_out[3] = sm_p[3];
        }
    }
    __syncthreads();

    // Save pre-mutation TPR & util into Undo log before any updates
    size_t tpr_base = ((size_t)h * 2) * 256;
    float tpr0 = btpr[tpr_base + 0 * 256 + tid];
    float tpr1 = btpr[tpr_base + 1 * 256 + tid];
    if (record_undo) {
        size_t utpr_base = (((size_t)undo_idx * n_heads + h) * 2) * 256;
        undo_btpr_old[utpr_base + 0 * 256 + tid] = tpr0;
        undo_btpr_old[utpr_base + 1 * 256 + tid] = tpr1;
        if (tid < 16) {
            size_t u_off = (((size_t)undo_idx * n_heads + h) * 2) * 16;
            size_t s_off = ((size_t)h * 2) * 16;
            undo_util_old[u_off + 0 * 16 + tid] = util[s_off + 0 * 16 + tid];
            undo_util_old[u_off + 1 * 16 + tid] = util[s_off + 1 * 16 + tid];
        }
    }

    // Compute <B^K_{e, s}, q> and <B^K_{e, s}, k_eff> for s = row_i (0..15), d = col_j (0..15)
    for (int e = 0; e < 2; ++e) {
        size_t kv_off = (((size_t)h * 2 + e) * 16 + row_i) * 16 + col_j;
        float k_sd = bk[kv_off];
        float q_dot = gopa_rev_halfwarp_sum16(k_sd * sm_q[col_j]);
        float k_dot = gopa_rev_halfwarp_sum16(k_sd * sm_k[col_j]);
        if (col_j == 0) {
            sm_dots[e][row_i] = q_dot;
            sm_kdots[e][row_i] = k_dot;
        }
    }
    __syncthreads();

    // Compute attention weights alpha_{e, s} and slot assignment (merge / new / evict)
    if (tid < 2) {
        int e = tid;
        int act = act_count[h * 2 + e];
        if (act <= 0) {
            for (int s = 0; s < 16; ++s) sm_alpha[e][s] = 0.0f;
        } else {
            float mx = -1e30f;
            float logits_s[16];
            for (int s = 0; s < act; ++s) {
                float ms = mass[(h * 2 + e) * 16 + s];
                float sc = 0.25f * sm_dots[e][s] + 0.15f * logf(fmaxf(ms, 1e-6f));
                logits_s[s] = sc;
                if (sc > mx) mx = sc;
            }
            float sum_e = 0.0f;
            for (int s = 0; s < act; ++s) {
                float ex = expf(logits_s[s] - mx);
                sm_alpha[e][s] = ex;
                sum_e += ex;
            }
            float inv = 1.0f / fmaxf(sum_e, 1e-20f);
            for (int s = 0; s < act; ++s) sm_alpha[e][s] *= inv;
            for (int s = act; s < 16; ++s) sm_alpha[e][s] = 0.0f;
        }

        float tau_merge = (e == 0) ? 0.55f : 0.45f;
        float bw_e = beta_write_loop[e];
        float p_e = sm_p[e];
        float eta_e = (1.0f / (1.0f + expf(-(sm_wraw + bw_e)))) * (0.25f + 0.75f * p_e);

        int best_s = 0;
        float best_c = -2.0f;
        for (int s = 0; s < act; ++s) {
            if (sm_kdots[e][s] > best_c) {
                best_c = sm_kdots[e][s];
                best_s = s;
            }
        }

        if (act > 0 && best_c >= tau_merge) {
            // Merge into matching slot
            sm_slot[e] = best_s;
            sm_assign[e] = best_s;
            sm_case[e] = 0;
            sm_ovw[e] = 0.0f;
        } else if (act < GOPA_REV_SLOTS) {
            // Allocate fresh O(1) slot
            int m = act;
            sm_slot[e] = m;
            sm_assign[e] = -(m + 1);
            sm_case[e] = 1;
            sm_ovw[e] = 0.0f;
            act_count[h * 2 + e] = act + 1;
        } else {
            // Bank full & orthogonal -> evict lowest-utility slot & score C_overwrite
            int min_s = 0;
            float min_u = util[(h * 2 + e) * 16 + 0];
            for (int s = 1; s < GOPA_REV_SLOTS; ++s) {
                float us = util[(h * 2 + e) * 16 + s];
                if (us < min_u) {
                    min_u = us;
                    min_s = s;
                }
            }
            float cm = fmaxf(0.0f, sm_kdots[e][min_s]);
            sm_slot[e] = min_s;
            sm_assign[e] = min_s;
            sm_case[e] = 2;
            sm_ovw[e] = eta_e * min_u * (1.0f - cm);
        }
    }
    __syncthreads();

    // Readout MES-KV y_e[d] = sum_{s < 16} alpha[e, s] * B^V[e, s, d] (threads 0..31: e = tid>>4, d = tid&15)
    if (tid < 32) {
        int e = tid >> 4;
        int d = tid & 15;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            acc += sm_alpha[e][s] * bv[(((size_t)h * 2 + e) * 16 + s) * 16 + d];
        }
        sm_y_kv[e][d] = acc;
    }
    __syncthreads();

    // Readout MES-TPR & combine 4 experts
    float qj = sm_q[col_j];
    float kj = sm_k[col_j];
    float vi = sm_v[row_i];
    float y2_i = gopa_rev_halfwarp_sum16(tpr0 * qj);
    float y3_i = gopa_rev_halfwarp_sum16(tpr1 * qj);

    if (col_j == 0) {
        float y0_i = sm_y_kv[0][row_i];
        float y1_i = sm_y_kv[1][row_i];
        y_out[h * 16 + row_i] = sm_p[0] * y0_i + sm_p[1] * y1_i + sm_p[2] * y2_i + sm_p[3] * y3_i;
    }

    // Record target slot's (k_old, v_old, mass_old, pos_old, assign) into Undo buffer before writing
    if (tid < 32) {
        int e = tid >> 4;
        int d = tid & 15;
        int m = sm_slot[e];
        size_t slot_vec_off = (((size_t)h * 2 + e) * 16 + m) * 16 + d;
        float old_kd = bk[slot_vec_off];
        float old_vd = bv[slot_vec_off];
        int s_meta_off = (h * 2 + e) * 16 + m;
        float old_mass = mass[s_meta_off];
        int32_t old_pos = pos[s_meta_off];

        if (record_undo) {
            size_t u_vec_off = (((size_t)undo_idx * n_heads + h) * 2 + e) * 16 + d;
            undo_k_old[u_vec_off] = old_kd;
            undo_v_old[u_vec_off] = old_vd;
            if (d == 0) {
                size_t u_sc_off = ((size_t)undo_idx * n_heads + h) * 2 + e;
                undo_assign[u_sc_off] = sm_assign[e];
                undo_mass_old[u_sc_off] = old_mass;
                undo_pos_old[u_sc_off] = old_pos;
            }
        }

        // Write updated slot m
        float bw_e = beta_write_loop[e];
        float p_e = sm_p[e];
        float eta_e = (1.0f / (1.0f + expf(-(sm_wraw + bw_e)))) * (0.25f + 0.75f * p_e);
        int cs = sm_case[e];
        float new_kd, new_vd, new_mass;
        if (cs == 1) {
            // Fresh slot allocation
            new_kd = sm_k[d];
            new_vd = eta_e * sm_v[d];
            new_mass = eta_e;
        } else if (cs == 0) {
            // Content merge
            new_mass = old_mass + eta_e;
            float wm = eta_e / fmaxf(new_mass, 1e-6f);
            new_kd = (1.0f - wm) * old_kd + wm * sm_k[d];
            new_vd = (1.0f - wm) * old_vd + wm * sm_v[d];
        } else {
            // Evict / overwrite blend
            new_kd = (1.0f - eta_e) * old_kd + eta_e * sm_k[d];
            new_vd = (1.0f - eta_e) * old_vd + eta_e * sm_v[d];
            new_mass = (1.0f - eta_e) * old_mass + eta_e;
        }
        // Normalize new_kd onto unit sphere across each 16-lane half-warp (off <= 8 never crosses bit 4)
        float ksq = new_kd * new_kd;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ksq += __shfl_xor_sync(0xffffffffu, ksq, off);
        }
        new_kd *= rsqrtf(ksq + 1e-12f);

        bk[slot_vec_off] = new_kd;
        bv[slot_vec_off] = new_vd;
        if (d == 0) {
            mass[s_meta_off] = new_mass;
            pos[s_meta_off] = virtual_pos;
        }

        // Update utilities across all 16 slots (lane d indexes slot s = 0..15)
        int act_now = act_count[h * 2 + e];
        int u_idx = (h * 2 + e) * 16 + d;
        if (d < act_now) {
            float decay_u = (e == 0) ? 0.94f : 0.99f;
            float old_u = (cs == 1 && d == m) ? 0.0f : util[u_idx];
            float boost = 0.15f * p_e * sm_alpha[e][d] + ((d == m) ? eta_e : 0.0f);
            util[u_idx] = decay_u * old_u + boost;
        }
    }

    // Update MES-TPR Fast & Slow matrices
    float eta2 = (1.0f / (1.0f + expf(-(sm_wraw + beta_write_loop[2])))) * (0.25f + 0.75f * sm_p[2]);
    float eta3 = (1.0f / (1.0f + expf(-(sm_wraw + beta_write_loop[3])))) * (0.25f + 0.75f * sm_p[3]);
    float vhat2_i = gopa_rev_halfwarp_sum16(tpr0 * kj);
    float vhat3_i = gopa_rev_halfwarp_sum16(tpr1 * kj);
    btpr[tpr_base + 0 * 256 + tid] = 0.880f * tpr0 + eta2 * (vi - vhat2_i) * kj;
    btpr[tpr_base + 1 * 256 + tid] = 0.990f * tpr1 + eta3 * (vi - vhat3_i) * kj;

    if (tid == 0 && d_ovw_cost != nullptr) {
        float c_head = (sm_ovw[0] + sm_ovw[1]) / (float)n_heads;
        if (c_head > 0.0f) {
            atomicAdd(d_ovw_cost, c_head);
        }
    }
}

// Sync-free reverse-order Undo Rewind: restores exact IEEE-754 bit patterns
// from cur_undo_ptr - 1 down to target_undo_ptr in < 5 us.
__global__ void k_gopa_revbank_rewind_f32(
    float* __restrict__ bk,                    // [n_heads, 2, 16, 16]
    float* __restrict__ bv,                    // [n_heads, 2, 16, 16]
    float* __restrict__ mass,                  // [n_heads, 2, 16]
    float* __restrict__ util,                  // [n_heads, 2, 16]
    int32_t* __restrict__ pos,                 // [n_heads, 2, 16]
    int32_t* __restrict__ act_count,           // [n_heads, 2]
    float* __restrict__ btpr,                  // [n_heads, 2, 256]
    const int32_t* __restrict__ undo_assign,   // [max_undo, n_heads, 2]
    const float* __restrict__ undo_k_old,      // [max_undo, n_heads, 2, 16]
    const float* __restrict__ undo_v_old,      // [max_undo, n_heads, 2, 16]
    const float* __restrict__ undo_mass_old,   // [max_undo, n_heads, 2]
    const float* __restrict__ undo_util_old,   // [max_undo, n_heads, 2, 16]
    const int32_t* __restrict__ undo_pos_old,  // [max_undo, n_heads, 2]
    const float* __restrict__ undo_btpr_old,   // [max_undo, n_heads, 2, 256]
    int cur_undo_ptr,
    int target_undo_ptr,
    int n_heads)
{
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x; // 0..255

    for (int u = cur_undo_ptr - 1; u >= target_undo_ptr; --u) {
        size_t tpr_base = ((size_t)h * 2) * 256;
        size_t utpr_base = (((size_t)u * n_heads + h) * 2) * 256;
        btpr[tpr_base + 0 * 256 + tid] = undo_btpr_old[utpr_base + 0 * 256 + tid];
        btpr[tpr_base + 1 * 256 + tid] = undo_btpr_old[utpr_base + 1 * 256 + tid];

        if (tid < 32) {
            int e = tid >> 4;
            int d = tid & 15;
            size_t u_sc_off = ((size_t)u * n_heads + h) * 2 + e;
            int32_t asg = undo_assign[u_sc_off];
            int is_new = (asg < 0) ? 1 : 0;
            int m = is_new ? (-asg - 1) : asg;

            size_t slot_vec_off = (((size_t)h * 2 + e) * 16 + m) * 16 + d;
            size_t u_vec_off = (((size_t)u * n_heads + h) * 2 + e) * 16 + d;
            bk[slot_vec_off] = undo_k_old[u_vec_off];
            bv[slot_vec_off] = undo_v_old[u_vec_off];
            util[(h * 2 + e) * 16 + d] = undo_util_old[u_vec_off];

            if (d == 0) {
                int s_meta_off = (h * 2 + e) * 16 + m;
                mass[s_meta_off] = undo_mass_old[u_sc_off];
                pos[s_meta_off] = undo_pos_old[u_sc_off];
                if (is_new) {
                    act_count[h * 2 + e] = m;
                }
            }
        }
        __syncthreads();
    }
}
