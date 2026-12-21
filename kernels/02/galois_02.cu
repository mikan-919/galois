// kernels/02/galois_02.cu — Galois-02 CUDA C++ Dispatcher
//   - 3-Tier Variable-Rate Slot Pack & Causal Parent Broadcast
//   - Full-Rank 256-Way (16x16) Nibble Peeler + RFC-3629 UTF-8 DFA Mask
//   - Delayed (`m' <= M - 2`) O(1) 128-Slot U-MES-KV Copy Bridge
//   - Shared-Bank Read/Write 4-Expert Looped Memory MoE + Coarse 1+14 Top-2 MoE FFN + JointSparseEngram
//   - Zero-Sync Pool-Backed Ragged Pad/Unpad/Shift, Device Embeddings & Tier-3 Reductions

#include "02/galois_02/tier_pack_nibble.cuh"
#include "02/galois_02/tier2_delayed_umes.cuh"
#include "02/galois_02/looped_moe4_rw.cuh"
#include "02/galois_02/chinchilla_break.cuh"
#include "02/galois_02/topk_moe_ffn.cuh"

extern int g_use_fast_gemm;

extern "C" {
void* galois_cuda_malloc(size_t bytes);
void  galois_cuda_free(void* ptr);
void  galois_cuda_h2d(void* dst, const void* src, size_t bytes);
}

static constexpr int G02_MAX_CORE_BLKS = 16;
static double* g_g02_nll_dev = nullptr;
static float*  g_g02_util5_dev = nullptr;

static inline double* get_g02_nll_dev() {
    if (g_g02_nll_dev == nullptr) {
        g_g02_nll_dev = static_cast<double*>(galois_cuda_malloc(sizeof(double)));
    }
    return g_g02_nll_dev;
}

static inline float* get_g02_util5_dev() {
    if (g_g02_util5_dev == nullptr) {
        g_g02_util5_dev = static_cast<float*>(galois_cuda_malloc(G02_MAX_CORE_BLKS * 5 * sizeof(float)));
    }
    return g_g02_util5_dev;
}

extern "C" {

void* galois02_cuda_upload_raw(const void* host_src, size_t n_bytes) {
    size_t alloc_b = (n_bytes > 262144) ? n_bytes : 262144;
    void* dev_ptr = galois_cuda_malloc(alloc_b);
    if (n_bytes > 0 && host_src != nullptr) {
        galois_cuda_h2d(dev_ptr, host_src, n_bytes);
    } else {
        cudaMemsetAsync(dev_ptr, 0, alloc_b, 0);
    }
    return dev_ptr;
}

void galois02_cuda_free_raw(void* dev_ptr) {
    if (dev_ptr != nullptr) {
        galois_cuda_free(dev_ptr);
    }
}

void galois02_cuda_slot_pack_fwd_f32(
    const float* x_child,
    const int32_t* d_child_to_parent,
    const int32_t* d_child_slot,
    float* y_parent,
    int n_child,
    int n_parent,
    int k_max,
    int d_in)
{
    size_t out_elems = (size_t)n_parent * k_max * d_in;
    if (out_elems > 0) {
        cudaMemsetAsync(y_parent, 0, out_elems * sizeof(float), 0);
    }
    int total = n_child * d_in;
    if (total > 0) {
        k_g02_slot_pack_fwd_f32<<<(total + 255) / 256, 256>>>(
            x_child, d_child_to_parent, d_child_slot, y_parent, n_child, k_max, d_in
        );
    }
}

void galois02_cuda_slot_pack_bwd_f32(
    const float* dy_parent,
    const int32_t* d_child_to_parent,
    const int32_t* d_child_slot,
    float* dx_child,
    int n_child,
    int k_max,
    int d_in)
{
    int total = n_child * d_in;
    if (total > 0) {
        k_g02_slot_pack_bwd_f32<<<(total + 255) / 256, 256>>>(
            dy_parent, d_child_to_parent, d_child_slot, dx_child, n_child, k_max, d_in
        );
    }
}

void galois02_cuda_parent_bcast_add_fwd_f32(
    const float* u_parent,
    const float* slot_emb,
    const float* x_prev,
    const int32_t* d_child_to_parent,
    const int32_t* d_child_slot,
    float* out,
    int n_child,
    int k_max,
    int dim)
{
    int total = n_child * dim;
    if (total > 0) {
        k_g02_parent_bcast_add_fwd_f32<<<(total + 255) / 256, 256>>>(
            u_parent, slot_emb, x_prev, d_child_to_parent, d_child_slot, out, n_child, k_max, dim
        );
    }
}

void galois02_cuda_parent_bcast_add_bwd_f32(
    const float* dout,
    const int32_t* d_child_to_parent,
    const int32_t* d_child_slot,
    float* du_parent,
    float* dslot_emb,
    float* dx_prev,
    int n_child,
    int n_parent,
    int k_max,
    int dim)
{
    if (n_parent > 0 && dim > 0) {
        cudaMemsetAsync(du_parent, 0, (size_t)n_parent * dim * sizeof(float), 0);
    }
    int total = n_child * dim;
    if (total > 0) {
        k_g02_parent_bcast_add_bwd_f32<<<(total + 255) / 256, 256>>>(
            dout, d_child_to_parent, d_child_slot, du_parent, dslot_emb, dx_prev, n_child, k_max, dim
        );
    }
}

double galois02_cuda_nibble_dfa_ce_fwd_bwd_f32(
    const float* s_byte,
    const uint8_t* d_targets,
    const uint8_t* d_dfa_states,
    const float* w_hi,
    const float* w_lo,
    float dfa_penalty,
    float grad_scale,
    int compute_grad,
    int defer_nll_read,
    float* ds_byte,
    float* dw_hi,
    float* dw_lo,
    int n_bytes,
    int d1)
{
    if (n_bytes <= 0) return 0.0;
    double* d_nll = get_g02_nll_dev();
    cudaMemsetAsync(d_nll, 0, sizeof(double), 0);

    int threads = 256; // 8 warps/block
    int blocks = (n_bytes + 7) / 8;
    k_g02_nibble_dfa_ce_fwd_bwd_f32<<<blocks, threads>>>(
        s_byte, d_targets, d_dfa_states, w_hi, w_lo,
        dfa_penalty, grad_scale, compute_grad,
        ds_byte, dw_hi, dw_lo, d_nll,
        n_bytes, d1
    );

    if (defer_nll_read != 0) {
        return 0.0;
    }
    double h_nll = 0.0;
    cudaMemcpy(&h_nll, d_nll, sizeof(double), cudaMemcpyDeviceToHost);
    return h_nll;
}

double galois02_cuda_read_last_nll() {
    double* d_nll = get_g02_nll_dev();
    double h_nll = 0.0;
    cudaMemcpy(&h_nll, d_nll, sizeof(double), cudaMemcpyDeviceToHost);
    return h_nll;
}

void galois02_cuda_nibble_dfa_logprobs256_f32(
    const float* s_byte,
    const uint8_t* d_dfa_states,
    const float* w_hi,
    const float* w_lo,
    float dfa_penalty,
    float* out_logp256,
    int n_bytes,
    int d1)
{
    if (n_bytes <= 0) return;
    int threads = 256;
    int blocks = (n_bytes + 7) / 8;
    k_g02_nibble_dfa_logprobs256_f32<<<blocks, threads>>>(
        s_byte, d_dfa_states, w_hi, w_lo, dfa_penalty, out_logp256, n_bytes, d1
    );
}

void galois02_cuda_pad_ragged_f32(
    const float* flat,
    const int32_t* d_seq_offs,
    float* padded,
    int bsz,
    int max_len,
    int dim)
{
    int total = bsz * max_len * dim;
    if (total <= 0) return;
    k_g02_pad_ragged_f32<<<(total + 255) / 256, 256>>>(flat, d_seq_offs, padded, bsz, max_len, dim);
}

void galois02_cuda_unpad_ragged_f32(
    const float* padded,
    const int32_t* d_seq_offs,
    float* flat,
    int bsz,
    int max_len,
    int dim)
{
    int total = bsz * max_len * dim;
    if (total <= 0) return;
    k_g02_unpad_ragged_f32<<<(total + 255) / 256, 256>>>(padded, d_seq_offs, flat, bsz, max_len, dim);
}

void galois02_cuda_shift_right_per_seq_f32(
    const float* flat,
    const float* bos_vec,
    const int32_t* d_seq_offs,
    float* out,
    int bsz,
    int max_len,
    int dim)
{
    int total = bsz * max_len * dim;
    if (total <= 0) return;
    k_g02_shift_right_per_seq_f32<<<(total + 255) / 256, 256>>>(
        flat, bos_vec, d_seq_offs, out, bsz, max_len, dim
    );
}

void galois02_cuda_shift_right_per_seq_bwd_f32(
    const float* dout,
    float* dbos_vec,
    const int32_t* d_seq_offs,
    float* dx,
    int bsz,
    int max_len,
    int dim)
{
    int total = bsz * max_len * dim;
    if (total > 0) {
        k_g02_shift_right_per_seq_bwd_dx_f32<<<(total + 255) / 256, 256>>>(
            dout, d_seq_offs, dx, bsz, max_len, dim
        );
    }
    if (dim > 0 && bsz > 0) {
        k_g02_shift_right_per_seq_bwd_dbos_f32<<<(dim + 255) / 256, 256>>>(
            dout, d_seq_offs, dbos_vec, bsz, dim
        );
    }
}

void galois02_cuda_embed_u8_fwd_f32(
    const float* table,
    const uint8_t* d_tok_u8,
    float* out,
    int n,
    int dim)
{
    int total = n * dim;
    if (total <= 0) return;
    k_g02_embed_u8_fwd_f32<<<(total + 255) / 256, 256>>>(table, d_tok_u8, out, n, dim);
}

void galois02_cuda_embed_u8_bwd_f32(
    const float* dout,
    const uint8_t* d_tok_u8,
    float* dtable,
    int n,
    int dim)
{
    int total = n * dim;
    if (total <= 0) return;
    k_g02_embed_u8_bwd_f32<<<(total + 255) / 256, 256>>>(dout, d_tok_u8, dtable, n, dim);
}

void galois02_cuda_prefix3_embed_fwd_f32(
    const float* t0,
    const float* t1,
    const float* t2,
    const uint16_t* d_p012_u16,
    float* out_sum,
    int n,
    int dim)
{
    int total = n * dim;
    if (total <= 0) return;
    k_g02_prefix3_embed_fwd_f32<<<(total + 255) / 256, 256>>>(t0, t1, t2, d_p012_u16, out_sum, n, dim);
}

void galois02_cuda_prefix3_embed_bwd_f32(
    const float* dout,
    const uint16_t* d_p012_u16,
    float* dt0,
    float* dt1,
    float* dt2,
    int n,
    int dim)
{
    int total = n * dim;
    if (total <= 0) return;
    k_g02_prefix3_embed_bwd_f32<<<(total + 255) / 256, 256>>>(dout, d_p012_u16, dt0, dt1, dt2, n, dim);
}

void galois02_cuda_engram4_fwd_f32(
    const float* t0,
    const float* t1,
    const float* t2,
    const float* t3,
    const uint8_t* d_targets_u8,
    const int32_t* d_seq_byte_offs,
    float* out_cat,
    int bsz,
    int n_bytes,
    int slots,
    int hd_eng)
{
    int total = n_bytes * 4 * hd_eng;
    if (total <= 0) return;
    k_g02_engram4_fwd_f32<<<(total + 255) / 256, 256>>>(
        t0, t1, t2, t3, d_targets_u8, d_seq_byte_offs, out_cat, bsz, n_bytes, slots, hd_eng
    );
}

void galois02_cuda_engram4_bwd_f32(
    const float* dout_cat,
    const uint8_t* d_targets_u8,
    const int32_t* d_seq_byte_offs,
    float* dt0,
    float* dt1,
    float* dt2,
    float* dt3,
    int bsz,
    int n_bytes,
    int slots,
    int hd_eng)
{
    int total = n_bytes * 4 * hd_eng;
    if (total <= 0) return;
    k_g02_engram4_bwd_f32<<<(total + 255) / 256, 256>>>(
        dout_cat, d_targets_u8, d_seq_byte_offs, dt0, dt1, dt2, dt3, bsz, n_bytes, slots, hd_eng
    );
}

void galois02_cuda_word_dropout_scale_f32(
    const float* x,
    const int32_t* d_byte_to_word,
    float* y,
    uint64_t drop_seed,
    float p_drop,
    int n_bytes,
    int dim)
{
    int total = n_bytes * dim;
    if (total <= 0) return;
    k_g02_word_dropout_scale_f32<<<(total + 255) / 256, 256>>>(
        x, d_byte_to_word, y, drop_seed, p_drop, n_bytes, dim
    );
}

void galois02_cuda_add_row_slice_f32(
    const float* x,
    const float* vec_base,
    int slice_idx,
    float* out,
    int rows,
    int dim)
{
    int total = rows * dim;
    if (total <= 0) return;
    k_g02_add_row_slice_f32<<<(total + 255) / 256, 256>>>(x, vec_base, slice_idx, out, rows, dim);
}

void galois02_cuda_reduce_rows_to_slice_f32(
    const float* dy,
    float* dvec_base,
    int slice_idx,
    int rows,
    int dim)
{
    if (rows <= 0 || dim <= 0) return;
    int blocks = (dim + 7) / 8; // 8 warps (256 threads) per block
    k_g02_reduce_rows_to_slice_f32<<<blocks, 256>>>(dy, dvec_base, slice_idx, rows, dim);
}

void galois02_cuda_gated_lerp_fwd_f32(
    const float* h_before,
    const float* h_core,
    const float* d_alpha_all,
    int loop_idx,
    float* h_out,
    int total)
{
    if (total <= 0) return;
    k_g02_gated_lerp_fwd_f32<<<(total + 255) / 256, 256>>>(
        h_before, h_core, d_alpha_all, loop_idx, h_out, total
    );
}

void galois02_cuda_gated_lerp_bwd_f32(
    const float* dh_out,
    const float* h_before,
    const float* h_core,
    const float* d_alpha_all,
    float* d_dalpha_all,
    int loop_idx,
    float* dh_bypass,
    float* dh_core_in,
    int total)
{
    if (total <= 0) return;
    k_g02_gated_lerp_bwd_f32<<<(total + 255) / 256, 256>>>(
        dh_out, h_before, h_core, d_alpha_all, d_dalpha_all, loop_idx, dh_bypass, dh_core_in, total
    );
}

void galois02_cuda_zero_expert_util() {
    float* d_u = get_g02_util5_dev();
    cudaMemsetAsync(d_u, 0, G02_MAX_CORE_BLKS * 5 * sizeof(float), 0);
}

void galois02_cuda_accum_expert_probs4_f32(
    const float* probs4,
    const int32_t* d_seq_macro_offs,
    int block_idx,
    int bsz,
    int m_max)
{
    if (bsz <= 0 || m_max <= 0) return;
    int b_idx = (block_idx >= 0 && block_idx < G02_MAX_CORE_BLKS) ? block_idx : 0;
    float* d_u = get_g02_util5_dev() + b_idx * 5;
    k_g02_accum_expert_probs4_f32<<<1, 256>>>(probs4, d_seq_macro_offs, d_u, bsz, m_max);
}

void galois02_cuda_read_expert_util_blocks(float* host_mean4, float* host_per_blk4, int n_blocks) {
    int nb = (n_blocks > 0 && n_blocks <= G02_MAX_CORE_BLKS) ? n_blocks : 1;
    float* d_u = get_g02_util5_dev();
    float h_u[G02_MAX_CORE_BLKS * 5];
    cudaMemcpy(h_u, d_u, (size_t)nb * 5 * sizeof(float), cudaMemcpyDeviceToHost);

    double tot_e[4] = {0.0, 0.0, 0.0, 0.0};
    double tot_c = 0.0;
    for (int b = 0; b < nb; ++b) {
        const float* row = h_u + b * 5;
        float c = row[4];
        if (host_per_blk4 != nullptr) {
            float* dst = host_per_blk4 + b * 4;
            if (c > 0.0f) {
                float inv = 1.0f / c;
                dst[0] = row[0] * inv;
                dst[1] = row[1] * inv;
                dst[2] = row[2] * inv;
                dst[3] = row[3] * inv;
            } else {
                dst[0] = 0.25f; dst[1] = 0.25f; dst[2] = 0.25f; dst[3] = 0.25f;
            }
        }
        tot_e[0] += row[0];
        tot_e[1] += row[1];
        tot_e[2] += row[2];
        tot_e[3] += row[3];
        tot_c += c;
    }
    if (tot_c > 0.0) {
        double inv = 1.0 / tot_c;
        host_mean4[0] = (float)(tot_e[0] * inv);
        host_mean4[1] = (float)(tot_e[1] * inv);
        host_mean4[2] = (float)(tot_e[2] * inv);
        host_mean4[3] = (float)(tot_e[3] * inv);
    } else {
        host_mean4[0] = 0.25f; host_mean4[1] = 0.25f; host_mean4[2] = 0.25f; host_mean4[3] = 0.25f;
    }
}

void galois02_cuda_tanh_cap_fwd_f32(const float* x, float* out, float cap, int total) {
    if (total <= 0) return;
    k_g02_tanh_cap_fwd_f32<<<(total + 255) / 256, 256>>>(x, out, cap, 1.0f / cap, total);
}

void galois02_cuda_tanh_cap_bwd_f32(const float* x, const float* dout, float* dx, float cap, int total) {
    if (total <= 0) return;
    k_g02_tanh_cap_bwd_f32<<<(total + 255) / 256, 256>>>(x, dout, dx, 1.0f / cap, total);
}

void galois02_cuda_delayed_umes_fwd_f32(
    const float* q_read,
    const float* k_write,
    const float* v_write,
    const float* beta_raw,
    const float* slot_proto,
    const float* init_k,
    const float* init_v,
    int init_per_seq,
    const int32_t* d_seq_word_offs,
    const int32_t* d_word_macro_id,
    const int32_t* d_seq_macro_offs,
    const int32_t* d_macro_word_offs,
    float* y_copy,
    float* hist_k,
    float* hist_v,
    float* final_k,
    float* final_v,
    int n_seq,
    int n_words)
{
    if (n_seq <= 0 || n_words <= 0) return;
    int total_warps = n_seq * G02_UMES_HEADS;
    int threads = 128; // 4 warps/block
    int blocks = (total_warps + 3) / 4;
    k_g02_delayed_umes_fwd_f32<<<blocks, threads>>>(
        q_read, k_write, v_write, beta_raw, slot_proto, init_k, init_v, init_per_seq,
        d_seq_word_offs, d_word_macro_id, d_seq_macro_offs, d_macro_word_offs,
        y_copy, hist_k, hist_v, final_k, final_v, 0, n_seq
    );
}

void galois02_cuda_delayed_umes_bwd_f32(
    const float* q_read,
    const float* k_write,
    const float* v_write,
    const float* beta_raw,
    const float* slot_proto,
    const float* hist_k,
    const float* hist_v,
    const float* dy_copy,
    const int32_t* d_seq_macro_offs,
    const int32_t* d_macro_word_offs,
    float* dq_read,
    float* dk_write,
    float* dv_write,
    float* dbeta_raw,
    float* dslot_proto,
    float* dinit_k,
    float* dinit_v,
    int n_seq,
    int n_words)
{
    if (n_seq <= 0 || n_words <= 0) return;
    cudaMemsetAsync(dq_read, 0, (size_t)n_words * 64 * sizeof(float), 0);
    cudaMemsetAsync(dk_write, 0, (size_t)n_words * 64 * sizeof(float), 0);
    cudaMemsetAsync(dv_write, 0, (size_t)n_words * 64 * sizeof(float), 0);
    cudaMemsetAsync(dbeta_raw, 0, (size_t)n_words * 4 * sizeof(float), 0);

    int total_warps = n_seq * G02_UMES_HEADS;
    int threads = 128;
    int blocks = (total_warps + 3) / 4;
    k_g02_delayed_umes_bwd_f32<<<blocks, threads>>>(
        q_read, k_write, v_write, beta_raw, slot_proto, hist_k, hist_v, dy_copy,
        d_seq_macro_offs, d_macro_word_offs,
        dq_read, dk_write, dv_write, dbeta_raw, dslot_proto, dinit_k, dinit_v,
        n_seq
    );
}

void galois02_cuda_looped_moe4_rw_fwd_f32(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* theta_qaks,
    const float* router_logits,
    const float* write_raw,
    const float* beta_write_loop,
    const float* prev_step_bank,
    const float* init_stream_bank,
    const float* d_lambda_raw,
    const int32_t* d_seq_offs,
    float* y_out,
    float* probs4_out,
    float* bank_out,
    float* final_stream_bank,
    int batch,
    int seq_len,
    int n_heads)
{
    int bh = batch * n_heads;
    if (bh <= 0 || seq_len <= 0) return;
    if (g_use_fast_gemm) {
        k_g02_looped_moe4_rw_fwd_8warp_bf16<<<bh, 256>>>(
            q_in, k_in, v_in, theta_qaks, router_logits, write_raw, beta_write_loop,
            prev_step_bank, init_stream_bank, d_lambda_raw, d_seq_offs,
            y_out, probs4_out, bank_out, final_stream_bank,
            batch, seq_len, n_heads
        );
    } else {
        if (d_seq_offs != nullptr) {
            cudaMemsetAsync(y_out, 0, (size_t)bh * seq_len * 16 * sizeof(float), 0);
            if (probs4_out != nullptr) {
                cudaMemsetAsync(probs4_out, 0, (size_t)batch * seq_len * 4 * sizeof(float), 0);
            }
        }
        k_g02_looped_moe4_rw_fwd_impl<false><<<bh, 256>>>(
            q_in, k_in, v_in, theta_qaks, router_logits, write_raw, beta_write_loop,
            prev_step_bank, init_stream_bank, d_lambda_raw, d_seq_offs,
            y_out, probs4_out, bank_out, final_stream_bank,
            batch, seq_len, n_heads
        );
    }
}

void galois02_cuda_looped_moe4_rw_bwd_f32(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* theta_qaks,
    const float* probs4,
    const float* write_raw,
    const float* beta_write_loop,
    const float* prev_step_bank,
    const float* init_stream_bank,
    const float* bank_out,
    const float* dy_out,
    const float* dbank_ext,
    const float* d_lambda_raw,
    const int32_t* d_seq_offs,
    float* dq_in,
    float* dk_in,
    float* dv_in,
    float* dtheta_qaks,
    float* drouter_logits,
    float* dwrite_raw,
    float* dbeta_write_loop,
    float* dprev_step_bank,
    float* dlambda_raw,
    int batch,
    int seq_len,
    int n_heads)
{
    int bh = batch * n_heads;
    if (bh <= 0 || seq_len <= 0) return;
    cudaMemsetAsync(drouter_logits, 0, (size_t)batch * seq_len * 4 * sizeof(float), 0);
    if (g_use_fast_gemm) {
        k_g02_looped_moe4_rw_bwd_8warp_bf16<<<bh, 256>>>(
            q_in, k_in, v_in, theta_qaks, probs4, write_raw, beta_write_loop,
            prev_step_bank, init_stream_bank, bank_out, dy_out, dbank_ext, d_lambda_raw, d_seq_offs,
            dq_in, dk_in, dv_in, dtheta_qaks, drouter_logits, dwrite_raw,
            dbeta_write_loop, dprev_step_bank, dlambda_raw,
            batch, seq_len, n_heads
        );
    } else {
        if (d_seq_offs != nullptr) {
            size_t vec_bytes = (size_t)bh * seq_len * 16 * sizeof(float);
            cudaMemsetAsync(dq_in, 0, vec_bytes, 0);
            cudaMemsetAsync(dk_in, 0, vec_bytes, 0);
            cudaMemsetAsync(dv_in, 0, vec_bytes, 0);
            cudaMemsetAsync(dwrite_raw, 0, (size_t)bh * seq_len * sizeof(float), 0);
        }
        k_g02_looped_moe4_rw_bwd_impl<false><<<bh, 256>>>(
            q_in, k_in, v_in, theta_qaks, probs4, write_raw, beta_write_loop,
            prev_step_bank, init_stream_bank, bank_out, dy_out, dbank_ext, d_lambda_raw, d_seq_offs,
            dq_in, dk_in, dv_in, dtheta_qaks, drouter_logits, dwrite_raw,
            dbeta_write_loop, dprev_step_bank, dlambda_raw,
            batch, seq_len, n_heads
        );
    }
}

// =============================================================================
// Chinchilla-Breaker Dispatchers (`Sparse O(1) Engram` + `Context Gate` + `Rho-1`)
// =============================================================================

void* galois02_cuda_sparse_table_alloc(
    int slots_per_head,
    int d_eng,
    float init_std,
    uint64_t seed)
{
    G02SparseTableDev* t = new G02SparseTableDev();
    t->slots_per_head = slots_per_head;
    t->d_eng = d_eng;
    t->total_rows = 4 * slots_per_head;
    size_t n_elems = (size_t)t->total_rows * (size_t)d_eng;
    size_t f_bytes = n_elems * sizeof(float);
    size_t r_bytes = (size_t)t->total_rows * sizeof(uint32_t);

    cudaMalloc((void**)&t->w, f_bytes);
    cudaMalloc((void**)&t->g, f_bytes);
    cudaMalloc((void**)&t->m, f_bytes);
    cudaMalloc((void**)&t->v, f_bytes);
    cudaMalloc((void**)&t->step_stamp, r_bytes);
    cudaMalloc((void**)&t->upd_count, r_bytes);

    if (n_elems > 0) {
        size_t blocks = (n_elems + 255) / 256;
        k_g02_cb_philox_randn_f32<<<(unsigned int)blocks, 256>>>(t->w, n_elems, init_std, seed);
    }
    cudaMemsetAsync(t->g, 0, f_bytes, 0);
    cudaMemsetAsync(t->m, 0, f_bytes, 0);
    cudaMemsetAsync(t->v, 0, f_bytes, 0);
    cudaMemsetAsync(t->step_stamp, 0, r_bytes, 0);
    cudaMemsetAsync(t->upd_count, 0, r_bytes, 0);
    return (void*)t;
}

void galois02_cuda_sparse_table_free(void* handle) {
    if (handle == nullptr) return;
    G02SparseTableDev* t = static_cast<G02SparseTableDev*>(handle);
    if (t->w) cudaFree(t->w);
    if (t->g) cudaFree(t->g);
    if (t->m) cudaFree(t->m);
    if (t->v) cudaFree(t->v);
    if (t->step_stamp) cudaFree(t->step_stamp);
    if (t->upd_count) cudaFree(t->upd_count);
    delete t;
}

void galois02_cuda_sparse_table_zero_grad(void* handle) {
    if (handle == nullptr) return;
    G02SparseTableDev* t = static_cast<G02SparseTableDev*>(handle);
    size_t f_bytes = (size_t)t->total_rows * (size_t)t->d_eng * sizeof(float);
    cudaMemsetAsync(t->g, 0, f_bytes, 0);
}

float galois02_cuda_sparse_table_get_w(const void* handle, int row, int d) {
    const G02SparseTableDev* t = static_cast<const G02SparseTableDev*>(handle);
    float val = 0.0f;
    size_t off = (size_t)row * (size_t)t->d_eng + (size_t)d;
    cudaMemcpy(&val, t->w + off, sizeof(float), cudaMemcpyDeviceToHost);
    return val;
}

void galois02_cuda_sparse_table_set_w(void* handle, int row, int d, float val) {
    G02SparseTableDev* t = static_cast<G02SparseTableDev*>(handle);
    size_t off = (size_t)row * (size_t)t->d_eng + (size_t)d;
    cudaMemcpy(t->w + off, &val, sizeof(float), cudaMemcpyHostToDevice);
}

float galois02_cuda_sparse_table_get_g(const void* handle, int row, int d) {
    const G02SparseTableDev* t = static_cast<const G02SparseTableDev*>(handle);
    float val = 0.0f;
    size_t off = (size_t)row * (size_t)t->d_eng + (size_t)d;
    cudaMemcpy(&val, t->g + off, sizeof(float), cudaMemcpyDeviceToHost);
    return val;
}

void galois02_cuda_sparse_table_dump_state(
    const void* handle,
    float* w_out,
    float* m_out,
    float* v_out,
    uint32_t* upd_out)
{
    if (handle == nullptr) return;
    const G02SparseTableDev* t = static_cast<const G02SparseTableDev*>(handle);
    size_t f_bytes = (size_t)t->total_rows * (size_t)t->d_eng * sizeof(float);
    size_t r_bytes = (size_t)t->total_rows * sizeof(uint32_t);
    cudaDeviceSynchronize();
    cudaMemcpy(w_out, t->w, f_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(m_out, t->m, f_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(v_out, t->v, f_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(upd_out, t->upd_count, r_bytes, cudaMemcpyDeviceToHost);
}

void galois02_cuda_sparse_table_load_state(
    void* handle,
    const float* w_in,
    const float* m_in,
    const float* v_in,
    const uint32_t* upd_in)
{
    if (handle == nullptr) return;
    G02SparseTableDev* t = static_cast<G02SparseTableDev*>(handle);
    size_t f_bytes = (size_t)t->total_rows * (size_t)t->d_eng * sizeof(float);
    size_t r_bytes = (size_t)t->total_rows * sizeof(uint32_t);
    cudaMemcpy(t->w, w_in, f_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(t->m, m_in, f_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(t->v, v_in, f_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(t->upd_count, upd_in, r_bytes, cudaMemcpyHostToDevice);
    cudaMemsetAsync(t->g, 0, f_bytes, 0);
    cudaMemsetAsync(t->step_stamp, 0, r_bytes, 0);
    cudaDeviceSynchronize();
}

void galois02_cuda_word_engram4_fwd_f32(
    const void* handle,
    const uint64_t* d_w_hash,
    const int32_t* d_seq_woff,
    float* out_cat,
    int32_t* d_active_rows,
    int bsz,
    int nw,
    int mode_shifted)
{
    if (handle == nullptr || nw <= 0) return;
    const G02SparseTableDev* t = static_cast<const G02SparseTableDev*>(handle);
    int total = nw * 4 * t->d_eng;
    k_g02_cb_word_engram4_fwd_f32<<<(total + 255) / 256, 256>>>(
        t->w, d_w_hash, d_seq_woff, out_cat, d_active_rows,
        bsz, nw, t->slots_per_head, t->d_eng, mode_shifted
    );
}

void galois02_cuda_byte_engram4_long_fwd_f32(
    const void* handle,
    const uint8_t* d_targets,
    const int32_t* d_seq_boff,
    float* out_cat,
    int32_t* d_active_rows,
    int bsz,
    int nb)
{
    if (handle == nullptr || nb <= 0) return;
    const G02SparseTableDev* t = static_cast<const G02SparseTableDev*>(handle);
    int total = nb * 4 * t->d_eng;
    k_g02_cb_byte_engram4_long_fwd_f32<<<(total + 255) / 256, 256>>>(
        t->w, d_targets, d_seq_boff, out_cat, d_active_rows,
        bsz, nb, t->slots_per_head, t->d_eng
    );
}

void galois02_cuda_engram4_saved_bwd_f32(
    void* handle,
    const float* dout_cat,
    const int32_t* d_active_rows,
    int n_items)
{
    if (handle == nullptr || n_items <= 0) return;
    G02SparseTableDev* t = static_cast<G02SparseTableDev*>(handle);
    int total = n_items * 4 * t->d_eng;
    k_g02_cb_engram4_saved_bwd_f32<<<(total + 255) / 256, 256>>>(
        dout_cat, d_active_rows, t->g, n_items, t->d_eng
    );
}

void galois02_cuda_sparse_adamw_step_f32(
    void* handle,
    const int32_t* d_active_rows,
    int n_refs,
    uint32_t cur_step,
    float lr,
    float wd,
    float beta1,
    float beta2,
    float max_row_rms)
{
    if (handle == nullptr || n_refs <= 0) return;
    G02SparseTableDev* t = static_cast<G02SparseTableDev*>(handle);
    int blocks = (n_refs + 7) / 8; // 8 warps (256 threads) per CTA
    k_g02_cb_sparse_adamw_step_f32<<<blocks, 256>>>(
        t->w, t->g, t->m, t->v, t->step_stamp, t->upd_count,
        d_active_rows, n_refs, t->total_rows, t->d_eng,
        cur_step, lr, wd, beta1, beta2, max_row_rms
    );
}

void galois02_cuda_ctx_dot_gate_fwd_f32(
    const float* h_norm,
    const float* k_proj,
    const float* v_proj,
    const float* d_b_gate,
    const int32_t* d_parent,
    float* y_out,
    float* alpha_out,
    int n_items,
    int dim)
{
    if (n_items <= 0 || dim <= 0) return;
    float inv_sqrt = 1.0f / sqrtf((float)dim);
    int blocks = (n_items + 7) / 8;
    k_g02_cb_ctx_dot_gate_fwd_f32<<<blocks, 256>>>(
        h_norm, k_proj, v_proj, d_b_gate, d_parent, y_out, alpha_out, inv_sqrt, n_items, dim
    );
}

void galois02_cuda_ctx_dot_gate_bwd_f32(
    const float* dy_out,
    const float* h_norm,
    const float* k_proj,
    const float* v_proj,
    const float* alpha_saved,
    const int32_t* d_parent,
    float* dh_norm,
    float* dk_proj,
    float* dv_proj,
    float* d_db_gate,
    int n_ctx,
    int n_items,
    int dim)
{
    if (n_items <= 0 || dim <= 0) return;
    if (d_parent != nullptr && n_ctx > 0) {
        cudaMemsetAsync(dh_norm, 0, (size_t)n_ctx * (size_t)dim * sizeof(float), 0);
    }
    float inv_sqrt = 1.0f / sqrtf((float)dim);
    int blocks = (n_items + 7) / 8;
    k_g02_cb_ctx_dot_gate_bwd_f32<<<blocks, 256>>>(
        dy_out, h_norm, k_proj, v_proj, alpha_saved, d_parent,
        dh_norm, dk_proj, dv_proj, d_db_gate, inv_sqrt, n_items, dim
    );
}

void galois02_cuda_nibble_per_byte_nll_u8(
    const float* s_byte,
    const uint8_t* d_targets,
    const uint8_t* d_dfa_states,
    const float* w_hi,
    const float* w_lo,
    float dfa_penalty,
    uint8_t* host_out_u8,
    int n_bytes,
    int d1)
{
    if (n_bytes <= 0) return;
    uint8_t* d_u8 = static_cast<uint8_t*>(galois_cuda_malloc((size_t)n_bytes));
    int blocks = (n_bytes + 7) / 8;
    k_g02_cb_nibble_per_byte_nll_f32<<<blocks, 256>>>(
        s_byte, d_targets, d_dfa_states, w_hi, w_lo, dfa_penalty,
        nullptr, d_u8, n_bytes, d1
    );
    cudaMemcpy(host_out_u8, d_u8, (size_t)n_bytes, cudaMemcpyDeviceToHost);
    galois_cuda_free(d_u8);
}

double galois02_cuda_nibble_dfa_rho1_ce_fwd_bwd_f32(
    const float* s_byte,
    const uint8_t* d_targets,
    const uint8_t* d_dfa_states,
    const float* w_hi,
    const float* w_lo,
    const uint8_t* d_ref_nll_u8,
    const int32_t* d_seq_boff,
    const int32_t* d_seq_woff,
    const int32_t* d_byte_to_w,
    float dfa_penalty,
    float keep_frac,
    float w_floor,
    int bsz,
    int compute_grad,
    int defer_nll_read,
    float* ds_byte,
    float* dw_hi,
    float* dw_lo,
    float* out_weights_opt,
    int n_bytes,
    int d1)
{
    if (n_bytes <= 0) return 0.0;
    float* d_stu_nll = static_cast<float*>(galois_cuda_malloc((size_t)n_bytes * sizeof(float)));
    float* d_weights = (out_weights_opt != nullptr)
        ? out_weights_opt
        : static_cast<float*>(galois_cuda_malloc((size_t)n_bytes * sizeof(float)));

    int blocks = (n_bytes + 7) / 8;
    k_g02_cb_nibble_per_byte_nll_f32<<<blocks, 256>>>(
        s_byte, d_targets, d_dfa_states, w_hi, w_lo, dfa_penalty,
        d_stu_nll, nullptr, n_bytes, d1
    );
    if (bsz > 0) {
        k_g02_cb_rho1_word_weights_f32<<<bsz, 256>>>(
            d_stu_nll, d_ref_nll_u8, d_seq_boff, d_seq_woff, d_byte_to_w,
            d_weights, keep_frac, w_floor, n_bytes
        );
    }

    double* d_nll = get_g02_nll_dev();
    cudaMemsetAsync(d_nll, 0, sizeof(double), 0);
    k_g02_cb_nibble_dfa_ce_weighted_fwd_bwd_f32<<<blocks, 256>>>(
        s_byte, d_targets, d_dfa_states, w_hi, w_lo, d_weights,
        dfa_penalty, compute_grad, ds_byte, dw_hi, dw_lo, d_nll,
        n_bytes, d1
    );

    galois_cuda_free(d_stu_nll);
    if (out_weights_opt == nullptr) {
        galois_cuda_free(d_weights);
    }

    if (defer_nll_read != 0) {
        return 0.0;
    }
    double h_nll = 0.0;
    cudaMemcpy(&h_nll, d_nll, sizeof(double), cudaMemcpyDeviceToHost);
    return h_nll;
}

double galois02_cuda_nibble_dfa_weighted_ce_fwd_bwd_f32(
    const float* s_byte,
    const uint8_t* d_targets,
    const uint8_t* d_dfa_states,
    const float* w_hi,
    const float* w_lo,
    const float* d_byte_weights,
    float dfa_penalty,
    int compute_grad,
    int defer_nll_read,
    float* ds_byte,
    float* dw_hi,
    float* dw_lo,
    int n_bytes,
    int d1)
{
    if (n_bytes <= 0) return 0.0;
    double* d_nll = get_g02_nll_dev();
    cudaMemsetAsync(d_nll, 0, sizeof(double), 0);
    int blocks = (n_bytes + 7) / 8;
    k_g02_cb_nibble_dfa_ce_weighted_fwd_bwd_f32<<<blocks, 256>>>(
        s_byte, d_targets, d_dfa_states, w_hi, w_lo, d_byte_weights,
        dfa_penalty, compute_grad, ds_byte, dw_hi, dw_lo, d_nll,
        n_bytes, d1
    );
    if (defer_nll_read != 0) {
        return 0.0;
    }
    double h_nll = 0.0;
    cudaMemcpy(&h_nll, d_nll, sizeof(double), cudaMemcpyDeviceToHost);
    return h_nll;
}

// =============================================================================
// Coarse-Core Fine-Grained Aux-Loss-Free `1 Shared + E Routed Top-2` MoE FFN
// =============================================================================

void galois02_cuda_moe_zero_load() {
    float* d_load = get_g02_moe_load_dev();
    size_t n = G02_MAX_MOE_BLOCKS * (G02_MAX_MOE_EXPERTS + 1);
    cudaMemsetAsync(d_load, 0, n * sizeof(float), 0);
}

void galois02_cuda_moe_invalidate_wcache() {
    ++g_g02_moe_wcache_epoch;
}

void galois02_cuda_moe_clear_cache() {
    cudaDeviceSynchronize();
    ++g_wcache_epoch;
    ++g_g02_moe_wcache_epoch;
    for (int i = 0; i < G02_MOE_WCACHE_SLOTS; ++i) {
        if (g_g02_moe_wcache[i].bf16_ptr != nullptr) {
            cudaFree(g_g02_moe_wcache[i].bf16_ptr);
        }
        g_g02_moe_wcache[i] = {};
    }
    if (g_g02_moe_ws_x  != nullptr) { cudaFree(g_g02_moe_ws_x);  g_g02_moe_ws_x  = nullptr; g_g02_moe_ws_x_cap  = 0; }
    if (g_g02_moe_ws_a  != nullptr) { cudaFree(g_g02_moe_ws_a);  g_g02_moe_ws_a  = nullptr; g_g02_moe_ws_a_cap  = 0; }
    if (g_g02_moe_ws_dy != nullptr) { cudaFree(g_g02_moe_ws_dy); g_g02_moe_ws_dy = nullptr; g_g02_moe_ws_dy_cap = 0; }
    if (g_g02_moe_ws_da != nullptr) { cudaFree(g_g02_moe_ws_da); g_g02_moe_ws_da = nullptr; g_g02_moe_ws_da_cap = 0; }
    if (g_g02_moe_ws_f1 != nullptr) { cudaFree(g_g02_moe_ws_f1); g_g02_moe_ws_f1 = nullptr; g_g02_moe_ws_f1_cap = 0; }
    if (g_g02_moe_ws_f2 != nullptr) { cudaFree(g_g02_moe_ws_f2); g_g02_moe_ws_f2 = nullptr; g_g02_moe_ws_f2_cap = 0; }
}

void galois02_cuda_moe_read_load(float* host_fracs_out, int n_blocks, int n_exp) {
    int nb = (n_blocks > 0 && n_blocks <= G02_MAX_MOE_BLOCKS) ? n_blocks : 1;
    int ne = (n_exp > 0 && n_exp <= G02_MAX_MOE_EXPERTS) ? n_exp : 1;
    float* d_load = get_g02_moe_load_dev();
    float h_buf[G02_MAX_MOE_BLOCKS * (G02_MAX_MOE_EXPERTS + 1)];
    cudaMemcpy(
        h_buf,
        d_load,
        (size_t)nb * (G02_MAX_MOE_EXPERTS + 1) * sizeof(float),
        cudaMemcpyDeviceToHost
    );
    float target = 2.0f / (float)ne;
    for (int b = 0; b < nb; ++b) {
        const float* src = h_buf + b * (G02_MAX_MOE_EXPERTS + 1);
        float tot_tok = src[ne];
        float* dst = host_fracs_out + b * ne;
        if (tot_tok > 0.0f) {
            float inv = 1.0f / tot_tok;
            for (int e = 0; e < ne; ++e) dst[e] = src[e] * inv;
        } else {
            for (int e = 0; e < ne; ++e) dst[e] = target;
        }
    }
}

int galois02_cuda_moe_top2_route_f32(
    const float* h2,
    const float* w_router,
    const float* d_bias,
    const int32_t* d_seq_offs,
    int32_t* top_idx_slot,
    float* top_gate_sig,
    int rows,
    int seq_len,
    int dim,
    int n_exp,
    int block_idx,
    int record_load)
{
    if (rows <= 0 || n_exp <= 1) return 32;
    float* r_logits = ensure_buf(g_g02_moe_ws_f1, g_g02_moe_ws_f1_cap, (size_t)rows * n_exp);
    float one = 1.0f, zero = 0.0f;
    cublasSgemm(
        get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
        n_exp, rows, dim,
        &one, w_router, dim, h2, dim, &zero, r_logits, n_exp
    );

    int32_t* d_cnts = get_g02_moe_cnts_dev();
    cudaMemsetAsync(d_cnts, 0, (size_t)(n_exp + 1) * sizeof(int32_t), 0);
    int b_idx = (block_idx >= 0 && block_idx < G02_MAX_MOE_BLOCKS) ? block_idx : 0;
    float* d_load = (record_load != 0)
        ? (get_g02_moe_load_dev() + b_idx * (G02_MAX_MOE_EXPERTS + 1))
        : nullptr;

    // Use ZERO-SYNC static capacity bound on fast BF16 Tensor-Core training/eval path
    // (`m_cap_static = align32(min(rows, avg2 * 3 + 64))`), eliminating 18-36 blocking WDDM
    // `cudaMemcpy(D2H)` pipeline stalls per step on WSL2!
    // Keep exact dynamic `cudaMemcpy(D2H)` when `!g_use_fast_gemm` (FP32 finite-diff rigor gates).
    int m_cap_static = 0;
    if (g_use_fast_gemm) {
        int avg2 = (2 * rows + n_exp - 1) / n_exp;
        int cap_est = avg2 * 3 + 64;
        if (cap_est > rows) cap_est = rows;
        if (cap_est < 64) cap_est = (rows < 64) ? ((rows + 31) & ~31) : 64;
        m_cap_static = (cap_est + 31) & ~31;
        if (m_cap_static < 32) m_cap_static = 32;
    }

    k_g02_moe_top2_route_f32<<<(rows + 255) / 256, 256>>>(
        r_logits, d_bias, d_seq_offs, top_idx_slot, top_gate_sig, d_cnts, d_load,
        m_cap_static, rows, seq_len, n_exp
    );

    if (m_cap_static > 0) {
        return m_cap_static;
    }
    int32_t max_cnt = 0;
    cudaMemcpy(&max_cnt, d_cnts + n_exp, sizeof(int32_t), cudaMemcpyDeviceToHost);
    int m_cap = (max_cnt > 0) ? ((max_cnt + 31) & ~31) : 32;
    return m_cap;
}

void galois02_cuda_moe_routed_exec_fwd(
    const float* h2,
    const float* w_up_exp,
    const float* w_down_exp,
    const int32_t* top_idx_slot,
    const float* top_gate_sig,
    float* y_inout,
    void* u_bkt_tape,
    float* y_bkt_tape,
    int rows,
    int n_exp,
    int m_cap,
    int dim,
    int f_exp,
    int use_bf16,
    int keep_tape)
{
    if (rows <= 0 || n_exp <= 1 || m_cap <= 0) return;
    size_t x_elems = (size_t)n_exp * m_cap * dim;
    size_t u_elems = (size_t)n_exp * m_cap * f_exp;
    float one = 1.0f, zero = 0.0f;

    if (use_bf16 != 0) {
        __nv_bfloat16* x_bf = ensure_buf(g_g02_moe_ws_x, g_g02_moe_ws_x_cap, x_elems);
        __nv_bfloat16* u_bf = (keep_tape != 0)
            ? reinterpret_cast<__nv_bfloat16*>(u_bkt_tape)
            : ensure_buf(g_g02_moe_ws_da, g_g02_moe_ws_da_cap, u_elems);
        __nv_bfloat16* a_bf = ensure_buf(g_g02_moe_ws_a, g_g02_moe_ws_a_cap, u_elems);
        float* y_bkt = (keep_tape != 0)
            ? y_bkt_tape
            : ensure_buf(g_g02_moe_ws_f2, g_g02_moe_ws_f2_cap, x_elems);

        cudaMemsetAsync(x_bf, 0, x_elems * sizeof(__nv_bfloat16), 0);
        int tot_rd = rows * dim;
        k_g02_moe_pack_bkt<__nv_bfloat16><<<(tot_rd + 255) / 256, 256>>>(
            h2, top_idx_slot, x_bf, rows, m_cap, dim
        );

        const __nv_bfloat16* w_up_bf =
            g02_get_cached_moe_w_bf16(w_up_exp, (size_t)n_exp * f_exp * dim);
        const __nv_bfloat16* w_dn_bf =
            g02_get_cached_moe_w_bf16(w_down_exp, (size_t)n_exp * dim * f_exp);

        cublasGemmStridedBatchedEx(
            get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
            f_exp, m_cap, dim,
            &one,
            w_up_bf, CUDA_R_16BF, dim, (long long)f_exp * dim,
            x_bf, CUDA_R_16BF, dim, (long long)m_cap * dim,
            &zero,
            u_bf, CUDA_R_16BF, f_exp, (long long)m_cap * f_exp,
            n_exp, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        k_g02_moe_relu2_bf16<<<(unsigned int)((u_elems + 255) / 256), 256>>>(u_bf, a_bf, u_elems);

        cublasGemmStridedBatchedEx(
            get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
            dim, m_cap, f_exp,
            &one,
            w_dn_bf, CUDA_R_16BF, f_exp, (long long)dim * f_exp,
            a_bf, CUDA_R_16BF, f_exp, (long long)m_cap * f_exp,
            &zero,
            y_bkt, CUDA_R_32F, dim, (long long)m_cap * dim,
            n_exp, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        k_g02_moe_combine_add_fwd_f32<<<(tot_rd + 255) / 256, 256>>>(
            y_bkt, top_idx_slot, top_gate_sig, y_inout, rows, m_cap, dim
        );
    } else {
        float* x_f = static_cast<float*>(galois_cuda_malloc(x_elems * sizeof(float)));
        float* a_f = static_cast<float*>(galois_cuda_malloc(u_elems * sizeof(float)));
        float* u_f = (keep_tape != 0)
            ? reinterpret_cast<float*>(u_bkt_tape)
            : static_cast<float*>(galois_cuda_malloc(u_elems * sizeof(float)));
        float* y_bkt = (keep_tape != 0)
            ? y_bkt_tape
            : static_cast<float*>(galois_cuda_malloc(x_elems * sizeof(float)));

        cudaMemsetAsync(x_f, 0, x_elems * sizeof(float), 0);
        int tot_rd = rows * dim;
        k_g02_moe_pack_bkt<float><<<(tot_rd + 255) / 256, 256>>>(
            h2, top_idx_slot, x_f, rows, m_cap, dim
        );

        cublasSgemmStridedBatched(
            get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
            f_exp, m_cap, dim,
            &one,
            w_up_exp, dim, (long long)f_exp * dim,
            x_f, dim, (long long)m_cap * dim,
            &zero,
            u_f, f_exp, (long long)m_cap * f_exp,
            n_exp
        );
        k_g02_moe_relu2_f32<<<(unsigned int)((u_elems + 255) / 256), 256>>>(u_f, a_f, u_elems);
        cublasSgemmStridedBatched(
            get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
            dim, m_cap, f_exp,
            &one,
            w_down_exp, f_exp, (long long)dim * f_exp,
            a_f, f_exp, (long long)m_cap * f_exp,
            &zero,
            y_bkt, dim, (long long)m_cap * dim,
            n_exp
        );
        k_g02_moe_combine_add_fwd_f32<<<(tot_rd + 255) / 256, 256>>>(
            y_bkt, top_idx_slot, top_gate_sig, y_inout, rows, m_cap, dim
        );

        galois_cuda_free(x_f);
        galois_cuda_free(a_f);
        if (keep_tape == 0) {
            galois_cuda_free(u_f);
            galois_cuda_free(y_bkt);
        }
    }
}

void galois02_cuda_moe_routed_exec_bwd(
    const float* dy_out,
    const float* h2,
    const float* w_router,
    const float* w_up_exp,
    const float* w_down_exp,
    const void* u_bkt_tape,
    const float* y_bkt_tape,
    const int32_t* top_idx_slot,
    const float* top_gate_sig,
    float* dh2_inout,
    float* dw_router,
    float* dw_up_exp,
    float* dw_down_exp,
    int rows,
    int n_exp,
    int m_cap,
    int dim,
    int f_exp,
    int use_bf16)
{
    if (rows <= 0 || n_exp <= 1 || m_cap <= 0) return;
    size_t x_elems = (size_t)n_exp * m_cap * dim;
    size_t u_elems = (size_t)n_exp * m_cap * f_exp;
    float one = 1.0f, zero = 0.0f;

    float* dr_logits = static_cast<float*>(galois_cuda_malloc((size_t)rows * n_exp * sizeof(float)));
    float* dh_router = static_cast<float*>(galois_cuda_malloc((size_t)rows * dim * sizeof(float)));
    cudaMemsetAsync(dr_logits, 0, (size_t)rows * n_exp * sizeof(float), 0);

    int warp_blks = (rows + 7) / 8;
    int tot_rd = rows * dim;

    if (use_bf16 != 0) {
        __nv_bfloat16* dy_bf = ensure_buf(g_g02_moe_ws_dy, g_g02_moe_ws_dy_cap, x_elems);
        __nv_bfloat16* da_bf = ensure_buf(g_g02_moe_ws_da, g_g02_moe_ws_da_cap, u_elems);
        __nv_bfloat16* a_bf  = ensure_buf(g_g02_moe_ws_a,  g_g02_moe_ws_a_cap,  u_elems);
        __nv_bfloat16* x_bf  = ensure_buf(g_g02_moe_ws_x,  g_g02_moe_ws_x_cap,  x_elems);
        float* dx_f          = ensure_buf(g_g02_moe_ws_f2, g_g02_moe_ws_f2_cap, x_elems);

        cudaMemsetAsync(dy_bf, 0, x_elems * sizeof(__nv_bfloat16), 0);
        k_g02_moe_combine_bwd<__nv_bfloat16><<<warp_blks, 256>>>(
            dy_out, y_bkt_tape, top_idx_slot, top_gate_sig, dy_bf, dr_logits,
            rows, m_cap, dim, n_exp
        );

        cublasSgemm(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
            dim, rows, n_exp, &one, w_router, dim, dr_logits, n_exp, &zero, dh_router, dim
        );
        cublasSgemm(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
            dim, n_exp, rows, &one, h2, dim, dr_logits, n_exp, &one, dw_router, dim
        );

        const __nv_bfloat16* w_up_bf =
            g02_get_cached_moe_w_bf16(w_up_exp, (size_t)n_exp * f_exp * dim);
        const __nv_bfloat16* w_dn_bf =
            g02_get_cached_moe_w_bf16(w_down_exp, (size_t)n_exp * dim * f_exp);

        // dA = dY * W_down
        cublasGemmStridedBatchedEx(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
            f_exp, m_cap, dim,
            &one,
            w_dn_bf, CUDA_R_16BF, f_exp, (long long)dim * f_exp,
            dy_bf, CUDA_R_16BF, dim, (long long)m_cap * dim,
            &zero,
            da_bf, CUDA_R_16BF, f_exp, (long long)m_cap * f_exp,
            n_exp, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        const __nv_bfloat16* u_bf = reinterpret_cast<const __nv_bfloat16*>(u_bkt_tape);
        k_g02_moe_relu2_bwd_fused_bf16<<<(unsigned int)((u_elems + 255) / 256), 256>>>(
            u_bf, da_bf, a_bf, u_elems
        );

        // dW_down += dY^T * A
        cublasGemmStridedBatchedEx(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
            f_exp, dim, m_cap,
            &one,
            a_bf, CUDA_R_16BF, f_exp, (long long)m_cap * f_exp,
            dy_bf, CUDA_R_16BF, dim, (long long)m_cap * dim,
            &one,
            dw_down_exp, CUDA_R_32F, f_exp, (long long)dim * f_exp,
            n_exp, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        cudaMemsetAsync(x_bf, 0, x_elems * sizeof(__nv_bfloat16), 0);
        k_g02_moe_pack_bkt<__nv_bfloat16><<<(tot_rd + 255) / 256, 256>>>(
            h2, top_idx_slot, x_bf, rows, m_cap, dim
        );

        // dX = dU * W_up
        cublasGemmStridedBatchedEx(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
            dim, m_cap, f_exp,
            &one,
            w_up_bf, CUDA_R_16BF, dim, (long long)f_exp * dim,
            da_bf, CUDA_R_16BF, f_exp, (long long)m_cap * f_exp,
            &zero,
            dx_f, CUDA_R_32F, dim, (long long)m_cap * dim,
            n_exp, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        // dW_up += dU^T * X
        cublasGemmStridedBatchedEx(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
            dim, f_exp, m_cap,
            &one,
            x_bf, CUDA_R_16BF, dim, (long long)m_cap * dim,
            da_bf, CUDA_R_16BF, f_exp, (long long)m_cap * f_exp,
            &one,
            dw_up_exp, CUDA_R_32F, dim, (long long)f_exp * dim,
            n_exp, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        k_g02_moe_unpack_add_dx_f32<<<(tot_rd + 255) / 256, 256>>>(
            dx_f, dh_router, top_idx_slot, dh2_inout, rows, m_cap, dim
        );
    } else {
        float* dy_f = static_cast<float*>(galois_cuda_malloc(x_elems * sizeof(float)));
        float* da_f = static_cast<float*>(galois_cuda_malloc(u_elems * sizeof(float)));
        float* du_f = static_cast<float*>(galois_cuda_malloc(u_elems * sizeof(float)));
        float* a_f  = static_cast<float*>(galois_cuda_malloc(u_elems * sizeof(float)));
        float* x_f  = static_cast<float*>(galois_cuda_malloc(x_elems * sizeof(float)));
        float* dx_f = static_cast<float*>(galois_cuda_malloc(x_elems * sizeof(float)));

        cudaMemsetAsync(dy_f, 0, x_elems * sizeof(float), 0);
        k_g02_moe_combine_bwd<float><<<warp_blks, 256>>>(
            dy_out, y_bkt_tape, top_idx_slot, top_gate_sig, dy_f, dr_logits,
            rows, m_cap, dim, n_exp
        );

        cublasSgemm(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
            dim, rows, n_exp, &one, w_router, dim, dr_logits, n_exp, &zero, dh_router, dim
        );
        cublasSgemm(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
            dim, n_exp, rows, &one, h2, dim, dr_logits, n_exp, &one, dw_router, dim
        );

        const float* u_f = reinterpret_cast<const float*>(u_bkt_tape);
        k_g02_moe_relu2_f32<<<(unsigned int)((u_elems + 255) / 256), 256>>>(u_f, a_f, u_elems);

        cublasSgemmStridedBatched(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
            f_exp, m_cap, dim,
            &one, w_down_exp, f_exp, (long long)dim * f_exp,
            dy_f, dim, (long long)m_cap * dim,
            &zero, da_f, f_exp, (long long)m_cap * f_exp,
            n_exp
        );
        cublasSgemmStridedBatched(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
            f_exp, dim, m_cap,
            &one, a_f, f_exp, (long long)m_cap * f_exp,
            dy_f, dim, (long long)m_cap * dim,
            &one, dw_down_exp, f_exp, (long long)dim * f_exp,
            n_exp
        );

        k_g02_moe_relu2_bwd_f32<<<(unsigned int)((u_elems + 255) / 256), 256>>>(u_f, da_f, du_f, u_elems);

        cudaMemsetAsync(x_f, 0, x_elems * sizeof(float), 0);
        k_g02_moe_pack_bkt<float><<<(tot_rd + 255) / 256, 256>>>(
            h2, top_idx_slot, x_f, rows, m_cap, dim
        );

        cublasSgemmStridedBatched(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
            dim, m_cap, f_exp,
            &one, w_up_exp, dim, (long long)f_exp * dim,
            du_f, f_exp, (long long)m_cap * f_exp,
            &zero, dx_f, dim, (long long)m_cap * dim,
            n_exp
        );
        cublasSgemmStridedBatched(
            get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
            dim, f_exp, m_cap,
            &one, x_f, dim, (long long)m_cap * dim,
            du_f, f_exp, (long long)m_cap * f_exp,
            &one, dw_up_exp, dim, (long long)f_exp * dim,
            n_exp
        );

        k_g02_moe_unpack_add_dx_f32<<<(tot_rd + 255) / 256, 256>>>(
            dx_f, dh_router, top_idx_slot, dh2_inout, rows, m_cap, dim
        );

        galois_cuda_free(dy_f);
        galois_cuda_free(da_f);
        galois_cuda_free(du_f);
        galois_cuda_free(a_f);
        galois_cuda_free(x_f);
        galois_cuda_free(dx_f);
    }

    galois_cuda_free(dr_logits);
    galois_cuda_free(dh_router);
}

} // extern "C"
