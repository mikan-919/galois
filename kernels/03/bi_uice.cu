// kernels/03/bi_uice.cu — Bi-UICE (Bidirectional Macro-Latent Block Revision) CUDA Dispatcher
//   1. Dual Forward-Backward sm_120 Warp-Shuffle Gated Scan (`warp_biscan.cuh`)
//   2. Unmasked Intra-Block Bidirectional Spin-VO-RoPE SDPA + 64-Bucket FlashAttention-2 (`block_sdpa.cuh`)
//   3. Confidence-Damped Spin(4) Geodesic Update + Confidence BCE + Read-Only Past Bank (`geodesic_bank.cuh`)
//   4. Block-Boundary Delayed O(1) 128-Slot U-MES-KV (`block_umes.cuh`)

#include "00/common.cuh"
#include "03/bi_uice/warp_biscan.cuh"
#include "03/bi_uice/block_sdpa.cuh"
#include "03/bi_uice/geodesic_bank.cuh"
#include "03/bi_uice/block_umes.cuh"
#include "03/bi_uice/turbo_diffusion.cuh"

static double* g_biuice_stats_dev = nullptr;
static float* g_biuice_sdpa_d_dev = nullptr;
static size_t g_biuice_sdpa_d_cap = 0;

static inline double* get_biuice_stats_dev() {
    if (g_biuice_stats_dev == nullptr) {
        cudaMalloc((void**)&g_biuice_stats_dev, 8 * sizeof(double));
    }
    return g_biuice_stats_dev;
}

static inline float* get_biuice_sdpa_d_dev(size_t need) {
    if (need > g_biuice_sdpa_d_cap) {
        if (g_biuice_sdpa_d_dev != nullptr) cudaFree(g_biuice_sdpa_d_dev);
        size_t cap = (need < 4096) ? 4096 : need;
        cudaMalloc((void**)&g_biuice_sdpa_d_dev, cap * sizeof(float));
        g_biuice_sdpa_d_cap = cap;
    }
    return g_biuice_sdpa_d_dev;
}

extern "C" {

void galois_cuda_h2d(void* dst, const void* src, size_t bytes);
void galois_cuda_d2h(void* dst, const void* src, size_t bytes);

// -----------------------------------------------------------------------------
// 1. Dual Forward-Backward Warp-Shuffle Gated Scan
// -----------------------------------------------------------------------------

void biuice_cuda_warp_biscan_fwd_f32(
    const float* uf_in,
    const float* ub_in,
    const float* alpha_f_raw,
    const float* alpha_b_raw,
    const float* f_init,
    const float* b_init,
    const int32_t* blk_valid_len,
    float* f_out,
    float* b_out,
    int n_blks,
    int w_blk,
    int dim)
{
    if (n_blks <= 0 || w_blk <= 0 || dim <= 0) return;
    size_t total_chains = (size_t)n_blks * dim;
    if (g_use_fast_gemm) {
        int blocks = (int)((total_chains + 255) / 256);
        k_biuice_coalesced_biscan_fwd_fast_f32<<<blocks, 256>>>(
            uf_in, ub_in, alpha_f_raw, alpha_b_raw, f_init, b_init,
            blk_valid_len, f_out, b_out, n_blks, w_blk, dim
        );
    } else if (w_blk <= 32) {
        int threads = 128; // 4 warps/block
        int blocks = (int)((total_chains + 3) / 4);
        k_biuice_warp_biscan_fwd_f32<<<blocks, threads>>>(
            uf_in, ub_in, alpha_f_raw, alpha_b_raw, f_init, b_init,
            blk_valid_len, f_out, b_out, n_blks, w_blk, dim
        );
    } else {
        int blocks = (int)((total_chains + 255) / 256);
        k_biuice_seq64_biscan_fwd_f32<<<blocks, 256>>>(
            uf_in, ub_in, alpha_f_raw, alpha_b_raw, f_init, b_init,
            blk_valid_len, f_out, b_out, n_blks, w_blk, dim
        );
    }
}

void biuice_cuda_warp_biscan_bwd_f32(
    const float* uf_in,
    const float* ub_in,
    const float* alpha_f_raw,
    const float* alpha_b_raw,
    const float* f_init,
    const float* b_init,
    const float* f_out,
    const float* b_out,
    const float* df_out,
    const float* db_out,
    const int32_t* blk_valid_len,
    float* duf_out,
    float* dub_out,
    float* dalpha_f_raw,
    float* dalpha_b_raw,
    float* df_init_out,
    float* db_init_out,
    int n_blks,
    int w_blk,
    int dim)
{
    if (n_blks <= 0 || w_blk <= 0 || dim <= 0) return;
    size_t total_chains = (size_t)n_blks * dim;
    if (g_use_fast_gemm) {
        int blocks = (int)((total_chains + 255) / 256);
        k_biuice_coalesced_biscan_bwd_fast_f32<<<blocks, 256>>>(
            uf_in, ub_in, alpha_f_raw, alpha_b_raw, f_init, b_init,
            f_out, b_out, df_out, db_out, blk_valid_len,
            duf_out, dub_out, dalpha_f_raw, dalpha_b_raw, df_init_out, db_init_out,
            n_blks, w_blk, dim
        );
    } else if (w_blk <= 32) {
        int threads = 128;
        int blocks = (int)((total_chains + 3) / 4);
        k_biuice_warp_biscan_bwd_f32<<<blocks, threads>>>(
            uf_in, ub_in, alpha_f_raw, alpha_b_raw, f_init, b_init,
            f_out, b_out, df_out, db_out, blk_valid_len,
            duf_out, dub_out, dalpha_f_raw, dalpha_b_raw, df_init_out, db_init_out,
            n_blks, w_blk, dim
        );
    } else {
        int blocks = (int)((total_chains + 255) / 256);
        k_biuice_seq64_biscan_bwd_f32<<<blocks, 256>>>(
            uf_in, ub_in, alpha_f_raw, alpha_b_raw, f_init, b_init,
            f_out, b_out, df_out, db_out, blk_valid_len,
            duf_out, dub_out, dalpha_f_raw, dalpha_b_raw, df_init_out, db_init_out,
            n_blks, w_blk, dim
        );
    }
}

// -----------------------------------------------------------------------------
// 2. Unmasked Intra-Block Bidirectional SDPA (FP32 exact & 64-bucket BF16 Flash2)
// -----------------------------------------------------------------------------

void biuice_cuda_unmasked_sdpa_fwd_f32(
    const float* q,
    const float* k,
    const float* v,
    const int32_t* blk_valid_len,
    float* out,
    float* lse,
    int n_blks,
    int w_blk,
    int n_heads,
    int head_dim,
    int allow_bf16_flash64)
{
    if (n_blks <= 0 || w_blk <= 0 || n_heads <= 0 || head_dim <= 0) return;
    if (allow_bf16_flash64 && g_use_fast_gemm && head_dim == 64 && w_blk <= 64) {
        dim3 grid(1, n_blks * n_heads);
        k_biuice_sdpa_flash_bi_fwd64<<<grid, 128>>>(
            q, k, v, blk_valid_len, out, lse, n_blks, w_blk, n_heads
        );
        return;
    }
    dim3 grid(w_blk, n_heads, n_blks);
    k_biuice_unmasked_sdpa_fwd_f32<<<grid, head_dim>>>(
        q, k, v, blk_valid_len, out, lse, n_blks, w_blk, n_heads, head_dim
    );
}

void biuice_cuda_unmasked_sdpa_bwd_f32(
    const float* q,
    const float* k,
    const float* v,
    const float* out,
    const float* dout,
    const float* lse,
    const int32_t* blk_valid_len,
    float* dq,
    float* dk,
    float* dv,
    int n_blks,
    int w_blk,
    int n_heads,
    int head_dim)
{
    if (n_blks <= 0 || w_blk <= 0 || n_heads <= 0 || head_dim <= 0) return;
    if (g_use_fast_gemm && head_dim == 64 && w_blk <= 64) {
        dim3 grid(1, n_blks * n_heads);
        k_biuice_sdpa_flash_bi_bwd64<<<grid, 128>>>(
            q, k, v, out, dout, lse, blk_valid_len, dq, dk, dv, n_blks, w_blk, n_heads
        );
        return;
    }
    float* d_arr = get_biuice_sdpa_d_dev((size_t)n_blks * w_blk * n_heads);
    dim3 grid(w_blk, n_heads, n_blks);
    k_biuice_unmasked_sdpa_pre_d_f32<<<grid, head_dim>>>(
        out, dout, blk_valid_len, d_arr, n_blks, w_blk, n_heads, head_dim
    );
    k_biuice_unmasked_sdpa_bwd_dq_f32<<<grid, head_dim>>>(
        q, k, v, dout, lse, d_arr, blk_valid_len, dq, n_blks, w_blk, n_heads, head_dim
    );
    k_biuice_unmasked_sdpa_bwd_dkv_f32<<<grid, head_dim>>>(
        q, k, v, dout, lse, d_arr, blk_valid_len, dk, dv, n_blks, w_blk, n_heads, head_dim
    );
}

// -----------------------------------------------------------------------------
// 3. Confidence-Damped Spin(4) Geodesic Update & Confidence BCE Loss
// -----------------------------------------------------------------------------

void biuice_cuda_damped_spin4_fwd_f32(
    const float* z_prev,
    const float* c_prev,
    const float* op_raw,
    const float* eta_vec,
    float* z_next_out,
    int n_rows,
    int n_blocks)
{
    int total = n_rows * n_blocks;
    if (total <= 0) return;
    if (g_use_fast_gemm) {
        k_biuice_damped_spin4_fwd_fast_f32<<<(total + 255) / 256, 256>>>(
            z_prev, c_prev, op_raw, eta_vec, z_next_out, n_rows, n_blocks
        );
    } else {
        k_biuice_damped_spin4_fwd_f32<<<(total + 255) / 256, 256>>>(
            z_prev, c_prev, op_raw, eta_vec, z_next_out, n_rows, n_blocks
        );
    }
}

void biuice_cuda_damped_spin4_bwd_f32(
    const float* z_prev,
    const float* c_prev,
    const float* op_raw,
    const float* eta_vec,
    const float* dz_next,
    float* dz_prev_out,
    float* dc_prev_out,
    float* dop_raw_out,
    float* deta_vec_out,
    int n_rows,
    int n_blocks)
{
    int total = n_rows * n_blocks;
    if (total <= 0) return;
    if (dc_prev_out != nullptr) {
        cudaMemsetAsync(dc_prev_out, 0, (size_t)n_rows * sizeof(float), 0);
    }
    if (g_use_fast_gemm) {
        k_biuice_damped_spin4_bwd_fast_f32<<<(total + 255) / 256, 256>>>(
            z_prev, c_prev, op_raw, eta_vec, dz_next,
            dz_prev_out, dc_prev_out, dop_raw_out, deta_vec_out, n_rows, n_blocks
        );
    } else {
        k_biuice_damped_spin4_bwd_f32<<<(total + 255) / 256, 256>>>(
            z_prev, c_prev, op_raw, eta_vec, dz_next,
            dz_prev_out, dc_prev_out, dop_raw_out, deta_vec_out, n_rows, n_blocks
        );
    }
}

double biuice_cuda_conf_bce_fwd_bwd_ex_f32(
    const float* z_pred_sg,
    const float* e_target_sg,
    const float* conf_logits,
    const float* valid_mask,
    float delta_ok,
    float loss_scale,
    int compute_grad,
    int read_stats,
    float* conf_prob_out,
    float* dconf_logits_out,
    int n_rows,
    int d3)
{
    if (n_rows <= 0 || d3 <= 0) return 0.0;
    double* d_stats = get_biuice_stats_dev();
    cudaMemsetAsync(d_stats, 0, 2 * sizeof(double), 0);

    int threads = 128; // 4 warps/block
    int blocks = (n_rows + 3) / 4;
    k_biuice_conf_bce_fwd_bwd_f32<<<blocks, threads>>>(
        z_pred_sg, e_target_sg, conf_logits, valid_mask, delta_ok, loss_scale,
        compute_grad, conf_prob_out, dconf_logits_out, d_stats, n_rows, d3
    );
    if (compute_grad && dconf_logits_out != nullptr) {
        k_biuice_conf_bce_scale_grad_f32<<<(n_rows + 255) / 256, 256>>>(
            dconf_logits_out, d_stats, loss_scale, n_rows
        );
    }
    if (!read_stats) return 0.0;

    double h_stats[2] = {0.0, 0.0};
    cudaMemcpy(h_stats, d_stats, 2 * sizeof(double), cudaMemcpyDeviceToHost);
    double denom = (h_stats[1] > 1.0) ? h_stats[1] : 1.0;
    return h_stats[0] / denom;
}

double biuice_cuda_conf_bce_fwd_bwd_f32(
    const float* z_pred_sg,
    const float* e_target_sg,
    const float* conf_logits,
    const float* valid_mask,
    float delta_ok,
    float loss_scale,
    int compute_grad,
    float* conf_prob_out,
    float* dconf_logits_out,
    int n_rows,
    int d3)
{
    return biuice_cuda_conf_bce_fwd_bwd_ex_f32(
        z_pred_sg, e_target_sg, conf_logits, valid_mask, delta_ok, loss_scale,
        compute_grad, 1, conf_prob_out, dconf_logits_out, n_rows, d3
    );
}

// -----------------------------------------------------------------------------
// 4. Past O(1) Shared-Bank Snapshot, Read-Only Query & Block-Boundary U-MES-KV
// -----------------------------------------------------------------------------

void biuice_cuda_past_bank_commit_blocks_f32(
    const float* k_in,
    const float* v_in,
    const float* q_qaks_in,
    const float* theta_qaks,
    const float* router_logits,
    const float* write_raw,
    const float* beta_write,
    const float* init_bank,
    const int32_t* blk_valid_len,
    float* past_snaps_out,
    float* final_bank_out,
    int bsz,
    int blks_per_seq,
    int w_blk,
    int n_heads)
{
    int total_bh = bsz * n_heads;
    if (total_bh <= 0 || blks_per_seq <= 0 || w_blk <= 0) return;
    k_biuice_past_bank_commit_blocks_f32<<<total_bh, 256>>>(
        k_in, v_in, q_qaks_in, theta_qaks, router_logits, write_raw, beta_write,
        init_bank, blk_valid_len, past_snaps_out, final_bank_out,
        bsz, blks_per_seq, w_blk, n_heads
    );
}

void biuice_cuda_past_bank_ro_query_fwd_f32(
    const float* q_in,
    const float* router_logits,
    const float* past_snaps,
    const int32_t* blk_valid_len,
    float* y_out,
    float* probs4_out,
    int n_blks_tot,
    int w_blk,
    int n_heads)
{
    int total_gh = n_blks_tot * n_heads;
    if (total_gh <= 0 || w_blk <= 0) return;
    k_biuice_past_bank_ro_query_fwd_f32<<<total_gh, 256>>>(
        q_in, router_logits, past_snaps, blk_valid_len, y_out, probs4_out,
        n_blks_tot, w_blk, n_heads
    );
}

void biuice_cuda_past_bank_ro_query_bwd_f32(
    const float* q_in,
    const float* probs4,
    const float* past_snaps,
    const float* dy_out,
    const int32_t* blk_valid_len,
    float* dq_out,
    float* drouter_logits_out,
    float* dpast_snaps_out,
    int n_blks_tot,
    int w_blk,
    int n_heads)
{
    int total_gh = n_blks_tot * n_heads;
    if (total_gh <= 0 || w_blk <= 0) return;
    cudaMemsetAsync(drouter_logits_out, 0, (size_t)n_blks_tot * w_blk * 4 * sizeof(float), 0);
    k_biuice_past_bank_ro_query_bwd_f32<<<total_gh, 256>>>(
        q_in, probs4, past_snaps, dy_out, blk_valid_len,
        dq_out, drouter_logits_out, dpast_snaps_out,
        n_blks_tot, w_blk, n_heads
    );
}

void biuice_cuda_block_umes_fwd_f32(
    const float* q_read,
    const float* k_write,
    const float* v_write,
    const float* beta_raw,
    const float* slot_proto,
    const float* init_k,
    const float* init_v,
    const int32_t* seq_macro_offs,
    const int32_t* macro_word_offs,
    float* y_copy,
    float* blk_hist_k,
    float* blk_hist_v,
    int n_seq,
    int blks_per_seq,
    int w_blk)
{
    int total_warps = n_seq * 4;
    if (total_warps <= 0) return;
    int blocks = (total_warps + 3) / 4;
    k_biuice_block_umes_fwd_f32<<<blocks, 128>>>(
        q_read, k_write, v_write, beta_raw, slot_proto, init_k, init_v,
        seq_macro_offs, macro_word_offs, y_copy, blk_hist_k, blk_hist_v,
        n_seq, blks_per_seq, w_blk
    );
}

void biuice_cuda_block_umes_bwd_f32(
    const float* q_read,
    const float* k_write,
    const float* v_write,
    const float* beta_raw,
    const float* slot_proto,
    const float* blk_hist_k,
    const float* blk_hist_v,
    const float* dy_copy,
    const int32_t* seq_macro_offs,
    const int32_t* macro_word_offs,
    float* dq_read,
    float* dk_write,
    float* dv_write,
    float* dbeta_raw,
    float* dslot_proto,
    float* dinit_k,
    float* dinit_v,
    int n_seq,
    int blks_per_seq,
    int w_blk,
    int n_words)
{
    if (n_words > 0) {
        cudaMemsetAsync(dk_write, 0, (size_t)n_words * 64 * sizeof(float), 0);
        cudaMemsetAsync(dv_write, 0, (size_t)n_words * 64 * sizeof(float), 0);
        cudaMemsetAsync(dbeta_raw, 0, (size_t)n_words * 4 * sizeof(float), 0);
    }
    int total_warps = n_seq * 4;
    if (total_warps <= 0) return;
    int blocks = (total_warps + 3) / 4;
    k_biuice_block_umes_bwd_f32<<<blocks, 128>>>(
        q_read, k_write, v_write, beta_raw, slot_proto, blk_hist_k, blk_hist_v,
        dy_copy, seq_macro_offs, macro_word_offs,
        dq_read, dk_write, dv_write, dbeta_raw, dslot_proto, dinit_k, dinit_v,
        n_seq, blks_per_seq, w_blk
    );
}

// -----------------------------------------------------------------------------
// 5. Bi-UICE Turbo (v0.2): Exact Geodesic SLERP, Spin-Shortcut Self-Distillation,
//    & Parallel Elastic Intra-Clause 32-Byte Discrete Diffusion + GPU Utf8Dfa
// -----------------------------------------------------------------------------

void* biuice_cuda_alloc_raw(size_t n_bytes) {
    if (n_bytes == 0) n_bytes = 16;
    void* ptr = pool_alloc(n_bytes);
    cudaMemsetAsync(ptr, 0, n_bytes, 0);
    return ptr;
}

void biuice_cuda_upload_to_raw(void* dst_dev, const void* src_host, size_t n_bytes) {
    if (dst_dev != nullptr && src_host != nullptr && n_bytes > 0) {
        galois_cuda_h2d(dst_dev, src_host, n_bytes);
    }
}

void biuice_cuda_download_from_raw(void* dst_host, const void* src_dev, size_t n_bytes) {
    if (dst_host != nullptr && src_dev != nullptr && n_bytes > 0) {
        galois_cuda_d2h(dst_host, src_dev, n_bytes);
    }
}

void biuice_cuda_free_raw(void* dev_ptr) {
    if (dev_ptr != nullptr) {
        pool_free(dev_ptr);
    }
}

void biuice_cuda_slerp2_fwd_f32(
    const float* a_in,
    const float* b_in,
    const float* alpha_in,
    float* out,
    int n_rows,
    int n_blocks)
{
    int total = n_rows * n_blocks;
    if (total <= 0) return;
    if (g_use_fast_gemm) {
        k_biuice_slerp2_fwd_fast_f32<<<(total + 255) / 256, 256>>>(
            a_in, b_in, alpha_in, out, n_rows, n_blocks
        );
    } else {
        k_biuice_slerp2_fwd_f32<<<(total + 255) / 256, 256>>>(
            a_in, b_in, alpha_in, out, n_rows, n_blocks
        );
    }
}

void biuice_cuda_slerp2_bwd_f32(
    const float* a_in,
    const float* b_in,
    const float* alpha_in,
    const float* dout,
    float* da_out,
    float* db_out,
    int n_rows,
    int n_blocks)
{
    int total = n_rows * n_blocks;
    if (total <= 0) return;
    if (g_use_fast_gemm) {
        k_biuice_slerp2_bwd_fast_f32<<<(total + 255) / 256, 256>>>(
            a_in, b_in, alpha_in, dout, da_out, db_out, n_rows, n_blocks
        );
    } else {
        k_biuice_slerp2_bwd_f32<<<(total + 255) / 256, 256>>>(
            a_in, b_in, alpha_in, dout, da_out, db_out, n_rows, n_blocks
        );
    }
}

double biuice_cuda_shortcut_loss_fwd_bwd_ex_f32(
    const float* z_pred,
    const float* z_target_sg,
    const float* weight_mask,
    float loss_scale,
    int compute_grad,
    int read_stats,
    float* dz_pred_out,
    int n_rows,
    int d3)
{
    if (n_rows <= 0 || d3 <= 0) return 0.0;
    double* d_stats = get_biuice_stats_dev();
    cudaMemsetAsync(d_stats, 0, 2 * sizeof(double), 0);

    int blocks = (n_rows + 3) / 4;
    k_biuice_shortcut_loss_fwd_bwd_f32<<<blocks, 128>>>(
        z_pred, z_target_sg, weight_mask, compute_grad, dz_pred_out, d_stats, n_rows, d3
    );
    if (compute_grad && dz_pred_out != nullptr) {
        size_t tot = (size_t)n_rows * d3;
        k_biuice_scale_grad_by_stat_f32<<<(int)((tot + 255) / 256), 256>>>(
            dz_pred_out, d_stats, 1, loss_scale, tot
        );
    }
    if (!read_stats) return 0.0;

    double h_stats[2] = {0.0, 0.0};
    cudaMemcpy(h_stats, d_stats, 2 * sizeof(double), cudaMemcpyDeviceToHost);
    return h_stats[0] / ((h_stats[1] > 1e-12) ? h_stats[1] : 1.0);
}

double biuice_cuda_shortcut_loss_fwd_bwd_f32(
    const float* z_pred,
    const float* z_target_sg,
    const float* weight_mask,
    float loss_scale,
    int compute_grad,
    float* dz_pred_out,
    int n_rows,
    int d3)
{
    return biuice_cuda_shortcut_loss_fwd_bwd_ex_f32(
        z_pred, z_target_sg, weight_mask, loss_scale, compute_grad, 1, dz_pred_out, n_rows, d3
    );
}

void biuice_cuda_clause32_embed_fwd_f32(
    const uint16_t* tok_ids_u16,
    const int32_t* clause_lens,
    const uint16_t* seam_prev3_u16,
    const float* tok_emb,
    const float* pos_emb,
    const float* len_emb,
    const float* z_subslots,
    const float* z_global,
    const float* seam_emb0,
    const float* seam_emb1,
    const float* seam_emb2,
    float* x_out,
    int n_clauses,
    int d1)
{
    size_t total = (size_t)n_clauses * 32 * d1;
    if (total == 0) return;
    k_biuice_clause32_embed_fwd_f32<<<(int)((total + 255) / 256), 256>>>(
        tok_ids_u16, clause_lens, seam_prev3_u16,
        tok_emb, pos_emb, len_emb, z_subslots, z_global,
        seam_emb0, seam_emb1, seam_emb2, x_out, n_clauses, d1
    );
}

void biuice_cuda_clause32_embed_bwd_f32(
    const uint16_t* tok_ids_u16,
    const int32_t* clause_lens,
    const uint16_t* seam_prev3_u16,
    const float* dx_out,
    float* dtok_emb,
    float* dpos_emb,
    float* dlen_emb,
    float* dz_subslots,
    float* dz_global,
    float* dseam_emb0,
    float* dseam_emb1,
    float* dseam_emb2,
    int n_clauses,
    int d1)
{
    size_t total_md = (size_t)n_clauses * d1;
    if (total_md == 0) return;
    k_biuice_clause32_embed_bwd_f32<<<(int)((total_md + 255) / 256), 256>>>(
        tok_ids_u16, clause_lens, seam_prev3_u16, dx_out,
        dtok_emb, dpos_emb, dlen_emb, dz_subslots, dz_global,
        dseam_emb0, dseam_emb1, dseam_emb2, n_clauses, d1
    );
}

void biuice_cuda_clause_compact_embed_fwd_f32(
    const int32_t* compact_meta_i32,
    const uint16_t* compact_tok_u16,
    const uint16_t* seam_prev3_u16,
    const float* tok_emb,
    const float* pos_emb,
    const float* len_emb,
    const float* z_subslots,
    const float* z_global,
    const float* seam_emb0,
    const float* seam_emb1,
    const float* seam_emb2,
    float* x_out,
    int n_act_pad,
    int d1)
{
    size_t total = (size_t)n_act_pad * d1;
    if (total == 0) return;
    k_biuice_clause_compact_embed_fwd_f32<<<(int)((total + 255) / 256), 256>>>(
        compact_meta_i32, compact_tok_u16, seam_prev3_u16,
        tok_emb, pos_emb, len_emb, z_subslots, z_global,
        seam_emb0, seam_emb1, seam_emb2, x_out, n_act_pad, d1
    );
}

void biuice_cuda_clause_compact_embed_bwd_f32(
    const uint16_t* compact_tok_u16,
    const int32_t* clause_b_offs,
    const uint16_t* seam_prev3_u16,
    const float* dx_out,
    float* dtok_emb,
    float* dpos_emb,
    float* dlen_emb,
    float* dz_subslots,
    float* dz_global,
    float* dseam_emb0,
    float* dseam_emb1,
    float* dseam_emb2,
    int n_clauses,
    int d1)
{
    size_t total_md = (size_t)n_clauses * d1;
    if (total_md == 0) return;
    k_biuice_clause_compact_embed_bwd_f32<<<(int)((total_md + 255) / 256), 256>>>(
        compact_tok_u16, clause_b_offs, seam_prev3_u16, dx_out,
        dtok_emb, dpos_emb, dlen_emb, dz_subslots, dz_global,
        dseam_emb0, dseam_emb1, dseam_emb2, n_clauses, d1
    );
}

void biuice_cuda_warp32x32_bi_attn_fwd_f32(
    const float* qkv,
    const int32_t* clause_lens,
    float* out,
    float* lse_out,
    int n_clauses,
    int n_heads,
    float rope_base)
{
    int total_warps = n_clauses * n_heads;
    if (total_warps <= 0) return;
    k_biuice_warp32x32_bi_attn_fwd_f32<<<(total_warps + 3) / 4, 128>>>(
        qkv, clause_lens, nullptr, out, lse_out, n_clauses, n_heads, rope_base
    );
}

void biuice_cuda_warp32x32_bi_attn_bwd_f32(
    const float* qkv,
    const float* out,
    const float* dout,
    const float* lse,
    const int32_t* clause_lens,
    float* dqkv_out,
    int n_clauses,
    int n_heads,
    float rope_base)
{
    int total_warps = n_clauses * n_heads;
    if (total_warps <= 0) return;
    k_biuice_warp32x32_bi_attn_bwd_f32<<<(total_warps + 3) / 4, 128>>>(
        qkv, out, dout, lse, clause_lens, nullptr, dqkv_out, n_clauses, n_heads, rope_base
    );
}

void biuice_cuda_warp32x32_compact_bi_attn_fwd_f32(
    const float* qkv,
    const int32_t* clause_b_offs,
    float* out,
    float* lse_out,
    int n_clauses,
    int n_heads,
    float rope_base)
{
    int total_warps = n_clauses * n_heads;
    if (total_warps <= 0) return;
    k_biuice_warp32x32_bi_attn_fwd_f32<<<(total_warps + 3) / 4, 128>>>(
        qkv, nullptr, clause_b_offs, out, lse_out, n_clauses, n_heads, rope_base
    );
}

void biuice_cuda_warp32x32_compact_bi_attn_bwd_f32(
    const float* qkv,
    const float* out,
    const float* dout,
    const float* lse,
    const int32_t* clause_b_offs,
    float* dqkv_out,
    int n_clauses,
    int n_heads,
    float rope_base)
{
    int total_warps = n_clauses * n_heads;
    if (total_warps <= 0) return;
    k_biuice_warp32x32_bi_attn_bwd_f32<<<(total_warps + 3) / 4, 128>>>(
        qkv, out, dout, lse, nullptr, clause_b_offs, dqkv_out, n_clauses, n_heads, rope_base
    );
}

void biuice_cuda_masked_byte_ce_fwd_bwd_f32(
    const float* logits256,
    const uint8_t* targets_u8,
    const float* slot_weights,
    float loss_scale,
    int norm_by_total_bytes, // if >0, divides grad & loss by norm_by_total_bytes (exact MDLM NELBO!); else by sum_weight
    int compute_grad,
    float* dlogits_out,
    double* stats4_host_out,
    int total_slots)
{
    if (total_slots <= 0) {
        if (stats4_host_out != nullptr) {
            for (int k = 0; k < 4; ++k) stats4_host_out[k] = 0.0;
        }
        return;
    }
    double* d_stats = get_biuice_stats_dev();
    cudaMemsetAsync(d_stats, 0, 4 * sizeof(double), 0);

    int blocks = (total_slots + 3) / 4;
    k_biuice_masked_byte_ce_fwd_bwd_f32<<<blocks, 128>>>(
        logits256, targets_u8, slot_weights, compute_grad, dlogits_out, d_stats, total_slots
    );

    if (compute_grad && dlogits_out != nullptr) {
        size_t tot = (size_t)total_slots * 256;
        if (norm_by_total_bytes > 0) {
            double nb = (double)norm_by_total_bytes;
            galois_cuda_h2d(d_stats + 4, &nb, sizeof(double));
            k_biuice_scale_grad_by_stat_f32<<<(int)((tot + 255) / 256), 256>>>(
                dlogits_out, d_stats, 4, loss_scale, tot
            );
        } else {
            k_biuice_scale_grad_by_stat_f32<<<(int)((tot + 255) / 256), 256>>>(
                dlogits_out, d_stats, 1, loss_scale, tot
            );
        }
    }

    if (stats4_host_out != nullptr) {
        cudaMemcpy(stats4_host_out, d_stats, 4 * sizeof(double), cudaMemcpyDeviceToHost);
    }
}

double biuice_cuda_len32_ce_fwd_bwd_ex_f32(
    const float* len_logits32,
    const int32_t* target_lens,
    const float* valid_mask,
    float loss_scale,
    int compute_grad,
    int read_stats,
    float* dlen_out,
    double* sum_nll_out,
    int n_clauses)
{
    if (n_clauses <= 0) {
        if (sum_nll_out != nullptr) *sum_nll_out = 0.0;
        return 0.0;
    }
    double* d_stats = get_biuice_stats_dev();
    cudaMemsetAsync(d_stats, 0, 2 * sizeof(double), 0);

    int blocks = (n_clauses + 3) / 4;
    k_biuice_len32_ce_fwd_bwd_f32<<<blocks, 128>>>(
        len_logits32, target_lens, valid_mask, compute_grad, dlen_out, d_stats, n_clauses
    );
    if (compute_grad && dlen_out != nullptr) {
        size_t tot = (size_t)n_clauses * 32;
        k_biuice_scale_grad_by_stat_f32<<<(int)((tot + 255) / 256), 256>>>(
            dlen_out, d_stats, 1, loss_scale, tot
        );
    }
    if (!read_stats) {
        if (sum_nll_out != nullptr) *sum_nll_out = 0.0;
        return 0.0;
    }
    double h_stats[2] = {0.0, 0.0};
    cudaMemcpy(h_stats, d_stats, 2 * sizeof(double), cudaMemcpyDeviceToHost);
    if (sum_nll_out != nullptr) *sum_nll_out = h_stats[0];
    return h_stats[0] / ((h_stats[1] > 1e-12) ? h_stats[1] : 1.0);
}

double biuice_cuda_len32_ce_fwd_bwd_f32(
    const float* len_logits32,
    const int32_t* target_lens,
    const float* valid_mask,
    float loss_scale,
    int compute_grad,
    float* dlen_out,
    double* sum_nll_out,
    int n_clauses)
{
    return biuice_cuda_len32_ce_fwd_bwd_ex_f32(
        len_logits32, target_lens, valid_mask, loss_scale, compute_grad, 1,
        dlen_out, sum_nll_out, n_clauses
    );
}

void biuice_cuda_umes_state_read_f32(
    const float* q_read,
    const float* state_k,
    const float* state_v,
    float* y_out,
    int bsz,
    int w_blk)
{
    int total_warps = bsz * 4;
    if (total_warps <= 0 || w_blk <= 0) return;
    k_biuice_umes_state_read_f32<<<(total_warps + 3) / 4, 128>>>(
        q_read, state_k, state_v, y_out, bsz, w_blk
    );
}

void biuice_cuda_umes_state_commit_f32(
    const float* k_write,
    const float* v_write,
    const float* beta_raw,
    const float* slot_proto,
    const int32_t* blk_valid_len,
    float* state_k,
    float* state_v,
    int bsz,
    int w_blk)
{
    int total_warps = bsz * 4;
    if (total_warps <= 0 || w_blk <= 0) return;
    k_biuice_umes_state_commit_f32<<<(total_warps + 3) / 4, 128>>>(
        k_write, v_write, beta_raw, slot_proto, blk_valid_len, state_k, state_v, bsz, w_blk
    );
}

void biuice_cuda_predict_clause_lens_f32(
    const float* len_logits32,
    const int32_t* pinned_lens,
    int32_t* out_lens,
    uint16_t* init_tok_ids_u16,
    int min_len,
    int max_len,
    int n_clauses)
{
    if (n_clauses <= 0) return;
    k_biuice_predict_clause_lens_f32<<<(n_clauses + 3) / 4, 128>>>(
        len_logits32, pinned_lens, out_lens, init_tok_ids_u16, min_len, max_len, n_clauses
    );
}

void biuice_cuda_low_conf_remask_f32(
    const float* logits256,
    const int32_t* clause_lens,
    float remask_ratio,
    float temperature,
    uint64_t seed,
    int clauses_per_seq,
    uint16_t* tok_ids_u16,
    uint16_t* seam_prev3_u16,
    int n_clauses)
{
    if (n_clauses <= 0) return;
    k_biuice_low_conf_remask_f32<<<(n_clauses + 3) / 4, 128>>>(
        logits256, clause_lens, remask_ratio, temperature, seed, clauses_per_seq, tok_ids_u16, seam_prev3_u16, n_clauses
    );
}

void biuice_cuda_utf8_clause_decode_f32(
    const float* logits256,
    const int32_t* clause_lens,
    const uint16_t* tok_ids_u16,
    const uint8_t* pinned_bytes32,
    const uint8_t* is_pinned_clause,
    float temperature,
    uint64_t seed,
    uint8_t* out_bytes32,
    int32_t* out_eff_lens,
    int n_clauses)
{
    if (n_clauses <= 0) return;
    k_biuice_utf8_clause_decode_f32<<<(n_clauses + 3) / 4, 128>>>(
        logits256, clause_lens, tok_ids_u16, pinned_bytes32, is_pinned_clause,
        temperature, seed, out_bytes32, out_eff_lens, n_clauses
    );
}

void biuice_cuda_copy_d2d_f32(float* dst, const float* src, size_t n_floats) {
    if (dst != nullptr && src != nullptr && n_floats > 0) {
        cudaMemcpyAsync(dst, src, n_floats * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    }
}

void biuice_cuda_turbo_fourier_td_f32(
    const float* t_in,
    const float* d_in,
    float* feats_out,
    int n_rows)
{
    if (n_rows <= 0) return;
    k_biuice_turbo_fourier_td_f32<<<(n_rows + 255) / 256, 256>>>(t_in, d_in, feats_out, n_rows);
}

void biuice_cuda_turbo_mode_softmax_f32(
    const float* logits,
    float* probs_out,
    int n_rows,
    int k_hyp)
{
    if (n_rows <= 0 || k_hyp <= 0) return;
    k_biuice_turbo_mode_softmax_f32<<<(n_rows + 255) / 256, 256>>>(logits, probs_out, n_rows, k_hyp);
}

void biuice_cuda_turbo_mode_one_hot_f32(
    const float* logits,
    float* one_hot_out,
    float temperature,
    uint64_t seed,
    int n_rows,
    int k_hyp)
{
    if (n_rows <= 0 || k_hyp <= 0) return;
    k_biuice_turbo_mode_one_hot_f32<<<(n_rows + 255) / 256, 256>>>(
        logits, one_hot_out, temperature, seed, n_rows, k_hyp
    );
}

void biuice_cuda_turbo_sweep_update_f32(
    const float* e0_pred,
    const float* conf_logits,
    float* z_in_inout,
    float* z_sc_inout,
    float* t_cur_inout,
    float* d_cur_out,
    float* c_cur_inout,
    float d_step,
    float lock_conf_thresh,
    int has_prev_sc,
    int is_last_sweep,
    int n_rows,
    int n_blocks)
{
    int tot = n_rows * n_blocks;
    if (tot <= 0) return;
    k_biuice_turbo_sweep_update_f32<<<(tot + 255) / 256, 256>>>(
        e0_pred, conf_logits, z_in_inout, z_sc_inout,
        t_cur_inout, d_cur_out, c_cur_inout,
        d_step, lock_conf_thresh, has_prev_sc, is_last_sweep, n_rows, n_blocks
    );
}

void biuice_cuda_extract_block_tails_f32(
    const float* z_blk,
    float* f_init_out,
    int bsz,
    int w_blk,
    int d3)
{
    int tot = bsz * d3;
    if (tot <= 0) return;
    k_biuice_extract_block_tails_f32<<<(tot + 255) / 256, 256>>>(z_blk, f_init_out, bsz, w_blk, d3);
}

void biuice_cuda_shift_block_prev_f32(
    const float* z_blk,
    const float* f_init,
    float* z_prev_out,
    int bsz,
    int w_blk,
    int d3)
{
    size_t tot = (size_t)bsz * w_blk * d3;
    if (tot == 0) return;
    k_biuice_shift_block_prev_f32<<<(int)((tot + 255) / 256), 256>>>(z_blk, f_init, z_prev_out, bsz, w_blk, d3);
}

void biuice_cuda_pack_canvas_and_finit_f32(
    const float* e_src,
    const float* z_bos,
    const int32_t* flat_to_slot,
    const int32_t* blk_valid_len,
    float* e_canvas_out,
    float* f_init_out,
    int nm,
    int bsz,
    int blks_per_seq,
    int w_blk,
    int d3)
{
    int n_blks_tot = bsz * blks_per_seq;
    size_t canvas_f = (size_t)n_blks_tot * w_blk * d3;
    if (canvas_f > 0) {
        cudaMemsetAsync(e_canvas_out, 0, canvas_f * sizeof(float), 0);
    }
    size_t flat_f = (size_t)nm * d3;
    if (flat_f > 0) {
        k_biuice_pack_flat_to_canvas_f32<<<(int)((flat_f + 255) / 256), 256>>>(
            e_src, flat_to_slot, e_canvas_out, nm, d3
        );
    }
    size_t finit_f = (size_t)n_blks_tot * d3;
    if (finit_f > 0) {
        k_biuice_build_finit_from_canvas_f32<<<(int)((finit_f + 255) / 256), 256>>>(
            e_canvas_out, z_bos, blk_valid_len, f_init_out, bsz, blks_per_seq, w_blk, d3
        );
    }
}

void biuice_cuda_tile_mu_canvas_f32(
    const float* mu_sph,
    float* mu_canvas_out,
    int n_blks_tot,
    int w_blk,
    int d3)
{
    size_t tot = (size_t)n_blks_tot * w_blk * d3;
    if (tot == 0) return;
    k_biuice_tile_mu_canvas_f32<<<(int)((tot + 255) / 256), 256>>>(mu_sph, mu_canvas_out, n_blks_tot, w_blk, d3);
}

void biuice_cuda_gather_z_surf_fwd_f32(
    const float* z_sel_canvas,
    const float* e_true,
    const float* loss_w,
    const int32_t* flat_to_slot,
    float* z_surf_out,
    int nm,
    int d3)
{
    size_t tot = (size_t)nm * d3;
    if (tot == 0) return;
    k_biuice_gather_z_surf_fwd_f32<<<(int)((tot + 255) / 256), 256>>>(
        z_sel_canvas, e_true, loss_w, flat_to_slot, z_surf_out, nm, d3
    );
}

void biuice_cuda_scatter_dz_surf_bwd_f32(
    const float* dz_surf_tot,
    const float* loss_w,
    const int32_t* flat_to_slot,
    float* dz_sel_canvas_out,
    float* de_true_out,
    int nm,
    int n_rows_canvas,
    int d3)
{
    size_t c_tot = (size_t)n_rows_canvas * d3;
    if (c_tot > 0) {
        cudaMemsetAsync(dz_sel_canvas_out, 0, c_tot * sizeof(float), 0);
    }
    size_t tot = (size_t)nm * d3;
    if (tot > 0) {
        k_biuice_scatter_dz_surf_bwd_f32<<<(int)((tot + 255) / 256), 256>>>(
            dz_surf_tot, loss_w, flat_to_slot, dz_sel_canvas_out, de_true_out, nm, d3
        );
    }
}

void biuice_cuda_unpack_canvas_add_f32(
    const float* da_canvas,
    const int32_t* flat_to_slot,
    float* de_true_inout,
    int nm,
    int d3)
{
    size_t tot = (size_t)nm * d3;
    if (tot == 0) return;
    k_biuice_unpack_canvas_add_f32<<<(int)((tot + 255) / 256), 256>>>(
        da_canvas, flat_to_slot, de_true_inout, nm, d3
    );
}

void biuice_cuda_reduce_dmu_blocks_f32(
    const float* dmu_canvas,
    float* dmu_sph_out,
    int n_blks_tot,
    int w_blk,
    int max_w_blk,
    int d3)
{
    size_t max_tot = (size_t)max_w_blk * d3;
    if (max_tot > 0) {
        cudaMemsetAsync(dmu_sph_out, 0, max_tot * sizeof(float), 0);
    }
    int tot = w_blk * d3;
    if (tot > 0 && n_blks_tot > 0) {
        k_biuice_reduce_dmu_blocks_f32<<<(tot + 255) / 256, 256>>>(
            dmu_canvas, dmu_sph_out, n_blks_tot, w_blk, d3
        );
    }
}

void biuice_cuda_bpe_embed_fwd_f32(
    const uint16_t* tok_ids_u16,
    const int32_t* blk_valid_len,
    const float* tok_emb,
    const float* mask_emb,
    const float* pos_emb,
    float* x_out,
    int n_blks,
    int w_blk,
    int vocab_size,
    int dim)
{
    size_t tot = (size_t)n_blks * w_blk * dim;
    if (tot == 0) return;
    k_biuice_bpe_embed_fwd_f32<<<(int)((tot + 255) / 256), 256>>>(
        tok_ids_u16, blk_valid_len, tok_emb, mask_emb, pos_emb, x_out, n_blks, w_blk, vocab_size, dim
    );
}

void biuice_cuda_bpe_embed_bwd_f32(
    const uint16_t* tok_ids_u16,
    const int32_t* blk_valid_len,
    const float* dx_out,
    float* dtok_emb,
    float* dmask_emb,
    float* dpos_emb,
    int n_blks,
    int w_blk,
    int vocab_size,
    int dim)
{
    size_t tot = (size_t)n_blks * w_blk * dim;
    if (tot == 0) return;
    k_biuice_bpe_embed_bwd_f32<<<(int)((tot + 255) / 256), 256>>>(
        tok_ids_u16, blk_valid_len, dx_out, dtok_emb, dmask_emb, dpos_emb, n_blks, w_blk, vocab_size, dim
    );
}

void biuice_cuda_vocab_masked_ce_fwd_bwd_f32(
    const float* logits,
    const uint16_t* targets_u16,
    const float* slot_weights,
    float loss_scale,
    int norm_by_total_bytes,
    int compute_grad,
    float* dlogits_out,
    double* stats4_host_out,
    int total_slots,
    int vocab_size)
{
    if (total_slots <= 0 || vocab_size <= 0) {
        if (stats4_host_out != nullptr) {
            for (int k = 0; k < 4; ++k) stats4_host_out[k] = 0.0;
        }
        return;
    }
    double* d_stats = get_biuice_stats_dev();
    cudaMemsetAsync(d_stats, 0, 5 * sizeof(double), 0);

    k_biuice_vocab_masked_ce_fwd_bwd_f32<<<total_slots, 128>>>(
        logits, targets_u16, slot_weights, compute_grad, dlogits_out, d_stats, total_slots, vocab_size
    );

    if (compute_grad && dlogits_out != nullptr) {
        size_t tot = (size_t)total_slots * vocab_size;
        if (norm_by_total_bytes > 0) {
            double nb = (double)norm_by_total_bytes;
            cudaMemcpy(d_stats + 4, &nb, sizeof(double), cudaMemcpyHostToDevice);
            k_biuice_scale_grad_by_stat_f32<<<(int)((tot + 255) / 256), 256>>>(
                dlogits_out, d_stats, 4, loss_scale, tot
            );
        } else {
            k_biuice_scale_grad_by_stat_f32<<<(int)((tot + 255) / 256), 256>>>(
                dlogits_out, d_stats, 1, loss_scale, tot
            );
        }
    }

    if (stats4_host_out != nullptr) {
        cudaMemcpy(stats4_host_out, d_stats, 4 * sizeof(double), cudaMemcpyDeviceToHost);
    }
}

void biuice_cuda_bpe_unmask_step_f32(
    const float* logits,
    uint16_t* tok_ids_u16_inout,
    uint16_t* cand_tok_scratch,
    float* cand_conf_scratch,
    const int32_t* blk_valid_len,
    float temperature,
    uint64_t seed,
    int steps_remaining,
    int n_blks,
    int w_blk,
    int vocab_size)
{
    int total_slots = n_blks * w_blk;
    if (total_slots <= 0 || vocab_size <= 0) return;
    k_biuice_bpe_slot_best_f32<<<total_slots, 128>>>(
        logits, tok_ids_u16_inout, cand_tok_scratch, cand_conf_scratch, temperature, seed, total_slots, vocab_size
    );
    k_biuice_bpe_block_commit_quota_f32<<<n_blks, 64>>>(
        tok_ids_u16_inout, cand_tok_scratch, cand_conf_scratch, blk_valid_len, steps_remaining, n_blks, w_blk, vocab_size
    );
}

void biuice_cuda_masked_evidence_pool_fwd_f32(
    const uint16_t* compact_tok_u16,
    const int32_t* clause_b_offs,
    const float* obs_tok_emb,
    const float* obs_pos_emb,
    float* h_obs_out,
    float* vis_frac_out,
    int n_clauses,
    int d1)
{
    size_t total_md = (size_t)n_clauses * d1;
    if (total_md == 0) return;
    k_biuice_masked_evidence_pool_fwd_f32<<<(int)((total_md + 255) / 256), 256>>>(
        compact_tok_u16, clause_b_offs, obs_tok_emb, obs_pos_emb, h_obs_out, vis_frac_out, n_clauses, d1
    );
}

void biuice_cuda_masked_evidence_pool_bwd_f32(
    const uint16_t* compact_tok_u16,
    const int32_t* clause_b_offs,
    const float* dh_obs,
    float* dobs_tok_emb,
    float* dobs_pos_emb,
    int n_clauses,
    int d1)
{
    size_t total_md = (size_t)n_clauses * d1;
    if (total_md == 0) return;
    k_biuice_masked_evidence_pool_bwd_f32<<<(int)((total_md + 255) / 256), 256>>>(
        compact_tok_u16, clause_b_offs, dh_obs, dobs_tok_emb, dobs_pos_emb, n_clauses, d1
    );
}

void biuice_cuda_pack_evidence_canvas_f32(
    const float* mu_canvas,
    const float* e_obs,
    const float* vis_frac,
    const int32_t* flat_to_slot,
    float max_alpha,
    float inv_sweeps,
    float* e_obs_canvas_out,
    float* alpha_out,
    float* t_out,
    float* d_out,
    float* c_out,
    float* loss_w_out,
    float* valid_out,
    int nm,
    int n_rows_canvas,
    int d3)
{
    size_t c_tot = (size_t)n_rows_canvas * d3;
    if (c_tot > 0) {
        k_biuice_init_evidence_canvas_f32<<<(int)((c_tot + 255) / 256), 256>>>(
            mu_canvas, e_obs_canvas_out, alpha_out, t_out, d_out, c_out, loss_w_out, valid_out, n_rows_canvas, d3
        );
    }
    size_t m_tot = (size_t)nm * d3;
    if (m_tot > 0) {
        k_biuice_scatter_evidence_canvas_f32<<<(int)((m_tot + 255) / 256), 256>>>(
            e_obs, vis_frac, flat_to_slot, max_alpha, inv_sweeps,
            e_obs_canvas_out, alpha_out, t_out, d_out, c_out, loss_w_out, valid_out, nm, d3
        );
    }
}

void biuice_cuda_gather_evidence_canvas_bwd_f32(
    const float* de_obs_canvas,
    const int32_t* flat_to_slot,
    float* de_obs_out,
    int nm,
    int d3)
{
    size_t m_tot = (size_t)nm * d3;
    if (m_tot == 0) return;
    k_biuice_gather_evidence_canvas_bwd_f32<<<(int)((m_tot + 255) / 256), 256>>>(
        de_obs_canvas, flat_to_slot, de_obs_out, nm, d3
    );
}

void biuice_cuda_phase4_film_fwd_f32(
    const float* h_base,
    const uint8_t* targets_u8,
    const int32_t* compact_meta,
    const int32_t* clause_lens,
    const float* gate_emb,
    const float* shift_emb,
    float* h_coupled_out,
    float* tanh_g_out,
    int total_rows,
    int d1)
{
    size_t tot = (size_t)total_rows * d1;
    if (tot == 0) return;
    k_biuice_phase4_film_fwd_f32<<<(int)((tot + 255) / 256), 256>>>(
        h_base, targets_u8, compact_meta, clause_lens, gate_emb, shift_emb,
        h_coupled_out, tanh_g_out, total_rows, d1
    );
}

void biuice_cuda_phase4_film_bwd_f32(
    const float* dh_coupled,
    const float* h_base,
    const float* tanh_g,
    const uint8_t* targets_u8,
    const int32_t* compact_meta,
    const int32_t* clause_lens,
    float* dh_base_out,
    float* dgate_emb,
    float* dshift_emb,
    int total_rows,
    int d1)
{
    size_t tot = (size_t)total_rows * d1;
    if (tot == 0) return;
    k_biuice_phase4_film_bwd_f32<<<(int)((tot + 255) / 256), 256>>>(
        dh_coupled, h_base, tanh_g, targets_u8, compact_meta, clause_lens,
        dh_base_out, dgate_emb, dshift_emb, total_rows, d1
    );
}

void biuice_cuda_phase4_low_conf_remask_f32(
    const float* h_base,
    const float* gate_emb,
    const float* shift_emb,
    const float* w_byte_head,
    const int32_t* clause_lens,
    float remask_ratio,
    float temperature,
    uint64_t seed,
    int clauses_per_seq,
    uint16_t* tok_ids_u16,
    uint16_t* seam_prev3_u16,
    int n_clauses,
    int d1)
{
    if (n_clauses <= 0 || d1 <= 0) return;
    int warps_per_blk = 4;
    int grid = (n_clauses + warps_per_blk - 1) / warps_per_blk;
    size_t smem_bytes = (size_t)warps_per_blk * d1 * sizeof(float);
    k_biuice_phase4_low_conf_remask_f32<<<grid, warps_per_blk * 32, smem_bytes>>>(
        h_base, gate_emb, shift_emb, w_byte_head, clause_lens,
        remask_ratio, temperature, seed, clauses_per_seq,
        tok_ids_u16, seam_prev3_u16, n_clauses, d1
    );
}

void biuice_cuda_phase4_utf8_decode_f32(
    const float* h_base,
    const float* gate_emb,
    const float* shift_emb,
    const float* w_byte_head,
    const int32_t* clause_lens,
    const uint16_t* tok_ids_u16,
    const uint8_t* pinned_bytes32,
    const uint8_t* is_pinned_clause,
    float temperature,
    uint64_t seed,
    uint8_t* out_bytes32,
    int32_t* out_eff_lens,
    int n_clauses,
    int d1)
{
    if (n_clauses <= 0 || d1 <= 0) return;
    int warps_per_blk = 4;
    int grid = (n_clauses + warps_per_blk - 1) / warps_per_blk;
    size_t smem_bytes = (size_t)warps_per_blk * d1 * sizeof(float);
    k_biuice_phase4_utf8_decode_f32<<<grid, warps_per_blk * 32, smem_bytes>>>(
        h_base, gate_emb, shift_emb, w_byte_head, clause_lens,
        tok_ids_u16, pinned_bytes32, is_pinned_clause,
        temperature, seed, out_bytes32, out_eff_lens, n_clauses, d1
    );
}

} // extern "C"
