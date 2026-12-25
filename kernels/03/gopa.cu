// kernels/03/gopa.cu — GOPA (Gauge-Operator Predictive Architecture) CUDA C++ Dispatcher
//   - Clause Causal Attention Pooling & Quaternion-Block Sphere (S^3_2)^B Normalization
//   - Multi-Mode Spin(4) = SU(2)_L x SU(2)_R Gauge-Operator Head & Soft-Min Mixture Loss
//   - SIGReg Epps-Pulley 17-Point Characteristic Function Quadrature (Zero-EMA Non-Collapse)
//   - Reversible Shared-Bank 4-Expert Memory MoE + Sync-Free Bit-Exact Undo Rewind

#include "00/common.cuh"
#include "03/gopa/spin_operator.cuh"
#include "03/gopa/sigreg.cuh"
#include "03/gopa/rewind_moe4.cuh"

extern "C" {
void galois_cuda_linear_f32(const float* A, const float* B, float* C, int M, int K, int N);
void galois_cuda_linear_bwd_accum_f32(
    const float* dy, const float* x, const float* w,
    float* dx, float* dw, int M, int K, int N, float dx_beta);
}

static double* g_gopa_stats_dev = nullptr; // [16] doubles scratch
static float* g_gopa_ovw_dev = nullptr;    // [4] floats scratch

static inline double* get_gopa_stats_dev() {
    if (g_gopa_stats_dev == nullptr) {
        cudaMalloc((void**)&g_gopa_stats_dev, 16 * sizeof(double));
    }
    return g_gopa_stats_dev;
}

static inline float* get_gopa_ovw_dev() {
    if (g_gopa_ovw_dev == nullptr) {
        cudaMalloc((void**)&g_gopa_ovw_dev, 4 * sizeof(float));
    }
    return g_gopa_ovw_dev;
}

extern "C" {

void gopa_cuda_download_raw(void* host_dst, const void* dev_src, size_t n_bytes) {
    if (n_bytes > 0 && host_dst != nullptr && dev_src != nullptr) {
        cudaMemcpy(host_dst, dev_src, n_bytes, cudaMemcpyDeviceToHost);
    }
}

void gopa_cuda_memset_zero_raw(void* dev_ptr, size_t n_bytes) {
    if (n_bytes > 0 && dev_ptr != nullptr) {
        cudaMemsetAsync(dev_ptr, 0, n_bytes, 0);
    }
}

void gopa_cuda_clause_attn_pool_fwd_f32(
    const float* w_in,
    const float* q_pool,
    const float* b_slot,
    const int32_t* d_macro_word_offs,
    const int32_t* d_word_slot,
    float* pooled_out,
    float* alpha_out,
    int n_macros,
    int d2)
{
    if (n_macros <= 0 || d2 <= 0) return;
    int threads = 128; // 4 warps/block
    int blocks = (n_macros + 3) / 4;
    k_gopa_clause_attn_pool_fwd_f32<<<blocks, threads>>>(
        w_in, q_pool, b_slot, d_macro_word_offs, d_word_slot,
        pooled_out, alpha_out, n_macros, d2
    );
}

void gopa_cuda_clause_attn_pool_bwd_f32(
    const float* dpooled,
    const float* w_in,
    const float* q_pool,
    const float* alpha_in,
    const int32_t* d_macro_word_offs,
    const int32_t* d_word_slot,
    float* dw_in,
    float* dq_pool,
    float* db_slot,
    int n_macros,
    int n_words,
    int d2)
{
    if (n_words > 0 && d2 > 0) {
        cudaMemsetAsync(dw_in, 0, (size_t)n_words * d2 * sizeof(float), 0);
    }
    if (n_macros <= 0 || d2 <= 0) return;
    int threads = 128;
    int blocks = (n_macros + 3) / 4;
    k_gopa_clause_attn_pool_bwd_f32<<<blocks, threads>>>(
        dpooled, w_in, q_pool, alpha_in, d_macro_word_offs, d_word_slot,
        dw_in, dq_pool, db_slot, n_macros, d2
    );
}

void gopa_cuda_sphere2_norm_fwd_f32(
    const float* u_in,
    float* e_out,
    int n_blocks_tot)
{
    if (n_blocks_tot <= 0) return;
    if (g_use_fast_gemm) {
        k_gopa_sphere2_norm_fwd_fast_f32<<<(n_blocks_tot + 255) / 256, 256>>>(
            u_in, e_out, n_blocks_tot
        );
    } else {
        k_gopa_sphere2_norm_fwd_f32<<<(n_blocks_tot + 255) / 256, 256>>>(
            u_in, e_out, n_blocks_tot
        );
    }
}

void gopa_cuda_sphere2_norm_bwd_f32(
    const float* u_in,
    const float* de_in,
    float* du_out,
    int n_blocks_tot)
{
    if (n_blocks_tot <= 0) return;
    if (g_use_fast_gemm) {
        k_gopa_sphere2_norm_bwd_fast_f32<<<(n_blocks_tot + 255) / 256, 256>>>(
            u_in, de_in, du_out, n_blocks_tot
        );
    } else {
        k_gopa_sphere2_norm_bwd_f32<<<(n_blocks_tot + 255) / 256, 256>>>(
            u_in, de_in, du_out, n_blocks_tot
        );
    }
}

void gopa_cuda_spin4_operator_fwd_f32(
    const float* z_in,
    const float* op_raw,
    const float* gamma,
    float* e_hat_out,
    int n_rows,
    int k_hyp,
    int n_blocks)
{
    int total = n_rows * n_blocks;
    if (total <= 0 || k_hyp <= 0) return;
    if (g_use_fast_gemm) {
        k_gopa_spin4_operator_fwd_fast_f32<<<(total + 255) / 256, 256>>>(
            z_in, op_raw, gamma, e_hat_out, n_rows, k_hyp, n_blocks
        );
    } else {
        k_gopa_spin4_operator_fwd_f32<<<(total + 255) / 256, 256>>>(
            z_in, op_raw, gamma, e_hat_out, n_rows, k_hyp, n_blocks
        );
    }
}

void gopa_cuda_spin4_operator_bwd_f32(
    const float* z_in,
    const float* op_raw,
    const float* gamma,
    const float* de_hat,
    float* dz_in,
    float* dop_raw,
    float* dgamma,
    int n_rows,
    int k_hyp,
    int n_blocks)
{
    int total = n_rows * n_blocks;
    if (total <= 0 || k_hyp <= 0) return;
    if (g_use_fast_gemm) {
        k_gopa_spin4_operator_bwd_fast_f32<<<(total + 255) / 256, 256>>>(
            z_in, op_raw, gamma, de_hat, dz_in, dop_raw, dgamma, n_rows, k_hyp, n_blocks
        );
    } else {
        k_gopa_spin4_operator_bwd_f32<<<(total + 255) / 256, 256>>>(
            z_in, op_raw, gamma, de_hat, dz_in, dop_raw, dgamma, n_rows, k_hyp, n_blocks
        );
    }
}

void gopa_cuda_mixture_loss_fwd_bwd_f32(
    const float* e_hat,
    const float* e_target,
    const float* mode_logits,
    const float* valid_mask,
    float tau_op,
    float bal_weight,
    float loss_scale,
    int compute_grad,
    float* pi_out,
    float* resp_out,
    float* de_hat,
    float* dmode_logits,
    double* out_lop,
    double* out_lbal,
    int n_rows,
    int k_hyp,
    int d3)
{
    if (n_rows <= 0 || k_hyp <= 0 || d3 <= 0) {
        if (out_lop) *out_lop = 0.0;
        if (out_lbal) *out_lbal = 0.0;
        return;
    }
    double* d_stats = get_gopa_stats_dev();
    cudaMemsetAsync(d_stats, 0, (2 + k_hyp) * sizeof(double), 0);

    int threads = 128; // 4 warps/block
    int blocks = (n_rows + 3) / 4;
    if (g_use_fast_gemm) {
        k_gopa_mixture_pass1_fast_f32<<<blocks, threads>>>(
            e_hat, e_target, mode_logits, valid_mask, tau_op,
            pi_out, resp_out, d_stats, n_rows, k_hyp, d3
        );
        if (compute_grad && de_hat != nullptr && dmode_logits != nullptr) {
            k_gopa_mixture_pass2_bwd_fast_f32<<<blocks, threads>>>(
                e_hat, e_target, pi_out, resp_out, valid_mask, d_stats,
                tau_op, bal_weight, loss_scale, de_hat, dmode_logits,
                n_rows, k_hyp, d3
            );
        }
    } else {
        k_gopa_mixture_pass1_f32<<<blocks, threads>>>(
            e_hat, e_target, mode_logits, valid_mask, tau_op,
            pi_out, resp_out, d_stats, n_rows, k_hyp, d3
        );
        if (compute_grad && de_hat != nullptr && dmode_logits != nullptr) {
            k_gopa_mixture_pass2_bwd_f32<<<blocks, threads>>>(
                e_hat, e_target, pi_out, resp_out, valid_mask, d_stats,
                tau_op, bal_weight, loss_scale, de_hat, dmode_logits,
                n_rows, k_hyp, d3
            );
        }
    }

    if (out_lop != nullptr || out_lbal != nullptr) {
        double h_stats[10] = {0.0};
        int copy_cnt = (2 + k_hyp <= 10) ? (2 + k_hyp) : 10;
        cudaMemcpy(h_stats, d_stats, copy_cnt * sizeof(double), cudaMemcpyDeviceToHost);

        double n_val = (h_stats[1] > 1.0) ? h_stats[1] : 1.0;
        double mean_lop = h_stats[0] / n_val;
        double l_bal = 0.0;
        if (k_hyp > 1) {
            double kd = (double)k_hyp;
            for (int k = 0; k < k_hyp && (2 + k) < copy_cnt; ++k) {
                double pbar = h_stats[2 + k] / n_val;
                l_bal += kd * pbar * log(kd * pbar + 1e-12);
            }
        }
        if (out_lop) *out_lop = mean_lop;
        if (out_lbal) *out_lbal = l_bal;
    }
}

double gopa_cuda_sigreg_ep17_fwd_bwd_f32(
    const float* x_in,
    const float* u_mat,
    const float* valid_mask,
    float loss_scale,
    int compute_grad,
    int read_loss,
    float* proj_scratch,
    float* dproj_scratch,
    float* dx_inout,
    int n_rows,
    int d3,
    int d_u)
{
    if (n_rows <= 0 || d3 <= 0 || d_u <= 0) return 0.0;

    double* d_loss = get_gopa_stats_dev();
    cudaMemsetAsync(d_loss, 0, sizeof(double), 0);

    if (g_use_fast_gemm) {
        galois_cuda_linear_f32(x_in, u_mat, proj_scratch, n_rows, d3, d_u);
        k_gopa_sigreg_ep17_fwd_bwd_fast_f32<<<d_u, 128>>>(
            proj_scratch, valid_mask, loss_scale, compute_grad,
            dproj_scratch, d_loss, n_rows, d_u
        );
        if (compute_grad && dx_inout != nullptr && dproj_scratch != nullptr) {
            galois_cuda_linear_bwd_accum_f32(
                dproj_scratch, nullptr, u_mat, dx_inout, nullptr, n_rows, d3, d_u, 1.0f
            );
        }
    } else {
        int tot_proj = n_rows * d_u;
        k_gopa_sigreg_proj_fwd_f32<<<(tot_proj + 255) / 256, 256>>>(
            x_in, u_mat, proj_scratch, n_rows, d3, d_u
        );
        k_gopa_sigreg_ep17_fwd_bwd_f32<<<d_u, 128>>>(
            proj_scratch, valid_mask, loss_scale, compute_grad,
            dproj_scratch, d_loss, n_rows, d_u
        );
        if (compute_grad && dx_inout != nullptr && dproj_scratch != nullptr) {
            int tot_x = n_rows * d3;
            k_gopa_sigreg_backproj_add_f32<<<(tot_x + 255) / 256, 256>>>(
                dproj_scratch, u_mat, dx_inout, n_rows, d3, d_u
            );
        }
    }

    double h_loss = 0.0;
    if (read_loss) {
        cudaMemcpy(&h_loss, d_loss, sizeof(double), cudaMemcpyDeviceToHost);
    }
    return h_loss;
}

float gopa_cuda_revbank_step_fwd_f32(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* theta_qaks,
    const float* router_logits,
    const float* write_raw,
    const float* beta_write_loop,
    float* bk,
    float* bv,
    float* mass,
    float* util,
    int32_t* pos,
    int32_t* act_count,
    float* btpr,
    int undo_idx,
    int record_undo,
    int32_t* undo_assign,
    float* undo_k_old,
    float* undo_v_old,
    float* undo_mass_old,
    float* undo_util_old,
    int32_t* undo_pos_old,
    float* undo_btpr_old,
    float* y_out,
    float* probs4_out,
    int virtual_pos,
    int n_heads)
{
    if (n_heads <= 0) return 0.0f;
    float* d_ovw = get_gopa_ovw_dev();
    cudaMemsetAsync(d_ovw, 0, sizeof(float), 0);

    k_gopa_revbank_step_fwd_f32<<<n_heads, 256>>>(
        q_in, k_in, v_in, theta_qaks, router_logits, write_raw, beta_write_loop,
        bk, bv, mass, util, pos, act_count, btpr,
        undo_idx, record_undo,
        undo_assign, undo_k_old, undo_v_old, undo_mass_old, undo_util_old, undo_pos_old, undo_btpr_old,
        y_out, probs4_out, d_ovw, virtual_pos, n_heads
    );

    float h_ovw = 0.0f;
    cudaMemcpy(&h_ovw, d_ovw, sizeof(float), cudaMemcpyDeviceToHost);
    return h_ovw;
}

void gopa_cuda_revbank_rewind_f32(
    float* bk,
    float* bv,
    float* mass,
    float* util,
    int32_t* pos,
    int32_t* act_count,
    float* btpr,
    const int32_t* undo_assign,
    const float* undo_k_old,
    const float* undo_v_old,
    const float* undo_mass_old,
    const float* undo_util_old,
    const int32_t* undo_pos_old,
    const float* undo_btpr_old,
    int cur_undo_ptr,
    int target_undo_ptr,
    int n_heads)
{
    if (n_heads <= 0 || cur_undo_ptr <= target_undo_ptr) return;
    k_gopa_revbank_rewind_f32<<<n_heads, 256>>>(
        bk, bv, mass, util, pos, act_count, btpr,
        undo_assign, undo_k_old, undo_v_old, undo_mass_old, undo_util_old, undo_pos_old, undo_btpr_old,
        cur_undo_ptr, target_undo_ptr, n_heads
    );
}

void gopa_cuda_mode_mix_fwd_f32(
    const float* e_hat,
    const float* weights,
    float* u_mix_out,
    int n_rows,
    int k_hyp,
    int d3)
{
    int tot = n_rows * d3;
    if (tot <= 0 || k_hyp <= 0) return;
    if (g_use_fast_gemm) {
        k_gopa_mode_mix_fwd_fast_f32<<<(tot + 255) / 256, 256>>>(
            e_hat, weights, u_mix_out, n_rows, k_hyp, d3
        );
    } else {
        k_gopa_mode_mix_fwd_f32<<<(tot + 255) / 256, 256>>>(
            e_hat, weights, u_mix_out, n_rows, k_hyp, d3
        );
    }
}

void gopa_cuda_mode_mix_bwd_f32(
    const float* du_mix,
    const float* e_hat,
    const float* weights,
    const float* e_target_sg,
    int is_posterior,
    float tau_op,
    float* de_hat_inout,
    float* dlogits_inout,
    int n_rows,
    int k_hyp,
    int d3)
{
    if (n_rows <= 0 || k_hyp <= 0 || d3 <= 0) return;
    int threads = 128; // 4 warps/block
    int blocks = (n_rows + 3) / 4;
    if (g_use_fast_gemm) {
        k_gopa_mode_mix_bwd_fast_f32<<<blocks, threads>>>(
            du_mix, e_hat, weights, e_target_sg, is_posterior, tau_op,
            de_hat_inout, dlogits_inout, n_rows, k_hyp, d3
        );
    } else {
        k_gopa_mode_mix_bwd_f32<<<blocks, threads>>>(
            du_mix, e_hat, weights, e_target_sg, is_posterior, tau_op,
            de_hat_inout, dlogits_inout, n_rows, k_hyp, d3
        );
    }
}

void gopa_cuda_scale_rows_f32(
    const float* x_in,
    const float* row_scales,
    float* y_out,
    int n_rows,
    int dim)
{
    int tot = n_rows * dim;
    if (tot <= 0) return;
    k_gopa_scale_rows_f32<<<(tot + 255) / 256, 256>>>(x_in, row_scales, y_out, n_rows, dim);
}

void gopa_cuda_blend_rows_f32(
    const float* a_in,
    const float* b_in,
    const float* choose_b,
    float* y_out,
    int n_rows,
    int dim)
{
    int tot = n_rows * dim;
    if (tot <= 0) return;
    k_gopa_blend_rows_f32<<<(tot + 255) / 256, 256>>>(a_in, b_in, choose_b, y_out, n_rows, dim);
}

void gopa_cuda_mode_st1hot_fwd_f32(
    const float* e_hat,
    const float* weights,
    float* z_hard_out,
    int n_rows,
    int k_hyp,
    int d3)
{
    int tot = n_rows * d3;
    if (tot <= 0 || k_hyp <= 0) return;
    k_gopa_mode_st1hot_fwd_f32<<<(tot + 255) / 256, 256>>>(
        e_hat, weights, z_hard_out, n_rows, k_hyp, d3
    );
}

void gopa_cuda_verifier_infonce_fwd_bwd_f32(
    const float* gram,
    const float* valid_mask,
    float tau_ver,
    float loss_scale,
    int compute_grad,
    float* dgram_out,
    double* out_loss,
    int n_rows,
    int d3)
{
    if (n_rows <= 0 || d3 <= 0) {
        if (out_loss) *out_loss = 0.0;
        return;
    }
    double* d_stats = get_gopa_stats_dev();
    cudaMemsetAsync(d_stats, 0, 2 * sizeof(double), 0);

    double inv_tau_d3 = 1.0 / ((double)tau_ver * (double)d3);
    int threads = 128; // 4 warps/block
    int blocks = (n_rows + 3) / 4;
    k_gopa_verifier_infonce_pass1_f32<<<blocks, threads>>>(
        gram, valid_mask, inv_tau_d3, d_stats, n_rows
    );
    if (compute_grad && dgram_out != nullptr) {
        k_gopa_verifier_infonce_pass2_f32<<<blocks, threads>>>(
            gram, valid_mask, d_stats, inv_tau_d3, (double)loss_scale, dgram_out, n_rows
        );
    }
    if (out_loss != nullptr) {
        double h_stats[2] = {0.0, 0.0};
        cudaMemcpy(h_stats, d_stats, 2 * sizeof(double), cudaMemcpyDeviceToHost);
        double denom = (h_stats[1] > 1.0) ? h_stats[1] : 1.0;
        *out_loss = h_stats[0] / denom;
    }
}

} // extern "C"
