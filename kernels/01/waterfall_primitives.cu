// kernels/01/waterfall_primitives.cu — Galois-01 FFI Entry Points for Batched Ops, Byte-Conv4 Embed/CE & Multi-Head GRU Scan
#include "01/primitives/batched_ops.cuh"
#include "01/primitives/embed_ce.cuh"
#include "01/primitives/gru_scan.cuh"

using namespace g01_prim;

extern "C" {

void galois_cuda_batched_linear_f32(
    const float* A, const float* W, float* C,
    int batch_k, int M, int K_in, int N)
{
    const float alpha = 1.0f, beta = 0.0f;
    if (g_use_fast_gemm && (N % 8 == 0) && (K_in % 8 == 0) && (size_t)batch_k * M * K_in * N >= 2000000ULL) {
        __nv_bfloat16* bf_a = ensure_buf(s_blinear_a, s_blinear_a_cap, (size_t)batch_k * M * K_in);
        __nv_bfloat16* bf_w = ensure_buf(s_blinear_b, s_blinear_b_cap, (size_t)batch_k * N * K_in);
        cast_f32_to_bf16(A, bf_a, (size_t)batch_k * M * K_in);
        cast_f32_to_bf16(W, bf_w, (size_t)batch_k * N * K_in);
        cublasGemmStridedBatchedEx(
            get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K_in, &alpha,
            bf_w, CUDA_R_16BF, K_in, (long long)N * K_in,
            bf_a, CUDA_R_16BF, K_in, (long long)M * K_in,
            &beta,
            C, CUDA_R_32F, N, (long long)M * N,
            batch_k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        cublasSgemmStridedBatched(
            get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K_in, &alpha,
            W, K_in, (long long)N * K_in,
            A, K_in, (long long)M * K_in,
            &beta,
            C, N, (long long)M * N,
            batch_k);
    }
}

void galois_cuda_batched_linear_bwd_f32(
    const float* dy, const float* x, const float* w,
    float* dx, float* dw,
    int batch_k, int M, int K_in, int N, float dx_beta)
{
    const float alpha = 1.0f, beta1 = 1.0f;
    if (g_use_fast_gemm && (N % 8 == 0) && (K_in % 8 == 0) && (size_t)batch_k * M * K_in * N >= 2000000ULL) {
        __nv_bfloat16* bf_dy = ensure_buf(s_blinear_a, s_blinear_a_cap, (size_t)batch_k * M * N);
        cast_f32_to_bf16(dy, bf_dy, (size_t)batch_k * M * N);
        if (dx != nullptr) {
            __nv_bfloat16* bf_w = ensure_buf(s_blinear_b, s_blinear_b_cap, (size_t)batch_k * N * K_in);
            cast_f32_to_bf16(w, bf_w, (size_t)batch_k * N * K_in);
            cublasGemmStridedBatchedEx(
                get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                K_in, M, N, &alpha,
                bf_w, CUDA_R_16BF, K_in, (long long)N * K_in,
                bf_dy, CUDA_R_16BF, N, (long long)M * N,
                &dx_beta,
                dx, CUDA_R_32F, K_in, (long long)M * K_in,
                batch_k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        if (dw != nullptr) {
            __nv_bfloat16* bf_x = ensure_buf(s_blinear_b, s_blinear_b_cap, (size_t)batch_k * M * K_in);
            cast_f32_to_bf16(x, bf_x, (size_t)batch_k * M * K_in);
            cublasGemmStridedBatchedEx(
                get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                K_in, N, M, &alpha,
                bf_x, CUDA_R_16BF, K_in, (long long)M * K_in,
                bf_dy, CUDA_R_16BF, N, (long long)M * N,
                &beta1,
                dw, CUDA_R_32F, K_in, (long long)N * K_in,
                batch_k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    } else {
        if (dx != nullptr) {
            cublasSgemmStridedBatched(
                get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                K_in, M, N, &alpha,
                w, K_in, (long long)N * K_in,
                dy, N, (long long)M * N,
                &dx_beta,
                dx, K_in, (long long)M * K_in,
                batch_k);
        }
        if (dw != nullptr) {
            cublasSgemmStridedBatched(
                get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                K_in, N, M, &alpha,
                x, K_in, (long long)M * K_in,
                dy, N, (long long)M * N,
                &beta1,
                dw, K_in, (long long)N * K_in,
                batch_k);
        }
    }
}

void galois_cuda_batched_rmsnorm_fwd_f32(
    const float* x, const float* gamma, float* y, float* rstd_out,
    int K_ag, int M, int D, float eps)
{
    k_batched_rmsnorm_fwd_f32<<<K_ag * M, 256>>>(x, gamma, y, rstd_out, K_ag, M, D, eps);
}

void galois_cuda_batched_rmsnorm_bwd_f32(
    const float* dy, const float* x, const float* gamma, const float* rstd,
    float* dx, float* dgamma, int K_ag, int M, int D, float dx_beta)
{
    k_batched_rmsnorm_bwd_dx_f32<<<K_ag * M, 256>>>(dy, x, gamma, rstd, dx, K_ag, M, D, dx_beta);
    k_batched_rmsnorm_bwd_dgamma_f32<<<K_ag, D>>>(dy, x, rstd, dgamma, K_ag, M, D);
}

void galois_cuda_rnn_swiglu_fwd_f32(const float* gu, float* y, int rows, int d_ffn) {
    int tot = rows * d_ffn;
    k_swiglu_fwd_f32<<<(tot + 255) / 256, 256>>>(gu, y, rows, d_ffn);
}

void galois_cuda_rnn_swiglu_bwd_f32(const float* gu, const float* dy, float* dgu, int rows, int d_ffn) {
    int tot = rows * d_ffn;
    k_swiglu_bwd_f32<<<(tot + 255) / 256, 256>>>(gu, dy, dgu, rows, d_ffn);
}

void galois_cuda_rnn_vec_add_f32(const float* a, const float* b, float* out, size_t n) {
    k_vec_add_f32<<<(unsigned)((n + 255) / 256), 256>>>(a, b, out, n);
}

void galois_cuda_delta_embed_conv4_fwd_f32(
    const float* tokens_dev, const float* emb, const float* conv_w, const float* conv_b,
    const float* role_vec, float* out, int N_seq, int T, int D)
{
    k_shared_embed_conv4_fwd_f32<<<N_seq * T, 256>>>(tokens_dev, emb, conv_w, conv_b, role_vec, out, N_seq, T, D);
}

void galois_cuda_delta_embed_conv4_bwd_f32(
    const float* tokens_dev, const float* emb, const float* conv_w, const float* dy,
    float* demb, float* dconv_w, float* dconv_b, float* drole_vec, int N_seq, int T, int D)
{
    int tiles = (N_seq < 64) ? (N_seq > 1 ? N_seq : 1) : 64;
    dim3 grid((D + 255) / 256, tiles);
    k_shared_embed_conv4_bwd_f32<<<grid, 256>>>(
        tokens_dev, emb, conv_w, dy, demb, dconv_w, dconv_b, drole_vec, N_seq, T, D);
}

void galois_cuda_delta_weighted_ce_256_f32(
    const float* logits, const float* targets_dev, const float* row_weights,
    float* per_row_nll_out, float* dlogits_out, double* loss_acc_out,
    int rows, int vocab, float inv_rows, float grad_scale)
{
    k_weighted_ce_256_f32<<<rows, 32>>>(
        logits, targets_dev, row_weights, per_row_nll_out, dlogits_out, loss_acc_out,
        rows, vocab, inv_rows, grad_scale);
}

void galois_cuda_extrap_gru_scan_d_fwd_f32(
    const float* wx, const float* r_gru, const float* b_gru_base, const float* dbgru_k,
    float* h_prev_tape, float* gate_tape, float* h_out,
    int B, int K, int T, int D, float clock_span)
{
    int n_seq = B * K;
    if (D == 128) {
        k_extrap_gru_scan_fwd_t<4><<<(n_seq + 7) / 8, 256>>>(
            wx, r_gru, b_gru_base, dbgru_k, h_prev_tape, gate_tape, h_out, B, K, T, clock_span);
    } else {
        k_extrap_gru_scan_fwd_t<8><<<(n_seq + 7) / 8, 256>>>(
            wx, r_gru, b_gru_base, dbgru_k, h_prev_tape, gate_tape, h_out, B, K, T, clock_span);
    }
}

void galois_cuda_extrap_gru_scan_d_bwd_f32(
    const float* r_gru, const float* h_prev_tape, const float* gate_tape, const float* dh_out,
    float* dwx_out, float* dr_gru, float* db_gru_base, float* ddbgru_k_out,
    int B, int K, int T, int D)
{
    int n_seq = B * K;
    int rows = n_seq * T;
    float* dru_t = ensure_buf(s_ext_dru, s_ext_dru_cap, (size_t)rows * (size_t)D);
    int tiles = (rows >= 2048) ? 16 : 1;
    dim3 grid_dw(32, tiles);

    if (D == 128) {
        k_extrap_gru_scan_bwd_t<4><<<(n_seq + 7) / 8, 256>>>(
            r_gru, h_prev_tape, gate_tape, dh_out, dwx_out, dru_t, B, K, T);
        if (dr_gru != nullptr && db_gru_base != nullptr) {
            k_extrap_gru_rec_dw_t<4><<<grid_dw, 32>>>(h_prev_tape, dwx_out, dru_t, dr_gru, db_gru_base, rows);
        }
        if (ddbgru_k_out != nullptr) {
            k_extrap_dbgru_k_dw_t<4><<<K, 128>>>(dwx_out, ddbgru_k_out, B, K, T);
        }
    } else {
        k_extrap_gru_scan_bwd_t<8><<<(n_seq + 7) / 8, 256>>>(
            r_gru, h_prev_tape, gate_tape, dh_out, dwx_out, dru_t, B, K, T);
        if (dr_gru != nullptr && db_gru_base != nullptr) {
            k_extrap_gru_rec_dw_t<8><<<grid_dw, 64>>>(h_prev_tape, dwx_out, dru_t, dr_gru, db_gru_base, rows);
        }
        if (ddbgru_k_out != nullptr) {
            k_extrap_dbgru_k_dw_t<8><<<K, 256>>>(dwx_out, ddbgru_k_out, B, K, T);
        }
    }
}

void galois_cuda_extrap_gru_scan_fwd_f32(
    const float* wx, const float* r_gru, const float* b_gru_base, const float* dbgru_k,
    float* h_prev_tape, float* gate_tape, float* h_out,
    int B, int K, int T, float clock_span)
{
    galois_cuda_extrap_gru_scan_d_fwd_f32(
        wx, r_gru, b_gru_base, dbgru_k, h_prev_tape, gate_tape, h_out, B, K, T, 256, clock_span);
}

void galois_cuda_extrap_gru_scan_bwd_f32(
    const float* r_gru, const float* h_prev_tape, const float* gate_tape, const float* dh_out,
    float* dwx_out, float* dr_gru, float* db_gru_base, float* ddbgru_k_out,
    int B, int K, int T)
{
    galois_cuda_extrap_gru_scan_d_bwd_f32(
        r_gru, h_prev_tape, gate_tape, dh_out, dwx_out, dr_gru, db_gru_base, ddbgru_k_out, B, K, T, 256);
}

void galois_cuda_extrap_scale_add_fwd_f32(
    const float* h_in, const float* bus_proj, const float* gamma_bus, float* out,
    int rows, int D)
{
    size_t tot = (size_t)rows * D;
    k_extrap_scale_add_fwd_f32<<<(unsigned int)((tot + 255) / 256), 256>>>(h_in, bus_proj, gamma_bus, out, rows, D);
}

void galois_cuda_extrap_scale_bwd_f32(
    const float* dout, const float* bus_proj, const float* gamma_bus,
    float* dbus_proj_out, float* dgamma_accum,
    int rows, int D)
{
    int tiles = (rows >= 1024) ? 32 : 1;
    dim3 grid((D + 255) / 256, tiles);
    k_extrap_scale_bwd_f32<<<grid, 256>>>(dout, bus_proj, gamma_bus, dbus_proj_out, dgamma_accum, rows, D);
}

} // extern "C"
