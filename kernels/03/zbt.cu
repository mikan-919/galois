// kernels/03/zbt.cu — ZBT v0.2 (Zero-Backprop Titans & Continuum Plasticity) CUDA C++ Dispatcher
//   - Zero-Allocation Steady-State Workspace (`ZbtCudaScratch`) for O(1) Flat Streaming VRAM (Gate Z4 & G3-5)
//   - Power-Iteration Covariance Subspace Extraction (`zbt_cuda_power_iter_subspace_f32`)
//   - Dense & Exact C x C Factored Nullspace-Projected Quintic NS5(beta=3.4445) (`zbt_cuda_factored_nullspace_ns5_f32`)
//   - Fused Zero-Materialization Factored Clock-1 Step (`zbt_cuda_factored_clock1_step_f32`)
//   - Subspace-Split Spherical Geodesic Clock-2 Sleep Merge (`zbt_cuda_clock2_split_sleep_merge_f32`)
//   - Galois-03 Zero-Sync Byte-to-Word Reduction & Active-Support Nibble-DFA Row Masking

#include "03/zbt/nullspace_ns5.cuh"

extern size_t g_live_pool_bytes;
extern size_t g_free_pool_bytes;

struct ZbtCudaScratch {
    float* mat_a = nullptr;
    size_t cap_a = 0;
    float* mat_b = nullptr;
    size_t cap_b = 0;
    float* sq_a = nullptr;
    size_t cap_sq_a = 0;
    float* sq_b = nullptr;
    size_t cap_sq_b = 0;
    float* sq_c = nullptr;
    size_t cap_sq_c = 0;
    float* proj = nullptr;
    size_t cap_proj = 0;
    float* fac_et = nullptr;
    size_t cap_fac_et = 0;
    float* fac_qe = nullptr;
    size_t cap_fac_qe = 0;
    float* fac_xt = nullptr;
    size_t cap_fac_xt = 0;
    float* fac_qx = nullptr;
    size_t cap_fac_qx = 0;
    float* fac_k1 = nullptr;
    size_t cap_fac_k1 = 0;
    float* fac_k2 = nullptr;
    size_t cap_fac_k2 = 0;
    double* stats = nullptr;

    size_t allocated_bytes() const {
        size_t total_f32 = cap_a + cap_b + cap_sq_a + cap_sq_b + cap_sq_c + cap_proj
            + cap_fac_et + cap_fac_qe + cap_fac_xt + cap_fac_qx + cap_fac_k1 + cap_fac_k2;
        return total_f32 * sizeof(float) + ((stats != nullptr) ? (8 * sizeof(double)) : 0);
    }

    static void ensure_f32(float*& ptr, size_t& cap, size_t need) {
        if (need <= cap) return;
        if (ptr != nullptr) cudaFree(ptr);
        size_t alloc_n = (need < 4096) ? 4096 : need;
        cudaMalloc((void**)&ptr, alloc_n * sizeof(float));
        cap = alloc_n;
    }

    void ensure(int d_out, int d_in, int r_max) {
        size_t mn = (size_t)d_out * (size_t)d_in;
        int d1 = (d_out <= d_in) ? d_out : d_in;
        int d_big = (d_out >= d_in) ? d_out : d_in;
        size_t c_cap = (size_t)((r_max > 256) ? r_max : 256);
        size_t d1_sq = (size_t)d1 * (size_t)d1;
        size_t c_sq = c_cap * c_cap;
        if (c_sq > d1_sq) d1_sq = c_sq;
        size_t pr_sz = (size_t)d_big * c_cap;
        ensure_f32(mat_a, cap_a, mn);
        ensure_f32(mat_b, cap_b, mn);
        ensure_f32(sq_a, cap_sq_a, d1_sq);
        ensure_f32(sq_b, cap_sq_b, d1_sq);
        ensure_f32(sq_c, cap_sq_c, d1_sq);
        ensure_f32(proj, cap_proj, pr_sz);
        ensure_f32(fac_et, cap_fac_et, pr_sz);
        ensure_f32(fac_qe, cap_fac_qe, pr_sz);
        ensure_f32(fac_xt, cap_fac_xt, pr_sz);
        ensure_f32(fac_qx, cap_fac_qx, pr_sz);
        ensure_f32(fac_k1, cap_fac_k1, c_sq);
        ensure_f32(fac_k2, cap_fac_k2, c_sq);
        if (stats == nullptr) {
            cudaMalloc((void**)&stats, 8 * sizeof(double));
        }
    }
};

static ZbtCudaScratch g_zbt_ws;

// Two-pass right nullspace projection: M[R, d_in] <- M * (I - P * P^T), where P[d_in, r_prot] has P^T P = I
static inline void zbt_project_right_nullspace_gpu(
    int R,
    int d_in,
    int r_prot,
    const float* d_P, // [d_in, r_prot]
    float* d_M,       // [R, d_in] modified in-place
    float* d_proj     // [R, r_prot] scratch
) {
    if (d_P == nullptr || r_prot <= 0) return;
    for (int pass = 0; pass < 2; ++pass) {
        zbt_launch_gemm_f32(0, 0, R, r_prot, d_in, 1.0f, d_M, d_P, 0.0f, d_proj);
        zbt_launch_gemm_f32(0, 1, R, d_in, r_prot, -1.0f, d_proj, d_P, 1.0f, d_M);
    }
}

// Two-pass left nullspace projection for [d_in, d_out] row-major weights: M[d_in, d_out] <- (I - P * P^T) * M
static inline void zbt_project_left_nullspace_gpu(
    int d_in,
    int d_out,
    int r_prot,
    const float* d_P, // [d_in, r_prot]
    float* d_M,       // [d_in, d_out] modified in-place
    float* d_proj     // [r_prot, d_out] scratch
) {
    if (d_P == nullptr || r_prot <= 0) return;
    for (int pass = 0; pass < 2; ++pass) {
        zbt_launch_gemm_f32(1, 0, r_prot, d_out, d_in, 1.0f, d_P, d_M, 0.0f, d_proj);
        zbt_launch_gemm_f32(0, 0, d_in, d_out, r_prot, -1.0f, d_P, d_proj, 1.0f, d_M);
    }
}

// Core Exact C x C Factored Low-Rank Newton-Schulz (`Factored-NS5`) preparation:
// Computes surprise weights `gamma_out [C]`, orthonormal bases `fac_qe [d_out, C]`, `fac_qx [d_in, C]`
// (with `fac_qx^T * P_prot == 0`), and 5-iteration Quintic NS5 core `fac_k1 [C, C]` such that
// `U_perp == fac_qe * fac_k1 * fac_qx^T` matches dense `d_out x d_in` Nullspace-NS5 without materializing
// any `d_out x d_in` matrix! Returns `true` iff `prov_cnt > 0 && gamma_mean > gamma_min`.
static bool zbt_prepare_factored_ns5_gpu(
    const float* d_s_nll,
    const uint8_t* d_pi_prov,
    const float* d_E_err,
    const float* d_X_act,
    const float* d_P_prot,
    float* d_gamma_out,
    int C,
    int d_out,
    int d_in,
    int r_prot,
    int r_extra_cap,
    float s_bar,
    float beta_margin,
    float tau_s,
    float gamma_min,
    double* host_stats3_out
) {
    int rp = (d_P_prot != nullptr && r_prot > 0) ? r_prot : 0;
    if (C <= 0 || d_out <= 0 || d_in <= 0 || C > d_out || (C + rp) > d_in) {
        return false;
    }
    int r_need = C;
    if (rp > r_need) r_need = rp;
    if (r_extra_cap > r_need) r_need = r_extra_cap;
    g_zbt_ws.ensure(d_out, d_in, r_need);

    cudaMemsetAsync(g_zbt_ws.stats, 0, 3 * sizeof(double), 0);
    k_zbt_surprise_gate_f32<<<(C + 255) / 256, 256>>>(
        C, s_bar, beta_margin, tau_s, d_s_nll, d_pi_prov, d_gamma_out, g_zbt_ws.stats
    );

    double h_st[3] = {0.0, 0.0, 0.0};
    cudaMemcpy(h_st, g_zbt_ws.stats, 3 * sizeof(double), cudaMemcpyDeviceToHost);
    double gamma_mean = h_st[0] / (double)C;
    double s_mean = (h_st[2] > 0.0) ? (h_st[1] / h_st[2]) : (double)s_bar;
    if (host_stats3_out != nullptr) {
        host_stats3_out[0] = gamma_mean;
        host_stats3_out[1] = s_mean;
        host_stats3_out[2] = h_st[2];
    }
    if (h_st[2] <= 0.0 || gamma_mean <= (double)gamma_min) {
        return false;
    }

    size_t sz_ec = (size_t)d_out * (size_t)C;
    size_t sz_xc = (size_t)d_in * (size_t)C;
    float inv_c = 1.0f / (float)C;

    // 1. Form scaled transposed factors `fac_et [d_out, C]` and `fac_xt [d_in, C]`
    k_zbt_scale_rows_transpose_f32<<<(int)((sz_ec + 255) / 256), 256>>>(
        C, d_out, inv_c, d_gamma_out, d_E_err, g_zbt_ws.fac_et
    );
    k_zbt_scale_rows_transpose_f32<<<(int)((sz_xc + 255) / 256), 256>>>(
        C, d_in, 1.0f, nullptr, d_X_act, g_zbt_ws.fac_xt
    );
    cudaMemcpyAsync(g_zbt_ws.fac_qe, g_zbt_ws.fac_et, sz_ec * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    cudaMemcpyAsync(g_zbt_ws.fac_qx, g_zbt_ws.fac_xt, sz_xc * sizeof(float), cudaMemcpyDeviceToDevice, 0);

    // 2. Orthonormalize `Q_E [d_out, C]` and `Q_X [d_in, C]` (with `Q_X^T * P_prot == 0`!)
    k_zbt_mgs_orthonormalize_cols_f32<<<1, 256>>>(d_out, C, nullptr, 0, g_zbt_ws.fac_qe);
    k_zbt_mgs_orthonormalize_cols_f32<<<1, 256>>>(
        d_in, C, (rp > 0) ? d_P_prot : nullptr, rp, g_zbt_ws.fac_qx
    );

    // 3. Project into tiny `C x C` coordinates: `R_E = Q_E^T * E_tilde^T`, `R_X = Q_X^T * X^T`, `K_0 = R_E * R_X^T`
    zbt_launch_gemm_f32(1, 0, C, C, d_out, 1.0f, g_zbt_ws.fac_qe, g_zbt_ws.fac_et, 0.0f, g_zbt_ws.sq_a);
    zbt_launch_gemm_f32(1, 0, C, C, d_in, 1.0f, g_zbt_ws.fac_qx, g_zbt_ws.fac_xt, 0.0f, g_zbt_ws.sq_b);
    zbt_launch_gemm_f32(0, 1, C, C, C, 1.0f, g_zbt_ws.sq_a, g_zbt_ws.sq_b, 0.0f, g_zbt_ws.fac_k1);

    // 4. Normalize `K_0 [C, C]` and run 5-iteration Quintic NS5(beta=3.4445) in O(C^3)!
    size_t c_sq = (size_t)C * (size_t)C;
    cudaMemsetAsync(g_zbt_ws.stats, 0, sizeof(double), 0);
    k_zbt_frob_sq_f64<<<4, 256>>>(c_sq, g_zbt_ws.fac_k1, g_zbt_ws.stats);

    float* cx = g_zbt_ws.fac_k2;
    float* nx = g_zbt_ws.fac_k1;
    k_zbt_norm_copy_transpose_f32<<<(int)((c_sq + 255) / 256), 256>>>(
        C, C, 0, g_zbt_ws.stats, 1.0f, g_zbt_ws.fac_k1, cx
    );

    for (int it = 0; it < 5; ++it) {
        zbt_launch_gemm_f32(0, 1, C, C, C, 1.0f, cx, cx, 0.0f, g_zbt_ws.sq_a);
        zbt_launch_gemm_f32(0, 0, C, C, C, 1.0f, g_zbt_ws.sq_a, g_zbt_ws.sq_a, 0.0f, g_zbt_ws.sq_b);
        k_zbt_ns5_poly_diag_f32<<<(int)((c_sq + 255) / 256), 256>>>(
            C, g_zbt_ws.sq_a, g_zbt_ws.sq_b, g_zbt_ws.sq_c
        );
        zbt_launch_gemm_f32(0, 0, C, C, C, 1.0f, g_zbt_ws.sq_c, cx, 0.0f, nx);
        float* sw = cx;
        cx = nx;
        nx = sw;
    }

    // 5. Lock output Frobenius norm to exact dense Nullspace-NS5 scale `0.88 * sqrt(min(d_out, d_in))`!
    cudaMemsetAsync(g_zbt_ws.stats + 1, 0, sizeof(double), 0);
    k_zbt_frob_sq_f64<<<4, 256>>>(c_sq, cx, g_zbt_ws.stats + 1);
    int D1 = (d_out <= d_in) ? d_out : d_in;
    float target_frob = 0.88f * sqrtf((float)D1);
    k_zbt_norm_copy_transpose_f32<<<(int)((c_sq + 255) / 256), 256>>>(
        C, C, 0, g_zbt_ws.stats + 1, target_frob, cx, g_zbt_ws.fac_k1
    );
    return true;
}

extern "C" {

// Queries exact GPU device memory currently used in MiB via cudaMemGetInfo (for Gate Z4 & Arena VRAM audit).
double zbt_cuda_vram_used_mib() {
    cudaDeviceSynchronize();
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return 0.0;
    }
    size_t used = (total_b > free_b) ? (total_b - free_b) : 0;
    return (double)used / (1024.0 * 1024.0);
}

// Queries exact per-process GPU allocator slab bytes (`g_live_pool_bytes + ZbtCudaScratch`) for byte-exact Gate Z4 flatness!
size_t zbt_cuda_process_allocator_bytes() {
    cudaDeviceSynchronize();
    return g_live_pool_bytes + g_zbt_ws.allocated_bytes();
}

// Queries exact live in-use GPU allocator bytes (`(g_live_pool_bytes - g_free_pool_bytes) + ZbtCudaScratch`).
size_t zbt_cuda_process_active_bytes() {
    cudaDeviceSynchronize();
    size_t active_pool = (g_live_pool_bytes >= g_free_pool_bytes)
        ? (g_live_pool_bytes - g_free_pool_bytes)
        : 0;
    return active_pool + g_zbt_ws.allocated_bytes();
}

// Pre-warms ZBT workspace buffers to maximum dimensions so steady-state streaming allocates 0 bytes.
void zbt_cuda_prewarm_workspace(int max_d_out, int max_d_in, int max_rank) {
    g_zbt_ws.ensure(max_d_out, max_d_in, max_rank);
    cudaDeviceSynchronize();
}

// Accumulates empirical activation covariance: Sigma[d_in, d_in] += scale * X^T[d_in, N] * X[N, d_in]
void zbt_cuda_accum_covariance_f32(
    const float* d_X,
    float* d_Sigma,
    int N,
    int d_in,
    float scale,
    float beta
) {
    if (N <= 0 || d_in <= 0) return;
    zbt_launch_gemm_f32(1, 0, d_in, d_in, N, scale, d_X, d_X, beta, d_Sigma);
}

// Block Power Iteration + FP64 MGS QR to extract top-r_prot orthonormal eigenvectors P[d_in, r_prot] of Sigma[d_in, d_in].
void zbt_cuda_power_iter_subspace_f32(
    const float* d_Sigma, // [d_in, d_in]
    float* d_P,           // [d_in, r_prot] initialized with deterministic random seed, overwritten with orthonormal eigenvectors
    int d_in,
    int r_prot,
    int n_iters
) {
    if (d_in <= 0 || r_prot <= 0) return;
    g_zbt_ws.ensure(d_in, r_prot, r_prot);
    k_zbt_mgs_orthonormalize_cols_f32<<<1, 256>>>(d_in, r_prot, nullptr, 0, d_P);
    int iters = (n_iters > 0) ? n_iters : 24;
    for (int it = 0; it < iters; ++it) {
        zbt_launch_gemm_f32(0, 0, d_in, r_prot, d_in, 1.0f, d_Sigma, d_P, 0.0f, g_zbt_ws.proj);
        cudaMemcpyAsync(d_P, g_zbt_ws.proj, (size_t)d_in * (size_t)r_prot * sizeof(float), cudaMemcpyDeviceToDevice, 0);
        k_zbt_mgs_orthonormalize_cols_f32<<<1, 256>>>(d_in, r_prot, nullptr, 0, d_P);
    }
}

// Orthonormalizes Q[D, R] in-place with strict orthogonality against P_prot[D, r_prot] (if non-null):
// Guarantees Q^T Q = I_R AND P_prot^T Q = 0 to FP32 machine precision (< 1e-7)!
void zbt_cuda_qr_orth_nullspace_f32(
    float* d_Q,
    const float* d_P_prot,
    int D,
    int R,
    int r_prot
) {
    if (D <= 0 || R <= 0) return;
    k_zbt_mgs_orthonormalize_cols_f32<<<1, 256>>>(D, R, d_P_prot, r_prot, d_Q);
}

// Computes Provenance-Gated Surprise Weights & Local Outer-Product Pseudo-Gradient (Eq. 1):
//   gamma_i = pi_prov[i] * epistemic_sigmoid((s_i - s_bar - beta_margin) / tau_s)
//   G_out[d_out, d_in] = (1 / C) * sum_i gamma_i * E_err[i, d_out] * X_act[i, d_in]
// Writes [mean_gamma, mean_prov_s, prov_count] to host_stats3_out[3].
void zbt_cuda_surprise_outer_grad_f32(
    const float* d_s_nll,     // [C]
    const uint8_t* d_pi_prov, // [C] (nullable -> all 1s)
    const float* d_E_err,     // [C, d_out]
    const float* d_X_act,     // [C, d_in]
    float* d_gamma_out,       // [C]
    float* d_G_out,           // [d_out, d_in]
    int C,
    int d_out,
    int d_in,
    float s_bar,
    float beta_margin,
    float tau_s,
    double* host_stats3_out
) {
    if (C <= 0 || d_out <= 0 || d_in <= 0) return;
    g_zbt_ws.ensure(d_out, d_in, 64);
    cudaMemsetAsync(g_zbt_ws.stats, 0, 3 * sizeof(double), 0);

    int blks = (C + 255) / 256;
    k_zbt_surprise_gate_f32<<<blks, 256>>>(
        C, s_bar, beta_margin, tau_s, d_s_nll, d_pi_prov, d_gamma_out, g_zbt_ws.stats
    );

    double h_st[3] = {0.0, 0.0, 0.0};
    cudaMemcpy(h_st, g_zbt_ws.stats, 3 * sizeof(double), cudaMemcpyDeviceToHost);

    double gamma_mean = h_st[0] / (double)C;
    double s_mean = (h_st[2] > 0.0) ? (h_st[1] / h_st[2]) : (double)s_bar;
    if (host_stats3_out != nullptr) {
        host_stats3_out[0] = gamma_mean;
        host_stats3_out[1] = s_mean;
        host_stats3_out[2] = h_st[2];
    }

    if (h_st[2] <= 0.0 || h_st[0] <= 0.0) {
        cudaMemsetAsync(d_G_out, 0, (size_t)d_out * (size_t)d_in * sizeof(float), 0);
        return;
    }

    dim3 threads(ZBT_TILE, ZBT_TILE);
    dim3 grid((d_in + ZBT_TILE - 1) / ZBT_TILE, (d_out + ZBT_TILE - 1) / ZBT_TILE);
    k_zbt_weighted_outer_grad_f32<<<grid, threads>>>(C, d_out, d_in, d_gamma_out, d_E_err, d_X_act, d_G_out);
}

// Implements Eq. (2): Dense Nullspace-Projected 5-Iteration FP32-Diagonal Quintic NS5 (beta = 3.4445):
//   G_perp = G * (I - P * P^T)
//   U_perp = NS5_{beta=3.4445}(G_perp) * (I - P * P^T)
void zbt_cuda_nullspace_ns5_f32(
    const float* d_G,      // [d_out, d_in]
    const float* d_P,      // [d_in, r_prot] (nullable if r_prot == 0 -> unprotected NS5 for C1 ablation!)
    float* d_U_perp_out,   // [d_out, d_in]
    int d_out,
    int d_in,
    int r_prot
) {
    if (d_out <= 0 || d_in <= 0) return;
    int r_max = (r_prot > 64) ? r_prot : 64;
    g_zbt_ws.ensure(d_out, d_in, r_max);
    size_t tot = (size_t)d_out * (size_t)d_in;

    // 1. Copy G -> d_U_perp_out and apply pre-NS5 right nullspace projection G_perp = G (I - P P^T)
    cudaMemcpyAsync(d_U_perp_out, d_G, tot * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    if (d_P != nullptr && r_prot > 0) {
        zbt_project_right_nullspace_gpu(d_out, d_in, r_prot, d_P, d_U_perp_out, g_zbt_ws.proj);
    }

    // 2. Frobenius norm pre-scaling into canonical short-fat orientation X[D1, D2] (D1 <= D2)
    int transposed = (d_out > d_in) ? 1 : 0;
    int D1 = transposed ? d_in : d_out;
    int D2 = transposed ? d_out : d_in;
    int d1_sq = D1 * D1;

    cudaMemsetAsync(g_zbt_ws.stats, 0, sizeof(double), 0);
    int n_red_blks = (tot > 65536) ? 64 : 8;
    k_zbt_frob_sq_f64<<<n_red_blks, 256>>>(tot, d_U_perp_out, g_zbt_ws.stats);

    float* cx = g_zbt_ws.mat_a;
    float* nx = g_zbt_ws.mat_b;
    k_zbt_norm_copy_transpose_f32<<<(int)((tot + 255) / 256), 256>>>(
        d_out, d_in, transposed, g_zbt_ws.stats, 1.0f, d_U_perp_out, cx
    );

    // 3. 5-Iteration Quintic Newton-Schulz with exact FP32 diagonal beta = 3.4445f
    for (int it = 0; it < 5; ++it) {
        zbt_launch_gemm_f32(0, 1, D1, D1, D2, 1.0f, cx, cx, 0.0f, g_zbt_ws.sq_a);
        zbt_launch_gemm_f32(0, 0, D1, D1, D1, 1.0f, g_zbt_ws.sq_a, g_zbt_ws.sq_a, 0.0f, g_zbt_ws.sq_b);
        k_zbt_ns5_poly_diag_f32<<<(d1_sq + 255) / 256, 256>>>(D1, g_zbt_ws.sq_a, g_zbt_ws.sq_b, g_zbt_ws.sq_c);
        zbt_launch_gemm_f32(0, 0, D1, D2, D1, 1.0f, g_zbt_ws.sq_c, cx, 0.0f, nx);
        float* sw = cx;
        cx = nx;
        nx = sw;
    }

    // 4. Normalize output to unit RMS orthogonal scale 0.88 * sqrt(D1) (or 0 if input was identically zero)
    cudaMemsetAsync(g_zbt_ws.stats + 1, 0, sizeof(double), 0);
    k_zbt_frob_sq_f64<<<n_red_blks, 256>>>(tot, cx, g_zbt_ws.stats + 1);
    float target_frob = 0.88f * sqrtf((float)D1);
    k_zbt_norm_copy_transpose_f32<<<(int)((tot + 255) / 256), 256>>>(
        D1, D2, transposed, g_zbt_ws.stats + 1, target_frob, cx, d_U_perp_out
    );

    // 5. Post-NS5 strict nullspace re-projection U_perp = NS5(G_perp) * (I - P * P^T) -> U_perp * P == 0!
    if (d_P != nullptr && r_prot > 0) {
        zbt_project_right_nullspace_gpu(d_out, d_in, r_prot, d_P, d_U_perp_out, g_zbt_ws.proj);
    }
}

// ZBT v0.2 Exact C x C Factored Nullspace-NS5 (`U_perp_out = Q_E * K_5 * Q_X^T`, for Gate Z5 equivalence audit).
void zbt_cuda_factored_nullspace_ns5_f32(
    const float* d_s_nll,     // [C]
    const uint8_t* d_pi_prov, // [C] nullable
    const float* d_E_err,     // [C, d_out]
    const float* d_X_act,     // [C, d_in]
    const float* d_P_prot,    // [d_in, r_prot] nullable
    float* d_gamma_out,       // [C]
    float* d_U_perp_out,      // [d_out, d_in]
    int C,
    int d_out,
    int d_in,
    int r_prot,
    float s_bar,
    float beta_margin,
    float tau_s,
    double* host_stats3_out
) {
    if (C <= 0 || d_out <= 0 || d_in <= 0) return;
    bool active = zbt_prepare_factored_ns5_gpu(
        d_s_nll, d_pi_prov, d_E_err, d_X_act, d_P_prot, d_gamma_out,
        C, d_out, d_in, r_prot, C, s_bar, beta_margin, tau_s, 0.0f, host_stats3_out
    );
    if (!active) {
        cudaMemsetAsync(d_U_perp_out, 0, (size_t)d_out * (size_t)d_in * sizeof(float), 0);
        return;
    }
    // Materialize `U_perp_out [d_out, d_in] = (Q_E * K_5) * Q_X^T`
    zbt_launch_gemm_f32(0, 0, d_out, C, C, 1.0f, g_zbt_ws.fac_qe, g_zbt_ws.fac_k1, 0.0f, g_zbt_ws.fac_et);
    zbt_launch_gemm_f32(0, 1, d_out, d_in, C, 1.0f, g_zbt_ws.fac_et, g_zbt_ws.fac_qx, 0.0f, d_U_perp_out);
}

// ZBT v0.2 Fused Factored-NS5 + Clock-1 Update (`0` dense `d_out x d_in` matrix materialization!):
// Runs in O((d_out + d_in) * C^2 + C^3) instead of O(d^3). Returns 1 if Clock-1 updated, 0 if skipped.
int zbt_cuda_factored_clock1_step_f32(
    const float* d_s_nll,     // [C]
    const uint8_t* d_pi_prov, // [C] nullable
    const float* d_E_err,     // [C, d_out]
    const float* d_X_act,     // [C, d_in]
    const float* d_P_prot,    // [d_in, r_prot] nullable
    float* d_gamma_out,       // [C]
    float* d_A_left,          // [d_out, r_fast] in/out
    float* d_B_right,         // [d_in, r_fast] in/out
    float* d_ws_b_old,        // [d_in, r_fast]
    float* d_ws_b_cand,       // [d_in, r_fast]
    float* d_ws_a_pinv_t,     // [d_out, r_fast]
    float* d_ws_u_b,          // [d_out, r_fast]
    float* d_ws_gram,         // [r_fast, r_fast]
    float* d_ws_a_rot,        // [d_out, r_fast]
    int C,
    int d_out,
    int d_in,
    int r_prot,
    int r_fast,
    float s_bar,
    float beta_margin,
    float tau_s,
    float gamma_min,
    float eta_fast,
    float lambda_dec,
    double* host_stats3_out
) {
    if (r_fast <= 0 || eta_fast <= 0.0f) return 0;
    double h_st[3] = {0.0, 0.0, 0.0};
    bool active = zbt_prepare_factored_ns5_gpu(
        d_s_nll, d_pi_prov, d_E_err, d_X_act, d_P_prot, d_gamma_out,
        C, d_out, d_in, r_prot, r_fast, s_bar, beta_margin, tau_s, gamma_min, h_st
    );
    if (host_stats3_out != nullptr) {
        host_stats3_out[0] = h_st[0];
        host_stats3_out[1] = h_st[1];
        host_stats3_out[2] = h_st[2];
    }
    if (!active) {
        return 0;
    }

    float gamma_bar = (float)h_st[0];
    float dec_inner = 1.0f - lambda_dec * gamma_bar;
    if (dec_inner < 0.10f) dec_inner = 0.10f;
    if (dec_inner > 1.0f) dec_inner = 1.0f;
    float dec = sqrtf(dec_inner);
    float step = eta_fast * gamma_bar;
    int rp = (d_P_prot != nullptr && r_prot > 0) ? r_prot : 0;

    size_t sz_b = (size_t)d_in * (size_t)r_fast;
    size_t sz_a = (size_t)d_out * (size_t)r_fast;

    // 1. Snapshot B_old and compute `ws_u_b = U_perp * B_old = Q_E * (K_5 * (Q_X^T * B_old))`
    cudaMemcpyAsync(d_ws_b_old, d_B_right, sz_b * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    zbt_launch_gemm_f32(1, 0, C, r_fast, d_in, 1.0f, g_zbt_ws.fac_qx, d_ws_b_old, 0.0f, g_zbt_ws.proj);
    zbt_launch_gemm_f32(0, 0, C, r_fast, C, 1.0f, g_zbt_ws.fac_k1, g_zbt_ws.proj, 0.0f, g_zbt_ws.fac_k2);
    zbt_launch_gemm_f32(0, 0, d_out, r_fast, C, 1.0f, g_zbt_ws.fac_qe, g_zbt_ws.fac_k2, 0.0f, d_ws_u_b);

    k_zbt_axpby_f32<<<(int)((sz_a + 255) / 256), 256>>>(sz_a, 0.5f, d_A_left, 0.5f, d_ws_u_b, d_ws_a_pinv_t);

    // 2. `B_cand = dec * B_old - step * Q_X * (K_5^T * (Q_E^T * ws_a_pinv_t))`, then QR_Orth in null(P_prot^T)
    cudaMemcpyAsync(d_ws_b_cand, d_ws_b_old, sz_b * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    zbt_launch_gemm_f32(1, 0, C, r_fast, d_out, 1.0f, g_zbt_ws.fac_qe, d_ws_a_pinv_t, 0.0f, g_zbt_ws.proj);
    zbt_launch_gemm_f32(1, 0, C, r_fast, C, 1.0f, g_zbt_ws.fac_k1, g_zbt_ws.proj, 0.0f, g_zbt_ws.fac_k2);
    zbt_launch_gemm_f32(0, 0, d_in, r_fast, C, -step, g_zbt_ws.fac_qx, g_zbt_ws.fac_k2, dec, d_ws_b_cand);

    k_zbt_mgs_orthonormalize_cols_f32<<<1, 256>>>(
        d_in, r_fast, (rp > 0) ? d_P_prot : nullptr, rp, d_ws_b_cand
    );
    cudaMemcpyAsync(d_B_right, d_ws_b_cand, sz_b * sizeof(float), cudaMemcpyDeviceToDevice, 0);

    // 3. Transport `A_new = dec * A_old * (B_old^T * B_new) - step * Q_E * (K_5 * (Q_X^T * B_new))`
    zbt_launch_gemm_f32(1, 0, r_fast, r_fast, d_in, 1.0f, d_ws_b_old, d_B_right, 0.0f, d_ws_gram);
    zbt_launch_gemm_f32(0, 0, d_out, r_fast, r_fast, dec, d_A_left, d_ws_gram, 0.0f, d_ws_a_rot);
    zbt_launch_gemm_f32(1, 0, C, r_fast, d_in, 1.0f, g_zbt_ws.fac_qx, d_B_right, 0.0f, g_zbt_ws.proj);
    zbt_launch_gemm_f32(0, 0, C, r_fast, C, 1.0f, g_zbt_ws.fac_k1, g_zbt_ws.proj, 0.0f, g_zbt_ws.fac_k2);
    zbt_launch_gemm_f32(0, 0, d_out, r_fast, C, -step, g_zbt_ws.fac_qe, g_zbt_ws.fac_k2, 1.0f, d_ws_a_rot);
    cudaMemcpyAsync(d_A_left, d_ws_a_rot, sz_a * sizeof(float), cudaMemcpyDeviceToDevice, 0);

    return 1;
}

// Generic GPU GEMM wrapper for Rust FFI (`C[M, N] = alpha * op(A) * op(B) + beta * C`).
void zbt_cuda_gemm_f32(
    int trans_a,
    int trans_b,
    int M,
    int N,
    int K,
    float alpha,
    const float* d_A,
    const float* d_B,
    float beta,
    float* d_C
) {
    zbt_launch_gemm_f32(trans_a, trans_b, M, N, K, alpha, d_A, d_B, beta, d_C);
}

// Out[n] = a * X[n] + b * Y[n]
void zbt_cuda_axpby_f32(size_t n, float a, const float* d_X, float b, const float* d_Y, float* d_Out) {
    if (n == 0) return;
    k_zbt_axpby_f32<<<(int)((n + 255) / 256), 256>>>(n, a, d_X, b, d_Y, d_Out);
}

// Exact FP64 Frobenius norm ||X||_F on GPU.
double zbt_cuda_frob_norm_f64(const float* d_X, size_t n) {
    if (n == 0 || d_X == nullptr) return 0.0;
    g_zbt_ws.ensure(16, 16, 16);
    cudaMemsetAsync(g_zbt_ws.stats, 0, sizeof(double), 0);
    int blks = (n > 65536) ? 64 : 8;
    k_zbt_frob_sq_f64<<<blks, 256>>>(n, d_X, g_zbt_ws.stats);
    double h_n2 = 0.0;
    cudaMemcpy(&h_n2, g_zbt_ws.stats, sizeof(double), cudaMemcpyDeviceToHost);
    return sqrt(h_n2);
}

// Legacy v0.1 Eq. (4): Global Clock-2 In-Place Spherical Geodesic Sleep Merge (+0 B allocation):
//   W_base_new = norm0 * (W_base + eta_slow * A_top * B_top^T) / ||W_base + eta_slow * A_top * B_top^T||_F
void zbt_cuda_clock2_sleep_merge_f32(
    float* d_W_base,
    const float* d_A_top, // [d_out, r_persist]
    const float* d_B_top, // [d_in, r_persist]
    int d_out,
    int d_in,
    int r_persist,
    int base_is_din_dout,
    float eta_slow,
    double locked_frob_norm0
) {
    if (d_out <= 0 || d_in <= 0 || r_persist <= 0) return;
    g_zbt_ws.ensure(16, 16, 16);
    size_t tot = (size_t)d_out * (size_t)d_in;
    cudaMemsetAsync(g_zbt_ws.stats, 0, sizeof(double), 0);
    int blks = (int)((tot + 255) / 256);
    k_zbt_sleep_fuse_and_norm_f32<<<blks, 256>>>(
        d_out, d_in, r_persist, base_is_din_dout, eta_slow, d_A_top, d_B_top, d_W_base, g_zbt_ws.stats
    );
    k_zbt_sleep_sphere_lock_f32<<<blks, 256>>>(tot, locked_frob_norm0, g_zbt_ws.stats, d_W_base);
}

// ZBT v0.2 Subspace-Split Spherical Geodesic Clock-2 Sleep Merge (+0 B allocation):
//   W_perp_cand = (W_base + eta_slow * A_top * B_top^T) * (I - P * P^T)
//   W_base_new  = M_par0 * P^T + locked_perp_norm0 * W_perp_cand / ||W_perp_cand||_F
// Simultaneously guarantees BOTH `||W_base_new||_F == ||W^(0)||_F` AND `W_base_new * P == W^(0) * P`
// (eliminating cos(theta) protected-subspace cosine shrinkage across unbounded Sleep merges!).
void zbt_cuda_clock2_split_sleep_merge_f32(
    float* d_W_base,
    const float* d_A_top,  // [d_out, r_persist]
    const float* d_B_top,  // [d_in, r_persist]
    const float* d_P_prot, // [d_in, r_prot] nullable
    const float* d_M_par0, // [d_out, r_prot] = W^(0) * P_prot (nullable -> global sphere fallback)
    int d_out,
    int d_in,
    int r_persist,
    int r_prot,
    int base_is_din_dout,
    float eta_slow,
    double locked_frob_norm0,
    double locked_perp_norm0
) {
    if (d_out <= 0 || d_in <= 0 || r_persist <= 0) return;
    if (d_P_prot == nullptr || d_M_par0 == nullptr || r_prot <= 0) {
        zbt_cuda_clock2_sleep_merge_f32(
            d_W_base, d_A_top, d_B_top, d_out, d_in, r_persist, base_is_din_dout, eta_slow, locked_frob_norm0
        );
        return;
    }

    g_zbt_ws.ensure(d_out, d_in, r_prot);
    size_t tot = (size_t)d_out * (size_t)d_in;
    int blks = (int)((tot + 255) / 256);

    // 1. Fuse candidate `W_base += eta_slow * A_top * B_top^T`
    k_zbt_sleep_fuse_and_norm_f32<<<blks, 256>>>(
        d_out, d_in, r_persist, base_is_din_dout, eta_slow, d_A_top, d_B_top, d_W_base, nullptr
    );

    // 2. Project strictly onto orthogonal complement `null(P_prot^T)` (two-pass MGS precision)
    if (!base_is_din_dout) {
        zbt_project_right_nullspace_gpu(d_out, d_in, r_prot, d_P_prot, d_W_base, g_zbt_ws.proj);
    } else {
        zbt_project_left_nullspace_gpu(d_in, d_out, r_prot, d_P_prot, d_W_base, g_zbt_ws.proj);
    }

    // 3. Spherical geodesic lock on the orthogonal complement `||W_perp||_F == locked_perp_norm0`
    cudaMemsetAsync(g_zbt_ws.stats, 0, sizeof(double), 0);
    int n_red_blks = (tot > 65536) ? 64 : 8;
    k_zbt_frob_sq_f64<<<n_red_blks, 256>>>(tot, d_W_base, g_zbt_ws.stats);
    k_zbt_sleep_sphere_lock_f32<<<blks, 256>>>(tot, locked_perp_norm0, g_zbt_ws.stats, d_W_base);

    // 4. Reconstruct invariant protected projection `W_base += M_par0 * P_prot^T`
    if (!base_is_din_dout) {
        zbt_launch_gemm_f32(0, 1, d_out, d_in, r_prot, 1.0f, d_M_par0, d_P_prot, 1.0f, d_W_base);
    } else {
        zbt_launch_gemm_f32(0, 1, d_in, d_out, r_prot, 1.0f, d_P_prot, d_M_par0, 1.0f, d_W_base);
    }
}

// Effective Linear Forward with Clock-1 Low-Rank Residual:
//   Y[N, d_out] = X[N, d_in] * op(W_base) + (X[N, d_in] * B[d_in, r_fast]) * A^T[r_fast, d_out]
void zbt_cuda_effective_linear_fwd_f32(
    const float* d_X,      // [N, d_in]
    const float* d_W_base, // [d_out, d_in] if base_is_din_dout==0 else [d_in, d_out]
    const float* d_A,      // [d_out, r_fast] (nullable -> frozen base only)
    const float* d_B,      // [d_in, r_fast]  (nullable -> frozen base only)
    float* d_Y_out,        // [N, d_out]
    int N,
    int d_out,
    int d_in,
    int r_fast,
    int base_is_din_dout
) {
    if (N <= 0 || d_out <= 0 || d_in <= 0) return;
    zbt_launch_gemm_f32(0, base_is_din_dout ? 0 : 1, N, d_out, d_in, 1.0f, d_X, d_W_base, 0.0f, d_Y_out);
    if (d_A != nullptr && d_B != nullptr && r_fast > 0) {
        g_zbt_ws.ensure(N, r_fast, r_fast);
        zbt_launch_gemm_f32(0, 0, N, r_fast, d_in, 1.0f, d_X, d_B, 0.0f, g_zbt_ws.proj);
        zbt_launch_gemm_f32(0, 1, N, d_out, r_fast, 1.0f, g_zbt_ws.proj, d_A, 1.0f, d_Y_out);
    }
}

// Galois-03 Zero-Sync Byte-to-Word Residual Reduction (`[nb, d_byte] -> [nw, d_byte]`, +0 B alloc).
void zbt_cuda_reduce_bytes_to_words_f32(
    const float* d_ds_byte,
    const int32_t* d_byte_to_word,
    const int32_t* d_byte_word_slot,
    int nb,
    int nw,
    int max_b_per_word,
    int d_byte,
    float scale_w,
    float* d_e_ctx_out
) {
    if (nw <= 0 || d_byte <= 0) return;
    size_t tot = (size_t)nw * (size_t)d_byte;
    if (nb <= 0) {
        cudaMemsetAsync(d_e_ctx_out, 0, tot * sizeof(float), 0);
        return;
    }
    k_zbt_reduce_bytes_to_words_f32<<<(int)((tot + 255) / 256), 256>>>(
        d_ds_byte, d_byte_to_word, d_byte_word_slot, nb, nw, max_b_per_word, d_byte, scale_w, d_e_ctx_out
    );
}

// Galois-03 Active-Support Nibble-DFA Negative-Class Row Masking & Zero-Sum Active-Band Centering.
void zbt_cuda_mask_active_nibble_rows_f32(
    const uint8_t* d_targets,
    int nb,
    int d_byte,
    float* d_g_nib
) {
    if (nb <= 0 || d_byte <= 0) return;
    int blks = (d_byte + 255) / 256;
    k_zbt_mask_active_nibble_rows_f32<<<blks, 256>>>(d_targets, nb, d_byte, d_g_nib);
}

} // extern "C"
