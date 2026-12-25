// kernels/03/arl.cu — ARL (Adaptive Reasoning Loop) CUDA C++ Dispatcher
//   - Dual-Register Write-on-Ready Recurrence (Working Scratchpad z_r vs Committed Readout y_r)
//   - Exact Per-Word BPB Counterfactual Oracle Extractor
//   - Reducible-Loss (\Delta_r) Router + Smooth-L1 Adjoint
//   - Active-Token Row Gather / Scatter-Add Compaction for FFN & Low-Rank Bridge

#include "03/arl/arl_kernels.cuh"

static double* g_arl_loss_dev = nullptr;
static float* g_arl_surv_stats_dev = nullptr;
static float* g_arl_word_nll_dev = nullptr;
static int32_t* g_arl_word_cnt_dev = nullptr;
static size_t g_arl_word_cap = 0;

struct ArlWbpbPack6 {
    const float* ptr[6];
};

__global__ void k_arl_init_surv_f32(
    float* __restrict__ surv_out,
    const int32_t* __restrict__ seq_offs,
    int bsz,
    int w_max)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pad = bsz * w_max;
    if (idx >= n_pad) return;
    int b = idx / w_max;
    int t = idx % w_max;
    int w_len = seq_offs[b + 1] - seq_offs[b];
    surv_out[idx] = (t < w_len) ? 1.0f : 0.0f;
}

__global__ void k_arl_update_surv_inplace_f32(
    float* __restrict__ surv_inout,
    const float* __restrict__ delta_hat,
    const int32_t* __restrict__ seq_offs,
    float bias_off,
    float tau_thresh,
    float* __restrict__ stats2_out, // [sum_surv, sum_dh] optional
    int bsz,
    int w_max)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pad = bsz * w_max;
    if (idx >= n_pad) return;
    int b = idx / w_max;
    int t = idx % w_max;
    int w_len = seq_offs[b + 1] - seq_offs[b];
    if (t >= w_len) {
        surv_inout[idx] = 0.0f;
        return;
    }
    float dh = delta_hat[idx];
    float sv = surv_inout[idx];
    if (sv > 0.5f && (dh + bias_off <= tau_thresh)) {
        sv = 0.0f;
        surv_inout[idx] = 0.0f;
    }
    if (stats2_out != nullptr) {
        if (sv > 0.0f) atomicAdd(&stats2_out[0], sv);
        atomicAdd(&stats2_out[1], dh);
    }
}

__global__ void k_arl_build_oracle_target_pad_f32(
    ArlWbpbPack6 wbpb,
    int r_idx,
    int r_active,
    const int32_t* __restrict__ seq_offs,
    float* __restrict__ tgt_pad_out,
    int bsz,
    int w_max)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pad = bsz * w_max;
    if (idx >= n_pad) return;
    int b = idx / w_max;
    int t = idx % w_max;
    int w_off = seq_offs[b];
    int w_len = seq_offs[b + 1] - w_off;
    if (t >= w_len) {
        tgt_pad_out[idx] = 0.0f;
        return;
    }
    int w_idx = w_off + t;
    float prev_bpb = wbpb.ptr[r_idx - 1][w_idx];
    float fut_min = wbpb.ptr[r_idx][w_idx];
    for (int k = r_idx + 1; k < r_active; ++k) {
        float v = wbpb.ptr[k][w_idx];
        if (v < fut_min) fut_min = v;
    }
    float diff = prev_bpb - fut_min;
    tgt_pad_out[idx] = (diff > 0.0f) ? diff : 0.0f;
}

static inline double* get_arl_loss_dev() {
    if (g_arl_loss_dev == nullptr) {
        cudaMalloc((void**)&g_arl_loss_dev, sizeof(double));
    }
    return g_arl_loss_dev;
}

static inline void ensure_arl_word_scratch(size_t nw) {
    if (nw > g_arl_word_cap) {
        if (g_arl_word_nll_dev) cudaFree(g_arl_word_nll_dev);
        if (g_arl_word_cnt_dev) cudaFree(g_arl_word_cnt_dev);
        size_t cap = (nw < 4096) ? 4096 : ((nw + 4095) & ~(size_t)4095);
        cudaMalloc((void**)&g_arl_word_nll_dev, cap * sizeof(float));
        cudaMalloc((void**)&g_arl_word_cnt_dev, cap * sizeof(int32_t));
        g_arl_word_cap = cap;
    }
}

extern "C" {

void arl_cuda_per_word_bpb_from_lp256_f32(
    const float* logprobs256,
    const uint8_t* targets,
    const int32_t* byte_to_word,
    float* word_bpb_out,
    int nb,
    int nw)
{
    if (nw <= 0) return;
    ensure_arl_word_scratch((size_t)nw);
    cudaMemsetAsync(g_arl_word_nll_dev, 0, (size_t)nw * sizeof(float), 0);
    cudaMemsetAsync(g_arl_word_cnt_dev, 0, (size_t)nw * sizeof(int32_t), 0);
    if (nb > 0) {
        k_arl_per_word_nll_from_lp256_f32<<<(nb + 255) / 256, 256>>>(
            logprobs256, targets, byte_to_word, g_arl_word_nll_dev, g_arl_word_cnt_dev, nb, nw
        );
    }
    k_arl_norm_word_bpb_f32<<<(nw + 255) / 256, 256>>>(
        g_arl_word_nll_dev, g_arl_word_cnt_dev, word_bpb_out, nw
    );
}

void arl_cuda_scale_inplace_f32(float* buf, float scale, int n) {
    if (n <= 0) return;
    k_arl_scale_inplace_f32<<<(n + 255) / 256, 256>>>(buf, scale, n);
}

void arl_cuda_gather_rows_f32(
    const float* src,
    const int32_t* idx_dev,
    float* dst,
    int n_act,
    int dim)
{
    int total = n_act * dim;
    if (total <= 0) return;
    k_arl_gather_rows_f32<<<(total + 255) / 256, 256>>>(src, idx_dev, dst, n_act, dim);
}

void arl_cuda_scatter_add_rows_f32(
    const float* src,
    const int32_t* idx_dev,
    float* dst,
    int n_act,
    int dim)
{
    int total = n_act * dim;
    if (total <= 0) return;
    k_arl_scatter_add_rows_f32<<<(total + 255) / 256, 256>>>(src, idx_dev, dst, n_act, dim);
}

void arl_cuda_silu_fwd_f32(const float* x, float* y, int n) {
    if (n <= 0) return;
    k_arl_silu_fwd_f32<<<(n + 255) / 256, 256>>>(x, y, n);
}

void arl_cuda_silu_bwd_f32(const float* x, const float* dy, float* dx, int n) {
    if (n <= 0) return;
    k_arl_silu_bwd_f32<<<(n + 255) / 256, 256>>>(x, dy, dx, n);
}

void arl_cuda_z_update_fwd_f32(
    const float* z_prev,
    const float* z_core,
    const float* surv,
    const float* alpha_z,
    int r_idx,
    float* z_new,
    float* dz_step_out,
    int n_pad,
    int d3)
{
    int total = n_pad * d3;
    if (total <= 0) return;
    k_arl_z_update_fwd_f32<<<(total + 255) / 256, 256>>>(
        z_prev, z_core, surv, alpha_z, r_idx, z_new, dz_step_out, n_pad, d3
    );
}

void arl_cuda_z_update_bwd_f32(
    const float* dz_new_tot,
    const float* ddz_ext,
    const float* z_prev,
    const float* z_core,
    const float* surv,
    const float* alpha_z,
    int r_idx,
    float* dz_bypass,
    float* dz_core,
    float* dalpha_z,
    int n_pad,
    int d3)
{
    int total = n_pad * d3;
    if (total <= 0) return;
    k_arl_z_update_bwd_f32<<<(total + 255) / 256, 256>>>(
        dz_new_tot, ddz_ext, z_prev, z_core, surv, alpha_z, r_idx,
        dz_bypass, dz_core, dalpha_z, n_pad, d3
    );
}

void arl_cuda_commit_fwd_f32(
    const float* y_prev,
    const float* z_new,
    const float* p_in,
    const float* surv,
    const float* w_commit_p,
    const float* w_commit_d,
    const float* b_commit,
    const int32_t* seq_offs,
    int r_idx,
    float* y_new,
    float* c_tilde_out,
    int bsz,
    int w_max,
    int d3)
{
    int n_pad = bsz * w_max;
    if (n_pad <= 0 || d3 <= 0) return;
    int threads = 128; // 4 warps/block
    int blocks = (n_pad + 3) / 4;
    k_arl_commit_fwd_f32<<<blocks, threads>>>(
        y_prev, z_new, p_in, surv, w_commit_p, w_commit_d, b_commit, seq_offs,
        r_idx, y_new, c_tilde_out, bsz, w_max, d3
    );
}

void arl_cuda_commit_bwd_f32(
    const float* dy_new,
    const float* y_prev,
    const float* z_new,
    const float* p_in,
    const float* surv,
    const float* c_tilde_in,
    const float* w_commit_p,
    const float* w_commit_d,
    const int32_t* seq_offs,
    int r_idx,
    float* dy_prev,
    float* dp_out,
    float* dz_from_v,
    float* dw_commit_p,
    float* dw_commit_d,
    float* db_commit,
    int bsz,
    int w_max,
    int d3)
{
    int n_pad = bsz * w_max;
    if (n_pad <= 0 || d3 <= 0) return;
    int threads = 128;
    int blocks = (n_pad + 3) / 4;
    k_arl_commit_bwd_f32<<<blocks, threads>>>(
        dy_new, y_prev, z_new, p_in, surv, c_tilde_in, w_commit_p, w_commit_d, seq_offs,
        r_idx, dy_prev, dp_out, dz_from_v, dw_commit_p, dw_commit_d, db_commit, bsz, w_max, d3
    );
}

void arl_cuda_router_fwd_f32(
    const float* z_prev,
    const float* y_prev,
    const float* w_route_z,
    const float* w_route_gap,
    const float* scale_gap,
    const float* bias_route,
    const int32_t* seq_offs,
    int r_idx,
    float* q_out,
    float* delta_hat_out,
    int bsz,
    int w_max,
    int d3)
{
    int n_pad = bsz * w_max;
    if (n_pad <= 0 || d3 <= 0) return;
    int threads = 128;
    int blocks = (n_pad + 3) / 4;
    k_arl_router_fwd_f32<<<blocks, threads>>>(
        z_prev, y_prev, w_route_z, w_route_gap, scale_gap, bias_route,
        seq_offs, r_idx, q_out, delta_hat_out, bsz, w_max, d3
    );
}

void arl_cuda_init_surv_f32(
    float* surv_out,
    const int32_t* seq_offs,
    int bsz,
    int w_max)
{
    int n_pad = bsz * w_max;
    if (n_pad <= 0) return;
    k_arl_init_surv_f32<<<(n_pad + 255) / 256, 256>>>(surv_out, seq_offs, bsz, w_max);
}

void arl_cuda_update_surv_inplace_f32(
    float* surv_inout,
    const float* delta_hat,
    const int32_t* seq_offs,
    float bias_off,
    float tau_thresh,
    int read_stats,
    float* host_occ_sum_out,
    float* host_dh_sum_out,
    int bsz,
    int w_max)
{
    int n_pad = bsz * w_max;
    if (n_pad <= 0) {
        if (host_occ_sum_out) *host_occ_sum_out = 0.0f;
        if (host_dh_sum_out) *host_dh_sum_out = 0.0f;
        return;
    }
    float* d_st = nullptr;
    if (read_stats) {
        if (g_arl_surv_stats_dev == nullptr) {
            cudaMalloc((void**)&g_arl_surv_stats_dev, 2 * sizeof(float));
        }
        d_st = g_arl_surv_stats_dev;
        cudaMemsetAsync(d_st, 0, 2 * sizeof(float), 0);
    }
    k_arl_update_surv_inplace_f32<<<(n_pad + 255) / 256, 256>>>(
        surv_inout, delta_hat, seq_offs, bias_off, tau_thresh, d_st, bsz, w_max
    );
    if (read_stats) {
        float h_st[2] = {0.0f, 0.0f};
        cudaMemcpy(h_st, d_st, 2 * sizeof(float), cudaMemcpyDeviceToHost);
        if (host_occ_sum_out) *host_occ_sum_out = h_st[0];
        if (host_dh_sum_out) *host_dh_sum_out = h_st[1];
    }
}

void arl_cuda_build_oracle_target_pad_f32(
    const float* p0,
    const float* p1,
    const float* p2,
    const float* p3,
    const float* p4,
    const float* p5,
    int r_idx,
    int r_active,
    const int32_t* seq_offs,
    float* tgt_pad_out,
    int bsz,
    int w_max)
{
    int n_pad = bsz * w_max;
    if (n_pad <= 0 || r_idx < 1 || r_idx >= r_active || r_active > 6) return;
    ArlWbpbPack6 pack = {{p0, p1, p2, p3, p4, p5}};
    k_arl_build_oracle_target_pad_f32<<<(n_pad + 255) / 256, 256>>>(
        pack, r_idx, r_active, seq_offs, tgt_pad_out, bsz, w_max
    );
}

double arl_cuda_router_loss_bwd_ex_f32(
    const float* z_prev,
    const float* y_prev,
    const float* q_in,
    const float* delta_hat,
    const float* target_pad,
    const int32_t* seq_offs,
    int r_idx,
    float loss_scale,
    int read_loss,
    float* dw_route_z,
    float* dw_route_gap,
    float* dscale_gap,
    float* dbias_route,
    int bsz,
    int w_max,
    int d3)
{
    int n_pad = bsz * w_max;
    if (n_pad <= 0 || d3 <= 0) return 0.0;
    double* d_loss = get_arl_loss_dev();
    cudaMemsetAsync(d_loss, 0, sizeof(double), 0);
    int threads = 128;
    int blocks = (n_pad + 3) / 4;
    k_arl_router_loss_bwd_f32<<<blocks, threads>>>(
        z_prev, y_prev, q_in, delta_hat, target_pad, seq_offs,
        r_idx, loss_scale, dw_route_z, dw_route_gap, dscale_gap, dbias_route,
        d_loss, bsz, w_max, d3
    );
    if (!read_loss) return 0.0;
    double h_loss = 0.0;
    cudaMemcpy(&h_loss, d_loss, sizeof(double), cudaMemcpyDeviceToHost);
    return h_loss;
}

double arl_cuda_router_loss_bwd_f32(
    const float* z_prev,
    const float* y_prev,
    const float* q_in,
    const float* delta_hat,
    const float* target_pad,
    const int32_t* seq_offs,
    int r_idx,
    float loss_scale,
    float* dw_route_z,
    float* dw_route_gap,
    float* dscale_gap,
    float* dbias_route,
    int bsz,
    int w_max,
    int d3)
{
    return arl_cuda_router_loss_bwd_ex_f32(
        z_prev, y_prev, q_in, delta_hat, target_pad, seq_offs,
        r_idx, loss_scale, 1, dw_route_z, dw_route_gap, dscale_gap, dbias_route,
        bsz, w_max, d3
    );
}

} // extern "C"
