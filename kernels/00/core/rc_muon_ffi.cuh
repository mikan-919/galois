#pragma once
#include "00/common.cuh"

extern "C" {

void galois_cuda_multi_zero_f32(float* const* ptrs_host, const int* lens_host, int count) {
    if (count <= 0) return;
    MultiZeroDesc* h = static_cast<MultiZeroDesc*>(get_pinned_scratch((size_t)count * sizeof(MultiZeroDesc)));
    int vc = 0, blks = 0;
    for (int i = 0; i < count; ++i) {
        if (!ptrs_host[i] || lens_host[i] <= 0) continue;
        h[vc++] = {ptrs_host[i], lens_host[i], blks};
        blks += (lens_host[i] + MZERO_CHUNK - 1) / MZERO_CHUNK;
    }
    if (vc == 0) return;
    MultiZeroDesc* d = ensure_buf(g_mzero_dev, g_mzero_cap, (size_t)vc);
    cudaMemcpyAsync(d, h, (size_t)vc * sizeof(MultiZeroDesc), cudaMemcpyHostToDevice, 0);
    k_multi_zero_f32<<<blks, 256>>>(d, vc);
}

const float* galois_cuda_grad_norm2_dev_ptr() {
    if (!g_two_norm_sq_dev) {
        cudaMalloc(&g_two_norm_sq_dev, 2 * sizeof(float));
        cudaMemsetAsync(g_two_norm_sq_dev, 0, 2 * sizeof(float), 0);
    }
    return g_two_norm_sq_dev;
}

void galois_cuda_multi_grad_norm2_f32(
    const float* const* main_ptrs, const int* main_lens, int main_cnt,
    const float* const* aux_ptrs, const int* aux_lens, int aux_cnt, float* out_two_sq_dev)
{
    float* dst = out_two_sq_dev ? out_two_sq_dev : const_cast<float*>(galois_cuda_grad_norm2_dev_ptr());
    int max_c = (main_cnt > 0 ? main_cnt : 0) + (aux_cnt > 0 ? aux_cnt : 0);
    if (max_c <= 0) {
        cudaMemsetAsync(dst, 0, 2 * sizeof(float), 0);
        return;
    }
    MultiNormDesc* h = static_cast<MultiNormDesc*>(get_pinned_scratch((size_t)max_c * sizeof(MultiNormDesc)));
    int vc = 0, blks = 0;
    for (int i = 0; i < main_cnt; ++i) {
        if (!main_ptrs[i] || main_lens[i] == 0) continue;
        int is_bf16 = (main_lens[i] < 0) ? 1 : 0;
        int len = is_bf16 ? (-main_lens[i]) : main_lens[i];
        h[vc++] = {main_ptrs[i], len, blks, 0, is_bf16};
        blks += (len + MNORM_CHUNK - 1) / MNORM_CHUNK;
    }
    int main_blks = blks;
    for (int i = 0; i < aux_cnt; ++i) {
        if (!aux_ptrs[i] || aux_lens[i] == 0) continue;
        int is_bf16 = (aux_lens[i] < 0) ? 1 : 0;
        int len = is_bf16 ? (-aux_lens[i]) : aux_lens[i];
        h[vc++] = {aux_ptrs[i], len, blks, 1, is_bf16};
        blks += (len + MNORM_CHUNK - 1) / MNORM_CHUNK;
    }
    if (vc == 0 || blks == 0) {
        cudaMemsetAsync(dst, 0, 2 * sizeof(float), 0);
        return;
    }
    MultiNormDesc* d = ensure_buf(g_mnorm_dev, g_mnorm_cap, (size_t)vc);
    float* partials = ensure_buf(g_mnorm_partials_dev, g_mnorm_partials_cap, (size_t)blks);
    cudaMemcpyAsync(d, h, (size_t)vc * sizeof(MultiNormDesc), cudaMemcpyHostToDevice, 0);
    k_multi_grad_norm2_f32<<<blks, 256>>>(d, vc, partials);
    k_reduce_two_norm_sq_det<<<2, 256>>>(partials, main_blks, blks, dst);
}

void galois_cuda_read_grad_norm2_f32(float* main_sq_out, float* aux_sq_out) {
    float h[2] = {0.0f, 0.0f};
    if (g_two_norm_sq_dev) {
        cudaMemcpy(h, g_two_norm_sq_dev, 2 * sizeof(float), cudaMemcpyDeviceToHost);
        reset_pinned_scratch();
    }
    if (main_sq_out) *main_sq_out = h[0];
    if (aux_sq_out) *aux_sq_out = h[1];
}

void galois_cuda_multi_adamw_f32(
    const AdamWDesc* descs_host, int count, const float* norm_sq_dev_ptr,
    float beta1, float beta2, float eps, float bc1, float bc2,
    float grad_scale, float max_grad_norm, float aux_weight, float aux_max_norm)
{
    if (count <= 0) return;
    ++g_wcache_epoch;
    AdamWDesc* h = static_cast<AdamWDesc*>(get_pinned_scratch((size_t)count * sizeof(AdamWDesc)));
    int vc = 0, blks = 0;
    for (int i = 0; i < count; ++i) {
        AdamWDesc d = descs_host[i];
        if (!d.p || !d.g || d.n <= 0) continue;
        if (!d.bf16_w) d.bf16_w = lookup_cached_w_bf16_buf(d.p);
        d.start_blk = blks; d._pad = 0;
        h[vc++] = d;
        blks += (d.n + MADAM_CHUNK - 1) / MADAM_CHUNK;
    }
    if (vc == 0) return;
    AdamWDesc* d = ensure_buf(g_madam_dev, g_madam_cap, (size_t)vc);
    cudaMemcpyAsync(d, h, (size_t)vc * sizeof(AdamWDesc), cudaMemcpyHostToDevice, 0);
    k_multi_adamw_f32<<<blks, 256>>>(d, vc, norm_sq_dev_ptr, beta1, beta2, eps,
                                     1.0f / bc1, 1.0f / bc2, grad_scale, max_grad_norm, aux_weight, aux_max_norm);
}

void galois_cuda_normuon_batched_clipped_ex(
    float* const* p_ptrs_host, const void* const* g_ptrs_host,
    void* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols, float lr, float beta1, float beta2, float wd, float bc2,
    const float* norm_sq_dev_ptr, float grad_scale, float max_grad_norm,
    int g_is_bf16, int m_is_bf16)
{
    if (count <= 0) return;
    const size_t max_batch_elems = 24ULL << 20; // cap sub-batch workspace at ~210 MiB (saves 2.0 GiB VRAM on 1B+ FFN stacks)
    if (g_use_fast_gemm && !(rows <= 16 && (size_t)rows * cols <= 8192) && count > 1 && (size_t)count * rows * cols > max_batch_elems) {
        int step_c = (int)(max_batch_elems / ((size_t)rows * cols));
        if (step_c < 1) step_c = 1;
        for (int off = 0; off < count; off += step_c) {
            int sub = (off + step_c <= count) ? step_c : (count - off);
            galois_cuda_normuon_batched_clipped_ex(
                p_ptrs_host + off, g_ptrs_host + off, m_ptrs_host + off, v_ptrs_host + off,
                sub, rows, cols, lr, beta1, beta2, wd, bc2, norm_sq_dev_ptr, grad_scale, max_grad_norm,
                g_is_bf16, m_is_bf16);
        }
        return;
    }
    ++g_wcache_epoch;
    int n = rows * cols;
    float lr_eff = lr * sqrtf(fmaxf(1.0f, (float)rows / (float)cols));
    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;

    if (!g_use_fast_gemm && !(rows <= 16 && n <= 8192) && !g_is_bf16 && !m_is_bf16) {
        int s = (rows <= cols) ? rows : cols;
        float* x = ensure_buf(g_muon_x, g_muon_x_cap, (size_t)n);
        float* am = ensure_buf(g_muon_a, g_muon_a_cap, (size_t)s * s);
        float* a2 = ensure_buf(g_muon_b, g_muon_b_cap, (size_t)s * s);
        float* bx = ensure_buf(g_muon_y, g_muon_y_cap, (size_t)n);
        if (!g_norm_sq_dev) cudaMalloc(&g_norm_sq_dev, sizeof(float));
        int nb = (n + 255) / 256; if (nb > 256) nb = 256;
        for (int i = 0; i < count; ++i) {
            invalidate_w_bf16(p_ptrs_host[i]);
            cudaMemsetAsync(g_norm_sq_dev, 0, sizeof(float), 0);
            k_muon_nesterov_norm_clipped_f32<<<nb, 256>>>(
                static_cast<const float*>(g_ptrs_host[i]), static_cast<float*>(m_ptrs_host[i]),
                x, g_norm_sq_dev, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
            k_scale_inplace_by_dev_sq_f32<<<(n + 255) / 256, 256>>>(x, n, g_norm_sq_dev);
            for (int it = 0; it < 5; ++it) {
                if (rows <= cols) {
                    muon_gemm_bf16(CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, x, cols, x, cols, am, rows, (size_t)n, (size_t)n);
                    muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, am, rows, am, rows, a2, rows, (size_t)s * s, (size_t)s * s);
                    k_ns_combine_b_f32<<<(rows * rows + 255) / 256, 256>>>(am, a2, a2, rows * rows, b_c, c_c);
                    muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, x, cols, a2, rows, bx, cols, (size_t)n, (size_t)s * s);
                } else {
                    muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, x, cols, x, cols, am, cols, (size_t)n, (size_t)n);
                    muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, am, cols, am, cols, a2, cols, (size_t)s * s, (size_t)s * s);
                    k_ns_combine_b_f32<<<(cols * cols + 255) / 256, 256>>>(am, a2, a2, cols * cols, b_c, c_c);
                    muon_gemm_bf16(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, a2, cols, x, cols, bx, cols, (size_t)s * s, (size_t)n);
                }
                k_ns_update_x_f32<<<(n + 255) / 256, 256>>>(x, bx, n, a_c);
            }
            k_normuon_apply_f32<<<rows, (cols < 256) ? 64 : 256>>>(p_ptrs_host[i], x, v_ptrs_host[i], rows, cols, lr_eff, beta2, wd, bc2);
        }
        return;
    }

    size_t p_bytes = (size_t)count * 5 * sizeof(void*), sq_bytes = (size_t)count * sizeof(float);
    char* hm = static_cast<char*>(get_pinned_scratch(p_bytes + sq_bytes));
    auto* hp = reinterpret_cast<float**>(hm);
    auto* hg = reinterpret_cast<const void**>(hm + (size_t)count * sizeof(void*));
    auto* hm_p = reinterpret_cast<void**>(hm + (size_t)count * 2 * sizeof(void*));
    auto* hv = reinterpret_cast<float**>(hm + (size_t)count * 3 * sizeof(void*));
    auto* hw = reinterpret_cast<__nv_bfloat16**>(hm + (size_t)count * 4 * sizeof(void*));
    memset(hm + p_bytes, 0, sq_bytes);
    for (int i = 0; i < count; ++i) {
        hp[i] = p_ptrs_host[i]; hg[i] = g_ptrs_host[i]; hm_p[i] = m_ptrs_host[i];
        hv[i] = v_ptrs_host[i]; hw[i] = lookup_cached_w_bf16_buf(p_ptrs_host[i]);
    }
    char* dm = ensure_buf(g_muon_meta_dev, g_muon_meta_cap, p_bytes + sq_bytes);
    cudaMemcpyAsync(dm, hm, p_bytes + sq_bytes, cudaMemcpyHostToDevice, 0);
    auto* pd = reinterpret_cast<float**>(dm);
    auto* gd = reinterpret_cast<const void**>(dm + (size_t)count * sizeof(void*));
    auto* md = reinterpret_cast<void**>(dm + (size_t)count * 2 * sizeof(void*));
    auto* vd = reinterpret_cast<float**>(dm + (size_t)count * 3 * sizeof(void*));
    auto* wd_bf = reinterpret_cast<__nv_bfloat16**>(dm + (size_t)count * 4 * sizeof(void*));
    auto* nsq = reinterpret_cast<float*>(dm + p_bytes);

    if (rows <= 16 && n <= 8192) {
        k_normuon_small_rows_batched_ex<<<count, 256>>>(
            pd, gd, md, vd, wd_bf, rows, cols, lr_eff, beta1, beta2, wd, bc2,
            norm_sq_dev_ptr, grad_scale, max_grad_norm, g_is_bf16, m_is_bf16);
        return;
    }

    int s = (rows <= cols) ? rows : cols;
    size_t tot_n = (size_t)count * n, tot_s2 = (size_t)count * s * s;
    float* x_all = ensure_buf(g_muon_x, g_muon_x_cap, tot_n);
    float* partials = ensure_buf(g_muon_partials_dev, g_muon_partials_cap, (size_t)count * 64);
    int n_units = ((n & 3) == 0) ? (n >> 2) : n;
    int nb = (n_units + 255) / 256; if (nb < 1) nb = 1; if (nb > 64) nb = 64;
    if (g_is_bf16) {
        if (m_is_bf16) k_muon_nesterov_norm_batched_vec_ex<true, true><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
        else           k_muon_nesterov_norm_batched_vec_ex<true, false><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
    } else {
        if (m_is_bf16) k_muon_nesterov_norm_batched_vec_ex<false, true><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
        else           k_muon_nesterov_norm_batched_vec_ex<false, false><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
    }
    k_reduce_muon_partials_det<<<(count + 63) / 64, 64>>>(partials, nsq, count, nb);

    __nv_bfloat16* x_bf  = ensure_buf(g_muon_xbf,  g_muon_xbf_cap,  tot_n);
    __nv_bfloat16* a_bf  = ensure_buf(g_muon_abf,  g_muon_abf_cap,  tot_s2);
    __nv_bfloat16* a2_bf = ensure_buf(g_muon_b_bf, g_muon_b_bf_cap, tot_s2);
    __nv_bfloat16* bx_bf = ensure_buf(g_muon_ybf,  g_muon_ybf_cap,  tot_n);
    k_scale_to_bf16_batched_vec<<<dim3((n_units + 255) / 256, count), 256>>>(x_all, x_bf, nsq, n);

    long long sx = (long long)n, sa = (long long)s * s;
    for (int it = 0; it < 5; ++it) {
        if (rows <= cols) {
            muon_bf16_bmm(CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, x_bf, cols, sx, x_bf, cols, sx, a_bf, rows, sa, count);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, a_bf, rows, sa, a_bf, rows, sa, a2_bf, rows, sa, count);
            launch_ns_combine_b_bf16(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, x_bf, cols, sx, a2_bf, rows, sa, bx_bf, cols, sx, count);
        } else {
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, x_bf, cols, sx, x_bf, cols, sx, a_bf, cols, sa, count);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, a_bf, cols, sa, a_bf, cols, sa, a2_bf, cols, sa, count);
            launch_ns_combine_b_bf16(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, a2_bf, cols, sa, x_bf, cols, sx, bx_bf, cols, sx, count);
        }
        launch_ns_update_x_bf16(x_bf, bx_bf, (int)tot_n, a_c);
    }
    k_normuon_apply_bf16_batched_vec<<<dim3(rows, count), (cols < 256) ? 64 : 256>>>(
        pd, x_bf, vd, wd_bf, rows, cols, lr_eff, beta2, wd, bc2);
}

void galois_cuda_normuon_batched_clipped_f32(
    float* const* p_ptrs_host, const float* const* g_ptrs_host,
    float* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols, float lr, float beta1, float beta2, float wd, float bc2,
    const float* norm_sq_dev_ptr, float grad_scale, float max_grad_norm)
{
    galois_cuda_normuon_batched_clipped_ex(
        p_ptrs_host, reinterpret_cast<const void* const*>(g_ptrs_host),
        reinterpret_cast<void* const*>(m_ptrs_host), v_ptrs_host,
        count, rows, cols, lr, beta1, beta2, wd, bc2, norm_sq_dev_ptr, grad_scale, max_grad_norm, 0, 0);
}

void galois_cuda_normuon_batched_f32(
    float* const* p_ptrs_host, const float* const* g_ptrs_host,
    float* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols,
    float lr, float beta1, float beta2, float wd, float bc2, float gscale)
{
    galois_cuda_normuon_batched_clipped_f32(
        p_ptrs_host, g_ptrs_host, m_ptrs_host, v_ptrs_host,
        count, rows, cols, lr, beta1, beta2, wd, bc2, nullptr, gscale, 0.0f);
}

void galois_cuda_rc_muon_reset_telemetry() {
    if (!g_rc_muon_telem_dev) cudaMalloc(&g_rc_muon_telem_dev, 4 * sizeof(float));
    cudaMemsetAsync(g_rc_muon_telem_dev, 0, 4 * sizeof(float), 0);
}

void galois_cuda_rc_muon_read_telemetry(float* out_mult, float* out_csnr, float* out_cos) {
    float h[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    if (g_rc_muon_telem_dev) {
        cudaMemcpy(h, g_rc_muon_telem_dev, 4 * sizeof(float), cudaMemcpyDeviceToHost);
    }
    float c = fmaxf(h[3], 1.0f);
    if (out_mult) *out_mult = (h[3] > 0.0f) ? (h[0] / c) : 1.0f;
    if (out_csnr) *out_csnr = (h[3] > 0.0f) ? (h[1] / c) : 0.0f;
    if (out_cos)  *out_cos  = (h[3] > 0.0f) ? (h[2] / c) : 0.0f;
}

void galois_cuda_rc_muon_batched_clipped_ex(
    float* const* p_ptrs_host, const void* const* g_ptrs_host,
    void* const* m_ptrs_host, float* const* v_ptrs_host,
    int count, int rows, int cols, float lr, float wd_base_lr, float wd, float dtau,
    const float* norm_sq_dev_ptr, float grad_scale, float max_grad_norm,
    int g_is_bf16, int m_is_bf16)
{
    if (count <= 0) return;
    if (!g_rc_muon_telem_dev) {
        cudaMalloc(&g_rc_muon_telem_dev, 4 * sizeof(float));
        cudaMemsetAsync(g_rc_muon_telem_dev, 0, 4 * sizeof(float), 0);
    }
    const size_t max_batch_elems = 24ULL << 20;
    if (!(rows <= 16 && (size_t)rows * cols <= 8192) && count > 1 && (size_t)count * rows * cols > max_batch_elems) {
        int step_c = (int)(max_batch_elems / ((size_t)rows * cols));
        if (step_c < 1) step_c = 1;
        for (int off = 0; off < count; off += step_c) {
            int sub = (off + step_c <= count) ? step_c : (count - off);
            galois_cuda_rc_muon_batched_clipped_ex(
                p_ptrs_host + off, g_ptrs_host + off, m_ptrs_host + off, v_ptrs_host + off,
                sub, rows, cols, lr, wd_base_lr, wd, dtau, norm_sq_dev_ptr, grad_scale, max_grad_norm,
                g_is_bf16, m_is_bf16);
        }
        return;
    }

    ++g_wcache_epoch;
    int n = rows * cols;
    float aspect = sqrtf(fmaxf(1.0f, (float)rows / (float)cols));
    float lr_base = lr * aspect;
    float dtau_clamped = fminf(fmaxf(dtau, 1e-3f), 64.0f);
    // Token-clock continuous-time momentum & row-variance half-life (Zero-Constant Slim-0)
    float beta1 = powf(0.95f, dtau_clamped);
    float beta2 = beta1;
    // Decoupled data-clock weight decay (strictly invariant per MB of training data)
    float wd_step = fminf(fmaxf((wd_base_lr * aspect) * wd * dtau_clamped, 0.0f), 0.5f);
    float decay = 1.0f - wd_step;
    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;

    size_t p_bytes = (size_t)count * 5 * sizeof(void*);
    size_t sq_bytes = (size_t)count * 7 * sizeof(float);
    char* hm = static_cast<char*>(get_pinned_scratch(p_bytes + sq_bytes));
    auto* hp = reinterpret_cast<float**>(hm);
    auto* hg = reinterpret_cast<const void**>(hm + (size_t)count * sizeof(void*));
    auto* hm_p = reinterpret_cast<void**>(hm + (size_t)count * 2 * sizeof(void*));
    auto* hv = reinterpret_cast<float**>(hm + (size_t)count * 3 * sizeof(void*));
    auto* hw = reinterpret_cast<__nv_bfloat16**>(hm + (size_t)count * 4 * sizeof(void*));
    memset(hm + p_bytes, 0, sq_bytes);
    for (int i = 0; i < count; ++i) {
        hp[i] = p_ptrs_host[i]; hg[i] = g_ptrs_host[i]; hm_p[i] = m_ptrs_host[i];
        hv[i] = v_ptrs_host[i]; hw[i] = lookup_cached_w_bf16_buf(p_ptrs_host[i]);
    }
    char* dm = ensure_buf(g_muon_meta_dev, g_muon_meta_cap, p_bytes + sq_bytes);
    cudaMemcpyAsync(dm, hm, p_bytes + sq_bytes, cudaMemcpyHostToDevice, 0);
    auto* pd = reinterpret_cast<float**>(dm);
    auto* gd = reinterpret_cast<const void**>(dm + (size_t)count * sizeof(void*));
    auto* md = reinterpret_cast<void**>(dm + (size_t)count * 2 * sizeof(void*));
    auto* vd = reinterpret_cast<float**>(dm + (size_t)count * 3 * sizeof(void*));
    auto* wd_bf = reinterpret_cast<__nv_bfloat16**>(dm + (size_t)count * 4 * sizeof(void*));
    auto* stats = reinterpret_cast<float*>(dm + p_bytes);
    float* lr_arr = stats + 5 * count;
    float* bc2_arr = stats + 6 * count;

    if (rows <= 16 && n <= 8192) {
        k_rc_muon_small_rows_batched_ex<<<count, 256>>>(
            pd, gd, md, vd, wd_bf, rows, cols, lr_base, beta1, beta2, decay, dtau_clamped,
            norm_sq_dev_ptr, grad_scale, max_grad_norm, g_is_bf16, m_is_bf16, g_rc_muon_telem_dev);
        return;
    }

    int s = (rows <= cols) ? rows : cols;
    size_t tot_n = (size_t)count * n, tot_s2 = (size_t)count * s * s;
    float* x_all = ensure_buf(g_muon_x, g_muon_x_cap, tot_n);
    float* partials = ensure_buf(g_muon_partials_dev, g_muon_partials_cap, (size_t)count * 5 * 64);
    int n_units = ((n & 3) == 0) ? (n >> 2) : n;
    int nb = (n_units + 255) / 256; if (nb < 1) nb = 1; if (nb > 64) nb = 64;
    if (g_is_bf16) {
        if (m_is_bf16) k_rc_muon_nesterov_stats_batched_vec_ex<true, true><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, count, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
        else           k_rc_muon_nesterov_stats_batched_vec_ex<true, false><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, count, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
    } else {
        if (m_is_bf16) k_rc_muon_nesterov_stats_batched_vec_ex<false, true><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, count, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
        else           k_rc_muon_nesterov_stats_batched_vec_ex<false, false><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, count, n, beta1, norm_sq_dev_ptr, grad_scale, max_grad_norm);
    }

    k_rc_muon_compute_scale<<<(count + 63) / 64, 64>>>(
        vd, partials, stats, lr_arr, bc2_arr, count, nb, rows, lr_base, dtau_clamped, beta1, g_rc_muon_telem_dev);

    __nv_bfloat16* x_bf  = ensure_buf(g_muon_xbf,  g_muon_xbf_cap,  tot_n);
    __nv_bfloat16* a_bf  = ensure_buf(g_muon_abf,  g_muon_abf_cap,  tot_s2);
    __nv_bfloat16* a2_bf = ensure_buf(g_muon_b_bf, g_muon_b_bf_cap, tot_s2);
    __nv_bfloat16* bx_bf = ensure_buf(g_muon_ybf,  g_muon_ybf_cap,  tot_n);
    k_scale_to_bf16_batched_vec<<<dim3((n_units + 255) / 256, count), 256>>>(x_all, x_bf, stats, n);

    long long sx = (long long)n, sa = (long long)s * s;
    for (int it = 0; it < 5; ++it) {
        if (rows <= cols) {
            muon_bf16_bmm(CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, x_bf, cols, sx, x_bf, cols, sx, a_bf, rows, sa, count);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, a_bf, rows, sa, a_bf, rows, sa, a2_bf, rows, sa, count);
            launch_ns_combine_b_bf16(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, x_bf, cols, sx, a2_bf, rows, sa, bx_bf, cols, sx, count);
        } else {
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, x_bf, cols, sx, x_bf, cols, sx, a_bf, cols, sa, count);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, a_bf, cols, sa, a_bf, cols, sa, a2_bf, cols, sa, count);
            launch_ns_combine_b_bf16(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, a2_bf, cols, sa, x_bf, cols, sx, bx_bf, cols, sx, count);
        }
        launch_ns_update_x_bf16(x_bf, bx_bf, (int)tot_n, a_c);
    }
    k_rc_muon_apply_bf16_batched_vec<<<dim3(rows, count), (cols < 256) ? 64 : 256>>>(
        pd, x_bf, vd, wd_bf, lr_arr, bc2_arr, rows, cols, beta2, decay);
}

void galois_cuda_rc_muon_multi_dtau_clipped_ex(
    float* const* p_ptrs_host, const void* const* g_ptrs_host,
    void* const* m_ptrs_host, float* const* v_ptrs_host,
    const float* dtau_host,
    int count, int rows, int cols, float lr, float wd_base_lr, float wd, int rc_mode,
    const float* norm_sq_dev_ptr, float grad_scale, float max_grad_norm,
    int g_is_bf16, int m_is_bf16)
{
    if (count <= 0) return;
    if (!g_rc_muon_telem_dev) {
        cudaMalloc(&g_rc_muon_telem_dev, 4 * sizeof(float));
        cudaMemsetAsync(g_rc_muon_telem_dev, 0, 4 * sizeof(float), 0);
    }
    const size_t max_batch_elems = 24ULL << 20;
    if (!(rows <= 16 && (size_t)rows * cols <= 8192) && count > 1 && (size_t)count * rows * cols > max_batch_elems) {
        int step_c = (int)(max_batch_elems / ((size_t)rows * cols));
        if (step_c < 1) step_c = 1;
        for (int off = 0; off < count; off += step_c) {
            int sub = (off + step_c <= count) ? step_c : (count - off);
            galois_cuda_rc_muon_multi_dtau_clipped_ex(
                p_ptrs_host + off, g_ptrs_host + off, m_ptrs_host + off, v_ptrs_host + off,
                dtau_host + off, sub, rows, cols, lr, wd_base_lr, wd, rc_mode,
                norm_sq_dev_ptr, grad_scale, max_grad_norm, g_is_bf16, m_is_bf16);
        }
        return;
    }

    ++g_wcache_epoch;
    int n = rows * cols;
    float aspect = sqrtf(fmaxf(1.0f, (float)rows / (float)cols));
    float lr_base = lr * aspect;
    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;

    size_t p_bytes = (size_t)count * 5 * sizeof(void*);
    size_t sq_bytes = (size_t)count * 10 * sizeof(float);
    char* hm = static_cast<char*>(get_pinned_scratch(p_bytes + sq_bytes));
    auto* hp = reinterpret_cast<float**>(hm);
    auto* hg = reinterpret_cast<const void**>(hm + (size_t)count * sizeof(void*));
    auto* hm_p = reinterpret_cast<void**>(hm + (size_t)count * 2 * sizeof(void*));
    auto* hv = reinterpret_cast<float**>(hm + (size_t)count * 3 * sizeof(void*));
    auto* hw = reinterpret_cast<__nv_bfloat16**>(hm + (size_t)count * 4 * sizeof(void*));
    memset(hm + p_bytes, 0, (size_t)count * 9 * sizeof(float));
    float* h_dtau = reinterpret_cast<float*>(hm + p_bytes) + 9 * count;
    for (int i = 0; i < count; ++i) {
        hp[i] = p_ptrs_host[i]; hg[i] = g_ptrs_host[i]; hm_p[i] = m_ptrs_host[i];
        hv[i] = v_ptrs_host[i]; hw[i] = lookup_cached_w_bf16_buf(p_ptrs_host[i]);
        h_dtau[i] = dtau_host[i];
    }
    char* dm = ensure_buf(g_muon_meta_dev, g_muon_meta_cap, p_bytes + sq_bytes);
    cudaMemcpyAsync(dm, hm, p_bytes + sq_bytes, cudaMemcpyHostToDevice, 0);
    auto* pd = reinterpret_cast<float**>(dm);
    auto* gd = reinterpret_cast<const void**>(dm + (size_t)count * sizeof(void*));
    auto* md = reinterpret_cast<void**>(dm + (size_t)count * 2 * sizeof(void*));
    auto* vd = reinterpret_cast<float**>(dm + (size_t)count * 3 * sizeof(void*));
    auto* wd_bf = reinterpret_cast<__nv_bfloat16**>(dm + (size_t)count * 4 * sizeof(void*));
    auto* stats = reinterpret_cast<float*>(dm + p_bytes);
    float* lr_arr = stats + 5 * count;
    float* bc2_arr = stats + 6 * count;
    float* beta2_arr = stats + 7 * count;
    float* decay_arr = stats + 8 * count;
    const float* dtau_dev = stats + 9 * count;

    if (rows <= 16 && n <= 8192) {
        k_rc_muon_small_rows_multi_ex<<<count, 256>>>(
            pd, gd, md, vd, wd_bf, dtau_dev, rows, cols, lr_base, wd_base_lr, aspect, wd, rc_mode,
            norm_sq_dev_ptr, grad_scale, max_grad_norm, g_is_bf16, m_is_bf16, g_rc_muon_telem_dev);
        return;
    }

    int s = (rows <= cols) ? rows : cols;
    size_t tot_n = (size_t)count * n, tot_s2 = (size_t)count * s * s;
    float* x_all = ensure_buf(g_muon_x, g_muon_x_cap, tot_n);
    float* partials = ensure_buf(g_muon_partials_dev, g_muon_partials_cap, (size_t)count * 5 * 64);
    int n_units = ((n & 3) == 0) ? (n >> 2) : n;
    int nb = (n_units + 255) / 256; if (nb < 1) nb = 1; if (nb > 64) nb = 64;
    if (g_is_bf16) {
        if (m_is_bf16) k_rc_muon_nesterov_stats_multi_vec_ex<true, true><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, dtau_dev, rc_mode, count, n, norm_sq_dev_ptr, grad_scale, max_grad_norm);
        else           k_rc_muon_nesterov_stats_multi_vec_ex<true, false><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, dtau_dev, rc_mode, count, n, norm_sq_dev_ptr, grad_scale, max_grad_norm);
    } else {
        if (m_is_bf16) k_rc_muon_nesterov_stats_multi_vec_ex<false, true><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, dtau_dev, rc_mode, count, n, norm_sq_dev_ptr, grad_scale, max_grad_norm);
        else           k_rc_muon_nesterov_stats_multi_vec_ex<false, false><<<dim3(nb, count), 256>>>(gd, md, x_all, partials, dtau_dev, rc_mode, count, n, norm_sq_dev_ptr, grad_scale, max_grad_norm);
    }

    k_rc_muon_compute_scale_multi<<<(count + 63) / 64, 64>>>(
        vd, partials, stats, dtau_dev, lr_arr, bc2_arr, beta2_arr, decay_arr,
        count, nb, rows, lr_base, wd_base_lr, aspect, wd, rc_mode, g_rc_muon_telem_dev);

    __nv_bfloat16* x_bf  = ensure_buf(g_muon_xbf,  g_muon_xbf_cap,  tot_n);
    __nv_bfloat16* a_bf  = ensure_buf(g_muon_abf,  g_muon_abf_cap,  tot_s2);
    __nv_bfloat16* a2_bf = ensure_buf(g_muon_b_bf, g_muon_b_bf_cap, tot_s2);
    __nv_bfloat16* bx_bf = ensure_buf(g_muon_ybf,  g_muon_ybf_cap,  tot_n);
    k_scale_to_bf16_batched_vec<<<dim3((n_units + 255) / 256, count), 256>>>(x_all, x_bf, stats, n);

    long long sx = (long long)n, sa = (long long)s * s;
    for (int it = 0; it < 5; ++it) {
        if (rows <= cols) {
            muon_bf16_bmm(CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, x_bf, cols, sx, x_bf, cols, sx, a_bf, rows, sa, count);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, rows, rows, rows, a_bf, rows, sa, a_bf, rows, sa, a2_bf, rows, sa, count);
            launch_ns_combine_b_bf16(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, x_bf, cols, sx, a2_bf, rows, sa, bx_bf, cols, sx, count);
        } else {
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, x_bf, cols, sx, x_bf, cols, sx, a_bf, cols, sa, count);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, cols, cols, a_bf, cols, sa, a_bf, cols, sa, a2_bf, cols, sa, count);
            launch_ns_combine_b_bf16(a_bf, a2_bf, a2_bf, (int)tot_s2, b_c, c_c);
            muon_bf16_bmm(CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, a2_bf, cols, sa, x_bf, cols, sx, bx_bf, cols, sx, count);
        }
        launch_ns_update_x_bf16(x_bf, bx_bf, (int)tot_n, a_c);
    }
    k_rc_muon_apply_bf16_multi_vec<<<dim3(rows, count), (cols < 256) ? 64 : 256>>>(
        pd, x_bf, vd, wd_bf, lr_arr, bc2_arr, beta2_arr, decay_arr, rows, cols);
}

} // extern "C"
