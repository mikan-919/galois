#pragma once
#include "00/common.cuh"

extern "C" {
// Read-only softmax for Shared-Bank Looped MES-KV (reads hist_mass/hist_bp[c], no atomicAdd)
__global__ void k_mes_softmax_fwd_ro(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ hist_mass,
    const unsigned short* __restrict__ hist_bp,
    __nv_bfloat16* __restrict__ p_buf,
    float* __restrict__ lse,
    int n_heads, int n_chunks, int seq_len, int chunk_sz, int bank_cap, int c, int m_cap)
{
    int q_loc = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int t = c * chunk_sz + q_loc;
    __nv_bfloat16* p_row = p_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    if (t >= seq_len) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        return;
    }
    int h = bh % n_heads;
    float rec_slope = (h < (n_heads >> 1)) ? 0.0f : 0.08f;
    const __nv_bfloat16* s_row = s_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    size_t hist_base = ((size_t)bh * n_chunks + c) * bank_cap;
    const float* my_mass = hist_mass + hist_base;
    const unsigned short* my_bp = hist_bp + hist_base;

    __shared__ float smem[32];
    float local_max = -1e30f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_mass[m];
        if (sm > 0.0f) {
            float age = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) - rec_slope * __logf(1.0f + age);
            if (v > local_max) local_max = v;
        }
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(0xffffffff, local_max, off);
        if (other > local_max) local_max = other;
    }
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        int n_warps = (blockDim.x + 31) >> 5;
        float v = (lane < n_warps) ? smem[lane] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) {
            float other = __shfl_down_sync(0xffffffff, v, off);
            if (other > v) v = other;
        }
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float gmax = smem[0];

    if (gmax < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        if (tid == 0) lse[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    float local_sum = 0.0f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_mass[m];
        if (sm > 0.0f) {
            float age = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) - rec_slope * __logf(1.0f + age);
            local_sum += __expf(v - gmax);
        }
    }
    float gsum = mes_block_reduce_sum(local_sum, smem);
    float inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;

    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_mass[m];
        float p = 0.0f;
        if (sm > 0.0f) {
            float age = (float)(t - (int)my_bp[m]);
            float v = __bfloat162float(s_row[m]) - rec_slope * __logf(1.0f + age);
            p = __expf(v - gmax) * inv_sum;
        }
        p_row[m] = __float2bfloat16(p);
    }
    if (tid == 0) {
        lse[(size_t)bh * seq_len + t] = gmax + __logf(fmaxf(gsum, 1e-30f));
    }
}

__global__ void k_mes_add_inplace_f32(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_mes_zero_chunk0_ro_f32(
    float* __restrict__ o_pad, float* __restrict__ lse,
    int bh, int chunk_sz, int seq_len, int pad_len, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot_o0 = (size_t)bh * chunk_sz * head_dim;
    if (idx < tot_o0) {
        int d = (int)(idx % head_dim);
        size_t tmp = idx / head_dim;
        int q = (int)(tmp % chunk_sz);
        size_t b_h = tmp / chunk_sz;
        o_pad[(b_h * pad_len + q) * head_dim + d] = 0.0f;
    }
    size_t tot_l0 = (size_t)bh * chunk_sz;
    if (idx < tot_l0) {
        int q = (int)(idx % chunk_sz);
        size_t b_h = idx / chunk_sz;
        if (q < seq_len) lse[b_h * seq_len + q] = -1e30f;
    }
}

void galois_cuda_mes_kv_fwd_shared_f32(
    const float* q, const float* k, const float* v, const float* beta_logit,
    int* assign_out, unsigned short* k_old_out, unsigned short* v_old_out, float* mass_old_out,
    float* hist_mass_out, unsigned short* hist_bp_out, int* hist_act_out,
    unsigned short* hist_bk16_out, unsigned short* hist_bv16_out,
    float* final_bk_out, float* final_bv_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bank = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    float* bk     = final_bk_out;
    float* bv     = final_bv_out;
    float* bmass  = ensure_buf(g_mes_bmass,  g_mes_bmass_cap,  total_m_bank);
    float* butil  = ensure_buf(g_mes_butil,  g_mes_butil_cap,  total_m_bank);
    float* udelta = ensure_buf(g_mes_udelta, g_mes_udelta_cap, total_m_bank);
    unsigned short* bpos = ensure_buf(g_mes_bpos, g_mes_bpos_cap, total_m_bank);
    int* cur_act  = ensure_buf(g_mes_act,    g_mes_act_cap,    (size_t)bh);

    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_bank);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_bank);
    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    size_t init_n = total_kv_bank;
    size_t tot_o0 = (size_t)bh * chunk_sz * head_dim;
    if (tot_o0 > init_n) init_n = tot_o0;
    k_mes_init_zero<<<(int)((init_n + 255) / 256), 256>>>(
        bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
        hist_mass_out, hist_bp_out, hist_act_out, o_pad, lse,
        bh, n_chunks, chunk_sz, seq_len, pad_len, bank_cap, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = 0; c < n_chunks; ++c) {
        if (c > 0) {
            // Snapshot BF16 bank for Read-Only Looped passes
            cudaMemcpyAsync(hist_bk16_out + (size_t)c * total_kv_bank, bk16,
                            total_kv_bank * sizeof(unsigned short), cudaMemcpyDeviceToDevice, 0);
            cudaMemcpyAsync(hist_bv16_out + (size_t)c * total_kv_bank, bv16,
                            total_kv_bank * sizeof(unsigned short), cudaMemcpyDeviceToDevice, 0);

            int m_cap = c * chunk_sz;
            if (m_cap > bank_cap) m_cap = bank_cap;
            if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
            if (m_cap > bank_cap) m_cap = bank_cap;
            long long str_s = (long long)chunk_sz * m_cap;

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_mes_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, bmass, bpos, p_buf, lse, udelta, n_heads, seq_len, chunk_sz, bank_cap, c, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_k,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        if (c < n_chunks - 1) {
            if (head_dim == 32 && bank_cap <= 256 && chunk_sz <= 64) {
                k_mes_update_chunk_smem<<<bh, 256>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, n_chunks, chunk_sz, c, bank_cap, tau);
            } else if (head_dim == 64 && bank_cap <= 256 && chunk_sz <= 128) {
                static bool smem64_init = false;
                if (!smem64_init) {
                    cudaFuncSetAttribute(k_mes_update_chunk_smem64, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
                    smem64_init = true;
                }
                k_mes_update_chunk_smem64<<<bh, 256, 65536>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, n_chunks, chunk_sz, c, bank_cap, tau);
            } else {
                k_mes_update_chunk<<<bh, 256>>>(
                    k, v, beta_logit, bk, bv, bk16, bv16, bmass, butil, udelta, bpos, cur_act,
                    assign_out, (__nv_bfloat16*)k_old_out, (__nv_bfloat16*)v_old_out, mass_old_out,
                    hist_mass_out, hist_bp_out, hist_act_out,
                    batch, seq_len, n_heads, head_dim, n_chunks, chunk_sz, c, bank_cap, tau);
            }
        }
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_mes_kv_bwd_shared_f32(
    const float* q, const float* k, const float* v, const float* beta_logit,
    const int* assign, const unsigned short* k_old_in, const unsigned short* v_old_in, const float* mass_old_in,
    const float* hist_mass, const unsigned short* hist_bp, const int* hist_act,
    const float* final_bk, const float* final_bv,
    const float* ext_gk, const float* ext_gv,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc, float* dbeta_logit_out,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, float tau)
{
    (void)hist_act;
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bank = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    if (n_chunks <= 1) {
        cudaMemsetAsync(dbeta_logit_out, 0, (size_t)bh * seq_len * sizeof(float), 0);
        cudaMemsetAsync(dq, 0, total_kv_in * sizeof(float), 0);
        return;
    }

    float* bk = ensure_buf(g_mes_bk, g_mes_bk_cap, total_kv_bank);
    float* bv = ensure_buf(g_mes_bv, g_mes_bv_cap, total_kv_bank);
    float* gk = ensure_buf(g_mes_gk, g_mes_gk_cap, total_kv_bank);
    float* gv = ensure_buf(g_mes_gv, g_mes_gv_cap, total_kv_bank);
    float* gmass = ensure_buf(g_mes_gmass, g_mes_gmass_cap, total_m_bank);
    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_bank);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_bank);

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);

    size_t bwd_init_n = total_kv_bank;
    size_t tot_dq0 = (size_t)bh * chunk_sz * head_dim;
    size_t tot_bl = (size_t)bh * seq_len;
    if (tot_dq0 > bwd_init_n) bwd_init_n = tot_dq0;
    if (tot_bl > bwd_init_n) bwd_init_n = tot_bl;
    k_mes_bwd_init<<<(int)((bwd_init_n + 255) / 256), 256>>>(
        final_bk, final_bv, hist_mass, bk, bv, bk16, bv16, gk, gv, gmass, dq_pad, dbeta_logit_out,
        bh, n_chunks, chunk_sz, seq_len, pad_len, bank_cap, head_dim);

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = n_chunks - 1; c >= 1; --c) {
        int m_cap = c * chunk_sz;
        if (m_cap > bank_cap) m_cap = bank_cap;
        if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
        if (m_cap > bank_cap) m_cap = bank_cap;
        long long str_s = (long long)chunk_sz * m_cap;
        size_t s_elems = (size_t)bh * chunk_sz * m_cap;

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &scale,
                                   bk16, CUDA_R_16BF, head_dim, str_k,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &one,
                                   bv16, CUDA_R_16BF, head_dim, str_k,
                                   do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_mes_bwd_p_ds<<<dim3(chunk_sz, bh), 128>>>(
            s_buf, dp_buf, hist_mass, hist_bp, lse, d_arr, p_buf, ds_buf, gmass,
            n_heads, n_chunks, chunk_sz, seq_len, bank_cap, c, m_cap, s_elems, scale);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                   head_dim, m_cap, chunk_sz, &one,
                                   do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   p_buf, CUDA_R_16BF, m_cap, str_s,
                                   &one, gv, CUDA_R_32F, head_dim, str_k,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                   head_dim, m_cap, chunk_sz, &one,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   ds_buf, CUDA_R_16BF, m_cap, str_s,
                                   &one, gk, CUDA_R_32F, head_dim, str_k,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // Inject exact gradients accumulated from Read-Only Looped passes (Loops 1..K-1)
        if (ext_gk != nullptr) {
            k_mes_add_inplace_f32<<<(int)((total_kv_bank + 255) / 256), 256>>>(
                gk, ext_gk + (size_t)c * total_kv_bank, total_kv_bank);
        }
        if (ext_gv != nullptr) {
            k_mes_add_inplace_f32<<<(int)((total_kv_bank + 255) / 256), 256>>>(
                gv, ext_gv + (size_t)c * total_kv_bank, total_kv_bank);
        }

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                   head_dim, chunk_sz, m_cap, &one,
                                   bk16, CUDA_R_16BF, head_dim, str_k,
                                   ds_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        if (head_dim == 32 && bank_cap <= 1024 && chunk_sz <= 256) {
            k_mes_rewind_chunk_bwd_waves<<<bh, 256>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, chunk_sz, bank_cap, c - 1, tau);
        } else if (head_dim == 64 && bank_cap <= 1024 && chunk_sz <= 256) {
            k_mes_rewind_chunk_bwd_waves64<<<bh, 256>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, chunk_sz, bank_cap, c - 1, tau);
        } else {
            k_mes_rewind_chunk_bwd<<<bh, head_dim>>>(
                k, v, beta_logit, assign,
                (const __nv_bfloat16*)k_old_in, (const __nv_bfloat16*)v_old_in, mass_old_in,
                bk, bv, bk16, bv16, gk, gv, gmass, dk_acc, dv_acc, dbeta_logit_out,
                batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, c - 1, tau);
        }
    }

    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_kv_in + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_mes_kv_readonly_fwd_f32(
    const float* q,
    const unsigned short* hist_bk16, const unsigned short* hist_bv16,
    const float* hist_mass, const unsigned short* hist_bp,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    size_t tot_o0 = (size_t)bh * chunk_sz * head_dim;
    k_mes_zero_chunk0_ro_f32<<<(int)((tot_o0 + 255) / 256), 256>>>(
        o_pad, lse, bh, chunk_sz, seq_len, pad_len, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = 1; c < n_chunks; ++c) {
        int m_cap = c * chunk_sz;
        if (m_cap > bank_cap) m_cap = bank_cap;
        if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
        if (m_cap > bank_cap) m_cap = bank_cap;
        long long str_s = (long long)chunk_sz * m_cap;
        const __nv_bfloat16* bk16_c = (const __nv_bfloat16*)(hist_bk16 + (size_t)c * total_kv_bank);
        const __nv_bfloat16* bv16_c = (const __nv_bfloat16*)(hist_bv16 + (size_t)c * total_kv_bank);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &scale,
                                   bk16_c, CUDA_R_16BF, head_dim, str_k,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_mes_softmax_fwd_ro<<<dim3(chunk_sz, bh), 128>>>(
            s_buf, hist_mass, hist_bp, p_buf, lse, n_heads, n_chunks, seq_len, chunk_sz, bank_cap, c, m_cap);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                   head_dim, chunk_sz, m_cap, &one,
                                   bv16_c, CUDA_R_16BF, head_dim, str_k,
                                   p_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_mes_kv_readonly_bwd_f32(
    const float* q,
    const unsigned short* hist_bk16, const unsigned short* hist_bv16,
    const float* hist_mass, const unsigned short* hist_bp,
    const float* out, const float* dout, const float* lse,
    float* dq, float* ext_gk_acc, float* ext_gv_acc,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bank = (size_t)bh * bank_cap * head_dim;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    if (n_chunks <= 1) {
        cudaMemsetAsync(dq, 0, total_kv_in * sizeof(float), 0);
        return;
    }

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);

    cudaMemsetAsync(dq_pad, 0, total_q_pad * sizeof(float), 0);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)bank_cap * head_dim;

    for (int c = 1; c < n_chunks; ++c) {
        int m_cap = c * chunk_sz;
        if (m_cap > bank_cap) m_cap = bank_cap;
        if (m_cap > 0) m_cap = ((m_cap + 15) / 16) * 16;
        if (m_cap > bank_cap) m_cap = bank_cap;
        long long str_s = (long long)chunk_sz * m_cap;
        size_t s_elems = (size_t)bh * chunk_sz * m_cap;
        const __nv_bfloat16* bk16_c = (const __nv_bfloat16*)(hist_bk16 + (size_t)c * total_kv_bank);
        const __nv_bfloat16* bv16_c = (const __nv_bfloat16*)(hist_bv16 + (size_t)c * total_kv_bank);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &scale,
                                   bk16_c, CUDA_R_16BF, head_dim, str_k,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &one,
                                   bv16_c, CUDA_R_16BF, head_dim, str_k,
                                   do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_mes_bwd_p_ds<<<dim3(chunk_sz, bh), 128>>>(
            s_buf, dp_buf, hist_mass, hist_bp, lse, d_arr, p_buf, ds_buf, nullptr,
            n_heads, n_chunks, chunk_sz, seq_len, bank_cap, c, m_cap, s_elems, scale);

        if (ext_gv_acc != nullptr) {
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &one, ext_gv_acc + (size_t)c * total_kv_bank, CUDA_R_32F, head_dim, str_k,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        if (ext_gk_acc != nullptr) {
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &one, ext_gk_acc + (size_t)c * total_kv_bank, CUDA_R_32F, head_dim, str_k,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                   head_dim, chunk_sz, m_cap, &one,
                                   bk16_c, CUDA_R_16BF, head_dim, str_k,
                                   ds_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_kv_in + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
}

// Learnable Norm-Preserving 1-step Query-Aligned Key-Shift Mix:
// k_out[t] = cos(pi/2 * s_t) * k_in[t] + sin(pi/2 * s_t) * q_in[t-1]
// Packed multi-token-per-block launch: threadIdx.x = d, threadIdx.y = local token idx
__global__ void k_mes_key_shift_fwd_f32(
    const float* __restrict__ k_in,
    const float* __restrict__ q_in,
    const float* __restrict__ shift_logit,
    float* __restrict__ k_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x * blockDim.y + threadIdx.y;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (t >= seq_len || d >= head_dim) return;
    int b = bh / n_heads;
    int h = bh % n_heads;

    size_t cur_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    if (t == 0) {
        k_out[cur_off] = k_in[cur_off];
        return;
    }
    float shift_bias = (h < (n_heads >> 1)) ? -4.0f : -0.5f;
    float logit = shift_logit[((size_t)b * seq_len + t) * n_heads + h] + shift_bias;
    float s = 1.0f / (1.0f + __expf(-logit));
    float theta = 1.5707963268f * s;
    float c0 = cosf(theta);
    float c1 = sinf(theta);
    size_t prev_off = (((size_t)b * seq_len + (t - 1)) * n_heads + h) * head_dim + d;
    k_out[cur_off] = c0 * k_in[cur_off] + c1 * q_in[prev_off];
}

__global__ void k_mes_key_shift_bwd_f32(
    const float* __restrict__ k_in,
    const float* __restrict__ q_in,
    const float* __restrict__ shift_logit,
    const float* __restrict__ dk_out,
    float* __restrict__ dk_in_acc,
    float* __restrict__ dq_in_acc,
    float* __restrict__ dshift_logit_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x * blockDim.y + threadIdx.y;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (t >= seq_len || d >= head_dim) return;
    int b = bh / n_heads;
    int h = bh % n_heads;

    __shared__ float s_red[32];

    size_t cur_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    float dko_cur = dk_out[cur_off];
    float s_cur = 0.0f;
    float c0_cur = 1.0f;
    float c1_cur = 0.0f;
    float part = 0.0f;
    if (t > 0) {
        float shift_bias = (h < (n_heads >> 1)) ? -4.0f : -0.5f;
        float logit = shift_logit[((size_t)b * seq_len + t) * n_heads + h] + shift_bias;
        s_cur = 1.0f / (1.0f + __expf(-logit));
        float theta = 1.5707963268f * s_cur;
        c0_cur = cosf(theta);
        c1_cur = sinf(theta);
        size_t prev_off = (((size_t)b * seq_len + (t - 1)) * n_heads + h) * head_dim + d;
        part = dko_cur * (c0_cur * q_in[prev_off] - c1_cur * k_in[cur_off]);
    }
    float d_theta = 0.0f;
    if (blockDim.y > 1) {
        // Guaranteed head_dim <= 32: each threadIdx.y is a single independent warp
        d_theta = part;
        for (int off = 16; off > 0; off >>= 1) d_theta += __shfl_down_sync(0xffffffff, d_theta, off);
    } else {
        d_theta = mes_block_reduce_sum(part, s_red);
    }
    if (d == 0) {
        dshift_logit_out[((size_t)b * seq_len + t) * n_heads + h] =
            (t > 0) ? (d_theta * 1.5707963268f * s_cur * (1.0f - s_cur)) : 0.0f;
    }

    dk_in_acc[cur_off] += c0_cur * dko_cur;
    if (t + 1 < seq_len) {
        float shift_bias = (h < (n_heads >> 1)) ? -4.0f : -0.5f;
        float logit_next = shift_logit[((size_t)b * seq_len + (t + 1)) * n_heads + h] + shift_bias;
        float s_next = 1.0f / (1.0f + __expf(-logit_next));
        float c1_next = sinf(1.5707963268f * s_next);
        size_t next_off = (((size_t)b * seq_len + (t + 1)) * n_heads + h) * head_dim + d;
        dq_in_acc[cur_off] += c1_next * dk_out[next_off];
    }
}

void galois_cuda_mes_key_shift_fwd_f32(
    const float* k_in, const float* q_in, const float* shift_logit, float* k_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int ty = (head_dim == 32) ? 8 : 1;
    k_mes_key_shift_fwd_f32<<<dim3((seq_len + ty - 1) / ty, batch * n_heads), dim3(head_dim, ty)>>>(
        k_in, q_in, shift_logit, k_out, batch, seq_len, n_heads, head_dim);
}

void galois_cuda_mes_key_shift_bwd_f32(
    const float* k_in, const float* q_in, const float* shift_logit, const float* dk_out,
    float* dk_in_acc, float* dq_in_acc, float* dshift_logit_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int ty = (head_dim == 32) ? 8 : 1;
    k_mes_key_shift_bwd_f32<<<dim3((seq_len + ty - 1) / ty, batch * n_heads), dim3(head_dim, ty)>>>(
        k_in, q_in, shift_logit, dk_out, dk_in_acc, dq_in_acc, dshift_logit_out, batch, seq_len, n_heads, head_dim);
}

// Exact LSE-Coupled Dual Attention Merge (SWA + MES-KV single-softmax union + output gate)
// o_swa, o_lm, out: [B, T, H, D]; lse_swa, gloc, gglb: [B, T, H]; lse_lm: [B, H, T]
__global__ void k_mes_lse_merge_fwd_f32(
    const float* __restrict__ o_swa,
    const float* __restrict__ lse_swa,
    const float* __restrict__ o_lm,
    const float* __restrict__ lse_lm,
    const float* __restrict__ gloc,
    const float* __restrict__ gglb,
    float* __restrict__ out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    size_t rh = idx / head_dim;
    int h = (int)(rh % n_heads);
    size_t bt = rh / n_heads;
    int t = (int)(bt % seq_len);
    int b = (int)(bt / seq_len);

    float l1 = lse_swa[rh];
    float l2 = lse_lm[((size_t)b * n_heads + h) * seq_len + t];
    float w2 = 0.0f;
    if (l2 > -1e20f) {
        float diff = fmaxf(-50.0f, fminf(50.0f, l2 - l1 + gglb[rh]));
        w2 = 1.0f / (1.0f + __expf(-diff));
    }
    float w1 = 1.0f - w2;
    float sig_out = 1.0f / (1.0f + __expf(-gloc[rh]));
    float o_u = w1 * o_swa[idx] + w2 * o_lm[idx];
    out[idx] = sig_out * o_u;
}

__global__ void k_mes_lse_merge_bwd_f32(
    const float* __restrict__ o_swa,
    const float* __restrict__ lse_swa,
    const float* __restrict__ o_lm,
    const float* __restrict__ lse_lm,
    const float* __restrict__ gloc,
    const float* __restrict__ gglb,
    const float* __restrict__ dout,
    float* __restrict__ o_union_out,
    float* __restrict__ do_swa_out,
    float* __restrict__ do_lm_out,
    float* __restrict__ dgloc_out,
    float* __restrict__ dgglb_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int r = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int rows = batch * seq_len;
    if (r >= rows || h >= n_heads || d >= head_dim) return;

    int b = r / seq_len;
    int t = r % seq_len;
    size_t rh = (size_t)r * n_heads + h;
    size_t idx = rh * head_dim + d;

    float l1 = lse_swa[rh];
    float l2 = lse_lm[((size_t)b * n_heads + h) * seq_len + t];
    float w2 = 0.0f;
    int has_lm = (l2 > -1e20f) ? 1 : 0;
    if (has_lm) {
        float diff = fmaxf(-50.0f, fminf(50.0f, l2 - l1 + gglb[rh]));
        w2 = 1.0f / (1.0f + __expf(-diff));
    }
    float w1 = 1.0f - w2;
    float sig_out = 1.0f / (1.0f + __expf(-gloc[rh]));

    float os = o_swa[idx];
    float ol = o_lm[idx];
    float o_u = w1 * os + w2 * ol;
    float dy = dout[idx];
    float do_u = dy * sig_out;

    o_union_out[idx] = o_u;
    do_swa_out[idx] = w1 * do_u;
    do_lm_out[idx] = w2 * do_u;

    __shared__ float s_red[32];
    float dot_out = mes_block_reduce_sum(dy * o_u, s_red);
    if (d == 0) {
        dgloc_out[rh] = dot_out * sig_out * (1.0f - sig_out);
    }
    __syncthreads();
    float dot_diff = mes_block_reduce_sum(do_u * (ol - os), s_red);
    if (d == 0) {
        dgglb_out[rh] = has_lm ? (dot_diff * w1 * w2) : 0.0f;
    }
}

void galois_cuda_mes_lse_merge_fwd_f32(
    const float* o_swa, const float* lse_swa, const float* o_lm, const float* lse_lm,
    const float* gloc, const float* gglb, float* out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    k_mes_lse_merge_fwd_f32<<<(int)((total + 255) / 256), 256>>>(
        o_swa, lse_swa, o_lm, lse_lm, gloc, gglb, out, batch, seq_len, n_heads, head_dim);
}

void galois_cuda_mes_lse_merge_bwd_f32(
    const float* o_swa, const float* lse_swa, const float* o_lm, const float* lse_lm,
    const float* gloc, const float* gglb, const float* dout,
    float* o_union_out, float* do_swa_out, float* do_lm_out, float* dgloc_out, float* dgglb_out,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int rows = batch * seq_len;
    k_mes_lse_merge_bwd_f32<<<dim3(rows, n_heads), head_dim>>>(
        o_swa, lse_swa, o_lm, lse_lm, gloc, gglb, dout,
        o_union_out, do_swa_out, do_lm_out, dgloc_out, dgglb_out,
        batch, seq_len, n_heads, head_dim);
}



} // extern "C"
