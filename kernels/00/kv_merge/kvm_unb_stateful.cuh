#pragma once
#include "00/common.cuh"

extern "C" {
// ============================================================================
// Stateful Persistent Unbounded KV-Merge (Training FWD + Exact BWD)
// ============================================================================

__global__ void k_unb_st_prep_bank(
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int* __restrict__ bp,
    int* __restrict__ cur_active,
    const int* __restrict__ reset_lanes,
    int seq_len, int n_heads, int head_dim, int bank_cap)
{
    int bh = blockIdx.x;
    int b = bh / n_heads;
    int tid = threadIdx.x;
    int rst = reset_lanes ? reset_lanes[b] : 0;

    __shared__ int s_act;
    if (tid == 0) s_act = cur_active[bh];
    __syncthreads();
    int act = s_act;
    if (act > bank_cap) act = bank_cap;

    float* my_bk = bk + (size_t)bh * bank_cap * head_dim;
    float* my_bv = bv + (size_t)bh * bank_cap * head_dim;
    float* my_bs = bs + (size_t)bh * bank_cap;
    int* my_bp = bp + (size_t)bh * bank_cap;

    if (rst) {
        for (int m = tid; m < act; m += blockDim.x) {
            my_bs[m] = 0.0f;
            my_bp[m] = -1000000;
        }
        size_t tot = (size_t)act * head_dim;
        for (size_t i = tid; i < tot; i += blockDim.x) {
            my_bk[i] = 0.0f;
            my_bv[i] = 0.0f;
        }
        if (tid == 0) cur_active[bh] = 0;
    } else {
        for (int m = tid; m < act; m += blockDim.x) {
            if (my_bs[m] > 0.0f) {
                my_bp[m] -= seq_len;
            } else {
                my_bp[m] = -1000000;
            }
        }
    }
}

__global__ void k_unb_st_snapshot_meta(
    const int* __restrict__ bp,
    const int* __restrict__ cur_active,
    int* __restrict__ hist_bp,
    int* __restrict__ hist_active,
    int bh_total, int n_chunks, int c, int bank_cap, int m_cap)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)bh_total * m_cap;
    if (idx < total) {
        int bh = (int)(idx / m_cap);
        int m  = (int)(idx % m_cap);
        hist_bp[((size_t)bh * n_chunks + c) * bank_cap + m] = bp[(size_t)bh * bank_cap + m];
    }
    if (idx < (size_t)bh_total) {
        hist_active[(size_t)idx * n_chunks + c] = cur_active[idx];
    }
}

__global__ void k_unb_st_softmax_fwd(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ bs,
    const int* __restrict__ bp,
    __nv_bfloat16* __restrict__ p_buf,
    float* __restrict__ lse_out,
    int n_heads, int seq_len, int bank_cap, int chunk_sz, int c, int m_cap)
{
    int q_loc = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x;
    int t = c * chunk_sz + q_loc;
    int h_idx = bh % n_heads;

    if (m_cap <= 0) {
        if (tid == 0 && t < seq_len) lse_out[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    const __nv_bfloat16* s_row = s_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    __nv_bfloat16* p_row = p_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    const float* my_bs = bs + (size_t)bh * bank_cap;
    const int* my_bp = bp + (size_t)bh * bank_cap;
    float slope_tok = 0.25f * ldexpf(1.0f, -h_idx) * (1.0f / 128.0f);

    float local_max = -1e30f;
    if (t < seq_len) {
        for (int m = tid; m < m_cap; m += blockDim.x) {
            float sm = my_bs[m];
            if (sm > 0.0f) {
                float age_tok = (float)(t - my_bp[m]);
                float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
                if (v > local_max) local_max = v;
            }
        }
    }
    __shared__ float sh[128];
    sh[tid] = local_max;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off && sh[tid + off] > sh[tid]) sh[tid] = sh[tid + off];
        __syncthreads();
    }
    float mx = sh[0];
    if (mx < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) p_row[m] = __float2bfloat16(0.0f);
        if (tid == 0 && t < seq_len) lse_out[(size_t)bh * seq_len + t] = -1e30f;
        return;
    }

    float local_sum = 0.0f;
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age_tok = (float)(t - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
            local_sum += __expf(v - mx);
        }
    }
    sh[tid] = local_sum;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    float inv_denom = 1.0f / (sh[0] + 1e-20f);
    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = my_bs[m];
        if (sm > 0.0f) {
            float age_tok = (float)(t - my_bp[m]);
            float v = __bfloat162float(s_row[m]) + __logf(sm) - slope_tok * age_tok;
            p_row[m] = __float2bfloat16(__expf(v - mx) * inv_denom);
        } else {
            p_row[m] = __float2bfloat16(0.0f);
        }
    }
    if (tid == 0 && t < seq_len) {
        lse_out[(size_t)bh * seq_len + t] = mx + __logf(sh[0] + 1e-20f);
    }
}

__global__ void k_unb_st_merge_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ sim_buf,
    const float* __restrict__ k_invn,
    const float* __restrict__ bn,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int* __restrict__ bp,
    int* __restrict__ cur_active,
    int* __restrict__ assign_out,
    int seq_len, int n_heads, int head_dim, int chunk_sz, int c, int m_cap, int bank_cap, float tau)
{
    int bh = blockIdx.x;
    int b = bh / n_heads;
    int h = bh % n_heads;
    int tid = threadIdx.x; // 0..255

    int t_start = c * chunk_sz;
    int t_end = t_start + chunk_sz;
    if (t_end > seq_len) t_end = seq_len;
    int c_len = t_end - t_start;

    float* my_bk = bk + (size_t)bh * bank_cap * head_dim;
    float* my_bv = bv + (size_t)bh * bank_cap * head_dim;
    float* my_bs = bs + (size_t)bh * bank_cap;
    const float* my_bn = bn + (size_t)bh * bank_cap;
    int* my_bp = bp + (size_t)bh * bank_cap;

    __shared__ int s_best_m[256];
    __shared__ int s_is_new[256];
    __shared__ int s_assign[256];
    __shared__ float s_bn[4096];
    __shared__ int s_old_active;

    if (tid == 0) s_old_active = cur_active[bh];
    __syncthreads();
    int old_act = s_old_active;
    if (old_act > bank_cap) old_act = bank_cap;

    int cache_lim = (old_act <= 4096) ? old_act : 4096;
    for (int m = tid; m < cache_lim; m += blockDim.x) {
        s_bn[m] = my_bn[m];
    }
    __syncthreads();

    if (tid < c_len) {
        int is_new = 1;
        int bm_best = 0;
        if (old_act > 0 && m_cap > 0) {
            float inv_nk = k_invn[(size_t)bh * seq_len + t_start + tid];
            const __nv_bfloat16* sim_row = sim_buf + ((size_t)bh * chunk_sz + tid) * m_cap;
            float sim_best = -2.0f;
            for (int m = 0; m < old_act; ++m) {
                float bnorm = (m < 4096) ? s_bn[m] : my_bn[m];
                float sc = __bfloat162float(sim_row[m]) * inv_nk * bnorm;
                if (sc > sim_best) { sim_best = sc; bm_best = m; }
            }
            if (sim_best >= tau) is_new = 0;
        }
        s_best_m[tid] = bm_best;
        s_is_new[tid] = is_new;
    } else {
        s_is_new[tid] = 0;
    }
    __syncthreads();

    for (int offset = 1; offset < 256; offset <<= 1) {
        int val = (tid >= offset) ? s_is_new[tid - offset] : 0;
        __syncthreads();
        if (tid >= offset) s_is_new[tid] += val;
        __syncthreads();
    }

    if (tid < c_len) {
        int prev_new = (tid > 0) ? s_is_new[tid - 1] : 0;
        int my_new = s_is_new[tid] - prev_new;
        int m = my_new ? (old_act + prev_new) : s_best_m[tid];
        if (m >= bank_cap) m = s_best_m[tid];
        s_assign[tid] = m;
        assign_out[(size_t)bh * seq_len + t_start + tid] = m;
        atomicAdd(&my_bs[m], 1.0f);
        atomicMax(&my_bp[m], t_start + tid);
    }
    if (tid == c_len - 1) {
        int na = old_act + s_is_new[c_len - 1];
        cur_active[bh] = (na <= bank_cap) ? na : bank_cap;
    }
    __syncthreads();

    int tok_stride = blockDim.x / head_dim;
    int my_d = tid % head_dim;
    int tok_off = tid / head_dim;
    if (tok_off < tok_stride) {
        for (int i = tok_off; i < c_len; i += tok_stride) {
            int m = s_assign[i];
            size_t kv_off = (((size_t)b * seq_len + (t_start + i)) * n_heads + h) * head_dim + my_d;
            atomicAdd(&my_bk[(size_t)m * head_dim + my_d], k_in[kv_off]);
            atomicAdd(&my_bv[(size_t)m * head_dim + my_d], v_in[kv_off]);
        }
    }
}

__global__ void k_unb_st_bwd_p_ds(
    const __nv_bfloat16* __restrict__ s_buf,
    const __nv_bfloat16* __restrict__ dp_buf,
    const float* __restrict__ bs,
    const int* __restrict__ hist_bp,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    __nv_bfloat16* __restrict__ p_buf,
    __nv_bfloat16* __restrict__ ds_buf,
    int n_heads, int n_chunks, int chunk_sz, int seq_len, int bank_cap, int c, int m_cap, size_t total, float scale)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    size_t tmp = idx;
    int m = (int)(tmp % m_cap);
    tmp /= m_cap;
    int q_loc = (int)(tmp % chunk_sz);
    size_t bh = tmp / chunk_sz;
    int t = c * chunk_sz + q_loc;
    if (t >= seq_len) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    float sm = bs[bh * bank_cap + m];
    float lv = lse[bh * seq_len + t];
    if (sm <= 0.0f || lv < -1e20f) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    size_t b_idx = bh / n_heads;
    size_t h_idx = bh % n_heads;
    float slope_tok = 0.25f * ldexpf(1.0f, -(int)h_idx) * (1.0f / 128.0f);
    float age_tok = (float)(t - hist_bp[(bh * n_chunks + c) * bank_cap + m]);
    float s = __bfloat162float(s_buf[idx]) + __logf(sm) - slope_tok * age_tok;
    float p = __expf(s - lv);
    float dp = __bfloat162float(dp_buf[idx]);
    float dv = d_arr[(b_idx * seq_len + t) * n_heads + h_idx];
    p_buf[idx] = __float2bfloat16(p);
    ds_buf[idx] = __float2bfloat16(p * (dp - dv) * scale);
}

__global__ void k_unb_st_sub_last_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ assign,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int seq_len, int n_heads, int head_dim, int bank_cap, int t_start)
{
    int t = t_start + blockIdx.x;
    if (t >= seq_len) return;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int m = assign[(size_t)bh * seq_len + t];
    if (m < 0) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    size_t m_off = (size_t)bh * bank_cap + m;
    atomicAdd(&bk[m_off * head_dim + d], -k_in[kv_off]);
    atomicAdd(&bv[m_off * head_dim + d], -v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], -1.0f);
}

__global__ void k_unb_st_unmerge_chunk_bwd_par(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ assign,
    const float* __restrict__ acc_dk,
    const float* __restrict__ acc_dv,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    float* __restrict__ dk_out,
    float* __restrict__ dv_out,
    int seq_len, int n_heads, int head_dim, int bank_cap, int t_start)
{
    int t = t_start + blockIdx.x;
    if (t >= seq_len) return;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int m = assign[(size_t)bh * seq_len + t];
    if (m < 0) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    size_t m_off = (size_t)bh * bank_cap + m;
    size_t md_off = m_off * head_dim + d;

    dk_out[kv_off] += acc_dk[md_off];
    dv_out[kv_off] += acc_dv[md_off];
    atomicAdd(&bk[md_off], -k_in[kv_off]);
    atomicAdd(&bv[md_off], -v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], -1.0f);
}

void galois_cuda_kvmerge_unb_stateful_fwd_f32(
    const float* q, const float* k, const float* v,
    float* st_bk, float* st_bv, float* st_bs, int* st_bp, int* st_cur_active,
    const int* reset_lanes,
    int* assign_out, int* hist_active_out, int* hist_bp_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bk = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bk  = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    int* d_rst = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)batch);
    if (reset_lanes) {
        cudaMemcpyAsync(d_rst, reset_lanes, (size_t)batch * sizeof(int), cudaMemcpyHostToDevice, 0);
    } else {
        cudaMemsetAsync(d_rst, 0, (size_t)batch * sizeof(int), 0);
    }
    k_unb_st_prep_bank<<<bh, 256>>>(st_bk, st_bv, st_bs, st_bp, st_cur_active, d_rst, seq_len, n_heads, head_dim, bank_cap);

    __nv_bfloat16* bk16 = ensure_buf(g_unb_bk16, g_unb_bk16_cap, total_kv_bk);
    __nv_bfloat16* bv16 = ensure_buf(g_unb_bv16, g_unb_bv16_cap, total_kv_bk);
    __nv_bfloat16* k16  = ensure_buf(g_unb_k16,  g_unb_k16_cap,  total_kv_in);
    float* k_invn       = ensure_buf(g_unb_kinv, g_unb_kinv_cap, (size_t)bh * seq_len);
    float* bn           = ensure_buf(g_unb_bn,   g_unb_bn_cap,   total_m_bk);

    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_unb_prep_k_bh_bf16_and_invn<<<dim3(seq_len, bh), head_dim>>>(k, k16, k_invn, batch, seq_len, n_heads, head_dim);
    cudaMemsetAsync(o_pad, 0, total_q_pad * sizeof(float), 0);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q   = (long long)pad_len * head_dim;
    long long str_bk  = (long long)bank_cap * head_dim;
    long long str_kin = (long long)seq_len * head_dim;

    int h_act[256];
    for (int c = 0; c < n_chunks; ++c) {
        cudaMemcpy(h_act, st_cur_active, (size_t)bh * sizeof(int), cudaMemcpyDeviceToHost);
        int mx = 0;
        for (int i = 0; i < bh; ++i) if (h_act[i] > mx) mx = h_act[i];
        int m_cap = ((mx + 15) / 16) * 16;
        if (m_cap > bank_cap) m_cap = bank_cap;

        if (m_cap > 0) {
            size_t snap_tot = (size_t)bh * m_cap;
            k_unb_st_snapshot_meta<<<(int)((snap_tot + 255) / 256), 256>>>(
                st_bp, st_cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, bank_cap, m_cap);
        } else {
            k_unb_st_snapshot_meta<<<1, 64>>>(
                st_bp, st_cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, bank_cap, 1);
        }

        if (m_cap == 0) {
            k_unb_st_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, st_bs, st_bp, p_buf, lse, n_heads, seq_len, bank_cap, chunk_sz, c, 0);
        } else {
            long long str_s = (long long)chunk_sz * m_cap;
            k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
                st_bk, st_bv, st_bs, bk16, bv16, bn, bank_cap, head_dim, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_bk,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_st_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, st_bs, st_bp, p_buf, lse, n_heads, seq_len, bank_cap, chunk_sz, c, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_bk,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            int c_len = (c + 1) * chunk_sz <= seq_len ? chunk_sz : (seq_len - c * chunk_sz);
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, c_len, head_dim, &one,
                                       bk16, CUDA_R_16BF, head_dim, str_bk,
                                       k16 + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_kin,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }

        k_unb_st_merge_chunk<<<bh, chunk_sz>>>(
            k, v, s_buf, k_invn, bn, st_bk, st_bv, st_bs, st_bp, st_cur_active, assign_out,
            seq_len, n_heads, head_dim, chunk_sz, c, m_cap, bank_cap, tau);
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_kvmerge_unb_stateful_bwd_f32(
    const float* q, const float* k, const float* v,
    const float* final_bk, const float* final_bv, const float* final_bs,
    const int* assign, const int* hist_active, const int* hist_bp,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv_in = (size_t)bh * seq_len * head_dim;
    size_t total_kv_bk = (size_t)bh * bank_cap * head_dim;
    size_t total_m_bk  = (size_t)bh * bank_cap;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t max_s_elems = (size_t)bh * chunk_sz * bank_cap;

    float* bk  = ensure_buf(g_unb_bk,  g_unb_bk_cap,  total_kv_bk);
    float* bv  = ensure_buf(g_unb_bv,  g_unb_bv_cap,  total_kv_bk);
    float* bs  = ensure_buf(g_unb_bs,  g_unb_bs_cap,  total_m_bk);
    float* adk = ensure_buf(g_unb_adk, g_unb_adk_cap, total_kv_bk);
    float* adv = ensure_buf(g_unb_adv, g_unb_adv_cap, total_kv_bk);
    __nv_bfloat16* bkrot16 = ensure_buf(g_unb_bkrot16, g_unb_bkrot16_cap, total_kv_bk);
    __nv_bfloat16* bv16    = ensure_buf(g_unb_bv16,    g_unb_bv16_cap,    total_kv_bk);

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);
    float* dk_tmp = ensure_buf(g_tc_dk, g_tc_dk_cap, total_kv_bk);
    float* dv_tmp = ensure_buf(g_tc_dv, g_tc_dv_cap, total_kv_bk);

    cudaMemsetAsync(dq_pad, 0, total_q_pad * sizeof(float), 0);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    int h_act[4096];
    int n_ha = bh * n_chunks;
    if (n_ha <= 4096) {
        cudaMemcpy(h_act, hist_active, (size_t)n_ha * sizeof(int), cudaMemcpyDeviceToHost);
    }
    int m_caps[64];
    for (int c = 0; c < n_chunks && c < 64; ++c) {
        int mx = 0;
        if (n_ha <= 4096) {
            for (int i = 0; i < bh; ++i) {
                int v_act = h_act[i * n_chunks + c];
                if (v_act > mx) mx = v_act;
            }
        } else {
            mx = bank_cap;
        }
        int mc = ((mx + 15) / 16) * 16;
        if (mc > bank_cap) mc = bank_cap;
        m_caps[c] = mc;
    }

    cudaMemcpyAsync(bk, final_bk, total_kv_bk * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    cudaMemcpyAsync(bv, final_bv, total_kv_bk * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    cudaMemcpyAsync(bs, final_bs, total_m_bk  * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    cudaMemsetAsync(adk, 0, total_kv_bk * sizeof(float), 0);
    cudaMemsetAsync(adv, 0, total_kv_bk * sizeof(float), 0);

    int t_last_start = (n_chunks - 1) * chunk_sz;
    int c_last_len = seq_len - t_last_start;
    if (c_last_len > 0) {
        k_unb_st_sub_last_chunk<<<dim3(c_last_len, bh), head_dim>>>(
            k, v, assign, bk, bv, bs, seq_len, n_heads, head_dim, bank_cap, t_last_start);
    }

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q  = (long long)pad_len * head_dim;
    long long str_bk = (long long)bank_cap * head_dim;

    for (int c = n_chunks - 1; c >= 0; --c) {
        int m_cap = (c < 64) ? m_caps[c] : bank_cap;
        if (m_cap > 0) {
            long long str_s  = (long long)chunk_sz * m_cap;
            long long str_dk = (long long)m_cap * head_dim;
            size_t s_elems   = (size_t)bh * chunk_sz * m_cap;

            k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
                bk, bv, bs, bkrot16, bv16, nullptr, bank_cap, head_dim, m_cap);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bkrot16, CUDA_R_16BF, head_dim, str_bk,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_bk,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_st_bwd_p_ds<<<(int)((s_elems + 255) / 256), 256>>>(
                s_buf, dp_buf, bs, hist_bp, lse, d_arr, p_buf, ds_buf,
                n_heads, n_chunks, chunk_sz, seq_len, bank_cap, c, m_cap, s_elems, scale);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, dv_tmp, CUDA_R_32F, head_dim, str_dk,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T,
                                       head_dim, m_cap, chunk_sz, &one,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, dk_tmp, CUDA_R_32F, head_dim, str_dk,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bkrot16, CUDA_R_16BF, head_dim, str_bk,
                                       ds_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_tc_acc_dkv_nope<<<dim3(m_cap, bh), head_dim>>>(
                dk_tmp, dv_tmp, bs, adk, adv, bank_cap, head_dim, m_cap);
        }

        if (c >= 1) {
            int t_unm_start = (c - 1) * chunk_sz;
            int c_unm_len = (t_unm_start + chunk_sz <= seq_len) ? chunk_sz : (seq_len - t_unm_start);
            k_unb_st_unmerge_chunk_bwd_par<<<dim3(c_unm_len, bh), head_dim>>>(
                k, v, assign, adk, adv, bk, bv, bs, dk_acc, dv_acc,
                seq_len, n_heads, head_dim, bank_cap, t_unm_start);
        }
    }

    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_kv_in + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
}



} // extern "C"
