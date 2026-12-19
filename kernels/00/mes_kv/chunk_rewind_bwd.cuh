#pragma once
#include "00/common.cuh"

extern "C" {
__global__ void k_mes_bwd_p_ds(
    const __nv_bfloat16* __restrict__ s_buf,
    const __nv_bfloat16* __restrict__ dp_buf,
    const float* __restrict__ hist_mass,
    const unsigned short* __restrict__ hist_bp,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    __nv_bfloat16* __restrict__ p_buf,
    __nv_bfloat16* __restrict__ ds_buf,
    float* __restrict__ gmass,
    int n_heads, int n_chunks, int chunk_sz, int seq_len, int bank_cap, int c, int m_cap, size_t total_elems, float scale)
{
    (void)total_elems;
    (void)gmass;
    int q_loc = blockIdx.x;
    size_t bh = (size_t)blockIdx.y;
    int tid = threadIdx.x;
    int t = c * chunk_sz + q_loc;
    size_t row_base = (bh * chunk_sz + q_loc) * m_cap;
    if (t >= seq_len) {
        for (int m = tid; m < m_cap; m += blockDim.x) {
            p_buf[row_base + m] = __float2bfloat16(0.0f);
            ds_buf[row_base + m] = __float2bfloat16(0.0f);
        }
        return;
    }
    float lv = lse[bh * seq_len + t];
    if (lv < -1e20f) {
        for (int m = tid; m < m_cap; m += blockDim.x) {
            p_buf[row_base + m] = __float2bfloat16(0.0f);
            ds_buf[row_base + m] = __float2bfloat16(0.0f);
        }
        return;
    }
    size_t b_idx = bh / n_heads;
    size_t h_idx = bh % n_heads;
    float rec_slope = ((int)h_idx < (n_heads >> 1)) ? 0.0f : 0.08f;
    float dv = d_arr[(b_idx * seq_len + t) * n_heads + h_idx];
    size_t hist_base = (bh * n_chunks + c) * bank_cap;
    const float* hm_row = hist_mass + hist_base;
    const unsigned short* hbp_row = hist_bp + hist_base;

    for (int m = tid; m < m_cap; m += blockDim.x) {
        float sm = hm_row[m];
        if (sm <= 0.0f) {
            p_buf[row_base + m] = __float2bfloat16(0.0f);
            ds_buf[row_base + m] = __float2bfloat16(0.0f);
            continue;
        }
        float age_tok = (float)(t - (int)hbp_row[m]);
        float s = __bfloat162float(s_buf[row_base + m]) - rec_slope * __logf(1.0f + age_tok);
        float p = __expf(s - lv);
        float dp = __bfloat162float(dp_buf[row_base + m]);
        p_buf[row_base + m] = __float2bfloat16(p);
        ds_buf[row_base + m] = __float2bfloat16(p * (dp - dv) * scale);
    }
}

__global__ void k_mes_acc_gkv(
    const float* __restrict__ dk_tmp,
    const float* __restrict__ dv_tmp,
    float* __restrict__ gk,
    float* __restrict__ gv,
    int bank_cap, int head_dim, int m_cap)
{
    int m = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (m >= m_cap || d >= head_dim) return;
    size_t src = ((size_t)bh * m_cap + m) * head_dim + d;
    size_t dst = ((size_t)bh * bank_cap + m) * head_dim + d;
    gk[dst] += dk_tmp[src];
    gv[dst] += dv_tmp[src];
}

// Exact reverse-order chunk backward + bank rewind for MES-KV v2: grid=(bh), block=(head_dim)
__global__ void k_mes_rewind_chunk_bwd(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ beta_logit,
    const int* __restrict__ assign,
    const __nv_bfloat16* __restrict__ k_old_in,
    const __nv_bfloat16* __restrict__ v_old_in,
    const float* __restrict__ mass_old_in,
    float* __restrict__ bk,
    float* __restrict__ bv,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ gk,
    float* __restrict__ gv,
    float* __restrict__ gmass,
    float* __restrict__ dk_acc,
    float* __restrict__ dv_acc,
    float* __restrict__ dbeta_logit_out,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int bank_cap, int c_rewind, float tau)
{
    int bh = blockIdx.x;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int t_start = c_rewind * chunk_sz;
    int t_end = (t_start + chunk_sz <= seq_len) ? (t_start + chunk_sz) : seq_len;

    __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * head_dim;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * head_dim;
    float* my_gk = gk + (size_t)bh * bank_cap * head_dim;
    float* my_gv = gv + (size_t)bh * bank_cap * head_dim;
    float* my_gmass = gmass + (size_t)bh * bank_cap;
    const int* my_asg = assign + (size_t)bh * seq_len;
    const __nv_bfloat16* my_kold = k_old_in + (size_t)bh * seq_len * head_dim;
    const __nv_bfloat16* my_vold = v_old_in + (size_t)bh * seq_len * head_dim;
    const float* my_mold = mass_old_in + (size_t)bh * seq_len;

    __shared__ float s_red[32];

    for (int t = t_end - 1; t >= t_start; --t) {
        int raw = my_asg[t];
        int is_new = (raw < 0) ? 1 : 0;
        int m = is_new ? (-raw - 1) : raw;
        if (m < 0 || m >= bank_cap) continue;

        size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
        size_t slot_off = (size_t)m * head_dim + d;
        size_t old_off = (size_t)t * head_dim + d;

        float gkm = my_gk[slot_off];
        float gvm = my_gv[slot_off];
        float gmm = my_gmass[m];
        float ok = __bfloat162float(my_kold[old_off]);
        float ov = __bfloat162float(my_vold[old_off]);
        float om = my_mold[t];
        float h_tau = tau;
        float beta_bias = 0.0f;
        float logit = beta_logit[((size_t)b * seq_len + t) * n_heads + h] + beta_bias;
        float beta = 1.0f / (1.0f + __expf(-logit));
        float kt = k_in[kv_off];
        float vt = v_in[kv_off];

        if (is_new) {
            float d_beta = 2.0f * mes_block_reduce_sum(gvm * vt, s_red);
            if (d == 0) {
                dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                my_gmass[m] = 0.0f;
            }
            dk_acc[kv_off] += gkm;
            dv_acc[kv_off] += (2.0f * beta) * gvm;
            my_gk[slot_off] = 0.0f;
            my_gv[slot_off] = 0.0f;
        } else {
            float dot_ko = mes_block_reduce_sum(kt * ok, s_red);
            float kn2    = mes_block_reduce_sum(kt * kt, s_red);
            float on2    = mes_block_reduce_sum(ok * ok, s_red);
            float inv_nk = rsqrtf(kn2 + 1e-12f);
            float inv_ok = rsqrtf(on2 + 1e-12f);
            float sim    = dot_ko * inv_nk * inv_ok;
            float tau_soft = h_tau - 0.15f;
            float g_sim  = 1.0f / (1.0f + __expf(-8.0f * (sim - tau_soft)));
            float alpha  = beta * g_sim;
            float oma    = 1.0f - alpha;

            float da_part = gkm * (kt - ok) + gvm * (vt - ov);
            float d_alpha = mes_block_reduce_sum(da_part, s_red) + gmm * (beta - om);
            float d_beta  = d_alpha * g_sim + gmm * alpha;
            float d_sim   = d_alpha * beta * g_sim * (1.0f - g_sim) * 8.0f;
            if (d == 0) {
                dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                my_gmass[m] = oma * gmm;
            }

            float dk_sim  = d_sim * inv_nk * (ok * inv_ok - sim * kt * inv_nk);
            float dok_sim = d_sim * inv_ok * (kt * inv_nk - sim * ok * inv_ok);

            dk_acc[kv_off] += alpha * gkm + dk_sim;
            dv_acc[kv_off] += alpha * gvm;
            my_gk[slot_off] = oma * gkm + dok_sim;
            my_gv[slot_off] = oma * gvm;
        }

        // Exact rewind of bank slot (BF16 only; FP32 bk/bv are not read during backward)
        my_bk16[slot_off] = my_kold[old_off];
        my_bv16[slot_off] = my_vold[old_off];
        __syncthreads();
    }
}

// 8-warp wave-parallel exact backward rewind for head_dim == 32, bank_cap <= 1024, chunk_sz <= 256.
// Groups tokens with disjoint bank slots into parallel waves (100% bit-exact reverse slot order),
// eliminating single-warp serialization and dead FP32 bk/bv writes.
__global__ void k_mes_rewind_chunk_bwd_waves(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ beta_logit,
    const int* __restrict__ assign,
    const __nv_bfloat16* __restrict__ k_old_in,
    const __nv_bfloat16* __restrict__ v_old_in,
    const float* __restrict__ mass_old_in,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ gk,
    float* __restrict__ gv,
    float* __restrict__ gmass,
    float* __restrict__ dk_acc,
    float* __restrict__ dv_acc,
    float* __restrict__ dbeta_logit_out,
    int batch, int seq_len, int n_heads, int chunk_sz, int bank_cap, int c_rewind, float tau)
{
    int bh = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (8 warps of 32)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int t_start = c_rewind * chunk_sz;
    int t_end = (t_start + chunk_sz <= seq_len) ? (t_start + chunk_sz) : seq_len;
    int c_len = t_end - t_start;
    if (c_len <= 0) return;

    __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 32;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 32;
    float* my_gk = gk + (size_t)bh * bank_cap * 32;
    float* my_gv = gv + (size_t)bh * bank_cap * 32;
    float* my_gmass = gmass + (size_t)bh * bank_cap;
    const int* my_asg = assign + (size_t)bh * seq_len;
    const __nv_bfloat16* my_kold = k_old_in + (size_t)bh * seq_len * 32;
    const __nv_bfloat16* my_vold = v_old_in + (size_t)bh * seq_len * 32;
    const float* my_mold = mass_old_in + (size_t)bh * seq_len;

    __shared__ int s_asg[256];
    __shared__ float s_mold[256];
    __shared__ float s_beta[256];
    __shared__ float s_gmass[1024];
    __shared__ unsigned char s_slot_wave[1024];
    __shared__ unsigned char s_tok_wave[256];
    __shared__ unsigned short s_wave_cnt[256];
    __shared__ unsigned short s_wave_off[256];
    __shared__ unsigned char s_wave_toks[256];
    __shared__ int s_max_wave;

    for (int m = tid; m < bank_cap; m += 256) {
        s_slot_wave[m] = 0;
        s_gmass[m] = my_gmass[m];
    }
    for (int i = tid; i < c_len; i += 256) {
        int t = t_start + i;
        s_asg[i] = my_asg[t];
        s_mold[i] = my_mold[t];
        float logit = beta_logit[((size_t)b * seq_len + t) * n_heads + h];
        s_beta[i] = 1.0f / (1.0f + __expf(-logit));
        s_wave_cnt[i] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        int max_w = 0;
        for (int i = c_len - 1; i >= 0; --i) {
            int raw = s_asg[i];
            int m = (raw < 0) ? (-raw - 1) : raw;
            if (m < 0 || m >= bank_cap) {
                s_tok_wave[i] = 255;
                continue;
            }
            int w = (int)s_slot_wave[m];
            s_tok_wave[i] = (unsigned char)w;
            s_slot_wave[m] = (unsigned char)(w + 1);
            s_wave_cnt[w]++;
            if (w + 1 > max_w) max_w = w + 1;
        }
        unsigned short run = 0;
        for (int w = 0; w < max_w; ++w) {
            s_wave_off[w] = run;
            run += s_wave_cnt[w];
            s_wave_cnt[w] = 0;
        }
        for (int i = c_len - 1; i >= 0; --i) {
            unsigned char w = s_tok_wave[i];
            if (w != 255) {
                s_wave_toks[s_wave_off[w] + s_wave_cnt[w]++] = (unsigned char)i;
            }
        }
        s_max_wave = max_w;
    }
    __syncthreads();

    int max_w = s_max_wave;
    for (int w = 0; w < max_w; ++w) {
        int w_off = s_wave_off[w];
        int w_len = s_wave_cnt[w];
        for (int idx = warp_id; idx < w_len; idx += 8) {
            int i = (int)s_wave_toks[w_off + idx];
            int t = t_start + i;
            int raw = s_asg[i];
            int is_new = (raw < 0) ? 1 : 0;
            int m = is_new ? (-raw - 1) : raw;

            size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * 32 + lane;
            size_t slot_off = (size_t)m * 32 + lane;
            size_t old_off = (size_t)t * 32 + lane;

            float gkm = my_gk[slot_off];
            float gvm = my_gv[slot_off];
            float gmm = s_gmass[m];
            __nv_bfloat16 ok16 = my_kold[old_off];
            __nv_bfloat16 ov16 = my_vold[old_off];
            float ok = __bfloat162float(ok16);
            float ov = __bfloat162float(ov16);
            float om = s_mold[i];
            float beta = s_beta[i];
            float kt = k_in[kv_off];
            float vt = v_in[kv_off];

            if (is_new) {
                float p = gvm * vt;
                for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffff, p, off);
                float d_beta = 2.0f * p;
                if (lane == 0) {
                    dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                    s_gmass[m] = 0.0f;
                }
                dk_acc[kv_off] += gkm;
                dv_acc[kv_off] += (2.0f * beta) * gvm;
                my_gk[slot_off] = 0.0f;
                my_gv[slot_off] = 0.0f;
            } else {
                float dot_ko = kt * ok;
                float kn2    = kt * kt;
                float on2    = ok * ok;
                for (int off = 16; off > 0; off >>= 1) {
                    dot_ko += __shfl_xor_sync(0xffffffff, dot_ko, off);
                    kn2    += __shfl_xor_sync(0xffffffff, kn2, off);
                    on2    += __shfl_xor_sync(0xffffffff, on2, off);
                }
                float inv_nk = rsqrtf(kn2 + 1e-12f);
                float inv_ok = rsqrtf(on2 + 1e-12f);
                float sim    = dot_ko * inv_nk * inv_ok;
                float g_sim  = 1.0f / (1.0f + __expf(-8.0f * (sim - (tau - 0.15f))));
                float alpha  = beta * g_sim;
                float oma    = 1.0f - alpha;

                float da = gkm * (kt - ok) + gvm * (vt - ov);
                for (int off = 16; off > 0; off >>= 1) da += __shfl_xor_sync(0xffffffff, da, off);
                float d_alpha = da + gmm * (beta - om);
                float d_beta  = d_alpha * g_sim + gmm * alpha;
                float d_sim   = d_alpha * beta * g_sim * (1.0f - g_sim) * 8.0f;
                if (lane == 0) {
                    dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                    s_gmass[m] = oma * gmm;
                }

                float dk_sim  = d_sim * inv_nk * (ok * inv_ok - sim * kt * inv_nk);
                float dok_sim = d_sim * inv_ok * (kt * inv_nk - sim * ok * inv_ok);

                dk_acc[kv_off] += alpha * gkm + dk_sim;
                dv_acc[kv_off] += alpha * gvm;
                my_gk[slot_off] = oma * gkm + dok_sim;
                my_gv[slot_off] = oma * gvm;
            }

            my_bk16[slot_off] = ok16;
            my_bv16[slot_off] = ov16;
        }
        __syncthreads();
    }

    for (int m = tid; m < bank_cap; m += 256) {
        my_gmass[m] = s_gmass[m];
    }
}

// Sync-free 8-warp slot-partitioned exact backward rewind for head_dim == 64, bank_cap <= 1024, chunk_sz <= 256.
// Each warp owns slots (m & 7) == warp_id and rewinds them in strict reverse chronological order with
// zero inter-warp syncs inside the rewind loop and vectorized float2 / bfloat162 memory transactions.
__global__ void k_mes_rewind_chunk_bwd_waves64(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ beta_logit,
    const int* __restrict__ assign,
    const __nv_bfloat16* __restrict__ k_old_in,
    const __nv_bfloat16* __restrict__ v_old_in,
    const float* __restrict__ mass_old_in,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ gk,
    float* __restrict__ gv,
    float* __restrict__ gmass,
    float* __restrict__ dk_acc,
    float* __restrict__ dv_acc,
    float* __restrict__ dbeta_logit_out,
    int batch, int seq_len, int n_heads, int chunk_sz, int bank_cap, int c_rewind, float tau)
{
    int bh = blockIdx.x;
    int tid = threadIdx.x; // 0..255 (8 warps of 32)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = bh / n_heads;
    int h = bh % n_heads;

    int t_start = c_rewind * chunk_sz;
    int t_end = (t_start + chunk_sz <= seq_len) ? (t_start + chunk_sz) : seq_len;
    int c_len = t_end - t_start;
    if (c_len <= 0) return;

    __nv_bfloat16* my_bk16 = bk16 + (size_t)bh * bank_cap * 64;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)bh * bank_cap * 64;
    float* my_gk = gk + (size_t)bh * bank_cap * 64;
    float* my_gv = gv + (size_t)bh * bank_cap * 64;
    float* my_gmass = gmass + (size_t)bh * bank_cap;
    const int* my_asg = assign + (size_t)bh * seq_len;
    const __nv_bfloat16* my_kold = k_old_in + (size_t)bh * seq_len * 64;
    const __nv_bfloat16* my_vold = v_old_in + (size_t)bh * seq_len * 64;
    const float* my_mold = mass_old_in + (size_t)bh * seq_len;

    __shared__ int s_asg[256];
    __shared__ float s_mold[256];
    __shared__ float s_beta[256];
    __shared__ float s_gmass[1024];

    for (int m = tid; m < bank_cap; m += 256) {
        s_gmass[m] = my_gmass[m];
    }
    for (int i = tid; i < c_len; i += 256) {
        int t = t_start + i;
        s_asg[i] = my_asg[t];
        s_mold[i] = my_mold[t];
        float logit = beta_logit[((size_t)b * seq_len + t) * n_heads + h];
        s_beta[i] = 1.0f / (1.0f + __expf(-logit));
    }
    __syncthreads();

    for (int i = c_len - 1; i >= 0; --i) {
        int raw = s_asg[i];
        int is_new = (raw < 0) ? 1 : 0;
        int m = is_new ? (-raw - 1) : raw;
        if (m < 0 || m >= bank_cap || (m & 7) != warp_id) continue;

        int t = t_start + i;
        size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * 64 + lane * 2;
        size_t slot_off = (size_t)m * 64 + lane * 2;
        size_t old_off = (size_t)t * 64 + lane * 2;

        float2 gkm = *reinterpret_cast<const float2*>(&my_gk[slot_off]);
        float2 gvm = *reinterpret_cast<const float2*>(&my_gv[slot_off]);
        float gmm = s_gmass[m];
        __nv_bfloat162 ok16 = *reinterpret_cast<const __nv_bfloat162*>(&my_kold[old_off]);
        __nv_bfloat162 ov16 = *reinterpret_cast<const __nv_bfloat162*>(&my_vold[old_off]);
        float2 ok = __bfloat1622float2(ok16);
        float2 ov = __bfloat1622float2(ov16);
        float om = s_mold[i];
        float beta = s_beta[i];
        float2 kt = *reinterpret_cast<const float2*>(&k_in[kv_off]);
        float2 vt = *reinterpret_cast<const float2*>(&v_in[kv_off]);
        float2 dka = *reinterpret_cast<const float2*>(&dk_acc[kv_off]);
        float2 dva = *reinterpret_cast<const float2*>(&dv_acc[kv_off]);

        if (is_new) {
            float p = gvm.x * vt.x + gvm.y * vt.y;
            for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffff, p, off);
            float d_beta = 2.0f * p;
            if (lane == 0) {
                dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                s_gmass[m] = 0.0f;
            }
            float b2 = 2.0f * beta;
            dka.x += gkm.x;
            dka.y += gkm.y;
            dva.x += b2 * gvm.x;
            dva.y += b2 * gvm.y;
            *reinterpret_cast<float2*>(&dk_acc[kv_off]) = dka;
            *reinterpret_cast<float2*>(&dv_acc[kv_off]) = dva;
            *reinterpret_cast<float2*>(&my_gk[slot_off]) = make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(&my_gv[slot_off]) = make_float2(0.0f, 0.0f);
        } else {
            float dot_ko = kt.x * ok.x + kt.y * ok.y;
            float kn2    = kt.x * kt.x + kt.y * kt.y;
            float on2    = ok.x * ok.x + ok.y * ok.y;
            for (int off = 16; off > 0; off >>= 1) {
                dot_ko += __shfl_xor_sync(0xffffffff, dot_ko, off);
                kn2    += __shfl_xor_sync(0xffffffff, kn2, off);
                on2    += __shfl_xor_sync(0xffffffff, on2, off);
            }
            float inv_nk = rsqrtf(kn2 + 1e-12f);
            float inv_ok = rsqrtf(on2 + 1e-12f);
            float sim    = dot_ko * inv_nk * inv_ok;
            float g_sim  = 1.0f / (1.0f + __expf(-8.0f * (sim - (tau - 0.15f))));
            float alpha  = beta * g_sim;
            float oma    = 1.0f - alpha;

            float da = gkm.x * (kt.x - ok.x) + gkm.y * (kt.y - ok.y)
                     + gvm.x * (vt.x - ov.x) + gvm.y * (vt.y - ov.y);
            for (int off = 16; off > 0; off >>= 1) da += __shfl_xor_sync(0xffffffff, da, off);
            float d_alpha = da + gmm * (beta - om);
            float d_beta  = d_alpha * g_sim + gmm * alpha;
            float d_sim   = d_alpha * beta * g_sim * (1.0f - g_sim) * 8.0f;
            if (lane == 0) {
                dbeta_logit_out[((size_t)b * seq_len + t) * n_heads + h] = d_beta * beta * (1.0f - beta);
                s_gmass[m] = oma * gmm;
            }

            float dk_sim0  = d_sim * inv_nk * (ok.x * inv_ok - sim * kt.x * inv_nk);
            float dk_sim1  = d_sim * inv_nk * (ok.y * inv_ok - sim * kt.y * inv_nk);
            float dok_sim0 = d_sim * inv_ok * (kt.x * inv_nk - sim * ok.x * inv_ok);
            float dok_sim1 = d_sim * inv_ok * (kt.y * inv_nk - sim * ok.y * inv_ok);

            dka.x += alpha * gkm.x + dk_sim0;
            dka.y += alpha * gkm.y + dk_sim1;
            dva.x += alpha * gvm.x;
            dva.y += alpha * gvm.y;
            *reinterpret_cast<float2*>(&dk_acc[kv_off]) = dka;
            *reinterpret_cast<float2*>(&dv_acc[kv_off]) = dva;
            *reinterpret_cast<float2*>(&my_gk[slot_off]) = make_float2(oma * gkm.x + dok_sim0, oma * gkm.y + dok_sim1);
            *reinterpret_cast<float2*>(&my_gv[slot_off]) = make_float2(oma * gvm.x, oma * gvm.y);
        }

        *reinterpret_cast<__nv_bfloat162*>(&my_bk16[slot_off]) = ok16;
        *reinterpret_cast<__nv_bfloat162*>(&my_bv16[slot_off]) = ov16;
    }
    __syncthreads();

    for (int m = tid; m < bank_cap; m += 256) {
        my_gmass[m] = s_gmass[m];
    }
}


} // extern "C"
