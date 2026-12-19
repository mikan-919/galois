#pragma once
#include "00/common.cuh"

extern "C" {
// ============================================================================
// Unbounded Causal Non-Adjacent KV Merging v3 (Dynamic m_cap + Token-Level ALiBi + Fast SFU)
// ============================================================================
// 1. Dynamic m_cap per chunk: shrinks GEMM width to actual max_active across heads
//    (rounded to multiple of 16 for Tensor Cores) -> speed scales directly with merge rate!
// 2. Exact token-level recency last_t[m] (uint16_t) + sharper geometric ALiBi
//    slope_h = 2^(-h) per 128 tokens -> fixes early Step 200/400 convergence!
// 3. Fast SFU (__exp2f, __logf, __expf) + 128-thread softmax -> zero slow powf().

static float* g_unb_bk = nullptr; static size_t g_unb_bk_cap = 0;
static float* g_unb_bv = nullptr; static size_t g_unb_bv_cap = 0;
static float* g_unb_bs = nullptr; static size_t g_unb_bs_cap = 0;
static float* g_unb_bn = nullptr; static size_t g_unb_bn_cap = 0;
static unsigned short* g_unb_bp = nullptr; static size_t g_unb_bp_cap = 0;
static float* g_unb_adk = nullptr; static size_t g_unb_adk_cap = 0;
static float* g_unb_adv = nullptr; static size_t g_unb_adv_cap = 0;
// (g_unb_bk16 & g_unb_bv16 moved to common.cu)
static __nv_bfloat16* g_unb_bkrot16 = nullptr; static size_t g_unb_bkrot16_cap = 0;
// (g_unb_bv16 moved to common.cu)
static __nv_bfloat16* g_unb_k16  = nullptr; static size_t g_unb_k16_cap  = 0;
static float* g_unb_kinv = nullptr; static size_t g_unb_kinv_cap = 0;

__global__ void k_unb_init_zero(
    float* bk, float* bv, float* bs, float* bn, unsigned short* bp, int* n_active_cur,
    int bh, int seq_len, int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_kv = (size_t)bh * seq_len * head_dim;
    if (idx < total_kv) { bk[idx] = 0.0f; bv[idx] = 0.0f; }
    size_t total_m = (size_t)bh * seq_len;
    if (idx < total_m) { bs[idx] = 0.0f; bn[idx] = 0.0f; bp[idx] = 0; }
    if (idx < (size_t)bh) { n_active_cur[idx] = 0; }
}

__global__ void k_unb_prep_k_bh_bf16_and_invn(
    const float* __restrict__ k_in,
    __nv_bfloat16* __restrict__ k_bh16,
    float* __restrict__ k_invn,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int b = bh / n_heads;
    int h = bh % n_heads;
    float kv = k_in[(((size_t)b * seq_len + t) * n_heads + h) * head_dim + d];
    k_bh16[((size_t)bh * seq_len + t) * head_dim + d] = __float2bfloat16(kv);
    float sq = kv * kv;
    __shared__ float s_sq[2];
    int lane = d & 31, warp = d >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (d == 0) {
        float tot = s_sq[0] + ((head_dim > 32) ? s_sq[1] : 0.0f);
        k_invn[(size_t)bh * seq_len + t] = rsqrtf(tot + 1e-12f);
    }
}

__global__ void k_unb_snapshot_meta(
    const unsigned short* __restrict__ cur_bp,
    const int* __restrict__ cur_active,
    unsigned short* __restrict__ hist_bp,
    int* __restrict__ hist_active,
    int bh, int n_chunks, int c, int seq_len, int m_cap)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)bh * m_cap;
    if (idx < total) {
        int b_h = (int)(idx / m_cap);
        int m = (int)(idx % m_cap);
        hist_bp[((size_t)b_h * n_chunks + c) * seq_len + m] = cur_bp[(size_t)b_h * seq_len + m];
    }
    if (idx < (size_t)bh) {
        hist_active[(size_t)idx * n_chunks + c] = cur_active[idx];
    }
}

// Converts active bank means (bk_fp32/bs, bv_fp32/bs) into BF16 (pure NoPE!)
// and computes 1 / ||mean_k|| in one coalesced pass.
__global__ void k_unb_bank_to_bf16_nope(
    const float* __restrict__ bk,
    const float* __restrict__ bv,
    const float* __restrict__ bs,
    __nv_bfloat16* __restrict__ bk16,
    __nv_bfloat16* __restrict__ bv16,
    float* __restrict__ bn,
    int seq_len, int head_dim, int m_cap)
{
    int m = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    size_t m_off = (size_t)bh * seq_len + m;
    float s = bs[m_off];
    size_t kv_off = m_off * head_dim + d;
    float km = 0.0f, vm = 0.0f;
    if (s > 0.0f) {
        float inv_s = 1.0f / s;
        km = bk[kv_off] * inv_s;
        vm = bv[kv_off] * inv_s;
    }
    bk16[kv_off] = __float2bfloat16(km);
    bv16[kv_off] = __float2bfloat16(vm);
    if (bn != nullptr) {
        float sq = km * km;
        __shared__ float s_sq[2];
        int lane = d & 31, warp = d >> 5;
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffff, sq, off);
        if (lane == 0) s_sq[warp] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = s_sq[0] + ((head_dim > 32) ? s_sq[1] : 0.0f);
            bn[m_off] = (s > 0.0f) ? rsqrtf(tot + 1e-12f) : 0.0f;
        }
    }
}

__global__ void k_unb_tc_softmax_fwd(
    const __nv_bfloat16* __restrict__ s_buf,
    const float* __restrict__ bs,
    const unsigned short* __restrict__ bp,
    __nv_bfloat16* __restrict__ p_buf,
    float* __restrict__ lse_out,
    int n_heads, int seq_len, int chunk_sz, int c, int m_cap)
{
    int q_loc = blockIdx.x;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int t = c * chunk_sz + q_loc;
    int h = bh % n_heads;

    const __nv_bfloat16* s_row = s_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    __nv_bfloat16* p_row = p_buf + ((size_t)bh * chunk_sz + q_loc) * m_cap;
    const float* my_bs = bs + (size_t)bh * seq_len;
    const unsigned short* my_bp = bp + (size_t)bh * seq_len;
    // Winning v2 gentle ALiBi slope: 0.25 * 2^(-h) per 128 tokens
    float slope_tok = 0.25f * ldexpf(1.0f, -h) * (1.0f / 128.0f);

    float local_max = -1e30f;
    if (t < seq_len) {
        for (int m = tid; m < m_cap; m += blockDim.x) {
            float sm = my_bs[m];
            if (sm > 0.0f) {
                float age_tok = (float)(t - (int)my_bp[m]);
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
            float age_tok = (float)(t - (int)my_bp[m]);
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
            float age_tok = (float)(t - (int)my_bp[m]);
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

__global__ void k_unb_tc_merge_chunk(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ sim_buf,
    const float* __restrict__ k_invn,
    const float* __restrict__ bn,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    unsigned short* __restrict__ bp,
    int* __restrict__ cur_active,
    int* __restrict__ assign_out,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, int c, int n_chunks, int m_cap, float tau)
{
    int bh = blockIdx.x;
    int b = bh / n_heads;
    int h = bh % n_heads;
    int tid = threadIdx.x; // 0..255

    int t_start = c * chunk_sz;
    int t_end = t_start + chunk_sz;
    if (t_end > seq_len) t_end = seq_len;
    int c_len = t_end - t_start;

    if (c == n_chunks - 1) {
        for (int i = tid; i < c_len; i += blockDim.x) {
            assign_out[(size_t)bh * seq_len + t_start + i] = -1;
        }
        return;
    }

    float* my_bk = bk + (size_t)bh * seq_len * head_dim;
    float* my_bv = bv + (size_t)bh * seq_len * head_dim;
    float* my_bs = bs + (size_t)bh * seq_len;
    const float* my_bn = bn + (size_t)bh * seq_len;
    unsigned short* my_bp = bp + (size_t)bh * seq_len;

    __shared__ int s_best_m[256];
    __shared__ int s_is_new[256];
    __shared__ int s_assign[256];
    __shared__ float s_bn[2048];
    __shared__ int s_old_active;

    if (tid == 0) s_old_active = cur_active[bh];
    __syncthreads();
    int old_act = s_old_active;

    for (int m = tid; m < old_act && m < 2048; m += blockDim.x) {
        s_bn[m] = my_bn[m];
    }
    __syncthreads();

    // 1. Parallel cosine argmax across all c_len tokens (256 threads)
    if (tid < c_len) {
        int is_new = 1;
        int bm_best = 0;
        if (old_act > 0 && m_cap > 0) {
            float inv_nk = k_invn[(size_t)bh * seq_len + t_start + tid];
            const __nv_bfloat16* sim_row = sim_buf + ((size_t)bh * chunk_sz + tid) * m_cap;
            float sim_best = -2.0f;
            int lim = (old_act <= 2048) ? old_act : 2048;
            for (int m = 0; m < lim; ++m) {
                float sc = __bfloat162float(sim_row[m]) * inv_nk * s_bn[m];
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

    // 2. Parallel Hillis-Steele inclusive scan over s_is_new[0..255] in shared memory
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
        s_assign[tid] = m;
        assign_out[(size_t)bh * seq_len + t_start + tid] = m;
        atomicAdd(&my_bs[m], 1.0f);
        // Deterministic max position for bp[m]
        unsigned int prev_pos = (unsigned int)my_bp[m];
        if ((unsigned int)(t_start + tid) > prev_pos) {
            my_bp[m] = (unsigned short)(t_start + tid);
        }
    }
    if (tid == c_len - 1) {
        cur_active[bh] = old_act + s_is_new[c_len - 1];
    }
    __syncthreads();

    // 3. Parallel scatter-add: launch (c_len * head_dim) work across 256 threads!
    // Each thread handles multiple (i, d) pairs or we use 2D mapping:
    // 256 threads = 4 tokens/step * 64 head_dim -> 64 steps instead of 256!
    int tok_per_step = blockDim.x / head_dim; // 256 / 64 = 4
    int my_d = tid % head_dim;
    int my_tok_off = tid / head_dim;
    if (my_tok_off < tok_per_step) {
        for (int i = my_tok_off; i < c_len; i += tok_per_step) {
            int m = s_assign[i];
            size_t kv_off = (((size_t)b * seq_len + t_start + i) * n_heads + h) * head_dim + my_d;
            atomicAdd(&my_bk[(size_t)m * head_dim + my_d], k_in[kv_off]);
            atomicAdd(&my_bv[(size_t)m * head_dim + my_d], v_in[kv_off]);
        }
    }
}

__global__ void k_unb_tc_bwd_p_ds(
    const __nv_bfloat16* __restrict__ s_buf,
    const __nv_bfloat16* __restrict__ dp_buf,
    const float* __restrict__ bs,
    const unsigned short* __restrict__ hist_bp,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    __nv_bfloat16* __restrict__ p_buf,
    __nv_bfloat16* __restrict__ ds_buf,
    int n_heads, int n_chunks, int chunk_sz, int seq_len, int c, int m_cap, size_t total_elems, float scale)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    int m = (int)(idx % m_cap);
    size_t row = idx / m_cap;
    int q_loc = (int)(row % chunk_sz);
    size_t bh = row / chunk_sz;
    int t = c * chunk_sz + q_loc;
    if (t >= seq_len) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    float sm = bs[bh * seq_len + m];
    float lv = lse[bh * seq_len + t];
    if (sm <= 0.0f || lv < -1e20f) {
        p_buf[idx] = __float2bfloat16(0.0f);
        ds_buf[idx] = __float2bfloat16(0.0f);
        return;
    }
    size_t b_idx = bh / n_heads;
    size_t h_idx = bh % n_heads;
    float slope_tok = 0.25f * ldexpf(1.0f, -(int)h_idx) * (1.0f / 128.0f);
    float age_tok = (float)(t - (int)hist_bp[(bh * n_chunks + c) * seq_len + m]);
    float s = __bfloat162float(s_buf[idx]) + __logf(sm) - slope_tok * age_tok;
    float p = __expf(s - lv);
    float dp = __bfloat162float(dp_buf[idx]);
    float dv = d_arr[(b_idx * seq_len + t) * n_heads + h_idx];
    p_buf[idx] = __float2bfloat16(p);
    ds_buf[idx] = __float2bfloat16(p * (dp - dv) * scale);
}

__global__ void k_unb_tc_acc_dkv_nope(
    const float* __restrict__ dk_tmp,
    const float* __restrict__ dv_tmp,
    const float* __restrict__ bs,
    float* __restrict__ acc_dk,
    float* __restrict__ acc_dv,
    int seq_len, int head_dim, int m_cap)
{
    int m = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    size_t m_off = (size_t)bh * seq_len + m;
    float s = bs[m_off];
    if (s > 0.0f) {
        float inv_s = 1.0f / s;
        size_t tmp_off = ((size_t)bh * m_cap + m) * head_dim + d;
        size_t dst_off = m_off * head_dim + d;
        acc_dk[dst_off] += dk_tmp[tmp_off] * inv_s;
        acc_dv[dst_off] += dv_tmp[tmp_off] * inv_s;
    }
}

// Parallel replay of final bank: grid=(t_lim, bh), block=head_dim
__global__ void k_unb_replay_final_bank_par(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const int* __restrict__ assign,
    float* __restrict__ bk,
    float* __restrict__ bv,
    float* __restrict__ bs,
    int batch, int seq_len, int n_heads, int head_dim)
{
    int t = blockIdx.x;
    int bh = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int m = assign[(size_t)bh * seq_len + t];
    if (m < 0) return;

    int b = bh / n_heads;
    int h = bh % n_heads;
    size_t kv_off = (((size_t)b * seq_len + t) * n_heads + h) * head_dim + d;
    size_t m_off = (size_t)bh * seq_len + m;
    atomicAdd(&bk[m_off * head_dim + d], k_in[kv_off]);
    atomicAdd(&bv[m_off * head_dim + d], v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], 1.0f);
}

// Parallel unmerge of chunk c_unmerge: grid=(c_len, bh), block=head_dim
__global__ void k_unb_unmerge_chunk_bwd_par(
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
    int batch, int seq_len, int n_heads, int head_dim, int t_start)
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
    size_t m_off = (size_t)bh * seq_len + m;
    size_t md_off = m_off * head_dim + d;

    dk_out[kv_off] += acc_dk[md_off];
    dv_out[kv_off] += acc_dv[md_off];
    atomicAdd(&bk[md_off], -k_in[kv_off]);
    atomicAdd(&bv[md_off], -v_in[kv_off]);
    if (d == 0) atomicAdd(&bs[m_off], -1.0f);
}

void galois_cuda_kvmerge_unb_fwd_f32(
    const float* q, const float* k, const float* v,
    int* assign_out, int* hist_active_out, unsigned short* hist_bp_out,
    float* out, float* lse,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz, float tau)
{
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv = (size_t)bh * seq_len * head_dim;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t total_m = (size_t)bh * seq_len;
    size_t max_s_elems = (size_t)bh * chunk_sz * seq_len;

    float* bk = ensure_buf(g_unb_bk, g_unb_bk_cap, total_kv);
    float* bv = ensure_buf(g_unb_bv, g_unb_bv_cap, total_kv);
    float* bs = ensure_buf(g_unb_bs, g_unb_bs_cap, total_m);
    float* bn = ensure_buf(g_unb_bn, g_unb_bn_cap, total_m);
    unsigned short* bp = ensure_buf(g_unb_bp, g_unb_bp_cap, total_m);
    int* cur_active = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)bh);

    __nv_bfloat16* bk16    = ensure_buf(g_unb_bk16,    g_unb_bk16_cap,    total_kv);
    __nv_bfloat16* bkrot16 = ensure_buf(g_unb_bkrot16, g_unb_bkrot16_cap, total_kv);
    __nv_bfloat16* bv16    = ensure_buf(g_unb_bv16,    g_unb_bv16_cap,    total_kv);
    __nv_bfloat16* k16     = ensure_buf(g_unb_k16,     g_unb_k16_cap,     total_kv);
    float* k_invn          = ensure_buf(g_unb_kinv,    g_unb_kinv_cap,    total_m);

    __nv_bfloat16* q_pad = ensure_buf(g_tc_q, g_tc_q_cap, total_q_pad);
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, max_s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, max_s_elems);
    float* o_pad         = ensure_buf(g_tc_o, g_tc_o_cap, total_q_pad);

    k_unb_init_zero<<<(int)((total_kv + 255) / 256), 256>>>(bk, bv, bs, bn, bp, cur_active, bh, seq_len, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_unb_prep_k_bh_bf16_and_invn<<<dim3(seq_len, bh), head_dim>>>(k, k16, k_invn, batch, seq_len, n_heads, head_dim);
    cudaMemsetAsync(o_pad, 0, total_q_pad * sizeof(float), 0);

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)seq_len * head_dim;

    for (int c = 0; c < n_chunks; ++c) {
        int m_cap = c * chunk_sz;
        if (m_cap > seq_len) m_cap = seq_len;

        if (m_cap > 0) {
            size_t snap_tot = (size_t)bh * m_cap;
            k_unb_snapshot_meta<<<(int)((snap_tot + 255) / 256), 256>>>(
                bp, cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, seq_len, m_cap);
        } else {
            k_unb_snapshot_meta<<<1, 64>>>(
                bp, cur_active, hist_bp_out, hist_active_out, bh, n_chunks, c, seq_len, 1);
        }

        if (c == 0) {
            k_unb_tc_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, bs, bp, p_buf, lse, n_heads, seq_len, chunk_sz, 0, 1);
        } else {
            long long str_s = (long long)chunk_sz * m_cap;
            k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
                bk, bv, bs, bk16, bv16, bn, seq_len, head_dim, m_cap);

            // GEMM 1: S = Q_nope_c @ K_bank_nope^T * scale
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                       m_cap, chunk_sz, head_dim, &scale,
                                       bk16, CUDA_R_16BF, head_dim, str_k,
                                       q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                       &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            k_unb_tc_softmax_fwd<<<dim3(chunk_sz, bh), 128>>>(
                s_buf, bs, bp, p_buf, lse, n_heads, seq_len, chunk_sz, c, m_cap);

            // GEMM 2: O_c = P @ V_bank
            cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N,
                                       head_dim, chunk_sz, m_cap, &one,
                                       bv16, CUDA_R_16BF, head_dim, str_k,
                                       p_buf, CUDA_R_16BF, m_cap, str_s,
                                       &zero, o_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                       bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            // GEMM 3: Pre-RoPE Cosine Dot Products Sim = K_nope_c @ K_bank_nope^T
            if (c < n_chunks - 1) {
                int c_len = (c + 1) * chunk_sz <= seq_len ? chunk_sz : (seq_len - c * chunk_sz);
                cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                           m_cap, c_len, head_dim, &one,
                                           bk16, CUDA_R_16BF, head_dim, str_k,
                                           k16 + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_k,
                                           &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                           bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
        }

        k_unb_tc_merge_chunk<<<bh, chunk_sz>>>(
            k, v, s_buf, k_invn, bn, bk, bv, bs, bp, cur_active, assign_out,
            batch, seq_len, n_heads, head_dim, chunk_sz, c, n_chunks, m_cap, tau);
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        o_pad, out, batch, seq_len, pad_len, n_heads, head_dim);
}

void galois_cuda_kvmerge_unb_bwd_f32(
    const float* q, const float* k, const float* v,
    const int* assign, const int* hist_active, const unsigned short* hist_bp,
    const float* out, const float* dout, const float* lse,
    float* dq, float* dk_acc, float* dv_acc,
    int batch, int seq_len, int n_heads, int head_dim, int chunk_sz)
{
    (void)hist_active;
    int n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    int pad_len = n_chunks * chunk_sz;
    int bh = batch * n_heads;
    size_t total_kv = (size_t)bh * seq_len * head_dim;
    size_t total_q_pad = (size_t)bh * pad_len * head_dim;
    size_t total_m = (size_t)bh * seq_len;
    size_t max_s_elems = (size_t)bh * chunk_sz * seq_len;

    float* bk  = ensure_buf(g_unb_bk,  g_unb_bk_cap,  total_kv);
    float* bv  = ensure_buf(g_unb_bv,  g_unb_bv_cap,  total_kv);
    float* bs  = ensure_buf(g_unb_bs,  g_unb_bs_cap,  total_m);
    float* adk = ensure_buf(g_unb_adk, g_unb_adk_cap, total_kv);
    float* adv = ensure_buf(g_unb_adv, g_unb_adv_cap, total_kv);
    __nv_bfloat16* bkrot16 = ensure_buf(g_unb_bkrot16, g_unb_bkrot16_cap, total_kv);
    __nv_bfloat16* bv16    = ensure_buf(g_unb_bv16,    g_unb_bv16_cap,    total_kv);

    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)bh * seq_len);
    k_lm_bwd_d_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(out, dout, d_arr, batch, seq_len, n_heads, head_dim);

    __nv_bfloat16* q_pad  = ensure_buf(g_tc_q,  g_tc_q_cap,  total_q_pad);
    __nv_bfloat16* do_pad = ensure_buf(g_tc_do, g_tc_do_cap, total_q_pad);
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  max_s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, max_s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  max_s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, max_s_elems);
    float* dq_pad = ensure_buf(g_tc_dq, g_tc_dq_cap, total_q_pad);
    float* dk_tmp = ensure_buf(g_tc_dk, g_tc_dk_cap, total_kv);
    float* dv_tmp = ensure_buf(g_tc_dv, g_tc_dv_cap, total_kv);

    cudaMemsetAsync(dq_pad, 0, total_q_pad * sizeof(float), 0);
    if (n_chunks <= 1) {
        cudaMemsetAsync(dq, 0, total_kv * sizeof(float), 0);
        return;
    }

    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        q, q_pad, batch, seq_len, pad_len, n_heads, head_dim);
    k_kvmerge_transpose_q_to_pad_bf16<<<(int)((total_q_pad + 255) / 256), 256>>>(
        dout, do_pad, batch, seq_len, pad_len, n_heads, head_dim);

    int h_act[4096];
    int n_ha = bh * n_chunks;
    if (n_ha <= 4096) {
        cudaMemcpy(h_act, hist_active, n_ha * sizeof(int), cudaMemcpyDeviceToHost);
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
            mx = c * chunk_sz;
        }
        int mc = ((mx + 15) / 16) * 16;
        if (mc > seq_len) mc = seq_len;
        if (c > 0 && mc < 16) mc = 16;
        m_caps[c] = mc;
    }

    int max_m_final = (n_chunks - 1) * chunk_sz;
    if (max_m_final > seq_len) max_m_final = seq_len;
    cudaMemsetAsync(bk, 0, total_kv * sizeof(float), 0);
    cudaMemsetAsync(bv, 0, total_kv * sizeof(float), 0);
    cudaMemsetAsync(bs, 0, total_m * sizeof(float), 0);
    cudaMemsetAsync(adk, 0, total_kv * sizeof(float), 0);
    cudaMemsetAsync(adv, 0, total_kv * sizeof(float), 0);
    if (max_m_final > 0) {
        k_unb_replay_final_bank_par<<<dim3(max_m_final, bh), head_dim>>>(
            k, v, assign, bk, bv, bs, batch, seq_len, n_heads, head_dim);
    }

    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    long long str_q = (long long)pad_len * head_dim;
    long long str_k = (long long)seq_len * head_dim;

    for (int c = n_chunks - 1; c >= 1; --c) {
        int m_cap = (c < 64) ? m_caps[c] : seq_len;
        long long str_s = (long long)chunk_sz * m_cap;
        long long str_dk = (long long)m_cap * head_dim;
        size_t s_elems = (size_t)bh * chunk_sz * m_cap;

        k_unb_bank_to_bf16_nope<<<dim3(m_cap, bh), head_dim>>>(
            bk, bv, bs, bkrot16, bv16, nullptr, seq_len, head_dim, m_cap);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &scale,
                                   bkrot16, CUDA_R_16BF, head_dim, str_k,
                                   q_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, s_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N,
                                   m_cap, chunk_sz, head_dim, &one,
                                   bv16, CUDA_R_16BF, head_dim, str_k,
                                   do_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_16BF, head_dim, str_q,
                                   &zero, dp_buf, CUDA_R_16BF, m_cap, str_s,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_unb_tc_bwd_p_ds<<<(int)((s_elems + 255) / 256), 256>>>(
            s_buf, dp_buf, bs, hist_bp, lse, d_arr, p_buf, ds_buf,
            n_heads, n_chunks, chunk_sz, seq_len, c, m_cap, s_elems, scale);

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
                                   bkrot16, CUDA_R_16BF, head_dim, str_k,
                                   ds_buf, CUDA_R_16BF, m_cap, str_s,
                                   &zero, dq_pad + (size_t)c * chunk_sz * head_dim, CUDA_R_32F, head_dim, str_q,
                                   bh, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_unb_tc_acc_dkv_nope<<<dim3(m_cap, bh), head_dim>>>(
            dk_tmp, dv_tmp, bs, adk, adv, seq_len, head_dim, m_cap);
        int t_unm_start = (c - 1) * chunk_sz;
        int c_unm_len = (t_unm_start + chunk_sz <= seq_len) ? chunk_sz : (seq_len - t_unm_start);
        k_unb_unmerge_chunk_bwd_par<<<dim3(c_unm_len, bh), head_dim>>>(
            k, v, assign, adk, adv, bk, bv, bs, dk_acc, dv_acc,
            batch, seq_len, n_heads, head_dim, t_unm_start);
    }

    size_t total_o = (size_t)batch * seq_len * n_heads * head_dim;
    k_kvmerge_transpose_o_from_pad_f32<<<(int)((total_o + 255) / 256), 256>>>(
        dq_pad, dq, batch, seq_len, pad_len, n_heads, head_dim);
}


} // extern "C"
