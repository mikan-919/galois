// kernels/flash_attn.cu — Block-Causal BF16 TC SDPA & Fused Tensor-Core FlashAttention-2 (hd=64)
#include "common.cuh"

// =============================================================================
// 3. Unified Block-Causal (C=256) BF16 Tensor Core SDPA + FP32 Fallback
// =============================================================================

__global__ void k_transpose_qkv_to_bhld_bf16(const float* __restrict__ q, const float* __restrict__ k,
                                             const float* __restrict__ v, const float* __restrict__ dout,
                                             __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
                                             __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ do_out,
                                             int batch, int seq_len, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    size_t dst = (((size_t)b * n_heads + h) * seq_len + t) * head_dim + d;
    q_out[dst] = __float2bfloat16_rn(q[idx]);
    k_out[dst] = __float2bfloat16_rn(k[idx]);
    v_out[dst] = __float2bfloat16_rn(v[idx]);
    if (dout != nullptr) do_out[dst] = __float2bfloat16_rn(dout[idx]);
}

// (k_transpose_o_to_blhd_f32 moved to common.cuh)

__global__ void k_transpose_dqkv_to_blhd_f32(const float* __restrict__ dq_in, const float* __restrict__ dk_in,
                                             const float* __restrict__ dv_in, float* __restrict__ dq_out,
                                             float* __restrict__ dk_out, float* __restrict__ dv_out,
                                             int batch, int seq_len, int n_heads, int head_dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * seq_len * n_heads * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t tmp = idx / head_dim;
    int h = (int)(tmp % n_heads);
    tmp /= n_heads;
    int t = (int)(tmp % seq_len);
    int b = (int)(tmp / seq_len);
    size_t s_idx = (((size_t)b * n_heads + h) * seq_len + t) * head_dim + d;
    dq_out[idx] = dq_in[s_idx];
    dk_out[idx] = dk_in[s_idx];
    dv_out[idx] = dv_in[s_idx];
}

// SMEM-cached BF16 S -> BF16 P + FP32 LSE (1 HBM read + 1 __expf per element instead of 3 reads + 2 expf!)
__global__ void k_attn_softmax_fwd_bf16_io(const __nv_bfloat16* __restrict__ s, __nv_bfloat16* __restrict__ p_out,
                                           float* __restrict__ lse, int n_heads, int seq_len,
                                           int q0, int k0, int lq, int lk, int window_size) {
    extern __shared__ float s_tile[];
    int i = blockIdx.x;
    int bh = blockIdx.y;
    if (i >= lq) return;
    int qi = q0 + i;
    const __nv_bfloat16* s_row = s + ((size_t)bh * lq + i) * lk;
    __nv_bfloat16* p_row = p_out + ((size_t)bh * lq + i) * lk;

    int j_lo = (window_size > 0) ? max(0, qi - window_size + 1 - k0) : 0;
    int j_hi = min(lk - 1, qi - k0);

    float local_max = -1e30f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        float v = __bfloat162float(s_row[j]);
        s_tile[j] = v;
        local_max = fmaxf(local_max, v);
    }
    float mx = block_reduce_max(local_max);

    float local_sum = 0.0f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        float e = __expf(s_tile[j] - mx);
        s_tile[j] = e;
        local_sum += e;
    }
    float sm = block_reduce_sum(local_sum);
    __shared__ float s_inv_sm;
    if (threadIdx.x == 0) {
        s_inv_sm = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        int b = bh / n_heads, h = bh % n_heads;
        lse[((size_t)b * seq_len + qi) * n_heads + h] = mx + logf(fmaxf(sm, 1e-30f));
    }
    __syncthreads();
    float inv_sm = s_inv_sm;
    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
    for (int j = threadIdx.x; j < lk; j += blockDim.x) {
        p_row[j] = (j >= j_lo && j <= j_hi) ? __float2bfloat16_rn(s_tile[j] * inv_sm) : zero_bf;
    }
}

// Streaming fallback for long contexts (lk > 8192) where lk * sizeof(float) exceeds 48 KB SMEM
__global__ void k_attn_softmax_fwd_bf16_io_nosmem(const __nv_bfloat16* __restrict__ s, __nv_bfloat16* __restrict__ p_out,
                                                  float* __restrict__ lse, int n_heads, int seq_len,
                                                  int q0, int k0, int lq, int lk, int window_size) {
    int i = blockIdx.x;
    int bh = blockIdx.y;
    if (i >= lq) return;
    int qi = q0 + i;
    const __nv_bfloat16* s_row = s + ((size_t)bh * lq + i) * lk;
    __nv_bfloat16* p_row = p_out + ((size_t)bh * lq + i) * lk;

    int j_lo = (window_size > 0) ? max(0, qi - window_size + 1 - k0) : 0;
    int j_hi = min(lk - 1, qi - k0);

    float local_max = -1e30f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        float v = __bfloat162float(s_row[j]);
        local_max = fmaxf(local_max, v);
    }
    float mx = block_reduce_max(local_max);

    float local_sum = 0.0f;
    for (int j = j_lo + threadIdx.x; j <= j_hi; j += blockDim.x) {
        local_sum += __expf(__bfloat162float(s_row[j]) - mx);
    }
    float sm = block_reduce_sum(local_sum);
    __shared__ float s_inv_sm;
    if (threadIdx.x == 0) {
        s_inv_sm = (sm > 0.0f) ? (1.0f / sm) : 0.0f;
        int b = bh / n_heads, h = bh % n_heads;
        lse[((size_t)b * seq_len + qi) * n_heads + h] = mx + logf(fmaxf(sm, 1e-30f));
    }
    __syncthreads();
    float inv_sm = s_inv_sm;
    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
    for (int j = threadIdx.x; j < lk; j += blockDim.x) {
        p_row[j] = (j >= j_lo && j <= j_hi) ? __float2bfloat16_rn(__expf(__bfloat162float(s_row[j]) - mx) * inv_sm) : zero_bf;
    }
}

// Zero-division, zero-syncthreads 2D-grid streaming kernel: (BF16 S, BF16 dP, lse, D) -> (BF16 P, BF16 dS)
__global__ void k_attn_bwd_p_ds_bf16_io(const __nv_bfloat16* __restrict__ s, const __nv_bfloat16* __restrict__ dp,
                                        const float* __restrict__ lse, const float* __restrict__ D_arr,
                                        __nv_bfloat16* __restrict__ p_out, __nv_bfloat16* __restrict__ ds_out,
                                        int n_heads, int seq_len, int q0, int k0, int lq, int lk,
                                        int window_size, float scale) {
    int i = blockIdx.x;
    int bh = blockIdx.y;
    if (i >= lq) return;
    int qi = q0 + i;
    int b = bh / n_heads, h = bh % n_heads;
    size_t meta_idx = ((size_t)b * seq_len + qi) * n_heads + h;
    float lsei = lse[meta_idx];
    float Di = D_arr[meta_idx];

    int j_lo = (window_size > 0) ? max(0, qi - window_size + 1 - k0) : 0;
    int j_hi = min(lk - 1, qi - k0);

    size_t row_off = ((size_t)bh * lq + i) * lk;
    const __nv_bfloat16* s_row  = s + row_off;
    const __nv_bfloat16* dp_row = dp + row_off;
    __nv_bfloat16* p_row  = p_out + row_off;
    __nv_bfloat16* ds_row = ds_out + row_off;

    const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);
    for (int j = threadIdx.x; j < lk; j += blockDim.x) {
        if (j >= j_lo && j <= j_hi) {
            float p = __expf(__bfloat162float(s_row[j]) - lsei);
            float ds = p * (__bfloat162float(dp_row[j]) - Di) * scale;
            p_row[j]  = __float2bfloat16_rn(p);
            ds_row[j] = __float2bfloat16_rn(ds);
        } else {
            p_row[j]  = zero_bf;
            ds_row[j] = zero_bf;
        }
    }
}

// Strict FP32 Online-SDPA fallback (inference & strict FP32 verify mode)
__global__ void k_online_sdpa_f32(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                  float* __restrict__ out, int lq, int lk, int n_heads, int head_dim,
                                  int q_offset, int k_start_logical, int window_size) {
    int q_idx = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (q_idx >= lq || h >= n_heads || d >= head_dim) return;
    const float scale = rsqrtf((float)head_dim);
    float q_val = q[((size_t)q_idx * n_heads + h) * head_dim + d];
    int q_logical = q_offset + q_idx;
    int j_lo_logical = (window_size > 0) ? max(0, q_logical - window_size + 1) : 0;
    int j_start = max(0, j_lo_logical - k_start_logical);
    int j_end = min(lk - 1, q_logical - k_start_logical);

    float m = -1e30f, l = 0.0f, acc = 0.0f;
    __shared__ float smem[8];
    for (int j = j_start; j <= j_end; ++j) {
        size_t jbase = ((size_t)j * n_heads + h) * head_dim;
        float score = head_reduce_sum(q_val * k[jbase + d], smem) * scale;
        __syncthreads();
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * v[jbase + d];
        m = m_new;
    }
    out[((size_t)q_idx * n_heads + h) * head_dim + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}

__global__ void k_online_sdpa_fwd_lse_batched_f32(const float* __restrict__ q, const float* __restrict__ k,
                                                  const float* __restrict__ v, float* __restrict__ out,
                                                  float* __restrict__ lse, int batch, int seq_len,
                                                  int n_heads, int head_dim, int window_size) {
    int q_idx = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (q_idx >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t b_off = (size_t)b * seq_len * n_heads * head_dim;
    const float* qb = q + b_off, *kb = k + b_off, *vb = v + b_off;
    float* ob = out + b_off;

    const float scale = rsqrtf((float)head_dim);
    float q_val = qb[((size_t)q_idx * n_heads + h) * head_dim + d];
    int j_start = (window_size > 0) ? max(0, q_idx - window_size + 1) : 0;

    float m = -1e30f, l = 0.0f, acc = 0.0f;
    __shared__ float smem[8];
    for (int j = j_start; j <= q_idx; ++j) {
        size_t jbase = ((size_t)j * n_heads + h) * head_dim;
        float score = head_reduce_sum(q_val * kb[jbase + d], smem) * scale;
        __syncthreads();
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * vb[jbase + d];
        m = m_new;
    }
    ob[((size_t)q_idx * n_heads + h) * head_dim + d] = (l > 0.0f) ? (acc / l) : 0.0f;
    if (d == 0) lse[((size_t)b * seq_len + q_idx) * n_heads + h] = m + logf(fmaxf(l, 1e-30f));
}

__global__ void k_sdpa_precompute_d_batched_f32(const float* __restrict__ o, const float* __restrict__ dout,
                                                float* __restrict__ D_out, int batch, int seq_len,
                                                int n_heads, int head_dim) {
    int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (i >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t ibase = (((size_t)b * seq_len + i) * n_heads + h) * head_dim;
    __shared__ float smem[8];
    float Di = head_reduce_sum(dout[ibase + d] * o[ibase + d], smem);
    if (d == 0) D_out[((size_t)b * seq_len + i) * n_heads + h] = Di;
}

__global__ void k_sdpa_bwd_dq_batched_f32(const float* __restrict__ q, const float* __restrict__ k,
                                          const float* __restrict__ v, const float* __restrict__ dout,
                                          const float* __restrict__ lse, const float* __restrict__ D_arr,
                                          float* __restrict__ dq, int batch, int seq_len, int n_heads,
                                          int head_dim, int window_size) {
    int i = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (i >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t b_off = (size_t)b * seq_len * n_heads * head_dim;
    size_t bl_off = (size_t)b * seq_len * n_heads;
    const float* qb = q + b_off, *kb = k + b_off, *vb = v + b_off, *dob = dout + b_off;
    float* dqb = dq + b_off;

    const float scale = rsqrtf((float)head_dim);
    size_t ibase = ((size_t)i * n_heads + h) * head_dim;
    float qi = qb[ibase + d], doi = dob[ibase + d];
    float lsei = lse[bl_off + (size_t)i * n_heads + h];
    float Di = D_arr[bl_off + (size_t)i * n_heads + h];

    int lane = d & 31, wid = d >> 5, n_warps = blockDim.x >> 5;
    int j_start = (window_size > 0) ? max(0, i - window_size + 1) : 0;
    float acc_dq = 0.0f;
    __shared__ float s_sc[8], s_dp[8];

    for (int j = j_start; j <= i; ++j) {
        size_t jbase = ((size_t)j * n_heads + h) * head_dim;
        float kj = kb[jbase + d], vj = vb[jbase + d];
        float sc_w = warp_reduce_sum(qi * kj);
        float dp_w = warp_reduce_sum(doi * vj);
        float score, dp;
        if (n_warps == 1) {
            score = __shfl_sync(0xffffffff, sc_w, 0) * scale;
            dp    = __shfl_sync(0xffffffff, dp_w, 0);
        } else {
            if (lane == 0) { s_sc[wid] = sc_w; s_dp[wid] = dp_w; }
            __syncthreads();
            score = 0.0f; dp = 0.0f;
            for (int w = 0; w < n_warps; ++w) { score += s_sc[w]; dp += s_dp[w]; }
            score *= scale;
            __syncthreads();
        }
        float p = expf(score - lsei);
        acc_dq += (p * (dp - Di) * scale) * kj;
    }
    dqb[ibase + d] = acc_dq;
}

__global__ void k_sdpa_bwd_dkv_batched_f32(const float* __restrict__ q, const float* __restrict__ k,
                                           const float* __restrict__ v, const float* __restrict__ dout,
                                           const float* __restrict__ lse, const float* __restrict__ D_arr,
                                           float* __restrict__ dk, float* __restrict__ dv, int batch,
                                           int seq_len, int n_heads, int head_dim, int window_size) {
    int j = blockIdx.x, h = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    if (j >= seq_len || h >= n_heads || b >= batch || d >= head_dim) return;
    size_t b_off = (size_t)b * seq_len * n_heads * head_dim;
    size_t bl_off = (size_t)b * seq_len * n_heads;
    const float* qb = q + b_off, *kb = k + b_off, *vb = v + b_off, *dob = dout + b_off;
    float* dkb = dk + b_off, *dvb = dv + b_off;

    const float scale = rsqrtf((float)head_dim);
    size_t jbase = ((size_t)j * n_heads + h) * head_dim;
    float kj = kb[jbase + d], vj = vb[jbase + d];

    int lane = d & 31, wid = d >> 5, n_warps = blockDim.x >> 5;
    int i_end = (window_size > 0) ? min(seq_len - 1, j + window_size - 1) : (seq_len - 1);
    float acc_dk = 0.0f, acc_dv = 0.0f;
    __shared__ float s_sc[8], s_dp[8];

    for (int i = j; i <= i_end; ++i) {
        size_t ibase = ((size_t)i * n_heads + h) * head_dim;
        float qi = qb[ibase + d], doi = dob[ibase + d];
        float lsei = lse[bl_off + (size_t)i * n_heads + h];
        float Di = D_arr[bl_off + (size_t)i * n_heads + h];

        float sc_w = warp_reduce_sum(qi * kj);
        float dp_w = warp_reduce_sum(doi * vj);
        float score, dp;
        if (n_warps == 1) {
            score = __shfl_sync(0xffffffff, sc_w, 0) * scale;
            dp    = __shfl_sync(0xffffffff, dp_w, 0);
        } else {
            if (lane == 0) { s_sc[wid] = sc_w; s_dp[wid] = dp_w; }
            __syncthreads();
            score = 0.0f; dp = 0.0f;
            for (int w = 0; w < n_warps; ++w) { score += s_sc[w]; dp += s_dp[w]; }
            score *= scale;
            __syncthreads();
        }
        float p = expf(score - lsei);
        float ds = p * (dp - Di) * scale;
        acc_dv += p * doi;
        acc_dk += ds * qi;
    }
    dkb[jbase + d] = acc_dk;
    dvb[jbase + d] = acc_dv;
}


extern "C" {

void galois_cuda_online_sdpa_f32(const float* q, const float* k, const float* v, float* out,
                                 int lq, int lk, int n_heads, int head_dim, int q_offset, int k_start_logical, int window_size) {
    k_online_sdpa_f32<<<dim3(lq, n_heads), head_dim>>>(q, k, v, out, lq, lk, n_heads, head_dim, q_offset, k_start_logical, window_size);
}

// =============================================================================
// Fused Tensor-Core FlashAttention-2 (head_dim == 64) for FullCausal & SWA
// Eliminates BHLD transposes, S/P/dP/dS HBM buffers, and 26-79 launches/layer.
// =============================================================================

// (mma_m16n8k16_bf16, pack_bf16x2, pack_bf16_pair moved to common.cuh)

// Grid: dim3((seq_len + 63) / 64, batch * n_heads), Block: 128 threads (4 warps x 16 queries = 64 queries/block)
// SMEM: 18.4 KB static (s_K[64*72] + s_V[64*72]) -> high occupancy (4+ blocks/SM)
__global__ void k_sdpa_flash_fwd64(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    float* __restrict__ lse,
    int seq_len, int n_heads, int window_size)
{
    int q_blk = blockIdx.x * 64;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int b = bh / n_heads;
    int h = bh % n_heads;

    const float scale = 0.125f; // 1/sqrt(64)
    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;
    int t0 = q_blk + r0;
    int t1 = q_blk + r1;
    bool v0 = (t0 < seq_len);
    bool v1 = (t1 < seq_len);
    size_t base_q0 = v0 ? ((((size_t)b * seq_len + t0) * n_heads + h) * 64) : 0;
    size_t base_q1 = v1 ? ((((size_t)b * seq_len + t1) * n_heads + h) * 64) : 0;

    uint32_t q_frag[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + 2 * tig;
        int c1 = c0 + 8;
        if (v0) {
            float2 a0 = *reinterpret_cast<const float2*>(&q[base_q0 + c0]);
            float2 a2 = *reinterpret_cast<const float2*>(&q[base_q0 + c1]);
            q_frag[ks][0] = pack_bf16x2(a0.x * scale, a0.y * scale);
            q_frag[ks][2] = pack_bf16x2(a2.x * scale, a2.y * scale);
        } else {
            q_frag[ks][0] = 0u; q_frag[ks][2] = 0u;
        }
        if (v1) {
            float2 a1 = *reinterpret_cast<const float2*>(&q[base_q1 + c0]);
            float2 a3 = *reinterpret_cast<const float2*>(&q[base_q1 + c1]);
            q_frag[ks][1] = pack_bf16x2(a1.x * scale, a1.y * scale);
            q_frag[ks][3] = pack_bf16x2(a3.x * scale, a3.y * scale);
        } else {
            q_frag[ks][1] = 0u; q_frag[ks][3] = 0u;
        }
    }

    __shared__ __align__(16) __nv_bfloat16 s_K[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_V[64 * 72];

    float o_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    int q_end = (q_blk + 64 < seq_len) ? (q_blk + 64) : seq_len;
    int k_begin = (window_size > 0 && q_blk - window_size + 1 > 0) ? ((q_blk - window_size + 1) & ~63) : 0;
    int load_r = tid >> 3;      // 0..15
    int load_c = (tid & 7) * 8; // 0, 8, ..., 56

    for (int k_blk = k_begin; k_blk < q_end; k_blk += 64) {
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int row = ri + load_r;
            int tk = k_blk + row;
            if (tk < seq_len) {
                size_t base_kv = (((size_t)b * seq_len + tk) * n_heads + h) * 64 + load_c;
                float4 kf0 = *reinterpret_cast<const float4*>(&k[base_kv]);
                float4 kf1 = *reinterpret_cast<const float4*>(&k[base_kv + 4]);
                __nv_bfloat162* dk2 = reinterpret_cast<__nv_bfloat162*>(&s_K[row * 72 + load_c]);
                dk2[0] = __floats2bfloat162_rn(kf0.x, kf0.y);
                dk2[1] = __floats2bfloat162_rn(kf0.z, kf0.w);
                dk2[2] = __floats2bfloat162_rn(kf1.x, kf1.y);
                dk2[3] = __floats2bfloat162_rn(kf1.z, kf1.w);

                float4 vf0 = *reinterpret_cast<const float4*>(&v[base_kv]);
                float4 vf1 = *reinterpret_cast<const float4*>(&v[base_kv + 4]);
                __nv_bfloat162* dv2 = reinterpret_cast<__nv_bfloat162*>(&s_V[row * 72 + load_c]);
                dv2[0] = __floats2bfloat162_rn(vf0.x, vf0.y);
                dv2[1] = __floats2bfloat162_rn(vf0.z, vf0.w);
                dv2[2] = __floats2bfloat162_rn(vf1.x, vf1.y);
                dv2[3] = __floats2bfloat162_rn(vf1.z, vf1.w);
            } else {
                *reinterpret_cast<int4*>(&s_K[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&s_V[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 1. S = (scale * Q) @ K^T -> registers s[8][4]
        float s[8][4];
        float m_new0 = m0, m_new1 = m1;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            int k_row = nt * 8 + gid;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b_frag[2];
                b_frag[0] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig]);
                b_frag[1] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig + 8]);
                mma_m16n8k16_bf16(s[nt], q_frag[ks], b_frag);
            }
            int ka = k_blk + nt * 8 + 2 * tig;
            int kb = ka + 1;
            bool ok0a = v0 && (ka <= t0) && (window_size <= 0 || t0 - ka < window_size);
            bool ok0b = v0 && (kb <= t0) && (window_size <= 0 || t0 - kb < window_size);
            bool ok1a = v1 && (ka <= t1) && (window_size <= 0 || t1 - ka < window_size);
            bool ok1b = v1 && (kb <= t1) && (window_size <= 0 || t1 - kb < window_size);
            if (!ok0a) s[nt][0] = -1e30f;
            if (!ok0b) s[nt][1] = -1e30f;
            if (!ok1a) s[nt][2] = -1e30f;
            if (!ok1b) s[nt][3] = -1e30f;
            m_new0 = fmaxf(m_new0, fmaxf(s[nt][0], s[nt][1]));
            m_new1 = fmaxf(m_new1, fmaxf(s[nt][2], s[nt][3]));
        }
        m_new0 = fmaxf(m_new0, __shfl_xor_sync(0xffffffff, m_new0, 1, 4));
        m_new0 = fmaxf(m_new0, __shfl_xor_sync(0xffffffff, m_new0, 2, 4));
        m_new1 = fmaxf(m_new1, __shfl_xor_sync(0xffffffff, m_new1, 1, 4));
        m_new1 = fmaxf(m_new1, __shfl_xor_sync(0xffffffff, m_new1, 2, 4));

        float alpha0 = (m0 > -1e29f) ? __expf(m0 - m_new0) : 0.0f;
        float alpha1 = (m1 > -1e29f) ? __expf(m1 - m_new1) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }
        l0 *= alpha0; l1 *= alpha1;
        m0 = m_new0;  m1 = m_new1;

        // 2. Online exp & direct register-to-MMA packing of P[16 x 64] -> p_frag[4][4]
        uint32_t p_frag[4][4];
        float l_add0 = 0.0f, l_add1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int n0 = ks * 2;
            int n1 = n0 + 1;
            float p0a = (s[n0][0] > -1e29f) ? __expf(s[n0][0] - m0) : 0.0f;
            float p0b = (s[n0][1] > -1e29f) ? __expf(s[n0][1] - m0) : 0.0f;
            float p1a = (s[n0][2] > -1e29f) ? __expf(s[n0][2] - m1) : 0.0f;
            float p1b = (s[n0][3] > -1e29f) ? __expf(s[n0][3] - m1) : 0.0f;
            float p2a = (s[n1][0] > -1e29f) ? __expf(s[n1][0] - m0) : 0.0f;
            float p2b = (s[n1][1] > -1e29f) ? __expf(s[n1][1] - m0) : 0.0f;
            float p3a = (s[n1][2] > -1e29f) ? __expf(s[n1][2] - m1) : 0.0f;
            float p3b = (s[n1][3] > -1e29f) ? __expf(s[n1][3] - m1) : 0.0f;
            l_add0 += (p0a + p0b) + (p2a + p2b);
            l_add1 += (p1a + p1b) + (p3a + p3b);
            p_frag[ks][0] = pack_bf16x2(p0a, p0b);
            p_frag[ks][1] = pack_bf16x2(p1a, p1b);
            p_frag[ks][2] = pack_bf16x2(p2a, p2b);
            p_frag[ks][3] = pack_bf16x2(p3a, p3b);
        }
        l_add0 += __shfl_xor_sync(0xffffffff, l_add0, 1, 4);
        l_add0 += __shfl_xor_sync(0xffffffff, l_add0, 2, 4);
        l_add1 += __shfl_xor_sync(0xffffffff, l_add1, 1, 4);
        l_add1 += __shfl_xor_sync(0xffffffff, l_add1, 2, 4);
        l0 += l_add0;
        l1 += l_add1;

        // 3. O += P @ V via Tensor Core MMA
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int r_a = ks * 16 + 2 * tig;
            int r_b = r_a + 8;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_col = dt * 8 + gid;
                uint32_t v_frag[2];
                v_frag[0] = pack_bf16_pair(s_V[r_a * 72 + d_col], s_V[(r_a + 1) * 72 + d_col]);
                v_frag[1] = pack_bf16_pair(s_V[r_b * 72 + d_col], s_V[(r_b + 1) * 72 + d_col]);
                mma_m16n8k16_bf16(o_acc[dt], p_frag[ks], v_frag);
            }
        }
        __syncthreads();
    }

    // 4. Write normalized O and lse directly to [B, L, H, 64]
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (v0) {
        size_t base_o0 = (((size_t)b * seq_len + t0) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&out[base_o0 + col]) = make_float2(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
        if (tig == 0) {
            lse[((size_t)b * seq_len + t0) * n_heads + h] = m0 + logf(fmaxf(l0, 1e-30f));
        }
    }
    if (v1) {
        size_t base_o1 = (((size_t)b * seq_len + t1) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&out[base_o1 + col]) = make_float2(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
        if (tig == 0) {
            lse[((size_t)b * seq_len + t1) * n_heads + h] = m1 + logf(fmaxf(l1, 1e-30f));
        }
    }
}

// Fused Tensor-Core FlashAttention-2 Backward (head_dim == 64) for FullCausal & SWA
// Grid: dim3((seq_len + 63) / 64, batch * n_heads), Block: 128 threads (4 warps x 16 rows)
// Each block owns 1 KV tile [kv_blk..kv_blk+63], accumulates dK & dV in registers (zero atomics!),
// and loops strictly over causal/SWA-valid Q tiles, atomicAdding dQ.
// SMEM: 46.6 KB static (5 x 64*72 BF16 + 2 x 64 float) -> 2 blocks/SM (8 warps/SM)
__global__ void k_sdpa_flash_bwd64(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ dout,
    const float* __restrict__ lse,
    const float* __restrict__ d_arr,
    float* __restrict__ dq,
    float* __restrict__ dk,
    float* __restrict__ dv,
    int seq_len, int n_heads, int window_size)
{
    int kv_blk = blockIdx.x * 64;
    int bh = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int gid = lane >> 2;   // 0..7
    int tig = lane & 3;    // 0..3
    int b = bh / n_heads;
    int h = bh % n_heads;

    const float scale = 0.125f;

    __shared__ __align__(16) __nv_bfloat16 s_K[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_V[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_Q[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_dO[64 * 72];
    __shared__ __align__(16) __nv_bfloat16 s_P[64 * 72];
    __shared__ float s_lse[64];
    __shared__ float s_D[64];

    int load_r = tid >> 3;      // 0..15
    int load_c = (tid & 7) * 8; // 0, 8, ..., 56

    // 1. Load K[kv_blk..kv_blk+63] and V[kv_blk..kv_blk+63] once into SMEM
    #pragma unroll
    for (int ri = 0; ri < 64; ri += 16) {
        int row = ri + load_r;
        int tk = kv_blk + row;
        if (tk < seq_len) {
            size_t base_kv = (((size_t)b * seq_len + tk) * n_heads + h) * 64 + load_c;
            float4 kf0 = *reinterpret_cast<const float4*>(&k[base_kv]);
            float4 kf1 = *reinterpret_cast<const float4*>(&k[base_kv + 4]);
            __nv_bfloat162* dk2 = reinterpret_cast<__nv_bfloat162*>(&s_K[row * 72 + load_c]);
            dk2[0] = __floats2bfloat162_rn(kf0.x, kf0.y);
            dk2[1] = __floats2bfloat162_rn(kf0.z, kf0.w);
            dk2[2] = __floats2bfloat162_rn(kf1.x, kf1.y);
            dk2[3] = __floats2bfloat162_rn(kf1.z, kf1.w);

            float4 vf0 = *reinterpret_cast<const float4*>(&v[base_kv]);
            float4 vf1 = *reinterpret_cast<const float4*>(&v[base_kv + 4]);
            __nv_bfloat162* dv2 = reinterpret_cast<__nv_bfloat162*>(&s_V[row * 72 + load_c]);
            dv2[0] = __floats2bfloat162_rn(vf0.x, vf0.y);
            dv2[1] = __floats2bfloat162_rn(vf0.z, vf0.w);
            dv2[2] = __floats2bfloat162_rn(vf1.x, vf1.y);
            dv2[3] = __floats2bfloat162_rn(vf1.z, vf1.w);
        } else {
            *reinterpret_cast<int4*>(&s_K[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_V[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
        }
    }

    float dk_acc[8][4];
    float dv_acc[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        dk_acc[dt][0] = dk_acc[dt][1] = dk_acc[dt][2] = dk_acc[dt][3] = 0.0f;
        dv_acc[dt][0] = dv_acc[dt][1] = dv_acc[dt][2] = dv_acc[dt][3] = 0.0f;
    }

    int q_end = seq_len;
    if (window_size > 0) {
        int q_lim = kv_blk + 63 + window_size;
        if (q_lim < q_end) q_end = q_lim;
    }

    int r0 = warp_id * 16 + gid;
    int r1 = r0 + 8;

    for (int q_blk = kv_blk; q_blk < q_end; q_blk += 64) {
        // 2. Cooperatively load Q, dO, lse, D for this Q tile
        #pragma unroll
        for (int ri = 0; ri < 64; ri += 16) {
            int row = ri + load_r;
            int tq = q_blk + row;
            if (tq < seq_len) {
                size_t base_q = (((size_t)b * seq_len + tq) * n_heads + h) * 64 + load_c;
                float4 qf0 = *reinterpret_cast<const float4*>(&q[base_q]);
                float4 qf1 = *reinterpret_cast<const float4*>(&q[base_q + 4]);
                __nv_bfloat162* dq2 = reinterpret_cast<__nv_bfloat162*>(&s_Q[row * 72 + load_c]);
                dq2[0] = __floats2bfloat162_rn(qf0.x, qf0.y);
                dq2[1] = __floats2bfloat162_rn(qf0.z, qf0.w);
                dq2[2] = __floats2bfloat162_rn(qf1.x, qf1.y);
                dq2[3] = __floats2bfloat162_rn(qf1.z, qf1.w);

                float4 df0 = *reinterpret_cast<const float4*>(&dout[base_q]);
                float4 df1 = *reinterpret_cast<const float4*>(&dout[base_q + 4]);
                __nv_bfloat162* ddo2 = reinterpret_cast<__nv_bfloat162*>(&s_dO[row * 72 + load_c]);
                ddo2[0] = __floats2bfloat162_rn(df0.x, df0.y);
                ddo2[1] = __floats2bfloat162_rn(df0.z, df0.w);
                ddo2[2] = __floats2bfloat162_rn(df1.x, df1.y);
                ddo2[3] = __floats2bfloat162_rn(df1.z, df1.w);
            } else {
                *reinterpret_cast<int4*>(&s_Q[row * 72 + load_c])  = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&s_dO[row * 72 + load_c]) = make_int4(0, 0, 0, 0);
            }
        }
        if (tid < 64) {
            int tq = q_blk + tid;
            if (tq < seq_len) {
                size_t idx = ((size_t)b * seq_len + tq) * n_heads + h;
                s_lse[tid] = lse[idx];
                s_D[tid]   = d_arr[idx];
            } else {
                s_lse[tid] = 0.0f;
                s_D[tid]   = 0.0f;
            }
        }
        __syncthreads();

        int t0 = q_blk + r0;
        int t1 = q_blk + r1;
        bool v0 = (t0 < seq_len);
        bool v1 = (t1 < seq_len);
        float lse0 = s_lse[r0], lse1 = s_lse[r1];
        float D0   = s_D[r0],   D1   = s_D[r1];

        // Load Q and dO fragments for this warp's 16 queries
        uint32_t q_frag[4][4];
        uint32_t do_frag[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 16 + 2 * tig;
            int c1 = c0 + 8;
            q_frag[ks][0]  = *reinterpret_cast<const uint32_t*>(&s_Q[r0 * 72 + c0]);
            q_frag[ks][1]  = *reinterpret_cast<const uint32_t*>(&s_Q[r1 * 72 + c0]);
            q_frag[ks][2]  = *reinterpret_cast<const uint32_t*>(&s_Q[r0 * 72 + c1]);
            q_frag[ks][3]  = *reinterpret_cast<const uint32_t*>(&s_Q[r1 * 72 + c1]);
            do_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&s_dO[r0 * 72 + c0]);
            do_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&s_dO[r1 * 72 + c0]);
            do_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&s_dO[r0 * 72 + c1]);
            do_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&s_dO[r1 * 72 + c1]);
        }

        // 3. Recompute P -> s_P, compute dS -> ds_frag[4][4], and accumulate dQ = dS @ K
        uint32_t ds_frag[4][4];
        #pragma unroll
        for (int ks_p = 0; ks_p < 4; ++ks_p) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int nt = ks_p * 2 + sub;
                float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                int k_row = nt * 8 + gid;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t bk[2], bv[2];
                    bk[0] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig]);
                    bk[1] = *reinterpret_cast<const uint32_t*>(&s_K[k_row * 72 + ks * 16 + 2 * tig + 8]);
                    bv[0] = *reinterpret_cast<const uint32_t*>(&s_V[k_row * 72 + ks * 16 + 2 * tig]);
                    bv[1] = *reinterpret_cast<const uint32_t*>(&s_V[k_row * 72 + ks * 16 + 2 * tig + 8]);
                    mma_m16n8k16_bf16(sv, q_frag[ks], bk);
                    mma_m16n8k16_bf16(dp, do_frag[ks], bv);
                }
                int k_loc = nt * 8 + 2 * tig;
                int ka = kv_blk + k_loc;
                int kb = ka + 1;
                bool ok0a = v0 && (ka <= t0) && (window_size <= 0 || t0 - ka < window_size);
                bool ok0b = v0 && (kb <= t0) && (window_size <= 0 || t0 - kb < window_size);
                bool ok1a = v1 && (ka <= t1) && (window_size <= 0 || t1 - ka < window_size);
                bool ok1b = v1 && (kb <= t1) && (window_size <= 0 || t1 - kb < window_size);

                float p0a = ok0a ? __expf(sv[0] * scale - lse0) : 0.0f;
                float p0b = ok0b ? __expf(sv[1] * scale - lse0) : 0.0f;
                float p1a = ok1a ? __expf(sv[2] * scale - lse1) : 0.0f;
                float p1b = ok1b ? __expf(sv[3] * scale - lse1) : 0.0f;

                *reinterpret_cast<__nv_bfloat162*>(&s_P[r0 * 72 + k_loc]) = __floats2bfloat162_rn(p0a, p0b);
                *reinterpret_cast<__nv_bfloat162*>(&s_P[r1 * 72 + k_loc]) = __floats2bfloat162_rn(p1a, p1b);

                float ds0a = scale * p0a * (dp[0] - D0);
                float ds0b = scale * p0b * (dp[1] - D0);
                float ds1a = scale * p1a * (dp[2] - D1);
                float ds1b = scale * p1b * (dp[3] - D1);
                ds_frag[ks_p][sub * 2 + 0] = pack_bf16x2(ds0a, ds0b);
                ds_frag[ks_p][sub * 2 + 1] = pack_bf16x2(ds1a, ds1b);
            }
        }

        // 4. dQ_part = dS @ K (directly from ds_frag registers!) -> atomicAdd to dq
        float dq_acc[8][4];
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            dq_acc[dt][0] = dq_acc[dt][1] = dq_acc[dt][2] = dq_acc[dt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int r_a = ks * 16 + 2 * tig;
            int r_b = r_a + 8;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_col = dt * 8 + gid;
                uint32_t k_frag[2];
                k_frag[0] = pack_bf16_pair(s_K[r_a * 72 + d_col], s_K[(r_a + 1) * 72 + d_col]);
                k_frag[1] = pack_bf16_pair(s_K[r_b * 72 + d_col], s_K[(r_b + 1) * 72 + d_col]);
                mma_m16n8k16_bf16(dq_acc[dt], ds_frag[ks], k_frag);
            }
        }
        if (v0) {
            size_t base_dq0 = (((size_t)b * seq_len + t0) * n_heads + h) * 64;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int col = dt * 8 + 2 * tig;
                atomicAdd(&dq[base_dq0 + col],     dq_acc[dt][0]);
                atomicAdd(&dq[base_dq0 + col + 1], dq_acc[dt][1]);
            }
        }
        if (v1) {
            size_t base_dq1 = (((size_t)b * seq_len + t1) * n_heads + h) * 64;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int col = dt * 8 + 2 * tig;
                atomicAdd(&dq[base_dq1 + col],     dq_acc[dt][2]);
                atomicAdd(&dq[base_dq1 + col + 1], dq_acc[dt][3]);
            }
        }
        __syncthreads();

        // 5. dV += P^T @ dO (warp_id owns KV rows r0, r1)
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int q_a = ks * 16 + 2 * tig;
            int q_b = q_a + 8;
            uint32_t pt_frag[4];
            pt_frag[0] = pack_bf16_pair(s_P[q_a * 72 + r0], s_P[(q_a + 1) * 72 + r0]);
            pt_frag[1] = pack_bf16_pair(s_P[q_a * 72 + r1], s_P[(q_a + 1) * 72 + r1]);
            pt_frag[2] = pack_bf16_pair(s_P[q_b * 72 + r0], s_P[(q_b + 1) * 72 + r0]);
            pt_frag[3] = pack_bf16_pair(s_P[q_b * 72 + r1], s_P[(q_b + 1) * 72 + r1]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_col = dt * 8 + gid;
                uint32_t b_do[2];
                b_do[0] = pack_bf16_pair(s_dO[q_a * 72 + d_col], s_dO[(q_a + 1) * 72 + d_col]);
                b_do[1] = pack_bf16_pair(s_dO[q_b * 72 + d_col], s_dO[(q_b + 1) * 72 + d_col]);
                mma_m16n8k16_bf16(dv_acc[dt], pt_frag, b_do);
            }
        }
        __syncthreads();

        // 6. Store ds_frag into s_P (reusing SMEM!), then dK += dS^T @ Q
        #pragma unroll
        for (int ks_p = 0; ks_p < 4; ++ks_p) {
            int k0 = ks_p * 16 + 2 * tig;
            int k1 = k0 + 8;
            *reinterpret_cast<uint32_t*>(&s_P[r0 * 72 + k0]) = ds_frag[ks_p][0];
            *reinterpret_cast<uint32_t*>(&s_P[r1 * 72 + k0]) = ds_frag[ks_p][1];
            *reinterpret_cast<uint32_t*>(&s_P[r0 * 72 + k1]) = ds_frag[ks_p][2];
            *reinterpret_cast<uint32_t*>(&s_P[r1 * 72 + k1]) = ds_frag[ks_p][3];
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int q_a = ks * 16 + 2 * tig;
            int q_b = q_a + 8;
            uint32_t dst_frag[4];
            dst_frag[0] = pack_bf16_pair(s_P[q_a * 72 + r0], s_P[(q_a + 1) * 72 + r0]);
            dst_frag[1] = pack_bf16_pair(s_P[q_a * 72 + r1], s_P[(q_a + 1) * 72 + r1]);
            dst_frag[2] = pack_bf16_pair(s_P[q_b * 72 + r0], s_P[(q_b + 1) * 72 + r0]);
            dst_frag[3] = pack_bf16_pair(s_P[q_b * 72 + r1], s_P[(q_b + 1) * 72 + r1]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_col = dt * 8 + gid;
                uint32_t b_q[2];
                b_q[0] = pack_bf16_pair(s_Q[q_a * 72 + d_col], s_Q[(q_a + 1) * 72 + d_col]);
                b_q[1] = pack_bf16_pair(s_Q[q_b * 72 + d_col], s_Q[(q_b + 1) * 72 + d_col]);
                mma_m16n8k16_bf16(dk_acc[dt], dst_frag, b_q);
            }
        }
        __syncthreads();
    }

    // 7. Write final dK and dV once with ZERO atomics!
    int tk0 = kv_blk + r0;
    int tk1 = kv_blk + r1;
    if (tk0 < seq_len) {
        size_t base_kv0 = (((size_t)b * seq_len + tk0) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&dk[base_kv0 + col]) = make_float2(dk_acc[dt][0], dk_acc[dt][1]);
            *reinterpret_cast<float2*>(&dv[base_kv0 + col]) = make_float2(dv_acc[dt][0], dv_acc[dt][1]);
        }
    }
    if (tk1 < seq_len) {
        size_t base_kv1 = (((size_t)b * seq_len + tk1) * n_heads + h) * 64;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int col = dt * 8 + 2 * tig;
            *reinterpret_cast<float2*>(&dk[base_kv1 + col]) = make_float2(dk_acc[dt][2], dk_acc[dt][3]);
            *reinterpret_cast<float2*>(&dv[base_kv1 + col]) = make_float2(dv_acc[dt][2], dv_acc[dt][3]);
        }
    }
}

// =============================================================================
// Unified Block-Causal (C=256) BF16 Tensor Core SDPA Forward & Backward
// Handles BOTH Llama++ Full Causal Attention (43.8% less FLOPs, 2x less HBM!)
// AND Galois SWA / Multi-Scale Attention at full Blackwell Tensor Core speed!
// =============================================================================

void galois_cuda_online_sdpa_fwd_lse_batched_f32(const float* q, const float* k, const float* v, float* out, float* lse,
                                                 int batch, int seq_len, int n_heads, int head_dim, int window_size) {
    if (g_use_fast_gemm && head_dim == 64 && seq_len >= 64) {
        int BH = batch * n_heads;
        dim3 grid((seq_len + 63) / 64, BH);
        k_sdpa_flash_fwd64<<<grid, 128>>>(q, k, v, out, lse, seq_len, n_heads, window_size);
        return;
    }
    if (!g_use_fast_gemm || seq_len < 64) {
        k_online_sdpa_fwd_lse_batched_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(q, k, v, out, lse, batch, seq_len, n_heads, head_dim, window_size);
        return;
    }

    int BH = batch * n_heads;
    size_t total = (size_t)BH * seq_len * head_dim;
    __nv_bfloat16* q_bh = ensure_buf(g_tc_q, g_tc_q_cap, total);
    __nv_bfloat16* k_bh = ensure_buf(g_tc_k, g_tc_k_cap, total);
    __nv_bfloat16* v_bh = ensure_buf(g_tc_v, g_tc_v_cap, total);
    float* o_bh = ensure_buf(g_tc_o, g_tc_o_cap, total);

    k_transpose_qkv_to_bhld_bf16<<<(int)((total + 255) / 256), 256>>>(q, k, v, nullptr, q_bh, k_bh, v_bh, nullptr, batch, seq_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim);
    const float one = 1.0f, zero = 0.0f;
    const long long stride_qkv = (long long)seq_len * head_dim;

    int C = (window_size > 0 && window_size < seq_len) ? window_size : ((seq_len > 512) ? 512 : seq_len);
    int max_lk = (window_size > 0) ? ((2 * C < seq_len) ? (2 * C) : seq_len) : seq_len;
    size_t s_elems = (size_t)BH * C * max_lk;
    __nv_bfloat16* s_buf = ensure_buf(g_tc_s, g_tc_s_cap, s_elems);
    __nv_bfloat16* p_buf = ensure_buf(g_tc_p, g_tc_p_cap, s_elems);

    for (int q0 = 0; q0 < seq_len; q0 += C) {
        int lq = ((seq_len - q0) < C) ? (seq_len - q0) : C;
        int k0 = (window_size > 0 && q0 - window_size + 1 > 0) ? (q0 - window_size + 1) : 0;
        int lk = (q0 + lq) - k0;
        long long stride_s = (long long)lq * lk;

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, lk, lq, head_dim, &scale,
                                   k_bh + (size_t)k0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   q_bh + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   &zero, s_buf, CUDA_R_16BF, lk, stride_s, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        if (lk <= 8192) {
            k_attn_softmax_fwd_bf16_io<<<dim3(lq, BH), 256, (size_t)lk * sizeof(float)>>>(s_buf, p_buf, lse, n_heads, seq_len, q0, k0, lq, lk, window_size);
        } else {
            k_attn_softmax_fwd_bf16_io_nosmem<<<dim3(lq, BH), 256>>>(s_buf, p_buf, lse, n_heads, seq_len, q0, k0, lq, lk, window_size);
        }

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, head_dim, lq, lk, &one,
                                   v_bh + (size_t)k0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   p_buf, CUDA_R_16BF, lk, stride_s,
                                   &zero, o_bh + (size_t)q0 * head_dim, CUDA_R_32F, head_dim, stride_qkv, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    k_transpose_o_to_blhd_f32<<<(int)((total + 255) / 256), 256>>>(o_bh, out, batch, seq_len, n_heads, head_dim);
}

void galois_cuda_online_sdpa_bwd_batched_f32(const float* q, const float* k, const float* v, const float* o,
                                             const float* dout, const float* lse, float* dq, float* dk, float* dv,
                                             int batch, int seq_len, int n_heads, int head_dim, int window_size) {
    float* d_arr = ensure_buf(g_sdpa_d_buf, g_sdpa_d_cap, (size_t)batch * seq_len * n_heads);
    k_sdpa_precompute_d_batched_f32<<<dim3(seq_len, n_heads, batch), head_dim>>>(o, dout, d_arr, batch, seq_len, n_heads, head_dim);

    if (g_use_fast_gemm && head_dim == 64 && seq_len >= 64) {
        int BH = batch * n_heads;
        size_t total = (size_t)BH * seq_len * 64;
        cudaMemsetAsync(dq, 0, total * sizeof(float), 0);
        dim3 grid((seq_len + 63) / 64, BH);
        k_sdpa_flash_bwd64<<<grid, 128>>>(q, k, v, dout, lse, d_arr, dq, dk, dv, seq_len, n_heads, window_size);
        return;
    }

    if (!g_use_fast_gemm || seq_len < 64) {
        dim3 grid(seq_len, n_heads, batch);
        k_sdpa_bwd_dq_batched_f32<<<grid, head_dim>>>(q, k, v, dout, lse, d_arr, dq, batch, seq_len, n_heads, head_dim, window_size);
        k_sdpa_bwd_dkv_batched_f32<<<grid, head_dim>>>(q, k, v, dout, lse, d_arr, dk, dv, batch, seq_len, n_heads, head_dim, window_size);
        return;
    }

    int BH = batch * n_heads;
    size_t total = (size_t)BH * seq_len * head_dim;
    __nv_bfloat16* q_bh  = ensure_buf(g_tc_q,  g_tc_q_cap,  total);
    __nv_bfloat16* k_bh  = ensure_buf(g_tc_k,  g_tc_k_cap,  total);
    __nv_bfloat16* v_bh  = ensure_buf(g_tc_v,  g_tc_v_cap,  total);
    __nv_bfloat16* do_bh = ensure_buf(g_tc_do, g_tc_do_cap, total);
    float* dq_bh = ensure_buf(g_tc_dq, g_tc_dq_cap, total);
    float* dk_bh = ensure_buf(g_tc_dk, g_tc_dk_cap, total);
    float* dv_bh = ensure_buf(g_tc_dv, g_tc_dv_cap, total);

    k_transpose_qkv_to_bhld_bf16<<<(int)((total + 255) / 256), 256>>>(q, k, v, dout, q_bh, k_bh, v_bh, do_bh, batch, seq_len, n_heads, head_dim);

    const float scale = 1.0f / sqrtf((float)head_dim);
    const float one = 1.0f, zero = 0.0f;
    const long long stride_qkv = (long long)seq_len * head_dim;

    int C = (window_size > 0 && window_size < seq_len) ? window_size : ((seq_len > 512) ? 512 : seq_len);
    int max_lk = (window_size > 0) ? ((2 * C < seq_len) ? (2 * C) : seq_len) : seq_len;
    size_t s_elems = (size_t)BH * C * max_lk;
    __nv_bfloat16* s_buf  = ensure_buf(g_tc_s,  g_tc_s_cap,  s_elems);
    __nv_bfloat16* dp_buf = ensure_buf(g_tc_dp, g_tc_dp_cap, s_elems);
    __nv_bfloat16* p_buf  = ensure_buf(g_tc_p,  g_tc_p_cap,  s_elems);
    __nv_bfloat16* ds_buf = ensure_buf(g_tc_ds, g_tc_ds_cap, s_elems);

    bool multi_chunk = (C < seq_len);
    if (multi_chunk) {
        cudaMemsetAsync(dk_bh, 0, total * sizeof(float), 0);
        cudaMemsetAsync(dv_bh, 0, total * sizeof(float), 0);
    }
    const float beta_kv = multi_chunk ? 1.0f : 0.0f;

    for (int q0 = 0; q0 < seq_len; q0 += C) {
        int lq = ((seq_len - q0) < C) ? (seq_len - q0) : C;
        int k0 = (window_size > 0 && q0 - window_size + 1 > 0) ? (q0 - window_size + 1) : 0;
        int lk = (q0 + lq) - k0;
        long long stride_s = (long long)lq * lk;

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, lk, lq, head_dim, &scale,
                                   k_bh + (size_t)k0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   q_bh + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   &zero, s_buf, CUDA_R_16BF, lk, stride_s, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_T, CUBLAS_OP_N, lk, lq, head_dim, &one,
                                   v_bh + (size_t)k0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   do_bh + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   &zero, dp_buf, CUDA_R_16BF, lk, stride_s, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        k_attn_bwd_p_ds_bf16_io<<<dim3(lq, BH), 256>>>(s_buf, dp_buf, lse, d_arr, p_buf, ds_buf, n_heads, seq_len, q0, k0, lq, lk, window_size, scale);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, head_dim, lk, lq, &one,
                                   do_bh + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   p_buf, CUDA_R_16BF, lk, stride_s,
                                   &beta_kv, dv_bh + (size_t)k0 * head_dim, CUDA_R_32F, head_dim, stride_qkv, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_N, head_dim, lq, lk, &one,
                                   k_bh + (size_t)k0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   ds_buf, CUDA_R_16BF, lk, stride_s,
                                   &zero, dq_bh + (size_t)q0 * head_dim, CUDA_R_32F, head_dim, stride_qkv, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        cublasGemmStridedBatchedEx(get_cublas(), CUBLAS_OP_N, CUBLAS_OP_T, head_dim, lk, lq, &one,
                                   q_bh + (size_t)q0 * head_dim, CUDA_R_16BF, head_dim, stride_qkv,
                                   ds_buf, CUDA_R_16BF, lk, stride_s,
                                   &beta_kv, dk_bh + (size_t)k0 * head_dim, CUDA_R_32F, head_dim, stride_qkv, BH,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    k_transpose_dqkv_to_blhd_f32<<<(int)((total + 255) / 256), 256>>>(dq_bh, dk_bh, dv_bh, dq, dk, dv, batch, seq_len, n_heads, head_dim);
}


} // extern "C"
