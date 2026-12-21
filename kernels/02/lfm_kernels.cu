// kernels/02/lfm_kernels.cu — Public Zero-Dependency CUDA Inference Kernels for `galois::lfm`
// Supports official BF16 `LiquidAI/LFM3-1.7B` and Constant-Memory O(1) `LFM3-1.7B-MES-KV`.
//
// Zero dependency on `kernels/next/` so `GALOIS_SKIP_NEXT=1` and clean public checkouts build cleanly.
// sm_120 (Blackwell) safety: omits `__ldg()` on dynamic activation/state buffers.

#include "00/common.cuh"
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

static std::mutex g_lfm_pool_mu;
static std::unordered_map<size_t, std::vector<void*>> g_lfm_free_bins;
static std::unordered_map<void*, size_t> g_lfm_live_sizes;
static size_t g_lfm_idle_bytes = 0;
static constexpr size_t LFM_POOL_MAX_IDLE_BYTES = 512ULL * 1024ULL * 1024ULL;

static void lfm_drain_idle_pool_locked(size_t target_max_bytes) {
    for (auto& kv : g_lfm_free_bins) {
        size_t bsz = kv.first;
        auto& vec = kv.second;
        while (!vec.empty() && g_lfm_idle_bytes > target_max_bytes) {
            void* p = vec.back();
            vec.pop_back();
            g_lfm_idle_bytes = (g_lfm_idle_bytes >= bsz) ? (g_lfm_idle_bytes - bsz) : 0;
            cudaFree(p);
        }
        if (g_lfm_idle_bytes <= target_max_bytes) break;
    }
}

static float* g_lfm_scratch_a = nullptr;
static size_t g_lfm_scratch_a_cap = 0;
static float* g_lfm_scratch_b = nullptr;
static size_t g_lfm_scratch_b_cap = 0;
static float* g_lfm_bnorm_scratch = nullptr;
static size_t g_lfm_bnorm_scratch_cap = 0;

__global__ void k_lfm_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16(src[idx]);
    }
}

__global__ void k_lfm_add_row_bias_f32(float* y, const float* bias, int rows, int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx < total) {
        int c = (int)(idx % cols);
        y[idx] += bias[c];
    }
}

// Fast warp-parallel BF16-weight GEMV for M == 1 decode:
// x: [K] FP32, w_bf16: [N, K] BF16, bias_opt: [N] FP32 or nullptr, y: [N] FP32.
// 8 warps (256 threads) per block -> 8 output rows per block.
__global__ void k_lfm_gemv_bf16w_f32(
    const float* x,
    const __nv_bfloat16* w_bf16,
    const float* bias_opt,
    float* y,
    int K,
    int N)
{
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const __nv_bfloat16* w_row = w_bf16 + (size_t)row * K;
    float acc = 0.0f;

    if ((K & 7) == 0) {
        int k8 = K >> 3;
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        const float4* x_vec = reinterpret_cast<const float4*>(x);
        for (int i = lane; i < k8; i += 32) {
            uint4 wv = w_vec[i];
            float4 x0 = x_vec[2 * i];
            float4 x1 = x_vec[2 * i + 1];

            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
            float a0 = __bfloat162float(__float2bfloat16(x0.x));
            float a1 = __bfloat162float(__float2bfloat16(x0.y));
            float a2 = __bfloat162float(__float2bfloat16(x0.z));
            float a3 = __bfloat162float(__float2bfloat16(x0.w));
            float a4 = __bfloat162float(__float2bfloat16(x1.x));
            float a5 = __bfloat162float(__float2bfloat16(x1.y));
            float a6 = __bfloat162float(__float2bfloat16(x1.z));
            float a7 = __bfloat162float(__float2bfloat16(x1.w));

            acc += a0 * __bfloat162float(wb[0])
                 + a1 * __bfloat162float(wb[1])
                 + a2 * __bfloat162float(wb[2])
                 + a3 * __bfloat162float(wb[3])
                 + a4 * __bfloat162float(wb[4])
                 + a5 * __bfloat162float(wb[5])
                 + a6 * __bfloat162float(wb[6])
                 + a7 * __bfloat162float(wb[7]);
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float xv = __bfloat162float(__float2bfloat16(x[k]));
            acc += xv * __bfloat162float(w_row[k]);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, off);
    }
    if (lane == 0) {
        if (bias_opt != nullptr) acc += bias_opt[row];
        y[row] = acc;
    }
}

__global__ void k_lfm_gather_bf16_to_f32(
    const __nv_bfloat16* emb,
    const int* ids,
    float* out,
    int n_tokens,
    int dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_tokens * dim;
    if (idx >= total) return;
    int d = (int)(idx % dim);
    int t = (int)(idx / dim);
    int tok = ids[t];
    out[idx] = __bfloat162float(emb[(size_t)tok * dim + d]);
}

__global__ void k_lfm_rmsnorm_f32(
    const float* x,
    const float* w,
    float* y,
    int rows,
    int dim,
    float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)r * dim;
    float* yr = y + (size_t)r * dim;

    float sq = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        float v = xr[d];
        sq += v * v;
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffff, sq, off);
    }
    __shared__ float smem[8];
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float v = (lane < nw) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) smem[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int d = tid; d < dim; d += blockDim.x) {
        yr[d] = xr[d] * inv * w[d];
    }
}

__global__ void k_lfm_neox_rope_inplace_f32(
    float* x,
    int seq_len,
    int n_heads,
    int head_dim,
    int rot_pairs,
    int pos_offset,
    float rope_base)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int half_hd = head_dim >> 1;
    size_t total_pairs = (size_t)seq_len * n_heads * half_hd;
    if (idx >= total_pairs) return;

    int pair = (int)(idx % half_hd);
    if (pair >= rot_pairs) return;

    size_t tmp = idx / half_hd;
    int h = (int)(tmp % n_heads);
    int t = (int)(tmp / n_heads);

    size_t base = ((size_t)t * n_heads + h) * head_dim;
    float x0 = x[base + pair];
    float x1 = x[base + half_hd + pair];

    float inv_freq = powf(rope_base, -2.0f * (float)pair / (float)head_dim);
    float angle = (float)(pos_offset + t) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);
    x[base + pair]           = x0 * cs - x1 * sn;
    x[base + half_hd + pair] = x0 * sn + x1 * cs;
}

__global__ void k_lfm_repeat_kv_f32(
    const float* kv_in,
    float* kv_out,
    int seq_len,
    int h_q,
    int h_kv,
    int hd)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)seq_len * h_q * hd;
    if (idx >= total) return;
    int d = (int)(idx % hd);
    size_t tmp = idx / hd;
    int hq = (int)(tmp % h_q);
    int t = (int)(tmp / h_q);
    int group = h_q / h_kv;
    int hk = hq / group;
    kv_out[idx] = kv_in[((size_t)t * h_kv + hk) * hd + d];
}

__global__ void k_lfm_swiglu_f32(const float* gate, const float* up, float* out, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = gate[idx];
        out[idx] = (g / (1.0f + expf(-g))) * up[idx];
    }
}

__global__ void k_lfm_add_inplace_f32(float* dst, const float* src, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

__global__ void k_lfm_head_sigmoid_gate_f32(
    const float* attn,
    const float* gate_logit,
    float* out,
    int rows,
    int n_heads,
    int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * n_heads * head_dim;
    if (idx >= total) return;
    size_t rh = idx / head_dim;
    float g = 1.0f / (1.0f + expf(-gate_logit[rh]));
    out[idx] = attn[idx] * g;
}

// Stateful ShortConv evaluation:
// bcx: [seq_len, 3 * dim] (row layout: [B (0..dim), C (dim..2*dim), X (2*dim..3*dim)])
// conv_w: [dim, l_cache] (tap k = l_cache - 1 is lag 0, tap 0 is lag l_cache - 1)
// conv_state: [pad_len, dim] where pad_len = l_cache - 1 (row 0 = oldest t - pad_len, row pad_len - 1 = t - 1)
__global__ void k_lfm_shortconv_eval_f32(
    const float* bcx,
    const float* conv_w,
    const float* conv_state,
    float* y_out,
    int seq_len,
    int dim,
    int l_cache)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)seq_len * dim;
    if (idx >= total) return;

    int d = (int)(idx % dim);
    int t = (int)(idx / dim);
    int pad_len = l_cache - 1;

    const float* w_d = conv_w + (size_t)d * l_cache;
    float conv_sum = 0.0f;
    for (int k = 0; k < l_cache; ++k) {
        int lag = pad_len - k;
        int t_src = t - lag;
        float bx_val;
        if (t_src >= 0) {
            size_t row_src = (size_t)t_src * (3 * (size_t)dim);
            bx_val = bcx[row_src + d] * bcx[row_src + 2 * dim + d];
        } else {
            int st_row = pad_len + t_src;
            bx_val = (st_row >= 0) ? conv_state[(size_t)st_row * dim + d] : 0.0f;
        }
        conv_sum += bx_val * w_d[k];
    }
    size_t row_cur = (size_t)t * (3 * (size_t)dim);
    float c_val = bcx[row_cur + dim + d];
    y_out[idx] = c_val * conv_sum;
}

__global__ void k_lfm_shortconv_next_state_f32(
    const float* bcx,
    const float* prev_state,
    float* next_state,
    int seq_len,
    int dim,
    int pad_len)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)pad_len * dim;
    if (idx >= total) return;

    int d = (int)(idx % dim);
    int s = (int)(idx / dim);
    int t_src = seq_len + s - pad_len;
    if (t_src >= 0) {
        size_t row_src = (size_t)t_src * (3 * (size_t)dim);
        next_state[idx] = bcx[row_src + d] * bcx[row_src + 2 * dim + d];
    } else {
        int st_row = pad_len + t_src;
        next_state[idx] = (st_row >= 0) ? prev_state[(size_t)st_row * dim + d] : 0.0f;
    }
}

// Warp-register float4 causal window GQA attention for head_dim == 128:
// 4 warps (128 threads) per block -> 4 (t, hq) queries per block.
// Each lane 0..31 owns float4 at d = 4*lane .. 4*lane + 3.
__global__ void k_lfm_window_attn_hd128_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const float* k_new,
    const float* v_new,
    float* o_out,
    float* lse_out,
    int prev_len,
    int seq_len,
    int h_q,
    int h_kv,
    int window)
{
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int q_idx = blockIdx.x * 4 + warp_id;
    int total_qh = seq_len * h_q;
    if (q_idx >= total_qh) return;

    int t = q_idx / h_q;
    int hq = q_idx % h_q;
    int group = h_q / h_kv;
    int hk = hq / group;

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const float4* q_vec = reinterpret_cast<const float4*>(q + ((size_t)t * h_q + hq) * 128);
    float4 qv = q_vec[lane];
    qv.x *= scale;
    qv.y *= scale;
    qv.z *= scale;
    qv.w *= scale;

    int q_virt = prev_len + t;
    int j_start = q_virt - window + 1;
    if (j_start < 0) j_start = 0;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int j = j_start; j <= q_virt; ++j) {
        const float4* kv_k;
        const float4* kv_v;
        if (j < prev_len) {
            size_t off = ((size_t)j * h_kv + hk) * 128;
            kv_k = reinterpret_cast<const float4*>(k_cache + off);
            kv_v = reinterpret_cast<const float4*>(v_cache + off);
        } else {
            size_t off = ((size_t)(j - prev_len) * h_kv + hk) * 128;
            kv_k = reinterpret_cast<const float4*>(k_new + off);
            kv_v = reinterpret_cast<const float4*>(v_new + off);
        }
        float4 kj = kv_k[lane];
        float dot = qv.x * kj.x + qv.y * kj.y + qv.z * kj.z + qv.w * kj.w;
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }

        float m_new = fmaxf(m_max, dot);
        float alpha = __expf(m_max - m_new);
        float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        float4 vj = kv_v[lane];
        acc.x = acc.x * alpha + p * vj.x;
        acc.y = acc.y * alpha + p * vj.y;
        acc.z = acc.z * alpha + p * vj.z;
        acc.w = acc.w * alpha + p * vj.w;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    acc.x *= inv_l;
    acc.y *= inv_l;
    acc.z *= inv_l;
    acc.w *= inv_l;

    float4* o_vec = reinterpret_cast<float4*>(o_out + ((size_t)t * h_q + hq) * 128);
    o_vec[lane] = acc;

    if (lse_out != nullptr && lane == 0) {
        lse_out[(size_t)t * h_q + hq] = m_max + __logf(fmaxf(l_sum, 1e-30f));
    }
}

__global__ void k_lfm_roll_kv_cache_f32(
    const float* old_k,
    const float* old_v,
    const float* new_k,
    const float* new_v,
    float* dst_k,
    float* dst_v,
    int prev_len,
    int seq_len,
    int keep,
    int stride_elems)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)keep * stride_elems;
    if (idx >= total) return;

    int elem = (int)(idx % stride_elems);
    int s = (int)(idx / stride_elems);
    int virt = (prev_len + seq_len - keep) + s;
    if (virt < prev_len) {
        size_t src_off = (size_t)virt * stride_elems + elem;
        dst_k[idx] = old_k[src_off];
        dst_v[idx] = old_v[src_off];
    } else {
        size_t src_off = (size_t)(virt - prev_len) * stride_elems + elem;
        dst_k[idx] = new_k[src_off];
        dst_v[idx] = new_v[src_off];
    }
}

// Stateful 1-step Query-Aligned Key-Shift:
// k_out[t] = cos(pi/2 * s_t) * k_in[t] + sin(pi/2 * s_t) * q_prev[t]
__global__ void k_lfm_mes_key_shift_stateful_f32(
    const float* k_in,
    const float* q_in,
    const float* prev_q_in,
    const float* ks_logit,
    float* k_out,
    int seq_len,
    int n_heads,
    int head_dim,
    int has_prev_q)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)seq_len * n_heads * head_dim;
    if (idx >= total) return;

    int d = (int)(idx % head_dim);
    size_t rh = idx / head_dim;
    int h = (int)(rh % n_heads);
    int t = (int)(rh / n_heads);

    if (t == 0 && !has_prev_q) {
        k_out[idx] = k_in[idx];
        return;
    }

    float shift_bias = (h < (n_heads >> 1)) ? -4.0f : -0.5f;
    float logit = ks_logit[rh] + shift_bias;
    float s = 1.0f / (1.0f + __expf(-logit));
    float theta = 1.5707963268f * s;
    float sn, cs;
    __sincosf(theta, &sn, &cs);

    float qp = (t == 0)
        ? prev_q_in[(size_t)h * head_dim + d]
        : q_in[((size_t)(t - 1) * n_heads + h) * head_dim + d];
    k_out[idx] = cs * k_in[idx] + sn * qp;
}

// Two-pass exact warp-register MES-KV bank query for head_dim == 128:
// Reads BF16 shadow bank (bk16, bv16), bmass, bpos (int32), act (int32),
// applies head-dependent recency log-decay, writes o_lm [S, H, 128] & lse_lm [S, H],
// and accumulates udelta[h, m] += p_m for p_m > 1e-4f.
__global__ void k_lfm_mes_bank_query_hd128_f32(
    const float* q_span,
    const __nv_bfloat16* bk16,
    const __nv_bfloat16* bv16,
    const float* bmass,
    const int* bpos,
    const int* act_arr,
    float* udelta,
    float* o_lm,
    float* lse_lm,
    int span_len,
    int n_heads,
    int bank_cap,
    int pos_start)
{
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int q_idx = blockIdx.x * 4 + warp_id;
    int total_qh = span_len * n_heads;
    if (q_idx >= total_qh) return;

    int s = q_idx / n_heads;
    int h = q_idx % n_heads;
    int act = act_arr[h];

    float4* o_vec = reinterpret_cast<float4*>(o_lm + ((size_t)s * n_heads + h) * 128);
    if (act <= 0) {
        o_vec[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0) lse_lm[(size_t)s * n_heads + h] = -1e30f;
        return;
    }

    const float scale = 0.08838834764831845f;
    const float rec_slope = (h < (n_heads >> 1)) ? 0.0f : 0.08f;
    int cur_pos = pos_start + s;

    const float4* q_vec = reinterpret_cast<const float4*>(q_span + ((size_t)s * n_heads + h) * 128);
    float4 qv = q_vec[lane];
    qv.x *= scale;
    qv.y *= scale;
    qv.z *= scale;
    qv.w *= scale;

    const __nv_bfloat16* my_bk16 = bk16 + (size_t)h * bank_cap * 128;
    const __nv_bfloat16* my_bv16 = bv16 + (size_t)h * bank_cap * 128;
    const float* my_mass = bmass + (size_t)h * bank_cap;
    const int* my_bp = bpos + (size_t)h * bank_cap;
    float* my_ud = udelta + (size_t)h * bank_cap;

    // Pass 1: exact max & logsumexp
    float gmax = -1e30f;
    for (int m = 0; m < act; ++m) {
        if (my_mass[m] <= 0.0f) continue;
        const uint2* k_u2 = reinterpret_cast<const uint2*>(my_bk16 + (size_t)m * 128);
        uint2 ku = k_u2[lane];
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&ku);
        float dot = qv.x * __bfloat162float(kb[0])
                  + qv.y * __bfloat162float(kb[1])
                  + qv.z * __bfloat162float(kb[2])
                  + qv.w * __bfloat162float(kb[3]);
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        float age = (float)max(0, cur_pos - my_bp[m]);
        float sc = dot - rec_slope * __logf(1.0f + age);
        if (sc > gmax) gmax = sc;
    }

    if (gmax < -1e20f) {
        o_vec[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (lane == 0) lse_lm[(size_t)s * n_heads + h] = -1e30f;
        return;
    }

    float gsum = 0.0f;
    for (int m = 0; m < act; ++m) {
        if (my_mass[m] <= 0.0f) continue;
        const uint2* k_u2 = reinterpret_cast<const uint2*>(my_bk16 + (size_t)m * 128);
        uint2 ku = k_u2[lane];
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&ku);
        float dot = qv.x * __bfloat162float(kb[0])
                  + qv.y * __bfloat162float(kb[1])
                  + qv.z * __bfloat162float(kb[2])
                  + qv.w * __bfloat162float(kb[3]);
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        float age = (float)max(0, cur_pos - my_bp[m]);
        float sc = dot - rec_slope * __logf(1.0f + age);
        gsum += __expf(sc - gmax);
    }

    float inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Pass 2: exact normalized probabilities, value readout & udelta utility tracking
    for (int m = 0; m < act; ++m) {
        if (my_mass[m] <= 0.0f) continue;
        const uint2* k_u2 = reinterpret_cast<const uint2*>(my_bk16 + (size_t)m * 128);
        uint2 ku = k_u2[lane];
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&ku);
        float dot = qv.x * __bfloat162float(kb[0])
                  + qv.y * __bfloat162float(kb[1])
                  + qv.z * __bfloat162float(kb[2])
                  + qv.w * __bfloat162float(kb[3]);
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        float age = (float)max(0, cur_pos - my_bp[m]);
        float sc = dot - rec_slope * __logf(1.0f + age);
        float p = __expf(sc - gmax) * inv_sum;

        if (lane == 0 && p > 1e-4f) {
            atomicAdd(&my_ud[m], p);
        }

        const uint2* v_u2 = reinterpret_cast<const uint2*>(my_bv16 + (size_t)m * 128);
        uint2 vu = v_u2[lane];
        const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vu);
        acc.x += p * __bfloat162float(vb[0]);
        acc.y += p * __bfloat162float(vb[1]);
        acc.z += p * __bfloat162float(vb[2]);
        acc.w += p * __bfloat162float(vb[3]);
    }

    o_vec[lane] = acc;
    if (lane == 0) {
        lse_lm[(size_t)s * n_heads + h] = gmax + __logf(fmaxf(gsum, 1e-30f));
    }
}

__global__ void k_lfm_mes_append_pending_f32(
    const float* k_span,
    const float* v_span,
    const float* beta_span,
    float* pend_k,
    float* pend_v,
    float* pend_beta,
    int* pend_pos,
    int pend_offset,
    int span_len,
    int n_heads,
    int head_dim,
    int pos_start)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_kv = (size_t)span_len * n_heads * head_dim;
    if (idx < total_kv) {
        size_t dst_off = (size_t)pend_offset * n_heads * head_dim + idx;
        pend_k[dst_off] = k_span[idx];
        pend_v[dst_off] = v_span[idx];
    }
    size_t total_b = (size_t)span_len * n_heads;
    if (idx < total_b) {
        pend_beta[(size_t)pend_offset * n_heads + idx] = beta_span[idx];
    }
    if (idx < (size_t)span_len) {
        pend_pos[pend_offset + (int)idx] = pos_start + (int)idx;
    }
}

// Causal sequential-within-chunk MES-KV commit kernel: grid=(n_heads), block=(256) (8 warps).
// Matches `k_mes_update_chunk` and PyTorch `_mes_kv_commit_chunk` algebraically 1-to-1.
__global__ void k_lfm_mes_commit_chunk_f32(
    const float* pend_k,
    const float* pend_v,
    const float* pend_beta,
    const int* pend_pos,
    float* bk,
    float* bv,
    __nv_bfloat16* bk16,
    __nv_bfloat16* bv16,
    float* bmass,
    float* butil,
    float* udelta,
    int* bpos,
    int* act_arr,
    float* bnorm,
    int c_len,
    int chunk_sz,
    int n_heads,
    int head_dim,
    int bank_cap,
    float tau)
{
    int h = blockIdx.x;
    if (h >= n_heads || c_len <= 0) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    float* my_bk = bk + (size_t)h * bank_cap * head_dim;
    float* my_bv = bv + (size_t)h * bank_cap * head_dim;
    __nv_bfloat16* my_bk16 = bk16 + (size_t)h * bank_cap * head_dim;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)h * bank_cap * head_dim;
    float* my_mass = bmass + (size_t)h * bank_cap;
    float* my_util = butil + (size_t)h * bank_cap;
    float* my_ud = udelta + (size_t)h * bank_cap;
    int* my_bp = bpos + (size_t)h * bank_cap;
    float* my_bn = bnorm + (size_t)h * bank_cap;

    __shared__ __align__(16) float s_kt[256];
    __shared__ __align__(16) float s_vt[256];
    __shared__ float s_w_sim[8];
    __shared__ int   s_w_m[8];
    __shared__ float s_w_min_u[8];
    __shared__ int   s_w_min_m[8];
    __shared__ int   s_w_min_p[8];
    __shared__ float s_inv_nk;
    __shared__ int   s_act;
    __shared__ int   s_chosen_m;
    __shared__ int   s_is_new;
    __shared__ float s_sim_best;

    if (tid == 0) s_act = act_arr[h];
    __syncthreads();
    int act = s_act;
    int lim_cap = bank_cap;

    // 1. Utility decay + slot inv-norms
    float inv_cs = 1.0f / (float)chunk_sz;
    for (int m = warp_id; m < act; m += 8) {
        if (lane == 0) {
            my_util[m] = 0.92f * my_util[m] + my_ud[m] * inv_cs;
            my_ud[m] = 0.0f;
        }
        float n2 = 0.0f;
        const float* bk_m = my_bk + (size_t)m * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            float kv = bk_m[d];
            n2 += kv * kv;
        }
        for (int off = 16; off > 0; off >>= 1) n2 += __shfl_down_sync(0xffffffff, n2, off);
        if (lane == 0) my_bn[m] = rsqrtf(n2 + 1e-12f);
    }
    __syncthreads();

    // 2. Causal per-token slot match / allocation / utility eviction / EMA update
    for (int i = 0; i < c_len; ++i) {
        if (tid < head_dim) {
            size_t kv_off = ((size_t)i * n_heads + h) * head_dim + tid;
            s_kt[tid] = pend_k[kv_off];
            s_vt[tid] = pend_v[kv_off];
        }
        __syncthreads();

        if (warp_id == 0) {
            float kn2 = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                float kt = s_kt[d];
                kn2 += kt * kt;
            }
            for (int off = 16; off > 0; off >>= 1) kn2 += __shfl_down_sync(0xffffffff, kn2, off);
            if (lane == 0) s_inv_nk = rsqrtf(kn2 + 1e-12f);
        }

        float w_best = -1e30f;
        int w_m = 0;
        for (int m = warp_id; m < act; m += 8) {
            float dot = 0.0f;
            const float* bk_m = my_bk + (size_t)m * head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                dot += s_kt[d] * bk_m[d];
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffff, dot, off);
            if (lane == 0) {
                float sc = dot * my_bn[m];
                if (sc > w_best) {
                    w_best = sc;
                    w_m = m;
                }
            }
        }
        if (lane == 0) {
            s_w_sim[warp_id] = w_best;
            s_w_m[warp_id] = w_m;
        }
        __syncthreads();

        if (act >= lim_cap) {
            float loc_u = 1e30f;
            int   loc_m = 0;
            int   loc_p = 0x7fffffff;
            for (int m = tid; m < lim_cap; m += 256) {
                float u = my_util[m];
                int   pm = my_bp[m];
                if (u < loc_u - 1e-6f || (fabsf(u - loc_u) <= 1e-6f && pm < loc_p)) {
                    loc_u = u;
                    loc_p = pm;
                    loc_m = m;
                }
            }
            for (int mask = 16; mask > 0; mask >>= 1) {
                float ou = __shfl_xor_sync(0xffffffffu, loc_u, mask);
                int   om = __shfl_xor_sync(0xffffffffu, loc_m, mask);
                int   op = __shfl_xor_sync(0xffffffffu, loc_p, mask);
                if (ou < loc_u - 1e-6f || (fabsf(ou - loc_u) <= 1e-6f && op < loc_p)) {
                    loc_u = ou;
                    loc_p = op;
                    loc_m = om;
                }
            }
            if (lane == 0) {
                s_w_min_u[warp_id] = loc_u;
                s_w_min_m[warp_id] = loc_m;
                s_w_min_p[warp_id] = loc_p;
            }
        }
        __syncthreads();

        float b_log_t = pend_beta[(size_t)i * n_heads + h];
        float beta = 1.0f / (1.0f + __expf(-b_log_t));

        if (tid == 0) {
            float best_raw = -1e30f;
            int m_best = 0;
            for (int w = 0; w < 8; ++w) {
                if (s_w_sim[w] > best_raw || (s_w_sim[w] == best_raw && s_w_m[w] < m_best)) {
                    best_raw = s_w_sim[w];
                    m_best = s_w_m[w];
                }
            }
            float sim_best = (act > 0) ? (best_raw * s_inv_nk) : -2.0f;
            s_sim_best = sim_best;

            if (act > 0 && sim_best >= tau) {
                s_chosen_m = m_best;
                s_is_new = 0;
            } else if (act < lim_cap) {
                s_is_new = 1;
                s_chosen_m = act;
                act++;
            } else {
                int ev = s_w_min_m[0];
                float min_u = s_w_min_u[0];
                int min_p = s_w_min_p[0];
                for (int w = 1; w < 8; ++w) {
                    float u = s_w_min_u[w];
                    int pm = s_w_min_p[w];
                    if (u < min_u - 1e-6f || (fabsf(u - min_u) <= 1e-6f && pm < min_p)) {
                        min_u = u;
                        min_p = pm;
                        ev = s_w_min_m[w];
                    }
                }
                float new_u = 0.10f + 0.40f * beta;
                if (new_u >= min_u) {
                    s_is_new = 1;
                    s_chosen_m = ev;
                } else {
                    s_is_new = 0;
                    s_chosen_m = -1;
                }
            }
            s_act = act;
        }
        __syncthreads();

        int m = s_chosen_m;
        int is_new = s_is_new;
        act = s_act;
        if (m < 0) {
            __syncthreads();
            continue;
        }

        float alpha = beta;
        if (!is_new) {
            float g_sim = 1.0f / (1.0f + __expf(-8.0f * (s_sim_best - (tau - 0.15f))));
            alpha = beta * g_sim;
        }

        if (tid < head_dim) {
            size_t slot_off = (size_t)m * head_dim + tid;
            float kt = s_kt[tid];
            float vt = s_vt[tid];
            float new_k, new_v;
            if (is_new) {
                new_k = kt;
                new_v = (2.0f * beta) * vt;
            } else {
                float oma = 1.0f - alpha;
                new_k = oma * my_bk[slot_off] + alpha * kt;
                new_v = oma * my_bv[slot_off] + alpha * vt;
            }
            my_bk[slot_off] = new_k;
            my_bv[slot_off] = new_v;
            my_bk16[slot_off] = __float2bfloat16(new_k);
            my_bv16[slot_off] = __float2bfloat16(new_v);
            if (tid == 0) {
                my_bp[m] = pend_pos[i];
                if (is_new) {
                    my_mass[m] = beta;
                    my_util[m] = 0.10f + 0.40f * beta;
                } else {
                    my_mass[m] = (1.0f - alpha) * my_mass[m] + alpha * beta;
                    my_util[m] += 0.10f * alpha;
                }
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            float nn2 = 0.0f;
            const float* bk_m = my_bk + (size_t)m * head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                float nk = bk_m[d];
                nn2 += nk * nk;
            }
            for (int off = 16; off > 0; off >>= 1) nn2 += __shfl_down_sync(0xffffffff, nn2, off);
            if (lane == 0) my_bn[m] = rsqrtf(nn2 + 1e-12f);
        }
        __syncthreads();
    }

    if (tid == 0) {
        act_arr[h] = act;
    }
}

// Single-Softmax Union LSE Merge + Output Sigmoid Gate:
// o_swa, o_lm, out: [seq_len, n_heads, head_dim]; lse_swa, lse_lm, gloc, gglb: [seq_len, n_heads].
__global__ void k_lfm_mes_lse_merge_f32(
    const float* o_swa,
    const float* lse_swa,
    const float* o_lm,
    const float* lse_lm,
    const float* gloc,
    const float* gglb,
    float* out,
    int seq_len,
    int n_heads,
    int head_dim)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)seq_len * n_heads * head_dim;
    if (idx >= total) return;

    size_t rh = idx / head_dim;
    float l1 = lse_swa[rh];
    float l2 = lse_lm[rh];
    float w2 = 0.0f;
    if (l2 > -1e20f) {
        float diff = fmaxf(-50.0f, fminf(50.0f, l2 - l1 + gglb[rh]));
        w2 = 1.0f / (1.0f + __expf(-diff));
    }
    float w1 = 1.0f - w2;
    float sig_out = 1.0f / (1.0f + __expf(-gloc[rh]));
    out[idx] = sig_out * (w1 * o_swa[idx] + w2 * o_lm[idx]);
}

// ============================================================================
// Tensor-Core Accelerated Batched Bank Attention & Chunk Commit Helpers
// ============================================================================

__global__ void k_lfm_mes_pack_q_bf16(
    const float* q_span,      // [span_len, n_heads, 128]
    __nv_bfloat16* q_bf16,    // [n_heads, span_len, 128]
    int span_len,
    int n_heads,
    float scale)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)span_len * n_heads * 128;
    if (idx >= total) return;
    int d = (int)(idx & 127);
    size_t sh = idx >> 7;
    int h = (int)(sh % n_heads);
    int s = (int)(sh / n_heads);
    q_bf16[((size_t)h * span_len + s) * 128 + d] = __float2bfloat16(q_span[idx] * scale);
}

__global__ void k_lfm_mes_bank_softmax_udelta(
    const float* scores,      // [n_heads, span_len, bank_cap]
    const float* bmass,       // [n_heads, bank_cap]
    const int* bpos,          // [n_heads, bank_cap]
    const int* act_arr,       // [n_heads]
    float* udelta,            // [n_heads, bank_cap]
    __nv_bfloat16* p_bf16,    // [n_heads, span_len, bank_cap]
    float* lse_lm,            // [span_len, n_heads]
    int span_len,
    int n_heads,
    int bank_cap,
    int pos_start)
{
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int q_idx = blockIdx.x * 4 + warp_id;
    int total_qh = n_heads * span_len;
    if (q_idx >= total_qh) return;

    int h = q_idx / span_len;
    int s = q_idx % span_len;
    int act = act_arr[h];
    __nv_bfloat16* p_row = p_bf16 + (size_t)q_idx * bank_cap;

    if (act <= 0) {
        for (int m = lane; m < bank_cap; m += 32) {
            p_row[m] = __float2bfloat16(0.0f);
        }
        if (lane == 0) lse_lm[(size_t)s * n_heads + h] = -1e30f;
        return;
    }

    const float rec_slope = (h < (n_heads >> 1)) ? 0.0f : 0.08f;
    int cur_pos = pos_start + s;
    const float* sc_row = scores + (size_t)q_idx * bank_cap;
    const float* my_mass = bmass + (size_t)h * bank_cap;
    const int* my_bp = bpos + (size_t)h * bank_cap;
    float* my_ud = udelta + (size_t)h * bank_cap;

    float gmax = -1e30f;
    for (int m = lane; m < act; m += 32) {
        if (my_mass[m] > 0.0f) {
            float age = (float)max(0, cur_pos - my_bp[m]);
            float sc = sc_row[m] - rec_slope * __logf(1.0f + age);
            if (sc > gmax) gmax = sc;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, off));
    }

    if (gmax < -1e20f) {
        for (int m = lane; m < bank_cap; m += 32) {
            p_row[m] = __float2bfloat16(0.0f);
        }
        if (lane == 0) lse_lm[(size_t)s * n_heads + h] = -1e30f;
        return;
    }

    float gsum = 0.0f;
    for (int m = lane; m < act; m += 32) {
        if (my_mass[m] > 0.0f) {
            float age = (float)max(0, cur_pos - my_bp[m]);
            float sc = sc_row[m] - rec_slope * __logf(1.0f + age);
            gsum += __expf(sc - gmax);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        gsum += __shfl_xor_sync(0xffffffffu, gsum, off);
    }

    float inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    for (int m = lane; m < bank_cap; m += 32) {
        float p = 0.0f;
        if (m < act && my_mass[m] > 0.0f) {
            float age = (float)max(0, cur_pos - my_bp[m]);
            float sc = sc_row[m] - rec_slope * __logf(1.0f + age);
            p = __expf(sc - gmax) * inv_sum;
            if (p > 1e-4f) {
                atomicAdd(&my_ud[m], p);
            }
        }
        p_row[m] = __float2bfloat16(p);
    }
    if (lane == 0) {
        lse_lm[(size_t)s * n_heads + h] = gmax + __logf(fmaxf(gsum, 1e-30f));
    }
}

__global__ void k_lfm_mes_unpack_o_f32(
    const float* o_tmp,       // [n_heads, span_len, 128]
    float* o_lm_span,         // [span_len, n_heads, 128]
    int span_len,
    int n_heads)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)span_len * n_heads * 128;
    if (idx >= total) return;
    int d = (int)(idx & 127);
    size_t sh = idx >> 7;
    int h = (int)(sh % n_heads);
    int s = (int)(sh / n_heads);
    o_lm_span[idx] = o_tmp[((size_t)h * span_len + s) * 128 + d];
}

__global__ void k_lfm_mes_prep_commit_tc(
    const float* pend_k,          // [c_len, n_heads, 128]
    const float* bk,              // [n_heads, bank_cap, 128]
    float* butil,                 // [n_heads, bank_cap]
    float* udelta,                // [n_heads, bank_cap]
    const int* act_arr,           // [n_heads]
    float* bnorm,                 // [n_heads, bank_cap]
    __nv_bfloat16* bk_unit16,     // [n_heads, bank_cap, 128]
    __nv_bfloat16* pend_k16,      // [n_heads, c_len, 128]
    int c_len,
    int chunk_sz,
    int n_heads,
    int bank_cap)
{
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int act = act_arr[h];

    const float* my_bk = bk + (size_t)h * bank_cap * 128;
    float* my_util = butil + (size_t)h * bank_cap;
    float* my_ud = udelta + (size_t)h * bank_cap;
    float* my_bn = bnorm + (size_t)h * bank_cap;
    __nv_bfloat16* my_u16 = bk_unit16 + (size_t)h * bank_cap * 128;

    float inv_cs = 1.0f / (float)chunk_sz;
    for (int m = warp_id; m < bank_cap; m += 8) {
        if (m < act) {
            if (lane == 0) {
                my_util[m] = 0.92f * my_util[m] + my_ud[m] * inv_cs;
                my_ud[m] = 0.0f;
            }
            float n2 = 0.0f;
            const float* bk_m = my_bk + (size_t)m * 128;
            for (int d = lane; d < 128; d += 32) {
                float kv = bk_m[d];
                n2 += kv * kv;
            }
            for (int off = 16; off > 0; off >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, off);
            float inv = rsqrtf(n2 + 1e-12f);
            if (lane == 0) my_bn[m] = inv;
            __nv_bfloat16* dst_m = my_u16 + (size_t)m * 128;
            for (int d = lane; d < 128; d += 32) {
                dst_m[d] = __float2bfloat16(bk_m[d] * inv);
            }
        } else {
            __nv_bfloat16* dst_m = my_u16 + (size_t)m * 128;
            for (int d = lane; d < 128; d += 32) {
                dst_m[d] = __float2bfloat16(0.0f);
            }
        }
    }

    __nv_bfloat16* my_pk16 = pend_k16 + (size_t)h * c_len * 128;
    for (int idx = tid; idx < c_len * 128; idx += 256) {
        int i = idx >> 7;
        int d = idx & 127;
        my_pk16[idx] = __float2bfloat16(pend_k[((size_t)i * n_heads + h) * 128 + d]);
    }
}

__global__ void k_lfm_mes_commit_chunk_tc_f32(
    const float* pend_k,
    const float* pend_v,
    const float* pend_beta,
    const int* pend_pos,
    const float* sim_mat,         // [n_heads, c_len, bank_cap]
    float* bk,
    float* bv,
    __nv_bfloat16* bk16,
    __nv_bfloat16* bv16,
    float* bmass,
    float* butil,
    int* bpos,
    int* act_arr,
    float* bnorm,
    int c_len,
    int n_heads,
    int bank_cap,
    float tau)
{
    int h = blockIdx.x;
    if (h >= n_heads || c_len <= 0) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    float* my_bk = bk + (size_t)h * bank_cap * 128;
    float* my_bv = bv + (size_t)h * bank_cap * 128;
    __nv_bfloat16* my_bk16 = bk16 + (size_t)h * bank_cap * 128;
    __nv_bfloat16* my_bv16 = bv16 + (size_t)h * bank_cap * 128;
    float* my_mass = bmass + (size_t)h * bank_cap;
    float* my_util = butil + (size_t)h * bank_cap;
    int* my_bp = bpos + (size_t)h * bank_cap;
    float* my_bn = bnorm + (size_t)h * bank_cap;
    const float* my_sim_mat = sim_mat + (size_t)h * c_len * bank_cap;

    __shared__ __align__(16) unsigned s_dirty_bits[512];
    __shared__ __align__(16) int      s_dirty_list[256];
    __shared__ __align__(16) float    s_kt[128];
    __shared__ __align__(16) float    s_vt[128];
    __shared__ float s_w_sim[8];
    __shared__ int   s_w_m[8];
    __shared__ float s_w_min_u[8];
    __shared__ int   s_w_min_m[8];
    __shared__ int   s_w_min_p[8];
    __shared__ float s_inv_nk;
    __shared__ int   s_act;
    __shared__ int   s_chosen_m;
    __shared__ int   s_is_new;
    __shared__ float s_sim_best;
    __shared__ int   s_num_dirty;

    for (int j = tid; j < 512; j += 256) s_dirty_bits[j] = 0u;
    if (tid == 0) {
        s_act = act_arr[h];
        s_num_dirty = 0;
    }
    __syncthreads();

    int act = s_act;
    int act_init = act;
    int lim_cap = bank_cap;

    for (int i = 0; i < c_len; ++i) {
        if (tid < 128) {
            size_t kv_off = ((size_t)i * n_heads + h) * 128 + tid;
            s_kt[tid] = pend_k[kv_off];
            s_vt[tid] = pend_v[kv_off];
        }
        __syncthreads();

        if (warp_id == 0) {
            float kn2 = 0.0f;
            for (int d = lane; d < 128; d += 32) {
                float kt = s_kt[d];
                kn2 += kt * kt;
            }
            for (int off = 16; off > 0; off >>= 1) kn2 += __shfl_xor_sync(0xffffffffu, kn2, off);
            if (lane == 0) s_inv_nk = rsqrtf(kn2 + 1e-12f);
        }

        // 1) Reduce clean slots from cuBLAS Tensor-Core pre-chunk similarity matrix
        const float* sim_row = my_sim_mat + (size_t)i * bank_cap;
        float c_sim = -1e30f;
        int   c_m = -1;
        for (int m = tid; m < act_init; m += 256) {
            if ((s_dirty_bits[m >> 5] & (1u << (m & 31))) == 0u) {
                float sc = sim_row[m];
                if (sc > c_sim || (sc == c_sim && (c_m < 0 || m < c_m))) {
                    c_sim = sc;
                    c_m = m;
                }
            }
        }
        for (int mask = 16; mask > 0; mask >>= 1) {
            float os = __shfl_xor_sync(0xffffffffu, c_sim, mask);
            int   om = __shfl_xor_sync(0xffffffffu, c_m, mask);
            if (os > c_sim || (os == c_sim && om >= 0 && (c_m < 0 || om < c_m))) {
                c_sim = os;
                c_m = om;
            }
        }

        // 2) Exact FP32 evaluation of each warp's clean winner + all dirty slots modified in [0..i)
        float w_best = -1e30f;
        int   w_m = 0;
        if (c_m >= 0) {
            float dot = 0.0f;
            const float* bk_m = my_bk + (size_t)c_m * 128;
            for (int d = lane; d < 128; d += 32) dot += s_kt[d] * bk_m[d];
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (lane == 0) {
                w_best = dot * my_bn[c_m];
                w_m = c_m;
            }
        }
        int nd = s_num_dirty;
        for (int di = warp_id; di < nd; di += 8) {
            int m = s_dirty_list[di];
            float dot = 0.0f;
            const float* bk_m = my_bk + (size_t)m * 128;
            for (int d = lane; d < 128; d += 32) dot += s_kt[d] * bk_m[d];
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (lane == 0) {
                float sc = dot * my_bn[m];
                if (sc > w_best || (sc == w_best && m < w_m)) {
                    w_best = sc;
                    w_m = m;
                }
            }
        }
        if (lane == 0) {
            s_w_sim[warp_id] = w_best;
            s_w_m[warp_id] = w_m;
        }

        // 3) Parallel 256-thread min-utility reduction when bank is full
        if (act >= lim_cap) {
            float loc_u = 1e30f;
            int   loc_m = 0;
            int   loc_p = 0x7fffffff;
            for (int m = tid; m < lim_cap; m += 256) {
                float u = my_util[m];
                int   pm = my_bp[m];
                if (u < loc_u - 1e-6f || (fabsf(u - loc_u) <= 1e-6f && pm < loc_p)) {
                    loc_u = u;
                    loc_p = pm;
                    loc_m = m;
                }
            }
            for (int mask = 16; mask > 0; mask >>= 1) {
                float ou = __shfl_xor_sync(0xffffffffu, loc_u, mask);
                int   om = __shfl_xor_sync(0xffffffffu, loc_m, mask);
                int   op = __shfl_xor_sync(0xffffffffu, loc_p, mask);
                if (ou < loc_u - 1e-6f || (fabsf(ou - loc_u) <= 1e-6f && op < loc_p)) {
                    loc_u = ou;
                    loc_p = op;
                    loc_m = om;
                }
            }
            if (lane == 0) {
                s_w_min_u[warp_id] = loc_u;
                s_w_min_m[warp_id] = loc_m;
                s_w_min_p[warp_id] = loc_p;
            }
        }
        __syncthreads();

        float b_log_t = pend_beta[(size_t)i * n_heads + h];
        float beta = 1.0f / (1.0f + __expf(-b_log_t));

        if (tid == 0) {
            float best_raw = -1e30f;
            int m_best = 0;
            for (int w = 0; w < 8; ++w) {
                if (s_w_sim[w] > best_raw || (s_w_sim[w] == best_raw && s_w_m[w] < m_best)) {
                    best_raw = s_w_sim[w];
                    m_best = s_w_m[w];
                }
            }
            float sim_best = (act > 0) ? (best_raw * s_inv_nk) : -2.0f;
            s_sim_best = sim_best;

            if (act > 0 && sim_best >= tau) {
                s_chosen_m = m_best;
                s_is_new = 0;
            } else if (act < lim_cap) {
                s_is_new = 1;
                s_chosen_m = act;
                act++;
            } else {
                int ev = s_w_min_m[0];
                float min_u = s_w_min_u[0];
                int min_p = s_w_min_p[0];
                for (int w = 1; w < 8; ++w) {
                    float u = s_w_min_u[w];
                    int pm = s_w_min_p[w];
                    if (u < min_u - 1e-6f || (fabsf(u - min_u) <= 1e-6f && pm < min_p)) {
                        min_u = u;
                        min_p = pm;
                        ev = s_w_min_m[w];
                    }
                }
                float new_u = 0.10f + 0.40f * beta;
                if (new_u >= min_u) {
                    s_is_new = 1;
                    s_chosen_m = ev;
                } else {
                    s_is_new = 0;
                    s_chosen_m = -1;
                }
            }
            s_act = act;
        }
        __syncthreads();

        int m = s_chosen_m;
        int is_new = s_is_new;
        act = s_act;
        if (m < 0) {
            __syncthreads();
            continue;
        }

        float alpha = beta;
        if (!is_new) {
            float g_sim = 1.0f / (1.0f + __expf(-8.0f * (s_sim_best - (tau - 0.15f))));
            alpha = beta * g_sim;
        }

        if (tid < 128) {
            size_t slot_off = (size_t)m * 128 + tid;
            float kt = s_kt[tid];
            float vt = s_vt[tid];
            float new_k, new_v;
            if (is_new) {
                new_k = kt;
                new_v = (2.0f * beta) * vt;
            } else {
                float oma = 1.0f - alpha;
                new_k = oma * my_bk[slot_off] + alpha * kt;
                new_v = oma * my_bv[slot_off] + alpha * vt;
            }
            my_bk[slot_off] = new_k;
            my_bv[slot_off] = new_v;
            my_bk16[slot_off] = __float2bfloat16(new_k);
            my_bv16[slot_off] = __float2bfloat16(new_v);
            if (tid == 0) {
                unsigned bit = 1u << (m & 31);
                if ((s_dirty_bits[m >> 5] & bit) == 0u) {
                    s_dirty_bits[m >> 5] |= bit;
                    if (s_num_dirty < 256) s_dirty_list[s_num_dirty++] = m;
                }
                my_bp[m] = pend_pos[i];
                if (is_new) {
                    my_mass[m] = beta;
                    my_util[m] = 0.10f + 0.40f * beta;
                } else {
                    my_mass[m] = (1.0f - alpha) * my_mass[m] + alpha * beta;
                    my_util[m] += 0.10f * alpha;
                }
            }
        }
        __syncthreads();
        if (warp_id == 0) {
            float nn2 = 0.0f;
            const float* bk_m = my_bk + (size_t)m * 128;
            for (int d = lane; d < 128; d += 32) {
                float nk = bk_m[d];
                nn2 += nk * nk;
            }
            for (int off = 16; off > 0; off >>= 1) nn2 += __shfl_xor_sync(0xffffffffu, nn2, off);
            if (lane == 0) my_bn[m] = rsqrtf(nn2 + 1e-12f);
        }
        __syncthreads();
    }

    if (tid == 0) act_arr[h] = act;
}

} // namespace

extern "C" {

void lfm_cuda_vram_info(size_t* free_bytes, size_t* total_bytes) {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
}

void* lfm_cuda_alloc_bytes(size_t bytes) {
    size_t sz = ((bytes > 0 ? bytes : 4) + 4095ULL) & ~size_t(4095ULL);
    {
        std::lock_guard<std::mutex> lk(g_lfm_pool_mu);
        auto it = g_lfm_free_bins.find(sz);
        if (it != g_lfm_free_bins.end() && !it->second.empty()) {
            void* p = it->second.back();
            it->second.pop_back();
            g_lfm_idle_bytes = (g_lfm_idle_bytes >= sz) ? (g_lfm_idle_bytes - sz) : 0;
            g_lfm_live_sizes[p] = sz;
            return p;
        }
    }
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, sz);
    if (err == cudaErrorMemoryAllocation) {
        {
            std::lock_guard<std::mutex> lk(g_lfm_pool_mu);
            lfm_drain_idle_pool_locked(0);
        }
        err = cudaMalloc(&p, sz);
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "[galois::lfm] cudaMalloc(%zu) failed: %s\n", sz, cudaGetErrorString(err));
        abort();
    }
    {
        std::lock_guard<std::mutex> lk(g_lfm_pool_mu);
        g_lfm_live_sizes[p] = sz;
    }
    return p;
}

void lfm_cuda_free_bytes(void* ptr) {
    if (ptr == nullptr) return;
    std::lock_guard<std::mutex> lk(g_lfm_pool_mu);
    auto it = g_lfm_live_sizes.find(ptr);
    if (it == g_lfm_live_sizes.end()) {
        cudaFree(ptr);
        return;
    }
    size_t sz = it->second;
    g_lfm_live_sizes.erase(it);
    g_lfm_free_bins[sz].push_back(ptr);
    g_lfm_idle_bytes += sz;
    if (g_lfm_idle_bytes > LFM_POOL_MAX_IDLE_BYTES) {
        lfm_drain_idle_pool_locked(LFM_POOL_MAX_IDLE_BYTES / 2);
    }
}

void lfm_cuda_zero_bytes(void* ptr, size_t bytes) {
    if (ptr != nullptr && bytes > 0) {
        cudaMemsetAsync(ptr, 0, bytes, 0);
    }
}

void lfm_cuda_h2d_bytes(void* dst, const void* src, size_t bytes) {
    if (bytes > 0) {
        cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    }
}

void lfm_cuda_d2h_bytes(void* dst, const void* src, size_t bytes) {
    if (bytes > 0) {
        cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
    }
}

void lfm_cuda_d2d_bytes(void* dst, const void* src, size_t bytes) {
    if (bytes > 0) {
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, 0);
    }
}

void lfm_cuda_gather_bf16_to_f32(
    const uint16_t* emb_bf16,
    const int* ids_host,
    float* out_f32,
    int n_tokens,
    int dim)
{
    if (n_tokens <= 0 || dim <= 0) return;
    int* d_ids = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)n_tokens);
    cudaMemcpy(d_ids, ids_host, (size_t)n_tokens * sizeof(int), cudaMemcpyHostToDevice);
    size_t total = (size_t)n_tokens * dim;
    k_lfm_gather_bf16_to_f32<<<(int)((total + 255) / 256), 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(emb_bf16),
        d_ids,
        out_f32,
        n_tokens,
        dim
    );
}

void lfm_cuda_linear_bf16w_f32(
    const float* x_f32,
    const uint16_t* w_bf16,
    const float* bias_opt,
    float* y_f32,
    int M,
    int K,
    int N)
{
    if (M <= 0 || K <= 0 || N <= 0) return;
    if (M == 1) {
        k_lfm_gemv_bf16w_f32<<<(N + 7) / 8, 256>>>(
            x_f32,
            reinterpret_cast<const __nv_bfloat16*>(w_bf16),
            bias_opt,
            y_f32,
            K,
            N
        );
        return;
    }

    size_t mk = (size_t)M * K;
    __nv_bfloat16* x_bf16 = ensure_buf(g_bf16_a, g_bf16_a_cap, mk);
    k_lfm_f32_to_bf16<<<(int)((mk + 255) / 256), 256>>>(x_f32, x_bf16, mk);

    const float one = 1.0f;
    const float zero = 0.0f;
    cublasGemmEx(
        get_cublas(),
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        M,
        K,
        &one,
        w_bf16,
        CUDA_R_16BF,
        K,
        x_bf16,
        CUDA_R_16BF,
        K,
        &zero,
        y_f32,
        CUDA_R_32F,
        N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );

    if (bias_opt != nullptr) {
        size_t mn = (size_t)M * N;
        k_lfm_add_row_bias_f32<<<(int)((mn + 255) / 256), 256>>>(y_f32, bias_opt, M, N);
    }
}

void lfm_cuda_rmsnorm_f32(
    const float* x,
    const float* w,
    float* y,
    int rows,
    int dim,
    float eps)
{
    if (rows <= 0 || dim <= 0) return;
    int threads = (dim <= 128) ? 128 : 256;
    k_lfm_rmsnorm_f32<<<rows, threads>>>(x, w, y, rows, dim, eps);
}

void lfm_cuda_neox_rope_inplace_f32(
    float* x,
    int seq_len,
    int n_heads,
    int head_dim,
    int rot_pairs,
    int pos_offset,
    float rope_base)
{
    size_t total_pairs = (size_t)seq_len * n_heads * (head_dim >> 1);
    if (total_pairs == 0) return;
    k_lfm_neox_rope_inplace_f32<<<(int)((total_pairs + 255) / 256), 256>>>(
        x, seq_len, n_heads, head_dim, rot_pairs, pos_offset, rope_base
    );
}

void lfm_cuda_repeat_kv_f32(
    const float* kv_in,
    float* kv_out,
    int seq_len,
    int h_q,
    int h_kv,
    int hd)
{
    size_t total = (size_t)seq_len * h_q * hd;
    if (total == 0) return;
    k_lfm_repeat_kv_f32<<<(int)((total + 255) / 256), 256>>>(kv_in, kv_out, seq_len, h_q, h_kv, hd);
}

void lfm_cuda_swiglu_f32(const float* gate, const float* up, float* out, size_t n) {
    if (n == 0) return;
    k_lfm_swiglu_f32<<<(int)((n + 255) / 256), 256>>>(gate, up, out, n);
}

void lfm_cuda_add_inplace_f32(float* dst, const float* src, size_t n) {
    if (n == 0) return;
    k_lfm_add_inplace_f32<<<(int)((n + 255) / 256), 256>>>(dst, src, n);
}

void lfm_cuda_head_sigmoid_gate_f32(
    const float* attn,
    const float* gate_logit,
    float* out,
    int rows,
    int n_heads,
    int head_dim)
{
    size_t total = (size_t)rows * n_heads * head_dim;
    if (total == 0) return;
    k_lfm_head_sigmoid_gate_f32<<<(int)((total + 255) / 256), 256>>>(
        attn, gate_logit, out, rows, n_heads, head_dim
    );
}

void lfm_cuda_shortconv_stateful_f32(
    const float* bcx,
    const float* conv_w,
    float* conv_state,
    float* y_out,
    int seq_len,
    int dim,
    int l_cache)
{
    if (seq_len <= 0 || dim <= 0) return;
    size_t total = (size_t)seq_len * dim;
    k_lfm_shortconv_eval_f32<<<(int)((total + 255) / 256), 256>>>(
        bcx, conv_w, conv_state, y_out, seq_len, dim, l_cache
    );

    int pad_len = l_cache - 1;
    if (pad_len > 0) {
        size_t st_elems = (size_t)pad_len * dim;
        float* tmp = ensure_buf(g_lfm_scratch_a, g_lfm_scratch_a_cap, st_elems);
        k_lfm_shortconv_next_state_f32<<<(int)((st_elems + 255) / 256), 256>>>(
            bcx, conv_state, tmp, seq_len, dim, pad_len
        );
        cudaMemcpyAsync(conv_state, tmp, st_elems * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    }
}

int lfm_cuda_window_attn_stateful_f32(
    const float* q,
    const float* k_new,
    const float* v_new,
    float* k_cache,
    float* v_cache,
    float* o_out,
    float* lse_out,
    int prev_len,
    int cache_cap,
    int seq_len,
    int h_q,
    int h_kv,
    int head_dim,
    int window)
{
    if (seq_len <= 0) return prev_len;
    int total_qh = seq_len * h_q;
    k_lfm_window_attn_hd128_f32<<<(total_qh + 3) / 4, 128>>>(
        q, k_cache, v_cache, k_new, v_new, o_out, lse_out, prev_len, seq_len, h_q, h_kv, window
    );

    int keep = prev_len + seq_len;
    if (keep > cache_cap) keep = cache_cap;
    int stride = h_kv * head_dim;
    size_t keep_elems = (size_t)keep * stride;

    if (prev_len + seq_len <= cache_cap) {
        // Fast append directly into unused tail of k_cache / v_cache
        size_t dst_off = (size_t)prev_len * stride;
        size_t copy_bytes = (size_t)seq_len * stride * sizeof(float);
        cudaMemcpyAsync(k_cache + dst_off, k_new, copy_bytes, cudaMemcpyDeviceToDevice, 0);
        cudaMemcpyAsync(v_cache + dst_off, v_new, copy_bytes, cudaMemcpyDeviceToDevice, 0);
    } else if (keep > 0) {
        float* tmp_k = ensure_buf(g_lfm_scratch_a, g_lfm_scratch_a_cap, keep_elems);
        float* tmp_v = ensure_buf(g_lfm_scratch_b, g_lfm_scratch_b_cap, keep_elems);
        k_lfm_roll_kv_cache_f32<<<(int)((keep_elems + 255) / 256), 256>>>(
            k_cache, v_cache, k_new, v_new, tmp_k, tmp_v, prev_len, seq_len, keep, stride
        );
        cudaMemcpyAsync(k_cache, tmp_k, keep_elems * sizeof(float), cudaMemcpyDeviceToDevice, 0);
        cudaMemcpyAsync(v_cache, tmp_v, keep_elems * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    }
    return keep;
}

void lfm_cuda_mes_key_shift_stateful_f32(
    const float* k_in,
    const float* q_in,
    float* prev_q_state,
    const float* ks_logit,
    float* k_out,
    int seq_len,
    int n_heads,
    int head_dim,
    int has_prev_q)
{
    if (seq_len <= 0) return;
    size_t total = (size_t)seq_len * n_heads * head_dim;
    k_lfm_mes_key_shift_stateful_f32<<<(int)((total + 255) / 256), 256>>>(
        k_in, q_in, prev_q_state, ks_logit, k_out, seq_len, n_heads, head_dim, has_prev_q
    );
    size_t hd_tot = (size_t)n_heads * head_dim;
    const float* last_q = q_in + (size_t)(seq_len - 1) * hd_tot;
    cudaMemcpyAsync(prev_q_state, last_q, hd_tot * sizeof(float), cudaMemcpyDeviceToDevice, 0);
}

void lfm_cuda_mes_bank_query_stateful_f32(
    const float* q_span,
    const uint16_t* bk16,
    const uint16_t* bv16,
    const float* bmass,
    const int* bpos,
    const int* act_arr,
    float* udelta,
    float* o_lm_span,
    float* lse_lm_span,
    int span_len,
    int n_heads,
    int bank_cap,
    int pos_start)
{
    if (span_len <= 0) return;
    if (span_len >= 16 && bank_cap >= 64 && (bank_cap & 15) == 0) {
        size_t q_elems = (size_t)n_heads * span_len * 128;
        size_t sc_elems = (size_t)n_heads * span_len * bank_cap;
        __nv_bfloat16* q_bf16 = ensure_buf(g_tc_q, g_tc_q_cap, q_elems);
        float* scores = ensure_buf(g_lfm_scratch_a, g_lfm_scratch_a_cap, sc_elems);
        __nv_bfloat16* p_bf16 = ensure_buf(g_tc_p, g_tc_p_cap, sc_elems);
        float* o_tmp = ensure_buf(g_tc_o, g_tc_o_cap, q_elems);

        k_lfm_mes_pack_q_bf16<<<(int)((q_elems + 255) / 256), 256>>>(
            q_span, q_bf16, span_len, n_heads, 0.08838834764831845f
        );

        const float one = 1.0f;
        const float zero = 0.0f;
        cublasGemmStridedBatchedEx(
            get_cublas(),
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            bank_cap,
            span_len,
            128,
            &one,
            bk16,
            CUDA_R_16BF,
            128,
            (long long)bank_cap * 128,
            q_bf16,
            CUDA_R_16BF,
            128,
            (long long)span_len * 128,
            &zero,
            scores,
            CUDA_R_32F,
            bank_cap,
            (long long)span_len * bank_cap,
            n_heads,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        int total_qh = n_heads * span_len;
        k_lfm_mes_bank_softmax_udelta<<<(total_qh + 3) / 4, 128>>>(
            scores, bmass, bpos, act_arr, udelta, p_bf16, lse_lm_span,
            span_len, n_heads, bank_cap, pos_start
        );

        cublasGemmStridedBatchedEx(
            get_cublas(),
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            128,
            span_len,
            bank_cap,
            &one,
            bv16,
            CUDA_R_16BF,
            128,
            (long long)bank_cap * 128,
            p_bf16,
            CUDA_R_16BF,
            bank_cap,
            (long long)span_len * bank_cap,
            &zero,
            o_tmp,
            CUDA_R_32F,
            128,
            (long long)span_len * 128,
            n_heads,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        k_lfm_mes_unpack_o_f32<<<(int)((q_elems + 255) / 256), 256>>>(
            o_tmp, o_lm_span, span_len, n_heads
        );
        return;
    }
    int total_qh = span_len * n_heads;
    k_lfm_mes_bank_query_hd128_f32<<<(total_qh + 3) / 4, 128>>>(
        q_span,
        reinterpret_cast<const __nv_bfloat16*>(bk16),
        reinterpret_cast<const __nv_bfloat16*>(bv16),
        bmass,
        bpos,
        act_arr,
        udelta,
        o_lm_span,
        lse_lm_span,
        span_len,
        n_heads,
        bank_cap,
        pos_start
    );
}

void lfm_cuda_mes_append_pending_f32(
    const float* k_span,
    const float* v_span,
    const float* beta_span,
    float* pend_k,
    float* pend_v,
    float* pend_beta,
    int* pend_pos,
    int pend_offset,
    int span_len,
    int n_heads,
    int head_dim,
    int pos_start)
{
    if (span_len <= 0) return;
    size_t total = (size_t)span_len * n_heads * head_dim;
    k_lfm_mes_append_pending_f32<<<(int)((total + 255) / 256), 256>>>(
        k_span, v_span, beta_span, pend_k, pend_v, pend_beta, pend_pos,
        pend_offset, span_len, n_heads, head_dim, pos_start
    );
}

void lfm_cuda_mes_commit_chunk_f32(
    const float* pend_k,
    const float* pend_v,
    const float* pend_beta,
    const int* pend_pos,
    float* bk,
    float* bv,
    uint16_t* bk16,
    uint16_t* bv16,
    float* bmass,
    float* butil,
    float* udelta,
    int* bpos,
    int* act_arr,
    int c_len,
    int chunk_sz,
    int n_heads,
    int head_dim,
    int bank_cap,
    float tau)
{
    if (c_len <= 0 || n_heads <= 0) return;
    size_t bnorm_elems = (size_t)n_heads * (size_t)((bank_cap > 0) ? bank_cap : 1);
    float* d_bnorm = ensure_buf(g_lfm_bnorm_scratch, g_lfm_bnorm_scratch_cap, bnorm_elems);
    if (c_len >= 16 && bank_cap >= 256 && bank_cap <= 16384 && (bank_cap & 15) == 0 && head_dim == 128) {
        size_t bk_elems = (size_t)n_heads * bank_cap * 128;
        size_t pk_elems = (size_t)n_heads * c_len * 128;
        size_t sim_elems = (size_t)n_heads * c_len * bank_cap;
        __nv_bfloat16* bk_unit16 = ensure_buf(g_bf16_a, g_bf16_a_cap, bk_elems);
        __nv_bfloat16* pend_k16 = ensure_buf(g_bf16_b, g_bf16_b_cap, pk_elems);
        float* sim_mat = ensure_buf(g_lfm_scratch_b, g_lfm_scratch_b_cap, sim_elems);

        k_lfm_mes_prep_commit_tc<<<n_heads, 256>>>(
            pend_k, bk, butil, udelta, act_arr, d_bnorm, bk_unit16, pend_k16,
            c_len, chunk_sz, n_heads, bank_cap
        );

        const float one = 1.0f;
        const float zero = 0.0f;
        cublasGemmStridedBatchedEx(
            get_cublas(),
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            bank_cap,
            c_len,
            128,
            &one,
            bk_unit16,
            CUDA_R_16BF,
            128,
            (long long)bank_cap * 128,
            pend_k16,
            CUDA_R_16BF,
            128,
            (long long)c_len * 128,
            &zero,
            sim_mat,
            CUDA_R_32F,
            bank_cap,
            (long long)c_len * bank_cap,
            n_heads,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        k_lfm_mes_commit_chunk_tc_f32<<<n_heads, 256>>>(
            pend_k,
            pend_v,
            pend_beta,
            pend_pos,
            sim_mat,
            bk,
            bv,
            reinterpret_cast<__nv_bfloat16*>(bk16),
            reinterpret_cast<__nv_bfloat16*>(bv16),
            bmass,
            butil,
            bpos,
            act_arr,
            d_bnorm,
            c_len,
            n_heads,
            bank_cap,
            tau
        );
        return;
    }
    k_lfm_mes_commit_chunk_f32<<<n_heads, 256>>>(
        pend_k,
        pend_v,
        pend_beta,
        pend_pos,
        bk,
        bv,
        reinterpret_cast<__nv_bfloat16*>(bk16),
        reinterpret_cast<__nv_bfloat16*>(bv16),
        bmass,
        butil,
        udelta,
        bpos,
        act_arr,
        d_bnorm,
        c_len,
        chunk_sz,
        n_heads,
        head_dim,
        bank_cap,
        tau
    );
}

void lfm_cuda_mes_lse_merge_f32(
    const float* o_swa,
    const float* lse_swa,
    const float* o_lm,
    const float* lse_lm,
    const float* gloc,
    const float* gglb,
    float* out,
    int seq_len,
    int n_heads,
    int head_dim)
{
    size_t total = (size_t)seq_len * n_heads * head_dim;
    if (total == 0) return;
    k_lfm_mes_lse_merge_f32<<<(int)((total + 255) / 256), 256>>>(
        o_swa, lse_swa, o_lm, lse_lm, gloc, gglb, out, seq_len, n_heads, head_dim
    );
}

} // extern "C"
