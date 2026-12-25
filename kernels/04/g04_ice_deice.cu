// Galois-04 CUDA TU 1: 2-Stage Hierarchical ICENet (`ICE 1 -> ICE 2`)
// & `De-ICE` Vector-Split Pyramid + L2-Resident `T=2` Micro-Refine (`sm_120`, BF16/FP32, NO FP8).
// Supports packed multi-sequence batching with strict zero cross-sequence boundary leakage.
#include "00/common.cuh"
#include <signal.h>

static volatile sig_atomic_t g_g04_stop_requested = 0;
static void g04_handle_stop_signal(int /*sig*/) {
    g_g04_stop_requested = 1;
}

static float* g04_get_loss_acc_dev() {
    static float* d_acc = nullptr;
    if (d_acc == nullptr) {
        cudaMalloc(&d_acc, sizeof(float));
        cudaMemset(d_acc, 0, sizeof(float));
    }
    return d_acc;
}

static float* g04_get_loss_acc_pinned() {
    static float* h_acc = nullptr;
    if (h_acc == nullptr) {
        cudaHostAlloc(&h_acc, sizeof(float), cudaHostAllocDefault);
        *h_acc = 0.0f;
    }
    return h_acc;
}

static __global__ void k_g04_embed_dev_i32_fwd_f32(
    const float* __restrict__ table,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ out,
    int n_toks,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_toks * dim;
    if (idx >= total) return;
    int t = idx / dim;
    int d = idx % dim;
    int tok = tok_ids[t];
    out[idx] = table[(size_t)tok * dim + d];
}

static __global__ void k_g04_embed_dev_i32_bwd_f32(
    const float* __restrict__ d_out,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ d_table_accum,
    int n_toks,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_toks * dim;
    if (idx >= total) return;
    int t = idx / dim;
    int d = idx % dim;
    int tok = tok_ids[t];
    atomicAdd(&d_table_accum[(size_t)tok * dim + d], d_out[idx]);
}

// Zero-sync device-resident auxiliary length-head softmax + cross-entropy gradient (`cols <= 16`)
static __global__ void k_g04_len_head_ce_grad_dev_f32(
    const float* __restrict__ logits,
    const int32_t* __restrict__ lens_dev,
    float* __restrict__ d_logits,
    int rows,
    int cols,
    float scaled_inv_rows)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row_in = logits + (size_t)r * cols;
    float* row_out = d_logits + (size_t)r * cols;
    int tgt = lens_dev[r] - 1;
    if (tgt < 0) tgt = 0;
    if (tgt >= cols) tgt = cols - 1;

    float mx = -1e30f;
    for (int c = 0; c < cols; ++c) {
        float v = row_in[c];
        if (v > mx) mx = v;
    }
    float sm = 0.0f;
    for (int c = 0; c < cols; ++c) {
        sm += expf(row_in[c] - mx);
    }
    float inv_sm = 1.0f / fmaxf(sm, 1e-30f);
    for (int c = 0; c < cols; ++c) {
        float prob = expf(row_in[c] - mx) * inv_sm;
        float ind = (c == tgt) ? 1.0f : 0.0f;
        row_out[c] = (prob - ind) * scaled_inv_rows;
    }
}

// Single-pass HBM-coalesced 1-warp-per-row (`vocab == 256`, `8` rows/block) Byte Cross-Entropy + Async Loss Accum:
// Reads `logits` ONCE (zero 67 MiB `copy_range_from` pre-copy, zero pageable host target copy, zero mid-step D2H sync).
static __global__ void k_g04_byte_ce_warp256_f32(
    const float* __restrict__ logits,
    const int32_t* __restrict__ targets_dev,
    float* __restrict__ d_logits_out,
    float* __restrict__ loss_acc_dev,
    float* __restrict__ nll_per_byte_out,
    int rows,
    float inv_rows,
    float loss_weight)
{
    __shared__ float s_warp_nll[8];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * 8 + warp_id;

    float my_nll = 0.0f;
    if (r < rows) {
        const float* row_in = logits + (size_t)r * 256;
        float* row_out = d_logits_out + (size_t)r * 256;
        float v[8];
        float mx = -1e30f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float val = row_in[k * 32 + lane];
            v[k] = val;
            mx = fmaxf(mx, val);
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, mask));
        }

        float sm = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = expf(v[k] - mx);
            sm += v[k];
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            sm += __shfl_xor_sync(0xffffffffu, sm, mask);
        }

        int tgt = targets_dev[r];
        float inv_sm = 1.0f / fmaxf(sm, 1e-30f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = k * 32 + lane;
            float ind = (c == tgt) ? 1.0f : 0.0f;
            row_out[c] = (v[k] * inv_sm - ind) * inv_rows;
        }
        if ((tgt & 31) == lane) {
            float tgt_val = row_in[tgt];
            float raw_nll = mx + logf(fmaxf(sm, 1e-30f)) - tgt_val;
            if (nll_per_byte_out != nullptr) {
                nll_per_byte_out[r] = raw_nll;
            }
            my_nll = raw_nll * inv_rows * loss_weight;
        }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        my_nll += __shfl_xor_sync(0xffffffffu, my_nll, mask);
    }
    if (lane == 0) {
        s_warp_nll[warp_id] = my_nll;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float blk_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) blk_sum += s_warp_nll[w];
        if (blk_sum != 0.0f) {
            atomicAdd(loss_acc_dev, blk_sum);
        }
    }
}

static constexpr int G04_CONV_TIME_TILE = 256;

static __global__ void k_g04_ice_seg_conv5_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ scale,
    const int32_t* __restrict__ byte_seq_ids,
    float* __restrict__ out,
    int total_bytes,
    int dim)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t_start = blockIdx.y * G04_CONV_TIME_TILE;
    if (d >= dim || t_start >= total_bytes) return;
    int t_end = t_start + G04_CONV_TIME_TILE;
    if (t_end > total_bytes) t_end = total_bytes;

    float s = scale[d];
    const float* wd = w + (size_t)d * 5;
    float w0 = wd[0], w1 = wd[1], w2 = wd[2], w3 = wd[3], w4 = wd[4];

    float x_r[8];
    int h_start = t_start - 4;
    if (h_start < 0) h_start = 0;
    int prev_seq = -2147483647;
    int same_run = 0;

    for (int t = h_start; t < t_start; ++t) {
        int cur_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
        if (cur_seq != prev_seq) {
            prev_seq = cur_seq;
            same_run = 1;
        } else {
            ++same_run;
        }
        x_r[t & 7] = x[(size_t)t * dim + d];
    }

    for (int t = t_start; t < t_end; ++t) {
        int cur_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
        if (cur_seq != prev_seq) {
            prev_seq = cur_seq;
            same_run = 1;
        } else {
            ++same_run;
        }
        float xv = x[(size_t)t * dim + d];
        x_r[t & 7] = xv;
        float sum = 0.0f;
        if (same_run > 4) sum += x_r[(t - 4) & 7] * w0;
        if (same_run > 3) sum += x_r[(t - 3) & 7] * w1;
        if (same_run > 2) sum += x_r[(t - 2) & 7] * w2;
        if (same_run > 1) sum += x_r[(t - 1) & 7] * w3;
        sum += xv * w4;
        out[(size_t)t * dim + d] = xv + s * sum;
    }
}

// Channel-coalesced 8-way time-chunked register-ring backward for ICE 1 conv5
static __global__ void k_g04_ice_seg_conv5_bwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ scale,
    const float* __restrict__ dy,
    const int32_t* __restrict__ seq_byte_offs,
    float* __restrict__ dx,
    float* __restrict__ dw_accum,
    float* __restrict__ dscale_accum,
    int n_seqs,
    int dim)
{
    int b = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    int tile = blockIdx.z;
    if (b >= n_seqs || d >= dim) return;

    int seq_st = seq_byte_offs[b];
    int seq_en = seq_byte_offs[b + 1];
    int seq_len = seq_en - seq_st;
    if (seq_len <= 0) return;

    int chunk = (seq_len + 7) / 8;
    int t_start = seq_st + tile * chunk;
    int t_end = t_start + chunk;
    if (t_end > seq_en) t_end = seq_en;
    if (t_start >= t_end) return;

    float s = scale[d];
    float w0 = w[d * 5 + 0];
    float w1 = w[d * 5 + 1];
    float w2 = w[d * 5 + 2];
    float w3 = w[d * 5 + 3];
    float w4 = w[d * 5 + 4];
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f, dw4 = 0.0f;
    float ds_acc = 0.0f;

    float x_r[8];
    float dy_r[8];
    int x_pre = t_start - 4;
    if (x_pre < seq_st) x_pre = seq_st;
    for (int t = x_pre; t < t_start; ++t) {
        x_r[t & 7] = x[(size_t)t * dim + d];
    }
    int dy_pre_end = t_start + 4;
    if (dy_pre_end > seq_en) dy_pre_end = seq_en;
    for (int t = t_start; t < dy_pre_end; ++t) {
        dy_r[t & 7] = dy[(size_t)t * dim + d];
    }

    for (int t = t_start; t < t_end; ++t) {
        float xv0 = x[(size_t)t * dim + d];
        x_r[t & 7] = xv0;
        if (t + 4 < seq_en) {
            dy_r[(t + 4) & 7] = dy[(size_t)(t + 4) * dim + d];
        }
        float dyv = dy_r[t & 7];
        float conv_raw = 0.0f;
        if (t - 4 >= seq_st) { float xv = x_r[(t - 4) & 7]; conv_raw += xv * w0; dw0 += s * dyv * xv; }
        if (t - 3 >= seq_st) { float xv = x_r[(t - 3) & 7]; conv_raw += xv * w1; dw1 += s * dyv * xv; }
        if (t - 2 >= seq_st) { float xv = x_r[(t - 2) & 7]; conv_raw += xv * w2; dw2 += s * dyv * xv; }
        if (t - 1 >= seq_st) { float xv = x_r[(t - 1) & 7]; conv_raw += xv * w3; dw3 += s * dyv * xv; }
        { conv_raw += xv0 * w4; dw4 += s * dyv * xv0; }
        ds_acc += dyv * conv_raw;

        float dxv = dyv + s * w4 * dyv;
        if (t + 1 < seq_en) dxv += s * w3 * dy_r[(t + 1) & 7];
        if (t + 2 < seq_en) dxv += s * w2 * dy_r[(t + 2) & 7];
        if (t + 3 < seq_en) dxv += s * w1 * dy_r[(t + 3) & 7];
        if (t + 4 < seq_en) dxv += s * w0 * dy_r[(t + 4) & 7];
        dx[(size_t)t * dim + d] = dxv;
    }

    atomicAdd(&dw_accum[d * 5 + 0], dw0);
    atomicAdd(&dw_accum[d * 5 + 1], dw1);
    atomicAdd(&dw_accum[d * 5 + 2], dw2);
    atomicAdd(&dw_accum[d * 5 + 3], dw3);
    atomicAdd(&dw_accum[d * 5 + 4], dw4);
    atomicAdd(&dscale_accum[d], ds_acc);
}

static __global__ void k_g04_ice_segment_pool_fwd_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ lens,
    float* __restrict__ dst,
    int n_segs,
    int dim)
{
    int seg = blockIdx.x;
    if (seg >= n_segs) return;
    int st = starts[seg];
    int ln = lens[seg];
    if (ln <= 0) {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            dst[(size_t)seg * dim + d] = 0.0f;
        }
        return;
    }
    float inv_ln = 1.0f / (float)ln;
    int last_row = st + ln - 1;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < ln; ++i) {
            acc += src[(size_t)(st + i) * dim + d];
        }
        float tail_v = src[(size_t)last_row * dim + d];
        dst[(size_t)seg * dim + d] = (2.0f / 3.0f) * (acc * inv_ln) + (1.0f / 3.0f) * tail_v;
    }
}

static __global__ void k_g04_ice_segment_pool_bwd_f32(
    const float* __restrict__ d_dst,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ lens,
    float* __restrict__ d_src,
    int n_segs,
    int dim)
{
    int seg = blockIdx.x;
    if (seg >= n_segs) return;
    int st = starts[seg];
    int ln = lens[seg];
    if (ln <= 0) return;
    float w_mean = (2.0f / 3.0f) / (float)ln;
    float w_tail = 1.0f / 3.0f;
    int last_row = st + ln - 1;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float g = d_dst[(size_t)seg * dim + d];
        for (int i = 0; i < ln; ++i) {
            int r = st + i;
            float coeff = (r == last_row) ? (w_mean + w_tail) : w_mean;
            d_src[(size_t)r * dim + d] += g * coeff;
        }
    }
}

static __global__ void k_g04_ice_word_pool2_gated_fwd_f32(
    const float* __restrict__ src,
    const float* __restrict__ b1_logits,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ lens,
    float* __restrict__ dst,
    int n_segs,
    int dim)
{
    int seg = blockIdx.x;
    if (seg >= n_segs) return;
    int st = starts[seg];
    int ln = lens[seg];
    float* dst_row = dst + (size_t)seg * (2 * dim);
    if (ln <= 0) {
        for (int d = threadIdx.x; d < 2 * dim; d += blockDim.x) {
            dst_row[d] = 0.0f;
        }
        return;
    }
    float inv_ln = 1.0f / (float)ln;
    int last_row = st + ln - 1;
    float gate = 1.0f + 0.25f * tanhf(b1_logits[last_row]);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < ln; ++i) {
            acc += src[(size_t)(st + i) * dim + d];
        }
        float tail_v = src[(size_t)last_row * dim + d];
        dst_row[d] = acc * inv_ln;
        dst_row[dim + d] = gate * tail_v;
    }
}

static __global__ void k_g04_ice_word_pool2_gated_bwd_f32(
    const float* __restrict__ d_dst,
    const float* __restrict__ src,
    const float* __restrict__ b1_logits,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ lens,
    float* __restrict__ d_src,
    float* __restrict__ d_b1_logits,
    int n_segs,
    int dim)
{
    __shared__ float smem_red[4];
    int seg = blockIdx.x;
    if (seg >= n_segs) return;
    int st = starts[seg];
    int ln = lens[seg];
    if (ln <= 0) return;
    float inv_ln = 1.0f / (float)ln;
    int last_row = st + ln - 1;
    float th = tanhf(b1_logits[last_row]);
    float gate = 1.0f + 0.25f * th;
    const float* dd_row = d_dst + (size_t)seg * (2 * dim);

    float dot_local = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float g_mean = dd_row[d] * inv_ln;
        float g_end = dd_row[dim + d];
        float tail_v = src[(size_t)last_row * dim + d];
        dot_local += g_end * tail_v;
        for (int i = 0; i < ln - 1; ++i) {
            d_src[(size_t)(st + i) * dim + d] += g_mean;
        }
        d_src[(size_t)last_row * dim + d] += g_mean + gate * g_end;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        dot_local += __shfl_xor_sync(0xffffffffu, dot_local, mask);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem_red[warp] = dot_local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total_dot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        d_b1_logits[last_row] += total_dot * 0.25f * (1.0f - th * th);
    }
}

static __global__ void k_g04_ice_phrase_slot_pack_gated_fwd_f32(
    const float* __restrict__ src,
    const float* __restrict__ b2_logits,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ lens,
    float* __restrict__ dst,
    int n_parents,
    int max_slots,
    int dim)
{
    int p = blockIdx.x;
    if (p >= n_parents) return;
    int st = starts[p];
    int ln = lens[p];
    if (ln > max_slots) ln = max_slots;
    if (ln <= 0) {
        for (int i = threadIdx.x; i < max_slots * dim; i += blockDim.x) {
            dst[(size_t)p * max_slots * dim + i] = 0.0f;
        }
        return;
    }
    float inv_sqrt_ln = rsqrtf((float)ln);
    int last_w = st + ln - 1;
    float end_gate = 1.0f + 0.25f * tanhf(b2_logits[last_w]);
    for (int s = 0; s < max_slots; ++s) {
        float* dst_slot = dst + ((size_t)p * max_slots + s) * dim;
        if (s < ln) {
            float mult = inv_sqrt_ln * ((s + 1 == ln) ? end_gate : 1.0f);
            const float* src_row = src + (size_t)(st + s) * dim;
            for (int d = threadIdx.x; d < dim; d += blockDim.x) {
                dst_slot[d] = mult * src_row[d];
            }
        } else {
            for (int d = threadIdx.x; d < dim; d += blockDim.x) {
                dst_slot[d] = 0.0f;
            }
        }
    }
}

static __global__ void k_g04_ice_phrase_slot_pack_gated_bwd_f32(
    const float* __restrict__ d_dst,
    const float* __restrict__ src,
    const float* __restrict__ b2_logits,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ lens,
    float* __restrict__ d_src,
    float* __restrict__ d_b2_logits,
    int n_parents,
    int max_slots,
    int dim)
{
    __shared__ float smem_red[4];
    int p = blockIdx.x;
    if (p >= n_parents) return;
    int st = starts[p];
    int ln = lens[p];
    if (ln > max_slots) ln = max_slots;
    if (ln <= 0) return;
    float inv_sqrt_ln = rsqrtf((float)ln);
    int last_w = st + ln - 1;
    float th = tanhf(b2_logits[last_w]);
    float end_gate = 1.0f + 0.25f * th;

    float dot_local = 0.0f;
    for (int s = 0; s < ln; ++s) {
        const float* dd_slot = d_dst + ((size_t)p * max_slots + s) * dim;
        float* ds_row = d_src + (size_t)(st + s) * dim;
        if (s + 1 < ln) {
            for (int d = threadIdx.x; d < dim; d += blockDim.x) {
                ds_row[d] += inv_sqrt_ln * dd_slot[d];
            }
        } else {
            float mult = inv_sqrt_ln * end_gate;
            const float* src_last = src + (size_t)last_w * dim;
            for (int d = threadIdx.x; d < dim; d += blockDim.x) {
                float g = dd_slot[d];
                ds_row[d] += mult * g;
                dot_local += g * (inv_sqrt_ln * src_last[d]);
            }
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        dot_local += __shfl_xor_sync(0xffffffffu, dot_local, mask);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem_red[warp] = dot_local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total_dot = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3];
        d_b2_logits[last_w] += total_dot * 0.25f * (1.0f - th * th);
    }
}

static __global__ void k_g04_deice_slot_unpack_fwd_f32(
    const float* __restrict__ parent_slots,
    const int32_t* __restrict__ child_starts,
    const int32_t* __restrict__ child_lens,
    float* __restrict__ children_out,
    int n_parents,
    int max_slots,
    int child_dim)
{
    int p = blockIdx.x;
    if (p >= n_parents) return;
    int st = child_starts[p];
    int ln = child_lens[p];
    if (ln > max_slots) ln = max_slots;
    for (int s = 0; s < ln; ++s) {
        const float* src_row = parent_slots + ((size_t)p * max_slots + s) * child_dim;
        float* dst_row = children_out + ((size_t)(st + s)) * child_dim;
        for (int d = threadIdx.x; d < child_dim; d += blockDim.x) {
            dst_row[d] = src_row[d];
        }
    }
}

static __global__ void k_g04_deice_slot_unpack_bwd_f32(
    const float* __restrict__ d_children,
    const int32_t* __restrict__ child_starts,
    const int32_t* __restrict__ child_lens,
    float* __restrict__ d_parent_slots,
    int n_parents,
    int max_slots,
    int child_dim)
{
    int p = blockIdx.x;
    if (p >= n_parents) return;
    int st = child_starts[p];
    int ln = child_lens[p];
    if (ln > max_slots) ln = max_slots;
    for (int s = 0; s < max_slots; ++s) {
        float* dst_row = d_parent_slots + ((size_t)p * max_slots + s) * child_dim;
        if (s < ln) {
            const float* src_row = d_children + ((size_t)(st + s)) * child_dim;
            for (int d = threadIdx.x; d < child_dim; d += blockDim.x) {
                dst_row[d] = src_row[d];
            }
        } else {
            for (int d = threadIdx.x; d < child_dim; d += blockDim.x) {
                dst_row[d] = 0.0f;
            }
        }
    }
}

// Read-only Whiteboard cheat-sheet lookup `mem_out[r, h] = S_{seq_id[r], h} @ normalize(q[r, h])`.
static __global__ void k_g04_deice_wb_readout_fwd_f32(
    const float* __restrict__ s_bank,
    const float* __restrict__ q,
    const int32_t* __restrict__ row_seq_ids,
    float* __restrict__ mem_out,
    int rows,
    int n_heads,
    int head_dim)
{
    int r = blockIdx.x;
    int h = blockIdx.y;
    if (r >= rows || h >= n_heads) return;

    extern __shared__ float smem[];
    float* q_norm = smem;

    const float* q_rh = q + ((size_t)r * n_heads + h) * head_dim;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = q_rh[d];
        sq += v * v;
    }
    sq = block_bcast_sum(sq);
    float inv_norm = rsqrtf(sq + 1e-6f);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float qv = __bfloat162float(__float2bfloat16_rn(q_rh[d] * inv_norm));
        q_norm[d] = qv;
    }
    __syncthreads();

    int seq_id = (row_seq_ids != nullptr) ? row_seq_ids[r] : 0;
    const float* s_h = s_bank + ((size_t)seq_id * n_heads + h) * head_dim * head_dim;
    float* out_rh = mem_out + ((size_t)r * n_heads + h) * head_dim;
    for (int v_idx = threadIdx.x; v_idx < head_dim; v_idx += blockDim.x) {
        const float* s_row = s_h + (size_t)v_idx * head_dim;
        float acc = 0.0f;
        for (int k_idx = 0; k_idx < head_dim; ++k_idx) {
            acc += s_row[k_idx] * q_norm[k_idx];
        }
        out_rh[v_idx] = acc;
    }
}

static __global__ void k_g04_deice_wb_readout_bwd_f32(
    const float* __restrict__ s_bank,
    const float* __restrict__ q,
    const float* __restrict__ d_mem,
    const int32_t* __restrict__ row_seq_ids,
    float* __restrict__ d_q,
    int rows,
    int n_heads,
    int head_dim)
{
    int r = blockIdx.x;
    int h = blockIdx.y;
    if (r >= rows || h >= n_heads) return;

    extern __shared__ float smem[];
    float* q_hat = smem;
    float* dq_hat = smem + head_dim;

    int seq_id = (row_seq_ids != nullptr) ? row_seq_ids[r] : 0;
    const float* q_rh = q + ((size_t)r * n_heads + h) * head_dim;
    const float* dm_rh = d_mem + ((size_t)r * n_heads + h) * head_dim;
    const float* s_h = s_bank + ((size_t)seq_id * n_heads + h) * head_dim * head_dim;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = q_rh[d];
        sq += v * v;
    }
    sq = block_bcast_sum(sq);
    float inv_norm = rsqrtf(sq + 1e-6f);
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_hat[d] = q_rh[d] * inv_norm;
    }
    __syncthreads();

    float dot_q_dq = 0.0f;
    for (int k_idx = threadIdx.x; k_idx < head_dim; k_idx += blockDim.x) {
        float acc = 0.0f;
        for (int v_idx = 0; v_idx < head_dim; ++v_idx) {
            acc += s_h[(size_t)v_idx * head_dim + k_idx] * dm_rh[v_idx];
        }
        dq_hat[k_idx] = acc;
        dot_q_dq += acc * q_hat[k_idx];
    }
    dot_q_dq = block_bcast_sum(dot_q_dq);

    float* dq_rh = d_q + ((size_t)r * n_heads + h) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dq_rh[d] = inv_norm * (dq_hat[d] - q_hat[d] * dot_q_dq);
    }
}

static __global__ void k_g04_deice_bidir_conv_seg_bf16_fwd(
    const float* __restrict__ x,
    const float* __restrict__ dw_kernel, // [2*radius + 1, dim]
    const int32_t* __restrict__ byte_seq_ids,
    float* __restrict__ y,
    int n_bytes,
    int dim,
    int radius)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_bytes * dim;
    if (idx >= total) return;
    int t = idx / dim;
    int d = idx % dim;
    int my_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
    float acc = 0.0f;
    for (int off = -radius; off <= radius; ++off) {
        int tn = t + off;
        if (tn >= 0 && tn < n_bytes) {
            int tn_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[tn] : 0;
            if (tn_seq == my_seq) {
                float xv = __bfloat162float(__float2bfloat16_rn(x[(size_t)tn * dim + d]));
                float wv = __bfloat162float(__float2bfloat16_rn(dw_kernel[(size_t)(off + radius) * dim + d]));
                acc += xv * wv;
            }
        }
    }
    y[idx] = acc;
}

// Zero-atomic input gradient dx for bidirectional Micro-Refine depthwise conv
static __global__ void k_g04_deice_bidir_conv_seg_bf16_bwd_dx(
    const float* __restrict__ dw_kernel,
    const float* __restrict__ dy,
    const int32_t* __restrict__ byte_seq_ids,
    float* __restrict__ dx,
    int n_bytes,
    int dim,
    int radius)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_bytes * dim;
    if (idx >= total) return;
    int t = idx / dim;
    int d = idx % dim;
    int my_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
    float acc_dx = 0.0f;
    for (int off = -radius; off <= radius; ++off) {
        int tp = t - off;
        if (tp >= 0 && tp < n_bytes) {
            int tp_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[tp] : 0;
            if (tp_seq == my_seq) {
                float gy = dy[(size_t)tp * dim + d];
                float wv = __bfloat162float(__float2bfloat16_rn(dw_kernel[(size_t)(off + radius) * dim + d]));
                acc_dx += gy * wv;
            }
        }
    }
    dx[idx] = acc_dx;
}

// Zero-contention block-reduced weight gradient d_dw_kernel[k_tap, d] (`grid = dim3(2*radius+1, dim), block = 256`)
static __global__ void k_g04_deice_bidir_conv_seg_bf16_bwd_dw(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    const int32_t* __restrict__ byte_seq_ids,
    float* __restrict__ d_dw_kernel,
    int n_bytes,
    int dim,
    int radius)
{
    int k_tap = blockIdx.x;
    int d = blockIdx.y;
    int off = k_tap - radius;
    float part = 0.0f;
    for (int t = threadIdx.x; t < n_bytes; t += blockDim.x) {
        int tn = t + off;
        if (tn >= 0 && tn < n_bytes) {
            int same = (byte_seq_ids == nullptr) || (byte_seq_ids[tn] == byte_seq_ids[t]);
            if (same) {
                float xv = __bfloat162float(__float2bfloat16_rn(x[(size_t)tn * dim + d]));
                part += dy[(size_t)t * dim + d] * xv;
            }
        }
    }
    float tot = block_reduce_sum(part);
    if (threadIdx.x == 0) {
        d_dw_kernel[(size_t)k_tap * dim + d] += tot;
    }
}

// Channel-coalesced (`d` along `threadIdx.x`) register-ring L2 Micro-Refine causal conv (`k_taps <= 32`)
static __global__ void k_g04_deice_causal_conv_seg_bf16_tiled_fwd(
    const float* __restrict__ x,
    const float* __restrict__ dw_kernel,
    const int32_t* __restrict__ byte_seq_ids,
    float* __restrict__ y,
    int n_bytes,
    int dim,
    int k_taps)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t_start = blockIdx.y * G04_CONV_TIME_TILE;
    if (d >= dim || t_start >= n_bytes) return;
    int t_end = t_start + G04_CONV_TIME_TILE;
    if (t_end > n_bytes) t_end = n_bytes;

    float w_lag[32];
    for (int lag = 0; lag < k_taps; ++lag) {
        w_lag[lag] = __bfloat162float(__float2bfloat16_rn(
            dw_kernel[(size_t)(k_taps - 1 - lag) * dim + d]));
    }

    float x_ring[32];
    int h_start = t_start - (k_taps - 1);
    if (h_start < 0) h_start = 0;
    int prev_seq = -2147483647;
    int same_run = 0;

    for (int t = h_start; t < t_start; ++t) {
        int cur_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
        if (cur_seq != prev_seq) {
            prev_seq = cur_seq;
            same_run = 1;
        } else {
            ++same_run;
        }
        x_ring[t & 31] = __bfloat162float(__float2bfloat16_rn(x[(size_t)t * dim + d]));
    }

    for (int t = t_start; t < t_end; ++t) {
        int cur_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
        if (cur_seq != prev_seq) {
            prev_seq = cur_seq;
            same_run = 1;
        } else {
            ++same_run;
        }
        float xv = __bfloat162float(__float2bfloat16_rn(x[(size_t)t * dim + d]));
        x_ring[t & 31] = xv;
        int lim = (same_run < k_taps) ? same_run : k_taps;
        float acc = xv * w_lag[0];
        for (int lag = 1; lag < lim; ++lag) {
            acc += x_ring[(t - lag) & 31] * w_lag[lag];
        }
        y[(size_t)t * dim + d] = acc;
    }
}

static __global__ void k_g04_deice_causal_conv_seg_bf16_tiled_bwd_dx(
    const float* __restrict__ dw_kernel,
    const float* __restrict__ dy,
    const int32_t* __restrict__ byte_seq_ids,
    float* __restrict__ dx,
    int n_bytes,
    int dim,
    int k_taps)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t_start = blockIdx.y * G04_CONV_TIME_TILE;
    if (d >= dim || t_start >= n_bytes) return;
    int t_end = t_start + G04_CONV_TIME_TILE;
    if (t_end > n_bytes) t_end = n_bytes;

    float w_lag[32];
    for (int lag = 0; lag < k_taps; ++lag) {
        w_lag[lag] = __bfloat162float(__float2bfloat16_rn(
            dw_kernel[(size_t)(k_taps - 1 - lag) * dim + d]));
    }

    float dy_ring[32];
    int h_end = t_end + (k_taps - 1);
    if (h_end > n_bytes) h_end = n_bytes;
    int next_seq = -2147483647;
    int same_run = 0;

    for (int t = h_end - 1; t >= t_end; --t) {
        int cur_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
        if (cur_seq != next_seq) {
            next_seq = cur_seq;
            same_run = 1;
        } else {
            ++same_run;
        }
        dy_ring[t & 31] = dy[(size_t)t * dim + d];
    }

    for (int t = t_end - 1; t >= t_start; --t) {
        int cur_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
        if (cur_seq != next_seq) {
            next_seq = cur_seq;
            same_run = 1;
        } else {
            ++same_run;
        }
        float gy = dy[(size_t)t * dim + d];
        dy_ring[t & 31] = gy;
        int lim = (same_run < k_taps) ? same_run : k_taps;
        float acc_dx = gy * w_lag[0];
        for (int lag = 1; lag < lim; ++lag) {
            acc_dx += dy_ring[(t + lag) & 31] * w_lag[lag];
        }
        dx[(size_t)t * dim + d] = acc_dx;
    }
}

static __global__ void k_g04_deice_causal_conv_seg_bf16_tiled_bwd_dw(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    const int32_t* __restrict__ byte_seq_ids,
    float* __restrict__ d_dw_kernel,
    int n_bytes,
    int dim,
    int k_taps)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t_start = blockIdx.y * G04_CONV_TIME_TILE;
    if (d >= dim || t_start >= n_bytes) return;
    int t_end = t_start + G04_CONV_TIME_TILE;
    if (t_end > n_bytes) t_end = n_bytes;

    float dw_acc[32];
    for (int lag = 0; lag < k_taps; ++lag) dw_acc[lag] = 0.0f;

    float x_ring[32];
    int h_start = t_start - (k_taps - 1);
    if (h_start < 0) h_start = 0;
    int prev_seq = -2147483647;
    int same_run = 0;

    for (int t = h_start; t < t_start; ++t) {
        int cur_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
        if (cur_seq != prev_seq) {
            prev_seq = cur_seq;
            same_run = 1;
        } else {
            ++same_run;
        }
        x_ring[t & 31] = __bfloat162float(__float2bfloat16_rn(x[(size_t)t * dim + d]));
    }

    for (int t = t_start; t < t_end; ++t) {
        int cur_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
        if (cur_seq != prev_seq) {
            prev_seq = cur_seq;
            same_run = 1;
        } else {
            ++same_run;
        }
        float xv = __bfloat162float(__float2bfloat16_rn(x[(size_t)t * dim + d]));
        x_ring[t & 31] = xv;
        float gy = dy[(size_t)t * dim + d];
        int lim = (same_run < k_taps) ? same_run : k_taps;
        for (int lag = 0; lag < lim; ++lag) {
            dw_acc[lag] += gy * x_ring[(t - lag) & 31];
        }
    }

    for (int lag = 0; lag < k_taps; ++lag) {
        int k_tap = (k_taps - 1) - lag;
        if (dw_acc[lag] != 0.0f) {
            atomicAdd(&d_dw_kernel[(size_t)k_tap * dim + d], dw_acc[lag]);
        }
    }
}

static __global__ void k_g04_deice_shift_pred_y_fwd_f32(
    const float* __restrict__ committed_y,
    const float* __restrict__ bos_y,
    const int32_t* __restrict__ seq_phrase_offs,
    float* __restrict__ pred_y,
    int n_seqs,
    int d3)
{
    int b = blockIdx.y;
    if (b >= n_seqs) return;
    int p_st = seq_phrase_offs[b];
    int p_en = seq_phrase_offs[b + 1];
    if (p_en <= p_st) return;

    for (int p = p_st + blockIdx.x; p < p_en; p += gridDim.x) {
        const float* src = (p == p_st) ? bos_y : (committed_y + (size_t)(p - 1) * d3);
        float* dst = pred_y + (size_t)p * d3;
        for (int d = threadIdx.x; d < d3; d += blockDim.x) {
            dst[d] = src[d];
        }
    }
}

static __global__ void k_g04_deice_unshift_pred_y_bwd_f32(
    const float* __restrict__ d_pred_y,
    const int32_t* __restrict__ seq_phrase_offs,
    float* __restrict__ d_committed,
    float* __restrict__ g_bos_y_accum,
    int n_seqs,
    int d3)
{
    int b = blockIdx.y;
    if (b >= n_seqs) return;
    int p_st = seq_phrase_offs[b];
    int p_en = seq_phrase_offs[b + 1];
    if (p_en <= p_st) return;

    if (blockIdx.x == 0) {
        const float* dp0 = d_pred_y + (size_t)p_st * d3;
        float* dlast = d_committed + (size_t)(p_en - 1) * d3;
        for (int d = threadIdx.x; d < d3; d += blockDim.x) {
            atomicAdd(&g_bos_y_accum[d], dp0[d]);
            dlast[d] = 0.0f;
        }
    }
    for (int p = p_st + blockIdx.x; p < p_en - 1; p += gridDim.x) {
        const float* src = d_pred_y + (size_t)(p + 1) * d3;
        float* dst = d_committed + (size_t)p * d3;
        for (int d = threadIdx.x; d < d3; d += blockDim.x) {
            dst[d] = src[d];
        }
    }
}

// Strictly causal L2 Micro-Refine depthwise conv (`k_taps = 2*radius + 1`, taps `lag = 0..k_taps-1` at `tn = t - lag`)
static __global__ void k_g04_deice_causal_conv_seg_bf16_fwd(
    const float* __restrict__ x,
    const float* __restrict__ dw_kernel, // [k_taps, dim], tap `k_taps - 1 - lag` weights `x[t - lag]`
    const int32_t* __restrict__ byte_seq_ids,
    float* __restrict__ y,
    int n_bytes,
    int dim,
    int k_taps)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_bytes * dim;
    if (idx >= total) return;
    int t = idx / dim;
    int d = idx % dim;
    int my_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
    float acc = 0.0f;
    for (int lag = 0; lag < k_taps; ++lag) {
        int tn = t - lag;
        if (tn < 0) break;
        int tn_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[tn] : 0;
        if (tn_seq != my_seq) break;
        float xv = __bfloat162float(__float2bfloat16_rn(x[(size_t)tn * dim + d]));
        float wv = __bfloat162float(__float2bfloat16_rn(dw_kernel[(size_t)(k_taps - 1 - lag) * dim + d]));
        acc += xv * wv;
    }
    y[idx] = acc;
}

static __global__ void k_g04_deice_causal_conv_seg_bf16_bwd_dx(
    const float* __restrict__ dw_kernel,
    const float* __restrict__ dy,
    const int32_t* __restrict__ byte_seq_ids,
    float* __restrict__ dx,
    int n_bytes,
    int dim,
    int k_taps)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_bytes * dim;
    if (idx >= total) return;
    int t = idx / dim;
    int d = idx % dim;
    int my_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[t] : 0;
    float acc_dx = 0.0f;
    for (int lag = 0; lag < k_taps; ++lag) {
        int tp = t + lag;
        if (tp >= n_bytes) break;
        int tp_seq = (byte_seq_ids != nullptr) ? byte_seq_ids[tp] : 0;
        if (tp_seq != my_seq) break;
        float gy = dy[(size_t)tp * dim + d];
        float wv = __bfloat162float(__float2bfloat16_rn(dw_kernel[(size_t)(k_taps - 1 - lag) * dim + d]));
        acc_dx += gy * wv;
    }
    dx[idx] = acc_dx;
}

static __global__ void k_g04_deice_causal_conv_seg_bf16_bwd_dw(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    const int32_t* __restrict__ byte_seq_ids,
    float* __restrict__ d_dw_kernel,
    int n_bytes,
    int dim,
    int k_taps)
{
    int k_tap = blockIdx.x;
    int d = blockIdx.y;
    int lag = (k_taps - 1) - k_tap;
    float part = 0.0f;
    for (int t = threadIdx.x; t < n_bytes; t += blockDim.x) {
        int tn = t - lag;
        if (tn >= 0) {
            int same = (byte_seq_ids == nullptr) || (byte_seq_ids[tn] == byte_seq_ids[t]);
            if (same) {
                float xv = __bfloat162float(__float2bfloat16_rn(x[(size_t)tn * dim + d]));
                part += dy[(size_t)t * dim + d] * xv;
            }
        }
    }
    float tot = block_reduce_sum(part);
    if (threadIdx.x == 0) {
        d_dw_kernel[(size_t)k_tap * dim + d] += tot;
    }
}

extern "C" {

int g04_ice_deice_tu_ready(void) {
    return 1;
}

void g04_ice_seg_conv5_fwd_f32(
    const float* x,
    const float* w,
    const float* scale,
    const int32_t* byte_seq_ids_dev,
    float* out,
    int total_bytes,
    int dim)
{
    if (total_bytes <= 0 || dim <= 0) return;
    dim3 grid((dim + 127) / 128, (total_bytes + G04_CONV_TIME_TILE - 1) / G04_CONV_TIME_TILE);
    k_g04_ice_seg_conv5_fwd_f32<<<grid, 128>>>(
        x, w, scale, byte_seq_ids_dev, out, total_bytes, dim);
}

void g04_ice_seg_conv5_bwd_f32(
    const float* x,
    const float* w,
    const float* scale,
    const float* dy,
    const int32_t* seq_byte_offs_dev,
    float* dx,
    float* dw_accum,
    float* dscale_accum,
    int n_seqs,
    int dim)
{
    if (n_seqs <= 0 || dim <= 0) return;
    dim3 grid(n_seqs, (dim + 127) / 128, 8);
    k_g04_ice_seg_conv5_bwd_f32<<<grid, 128>>>(
        x, w, scale, dy, seq_byte_offs_dev, dx, dw_accum, dscale_accum, n_seqs, dim);
}

void g04_ice_segment_pool_dev_fwd_f32(
    const float* src,
    const int32_t* starts_dev,
    const int32_t* lens_dev,
    float* dst,
    int n_segs,
    int dim)
{
    if (n_segs <= 0 || dim <= 0) return;
    int threads = (dim < 256) ? ((dim + 31) & ~31) : 256;
    if (threads < 32) threads = 32;
    k_g04_ice_segment_pool_fwd_f32<<<n_segs, threads>>>(src, starts_dev, lens_dev, dst, n_segs, dim);
}

void g04_ice_segment_pool_dev_bwd_f32(
    const float* d_dst,
    const int32_t* starts_dev,
    const int32_t* lens_dev,
    float* d_src_accum,
    int n_segs,
    int dim)
{
    if (n_segs <= 0 || dim <= 0) return;
    int threads = (dim < 256) ? ((dim + 31) & ~31) : 256;
    if (threads < 32) threads = 32;
    k_g04_ice_segment_pool_bwd_f32<<<n_segs, threads>>>(
        d_dst, starts_dev, lens_dev, d_src_accum, n_segs, dim);
}

void g04_ice_segment_pool_fwd_f32(
    const float* src,
    const int32_t* starts_host,
    const int32_t* lens_host,
    float* dst,
    int n_segs,
    int dim)
{
    if (n_segs <= 0 || dim <= 0) return;
    size_t idx_bytes = (size_t)n_segs * sizeof(int32_t);
    int32_t* d_starts = static_cast<int32_t*>(pool_alloc(idx_bytes));
    int32_t* d_lens = static_cast<int32_t*>(pool_alloc(idx_bytes));
    cudaMemcpy(d_starts, starts_host, idx_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lens, lens_host, idx_bytes, cudaMemcpyHostToDevice);
    g04_ice_segment_pool_dev_fwd_f32(src, d_starts, d_lens, dst, n_segs, dim);
    pool_free(d_starts);
    pool_free(d_lens);
}

void g04_ice_segment_pool_bwd_f32(
    const float* d_dst,
    const int32_t* starts_host,
    const int32_t* lens_host,
    float* d_src_accum,
    int n_segs,
    int dim)
{
    if (n_segs <= 0 || dim <= 0) return;
    size_t idx_bytes = (size_t)n_segs * sizeof(int32_t);
    int32_t* d_starts = static_cast<int32_t*>(pool_alloc(idx_bytes));
    int32_t* d_lens = static_cast<int32_t*>(pool_alloc(idx_bytes));
    cudaMemcpy(d_starts, starts_host, idx_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lens, lens_host, idx_bytes, cudaMemcpyHostToDevice);
    g04_ice_segment_pool_dev_bwd_f32(d_dst, d_starts, d_lens, d_src_accum, n_segs, dim);
    pool_free(d_starts);
    pool_free(d_lens);
}

void g04_ice_word_pool2_gated_dev_fwd_f32(
    const float* src,
    const float* b1_logits,
    const int32_t* starts_dev,
    const int32_t* lens_dev,
    float* dst,
    int n_segs,
    int dim)
{
    if (n_segs <= 0 || dim <= 0) return;
    k_g04_ice_word_pool2_gated_fwd_f32<<<n_segs, 128>>>(
        src, b1_logits, starts_dev, lens_dev, dst, n_segs, dim);
}

void g04_ice_word_pool2_gated_dev_bwd_f32(
    const float* d_dst,
    const float* src,
    const float* b1_logits,
    const int32_t* starts_dev,
    const int32_t* lens_dev,
    float* d_src_accum,
    float* d_b1_logits_accum,
    int n_segs,
    int dim)
{
    if (n_segs <= 0 || dim <= 0) return;
    k_g04_ice_word_pool2_gated_bwd_f32<<<n_segs, 128>>>(
        d_dst, src, b1_logits, starts_dev, lens_dev, d_src_accum, d_b1_logits_accum, n_segs, dim);
}

void g04_ice_phrase_slot_pack_gated_dev_fwd_f32(
    const float* src,
    const float* b2_logits,
    const int32_t* starts_dev,
    const int32_t* lens_dev,
    float* dst,
    int n_parents,
    int max_slots,
    int dim)
{
    if (n_parents <= 0 || max_slots <= 0 || dim <= 0) return;
    k_g04_ice_phrase_slot_pack_gated_fwd_f32<<<n_parents, 128>>>(
        src, b2_logits, starts_dev, lens_dev, dst, n_parents, max_slots, dim);
}

void g04_ice_phrase_slot_pack_gated_dev_bwd_f32(
    const float* d_dst,
    const float* src,
    const float* b2_logits,
    const int32_t* starts_dev,
    const int32_t* lens_dev,
    float* d_src_accum,
    float* d_b2_logits_accum,
    int n_parents,
    int max_slots,
    int dim)
{
    if (n_parents <= 0 || max_slots <= 0 || dim <= 0) return;
    k_g04_ice_phrase_slot_pack_gated_bwd_f32<<<n_parents, 128>>>(
        d_dst, src, b2_logits, starts_dev, lens_dev, d_src_accum, d_b2_logits_accum, n_parents, max_slots, dim);
}

void g04_deice_slot_unpack_dev_fwd_f32(
    const float* parent_slots,
    const int32_t* starts_dev,
    const int32_t* lens_dev,
    float* children_out,
    int n_parents,
    int max_slots,
    int child_dim)
{
    if (n_parents <= 0 || child_dim <= 0) return;
    k_g04_deice_slot_unpack_fwd_f32<<<n_parents, 128>>>(
        parent_slots, starts_dev, lens_dev, children_out, n_parents, max_slots, child_dim);
}

void g04_deice_slot_unpack_dev_bwd_f32(
    const float* d_children,
    const int32_t* starts_dev,
    const int32_t* lens_dev,
    float* d_parent_slots,
    int n_parents,
    int max_slots,
    int child_dim)
{
    if (n_parents <= 0 || child_dim <= 0) return;
    k_g04_deice_slot_unpack_bwd_f32<<<n_parents, 128>>>(
        d_children, starts_dev, lens_dev, d_parent_slots, n_parents, max_slots, child_dim);
}

void g04_deice_slot_unpack_fwd_f32(
    const float* parent_slots,
    const int32_t* starts_host,
    const int32_t* lens_host,
    float* children_out,
    int n_parents,
    int max_slots,
    int child_dim)
{
    if (n_parents <= 0 || child_dim <= 0) return;
    size_t idx_bytes = (size_t)n_parents * sizeof(int32_t);
    int32_t* d_starts = static_cast<int32_t*>(pool_alloc(idx_bytes));
    int32_t* d_lens = static_cast<int32_t*>(pool_alloc(idx_bytes));
    cudaMemcpy(d_starts, starts_host, idx_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lens, lens_host, idx_bytes, cudaMemcpyHostToDevice);
    g04_deice_slot_unpack_dev_fwd_f32(
        parent_slots, d_starts, d_lens, children_out, n_parents, max_slots, child_dim);
    pool_free(d_starts);
    pool_free(d_lens);
}

void g04_deice_slot_unpack_bwd_f32(
    const float* d_children,
    const int32_t* starts_host,
    const int32_t* lens_host,
    float* d_parent_slots,
    int n_parents,
    int max_slots,
    int child_dim)
{
    if (n_parents <= 0 || child_dim <= 0) return;
    size_t idx_bytes = (size_t)n_parents * sizeof(int32_t);
    int32_t* d_starts = static_cast<int32_t*>(pool_alloc(idx_bytes));
    int32_t* d_lens = static_cast<int32_t*>(pool_alloc(idx_bytes));
    cudaMemcpy(d_starts, starts_host, idx_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lens, lens_host, idx_bytes, cudaMemcpyHostToDevice);
    g04_deice_slot_unpack_dev_bwd_f32(
        d_children, d_starts, d_lens, d_parent_slots, n_parents, max_slots, child_dim);
    pool_free(d_starts);
    pool_free(d_lens);
}

void g04_deice_wb_batched_readout_fwd_f32(
    const float* s_bank,
    const float* q,
    const int32_t* row_seq_ids_dev,
    float* mem_out,
    int rows,
    int n_heads,
    int head_dim)
{
    if (rows <= 0 || n_heads <= 0 || head_dim <= 0) return;
    dim3 grid(rows, n_heads);
    int threads = (head_dim <= 32) ? 32 : 64;
    size_t smem = (size_t)head_dim * sizeof(float);
    k_g04_deice_wb_readout_fwd_f32<<<grid, threads, smem>>>(
        s_bank, q, row_seq_ids_dev, mem_out, rows, n_heads, head_dim);
}

void g04_deice_wb_batched_readout_bwd_f32(
    const float* s_bank,
    const float* q,
    const float* d_mem,
    const int32_t* row_seq_ids_dev,
    float* d_q,
    int rows,
    int n_heads,
    int head_dim)
{
    if (rows <= 0 || n_heads <= 0 || head_dim <= 0) return;
    dim3 grid(rows, n_heads);
    int threads = (head_dim <= 32) ? 32 : 64;
    size_t smem = (size_t)(2 * head_dim) * sizeof(float);
    k_g04_deice_wb_readout_bwd_f32<<<grid, threads, smem>>>(
        s_bank, q, d_mem, row_seq_ids_dev, d_q, rows, n_heads, head_dim);
}

void g04_deice_wb_readout_fwd_f32(
    const float* s_bank,
    const float* q,
    float* mem_out,
    int rows,
    int n_heads,
    int head_dim)
{
    g04_deice_wb_batched_readout_fwd_f32(s_bank, q, nullptr, mem_out, rows, n_heads, head_dim);
}

void g04_deice_wb_readout_bwd_f32(
    const float* s_bank,
    const float* q,
    const float* d_mem,
    float* d_q,
    int rows,
    int n_heads,
    int head_dim)
{
    g04_deice_wb_batched_readout_bwd_f32(s_bank, q, d_mem, nullptr, d_q, rows, n_heads, head_dim);
}

void g04_deice_bidir_conv_seg_bf16_fwd(
    const float* x,
    const float* dw_kernel,
    const int32_t* byte_seq_ids_dev,
    float* y,
    int n_bytes,
    int dim,
    int radius)
{
    int total = n_bytes * dim;
    if (total <= 0) return;
    int blocks = (total + 255) / 256;
    k_g04_deice_bidir_conv_seg_bf16_fwd<<<blocks, 256>>>(
        x, dw_kernel, byte_seq_ids_dev, y, n_bytes, dim, radius);
}

void g04_deice_bidir_conv_seg_bf16_bwd(
    const float* x,
    const float* dw_kernel,
    const float* dy,
    const int32_t* byte_seq_ids_dev,
    float* dx,
    float* d_dw_kernel,
    int n_bytes,
    int dim,
    int radius)
{
    int total = n_bytes * dim;
    if (total <= 0) return;
    int blocks = (total + 255) / 256;
    k_g04_deice_bidir_conv_seg_bf16_bwd_dx<<<blocks, 256>>>(
        dw_kernel, dy, byte_seq_ids_dev, dx, n_bytes, dim, radius);
    dim3 dw_grid(2 * radius + 1, dim);
    k_g04_deice_bidir_conv_seg_bf16_bwd_dw<<<dw_grid, 256>>>(
        x, dy, byte_seq_ids_dev, d_dw_kernel, n_bytes, dim, radius);
}

void g04_deice_bidir_conv_bf16_fwd(
    const float* x,
    const float* dw_kernel,
    float* y,
    int n_bytes,
    int dim,
    int radius)
{
    g04_deice_bidir_conv_seg_bf16_fwd(x, dw_kernel, nullptr, y, n_bytes, dim, radius);
}

void g04_deice_bidir_conv_bf16_bwd(
    const float* x,
    const float* dw_kernel,
    const float* dy,
    float* dx,
    float* d_dw_kernel,
    int n_bytes,
    int dim,
    int radius)
{
    g04_deice_bidir_conv_seg_bf16_bwd(x, dw_kernel, dy, nullptr, dx, d_dw_kernel, n_bytes, dim, radius);
}

void g04_deice_causal_conv_seg_bf16_fwd(
    const float* x,
    const float* dw_kernel,
    const int32_t* byte_seq_ids_dev,
    float* y,
    int n_bytes,
    int dim,
    int k_taps)
{
    int total = n_bytes * dim;
    if (total <= 0 || k_taps <= 0) return;
    if (k_taps <= 32) {
        dim3 grid((dim + 127) / 128, (n_bytes + G04_CONV_TIME_TILE - 1) / G04_CONV_TIME_TILE);
        k_g04_deice_causal_conv_seg_bf16_tiled_fwd<<<grid, 128>>>(
            x, dw_kernel, byte_seq_ids_dev, y, n_bytes, dim, k_taps);
        return;
    }
    int blocks = (total + 255) / 256;
    k_g04_deice_causal_conv_seg_bf16_fwd<<<blocks, 256>>>(
        x, dw_kernel, byte_seq_ids_dev, y, n_bytes, dim, k_taps);
}

void g04_deice_causal_conv_seg_bf16_bwd(
    const float* x,
    const float* dw_kernel,
    const float* dy,
    const int32_t* byte_seq_ids_dev,
    float* dx,
    float* d_dw_kernel,
    int n_bytes,
    int dim,
    int k_taps)
{
    int total = n_bytes * dim;
    if (total <= 0 || k_taps <= 0) return;
    if (k_taps <= 32) {
        dim3 grid((dim + 127) / 128, (n_bytes + G04_CONV_TIME_TILE - 1) / G04_CONV_TIME_TILE);
        k_g04_deice_causal_conv_seg_bf16_tiled_bwd_dx<<<grid, 128>>>(
            dw_kernel, dy, byte_seq_ids_dev, dx, n_bytes, dim, k_taps);
        k_g04_deice_causal_conv_seg_bf16_tiled_bwd_dw<<<grid, 128>>>(
            x, dy, byte_seq_ids_dev, d_dw_kernel, n_bytes, dim, k_taps);
        return;
    }
    int blocks = (total + 255) / 256;
    k_g04_deice_causal_conv_seg_bf16_bwd_dx<<<blocks, 256>>>(
        dw_kernel, dy, byte_seq_ids_dev, dx, n_bytes, dim, k_taps);
    dim3 dw_grid(k_taps, dim);
    k_g04_deice_causal_conv_seg_bf16_bwd_dw<<<dw_grid, 256>>>(
        x, dy, byte_seq_ids_dev, d_dw_kernel, n_bytes, dim, k_taps);
}

void g04_deice_shift_pred_y_fwd_f32(
    const float* committed_y,
    const float* bos_y,
    const int32_t* seq_phrase_offs_dev,
    float* pred_y_out,
    int n_seqs,
    int d3)
{
    if (n_seqs <= 0 || d3 <= 0) return;
    dim3 grid(16, n_seqs);
    k_g04_deice_shift_pred_y_fwd_f32<<<grid, 256>>>(
        committed_y, bos_y, seq_phrase_offs_dev, pred_y_out, n_seqs, d3);
}

void g04_deice_unshift_pred_y_bwd_f32(
    const float* d_pred_y,
    const int32_t* seq_phrase_offs_dev,
    float* d_committed_out,
    float* g_bos_y_accum,
    int n_seqs,
    int d3)
{
    if (n_seqs <= 0 || d3 <= 0) return;
    dim3 grid(16, n_seqs);
    k_g04_deice_unshift_pred_y_bwd_f32<<<grid, 256>>>(
        d_pred_y, seq_phrase_offs_dev, d_committed_out, g_bos_y_accum, n_seqs, d3);
}

void g04_install_stop_signal_handler() {
    g_g04_stop_requested = 0;
    signal(SIGTERM, g04_handle_stop_signal);
    signal(SIGINT, g04_handle_stop_signal);
}

int g04_stop_signal_received() {
    return (g_g04_stop_requested != 0) ? 1 : 0;
}

void g04_loss_acc_reset() {
    cudaMemsetAsync(g04_get_loss_acc_dev(), 0, sizeof(float), 0);
}

float g04_loss_acc_read() {
    float* h_acc = g04_get_loss_acc_pinned();
    cudaMemcpyAsync(h_acc, g04_get_loss_acc_dev(), sizeof(float), cudaMemcpyDeviceToHost, 0);
    cudaStreamSynchronize(0);
    return *h_acc;
}

void g04_embed_dev_i32_fwd_f32(
    const float* table,
    const int32_t* tok_ids_dev,
    float* out,
    int n_toks,
    int dim)
{
    int total = n_toks * dim;
    if (total <= 0) return;
    k_g04_embed_dev_i32_fwd_f32<<<(total + 255) / 256, 256>>>(
        table, tok_ids_dev, out, n_toks, dim);
}

void g04_embed_dev_i32_bwd_f32(
    const float* d_out,
    const int32_t* tok_ids_dev,
    float* d_table_accum,
    int n_toks,
    int dim)
{
    int total = n_toks * dim;
    if (total <= 0) return;
    k_g04_embed_dev_i32_bwd_f32<<<(total + 255) / 256, 256>>>(
        d_out, tok_ids_dev, d_table_accum, n_toks, dim);
}

void g04_len_head_ce_grad_dev_f32(
    const float* logits,
    const int32_t* lens_dev,
    float* d_logits,
    int rows,
    int cols,
    float grad_scale)
{
    if (rows <= 0 || cols <= 0) return;
    float scaled_inv_rows = grad_scale / (float)rows;
    k_g04_len_head_ce_grad_dev_f32<<<(rows + 127) / 128, 128>>>(
        logits, lens_dev, d_logits, rows, cols, scaled_inv_rows);
}

void g04_byte_ce_dev_f32(
    const float* logits,
    const int32_t* targets_dev,
    float* d_logits_out,
    int rows,
    float loss_weight)
{
    if (rows <= 0) return;
    float inv_rows = 1.0f / (float)rows;
    int blocks = (rows + 7) / 8;
    k_g04_byte_ce_warp256_f32<<<blocks, 256>>>(
        logits, targets_dev, d_logits_out, g04_get_loss_acc_dev(), nullptr, rows, inv_rows, loss_weight);
}

void g04_byte_ce_with_nll_dev_f32(
    const float* logits,
    const int32_t* targets_dev,
    float* d_logits_out,
    float* nll_per_byte_out,
    int rows,
    float loss_weight)
{
    if (rows <= 0) return;
    float inv_rows = 1.0f / (float)rows;
    int blocks = (rows + 7) / 8;
    k_g04_byte_ce_warp256_f32<<<blocks, 256>>>(
        logits, targets_dev, d_logits_out, g04_get_loss_acc_dev(), nll_per_byte_out, rows, inv_rows, loss_weight);
}

} // extern "C"

// Scale-invariant ICENet-Toll next-word Shannon surprise BCE supervision (`1 block per sequence`, `256` threads):
// Supervises `w_bound2` (`b2_logits_dev[w]`) to fire a fresh phrase cut right before high-information words `w + 1`
// and bundle predictable low-information spans up to `de_ice2_max_words = 5`.
static __global__ void k_g04_ice_toll_surprise_grad_f32(
    const float* __restrict__ nll_per_byte,
    const float* __restrict__ b2_logits_dev,
    const int32_t* __restrict__ w_starts_dev,
    const int32_t* __restrict__ w_lens_dev,
    const int32_t* __restrict__ seq_word_offs_dev,
    float* __restrict__ d_b2_toll_out,
    int n_seqs,
    float grad_scale)
{
    int b = blockIdx.x;
    if (b >= n_seqs) return;
    int w_st = seq_word_offs_dev[b];
    int w_en = seq_word_offs_dev[b + 1];
    int nw_seq = w_en - w_st;
    if (nw_seq <= 0) return;

    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    __shared__ float s_mu;
    __shared__ float s_inv_std;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (int w = w_st + tid; w < w_en; w += blockDim.x) {
        int bst = w_starts_dev[w];
        int bln = w_lens_dev[w];
        float info = 0.0f;
        for (int i = 0; i < bln; ++i) {
            info += nll_per_byte[bst + i];
        }
        local_sum += info;
        local_sq += info * info;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, mask);
        local_sq += __shfl_xor_sync(0xffffffffu, local_sq, mask);
    }
    if (lane == 0) {
        s_sum[warp_id] = local_sum;
        s_sq[warp_id] = local_sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot_s = 0.0f;
        float tot_q = 0.0f;
        for (int k = 0; k < 8; ++k) {
            tot_s += s_sum[k];
            tot_q += s_sq[k];
        }
        float inv_n = 1.0f / (float)nw_seq;
        float mu = tot_s * inv_n;
        float var = fmaxf(tot_q * inv_n - mu * mu, 0.0f);
        s_mu = mu;
        s_inv_std = 1.0f / (sqrtf(var) + 0.35f);
    }
    __syncthreads();

    float mu = s_mu;
    float inv_std = s_inv_std;
    for (int w = w_st + tid; w < w_en; w += blockDim.x) {
        if (w + 1 >= w_en) {
            d_b2_toll_out[w] = 0.0f;
        } else {
            int bst_next = w_starts_dev[w + 1];
            int bln_next = w_lens_dev[w + 1];
            float next_info = 0.0f;
            for (int i = 0; i < bln_next; ++i) {
                next_info += nll_per_byte[bst_next + i];
            }
            float z = fminf(fmaxf((next_info - mu) * inv_std, -6.0f), 6.0f);
            float target_cut = 1.0f / (1.0f + expf(-1.25f * z));
            float b2 = fminf(fmaxf(b2_logits_dev[w], -15.0f), 15.0f);
            float prob_raw = 1.0f / (1.0f + expf(-b2));
            d_b2_toll_out[w] = grad_scale * (prob_raw - target_cut);
        }
    }
}

extern "C" void g04_ice_toll_surprise_grad_f32(
    const float* nll_per_byte,
    const float* b2_logits_dev,
    const int32_t* w_starts_dev,
    const int32_t* w_lens_dev,
    const int32_t* seq_word_offs_dev,
    float* d_b2_toll_out,
    int n_seqs,
    int total_words,
    float toll_weight)
{
    if (n_seqs <= 0 || total_words <= 0) return;
    float grad_scale = toll_weight / (float)total_words;
    k_g04_ice_toll_surprise_grad_f32<<<n_seqs, 256>>>(
        nll_per_byte, b2_logits_dev, w_starts_dev, w_lens_dev, seq_word_offs_dev,
        d_b2_toll_out, n_seqs, grad_scale);
}
