#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// =============================================================================
// Galois-02 Tier Packing/Broadcast & Full-Rank 256-Way (16x16) Nibble + UTF-8 DFA
// =============================================================================

__device__ __forceinline__ bool g02_utf8_dfa_valid_byte(uint8_t state, uint8_t b) {
    switch (state & 7) {
        case 0:
            if (b <= 0x7F) return true;
            if (b >= 0xC2 && b <= 0xF4) return true;
            return false;
        case 1:
        case 2:
        case 3:
            return (b >= 0x80 && b <= 0xBF);
        case 4: // after 0xE0: reject overlongs
            return (b >= 0xA0 && b <= 0xBF);
        case 5: // after 0xED: reject UTF-16 surrogates
            return (b >= 0x80 && b <= 0x9F);
        case 6: // after 0xF0: reject 4-byte overlongs
            return (b >= 0x90 && b <= 0xBF);
        case 7: // after 0xF4: reject > U+10FFFF
            return (b >= 0x80 && b <= 0x8F);
        default:
            return true;
    }
}

__device__ __forceinline__ bool g02_utf8_dfa_valid_hi(uint8_t state, int hi) {
    #pragma unroll
    for (int lo = 0; lo < 16; ++lo) {
        if (g02_utf8_dfa_valid_byte(state, (uint8_t)((hi << 4) | lo))) {
            return true;
        }
    }
    return false;
}

__global__ void k_g02_slot_pack_fwd_f32(
    const float* __restrict__ x_child,
    const int32_t* __restrict__ child_to_parent,
    const int32_t* __restrict__ child_slot,
    float* __restrict__ y_parent,
    int n_child,
    int k_max,
    int d_in)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_child * d_in;
    if (idx >= total) return;
    int c = idx / d_in;
    int d = idx % d_in;
    int p = child_to_parent[c];
    int s = child_slot[c];
    if (p >= 0 && s >= 0 && s < k_max) {
        y_parent[((size_t)p * k_max + s) * d_in + d] = x_child[idx];
    }
}

__global__ void k_g02_slot_pack_bwd_f32(
    const float* __restrict__ dy_parent,
    const int32_t* __restrict__ child_to_parent,
    const int32_t* __restrict__ child_slot,
    float* __restrict__ dx_child,
    int n_child,
    int k_max,
    int d_in)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_child * d_in;
    if (idx >= total) return;
    int c = idx / d_in;
    int d = idx % d_in;
    int p = child_to_parent[c];
    int s = child_slot[c];
    float g = 0.0f;
    if (p >= 0 && s >= 0 && s < k_max) {
        g = dy_parent[((size_t)p * k_max + s) * d_in + d];
    }
    dx_child[idx] = g;
}

__global__ void k_g02_parent_bcast_add_fwd_f32(
    const float* __restrict__ u_parent,
    const float* __restrict__ slot_emb,
    const float* __restrict__ x_prev,
    const int32_t* __restrict__ child_to_parent,
    const int32_t* __restrict__ child_slot,
    float* __restrict__ out,
    int n_child,
    int k_max,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_child * dim;
    if (idx >= total) return;
    int c = idx / dim;
    int d = idx % dim;
    int p = child_to_parent[c];
    int s = child_slot[c];
    float v = x_prev[idx];
    if (p >= 0) v += u_parent[(size_t)p * dim + d];
    if (s >= 0 && s < k_max) v += slot_emb[(size_t)s * dim + d];
    out[idx] = v;
}

__global__ void k_g02_parent_bcast_add_bwd_f32(
    const float* __restrict__ dout,
    const int32_t* __restrict__ child_to_parent,
    const int32_t* __restrict__ child_slot,
    float* __restrict__ du_parent,
    float* __restrict__ dslot_emb,
    float* __restrict__ dx_prev,
    int n_child,
    int k_max,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_child * dim;
    if (idx >= total) return;
    int c = idx / dim;
    int d = idx % dim;
    float g = dout[idx];
    dx_prev[idx] = g;
    int p = child_to_parent[c];
    int s = child_slot[c];
    if (p >= 0) {
        atomicAdd(&du_parent[(size_t)p * dim + d], g);
    }
    if (s >= 0 && s < k_max) {
        atomicAdd(&dslot_emb[(size_t)s * dim + d], g);
    }
}

// Full-Rank 256-Byte Hierarchical Nibble Peeler (`w_hi: [16, d1]`, `w_lo: [16 * 16, d1]`):
//   P(byte = 16*hi + lo | s_byte) = P(hi | s_byte) * P(lo | hi, s_byte)
// Every `(hi, lo)` pair has its own independent row `w_lo[hi*16 + lo]`, giving 100% full-rank
// 256-byte conditional expressivity while evaluating only 16 + 16 = 32 dot-products in training
// (8x fewer head FLOPs than 256-way softmax) with exact RFC-3629 UTF-8 DFA masking and sum(P) == 1!
__global__ void k_g02_nibble_dfa_ce_fwd_bwd_f32(
    const float* __restrict__ s_byte,       // [N, d1]
    const uint8_t* __restrict__ targets,    // [N]
    const uint8_t* __restrict__ dfa_states, // [N]
    const float* __restrict__ w_hi,         // [16, d1]
    const float* __restrict__ w_lo,         // [256, d1] (`[16 hi, 16 lo, d1]`)
    float dfa_penalty,
    float grad_scale,
    int compute_grad,
    float* __restrict__ ds_byte,            // [N, d1] (if compute_grad)
    float* __restrict__ dw_hi,              // [16, d1] atomicAdd
    float* __restrict__ dw_lo,              // [256, d1] atomicAdd
    double* __restrict__ nll_sum,           // [1] atomicAdd (total nats)
    int n_bytes,
    int d1)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int warp_in_blk = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    bool active = (warp_id < n_bytes);

    __shared__ double sm_nll[8];
    __shared__ float sm_dw_hi[16 * 256];
    const bool use_sm_hi = (compute_grad != 0) && (d1 <= 256);
    if (use_sm_hi) {
        for (int i = threadIdx.x; i < 16 * d1; i += blockDim.x) {
            sm_dw_hi[i] = 0.0f;
        }
        __syncthreads();
    }

    float p_hi[16];
    float p_lo[16];
    int hi_tgt = 0;
    int lo_tgt = 0;
    size_t lo_slice_base = 0;
    const float* s_row = nullptr;
    double warp_nll = 0.0;

    if (active) {
        s_row = s_byte + (size_t)warp_id * d1;
        uint8_t tgt = targets[warp_id];
        uint8_t st = dfa_states[warp_id];
        hi_tgt = (tgt >> 4) & 15;
        lo_tgt = tgt & 15;

        // 1. High-nibble logits [16]
        float l_hi[16];
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            const float* wh = w_hi + (size_t)h * d1;
            float acc = 0.0f;
            for (int d = lane; d < d1; d += 32) {
                acc += s_row[d] * wh[d];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_xor_sync(0xffffffffu, acc, off);
            }
            if (dfa_penalty > 0.0f && !g02_utf8_dfa_valid_hi(st, h)) {
                acc -= dfa_penalty;
            }
            l_hi[h] = acc;
        }

        float mx_hi = l_hi[0];
        #pragma unroll
        for (int h = 1; h < 16; ++h) mx_hi = fmaxf(mx_hi, l_hi[h]);
        float sum_hi = 0.0f;
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            p_hi[h] = expf(l_hi[h] - mx_hi);
            sum_hi += p_hi[h];
        }
        float inv_hi = 1.0f / sum_hi;
        #pragma unroll
        for (int h = 0; h < 16; ++h) p_hi[h] *= inv_hi;
        float nll_hi = -(l_hi[hi_tgt] - mx_hi - logf(sum_hi));

        // 2. Full-rank conditioned low-nibble logits [16] using per-`hi_tgt` slice `w_lo[hi_tgt * 16 + l]`!
        bool any_lo_valid = g02_utf8_dfa_valid_hi(st, hi_tgt);
        lo_slice_base = (size_t)(hi_tgt * 16) * d1;
        const float* w_lo_slice = w_lo + lo_slice_base;
        float l_lo[16];
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            const float* wl = w_lo_slice + (size_t)l * d1;
            float acc = 0.0f;
            for (int d = lane; d < d1; d += 32) {
                acc += s_row[d] * wl[d];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_xor_sync(0xffffffffu, acc, off);
            }
            if (dfa_penalty > 0.0f && any_lo_valid && !g02_utf8_dfa_valid_byte(st, (uint8_t)((hi_tgt << 4) | l))) {
                acc -= dfa_penalty;
            }
            l_lo[l] = acc;
        }

        float mx_lo = l_lo[0];
        #pragma unroll
        for (int l = 1; l < 16; ++l) mx_lo = fmaxf(mx_lo, l_lo[l]);
        float sum_lo = 0.0f;
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            p_lo[l] = expf(l_lo[l] - mx_lo);
            sum_lo += p_lo[l];
        }
        float inv_lo = 1.0f / sum_lo;
        #pragma unroll
        for (int l = 0; l < 16; ++l) p_lo[l] *= inv_lo;
        float nll_lo = -(l_lo[lo_tgt] - mx_lo - logf(sum_lo));
        warp_nll = (double)(nll_hi + nll_lo);
    }

    if (lane == 0) {
        sm_nll[warp_in_blk] = warp_nll;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double blk_nll = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) blk_nll += sm_nll[w];
        if (blk_nll != 0.0) {
            atomicAdd(nll_sum, blk_nll);
        }
    }

    if (!compute_grad) return;

    if (active) {
        float dl_hi[16];
        float dl_lo[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            dl_hi[k] = (p_hi[k] - ((k == hi_tgt) ? 1.0f : 0.0f)) * grad_scale;
            dl_lo[k] = (p_lo[k] - ((k == lo_tgt) ? 1.0f : 0.0f)) * grad_scale;
        }

        const float* w_lo_slice = w_lo + lo_slice_base;
        float* ds_row = ds_byte + (size_t)warp_id * d1;
        float* dw_lo_slice = dw_lo + lo_slice_base;
        for (int d = lane; d < d1; d += 32) {
            float sd = s_row[d];
            float gs = 0.0f;
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                float gh = dl_hi[h];
                gs += gh * w_hi[(size_t)h * d1 + d];
                if (use_sm_hi) {
                    atomicAdd(&sm_dw_hi[h * d1 + d], gh * sd);
                } else {
                    atomicAdd(&dw_hi[(size_t)h * d1 + d], gh * sd);
                }
            }
            #pragma unroll
            for (int l = 0; l < 16; ++l) {
                float gl = dl_lo[l];
                gs += gl * w_lo_slice[(size_t)l * d1 + d];
                atomicAdd(&dw_lo_slice[(size_t)l * d1 + d], gl * sd);
            }
            ds_row[d] = gs;
        }
    }

    if (use_sm_hi) {
        __syncthreads();
        for (int i = threadIdx.x; i < 16 * d1; i += blockDim.x) {
            float v = sm_dw_hi[i];
            if (v != 0.0f) {
                atomicAdd(&dw_hi[i], v);
            }
        }
    }
}

// =============================================================================
// Zero-Sync GPU Ragged Pad / Unpad / Sibling Shift / Device Embeddings / Tier-3 Ops
// =============================================================================

__global__ void k_g02_pad_ragged_f32(
    const float* __restrict__ flat,
    const int32_t* __restrict__ seq_offs,
    float* __restrict__ padded,
    int bsz,
    int max_len,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = bsz * max_len * dim;
    if (idx >= total) return;
    int d = idx % dim;
    int bt = idx / dim;
    int t = bt % max_len;
    int b = bt / max_len;
    int s0 = seq_offs[b];
    int len = seq_offs[b + 1] - s0;
    padded[idx] = (t < len) ? flat[((size_t)(s0 + t)) * dim + d] : 0.0f;
}

__global__ void k_g02_unpad_ragged_f32(
    const float* __restrict__ padded,
    const int32_t* __restrict__ seq_offs,
    float* __restrict__ flat,
    int bsz,
    int max_len,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = bsz * max_len * dim;
    if (idx >= total) return;
    int d = idx % dim;
    int bt = idx / dim;
    int t = bt % max_len;
    int b = bt / max_len;
    int s0 = seq_offs[b];
    int len = seq_offs[b + 1] - s0;
    if (t < len) {
        flat[((size_t)(s0 + t)) * dim + d] = padded[idx];
    }
}

__global__ void k_g02_shift_right_per_seq_f32(
    const float* __restrict__ flat,
    const float* __restrict__ bos_vec,
    const int32_t* __restrict__ seq_offs,
    float* __restrict__ out,
    int bsz,
    int max_len,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = bsz * max_len * dim;
    if (idx >= total) return;
    int d = idx % dim;
    int bt = idx / dim;
    int t = bt % max_len;
    int b = bt / max_len;
    int s0 = seq_offs[b];
    int len = seq_offs[b + 1] - s0;
    if (t < len) {
        out[((size_t)(s0 + t)) * dim + d] =
            (t == 0) ? bos_vec[d] : flat[((size_t)(s0 + t - 1)) * dim + d];
    }
}

__global__ void k_g02_shift_right_per_seq_bwd_dx_f32(
    const float* __restrict__ dout,
    const int32_t* __restrict__ seq_offs,
    float* __restrict__ dx,
    int bsz,
    int max_len,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = bsz * max_len * dim;
    if (idx >= total) return;
    int d = idx % dim;
    int bt = idx / dim;
    int t = bt % max_len;
    int b = bt / max_len;
    int s0 = seq_offs[b];
    int len = seq_offs[b + 1] - s0;
    if (t < len) {
        dx[((size_t)(s0 + t)) * dim + d] =
            (t + 1 < len) ? dout[((size_t)(s0 + t + 1)) * dim + d] : 0.0f;
    }
}

__global__ void k_g02_shift_right_per_seq_bwd_dbos_f32(
    const float* __restrict__ dout,
    const int32_t* __restrict__ seq_offs,
    float* __restrict__ dbos_vec,
    int bsz,
    int dim)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float acc = 0.0f;
    for (int b = 0; b < bsz; ++b) {
        int s0 = seq_offs[b];
        int len = seq_offs[b + 1] - s0;
        if (len > 0) {
            acc += dout[((size_t)s0) * dim + d];
        }
    }
    dbos_vec[d] += acc;
}

__global__ void k_g02_embed_u8_fwd_f32(
    const float* __restrict__ table,
    const uint8_t* __restrict__ d_tok_u8,
    float* __restrict__ out,
    int n,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * dim;
    if (idx >= total) return;
    int i = idx / dim;
    int d = idx % dim;
    uint8_t tok = d_tok_u8[i];
    out[idx] = table[((size_t)tok) * dim + d];
}

__global__ void k_g02_embed_u8_bwd_f32(
    const float* __restrict__ dout,
    const uint8_t* __restrict__ d_tok_u8,
    float* __restrict__ dtable,
    int n,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * dim;
    if (idx >= total) return;
    int i = idx / dim;
    int d = idx % dim;
    uint8_t tok = d_tok_u8[i];
    atomicAdd(&dtable[((size_t)tok) * dim + d], dout[idx]);
}

__global__ void k_g02_prefix3_embed_fwd_f32(
    const float* __restrict__ t0,
    const float* __restrict__ t1,
    const float* __restrict__ t2,
    const uint16_t* __restrict__ d_p012_u16,
    float* __restrict__ out_sum,
    int n,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * dim;
    if (idx >= total) return;
    int i = idx / dim;
    int d = idx % dim;
    size_t p_off = (size_t)i * 3;
    uint16_t k0 = d_p012_u16[p_off + 0];
    uint16_t k1 = d_p012_u16[p_off + 1];
    uint16_t k2 = d_p012_u16[p_off + 2];
    out_sum[idx] = t0[((size_t)k0) * dim + d]
                 + t1[((size_t)k1) * dim + d]
                 + t2[((size_t)k2) * dim + d];
}

__global__ void k_g02_prefix3_embed_bwd_f32(
    const float* __restrict__ dout,
    const uint16_t* __restrict__ d_p012_u16,
    float* __restrict__ dt0,
    float* __restrict__ dt1,
    float* __restrict__ dt2,
    int n,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * dim;
    if (idx >= total) return;
    int i = idx / dim;
    int d = idx % dim;
    float g = dout[idx];
    size_t p_off = (size_t)i * 3;
    uint16_t k0 = d_p012_u16[p_off + 0];
    uint16_t k1 = d_p012_u16[p_off + 1];
    uint16_t k2 = d_p012_u16[p_off + 2];
    atomicAdd(&dt0[((size_t)k0) * dim + d], g);
    atomicAdd(&dt1[((size_t)k1) * dim + d], g);
    atomicAdd(&dt2[((size_t)k2) * dim + d], g);
}

__device__ __forceinline__ void g02_engram4_slots_at(
    const uint8_t* __restrict__ d_targets_u8,
    const int32_t* __restrict__ d_seq_byte_offs,
    int bsz,
    int c,
    uint64_t mask,
    int& idx0,
    int& idx1,
    int& idx2,
    int& idx3)
{
    int lo = 0;
    int hi = bsz;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (d_seq_byte_offs[mid] <= c) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    int s0 = d_seq_byte_offs[lo];

    // Strictly causal preceding bytes (`< c`, clamped to per-sequence start `s0` -> `0.000000e0` leak)
    uint64_t b1 = (c - 1 >= s0) ? (uint64_t)d_targets_u8[c - 1] : 256ULL;
    uint64_t b2 = (c - 2 >= s0) ? (uint64_t)d_targets_u8[c - 2] : 257ULL;
    uint64_t b3 = (c - 3 >= s0) ? (uint64_t)d_targets_u8[c - 3] : 258ULL;
    uint64_t b4 = (c - 4 >= s0) ? (uint64_t)d_targets_u8[c - 4] : 259ULL;
    uint64_t b5 = (c - 5 >= s0) ? (uint64_t)d_targets_u8[c - 5] : 260ULL;
    uint64_t b6 = (c - 6 >= s0) ? (uint64_t)d_targets_u8[c - 6] : 261ULL;

    uint64_t h2 = ((b2 * 0x9E3779B97F4A7C15ULL) ^ (b1 * 0xBF58476D1CE4E5B9ULL)) * 0x94D049BB133111EBULL;
    uint64_t h3 = ((b3 * 0xD6E8FEB86659FD93ULL) ^ (b2 * 0x9E3779B97F4A7C15ULL) ^ (b1 * 0xBF58476D1CE4E5B9ULL)) * 0x94D049BB133111EBULL;
    uint64_t h4 = ((b4 * 0xA0761D6478BD642FULL) ^ (b3 * 0xE7037ED1A0B428DBULL) ^ (b2 * 0x9E3779B97F4A7C15ULL) ^ (b1 * 0xBF58476D1CE4E5B9ULL)) * 0xD6E8FEB86659FD93ULL;
    uint64_t h6 = ((b6 * 0x8EBC6AF09C88C6E3ULL) ^ (b5 * 0x589965CC75374CC3ULL) ^ (b4 * 0xA0761D6478BD642FULL) ^ (b3 * 0xE7037ED1A0B428DBULL) ^ (b2 * 0x9E3779B97F4A7C15ULL) ^ (b1 * 0xBF58476D1CE4E5B9ULL)) * 0x94D049BB133111EBULL;

    idx0 = (int)((h2 >> 32) & mask);
    idx1 = (int)((h3 >> 32) & mask);
    idx2 = (int)((h4 >> 32) & mask);
    idx3 = (int)((h6 >> 32) & mask);
}

__global__ void k_g02_engram4_fwd_f32(
    const float* __restrict__ t0,
    const float* __restrict__ t1,
    const float* __restrict__ t2,
    const float* __restrict__ t3,
    const uint8_t* __restrict__ d_targets_u8,
    const int32_t* __restrict__ d_seq_byte_offs,
    float* __restrict__ out_cat,
    int bsz,
    int n_bytes,
    int slots,
    int hd_eng)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cat_dim = 4 * hd_eng;
    int total = n_bytes * cat_dim;
    if (idx >= total) return;

    int c = idx / cat_dim;
    int rem = idx % cat_dim;
    int tbl = rem / hd_eng;
    int d = rem % hd_eng;

    int i0, i1, i2, i3;
    g02_engram4_slots_at(d_targets_u8, d_seq_byte_offs, bsz, c, (uint64_t)(slots - 1), i0, i1, i2, i3);
    float val = 0.0f;
    if (tbl == 0) val = t0[(size_t)i0 * hd_eng + d];
    else if (tbl == 1) val = t1[(size_t)i1 * hd_eng + d];
    else if (tbl == 2) val = t2[(size_t)i2 * hd_eng + d];
    else val = t3[(size_t)i3 * hd_eng + d];
    out_cat[idx] = val;
}

__global__ void k_g02_engram4_bwd_f32(
    const float* __restrict__ dout_cat,
    const uint8_t* __restrict__ d_targets_u8,
    const int32_t* __restrict__ d_seq_byte_offs,
    float* __restrict__ dt0,
    float* __restrict__ dt1,
    float* __restrict__ dt2,
    float* __restrict__ dt3,
    int bsz,
    int n_bytes,
    int slots,
    int hd_eng)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cat_dim = 4 * hd_eng;
    int total = n_bytes * cat_dim;
    if (idx >= total) return;

    int c = idx / cat_dim;
    int rem = idx % cat_dim;
    int tbl = rem / hd_eng;
    int d = rem % hd_eng;
    float g = dout_cat[idx];

    int i0, i1, i2, i3;
    g02_engram4_slots_at(d_targets_u8, d_seq_byte_offs, bsz, c, (uint64_t)(slots - 1), i0, i1, i2, i3);
    if (tbl == 0) atomicAdd(&dt0[(size_t)i0 * hd_eng + d], g);
    else if (tbl == 1) atomicAdd(&dt1[(size_t)i1 * hd_eng + d], g);
    else if (tbl == 2) atomicAdd(&dt2[(size_t)i2 * hd_eng + d], g);
    else atomicAdd(&dt3[(size_t)i3 * hd_eng + d], g);
}

__global__ void k_g02_word_dropout_scale_f32(
    const float* __restrict__ x,
    const int32_t* __restrict__ d_byte_to_word,
    float* __restrict__ y,
    uint64_t drop_seed,
    float p_drop,
    int n_bytes,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_bytes * dim;
    if (idx >= total) return;
    if (drop_seed == 0ULL || p_drop <= 0.0f) {
        y[idx] = x[idx];
        return;
    }
    int c = idx / dim;
    uint64_t w = (uint64_t)(uint32_t)d_byte_to_word[c];
    uint64_t z = drop_seed ^ (w * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    uint32_t thresh = (uint32_t)(p_drop * 65536.0f);
    float scale = (((uint32_t)(z >> 16) & 0xFFFFu) < thresh) ? 0.0f : (1.0f / (1.0f - p_drop));
    y[idx] = x[idx] * scale;
}

__global__ void k_g02_add_row_slice_f32(
    const float* __restrict__ x,
    const float* __restrict__ vec_base,
    int slice_idx,
    float* __restrict__ out,
    int rows,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx >= total) return;
    int d = idx % dim;
    out[idx] = x[idx] + vec_base[((size_t)slice_idx) * dim + d];
}

__global__ void k_g02_reduce_rows_to_slice_f32(
    const float* __restrict__ dy,
    float* __restrict__ dvec_base,
    int slice_idx,
    int rows,
    int dim)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= dim) return;
    int d = warp_id;
    float acc = 0.0f;
    for (int r = lane; r < rows; r += 32) {
        acc += dy[((size_t)r) * dim + d];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        dvec_base[((size_t)slice_idx) * dim + d] += acc;
    }
}

__global__ void k_g02_gated_lerp_fwd_f32(
    const float* __restrict__ h_before,
    const float* __restrict__ h_core,
    const float* __restrict__ d_alpha_all,
    int loop_idx,
    float* __restrict__ h_out,
    int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float a = d_alpha_all[loop_idx];
    float s = 1.0f / (1.0f + expf(-a));
    float g = 0.15f + 0.85f * s;
    float hb = h_before[idx];
    h_out[idx] = hb + g * (h_core[idx] - hb);
}

__global__ void k_g02_gated_lerp_bwd_f32(
    const float* __restrict__ dh_out,
    const float* __restrict__ h_before,
    const float* __restrict__ h_core,
    const float* __restrict__ d_alpha_all,
    float* __restrict__ d_dalpha_all,
    int loop_idx,
    float* __restrict__ dh_bypass,
    float* __restrict__ dh_core_in,
    int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int warp_in_blk = threadIdx.x >> 5; // 0..7 for 256 threads
    float a = d_alpha_all[loop_idx];
    float s = 1.0f / (1.0f + expf(-a));
    float g = 0.15f + 0.85f * s;
    float one_m_g = 1.0f - g;
    float dalpha_scale = 0.85f * s * (1.0f - s);

    float prod = 0.0f;
    if (idx < total) {
        float dho = dh_out[idx];
        dh_bypass[idx] = one_m_g * dho;
        dh_core_in[idx] = g * dho;
        prod = dho * (h_core[idx] - h_before[idx]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        prod += __shfl_xor_sync(0xffffffffu, prod, off);
    }
    __shared__ float sm_sum[8];
    if (lane == 0) {
        sm_sum[warp_in_blk] = prod;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float blk_s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) blk_s += sm_sum[w];
        if (blk_s != 0.0f) {
            atomicAdd(&d_dalpha_all[loop_idx], blk_s * dalpha_scale);
        }
    }
}

__global__ void k_g02_accum_expert_probs4_f32(
    const float* __restrict__ probs4,
    const int32_t* __restrict__ seq_macro_offs,
    float* __restrict__ acc_util5,
    int bsz,
    int m_max)
{
    int tid = threadIdx.x;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f, cnt = 0.0f;
    int total_bm = bsz * m_max;
    for (int bm = tid; bm < total_bm; bm += blockDim.x) {
        int b = bm / m_max;
        int m = bm % m_max;
        int m_len = seq_macro_offs[b + 1] - seq_macro_offs[b];
        if (m < m_len) {
            int off = bm * 4;
            e0 += probs4[off + 0];
            e1 += probs4[off + 1];
            e2 += probs4[off + 2];
            e3 += probs4[off + 3];
            cnt += 1.0f;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        e0 += __shfl_xor_sync(0xffffffffu, e0, off);
        e1 += __shfl_xor_sync(0xffffffffu, e1, off);
        e2 += __shfl_xor_sync(0xffffffffu, e2, off);
        e3 += __shfl_xor_sync(0xffffffffu, e3, off);
        cnt += __shfl_xor_sync(0xffffffffu, cnt, off);
    }
    __shared__ float sm[5][8];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) {
        sm[0][wid] = e0;
        sm[1][wid] = e1;
        sm[2][wid] = e2;
        sm[3][wid] = e3;
        sm[4][wid] = cnt;
    }
    __syncthreads();
    if (tid < 5) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sm[tid][w];
        atomicAdd(&acc_util5[tid], s);
    }
}

__global__ void k_g02_tanh_cap_fwd_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    float cap,
    float inv_cap,
    int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    out[idx] = cap * tanhf(x[idx] * inv_cap);
}

__global__ void k_g02_tanh_cap_bwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ dout,
    float* __restrict__ dx,
    float inv_cap,
    int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float t = tanhf(x[idx] * inv_cap);
    dx[idx] = dout[idx] * (1.0f - t * t);
}

// Compute full normalized 256-byte log-probabilities for exact streaming decode & causality checks.
__global__ void k_g02_nibble_dfa_logprobs256_f32(
    const float* __restrict__ s_byte,       // [N, d1]
    const uint8_t* __restrict__ dfa_states, // [N]
    const float* __restrict__ w_hi,         // [16, d1]
    const float* __restrict__ w_lo,         // [256, d1]
    float dfa_penalty,
    float* __restrict__ out_logp256,        // [N, 256]
    int n_bytes,
    int d1)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_bytes) return;

    const float* s_row = s_byte + (size_t)warp_id * d1;
    uint8_t st = dfa_states[warp_id];
    float* out_row = out_logp256 + (size_t)warp_id * 256;

    float l_hi[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        const float* wh = w_hi + (size_t)h * d1;
        float acc = 0.0f;
        for (int d = lane; d < d1; d += 32) acc += s_row[d] * wh[d];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (dfa_penalty > 0.0f && !g02_utf8_dfa_valid_hi(st, h)) acc -= dfa_penalty;
        l_hi[h] = acc;
    }
    float mx_hi = l_hi[0];
    for (int h = 1; h < 16; ++h) mx_hi = fmaxf(mx_hi, l_hi[h]);
    float sum_hi = 0.0f;
    for (int h = 0; h < 16; ++h) sum_hi += expf(l_hi[h] - mx_hi);
    float lse_hi = mx_hi + logf(sum_hi);

    for (int h = 0; h < 16; ++h) {
        float logp_h = l_hi[h] - lse_hi;
        bool any_lo_valid = g02_utf8_dfa_valid_hi(st, h);
        const float* w_lo_slice = w_lo + (size_t)(h * 16) * d1;
        float l_lo[16];
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            const float* wl = w_lo_slice + (size_t)l * d1;
            float acc = 0.0f;
            for (int d = lane; d < d1; d += 32) acc += s_row[d] * wl[d];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (dfa_penalty > 0.0f && any_lo_valid && !g02_utf8_dfa_valid_byte(st, (uint8_t)((h << 4) | l))) {
                acc -= dfa_penalty;
            }
            l_lo[l] = acc;
        }
        float mx_lo = l_lo[0];
        for (int l = 1; l < 16; ++l) mx_lo = fmaxf(mx_lo, l_lo[l]);
        float sum_lo = 0.0f;
        for (int l = 0; l < 16; ++l) sum_lo += expf(l_lo[l] - mx_lo);
        float lse_lo = mx_lo + logf(sum_lo);
        if (lane < 16) {
            out_row[h * 16 + lane] = logp_h + (l_lo[lane] - lse_lo);
        }
    }
}
