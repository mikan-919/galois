#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "02/galois_02/tier_pack_nibble.cuh"

// =============================================================================
// Galois-02 Chinchilla-Breaker CUDA Kernels:
//   1. Persistent O(1) Dual-Timescale Sparse Hash Engram Tables (`cudaMalloc`-isolated
//      from activation slab pool so 33M-134M sparse tables never trigger slab eviction).
//   2. Strictly Causal 4-Head Word-Ngram (`u, (u-1,u), (u-2,u-1,u), (u-2,u)` skip-gram)
//      and Long-Horizon 4-Head Byte-Ngram (`N = 3, 5, 7, 10` prior UTF-8 bytes).
//   3. DeepSeek-Engram-Style Fused Context-Compatibility Dot-Product Sigmoid Gate
//      (suppresses hash collisions using multi-word Spin-VO-RoPE context, exact FP32 bwd).
//   4. Zero-Scan O(batch) Deduplicated SparseAdam (`atomicExch` step-stamp + in-place `g=0`).
//   5. GPU Word-Coherent `Rho-1` Soft-Floor Excess-Loss Nibble-DFA Cross-Entropy.
// =============================================================================

struct G02SparseTableDev {
    float* w;
    float* g;
    float* m;
    float* v;
    uint32_t* step_stamp;
    uint32_t* upd_count;
    int slots_per_head;
    int d_eng;
    int total_rows; // 4 * slots_per_head
};

__device__ __forceinline__ uint64_t g02_cb_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__global__ void k_g02_cb_philox_randn_f32(
    float* __restrict__ out,
    size_t n,
    float std_dev,
    uint64_t seed)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    uint64_t r1 = g02_cb_splitmix64(seed ^ (idx * 2ULL));
    uint64_t r2 = g02_cb_splitmix64(seed ^ (idx * 2ULL + 1ULL));
    float u1 = ((float)((r1 >> 11) * (1.0 / 9007199254740992.0)));
    float u2 = ((float)((r2 >> 11) * (1.0 / 9007199254740992.0)));
    if (u1 < 1e-7f) u1 = 1e-7f;
    if (u1 > 0.9999999f) u1 = 0.9999999f;
    float z = sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
    out[idx] = z * std_dev;
}

__device__ __forceinline__ int g02_cb_find_seq_idx(
    const int32_t* __restrict__ d_seq_offs,
    int bsz,
    int pos)
{
    int lo = 0;
    int hi = bsz;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (d_seq_offs[mid] <= pos) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Computes 4 causal word-ngram slot indices in `[0, slots - 1]` for word `w`:
//   - `mode_shifted == 0` (completed word `w`, shifted downstream by >=1 word before prediction):
//     uses `(w, w-1, w-2)` clamped to `w0 = seq_word_offs[b]`.
//   - `mode_shifted == 1` (target word `w`, predicting bytes of `w` directly):
//     strictly uses `(w-1, w-2, w-3)` clamped to `w0` (`d_word_hashes[w]` is NEVER read!).
__device__ __forceinline__ void g02_cb_word_engram4_slots(
    const uint64_t* __restrict__ d_word_hashes,
    const int32_t* __restrict__ d_seq_word_offs,
    int bsz,
    int w,
    int mode_shifted,
    uint64_t mask,
    int& s0,
    int& s1,
    int& s2,
    int& s3)
{
    int b = g02_cb_find_seq_idx(d_seq_word_offs, bsz, w);
    int w0 = d_seq_word_offs[b];
    int anchor = (mode_shifted != 0) ? (w - 1) : w;

    uint64_t h_a = (anchor >= w0)     ? d_word_hashes[anchor]     : 0x243F6A8885A308D3ULL;
    uint64_t h_b = (anchor - 1 >= w0) ? d_word_hashes[anchor - 1] : 0x13198A2E03707344ULL;
    uint64_t h_c = (anchor - 2 >= w0) ? d_word_hashes[anchor - 2] : 0xA4093822299F31D0ULL;

    // Head 0: Unigram `anchor`
    uint64_t m0 = g02_cb_splitmix64(h_a ^ 0x6A09E667F3BCC908ULL);
    // Head 1: Bigram `(anchor - 1, anchor)`
    uint64_t m1 = g02_cb_splitmix64((h_b * 0x9E3779B97F4A7C15ULL) ^ h_a ^ 0xBB67AE8584CAA73BULL);
    // Head 2: Trigram `(anchor - 2, anchor - 1, anchor)`
    uint64_t m2 = g02_cb_splitmix64(
        (h_c * 0xD6E8FEB86659FD93ULL) ^ (h_b * 0x9E3779B97F4A7C15ULL) ^ h_a ^ 0x3C6EF372FE94F82BULL
    );
    // Head 3: Particle-Skipping Skip-Bigram `(anchor - 2, anchor)` (e.g. `日本 [の] 首都`)
    uint64_t m3 = g02_cb_splitmix64((h_c * 0xA0761D6478BD642FULL) ^ h_a ^ 0xA54FF53A5F1D36F1ULL);

    s0 = (int)((m0 >> 32) & mask);
    s1 = (int)((m1 >> 32) & mask);
    s2 = (int)((m2 >> 32) & mask);
    s3 = (int)((m3 >> 32) & mask);
}

__global__ void k_g02_cb_word_engram4_fwd_f32(
    const float* __restrict__ table_w,      // [4 * slots, d_eng]
    const uint64_t* __restrict__ d_w_hash,  // [nw]
    const int32_t* __restrict__ d_seq_woff, // [bsz + 1]
    float* __restrict__ out_cat,            // [nw, 4 * d_eng]
    int32_t* __restrict__ active_rows,      // [4 * nw] (optional, non-null when keep_tape)
    int bsz,
    int nw,
    int slots,
    int d_eng,
    int mode_shifted)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cat_dim = 4 * d_eng;
    int total = nw * cat_dim;
    if (idx >= total) return;

    int w = idx / cat_dim;
    int rem = idx % cat_dim;
    int tbl = rem / d_eng;
    int d = rem % d_eng;

    int s0, s1, s2, s3;
    g02_cb_word_engram4_slots(
        d_w_hash, d_seq_woff, bsz, w, mode_shifted, (uint64_t)(slots - 1), s0, s1, s2, s3
    );
    int slot = (tbl == 0) ? s0 : ((tbl == 1) ? s1 : ((tbl == 2) ? s2 : s3));
    int global_row = tbl * slots + slot;
    if (active_rows != nullptr && d == 0) {
        active_rows[w * 4 + tbl] = global_row;
    }
    out_cat[idx] = table_w[(size_t)global_row * d_eng + d];
}

// Long-Horizon Strictly Causal Byte-Engram (`N = 3, 5, 7, 10` preceding bytes `< c`, 0.00e0 leak)
__device__ __forceinline__ void g02_cb_byte_engram4_long_slots(
    const uint8_t* __restrict__ d_targets_u8,
    const int32_t* __restrict__ d_seq_boff,
    int bsz,
    int c,
    uint64_t mask,
    int& s0,
    int& s1,
    int& s2,
    int& s3)
{
    int b = g02_cb_find_seq_idx(d_seq_boff, bsz, c);
    int b0 = d_seq_boff[b];

    uint64_t h = 0x14057B7EF767814FULL;
    int out_s[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int k = 1; k <= 10; ++k) {
        uint64_t v = (c - k >= b0) ? (uint64_t)d_targets_u8[c - k] : (uint64_t)(255 + k);
        h ^= (v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
        h *= 0xBF58476D1CE4E5B9ULL;
        if (k == 3) {
            out_s[0] = (int)((g02_cb_splitmix64(h ^ 0x510E527FADE682D1ULL) >> 32) & mask);
        } else if (k == 5) {
            out_s[1] = (int)((g02_cb_splitmix64(h ^ 0x9B05688C2B3E6C1FULL) >> 32) & mask);
        } else if (k == 7) {
            out_s[2] = (int)((g02_cb_splitmix64(h ^ 0x1F83D9ABFB41BD6BULL) >> 32) & mask);
        } else if (k == 10) {
            out_s[3] = (int)((g02_cb_splitmix64(h ^ 0x5BE0CD19137E2179ULL) >> 32) & mask);
        }
    }
    s0 = out_s[0];
    s1 = out_s[1];
    s2 = out_s[2];
    s3 = out_s[3];
}

__global__ void k_g02_cb_byte_engram4_long_fwd_f32(
    const float* __restrict__ table_w,      // [4 * slots, d_eng]
    const uint8_t* __restrict__ d_targets,  // [nb]
    const int32_t* __restrict__ d_seq_boff, // [bsz + 1]
    float* __restrict__ out_cat,            // [nb, 4 * d_eng]
    int32_t* __restrict__ active_rows,      // [4 * nb] (optional)
    int bsz,
    int nb,
    int slots,
    int d_eng)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cat_dim = 4 * d_eng;
    int total = nb * cat_dim;
    if (idx >= total) return;

    int c = idx / cat_dim;
    int rem = idx % cat_dim;
    int tbl = rem / d_eng;
    int d = rem % d_eng;

    int s0, s1, s2, s3;
    g02_cb_byte_engram4_long_slots(
        d_targets, d_seq_boff, bsz, c, (uint64_t)(slots - 1), s0, s1, s2, s3
    );
    int slot = (tbl == 0) ? s0 : ((tbl == 1) ? s1 : ((tbl == 2) ? s2 : s3));
    int global_row = tbl * slots + slot;
    if (active_rows != nullptr && d == 0) {
        active_rows[c * 4 + tbl] = global_row;
    }
    out_cat[idx] = table_w[(size_t)global_row * d_eng + d];
}

// Unified Backward Scatter-Add for any 4-head sparse Engram lookup using saved `active_rows [4 * N]`!
__global__ void k_g02_cb_engram4_saved_bwd_f32(
    const float* __restrict__ dout_cat,     // [N, 4 * d_eng]
    const int32_t* __restrict__ active_rows,// [4 * N]
    float* __restrict__ table_g,            // [4 * slots, d_eng]
    int n_items,
    int d_eng)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cat_dim = 4 * d_eng;
    int total = n_items * cat_dim;
    if (idx >= total) return;

    int item = idx / cat_dim;
    int rem = idx % cat_dim;
    int tbl = rem / d_eng;
    int d = rem % d_eng;

    int global_row = active_rows[item * 4 + tbl];
    float g = dout_cat[idx];
    if (g != 0.0f) {
        atomicAdd(&table_g[(size_t)global_row * d_eng + d], g);
    }
}

// DeepSeek-Engram Context-Compatibility Dot-Product Sigmoid Gate:
//   z_n = (<h_norm[p(n)], k_proj[n]> / sqrt(dim)) + b_gate[0]
//   alpha_n = sigmoid(z_n)
//   y_out[n, d] = alpha_n * v_proj[n, d]
__global__ void k_g02_cb_ctx_dot_gate_fwd_f32(
    const float* __restrict__ h_norm,       // [n_ctx, dim]
    const float* __restrict__ k_proj,       // [n_items, dim]
    const float* __restrict__ v_proj,       // [n_items, dim]
    const float* __restrict__ d_b_gate,     // [1]
    const int32_t* __restrict__ d_parent,   // [n_items] or nullptr (when p(n) == n)
    float* __restrict__ y_out,              // [n_items, dim]
    float* __restrict__ alpha_out,          // [n_items] (optional)
    float inv_sqrt_dim,
    int n_items,
    int dim)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_items) return;

    int p = (d_parent != nullptr) ? d_parent[warp_id] : warp_id;
    const float* h_row = h_norm + (size_t)p * dim;
    const float* k_row = k_proj + (size_t)warp_id * dim;
    const float* v_row = v_proj + (size_t)warp_id * dim;
    float* y_row = y_out + (size_t)warp_id * dim;

    float dot = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        dot += h_row[d] * k_row[d];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }
    float z = dot * inv_sqrt_dim + d_b_gate[0];
    float alpha = 1.0f / (1.0f + expf(-z));
    if (alpha_out != nullptr && lane == 0) {
        alpha_out[warp_id] = alpha;
    }
    for (int d = lane; d < dim; d += 32) {
        y_row[d] = alpha * v_row[d];
    }
}

__global__ void k_g02_cb_ctx_dot_gate_bwd_f32(
    const float* __restrict__ dy_out,       // [n_items, dim]
    const float* __restrict__ h_norm,       // [n_ctx, dim]
    const float* __restrict__ k_proj,       // [n_items, dim]
    const float* __restrict__ v_proj,       // [n_items, dim]
    const float* __restrict__ alpha_saved,  // [n_items]
    const int32_t* __restrict__ d_parent,   // [n_items] or nullptr
    float* __restrict__ dh_norm,            // [n_ctx, dim] (pre-zeroed when d_parent != nullptr)
    float* __restrict__ dk_proj,            // [n_items, dim]
    float* __restrict__ dv_proj,            // [n_items, dim]
    float* __restrict__ d_db_gate,          // [1] atomicAdd
    float inv_sqrt_dim,
    int n_items,
    int dim)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_items) return;

    int p = (d_parent != nullptr) ? d_parent[warp_id] : warp_id;
    const float* dy_row = dy_out + (size_t)warp_id * dim;
    const float* h_row = h_norm + (size_t)p * dim;
    const float* k_row = k_proj + (size_t)warp_id * dim;
    const float* v_row = v_proj + (size_t)warp_id * dim;
    float* dk_row = dk_proj + (size_t)warp_id * dim;
    float* dv_row = dv_proj + (size_t)warp_id * dim;

    float alpha = alpha_saved[warp_id];
    float dalpha = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        float dy = dy_row[d];
        dalpha += dy * v_row[d];
        dv_row[d] = alpha * dy;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dalpha += __shfl_xor_sync(0xffffffffu, dalpha, off);
    }
    float dz = dalpha * alpha * (1.0f - alpha);
    if (lane == 0 && dz != 0.0f) {
        atomicAdd(&d_db_gate[0], dz);
    }
    float dz_scaled = dz * inv_sqrt_dim;
    for (int d = lane; d < dim; d += 32) {
        dk_row[d] = dz_scaled * h_row[d];
        float gh = dz_scaled * k_row[d];
        if (d_parent != nullptr) {
            if (gh != 0.0f) {
                atomicAdd(&dh_norm[(size_t)p * dim + d], gh);
            }
        } else {
            dh_norm[(size_t)p * dim + d] = gh;
        }
    }
}

// Zero-Scan O(batch) Deduplicated Per-Row SparseAdam + In-Place `g = 0`:
// Touches ONLY unique active rows observed in the current batch via `atomicExch(&step_stamp[row], cur_step)`.
__global__ void k_g02_cb_sparse_adamw_step_f32(
    float* __restrict__ table_w,
    float* __restrict__ table_g,
    float* __restrict__ table_m,
    float* __restrict__ table_v,
    uint32_t* __restrict__ step_stamp,
    uint32_t* __restrict__ upd_count,
    const int32_t* __restrict__ active_rows,
    int n_refs,
    int total_rows,
    int d_eng,
    uint32_t cur_step,
    float lr,
    float wd,
    float beta1,
    float beta2,
    float max_row_rms)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_refs) return;

    int row = active_rows[warp_id];
    if (row < 0 || row >= total_rows) return;

    uint32_t old_stamp = 0u;
    if (lane == 0) {
        old_stamp = atomicExch(&step_stamp[row], cur_step);
    }
    old_stamp = __shfl_sync(0xffffffffu, old_stamp, 0);
    if (old_stamp == cur_step) return;

    float g_sq = 0.0f;
    for (int d = lane; d < d_eng; d += 32) {
        float g = table_g[(size_t)row * d_eng + d];
        g_sq += g * g;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_sq += __shfl_xor_sync(0xffffffffu, g_sq, off);
    }
    if (!(g_sq > 0.0f)) {
        for (int d = lane; d < d_eng; d += 32) {
            table_g[(size_t)row * d_eng + d] = 0.0f;
        }
        return;
    }

    uint32_t u = 0u;
    if (lane == 0) {
        u = upd_count[row] + 1u;
        upd_count[row] = u;
    }
    u = __shfl_sync(0xffffffffu, u, 0);

    float g_rms = sqrtf(g_sq / (float)d_eng);
    float clip_scale = (max_row_rms > 0.0f && g_rms > max_row_rms)
        ? (max_row_rms / (g_rms + 1e-12f))
        : 1.0f;
    float bc1 = 1.0f - powf(beta1, (float)u);
    float bc2 = 1.0f - powf(beta2, (float)u);

    for (int d = lane; d < d_eng; d += 32) {
        size_t off = (size_t)row * d_eng + d;
        float g = table_g[off] * clip_scale;
        table_g[off] = 0.0f;
        float m = beta1 * table_m[off] + (1.0f - beta1) * g;
        float v = beta2 * table_v[off] + (1.0f - beta2) * g * g;
        table_m[off] = m;
        table_v[off] = v;
        float m_hat = m / bc1;
        float v_hat = v / bc2;
        float w = table_w[off];
        w = w * (1.0f - lr * wd) - lr * (m_hat / (sqrtf(v_hat) + 1e-8f));
        table_w[off] = w;
    }
}

// =============================================================================
// GPU Word-Coherent `Rho-1` Excess-Loss Selection & Weighted Nibble-DFA CE
// =============================================================================

__global__ void k_g02_cb_nibble_per_byte_nll_f32(
    const float* __restrict__ s_byte,       // [N, d1]
    const uint8_t* __restrict__ targets,    // [N]
    const uint8_t* __restrict__ dfa_states, // [N]
    const float* __restrict__ w_hi,         // [16, d1]
    const float* __restrict__ w_lo,         // [256, d1]
    float dfa_penalty,
    float* __restrict__ out_nll_f32,        // [N] (optional)
    uint8_t* __restrict__ out_nll_u8,       // [N] quantized `round(nll * 24)` (optional)
    int n_bytes,
    int d1)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= n_bytes) return;

    const float* s_row = s_byte + (size_t)warp_id * d1;
    uint8_t tgt = targets[warp_id];
    uint8_t st = dfa_states[warp_id];
    int hi_tgt = (tgt >> 4) & 15;
    int lo_tgt = tgt & 15;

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
    for (int h = 0; h < 16; ++h) sum_hi += expf(l_hi[h] - mx_hi);
    float nll_hi = -(l_hi[hi_tgt] - mx_hi - logf(sum_hi));

    bool any_lo_valid = g02_utf8_dfa_valid_hi(st, hi_tgt);
    const float* w_lo_slice = w_lo + (size_t)(hi_tgt * 16) * d1;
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
    for (int l = 0; l < 16; ++l) sum_lo += expf(l_lo[l] - mx_lo);
    float nll_lo = -(l_lo[lo_tgt] - mx_lo - logf(sum_lo));

    if (lane == 0) {
        float tot = nll_hi + nll_lo;
        if (out_nll_f32 != nullptr) {
            out_nll_f32[warp_id] = tot;
        }
        if (out_nll_u8 != nullptr) {
            float q = floorf(fmaxf(0.0f, tot) * 24.0f + 0.5f);
            out_nll_u8[warp_id] = (uint8_t)((q > 255.0f) ? 255.0f : q);
        }
    }
}

// Per-sequence Word-Coherent `Rho-1` Soft-Floor Weighting (`1` CTA of 256 threads per sequence `b`):
// Computes mean excess loss `Delta_w = mean_{t in w}(L_student[t] - L_ref[t])` per Tier-2 word `w`
// (preserving multi-byte UTF-8 codepoint integrity), selects top `keep_frac` bytes per sequence,
// and normalizes weights so `sum_{i in seq b} byte_weights[i] == n_seq_bytes / n_bytes` to 1e-7!
__global__ void k_g02_cb_rho1_word_weights_f32(
    const float* __restrict__ student_nll,    // [n_bytes]
    const uint8_t* __restrict__ d_ref_nll_u8, // [n_bytes]
    const int32_t* __restrict__ d_seq_boff,   // [bsz + 1]
    const int32_t* __restrict__ d_seq_woff,   // [bsz + 1]
    const int32_t* __restrict__ d_byte_to_w,  // [n_bytes]
    float* __restrict__ out_byte_weights,     // [n_bytes]
    float keep_frac,
    float w_floor,
    int n_bytes)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int b0 = d_seq_boff[b];
    int b1 = d_seq_boff[b + 1];
    int w0 = d_seq_woff[b];
    int w1 = d_seq_woff[b + 1];
    int n_seq_b = b1 - b0;
    int n_seq_w = w1 - w0;
    if (n_seq_b <= 0) return;

    float inv_total = 1.0f / (float)(n_bytes > 0 ? n_bytes : 1);
    if (n_seq_w <= 1 || n_seq_w > 2048 || keep_frac >= 0.999f) {
        for (int i = b0 + tid; i < b1; i += blockDim.x) {
            out_byte_weights[i] = inv_total;
        }
        return;
    }

    __shared__ float sm_w_exc[2048];
    __shared__ int   sm_w_cnt[2048];
    __shared__ float sm_bounds[4]; // [min_exc, max_exc, thresh, w_hi]
    __shared__ int   sm_sel_bytes;

    for (int lw = tid; lw < n_seq_w; lw += blockDim.x) {
        sm_w_exc[lw] = 0.0f;
        sm_w_cnt[lw] = 0;
    }
    __syncthreads();

    for (int i = b0 + tid; i < b1; i += blockDim.x) {
        int lw = d_byte_to_w[i] - w0;
        if (lw >= 0 && lw < n_seq_w) {
            float ref_nll = (float)d_ref_nll_u8[i] * (1.0f / 24.0f);
            float exc = student_nll[i] - ref_nll;
            atomicAdd(&sm_w_exc[lw], exc);
            atomicAdd(&sm_w_cnt[lw], 1);
        }
    }
    __syncthreads();

    for (int lw = tid; lw < n_seq_w; lw += blockDim.x) {
        int cnt = sm_w_cnt[lw];
        sm_w_exc[lw] = (cnt > 0) ? (sm_w_exc[lw] / (float)cnt) : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        float mn = sm_w_exc[0];
        float mx = sm_w_exc[0];
        for (int lw = 1; lw < n_seq_w; ++lw) {
            float v = sm_w_exc[lw];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        sm_bounds[0] = mn;
        sm_bounds[1] = mx;
    }
    __syncthreads();

    // 18-step parallel binary search for the byte-weighted `keep_frac` quantile threshold
    float lo = sm_bounds[0];
    float hi = sm_bounds[1];
    int target_sel = (int)floorf(keep_frac * (float)n_seq_b + 0.5f);
    for (int it = 0; it < 18; ++it) {
        float mid = 0.5f * (lo + hi);
        if (tid == 0) sm_sel_bytes = 0;
        __syncthreads();

        int local_cnt = 0;
        for (int lw = tid; lw < n_seq_w; lw += blockDim.x) {
            if (sm_w_exc[lw] >= mid) {
                local_cnt += sm_w_cnt[lw];
            }
        }
        if (local_cnt > 0) {
            atomicAdd(&sm_sel_bytes, local_cnt);
        }
        __syncthreads();

        if (sm_sel_bytes >= target_sel) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    float thresh = lo;
    if (tid == 0) sm_sel_bytes = 0;
    __syncthreads();

    int local_final = 0;
    for (int lw = tid; lw < n_seq_w; lw += blockDim.x) {
        if (sm_w_exc[lw] >= thresh) {
            local_final += sm_w_cnt[lw];
        }
    }
    if (local_final > 0) {
        atomicAdd(&sm_sel_bytes, local_final);
    }
    __syncthreads();

    if (tid == 0) {
        float p_sel = (float)sm_sel_bytes / (float)n_seq_b;
        sm_bounds[2] = thresh;
        if (p_sel <= 1e-4f || p_sel >= 0.9999f) {
            sm_bounds[3] = -1.0f; // sentinel for uniform 1.0
        } else {
            sm_bounds[3] = (1.0f - (1.0f - p_sel) * w_floor) / p_sel;
        }
    }
    __syncthreads();

    float th = sm_bounds[2];
    float w_hi_val = sm_bounds[3];
    for (int i = b0 + tid; i < b1; i += blockDim.x) {
        float w = 1.0f;
        if (w_hi_val >= 0.0f) {
            int lw = d_byte_to_w[i] - w0;
            bool sel = (lw >= 0 && lw < n_seq_w && sm_w_exc[lw] >= th);
            w = sel ? w_hi_val : w_floor;
        }
        out_byte_weights[i] = w * inv_total;
    }
}

__global__ void k_g02_cb_nibble_dfa_ce_weighted_fwd_bwd_f32(
    const float* __restrict__ s_byte,         // [N, d1]
    const uint8_t* __restrict__ targets,      // [N]
    const uint8_t* __restrict__ dfa_states,   // [N]
    const float* __restrict__ w_hi,           // [16, d1]
    const float* __restrict__ w_lo,           // [256, d1]
    const float* __restrict__ d_byte_weights, // [N] (sum == 1.0 across batch)
    float dfa_penalty,
    int compute_grad,
    float* __restrict__ ds_byte,              // [N, d1]
    float* __restrict__ dw_hi,                // [16, d1]
    float* __restrict__ dw_lo,                // [256, d1]
    double* __restrict__ nll_sum,             // [1] TRUE UNWEIGHTED NLL sum (nats)
    int n_bytes,
    int d1)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int warp_in_blk = threadIdx.x >> 5;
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
        float g_scale = d_byte_weights[warp_id];
        float dl_hi[16];
        float dl_lo[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            dl_hi[k] = (p_hi[k] - ((k == hi_tgt) ? 1.0f : 0.0f)) * g_scale;
            dl_lo[k] = (p_lo[k] - ((k == lo_tgt) ? 1.0f : 0.0f)) * g_scale;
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
