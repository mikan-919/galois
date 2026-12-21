#pragma once
#include "00/common.cuh"

// =============================================================================
// Galois-02 Coarse-Core Fine-Grained Aux-Loss-Free `1 Shared + E Routed Top-2`
// Dropless Strided-Batched BF16 Tensor-Core / FP32 `ReLU²` MoE FFN
// =============================================================================

static constexpr int G02_MAX_MOE_EXPERTS = 32;
static constexpr int G02_MOE_WCACHE_SLOTS = 32;
static constexpr int G02_MAX_MOE_BLOCKS = 16;

struct G02MoeBf16CacheSlot {
    const float*   src_ptr;
    size_t         n_elems;
    uint64_t       epoch;
    uint64_t       last_use;
    __nv_bfloat16* bf16_ptr;
    size_t         cap_elems;
};

static G02MoeBf16CacheSlot g_g02_moe_wcache[G02_MOE_WCACHE_SLOTS] = {};
static uint64_t            g_g02_moe_wclock = 1;
static uint64_t            g_g02_moe_wcache_epoch = 1;

static __nv_bfloat16* g_g02_moe_ws_x  = nullptr; static size_t g_g02_moe_ws_x_cap  = 0;
static __nv_bfloat16* g_g02_moe_ws_a  = nullptr; static size_t g_g02_moe_ws_a_cap  = 0;
static __nv_bfloat16* g_g02_moe_ws_dy = nullptr; static size_t g_g02_moe_ws_dy_cap = 0;
static __nv_bfloat16* g_g02_moe_ws_da = nullptr; static size_t g_g02_moe_ws_da_cap = 0;
static float*         g_g02_moe_ws_f1 = nullptr; static size_t g_g02_moe_ws_f1_cap = 0;
static float*         g_g02_moe_ws_f2 = nullptr; static size_t g_g02_moe_ws_f2_cap = 0;
static int32_t*       g_g02_moe_cnts  = nullptr;
static float*         g_g02_moe_load  = nullptr; // [G02_MAX_MOE_BLOCKS * (G02_MAX_MOE_EXPERTS + 1)]

static inline int32_t* get_g02_moe_cnts_dev() {
    if (g_g02_moe_cnts == nullptr) {
        cudaMalloc((void**)&g_g02_moe_cnts, (G02_MAX_MOE_EXPERTS + 2) * sizeof(int32_t));
    }
    return g_g02_moe_cnts;
}

static inline float* get_g02_moe_load_dev() {
    if (g_g02_moe_load == nullptr) {
        size_t n = G02_MAX_MOE_BLOCKS * (G02_MAX_MOE_EXPERTS + 1);
        cudaMalloc((void**)&g_g02_moe_load, n * sizeof(float));
        cudaMemsetAsync(g_g02_moe_load, 0, n * sizeof(float), 0);
    }
    return g_g02_moe_load;
}

__global__ void k_g02_moe_cast_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16_rn(src[idx]);
    }
}

static inline const __nv_bfloat16* g02_get_cached_moe_w_bf16(const float* src_ptr, size_t n_elems) {
    ++g_g02_moe_wclock;
    int hit = -1;
    int lru = 0;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < G02_MOE_WCACHE_SLOTS; ++i) {
        G02MoeBf16CacheSlot& s = g_g02_moe_wcache[i];
        if (s.src_ptr == src_ptr && s.n_elems == n_elems) {
            hit = i;
            break;
        }
        if (s.src_ptr == nullptr) {
            lru = i;
            oldest = 0;
        } else if (s.last_use < oldest) {
            oldest = s.last_use;
            lru = i;
        }
    }
    if (hit < 0) {
        hit = lru;
        G02MoeBf16CacheSlot& s = g_g02_moe_wcache[hit];
        s.src_ptr = src_ptr;
        s.n_elems = n_elems;
        s.epoch = 0;
    }
    G02MoeBf16CacheSlot& slot = g_g02_moe_wcache[hit];
    if (slot.epoch != g_g02_moe_wcache_epoch) {
        ensure_buf(slot.bf16_ptr, slot.cap_elems, n_elems);
        size_t blks = (n_elems + 255) / 256;
        k_g02_moe_cast_f32_to_bf16<<<(unsigned int)blks, 256>>>(src_ptr, slot.bf16_ptr, n_elems);
        slot.epoch = g_g02_moe_wcache_epoch;
    }
    slot.last_use = g_g02_moe_wclock;
    return slot.bf16_ptr;
}

__device__ __forceinline__ bool g02_moe_row_is_valid(
    const int32_t* __restrict__ d_seq_offs,
    int seq_len,
    int row)
{
    if (d_seq_offs == nullptr || seq_len <= 0) return true;
    int b = row / seq_len;
    int t = row % seq_len;
    int w_len = d_seq_offs[b + 1] - d_seq_offs[b];
    return (t < w_len);
}

// Aux-Loss-Free Top-2 Sigmoid Routing + Dropless Per-Expert Bucket Claiming:
//   - `s_e = sigmoid(r_logits[r, e])`
//   - Selection score `s_e + bias[e]` chooses top-2 experts `(e0, e1)` (`bias` excluded from gate values!)
//   - Normalized differentiable gate weights `g0 = s_e0 / (s_e0 + s_e1 + 1e-12)`, `g1 = s_e1 / (s_e0 + s_e1 + 1e-12)`
//   - Invalid (padded) rows get `e0 = -1, e1 = -1` and claim 0 expert slots!
__global__ void k_g02_moe_top2_route_f32(
    const float* __restrict__ r_logits,     // [rows, n_exp]
    const float* __restrict__ d_bias,       // [n_exp]
    const int32_t* __restrict__ d_seq_offs, // [batch + 1] or nullptr
    int32_t* __restrict__ top_idx_slot,     // [rows * 4]: (e0, slot0, e1, slot1)
    float* __restrict__ top_gate_sig,       // [rows * 4]: (g0, g1, s0, s1)
    int32_t* __restrict__ d_counts,         // [n_exp + 1], d_counts[n_exp] = max_count
    float* __restrict__ d_load_acc,         // [n_exp + 1] or nullptr
    int m_cap,
    int rows,
    int seq_len,
    int n_exp)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    if (!g02_moe_row_is_valid(d_seq_offs, seq_len, r)) {
        top_idx_slot[r * 4 + 0] = -1;
        top_idx_slot[r * 4 + 1] = 0;
        top_idx_slot[r * 4 + 2] = -1;
        top_idx_slot[r * 4 + 3] = 0;
        top_gate_sig[r * 4 + 0] = 0.0f;
        top_gate_sig[r * 4 + 1] = 0.0f;
        top_gate_sig[r * 4 + 2] = 0.0f;
        top_gate_sig[r * 4 + 3] = 0.0f;
        return;
    }

    const float* lr = r_logits + (size_t)r * n_exp;
    int e0 = 0, e1 = 1;
    float best0 = -1e30f, best1 = -1e30f;
    float sig0 = 0.5f, sig1 = 0.5f;

    for (int e = 0; e < n_exp; ++e) {
        float lg = fmaxf(-20.0f, fminf(20.0f, lr[e]));
        float s = 1.0f / (1.0f + expf(-lg));
        float sel = s + d_bias[e];
        if (sel > best0) {
            best1 = best0; e1 = e0; sig1 = sig0;
            best0 = sel;   e0 = e;  sig0 = s;
        } else if (sel > best1) {
            best1 = sel;   e1 = e;  sig1 = s;
        }
    }

    float denom = sig0 + sig1 + 1e-12f;
    float g0 = sig0 / denom;
    float g1 = sig1 / denom;

    int slot0 = atomicAdd(&d_counts[e0], 1);
    int slot1 = atomicAdd(&d_counts[e1], 1);
    if (m_cap > 0) {
        bool drop0 = (slot0 >= m_cap);
        bool drop1 = (slot1 >= m_cap);
        if (drop0 && !drop1) {
            e0 = e1;
            slot0 = slot1;
            sig0 = sig1;
            g0 = 1.0f;
            e1 = -1;
            slot1 = 0;
            g1 = 0.0f;
        } else if (!drop0 && drop1) {
            g0 = 1.0f;
            e1 = -1;
            slot1 = 0;
            g1 = 0.0f;
        } else if (drop0 && drop1) {
            e0 = -1;
            slot0 = 0;
            e1 = -1;
            slot1 = 0;
            g0 = 0.0f;
            g1 = 0.0f;
        }
    } else {
        int m_loc = (slot0 > slot1) ? (slot0 + 1) : (slot1 + 1);
        atomicMax(&d_counts[n_exp], m_loc);
    }

    if (d_load_acc != nullptr) {
        if (e0 >= 0) atomicAdd(&d_load_acc[e0], 1.0f);
        if (e1 >= 0) atomicAdd(&d_load_acc[e1], 1.0f);
        if (e0 >= 0 || e1 >= 0) atomicAdd(&d_load_acc[n_exp], 1.0f);
    }

    top_idx_slot[r * 4 + 0] = e0;
    top_idx_slot[r * 4 + 1] = slot0;
    top_idx_slot[r * 4 + 2] = e1;
    top_idx_slot[r * 4 + 3] = slot1;
    top_gate_sig[r * 4 + 0] = g0;
    top_gate_sig[r * 4 + 1] = g1;
    top_gate_sig[r * 4 + 2] = sig0;
    top_gate_sig[r * 4 + 3] = sig1;
}

template <typename OutT>
__global__ void k_g02_moe_pack_bkt(
    const float* __restrict__ h2,           // [rows, dim]
    const int32_t* __restrict__ top_idx_slot, // [rows * 4]
    OutT* __restrict__ x_bkt,               // [n_exp, m_cap, dim]
    int rows,
    int m_cap,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx >= total) return;

    int r = idx / dim;
    int d = idx % dim;
    int e0 = top_idx_slot[r * 4 + 0];
    if (e0 < 0) return;
    int s0 = top_idx_slot[r * 4 + 1];
    int e1 = top_idx_slot[r * 4 + 2];
    int s1 = top_idx_slot[r * 4 + 3];

    float v = h2[idx];
    OutT vo;
    if constexpr (sizeof(OutT) == 2) {
        vo = __float2bfloat16_rn(v);
    } else {
        vo = v;
    }
    x_bkt[((size_t)e0 * m_cap + s0) * dim + d] = vo;
    if (e1 >= 0) {
        x_bkt[((size_t)e1 * m_cap + s1) * dim + d] = vo;
    }
}

__global__ void k_g02_moe_relu2_f32(const float* __restrict__ u, float* __restrict__ a, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = u[idx];
        a[idx] = (v > 0.0f) ? (v * v) : 0.0f;
    }
}

__global__ void k_g02_moe_relu2_bwd_f32(
    const float* __restrict__ u,
    const float* __restrict__ da,
    float* __restrict__ du,
    size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = u[idx];
        du[idx] = (v > 0.0f) ? (2.0f * v * da[idx]) : 0.0f;
    }
}

__global__ void k_g02_moe_relu2_bf16(
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ a,
    size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = __bfloat162float(u[idx]);
        a[idx] = __float2bfloat16_rn((v > 0.0f) ? (v * v) : 0.0f);
    }
}

__global__ void k_g02_moe_relu2_bwd_fused_bf16(
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ da_in_du_out,
    __nv_bfloat16* __restrict__ a_out,
    size_t n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = __bfloat162float(u[idx]);
        float da = __bfloat162float(da_in_du_out[idx]);
        a_out[idx] = __float2bfloat16_rn((v > 0.0f) ? (v * v) : 0.0f);
        da_in_du_out[idx] = __float2bfloat16_rn((v > 0.0f) ? (2.0f * v * da) : 0.0f);
    }
}

// Adds weighted routed outputs `g0 * y_bkt[e0, s0] + g1 * y_bkt[e1, s1]` onto `y_inout` (`x_mid + y_shared`)
__global__ void k_g02_moe_combine_add_fwd_f32(
    const float* __restrict__ y_bkt,          // [n_exp, m_cap, dim]
    const int32_t* __restrict__ top_idx_slot, // [rows * 4]
    const float* __restrict__ top_gate_sig,   // [rows * 4]
    float* __restrict__ y_inout,              // [rows, dim]
    int rows,
    int m_cap,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx >= total) return;

    int r = idx / dim;
    int d = idx % dim;
    int e0 = top_idx_slot[r * 4 + 0];
    if (e0 < 0) return;
    int s0 = top_idx_slot[r * 4 + 1];
    int e1 = top_idx_slot[r * 4 + 2];
    int s1 = top_idx_slot[r * 4 + 3];

    float g0 = top_gate_sig[r * 4 + 0];
    float g1 = top_gate_sig[r * 4 + 1];
    float y0 = y_bkt[((size_t)e0 * m_cap + s0) * dim + d];
    float y1 = (e1 >= 0) ? y_bkt[((size_t)e1 * m_cap + s1) * dim + d] : 0.0f;
    y_inout[idx] += g0 * y0 + g1 * y1;
}

// Warp-parallel Combine Backward:
//   - Computes exact `dg0 = <dy, y0>`, `dg1 = <dy, y1>` -> `dr_logits [rows, n_exp]`
//   - Scatters `dy_bkt[e0, s0] = g0 * dy` and `dy_bkt[e1, s1] = g1 * dy` (1-to-1 collision-free!)
template <typename DyT>
__global__ void k_g02_moe_combine_bwd(
    const float* __restrict__ dy_out,         // [rows, dim]
    const float* __restrict__ y_bkt,          // [n_exp, m_cap, dim]
    const int32_t* __restrict__ top_idx_slot, // [rows * 4]
    const float* __restrict__ top_gate_sig,   // [rows * 4]
    DyT* __restrict__ dy_bkt,                 // [n_exp, m_cap, dim] (pre-zeroed)
    float* __restrict__ dr_logits,            // [rows, n_exp] (pre-zeroed)
    int rows,
    int m_cap,
    int dim,
    int n_exp)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;

    int e0 = top_idx_slot[warp_id * 4 + 0];
    if (e0 < 0) return;
    int s0 = top_idx_slot[warp_id * 4 + 1];
    int e1 = top_idx_slot[warp_id * 4 + 2];
    int s1 = top_idx_slot[warp_id * 4 + 3];

    float g0   = top_gate_sig[warp_id * 4 + 0];
    float g1   = top_gate_sig[warp_id * 4 + 1];
    float sig0 = top_gate_sig[warp_id * 4 + 2];
    float sig1 = top_gate_sig[warp_id * 4 + 3];

    const float* dy_row = dy_out + (size_t)warp_id * dim;
    const float* y0_row = y_bkt + ((size_t)e0 * m_cap + s0) * dim;
    const float* y1_row = (e1 >= 0) ? (y_bkt + ((size_t)e1 * m_cap + s1) * dim) : nullptr;
    DyT* dy0_dst = dy_bkt + ((size_t)e0 * m_cap + s0) * dim;
    DyT* dy1_dst = (e1 >= 0) ? (dy_bkt + ((size_t)e1 * m_cap + s1) * dim) : nullptr;

    float dg0 = 0.0f;
    float dg1 = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        float dy = dy_row[d];
        dg0 += dy * y0_row[d];
        if (y1_row != nullptr) dg1 += dy * y1_row[d];
        if constexpr (sizeof(DyT) == 2) {
            dy0_dst[d] = __float2bfloat16_rn(g0 * dy);
            if (dy1_dst != nullptr) dy1_dst[d] = __float2bfloat16_rn(g1 * dy);
        } else {
            dy0_dst[d] = g0 * dy;
            if (dy1_dst != nullptr) dy1_dst[d] = g1 * dy;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dg0 += __shfl_xor_sync(0xffffffffu, dg0, off);
        dg1 += __shfl_xor_sync(0xffffffffu, dg1, off);
    }

    if (lane == 0) {
        if (e1 >= 0) {
            float eps = 1e-12f;
            float denom = sig0 + sig1 + eps;
            float inv_d2 = 1.0f / (denom * denom);
            float dsig0 = (dg0 * (sig1 + eps) - dg1 * sig1) * inv_d2;
            float dsig1 = (dg1 * (sig0 + eps) - dg0 * sig0) * inv_d2;
            dr_logits[(size_t)warp_id * n_exp + e0] = dsig0 * sig0 * (1.0f - sig0);
            dr_logits[(size_t)warp_id * n_exp + e1] = dsig1 * sig1 * (1.0f - sig1);
        } else {
            dr_logits[(size_t)warp_id * n_exp + e0] = 0.0f;
        }
    }
}

__global__ void k_g02_moe_unpack_add_dx_f32(
    const float* __restrict__ dx_bkt,         // [n_exp, m_cap, dim]
    const float* __restrict__ dh_router,      // [rows, dim]
    const int32_t* __restrict__ top_idx_slot, // [rows * 4]
    float* __restrict__ dh2_inout,            // [rows, dim] (initialized to dh_shared)
    int rows,
    int m_cap,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx >= total) return;

    int r = idx / dim;
    int d = idx % dim;
    int e0 = top_idx_slot[r * 4 + 0];
    if (e0 < 0) return;
    int s0 = top_idx_slot[r * 4 + 1];
    int e1 = top_idx_slot[r * 4 + 2];
    int s1 = top_idx_slot[r * 4 + 3];

    float dx0 = dx_bkt[((size_t)e0 * m_cap + s0) * dim + d];
    float dx1 = (e1 >= 0) ? dx_bkt[((size_t)e1 * m_cap + s1) * dim + d] : 0.0f;
    dh2_inout[idx] += dh_router[idx] + dx0 + dx1;
}
