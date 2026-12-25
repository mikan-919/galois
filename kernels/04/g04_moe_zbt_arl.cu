// Galois-04 CUDA TU 3: Trunk Stage 2 & Stage 3 — Single-Router Cooldown `MES-MoE`
// (Counting-Sort Token Packing + `sm_120` BF16 Tensor-Core `cublasGemmEx` Grouped SwiGLU, NO FP8),
// `8 B/param` V-Free `RC-Muon` (FP32 Master + BF16 Momentum + BF16 View, 5-step Newton-Schulz, NO FP8),
// Key-Addressed Sparse-Slot `ZBT` in `null(P^T)` & `ARL` `R>=2` Exit/Compaction.
#include "00/common.cuh"

static constexpr int G04_MAX_EXPERTS = 32;

static int32_t* g04_get_moe_pinned_offs() {
    static int32_t* h_offs = nullptr;
    if (h_offs == nullptr) {
        cudaHostAlloc(&h_offs, (size_t)(G04_MAX_EXPERTS + 1) * sizeof(int32_t), cudaHostAllocDefault);
    }
    return h_offs;
}

static __global__ void k_g04_moe_route_top2_cooldown_f32(
    const float* __restrict__ logits,
    const float* __restrict__ dynamic_bias,
    float* __restrict__ used_history,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_gates,
    float* __restrict__ raw_sigs,
    int32_t* __restrict__ exp_counts,
    int rows,
    int n_exp,
    float gamma,
    float decay)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;

    int best0 = 0, best1 = (n_exp > 1) ? 1 : 0;
    float sc0 = -1e30f, sc1 = -1e30f;
    float sig0 = 0.5f, sig1 = 0.5f;

    for (int e = 0; e < n_exp; ++e) {
        size_t idx = (size_t)r * n_exp + e;
        float sig = 1.0f / (1.0f + expf(-logits[idx]));
        raw_sigs[idx] = sig;
        float score = sig - gamma * used_history[idx] + dynamic_bias[e];
        if (score > sc0) {
            sc1 = sc0;
            best1 = best0;
            sig1 = sig0;
            sc0 = score;
            best0 = e;
            sig0 = sig;
        } else if (score > sc1 && e != best0) {
            sc1 = score;
            best1 = e;
            sig1 = sig;
        }
    }

    float denom = sig0 + sig1 + 1e-6f;
    float g0 = sig0 / denom;
    float g1 = sig1 / denom;
    top_ids[r * 2] = best0;
    top_ids[r * 2 + 1] = best1;
    top_gates[r * 2] = g0;
    top_gates[r * 2 + 1] = g1;

    for (int e = 0; e < n_exp; ++e) {
        size_t idx = (size_t)r * n_exp + e;
        float hit = (e == best0 || e == best1) ? 1.0f : 0.0f;
        used_history[idx] = decay * used_history[idx] + hit;
    }
    atomicAdd(&exp_counts[best0], 1);
    atomicAdd(&exp_counts[best1], 1);
}

static __global__ void k_g04_moe_scan_offs_and_update_bias(
    const int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets, // [n_exp + 1]
    int32_t* __restrict__ exp_cursors, // [n_exp]
    float* __restrict__ dynamic_bias,
    int n_exp,
    int total_assignments,
    float bias_lr,
    int do_update_bias)
{
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < n_exp; ++e) {
            exp_offsets[e] = acc;
            exp_cursors[e] = acc;
            acc += exp_counts[e];
        }
        exp_offsets[n_exp] = acc;
    }
    int e = threadIdx.x;
    if (do_update_bias && dynamic_bias != nullptr && e < n_exp && total_assignments > 0) {
        float target = (float)total_assignments / (float)n_exp;
        float actual = (float)exp_counts[e];
        float diff = target - actual;
        float step = (diff > 0.5f) ? bias_lr : ((diff < -0.5f) ? -bias_lr : 0.0f);
        float b = dynamic_bias[e] + step;
        if (b > 0.5f) b = 0.5f;
        if (b < -0.5f) b = -0.5f;
        dynamic_bias[e] = b;
    }
}

static __global__ void k_g04_moe_assign_sorted_pos(
    const int32_t* __restrict__ top_ids, // [rows * 2]
    int32_t* __restrict__ exp_cursors,   // [n_exp]
    int32_t* __restrict__ sorted_pos,    // [rows * 2] -> dst index in packed buffer
    int total_slots)
{
    int rs = blockIdx.x * blockDim.x + threadIdx.x;
    if (rs >= total_slots) return;
    int e = top_ids[rs];
    sorted_pos[rs] = atomicAdd(&exp_cursors[e], 1);
}

static __global__ void k_g04_moe_gather_packed_f32(
    const float* __restrict__ h_norm,     // [rows, d]
    const int32_t* __restrict__ sorted_pos, // [rows * 2]
    float* __restrict__ h_packed,         // [rows * 2, d]
    int total_slots,
    int d)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = total_slots * d;
    if (idx >= total) return;
    int rs = idx / d;
    int col = idx % d;
    int r = rs >> 1;
    int dst = sorted_pos[rs];
    h_packed[(size_t)dst * d + col] = h_norm[(size_t)r * d + col];
}

static __global__ void k_g04_moe_swiglu_fwd_f32(
    const float* __restrict__ gu, // [M, 2 * inter]
    float* __restrict__ act,      // [M, inter]
    int m_rows,
    int inter)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m_rows * inter;
    if (idx >= total) return;
    int r = idx / inter;
    int c = idx % inter;
    float g = gu[(size_t)r * (2 * inter) + c];
    float u = gu[(size_t)r * (2 * inter) + inter + c];
    float silu_g = g / (1.0f + expf(-g));
    act[idx] = silu_g * u;
}

static __global__ void k_g04_moe_swiglu_bwd_f32(
    const float* __restrict__ gu,    // [M, 2 * inter]
    const float* __restrict__ d_act, // [M, inter]
    float* __restrict__ d_gu,        // [M, 2 * inter]
    int m_rows,
    int inter)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m_rows * inter;
    if (idx >= total) return;
    int r = idx / inter;
    int c = idx % inter;
    float g = gu[(size_t)r * (2 * inter) + c];
    float u = gu[(size_t)r * (2 * inter) + inter + c];
    float da = d_act[idx];
    float sig = 1.0f / (1.0f + expf(-g));
    float silu_g = g * sig;
    float dsilu = sig * (1.0f + g * (1.0f - sig));
    d_gu[(size_t)r * (2 * inter) + c] = da * u * dsilu;
    d_gu[(size_t)r * (2 * inter) + inter + c] = da * silu_g;
}

// Deterministic zero-atomic weighted combine:
// `routed_out[r, c] = g0 * out_packed[pos0, c] + g1 * out_packed[pos1, c]`
static __global__ void k_g04_moe_combine_top2_f32(
    const float* __restrict__ out_packed,   // [rows * 2, d]
    const int32_t* __restrict__ sorted_pos, // [rows * 2]
    const float* __restrict__ top_gates,    // [rows * 2]
    float* __restrict__ routed_out,         // [rows, d]
    int rows,
    int d)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * d;
    if (idx >= total) return;
    int r = idx / d;
    int c = idx % d;
    int p0 = sorted_pos[r * 2];
    int p1 = sorted_pos[r * 2 + 1];
    float g0 = top_gates[r * 2];
    float g1 = top_gates[r * 2 + 1];
    routed_out[idx] = g0 * out_packed[(size_t)p0 * d + c] + g1 * out_packed[(size_t)p1 * d + c];
}

// Backward through weighted combine: produces `d_out_packed[pos, :]` and `d_top_gates[rs]` (zero atomics!)
static __global__ void k_g04_moe_uncombine_bwd_f32(
    const float* __restrict__ d_routed_out, // [rows, d]
    const float* __restrict__ out_packed,   // [rows * 2, d]
    const int32_t* __restrict__ sorted_pos, // [rows * 2]
    const float* __restrict__ top_gates,    // [rows * 2]
    float* __restrict__ d_out_packed,       // [rows * 2, d]
    float* __restrict__ d_top_gates,        // [rows * 2]
    int total_slots,
    int d)
{
    int rs = blockIdx.x;
    if (rs >= total_slots) return;
    int r = rs >> 1;
    int pos = sorted_pos[rs];
    float gw = top_gates[rs];

    const float* dy = d_routed_out + (size_t)r * d;
    const float* op = out_packed + (size_t)pos * d;
    float* dop = d_out_packed + (size_t)pos * d;

    float dot_part = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float g = dy[c];
        dot_part += g * op[c];
        dop[c] = gw * g;
    }
    float dot_tot = block_reduce_sum(dot_part);
    if (threadIdx.x == 0) d_top_gates[rs] = dot_tot;
}

// Deterministic zero-atomic input grad combine: `dh_norm[r, c] += dh_packed[pos0, c] + dh_packed[pos1, c]`
static __global__ void k_g04_moe_accum_dh_f32(
    const float* __restrict__ dh_packed,    // [rows * 2, d]
    const int32_t* __restrict__ sorted_pos, // [rows * 2]
    float* __restrict__ dh_norm_accum,      // [rows, d]
    int rows,
    int d)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * d;
    if (idx >= total) return;
    int r = idx / d;
    int c = idx % d;
    int p0 = sorted_pos[r * 2];
    int p1 = sorted_pos[r * 2 + 1];
    dh_norm_accum[idx] += dh_packed[(size_t)p0 * d + c] + dh_packed[(size_t)p1 * d + c];
}

static __global__ void k_g04_moe_router_bwd_f32(
    const float* __restrict__ raw_sigs,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ d_top_gates,
    float* __restrict__ d_logits,
    int rows,
    int n_exp)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    for (int e = 0; e < n_exp; ++e) {
        d_logits[(size_t)r * n_exp + e] = 0.0f;
    }
    int e0 = top_ids[r * 2];
    int e1 = top_ids[r * 2 + 1];
    float s0 = raw_sigs[(size_t)r * n_exp + e0];
    float s1 = raw_sigs[(size_t)r * n_exp + e1];
    float dg0 = d_top_gates[r * 2];
    float dg1 = d_top_gates[r * 2 + 1];
    float denom = s0 + s1 + 1e-6f;
    float inv_d2 = 1.0f / (denom * denom);
    float ds0 = (dg0 * (s1 + 1e-6f) - dg1 * s0) * inv_d2;
    float ds1 = (dg1 * (s0 + 1e-6f) - dg0 * s1) * inv_d2;
    d_logits[(size_t)r * n_exp + e0] = ds0 * s0 * (1.0f - s0);
    if (e1 != e0) {
        d_logits[(size_t)r * n_exp + e1] = ds1 * s1 * (1.0f - s1);
    }
}

static __global__ void k_g04_muon_mom_update_norm_bf16(
    __nv_bfloat16* __restrict__ mom_bf16,
    const float* __restrict__ grad_f32,
    float* __restrict__ x_work_f32,
    float* __restrict__ norm_sq_out,
    int n,
    float beta,
    float grad_scale)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float sq = 0.0f;
    if (idx < n) {
        float m_old = __bfloat162float(mom_bf16[idx]);
        float m_new = beta * m_old + (1.0f - beta) * (grad_f32[idx] * grad_scale);
        __nv_bfloat16 mb = __float2bfloat16_rn(m_new);
        mom_bf16[idx] = mb;
        float mf = __bfloat162float(mb);
        x_work_f32[idx] = mf;
        sq = mf * mf;
    }
    float bsum = block_reduce_sum(sq);
    if (threadIdx.x == 0) atomicAdd(norm_sq_out, bsum);
}

static __global__ void k_g04_muon_scale_to_bf16(
    const float* __restrict__ src_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    const float* __restrict__ norm_sq_dev,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float nsq = *norm_sq_dev;
    if (!(nsq > 1e-24f)) {
        dst_bf16[idx] = __float2bfloat16_rn(0.0f);
        return;
    }
    // 1.03x norm margin ensures ||X_0||_2 <= 0.97 strictly inside NS5 convergence basin even after BF16 rounding!
    float inv_n = rsqrtf(nsq * 1.0609f + 1e-12f);
    dst_bf16[idx] = __float2bfloat16_rn(src_f32[idx] * inv_n);
}

static __global__ void k_g04_muon_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16_rn(src[idx]);
}

static __global__ void k_g04_muon_ns_poly_bf16(
    const __nv_bfloat16* __restrict__ a_bf16,
    const float* __restrict__ a2_f32,
    __nv_bfloat16* __restrict__ b_bf16_out,
    int total_elems,
    float b_coeff,
    float c_coeff)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    float val = b_coeff * __bfloat162float(a_bf16[idx]) + c_coeff * a2_f32[idx];
    b_bf16_out[idx] = __float2bfloat16_rn(val);
}

static __global__ void k_g04_muon_batched_mom_norm_bf16(
    __nv_bfloat16* const* __restrict__ mom_ptrs,
    const float* const* __restrict__ grad_ptrs,
    float* __restrict__ x_work_f32,
    float* __restrict__ norm_sq_arr,
    int n,
    float beta,
    float grad_scale)
{
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float sq = 0.0f;
    if (idx < n) {
        __nv_bfloat16* mom = mom_ptrs[b];
        const float* grad = grad_ptrs[b];
        float m_old = __bfloat162float(mom[idx]);
        float m_new = beta * m_old + (1.0f - beta) * (grad[idx] * grad_scale);
        __nv_bfloat16 mb = __float2bfloat16_rn(m_new);
        mom[idx] = mb;
        float mf = __bfloat162float(mb);
        x_work_f32[(size_t)b * n + idx] = mf;
        sq = mf * mf;
    }
    float bsum = block_reduce_sum(sq);
    if (threadIdx.x == 0) atomicAdd(&norm_sq_arr[b], bsum);
}

static __global__ void k_g04_muon_batched_scale_to_bf16(
    const float* __restrict__ src_f32,
    __nv_bfloat16* __restrict__ dst_bf16,
    const float* __restrict__ norm_sq_arr,
    int n)
{
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float nsq = norm_sq_arr[b];
    size_t off = (size_t)b * n + idx;
    if (!(nsq > 1e-24f)) {
        dst_bf16[off] = __float2bfloat16_rn(0.0f);
        return;
    }
    float inv_n = rsqrtf(nsq * 1.0609f + 1e-12f);
    dst_bf16[off] = __float2bfloat16_rn(src_f32[off] * inv_n);
}

static __global__ void k_g04_muon_batched_apply_master_view_bf16(
    float* const* __restrict__ master_ptrs,
    __nv_bfloat16* const* __restrict__ view_ptrs,
    const __nv_bfloat16* __restrict__ ortho_bf16,
    int n,
    float lr,
    float wd,
    float rms_scale)
{
    int b = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float* master = master_ptrs[b];
    __nv_bfloat16* view = view_ptrs[b];
    float w = master[idx];
    float u = __bfloat162float(ortho_bf16[(size_t)b * n + idx]);
    float w_new = w * (1.0f - lr * wd) - lr * rms_scale * u;
    master[idx] = w_new;
    view[idx] = __float2bfloat16_rn(w_new);
}

static __global__ void k_g04_muon_axpy_to_bf16(
    const __nv_bfloat16* __restrict__ x_old,
    const float* __restrict__ bx_f32,
    __nv_bfloat16* __restrict__ x_new,
    int n,
    float a_coeff)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = a_coeff * __bfloat162float(x_old[idx]) + bx_f32[idx];
    x_new[idx] = __float2bfloat16_rn(v);
}

static __global__ void k_g04_muon_apply_master_and_view_bf16(
    float* __restrict__ master_f32,
    __nv_bfloat16* __restrict__ view_bf16,
    const __nv_bfloat16* __restrict__ ortho_bf16,
    int n,
    float lr,
    float wd,
    float rms_scale)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float w = master_f32[idx];
    float u = __bfloat162float(ortho_bf16[idx]);
    float w_new = w * (1.0f - lr * wd) - lr * rms_scale * u;
    master_f32[idx] = w_new;
    view_bf16[idx] = __float2bfloat16_rn(w_new);
}

static __global__ void k_g04_zbt_nullspace_delta_write_f32(
    const float* __restrict__ p_basis,
    const float* __restrict__ v_write,
    float* __restrict__ slot_vals,
    int slot_idx,
    int dim,
    int r_prot,
    float alpha,
    float beta)
{
    extern __shared__ float smem_zbt[];
    const float* v = v_write;

    for (int c = threadIdx.x; c < r_prot; c += blockDim.x) {
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) {
            dot += p_basis[(size_t)d * r_prot + c] * v[d];
        }
        smem_zbt[c] = dot;
    }
    __syncthreads();

    float* slot = slot_vals + (size_t)slot_idx * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float proj = 0.0f;
        for (int c = 0; c < r_prot; ++c) {
            proj += p_basis[(size_t)d * r_prot + c] * smem_zbt[c];
        }
        float v_perp = v[d] - proj;
        float old_s = slot[d];
        slot[d] = alpha * old_s + beta * (v_perp - alpha * old_s);
    }
}

static __global__ void k_g04_arl_gather_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ indices,
    float* __restrict__ dst,
    int n_idx,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_idx * dim;
    if (idx >= total) return;
    int row = idx / dim;
    int d = idx % dim;
    int src_row = indices[row];
    dst[idx] = src[(size_t)src_row * dim + d];
}

static __global__ void k_g04_arl_scatter_add_rows_f32(
    const float* __restrict__ src,
    const int32_t* __restrict__ indices,
    float* __restrict__ dst,
    int n_idx,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_idx * dim;
    if (idx >= total) return;
    int row = idx / dim;
    int d = idx % dim;
    int dst_row = indices[row];
    atomicAdd(&dst[(size_t)dst_row * dim + d], src[idx]);
}

static __global__ void k_g04_arl_scale_rows_f32(
    const float* __restrict__ src,
    const float* __restrict__ row_scales,
    float* __restrict__ dst,
    int rows,
    int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx >= total) return;
    int r = idx / dim;
    dst[idx] = row_scales[r] * src[idx];
}

static __global__ void k_g04_arl_gate_bwd_rows_f32(
    const float* __restrict__ d_out,
    const float* __restrict__ raw_delta,
    const float* __restrict__ row_scales,
    float* __restrict__ d_raw_delta_out,
    float* __restrict__ d_scales_out,
    int rows,
    int dim)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    float alpha = row_scales[r];
    float acc = 0.0f;
    size_t base = (size_t)r * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float dy = d_out[base + d];
        d_raw_delta_out[base + d] = alpha * dy;
        acc += dy * raw_delta[base + d];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    __shared__ float wsum[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) wsum[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        int n_warps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < n_warps; ++w) total += wsum[w];
        d_scales_out[r] = total;
    }
}

static __global__ void k_g04_arl_row_l2norm_f32(
    const float* __restrict__ d_commit_active,
    float* __restrict__ row_norms_out,
    int rows,
    int dim)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    float sq = 0.0f;
    size_t base = (size_t)r * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = d_commit_active[base + d];
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xffffffffu, sq, off);
    }
    __shared__ float wsum[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) wsum[wid] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        int n_warps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < n_warps; ++w) total += wsum[w];
        row_norms_out[r] = sqrtf(total + 1e-20f);
    }
}

static __global__ void k_g04_arl_zscore_bce_f32(
    const float* __restrict__ row_norms,
    const float* __restrict__ arl_raw_logits,
    float* __restrict__ d_arl_toll_out,
    int rows,
    float toll_scale)
{
    int tid = threadIdx.x;
    float sum1 = 0.0f;
    for (int r = tid; r < rows; r += blockDim.x) {
        sum1 += row_norms[r];
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum1 += __shfl_down_sync(0xffffffffu, sum1, off);
    }
    __shared__ float s_buf[8];
    __shared__ float s_mu;
    __shared__ float s_var;
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) s_buf[wid] = sum1;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_mu = tot / (float)(rows > 0 ? rows : 1);
    }
    __syncthreads();

    float mu = s_mu;
    float sum2 = 0.0f;
    for (int r = tid; r < rows; r += blockDim.x) {
        float d = row_norms[r] - mu;
        sum2 += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum2 += __shfl_down_sync(0xffffffffu, sum2, off);
    }
    if (lane == 0) s_buf[wid] = sum2;
    __syncthreads();
    if (tid == 0) {
        float tot2 = 0.0f;
        for (int w = 0; w < 8; ++w) tot2 += s_buf[w];
        s_var = tot2 / (float)(rows > 0 ? rows : 1);
    }
    __syncthreads();

    float var = s_var;
    if (rows < 2 || toll_scale <= 0.0f || var <= 1e-20f) {
        for (int r = tid; r < rows; r += blockDim.x) {
            d_arl_toll_out[r] = 0.0f;
        }
        return;
    }
    float inv_std = rsqrtf(var + 1e-16f);
    float scale = toll_scale / (float)rows;
    for (int r = tid; r < rows; r += blockDim.x) {
        float z = fminf(fmaxf((row_norms[r] - mu) * inv_std, -4.0f), 4.0f);
        float target_cont = 1.0f / (1.0f + expf(-1.25f * z));
        float u = fminf(fmaxf(arl_raw_logits[r], -15.0f), 15.0f);
        float p_raw = 1.0f / (1.0f + expf(-u));
        d_arl_toll_out[r] = scale * (p_raw - target_cont);
    }
}

static __global__ void k_g04_elemwise_mul_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = a[idx] * b[idx];
}

extern "C" {

int g04_moe_zbt_arl_tu_ready(void) {
    return 1;
}

void g04_elemwise_mul_f32(const float* a, const float* b, float* out, int n) {
    if (n <= 0) return;
    k_g04_elemwise_mul_f32<<<(n + 255) / 256, 256>>>(a, b, out, n);
}

// Device-resident Single-Router Top-2 Cooldown + Counting-Sort Token Packing:
// Writes `sorted_pos` [rows * 2] and `exp_offsets_dev` [n_exp + 1] completely on GPU!
void g04_moe_route_cooldown_and_sort_f32(
    const float* logits,
    const float* dynamic_bias,
    float* used_history,
    int32_t* top_ids,
    float* top_gates,
    float* raw_sigs,
    int32_t* sorted_pos,
    int32_t* exp_offsets_dev,
    float* dynamic_bias_mut,
    int rows,
    int n_exp,
    float gamma,
    float decay,
    float bias_lr,
    int update_bias)
{
    if (rows <= 0 || n_exp <= 0 || n_exp > G04_MAX_EXPERTS) return;
    int32_t* d_counts = static_cast<int32_t*>(pool_alloc((size_t)n_exp * sizeof(int32_t)));
    int32_t* d_cursors = static_cast<int32_t*>(pool_alloc((size_t)n_exp * sizeof(int32_t)));
    cudaMemset(d_counts, 0, (size_t)n_exp * sizeof(int32_t));

    k_g04_moe_route_top2_cooldown_f32<<<(rows + 127) / 128, 128>>>(
        logits, dynamic_bias, used_history, top_ids, top_gates, raw_sigs, d_counts,
        rows, n_exp, gamma, decay);

    k_g04_moe_scan_offs_and_update_bias<<<1, 32>>>(
        d_counts, exp_offsets_dev, d_cursors, dynamic_bias_mut,
        n_exp, rows * 2, bias_lr, update_bias);

    int total_slots = rows * 2;
    k_g04_moe_assign_sorted_pos<<<(total_slots + 127) / 128, 128>>>(
        top_ids, d_cursors, sorted_pos, total_slots);

    pool_free(d_counts);
    pool_free(d_cursors);
}

void g04_moe_router_bwd_f32(
    const float* raw_sigs,
    const int32_t* top_ids,
    const float* d_top_gates,
    float* d_logits,
    int rows,
    int n_exp)
{
    if (rows <= 0 || n_exp <= 0) return;
    k_g04_moe_router_bwd_f32<<<(rows + 127) / 128, 128>>>(
        raw_sigs, top_ids, d_top_gates, d_logits, rows, n_exp);
}

// High-Throughput Grouped BF16 Tensor-Core SwiGLU Forward (`cublasGemmEx` via `galois_cuda_linear_f32`, NO FP8).
// Expert weights follow `backend::linear` row-major `[out, in]` convention:
//   - `w_gate_up`: `[n_exp, 2 * inter, d]`
//   - `w_down`   : `[n_exp, d, inter]`
void g04_moe_grouped_tc_swiglu_fwd(
    const float* h_norm,
    const int32_t* sorted_pos,
    const int32_t* exp_offsets_dev,
    const float* top_gates,
    const float* w_gate_up,
    const float* w_down,
    float* gu_packed_out,   // [rows * 2, 2 * inter]
    float* out_packed_out,  // [rows * 2, d]
    int32_t* host_offs_out, // [n_exp + 1]
    float* routed_out,      // [rows, d]
    int rows,
    int n_exp,
    int d,
    int inter)
{
    if (rows <= 0 || n_exp <= 0) return;
    int total_slots = rows * 2;
    int tot_hd = total_slots * d;
    float* h_packed = static_cast<float*>(pool_alloc((size_t)tot_hd * sizeof(float)));
    k_g04_moe_gather_packed_f32<<<(tot_hd + 255) / 256, 256>>>(
        h_norm, sorted_pos, h_packed, total_slots, d);

    int32_t* pinned_offs = g04_get_moe_pinned_offs();
    size_t offs_bytes = (size_t)(n_exp + 1) * sizeof(int32_t);
    cudaMemcpyAsync(pinned_offs, exp_offsets_dev, offs_bytes, cudaMemcpyDeviceToHost, 0);
    cudaStreamSynchronize(0);
    memcpy(host_offs_out, pinned_offs, offs_bytes);

    for (int e = 0; e < n_exp; ++e) {
        int off = host_offs_out[e];
        int m_e = host_offs_out[e + 1] - off;
        if (m_e <= 0) continue;
        const float* w_gu_e = w_gate_up + (size_t)e * (2 * inter) * d;
        galois_cuda_linear_f32(
            h_packed + (size_t)off * d,
            w_gu_e,
            gu_packed_out + (size_t)off * (2 * inter),
            m_e,
            d,
            2 * inter);
    }
    pool_free(h_packed);

    int tot_inter = total_slots * inter;
    float* act_packed = static_cast<float*>(pool_alloc((size_t)tot_inter * sizeof(float)));
    k_g04_moe_swiglu_fwd_f32<<<(tot_inter + 255) / 256, 256>>>(
        gu_packed_out, act_packed, total_slots, inter);

    for (int e = 0; e < n_exp; ++e) {
        int off = host_offs_out[e];
        int m_e = host_offs_out[e + 1] - off;
        if (m_e <= 0) continue;
        const float* w_dn_e = w_down + (size_t)e * d * inter;
        galois_cuda_linear_f32(
            act_packed + (size_t)off * inter,
            w_dn_e,
            out_packed_out + (size_t)off * d,
            m_e,
            inter,
            d);
    }
    pool_free(act_packed);

    int tot_rd = rows * d;
    k_g04_moe_combine_top2_f32<<<(tot_rd + 255) / 256, 256>>>(
        out_packed_out, sorted_pos, top_gates, routed_out, rows, d);
}

void g04_moe_grouped_tc_swiglu_bwd(
    const float* h_norm,
    const float* gu_packed,
    const float* out_packed,
    const int32_t* sorted_pos,
    const int32_t* host_offs,
    const float* top_gates,
    const float* w_gate_up,
    const float* w_down,
    const float* d_routed_out,
    float* dh_norm_accum,
    float* d_top_gates,
    float* dw_gate_up,
    float* dw_down,
    int rows,
    int n_exp,
    int d,
    int inter)
{
    if (rows <= 0 || n_exp <= 0) return;
    int total_slots = rows * 2;
    int tot_inter = total_slots * inter;
    int tot_hd = total_slots * d;

    float* d_out_packed = static_cast<float*>(pool_alloc((size_t)tot_hd * sizeof(float)));
    float* act_packed = static_cast<float*>(pool_alloc((size_t)tot_inter * sizeof(float)));
    float* d_act_packed = static_cast<float*>(pool_alloc((size_t)tot_inter * sizeof(float)));

    k_g04_moe_uncombine_bwd_f32<<<total_slots, 128>>>(
        d_routed_out, out_packed, sorted_pos, top_gates, d_out_packed, d_top_gates, total_slots, d);
    k_g04_moe_swiglu_fwd_f32<<<(tot_inter + 255) / 256, 256>>>(
        gu_packed, act_packed, total_slots, inter);

    for (int e = 0; e < n_exp; ++e) {
        int off = host_offs[e];
        int m_e = host_offs[e + 1] - off;
        if (m_e <= 0) continue;
        const float* w_dn_e = w_down + (size_t)e * d * inter;
        float* dw_dn_e = dw_down + (size_t)e * d * inter;
        galois_cuda_linear_bwd_accum_f32(
            d_out_packed + (size_t)off * d,
            act_packed + (size_t)off * inter,
            w_dn_e,
            d_act_packed + (size_t)off * inter,
            dw_dn_e,
            m_e,
            inter,
            d,
            0.0f);
    }
    pool_free(d_out_packed);
    pool_free(act_packed);

    float* d_gu_packed = static_cast<float*>(pool_alloc((size_t)total_slots * 2 * inter * sizeof(float)));
    k_g04_moe_swiglu_bwd_f32<<<(tot_inter + 255) / 256, 256>>>(
        gu_packed, d_act_packed, d_gu_packed, total_slots, inter);
    pool_free(d_act_packed);

    float* h_packed = static_cast<float*>(pool_alloc((size_t)tot_hd * sizeof(float)));
    float* dh_packed = static_cast<float*>(pool_alloc((size_t)tot_hd * sizeof(float)));
    k_g04_moe_gather_packed_f32<<<(tot_hd + 255) / 256, 256>>>(
        h_norm, sorted_pos, h_packed, total_slots, d);

    for (int e = 0; e < n_exp; ++e) {
        int off = host_offs[e];
        int m_e = host_offs[e + 1] - off;
        if (m_e <= 0) continue;
        const float* w_gu_e = w_gate_up + (size_t)e * (2 * inter) * d;
        float* dw_gu_e = dw_gate_up + (size_t)e * (2 * inter) * d;
        galois_cuda_linear_bwd_accum_f32(
            d_gu_packed + (size_t)off * (2 * inter),
            h_packed + (size_t)off * d,
            w_gu_e,
            dh_packed + (size_t)off * d,
            dw_gu_e,
            m_e,
            d,
            2 * inter,
            0.0f);
    }
    pool_free(d_gu_packed);
    pool_free(h_packed);

    int tot_rd = rows * d;
    k_g04_moe_accum_dh_f32<<<(tot_rd + 255) / 256, 256>>>(
        dh_packed, sorted_pos, dh_norm_accum, rows, d);
    pool_free(dh_packed);
}

void g04_muon_vfree_ns5_step_bf16(
    float* master_f32,
    const float* grad_f32,
    void* mom_bf16_packed,
    void* view_bf16_packed,
    int rows,
    int cols,
    float lr,
    float beta,
    float wd,
    float grad_scale)
{
    int n = rows * cols;
    if (n <= 0) return;
    __nv_bfloat16* mom_bf16 = static_cast<__nv_bfloat16*>(mom_bf16_packed);
    __nv_bfloat16* view_bf16 = static_cast<__nv_bfloat16*>(view_bf16_packed);

    int side = (rows <= cols) ? rows : cols;
    float* x_f32 = static_cast<float*>(pool_alloc((size_t)n * sizeof(float)));
    float* norm_sq = static_cast<float*>(pool_alloc(sizeof(float)));
    __nv_bfloat16* x_bf16 = static_cast<__nv_bfloat16*>(pool_alloc((size_t)n * sizeof(__nv_bfloat16)));
    __nv_bfloat16* x_next_bf16 = static_cast<__nv_bfloat16*>(pool_alloc((size_t)n * sizeof(__nv_bfloat16)));
    float* a_f32 = static_cast<float*>(pool_alloc((size_t)side * side * sizeof(float)));
    __nv_bfloat16* a_bf16 = static_cast<__nv_bfloat16*>(pool_alloc((size_t)side * side * sizeof(__nv_bfloat16)));
    float* a2_f32 = static_cast<float*>(pool_alloc((size_t)side * side * sizeof(float)));
    __nv_bfloat16* b_bf16 = static_cast<__nv_bfloat16*>(pool_alloc((size_t)side * side * sizeof(__nv_bfloat16)));

    cudaMemset(norm_sq, 0, sizeof(float));
    k_g04_muon_mom_update_norm_bf16<<<(n + 255) / 256, 256>>>(
        mom_bf16, grad_f32, x_f32, norm_sq, n, beta, grad_scale);
    k_g04_muon_scale_to_bf16<<<(n + 255) / 256, 256>>>(x_f32, x_bf16, norm_sq, n);

    const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    const float one = 1.0f, zero = 0.0f;
    cublasHandle_t h = get_cublas();
    int side2 = side * side;

    for (int step = 0; step < 5; ++step) {
        if (rows <= cols) {
            cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, &one,
                x_bf16, CUDA_R_16BF, cols, x_bf16, CUDA_R_16BF, cols, &zero,
                a_f32, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            cublasGemmEx(
                h, CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, &one,
                x_bf16, CUDA_R_16BF, cols, x_bf16, CUDA_R_16BF, cols, &zero,
                a_f32, CUDA_R_32F, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        k_g04_muon_f32_to_bf16<<<(side2 + 255) / 256, 256>>>(a_f32, a_bf16, side2);
        cublasGemmEx(
            h, CUBLAS_OP_N, CUBLAS_OP_N, side, side, side, &one,
            a_bf16, CUDA_R_16BF, side, a_bf16, CUDA_R_16BF, side, &zero,
            a2_f32, CUDA_R_32F, side, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_g04_muon_ns_poly_bf16<<<(side2 + 255) / 256, 256>>>(
            a_bf16, a2_f32, b_bf16, side2, ns_b, ns_c);

        if (rows <= cols) {
            cublasGemmEx(
                h, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, &one,
                x_bf16, CUDA_R_16BF, cols, b_bf16, CUDA_R_16BF, rows, &zero,
                x_f32, CUDA_R_32F, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            cublasGemmEx(
                h, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, &one,
                b_bf16, CUDA_R_16BF, cols, x_bf16, CUDA_R_16BF, cols, &zero,
                x_f32, CUDA_R_32F, cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
        k_g04_muon_axpy_to_bf16<<<(n + 255) / 256, 256>>>(
            x_bf16, x_f32, x_next_bf16, n, ns_a);
        __nv_bfloat16* tmp = x_bf16;
        x_bf16 = x_next_bf16;
        x_next_bf16 = tmp;
    }

    float rms_scale = 0.2f * sqrtf((float)((rows > cols) ? rows : cols));
    k_g04_muon_apply_master_and_view_bf16<<<(n + 255) / 256, 256>>>(
        master_f32, view_bf16, x_bf16, n, lr, wd, rms_scale);
    invalidate_w_bf16(master_f32);

    pool_free(x_f32);
    pool_free(norm_sq);
    pool_free(x_bf16);
    pool_free(x_next_bf16);
    pool_free(a_f32);
    pool_free(a_bf16);
    pool_free(a2_f32);
    pool_free(b_bf16);
}

// High-throughput StridedBatched Newton-Schulz V-Free RC-Muon (`sm_120` BF16 Tensor Core, NO FP8):
// Orthogonalizes up to `batch_count` matrices of identical `(rows, cols)` simultaneously in sub-batches of <=16!
void g04_muon_vfree_ns5_batched_bf16(
    float* const* master_ptrs_host,
    const float* const* grad_ptrs_host,
    void* const* mom_ptrs_host,
    void* const* view_ptrs_host,
    int batch_count,
    int rows,
    int cols,
    float lr,
    float beta,
    float wd,
    float grad_scale)
{
    int n = rows * cols;
    if (batch_count <= 0 || n <= 0) return;
    if (batch_count == 1) {
        g04_muon_vfree_ns5_step_bf16(
            master_ptrs_host[0], grad_ptrs_host[0], mom_ptrs_host[0], view_ptrs_host[0],
            rows, cols, lr, beta, wd, grad_scale);
        return;
    }

    const int max_sub = 16;
    int cap_k = (batch_count < max_sub) ? batch_count : max_sub;
    int side = (rows <= cols) ? rows : cols;
    int side2 = side * side;

    size_t ptr_arr_bytes = (size_t)cap_k * sizeof(void*);
    float** d_master_ptrs = static_cast<float**>(pool_alloc(ptr_arr_bytes));
    const float** d_grad_ptrs = static_cast<const float**>(pool_alloc(ptr_arr_bytes));
    __nv_bfloat16** d_mom_ptrs = static_cast<__nv_bfloat16**>(pool_alloc(ptr_arr_bytes));
    __nv_bfloat16** d_view_ptrs = static_cast<__nv_bfloat16**>(pool_alloc(ptr_arr_bytes));

    float* x_f32 = static_cast<float*>(pool_alloc((size_t)cap_k * n * sizeof(float)));
    float* norm_sq = static_cast<float*>(pool_alloc((size_t)cap_k * sizeof(float)));
    __nv_bfloat16* x_bf16 = static_cast<__nv_bfloat16*>(pool_alloc((size_t)cap_k * n * sizeof(__nv_bfloat16)));
    __nv_bfloat16* x_next_bf16 = static_cast<__nv_bfloat16*>(pool_alloc((size_t)cap_k * n * sizeof(__nv_bfloat16)));
    float* a_f32 = static_cast<float*>(pool_alloc((size_t)cap_k * side2 * sizeof(float)));
    __nv_bfloat16* a_bf16 = static_cast<__nv_bfloat16*>(pool_alloc((size_t)cap_k * side2 * sizeof(__nv_bfloat16)));
    float* a2_f32 = static_cast<float*>(pool_alloc((size_t)cap_k * side2 * sizeof(float)));
    __nv_bfloat16* b_bf16 = static_cast<__nv_bfloat16*>(pool_alloc((size_t)cap_k * side2 * sizeof(__nv_bfloat16)));

    const float ns_a = 3.4445f, ns_b = -4.7750f, ns_c = 2.0315f;
    const float one = 1.0f, zero = 0.0f;
    float rms_scale = 0.2f * sqrtf((float)((rows > cols) ? rows : cols));
    cublasHandle_t h = get_cublas();

    for (int start = 0; start < batch_count; start += max_sub) {
        int cur_k = batch_count - start;
        if (cur_k > max_sub) cur_k = max_sub;
        size_t cur_ptr_bytes = (size_t)cur_k * sizeof(void*);

        cudaMemcpy(d_master_ptrs, master_ptrs_host + start, cur_ptr_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_grad_ptrs, grad_ptrs_host + start, cur_ptr_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_mom_ptrs, mom_ptrs_host + start, cur_ptr_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(d_view_ptrs, view_ptrs_host + start, cur_ptr_bytes, cudaMemcpyHostToDevice);
        cudaMemset(norm_sq, 0, (size_t)cur_k * sizeof(float));

        dim3 grid_kn((n + 255) / 256, cur_k);
        k_g04_muon_batched_mom_norm_bf16<<<grid_kn, 256>>>(
            d_mom_ptrs, d_grad_ptrs, x_f32, norm_sq, n, beta, grad_scale);
        k_g04_muon_batched_scale_to_bf16<<<grid_kn, 256>>>(x_f32, x_bf16, norm_sq, n);

        int kn_tot = cur_k * n;
        int ks2_tot = cur_k * side2;

        for (int step = 0; step < 5; ++step) {
            if (rows <= cols) {
                cublasGemmStridedBatchedEx(
                    h, CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, cols, &one,
                    x_bf16, CUDA_R_16BF, cols, (long long)n,
                    x_bf16, CUDA_R_16BF, cols, (long long)n,
                    &zero, a_f32, CUDA_R_32F, rows, (long long)side2,
                    cur_k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                cublasGemmStridedBatchedEx(
                    h, CUBLAS_OP_N, CUBLAS_OP_T, cols, cols, rows, &one,
                    x_bf16, CUDA_R_16BF, cols, (long long)n,
                    x_bf16, CUDA_R_16BF, cols, (long long)n,
                    &zero, a_f32, CUDA_R_32F, cols, (long long)side2,
                    cur_k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            k_g04_muon_f32_to_bf16<<<(ks2_tot + 255) / 256, 256>>>(a_f32, a_bf16, ks2_tot);
            cublasGemmStridedBatchedEx(
                h, CUBLAS_OP_N, CUBLAS_OP_N, side, side, side, &one,
                a_bf16, CUDA_R_16BF, side, (long long)side2,
                a_bf16, CUDA_R_16BF, side, (long long)side2,
                &zero, a2_f32, CUDA_R_32F, side, (long long)side2,
                cur_k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            k_g04_muon_ns_poly_bf16<<<(ks2_tot + 255) / 256, 256>>>(
                a_bf16, a2_f32, b_bf16, ks2_tot, ns_b, ns_c);

            if (rows <= cols) {
                cublasGemmStridedBatchedEx(
                    h, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, rows, &one,
                    x_bf16, CUDA_R_16BF, cols, (long long)n,
                    b_bf16, CUDA_R_16BF, rows, (long long)side2,
                    &zero, x_f32, CUDA_R_32F, cols, (long long)n,
                    cur_k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                cublasGemmStridedBatchedEx(
                    h, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, cols, &one,
                    b_bf16, CUDA_R_16BF, cols, (long long)side2,
                    x_bf16, CUDA_R_16BF, cols, (long long)n,
                    &zero, x_f32, CUDA_R_32F, cols, (long long)n,
                    cur_k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
            k_g04_muon_axpy_to_bf16<<<(kn_tot + 255) / 256, 256>>>(
                x_bf16, x_f32, x_next_bf16, kn_tot, ns_a);
            __nv_bfloat16* tmp = x_bf16;
            x_bf16 = x_next_bf16;
            x_next_bf16 = tmp;
        }

        k_g04_muon_batched_apply_master_view_bf16<<<grid_kn, 256>>>(
            d_master_ptrs, d_view_ptrs, x_bf16, n, lr, wd, rms_scale);
        for (int i = 0; i < cur_k; ++i) {
            invalidate_w_bf16(master_ptrs_host[start + i]);
        }
    }

    pool_free(d_master_ptrs);
    pool_free(d_grad_ptrs);
    pool_free(d_mom_ptrs);
    pool_free(d_view_ptrs);
    pool_free(x_f32);
    pool_free(norm_sq);
    pool_free(x_bf16);
    pool_free(x_next_bf16);
    pool_free(a_f32);
    pool_free(a_bf16);
    pool_free(a2_f32);
    pool_free(b_bf16);
}

void g04_zbt_nullspace_delta_write_f32(
    const float* p_basis,
    const float* v_write,
    float* slot_vals,
    int slot_idx,
    int dim,
    int r_prot,
    float alpha,
    float beta)
{
    if (dim <= 0 || r_prot <= 0) return;
    size_t smem = (size_t)r_prot * sizeof(float);
    k_g04_zbt_nullspace_delta_write_f32<<<1, 128, smem>>>(
        p_basis, v_write, slot_vals, slot_idx, dim, r_prot, alpha, beta);
}

void g04_arl_gather_rows_f32(
    const float* src,
    const int32_t* indices_host,
    float* dst,
    int n_idx,
    int dim)
{
    int total = n_idx * dim;
    if (total <= 0) return;
    size_t ib = (size_t)n_idx * sizeof(int32_t);
    int32_t* d_idx = static_cast<int32_t*>(pool_alloc(ib));
    cudaMemcpy(d_idx, indices_host, ib, cudaMemcpyHostToDevice);
    k_g04_arl_gather_rows_f32<<<(total + 255) / 256, 256>>>(src, d_idx, dst, n_idx, dim);
    pool_free(d_idx);
}

void g04_arl_scatter_add_rows_f32(
    const float* src,
    const int32_t* indices_host,
    float* dst,
    int n_idx,
    int dim)
{
    int total = n_idx * dim;
    if (total <= 0) return;
    size_t ib = (size_t)n_idx * sizeof(int32_t);
    int32_t* d_idx = static_cast<int32_t*>(pool_alloc(ib));
    cudaMemcpy(d_idx, indices_host, ib, cudaMemcpyHostToDevice);
    k_g04_arl_scatter_add_rows_f32<<<(total + 255) / 256, 256>>>(src, d_idx, dst, n_idx, dim);
    pool_free(d_idx);
}

void g04_arl_scale_rows_f32(
    const float* src,
    const float* row_scales,
    float* dst,
    int rows,
    int dim)
{
    int total = rows * dim;
    if (total <= 0) return;
    k_g04_arl_scale_rows_f32<<<(total + 255) / 256, 256>>>(src, row_scales, dst, rows, dim);
}

void g04_arl_gate_bwd_rows_f32(
    const float* d_out,
    const float* raw_delta,
    const float* row_scales,
    float* d_raw_delta_out,
    float* d_scales_out,
    int rows,
    int dim)
{
    if (rows <= 0 || dim <= 0) return;
    k_g04_arl_gate_bwd_rows_f32<<<rows, 256>>>(
        d_out, raw_delta, row_scales, d_raw_delta_out, d_scales_out, rows, dim);
}

void g04_arl_toll_surprise_grad_f32(
    const float* d_commit_active,
    const float* arl_raw_logits,
    float* row_norms_scratch,
    float* d_arl_toll_out,
    int rows,
    int dim,
    float toll_scale)
{
    if (rows <= 0 || dim <= 0) return;
    k_g04_arl_row_l2norm_f32<<<rows, 256>>>(d_commit_active, row_norms_scratch, rows, dim);
    k_g04_arl_zscore_bce_f32<<<1, 256>>>(
        row_norms_scratch, arl_raw_logits, d_arl_toll_out, rows, toll_scale);
}

} // extern "C"
