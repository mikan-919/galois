#pragma once
#include "00/common.cuh"

extern "C" {
__global__ void k_hnet_ema_fwd_f32(
    const float* __restrict__ c_in, const float* __restrict__ p_sel,
    const int* __restrict__ seq_offs, float* __restrict__ c_bar,
    int batch, int dim)
{
    int b = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= batch || col >= dim) return;
    int s0 = seq_offs[b];
    int s1 = seq_offs[b + 1];
    float acc = 0.0f;
    for (int m = s0; m < s1; ++m) {
        float cv = c_in[(size_t)m * dim + col];
        if (m == s0) {
            acc = cv;
        } else {
            float pm = p_sel[m];
            acc = pm * cv + (1.0f - pm) * acc;
        }
        c_bar[(size_t)m * dim + col] = acc;
    }
}

__global__ void k_hnet_ema_bwd_f32(
    const float* __restrict__ c_in, const float* __restrict__ c_bar,
    const float* __restrict__ p_sel, const int* __restrict__ seq_offs,
    const float* __restrict__ d_cbar, float* __restrict__ dc_in, float* __restrict__ dp_sel,
    int batch, int dim)
{
    int b = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= batch || col >= dim) return;
    int s0 = seq_offs[b];
    int s1 = seq_offs[b + 1];
    float g_next = 0.0f;
    for (int m = s1 - 1; m >= s0; --m) {
        float g = d_cbar[(size_t)m * dim + col] + g_next;
        if (m == s0) {
            dc_in[(size_t)m * dim + col] = g;
            g_next = 0.0f;
        } else {
            float pm = p_sel[m];
            dc_in[(size_t)m * dim + col] = pm * g;
            float diff = c_in[(size_t)m * dim + col] - c_bar[(size_t)(m - 1) * dim + col];
            atomicAdd(&dp_sel[m], g * diff);
            g_next = (1.0f - pm) * g;
        }
    }
}


void galois_cuda_hnet_ema_fwd_f32(const float* c_in, const float* p_sel, const int* seq_offs_host, float* c_bar, int batch, int dim) {
    size_t nb = (size_t)(batch + 1) * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, seq_offs_host, nb);
    size_t cap_req = ((size_t)(batch + 1) > 65536ULL) ? (size_t)(batch + 1) : 65536ULL;
    int* d_offs = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_offs, hp, nb, cudaMemcpyHostToDevice, 0);
    dim3 grid(batch, (dim + 255) / 256);
    k_hnet_ema_fwd_f32<<<grid, 256>>>(c_in, p_sel, d_offs, c_bar, batch, dim);
}

void galois_cuda_hnet_ema_bwd_f32(
    const float* c_in, const float* c_bar, const float* p_sel, const int* seq_offs_host,
    const float* d_cbar, float* dc_in, float* dp_sel, int batch, int n_sel, int dim)
{
    size_t nb = (size_t)(batch + 1) * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, seq_offs_host, nb);
    size_t cap_req = ((size_t)(batch + 1) > 65536ULL) ? (size_t)(batch + 1) : 65536ULL;
    int* d_offs = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_offs, hp, nb, cudaMemcpyHostToDevice, 0);
    cudaMemsetAsync(dp_sel, 0, (size_t)n_sel * sizeof(float), 0);
    dim3 grid(batch, (dim + 255) / 256);
    k_hnet_ema_bwd_f32<<<grid, 256>>>(c_in, c_bar, p_sel, d_offs, d_cbar, dc_in, dp_sel, batch, dim);
}


// =============================================================================
// Fused 4-Head Engram v2 Gather / ScatterAdd (7 kernels -> 1 kernel!)
// =============================================================================
__global__ void k_engram4_gather_f32(
    const float* __restrict__ t0, const float* __restrict__ t1,
    const float* __restrict__ t2, const float* __restrict__ t3,
    const int* __restrict__ idx4, // [4 * rows]
    float* __restrict__ out, int rows, int hd)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * 4 * hd;
    if (i >= total) return;
    int col = (int)(i % (4 * hd));
    int r = (int)(i / (4 * hd));
    int h = col / hd;
    int d = col % hd;
    int slot = idx4[(size_t)h * rows + r];
    const float* tbl = (h == 0) ? t0 : ((h == 1) ? t1 : ((h == 2) ? t2 : t3));
    out[i] = tbl[(size_t)slot * hd + d];
}

__global__ void k_engram4_scatter_add_f32(
    float* __restrict__ g0, float* __restrict__ g1,
    float* __restrict__ g2, float* __restrict__ g3,
    const int* __restrict__ idx4,
    const float* __restrict__ d_out, int rows, int hd)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * 4 * hd;
    if (i >= total) return;
    int col = (int)(i % (4 * hd));
    int r = (int)(i / (4 * hd));
    int h = col / hd;
    int d = col % hd;
    int slot = idx4[(size_t)h * rows + r];
    float* tbl = (h == 0) ? g0 : ((h == 1) ? g1 : ((h == 2) ? g2 : g3));
    atomicAdd(&tbl[(size_t)slot * hd + d], d_out[i]);
}

struct IdxPack64 {
    int idx[64];
};

__global__ void k_engram4_gather_pack64_f32(
    const float* __restrict__ t0, const float* __restrict__ t1,
    const float* __restrict__ t2, const float* __restrict__ t3,
    IdxPack64 pack,
    float* __restrict__ out, int rows, int hd)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * 4 * hd;
    if (i >= total) return;
    int col = (int)(i % (4 * hd));
    int r = (int)(i / (4 * hd));
    int h = col / hd;
    int d = col % hd;
    int slot = pack.idx[h * rows + r];
    const float* tbl = (h == 0) ? t0 : ((h == 1) ? t1 : ((h == 2) ? t2 : t3));
    out[i] = tbl[(size_t)slot * hd + d];
}

void galois_cuda_engram4_gather_f32(
    const float* t0, const float* t1, const float* t2, const float* t3,
    const int* idx4_host, float* out, int rows, int hd)
{
    if (rows <= 0 || hd <= 0) return;
    size_t total = (size_t)rows * 4 * hd;
    if (rows <= 16) {
        IdxPack64 pack = {};
        int n_idx = 4 * rows;
        for (int i = 0; i < n_idx; ++i) pack.idx[i] = idx4_host[i];
        k_engram4_gather_pack64_f32<<<(int)((total + 255) / 256), 256>>>(t0, t1, t2, t3, pack, out, rows, hd);
        return;
    }
    size_t n_idx = (size_t)4 * rows;
    size_t nb = n_idx * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, idx4_host, nb);
    size_t cap_req = (n_idx > 65536ULL) ? n_idx : 65536ULL;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_idx, hp, nb, cudaMemcpyHostToDevice, 0);
    k_engram4_gather_f32<<<(int)((total + 255) / 256), 256>>>(t0, t1, t2, t3, d_idx, out, rows, hd);
}

void galois_cuda_engram4_scatter_add_f32(
    float* g0, float* g1, float* g2, float* g3,
    const int* idx4_host, const float* d_out, int rows, int hd)
{
    if (rows <= 0 || hd <= 0) return;
    size_t n_idx = (size_t)4 * rows;
    size_t nb = n_idx * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(nb));
    memcpy(hp, idx4_host, nb);
    size_t cap_req = (n_idx > 65536ULL) ? n_idx : 65536ULL;
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, cap_req);
    cudaMemcpyAsync(d_idx, hp, nb, cudaMemcpyHostToDevice, 0);
    size_t total = (size_t)rows * 4 * hd;
    k_engram4_scatter_add_f32<<<(int)((total + 255) / 256), 256>>>(g0, g1, g2, g3, d_idx, d_out, rows, hd);
}

// =============================================================================
// BF16 Activation Tape Pack / Unpack (vectorized 4-elem float4 <-> uint2!)
// =============================================================================
__global__ void k_pack_bf16_f32(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = n >> 2;
    if (idx4 < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[idx4];
        __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<unsigned int*>(&p0);
        out.y = *reinterpret_cast<unsigned int*>(&p1);
        reinterpret_cast<uint2*>(dst)[idx4] = out;
    } else if (idx4 == n4) {
        for (size_t i = n4 << 2; i < n; ++i) dst[i] = __float2bfloat16_rn(src[i]);
    }
}

__global__ void k_unpack_bf16_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = n >> 2;
    if (idx4 < n4) {
        uint2 in = reinterpret_cast<const uint2*>(src)[idx4];
        __nv_bfloat162 p0 = *reinterpret_cast<__nv_bfloat162*>(&in.x);
        __nv_bfloat162 p1 = *reinterpret_cast<__nv_bfloat162*>(&in.y);
        float2 f0 = __bfloat1622float2(p0);
        float2 f1 = __bfloat1622float2(p1);
        reinterpret_cast<float4*>(dst)[idx4] = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if (idx4 == n4) {
        for (size_t i = n4 << 2; i < n; ++i) dst[i] = __bfloat162float(src[i]);
    }
}

void galois_cuda_pack_bf16_f32(const float* src, void* dst_bf16, size_t n) {
    size_t n4 = (n + 3) >> 2;
    k_pack_bf16_f32<<<(int)((n4 + 255) / 256), 256>>>(src, (__nv_bfloat16*)dst_bf16, n);
}

void galois_cuda_unpack_bf16_f32(const void* src_bf16, float* dst, size_t n) {
    size_t n4 = (n + 3) >> 2;
    k_unpack_bf16_f32<<<(int)((n4 + 255) / 256), 256>>>((const __nv_bfloat16*)src_bf16, dst, n);
}


// ============================================================================
// GPU-Fused Causal Byte Surprisal: s_t = clamp(-log P(x_t | h_{t-1}), 0, 8)
// 1 block of 256 threads per row -> 256x less D2H transfer than copying logits!
// ============================================================================
static int* g_surp_tok_buf = nullptr;
static size_t g_surp_tok_cap = 0;

__global__ void k_byte_surprisal_f32(
    const float* __restrict__ aux_logits, // [batch * seq_len, 256]
    const int* __restrict__ tokens,       // [batch * seq_len]
    float* __restrict__ out_surp,         // [batch * seq_len]
    int seq_len)
{
    int row = blockIdx.x;
    int t = row % seq_len;
    int tid = threadIdx.x; // 0..255
    if (t == 0) {
        if (tid == 0) out_surp[row] = 0.0f;
        return;
    }
    const float* row_logits = aux_logits + (size_t)(row - 1) * 256;
    float v = row_logits[tid];

    // Warp max
    float wmax = v;
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffff, wmax, off));
    __shared__ float s_buf[8];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) s_buf[warp] = wmax;
    __syncthreads();
    float bmax = (tid < 8) ? s_buf[tid] : -1e30f;
    if (warp == 0) {
        for (int off = 4; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffff, bmax, off));
        if (lane == 0) s_buf[0] = bmax;
    }
    __syncthreads();
    float mx = s_buf[0];

    // Warp sum of exp(v - mx)
    float e = __expf(v - mx);
    float wsum = e;
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xffffffff, wsum, off);
    if (lane == 0) s_buf[warp] = wsum;
    __syncthreads();
    float bsum = (tid < 8) ? s_buf[tid] : 0.0f;
    if (warp == 0) {
        for (int off = 4; off > 0; off >>= 1) bsum += __shfl_xor_sync(0xffffffff, bsum, off);
        if (lane == 0) {
            int tgt = tokens[row] & 255;
            float nll = -(row_logits[tgt] - mx - __logf(bsum + 1e-12f));
            out_surp[row] = fminf(fmaxf(nll, 0.0f), 8.0f);
        }
    }
}

void galois_cuda_byte_surprisal_f32(
    const float* aux_logits, const int* tokens_host, float* out_surp, int batch, int seq_len)
{
    int rows = batch * seq_len;
    if ((size_t)rows > g_surp_tok_cap) {
        if (g_surp_tok_buf) cudaFree(g_surp_tok_buf);
        g_surp_tok_cap = (size_t)rows * 2;
        cudaMalloc(&g_surp_tok_buf, g_surp_tok_cap * sizeof(int));
    }
    cudaMemcpyAsync(g_surp_tok_buf, tokens_host, (size_t)rows * sizeof(int), cudaMemcpyHostToDevice, 0);
    k_byte_surprisal_f32<<<rows, 256>>>(aux_logits, g_surp_tok_buf, out_surp, seq_len);
}



} // extern "C"
