#pragma once
#include "00/common.cuh"

extern "C" {
// =============================================================================
// FFN-Replacement Kernels (Looped FiLM, Shared Block-MoE, Block Product-Key)
// =============================================================================

__global__ void k_film_fwd_f32(
    const float* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ out, int rows, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx < total) {
        int c = idx % dim;
        out[idx] = x[idx] * gamma[c] + beta[c];
    }
}

__global__ void k_film_bwd_dx_f32(
    const float* __restrict__ gamma, const float* __restrict__ dout,
    float* __restrict__ dx, int rows, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx < total) {
        int c = idx % dim;
        dx[idx] = dout[idx] * gamma[c];
    }
}

__global__ void k_film_bwd_gb_f32(
    const float* __restrict__ x, const float* __restrict__ dout,
    float* __restrict__ dgamma, float* __restrict__ dbeta, int rows, int dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    int r0 = blockIdx.y * 128;
    int r1 = min(r0 + 128, rows);
    float sg = 0.0f, sb = 0.0f;
    for (int r = r0; r < r1; ++r) {
        float dy = dout[r * dim + c];
        sg += dy * x[r * dim + c];
        sb += dy;
    }
    atomicAdd(&dgamma[c], sg);
    if (dbeta != nullptr) atomicAdd(&dbeta[c], sb);
}

__global__ void k_vec_scale_add_fwd_f32(
    const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ scale,
    float* __restrict__ out, int rows, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx < total) {
        int c = idx % dim;
        out[idx] = a[idx] + b[idx] * scale[c];
    }
}


__global__ void k_split_halves_f32(
    const float* __restrict__ x, float* __restrict__ x1, float* __restrict__ x2,
    int rows, int half_d)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * half_d;
    if (idx < total) {
        int r = idx / half_d;
        int c = idx % half_d;
        x1[idx] = x[r * (2 * half_d) + c];
        x2[idx] = x[r * (2 * half_d) + half_d + c];
    }
}

__global__ void k_concat_halves_f32(
    const float* __restrict__ x1, const float* __restrict__ x2, float* __restrict__ out,
    int rows, int half_d)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * half_d;
    if (idx < total) {
        int r = idx / half_d;
        int c = idx % half_d;
        out[r * (2 * half_d) + c] = x1[idx];
        out[r * (2 * half_d) + half_d + c] = x2[idx];
    }
}

// Product-Key Top-K (K=8, M=32 => 1024 slots). Exact Top-K of s1[i] + s2[j].
__global__ void k_pkm_topk8_fwd_f32(
    const float* __restrict__ s1, const float* __restrict__ s2,
    int* __restrict__ out_idx, float* __restrict__ out_w, int rows, int M)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows) return;
    const float* a = s1 + t * M;
    const float* b = s2 + t * M;

    int top_i[8], top_j[8];
    float top_a[8], top_b[8];
    for (int k = 0; k < 8; ++k) {
        top_i[k] = 0; top_j[k] = 0;
        top_a[k] = -1e30f; top_b[k] = -1e30f;
    }
    for (int m = 0; m < M; ++m) {
        float va = a[m];
        if (va > top_a[7]) {
            int pos = 7;
            while (pos > 0 && va > top_a[pos - 1]) {
                top_a[pos] = top_a[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_a[pos] = va; top_i[pos] = m;
        }
        float vb = b[m];
        if (vb > top_b[7]) {
            int pos = 7;
            while (pos > 0 && vb > top_b[pos - 1]) {
                top_b[pos] = top_b[pos - 1];
                top_j[pos] = top_j[pos - 1];
                --pos;
            }
            top_b[pos] = vb; top_j[pos] = m;
        }
    }

    int best_idx[8];
    float best_sc[8];
    for (int k = 0; k < 8; ++k) { best_idx[k] = 0; best_sc[k] = -1e30f; }
    for (int p = 0; p < 8; ++p) {
        for (int q = 0; q < 8; ++q) {
            float sc = top_a[p] + top_b[q];
            if (sc > best_sc[7]) {
                int slot = top_i[p] * M + top_j[q];
                int pos = 7;
                while (pos > 0 && sc > best_sc[pos - 1]) {
                    best_sc[pos] = best_sc[pos - 1];
                    best_idx[pos] = best_idx[pos - 1];
                    --pos;
                }
                best_sc[pos] = sc; best_idx[pos] = slot;
            }
        }
    }
    float mx = best_sc[0];
    float sum_e = 0.0f;
    float ex[8];
    for (int k = 0; k < 8; ++k) {
        ex[k] = expf(best_sc[k] - mx);
        sum_e += ex[k];
    }
    float inv = 1.0f / (sum_e + 1e-12f);
    for (int k = 0; k < 8; ++k) {
        out_idx[t * 8 + k] = best_idx[k];
        out_w[t * 8 + k] = ex[k] * inv;
    }
}

__global__ void k_pkm_topk8_bwd_f32(
    const int* __restrict__ idx, const float* __restrict__ w, const float* __restrict__ dw,
    float* __restrict__ ds1, float* __restrict__ ds2, int rows, int M)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows) return;
    float* g1 = ds1 + t * M;
    float* g2 = ds2 + t * M;
    for (int m = 0; m < M; ++m) { g1[m] = 0.0f; g2[m] = 0.0f; }
    float dot = 0.0f;
    for (int k = 0; k < 8; ++k) dot += w[t * 8 + k] * dw[t * 8 + k];
    for (int k = 0; k < 8; ++k) {
        float dsc = w[t * 8 + k] * (dw[t * 8 + k] - dot);
        int slot = idx[t * 8 + k];
        int i = slot / M;
        int j = slot % M;
        g1[i] += dsc;
        g2[j] += dsc;
    }
}

__global__ void k_pkm_val_fwd_f32(
    const float* __restrict__ val_bank, const int* __restrict__ idx,
    const float* __restrict__ w, const float* __restrict__ u,
    float* __restrict__ out, int rows, int dim, int r_rank)
{
    int t = blockIdx.x;
    if (t >= rows) return;
    __shared__ int s_idx[8];
    __shared__ float s_w[8];
    __shared__ float s_u[16];
    if (threadIdx.x < 8) {
        s_idx[threadIdx.x] = idx[t * 8 + threadIdx.x];
        s_w[threadIdx.x] = w[t * 8 + threadIdx.x];
    }
    if (threadIdx.x < r_rank) {
        s_u[threadIdx.x] = u[t * r_rank + threadIdx.x];
    }
    __syncthreads();

    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int slot = s_idx[k];
            float wk = s_w[k];
            size_t base = (size_t)slot * r_rank * dim + c;
            float inner = 0.0f;
            for (int p = 0; p < r_rank; ++p) {
                inner += s_u[p] * val_bank[base + (size_t)p * dim];
            }
            acc += wk * inner;
        }
        out[t * dim + c] = acc;
    }
}

__global__ void k_pkm_val_bwd_f32(
    const float* __restrict__ val_bank, const int* __restrict__ idx,
    const float* __restrict__ w, const float* __restrict__ u, const float* __restrict__ dout,
    float* __restrict__ d_val_bank, float* __restrict__ dw, float* __restrict__ du,
    int rows, int dim, int r_rank)
{
    int t = blockIdx.x;
    if (t >= rows) return;
    __shared__ int s_idx[8];
    __shared__ float s_w[8];
    __shared__ float s_u[16];
    __shared__ float s_du[16];
    __shared__ float s_red[256];

    if (threadIdx.x < 8) {
        s_idx[threadIdx.x] = idx[t * 8 + threadIdx.x];
        s_w[threadIdx.x] = w[t * 8 + threadIdx.x];
    }
    if (threadIdx.x < r_rank) {
        s_u[threadIdx.x] = u[t * r_rank + threadIdx.x];
        s_du[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    for (int k = 0; k < 8; ++k) {
        int slot = s_idx[k];
        float wk = s_w[k];
        float dw_k_acc = 0.0f;
        for (int p = 0; p < r_rank; ++p) {
            float up = s_u[p];
            float coeff = wk * up;
            size_t base = ((size_t)slot * r_rank + p) * dim;
            float local_dot = 0.0f;
            for (int c = threadIdx.x; c < dim; c += blockDim.x) {
                float dy = dout[t * dim + c];
                local_dot += dy * val_bank[base + c];
                atomicAdd(&d_val_bank[base + c], coeff * dy);
            }
            s_red[threadIdx.x] = local_dot;
            __syncthreads();
            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                float dot_kp = s_red[0];
                dw_k_acc += up * dot_kp;
                s_du[p] += wk * dot_kp;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) dw[t * 8 + k] = dw_k_acc;
    }
    if (threadIdx.x < r_rank) {
        du[t * r_rank + threadIdx.x] = s_du[threadIdx.x];
    }
}

void galois_cuda_film_fwd_f32(const float* x, const float* gamma, const float* beta, float* out, int rows, int dim) {
    int n = rows * dim;
    k_film_fwd_f32<<<(n + 255) / 256, 256>>>(x, gamma, beta, out, rows, dim);
}

void galois_cuda_film_bwd_f32(const float* x, const float* gamma, const float* dout, float* dx, float* dgamma, float* dbeta, int rows, int dim) {
    int n = rows * dim;
    k_film_bwd_dx_f32<<<(n + 255) / 256, 256>>>(gamma, dout, dx, rows, dim);
    dim3 grid((dim + 63) / 64, (rows + 127) / 128);
    k_film_bwd_gb_f32<<<grid, 64>>>(x, dout, dgamma, dbeta, rows, dim);
}

void galois_cuda_vec_scale_add_fwd_f32(const float* a, const float* b, const float* scale, float* out, int rows, int dim) {
    int n = rows * dim;
    k_vec_scale_add_fwd_f32<<<(n + 255) / 256, 256>>>(a, b, scale, out, rows, dim);
}

void galois_cuda_vec_scale_bwd_f32(const float* b, const float* scale, const float* dout, float* db, float* dscale, int rows, int dim) {
    int n = rows * dim;
    k_film_bwd_dx_f32<<<(n + 255) / 256, 256>>>(scale, dout, db, rows, dim);
    dim3 grid((dim + 63) / 64, (rows + 127) / 128);
    k_film_bwd_gb_f32<<<grid, 64>>>(b, dout, dscale, nullptr, rows, dim);
}


__global__ void k_scale_rows_fwd_f32(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int rows, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * dim;
    if (idx < total) {
        int r = idx / dim;
        out[idx] = x[idx] * w[r];
    }
}

__global__ void k_scale_rows_bwd_f32(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ dout,
    float* __restrict__ dx, float* __restrict__ dw, int rows, int dim)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    float wr = w[r];
    float acc = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        int i = r * dim + d;
        float dy = dout[i];
        dx[i] = dy * wr;
        acc += dy * x[i];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    __shared__ float warp_sums[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) dw[r] = v;
    }
}

void galois_cuda_scale_rows_fwd_f32(const float* x, const float* w, float* out, int rows, int dim) {
    int total = rows * dim;
    k_scale_rows_fwd_f32<<<(total + 255) / 256, 256>>>(x, w, out, rows, dim);
}

void galois_cuda_scale_rows_bwd_f32(const float* x, const float* w, const float* dout, float* dx, float* dw, int rows, int dim) {
    k_scale_rows_bwd_f32<<<rows, 128>>>(x, w, dout, dx, dw, rows, dim);
}

void galois_cuda_split_halves_f32(const float* x, float* x1, float* x2, int rows, int half_d) {
    int n = rows * half_d;
    k_split_halves_f32<<<(n + 255) / 256, 256>>>(x, x1, x2, rows, half_d);
}

void galois_cuda_concat_halves_f32(const float* x1, const float* x2, float* out, int rows, int half_d) {
    int n = rows * half_d;
    k_concat_halves_f32<<<(n + 255) / 256, 256>>>(x1, x2, out, rows, half_d);
}

void galois_cuda_pkm_fwd_f32(
    const float* s1, const float* s2, const float* val_bank, const float* u,
    int* out_idx, float* out_w, float* out, int rows, int dim, int M, int r_rank)
{
    k_pkm_topk8_fwd_f32<<<(rows + 255) / 256, 256>>>(s1, s2, out_idx, out_w, rows, M);
    k_pkm_val_fwd_f32<<<rows, 256>>>(val_bank, out_idx, out_w, u, out, rows, dim, r_rank);
}

void galois_cuda_pkm_bwd_f32(
    const float* val_bank, const int* idx, const float* w, const float* u, const float* dout,
    float* d_val_bank, float* du, float* ds1, float* ds2, int rows, int dim, int M, int r_rank)
{
    float* dw = (float*)pool_alloc((size_t)rows * 8 * sizeof(float));
    k_pkm_val_bwd_f32<<<rows, 256>>>(val_bank, idx, w, u, dout, d_val_bank, dw, du, rows, dim, r_rank);
    k_pkm_topk8_bwd_f32<<<(rows + 255) / 256, 256>>>(idx, w, dw, ds1, ds2, rows, M);
    pool_free(dw);
}


} // extern "C"
