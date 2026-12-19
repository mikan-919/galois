#pragma once
#include "00/common.cuh"

extern "C" {
void galois_cuda_moe_experts_fwd_f32(
    const float* h2,
    const int* tok_ids_host, const float* tok_wts_host, const int* offs_host,
    const float* const* w1_ptrs, const float* const* w2_ptrs,
    float* ffn_out,
    int rows, int dim, int d_e, int n_experts)
{
    int total = offs_host[n_experts];
    cudaMemset(ffn_out, 0, (size_t)rows * dim * sizeof(float));
    if (total == 0) return;

    int max_cnt = 0;
    for (int e = 0; e < n_experts; ++e) {
        int c = offs_host[e + 1] - offs_host[e];
        if (c > max_cnt) max_cnt = c;
    }

    float* x_all = (float*)pool_alloc((size_t)total * dim * sizeof(float));
    float* y_all = (float*)pool_alloc((size_t)total * dim * sizeof(float));
    float* u_scr = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* a_scr = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* w_dev = (float*)pool_alloc((size_t)total * sizeof(float));

    cudaMemcpy(w_dev, tok_wts_host, (size_t)total * sizeof(float), cudaMemcpyHostToDevice);
    galois_cuda_gather_rows_f32(h2, tok_ids_host, x_all, total, dim);

    for (int e = 0; e < n_experts; ++e) {
        int off = offs_host[e];
        int cnt = offs_host[e + 1] - off;
        if (cnt <= 0) continue;
        galois_cuda_linear_f32(x_all + (size_t)off * dim, w1_ptrs[e], u_scr, cnt, dim, d_e);
        galois_cuda_relu2_f32(u_scr, a_scr, (size_t)cnt * d_e);
        galois_cuda_linear_f32(a_scr, w2_ptrs[e], y_all + (size_t)off * dim, cnt, d_e, dim);
    }

    galois_cuda_scale_rows_fwd_f32(y_all, w_dev, y_all, total, dim);
    galois_cuda_scatter_add_rows_f32(y_all, tok_ids_host, ffn_out, total, dim);

    pool_free(w_dev);
    pool_free(a_scr);
    pool_free(u_scr);
    pool_free(y_all);
    pool_free(x_all);
}

void galois_cuda_moe_experts_bwd_f32(
    const float* h2, const float* dffn,
    const int* tok_ids_host, const float* tok_wts_host, const int* offs_host,
    const float* const* w1_ptrs, const float* const* w2_ptrs,
    float* const* gw1_ptrs, float* const* gw2_ptrs,
    float* dh2, float* dw_host,
    int rows, int dim, int d_e, int n_experts)
{
    int total = offs_host[n_experts];
    cudaMemset(dh2, 0, (size_t)rows * dim * sizeof(float));
    if (total == 0) return;

    int max_cnt = 0;
    for (int e = 0; e < n_experts; ++e) {
        int c = offs_host[e + 1] - offs_host[e];
        if (c > max_cnt) max_cnt = c;
    }

    float* x_all  = (float*)pool_alloc((size_t)total * dim * sizeof(float));
    float* dy_all = (float*)pool_alloc((size_t)total * dim * sizeof(float));
    float* dx_all = (float*)pool_alloc((size_t)total * dim * sizeof(float));
    float* u_scr  = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* a_scr  = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* y_scr  = (float*)pool_alloc((size_t)max_cnt * dim * sizeof(float));
    float* dy_u   = (float*)pool_alloc((size_t)max_cnt * dim * sizeof(float));
    float* da_scr = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* du_scr = (float*)pool_alloc((size_t)max_cnt * d_e * sizeof(float));
    float* w_dev  = (float*)pool_alloc((size_t)total * sizeof(float));
    float* dw_dev = (float*)pool_alloc((size_t)total * sizeof(float));

    cudaMemcpy(w_dev, tok_wts_host, (size_t)total * sizeof(float), cudaMemcpyHostToDevice);
    galois_cuda_gather_rows_f32(h2, tok_ids_host, x_all, total, dim);
    galois_cuda_gather_rows_f32(dffn, tok_ids_host, dy_all, total, dim);

    for (int e = 0; e < n_experts; ++e) {
        int off = offs_host[e];
        int cnt = offs_host[e + 1] - off;
        if (cnt <= 0) continue;
        const float* x_e = x_all + (size_t)off * dim;
        const float* dy_e = dy_all + (size_t)off * dim;
        float* dx_e = dx_all + (size_t)off * dim;

        galois_cuda_linear_f32(x_e, w1_ptrs[e], u_scr, cnt, dim, d_e);
        galois_cuda_relu2_f32(u_scr, a_scr, (size_t)cnt * d_e);
        galois_cuda_linear_f32(a_scr, w2_ptrs[e], y_scr, cnt, d_e, dim);

        galois_cuda_scale_rows_bwd_f32(y_scr, w_dev + off, dy_e, dy_u, dw_dev + off, cnt, dim);
        galois_cuda_linear_bwd_f32(dy_u, a_scr, w2_ptrs[e], da_scr, gw2_ptrs[e], cnt, d_e, dim);
        galois_cuda_relu2_bwd_f32(u_scr, da_scr, du_scr, (size_t)cnt * d_e);
        galois_cuda_linear_bwd_f32(du_scr, x_e, w1_ptrs[e], dx_e, gw1_ptrs[e], cnt, dim, d_e);
    }

    galois_cuda_scatter_add_rows_f32(dx_all, tok_ids_host, dh2, total, dim);
    cudaMemcpy(dw_host, dw_dev, (size_t)total * sizeof(float), cudaMemcpyDeviceToHost);

    pool_free(dw_dev);
    pool_free(w_dev);
    pool_free(du_scr);
    pool_free(da_scr);
    pool_free(dy_u);
    pool_free(y_scr);
    pool_free(a_scr);
    pool_free(u_scr);
    pool_free(dx_all);
    pool_free(dy_all);
    pool_free(x_all);
}

// =============================================================================
// Radical Non-FFN Primitives: Cl(3,0) Clifford Geometric Product & 2-Bit STE
// =============================================================================

// Exact Cl(3,0) multivector product: basis (1, e1, e2, e3, e23, e31, e12, e123)
// Normalized per 8-dim multivector (RMSNorm) before multiplication for bilinear stability.
__global__ void k_clifford3_fwd_f32(
    const float* __restrict__ u, const float* __restrict__ v, float* __restrict__ out,
    int n_mv)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_mv) return;
    int base = idx * 8;
    float a[8], b[8];
    float su = 0.0f, sv = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = u[base + i]; su += a[i] * a[i];
        b[i] = v[base + i]; sv += b[i] * b[i];
    }
    float iu = rsqrtf(su * 0.125f + 1e-6f);
    float iv = rsqrtf(sv * 0.125f + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) { a[i] *= iu; b[i] *= iv; }

    float a0=a[0], a1=a[1], a2=a[2], a3=a[3], a4=a[4], a5=a[5], a6=a[6], a7=a[7];
    float b0=b[0], b1=b[1], b2=b[2], b3=b[3], b4=b[4], b5=b[5], b6=b[6], b7=b[7];

    // Scalar (1)
    out[base + 0] = a0*b0 + a1*b1 + a2*b2 + a3*b3 - a4*b4 - a5*b5 - a6*b6 - a7*b7;
    // Vectors (e1, e2, e3): a0*vb + b0*va - (va x bb) - (ba x vb) - pa*bb - pb*ba
    out[base + 1] = a0*b1 + b0*a1 - (a2*b6 - a3*b5) - (a5*b3 - a6*b2) - a7*b4 - b7*a4;
    out[base + 2] = a0*b2 + b0*a2 - (a3*b4 - a1*b6) - (a6*b1 - a4*b3) - a7*b5 - b7*a5;
    out[base + 3] = a0*b3 + b0*a3 - (a1*b5 - a2*b4) - (a4*b2 - a5*b1) - a7*b6 - b7*a6;
    // Bivectors (e23, e31, e12): a0*bb + b0*ba + (va x vb) - (ba x bb) + pa*vb + pb*va
    out[base + 4] = a0*b4 + b0*a4 + (a2*b3 - a3*b2) - (a5*b6 - a6*b5) + a7*b1 + b7*a1;
    out[base + 5] = a0*b5 + b0*a5 + (a3*b1 - a1*b3) - (a6*b4 - a4*b6) + a7*b2 + b7*a2;
    out[base + 6] = a0*b6 + b0*a6 + (a1*b2 - a2*b1) - (a4*b5 - a5*b4) + a7*b3 + b7*a3;
    // Pseudoscalar (e123)
    out[base + 7] = a0*b7 + a7*b0 + a1*b4 + a2*b5 + a3*b6 + a4*b1 + a5*b2 + a6*b3;
}

__global__ void k_clifford3_bwd_f32(
    const float* __restrict__ u, const float* __restrict__ v, const float* __restrict__ dout,
    float* __restrict__ du, float* __restrict__ dv, int n_mv)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_mv) return;
    int base = idx * 8;
    float a[8], b[8], g[8];
    float su = 0.0f, sv = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = u[base + i]; su += a[i] * a[i];
        b[i] = v[base + i]; sv += b[i] * b[i];
        g[i] = dout[base + i];
    }
    float iu = rsqrtf(su * 0.125f + 1e-6f);
    float iv = rsqrtf(sv * 0.125f + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) { a[i] *= iu; b[i] *= iv; }

    float a0=a[0], a1=a[1], a2=a[2], a3=a[3], a4=a[4], a5=a[5], a6=a[6], a7=a[7];
    float b0=b[0], b1=b[1], b2=b[2], b3=b[3], b4=b[4], b5=b[5], b6=b[6], b7=b[7];
    float g0=g[0], g1=g[1], g2=g[2], g3=g[3], g4=g[4], g5=g[5], g6=g[6], g7=g[7];

    float da[8], db[8];
    da[0] = g0*b0 + g1*b1 + g2*b2 + g3*b3 + g4*b4 + g5*b5 + g6*b6 + g7*b7;
    da[1] = g0*b1 + g1*b0 + g2*b6 - g3*b5 + g5*(-b3) + g6*b2 + g4*b7 + g7*b4;
    da[2] = g0*b2 + g2*b0 - g1*b6 + g3*b4 + g4*b3 - g6*b1 + g5*b7 + g7*b5;
    da[3] = g0*b3 + g3*b0 + g1*b5 - g2*b4 - g4*b2 + g5*b1 + g6*b7 + g7*b6;
    da[4] = -g0*b4 - g1*b7 + g2*b3 - g3*b2 + g4*b0 + g5*b6 - g6*b5 + g7*b1;
    da[5] = -g0*b5 - g2*b7 - g1*b3 + g3*b1 - g4*b6 + g5*b0 + g6*b4 + g7*b2;
    da[6] = -g0*b6 - g3*b7 + g1*b2 - g2*b1 + g4*b5 - g5*b4 + g6*b0 + g7*b3;
    da[7] = -g0*b7 - g1*b4 - g2*b5 - g3*b6 + g4*b1 + g5*b2 + g6*b3 + g7*b0;

    db[0] = g0*a0 + g1*a1 + g2*a2 + g3*a3 + g4*a4 + g5*a5 + g6*a6 + g7*a7;
    db[1] = g0*a1 + g1*a0 - g2*a6 + g3*a5 + g5*a3 - g6*a2 + g4*a7 + g7*a4;
    db[2] = g0*a2 + g2*a0 + g1*a6 - g3*a4 - g4*a3 + g6*a1 + g5*a7 + g7*a5;
    db[3] = g0*a3 + g3*a0 - g1*a5 + g2*a4 + g4*a2 - g5*a1 + g6*a7 + g7*a6;
    db[4] = -g0*a4 - g1*a7 - g2*a3 + g3*a2 + g4*a0 - g5*a6 + g6*a5 + g7*a1;
    db[5] = -g0*a5 - g2*a7 + g1*a3 - g3*a1 + g4*a6 + g5*a0 - g6*a4 + g7*a2;
    db[6] = -g0*a6 - g3*a7 - g1*a2 + g2*a1 - g4*a5 + g5*a4 + g6*a0 + g7*a3;
    db[7] = -g0*a7 - g1*a4 - g2*a5 - g3*a6 + g4*a1 + g5*a2 + g6*a3 + g7*a0;

    // RMSNorm backward on a and b
    float dot_a = 0.0f, dot_b = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { dot_a += da[i] * a[i]; dot_b += db[i] * b[i]; }
    dot_a *= 0.125f; dot_b *= 0.125f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        du[base + i] = iu * (da[i] - a[i] * dot_a);
        dv[base + i] = iv * (db[i] - b[i] * dot_b);
    }
}

// Per-row 2-bit symmetric quantization ({-1.5, -0.5, +0.5, +1.5} * scale) for STE training
__global__ void k_quant2_per_row_f32(const float* __restrict__ w, float* __restrict__ wq, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* wr = w + (size_t)r * cols;
    float* qr = wq + (size_t)r * cols;
    float local_abs = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) local_abs += fabsf(wr[c]);
    __shared__ float s_red[256];
    s_red[threadIdx.x] = local_abs;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    // Optimal Gaussian 2-bit step ~ 0.996 * sigma, absmean ~ 0.798 * sigma => step ~ 1.25 * absmean
    float scale = (s_red[0] / (float)cols) * 1.25f + 1e-8f;
    float inv = 1.0f / scale;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float x = wr[c] * inv;
        float q;
        if (x >= 1.0f) q = 1.5f;
        else if (x >= 0.0f) q = 0.5f;
        else if (x >= -1.0f) q = -0.5f;
        else q = -1.5f;
        qr[c] = q * scale;
    }
}

void galois_cuda_clifford3_fwd_f32(const float* u, const float* v, float* out, int n_mv) {
    k_clifford3_fwd_f32<<<(n_mv + 255) / 256, 256>>>(u, v, out, n_mv);
}

void galois_cuda_clifford3_bwd_f32(const float* u, const float* v, const float* dout, float* du, float* dv, int n_mv) {
    k_clifford3_bwd_f32<<<(n_mv + 255) / 256, 256>>>(u, v, dout, du, dv, n_mv);
}

void galois_cuda_quant2_per_row_f32(const float* w, float* wq, int rows, int cols) {
    k_quant2_per_row_f32<<<rows, 256>>>(w, wq, rows, cols);
}

// =============================================================================
// Context-Dependent Cosine Gate for Engram v2:
//   alpha_r = sigmoid( (RMSNorm(h_r) . RMSNorm(e_r)) / sqrt(d) )
//   out[r, c] = x[r, c] + alpha_r * scale[c] * e[r, c]
// =============================================================================

__global__ void k_ctx_gate_add_fwd_f32(
    const float* __restrict__ x, const float* __restrict__ h,
    const float* __restrict__ e, const float* __restrict__ scale,
    float* __restrict__ out, float* __restrict__ alpha_out, int rows, int dim)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    int base = r * dim;
    float sh = 0.0f, se = 0.0f, dot = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float hv = h[base + c];
        float ev = e[base + c];
        sh += hv * hv;
        se += ev * ev;
        dot += hv * ev;
    }
    __shared__ float s_h[256], s_e[256], s_d[256];
    s_h[threadIdx.x] = sh; s_e[threadIdx.x] = se; s_d[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_h[threadIdx.x] += s_h[threadIdx.x + s];
            s_e[threadIdx.x] += s_e[threadIdx.x + s];
            s_d[threadIdx.x] += s_d[threadIdx.x + s];
        }
        __syncthreads();
    }
    float inv_d = 1.0f / (float)dim;
    float nh = rsqrtf(s_h[0] * inv_d + 1e-6f);
    float ne = rsqrtf(s_e[0] * inv_d + 1e-6f);
    float z = (s_d[0] * nh * ne) * rsqrtf((float)dim);
    float al = 1.0f / (1.0f + expf(-z));
    if (threadIdx.x == 0) alpha_out[r] = al;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        out[base + c] = x[base + c] + al * scale[c] * e[base + c];
    }
}

__global__ void k_ctx_gate_bwd_he_f32(
    const float* __restrict__ h, const float* __restrict__ e,
    const float* __restrict__ scale, const float* __restrict__ dout,
    float* __restrict__ dh, float* __restrict__ de, float* __restrict__ alpha_out,
    int rows, int dim)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    int base = r * dim;
    float sh = 0.0f, se = 0.0f, dot = 0.0f, dal = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float hv = h[base + c];
        float ev = e[base + c];
        sh += hv * hv;
        se += ev * ev;
        dot += hv * ev;
        dal += dout[base + c] * scale[c] * ev;
    }
    __shared__ float s_h[256], s_e[256], s_d[256], s_a[256];
    s_h[threadIdx.x] = sh; s_e[threadIdx.x] = se; s_d[threadIdx.x] = dot; s_a[threadIdx.x] = dal;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_h[threadIdx.x] += s_h[threadIdx.x + s];
            s_e[threadIdx.x] += s_e[threadIdx.x + s];
            s_d[threadIdx.x] += s_d[threadIdx.x + s];
            s_a[threadIdx.x] += s_a[threadIdx.x + s];
        }
        __syncthreads();
    }
    float inv_d = 1.0f / (float)dim;
    float rsqrt_d = rsqrtf((float)dim);
    float nh = rsqrtf(s_h[0] * inv_d + 1e-6f);
    float ne = rsqrtf(s_e[0] * inv_d + 1e-6f);
    float cos_r = s_d[0] * nh * ne * inv_d;
    float z = cos_r * sqrtf((float)dim);
    float al = 1.0f / (1.0f + expf(-z));
    if (threadIdx.x == 0) alpha_out[r] = al;
    float dz = s_a[0] * al * (1.0f - al) * rsqrt_d;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float hn = h[base + c] * nh;
        float en = e[base + c] * ne;
        dh[base + c] = dz * nh * (en - hn * cos_r);
        de[base + c] = al * scale[c] * dout[base + c] + dz * ne * (hn - en * cos_r);
    }
}

__global__ void k_ctx_gate_bwd_scale_f32(
    const float* __restrict__ e, const float* __restrict__ alpha, const float* __restrict__ dout,
    float* __restrict__ dscale, int rows, int dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    int r0 = blockIdx.y * 128;
    int r1 = min(r0 + 128, rows);
    float acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
        acc += alpha[r] * dout[r * dim + c] * e[r * dim + c];
    }
    atomicAdd(&dscale[c], acc);
}

void galois_cuda_ctx_gate_add_fwd_f32(
    const float* x, const float* h, const float* e, const float* scale,
    float* out, int rows, int dim)
{
    float* al_tmp = (float*)pool_alloc((size_t)rows * sizeof(float));
    k_ctx_gate_add_fwd_f32<<<rows, 256>>>(x, h, e, scale, out, al_tmp, rows, dim);
    pool_free(al_tmp);
}

void galois_cuda_ctx_gate_bwd_f32(
    const float* h, const float* e, const float* scale, const float* dout,
    float* dh, float* de, float* dscale, int rows, int dim)
{
    float* al_tmp = (float*)pool_alloc((size_t)rows * sizeof(float));
    k_ctx_gate_bwd_he_f32<<<rows, 256>>>(h, e, scale, dout, dh, de, al_tmp, rows, dim);
    dim3 grid((dim + 63) / 64, (rows + 127) / 128);
    k_ctx_gate_bwd_scale_f32<<<grid, 64>>>(e, al_tmp, dout, dscale, rows, dim);
    pool_free(al_tmp);
}


} // extern "C"
