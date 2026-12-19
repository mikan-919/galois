#pragma once
#include "00/common.cuh"

static __device__ __forceinline__ float bf16_round_dev(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

static __device__ __forceinline__ float fs_warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    }
    return v;
}

static __device__ __forceinline__ float fs_warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

__global__ void k_flagship_axpby_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float alpha,
    float beta,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = alpha * dst[i] + beta * src[i];
    }
}

struct PosPack16 {
    int pos[16];
};

__global__ void k_flagship_dechunk_pos_prep_f32(
    const float* __restrict__ x_enc,
    const float* __restrict__ dechunk_slots,
    const float* __restrict__ coarse_scale,
    const float* __restrict__ chunk_pos_emb,
    float* __restrict__ x_dec_out,
    PosPack16 pack,
    int rows,
    int dl,
    int ks)
{
    int r = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && i < dl) {
        int cpos = pack.pos[r];
        int sub_s = (cpos < ks - 1) ? cpos : (ks - 1);
        float c_val = dechunk_slots[sub_s * dl + i];
        float p_val = chunk_pos_emb[cpos * dl + i];
        x_dec_out[r * dl + i] = x_enc[r * dl + i] + coarse_scale[i] * c_val + p_val;
    }
}

__global__ void k_flagship_local_prep_ring_f32(
    const float* __restrict__ h1,
    const float* __restrict__ canon_w,
    const float* __restrict__ q_n,
    const float* __restrict__ k_n,
    const float* __restrict__ v_in,
    const float* __restrict__ ks_logit,
    float* __restrict__ canon_ring,
    float* __restrict__ prev_qn_ring,
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    float* __restrict__ c4_out,
    float* __restrict__ q_rope_out,
    int start_pos,
    int rows,
    int dim,
    int n_heads,
    int head_dim,
    int ring_cap)
{
    int tid = threadIdx.x;
    int half_dim = dim >> 1;
    int half_hd = head_dim >> 1;

    for (int r = 0; r < rows; ++r) {
        int p = start_pos + r;
        int row_off = r * dim;

        for (int i = tid; i < dim; i += blockDim.x) {
            float h0  = h1[row_off + i];
            float hm1 = (p >= 1) ? canon_ring[((p - 1) & 15) * dim + i] : 0.0f;
            float hm2 = (p >= 2) ? canon_ring[((p - 2) & 15) * dim + i] : 0.0f;
            float hm3 = (p >= 3) ? canon_ring[((p - 3) & 15) * dim + i] : 0.0f;
            c4_out[row_off + i] = canon_w[i] * h0
                                + canon_w[dim + i] * hm1
                                + canon_w[2 * dim + i] * hm2
                                + canon_w[3 * dim + i] * hm3;
        }
        __syncthreads();

        for (int i = tid; i < dim; i += blockDim.x) {
            canon_ring[(p & 15) * dim + i] = h1[row_off + i];
        }

        int rslot_base = (p % ring_cap) * dim;
        for (int pair_idx = tid; pair_idx < half_dim; pair_idx += blockDim.x) {
            int c0_idx = 2 * pair_idx;
            int h = c0_idx / head_dim;
            int pair_in_h = pair_idx % half_hd;

            float q0 = q_n[row_off + c0_idx];
            float q1 = q_n[row_off + c0_idx + 1];
            float k0 = k_n[row_off + c0_idx];
            float k1 = k_n[row_off + c0_idx + 1];

            if (p > 0) {
                float shift_bias = (h < (n_heads >> 1)) ? -4.0f : -0.5f;
                float s = 1.0f / (1.0f + expf(-(ks_logit[r * n_heads + h] + shift_bias)));
                float theta = 1.5707963267948966f * s;
                float cs_k = cosf(theta);
                float sn_k = sinf(theta);
                int prev_base = ((p - 1) & 15) * dim + c0_idx;
                k0 = cs_k * k0 + sn_k * prev_qn_ring[prev_base];
                k1 = cs_k * k1 + sn_k * prev_qn_ring[prev_base + 1];
            }

            float inv_freq = powf(10000.0f, -2.0f * (float)pair_in_h / (float)head_dim);
            float ang = (float)p * inv_freq;
            float sn = sinf(ang);
            float cs = cosf(ang);

            q_rope_out[row_off + c0_idx]     = q0 * cs - q1 * sn;
            q_rope_out[row_off + c0_idx + 1] = q0 * sn + q1 * cs;

            k_ring[rslot_base + c0_idx]     = k0 * cs - k1 * sn;
            k_ring[rslot_base + c0_idx + 1] = k0 * sn + k1 * cs;
            v_ring[rslot_base + c0_idx]     = v_in[row_off + c0_idx];
            v_ring[rslot_base + c0_idx + 1] = v_in[row_off + c0_idx + 1];
        }
        __syncthreads();

        for (int i = tid; i < dim; i += blockDim.x) {
            prev_qn_ring[(p & 15) * dim + i] = q_n[row_off + i];
        }
        __syncthreads();
    }
}

__global__ void k_flagship_trunk_ring_write_f32(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ q_out,
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    int m_pos,
    int dim,
    int head_dim,
    int ring_cap,
    int use_rope)
{
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = dim >> 1;
    if (pair_idx >= half_dim) return;

    int c0 = 2 * pair_idx;
    int rslot = (m_pos % ring_cap) * dim + c0;

    float q0 = q_in[c0];
    float q1 = q_in[c0 + 1];
    float k0 = k_in[c0];
    float k1 = k_in[c0 + 1];

    if (use_rope) {
        int half_hd = head_dim >> 1;
        int pair_in_h = pair_idx % half_hd;
        float inv_freq = powf(10000.0f, -2.0f * (float)pair_in_h / (float)head_dim);
        float ang = (float)m_pos * inv_freq;
        float sn = sinf(ang);
        float cs = cosf(ang);
        q_out[c0]     = q0 * cs - q1 * sn;
        q_out[c0 + 1] = q0 * sn + q1 * cs;
        k_ring[rslot]     = k0 * cs - k1 * sn;
        k_ring[rslot + 1] = k0 * sn + k1 * cs;
    } else {
        q_out[c0]     = q0;
        q_out[c0 + 1] = q1;
        k_ring[rslot]     = k0;
        k_ring[rslot + 1] = k1;
    }
    v_ring[rslot]     = v_in[c0];
    v_ring[rslot + 1] = v_in[c0 + 1];
}

__global__ void k_flagship_c1_ema_scan_f32(const float* __restrict__ co, const float* __restrict__ pe, float* __restrict__ cbs, float* __restrict__ cba, int mf, int dim) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= dim) return;
    float acc = cbs[col];
    for (int m = 0; m < mf; ++m) { float pm = pe[m]; acc = (1.0f - pm) * acc + pm * co[(size_t)m * dim + col]; cba[(size_t)m * dim + col] = acc; }
    cbs[col] = acc;
}

__global__ void k_flagship_rmsnorm_add_f32(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ res, float* __restrict__ out, int rows, int dim, float eps) {
    int r = blockIdx.x; if (r >= rows) return;
    size_t o = (size_t)r * dim; float sq = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) { float v = x[o + c]; sq += v * v; }
    sq = block_reduce_sum(sq); __shared__ float si;
    if (threadIdx.x == 0) si = rsqrtf(sq / (float)dim + eps);
    __syncthreads(); float inv = si;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) out[o + c] = res[o + c] + x[o + c] * inv * w[c];
}

__global__ void k_flagship_rmsnorm_add_dual_f32(const float* __restrict__ x, const float* __restrict__ w1, const float* __restrict__ res, const float* __restrict__ w2, float* __restrict__ xm, float* __restrict__ h2, int rows, int dim, float eps) {
    int r = blockIdx.x; if (r >= rows) return;
    size_t o = (size_t)r * dim; float sq1 = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) { float v = x[o + c]; sq1 += v * v; }
    sq1 = block_reduce_sum(sq1); __shared__ float si;
    if (threadIdx.x == 0) si = rsqrtf(sq1 / (float)dim + eps);
    __syncthreads(); float inv1 = si, sq2 = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) { float m = res[o + c] + x[o + c] * inv1 * w1[c]; xm[o + c] = m; sq2 += m * m; }
    sq2 = block_reduce_sum(sq2);
    if (threadIdx.x == 0) si = rsqrtf(sq2 / (float)dim + eps);
    __syncthreads(); float inv2 = si;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) h2[o + c] = xm[o + c] * inv2 * w2[c];
}

__global__ void k_flagship_add3_rmsnorm_f32(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c, const float* __restrict__ w, float* __restrict__ x1, float* __restrict__ h2, int rows, int dim, float eps) {
    int r = blockIdx.x; if (r >= rows) return;
    size_t o = (size_t)r * dim; float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { float v = (a[o + i] + b[o + i]) + c[o + i]; x1[o + i] = v; sq += v * v; }
    sq = block_reduce_sum(sq); __shared__ float si;
    if (threadIdx.x == 0) si = rsqrtf(sq / (float)dim + eps);
    __syncthreads(); float inv = si;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) h2[o + i] = x1[o + i] * inv * w[i];
}

__global__ void k_flagship_axpy_ctx_gate_add_f32(const float* __restrict__ x1, const float* __restrict__ ffn, const float* __restrict__ h, const float* __restrict__ e, const float* __restrict__ sc, float* __restrict__ out, int rows, int dim) {
    int r = blockIdx.x; if (r >= rows) return;
    size_t b = (size_t)r * dim; float sh = 0.0f, se = 0.0f, dt = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) { float hv = h[b + c], ev = e[b + c]; sh += hv * hv; se += ev * ev; dt += hv * ev; }
    sh = block_reduce_sum(sh); se = block_reduce_sum(se); dt = block_reduce_sum(dt);
    __shared__ float sal;
    if (threadIdx.x == 0) {
        float id = 1.0f / (float)dim, z = dt * rsqrtf(sh * id + 1e-6f) * rsqrtf(se * id + 1e-6f) * rsqrtf((float)dim);
        sal = 1.0f / (1.0f + expf(-z));
    }
    __syncthreads(); float al = sal;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) out[b + c] = (x1[b + c] + ffn[b + c]) + al * sc[c] * e[b + c];
}

__global__ void k_flagship_dechunk_pos_batched_f32(const float* __restrict__ xe, const float* __restrict__ dtb, const float* __restrict__ cs, const float* __restrict__ cpe, const int* __restrict__ sri, const int* __restrict__ cpa, float* __restrict__ out, int rows, int dl, int ks) {
    int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && i < dl) {
        int dr = sri[r], cp = cpa[r], ss = (cp < ks - 1) ? cp : (ks - 1);
        out[(size_t)r * dl + i] = xe[(size_t)r * dl + i] + cs[i] * dtb[((size_t)dr * ks + ss) * dl + i] + cpe[(size_t)cp * dl + i];
    }
}

__global__ void k_flagship_local_fused_prep_ring_f32(const float* __restrict__ h1, const float* __restrict__ pa, const float* __restrict__ qnw, const float* __restrict__ knw, const float* __restrict__ cw, float* __restrict__ cr, float* __restrict__ pqr, float* __restrict__ kr, float* __restrict__ vr, float* __restrict__ c4, float* __restrict__ qr, float* __restrict__ gs, int sp, int rows, int dim, int nh, int hd, int pstr, int rcap, float eps) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, hd2 = dim >> 1, hhd = hd >> 1;
    __shared__ float sqn[1024], skn[1024];
    for (int r = 0; r < rows; ++r) {
        int p = sp + r, ro = r * dim; const float* pr = pa + (size_t)r * pstr;
        for (int h = wid; h < nh; h += 8) {
            int ho = h * hd; float qq = 0.0f, kk = 0.0f;
            for (int j = lane; j < hd; j += 32) { float qv = pr[ho + j], kv = pr[dim + ho + j]; qq += qv * qv; kk += kv * kv; }
            float iq = rsqrtf(fs_warp_sum(qq) / (float)hd + eps), ik = rsqrtf(fs_warp_sum(kk) / (float)hd + eps);
            for (int j = lane; j < hd; j += 32) { sqn[ho + j] = pr[ho + j] * iq * qnw[j]; skn[ho + j] = pr[dim + ho + j] * ik * knw[j]; }
        }
        for (int i = tid; i < dim; i += blockDim.x) {
            float h0 = h1[ro + i], m1 = (p >= 1) ? cr[((p - 1) & 15) * dim + i] : 0.0f;
            float m2 = (p >= 2) ? cr[((p - 2) & 15) * dim + i] : 0.0f, m3 = (p >= 3) ? cr[((p - 3) & 15) * dim + i] : 0.0f;
            c4[ro + i] = cw[i] * h0 + cw[dim + i] * m1 + cw[2 * dim + i] * m2 + cw[3 * dim + i] * m3;
        }
        if (tid < nh) gs[r * nh + tid] = pr[3 * dim + nh + tid];
        __syncthreads();
        for (int i = tid; i < dim; i += blockDim.x) cr[(p & 15) * dim + i] = h1[ro + i];
        const float *vrw = pr + 2 * dim, *ksr = pr + 3 * dim; int rsb = (p % rcap) * dim;
        for (int pi = tid; pi < hd2; pi += blockDim.x) {
            int c0 = 2 * pi, h = c0 / hd, pih = pi % hhd;
            float q0 = sqn[c0], q1 = sqn[c0 + 1], k0 = skn[c0], k1 = skn[c0 + 1];
            if (p > 0) {
                float sb = (h < (nh >> 1)) ? -4.0f : -0.5f, th = 1.5707963267948966f / (1.0f + expf(-(ksr[h] + sb)));
                float ck = cosf(th), sk = sinf(th); int pb = ((p - 1) & 15) * dim + c0;
                k0 = ck * k0 + sk * pqr[pb]; k1 = ck * k1 + sk * pqr[pb + 1];
            }
            float ang = (float)p * powf(10000.0f, -2.0f * (float)pih / (float)hd), sn = sinf(ang), cs = cosf(ang);
            qr[ro + c0] = q0 * cs - q1 * sn; qr[ro + c0 + 1] = q0 * sn + q1 * cs;
            kr[rsb + c0] = k0 * cs - k1 * sn; kr[rsb + c0 + 1] = k0 * sn + k1 * cs;
            vr[rsb + c0] = vrw[c0]; vr[rsb + c0 + 1] = vrw[c0 + 1];
        }
        __syncthreads();
        for (int i = tid; i < dim; i += blockDim.x) pqr[(p & 15) * dim + i] = sqn[i];
        __syncthreads();
    }
}

__global__ void k_flagship_local_prefill_qn_kn_c4_f32(const float* __restrict__ h1, const float* __restrict__ pa, const float* __restrict__ qnw, const float* __restrict__ knw, const float* __restrict__ cw, const float* __restrict__ cr, float* __restrict__ qno, float* __restrict__ kno, float* __restrict__ c4, float* __restrict__ gs, int sp, int rows, int dim, int nh, int hd, int pstr, float eps) {
    int r = blockIdx.x; if (r >= rows) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, p = sp + r;
    size_t ro = (size_t)r * dim; const float* pr = pa + (size_t)r * pstr;
    for (int h = wid; h < nh; h += 8) {
        int ho = h * hd; float qq = 0.0f, kk = 0.0f;
        for (int j = lane; j < hd; j += 32) { float qv = pr[ho + j], kv = pr[dim + ho + j]; qq += qv * qv; kk += kv * kv; }
        float iq = rsqrtf(fs_warp_sum(qq) / (float)hd + eps), ik = rsqrtf(fs_warp_sum(kk) / (float)hd + eps);
        for (int j = lane; j < hd; j += 32) { qno[ro + ho + j] = pr[ho + j] * iq * qnw[j]; kno[ro + ho + j] = pr[dim + ho + j] * ik * knw[j]; }
    }
    for (int i = tid; i < dim; i += blockDim.x) {
        float h0 = h1[ro + i];
        float m1 = (r >= 1) ? h1[(size_t)(r - 1) * dim + i] : ((p >= 1) ? cr[((p - 1) & 15) * dim + i] : 0.0f);
        float m2 = (r >= 2) ? h1[(size_t)(r - 2) * dim + i] : ((p >= 2) ? cr[((p - 2) & 15) * dim + i] : 0.0f);
        float m3 = (r >= 3) ? h1[(size_t)(r - 3) * dim + i] : ((p >= 3) ? cr[((p - 3) & 15) * dim + i] : 0.0f);
        c4[ro + i] = cw[i] * h0 + cw[dim + i] * m1 + cw[2 * dim + i] * m2 + cw[3 * dim + i] * m3;
    }
    if (tid < nh) gs[(size_t)r * nh + tid] = pr[3 * dim + nh + tid];
}

__global__ void k_flagship_ring_extract_hist_f32(const float* __restrict__ kr, const float* __restrict__ vr, float* __restrict__ ke, float* __restrict__ ve, int sp, int pcnt, int dim, int rcap) {
    int s = blockIdx.x; if (s >= pcnt) return;
    size_t so = (size_t)((sp - pcnt + s) % rcap) * dim, doff = (size_t)s * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { ke[doff + i] = kr[so + i]; ve[doff + i] = vr[so + i]; }
}

__global__ void k_flagship_local_prefill_ks_rope_kv_f32(const float* __restrict__ pa, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ pqr, float* __restrict__ qr, float* __restrict__ ke, float* __restrict__ ve, int sp, int pcnt, int rows, int dim, int nh, int hd, int pstr) {
    int r = blockIdx.x; if (r >= rows) return;
    int tid = threadIdx.x, hd2 = dim >> 1, hhd = hd >> 1, p = sp + r;
    size_t ro = (size_t)r * dim, ko = (size_t)(pcnt + r) * dim;
    const float *pr = pa + (size_t)r * pstr, *vrw = pr + 2 * dim, *ksr = pr + 3 * dim;
    for (int pi = tid; pi < hd2; pi += blockDim.x) {
        int c0 = 2 * pi, h = c0 / hd, pih = pi % hhd;
        float q0 = qn[ro + c0], q1 = qn[ro + c0 + 1], k0 = kn[ro + c0], k1 = kn[ro + c0 + 1];
        if (p > 0) {
            float sb = (h < (nh >> 1)) ? -4.0f : -0.5f, th = 1.5707963267948966f / (1.0f + expf(-(ksr[h] + sb)));
            float ck = cosf(th), sk = sinf(th);
            float pq0 = (r >= 1) ? qn[(size_t)(r - 1) * dim + c0] : pqr[((p - 1) & 15) * dim + c0];
            float pq1 = (r >= 1) ? qn[(size_t)(r - 1) * dim + c0 + 1] : pqr[((p - 1) & 15) * dim + c0 + 1];
            k0 = ck * k0 + sk * pq0; k1 = ck * k1 + sk * pq1;
        }
        float ang = (float)p * powf(10000.0f, -2.0f * (float)pih / (float)hd), sn = sinf(ang), cs = cosf(ang);
        qr[ro + c0] = q0 * cs - q1 * sn; qr[ro + c0 + 1] = q0 * sn + q1 * cs;
        ke[ko + c0] = k0 * cs - k1 * sn; ke[ko + c0 + 1] = k0 * sn + k1 * cs;
        ve[ko + c0] = vrw[c0]; ve[ko + c0 + 1] = vrw[c0 + 1];
    }
}

__global__ void k_flagship_local_prefill_commit_rings_f32(const float* __restrict__ h1, const float* __restrict__ qn, const float* __restrict__ ke, const float* __restrict__ ve, float* __restrict__ cr, float* __restrict__ pqr, float* __restrict__ kr, float* __restrict__ vr, int sp, int pcnt, int rows, int tr, int dim, int rcap) {
    int idx = blockIdx.x; if (idx >= tr) return;
    int r = rows - tr + idx, p = sp + r, k16 = (rows < 16) ? rows : 16, kkv = (rows < rcap) ? rows : rcap;
    if (r >= rows - k16) {
        size_t s16 = (size_t)(p & 15) * dim, ro = (size_t)r * dim;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) { cr[s16 + i] = h1[ro + i]; pqr[s16 + i] = qn[ro + i]; }
    }
    if (r >= rows - kkv) {
        size_t skv = (size_t)(p % rcap) * dim, ko = (size_t)(pcnt + r) * dim;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) { kr[skv + i] = ke[ko + i]; vr[skv + i] = ve[ko + i]; }
    }
}

__global__ void k_flagship_trunk_swa_prep_f32(const float* __restrict__ qkv, const float* __restrict__ qnw, const float* __restrict__ knw, float* __restrict__ qr, float* __restrict__ kd, float* __restrict__ vd, int ms, int pcnt, int rows, int dim, int nh, int hd, int rcap, int to_ring, float eps) {
    int r = blockIdx.x; if (r >= rows) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, hhd = hd >> 1, mp = ms + r;
    const float* qr0 = qkv + (size_t)r * (3 * dim);
    size_t qo = (size_t)r * dim, ko = to_ring ? (size_t)(mp % rcap) * dim : (size_t)(pcnt + r) * dim;
    for (int h = wid; h < nh; h += 8) {
        int ho = h * hd; float qq = 0.0f, kk = 0.0f;
        for (int j = lane; j < hd; j += 32) { float qv = qr0[ho + j], kv = qr0[dim + ho + j]; qq += qv * qv; kk += kv * kv; }
        float iq = rsqrtf(fs_warp_sum(qq) / (float)hd + eps), ik = rsqrtf(fs_warp_sum(kk) / (float)hd + eps);
        for (int pr = lane; pr < hhd; pr += 32) {
            int j0 = 2 * pr, j1 = j0 + 1;
            float q0 = qr0[ho + j0] * iq * qnw[j0], q1 = qr0[ho + j1] * iq * qnw[j1];
            float k0 = qr0[dim + ho + j0] * ik * knw[j0], k1 = qr0[dim + ho + j1] * ik * knw[j1];
            float ang = (float)mp * powf(10000.0f, -2.0f * (float)pr / (float)hd), sn = sinf(ang), cs = cosf(ang);
            qr[qo + ho + j0] = q0 * cs - q1 * sn; qr[qo + ho + j1] = q0 * sn + q1 * cs;
            kd[ko + ho + j0] = k0 * cs - k1 * sn; kd[ko + ho + j1] = k0 * sn + k1 * cs;
            vd[ko + ho + j0] = qr0[2 * dim + ho + j0]; vd[ko + ho + j1] = qr0[2 * dim + ho + j1];
        }
    }
}

__global__ void k_flagship_ring_commit_kv_tail_f32(const float* __restrict__ ks, const float* __restrict__ vs, float* __restrict__ kr, float* __restrict__ vr, int ms, int soff, int rows, int kk, int dim, int rcap) {
    int idx = blockIdx.x; if (idx >= kk) return;
    int r = rows - kk + idx; size_t d0 = (size_t)((ms + r) % rcap) * dim, s0 = (size_t)(soff + r) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { kr[d0 + i] = ks[s0 + i]; vr[d0 + i] = vs[s0 + i]; }
}

__global__ void k_flagship_copy_rows_offset_f32(const float* __restrict__ ki, const float* __restrict__ vi, float* __restrict__ ke, float* __restrict__ ve, int pcnt, int rows, int dim) {
    int r = blockIdx.x; if (r >= rows) return;
    size_t s0 = (size_t)r * dim, d0 = (size_t)(pcnt + r) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { ke[d0 + i] = ki[s0 + i]; ve[d0 + i] = vi[s0 + i]; }
}

__global__ void k_flagship_sdpa_unified_f32(const float* __restrict__ q, const float* __restrict__ kvk, const float* __restrict__ kvv, const float* __restrict__ gl, float* __restrict__ out, float* __restrict__ lse, int bp, int nh, int hd, int win, int rcap, int is_ring) {
    int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, dim = nh * hd;
    int p = bp + r, act = (p + 1 < win) ? (p + 1) : win, old = p + 1 - act;
    float sc = rsqrtf((float)hd); __shared__ float sq[128], ss[512], sw[4], smx, ssm;
    const float* qh = q + ((size_t)r * nh + h) * hd;
    for (int j = tid; j < hd; j += blockDim.x) sq[j] = qh[j] * sc;
    __syncthreads();
    float lmx = -1e30f;
    for (int s = wid; s < act; s += 4) {
        int sl = is_ring ? ((old + s) % rcap) : (old + s);
        const float* kh = kvk + (size_t)sl * dim + h * hd; float dt = 0.0f;
        for (int j = lane; j < hd; j += 32) dt += sq[j] * kh[j];
        dt = fs_warp_sum(dt);
        if (lane == 0) { ss[s] = dt; lmx = fmaxf(lmx, dt); }
    }
    __syncthreads();
    if (lane == 0) sw[wid] = lmx;
    __syncthreads();
    if (tid == 0) smx = fmaxf(fmaxf(sw[0], sw[1]), fmaxf(sw[2], sw[3]));
    __syncthreads();
    float mx = smx, lsm = 0.0f;
    for (int s = tid; s < act; s += blockDim.x) { float e = expf(ss[s] - mx); ss[s] = e; lsm += e; }
    lsm = fs_warp_sum(lsm);
    if (lane == 0) sw[wid] = lsm;
    __syncthreads();
    if (tid == 0) { float sm = sw[0] + sw[1] + sw[2] + sw[3]; ssm = sm; if (lse) lse[(size_t)r * nh + h] = mx + logf(fmaxf(sm, 1e-30f)); }
    __syncthreads();
    float inv = (ssm > 0.0f) ? (1.0f / ssm) : 0.0f, gt = gl ? (1.0f / (1.0f + expf(-gl[(size_t)r * nh + h]))) : 1.0f;
    float* oh = out + ((size_t)r * nh + h) * hd;
    for (int j = tid; j < hd; j += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < act; ++s) { int sl = is_ring ? ((old + s) % rcap) : (old + s); acc += ss[s] * kvv[(size_t)sl * dim + h * hd + j]; }
        float v = acc * inv; oh[j] = gl ? (v * gt) : v;
    }
}

__global__ void k_flagship_moe_unpack_norm_f32(const float* __restrict__ pm, const float* __restrict__ qnw, const float* __restrict__ knw, float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ vp, float* __restrict__ br, float* __restrict__ gl, float* __restrict__ gg, float* __restrict__ pt, float* __restrict__ gt, float* __restrict__ gv, float* __restrict__ zf, int rows, int dkv, int hkv, int hdkv, int dtpr, int htpr, int pstr, float eps) {
    int bx = blockIdx.x, r = blockIdx.y, tid = threadIdx.x; if (r >= rows) return;
    const float* s = pm + (size_t)r * pstr;
    if (bx == 0) {
        int wid = tid >> 5, lane = tid & 31; float *qd = qn + (size_t)r * dkv, *kd = kn + (size_t)r * dkv;
        for (int h = wid; h < hkv; h += 8) {
            int ho = h * hdkv; float qq = 0.0f, kk = 0.0f;
            for (int j = lane; j < hdkv; j += 32) { float qv = s[ho + j], kv = s[dkv + ho + j]; qq += qv * qv; kk += kv * kv; }
            float iq = rsqrtf(fs_warp_sum(qq) / (float)hdkv + eps), ik = rsqrtf(fs_warp_sum(kk) / (float)hdkv + eps);
            for (int j = lane; j < hdkv; j += 32) { qd[ho + j] = s[ho + j] * iq * qnw[j]; kd[ho + j] = s[dkv + ho + j] * ik * knw[j]; }
        }
        return;
    }
    int ov = 2 * dkv, ob = 3 * dkv, ogl = ob + hkv, ogg = ogl + hkv, otm = ogg + hkv, otg = otm + 5 * dtpr, otq = otg + 2 * htpr, ozf = otq + 2 * htpr;
    int rem = (ozf + 1) - ov;
    for (int idx = (bx - 1) * 256 + tid; idx < rem; idx += 768) {
        int c = ov + idx; float v = s[c];
        if (c < ob) vp[(size_t)r * dkv + (c - ov)] = v;
        else if (c < ogl) br[(size_t)r * hkv + (c - ob)] = v;
        else if (c < ogg) gl[(size_t)r * hkv + (c - ogl)] = v;
        else if (c < otm) gg[(size_t)r * hkv + (c - ogg)] = v;
        else if (c < otg) pt[(size_t)r * (5 * dtpr) + (c - otm)] = v;
        else if (c < otq) gt[(size_t)r * (2 * htpr) + (c - otg)] = v;
        else if (c < ozf) gv[(size_t)r * (2 * htpr) + (c - otq)] = v;
        else zf[r] = v;
    }
}

