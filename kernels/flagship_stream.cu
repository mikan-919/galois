// =============================================================================
// kernels/flagship_stream.cu — Zero-PCIe GPU-Resident O(1) Streaming & Parallel
// Batched Prefill Kernels for Project Galois Unified Flagship (`ICENet v2 x MES-MoE`).
// =============================================================================

#include "common.cuh"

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

__global__ void k_flagship_mes_bank_steps_f32(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ vp, const float* __restrict__ br, float* __restrict__ bk, float* __restrict__ bv, float* __restrict__ bk16, float* __restrict__ bv16, float* __restrict__ bm, float* __restrict__ bu, float* __restrict__ ud, int* __restrict__ bp, int* __restrict__ act_a, float* __restrict__ pk, float* __restrict__ pv, float* __restrict__ pb, float* __restrict__ olm, float* __restrict__ lse, int ms, int ns, int hkv, int hdkv, int ckv, int cap, float tau) {
    int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, dkv = hkv * hdkv;
    __shared__ __nv_bfloat16 s_ubk[256 * 64];
    __shared__ float sw[2], sv[1024], sbn[1024], sc[4], s_alp[128], s_kn[128];
    __shared__ int si[4], s_mch[128], s_new[128], s_snm[16], s_sni[16];
    float *bkh = bk + (size_t)h * cap * hdkv, *bvh = bv + (size_t)h * cap * hdkv, *k16 = bk16 + (size_t)h * cap * hdkv, *v16 = bv16 + (size_t)h * cap * hdkv;
    float *bmh = bm + (size_t)h * cap, *buh = bu + (size_t)h * cap, *udh = ud + (size_t)h * cap; int* bph = bp + (size_t)h * cap;
    float *pkh = pk + (size_t)h * ckv * hdkv, *pvh = pv + (size_t)h * ckv * hdkv, *pbh = pb + (size_t)h * ckv;
    int act = act_a[h]; float scl = rsqrtf((float)hdkv), rsl = (h < (hkv >> 1)) ? 0.0f : 0.08f;
    const bool flash64 = (hdkv == 64 && cap <= 256);
    const bool smem64  = (hdkv == 64 && cap <= 256 && ckv <= 128);
    for (int st = 0; st < ns; ++st) {
        int mp = ms + st, ci = mp / ckv, mc = (ci * ckv > cap) ? cap : (ci * ckv);
        const float *qh = qn + (size_t)st * dkv + h * hdkv, *kh = kn + (size_t)st * dkv + h * hdkv, *vh = vp + (size_t)st * dkv + h * hdkv;
        float* oh = olm + (size_t)st * dkv + h * hdkv; size_t li = (size_t)h * ns + st;
        if (ci == 0 || mc == 0 || act == 0) { if (tid < hdkv) oh[tid] = 0.0f; if (tid == 0) lse[li] = -1e30f; }
        else {
            float q16 = (tid < hdkv) ? bf16_round_dev(qh[tid] * scl) : 0.0f;
            for (int m = 0; m < mc; ++m) {
                if (bmh[m] > 0.0f) {
                    float ws = fs_warp_sum((tid < hdkv) ? (q16 * k16[m * hdkv + tid]) : 0.0f);
                    if (lane == 0) sw[wid] = ws; __syncthreads();
                    if (tid == 0) {
                        int p0 = bph[m];
                        float dec = rsl * logf(1.0f + ((mp > p0) ? (float)(mp - p0) : 0.0f));
                        sv[m] = flash64 ? bf16_round_dev((sw[0] + sw[1]) - dec) : (bf16_round_dev(sw[0] + sw[1]) - dec);
                    }
                    __syncthreads();
                } else { if (tid == 0) sv[m] = -1e30f; __syncthreads(); }
            }
            if (tid == 0) { float mx = -1e30f; for (int m = 0; m < mc; ++m) if (sv[m] > mx) mx = sv[m]; sc[0] = mx; }
            __syncthreads(); float mx = sc[0];
            if (mx < -1e20f) { if (tid < hdkv) oh[tid] = 0.0f; if (tid == 0) lse[li] = -1e30f; }
            else {
                if (tid == 0) { float gs = 0.0f; for (int m = 0; m < mc; ++m) { float e = (sv[m] > -1e20f) ? expf(sv[m] - mx) : 0.0f; sv[m] = e; gs += e; } sc[1] = gs; lse[li] = mx + logf(fmaxf(gs, 1e-30f)); }
                __syncthreads(); float inv = (sc[1] > 0.0f) ? (1.0f / sc[1]) : 0.0f, acc = 0.0f;
                for (int m = 0; m < mc; ++m) { float p = sv[m] * inv; if (tid == 0 && p > 1e-4f) udh[m] += p; float p16 = bf16_round_dev(p); if (p16 > 0.0f && tid < hdkv) acc += p16 * v16[m * hdkv + tid]; }
                if (tid < hdkv) oh[tid] = acc;
            }
        }
        __syncthreads(); int ps = mp % ckv;
        if (tid < hdkv) { pkh[ps * hdkv + tid] = kh[tid]; pvh[ps * hdkv + tid] = vh[tid]; }
        if (tid == 0) pbh[ps] = br[(size_t)st * hkv + h];
        __syncthreads();
        if ((mp + 1) % ckv == 0) {
            int t0 = ci * ckv; float ics = 1.0f / (float)ckv;
            if (smem64) {
                for (int m = 0; m < act; ++m) {
                    float bkv = bkh[m * 64 + tid], nw = fs_warp_sum(bkv * bkv);
                    if (lane == 0) sw[wid] = nw; __syncthreads();
                    float n2 = sw[0] + sw[1], inv_n = rsqrtf(n2 + 1e-12f);
                    s_ubk[m * 64 + tid] = __float2bfloat16(bkv * inv_n);
                    if (tid == 0) { buh[m] = 0.92f * buh[m] + udh[m] * ics; udh[m] = 0.0f; sbn[m] = sqrtf(n2 + 1e-12f); }
                    __syncthreads();
                }
                for (int i = 0; i < ckv; ++i) {
                    float kt = pkh[i * 64 + tid], knw = fs_warp_sum(kt * kt);
                    if (lane == 0) sw[wid] = knw; __syncthreads();
                    if (tid == 0) { float kn2 = sw[0] + sw[1]; s_kn[i] = sqrtf(kn2 + 1e-12f); sv[512 + i] = rsqrtf(kn2 + 1e-12f); }
                    __syncthreads();
                }
                for (int sub = 0; sub < ckv; sub += 16) {
                    int sub_len = (sub + 16 <= ckv) ? 16 : (ckv - sub), act_sub = act;
                    if (tid == 0) si[3] = 0;
                    __syncthreads();
                    for (int il = 0; il < sub_len; ++il) {
                        int i = sub + il;
                        float uki = bf16_round_dev(pkh[i * 64 + tid] * sv[512 + i]);
                        for (int m = 0; m < act_sub; ++m) {
                            float dw = fs_warp_sum(uki * __bfloat162float(s_ubk[m * 64 + tid]));
                            if (lane == 0) sw[wid] = dw; __syncthreads();
                            if (tid == 0) sv[m] = sw[0] + sw[1]; __syncthreads();
                        }
                        int snc = si[3];
                        for (int p = 0; p < snc; ++p) {
                            int pi = s_sni[p];
                            float ukp = bf16_round_dev(pkh[pi * 64 + tid] * sv[512 + pi]);
                            float dw = fs_warp_sum(uki * ukp);
                            if (lane == 0) sw[wid] = dw; __syncthreads();
                            if (tid == 0) sv[256 + p] = sw[0] + sw[1]; __syncthreads();
                        }
                        if (tid == 0) {
                            float bst = -2.0f; int mb = 0;
                            if (act_sub > 0) {
                                bst = -1e30f;
                                for (int m = 0; m < act_sub; ++m) if (sv[m] > bst) { bst = sv[m]; mb = m; }
                                if (bst >= tau) {
                                    for (int p = 0; p < snc; ++p) if (s_snm[p] == mb) { bst = -2.0f; break; }
                                }
                            }
                            for (int p = 0; p < snc; ++p) {
                                int pm = s_snm[p]; float ns2 = sv[256 + p];
                                if (ns2 > bst || (ns2 == bst && pm < mb)) { bst = ns2; mb = pm; }
                            }
                            float bt = 1.0f / (1.0f + expf(-pbh[i])), al = 0.0f;
                            int cm = -1, nw = 0;
                            if (bst >= tau) cm = mb;
                            else if (act < cap) { cm = act++; nw = 1; }
                            else {
                                int ev = 0, mp0 = bph[0]; float mu = buh[0];
                                for (int m = 1; m < cap; ++m) {
                                    float u = buh[m];
                                    if (u < mu - 1e-6f || (fabsf(u - mu) <= 1e-6f && (bph[m] < mp0 || (bph[m] == mp0 && m < ev)))) {
                                        mu = u; mp0 = bph[m]; ev = m;
                                    }
                                }
                                if (0.10f + 0.40f * bt >= mu) { cm = ev; nw = 1; }
                            }
                            if (cm >= 0) {
                                if (nw) {
                                    al = bt; bmh[cm] = bt; buh[cm] = 0.10f + 0.40f * bt;
                                    s_snm[snc] = cm; s_sni[snc] = i; si[3] = snc + 1;
                                } else {
                                    al = bt / (1.0f + expf(-8.0f * (bst - (tau - 0.15f))));
                                    bmh[cm] = (1.0f - al) * bmh[cm] + al * bt; buh[cm] += 0.10f * al;
                                }
                                bph[cm] = t0 + i;
                            }
                            s_mch[i] = cm; s_new[i] = nw; s_alp[i] = al; si[2] = act;
                        }
                        __syncthreads();
                        act = si[2];
                    }
                    if (sub + 16 < ckv) {
                        for (int il = 0; il < sub_len; ++il) {
                            int i = sub + il, cm = s_mch[i];
                            if (cm < 0) continue;
                            float uki = bf16_round_dev(pkh[i * 64 + tid] * sv[512 + i]);
                            if (s_new[i]) {
                                s_ubk[cm * 64 + tid] = __float2bfloat16(uki);
                                if (tid == 0) sbn[cm] = s_kn[i];
                                __syncthreads();
                            } else {
                                float al = s_alp[i];
                                float nk = (1.0f - al) * sbn[cm] * __bfloat162float(s_ubk[cm * 64 + tid]) + al * s_kn[i] * uki;
                                float nnw = fs_warp_sum(nk * nk);
                                if (lane == 0) sw[wid] = nnw; __syncthreads();
                                float nn2 = sw[0] + sw[1], inv_nn = rsqrtf(nn2 + 1e-12f);
                                s_ubk[cm * 64 + tid] = __float2bfloat16(nk * inv_nn);
                                if (tid == 0) sbn[cm] = sqrtf(nn2 + 1e-12f);
                                __syncthreads();
                            }
                        }
                    }
                }
                for (int i = 0; i < ckv; ++i) {
                    int cm = s_mch[i];
                    if (cm >= 0) {
                        int o = cm * 64 + tid;
                        float kt = pkh[i * 64 + tid], vt = pvh[i * 64 + tid], bt = 1.0f / (1.0f + expf(-pbh[i])), al = s_alp[i];
                        float nk = s_new[i] ? kt : ((1.0f - al) * bkh[o] + al * kt);
                        float nv = s_new[i] ? ((2.0f * bt) * vt) : ((1.0f - al) * bvh[o] + al * vt);
                        bkh[o] = nk; bvh[o] = nv; k16[o] = bf16_round_dev(nk); v16[o] = bf16_round_dev(nv);
                    }
                    __syncthreads();
                }
            } else {
                for (int m = 0; m < act; ++m) {
                    float bkv = (tid < hdkv) ? bkh[m * hdkv + tid] : 0.0f, nw = fs_warp_sum(bkv * bkv);
                    if (lane == 0) sw[wid] = nw; __syncthreads();
                    if (tid == 0) { buh[m] = 0.92f * buh[m] + udh[m] * ics; udh[m] = 0.0f; sbn[m] = rsqrtf(sw[0] + sw[1] + 1e-12f); }
                    __syncthreads();
                }
                for (int i = 0; i < ckv; ++i) {
                    float kt = (tid < hdkv) ? pkh[i * hdkv + tid] : 0.0f, vt = (tid < hdkv) ? pvh[i * hdkv + tid] : 0.0f, knw = fs_warp_sum(kt * kt);
                    if (lane == 0) sw[wid] = knw; __syncthreads();
                    if (tid == 0) sc[0] = rsqrtf(sw[0] + sw[1] + 1e-12f); __syncthreads();
                    for (int m = 0; m < act; ++m) {
                        float dw = fs_warp_sum(kt * ((tid < hdkv) ? bkh[m * hdkv + tid] : 0.0f));
                        if (lane == 0) sw[wid] = dw; __syncthreads();
                        if (tid == 0) sv[m] = (sw[0] + sw[1]) * sbn[m]; __syncthreads();
                    }
                    if (tid == 0) {
                        float bst = -1e30f; int mb = 0;
                        for (int m = 0; m < act; ++m) if (sv[m] > bst) { bst = sv[m]; mb = m; }
                        float sim = (act > 0) ? (bst * sc[0]) : -2.0f, bt = 1.0f / (1.0f + expf(-pbh[i])), al = 0.0f;
                        int cm = -1, nw = 0;
                        if (act > 0 && sim >= tau) cm = mb;
                        else if (act < cap) { cm = act++; nw = 1; }
                        else {
                            int ev = 0, mp0 = bph[0]; float mu = buh[0];
                            for (int m = 1; m < cap; ++m) { float u = buh[m]; if (u < mu - 1e-6f || (fabsf(u - mu) <= 1e-6f && bph[m] < mp0)) { mu = u; mp0 = bph[m]; ev = m; } }
                            if (0.10f + 0.40f * bt >= mu) { cm = ev; nw = 1; }
                        }
                        if (cm >= 0) {
                            if (nw) { al = bt; bmh[cm] = bt; buh[cm] = 0.10f + 0.40f * bt; }
                            else { al = bt / (1.0f + expf(-8.0f * (sim - (tau - 0.15f)))); bmh[cm] = (1.0f - al) * bmh[cm] + al * bt; buh[cm] += 0.10f * al; }
                            bph[cm] = t0 + i;
                        }
                        si[0] = cm; si[1] = nw; si[2] = act; sc[1] = bt; sc[2] = al;
                    }
                    __syncthreads(); int cm = si[0]; act = si[2];
                    if (cm >= 0) {
                        float nk = 0.0f;
                        if (tid < hdkv) {
                            int o = cm * hdkv + tid; float nv = si[1] ? ((2.0f * sc[1]) * vt) : ((1.0f - sc[2]) * bvh[o] + sc[2] * vt);
                            nk = si[1] ? kt : ((1.0f - sc[2]) * bkh[o] + sc[2] * kt);
                            bkh[o] = nk; bvh[o] = nv; k16[o] = bf16_round_dev(nk); v16[o] = bf16_round_dev(nv);
                        }
                        float nnw = fs_warp_sum(nk * nk); if (lane == 0) sw[wid] = nnw; __syncthreads();
                        if (tid == 0) sbn[cm] = rsqrtf(sw[0] + sw[1] + 1e-12f); __syncthreads();
                    }
                }
            }
            if (tid == 0) act_a[h] = act; __syncthreads();
        }
    }
}

__global__ void k_flagship_qaks_tpr_steps_f32(const float* __restrict__ r1, const float* __restrict__ r2, const float* __restrict__ q1, const float* __restrict__ q2, const float* __restrict__ f, const float* __restrict__ gam, const float* __restrict__ bet, const float* __restrict__ gv, float* __restrict__ pq1, float* __restrict__ ts, float* __restrict__ yo, int ms, int ns, int htpr) {
    int h = blockIdx.x, tid = threadIdx.x, fm = tid >> 4, a = tid & 15, dtpr = htpr * 16;
    __shared__ float sr1[16], sr2[16], sq1[16], sq2[16], sf[16], sm[3];
    float* srw = ts + (size_t)h * 4096 + fm * 256 + a * 16; float rs[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) rs[b] = srw[b];
    float pq = (tid < 16) ? pq1[h * 16 + tid] : 0.0f;
    for (int st = 0; st < ns; ++st) {
        int mp = ms + st; size_t vo = (size_t)st * dtpr + h * 16, ho = (size_t)st * htpr + h, go = (size_t)st * (2 * htpr) + 2 * h;
        if (tid < 16) {
            float r1v = r1[vo + tid], q1v = q1[vo + tid], u = r1v;
            if (mp > 0) { float g = gv[go], v = gv[go + 1], th = 1.5707963267948966f * tanhf((g / (1.0f + expf(-g))) * (1.0f + v)); u = cosf(th) * r1v + sinf(th) * pq; }
            float n2 = 1e-12f + u * u;
            #pragma unroll
            for (int m = 8; m > 0; m >>= 1) n2 += __shfl_xor_sync(0x0000ffffu, n2, m);
            float r1r = u * rsqrtf(n2), r2v = r2[vo + tid], q2v = q2[vo + tid];
            sr1[tid] = r1r; sr2[tid] = r2v; sq1[tid] = q1v; sq2[tid] = q2v; sf[tid] = f[vo + tid]; pq = q1v;
            float d1 = r1r * q1v, d2 = r2v * q2v;
            #pragma unroll
            for (int m = 8; m > 0; m >>= 1) { d1 += __shfl_xor_sync(0x0000ffffu, d1, m); d2 += __shfl_xor_sync(0x0000ffffu, d2, m); }
            if (tid == 0) { sm[0] = gam[ho]; sm[1] = bet[ho]; sm[2] = d1 * d2; }
        }
        __syncthreads();
        float gm = sm[0], bt = sm[1], qs = sm[2], s2 = 0.0f, q2s = 0.0f;
        #pragma unroll
        for (int b = 0; b < 16; ++b) { s2 += rs[b] * sr2[b]; q2s += rs[b] * sq2[b]; }
        float pp = s2 * sr1[a], hp = q2s * sq1[a];
        #pragma unroll
        for (int m = 8; m > 0; m >>= 1) { pp += __shfl_xor_sync(0xffffffffu, pp, m); hp += __shfl_xor_sync(0xffffffffu, hp, m); }
        float um = bt * (sf[fm] - gm * pp), ur1 = um * sr1[a];
        if (a == 0) yo[vo + fm] = gm * hp + qs * um;
        #pragma unroll
        for (int b = 0; b < 16; ++b) rs[b] = gm * rs[b] + ur1 * sr2[b];
        __syncthreads();
    }
    #pragma unroll
    for (int b = 0; b < 16; ++b) srw[b] = rs[b];
    if (tid < 16) pq1[h * 16 + tid] = pq;
}

__global__ void k_flagship_prefill_pool_segs_f32(
    const float* __restrict__ xe,
    const float* __restrict__ carry0,
    const int* __restrict__ seg_st,
    const int* __restrict__ seg_en,
    float* __restrict__ pool_out,
    int n_segs,
    int dl,
    int use_carry0)
{
    int seg = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (seg >= n_segs || col >= dl) return;
    float acc = (seg == 0 && use_carry0) ? carry0[col] : 0.0f;
    int r0 = seg_st[seg];
    int r1 = seg_en[seg];
    for (int r = r0; r < r1; ++r) {
        acc += xe[(size_t)r * dl + col];
    }
    pool_out[(size_t)seg * dl + col] = acc;
}

extern "C" {

void galois_cuda_flagship_axpby_f32(float* dst, const float* src, float alpha, float beta, int n) {
    if (n > 0) k_flagship_axpby_f32<<<(n + 255) / 256, 256>>>(dst, src, alpha, beta, n);
}

void galois_cuda_flagship_dechunk_pos_prep_f32(
    const float* x_enc, const float* dechunk_slots, const float* coarse_scale, const float* chunk_pos_emb,
    float* x_dec_out, const int* pos_host, int rows, int dl, int ks)
{
    if (rows <= 0 || dl <= 0) return;
    PosPack16 pack = {};
    int lim = (rows < 16) ? rows : 16;
    for (int i = 0; i < lim; ++i) pack.pos[i] = pos_host[i];
    k_flagship_dechunk_pos_prep_f32<<<dim3((dl + 127) / 128, lim), 128>>>(
        x_enc, dechunk_slots, coarse_scale, chunk_pos_emb, x_dec_out, pack, lim, dl, ks);
}

void galois_cuda_flagship_local_prep_ring_f32(
    const float* h1, const float* canon_w, const float* q_n, const float* k_n, const float* v_in, const float* ks_logit,
    float* canon_ring, float* prev_qn_ring, float* k_ring, float* v_ring,
    float* c4_out, float* q_rope_out,
    int start_pos, int rows, int dim, int n_heads, int head_dim, int ring_cap)
{
    if (rows > 0) {
        k_flagship_local_prep_ring_f32<<<1, 256>>>(
            h1, canon_w, q_n, k_n, v_in, ks_logit, canon_ring, prev_qn_ring, k_ring, v_ring,
            c4_out, q_rope_out, start_pos, rows, dim, n_heads, head_dim, ring_cap);
    }
}

void galois_cuda_flagship_c1_ema_scan_f32(const float* co, const float* pe, float* cbs, float* cba, int mf, int dim) {
    if (mf > 0 && dim > 0) k_flagship_c1_ema_scan_f32<<<(dim + 255) / 256, 256>>>(co, pe, cbs, cba, mf, dim);
}
void galois_cuda_flagship_rmsnorm_add_f32(const float* x, const float* w, const float* res, float* out, int rows, int dim, float eps) {
    if (rows > 0 && dim > 0) k_flagship_rmsnorm_add_f32<<<rows, (dim < 256) ? 64 : 256>>>(x, w, res, out, rows, dim, eps);
}
void galois_cuda_flagship_rmsnorm_add_dual_f32(const float* x, const float* w1, const float* res, const float* w2, float* xm, float* h2, int rows, int dim, float eps) {
    if (rows > 0 && dim > 0) k_flagship_rmsnorm_add_dual_f32<<<rows, (dim < 256) ? 64 : 256>>>(x, w1, res, w2, xm, h2, rows, dim, eps);
}
void galois_cuda_flagship_add3_rmsnorm_f32(const float* a, const float* b, const float* c, const float* w, float* x1, float* h2, int rows, int dim, float eps) {
    if (rows > 0 && dim > 0) k_flagship_add3_rmsnorm_f32<<<rows, (dim < 256) ? 64 : 256>>>(a, b, c, w, x1, h2, rows, dim, eps);
}
void galois_cuda_flagship_axpy_ctx_gate_add_f32(const float* x1, const float* ffn, const float* h2, const float* e, const float* sc, float* out, int rows, int dim) {
    if (rows > 0 && dim > 0) k_flagship_axpy_ctx_gate_add_f32<<<rows, 256>>>(x1, ffn, h2, e, sc, out, rows, dim);
}
void galois_cuda_flagship_dechunk_pos_batched_f32(const float* xe, const float* dtb, const float* cs, const float* cpe, const int* srh, const int* cph, float* out, int rows, int dl, int ks) {
    if (rows <= 0 || dl <= 0) return;
    size_t nb = (size_t)rows * sizeof(int);
    int* hp = static_cast<int*>(get_pinned_scratch(2 * nb));
    memcpy(hp, srh, nb);
    memcpy(hp + rows, cph, nb);
    int* di = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)2 * rows);
    cudaMemcpyAsync(di, hp, 2 * nb, cudaMemcpyHostToDevice, 0);
    k_flagship_dechunk_pos_batched_f32<<<dim3((dl + 127) / 128, rows), 128>>>(xe, dtb, cs, cpe, di, di + rows, out, rows, dl, ks);
}
void galois_cuda_flagship_local_fused_prep_ring_f32(const float* h1, const float* pa, const float* qnw, const float* knw, const float* cw, float* cr, float* pqr, float* kr, float* vr, float* c4, float* qr, float* gs, int sp, int rows, int dim, int nh, int hd, int pstr, int rcap, float eps) {
    if (rows > 0) k_flagship_local_fused_prep_ring_f32<<<1, 256>>>(h1, pa, qnw, knw, cw, cr, pqr, kr, vr, c4, qr, gs, sp, rows, dim, nh, hd, pstr, rcap, eps);
}

void galois_cuda_flagship_local_prefill_ring_f32(
    const float* h1, const float* pa, const float* qnw, const float* knw, const float* cw,
    float* cr, float* pqr, float* kr, float* vr,
    float* c4, float* qr, float* ke, float* ve, float* gs,
    int sp, int pcnt, int rows, int dim, int nh, int hd, int pstr, int rcap, float eps)
{
    if (rows <= 0) return;
    size_t nb = (size_t)rows * dim * sizeof(float);
    float* qn = (float*)pool_alloc(nb);
    float* kn = (float*)pool_alloc(nb);
    k_flagship_local_prefill_qn_kn_c4_f32<<<rows, 256>>>(h1, pa, qnw, knw, cw, cr, qn, kn, c4, gs, sp, rows, dim, nh, hd, pstr, eps);
    if (pcnt > 0) k_flagship_ring_extract_hist_f32<<<pcnt, 256>>>(kr, vr, ke, ve, sp, pcnt, dim, rcap);
    k_flagship_local_prefill_ks_rope_kv_f32<<<rows, 256>>>(pa, qn, kn, pqr, qr, ke, ve, sp, pcnt, rows, dim, nh, hd, pstr);
    int mr = (rcap > 16) ? rcap : 16;
    int tr = (rows < mr) ? rows : mr;
    k_flagship_local_prefill_commit_rings_f32<<<tr, 256>>>(h1, qn, ke, ve, cr, pqr, kr, vr, sp, pcnt, rows, tr, dim, rcap);
    pool_free(kn);
    pool_free(qn);
}

void galois_cuda_flagship_trunk_ring_write_f32(
    const float* q, const float* k, const float* v, float* qo, float* kr, float* vr,
    int mp, int dim, int hd, int rcap, int rope)
{
    int hd2 = dim >> 1;
    k_flagship_trunk_ring_write_f32<<<(hd2 + 255) / 256, 256>>>(q, k, v, qo, kr, vr, mp, dim, hd, rcap, rope);
}

void galois_cuda_flagship_trunk_swa_single_ring_f32(
    const float* qkv, const float* qnw, const float* knw, float* qr, float* kr, float* vr,
    int mp, int dim, int nh, int hd, int rcap, float eps)
{
    k_flagship_trunk_swa_prep_f32<<<1, 256>>>(qkv, qnw, knw, qr, kr, vr, mp, 0, 1, dim, nh, hd, rcap, 1, eps);
}

void galois_cuda_flagship_trunk_swa_prefill_ring_f32(
    const float* qkv, const float* qnw, const float* knw, float* qr, float* ke, float* ve, float* kr, float* vr,
    int ms, int pcnt, int rows, int dim, int nh, int hd, int rcap, float eps)
{
    if (rows <= 0) return;
    if (pcnt > 0) k_flagship_ring_extract_hist_f32<<<pcnt, 256>>>(kr, vr, ke, ve, ms, pcnt, dim, rcap);
    k_flagship_trunk_swa_prep_f32<<<rows, 256>>>(qkv, qnw, knw, qr, ke, ve, ms, pcnt, rows, dim, nh, hd, rcap, 0, eps);
    int kk = (rows < rcap) ? rows : rcap;
    k_flagship_ring_commit_kv_tail_f32<<<kk, 256>>>(ke, ve, kr, vr, ms, pcnt, rows, kk, dim, rcap);
}

void galois_cuda_flagship_ring_kv_prefill_prep_f32(
    const float* ki, const float* vi, float* ke, float* ve, float* kr, float* vr,
    int ms, int pcnt, int rows, int dim, int rcap)
{
    if (rows <= 0) return;
    if (pcnt > 0 && ke != nullptr && ve != nullptr) {
        k_flagship_ring_extract_hist_f32<<<pcnt, 256>>>(kr, vr, ke, ve, ms, pcnt, dim, rcap);
        k_flagship_copy_rows_offset_f32<<<rows, 256>>>(ki, vi, ke, ve, pcnt, rows, dim);
    }
    int kk = (rows < rcap) ? rows : rcap;
    k_flagship_ring_commit_kv_tail_f32<<<kk, 256>>>(ki, vi, kr, vr, ms, 0, rows, kk, dim, rcap);
}

void galois_cuda_flagship_ring_sdpa_f32(
    const float* q, const float* kr, const float* vr, float* out, float* lse,
    int sp, int rows, int nh, int hd, int win, int rcap)
{
    if (rows > 0 && nh > 0) k_flagship_sdpa_unified_f32<<<dim3(nh, rows), 128>>>(q, kr, vr, nullptr, out, lse, sp, nh, hd, win, rcap, 1);
}

void galois_cuda_flagship_ring_sdpa_gated_f32(
    const float* q, const float* kr, const float* vr, const float* gl, float* out, float* lse,
    int sp, int rows, int nh, int hd, int win, int rcap)
{
    if (rows > 0 && nh > 0) k_flagship_sdpa_unified_f32<<<dim3(nh, rows), 128>>>(q, kr, vr, gl, out, lse, sp, nh, hd, win, rcap, 1);
}

void galois_cuda_flagship_ring_sdpa_prefill_f32(
    const float* q, const float* ke, const float* ve, const float* gl, float* out, float* lse,
    int pcnt, int rows, int nh, int hd, int win)
{
    if (rows > 0 && nh > 0) k_flagship_sdpa_unified_f32<<<dim3(nh, rows), 128>>>(q, ke, ve, gl, out, lse, pcnt, nh, hd, win, 0, 0);
}

void galois_cuda_flagship_moe_unpack_norm_f32(
    const float* pm, const float* qnw, const float* knw,
    float* qn, float* kn, float* vp, float* br, float* gl, float* gg, float* pt, float* gt, float* gv, float* zf,
    int rows, int dkv, int hkv, int hdkv, int dtpr, int htpr, int pstr, float eps)
{
    if (rows > 0) k_flagship_moe_unpack_norm_f32<<<dim3(4, rows), 256>>>(pm, qnw, knw, qn, kn, vp, br, gl, gg, pt, gt, gv, zf, rows, dkv, hkv, hdkv, dtpr, htpr, pstr, eps);
}

void galois_cuda_flagship_mes_bank_steps_f32(
    const float* qn, const float* kn, const float* vp, const float* br,
    float* bk, float* bv, float* bk16, float* bv16, float* bm, float* bu, float* ud,
    int* bp, int* act, float* pk, float* pv, float* pb, float* olm, float* lse,
    int ms, int ns, int hkv, int hdkv, int ckv, int cap, float tau)
{
    if (ns > 0 && hkv > 0) k_flagship_mes_bank_steps_f32<<<hkv, 64>>>(qn, kn, vp, br, bk, bv, bk16, bv16, bm, bu, ud, bp, act, pk, pv, pb, olm, lse, ms, ns, hkv, hdkv, ckv, cap, tau);
}

void galois_cuda_flagship_mes_bank_step_f32(
    const float* qn, const float* kn, const float* vp, const float* br,
    float* bk, float* bv, float* bk16, float* bv16, float* bm, float* bu, float* ud,
    int* bp, int* act, float* pk, float* pv, float* pb, float* olm, float* lse,
    int mp, int hkv, int hdkv, int ckv, int cap, float tau)
{
    galois_cuda_flagship_mes_bank_steps_f32(qn, kn, vp, br, bk, bv, bk16, bv16, bm, bu, ud, bp, act, pk, pv, pb, olm, lse, mp, 1, hkv, hdkv, ckv, cap, tau);
}

void galois_cuda_flagship_qaks_tpr_steps_f32(
    const float* r1, const float* r2, const float* q1, const float* q2,
    const float* f, const float* gam, const float* bet, const float* gv,
    float* pq1, float* ts, float* yo, int ms, int ns, int htpr)
{
    if (ns > 0 && htpr > 0) k_flagship_qaks_tpr_steps_f32<<<htpr, 256>>>(r1, r2, q1, q2, f, gam, bet, gv, pq1, ts, yo, ms, ns, htpr);
}

void galois_cuda_flagship_qaks_tpr_step_f32(
    const float* r1, const float* r2, const float* q1, const float* q2,
    const float* f, const float* gam, const float* bet, const float* gv,
    float* pq1, float* ts, float* yo, int mp, int htpr)
{
    galois_cuda_flagship_qaks_tpr_steps_f32(r1, r2, q1, q2, f, gam, bet, gv, pq1, ts, yo, mp, 1, htpr);
}

void galois_cuda_flagship_prefill_pool_segs_f32(
    const float* xe, const float* carry0, const int* seg_st_host, const int* seg_en_host,
    float* pool_out, int n_segs, int dl, int use_carry0)
{
    if (n_segs <= 0 || dl <= 0) return;
    size_t nb = (size_t)n_segs * sizeof(int);
    int* h_pin = static_cast<int*>(get_pinned_scratch(2 * nb));
    memcpy(h_pin, seg_st_host, nb);
    memcpy(h_pin + n_segs, seg_en_host, nb);
    int* d_idx = ensure_buf(g_int_scratch, g_int_scratch_cap, (size_t)2 * n_segs);
    cudaMemcpyAsync(d_idx, h_pin, 2 * nb, cudaMemcpyHostToDevice, 0);
    k_flagship_prefill_pool_segs_f32<<<dim3((dl + 127) / 128, n_segs), 128>>>(
        xe, carry0, d_idx, d_idx + n_segs, pool_out, n_segs, dl, use_carry0);
}

} // extern "C"
