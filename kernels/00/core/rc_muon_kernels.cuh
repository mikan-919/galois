#pragma once
#include "00/common.cuh"

// =============================================================================
// RC-Muon: Rate- & Coherence-Aware Spectral Update (Zero Extra Tensor VRAM)
// =============================================================================

static float* g_rc_muon_telem_dev = nullptr;

__device__ __forceinline__ void rc_muon_clock_params(
    float raw_dtau, int rc_mode, float wd_base_lr, float aspect, float wd,
    float* out_dtau, float* out_beta1, float* out_ob1, float* out_beta2, float* out_decay)
{
    if (rc_mode >= 9) {
        bool allow_zero = (rc_mode == 9 || rc_mode == 10 || rc_mode == 15);
        float dt = (allow_zero && raw_dtau <= 0.0f) ? 0.0f : fminf(fmaxf(raw_dtau, 1e-3f), 64.0f);
        float b_clk = (dt == 1.0f) ? 0.95f : ((dt <= 0.0f) ? 1.0f : powf(0.95f, dt));
        float beta1 = 0.95f;
        float ob1 = 1.0f - 0.95f;
        float beta2 = 0.95f;
        float wd_dt = 1.0f;
        if (rc_mode == 9 || rc_mode == 15) {
            // Step-clocked Token-Sum NorMuon (1.0x): fixed beta1=beta2=0.95, step WD, grad scaled by dtau
            ob1 = (1.0f - 0.95f) * dt;
        } else if (rc_mode == 10) {
            // Step-clocked Token-Sum NorMuon + Sqrt(dtau) step scale
            float sq = (dt == 1.0f) ? 1.0f : sqrtf(fmaxf(dt, 1e-3f));
            ob1 = (1.0f - 0.95f) * dt;
            wd_dt = sq;
        } else if (rc_mode == 11) {
            // Data-Clock Decomposition: beta1-Clock Only (mu = 1)
            beta1 = b_clk;
            ob1 = 1.0f - beta1;
        } else if (rc_mode == 12) {
            // Data-Clock Decomposition: beta2-Clock Only (Marek et al. token half-life, mu = 1)
            beta2 = b_clk;
        } else if (rc_mode == 13) {
            // Data-Clock Decomposition: Per-Token WD-Clock Only (mu = 1)
            wd_dt = dt;
        } else if (rc_mode == 14) {
            // Token-Sum Entry + beta2-Clock + WD-Clock (isolating fixed step beta1=0.95 vs beta1=0.95^dtau)
            ob1 = (1.0f - 0.95f) * dt;
            beta2 = b_clk;
            wd_dt = dt;
        } else {
            // rc_mode == 16: 2D-Only Full Data-Clock (mu = 1)
            beta1 = b_clk;
            ob1 = 1.0f - beta1;
            beta2 = b_clk;
            wd_dt = dt;
        }
        float wd_step = fminf(fmaxf((wd_base_lr * aspect) * wd * wd_dt, 0.0f), 0.5f);
        *out_dtau = dt;
        *out_beta1 = beta1;
        *out_ob1 = ob1;
        *out_beta2 = beta2;
        *out_decay = 1.0f - wd_step;
    } else if (rc_mode >= 5) {
        // Clamp-free continuous semigroup clock (only positive safety bound)
        float dt = fminf(fmaxf(raw_dtau, 1e-3f), 64.0f);
        float b = (dt == 1.0f) ? 0.95f : powf(0.95f, dt);
        float wd_step = fminf(fmaxf((wd_base_lr * aspect) * wd * dt, 0.0f), 0.5f);
        *out_dtau = dt;
        *out_beta1 = b;
        *out_ob1 = 1.0f - b;
        *out_beta2 = b;
        *out_decay = 1.0f - wd_step;
    } else {
        float dt = fminf(fmaxf(raw_dtau, 0.25f), 16.0f);
        float b1 = fminf(fmaxf(powf(0.95f, dt), 0.65f), 0.97f);
        *out_dtau = dt;
        *out_beta1 = b1;
        *out_ob1 = 1.0f - b1;
        *out_beta2 = fminf(fmaxf(powf(0.95f, dt), 0.65f), 0.99f);
        float wd_step = fminf(fmaxf((wd_base_lr * aspect) * wd * dt, 0.0f), 0.05f);
        *out_decay = 1.0f - wd_step;
    }
}

__device__ __forceinline__ float pow_base_exact_or_cont(float base, float tau) {
    if (tau >= 1.0f && tau <= 65535.0f && tau == floorf(tau)) {
        unsigned int n = static_cast<unsigned int>(tau);
        float a = base;
        float r = (n & 1u) ? a : 1.0f;
        while ((n >>= 1u) != 0u) {
            a = a * a;
            if (n & 1u) r = r * a;
        }
        return r;
    }
    if (tau == 0.0f) return 1.0f;
    return powf(base, tau);
}

__device__ __forceinline__ float rc_muon_eval_scale_mode(
    float nm_sq, float nmp_sq, float ng_sq, float dot_mg,
    float* v_meta, float dtau, float beta1_step, int rc_mode, float* out_bc2, float* telem_dev)
{
    float e_prev = v_meta[0];
    float tau_prev = v_meta[1];
    bool b2_step_clock = (rc_mode == 9 || rc_mode == 10 || rc_mode == 11 || rc_mode == 13 || rc_mode == 15);
    float tau_inc = b2_step_clock ? 1.0f : dtau;
    float tau_now = tau_prev + tau_inc;
    float e_now = beta1_step * e_prev + (1.0f - beta1_step) * ng_sq;
    v_meta[0] = e_now;
    v_meta[1] = tau_now;

    // Exact telescoping bias correction for time-varying dtau: 1 - beta_ref^(sum dtau_k)
    // Matches host IEEE-754 f32::powi bit-for-bit whenever tau_now is an integer step count.
    float bc = fmaxf(1.0f - pow_base_exact_or_cont(0.95f, tau_now), 1e-6f);
    *out_bc2 = bc;

    // Convexity-bounded Drift-to-Diffusion Coherence Ratio: rho^2 = ||M_hat||^2 / e_hat in [0, 1]
    float rho_sq = fminf(fmaxf(nm_sq / (bc * e_now + 1e-30f), 0.0f), 1.0f);
    float gamma = (1.0f - beta1_step) / (1.0f + beta1_step);
    float raw_csnr = fminf(fmaxf((rho_sq - gamma) / fmaxf(1.0f - gamma, 1e-5f), 0.0f), 1.0f);

    float denom = sqrtf(nmp_sq * ng_sq) + 1e-20f;
    float raw_cos = (nmp_sq > 0.0f && ng_sq > 0.0f) ? fminf(fmaxf(dot_mg / denom, -1.0f), 1.0f) : 0.0f;

    float warm = (rc_mode >= 5)
        ? fmaxf(1.0f - pow_base_exact_or_cont(0.95f, tau_prev), 0.0f)
        : fminf(fmaxf(tau_prev * 0.25f, 0.0f), 1.0f);
    float c_snr = warm * raw_csnr;
    float cos_th = warm * raw_cos;

    float mult = 1.0f;
    if (rc_mode == 1) {
        // Mode 1: Continuous Data-Clock Only (beta1, beta2, bc, per-token WD, idle freeze), mult = 1.0
        mult = 1.0f;
    } else if (rc_mode == 2) {
        // Mode 2: Data-Clock + Classical Sqrt Rate (dtau^0.50)
        mult = sqrtf(fmaxf(dtau, 1e-3f));
    } else if (rc_mode == 3) {
        // Mode 3: Data-Clock + Fixed Quasi-Ballistic Exponent (dtau^0.74)
        mult = powf(fmaxf(dtau, 0.25f), 0.74f);
    } else if (rc_mode == 4) {
        // Mode 4: Data-Clock + SNR Exponent (dtau^(0.74 + 0.16*c_snr)), NO align_gate (exact dtau=1 degeneracy!)
        mult = powf(fmaxf(dtau, 0.25f), 0.74f + 0.16f * c_snr);
    } else if (rc_mode == 5) {
        // Mode 5: Zero-Constant Analytic RC-Muon: diffusive 0.5 -> ballistic 1.0 via natural 1 - 0.95^tau_prev ramp
        mult = (dtau == 1.0f) ? 1.0f : powf(dtau, 0.50f + 0.50f * c_snr);
    } else if (rc_mode == 6) {
        // Mode 6: 1-Constant Analytic RC-Muon: 0.75 -> 1.00 ballistic ceiling, zero clamps/gates/offsets
        mult = (dtau == 1.0f) ? 1.0f : powf(dtau, 0.75f + 0.25f * c_snr);
    } else if (rc_mode == 7) {
        // Mode 7: Zero-Constant Unclamped Data-Clock Only (mult = 1.0, 4 B/matrix state)
        mult = 1.0f;
    } else if (rc_mode == 8) {
        // Mode 8: Zero-Constant Unclamped Data-Clock + Diffusive Sqrt (mult = dtau^0.50, 4 B/matrix state)
        mult = (dtau == 1.0f) ? 1.0f : sqrtf(dtau);
    } else if (rc_mode == 10) {
        // Mode 10: Step-clocked Token-Sum NorMuon + Diffusive Sqrt (mult = dtau^0.50)
        mult = (dtau == 1.0f) ? 1.0f : sqrtf(fmaxf(dtau, 1e-3f));
    } else if (rc_mode >= 9 && rc_mode <= 16) {
        // Modes 9, 11..16: Unit-rate (mult = 1.0) Token-Sum and Data-Clock decomposition ablations
        mult = 1.0f;
    } else {
        // Mode 0: Original Full RC-Muon (with NS5 -0.05 centered align_gate)
        float rate_mult = powf(fmaxf(dtau, 0.25f), 0.74f + 0.16f * c_snr);
        float cos_eff = cos_th + 0.05f * warm;
        float align_gate = (cos_eff >= 0.0f)
            ? (1.0f + 0.25f * cos_eff + 0.15f * c_snr)
            : (1.0f / (1.0f - 0.45f * cos_eff));
        float max_mult = fmaxf(1.45f, 1.15f * dtau);
        mult = fminf(fmaxf(rate_mult * align_gate, 0.55f), max_mult);
    }

    if (telem_dev != nullptr) {
        atomicAdd(&telem_dev[0], mult);
        atomicAdd(&telem_dev[1], c_snr);
        atomicAdd(&telem_dev[2], cos_th);
        atomicAdd(&telem_dev[3], 1.0f);
    }
    return mult;
}

__device__ __forceinline__ float rc_muon_eval_scale(
    float nm_sq, float nmp_sq, float ng_sq, float dot_mg,
    float* v_meta, float dtau, float beta1_step, float* out_bc2, float* telem_dev)
{
    // Canonical Zero-Constant Submodule Data-Clock + Diffusive Sqrt (rc_mode = 8)
    return rc_muon_eval_scale_mode(nm_sq, nmp_sq, ng_sq, dot_mg, v_meta, dtau, beta1_step, 8, out_bc2, telem_dev);
}

template <bool G_BF16, bool M_BF16>
__global__ void k_rc_muon_nesterov_stats_batched_vec_ex(
    const void* const* __restrict__ g_ptrs, void* const* __restrict__ m_ptrs,
    float* __restrict__ x_all, float* __restrict__ stats_arr, int count, int n, float beta1,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm)
{
    int b = blockIdx.y;
    const void* g_raw = g_ptrs[b]; void* m_raw = m_ptrs[b]; float* x = x_all + (size_t)b * n;
    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    const float ob1 = 1.0f - beta1;
    float acc_x = 0.0f, acc_m = 0.0f, acc_mp = 0.0f, acc_g = 0.0f, acc_dot = 0.0f;
    uintptr_t g_mask = G_BF16 ? 7ULL : 15ULL;
    uintptr_t m_mask = M_BF16 ? 7ULL : 15ULL;
    if ((n & 3) == 0 && (((uintptr_t)g_raw & g_mask) == 0) && (((uintptr_t)m_raw & m_mask) == 0) && (((uintptr_t)x & 15ULL) == 0)) {
        int n4 = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(x);
        for (int i4 = blockIdx.x * blockDim.x + threadIdx.x; i4 < n4; i4 += gridDim.x * blockDim.x) {
            float4 gv, mv, xv;
            if constexpr (G_BF16) {
                uint2 u = reinterpret_cast<const uint2*>(g_raw)[i4];
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                gv = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                gv = reinterpret_cast<const float4*>(g_raw)[i4];
            }
            if constexpr (M_BF16) {
                uint2 u = reinterpret_cast<const uint2*>(m_raw)[i4];
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                mv = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                mv = reinterpret_cast<const float4*>(m_raw)[i4];
            }
            #define RCMN(L) do { \
                float gi = gv.L * gscale; \
                float mp = mv.L; \
                float mi = beta1 * mp + ob1 * gi; \
                mv.L = mi; \
                float xi = beta1 * mi + ob1 * gi; \
                xv.L = xi; \
                acc_x += xi * xi; \
                acc_m += mi * mi; \
                acc_mp += mp * mp; \
                acc_g += gi * gi; \
                acc_dot += mp * gi; \
            } while (0)
            RCMN(x); RCMN(y); RCMN(z); RCMN(w);
            #undef RCMN
            if constexpr (M_BF16) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(mv.x, mv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(mv.z, mv.w);
                reinterpret_cast<uint2*>(m_raw)[i4] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            } else {
                reinterpret_cast<float4*>(m_raw)[i4] = mv;
            }
            x4[i4] = xv;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            float gi = (G_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_raw)[i]) : reinterpret_cast<const float*>(g_raw)[i]) * gscale;
            float mp = M_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(m_raw)[i]) : reinterpret_cast<const float*>(m_raw)[i];
            float mi = beta1 * mp + ob1 * gi;
            if constexpr (M_BF16) reinterpret_cast<__nv_bfloat16*>(m_raw)[i] = __float2bfloat16_rn(mi);
            else reinterpret_cast<float*>(m_raw)[i] = mi;
            float xi = beta1 * mi + ob1 * gi; x[i] = xi;
            acc_x += xi * xi;
            acc_m += mi * mi;
            acc_mp += mp * mp;
            acc_g += gi * gi;
            acc_dot += mp * gi;
        }
    }
    __shared__ float sh[5][8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    acc_x = warp_reduce_sum(acc_x);
    acc_m = warp_reduce_sum(acc_m);
    acc_mp = warp_reduce_sum(acc_mp);
    acc_g = warp_reduce_sum(acc_g);
    acc_dot = warp_reduce_sum(acc_dot);
    if (lane == 0) {
        sh[0][wid] = acc_x;
        sh[1][wid] = acc_m;
        sh[2][wid] = acc_mp;
        sh[3][wid] = acc_g;
        sh[4][wid] = acc_dot;
    }
    __syncthreads();
    if (wid == 0) {
        float vx = (lane < nwarps) ? sh[0][lane] : 0.0f;
        float vm = (lane < nwarps) ? sh[1][lane] : 0.0f;
        float vmp = (lane < nwarps) ? sh[2][lane] : 0.0f;
        float vg = (lane < nwarps) ? sh[3][lane] : 0.0f;
        float vd = (lane < nwarps) ? sh[4][lane] : 0.0f;
        vx = warp_reduce_sum(vx);
        vm = warp_reduce_sum(vm);
        vmp = warp_reduce_sum(vmp);
        vg = warp_reduce_sum(vg);
        vd = warp_reduce_sum(vd);
        if (lane == 0) {
            size_t base = (size_t)b * 64 + blockIdx.x;
            size_t stride = (size_t)count * 64;
            stats_arr[base]              = vx;
            stats_arr[stride + base]     = vm;
            stats_arr[2 * stride + base] = vmp;
            stats_arr[3 * stride + base] = vg;
            stats_arr[4 * stride + base] = vd;
        }
    }
}

__global__ void k_rc_muon_compute_scale(
    float* const* __restrict__ v_ptrs, const float* __restrict__ partials_arr,
    float* __restrict__ norm_sq_out,
    float* __restrict__ lr_out, float* __restrict__ bc2_out,
    int count, int nb, int rows, float lr_base, float dtau, float beta1_step, float* telem_dev)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    size_t base = (size_t)b * 64;
    size_t stride = (size_t)count * 64;
    float vx = 0.0f, nm_sq = 0.0f, nmp_sq = 0.0f, ng_sq = 0.0f, dot_mg = 0.0f;
    for (int j = 0; j < nb; ++j) {
        vx     += partials_arr[base + j];
        nm_sq  += partials_arr[stride + base + j];
        nmp_sq += partials_arr[2 * stride + base + j];
        ng_sq  += partials_arr[3 * stride + base + j];
        dot_mg += partials_arr[4 * stride + base + j];
    }
    norm_sq_out[b] = vx;
    float bc2 = 1.0f;
    float mult = rc_muon_eval_scale(nm_sq, nmp_sq, ng_sq, dot_mg, v_ptrs[b] + rows, dtau, beta1_step, &bc2, telem_dev);
    lr_out[b] = lr_base * mult;
    bc2_out[b] = bc2;
}

__global__ void k_rc_muon_apply_bf16_batched_vec(
    float* const* __restrict__ p_ptrs, const __nv_bfloat16* __restrict__ x_bf_all,
    float* const* __restrict__ v_ptrs, __nv_bfloat16* const* __restrict__ bf16_w_ptrs,
    const float* __restrict__ lr_arr, const float* __restrict__ bc2_arr,
    int rows, int cols, float beta2, float decay)
{
    int r = blockIdx.x, b = blockIdx.y;
    if (r >= rows) return;
    size_t roff = (size_t)r * cols;
    float* p = p_ptrs[b] + roff;
    const __nv_bfloat16* x = x_bf_all + (size_t)b * rows * cols + roff;
    float* v_row = v_ptrs[b];
    __nv_bfloat16* bf_w = (bf16_w_ptrs && bf16_w_ptrs[b]) ? (bf16_w_ptrs[b] + roff) : nullptr;
    float lr_eff = lr_arr[b];
    float bc2 = bc2_arr[b];
    bool vec4 = ((cols & 3) == 0) && (((uintptr_t)p & 15ULL) == 0) && (((uintptr_t)x & 7ULL) == 0)
             && (bf_w == nullptr || (((uintptr_t)bf_w & 7ULL) == 0));

    float ss = 0.0f;
    if (vec4) {
        int cols4 = cols >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x);
        for (int c4 = threadIdx.x; c4 < cols4; c4 += blockDim.x) {
            uint2 u = x4[c4];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            ss += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) { float v = __bfloat162float(x[c]); ss += v * v; }
    }
    float row_ss = block_reduce_sum(ss);
    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        float vr = beta2 * v_row[r] + (1.0f - beta2) * (row_ss / (float)cols);
        v_row[r] = vr;
        s_scale = fminf(fmaxf(rsqrtf((float)cols) / sqrtf(fmaxf(vr / bc2, 1e-12f)), 0.25f), 4.0f);
    }
    __syncthreads();
    float sc = s_scale;
    if (vec4) {
        int cols4 = cols >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x);
        float4* p4 = reinterpret_cast<float4*>(p);
        uint2* w4 = bf_w ? reinterpret_cast<uint2*>(bf_w) : nullptr;
        for (int c4 = threadIdx.x; c4 < cols4; c4 += blockDim.x) {
            uint2 u = x4[c4];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float4 pv = p4[c4];
            pv.x = pv.x * decay - lr_eff * (f01.x * sc);
            pv.y = pv.y * decay - lr_eff * (f01.y * sc);
            pv.z = pv.z * decay - lr_eff * (f23.x * sc);
            pv.w = pv.w * decay - lr_eff * (f23.y * sc);
            p4[c4] = pv;
            if (w4) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(pv.x, pv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(pv.z, pv.w);
                w4[c4] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            }
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            float pn = p[c] * decay - lr_eff * (__bfloat162float(x[c]) * sc);
            p[c] = pn;
            if (bf_w) bf_w[c] = __float2bfloat16_rn(pn);
        }
    }
}

__global__ void k_rc_muon_small_rows_batched_ex(
    float* const* __restrict__ p_ptrs, const void* const* __restrict__ g_ptrs,
    void* const* __restrict__ m_ptrs, float* const* __restrict__ v_ptrs,
    __nv_bfloat16* const* __restrict__ bf16_w_ptrs,
    int rows, int cols, float lr_base, float beta1, float beta2, float decay, float dtau,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm,
    int g_is_bf16, int m_is_bf16, float* telem_dev)
{
    int b = blockIdx.x, tid = threadIdx.x, n = rows * cols;
    float* p = p_ptrs[b]; const void* g_raw = g_ptrs[b]; void* m_raw = m_ptrs[b]; float* v_row = v_ptrs[b];
    __nv_bfloat16* bf_w = bf16_w_ptrs ? bf16_w_ptrs[b] : nullptr;
    __shared__ float s_X[8192], s_A[256], s_B[256], s_rscale[16], s_inv_n, s_lr_eff, s_bc2;
    __shared__ float sh_red[5][8];

    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    float sq = 0.0f, acc_m = 0.0f, acc_mp = 0.0f, acc_g = 0.0f, acc_dot = 0.0f;
    for (int idx = tid; idx < n; idx += 256) {
        float gi = (g_is_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_raw)[idx]) : reinterpret_cast<const float*>(g_raw)[idx]) * gscale;
        float mp = m_is_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(m_raw)[idx]) : reinterpret_cast<const float*>(m_raw)[idx];
        float mi = beta1 * mp + (1.0f - beta1) * gi;
        if (m_is_bf16) reinterpret_cast<__nv_bfloat16*>(m_raw)[idx] = __float2bfloat16_rn(mi);
        else reinterpret_cast<float*>(m_raw)[idx] = mi;
        float ui = beta1 * mi + (1.0f - beta1) * gi;
        s_X[idx] = ui;
        sq += ui * ui;
        acc_m += mi * mi;
        acc_mp += mp * mp;
        acc_g += gi * gi;
        acc_dot += mp * gi;
    }
    int lane = tid & 31, wid = tid >> 5;
    sq = warp_reduce_sum(sq);
    acc_m = warp_reduce_sum(acc_m);
    acc_mp = warp_reduce_sum(acc_mp);
    acc_g = warp_reduce_sum(acc_g);
    acc_dot = warp_reduce_sum(acc_dot);
    if (lane == 0) {
        sh_red[0][wid] = sq;
        sh_red[1][wid] = acc_m;
        sh_red[2][wid] = acc_mp;
        sh_red[3][wid] = acc_g;
        sh_red[4][wid] = acc_dot;
    }
    __syncthreads();
    if (wid == 0) {
        float vx = (lane < 8) ? sh_red[0][lane] : 0.0f;
        float vm = (lane < 8) ? sh_red[1][lane] : 0.0f;
        float vmp = (lane < 8) ? sh_red[2][lane] : 0.0f;
        float vg = (lane < 8) ? sh_red[3][lane] : 0.0f;
        float vd = (lane < 8) ? sh_red[4][lane] : 0.0f;
        vx = warp_reduce_sum(vx);
        vm = warp_reduce_sum(vm);
        vmp = warp_reduce_sum(vmp);
        vg = warp_reduce_sum(vg);
        vd = warp_reduce_sum(vd);
        if (lane == 0) {
            s_inv_n = 1.0f / (sqrtf(vx) + 1e-7f);
            float bc2_loc = 1.0f;
            float mult = rc_muon_eval_scale(vm, vmp, vg, vd, v_row + rows, dtau, beta1, &bc2_loc, telem_dev);
            s_lr_eff = lr_base * mult;
            s_bc2 = bc2_loc;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n; idx += 256) s_X[idx] *= s_inv_n;
    __syncthreads();

    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;
    int rr = rows * rows;
    for (int it = 0; it < 5; ++it) {
        if (tid < rr) {
            int r = tid / rows, c = tid % rows; float acc = 0.0f;
            for (int k = 0; k < cols; ++k) acc += s_X[r * cols + k] * s_X[c * cols + k];
            s_A[tid] = acc;
        }
        __syncthreads();
        if (tid < rr) {
            int r = tid / rows, c = tid % rows; float a2 = 0.0f;
            for (int k = 0; k < rows; ++k) a2 += s_A[r * rows + k] * s_A[k * rows + c];
            s_B[tid] = b_c * s_A[tid] + c_c * a2;
        }
        __syncthreads();
        for (int col = tid; col < cols; col += 256) {
            float xc[16];
            for (int r = 0; r < rows; ++r) xc[r] = s_X[r * cols + col];
            for (int r = 0; r < rows; ++r) {
                float bx = 0.0f;
                for (int k = 0; k < rows; ++k) bx += s_B[r * rows + k] * xc[k];
                s_X[r * cols + col] = a_c * xc[r] + bx;
            }
        }
        __syncthreads();
    }
    if (tid < rows) {
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += s_X[tid * cols + c] * s_X[tid * cols + c];
        float vr = beta2 * v_row[tid] + (1.0f - beta2) * (acc / (float)cols);
        v_row[tid] = vr;
        s_rscale[tid] = fminf(fmaxf(rsqrtf((float)cols) / sqrtf(fmaxf(vr / s_bc2, 1e-12f)), 0.25f), 4.0f);
    }
    __syncthreads();
    float lr_eff = s_lr_eff;
    for (int idx = tid; idx < n; idx += 256) {
        float pn = p[idx] * decay - lr_eff * (s_X[idx] * s_rscale[idx / cols]);
        p[idx] = pn;
        if (bf_w) bf_w[idx] = __float2bfloat16_rn(pn);
    }
}

template <bool G_BF16, bool M_BF16>
__global__ void k_rc_muon_nesterov_stats_multi_vec_ex(
    const void* const* __restrict__ g_ptrs, void* const* __restrict__ m_ptrs,
    float* __restrict__ x_all, float* __restrict__ stats_arr,
    const float* __restrict__ dtau_dev, int rc_mode,
    int count, int n,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm)
{
    int b = blockIdx.y;
    const void* g_raw = g_ptrs[b]; void* m_raw = m_ptrs[b]; float* x = x_all + (size_t)b * n;
    float dt_u, beta1, ob1, b2_u, dec_u;
    rc_muon_clock_params(dtau_dev[b], rc_mode, 0.0f, 1.0f, 0.0f, &dt_u, &beta1, &ob1, &b2_u, &dec_u);
    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    float acc_x = 0.0f, acc_m = 0.0f, acc_mp = 0.0f, acc_g = 0.0f, acc_dot = 0.0f;
    uintptr_t g_mask = G_BF16 ? 7ULL : 15ULL;
    uintptr_t m_mask = M_BF16 ? 7ULL : 15ULL;
    if ((n & 3) == 0 && (((uintptr_t)g_raw & g_mask) == 0) && (((uintptr_t)m_raw & m_mask) == 0) && (((uintptr_t)x & 15ULL) == 0)) {
        int n4 = n >> 2;
        float4* x4 = reinterpret_cast<float4*>(x);
        for (int i4 = blockIdx.x * blockDim.x + threadIdx.x; i4 < n4; i4 += gridDim.x * blockDim.x) {
            float4 gv, mv, xv;
            if constexpr (G_BF16) {
                uint2 u = reinterpret_cast<const uint2*>(g_raw)[i4];
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                gv = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                gv = reinterpret_cast<const float4*>(g_raw)[i4];
            }
            if constexpr (M_BF16) {
                uint2 u = reinterpret_cast<const uint2*>(m_raw)[i4];
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                mv = make_float4(f01.x, f01.y, f23.x, f23.y);
            } else {
                mv = reinterpret_cast<const float4*>(m_raw)[i4];
            }
            #define RCMNM(L) do { \
                float gi = gv.L * gscale; \
                float mp = mv.L; \
                float mi = beta1 * mp + ob1 * gi; \
                mv.L = mi; \
                float xi = beta1 * mi + ob1 * gi; \
                xv.L = xi; \
                acc_x += xi * xi; \
                acc_m += mi * mi; \
                acc_mp += mp * mp; \
                acc_g += gi * gi; \
                acc_dot += mp * gi; \
            } while (0)
            RCMNM(x); RCMNM(y); RCMNM(z); RCMNM(w);
            #undef RCMNM
            if constexpr (M_BF16) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(mv.x, mv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(mv.z, mv.w);
                reinterpret_cast<uint2*>(m_raw)[i4] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            } else {
                reinterpret_cast<float4*>(m_raw)[i4] = mv;
            }
            x4[i4] = xv;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            float gi = (G_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_raw)[i]) : reinterpret_cast<const float*>(g_raw)[i]) * gscale;
            float mp = M_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(m_raw)[i]) : reinterpret_cast<const float*>(m_raw)[i];
            float mi = beta1 * mp + ob1 * gi;
            if constexpr (M_BF16) reinterpret_cast<__nv_bfloat16*>(m_raw)[i] = __float2bfloat16_rn(mi);
            else reinterpret_cast<float*>(m_raw)[i] = mi;
            float xi = beta1 * mi + ob1 * gi; x[i] = xi;
            acc_x += xi * xi;
            acc_m += mi * mi;
            acc_mp += mp * mp;
            acc_g += gi * gi;
            acc_dot += mp * gi;
        }
    }
    __shared__ float sh[5][8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    acc_x = warp_reduce_sum(acc_x);
    acc_m = warp_reduce_sum(acc_m);
    acc_mp = warp_reduce_sum(acc_mp);
    acc_g = warp_reduce_sum(acc_g);
    acc_dot = warp_reduce_sum(acc_dot);
    if (lane == 0) {
        sh[0][wid] = acc_x; sh[1][wid] = acc_m; sh[2][wid] = acc_mp; sh[3][wid] = acc_g; sh[4][wid] = acc_dot;
    }
    __syncthreads();
    if (wid == 0) {
        float vx = (lane < nwarps) ? sh[0][lane] : 0.0f;
        float vm = (lane < nwarps) ? sh[1][lane] : 0.0f;
        float vmp = (lane < nwarps) ? sh[2][lane] : 0.0f;
        float vg = (lane < nwarps) ? sh[3][lane] : 0.0f;
        float vd = (lane < nwarps) ? sh[4][lane] : 0.0f;
        vx = warp_reduce_sum(vx); vm = warp_reduce_sum(vm); vmp = warp_reduce_sum(vmp); vg = warp_reduce_sum(vg); vd = warp_reduce_sum(vd);
        if (lane == 0) {
            size_t base = (size_t)b * 64 + blockIdx.x;
            size_t stride = (size_t)count * 64;
            stats_arr[base]              = vx;
            stats_arr[stride + base]     = vm;
            stats_arr[2 * stride + base] = vmp;
            stats_arr[3 * stride + base] = vg;
            stats_arr[4 * stride + base] = vd;
        }
    }
}

__global__ void k_rc_muon_compute_scale_multi(
    float* const* __restrict__ v_ptrs, const float* __restrict__ partials_arr,
    float* __restrict__ norm_sq_out,
    const float* __restrict__ dtau_dev,
    float* __restrict__ lr_out, float* __restrict__ bc2_out,
    float* __restrict__ beta2_out, float* __restrict__ decay_out,
    int count, int nb, int rows, float lr_base, float wd_base_lr, float aspect, float wd,
    int rc_mode, float* telem_dev)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    float dt, beta1_step, ob1_u, beta2_b, decay_b;
    rc_muon_clock_params(dtau_dev[b], rc_mode, wd_base_lr, aspect, wd, &dt, &beta1_step, &ob1_u, &beta2_b, &decay_b);
    size_t base = (size_t)b * 64;
    size_t stride = (size_t)count * 64;
    float vx = 0.0f, nm_sq = 0.0f, nmp_sq = 0.0f, ng_sq = 0.0f, dot_mg = 0.0f;
    for (int j = 0; j < nb; ++j) {
        vx     += partials_arr[base + j];
        nm_sq  += partials_arr[stride + base + j];
        nmp_sq += partials_arr[2 * stride + base + j];
        ng_sq  += partials_arr[3 * stride + base + j];
        dot_mg += partials_arr[4 * stride + base + j];
    }
    norm_sq_out[b] = vx;
    float bc2 = 1.0f;
    float mult = rc_muon_eval_scale_mode(nm_sq, nmp_sq, ng_sq, dot_mg, v_ptrs[b] + rows, dt, beta1_step, rc_mode, &bc2, telem_dev);
    lr_out[b] = lr_base * mult;
    bc2_out[b] = bc2;
    beta2_out[b] = beta2_b;
    decay_out[b] = decay_b;
}

__global__ void k_rc_muon_apply_bf16_multi_vec(
    float* const* __restrict__ p_ptrs, const __nv_bfloat16* __restrict__ x_bf_all,
    float* const* __restrict__ v_ptrs, __nv_bfloat16* const* __restrict__ bf16_w_ptrs,
    const float* __restrict__ lr_arr, const float* __restrict__ bc2_arr,
    const float* __restrict__ beta2_arr, const float* __restrict__ decay_arr,
    int rows, int cols)
{
    int r = blockIdx.x, b = blockIdx.y;
    if (r >= rows) return;
    size_t roff = (size_t)r * cols;
    float* p = p_ptrs[b] + roff;
    const __nv_bfloat16* x = x_bf_all + (size_t)b * rows * cols + roff;
    float* v_row = v_ptrs[b];
    __nv_bfloat16* bf_w = (bf16_w_ptrs && bf16_w_ptrs[b]) ? (bf16_w_ptrs[b] + roff) : nullptr;
    float lr_eff = lr_arr[b];
    float bc2 = bc2_arr[b];
    float beta2 = beta2_arr[b];
    float decay = decay_arr[b];
    bool vec4 = ((cols & 3) == 0) && (((uintptr_t)p & 15ULL) == 0) && (((uintptr_t)x & 7ULL) == 0)
             && (bf_w == nullptr || (((uintptr_t)bf_w & 7ULL) == 0));

    float ss = 0.0f;
    if (vec4) {
        int cols4 = cols >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x);
        for (int c4 = threadIdx.x; c4 < cols4; c4 += blockDim.x) {
            uint2 u = x4[c4];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            ss += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) { float v = __bfloat162float(x[c]); ss += v * v; }
    }
    float row_ss = block_reduce_sum(ss);
    __shared__ float s_scale;
    if (threadIdx.x == 0) {
        float vr = beta2 * v_row[r] + (1.0f - beta2) * (row_ss / (float)cols);
        v_row[r] = vr;
        s_scale = fminf(fmaxf(rsqrtf((float)cols) / sqrtf(fmaxf(vr / bc2, 1e-12f)), 0.25f), 4.0f);
    }
    __syncthreads();
    float sc = s_scale;
    if (vec4) {
        int cols4 = cols >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(x);
        float4* p4 = reinterpret_cast<float4*>(p);
        uint2* w4 = bf_w ? reinterpret_cast<uint2*>(bf_w) : nullptr;
        for (int c4 = threadIdx.x; c4 < cols4; c4 += blockDim.x) {
            uint2 u = x4[c4];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float4 pv = p4[c4];
            pv.x = pv.x * decay - lr_eff * (f01.x * sc);
            pv.y = pv.y * decay - lr_eff * (f01.y * sc);
            pv.z = pv.z * decay - lr_eff * (f23.x * sc);
            pv.w = pv.w * decay - lr_eff * (f23.y * sc);
            p4[c4] = pv;
            if (w4) {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(pv.x, pv.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(pv.z, pv.w);
                w4[c4] = {*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23)};
            }
        }
    } else {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            float pn = p[c] * decay - lr_eff * (__bfloat162float(x[c]) * sc);
            p[c] = pn;
            if (bf_w) bf_w[c] = __float2bfloat16_rn(pn);
        }
    }
}

__global__ void k_rc_muon_small_rows_multi_ex(
    float* const* __restrict__ p_ptrs, const void* const* __restrict__ g_ptrs,
    void* const* __restrict__ m_ptrs, float* const* __restrict__ v_ptrs,
    __nv_bfloat16* const* __restrict__ bf16_w_ptrs, const float* __restrict__ dtau_dev,
    int rows, int cols, float lr_base, float wd_base_lr, float aspect, float wd, int rc_mode,
    const float* __restrict__ global_norm_sq_dev, float grad_scale, float max_grad_norm,
    int g_is_bf16, int m_is_bf16, float* telem_dev)
{
    int b = blockIdx.x, tid = threadIdx.x, n = rows * cols;
    float* p = p_ptrs[b]; const void* g_raw = g_ptrs[b]; void* m_raw = m_ptrs[b]; float* v_row = v_ptrs[b];
    __nv_bfloat16* bf_w = bf16_w_ptrs ? bf16_w_ptrs[b] : nullptr;
    float dtau, beta1, ob1, beta2, decay;
    rc_muon_clock_params(dtau_dev[b], rc_mode, wd_base_lr, aspect, wd, &dtau, &beta1, &ob1, &beta2, &decay);
    __shared__ float s_X[8192], s_A[256], s_B[256], s_rscale[16], s_inv_n, s_lr_eff, s_bc2;
    __shared__ float sh_red[5][8];

    const float gscale = compute_clipped_gscale(global_norm_sq_dev, grad_scale, max_grad_norm);
    float sq = 0.0f, acc_m = 0.0f, acc_mp = 0.0f, acc_g = 0.0f, acc_dot = 0.0f;
    for (int idx = tid; idx < n; idx += 256) {
        float gi = (g_is_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(g_raw)[idx]) : reinterpret_cast<const float*>(g_raw)[idx]) * gscale;
        float mp = m_is_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(m_raw)[idx]) : reinterpret_cast<const float*>(m_raw)[idx];
        float mi = beta1 * mp + ob1 * gi;
        if (m_is_bf16) reinterpret_cast<__nv_bfloat16*>(m_raw)[idx] = __float2bfloat16_rn(mi);
        else reinterpret_cast<float*>(m_raw)[idx] = mi;
        float ui = beta1 * mi + ob1 * gi;
        s_X[idx] = ui;
        sq += ui * ui; acc_m += mi * mi; acc_mp += mp * mp; acc_g += gi * gi; acc_dot += mp * gi;
    }
    int lane = tid & 31, wid = tid >> 5;
    sq = warp_reduce_sum(sq); acc_m = warp_reduce_sum(acc_m); acc_mp = warp_reduce_sum(acc_mp); acc_g = warp_reduce_sum(acc_g); acc_dot = warp_reduce_sum(acc_dot);
    if (lane == 0) {
        sh_red[0][wid] = sq; sh_red[1][wid] = acc_m; sh_red[2][wid] = acc_mp; sh_red[3][wid] = acc_g; sh_red[4][wid] = acc_dot;
    }
    __syncthreads();
    if (wid == 0) {
        float vx = (lane < 8) ? sh_red[0][lane] : 0.0f;
        float vm = (lane < 8) ? sh_red[1][lane] : 0.0f;
        float vmp = (lane < 8) ? sh_red[2][lane] : 0.0f;
        float vg = (lane < 8) ? sh_red[3][lane] : 0.0f;
        float vd = (lane < 8) ? sh_red[4][lane] : 0.0f;
        vx = warp_reduce_sum(vx); vm = warp_reduce_sum(vm); vmp = warp_reduce_sum(vmp); vg = warp_reduce_sum(vg); vd = warp_reduce_sum(vd);
        if (lane == 0) {
            s_inv_n = 1.0f / (sqrtf(vx) + 1e-7f);
            float bc2_loc = 1.0f;
            float mult = rc_muon_eval_scale_mode(vm, vmp, vg, vd, v_row + rows, dtau, beta1, rc_mode, &bc2_loc, telem_dev);
            s_lr_eff = lr_base * mult;
            s_bc2 = bc2_loc;
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n; idx += 256) s_X[idx] *= s_inv_n;
    __syncthreads();

    const float a_c = 3.4445f, b_c = -4.7750f, c_c = 2.0315f;
    int rr = rows * rows;
    for (int it = 0; it < 5; ++it) {
        if (tid < rr) {
            int r = tid / rows, c = tid % rows; float acc = 0.0f;
            for (int k = 0; k < cols; ++k) acc += s_X[r * cols + k] * s_X[c * cols + k];
            s_A[tid] = acc;
        }
        __syncthreads();
        if (tid < rr) {
            int r = tid / rows, c = tid % rows; float a2 = 0.0f;
            for (int k = 0; k < rows; ++k) a2 += s_A[r * rows + k] * s_A[k * rows + c];
            s_B[tid] = b_c * s_A[tid] + c_c * a2;
        }
        __syncthreads();
        for (int col = tid; col < cols; col += 256) {
            float xc[16];
            for (int r = 0; r < rows; ++r) xc[r] = s_X[r * cols + col];
            for (int r = 0; r < rows; ++r) {
                float bx = 0.0f;
                for (int k = 0; k < rows; ++k) bx += s_B[r * rows + k] * xc[k];
                s_X[r * cols + col] = a_c * xc[r] + bx;
            }
        }
        __syncthreads();
    }
    if (tid < rows) {
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += s_X[tid * cols + c] * s_X[tid * cols + c];
        float vr = beta2 * v_row[tid] + (1.0f - beta2) * (acc / (float)cols);
        v_row[tid] = vr;
        s_rscale[tid] = fminf(fmaxf(rsqrtf((float)cols) / sqrtf(fmaxf(vr / s_bc2, 1e-12f)), 0.25f), 4.0f);
    }
    __syncthreads();
    float lr_eff = s_lr_eff;
    for (int idx = tid; idx < n; idx += 256) {
        float pn = p[idx] * decay - lr_eff * (s_X[idx] * s_rscale[idx / cols]);
        p[idx] = pn;
        if (bf_w) bf_w[idx] = __float2bfloat16_rn(pn);
    }
}

