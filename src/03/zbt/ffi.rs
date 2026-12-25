//! Safe Rust FFI wrappers for `kernels/next/zbt.cu` (`nullspace_ns5.cuh`, ZBT v0.2),
//! with pure-Rust FP64/FP32 CPU fallback when built without `--features cuda`.

use super::super::galois_02::ffi::G02RawDev;
use crate::backend::Buf;

#[cfg(feature = "cuda")]
extern "C" {
    fn zbt_cuda_vram_used_mib() -> f64;
    fn zbt_cuda_process_allocator_bytes() -> usize;
    fn zbt_cuda_process_active_bytes() -> usize;
    fn zbt_cuda_prewarm_workspace(max_d_out: i32, max_d_in: i32, max_rank: i32);
    fn zbt_cuda_accum_covariance_f32(
        d_x: *const f32,
        d_sigma: *mut f32,
        n: i32,
        d_in: i32,
        scale: f32,
        beta: f32,
    );
    fn zbt_cuda_power_iter_subspace_f32(
        d_sigma: *const f32,
        d_p: *mut f32,
        d_in: i32,
        r_prot: i32,
        n_iters: i32,
    );
    fn zbt_cuda_qr_orth_nullspace_f32(
        d_q: *mut f32,
        d_p_prot: *const f32,
        d: i32,
        r: i32,
        r_prot: i32,
    );
    fn zbt_cuda_surprise_outer_grad_f32(
        d_s_nll: *const f32,
        d_pi_prov: *const u8,
        d_e_err: *const f32,
        d_x_act: *const f32,
        d_gamma_out: *mut f32,
        d_g_out: *mut f32,
        c: i32,
        d_out: i32,
        d_in: i32,
        s_bar: f32,
        beta_margin: f32,
        tau_s: f32,
        host_stats3_out: *mut f64,
    );
    fn zbt_cuda_nullspace_ns5_f32(
        d_g: *const f32,
        d_p: *const f32,
        d_u_perp_out: *mut f32,
        d_out: i32,
        d_in: i32,
        r_prot: i32,
    );
    fn zbt_cuda_factored_nullspace_ns5_f32(
        d_s_nll: *const f32,
        d_pi_prov: *const u8,
        d_e_err: *const f32,
        d_x_act: *const f32,
        d_p_prot: *const f32,
        d_gamma_out: *mut f32,
        d_u_perp_out: *mut f32,
        c: i32,
        d_out: i32,
        d_in: i32,
        r_prot: i32,
        s_bar: f32,
        beta_margin: f32,
        tau_s: f32,
        host_stats3_out: *mut f64,
    );
    fn zbt_cuda_factored_clock1_step_f32(
        d_s_nll: *const f32,
        d_pi_prov: *const u8,
        d_e_err: *const f32,
        d_x_act: *const f32,
        d_p_prot: *const f32,
        d_gamma_out: *mut f32,
        d_a_left: *mut f32,
        d_b_right: *mut f32,
        d_ws_b_old: *mut f32,
        d_ws_b_cand: *mut f32,
        d_ws_a_pinv_t: *mut f32,
        d_ws_u_b: *mut f32,
        d_ws_gram: *mut f32,
        d_ws_a_rot: *mut f32,
        c: i32,
        d_out: i32,
        d_in: i32,
        r_prot: i32,
        r_fast: i32,
        s_bar: f32,
        beta_margin: f32,
        tau_s: f32,
        gamma_min: f32,
        eta_fast: f32,
        lambda_dec: f32,
        host_stats3_out: *mut f64,
    ) -> i32;
    fn zbt_cuda_gemm_f32(
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        d_a: *const f32,
        d_b: *const f32,
        beta: f32,
        d_c: *mut f32,
    );
    fn zbt_cuda_axpby_f32(
        n: usize,
        a: f32,
        d_x: *const f32,
        b: f32,
        d_y: *const f32,
        d_out: *mut f32,
    );
    fn zbt_cuda_frob_norm_f64(d_x: *const f32, n: usize) -> f64;
    fn zbt_cuda_clock2_sleep_merge_f32(
        d_w_base: *mut f32,
        d_a_top: *const f32,
        d_b_top: *const f32,
        d_out: i32,
        d_in: i32,
        r_persist: i32,
        base_is_din_dout: i32,
        eta_slow: f32,
        locked_frob_norm0: f64,
    );
    fn zbt_cuda_clock2_split_sleep_merge_f32(
        d_w_base: *mut f32,
        d_a_top: *const f32,
        d_b_top: *const f32,
        d_p_prot: *const f32,
        d_m_par0: *const f32,
        d_out: i32,
        d_in: i32,
        r_persist: i32,
        r_prot: i32,
        base_is_din_dout: i32,
        eta_slow: f32,
        locked_frob_norm0: f64,
        locked_perp_norm0: f64,
    );
    fn zbt_cuda_effective_linear_fwd_f32(
        d_x: *const f32,
        d_w_base: *const f32,
        d_a: *const f32,
        d_b: *const f32,
        d_y_out: *mut f32,
        n: i32,
        d_out: i32,
        d_in: i32,
        r_fast: i32,
        base_is_din_dout: i32,
    );
    fn zbt_cuda_reduce_bytes_to_words_f32(
        d_ds_byte: *const f32,
        d_byte_to_word: *const i32,
        d_byte_word_slot: *const i32,
        nb: i32,
        nw: i32,
        max_b_per_word: i32,
        d_byte: i32,
        scale_w: f32,
        d_e_ctx_out: *mut f32,
    );
    fn zbt_cuda_mask_active_nibble_rows_f32(
        d_targets: *const u8,
        nb: i32,
        d_byte: i32,
        d_g_nib: *mut f32,
    );
}

#[cfg(feature = "cuda")]
use crate::backend::ffi::{galois_cuda_free, galois_cuda_h2d, galois_cuda_malloc};

pub fn vram_used_mib() -> f64 {
    #[cfg(feature = "cuda")]
    unsafe {
        zbt_cuda_vram_used_mib()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0.0
    }
}

pub fn process_allocator_bytes() -> usize {
    #[cfg(feature = "cuda")]
    unsafe {
        zbt_cuda_process_allocator_bytes()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

pub fn process_active_bytes() -> usize {
    #[cfg(feature = "cuda")]
    unsafe {
        zbt_cuda_process_active_bytes()
    }
    #[cfg(not(feature = "cuda"))]
    {
        0
    }
}

pub fn prewarm_workspace(max_d_out: usize, max_d_in: usize, max_rank: usize) {
    #[cfg(feature = "cuda")]
    unsafe {
        zbt_cuda_prewarm_workspace(max_d_out as i32, max_d_in as i32, max_rank as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (max_d_out, max_d_in, max_rank);
    }
}

/// Uploads `src` into an existing pre-allocated `dst` device buffer (`+0 B` allocation!).
pub fn upload_slice_into(dst: &mut Buf, src: &[f32]) {
    assert!(dst.len() >= src.len());
    if src.is_empty() {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_h2d(
            dst.as_mut_ptr() as *mut std::ffi::c_void,
            src.as_ptr() as *const std::ffi::c_void,
            src.len() * std::mem::size_of::<f32>(),
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        dst.data[..src.len()].copy_from_slice(src);
    }
}

pub fn gemm_into(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &Buf,
    b: &Buf,
    beta: f32,
    c: &mut Buf,
) {
    assert!(c.len() >= m * n);
    #[cfg(feature = "cuda")]
    unsafe {
        zbt_cuda_gemm_f32(
            i32::from(trans_a),
            i32::from(trans_b),
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            b.as_ptr(),
            beta,
            c.as_mut_ptr(),
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        cpu_gemm(
            trans_a,
            trans_b,
            m,
            n,
            k,
            alpha,
            &a.data,
            &b.data,
            beta,
            &mut c.data[..m * n],
        );
    }
}

pub fn axpby_into(n: usize, alpha: f32, x: &Buf, beta: f32, y: &Buf, out: &mut Buf) {
    #[cfg(feature = "cuda")]
    unsafe {
        zbt_cuda_axpby_f32(n, alpha, x.as_ptr(), beta, y.as_ptr(), out.as_mut_ptr());
    }
    #[cfg(not(feature = "cuda"))]
    {
        for i in 0..n {
            out.data[i] = alpha * x.data[i] + beta * y.data[i];
        }
    }
}

pub fn frob_norm_f64(x: &Buf) -> f64 {
    #[cfg(feature = "cuda")]
    unsafe {
        zbt_cuda_frob_norm_f64(x.as_ptr(), x.len())
    }
    #[cfg(not(feature = "cuda"))]
    {
        x.data
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt()
    }
}

pub fn accum_covariance(x: &Buf, sigma: &mut Buf, n: usize, d_in: usize, scale: f32, beta: f32) {
    assert_eq!(x.len(), n * d_in);
    assert_eq!(sigma.len(), d_in * d_in);
    #[cfg(feature = "cuda")]
    unsafe {
        zbt_cuda_accum_covariance_f32(
            x.as_ptr(),
            sigma.as_mut_ptr(),
            n as i32,
            d_in as i32,
            scale,
            beta,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        cpu_gemm(
            true,
            false,
            d_in,
            d_in,
            n,
            scale,
            &x.data,
            &x.data,
            beta,
            &mut sigma.data,
        );
    }
}

pub fn power_iter_subspace(sigma: &Buf, p: &mut Buf, d_in: usize, r_prot: usize, n_iters: usize) {
    assert_eq!(sigma.len(), d_in * d_in);
    assert_eq!(p.len(), d_in * r_prot);
    #[cfg(feature = "cuda")]
    unsafe {
        zbt_cuda_power_iter_subspace_f32(
            sigma.as_ptr(),
            p.as_mut_ptr(),
            d_in as i32,
            r_prot as i32,
            n_iters as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        cpu_mgs_orth(&mut p.data, None, d_in, r_prot, 0);
        let mut tmp = vec![0.0f32; d_in * r_prot];
        for _ in 0..n_iters.max(1) {
            cpu_gemm(
                false,
                false,
                d_in,
                r_prot,
                d_in,
                1.0,
                &sigma.data,
                &p.data,
                0.0,
                &mut tmp,
            );
            p.data.copy_from_slice(&tmp);
            cpu_mgs_orth(&mut p.data, None, d_in, r_prot, 0);
        }
    }
}

pub fn qr_orth_nullspace(q: &mut Buf, p_prot: Option<&Buf>, d: usize, r: usize, r_prot: usize) {
    assert_eq!(q.len(), d * r);
    #[cfg(feature = "cuda")]
    unsafe {
        let p_ptr = p_prot.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let rp = if p_prot.is_some() { r_prot as i32 } else { 0 };
        zbt_cuda_qr_orth_nullspace_f32(q.as_mut_ptr(), p_ptr, d as i32, r as i32, rp);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let p_sl = p_prot.map(|b| b.data.as_slice());
        cpu_mgs_orth(&mut q.data, p_sl, d, r, r_prot);
    }
}

/// Computes Eq. (1) outlier-bounded epistemic surprise weights `gamma_out [..c]` and
/// local outer-product `G_out [d_out, d_in]`. Returns `(mean_gamma, mean_prov_s, prov_token_count)`.
pub fn surprise_outer_grad_into(
    s_nll: &Buf,
    pi_prov: Option<&[u8]>,
    e_err: &Buf,
    x_act: &Buf,
    gamma_out: &mut Buf,
    g_out: &mut Buf,
    c: usize,
    d_out: usize,
    d_in: usize,
    s_bar: f32,
    beta_margin: f32,
    tau_s: f32,
) -> (f32, f32, usize) {
    assert!(s_nll.len() >= c);
    assert!(e_err.len() >= c * d_out);
    assert!(x_act.len() >= c * d_in);
    assert!(gamma_out.len() >= c);
    assert_eq!(g_out.len(), d_out * d_in);

    let mut all_ones = true;
    if let Some(mask) = pi_prov {
        assert_eq!(mask.len(), c);
        let mut any_one = false;
        for &b in mask {
            if b != 0 {
                any_one = true;
            } else {
                all_ones = false;
            }
        }
        if !any_one {
            gamma_out.zero_fill();
            g_out.zero_fill();
            return (0.0, s_bar, 0);
        }
    }

    #[cfg(feature = "cuda")]
    unsafe {
        let mut stats = [0.0f64; 3];
        let d_mask = if let Some(mask) = pi_prov {
            if all_ones {
                std::ptr::null_mut()
            } else {
                let p = galois_cuda_malloc(mask.len().max(1));
                galois_cuda_h2d(p, mask.as_ptr() as *const std::ffi::c_void, mask.len());
                p as *mut u8
            }
        } else {
            std::ptr::null_mut()
        };
        zbt_cuda_surprise_outer_grad_f32(
            s_nll.as_ptr(),
            d_mask as *const u8,
            e_err.as_ptr(),
            x_act.as_ptr(),
            gamma_out.as_mut_ptr(),
            g_out.as_mut_ptr(),
            c as i32,
            d_out as i32,
            d_in as i32,
            s_bar,
            beta_margin,
            tau_s,
            stats.as_mut_ptr(),
        );
        if !d_mask.is_null() {
            galois_cuda_free(d_mask as *mut std::ffi::c_void);
        }
        (stats[0] as f32, stats[1] as f32, stats[2].round() as usize)
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = all_ones;
        let (mean_g, mean_s, cnt) = cpu_surprise_gate(
            &s_nll.data[..c],
            pi_prov,
            &mut gamma_out.data[..c],
            s_bar,
            beta_margin,
            tau_s,
        );
        g_out.data.fill(0.0);
        if cnt > 0 && mean_g > 0.0 {
            let inv_c = 1.0 / (c.max(1) as f64);
            for r in 0..d_out {
                for k in 0..d_in {
                    let mut acc = 0.0f64;
                    for i in 0..c {
                        acc += (gamma_out.data[i] as f64)
                            * (e_err.data[i * d_out + r] as f64)
                            * (x_act.data[i * d_in + k] as f64);
                    }
                    g_out.data[r * d_in + k] = (acc * inv_c) as f32;
                }
            }
        }
        (mean_g, mean_s, cnt)
    }
}

/// Computes Eq. (2): `U_perp = NS5_{beta=3.4445}(G * (I - P P^T)) * (I - P P^T)` into `u_perp_out`.
pub fn nullspace_ns5_into(
    g: &Buf,
    p_prot: Option<&Buf>,
    u_perp_out: &mut Buf,
    d_out: usize,
    d_in: usize,
    r_prot: usize,
) {
    assert_eq!(g.len(), d_out * d_in);
    assert_eq!(u_perp_out.len(), d_out * d_in);
    #[cfg(feature = "cuda")]
    unsafe {
        let p_ptr = p_prot.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let rp = if p_prot.is_some() { r_prot as i32 } else { 0 };
        zbt_cuda_nullspace_ns5_f32(
            g.as_ptr(),
            p_ptr,
            u_perp_out.as_mut_ptr(),
            d_out as i32,
            d_in as i32,
            rp,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        cpu_nullspace_ns5(
            &g.data,
            p_prot.map(|b| b.data.as_slice()),
            &mut u_perp_out.data,
            d_out,
            d_in,
            r_prot,
        );
    }
}

/// ZBT v0.2 Exact `C x C` Factored Nullspace-NS5 (`U_perp_out = Q_E * K_5 * Q_X^T`).
/// Requires `c <= d_out` and `c + r_prot <= d_in`.
#[allow(clippy::too_many_arguments)]
pub fn factored_nullspace_ns5_into(
    s_nll: &Buf,
    pi_prov: Option<&[u8]>,
    e_err: &Buf,
    x_act: &Buf,
    p_prot: Option<&Buf>,
    gamma_out: &mut Buf,
    u_perp_out: &mut Buf,
    c: usize,
    d_out: usize,
    d_in: usize,
    r_prot: usize,
    s_bar: f32,
    beta_margin: f32,
    tau_s: f32,
) -> (f32, f32, usize) {
    let rp = if p_prot.is_some() { r_prot } else { 0 };
    assert!(c > 0 && c <= d_out && c + rp <= d_in);
    assert!(s_nll.len() >= c);
    assert!(e_err.len() >= c * d_out);
    assert!(x_act.len() >= c * d_in);
    assert!(gamma_out.len() >= c);
    assert_eq!(u_perp_out.len(), d_out * d_in);

    let mut all_ones = true;
    if let Some(mask) = pi_prov {
        assert_eq!(mask.len(), c);
        let mut any_one = false;
        for &b in mask {
            if b != 0 {
                any_one = true;
            } else {
                all_ones = false;
            }
        }
        if !any_one {
            gamma_out.zero_fill();
            u_perp_out.zero_fill();
            return (0.0, s_bar, 0);
        }
    }

    #[cfg(feature = "cuda")]
    unsafe {
        let mut stats = [0.0f64; 3];
        let d_mask = if let Some(mask) = pi_prov {
            if all_ones {
                std::ptr::null_mut()
            } else {
                let p = galois_cuda_malloc(mask.len().max(1));
                galois_cuda_h2d(p, mask.as_ptr() as *const std::ffi::c_void, mask.len());
                p as *mut u8
            }
        } else {
            std::ptr::null_mut()
        };
        let p_ptr = p_prot.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        zbt_cuda_factored_nullspace_ns5_f32(
            s_nll.as_ptr(),
            d_mask as *const u8,
            e_err.as_ptr(),
            x_act.as_ptr(),
            p_ptr,
            gamma_out.as_mut_ptr(),
            u_perp_out.as_mut_ptr(),
            c as i32,
            d_out as i32,
            d_in as i32,
            rp as i32,
            s_bar,
            beta_margin,
            tau_s,
            stats.as_mut_ptr(),
        );
        if !d_mask.is_null() {
            galois_cuda_free(d_mask as *mut std::ffi::c_void);
        }
        (stats[0] as f32, stats[1] as f32, stats[2].round() as usize)
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = all_ones;
        let mut g_tmp = Buf::zeros(d_out * d_in);
        let st = surprise_outer_grad_into(
            s_nll,
            pi_prov,
            e_err,
            x_act,
            gamma_out,
            &mut g_tmp,
            c,
            d_out,
            d_in,
            s_bar,
            beta_margin,
            tau_s,
        );
        if st.2 > 0 && st.0 > 0.0 {
            nullspace_ns5_into(&g_tmp, p_prot, u_perp_out, d_out, d_in, rp);
        } else {
            u_perp_out.zero_fill();
        }
        st
    }
}

/// ZBT v0.2 Fused Factored-NS5 + Clock-1 Orthonormal Rank Update (`0` `d_out x d_in` materialization!).
/// Returns `(did_update, mean_gamma, mean_prov_s, prov_token_count)`.
#[allow(clippy::too_many_arguments)]
pub fn factored_clock1_step_into(
    s_nll: &Buf,
    pi_prov: Option<&[u8]>,
    e_err: &Buf,
    x_act: &Buf,
    p_prot: Option<&Buf>,
    gamma_out: &mut Buf,
    a_left: &mut Buf,
    b_right: &mut Buf,
    ws_b_old: &mut Buf,
    ws_b_cand: &mut Buf,
    ws_a_pinv_t: &mut Buf,
    ws_u_b: &mut Buf,
    ws_gram: &mut Buf,
    ws_a_rot: &mut Buf,
    c: usize,
    d_out: usize,
    d_in: usize,
    r_prot: usize,
    r_fast: usize,
    s_bar: f32,
    beta_margin: f32,
    tau_s: f32,
    gamma_min: f32,
    eta_fast: f32,
    lambda_dec: f32,
) -> (bool, f32, f32, usize) {
    let rp = if p_prot.is_some() { r_prot } else { 0 };
    assert!(c > 0 && c <= d_out && c + rp <= d_in);
    assert!(s_nll.len() >= c);
    assert!(e_err.len() >= c * d_out);
    assert!(x_act.len() >= c * d_in);
    assert!(gamma_out.len() >= c);

    let mut all_ones = true;
    if let Some(mask) = pi_prov {
        assert_eq!(mask.len(), c);
        let mut any_one = false;
        for &b in mask {
            if b != 0 {
                any_one = true;
            } else {
                all_ones = false;
            }
        }
        if !any_one {
            gamma_out.zero_fill();
            return (false, 0.0, s_bar, 0);
        }
    }

    #[cfg(feature = "cuda")]
    unsafe {
        let mut stats = [0.0f64; 3];
        let d_mask = if let Some(mask) = pi_prov {
            if all_ones {
                std::ptr::null_mut()
            } else {
                let p = galois_cuda_malloc(mask.len().max(1));
                galois_cuda_h2d(p, mask.as_ptr() as *const std::ffi::c_void, mask.len());
                p as *mut u8
            }
        } else {
            std::ptr::null_mut()
        };
        let p_ptr = p_prot.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let updated = zbt_cuda_factored_clock1_step_f32(
            s_nll.as_ptr(),
            d_mask as *const u8,
            e_err.as_ptr(),
            x_act.as_ptr(),
            p_ptr,
            gamma_out.as_mut_ptr(),
            a_left.as_mut_ptr(),
            b_right.as_mut_ptr(),
            ws_b_old.as_mut_ptr(),
            ws_b_cand.as_mut_ptr(),
            ws_a_pinv_t.as_mut_ptr(),
            ws_u_b.as_mut_ptr(),
            ws_gram.as_mut_ptr(),
            ws_a_rot.as_mut_ptr(),
            c as i32,
            d_out as i32,
            d_in as i32,
            rp as i32,
            r_fast as i32,
            s_bar,
            beta_margin,
            tau_s,
            gamma_min,
            eta_fast,
            lambda_dec,
            stats.as_mut_ptr(),
        );
        if !d_mask.is_null() {
            galois_cuda_free(d_mask as *mut std::ffi::c_void);
        }
        (
            updated != 0,
            stats[0] as f32,
            stats[1] as f32,
            stats[2].round() as usize,
        )
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = all_ones;
        let mut u_perp = Buf::zeros(d_out * d_in);
        let (gamma_bar, s_mean, cnt) = factored_nullspace_ns5_into(
            s_nll,
            pi_prov,
            e_err,
            x_act,
            p_prot,
            gamma_out,
            &mut u_perp,
            c,
            d_out,
            d_in,
            rp,
            s_bar,
            beta_margin,
            tau_s,
        );
        if cnt == 0 || gamma_bar <= gamma_min || r_fast == 0 || eta_fast <= 0.0 {
            return (false, gamma_bar, s_mean, cnt);
        }
        let dec = (1.0 - lambda_dec * gamma_bar).clamp(0.10, 1.0).sqrt();
        let step = eta_fast * gamma_bar;
        ws_b_old.copy_range_from(0, b_right, 0, d_in * r_fast);
        gemm_into(
            false, false, d_out, r_fast, d_in, 1.0, &u_perp, ws_b_old, 0.0, ws_u_b,
        );
        axpby_into(d_out * r_fast, 0.5, a_left, 0.5, ws_u_b, ws_a_pinv_t);
        ws_b_cand.copy_range_from(0, ws_b_old, 0, d_in * r_fast);
        gemm_into(
            true,
            false,
            d_in,
            r_fast,
            d_out,
            -step,
            &u_perp,
            ws_a_pinv_t,
            dec,
            ws_b_cand,
        );
        qr_orth_nullspace(ws_b_cand, p_prot, d_in, r_fast, rp);
        b_right.copy_range_from(0, ws_b_cand, 0, d_in * r_fast);
        gemm_into(
            true, false, r_fast, r_fast, d_in, 1.0, ws_b_old, b_right, 0.0, ws_gram,
        );
        gemm_into(
            false, false, d_out, r_fast, r_fast, dec, a_left, ws_gram, 0.0, ws_a_rot,
        );
        gemm_into(
            false, false, d_out, r_fast, d_in, -step, &u_perp, b_right, 1.0, ws_a_rot,
        );
        a_left.copy_range_from(0, ws_a_rot, 0, d_out * r_fast);
        (true, gamma_bar, s_mean, cnt)
    }
}

/// Legacy v0.1 Eq. (4) Global Clock-2 In-Place Spherical Geodesic Sleep Consolidation.
pub fn clock2_sleep_merge_inplace(
    w_base: &mut Buf,
    a_top: &Buf,
    b_top: &Buf,
    d_out: usize,
    d_in: usize,
    r_persist: usize,
    base_is_din_dout: bool,
    eta_slow: f32,
    locked_frob_norm0: f64,
) {
    assert_eq!(w_base.len(), d_out * d_in);
    assert!(a_top.len() >= d_out * r_persist);
    assert!(b_top.len() >= d_in * r_persist);
    #[cfg(feature = "cuda")]
    unsafe {
        zbt_cuda_clock2_sleep_merge_f32(
            w_base.as_mut_ptr(),
            a_top.as_ptr(),
            b_top.as_ptr(),
            d_out as i32,
            d_in as i32,
            r_persist as i32,
            i32::from(base_is_din_dout),
            eta_slow,
            locked_frob_norm0,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let mut sq = 0.0f64;
        for r in 0..d_out {
            for c in 0..d_in {
                let mut dlt = 0.0f64;
                for k in 0..r_persist {
                    dlt += (a_top.data[r * r_persist + k] as f64)
                        * (b_top.data[c * r_persist + k] as f64);
                }
                let idx = if base_is_din_dout {
                    c * d_out + r
                } else {
                    r * d_in + c
                };
                let wn = (w_base.data[idx] as f64) + (eta_slow as f64) * dlt;
                w_base.data[idx] = wn as f32;
                sq += wn * wn;
            }
        }
        let nrm = sq.sqrt();
        if nrm > 1e-18 {
            let sc = locked_frob_norm0 / nrm;
            for v in &mut w_base.data {
                *v = ((*v as f64) * sc) as f32;
            }
        }
    }
}

/// ZBT v0.2 Subspace-Split Spherical Geodesic Clock-2 Sleep Consolidation:
/// Preserves BOTH `||W_base||_F == locked_frob_norm0` AND `W_base * P == W^(0) * P == M_par0`!
#[allow(clippy::too_many_arguments)]
pub fn clock2_split_sleep_merge_inplace(
    w_base: &mut Buf,
    a_top: &Buf,
    b_top: &Buf,
    p_prot: Option<&Buf>,
    m_par0: Option<&Buf>,
    d_out: usize,
    d_in: usize,
    r_persist: usize,
    r_prot: usize,
    base_is_din_dout: bool,
    eta_slow: f32,
    locked_frob_norm0: f64,
    locked_perp_norm0: f64,
) {
    assert_eq!(w_base.len(), d_out * d_in);
    assert!(a_top.len() >= d_out * r_persist);
    assert!(b_top.len() >= d_in * r_persist);
    if p_prot.is_none() || m_par0.is_none() || r_prot == 0 {
        clock2_sleep_merge_inplace(
            w_base,
            a_top,
            b_top,
            d_out,
            d_in,
            r_persist,
            base_is_din_dout,
            eta_slow,
            locked_frob_norm0,
        );
        return;
    }
    let p_buf = p_prot.unwrap();
    let m_buf = m_par0.unwrap();
    assert_eq!(p_buf.len(), d_in * r_prot);
    assert_eq!(m_buf.len(), d_out * r_prot);

    #[cfg(feature = "cuda")]
    unsafe {
        zbt_cuda_clock2_split_sleep_merge_f32(
            w_base.as_mut_ptr(),
            a_top.as_ptr(),
            b_top.as_ptr(),
            p_buf.as_ptr(),
            m_buf.as_ptr(),
            d_out as i32,
            d_in as i32,
            r_persist as i32,
            r_prot as i32,
            i32::from(base_is_din_dout),
            eta_slow,
            locked_frob_norm0,
            locked_perp_norm0,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        for r in 0..d_out {
            for c in 0..d_in {
                let mut dlt = 0.0f64;
                for k in 0..r_persist {
                    dlt += (a_top.data[r * r_persist + k] as f64)
                        * (b_top.data[c * r_persist + k] as f64);
                }
                let idx = if base_is_din_dout {
                    c * d_out + r
                } else {
                    r * d_in + c
                };
                w_base.data[idx] = ((w_base.data[idx] as f64) + (eta_slow as f64) * dlt) as f32;
            }
        }
        let mut proj = vec![0.0f32; d_out * r_prot];
        for _ in 0..2 {
            if !base_is_din_dout {
                cpu_gemm(
                    false,
                    false,
                    d_out,
                    r_prot,
                    d_in,
                    1.0,
                    &w_base.data,
                    &p_buf.data,
                    0.0,
                    &mut proj,
                );
                cpu_gemm(
                    false,
                    true,
                    d_out,
                    d_in,
                    r_prot,
                    -1.0,
                    &proj,
                    &p_buf.data,
                    1.0,
                    &mut w_base.data,
                );
            } else {
                cpu_gemm(
                    true,
                    false,
                    r_prot,
                    d_out,
                    d_in,
                    1.0,
                    &p_buf.data,
                    &w_base.data,
                    0.0,
                    &mut proj,
                );
                cpu_gemm(
                    false,
                    false,
                    d_in,
                    d_out,
                    r_prot,
                    -1.0,
                    &p_buf.data,
                    &proj,
                    1.0,
                    &mut w_base.data,
                );
            }
        }
        let nrm: f64 = w_base
            .data
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let sc = if nrm > 1e-18 {
            locked_perp_norm0 / nrm
        } else if locked_perp_norm0 == 0.0 {
            0.0
        } else {
            1.0
        };
        for v in &mut w_base.data {
            *v = ((*v as f64) * sc) as f32;
        }
        if !base_is_din_dout {
            cpu_gemm(
                false,
                true,
                d_out,
                d_in,
                r_prot,
                1.0,
                &m_buf.data,
                &p_buf.data,
                1.0,
                &mut w_base.data,
            );
        } else {
            cpu_gemm(
                false,
                true,
                d_in,
                d_out,
                r_prot,
                1.0,
                &p_buf.data,
                &m_buf.data,
                1.0,
                &mut w_base.data,
            );
        }
    }
}

/// Effective Linear Forward `Y[N, d_out] = X * op(W_base) + (X * B) * A^T`.
#[allow(clippy::too_many_arguments)]
pub fn effective_linear_fwd_into(
    x: &Buf,
    w_base: &Buf,
    a_fast: Option<&Buf>,
    b_fast: Option<&Buf>,
    y_out: &mut Buf,
    n: usize,
    d_out: usize,
    d_in: usize,
    r_fast: usize,
    base_is_din_dout: bool,
) {
    assert_eq!(x.len(), n * d_in);
    assert_eq!(w_base.len(), d_out * d_in);
    assert_eq!(y_out.len(), n * d_out);
    #[cfg(feature = "cuda")]
    unsafe {
        let a_ptr = a_fast.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let b_ptr = b_fast.map(|b| b.as_ptr()).unwrap_or(std::ptr::null());
        let rf = if a_fast.is_some() && b_fast.is_some() {
            r_fast as i32
        } else {
            0
        };
        zbt_cuda_effective_linear_fwd_f32(
            x.as_ptr(),
            w_base.as_ptr(),
            a_ptr,
            b_ptr,
            y_out.as_mut_ptr(),
            n as i32,
            d_out as i32,
            d_in as i32,
            rf,
            i32::from(base_is_din_dout),
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        cpu_gemm(
            false,
            !base_is_din_dout,
            n,
            d_out,
            d_in,
            1.0,
            &x.data,
            &w_base.data,
            0.0,
            &mut y_out.data,
        );
        if let (Some(a), Some(b)) = (a_fast, b_fast) {
            if r_fast > 0 {
                let mut z = vec![0.0f32; n * r_fast];
                cpu_gemm(
                    false, false, n, r_fast, d_in, 1.0, &x.data, &b.data, 0.0, &mut z,
                );
                cpu_gemm(
                    false,
                    true,
                    n,
                    d_out,
                    r_fast,
                    1.0,
                    &z,
                    &a.data,
                    1.0,
                    &mut y_out.data,
                );
            }
        }
    }
}

/// Galois-03 Zero-Sync Byte-to-Word Residual Reduction (`[nb, d_byte] -> [nw, d_byte]`, `+0 B` alloc).
#[allow(clippy::too_many_arguments)]
pub fn reduce_bytes_to_words_into(
    ds_byte: &Buf,
    byte_to_word_dev: &G02RawDev,
    byte_word_slot_dev: &G02RawDev,
    byte_to_word_host: &[i32],
    byte_word_slot_host: &[i32],
    nb: usize,
    nw: usize,
    max_b_per_word: usize,
    d_byte: usize,
    scale_w: f32,
    e_ctx_out: &mut Buf,
) {
    assert!(ds_byte.len() >= nb * d_byte);
    assert!(e_ctx_out.len() >= nw * d_byte);
    #[cfg(feature = "cuda")]
    unsafe {
        let _ = (byte_to_word_host, byte_word_slot_host);
        zbt_cuda_reduce_bytes_to_words_f32(
            ds_byte.as_ptr(),
            byte_to_word_dev.as_i32(),
            byte_word_slot_dev.as_i32(),
            nb as i32,
            nw as i32,
            max_b_per_word as i32,
            d_byte as i32,
            scale_w,
            e_ctx_out.as_mut_ptr(),
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (byte_to_word_dev, byte_word_slot_dev);
        e_ctx_out.data[..nw * d_byte].fill(0.0);
        for b in 0..nb {
            let w = byte_to_word_host[b];
            let sl = byte_word_slot_host[b];
            if w >= 0 && (w as usize) < nw && sl >= 0 && (sl as usize) < max_b_per_word {
                let wu = w as usize;
                for d in 0..d_byte {
                    e_ctx_out.data[wu * d_byte + d] += scale_w * ds_byte.data[b * d_byte + d];
                }
            }
        }
    }
}

/// Galois-03 Active-Support Nibble-DFA Negative-Class Row Masking & Zero-Sum Active-Band Centering.
pub fn mask_active_nibble_rows_inplace(
    targets_dev: &G02RawDev,
    targets_host: &[u8],
    nb: usize,
    d_byte: usize,
    g_nib: &mut Buf,
) {
    assert_eq!(g_nib.len(), 272 * d_byte);
    #[cfg(feature = "cuda")]
    unsafe {
        let _ = targets_host;
        zbt_cuda_mask_active_nibble_rows_f32(
            targets_dev.as_u8(),
            nb as i32,
            d_byte as i32,
            g_nib.as_mut_ptr(),
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = targets_dev;
        cpu_mask_active_nibble_rows(&targets_host[..nb], d_byte, &mut g_nib.data);
    }
}

#[cfg(not(feature = "cuda"))]
fn cpu_surprise_gate(
    s_nll: &[f32],
    pi_prov: Option<&[u8]>,
    gamma_out: &mut [f32],
    s_bar: f32,
    beta_margin: f32,
    tau_s: f32,
) -> (f32, f32, usize) {
    let c = s_nll.len();
    let tau_eff = tau_s.max(1e-4);
    let mut sum_g = 0.0f64;
    let mut sum_s = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..c {
        let pv = pi_prov.map(|m| m[i]).unwrap_or(1);
        if pv != 0 {
            let s_raw = s_nll[i];
            let z_raw = (s_raw - s_bar - beta_margin) / tau_eff;
            let z_sig = z_raw.clamp(-20.0, 20.0);
            let mut g = 1.0 / (1.0 + (-z_sig).exp());
            if s_bar > 0.05 {
                let z_out = (s_raw - s_bar) / tau_eff;
                if z_out > 6.5 {
                    let dz = (z_out - 6.5).min(12.0);
                    g *= (-0.15 * dz * dz).exp();
                }
            }
            gamma_out[i] = g;
            sum_g += g as f64;
            let s_win = if s_bar > 0.05 {
                s_raw.clamp((s_bar - 4.5 * tau_eff).max(0.0), s_bar + 4.5 * tau_eff)
            } else {
                s_raw
            };
            sum_s += s_win as f64;
            cnt += 1;
        } else {
            gamma_out[i] = 0.0;
        }
    }
    let s_mean = if cnt > 0 {
        (sum_s / (cnt as f64)) as f32
    } else {
        s_bar
    };
    ((sum_g / (c.max(1) as f64)) as f32, s_mean, cnt)
}

#[cfg(not(feature = "cuda"))]
fn cpu_mask_active_nibble_rows(targets: &[u8], d_byte: usize, g_nib: &mut [f32]) {
    let mut mask = 0u32;
    for &b in targets {
        mask |= 1u32 << (b >> 4);
    }
    let n_active = mask.count_ones() as usize;
    for d in 0..d_byte {
        let mut active_sum = 0.0f64;
        for h in 0..16 {
            if ((mask >> h) & 1) != 0 {
                active_sum += g_nib[h * d_byte + d] as f64;
            } else {
                g_nib[h * d_byte + d] = 0.0;
            }
        }
        if n_active >= 2 {
            let mean_act = active_sum / (n_active as f64);
            for h in 0..16 {
                if ((mask >> h) & 1) != 0 {
                    g_nib[h * d_byte + d] = ((g_nib[h * d_byte + d] as f64) - mean_act) as f32;
                }
            }
        } else {
            for h in 0..16 {
                g_nib[h * d_byte + d] = 0.0;
            }
        }
        for h in 0..16 {
            if ((mask >> h) & 1) == 0 {
                for lo in 0..16 {
                    g_nib[(16 + h * 16 + lo) * d_byte + d] = 0.0;
                }
            }
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn cpu_gemm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    for r in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for j in 0..k {
                let va = if trans_a { a[j * m + r] } else { a[r * k + j] };
                let vb = if trans_b {
                    b[col * k + j]
                } else {
                    b[j * n + col]
                };
                acc += (va as f64) * (vb as f64);
            }
            let prev = if beta == 0.0 {
                0.0
            } else {
                (beta as f64) * (c[r * n + col] as f64)
            };
            c[r * n + col] = ((alpha as f64) * acc + prev) as f32;
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn cpu_mgs_orth(q: &mut [f32], p_prot: Option<&[f32]>, d: usize, r: usize, r_prot: usize) {
    for k in 0..r {
        for _ in 0..2 {
            if let Some(p) = p_prot {
                for pj in 0..r_prot {
                    let mut dot = 0.0f64;
                    for i in 0..d {
                        dot += (p[i * r_prot + pj] as f64) * (q[i * r + k] as f64);
                    }
                    for i in 0..d {
                        q[i * r + k] =
                            ((q[i * r + k] as f64) - dot * (p[i * r_prot + pj] as f64)) as f32;
                    }
                }
            }
            for j in 0..k {
                let mut dot = 0.0f64;
                for i in 0..d {
                    dot += (q[i * r + j] as f64) * (q[i * r + k] as f64);
                }
                for i in 0..d {
                    q[i * r + k] = ((q[i * r + k] as f64) - dot * (q[i * r + j] as f64)) as f32;
                }
            }
        }
        let mut n2 = 0.0f64;
        for i in 0..d {
            let v = q[i * r + k] as f64;
            n2 += v * v;
        }
        if n2 < 1e-20 {
            for cand in 0..d {
                let idx_c = (k * 37 + cand) % d;
                for i in 0..d {
                    q[i * r + k] = if i == idx_c { 1.0 } else { 0.0 };
                }
                for _ in 0..2 {
                    if let Some(p) = p_prot {
                        for pj in 0..r_prot {
                            let mut dot = 0.0f64;
                            for i in 0..d {
                                dot += (p[i * r_prot + pj] as f64) * (q[i * r + k] as f64);
                            }
                            for i in 0..d {
                                q[i * r + k] = ((q[i * r + k] as f64)
                                    - dot * (p[i * r_prot + pj] as f64))
                                    as f32;
                            }
                        }
                    }
                    for j in 0..k {
                        let mut dot = 0.0f64;
                        for i in 0..d {
                            dot += (q[i * r + j] as f64) * (q[i * r + k] as f64);
                        }
                        for i in 0..d {
                            q[i * r + k] =
                                ((q[i * r + k] as f64) - dot * (q[i * r + j] as f64)) as f32;
                        }
                    }
                }
                n2 = 0.0;
                for i in 0..d {
                    let v = q[i * r + k] as f64;
                    n2 += v * v;
                }
                if n2 >= 1e-12 {
                    break;
                }
            }
        }
        let inv = if n2 > 1e-24 { 1.0 / n2.sqrt() } else { 0.0 };
        for i in 0..d {
            q[i * r + k] = ((q[i * r + k] as f64) * inv) as f32;
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn cpu_nullspace_ns5(
    g: &[f32],
    p_prot: Option<&[f32]>,
    u_out: &mut [f32],
    d_out: usize,
    d_in: usize,
    r_prot: usize,
) {
    u_out.copy_from_slice(g);
    let project = |mat: &mut [f32]| {
        if let Some(p) = p_prot {
            if r_prot > 0 {
                let mut pr = vec![0.0f32; d_out * r_prot];
                for _ in 0..2 {
                    cpu_gemm(false, false, d_out, r_prot, d_in, 1.0, mat, p, 0.0, &mut pr);
                    cpu_gemm(false, true, d_out, d_in, r_prot, -1.0, &pr, p, 1.0, mat);
                }
            }
        }
    };
    project(u_out);
    let n2: f64 = u_out.iter().map(|&v| (v as f64) * (v as f64)).sum();
    if n2 <= 1e-30 {
        u_out.fill(0.0);
        return;
    }
    let trans = d_out > d_in;
    let (d1, d2) = if trans { (d_in, d_out) } else { (d_out, d_in) };
    let inv = 1.0 / n2.sqrt();
    let mut cx = vec![0.0f32; d1 * d2];
    for r in 0..d_out {
        for c in 0..d_in {
            let v = ((u_out[r * d_in + c] as f64) * inv) as f32;
            if trans {
                cx[c * d2 + r] = v;
            } else {
                cx[r * d2 + c] = v;
            }
        }
    }
    let mut nx = vec![0.0f32; d1 * d2];
    let mut a = vec![0.0f32; d1 * d1];
    let mut a2 = vec![0.0f32; d1 * d1];
    let mut b = vec![0.0f32; d1 * d1];
    for _ in 0..5 {
        cpu_gemm(false, true, d1, d1, d2, 1.0, &cx, &cx, 0.0, &mut a);
        cpu_gemm(false, false, d1, d1, d1, 1.0, &a, &a, 0.0, &mut a2);
        for r in 0..d1 {
            for c in 0..d1 {
                let d = if r == c { 3.4445f32 } else { 0.0 };
                b[r * d1 + c] = d - 4.7750 * a[r * d1 + c] + 2.0315 * a2[r * d1 + c];
            }
        }
        cpu_gemm(false, false, d1, d2, d1, 1.0, &b, &cx, 0.0, &mut nx);
        std::mem::swap(&mut cx, &mut nx);
    }
    let n2_f: f64 = cx.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let sc = if n2_f > 1e-30 {
        0.88 * (d1 as f64).sqrt() / n2_f.sqrt()
    } else {
        0.0
    };
    for r in 0..d1 {
        for c in 0..d2 {
            let v = ((cx[r * d2 + c] as f64) * sc) as f32;
            if trans {
                u_out[c * d_in + r] = v;
            } else {
                u_out[r * d_in + c] = v;
            }
        }
    }
    project(u_out);
}
