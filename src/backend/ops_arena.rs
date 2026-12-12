use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

pub const TPR_CHUNK: usize = 16;
pub const DPS_CHUNK: usize = 32;
pub const DPS_DEPTH: usize = 32;

// =============================================================================
// Per-Head L2 Normalization
// =============================================================================

pub fn l2_norm_hd_fwd(x: &Buf, n_rows: usize, hd: usize, eps: f32) -> (Buf, Buf) {
    let mut y = Buf::uninit(n_rows * hd);
    let mut inv = Buf::uninit(n_rows);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_l2_norm_hd_fwd_f32(
            x.as_ptr(), y.as_mut_ptr(), inv.as_mut_ptr(), n_rows as i32, hd as i32, eps,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (x, &mut y, &mut inv, eps); }
    (y, inv)
}

pub fn l2_norm_hd_bwd(y: &Buf, inv: &Buf, dy: &Buf, n_rows: usize, hd: usize) -> Buf {
    let mut dx = Buf::uninit(n_rows * hd);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_l2_norm_hd_bwd_f32(
            y.as_ptr(), inv.as_ptr(), dy.as_ptr(), dx.as_mut_ptr(), n_rows as i32, hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (y, inv, dy, &mut dx); }
    dx
}

// =============================================================================
// 1. DPB-FA: Dual-Polarity Bilinear FlashAttention
// =============================================================================

pub fn dpb_fa_fwd(
    q: &Buf, k: &Buf, v: &Buf, gamma: &Buf,
    b: usize, t: usize, h: usize, hd: usize, eps: f32,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let total = b * t * h * hd;
    let mut o = Buf::uninit(total);
    let mut o_pos = Buf::uninit(total);
    let mut o_neg = Buf::uninit(total);
    let mut z_pos = Buf::uninit(b * h * t);
    let mut z_neg = Buf::uninit(b * h * t);
    let scale = 1.0 / (hd as f32).sqrt();
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_dpb_fa_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), gamma.as_ptr(),
            o.as_mut_ptr(), o_pos.as_mut_ptr(), o_neg.as_mut_ptr(),
            z_pos.as_mut_ptr(), z_neg.as_mut_ptr(),
            b as i32, t as i32, h as i32, hd as i32, scale, eps,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, gamma, &mut o, &mut o_pos, &mut o_neg, &mut z_pos, &mut z_neg, scale, eps); }
    (o, o_pos, o_neg, z_pos, z_neg)
}

#[allow(clippy::too_many_arguments)]
pub fn dpb_fa_bwd(
    q: &Buf, k: &Buf, v: &Buf, gamma: &Buf,
    o_pos: &Buf, o_neg: &Buf, z_pos: &Buf, z_neg: &Buf,
    do_: &Buf, dgamma: &mut Buf,
    b: usize, t: usize, h: usize, hd: usize,
) -> (Buf, Buf, Buf) {
    let total = b * t * h * hd;
    let mut dq = Buf::uninit(total);
    let mut dk = Buf::uninit(total);
    let mut dv = Buf::uninit(total);
    let scale = 1.0 / (hd as f32).sqrt();
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_dpb_fa_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), gamma.as_ptr(),
            o_pos.as_ptr(), o_neg.as_ptr(), z_pos.as_ptr(), z_neg.as_ptr(),
            do_.as_ptr(), dq.as_mut_ptr(), dk.as_mut_ptr(), dv.as_mut_ptr(), dgamma.as_mut_ptr(),
            b as i32, t as i32, h as i32, hd as i32, scale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, gamma, o_pos, o_neg, z_pos, z_neg, do_, dgamma, &mut dq, &mut dk, &mut dv, scale); }
    (dq, dk, dv)
}

// =============================================================================
// 2. CREA: Causal Resolvent Equilibrium Attention
// =============================================================================

pub fn crea_fwd(
    q: &Buf, k: &Buf, v: &Buf, b_inj: &Buf, g_raw: &Buf,
    b: usize, t: usize, h: usize, hd: usize,
) -> (Buf, Buf, Buf) {
    let total = b * t * h * hd;
    let mut z = Buf::uninit(total);
    let mut h_tanh = Buf::uninit(total);
    let mut a_mat = Buf::uninit(b * h * t * t);
    let scale = 1.0 / (hd as f32).sqrt();
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_crea_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), b_inj.as_ptr(), g_raw.as_ptr(),
            z.as_mut_ptr(), h_tanh.as_mut_ptr(), a_mat.as_mut_ptr(),
            b as i32, t as i32, h as i32, hd as i32, scale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, b_inj, g_raw, &mut z, &mut h_tanh, &mut a_mat, scale); }
    (z, h_tanh, a_mat)
}

#[allow(clippy::too_many_arguments)]
pub fn crea_bwd(
    q: &Buf, k: &Buf, v: &Buf, a_mat: &Buf, z: &Buf, h_tanh: &Buf, g_raw: &Buf, dz: &Buf,
    b: usize, t: usize, h: usize, hd: usize,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let total = b * t * h * hd;
    let mut dq = Buf::uninit(total);
    let mut dk = Buf::uninit(total);
    let mut dv = Buf::uninit(total);
    let mut db_inj = Buf::uninit(total);
    let mut d_g_raw = Buf::uninit(b * t * h);
    let scale = 1.0 / (hd as f32).sqrt();
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_crea_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), a_mat.as_ptr(),
            z.as_ptr(), h_tanh.as_ptr(), g_raw.as_ptr(), dz.as_ptr(),
            dq.as_mut_ptr(), dk.as_mut_ptr(), dv.as_mut_ptr(), db_inj.as_mut_ptr(), d_g_raw.as_mut_ptr(),
            b as i32, t as i32, h as i32, hd as i32, scale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, a_mat, z, h_tanh, g_raw, dz, &mut dq, &mut dk, &mut dv, &mut db_inj, &mut d_g_raw, scale); }
    (dq, dk, dv, db_inj, d_g_raw)
}

// =============================================================================
// 3. ASQE: Active-Token Masked SDPA + Contractive Update + Residual-Norm Halting
// =============================================================================

pub fn masked_sdpa_fwd(
    q: &Buf, k: &Buf, v: &Buf, active_mask: &Buf,
    b: usize, t: usize, h: usize, hd: usize,
) -> (Buf, Buf) {
    let mut o = Buf::uninit(b * t * h * hd);
    let mut lse = Buf::uninit(b * h * t);
    let scale = 1.0 / (hd as f32).sqrt();
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_masked_sdpa_fwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), active_mask.as_ptr(),
            o.as_mut_ptr(), lse.as_mut_ptr(), b as i32, t as i32, h as i32, hd as i32, scale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, active_mask, &mut o, &mut lse, scale); }
    (o, lse)
}

#[allow(clippy::too_many_arguments)]
pub fn masked_sdpa_bwd_accum_kv(
    q: &Buf, k: &Buf, v: &Buf, o: &Buf, lse: &Buf, do_: &Buf, active_mask: &Buf,
    dk: &mut Buf, dv: &mut Buf,
    b: usize, t: usize, h: usize, hd: usize,
) -> Buf {
    let mut dq = Buf::uninit(b * t * h * hd);
    let scale = 1.0 / (hd as f32).sqrt();
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_masked_sdpa_bwd_f32(
            q.as_ptr(), k.as_ptr(), v.as_ptr(), o.as_ptr(), lse.as_ptr(),
            do_.as_ptr(), active_mask.as_ptr(),
            dq.as_mut_ptr(), dk.as_mut_ptr(), dv.as_mut_ptr(),
            b as i32, t as i32, h as i32, hd as i32, scale,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (q, k, v, o, lse, do_, active_mask, dk, dv, &mut dq, scale); }
    dq
}

pub fn asqe_update_fwd(
    s_in: &Buf, cand: &Buf, alpha_raw: &Buf, active_in: &Buf,
    bt: usize, h: usize, hd: usize, tau: f32,
) -> (Buf, Buf) {
    let mut s_out = Buf::uninit(bt * h * hd);
    let mut active_out = Buf::uninit(bt);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_asqe_update_fwd_f32(
            s_in.as_ptr(), cand.as_ptr(), alpha_raw.as_ptr(), active_in.as_ptr(),
            s_out.as_mut_ptr(), active_out.as_mut_ptr(), bt as i32, h as i32, hd as i32, tau,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (s_in, cand, alpha_raw, active_in, &mut s_out, &mut active_out, tau); }
    (s_out, active_out)
}

pub fn asqe_update_bwd(
    s_in: &Buf, cand: &Buf, alpha_raw: &Buf, active_in: &Buf, ds_out: &Buf,
    bt: usize, h: usize, hd: usize,
) -> (Buf, Buf, Buf) {
    let mut ds_in = Buf::uninit(bt * h * hd);
    let mut dcand = Buf::uninit(bt * h * hd);
    let mut dalpha_raw = Buf::uninit(bt * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_asqe_update_bwd_f32(
            s_in.as_ptr(), cand.as_ptr(), alpha_raw.as_ptr(), active_in.as_ptr(), ds_out.as_ptr(),
            ds_in.as_mut_ptr(), dcand.as_mut_ptr(), dalpha_raw.as_mut_ptr(),
            bt as i32, h as i32, hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (s_in, cand, alpha_raw, active_in, ds_out, &mut ds_in, &mut dcand, &mut dalpha_raw); }
    (ds_in, dcand, dalpha_raw)
}

// =============================================================================
// 4. Tri-Delta TPR: 3rd-Order Kronecker Delta-Rule TPR (hd=16)
// =============================================================================

pub fn tpr_prep_fwd(
    proj: &Buf, gates_raw: &Buf, rows: usize, h: usize, r2_act: u8, topk: u8,
) -> (Buf, Buf, Buf, Buf, Buf, Buf, Buf, Buf, Buf, Buf, Buf) {
    let total = rows * h * 16;
    let rh = rows * h;
    let mut r1 = Buf::uninit(total);
    let mut r1_inv = Buf::uninit(rh);
    let mut r2 = Buf::uninit(total);
    let mut r2_inv = Buf::uninit(rh);
    let mut q1 = Buf::uninit(total);
    let mut q1_inv = Buf::uninit(rh);
    let mut q2 = Buf::uninit(total);
    let mut q2_inv = Buf::uninit(rh);
    let mut f = Buf::uninit(total);
    let mut gamma = Buf::uninit(rh);
    let mut beta = Buf::uninit(rh);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_tpr_prep_fwd_f32(
            proj.as_ptr(), gates_raw.as_ptr(),
            r1.as_mut_ptr(), r1_inv.as_mut_ptr(), r2.as_mut_ptr(), r2_inv.as_mut_ptr(),
            q1.as_mut_ptr(), q1_inv.as_mut_ptr(), q2.as_mut_ptr(), q2_inv.as_mut_ptr(),
            f.as_mut_ptr(), gamma.as_mut_ptr(), beta.as_mut_ptr(),
            rows as i32, h as i32, r2_act as i32, topk as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (proj, gates_raw, r2_act, topk, &mut r1, &mut r1_inv, &mut r2, &mut r2_inv, &mut q1, &mut q1_inv, &mut q2, &mut q2_inv, &mut f, &mut gamma, &mut beta); }
    (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta)
}

#[allow(clippy::too_many_arguments)]
pub fn tpr_prep_bwd(
    r1: &Buf, r1_inv: &Buf, r2: &Buf, r2_inv: &Buf,
    q1: &Buf, q1_inv: &Buf, q2: &Buf, q2_inv: &Buf,
    gamma: &Buf, beta: &Buf,
    dr1_n: &Buf, dr2_n: &Buf, dq1_n: &Buf, dq2_n: &Buf,
    df: &Buf, dgam: &Buf, dbet: &Buf, rows: usize, h: usize, r2_act: u8, topk: u8,
) -> (Buf, Buf) {
    let mut dproj = Buf::uninit(rows * 5 * h * 16);
    let mut dgates_raw = Buf::uninit(rows * 2 * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_tpr_prep_bwd_f32(
            r1.as_ptr(), r1_inv.as_ptr(), r2.as_ptr(), r2_inv.as_ptr(),
            q1.as_ptr(), q1_inv.as_ptr(), q2.as_ptr(), q2_inv.as_ptr(),
            gamma.as_ptr(), beta.as_ptr(),
            dr1_n.as_ptr(), dr2_n.as_ptr(), dq1_n.as_ptr(), dq2_n.as_ptr(),
            df.as_ptr(), dgam.as_ptr(), dbet.as_ptr(),
            dproj.as_mut_ptr(), dgates_raw.as_mut_ptr(),
            rows as i32, h as i32, r2_act as i32, topk as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, gamma, beta, dr1_n, dr2_n, dq1_n, dq2_n, df, dgam, dbet, r2_act, topk, &mut dproj, &mut dgates_raw); }
    (dproj, dgates_raw)
}

#[allow(clippy::too_many_arguments)]
pub fn bi_sparse_freeze_tpr_fwd(
    r1: &Buf, r2: &Buf, q1: &Buf, q2: &Buf, f: &Buf, gamma: &Buf, beta: &Buf,
    b: usize, t: usize, h: usize,
) -> (Buf, Buf) {
    let n_c = (t + TPR_CHUNK - 1) / TPR_CHUNK;
    let mut y = Buf::uninit(b * t * h * 16);
    let mut s_ckpt = Buf::uninit((b * h * n_c * 4096 + 1) / 2);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_bi_sparse_freeze_tpr_fwd_f32(
            r1.as_ptr(), r2.as_ptr(), q1.as_ptr(), q2.as_ptr(), f.as_ptr(),
            gamma.as_ptr(), beta.as_ptr(), y.as_mut_ptr(), s_ckpt.as_mut_ptr(),
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (r1, r2, q1, q2, f, gamma, beta, &mut y, &mut s_ckpt); }
    (y, s_ckpt)
}

#[allow(clippy::too_many_arguments)]
pub fn bi_sparse_freeze_tpr_bwd(
    r1: &Buf, r2: &Buf, q1: &Buf, q2: &Buf, f: &Buf, gamma: &Buf, beta: &Buf,
    s_ckpt: &Buf, dy: &Buf, b: usize, t: usize, h: usize,
) -> (Buf, Buf, Buf, Buf, Buf, Buf, Buf) {
    let total = b * t * h * 16;
    let mut dr1 = Buf::uninit(total);
    let mut dr2 = Buf::uninit(total);
    let mut dq1 = Buf::uninit(total);
    let mut dq2 = Buf::uninit(total);
    let mut df = Buf::uninit(total);
    let mut dgamma = Buf::uninit(b * t * h);
    let mut dbeta = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_bi_sparse_freeze_tpr_bwd_f32(
            r1.as_ptr(), r2.as_ptr(), q1.as_ptr(), q2.as_ptr(), f.as_ptr(),
            gamma.as_ptr(), beta.as_ptr(), s_ckpt.as_ptr(), dy.as_ptr(),
            dr1.as_mut_ptr(), dr2.as_mut_ptr(), dq1.as_mut_ptr(), dq2.as_mut_ptr(),
            df.as_mut_ptr(), dgamma.as_mut_ptr(), dbeta.as_mut_ptr(),
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (r1, r2, q1, q2, f, gamma, beta, s_ckpt, dy, &mut dr1, &mut dr2, &mut dq1, &mut dq2, &mut df, &mut dgamma, &mut dbeta); }
    (dr1, dr2, dq1, dq2, df, dgamma, dbeta)
}

#[allow(clippy::too_many_arguments)]
pub fn tri_delta_tpr_fwd(
    r1: &Buf, r2: &Buf, q1: &Buf, q2: &Buf, f: &Buf, gamma: &Buf, beta: &Buf,
    b: usize, t: usize, h: usize,
) -> (Buf, Buf) {
    let n_c = (t + TPR_CHUNK - 1) / TPR_CHUNK;
    let n_macro = n_c; // TPR_CKPT_EVERY = 1 (zero fwd/dS recompute in bwd)
    let mut y = Buf::uninit(b * t * h * 16);
    let mut s_ckpt = Buf::uninit((b * h * n_macro * 4096 + 1) / 2);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_tri_delta_tpr_fwd_f32(
            r1.as_ptr(), r2.as_ptr(), q1.as_ptr(), q2.as_ptr(), f.as_ptr(),
            gamma.as_ptr(), beta.as_ptr(), y.as_mut_ptr(), s_ckpt.as_mut_ptr(),
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (r1, r2, q1, q2, f, gamma, beta, &mut y, &mut s_ckpt); }
    (y, s_ckpt)
}

#[allow(clippy::too_many_arguments)]
pub fn tri_delta_tpr_bwd(
    r1: &Buf, r2: &Buf, q1: &Buf, q2: &Buf, f: &Buf, gamma: &Buf, beta: &Buf,
    s_ckpt: &Buf, dy: &Buf, b: usize, t: usize, h: usize,
) -> (Buf, Buf, Buf, Buf, Buf, Buf, Buf) {
    let total = b * t * h * 16;
    let mut dr1 = Buf::uninit(total);
    let mut dr2 = Buf::uninit(total);
    let mut dq1 = Buf::uninit(total);
    let mut dq2 = Buf::uninit(total);
    let mut df = Buf::uninit(total);
    let mut dgamma = Buf::uninit(b * t * h);
    let mut dbeta = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_tri_delta_tpr_bwd_f32(
            r1.as_ptr(), r2.as_ptr(), q1.as_ptr(), q2.as_ptr(), f.as_ptr(),
            gamma.as_ptr(), beta.as_ptr(), s_ckpt.as_ptr(), dy.as_ptr(),
            dr1.as_mut_ptr(), dr2.as_mut_ptr(), dq1.as_mut_ptr(), dq2.as_mut_ptr(),
            df.as_mut_ptr(), dgamma.as_mut_ptr(), dbeta.as_mut_ptr(),
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (r1, r2, q1, q2, f, gamma, beta, s_ckpt, dy, &mut dr1, &mut dr2, &mut dq1, &mut dq2, &mut df, &mut dgamma, &mut dbeta); }
    (dr1, dr2, dq1, dq2, df, dgamma, dbeta)
}

#[allow(clippy::too_many_arguments)]
pub fn tri_delta_tpr_fwd_surp(
    r1: &Buf, r2: &Buf, q1: &Buf, q2: &Buf, f: &Buf, gamma: &Buf, beta: &Buf,
    b: usize, t: usize, h: usize,
) -> (Buf, Buf, Buf) {
    let n_c = (t + TPR_CHUNK - 1) / TPR_CHUNK;
    let n_macro = n_c; // TPR_CKPT_EVERY = 1 (zero fwd/dS recompute in bwd)
    let mut y = Buf::uninit(b * t * h * 16);
    let mut s_ckpt = Buf::uninit((b * h * n_macro * 4096 + 1) / 2);
    let mut surp = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_tri_delta_tpr_fwd_surp_f32(
            r1.as_ptr(), r2.as_ptr(), q1.as_ptr(), q2.as_ptr(), f.as_ptr(),
            gamma.as_ptr(), beta.as_ptr(), y.as_mut_ptr(), s_ckpt.as_mut_ptr(),
            surp.as_mut_ptr(), b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (r1, r2, q1, q2, f, gamma, beta, &mut y, &mut s_ckpt, &mut surp); }
    (y, s_ckpt, surp)
}

#[allow(clippy::too_many_arguments)]
pub fn kron_overflow_fwd(
    r1: &Buf, r2: &Buf, q1: &Buf, q2: &Buf, f: &Buf,
    y_base: &Buf, alpha_raw: &Buf, surp: &Buf,
    tau: f32, alpha_bias: f32, cap: usize, b: usize, t: usize, h: usize,
) -> (Buf, Buf, Buf, Buf, Buf, Buf) {
    let total = b * t * h * 16;
    let mut y_out = Buf::uninit(total);
    let mut o_bank = Buf::uninit(total);
    let mut lse = Buf::uninit(b * t * h);
    let mut bank_pos = Buf::uninit(b * h * t);
    let mut prefix_cnt = Buf::uninit(b * h * t);
    let mut bank_len = Buf::uninit(b * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kron_overflow_fwd_f32(
            r1.as_ptr(), r2.as_ptr(), q1.as_ptr(), q2.as_ptr(), f.as_ptr(),
            y_base.as_ptr(), alpha_raw.as_ptr(), surp.as_ptr(),
            y_out.as_mut_ptr(), o_bank.as_mut_ptr(), lse.as_mut_ptr(),
            bank_pos.as_mut_ptr() as *mut i32,
            prefix_cnt.as_mut_ptr() as *mut i32,
            bank_len.as_mut_ptr() as *mut i32,
            tau, alpha_bias, cap as i32, b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (r1, r2, q1, q2, f, y_base, alpha_raw, surp, tau, alpha_bias, cap, &mut y_out, &mut o_bank, &mut lse, &mut bank_pos, &mut prefix_cnt, &mut bank_len); }
    (y_out, o_bank, lse, bank_pos, prefix_cnt, bank_len)
}

#[allow(clippy::too_many_arguments)]
pub fn kron_overflow_bwd_accum(
    r1: &Buf, r2: &Buf, q1: &Buf, q2: &Buf, f: &Buf,
    alpha_raw: &Buf, o_bank: &Buf, lse: &Buf,
    bank_pos: &Buf, prefix_cnt: &Buf, dy: &Buf,
    dr1: &mut Buf, dr2: &mut Buf, dq1: &mut Buf, dq2: &mut Buf, df: &mut Buf,
    alpha_bias: f32, cap: usize, b: usize, t: usize, h: usize,
) -> Buf {
    let mut dalpha_raw = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_kron_overflow_bwd_f32(
            r1.as_ptr(), r2.as_ptr(), q1.as_ptr(), q2.as_ptr(), f.as_ptr(),
            alpha_raw.as_ptr(), o_bank.as_ptr(), lse.as_ptr(),
            bank_pos.as_ptr() as *const i32,
            prefix_cnt.as_ptr() as *const i32,
            dy.as_ptr(),
            dr1.as_mut_ptr(), dr2.as_mut_ptr(), dq1.as_mut_ptr(), dq2.as_mut_ptr(), df.as_mut_ptr(),
            dalpha_raw.as_mut_ptr(),
            alpha_bias, cap as i32, b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (r1, r2, q1, q2, f, alpha_raw, o_bank, lse, bank_pos, prefix_cnt, dy, dr1, dr2, dq1, dq2, df, alpha_bias, cap, &mut dalpha_raw); }
    dalpha_raw
}

pub struct KronBankV2Tape {
    pub o_bank: Buf,
    pub lse: Buf,
    pub mer_r1: Buf,
    pub mer_r2: Buf,
    pub mer_f: Buf,
    pub mer_inv: Buf,
    pub meta_i32: Buf,
    pub bank_len: Buf,
}

#[allow(clippy::too_many_arguments)]
pub fn kron_overflow_v2_fwd(
    r1: &Buf, r2: &Buf, q1: &Buf, q2: &Buf, f: &Buf,
    y_base: &Buf, alpha_raw: &Buf, surp: &Buf,
    tau_surp_raw: Option<&Buf>, tau_merge_raw: Option<&Buf>,
    tau: f32, merge_tau: f32, alpha_bias: f32, cap: usize, attn_mode: u8,
    b: usize, t: usize, h: usize,
) -> (Buf, KronBankV2Tape) {
    let total = b * t * h * 16;
    let bh_t = b * h * t;
    let mut y_out = Buf::uninit(total);
    let mut o_bank = Buf::uninit(total);
    let mut lse = Buf::uninit(b * t * h);
    let mut mer_r1 = Buf::uninit(total);
    let mut mer_r2 = Buf::uninit(total);
    let mut mer_f = Buf::uninit(total);
    let mut mer_inv = Buf::uninit(bh_t * 2);
    let mut meta_i32 = Buf::uninit(bh_t * 6 + b * h);
    let mut bank_len = Buf::uninit(b * h);
    #[cfg(feature = "cuda")]
    unsafe {
        let ts_ptr = tau_surp_raw.map_or(std::ptr::null(), |x| x.as_ptr());
        let tm_ptr = tau_merge_raw.map_or(std::ptr::null(), |x| x.as_ptr());
        ffi::galois_cuda_kron_overflow_v2_fwd_f32(
            r1.as_ptr(), r2.as_ptr(), q1.as_ptr(), q2.as_ptr(), f.as_ptr(),
            y_base.as_ptr(), alpha_raw.as_ptr(), surp.as_ptr(),
            ts_ptr, tm_ptr,
            y_out.as_mut_ptr(), o_bank.as_mut_ptr(), lse.as_mut_ptr(),
            mer_r1.as_mut_ptr(), mer_r2.as_mut_ptr(), mer_f.as_mut_ptr(), mer_inv.as_mut_ptr(),
            meta_i32.as_mut_ptr() as *mut i32,
            bank_len.as_mut_ptr() as *mut i32,
            tau, merge_tau, alpha_bias, cap as i32, attn_mode as i32,
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (r1, r2, q1, q2, f, y_base, alpha_raw, surp, tau_surp_raw, tau_merge_raw, tau, merge_tau, alpha_bias, cap, attn_mode, &mut y_out, &mut o_bank, &mut lse, &mut mer_r1, &mut mer_r2, &mut mer_f, &mut mer_inv, &mut meta_i32, &mut bank_len); }
    (y_out, KronBankV2Tape { o_bank, lse, mer_r1, mer_r2, mer_f, mer_inv, meta_i32, bank_len })
}

#[allow(clippy::too_many_arguments)]
pub fn kron_overflow_v2_bwd_accum(
    tape: &KronBankV2Tape,
    r1: &Buf, r2: &Buf, f: &Buf, surp: &Buf,
    tau_surp_raw: Option<&Buf>, tau_merge_raw: Option<&Buf>,
    q1: &Buf, q2: &Buf, alpha_raw: &Buf, dy: &Buf,
    dr1: &mut Buf, dr2: &mut Buf, dq1: &mut Buf, dq2: &mut Buf, df: &mut Buf,
    dtau_surp_raw: Option<&mut Buf>, dtau_merge_raw: Option<&mut Buf>,
    tau: f32, merge_tau: f32, alpha_bias: f32, attn_mode: u8, b: usize, t: usize, h: usize,
) -> Buf {
    let mut dalpha_raw = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        let ts_ptr = tau_surp_raw.map_or(std::ptr::null(), |x| x.as_ptr());
        let tm_ptr = tau_merge_raw.map_or(std::ptr::null(), |x| x.as_ptr());
        let dts_ptr = dtau_surp_raw.map_or(std::ptr::null_mut(), |x| x.as_mut_ptr());
        let dtm_ptr = dtau_merge_raw.map_or(std::ptr::null_mut(), |x| x.as_mut_ptr());
        ffi::galois_cuda_kron_overflow_v2_bwd_f32(
            r1.as_ptr(), r2.as_ptr(), f.as_ptr(), surp.as_ptr(),
            ts_ptr, tm_ptr,
            tape.mer_r1.as_ptr(), tape.mer_r2.as_ptr(), tape.mer_f.as_ptr(), tape.mer_inv.as_ptr(),
            q1.as_ptr(), q2.as_ptr(), alpha_raw.as_ptr(),
            tape.o_bank.as_ptr(), tape.lse.as_ptr(),
            tape.meta_i32.as_ptr() as *const i32,
            dy.as_ptr(),
            dr1.as_mut_ptr(), dr2.as_mut_ptr(), dq1.as_mut_ptr(), dq2.as_mut_ptr(), df.as_mut_ptr(),
            dalpha_raw.as_mut_ptr(), dts_ptr, dtm_ptr,
            tau, merge_tau, alpha_bias, attn_mode as i32, b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (tape, r1, r2, f, surp, tau_surp_raw, tau_merge_raw, q1, q2, alpha_raw, dy, dr1, dr2, dq1, dq2, df, dtau_surp_raw, dtau_merge_raw, tau, merge_tau, alpha_bias, attn_mode, &mut dalpha_raw); }
    dalpha_raw
}

// =============================================================================
// 5. WS-DPS: Warp-Shift Differentiable Pushdown Scan (D=32)
// =============================================================================

pub fn ws_dps_fwd(v: &Buf, gates_raw: &Buf, b: usize, t: usize, h: usize, hd: usize) -> (Buf, Buf) {
    let n_c = (t + DPS_CHUNK - 1) / DPS_CHUNK;
    let mut y = Buf::uninit(b * t * h * hd);
    let mut s_ckpt = Buf::uninit(b * h * n_c * DPS_DEPTH * hd);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ws_dps_fwd_f32(
            v.as_ptr(), gates_raw.as_ptr(), y.as_mut_ptr(), s_ckpt.as_mut_ptr(),
            b as i32, t as i32, h as i32, hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (v, gates_raw, &mut y, &mut s_ckpt); }
    (y, s_ckpt)
}

pub fn ws_dps_bwd(
    v: &Buf, gates_raw: &Buf, s_ckpt: &Buf, dy: &Buf,
    b: usize, t: usize, h: usize, hd: usize,
) -> (Buf, Buf) {
    let mut dv = Buf::uninit(b * t * h * hd);
    let mut d_gates_raw = Buf::uninit(b * t * h * 3);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ws_dps_bwd_f32(
            v.as_ptr(), gates_raw.as_ptr(), s_ckpt.as_ptr(), dy.as_ptr(),
            dv.as_mut_ptr(), d_gates_raw.as_mut_ptr(),
            b as i32, t as i32, h as i32, hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (v, gates_raw, s_ckpt, dy, &mut dv, &mut d_gates_raw); }
    (dv, d_gates_raw)
}

// =============================================================================
// 6. QAKS (Query-Aligned Key Shift) for Tri-Delta TPR (hd=16)
// =============================================================================

pub fn qaks_shift_fwd(
    k: &Buf, q: &Buf, theta_raw: &Buf, b: usize, t: usize, h: usize,
) -> (Buf, Buf) {
    let mut k_out = Buf::uninit(b * t * h * 16);
    let mut inv_norm = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qaks_shift_fwd_f32(
            k.as_ptr(), q.as_ptr(), theta_raw.as_ptr(),
            k_out.as_mut_ptr(), inv_norm.as_mut_ptr(),
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (k, q, theta_raw, &mut k_out, &mut inv_norm); }
    (k_out, inv_norm)
}

#[allow(clippy::too_many_arguments)]
pub fn qaks_shift_bwd_accum(
    k: &Buf, q: &Buf, k_out: &Buf, inv_norm: &Buf, theta_raw: &Buf, dk_out: &Buf,
    dq_accum: &mut Buf, dtheta_raw: &mut Buf, b: usize, t: usize, h: usize,
) -> Buf {
    let mut dk = Buf::uninit(b * t * h * 16);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qaks_shift_bwd_f32(
            k.as_ptr(), q.as_ptr(), k_out.as_ptr(), inv_norm.as_ptr(),
            theta_raw.as_ptr(), dk_out.as_ptr(),
            dk.as_mut_ptr(), dq_accum.as_mut_ptr(), dtheta_raw.as_mut_ptr(),
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (k, q, k_out, inv_norm, theta_raw, dk_out, dq_accum, dtheta_raw, &mut dk); }
    dk
}

// =============================================================================
// 7. Dynamic SwiGLU QAKS for Tri-Delta TPR (hd=16)
// =============================================================================

pub fn qaks_swiglu_fwd(
    k: &Buf, q: &Buf, gv: &Buf, base_theta: Option<&Buf>, b: usize, t: usize, h: usize,
) -> (Buf, Buf) {
    let mut k_out = Buf::uninit(b * t * h * 16);
    let mut inv_norm = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        let base_ptr = base_theta.map_or(std::ptr::null(), |p| p.as_ptr());
        ffi::galois_cuda_qaks_swiglu_fwd_f32(
            k.as_ptr(), q.as_ptr(), gv.as_ptr(), base_ptr,
            k_out.as_mut_ptr(), inv_norm.as_mut_ptr(),
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (k, q, gv, base_theta, &mut k_out, &mut inv_norm); }
    (k_out, inv_norm)
}

#[allow(clippy::too_many_arguments)]
pub fn qaks_swiglu_bwd_accum(
    k: &Buf, q: &Buf, k_out: &Buf, inv_norm: &Buf, gv: &Buf, base_theta: Option<&Buf>,
    dk_out: &Buf, dq_accum: &mut Buf, dbase_accum: Option<&mut Buf>,
    b: usize, t: usize, h: usize,
) -> (Buf, Buf) {
    let mut dk = Buf::uninit(b * t * h * 16);
    let mut dgv = Buf::uninit(b * t * h * 2);
    #[cfg(feature = "cuda")]
    unsafe {
        let base_ptr = base_theta.map_or(std::ptr::null(), |p| p.as_ptr());
        let dbase_ptr = dbase_accum.map_or(std::ptr::null_mut(), |p| p.as_mut_ptr());
        ffi::galois_cuda_qaks_swiglu_bwd_f32(
            k.as_ptr(), q.as_ptr(), k_out.as_ptr(), inv_norm.as_ptr(),
            gv.as_ptr(), base_ptr, dk_out.as_ptr(),
            dk.as_mut_ptr(), dq_accum.as_mut_ptr(), dgv.as_mut_ptr(), dbase_ptr,
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (k, q, k_out, inv_norm, gv, base_theta, dk_out, dq_accum, dbase_accum, &mut dk, &mut dgv); }
    (dk, dgv)
}

// =============================================================================
// 8. QAKS (Static & Dynamic SwiGLU) for DeltaStream 2D Gated DeltaNet (hd=64)
// =============================================================================

pub fn qaks_shift_hd64_fwd(
    k: &Buf, q: &Buf, theta_raw: &Buf, b: usize, t: usize, h: usize,
) -> (Buf, Buf) {
    let mut k_out = Buf::uninit(b * t * h * 64);
    let mut inv_norm = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qaks_shift_hd64_fwd_f32(
            k.as_ptr(), q.as_ptr(), theta_raw.as_ptr(),
            k_out.as_mut_ptr(), inv_norm.as_mut_ptr(),
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (k, q, theta_raw, &mut k_out, &mut inv_norm); }
    (k_out, inv_norm)
}

#[allow(clippy::too_many_arguments)]
pub fn qaks_shift_hd64_bwd_accum(
    k: &Buf, q: &Buf, k_out: &Buf, inv_norm: &Buf, theta_raw: &Buf, dk_out: &Buf,
    dq_accum: &mut Buf, dtheta_raw: &mut Buf, b: usize, t: usize, h: usize,
) -> Buf {
    let mut dk = Buf::uninit(b * t * h * 64);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qaks_shift_hd64_bwd_f32(
            k.as_ptr(), q.as_ptr(), k_out.as_ptr(), inv_norm.as_ptr(),
            theta_raw.as_ptr(), dk_out.as_ptr(),
            dk.as_mut_ptr(), dq_accum.as_mut_ptr(), dtheta_raw.as_mut_ptr(),
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (k, q, k_out, inv_norm, theta_raw, dk_out, dq_accum, dtheta_raw, &mut dk); }
    dk
}

pub fn qaks_swiglu_hd64_fwd(
    k: &Buf, q: &Buf, gv: &Buf, b: usize, t: usize, h: usize,
) -> (Buf, Buf) {
    let mut k_out = Buf::uninit(b * t * h * 64);
    let mut inv_norm = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qaks_swiglu_hd64_fwd_f32(
            k.as_ptr(), q.as_ptr(), gv.as_ptr(),
            k_out.as_mut_ptr(), inv_norm.as_mut_ptr(),
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (k, q, gv, &mut k_out, &mut inv_norm); }
    (k_out, inv_norm)
}

#[allow(clippy::too_many_arguments)]
pub fn qaks_swiglu_hd64_bwd_accum(
    k: &Buf, q: &Buf, k_out: &Buf, inv_norm: &Buf, gv: &Buf, dk_out: &Buf,
    dq_accum: &mut Buf, b: usize, t: usize, h: usize,
) -> (Buf, Buf) {
    let mut dk = Buf::uninit(b * t * h * 64);
    let mut dgv = Buf::uninit(b * t * h * 2);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_qaks_swiglu_hd64_bwd_f32(
            k.as_ptr(), q.as_ptr(), k_out.as_ptr(), inv_norm.as_ptr(),
            gv.as_ptr(), dk_out.as_ptr(),
            dk.as_mut_ptr(), dq_accum.as_mut_ptr(), dgv.as_mut_ptr(),
            b as i32, t as i32, h as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    { let _ = (k, q, k_out, inv_norm, gv, dk_out, dq_accum, &mut dk, &mut dgv); }
    (dk, dgv)
}
