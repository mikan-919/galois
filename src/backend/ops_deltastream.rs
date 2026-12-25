//! Backend wrappers & CUDA finite-difference gradchecks for DeltaStream v1.1 (Zenodo 25110505).

use super::buf::Buf;
#[cfg(feature = "cuda")]
use super::ffi;

pub const DS11_CHUNK: usize = 16;
pub const DS11_SLOTS: usize = 64;
pub const DS11_KW: usize = 4;

// =============================================================================
// 1. Generalized QAKS (HD = 32 or 64)
// =============================================================================

pub fn ds11_qaks_shift_fwd(
    k: &Buf,
    q: &Buf,
    theta_raw: &Buf,
    b: usize,
    t: usize,
    h: usize,
    hd: usize,
) -> (Buf, Buf) {
    assert!(
        hd == 32 || hd == 64,
        "ds11_qaks_shift_fwd requires hd in {{32, 64}}"
    );
    let mut k_out = Buf::uninit(b * t * h * hd);
    let mut inv_norm = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ds11_qaks_shift_fwd_f32(
            k.as_ptr(),
            q.as_ptr(),
            theta_raw.as_ptr(),
            k_out.as_mut_ptr(),
            inv_norm.as_mut_ptr(),
            b as i32,
            t as i32,
            h as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (k, q, theta_raw, &mut k_out, &mut inv_norm);
    }
    (k_out, inv_norm)
}

#[allow(clippy::too_many_arguments)]
pub fn ds11_qaks_shift_bwd_accum(
    k: &Buf,
    q: &Buf,
    k_out: &Buf,
    inv_norm: &Buf,
    theta_raw: &Buf,
    dk_out: &Buf,
    dq_accum: &mut Buf,
    dtheta_raw: &mut Buf,
    b: usize,
    t: usize,
    h: usize,
    hd: usize,
) -> Buf {
    assert!(hd == 32 || hd == 64);
    let mut dk = Buf::uninit(b * t * h * hd);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ds11_qaks_shift_bwd_f32(
            k.as_ptr(),
            q.as_ptr(),
            k_out.as_ptr(),
            inv_norm.as_ptr(),
            theta_raw.as_ptr(),
            dk_out.as_ptr(),
            dk.as_mut_ptr(),
            dq_accum.as_mut_ptr(),
            dtheta_raw.as_mut_ptr(),
            b as i32,
            t as i32,
            h as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            k, q, k_out, inv_norm, theta_raw, dk_out, dq_accum, dtheta_raw, &mut dk,
        );
    }
    dk
}

pub fn ds11_qaks_swiglu_fwd(
    k: &Buf,
    q: &Buf,
    gv: &Buf,
    b: usize,
    t: usize,
    h: usize,
    hd: usize,
) -> (Buf, Buf) {
    assert!(hd == 32 || hd == 64);
    let mut k_out = Buf::uninit(b * t * h * hd);
    let mut inv_norm = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ds11_qaks_swiglu_fwd_f32(
            k.as_ptr(),
            q.as_ptr(),
            gv.as_ptr(),
            k_out.as_mut_ptr(),
            inv_norm.as_mut_ptr(),
            b as i32,
            t as i32,
            h as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (k, q, gv, &mut k_out, &mut inv_norm);
    }
    (k_out, inv_norm)
}

#[allow(clippy::too_many_arguments)]
pub fn ds11_qaks_swiglu_bwd_accum(
    k: &Buf,
    q: &Buf,
    k_out: &Buf,
    inv_norm: &Buf,
    gv: &Buf,
    dk_out: &Buf,
    dq_accum: &mut Buf,
    b: usize,
    t: usize,
    h: usize,
    hd: usize,
) -> (Buf, Buf) {
    assert!(hd == 32 || hd == 64);
    let mut dk = Buf::uninit(b * t * h * hd);
    let mut dgv = Buf::uninit(b * t * h * 2);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ds11_qaks_swiglu_bwd_f32(
            k.as_ptr(),
            q.as_ptr(),
            k_out.as_ptr(),
            inv_norm.as_ptr(),
            gv.as_ptr(),
            dk_out.as_ptr(),
            dk.as_mut_ptr(),
            dq_accum.as_mut_ptr(),
            dgv.as_mut_ptr(),
            b as i32,
            t as i32,
            h as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            k, q, k_out, inv_norm, gv, dk_out, dq_accum, &mut dk, &mut dgv,
        );
    }
    (dk, dgv)
}

// =============================================================================
// 2. Tier 1 — DeltaFlow v1.1 (beta in (0, 2*alpha] + StateFlow + ||e_t||_2)
// =============================================================================

#[allow(dead_code)]
pub struct DeltaFlowV11Out {
    pub out: Buf,
    pub s_ckpt: Buf,
    pub s_final: Buf,
    pub res_norm: Buf,
}

#[allow(clippy::too_many_arguments)]
pub fn ds11_deltaflow_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    alpha_sig: &Buf,
    beta_sig: &Buf,
    prev_s_ckpt: Option<&Buf>,
    gamma_flow: Option<&Buf>,
    b: usize,
    t: usize,
    h: usize,
    hd: usize,
) -> DeltaFlowV11Out {
    assert!(hd == 32 || hd == 64);
    let n_ckpt = (t + DS11_CHUNK - 1) / DS11_CHUNK;
    let mut out = Buf::uninit(b * t * h * hd);
    let mut s_ckpt = Buf::uninit(b * h * n_ckpt * hd * hd);
    let mut s_final = Buf::uninit(b * h * hd * hd);
    let mut res_norm = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        let prev_ptr = prev_s_ckpt.map(|p| p.as_ptr()).unwrap_or(std::ptr::null());
        let gf_ptr = gamma_flow.map(|g| g.as_ptr()).unwrap_or(std::ptr::null());
        ffi::galois_cuda_ds11_deltaflow_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            alpha_sig.as_ptr(),
            beta_sig.as_ptr(),
            prev_ptr,
            gf_ptr,
            out.as_mut_ptr(),
            s_ckpt.as_mut_ptr(),
            s_final.as_mut_ptr(),
            res_norm.as_mut_ptr(),
            b as i32,
            t as i32,
            h as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            k,
            v,
            alpha_sig,
            beta_sig,
            prev_s_ckpt,
            gamma_flow,
            &mut out,
            &mut s_ckpt,
            &mut s_final,
            &mut res_norm,
        );
    }
    DeltaFlowV11Out {
        out,
        s_ckpt,
        s_final,
        res_norm,
    }
}

pub struct DeltaFlowV11Grads {
    pub dq: Buf,
    pub dk: Buf,
    pub dv: Buf,
    pub dalpha_sig: Buf,
    pub dbeta_sig: Buf,
    pub dprev_s_ckpt: Option<Buf>,
}

#[allow(clippy::too_many_arguments)]
pub fn ds11_deltaflow_bwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    alpha_sig: &Buf,
    beta_sig: &Buf,
    prev_s_ckpt: Option<&Buf>,
    gamma_flow: Option<&Buf>,
    s_ckpt: &Buf,
    res_norm: &Buf,
    dout: &Buf,
    dres_norm: Option<&Buf>,
    ds_final: Option<&Buf>,
    ds_ckpt_in: Option<&Buf>,
    mut dgamma_flow: Option<&mut Buf>,
    b: usize,
    t: usize,
    h: usize,
    hd: usize,
) -> DeltaFlowV11Grads {
    assert!(hd == 32 || hd == 64);
    let n_ckpt = (t + DS11_CHUNK - 1) / DS11_CHUNK;
    let mut dq = Buf::uninit(b * t * h * hd);
    let mut dk = Buf::uninit(b * t * h * hd);
    let mut dv = Buf::uninit(b * t * h * hd);
    let mut dalpha_sig = Buf::uninit(b * t * h);
    let mut dbeta_sig = Buf::uninit(b * t * h);
    let mut dprev_s_ckpt = if prev_s_ckpt.is_some() {
        Some(Buf::zeros(b * h * n_ckpt * hd * hd))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let prev_ptr = prev_s_ckpt.map(|p| p.as_ptr()).unwrap_or(std::ptr::null());
        let gf_ptr = gamma_flow.map(|g| g.as_ptr()).unwrap_or(std::ptr::null());
        let drn_ptr = dres_norm.map(|r| r.as_ptr()).unwrap_or(std::ptr::null());
        let dsf_ptr = ds_final.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        let dsc_ptr = ds_ckpt_in.map(|s| s.as_ptr()).unwrap_or(std::ptr::null());
        let dprev_ptr = dprev_s_ckpt
            .as_mut()
            .map(|p| p.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let dgf_ptr = dgamma_flow
            .as_mut()
            .map(|g| g.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        ffi::galois_cuda_ds11_deltaflow_bwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            alpha_sig.as_ptr(),
            beta_sig.as_ptr(),
            prev_ptr,
            gf_ptr,
            s_ckpt.as_ptr(),
            res_norm.as_ptr(),
            dout.as_ptr(),
            drn_ptr,
            dsf_ptr,
            dsc_ptr,
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            dalpha_sig.as_mut_ptr(),
            dbeta_sig.as_mut_ptr(),
            dprev_ptr,
            dgf_ptr,
            b as i32,
            t as i32,
            h as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            k,
            v,
            alpha_sig,
            beta_sig,
            prev_s_ckpt,
            gamma_flow,
            s_ckpt,
            res_norm,
            dout,
            dres_norm,
            ds_final,
            ds_ckpt_in,
            &mut dgamma_flow,
            &mut dq,
            &mut dk,
            &mut dv,
            &mut dalpha_sig,
            &mut dbeta_sig,
            &mut dprev_s_ckpt,
        );
    }
    DeltaFlowV11Grads {
        dq,
        dk,
        dv,
        dalpha_sig,
        dbeta_sig,
        dprev_s_ckpt,
    }
}

// =============================================================================
// 3. Tier 2 — SynapseCore (1-Step NS Elastic TTT)
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub fn ds11_synapse_ttt_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    alpha_sig: &Buf,
    eta_sig: &Buf,
    w0: &Buf,
    b: usize,
    t: usize,
    h: usize,
    hd: usize,
) -> (Buf, Buf) {
    assert!(hd == 32 || hd == 64);
    let n_chunks = (t + DS11_CHUNK - 1) / DS11_CHUNK;
    let mut out = Buf::uninit(b * t * h * hd);
    let mut w_ckpt = Buf::uninit(b * h * n_chunks * hd * hd);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ds11_synapse_ttt_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            alpha_sig.as_ptr(),
            eta_sig.as_ptr(),
            w0.as_ptr(),
            out.as_mut_ptr(),
            w_ckpt.as_mut_ptr(),
            b as i32,
            t as i32,
            h as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, alpha_sig, eta_sig, w0, &mut out, &mut w_ckpt);
    }
    (out, w_ckpt)
}

#[allow(clippy::too_many_arguments)]
pub fn ds11_synapse_ttt_bwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    alpha_sig: &Buf,
    eta_sig: &Buf,
    w0: &Buf,
    w_ckpt: &Buf,
    dout: &Buf,
    dw0_accum: &mut Buf,
    b: usize,
    t: usize,
    h: usize,
    hd: usize,
) -> (Buf, Buf, Buf, Buf, Buf) {
    assert!(hd == 32 || hd == 64);
    let mut dq = Buf::uninit(b * t * h * hd);
    let mut dk = Buf::uninit(b * t * h * hd);
    let mut dv = Buf::uninit(b * t * h * hd);
    let mut dalpha_sig = Buf::uninit(b * t * h);
    let mut deta_sig = Buf::uninit(b * t * h);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_ds11_synapse_ttt_bwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            alpha_sig.as_ptr(),
            eta_sig.as_ptr(),
            w0.as_ptr(),
            w_ckpt.as_ptr(),
            dout.as_ptr(),
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            dalpha_sig.as_mut_ptr(),
            deta_sig.as_mut_ptr(),
            dw0_accum.as_mut_ptr(),
            b as i32,
            t as i32,
            h as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            k,
            v,
            alpha_sig,
            eta_sig,
            w0,
            w_ckpt,
            dout,
            dw0_accum,
            &mut dq,
            &mut dk,
            &mut dv,
            &mut dalpha_sig,
            &mut deta_sig,
        );
    }
    (dq, dk, dv, dalpha_sig, deta_sig)
}

// =============================================================================
// 4. Tier 3 — M_persist (Zero-Spill Competitive Persistent Slots + Undo-Log)
// =============================================================================

#[allow(dead_code)]
pub struct MPersistTape {
    pub final_k: Buf,
    pub final_v: Buf,
    pub lse_read: Buf,
    pub surp_tape: Buf,
    pub undo_slot: Buf,
    pub undo_tok: Buf,
    pub undo_lse_route: Buf,
    pub undo_occ_pen: Buf,
    pub undo_k: Buf,
    pub undo_v: Buf,
    pub p_star_out: Buf,
}

#[allow(clippy::too_many_arguments)]
pub fn ds11_mpersist_fwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    k0: &Buf,
    v0: &Buf,
    w_surp: &Buf,
    b_surp: &Buf,
    p_anchor: Option<&Buf>,
    ste_scale: f32,
    b: usize,
    t: usize,
    h: usize,
    hd: usize,
) -> (Buf, MPersistTape) {
    assert!(hd == 32 || hd == 64);
    let n_chunks = (t + DS11_CHUNK - 1) / DS11_CHUNK;
    let max_events = n_chunks * DS11_KW;
    let bh = b * h;
    let mut out = Buf::uninit(b * t * h * hd);
    let mut final_k = Buf::uninit(bh * DS11_SLOTS * hd);
    let mut final_v = Buf::uninit(bh * DS11_SLOTS * hd);
    let mut lse_read = Buf::uninit(bh * t);
    let mut surp_tape = Buf::uninit(bh * t);
    let mut undo_slot = Buf::uninit(bh * max_events);
    let mut undo_tok = Buf::uninit(bh * max_events);
    let mut undo_lse_route = Buf::uninit(bh * max_events);
    let mut undo_occ_pen = Buf::uninit(bh * max_events * DS11_SLOTS);
    let mut undo_k = Buf::uninit(bh * max_events * hd);
    let mut undo_v = Buf::uninit(bh * max_events * hd);
    let mut p_star_out = Buf::zeros(bh * max_events);
    #[cfg(feature = "cuda")]
    unsafe {
        let pa_ptr = p_anchor.map(|p| p.as_ptr()).unwrap_or(std::ptr::null());
        ffi::galois_cuda_ds11_mpersist_fwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            k0.as_ptr(),
            v0.as_ptr(),
            w_surp.as_ptr(),
            b_surp.as_ptr(),
            pa_ptr,
            out.as_mut_ptr(),
            final_k.as_mut_ptr(),
            final_v.as_mut_ptr(),
            lse_read.as_mut_ptr(),
            surp_tape.as_mut_ptr(),
            undo_slot.as_mut_ptr() as *mut i32,
            undo_tok.as_mut_ptr() as *mut i32,
            undo_lse_route.as_mut_ptr(),
            undo_occ_pen.as_mut_ptr(),
            undo_k.as_mut_ptr(),
            undo_v.as_mut_ptr(),
            p_star_out.as_mut_ptr(),
            ste_scale,
            b as i32,
            t as i32,
            h as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            k,
            v,
            k0,
            v0,
            w_surp,
            b_surp,
            p_anchor,
            ste_scale,
            &mut out,
            &mut final_k,
            &mut final_v,
            &mut lse_read,
            &mut surp_tape,
            &mut undo_slot,
            &mut undo_tok,
            &mut undo_lse_route,
            &mut undo_occ_pen,
            &mut undo_k,
            &mut undo_v,
            &mut p_star_out,
        );
    }
    (
        out,
        MPersistTape {
            final_k,
            final_v,
            lse_read,
            surp_tape,
            undo_slot,
            undo_tok,
            undo_lse_route,
            undo_occ_pen,
            undo_k,
            undo_v,
            p_star_out,
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ds11_mpersist_bwd(
    q: &Buf,
    k: &Buf,
    v: &Buf,
    w_surp: &Buf,
    b_surp: &Buf,
    p_anchor: Option<&Buf>,
    tape: &MPersistTape,
    dout: &Buf,
    dfinal_k: Option<&Buf>,
    dfinal_v: Option<&Buf>,
    dk0_accum: &mut Buf,
    dv0_accum: &mut Buf,
    dw_surp_accum: &mut Buf,
    db_surp_accum: &mut Buf,
    ste_scale: f32,
    b: usize,
    t: usize,
    h: usize,
    hd: usize,
) -> (Buf, Buf, Buf) {
    assert!(hd == 32 || hd == 64);
    let mut dq = Buf::uninit(b * t * h * hd);
    let mut dk = Buf::uninit(b * t * h * hd);
    let mut dv = Buf::uninit(b * t * h * hd);
    #[cfg(feature = "cuda")]
    unsafe {
        let pa_ptr = p_anchor.map(|p| p.as_ptr()).unwrap_or(std::ptr::null());
        let dfk_ptr = dfinal_k.map(|p| p.as_ptr()).unwrap_or(std::ptr::null());
        let dfv_ptr = dfinal_v.map(|p| p.as_ptr()).unwrap_or(std::ptr::null());
        ffi::galois_cuda_ds11_mpersist_bwd_f32(
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            w_surp.as_ptr(),
            b_surp.as_ptr(),
            pa_ptr,
            tape.final_k.as_ptr(),
            tape.final_v.as_ptr(),
            tape.lse_read.as_ptr(),
            tape.surp_tape.as_ptr(),
            tape.undo_slot.as_ptr() as *const i32,
            tape.undo_tok.as_ptr() as *const i32,
            tape.undo_lse_route.as_ptr(),
            tape.undo_occ_pen.as_ptr(),
            tape.undo_k.as_ptr(),
            tape.undo_v.as_ptr(),
            dout.as_ptr(),
            dfk_ptr,
            dfv_ptr,
            dq.as_mut_ptr(),
            dk.as_mut_ptr(),
            dv.as_mut_ptr(),
            dk0_accum.as_mut_ptr(),
            dv0_accum.as_mut_ptr(),
            dw_surp_accum.as_mut_ptr(),
            db_surp_accum.as_mut_ptr(),
            ste_scale,
            b as i32,
            t as i32,
            h as i32,
            hd as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            q,
            k,
            v,
            w_surp,
            b_surp,
            p_anchor,
            tape,
            dout,
            dfinal_k,
            dfinal_v,
            dk0_accum,
            dv0_accum,
            dw_surp_accum,
            db_surp_accum,
            ste_scale,
            &mut dq,
            &mut dk,
            &mut dv,
        );
    }
    (dq, dk, dv)
}

// =============================================================================
// 5. 4-Expert Heterogeneous Memory MoE Router (`Router -> [MESKV x2, MESTPR x2]`)
// =============================================================================

#[allow(clippy::too_many_arguments)]
pub fn moe4_prep_fwd(
    z_fam_raw: &Buf,
    b_fam: &Buf,
    k_kv: &Buf,
    q_kv: &Buf,
    beta_kv_raw: &Buf,
    q1_tpr: &Buf,
    w_kv_sh: &Buf,
    w_tpr_sh: &Buf,
    b_fam_bal: f32,
    b_kv_bal: f32,
    b_tpr_bal: f32,
    sample_gates: bool,
    rows: usize,
    d_kv: usize,
    h_kv: usize,
    d_tpr: usize,
) -> (Buf, Buf, Option<[f32; 4]>) {
    let mut probs4 = Buf::uninit(rows * 4);
    let mut beta_kv_routed = Buf::uninit(rows * h_kv);
    let mut g4_opt = if sample_gates {
        Some(Buf::zeros(4))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let g_ptr = g4_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        ffi::galois_cuda_moe4_prep_fwd_f32(
            z_fam_raw.as_ptr(),
            b_fam.as_ptr(),
            k_kv.as_ptr(),
            q_kv.as_ptr(),
            beta_kv_raw.as_ptr(),
            q1_tpr.as_ptr(),
            w_kv_sh.as_ptr(),
            w_tpr_sh.as_ptr(),
            probs4.as_mut_ptr(),
            beta_kv_routed.as_mut_ptr(),
            g_ptr,
            b_fam_bal,
            b_kv_bal,
            b_tpr_bal,
            rows as i32,
            d_kv as i32,
            h_kv as i32,
            d_tpr as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            z_fam_raw,
            b_fam,
            k_kv,
            q_kv,
            beta_kv_raw,
            q1_tpr,
            w_kv_sh,
            w_tpr_sh,
            b_fam_bal,
            b_kv_bal,
            b_tpr_bal,
            &mut probs4,
            &mut beta_kv_routed,
        );
    }
    let mean_gates = g4_opt.map(|g| {
        let gv = g.to_vec();
        let inv = 1.0 / (rows.max(1) as f32);
        [gv[0] * inv, gv[1] * inv, gv[2] * inv, gv[3] * inv]
    });
    (probs4, beta_kv_routed, mean_gates)
}

pub fn moe4_combine_fwd(
    y_kv: &Buf,
    y_tpr: &Buf,
    probs4: &Buf,
    rows: usize,
    d_kv: usize,
    h_kv: usize,
    d_tpr: usize,
) -> Buf {
    let mut y_comb = Buf::uninit(rows * (d_kv + d_tpr));
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_moe4_combine_fwd_f32(
            y_kv.as_ptr(),
            y_tpr.as_ptr(),
            probs4.as_ptr(),
            y_comb.as_mut_ptr(),
            rows as i32,
            d_kv as i32,
            h_kv as i32,
            d_tpr as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (y_kv, y_tpr, probs4, h_kv, &mut y_comb);
    }
    y_comb
}

pub fn moe4_split_dy(
    dy_comb: &Buf,
    probs4: &Buf,
    rows: usize,
    d_kv: usize,
    h_kv: usize,
    d_tpr: usize,
) -> (Buf, Buf) {
    let mut dy_kv = Buf::uninit(rows * d_kv);
    let mut dy_tpr = Buf::uninit(rows * d_tpr);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_moe4_split_dy_f32(
            dy_comb.as_ptr(),
            probs4.as_ptr(),
            dy_kv.as_mut_ptr(),
            dy_tpr.as_mut_ptr(),
            rows as i32,
            d_kv as i32,
            h_kv as i32,
            d_tpr as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dy_comb, probs4, h_kv, &mut dy_kv, &mut dy_tpr);
    }
    (dy_kv, dy_tpr)
}

#[allow(clippy::too_many_arguments)]
pub fn moe4_router_bwd(
    dy_comb: &Buf,
    y_kv: &Buf,
    y_tpr: &Buf,
    probs4: &Buf,
    k_kv: &Buf,
    q_kv: &Buf,
    q1_tpr: &Buf,
    dbeta_kv_routed: &Buf,
    w_kv_sh: &Buf,
    w_tpr_sh: &Buf,
    db_fam_accum: &mut Buf,
    dw_kv_sh_accum: &mut Buf,
    dw_tpr_sh_accum: &mut Buf,
    dq_kv_inout: &mut Buf,
    dk_kv_inout: &mut Buf,
    dq1_tpr_inout: &mut Buf,
    rows: usize,
    d_kv: usize,
    h_kv: usize,
    d_tpr: usize,
) -> Buf {
    let mut dz_fam = Buf::uninit(rows);
    #[cfg(feature = "cuda")]
    unsafe {
        ffi::galois_cuda_moe4_router_bwd_f32(
            dy_comb.as_ptr(),
            y_kv.as_ptr(),
            y_tpr.as_ptr(),
            probs4.as_ptr(),
            k_kv.as_ptr(),
            q_kv.as_ptr(),
            q1_tpr.as_ptr(),
            dbeta_kv_routed.as_ptr(),
            w_kv_sh.as_ptr(),
            w_tpr_sh.as_ptr(),
            dz_fam.as_mut_ptr(),
            db_fam_accum.as_mut_ptr(),
            dw_kv_sh_accum.as_mut_ptr(),
            dw_tpr_sh_accum.as_mut_ptr(),
            dq_kv_inout.as_mut_ptr(),
            dk_kv_inout.as_mut_ptr(),
            dq1_tpr_inout.as_mut_ptr(),
            rows as i32,
            d_kv as i32,
            h_kv as i32,
            d_tpr as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            dy_comb,
            y_kv,
            y_tpr,
            probs4,
            k_kv,
            q_kv,
            q1_tpr,
            dbeta_kv_routed,
            w_kv_sh,
            w_tpr_sh,
            db_fam_accum,
            dw_kv_sh_accum,
            dw_tpr_sh_accum,
            dq_kv_inout,
            dk_kv_inout,
            dq1_tpr_inout,
            &mut dz_fam,
        );
    }
    dz_fam
}

// =============================================================================
// CUDA Finite-Difference Gradchecks & Strict Causality Tests
// =============================================================================

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::backend::{cuda_test_lock, Rng};

    fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x as f64) * (y as f64))
            .sum()
    }

    fn check_fd<F: FnMut(&[f32]) -> f64>(
        tag: &str,
        base: &[f32],
        analytic: &[f32],
        idxs: &[usize],
        eps: f32,
        tol: f64,
        mut f: F,
    ) {
        let mut x = base.to_vec();
        let mut max_rel = 0.0f64;
        let mut max_abs = 0.0f64;
        for &i in idxs {
            let orig = x[i];
            x[i] = orig + eps;
            let fp = f(&x);
            x[i] = orig - eps;
            let fm = f(&x);
            x[i] = orig;
            let num = (fp - fm) / (2.0 * eps as f64);
            let ana = analytic[i] as f64;
            let abs_err = (num - ana).abs();
            let rel_err = abs_err / num.abs().max(ana.abs()).max(1e-4);
            if abs_err > max_abs {
                max_abs = abs_err;
            }
            if rel_err > max_rel {
                max_rel = rel_err;
            }
            assert!(
                rel_err < tol || abs_err < 1.5e-3,
                "[{}] idx={} num={:.6e} ana={:.6e} abs={:.3e} rel={:.3e}",
                tag,
                i,
                num,
                ana,
                abs_err,
                rel_err
            );
        }
        println!(
            "  [GRADCHECK PASS] {:<32} max_abs={:.3e} max_rel={:.3e}",
            tag, max_abs, max_rel
        );
    }

    #[test]
    fn test_deltastream_v11_deltaflow_gradcheck() {
        let _cuda_guard = cuda_test_lock();
        for &hd in &[32usize, 64usize] {
            let (b, t, h) = (2usize, 24usize, 2usize);
            let n = b * t * h * hd;
            let nab = b * t * h;
            let n_ckpt = (t + DS11_CHUNK - 1) / DS11_CHUNK;
            let n_ps = b * h * n_ckpt * hd * hd;

            let mut rng = Rng::new(20261212 ^ (hd as u64));
            let q_v = rng.normal_buf(n, 0.35).to_vec();
            let k_v = rng.normal_buf(n, 0.35).to_vec();
            let v_v = rng.normal_buf(n, 0.45).to_vec();
            let a_v: Vec<f32> = (0..nab)
                .map(|i| 0.35 + 0.55 * ((i * 7 % 19) as f32 / 19.0))
                .collect();
            let b_v: Vec<f32> = (0..nab)
                .map(|i| 0.20 + 0.65 * ((i * 11 % 17) as f32 / 17.0))
                .collect();
            let ps_v = rng.normal_buf(n_ps, 0.25).to_vec();
            let gf_v = vec![0.18f32, -0.14f32];
            let dy_v = rng.normal_buf(n, 0.5).to_vec();
            let drn_v = rng.normal_buf(nab, 0.2).to_vec();

            let q = Buf::from_slice(&q_v);
            let k = Buf::from_slice(&k_v);
            let v = Buf::from_slice(&v_v);
            let al = Buf::from_slice(&a_v);
            let be = Buf::from_slice(&b_v);
            let ps = Buf::from_slice(&ps_v);
            let gf = Buf::from_slice(&gf_v);
            let dy = Buf::from_slice(&dy_v);
            let drn = Buf::from_slice(&drn_v);

            let fwd = ds11_deltaflow_fwd(&q, &k, &v, &al, &be, Some(&ps), Some(&gf), b, t, h, hd);
            let mut dgf = Buf::zeros(h);
            let grads = ds11_deltaflow_bwd(
                &q,
                &k,
                &v,
                &al,
                &be,
                Some(&ps),
                Some(&gf),
                &fwd.s_ckpt,
                &fwd.res_norm,
                &dy,
                Some(&drn),
                None,
                None,
                Some(&mut dgf),
                b,
                t,
                h,
                hd,
            );

            let idxs = [0, 7, hd + 3, n / 2 + 5, n - hd + 2, n - 1];
            let ab_idxs = [0, 3, 19, nab / 2, nab - 2, nab - 1];
            let ps_idxs = [hd * hd + 3, hd * hd + 17, n_ps - 19];
            let h_idxs = [0, 1];

            let eval_obj = |qv: &[f32],
                            kv: &[f32],
                            vv: &[f32],
                            av: &[f32],
                            bv: &[f32],
                            psv: &[f32],
                            gfv: &[f32]|
             -> f64 {
                let o = ds11_deltaflow_fwd(
                    &Buf::from_slice(qv),
                    &Buf::from_slice(kv),
                    &Buf::from_slice(vv),
                    &Buf::from_slice(av),
                    &Buf::from_slice(bv),
                    Some(&Buf::from_slice(psv)),
                    Some(&Buf::from_slice(gfv)),
                    b,
                    t,
                    h,
                    hd,
                );
                dot_f32(&o.out.to_vec(), &dy_v) + dot_f32(&o.res_norm.to_vec(), &drn_v)
            };

            check_fd(
                &format!("deltaflow_hd{}.dq", hd),
                &q_v,
                &grads.dq.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(x, &k_v, &v_v, &a_v, &b_v, &ps_v, &gf_v),
            );
            check_fd(
                &format!("deltaflow_hd{}.dk", hd),
                &k_v,
                &grads.dk.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(&q_v, x, &v_v, &a_v, &b_v, &ps_v, &gf_v),
            );
            check_fd(
                &format!("deltaflow_hd{}.dv", hd),
                &v_v,
                &grads.dv.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(&q_v, &k_v, x, &a_v, &b_v, &ps_v, &gf_v),
            );
            check_fd(
                &format!("deltaflow_hd{}.dalpha", hd),
                &a_v,
                &grads.dalpha_sig.to_vec(),
                &ab_idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(&q_v, &k_v, &v_v, x, &b_v, &ps_v, &gf_v),
            );
            check_fd(
                &format!("deltaflow_hd{}.dbeta", hd),
                &b_v,
                &grads.dbeta_sig.to_vec(),
                &ab_idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(&q_v, &k_v, &v_v, &a_v, x, &ps_v, &gf_v),
            );
            check_fd(
                &format!("deltaflow_hd{}.dprev_s", hd),
                &ps_v,
                &grads.dprev_s_ckpt.unwrap().to_vec(),
                &ps_idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(&q_v, &k_v, &v_v, &a_v, &b_v, x, &gf_v),
            );
            check_fd(
                &format!("deltaflow_hd{}.dgamma_flow", hd),
                &gf_v,
                &dgf.to_vec(),
                &h_idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(&q_v, &k_v, &v_v, &a_v, &b_v, &ps_v, x),
            );
        }
    }

    #[test]
    fn test_deltastream_v11_qaks_gradcheck() {
        let _cuda_guard = cuda_test_lock();
        for &hd in &[32usize, 64usize] {
            let (b, t, h) = (2usize, 10usize, 2usize);
            let n = b * t * h * hd;
            let mut rng = Rng::new(0x8500_2511 ^ (hd as u64));
            let k_v = rng.normal_buf(n, 0.7).to_vec();
            let q_v = rng.normal_buf(n, 0.7).to_vec();
            let th_v = vec![2.4f32, -0.8f32]; // includes ~82.5 deg interior angle
            let gv_v = rng.normal_buf(b * t * h * 2, 0.6).to_vec();
            let dy_v = rng.normal_buf(n, 0.5).to_vec();

            let k = Buf::from_slice(&k_v);
            let q = Buf::from_slice(&q_v);
            let th = Buf::from_slice(&th_v);
            let gv = Buf::from_slice(&gv_v);
            let dy = Buf::from_slice(&dy_v);

            let (ko, inv) = ds11_qaks_shift_fwd(&k, &q, &th, b, t, h, hd);
            let mut dq = Buf::zeros(n);
            let mut dth = Buf::zeros(h);
            let dk = ds11_qaks_shift_bwd_accum(
                &k, &q, &ko, &inv, &th, &dy, &mut dq, &mut dth, b, t, h, hd,
            );

            let idxs = [0, hd + 3, n / 2 + 5, n - hd - 1, n - 2];
            check_fd(
                &format!("qaks_st_hd{}.dk", hd),
                &k_v,
                &dk.to_vec(),
                &idxs,
                1e-3,
                1.0e-2,
                |x| {
                    let (o, _) = ds11_qaks_shift_fwd(&Buf::from_slice(x), &q, &th, b, t, h, hd);
                    dot_f32(&o.to_vec(), &dy_v)
                },
            );
            check_fd(
                &format!("qaks_st_hd{}.dq", hd),
                &q_v,
                &dq.to_vec(),
                &idxs,
                1e-3,
                1.0e-2,
                |x| {
                    let (o, _) = ds11_qaks_shift_fwd(&k, &Buf::from_slice(x), &th, b, t, h, hd);
                    dot_f32(&o.to_vec(), &dy_v)
                },
            );
            check_fd(
                &format!("qaks_st_hd{}.dtheta", hd),
                &th_v,
                &dth.to_vec(),
                &[0, 1],
                1e-3,
                1.0e-2,
                |x| {
                    let (o, _) = ds11_qaks_shift_fwd(&k, &q, &Buf::from_slice(x), b, t, h, hd);
                    dot_f32(&o.to_vec(), &dy_v)
                },
            );

            let (ko2, inv2) = ds11_qaks_swiglu_fwd(&k, &q, &gv, b, t, h, hd);
            let mut dq2 = Buf::zeros(n);
            let (dk2, dgv2) =
                ds11_qaks_swiglu_bwd_accum(&k, &q, &ko2, &inv2, &gv, &dy, &mut dq2, b, t, h, hd);
            check_fd(
                &format!("qaks_sw_hd{}.dk", hd),
                &k_v,
                &dk2.to_vec(),
                &idxs,
                1e-3,
                1.0e-2,
                |x| {
                    let (o, _) = ds11_qaks_swiglu_fwd(&Buf::from_slice(x), &q, &gv, b, t, h, hd);
                    dot_f32(&o.to_vec(), &dy_v)
                },
            );
            check_fd(
                &format!("qaks_sw_hd{}.dgv", hd),
                &gv_v,
                &dgv2.to_vec(),
                &[4, 5, 12, 13],
                1e-3,
                1.0e-2,
                |x| {
                    let (o, _) = ds11_qaks_swiglu_fwd(&k, &q, &Buf::from_slice(x), b, t, h, hd);
                    dot_f32(&o.to_vec(), &dy_v)
                },
            );
        }
    }

    #[test]
    fn test_deltastream_v11_synapse_ttt_gradcheck() {
        let _cuda_guard = cuda_test_lock();
        for &hd in &[32usize, 64usize] {
            let (b, t, h) = (2usize, 40usize, 2usize); // 3 chunks so chunk 1 has W_{c-1} != W_0 (non-zero dalpha!)
            let n = b * t * h * hd;
            let nab = b * t * h;
            let nw0 = h * hd * hd;

            let mut rng = Rng::new(0x5EED_CAFE ^ (hd as u64));
            let q_v = rng.normal_buf(n, 0.35).to_vec();
            let k_v = rng.normal_buf(n, 0.35).to_vec();
            let v_v = rng.normal_buf(n, 0.45).to_vec();
            let a_v: Vec<f32> = (0..nab)
                .map(|i| 0.40 + 0.50 * ((i * 5 % 13) as f32 / 13.0))
                .collect();
            let e_v: Vec<f32> = (0..nab)
                .map(|i| 0.25 + 0.55 * ((i * 9 % 17) as f32 / 17.0))
                .collect();
            let w0_v = rng.normal_buf(nw0, 0.15).to_vec();
            let dy_v = rng.normal_buf(n, 0.5).to_vec();

            let q = Buf::from_slice(&q_v);
            let k = Buf::from_slice(&k_v);
            let v = Buf::from_slice(&v_v);
            let al = Buf::from_slice(&a_v);
            let et = Buf::from_slice(&e_v);
            let w0 = Buf::from_slice(&w0_v);
            let dy = Buf::from_slice(&dy_v);

            let (_out, w_ckpt) = ds11_synapse_ttt_fwd(&q, &k, &v, &al, &et, &w0, b, t, h, hd);
            let mut dw0 = Buf::zeros(nw0);
            let (dq, dk, dv, dal, det) = ds11_synapse_ttt_bwd(
                &q, &k, &v, &al, &et, &w0, &w_ckpt, &dy, &mut dw0, b, t, h, hd,
            );

            let idxs = [0, 9, hd * 4 + 3, n / 2 + 7, n - hd - 5, n - 2];
            let ab_idxs = [0, 16 * h, 18 * h + 1, 25 * h, nab / 2 + 18 * h, nab - 3];
            let w0_idxs = [0, 13, hd + 7, nw0 / 2 + 3, nw0 - 5, nw0 - 1];

            let eval_obj =
                |qv: &[f32], kv: &[f32], vv: &[f32], av: &[f32], ev: &[f32], w0v: &[f32]| -> f64 {
                    let (o, _) = ds11_synapse_ttt_fwd(
                        &Buf::from_slice(qv),
                        &Buf::from_slice(kv),
                        &Buf::from_slice(vv),
                        &Buf::from_slice(av),
                        &Buf::from_slice(ev),
                        &Buf::from_slice(w0v),
                        b,
                        t,
                        h,
                        hd,
                    );
                    dot_f32(&o.to_vec(), &dy_v)
                };

            check_fd(
                &format!("synapse_hd{}.dq", hd),
                &q_v,
                &dq.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(x, &k_v, &v_v, &a_v, &e_v, &w0_v),
            );
            check_fd(
                &format!("synapse_hd{}.dk", hd),
                &k_v,
                &dk.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(&q_v, x, &v_v, &a_v, &e_v, &w0_v),
            );
            check_fd(
                &format!("synapse_hd{}.dv", hd),
                &v_v,
                &dv.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(&q_v, &k_v, x, &a_v, &e_v, &w0_v),
            );
            check_fd(
                &format!("synapse_hd{}.dalpha", hd),
                &a_v,
                &dal.to_vec(),
                &ab_idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(&q_v, &k_v, &v_v, x, &e_v, &w0_v),
            );
            check_fd(
                &format!("synapse_hd{}.deta", hd),
                &e_v,
                &det.to_vec(),
                &ab_idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(&q_v, &k_v, &v_v, &a_v, x, &w0_v),
            );
            check_fd(
                &format!("synapse_hd{}.dw0", hd),
                &w0_v,
                &dw0.to_vec(),
                &w0_idxs,
                1e-3,
                1.5e-2,
                |x| eval_obj(&q_v, &k_v, &v_v, &a_v, &e_v, x),
            );
        }
    }

    #[test]
    fn test_deltastream_v11_mpersist_2stage_gradcheck() {
        let _cuda_guard = cuda_test_lock();
        for &hd in &[32usize, 64usize] {
            let (b, t, h) = (1usize, 32usize, 2usize);
            let n = b * t * h * hd;
            let nk0 = h * DS11_SLOTS * hd;

            let mut rng = Rng::new(0xA4C0_2511 ^ (hd as u64));
            let q_v = rng.normal_buf(n, 0.55).to_vec();
            let k_v = rng.normal_buf(n, 0.55).to_vec();
            let v_v: Vec<f32> = rng
                .normal_buf(n, 0.65)
                .to_vec()
                .into_iter()
                .enumerate()
                .map(|(idx, val)| val * (1.0 + 0.15 * ((idx / (h * hd)) % 16) as f32))
                .collect(); // spread chunk residual norms cleanly away from Top-Kw ties
            let k0_v = rng.normal_buf(nk0, 0.45).to_vec();
            let v0_v = rng.normal_buf(nk0, 0.45).to_vec();
            let ws_v = vec![0.85f32, 0.65f32];
            let bs_v = vec![-0.40f32, -0.20f32];
            let dy_v = rng.normal_buf(n, 0.5).to_vec();

            let q = Buf::from_slice(&q_v);
            let k = Buf::from_slice(&k_v);
            let v = Buf::from_slice(&v_v);
            let k0 = Buf::from_slice(&k0_v);
            let v0 = Buf::from_slice(&v0_v);
            let ws = Buf::from_slice(&ws_v);
            let bs = Buf::from_slice(&bs_v);
            let dy = Buf::from_slice(&dy_v);

            // Stage 1: Exact Reverse-Time Undo-Log gradcheck (ste_scale = 0.0)
            let (_out1, tape1) =
                ds11_mpersist_fwd(&q, &k, &v, &k0, &v0, &ws, &bs, None, 0.0, b, t, h, hd);
            let mut dk0_1 = Buf::zeros(nk0);
            let mut dv0_1 = Buf::zeros(nk0);
            let mut dws_1 = Buf::zeros(h);
            let mut dbs_1 = Buf::zeros(h);
            let (dq1, dk1, dv1) = ds11_mpersist_bwd(
                &q, &k, &v, &ws, &bs, None, &tape1, &dy, None, None, &mut dk0_1, &mut dv0_1,
                &mut dws_1, &mut dbs_1, 0.0, b, t, h, hd,
            );

            // Pick indices from chunk 0 (writer tokens affect chunk 1 readout!) and chunk 1
            let idxs = [0, 5, 14 * h * hd + 3, 15 * h * hd + 7, n / 2 + 9, n - 4];
            let k0_idxs = [0, 17, hd * 5 + 2, nk0 / 2 + 11, nk0 - 9];
            let h_idxs = [0, 1];

            let eval_s1 = |qv: &[f32],
                           kv: &[f32],
                           vv: &[f32],
                           k0v: &[f32],
                           v0v: &[f32],
                           wsv: &[f32],
                           bsv: &[f32]|
             -> f64 {
                let (o, _) = ds11_mpersist_fwd(
                    &Buf::from_slice(qv),
                    &Buf::from_slice(kv),
                    &Buf::from_slice(vv),
                    &Buf::from_slice(k0v),
                    &Buf::from_slice(v0v),
                    &Buf::from_slice(wsv),
                    &Buf::from_slice(bsv),
                    None,
                    0.0,
                    b,
                    t,
                    h,
                    hd,
                );
                dot_f32(&o.to_vec(), &dy_v)
            };

            check_fd(
                &format!("mpersist_s1_hd{}.dq", hd),
                &q_v,
                &dq1.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| eval_s1(x, &k_v, &v_v, &k0_v, &v0_v, &ws_v, &bs_v),
            );
            check_fd(
                &format!("mpersist_s1_hd{}.dk", hd),
                &k_v,
                &dk1.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| eval_s1(&q_v, x, &v_v, &k0_v, &v0_v, &ws_v, &bs_v),
            );
            check_fd(
                &format!("mpersist_s1_hd{}.dv", hd),
                &v_v,
                &dv1.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| eval_s1(&q_v, &k_v, x, &k0_v, &v0_v, &ws_v, &bs_v),
            );
            check_fd(
                &format!("mpersist_s1_hd{}.dk0", hd),
                &k0_v,
                &dk0_1.to_vec(),
                &k0_idxs,
                1e-3,
                1.5e-2,
                |x| eval_s1(&q_v, &k_v, &v_v, x, &v0_v, &ws_v, &bs_v),
            );
            check_fd(
                &format!("mpersist_s1_hd{}.dv0", hd),
                &v0_v,
                &dv0_1.to_vec(),
                &k0_idxs,
                1e-3,
                1.5e-2,
                |x| eval_s1(&q_v, &k_v, &v_v, &k0_v, x, &ws_v, &bs_v),
            );
            check_fd(
                &format!("mpersist_s1_hd{}.dw_surp", hd),
                &ws_v,
                &dws_1.to_vec(),
                &h_idxs,
                1e-3,
                1.5e-2,
                |x| eval_s1(&q_v, &k_v, &v_v, &k0_v, &v0_v, x, &bs_v),
            );
            check_fd(
                &format!("mpersist_s1_hd{}.db_surp", hd),
                &bs_v,
                &dbs_1.to_vec(),
                &h_idxs,
                1e-3,
                1.5e-2,
                |x| eval_s1(&q_v, &k_v, &v_v, &k0_v, &v0_v, &ws_v, x),
            );

            // Stage 2: Exact STE dg_K routing gradient verification (ste_scale = 1.0 against fixed p_anchor)
            let p_anc = Buf::from_slice(&tape1.p_star_out.to_vec());
            let (_out2, tape2) = ds11_mpersist_fwd(
                &q,
                &k,
                &v,
                &k0,
                &v0,
                &ws,
                &bs,
                Some(&p_anc),
                1.0,
                b,
                t,
                h,
                hd,
            );
            let mut dk0_2 = Buf::zeros(nk0);
            let mut dv0_2 = Buf::zeros(nk0);
            let mut dws_2 = Buf::zeros(h);
            let mut dbs_2 = Buf::zeros(h);
            let (_dq2, dk2, _dv2) = ds11_mpersist_bwd(
                &q,
                &k,
                &v,
                &ws,
                &bs,
                Some(&p_anc),
                &tape2,
                &dy,
                None,
                None,
                &mut dk0_2,
                &mut dv0_2,
                &mut dws_2,
                &mut dbs_2,
                1.0,
                b,
                t,
                h,
                hd,
            );
            let eval_s2 = |kv: &[f32], k0v: &[f32]| -> f64 {
                let (o, _) = ds11_mpersist_fwd(
                    &q,
                    &Buf::from_slice(kv),
                    &v,
                    &Buf::from_slice(k0v),
                    &v0,
                    &ws,
                    &bs,
                    Some(&p_anc),
                    1.0,
                    b,
                    t,
                    h,
                    hd,
                );
                dot_f32(&o.to_vec(), &dy_v)
            };
            check_fd(
                &format!("mpersist_s2_ste_hd{}.dk", hd),
                &k_v,
                &dk2.to_vec(),
                &idxs,
                5e-4,
                1.5e-2,
                |x| eval_s2(x, &k0_v),
            );
            check_fd(
                &format!("mpersist_s2_ste_hd{}.dk0", hd),
                &k0_v,
                &dk0_2.to_vec(),
                &k0_idxs,
                5e-4,
                1.5e-2,
                |x| eval_s2(&k_v, x),
            );
        }
    }

    #[test]
    fn test_deltastream_v11_kernels_strict_causality() {
        let _cuda_guard = cuda_test_lock();
        let (b, t, h, hd) = (1usize, 48usize, 2usize, 64usize);
        let t_pert = 20usize;
        let n = b * t * h * hd;
        let nab = b * t * h;
        let mut rng = Rng::new(7772511);

        let q1 = rng.normal_buf(n, 0.5).to_vec();
        let k1 = rng.normal_buf(n, 0.5).to_vec();
        let v1 = rng.normal_buf(n, 0.5).to_vec();
        let a1: Vec<f32> = (0..nab)
            .map(|i| 0.5 + 0.3 * ((i % 7) as f32 / 7.0))
            .collect();
        let b1: Vec<f32> = (0..nab)
            .map(|i| 0.3 + 0.4 * ((i % 5) as f32 / 5.0))
            .collect();

        let mut q2 = q1.clone();
        let mut k2 = k1.clone();
        let mut v2 = v1.clone();
        for idx in (t_pert * h * hd)..n {
            q2[idx] += 3.7;
            k2[idx] -= 2.9;
            v2[idx] += 5.1;
        }

        let max_prefix_diff = |y1: &[f32], y2: &[f32]| -> f32 {
            y1[..t_pert * h * hd]
                .iter()
                .zip(y2[..t_pert * h * hd].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };

        // 1. QAKS + 2-layer stacked DeltaFlow + StateFlow
        let th = Buf::from_slice(&[2.6f32, 2.4f32]);
        let (qk1, _) = ds11_qaks_shift_fwd(
            &Buf::from_slice(&k1),
            &Buf::from_slice(&q1),
            &th,
            b,
            t,
            h,
            hd,
        );
        let (qk2, _) = ds11_qaks_shift_fwd(
            &Buf::from_slice(&k2),
            &Buf::from_slice(&q2),
            &th,
            b,
            t,
            h,
            hd,
        );
        let df1_l0 = ds11_deltaflow_fwd(
            &Buf::from_slice(&q1),
            &qk1,
            &Buf::from_slice(&v1),
            &Buf::from_slice(&a1),
            &Buf::from_slice(&b1),
            None,
            None,
            b,
            t,
            h,
            hd,
        );
        let df2_l0 = ds11_deltaflow_fwd(
            &Buf::from_slice(&q2),
            &qk2,
            &Buf::from_slice(&v2),
            &Buf::from_slice(&a1),
            &Buf::from_slice(&b1),
            None,
            None,
            b,
            t,
            h,
            hd,
        );
        let gf = Buf::from_slice(&[0.25f32, 0.25f32]);
        let df1_l1 = ds11_deltaflow_fwd(
            &Buf::from_slice(&q1),
            &qk1,
            &df1_l0.out,
            &Buf::from_slice(&a1),
            &Buf::from_slice(&b1),
            Some(&df1_l0.s_ckpt),
            Some(&gf),
            b,
            t,
            h,
            hd,
        );
        let df2_l1 = ds11_deltaflow_fwd(
            &Buf::from_slice(&q2),
            &qk2,
            &df2_l0.out,
            &Buf::from_slice(&a1),
            &Buf::from_slice(&b1),
            Some(&df2_l0.s_ckpt),
            Some(&gf),
            b,
            t,
            h,
            hd,
        );
        let leak_df = max_prefix_diff(&df1_l1.out.to_vec(), &df2_l1.out.to_vec());
        assert_eq!(
            leak_df, 0.0,
            "DeltaFlow+StateFlow future leak: {:e}",
            leak_df
        );

        // 2. SynapseCore 1-Step NS Elastic TTT
        let w0 = rng.normal_buf(h * hd * hd, 0.1);
        let (sc1, _) = ds11_synapse_ttt_fwd(
            &Buf::from_slice(&q1),
            &Buf::from_slice(&k1),
            &Buf::from_slice(&v1),
            &Buf::from_slice(&a1),
            &Buf::from_slice(&b1),
            &w0,
            b,
            t,
            h,
            hd,
        );
        let (sc2, _) = ds11_synapse_ttt_fwd(
            &Buf::from_slice(&q2),
            &Buf::from_slice(&k2),
            &Buf::from_slice(&v2),
            &Buf::from_slice(&a1),
            &Buf::from_slice(&b1),
            &w0,
            b,
            t,
            h,
            hd,
        );
        let leak_sc = max_prefix_diff(&sc1.to_vec(), &sc2.to_vec());
        assert_eq!(leak_sc, 0.0, "SynapseCore future leak: {:e}", leak_sc);

        // 3. M_persist Zero-Spill Competitive Persistent Slots
        let k0 = rng.normal_buf(h * DS11_SLOTS * hd, 0.3);
        let v0 = rng.normal_buf(h * DS11_SLOTS * hd, 0.3);
        let ws = Buf::from_slice(&[1.0f32, 1.0f32]);
        let bs = Buf::from_slice(&[0.0f32, 0.0f32]);
        let (mp1, _) = ds11_mpersist_fwd(
            &Buf::from_slice(&q1),
            &Buf::from_slice(&k1),
            &Buf::from_slice(&v1),
            &k0,
            &v0,
            &ws,
            &bs,
            None,
            1.0,
            b,
            t,
            h,
            hd,
        );
        let (mp2, _) = ds11_mpersist_fwd(
            &Buf::from_slice(&q2),
            &Buf::from_slice(&k2),
            &Buf::from_slice(&v2),
            &k0,
            &v0,
            &ws,
            &bs,
            None,
            1.0,
            b,
            t,
            h,
            hd,
        );
        let leak_mp = max_prefix_diff(&mp1.to_vec(), &mp2.to_vec());
        assert_eq!(leak_mp, 0.0, "M_persist future leak: {:e}", leak_mp);

        println!(
            "  [CAUSALITY PASS] DeltaFlow+StateFlow={:.4e} | SynapseCore={:.4e} | M_persist={:.4e}",
            leak_df, leak_sc, leak_mp
        );
    }
}
