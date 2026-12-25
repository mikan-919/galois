//! Safe CUDA FFI wrappers for Galois-01 Epistemic (v2) & Orthogonal RGB (v3) Waterfall-Council Swarm.

use super::buf::Buf;

#[cfg(feature = "cuda")]
extern "C" {
    fn galois_cuda_wf2_extract_card_feats_fwd_f32(
        x_top: *const f32,
        x_mid: *const f32,
        slot_emb: *const f32,
        rec_emb: *const f32,
        out_feats: *mut f32,
        b: i32,
        k: i32,
        l_sh: i32,
        d: i32,
    );
    fn galois_cuda_wf2_extract_card_feats_bwd_f32(
        dout_feats: *const f32,
        dx_top: *mut f32,
        dx_mid: *mut f32,
        dslot_emb_accum: *mut f32,
        drec_emb_out: *mut f32,
        b: i32,
        k: i32,
        l_sh: i32,
        d: i32,
    );
    fn galois_cuda_wf2_tanh_fwd_f32(x: *const f32, y: *mut f32, n: usize);
    fn galois_cuda_wf2_tanh_bwd_f32(y: *const f32, dy: *const f32, dx: *mut f32, n: usize);
    fn galois_cuda_wf2_add_chair_boundary_pos_fwd_f32(
        x_in: *const f32,
        pos_emb16: *const f32,
        y_out: *mut f32,
        b: i32,
        t: i32,
        d: i32,
    );
    fn galois_cuda_wf2_add_chair_boundary_pos_bwd_f32(
        dy: *const f32,
        dpos_emb16_accum: *mut f32,
        b: i32,
        t: i32,
        d: i32,
    );
    fn galois_cuda_wf2_permute_cards_doc_f32(
        src: *const f32,
        dst: *mut f32,
        b: i32,
        stride: i32,
        doc_shift: i32,
        reverse_dir: i32,
    );
    fn galois_cuda_wf2_epistemic_council_fwd_f32(
        chair_qu: *const f32,
        cards_vkq: *const f32,
        cards_gate: *const f32,
        bias4: *const f32,
        mu_stages: *mut f32,
        u_stages: *mut f32,
        act_stages: *mut f32,
        b: i32,
        k: i32,
        t: i32,
        mute: i32,
    );
    fn galois_cuda_wf2_epistemic_council_bwd_f32(
        chair_qu: *const f32,
        cards_vkq: *const f32,
        cards_gate: *const f32,
        bias4: *const f32,
        dmu_stages: *const f32,
        dchair_qu_out: *mut f32,
        dcards_vkq_accum: *mut f32,
        dcards_gate_accum: *mut f32,
        dbias4_accum: *mut f32,
        b: i32,
        k: i32,
        t: i32,
        mute: i32,
        speak_fee_per_bt: f32,
    );
    fn galois_cuda_wf2_gather_stage_mu_fwd_f32(
        mu_stages: *const f32,
        u_stages: *const f32,
        mu_sel_out: *mut f32,
        avg_spk_acc: *mut f64,
        b: i32,
        k: i32,
        t: i32,
        fixed_stage_j: i32,
        early_exit_tau: f32,
    );
    fn galois_cuda_wf2_scatter_stage_mu_bwd_f32(
        dmu_sel: *const f32,
        dmu_stages_acc: *mut f32,
        b: i32,
        k: i32,
        t: i32,
        fixed_stage_j: i32,
        scale: f32,
    );
    fn galois_cuda_wf2_bilinear_spell_fwd_f32(
        ctx_proj: *const f32,
        b_ctx: *const f32,
        ev_proj: *const f32,
        z_out: *mut f32,
        rows: i32,
        d: i32,
    );
    fn galois_cuda_wf2_bilinear_spell_bwd_f32(
        ctx_proj: *const f32,
        b_ctx: *const f32,
        ev_proj: *const f32,
        dz_in: *const f32,
        dctx_accum: *mut f32,
        db_ctx_accum: *mut f32,
        dev_out: *mut f32,
        rows: i32,
        d: i32,
        accum_ctx: i32,
    );
    fn galois_cuda_wf3_orth_council_fwd_f32(
        chair_qu: *const f32,
        cards_vkq: *const f32,
        cards_gate: *const f32,
        bias5: *const f32,
        mu_stages: *mut f32,
        u_stages: *mut f32,
        act_stages: *mut f32,
        b: i32,
        k: i32,
        t: i32,
        mute: i32,
        use_orth: i32,
    );
    fn galois_cuda_wf3_orth_council_bwd_f32(
        chair_qu: *const f32,
        cards_vkq: *const f32,
        cards_gate: *const f32,
        bias5: *const f32,
        dmu_stages: *const f32,
        dchair_qu_out: *mut f32,
        dcards_vkq_accum: *mut f32,
        dcards_gate_accum: *mut f32,
        dbias5_accum: *mut f32,
        b: i32,
        k: i32,
        t: i32,
        mute: i32,
        use_orth: i32,
        speak_fee_per_bt: f32,
    );
    fn galois_cuda_wf3_rgb_embed_conv4_fwd_f32(
        rgb_tokens: *const f32,
        e_rgb: *const f32,
        conv_w: *const f32,
        conv_b: *const f32,
        role_vec: *const f32,
        out: *mut f32,
        n_seq: i32,
        s: i32,
        d: i32,
    );
    fn galois_cuda_wf3_rgb_embed_conv4_bwd_f32(
        rgb_tokens: *const f32,
        e_rgb: *const f32,
        conv_w: *const f32,
        dy: *const f32,
        de_rgb: *mut f32,
        dconv_w: *mut f32,
        dconv_b: *mut f32,
        drole_vec: *mut f32,
        n_seq: i32,
        s: i32,
        d: i32,
    );
    fn galois_cuda_wf3_rgb_autoreg_cond_fwd_f32(
        h_r: *const f32,
        rgb_tgts: *const f32,
        c_r: *const f32,
        c_g: *const f32,
        gamma_gb: *const f32,
        h_g_out: *mut f32,
        h_b_out: *mut f32,
        rows: i32,
        d: i32,
    );
    fn galois_cuda_wf3_rgb_autoreg_cond_bwd_f32(
        h_r: *const f32,
        rgb_tgts: *const f32,
        c_r: *const f32,
        c_g: *const f32,
        gamma_gb: *const f32,
        dh_r_in: *const f32,
        dh_g_in: *const f32,
        dh_b_in: *const f32,
        dh_r_out: *mut f32,
        dc_r_accum: *mut f32,
        dc_g_accum: *mut f32,
        dgamma_gb_accum: *mut f32,
        rows: i32,
        d: i32,
        accum_weights: i32,
    );
    fn galois_cuda_wf_weighted_ce_vocab_f32(
        logits: *const f32,
        targets: *const f32,
        row_weights: *const f32,
        dlogits_out: *mut f32,
        loss_acc_out: *mut f64,
        rows: i32,
        vocab_pad: i32,
        n_classes: i32,
        tgt_stride: i32,
        tgt_offset: i32,
        inv_denom: f32,
        grad_scale: f32,
    );
    fn galois_cuda_wf_per_seq_nll_vocab_f32(
        logits: *const f32,
        targets: *const f32,
        norm_weights: *const f32,
        seq_nll_out: *mut f64,
        b: i32,
        l_tgt: i32,
        vocab_pad: i32,
        n_classes: i32,
    );
}

pub fn wf2_extract_card_feats_fwd(
    x_top: &Buf,
    x_mid: &Buf,
    slot_emb: &Buf,
    rec_emb: &Buf,
    b: usize,
    k: usize,
    l_sh: usize,
    d: usize,
) -> Buf {
    assert_eq!(x_top.len(), b * k * l_sh * d);
    assert_eq!(x_mid.len(), b * k * l_sh * d);
    assert_eq!(slot_emb.len(), 8 * d);
    assert_eq!(rec_emb.len(), k * d);
    let mut out = Buf::uninit(b * k * 8 * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_extract_card_feats_fwd_f32(
            x_top.as_ptr(),
            x_mid.as_ptr(),
            slot_emb.as_ptr(),
            rec_emb.as_ptr(),
            out.as_mut_ptr(),
            b as i32,
            k as i32,
            l_sh as i32,
            d as i32,
        );
    }
    out
}

pub fn wf2_extract_card_feats_bwd(
    dout_feats: &Buf,
    dslot_emb_accum: &mut Buf,
    b: usize,
    k: usize,
    l_sh: usize,
    d: usize,
) -> (Buf, Buf, Buf) {
    assert_eq!(dout_feats.len(), b * k * 8 * d);
    assert_eq!(dslot_emb_accum.len(), 8 * d);
    let mut dx_top = Buf::uninit(b * k * l_sh * d);
    let mut dx_mid = Buf::uninit(b * k * l_sh * d);
    let mut drec_emb = Buf::zeros(k * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_extract_card_feats_bwd_f32(
            dout_feats.as_ptr(),
            dx_top.as_mut_ptr(),
            dx_mid.as_mut_ptr(),
            dslot_emb_accum.as_mut_ptr(),
            drec_emb.as_mut_ptr(),
            b as i32,
            k as i32,
            l_sh as i32,
            d as i32,
        );
    }
    (dx_top, dx_mid, drec_emb)
}

pub fn wf2_tanh_fwd(x: &Buf) -> Buf {
    let mut y = Buf::uninit(x.len());
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_tanh_fwd_f32(x.as_ptr(), y.as_mut_ptr(), x.len());
    }
    y
}

pub fn wf2_tanh_bwd(y: &Buf, dy: &Buf) -> Buf {
    assert_eq!(y.len(), dy.len());
    let mut dx = Buf::uninit(y.len());
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_tanh_bwd_f32(y.as_ptr(), dy.as_ptr(), dx.as_mut_ptr(), y.len());
    }
    dx
}

pub fn wf2_add_chair_boundary_pos_fwd(
    x_in: &Buf,
    pos_emb16: &Buf,
    b: usize,
    t: usize,
    d: usize,
) -> Buf {
    assert_eq!(x_in.len(), b * t * d);
    assert_eq!(pos_emb16.len(), 16 * d);
    let mut y = Buf::uninit(b * t * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_add_chair_boundary_pos_fwd_f32(
            x_in.as_ptr(),
            pos_emb16.as_ptr(),
            y.as_mut_ptr(),
            b as i32,
            t as i32,
            d as i32,
        );
    }
    y
}

pub fn wf2_add_chair_boundary_pos_bwd(
    dy: &Buf,
    dpos_emb16_accum: &mut Buf,
    b: usize,
    t: usize,
    d: usize,
) {
    assert_eq!(dy.len(), b * t * d);
    assert_eq!(dpos_emb16_accum.len(), 16 * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_add_chair_boundary_pos_bwd_f32(
            dy.as_ptr(),
            dpos_emb16_accum.as_mut_ptr(),
            b as i32,
            t as i32,
            d as i32,
        );
    }
}

pub fn wf2_permute_cards_doc(src: &Buf, b: usize, doc_shift: usize, reverse_dir: bool) -> Buf {
    assert_eq!(src.len() % b, 0);
    let stride = src.len() / b;
    let mut dst = Buf::uninit(src.len());
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_permute_cards_doc_f32(
            src.as_ptr(),
            dst.as_mut_ptr(),
            b as i32,
            stride as i32,
            doc_shift as i32,
            i32::from(reverse_dir),
        );
    }
    dst
}

pub fn wf2_epistemic_council_fwd(
    chair_qu: &Buf,
    cards_vkq: &Buf,
    cards_gate: &Buf,
    bias4: &Buf,
    b: usize,
    k: usize,
    t: usize,
    mute: bool,
) -> (Buf, Buf, Buf) {
    assert_eq!(chair_qu.len(), b * t * 65);
    assert_eq!(cards_vkq.len(), b * k * 8 * 192);
    assert_eq!(cards_gate.len(), b * k * 8 * 3);
    assert_eq!(bias4.len(), 4);
    let rows = b * k * t;
    let mut mu_stages = Buf::uninit(rows * 64);
    let mut u_stages = Buf::uninit(rows);
    let mut act_stages = Buf::uninit(rows);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_epistemic_council_fwd_f32(
            chair_qu.as_ptr(),
            cards_vkq.as_ptr(),
            cards_gate.as_ptr(),
            bias4.as_ptr(),
            mu_stages.as_mut_ptr(),
            u_stages.as_mut_ptr(),
            act_stages.as_mut_ptr(),
            b as i32,
            k as i32,
            t as i32,
            i32::from(mute),
        );
    }
    (mu_stages, u_stages, act_stages)
}

#[allow(clippy::too_many_arguments)]
pub fn wf2_epistemic_council_bwd(
    chair_qu: &Buf,
    cards_vkq: &Buf,
    cards_gate: &Buf,
    bias4: &Buf,
    dmu_stages: &Buf,
    dcards_vkq_accum: &mut Buf,
    dcards_gate_accum: &mut Buf,
    dbias4_accum: &mut Buf,
    b: usize,
    k: usize,
    t: usize,
    mute: bool,
    speak_fee_per_bt: f32,
) -> Buf {
    assert_eq!(chair_qu.len(), b * t * 65);
    assert_eq!(cards_vkq.len(), b * k * 8 * 192);
    assert_eq!(cards_gate.len(), b * k * 8 * 3);
    assert_eq!(dmu_stages.len(), b * k * t * 64);
    let mut dchair_qu = Buf::uninit(b * t * 65);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_epistemic_council_bwd_f32(
            chair_qu.as_ptr(),
            cards_vkq.as_ptr(),
            cards_gate.as_ptr(),
            bias4.as_ptr(),
            dmu_stages.as_ptr(),
            dchair_qu.as_mut_ptr(),
            dcards_vkq_accum.as_mut_ptr(),
            dcards_gate_accum.as_mut_ptr(),
            dbias4_accum.as_mut_ptr(),
            b as i32,
            k as i32,
            t as i32,
            i32::from(mute),
            speak_fee_per_bt,
        );
    }
    dchair_qu
}

pub fn wf2_gather_stage_mu_fwd(
    mu_stages: &Buf,
    u_stages: &Buf,
    b: usize,
    k: usize,
    t: usize,
    fixed_stage_j: usize,
    early_exit_tau: f32,
) -> (Buf, f64) {
    assert_eq!(mu_stages.len(), b * k * t * 64);
    assert_eq!(u_stages.len(), b * k * t);
    let mut mu_sel = Buf::uninit(b * t * 64);
    let mut spk_dev = Buf::zeros(2);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_gather_stage_mu_fwd_f32(
            mu_stages.as_ptr(),
            u_stages.as_ptr(),
            mu_sel.as_mut_ptr(),
            spk_dev.as_mut_ptr() as *mut f64,
            b as i32,
            k as i32,
            t as i32,
            fixed_stage_j as i32,
            early_exit_tau,
        );
    }
    let avg_spk = super::ops_waterfall_primitives::swarm_unpack_losses_f64(&spk_dev, 1)[0];
    (mu_sel, avg_spk)
}

pub fn wf2_scatter_stage_mu_bwd(
    dmu_sel: &Buf,
    dmu_stages_acc: &mut Buf,
    b: usize,
    k: usize,
    t: usize,
    fixed_stage_j: usize,
    scale: f32,
) {
    assert_eq!(dmu_sel.len(), b * t * 64);
    assert_eq!(dmu_stages_acc.len(), b * k * t * 64);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_scatter_stage_mu_bwd_f32(
            dmu_sel.as_ptr(),
            dmu_stages_acc.as_mut_ptr(),
            b as i32,
            k as i32,
            t as i32,
            fixed_stage_j as i32,
            scale,
        );
    }
}

pub fn wf2_bilinear_spell_fwd(
    ctx_proj: &Buf,
    b_ctx: &Buf,
    ev_proj: &Buf,
    rows: usize,
    d: usize,
) -> Buf {
    assert_eq!(ctx_proj.len(), rows * d);
    assert_eq!(b_ctx.len(), d);
    assert_eq!(ev_proj.len(), rows * d);
    let mut z = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_bilinear_spell_fwd_f32(
            ctx_proj.as_ptr(),
            b_ctx.as_ptr(),
            ev_proj.as_ptr(),
            z.as_mut_ptr(),
            rows as i32,
            d as i32,
        );
    }
    z
}

pub fn wf2_bilinear_spell_bwd(
    ctx_proj: &Buf,
    b_ctx: &Buf,
    ev_proj: &Buf,
    dz_in: &Buf,
    dctx_accum: &mut Buf,
    db_ctx_accum: &mut Buf,
    rows: usize,
    d: usize,
    accum_ctx: bool,
) -> Buf {
    assert_eq!(ctx_proj.len(), rows * d);
    assert_eq!(b_ctx.len(), d);
    assert_eq!(ev_proj.len(), rows * d);
    assert_eq!(dz_in.len(), rows * d);
    let mut dev = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf2_bilinear_spell_bwd_f32(
            ctx_proj.as_ptr(),
            b_ctx.as_ptr(),
            ev_proj.as_ptr(),
            dz_in.as_ptr(),
            dctx_accum.as_mut_ptr(),
            db_ctx_accum.as_mut_ptr(),
            dev.as_mut_ptr(),
            rows as i32,
            d as i32,
            i32::from(accum_ctx),
        );
    }
    dev
}

#[allow(clippy::too_many_arguments)]
pub fn wf3_orth_council_fwd(
    chair_qu: &Buf,
    cards_vkq: &Buf,
    cards_gate: &Buf,
    bias5: &Buf,
    b: usize,
    k: usize,
    t: usize,
    mute: bool,
    use_orth: bool,
) -> (Buf, Buf, Buf) {
    assert_eq!(chair_qu.len(), b * t * 65);
    assert_eq!(cards_vkq.len(), b * k * 8 * 192);
    assert_eq!(cards_gate.len(), b * k * 8 * 3);
    assert_eq!(bias5.len(), 5);
    let rows = b * k * t;
    let mut mu_stages = Buf::uninit(rows * 64);
    let mut u_stages = Buf::uninit(rows);
    let mut act_stages = Buf::uninit(rows);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf3_orth_council_fwd_f32(
            chair_qu.as_ptr(),
            cards_vkq.as_ptr(),
            cards_gate.as_ptr(),
            bias5.as_ptr(),
            mu_stages.as_mut_ptr(),
            u_stages.as_mut_ptr(),
            act_stages.as_mut_ptr(),
            b as i32,
            k as i32,
            t as i32,
            i32::from(mute),
            i32::from(use_orth),
        );
    }
    (mu_stages, u_stages, act_stages)
}

#[allow(clippy::too_many_arguments)]
pub fn wf3_orth_council_bwd(
    chair_qu: &Buf,
    cards_vkq: &Buf,
    cards_gate: &Buf,
    bias5: &Buf,
    dmu_stages: &Buf,
    dcards_vkq_accum: &mut Buf,
    dcards_gate_accum: &mut Buf,
    dbias5_accum: &mut Buf,
    b: usize,
    k: usize,
    t: usize,
    mute: bool,
    use_orth: bool,
    speak_fee_per_bt: f32,
) -> Buf {
    assert_eq!(chair_qu.len(), b * t * 65);
    assert_eq!(cards_vkq.len(), b * k * 8 * 192);
    assert_eq!(cards_gate.len(), b * k * 8 * 3);
    assert_eq!(bias5.len(), 5);
    assert_eq!(dbias5_accum.len(), 5);
    assert_eq!(dmu_stages.len(), b * k * t * 64);
    let mut dchair_qu = Buf::uninit(b * t * 65);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf3_orth_council_bwd_f32(
            chair_qu.as_ptr(),
            cards_vkq.as_ptr(),
            cards_gate.as_ptr(),
            bias5.as_ptr(),
            dmu_stages.as_ptr(),
            dchair_qu.as_mut_ptr(),
            dcards_vkq_accum.as_mut_ptr(),
            dcards_gate_accum.as_mut_ptr(),
            dbias5_accum.as_mut_ptr(),
            b as i32,
            k as i32,
            t as i32,
            i32::from(mute),
            i32::from(use_orth),
            speak_fee_per_bt,
        );
    }
    dchair_qu
}

#[allow(clippy::too_many_arguments)]
pub fn wf3_rgb_embed_conv4_fwd(
    rgb_tokens_dev: &Buf,
    e_rgb: &Buf,
    conv_w: &Buf,
    conv_b: &Buf,
    role_vec: &Buf,
    n_seq: usize,
    s: usize,
    d: usize,
) -> Buf {
    assert_eq!(rgb_tokens_dev.len(), n_seq * s * 3);
    assert_eq!(e_rgb.len(), 3 * 256 * d);
    assert_eq!(conv_w.len(), 4 * d);
    assert_eq!(conv_b.len(), d);
    assert_eq!(role_vec.len(), d);
    let mut out = Buf::uninit(n_seq * s * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf3_rgb_embed_conv4_fwd_f32(
            rgb_tokens_dev.as_ptr(),
            e_rgb.as_ptr(),
            conv_w.as_ptr(),
            conv_b.as_ptr(),
            role_vec.as_ptr(),
            out.as_mut_ptr(),
            n_seq as i32,
            s as i32,
            d as i32,
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn wf3_rgb_embed_conv4_bwd(
    rgb_tokens_dev: &Buf,
    e_rgb: &Buf,
    conv_w: &Buf,
    dy: &Buf,
    de_rgb: &mut Buf,
    dconv_w: &mut Buf,
    dconv_b: &mut Buf,
    drole_vec: &mut Buf,
    n_seq: usize,
    s: usize,
    d: usize,
) {
    assert_eq!(rgb_tokens_dev.len(), n_seq * s * 3);
    assert_eq!(e_rgb.len(), 3 * 256 * d);
    assert_eq!(conv_w.len(), 4 * d);
    assert_eq!(dy.len(), n_seq * s * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf3_rgb_embed_conv4_bwd_f32(
            rgb_tokens_dev.as_ptr(),
            e_rgb.as_ptr(),
            conv_w.as_ptr(),
            dy.as_ptr(),
            de_rgb.as_mut_ptr(),
            dconv_w.as_mut_ptr(),
            dconv_b.as_mut_ptr(),
            drole_vec.as_mut_ptr(),
            n_seq as i32,
            s as i32,
            d as i32,
        );
    }
}

pub fn wf3_rgb_autoreg_cond_fwd(
    h_r: &Buf,
    rgb_tgts_dev: &Buf,
    c_r: &Buf,
    c_g: &Buf,
    gamma_gb: &Buf,
    rows: usize,
    d: usize,
) -> (Buf, Buf) {
    assert_eq!(h_r.len(), rows * d);
    assert_eq!(rgb_tgts_dev.len(), rows * 3);
    assert_eq!(c_r.len(), 256 * d);
    assert_eq!(c_g.len(), 256 * d);
    assert_eq!(gamma_gb.len(), 2 * d);
    let mut h_g = Buf::uninit(rows * d);
    let mut h_b = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf3_rgb_autoreg_cond_fwd_f32(
            h_r.as_ptr(),
            rgb_tgts_dev.as_ptr(),
            c_r.as_ptr(),
            c_g.as_ptr(),
            gamma_gb.as_ptr(),
            h_g.as_mut_ptr(),
            h_b.as_mut_ptr(),
            rows as i32,
            d as i32,
        );
    }
    (h_g, h_b)
}

#[allow(clippy::too_many_arguments)]
pub fn wf3_rgb_autoreg_cond_bwd(
    h_r: &Buf,
    rgb_tgts_dev: &Buf,
    c_r: &Buf,
    c_g: &Buf,
    gamma_gb: &Buf,
    dh_r_in: &Buf,
    dh_g_in: &Buf,
    dh_b_in: &Buf,
    dc_r_accum: &mut Buf,
    dc_g_accum: &mut Buf,
    dgamma_gb_accum: &mut Buf,
    rows: usize,
    d: usize,
    accum_weights: bool,
) -> Buf {
    assert_eq!(h_r.len(), rows * d);
    assert_eq!(rgb_tgts_dev.len(), rows * 3);
    assert_eq!(dh_r_in.len(), rows * d);
    assert_eq!(dh_g_in.len(), rows * d);
    assert_eq!(dh_b_in.len(), rows * d);
    let mut dh_r_out = Buf::uninit(rows * d);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf3_rgb_autoreg_cond_bwd_f32(
            h_r.as_ptr(),
            rgb_tgts_dev.as_ptr(),
            c_r.as_ptr(),
            c_g.as_ptr(),
            gamma_gb.as_ptr(),
            dh_r_in.as_ptr(),
            dh_g_in.as_ptr(),
            dh_b_in.as_ptr(),
            dh_r_out.as_mut_ptr(),
            dc_r_accum.as_mut_ptr(),
            dc_g_accum.as_mut_ptr(),
            dgamma_gb_accum.as_mut_ptr(),
            rows as i32,
            d as i32,
            i32::from(accum_weights),
        );
    }
    dh_r_out
}

#[allow(clippy::too_many_arguments)]
pub fn wf_weighted_ce_vocab_dev(
    logits: &Buf,
    targets_dev: &Buf,
    row_weights_opt: Option<&Buf>,
    loss_acc_opt: Option<(&mut Buf, usize)>,
    rows: usize,
    vocab_pad: usize,
    n_classes: usize,
    tgt_stride: usize,
    tgt_offset: usize,
    inv_denom: f32,
    grad_scale: f32,
    need_dlogits: bool,
) -> Option<Buf> {
    assert_eq!(logits.len(), rows * vocab_pad);
    assert!(targets_dev.len() >= rows * tgt_stride);
    if let Some(rw) = row_weights_opt {
        assert!(rw.len() >= rows * tgt_stride);
    }
    let mut dlog_opt = if need_dlogits {
        Some(Buf::uninit(rows * vocab_pad))
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    unsafe {
        let rw_ptr = row_weights_opt
            .map(|b| b.as_ptr())
            .unwrap_or(std::ptr::null());
        let d_ptr = dlog_opt
            .as_mut()
            .map(|b| b.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let l_ptr = match loss_acc_opt {
            Some((lbuf, slot)) => lbuf.as_mut_ptr().add(slot * 2) as *mut f64,
            None => std::ptr::null_mut(),
        };
        galois_cuda_wf_weighted_ce_vocab_f32(
            logits.as_ptr(),
            targets_dev.as_ptr(),
            rw_ptr,
            d_ptr,
            l_ptr,
            rows as i32,
            vocab_pad as i32,
            n_classes as i32,
            tgt_stride as i32,
            tgt_offset as i32,
            inv_denom,
            grad_scale,
        );
    }
    dlog_opt
}

pub fn wf_per_seq_nll_vocab(
    logits: &Buf,
    targets_dev: &Buf,
    norm_weights_dev: &Buf,
    b: usize,
    l_tgt: usize,
    vocab_pad: usize,
    n_classes: usize,
) -> Vec<f64> {
    let rows = b * l_tgt;
    assert_eq!(logits.len(), rows * vocab_pad);
    assert_eq!(targets_dev.len(), rows);
    assert_eq!(norm_weights_dev.len(), rows);
    let mut acc_dev = Buf::zeros(b * 2); // `b` x f64
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf_per_seq_nll_vocab_f32(
            logits.as_ptr(),
            targets_dev.as_ptr(),
            norm_weights_dev.as_ptr(),
            acc_dev.as_mut_ptr() as *mut f64,
            b as i32,
            l_tgt as i32,
            vocab_pad as i32,
            n_classes as i32,
        );
    }
    super::ops_waterfall_primitives::swarm_unpack_losses_f64(&acc_dev, b)
}

#[cfg(feature = "cuda")]
extern "C" {
    fn galois_cuda_wf_l2_anchor_pull_f32(w: *mut f32, w_ref: *const f32, alpha: f32, n: i32);
}

/// Decoupled L2 trust-region pull toward frozen reference weights: `w[i] += alpha * (w_ref[i] - w[i])`.
pub fn wf_l2_anchor_pull(w: &mut Buf, w_ref: &Buf, alpha: f32) {
    assert_eq!(w.len(), w_ref.len());
    if alpha <= 0.0 || w.len() == 0 {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf_l2_anchor_pull_f32(w.as_mut_ptr(), w_ref.as_ptr(), alpha, w.len() as i32);
    }
}

#[cfg(feature = "cuda")]
extern "C" {
    fn galois_cuda_wf3_pack_copy_keys_fwd_f32(
        k_cur: *const f32,
        k_prev: *const f32,
        prem_rgb: *const f32,
        byte_keys_out: *mut f32,
        valid_bytes_out: *mut f32,
        n_seq: i32,
        s_sh: i32,
    );
    fn galois_cuda_wf3_pack_copy_keys_bwd_f32(
        byte_keys: *const f32,
        dbyte_keys: *const f32,
        dk_cur_out: *mut f32,
        dk_prev_out: *mut f32,
        n_seq: i32,
        s_sh: i32,
    );
    fn galois_cuda_wf3_ptr_gen_ce_bwd_f32(
        logits: *const f32,
        rgb_targets: *const f32,
        rgb_weights: *const f32,
        q_raw: *const f32,
        gate_logits: *const f32,
        scale_q_c: *const f32,
        bias_q_c: *const f32,
        b_gate_all: *const f32,
        seat_bias: *const f32,
        byte_keys: *const f32,
        valid_bytes: *const f32,
        loss_acc_out: *mut f64,
        dlogits_out: *mut f32,
        dq_raw_out: *mut f32,
        dgate_logits_out: *mut f32,
        dscale_q_c_accum: *mut f32,
        dbias_q_c_accum: *mut f32,
        db_gate_all_accum: *mut f32,
        dseat_bias_accum: *mut f32,
        dbyte_keys_accum: *mut f32,
        b: i32,
        k: i32,
        s_tgt: i32,
        l_sh: i32,
        active_k: i32,
        vocab_pad: i32,
        c_chan: i32,
        inv_denom: f32,
        grad_scale: f32,
        aux_lambda: f32,
        mute: i32,
    );
    fn galois_cuda_wf3_ptr_gen_logprobs_f32(
        logits: *const f32,
        q_raw: *const f32,
        gate_logits: *const f32,
        scale_q_c: *const f32,
        bias_q_c: *const f32,
        b_gate_all: *const f32,
        seat_bias: *const f32,
        byte_keys: *const f32,
        valid_bytes: *const f32,
        logprobs_out: *mut f32,
        b: i32,
        beam_width: i32,
        k: i32,
        l_sh: i32,
        active_k: i32,
        vocab_pad: i32,
        c_chan: i32,
        mute: i32,
    );
}

pub fn wf3_pack_copy_keys_fwd(
    k_cur: &Buf,
    k_prev: &Buf,
    prem_rgb: &Buf,
    n_seq: usize,
    s_sh: usize,
) -> (Buf, Buf) {
    let l_sh = s_sh * 3;
    assert_eq!(k_cur.len(), n_seq * s_sh * 72);
    assert_eq!(k_prev.len(), n_seq * s_sh * 24);
    assert_eq!(prem_rgb.len(), n_seq * l_sh);
    let mut byte_keys = Buf::uninit(n_seq * l_sh * 24);
    let mut valid_bytes = Buf::uninit(n_seq * l_sh);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf3_pack_copy_keys_fwd_f32(
            k_cur.as_ptr(),
            k_prev.as_ptr(),
            prem_rgb.as_ptr(),
            byte_keys.as_mut_ptr(),
            valid_bytes.as_mut_ptr(),
            n_seq as i32,
            s_sh as i32,
        );
    }
    (byte_keys, valid_bytes)
}

pub fn wf3_pack_copy_keys_bwd(
    byte_keys: &Buf,
    dbyte_keys: &Buf,
    n_seq: usize,
    s_sh: usize,
) -> (Buf, Buf) {
    let l_sh = s_sh * 3;
    assert_eq!(byte_keys.len(), n_seq * l_sh * 24);
    assert_eq!(dbyte_keys.len(), n_seq * l_sh * 24);
    let mut dk_cur = Buf::uninit(n_seq * s_sh * 72);
    let mut dk_prev = Buf::uninit(n_seq * s_sh * 24);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf3_pack_copy_keys_bwd_f32(
            byte_keys.as_ptr(),
            dbyte_keys.as_ptr(),
            dk_cur.as_mut_ptr(),
            dk_prev.as_mut_ptr(),
            n_seq as i32,
            s_sh as i32,
        );
    }
    (dk_cur, dk_prev)
}

#[allow(clippy::too_many_arguments)]
pub fn wf3_ptr_gen_ce_bwd(
    logits: &Buf,
    rgb_targets: &Buf,
    rgb_weights_opt: Option<&Buf>,
    q_raw: &Buf,
    gate_logits: &Buf,
    scale_q_all: &Buf,
    bias_q_all: &Buf,
    b_gate_all: &Buf,
    seat_bias: &Buf,
    byte_keys: &Buf,
    valid_bytes: &Buf,
    loss_acc_opt: Option<(&mut Buf, usize)>,
    mut dscale_q_all_opt: Option<&mut Buf>,
    mut dbias_q_all_opt: Option<&mut Buf>,
    mut db_gate_all_opt: Option<&mut Buf>,
    mut dseat_bias_opt: Option<&mut Buf>,
    mut dbyte_keys_opt: Option<&mut Buf>,
    b: usize,
    k: usize,
    s_tgt: usize,
    l_sh: usize,
    active_k: usize,
    vocab_pad: usize,
    c_chan: usize,
    inv_denom: f32,
    grad_scale: f32,
    aux_lambda: f32,
    mute: bool,
    need_grad: bool,
) -> Option<(Buf, Buf, Buf)> {
    let rows_pix = b * s_tgt;
    assert_eq!(logits.len(), rows_pix * vocab_pad);
    assert_eq!(rgb_targets.len(), rows_pix * 3);
    assert_eq!(q_raw.len(), rows_pix * 24);
    assert_eq!(gate_logits.len(), rows_pix);
    assert_eq!(scale_q_all.len(), 72);
    assert_eq!(bias_q_all.len(), 72);
    assert_eq!(b_gate_all.len(), 3);
    assert_eq!(seat_bias.len(), 8);
    if !mute {
        assert_eq!(byte_keys.len(), b * k * l_sh * 24);
        assert_eq!(valid_bytes.len(), b * k * l_sh);
    }

    let mut grads_opt = if need_grad {
        Some((
            Buf::uninit(rows_pix * vocab_pad),
            Buf::uninit(rows_pix * 24),
            Buf::uninit(rows_pix),
        ))
    } else {
        None
    };

    #[cfg(feature = "cuda")]
    unsafe {
        let rw_ptr = rgb_weights_opt
            .map(|r| r.as_ptr())
            .unwrap_or(std::ptr::null());
        let l_ptr = match loss_acc_opt {
            Some((lbuf, slot)) => lbuf.as_mut_ptr().add(slot * 2) as *mut f64,
            None => std::ptr::null_mut(),
        };
        let (dl_ptr, dq_ptr, dg_ptr) = match grads_opt.as_mut() {
            Some((dl, dq, dg)) => (dl.as_mut_ptr(), dq.as_mut_ptr(), dg.as_mut_ptr()),
            None => (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ),
        };
        let dsc_ptr = dscale_q_all_opt
            .as_mut()
            .map(|x| x.as_mut_ptr().add(c_chan * 24))
            .unwrap_or(std::ptr::null_mut());
        let dbq_ptr = dbias_q_all_opt
            .as_mut()
            .map(|x| x.as_mut_ptr().add(c_chan * 24))
            .unwrap_or(std::ptr::null_mut());
        let dbg_ptr = db_gate_all_opt
            .as_mut()
            .map(|x| x.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let dsb_ptr = dseat_bias_opt
            .as_mut()
            .map(|x| x.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());
        let dbk_ptr = dbyte_keys_opt
            .as_mut()
            .map(|x| x.as_mut_ptr())
            .unwrap_or(std::ptr::null_mut());

        galois_cuda_wf3_ptr_gen_ce_bwd_f32(
            logits.as_ptr(),
            rgb_targets.as_ptr(),
            rw_ptr,
            q_raw.as_ptr(),
            gate_logits.as_ptr(),
            scale_q_all.as_ptr().add(c_chan * 24),
            bias_q_all.as_ptr().add(c_chan * 24),
            b_gate_all.as_ptr(),
            seat_bias.as_ptr(),
            if mute {
                std::ptr::null()
            } else {
                byte_keys.as_ptr()
            },
            if mute {
                std::ptr::null()
            } else {
                valid_bytes.as_ptr()
            },
            l_ptr,
            dl_ptr,
            dq_ptr,
            dg_ptr,
            dsc_ptr,
            dbq_ptr,
            dbg_ptr,
            dsb_ptr,
            dbk_ptr,
            b as i32,
            k as i32,
            s_tgt as i32,
            l_sh as i32,
            active_k as i32,
            vocab_pad as i32,
            c_chan as i32,
            inv_denom,
            grad_scale,
            aux_lambda,
            i32::from(mute),
        );
    }
    grads_opt
}

#[allow(clippy::too_many_arguments)]
pub fn wf3_ptr_gen_logprobs(
    logits: &Buf,
    q_raw: &Buf,
    gate_logits: &Buf,
    scale_q_all: &Buf,
    bias_q_all: &Buf,
    b_gate_all: &Buf,
    seat_bias: &Buf,
    byte_keys: &Buf,
    valid_bytes: &Buf,
    b: usize,
    beam_width: usize,
    k: usize,
    l_sh: usize,
    active_k: usize,
    vocab_pad: usize,
    c_chan: usize,
    mute: bool,
) -> Buf {
    let n_rows = b * beam_width;
    assert_eq!(logits.len(), n_rows * vocab_pad);
    assert_eq!(q_raw.len(), n_rows * 24);
    assert_eq!(gate_logits.len(), n_rows);
    let mut out = Buf::uninit(n_rows * 256);
    #[cfg(feature = "cuda")]
    unsafe {
        galois_cuda_wf3_ptr_gen_logprobs_f32(
            logits.as_ptr(),
            q_raw.as_ptr(),
            gate_logits.as_ptr(),
            scale_q_all.as_ptr().add(c_chan * 24),
            bias_q_all.as_ptr().add(c_chan * 24),
            b_gate_all.as_ptr(),
            seat_bias.as_ptr(),
            if mute {
                std::ptr::null()
            } else {
                byte_keys.as_ptr()
            },
            if mute {
                std::ptr::null()
            } else {
                valid_bytes.as_ptr()
            },
            out.as_mut_ptr(),
            b as i32,
            beam_width as i32,
            k as i32,
            l_sh as i32,
            active_k as i32,
            vocab_pad as i32,
            c_chan as i32,
            i32::from(mute),
        );
    }
    out
}

#[cfg(feature = "cuda")]
extern "C" {
    fn galois_cuda_wf_speak_fee_loss_f32(
        act_in: *const f32,
        loss_acc_out: *mut f64,
        b: i32,
        k: i32,
        t: i32,
        t_eval_start: i32,
        speak_fee_per_bt: f32,
    );
}

pub fn wf_speak_fee_loss_accum(
    act_in: &Buf,
    stats_dev: &mut Buf,
    b: usize,
    k: usize,
    t: usize,
    t_eval_start: usize,
    speak_fee_per_bt: f32,
) {
    assert_eq!(act_in.len(), b * k * t);
    assert!(stats_dev.len() >= 2);
    if speak_fee_per_bt == 0.0 {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let st_ptr = stats_dev.as_mut_ptr() as *mut f64;
        galois_cuda_wf_speak_fee_loss_f32(
            act_in.as_ptr(),
            st_ptr,
            b as i32,
            k as i32,
            t as i32,
            t_eval_start as i32,
            speak_fee_per_bt,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = t_eval_start;
    }
}
