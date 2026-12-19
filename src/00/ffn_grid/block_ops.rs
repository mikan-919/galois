use super::*;

impl FfnGridTrainer {
    #[inline]
    fn apply_ks_fwd(
        k_in: &Buf,
        q_in: &Buf,
        sl: &Buf,
        use_k_prev: bool,
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Buf {
        let src = if use_k_prev { k_in } else { q_in };
        backend::mes_key_shift_fwd(k_in, src, sl, batch, seq_len, n_heads, head_dim)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn apply_ks_bwd(
        k_in: &Buf,
        q_in: &Buf,
        sl: &Buf,
        dk_out: &Buf,
        dk_in_acc: &mut Buf,
        dq_in_acc: &mut Buf,
        use_k_prev: bool,
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Buf {
        if use_k_prev {
            let mut dk_prev = Buf::zeros(k_in.len());
            let dsl = backend::mes_key_shift_bwd(
                k_in,
                k_in,
                sl,
                dk_out,
                dk_in_acc,
                &mut dk_prev,
                batch,
                seq_len,
                n_heads,
                head_dim,
            );
            *dk_in_acc = backend::axpy(dk_in_acc, &dk_prev, 1.0);
            dsl
        } else {
            backend::mes_key_shift_bwd(
                k_in, q_in, sl, dk_out, dk_in_acc, dq_in_acc, batch, seq_len, n_heads, head_dim,
            )
        }
    }

    #[inline]
    fn apply_pos_fwd(
        mode: PosMode,
        q: &mut Buf,
        k: &mut Buf,
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) {
        match mode {
            PosMode::StandardRoPE => {
                backend::rope_qk_inplace_batched(
                    q, k, batch, seq_len, n_heads, head_dim, 0, 10000.0,
                );
            }
            PosMode::NoPE => {}
            PosMode::YaRN {
                scale,
                orig_max_pos,
            } => {
                backend::rope_qk_yarn_inplace_batched(
                    q,
                    k,
                    batch,
                    seq_len,
                    n_heads,
                    head_dim,
                    0,
                    10000.0,
                    scale,
                    orig_max_pos,
                );
            }
        }
    }

    #[inline]
    fn apply_pos_bwd(
        mode: PosMode,
        dq: &mut Buf,
        dk: &mut Buf,
        batch: usize,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) {
        match mode {
            PosMode::StandardRoPE => {
                backend::rope_qk_backward_inplace_batched(
                    dq, dk, batch, seq_len, n_heads, head_dim, 0, 10000.0,
                );
            }
            PosMode::NoPE => {}
            PosMode::YaRN {
                scale,
                orig_max_pos,
            } => {
                backend::rope_qk_yarn_backward_inplace_batched(
                    dq,
                    dk,
                    batch,
                    seq_len,
                    n_heads,
                    head_dim,
                    0,
                    10000.0,
                    scale,
                    orig_max_pos,
                );
            }
        }
    }

    pub(super) fn forward_block(
        b: &mut GridBlock,
        moe_bank: Option<&MoeBank>,
        engram_raw: Option<&Buf>,
        x: &Buf,
        batch: usize,
        seq_len: usize,
        v_first: Option<&Buf>,
        update_bias: bool,
        stateful_bank: Option<(
            &mut Buf,
            &mut Buf,
            &mut Buf,
            &mut Buf,
            &mut Buf,
            &[i32],
            usize,
        )>,
    ) -> (Buf, GridTape, Buf) {
        Self::forward_block_ex(
            b,
            moe_bank,
            engram_raw,
            x,
            batch,
            seq_len,
            v_first,
            update_bias,
            stateful_bank,
            MesLoopFwdOpt::Standard,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_block_ex(
        b: &mut GridBlock,
        moe_bank: Option<&MoeBank>,
        engram_raw: Option<&Buf>,
        x: &Buf,
        batch: usize,
        seq_len: usize,
        v_first: Option<&Buf>,
        update_bias: bool,
        stateful_bank: Option<(
            &mut Buf,
            &mut Buf,
            &mut Buf,
            &mut Buf,
            &mut Buf,
            &[i32],
            usize,
        )>,
        mes_opt: MesLoopFwdOpt<'_>,
    ) -> (Buf, GridTape, Buf) {
        let rows = batch * seq_len;
        let d = b.dim;
        let tp_qkv = tprof_mark();
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, d);
        let v_raw_ret = if v_first.is_none() {
            let mut vr = Buf::uninit(v_raw.len());
            vr.copy_range_from(0, &v_raw, 0, v_raw.len());
            vr
        } else {
            Buf::zeros(1)
        };

        let v_eff = if let Some(v1) = v_first {
            let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, rows, d);
            backend::axpy(&v_raw, &diff, 1.0)
        } else {
            let mut vc = Buf::uninit(v_raw.len());
            vc.copy_range_from(0, &v_raw, 0, v_raw.len());
            vc
        };

        let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let mut k_rot = backend::rmsnorm(&k_raw, &b.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
        let (q_nope_opt, k_nope_opt) = if b.attn_kind == AttnKind::KvMergeDsca {
            let mut qn = Buf::uninit(q_rot.len());
            qn.copy_range_from(0, &q_rot, 0, q_rot.len());
            let mut kn = Buf::uninit(k_rot.len());
            kn.copy_range_from(0, &k_rot, 0, k_rot.len());
            (Some(qn), Some(kn))
        } else {
            (None, None)
        };
        let unb_chunk_sz = b.swa_window.clamp(32, 256);
        let kvmerge_unb_pre = if b.attn_kind == AttnKind::KvMergeUnb && !b.swa_only {
            if let Some((sbk, sbv, sbs, sbp, sact, rst, bcap)) = stateful_bank {
                Some(backend::kvmerge_unb_stateful_fwd(
                    &q_rot,
                    &k_rot,
                    &v_eff,
                    sbk,
                    sbv,
                    sbs,
                    sbp,
                    sact,
                    rst,
                    batch,
                    seq_len,
                    b.n_heads,
                    b.head_dim,
                    unb_chunk_sz,
                    bcap,
                    0.80,
                ))
            } else {
                Some(backend::kvmerge_unb_fwd(
                    &q_rot,
                    &k_rot,
                    &v_eff,
                    batch,
                    seq_len,
                    b.n_heads,
                    b.head_dim,
                    unb_chunk_sz,
                    0.80,
                ))
            }
        } else {
            None
        };
        tprof_add(tp_qkv, |s, ms| s.fwd_qkv += ms);
        let tp_mes = tprof_mark();
        let mes_kv_pre = if b.attn_kind == AttnKind::MesKv && !b.swa_only {
            match mes_opt {
                MesLoopFwdOpt::SharedRead(shared_tape) => {
                    let (o_mes, lse_mes) = backend::mes_kv_readonly_fwd(
                        &q_rot,
                        shared_tape,
                        batch,
                        seq_len,
                        b.n_heads,
                        b.head_dim,
                    );
                    let mut qn_save = Buf::uninit(q_rot.len());
                    qn_save.copy_range_from(0, &q_rot, 0, q_rot.len());
                    Some((
                        None,
                        None,
                        Some(qn_save),
                        None,
                        None,
                        None,
                        None,
                        o_mes,
                        lse_mes,
                    ))
                }
                MesLoopFwdOpt::SharedWrite => {
                    let beta_logit = if let Some(fb) = b.mes_fixed_beta {
                        Buf::from_slice(&vec![fb; rows * b.n_heads])
                    } else {
                        backend::linear(&h1, &b.beta_w, rows, d, b.n_heads)
                    };
                    let (shift_logit_opt, k_mes) = if b.mes_use_key_shift {
                        let sl = backend::linear(&h1, &b.shift_w, rows, d, b.n_heads);
                        let km = Self::apply_ks_fwd(
                            &k_rot,
                            &q_rot,
                            &sl,
                            b.ks_use_k_prev,
                            batch,
                            seq_len,
                            b.n_heads,
                            b.head_dim,
                        );
                        (Some(sl), km)
                    } else {
                        let mut km = Buf::uninit(k_rot.len());
                        km.copy_range_from(0, &k_rot, 0, k_rot.len());
                        (None, km)
                    };
                    let (stape, o_mes, lse_mes) = backend::mes_kv_fwd_shared(
                        &q_rot,
                        &k_mes,
                        &v_eff,
                        &beta_logit,
                        batch,
                        seq_len,
                        b.n_heads,
                        b.head_dim,
                        unb_chunk_sz,
                        b.mes_bank_cap,
                        b.mes_tau,
                    );
                    let mut qn_save = Buf::uninit(q_rot.len());
                    qn_save.copy_range_from(0, &q_rot, 0, q_rot.len());
                    let mut kn_save = Buf::uninit(k_rot.len());
                    kn_save.copy_range_from(0, &k_rot, 0, k_rot.len());
                    Some((
                        Some(beta_logit),
                        shift_logit_opt,
                        Some(qn_save),
                        Some(kn_save),
                        Some(k_mes),
                        None,
                        Some(stape),
                        o_mes,
                        lse_mes,
                    ))
                }
                MesLoopFwdOpt::Standard | MesLoopFwdOpt::FullWriteOffset(_) => {
                    let beta_logit = if let Some(fb) = b.mes_fixed_beta {
                        Buf::from_slice(&vec![fb; rows * b.n_heads])
                    } else {
                        let beta_raw = backend::linear(&h1, &b.beta_w, rows, d, b.n_heads);
                        if let MesLoopFwdOpt::FullWriteOffset(off) = mes_opt {
                            let bias = Buf::from_slice(&vec![off; b.n_heads]);
                            backend::add_bias(&beta_raw, &bias, b.n_heads)
                        } else {
                            beta_raw
                        }
                    };
                    let (shift_logit_opt, k_mes) = if b.mes_use_key_shift {
                        let sl = backend::linear(&h1, &b.shift_w, rows, d, b.n_heads);
                        let km = Self::apply_ks_fwd(
                            &k_rot,
                            &q_rot,
                            &sl,
                            b.ks_use_k_prev,
                            batch,
                            seq_len,
                            b.n_heads,
                            b.head_dim,
                        );
                        (Some(sl), km)
                    } else {
                        let mut km = Buf::uninit(k_rot.len());
                        km.copy_range_from(0, &k_rot, 0, k_rot.len());
                        (None, km)
                    };
                    let (mtape, o_mes, lse_mes) = backend::mes_kv_fwd(
                        &q_rot,
                        &k_mes,
                        &v_eff,
                        &beta_logit,
                        batch,
                        seq_len,
                        b.n_heads,
                        b.head_dim,
                        unb_chunk_sz,
                        b.mes_bank_cap,
                        b.mes_tau,
                    );
                    let mut qn_save = Buf::uninit(q_rot.len());
                    qn_save.copy_range_from(0, &q_rot, 0, q_rot.len());
                    let mut kn_save = Buf::uninit(k_rot.len());
                    kn_save.copy_range_from(0, &k_rot, 0, k_rot.len());
                    Some((
                        Some(beta_logit),
                        shift_logit_opt,
                        Some(qn_save),
                        Some(kn_save),
                        Some(k_mes),
                        Some(mtape),
                        None,
                        o_mes,
                        lse_mes,
                    ))
                }
            }
        } else {
            None
        };
        tprof_add(tp_mes, |s, ms| s.fwd_mes += ms);
        let tp_qkv2 = tprof_mark();
        let mut ks_tape: Option<(Buf, Buf, Buf)> = None;
        let mut gdn_conv_tape: Option<(Buf, Buf, Buf, Buf, Buf, Buf)> = None;
        let mut gdn_ks_tape: Option<(Buf, Buf, Buf, Option<Buf>)> = None;
        let gdn_pre = if b.attn_kind == AttnKind::Gdn && !b.swa_only {
            assert_eq!(b.head_dim, 64, "AttnKind::Gdn requires head_dim == 64");
            let unit_gamma = Buf::from_slice(&vec![0.125f32; b.head_dim]);
            let (q_normed, k_normed) = if b.gdn_short_conv {
                let q_c_pre = backend::canon4_fwd_batched(&q_raw, &b.gdn_conv_q, batch, seq_len, d);
                let mut q_c = Buf::uninit(q_c_pre.len());
                q_c.copy_range_from(0, &q_c_pre, 0, q_c_pre.len());
                backend::silu_inplace(&mut q_c);

                let k_c_pre = backend::canon4_fwd_batched(&k_raw, &b.gdn_conv_k, batch, seq_len, d);
                let mut k_c = Buf::uninit(k_c_pre.len());
                k_c.copy_range_from(0, &k_c_pre, 0, k_c_pre.len());
                backend::silu_inplace(&mut k_c);

                let v_c_pre = backend::canon4_fwd_batched(&v_eff, &b.gdn_conv_v, batch, seq_len, d);
                let mut v_c = Buf::uninit(v_c_pre.len());
                v_c.copy_range_from(0, &v_c_pre, 0, v_c_pre.len());
                backend::silu_inplace(&mut v_c);

                let qn = backend::rmsnorm(&q_c, &unit_gamma, rows * b.n_heads, b.head_dim, 1e-6);
                let kn = backend::rmsnorm(&k_c, &unit_gamma, rows * b.n_heads, b.head_dim, 1e-6);
                gdn_conv_tape = Some((q_c_pre, q_c, k_c_pre, k_c, v_c_pre, v_c));
                (qn, kn)
            } else {
                let qn = backend::rmsnorm(&q_raw, &unit_gamma, rows * b.n_heads, b.head_dim, 1e-6);
                let kn = backend::rmsnorm(&k_raw, &unit_gamma, rows * b.n_heads, b.head_dim, 1e-6);
                (qn, kn)
            };
            let use_gdn_ks = b
                .gdn_branch_ks
                .unwrap_or(b.global_key_shift && !b.gdn_fair_swa_ks);
            let k_gdn = if use_gdn_ks {
                let ks_w_ref = if b.gdn_branch_ks.is_some() {
                    &b.gdn_ks_w
                } else {
                    &b.ks_w
                };
                let sl = backend::linear(&h1, ks_w_ref, rows, d, b.n_heads);
                let kg_raw = Self::apply_ks_fwd(
                    &k_normed,
                    &q_normed,
                    &sl,
                    b.ks_use_k_prev,
                    batch,
                    seq_len,
                    b.n_heads,
                    b.head_dim,
                );
                let mut q_pre = Buf::uninit(q_normed.len());
                q_pre.copy_range_from(0, &q_normed, 0, q_normed.len());
                let mut k_pre = Buf::uninit(k_normed.len());
                k_pre.copy_range_from(0, &k_normed, 0, k_normed.len());
                if b.gdn_branch_ks.is_some() {
                    let kg =
                        backend::rmsnorm(&kg_raw, &unit_gamma, rows * b.n_heads, b.head_dim, 1e-6);
                    gdn_ks_tape = Some((q_pre, k_pre, sl, Some(kg_raw)));
                    kg
                } else {
                    gdn_ks_tape = Some((q_pre, k_pre, sl, None));
                    kg_raw
                }
            } else {
                k_normed
            };
            let a_lin = backend::linear(&h1, &b.shift_w, rows, d, b.n_heads);
            let alpha = backend::sigmoid_bias(&a_lin, &b.gdn_b_a, rows, b.n_heads);
            let b_lin = backend::linear(&h1, &b.beta_w, rows, d, b.n_heads);
            let beta = backend::sigmoid_bias(&b_lin, &b.gdn_b_b, rows, b.n_heads);
            let v_gdn = if let Some((_, _, _, _, _, ref vc)) = gdn_conv_tape {
                vc
            } else {
                &v_eff
            };
            let (o_del_raw, s_ckpt) = backend::delta_fwp_fwd(
                &q_normed, &k_gdn, v_gdn, &alpha, &beta, batch, seq_len, b.n_heads,
            );
            let o_del = backend::rmsnorm(&o_del_raw, &b.gdn_norm, rows, d, 1e-6);
            Some((q_normed, k_gdn, alpha, beta, s_ckpt, o_del_raw, o_del))
        } else {
            None
        };
        let swa_needs_ks = b.global_key_shift
            && (b.attn_kind == AttnKind::FullCausal
                || b.swa_only
                || (b.attn_kind == AttnKind::MesKv && b.mes_indep_swa_ks)
                || (b.attn_kind == AttnKind::Gdn && b.gdn_fair_swa_ks && !b.pure_global));
        if swa_needs_ks {
            let mut q_pre = Buf::uninit(q_rot.len());
            q_pre.copy_range_from(0, &q_rot, 0, q_rot.len());
            let mut k_pre = Buf::uninit(k_rot.len());
            k_pre.copy_range_from(0, &k_rot, 0, k_rot.len());
            let sl = backend::linear(&h1, &b.ks_w, rows, d, b.n_heads);
            k_rot = Self::apply_ks_fwd(
                &k_pre,
                &q_pre,
                &sl,
                b.ks_use_k_prev,
                batch,
                seq_len,
                b.n_heads,
                b.head_dim,
            );
            ks_tape = Some((q_pre, k_pre, sl));
        } else if b.global_key_shift && b.attn_kind == AttnKind::MesKv && !b.swa_only {
            if let Some((_, Some(_), _, _, Some(ref k_mes), _, _, _, _)) = mes_kv_pre {
                k_rot.copy_range_from(0, k_mes, 0, k_rot.len());
            }
        }
        Self::apply_pos_fwd(
            b.pos_mode, &mut q_rot, &mut k_rot, batch, seq_len, b.n_heads, b.head_dim,
        );
        tprof_add(tp_qkv2, |s, ms| s.fwd_qkv += ms);

        let tp_sdpa = tprof_mark();
        let (
            o_swa,
            lse_swa,
            kb,
            vb,
            kv_bank_s,
            kv_bank_pos,
            kv_assign,
            pi_lift,
            o_lm,
            lse_lm,
            gloc,
            gglb,
            mes_beta_logit,
            mes_shift_logit,
            mes_q_nope,
            mes_k_nope,
            mes_k_mes,
            mes_tape,
            mes_shared_tape,
            gdn_tape,
            attn_out,
        ) = match b.attn_kind {
            AttnKind::FullCausal => {
                let (o, lse) = backend::online_sdpa_fwd_lse_batched(
                    &q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, None,
                );
                (
                    o,
                    lse,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Buf::zeros(1),
                )
            }
            AttnKind::Gdn => {
                if b.swa_only {
                    let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(
                        &q_rot,
                        &k_rot,
                        &v_eff,
                        batch,
                        seq_len,
                        b.n_heads,
                        b.head_dim,
                        Some(b.swa_window),
                    );
                    let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
                    let g_swa = backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
                    (
                        o_swa,
                        lse_swa,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        Some(gloc),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        g_swa,
                    )
                } else {
                    let (qn, kn, alpha, beta, s_ckpt, o_del_raw, o_del) = gdn_pre.unwrap();
                    let gglb = backend::linear(&h1, &b.gate_glb_w, rows, d, b.n_heads);
                    let g_del = backend::head_gate_fwd(&o_del, &gglb, rows, b.n_heads, b.head_dim);
                    if b.pure_global {
                        (
                            Buf::zeros(1),
                            Buf::zeros(1),
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            Some(o_del),
                            None,
                            None,
                            Some(gglb),
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            Some((qn, kn, alpha, beta, s_ckpt, o_del_raw)),
                            g_del,
                        )
                    } else {
                        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(
                            &q_rot,
                            &k_rot,
                            &v_eff,
                            batch,
                            seq_len,
                            b.n_heads,
                            b.head_dim,
                            Some(b.swa_window),
                        );
                        let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
                        let g_swa =
                            backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
                        let attn_out = backend::axpy(&g_swa, &g_del, 1.0);
                        (
                            o_swa,
                            lse_swa,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            Some(o_del),
                            None,
                            Some(gloc),
                            Some(gglb),
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            Some((qn, kn, alpha, beta, s_ckpt, o_del_raw)),
                            attn_out,
                        )
                    }
                }
            }
            AttnKind::GatedDsca
            | AttnKind::LiftingDsca
            | AttnKind::KvMergeDsca
            | AttnKind::KvMergeUnb
            | AttnKind::MesKv => {
                if b.swa_only {
                    let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(
                        &q_rot,
                        &k_rot,
                        &v_eff,
                        batch,
                        seq_len,
                        b.n_heads,
                        b.head_dim,
                        Some(b.swa_window),
                    );
                    let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
                    let g_swa = backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
                    (
                        o_swa,
                        lse_swa,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        Some(gloc),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        g_swa,
                    )
                } else {
                    let (
                        kb,
                        vb,
                        kv_bs,
                        kv_bp,
                        kv_as,
                        pi,
                        o_lm,
                        lse_lm,
                        m_blog,
                        m_slog,
                        m_qn,
                        m_kn,
                        m_km,
                        m_tape,
                        m_stape,
                    ) = if let Some((blog, slog, qns, kns, kmes, mtape, stape, o, lse)) = mes_kv_pre
                    {
                        (
                            None, None, None, None, None, None, o, lse, blog, slog, qns, kns, kmes,
                            mtape, stape,
                        )
                    } else if let Some((asg, hact, hbp, o, lse)) = kvmerge_unb_pre {
                        (
                            Some(hact),
                            Some(hbp),
                            None,
                            None,
                            Some(asg),
                            None,
                            o,
                            lse,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                        )
                    } else if b.attn_kind == AttnKind::KvMergeDsca {
                        let qn = q_nope_opt.as_ref().unwrap();
                        let kn = k_nope_opt.as_ref().unwrap();
                        let (bk, bv, bs, bp, asg, o, lse) = backend::kvmerge_attn_fwd(
                            qn, kn, &v_eff, batch, seq_len, b.n_heads, b.head_dim, 64, 0.50,
                        );
                        (
                            Some(bk),
                            Some(bv),
                            Some(bs),
                            Some(bp),
                            Some(asg),
                            None,
                            o,
                            lse,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                        )
                    } else if b.attn_kind == AttnKind::LiftingDsca {
                        let (kb, vb, pi, o, lse) = backend::lifting_landmark_attn_fwd(
                            &q_rot,
                            &k_rot,
                            &v_eff,
                            &b.lift_w,
                            &b.lift_pos,
                            &b.lift_gamma,
                            batch,
                            seq_len,
                            b.n_heads,
                            b.head_dim,
                            b.blk_sz,
                        );
                        (
                            Some(kb),
                            Some(vb),
                            None,
                            None,
                            None,
                            Some(pi),
                            o,
                            lse,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                        )
                    } else {
                        let (kb, vb, o, lse) = backend::landmark_attn_fwd(
                            &q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, b.blk_sz,
                        );
                        (
                            Some(kb),
                            Some(vb),
                            None,
                            None,
                            None,
                            None,
                            o,
                            lse,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                        )
                    };
                    let gglb = backend::linear(&h1, &b.gate_glb_w, rows, d, b.n_heads);
                    if b.pure_global && b.attn_kind == AttnKind::MesKv {
                        let g_lm =
                            backend::head_gate_fwd(&o_lm, &gglb, rows, b.n_heads, b.head_dim);
                        (
                            Buf::zeros(1),
                            Buf::zeros(1),
                            kb,
                            vb,
                            kv_bs,
                            kv_bp,
                            kv_as,
                            pi,
                            Some(o_lm),
                            Some(lse_lm),
                            None,
                            Some(gglb),
                            m_blog,
                            m_slog,
                            m_qn,
                            m_kn,
                            m_km,
                            m_tape,
                            m_stape,
                            None,
                            g_lm,
                        )
                    } else if b.attn_kind == AttnKind::MesKv && b.mes_use_lse_merge {
                        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(
                            &q_rot,
                            &k_rot,
                            &v_eff,
                            batch,
                            seq_len,
                            b.n_heads,
                            b.head_dim,
                            Some(b.swa_window),
                        );
                        let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
                        let attn_out = backend::mes_lse_merge_fwd(
                            &o_swa, &lse_swa, &o_lm, &lse_lm, &gloc, &gglb, batch, seq_len,
                            b.n_heads, b.head_dim,
                        );
                        (
                            o_swa,
                            lse_swa,
                            kb,
                            vb,
                            kv_bs,
                            kv_bp,
                            kv_as,
                            pi,
                            Some(o_lm),
                            Some(lse_lm),
                            Some(gloc),
                            Some(gglb),
                            m_blog,
                            m_slog,
                            m_qn,
                            m_kn,
                            m_km,
                            m_tape,
                            m_stape,
                            None,
                            attn_out,
                        )
                    } else {
                        let g_lm =
                            backend::head_gate_fwd(&o_lm, &gglb, rows, b.n_heads, b.head_dim);
                        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(
                            &q_rot,
                            &k_rot,
                            &v_eff,
                            batch,
                            seq_len,
                            b.n_heads,
                            b.head_dim,
                            Some(b.swa_window),
                        );
                        let gloc = backend::linear(&h1, &b.gate_loc_w, rows, d, b.n_heads);
                        let g_swa =
                            backend::head_gate_fwd(&o_swa, &gloc, rows, b.n_heads, b.head_dim);
                        let attn_out = backend::axpy(&g_swa, &g_lm, 1.0);
                        (
                            o_swa,
                            lse_swa,
                            kb,
                            vb,
                            kv_bs,
                            kv_bp,
                            kv_as,
                            pi,
                            Some(o_lm),
                            Some(lse_lm),
                            Some(gloc),
                            Some(gglb),
                            m_blog,
                            m_slog,
                            m_qn,
                            m_kn,
                            m_km,
                            m_tape,
                            m_stape,
                            None,
                            attn_out,
                        )
                    }
                }
            }
        };

        tprof_add(tp_sdpa, |s, ms| s.fwd_sdpa += ms);
        let tp_oproj = tprof_mark();
        let proj = backend::linear(
            if b.attn_kind == AttnKind::FullCausal {
                &o_swa
            } else {
                &attn_out
            },
            &b.out_proj_w,
            rows,
            d,
            d,
        );
        let x1 = backend::axpy(x, &proj, 1.0);
        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);

        let mut x2 = Buf::uninit(x1.len());
        x2.copy_range_from(0, &x1, 0, x1.len());
        tprof_add(tp_oproj, |s, ms| s.fwd_oproj += ms);

        let tp_ffn = tprof_mark();
        // Branch 1: Dense ReLU^2 (optional 2-bit STE quantization or causal non-adjacent FFN reuse)
        let (dense_u, dense_u_bf16, dense_reuse_map) = if b.spec.dense_w > 0 {
            if b.spec.dense_reuse_tau > 0.0 {
                let (active_idx, row_to_act) =
                    backend::ffn_reuse_route(&h2, batch, seq_len, d, b.spec.dense_reuse_tau);
                let n_act = active_idx.len();
                let h2_act = backend::gather_rows(&h2, &active_idx, d);
                let u_act = backend::linear(&h2_act, &b.w1, n_act, d, b.spec.dense_w);
                let act_act = backend::relu2(&u_act);
                let mlp_act = backend::linear(&act_act, &b.w2, n_act, b.spec.dense_w, d);
                let mlp = backend::gather_rows(&mlp_act, &row_to_act, d);
                x2 = backend::axpy(&x2, &mlp, 1.0);
                (Some(u_act), false, Some((active_idx, row_to_act)))
            } else if !b.spec.dense_bit2
                && backend::is_fast_gemm()
                && (rows * d * b.spec.dense_w) >= 4_000_000
                && (rows * b.spec.dense_w) % 2 == 0
            {
                let u_bf = backend::ffn_relu2_fwd_bf16(
                    &h2,
                    &b.w1,
                    &b.w2,
                    &mut x2,
                    rows,
                    d,
                    b.spec.dense_w,
                );
                (Some(u_bf), true, None)
            } else {
                let u = if b.spec.dense_bit2 {
                    let w1q = backend::quant2_per_row(&b.w1, b.spec.dense_w, d);
                    backend::linear(&h2, &w1q, rows, d, b.spec.dense_w)
                } else {
                    backend::linear(&h2, &b.w1, rows, d, b.spec.dense_w)
                };
                let act = backend::relu2(&u);
                let mlp = if b.spec.dense_bit2 {
                    let w2q = backend::quant2_per_row(&b.w2, d, b.spec.dense_w);
                    backend::linear(&act, &w2q, rows, b.spec.dense_w, d)
                } else {
                    backend::linear(&act, &b.w2, rows, b.spec.dense_w, d)
                };
                x2 = backend::axpy(&x2, &mlp, 1.0);
                (Some(u), false, None)
            }
        } else {
            (None, false, None)
        };
        tprof_add(tp_ffn, |s, ms| s.fwd_ffn += ms);

        // Branch 2: Modulated Looped Narrow-FFN (x2 iterations)
        let looped = if b.spec.looped_w > 0 {
            let lw = b.spec.looped_w;
            let z0 = backend::film_fwd(&h2, &b.film_g0, &b.film_b0, rows, d);
            let u0 = backend::linear(&z0, &b.w1, rows, d, lw);
            let a0 = backend::relu2(&u0);
            let o0 = backend::linear(&a0, &b.w2, rows, lw, d);
            let cur1 = backend::vec_scale_add_fwd(&h2, &o0, &b.gate0, rows, d);

            let z1 = backend::film_fwd(&cur1, &b.film_g1, &b.film_b1, rows, d);
            let u1 = backend::linear(&z1, &b.w1, rows, d, lw);
            let a1 = backend::relu2(&u1);
            let o1 = backend::linear(&a1, &b.w2, rows, lw, d);

            x2 = backend::vec_scale_add_fwd(&x2, &o0, &b.gate0, rows, d);
            x2 = backend::vec_scale_add_fwd(&x2, &o1, &b.gate1, rows, d);
            Some(LoopedBranchTape {
                u0,
                o0,
                cur1,
                u1,
                o1,
            })
        } else {
            None
        };

        // Branch 3: Cross-Layer Shared Block-MoE (Top-2, E=16)
        let moe = if b.spec.moe_d_e > 0 {
            let bank = moe_bank.expect("MoeBank missing");
            let logits = backend::linear(&h2, &b.router_w, rows, d, MOE_EXPERTS);
            let logits_cpu = logits.to_vec();
            let mut pairs = Vec::with_capacity(rows);
            let mut tok_ids_e: Vec<Vec<i32>> = vec![Vec::new(); MOE_EXPERTS];
            let mut tok_wts_e: Vec<Vec<f32>> = vec![Vec::new(); MOE_EXPERTS];
            let mut slot_refs_e: Vec<Vec<(usize, u8)>> = vec![Vec::new(); MOE_EXPERTS];
            let mut counts = [0usize; MOE_EXPERTS];

            for t in 0..rows {
                let row = &logits_cpu[t * MOE_EXPERTS..(t + 1) * MOE_EXPERTS];
                let mut e0 = 0usize;
                let mut s0 = f32::NEG_INFINITY;
                let mut e1 = 1usize;
                let mut s1 = f32::NEG_INFINITY;
                for e in 0..MOE_EXPERTS {
                    let sc = row[e] + b.router_bias[e];
                    if sc > s0 {
                        e1 = e0;
                        s1 = s0;
                        e0 = e;
                        s0 = sc;
                    } else if sc > s1 {
                        e1 = e;
                        s1 = sc;
                    }
                }
                let l0 = row[e0];
                let l1 = row[e1];
                let mx = l0.max(l1);
                let ex0 = (l0 - mx).exp();
                let ex1 = (l1 - mx).exp();
                let inv = 1.0 / (ex0 + ex1 + 1e-12);
                let w0 = ex0 * inv;
                let w1 = ex1 * inv;
                pairs.push((e0, e1, w0, w1));
                counts[e0] += 1;
                counts[e1] += 1;
                tok_ids_e[e0].push(t as i32);
                tok_wts_e[e0].push(w0);
                slot_refs_e[e0].push((t, 0));
                tok_ids_e[e1].push(t as i32);
                tok_wts_e[e1].push(w1);
                slot_refs_e[e1].push((t, 1));
            }
            if update_bias {
                let avg = (2.0 * rows as f32) / (MOE_EXPERTS as f32);
                for e in 0..MOE_EXPERTS {
                    if (counts[e] as f32) > avg {
                        b.router_bias[e] -= 0.002;
                    } else if (counts[e] as f32) < avg {
                        b.router_bias[e] += 0.002;
                    }
                }
            }
            let mut tok_ids = Vec::with_capacity(2 * rows);
            let mut tok_wts = Vec::with_capacity(2 * rows);
            let mut slot_refs = Vec::with_capacity(2 * rows);
            let mut offs = Vec::with_capacity(MOE_EXPERTS + 1);
            offs.push(0i32);
            for e in 0..MOE_EXPERTS {
                tok_ids.extend_from_slice(&tok_ids_e[e]);
                tok_wts.extend_from_slice(&tok_wts_e[e]);
                slot_refs.extend_from_slice(&slot_refs_e[e]);
                offs.push(tok_ids.len() as i32);
            }
            let ffn_out = backend::moe_experts_fwd(
                &h2, &tok_ids, &tok_wts, &offs, &bank.w1, &bank.w2, rows, d, bank.d_e,
            );
            x2 = backend::vec_scale_add_fwd(&x2, &ffn_out, &b.moe_scale, rows, d);
            Some(MoeBranchTape {
                pairs,
                tok_ids,
                tok_wts,
                slot_refs,
                offs,
                ffn_out,
            })
        } else {
            None
        };

        // Branch 4: Block Product-Key Memory (32x32=1024 slots, Top-8)
        let pkm = if b.spec.pkm_rank > 0 {
            let half = d / 2;
            let (x1_h, x2_h) = backend::split_halves(&h2, rows, half);
            let s1 = backend::linear(&x1_h, &b.k1_w, rows, half, PKM_M);
            let s2 = backend::linear(&x2_h, &b.k2_w, rows, half, PKM_M);
            let u = backend::linear(&h2, &b.u_w, rows, d, b.spec.pkm_rank);
            let (pkm_idx, pkm_w, pkm_out) =
                backend::pkm_fwd(&s1, &s2, &b.val_bank, &u, rows, d, PKM_M, b.spec.pkm_rank);
            x2 = backend::axpy(&x2, &pkm_out, 1.0);
            Some(PkmBranchTape { u, pkm_idx, pkm_w })
        } else {
            None
        };

        // Branch 5: Clifford Cl(3,0) Geometric Algebra Operator (ZERO ReLU/SiLU!)
        let cliff_uv = if b.spec.clifford_w > 0 {
            let cw = b.spec.clifford_w;
            let uv = backend::linear(&h2, &b.w1, rows, d, 2 * cw);
            let (u, v) = backend::split_halves(&uv, rows, cw);
            let g = backend::clifford3_fwd(&u, &v);
            let out = backend::linear(&g, &b.w2, rows, cw, d);
            x2 = backend::axpy(&x2, &out, 1.0);
            Some((u, v))
        } else {
            None
        };

        // Branch 6: Shared Compressed N-gram Hash Memory (Engram v1 / Context-Gated v2)
        let engram_out = if b.spec.use_engram {
            let eraw = engram_raw.expect("engram_raw missing");
            let (_, nh, hd) = engram_shape(d, b.spec.engram_v2);
            let e_l = backend::linear(eraw, &b.engram_proj, rows, nh * hd, d);
            x2 = if b.spec.engram_v2 {
                backend::ctx_gate_add_fwd(&x2, &h2, &e_l, &b.engram_gate, rows, d)
            } else {
                backend::vec_scale_add_fwd(&x2, &e_l, &b.engram_gate, rows, d)
            };
            Some(e_l)
        } else {
            None
        };

        let mut xc = Buf::uninit(x.len());
        xc.copy_range_from(0, x, 0, x.len());
        let tape = GridTape {
            batch,
            seq_len,
            x: xc,
            h1,
            q_raw,
            k_raw,
            v_raw,
            v_eff,
            q_rot,
            k_rot,
            q_nope: q_nope_opt.as_ref().map(backend::pack_bf16),
            k_nope: None,
            o_swa,
            lse_swa,
            kb,
            vb,
            kv_bank_s,
            kv_bank_pos,
            kv_assign,
            pi_lift,
            o_lm,
            lse_lm,
            gloc,
            gglb,
            mes_beta_logit,
            mes_shift_logit,
            mes_q_nope,
            mes_k_nope,
            mes_k_mes,
            mes_tape,
            mes_shared_tape,
            gdn_tape,
            gdn_conv_tape,
            gdn_ks_tape,
            ks_tape,
            attn_out,
            x1,
            h2,
            dense_u,
            dense_u_bf16,
            dense_reuse_map,
            looped,
            moe,
            pkm,
            cliff_uv,
            engram_out,
        };
        (x2, tape, v_raw_ret)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn backward_block(
        b: &GridBlock,
        moe_bank: Option<&MoeBank>,
        engram_raw: Option<&Buf>,
        tape: &GridTape,
        dx2: &Buf,
        g: &mut GridGrads,
        g_moe_bank: Option<&mut MoeBankGrads>,
        d_engram_raw: Option<&mut Buf>,
        v_first: Option<&Buf>,
        dv_first_acc: Option<&mut Buf>,
        dv_first_in: Option<&Buf>,
        stateful_final_bank: Option<(&Buf, &Buf, &Buf, usize)>,
    ) -> Buf {
        Self::backward_block_ex(
            b,
            moe_bank,
            engram_raw,
            tape,
            dx2,
            g,
            g_moe_bank,
            d_engram_raw,
            v_first,
            dv_first_acc,
            dv_first_in,
            stateful_final_bank,
            MesLoopBwdOpt::Standard,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn backward_block_ex(
        b: &GridBlock,
        moe_bank: Option<&MoeBank>,
        engram_raw: Option<&Buf>,
        tape: &GridTape,
        dx2: &Buf,
        g: &mut GridGrads,
        mut g_moe_bank: Option<&mut MoeBankGrads>,
        mut d_engram_raw: Option<&mut Buf>,
        v_first: Option<&Buf>,
        mut dv_first_acc: Option<&mut Buf>,
        dv_first_in: Option<&Buf>,
        stateful_final_bank: Option<(&Buf, &Buf, &Buf, usize)>,
        mes_bwd_opt: MesLoopBwdOpt<'_>,
    ) -> Buf {
        let rows = tape.batch * tape.seq_len;
        let d = b.dim;
        let tp_bffn = tprof_mark();
        let mut dh2_opt: Option<Buf> = None;
        let mut accum_dh2 = |part: Buf| {
            dh2_opt = Some(match dh2_opt.take() {
                None => part,
                Some(prev) => backend::axpy(&prev, &part, 1.0),
            });
        };

        if let Some(ref u) = tape.dense_u {
            if let Some((ref active_idx, ref row_to_act)) = tape.dense_reuse_map {
                let n_act = active_idx.len();
                let mut d_mlp_act = Buf::zeros(n_act * d);
                backend::scatter_add_rows(dx2, row_to_act, &mut d_mlp_act, d);
                let act = backend::relu2(u);
                let dact = backend::linear_backward(
                    &d_mlp_act,
                    &act,
                    &b.w2,
                    &mut g.w2,
                    n_act,
                    b.spec.dense_w,
                    d,
                );
                let du = backend::relu2_backward(u, &dact);
                let h2_act = backend::gather_rows(&tape.h2, active_idx, d);
                let dh2_act = backend::linear_backward(
                    &du,
                    &h2_act,
                    &b.w1,
                    &mut g.w1,
                    n_act,
                    d,
                    b.spec.dense_w,
                );
                let mut dh2_full = Buf::zeros(rows * d);
                backend::scatter_rows(&dh2_act, active_idx, &mut dh2_full, d);
                accum_dh2(dh2_full);
            } else if tape.dense_u_bf16 {
                let dh2_d = backend::ffn_relu2_bwd_bf16(
                    dx2,
                    &tape.h2,
                    u,
                    &b.w1,
                    &b.w2,
                    &mut g.w1,
                    &mut g.w2,
                    rows,
                    d,
                    b.spec.dense_w,
                );
                accum_dh2(dh2_d);
            } else {
                let act = backend::relu2(u);
                let dact = if b.spec.dense_bit2 {
                    let w2q = backend::quant2_per_row(&b.w2, d, b.spec.dense_w);
                    backend::linear_backward(dx2, &act, &w2q, &mut g.w2, rows, b.spec.dense_w, d)
                } else {
                    backend::linear_backward(dx2, &act, &b.w2, &mut g.w2, rows, b.spec.dense_w, d)
                };
                let du = backend::relu2_backward(u, &dact);
                let dh2_d = if b.spec.dense_bit2 {
                    let w1q = backend::quant2_per_row(&b.w1, b.spec.dense_w, d);
                    backend::linear_backward(
                        &du,
                        &tape.h2,
                        &w1q,
                        &mut g.w1,
                        rows,
                        d,
                        b.spec.dense_w,
                    )
                } else {
                    backend::linear_backward(
                        &du,
                        &tape.h2,
                        &b.w1,
                        &mut g.w1,
                        rows,
                        d,
                        b.spec.dense_w,
                    )
                };
                accum_dh2(dh2_d);
            }
        }

        if let Some(ref lp) = tape.looped {
            let lw = b.spec.looped_w;
            let do1 = backend::vec_scale_bwd(&lp.o1, &b.gate1, dx2, &mut g.gate1, rows, d);
            let a1 = backend::relu2(&lp.u1);
            let da1 = backend::linear_backward(&do1, &a1, &b.w2, &mut g.w2, rows, lw, d);
            let du1 = backend::relu2_backward(&lp.u1, &da1);
            let z1 = backend::film_fwd(&lp.cur1, &b.film_g1, &b.film_b1, rows, d);
            let dz1 = backend::linear_backward(&du1, &z1, &b.w1, &mut g.w1, rows, d, lw);
            let dcur1 = backend::film_bwd(
                &lp.cur1,
                &b.film_g1,
                &dz1,
                &mut g.film_g1,
                &mut g.film_b1,
                rows,
                d,
            );

            let do0_x2 = backend::vec_scale_bwd(&lp.o0, &b.gate0, dx2, &mut g.gate0, rows, d);
            let do0_c1 = backend::vec_scale_bwd(&lp.o0, &b.gate0, &dcur1, &mut g.gate0, rows, d);
            let do0 = backend::axpy(&do0_x2, &do0_c1, 1.0);
            let a0 = backend::relu2(&lp.u0);
            let da0 = backend::linear_backward(&do0, &a0, &b.w2, &mut g.w2, rows, lw, d);
            let du0 = backend::relu2_backward(&lp.u0, &da0);
            let z0 = backend::film_fwd(&tape.h2, &b.film_g0, &b.film_b0, rows, d);
            let dz0 = backend::linear_backward(&du0, &z0, &b.w1, &mut g.w1, rows, d, lw);
            let dh2_z0 = backend::film_bwd(
                &tape.h2,
                &b.film_g0,
                &dz0,
                &mut g.film_g0,
                &mut g.film_b0,
                rows,
                d,
            );
            accum_dh2(backend::axpy(&dcur1, &dh2_z0, 1.0));
        }

        if let Some(ref mt) = tape.moe {
            let bank = moe_bank.expect("MoeBank missing");
            let gbank = g_moe_bank.as_deref_mut().expect("MoeBankGrads missing");
            let dffn =
                backend::vec_scale_bwd(&mt.ffn_out, &b.moe_scale, dx2, &mut g.moe_scale, rows, d);
            let (dh2_m, dw_cpu) = backend::moe_experts_bwd(
                &tape.h2,
                &dffn,
                &mt.tok_ids,
                &mt.tok_wts,
                &mt.offs,
                &bank.w1,
                &bank.w2,
                &mut gbank.w1,
                &mut gbank.w2,
                rows,
                d,
                bank.d_e,
            );
            let mut dw_pairs = vec![[0.0f32; 2]; rows];
            for (i, &(t, slot)) in mt.slot_refs.iter().enumerate() {
                dw_pairs[t][slot as usize] = dw_cpu[i];
            }
            let mut d_logits_cpu = vec![0.0f32; rows * MOE_EXPERTS];
            for (t, &(e0, e1, w0, w1)) in mt.pairs.iter().enumerate() {
                let dw0 = dw_pairs[t][0];
                let dw1 = dw_pairs[t][1];
                let dot = w0 * dw0 + w1 * dw1;
                d_logits_cpu[t * MOE_EXPERTS + e0] = w0 * (dw0 - dot);
                d_logits_cpu[t * MOE_EXPERTS + e1] = w1 * (dw1 - dot);
            }
            let d_logits = Buf::from_slice(&d_logits_cpu);
            let dh2_r = backend::linear_backward(
                &d_logits,
                &tape.h2,
                &b.router_w,
                &mut g.router_w,
                rows,
                d,
                MOE_EXPERTS,
            );
            accum_dh2(backend::axpy(&dh2_m, &dh2_r, 1.0));
        }

        if let Some(ref pt) = tape.pkm {
            let half = d / 2;
            let (du, ds1, ds2) = backend::pkm_bwd(
                &b.val_bank,
                &pt.pkm_idx,
                &pt.pkm_w,
                &pt.u,
                dx2,
                &mut g.val_bank,
                rows,
                d,
                PKM_M,
                b.spec.pkm_rank,
            );
            let dh2_u = backend::linear_backward(
                &du,
                &tape.h2,
                &b.u_w,
                &mut g.u_w,
                rows,
                d,
                b.spec.pkm_rank,
            );
            let (x1_h, x2_h) = backend::split_halves(&tape.h2, rows, half);
            let dx1_h =
                backend::linear_backward(&ds1, &x1_h, &b.k1_w, &mut g.k1_w, rows, half, PKM_M);
            let dx2_h =
                backend::linear_backward(&ds2, &x2_h, &b.k2_w, &mut g.k2_w, rows, half, PKM_M);
            let dh2_k = backend::concat_halves(&dx1_h, &dx2_h, rows, half);
            accum_dh2(backend::axpy(&dh2_u, &dh2_k, 1.0));
        }

        if let Some((ref u, ref v)) = tape.cliff_uv {
            let cw = b.spec.clifford_w;
            let g_fwd = backend::clifford3_fwd(u, v);
            let dg = backend::linear_backward(dx2, &g_fwd, &b.w2, &mut g.w2, rows, cw, d);
            let (du, dv) = backend::clifford3_bwd(u, v, &dg);
            let duv = backend::concat_halves(&du, &dv, rows, cw);
            accum_dh2(backend::linear_backward(
                &duv,
                &tape.h2,
                &b.w1,
                &mut g.w1,
                rows,
                d,
                2 * cw,
            ));
        }

        if let Some(ref e_l) = tape.engram_out {
            let eraw = engram_raw.expect("engram_raw missing");
            let (_, nh, hd) = engram_shape(d, b.spec.engram_v2);
            let de_l = if b.spec.engram_v2 {
                let (dh2_eg, de_l) = backend::ctx_gate_bwd(
                    &tape.h2,
                    e_l,
                    &b.engram_gate,
                    dx2,
                    &mut g.engram_gate,
                    rows,
                    d,
                );
                accum_dh2(dh2_eg);
                de_l
            } else {
                backend::vec_scale_bwd(e_l, &b.engram_gate, dx2, &mut g.engram_gate, rows, d)
            };
            let de_r = backend::linear_backward(
                &de_l,
                eraw,
                &b.engram_proj,
                &mut g.engram_proj,
                rows,
                nh * hd,
                d,
            );
            if let Some(acc) = d_engram_raw.as_deref_mut() {
                let summed = backend::axpy(acc, &de_r, 1.0);
                *acc = summed;
            }
        }

        let dh2 = dh2_opt.expect("At least one FFN branch must be active");
        let dx1_norm =
            backend::rmsnorm_backward(&tape.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dx2, &dx1_norm, 1.0);
        tprof_add(tp_bffn, |s, ms| s.bwd_ffn += ms);

        let tp_bop = tprof_mark();
        let d_attn_out = backend::linear_backward(
            &dx1,
            if b.attn_kind == AttnKind::FullCausal {
                &tape.o_swa
            } else {
                &tape.attn_out
            },
            &b.out_proj_w,
            &mut g.out_proj_w,
            rows,
            d,
            d,
        );
        tprof_add(tp_bop, |s, ms| s.bwd_oproj += ms);

        let tp_bsdpa = tprof_mark();
        let is_std_mes = b.attn_kind == AttnKind::MesKv
            && !b.swa_only
            && matches!(mes_bwd_opt, MesLoopBwdOpt::Standard);
        let mut gdn_dq_raw_extra: Option<Buf> = None;
        let mut gdn_dk_raw_extra: Option<Buf> = None;
        let (mut dq_rot, mut dk_rot, dv_eff, mut dh1_gates) = match b.attn_kind {
            AttnKind::FullCausal => {
                let (dq, dk, dv) = backend::online_sdpa_backward_batched(
                    &tape.q_rot,
                    &tape.k_rot,
                    &tape.v_eff,
                    &tape.o_swa,
                    &d_attn_out,
                    &tape.lse_swa,
                    tape.batch,
                    tape.seq_len,
                    b.n_heads,
                    b.head_dim,
                    None,
                );
                (dq, dk, dv, None)
            }
            AttnKind::Gdn => {
                if b.swa_only {
                    let gloc = tape.gloc.as_ref().unwrap();
                    let (do_swa, dgloc) = backend::head_gate_bwd(
                        &tape.o_swa,
                        gloc,
                        &d_attn_out,
                        rows,
                        b.n_heads,
                        b.head_dim,
                    );
                    let dh1_loc = backend::linear_backward(
                        &dgloc,
                        &tape.h1,
                        &b.gate_loc_w,
                        &mut g.gate_loc_w,
                        rows,
                        d,
                        b.n_heads,
                    );
                    let (mut dq_swa, mut dk_swa, dv_swa) = backend::online_sdpa_backward_batched(
                        &tape.q_rot,
                        &tape.k_rot,
                        &tape.v_eff,
                        &tape.o_swa,
                        &do_swa,
                        &tape.lse_swa,
                        tape.batch,
                        tape.seq_len,
                        b.n_heads,
                        b.head_dim,
                        Some(b.swa_window),
                    );
                    Self::apply_pos_bwd(
                        b.pos_mode,
                        &mut dq_swa,
                        &mut dk_swa,
                        tape.batch,
                        tape.seq_len,
                        b.n_heads,
                        b.head_dim,
                    );
                    (dq_swa, dk_swa, dv_swa, Some(dh1_loc))
                } else {
                    let gglb = tape.gglb.as_ref().unwrap();
                    let o_del = tape.o_lm.as_ref().unwrap();
                    let (qn, kn, alpha, beta, s_ckpt, o_del_raw) = tape.gdn_tape.as_ref().unwrap();
                    let (do_del, dgglb) = backend::head_gate_bwd(
                        o_del,
                        gglb,
                        &d_attn_out,
                        rows,
                        b.n_heads,
                        b.head_dim,
                    );
                    let mut dh1_g = backend::linear_backward(
                        &dgglb,
                        &tape.h1,
                        &b.gate_glb_w,
                        &mut g.gate_glb_w,
                        rows,
                        d,
                        b.n_heads,
                    );

                    let do_del_raw = backend::rmsnorm_backward(
                        o_del_raw,
                        &b.gdn_norm,
                        &do_del,
                        &mut g.gdn_norm,
                        rows,
                        d,
                        1e-6,
                    );
                    let v_for_gdn = if let Some((_, _, _, _, _, ref vc)) = tape.gdn_conv_tape {
                        vc
                    } else {
                        &tape.v_eff
                    };
                    let (mut dq_del, dk_del, dv_del_in, dalpha, dbeta) = backend::delta_fwp_bwd(
                        qn,
                        kn,
                        v_for_gdn,
                        alpha,
                        beta,
                        &do_del_raw,
                        s_ckpt,
                        tape.batch,
                        tape.seq_len,
                        b.n_heads,
                    );
                    let unit_gamma = Buf::from_slice(&vec![0.125f32; b.head_dim]);
                    let mut dummy_g = Buf::zeros(b.head_dim);
                    let dk_del_pre = if let Some((q_pre, k_pre, sl, kg_unnorm_opt)) =
                        tape.gdn_ks_tape.as_ref()
                    {
                        let dk_after_ks = if let Some(kg_raw) = kg_unnorm_opt.as_ref() {
                            backend::rmsnorm_backward(
                                kg_raw,
                                &unit_gamma,
                                &dk_del,
                                &mut dummy_g,
                                rows * b.n_heads,
                                b.head_dim,
                                1e-6,
                            )
                        } else {
                            dk_del
                        };
                        let mut dk_orig = Buf::zeros(k_pre.len());
                        let dshift_logit = Self::apply_ks_bwd(
                            k_pre,
                            q_pre,
                            sl,
                            &dk_after_ks,
                            &mut dk_orig,
                            &mut dq_del,
                            b.ks_use_k_prev,
                            tape.batch,
                            tape.seq_len,
                            b.n_heads,
                            b.head_dim,
                        );
                        let dh1_ks = if b.gdn_branch_ks.is_some() {
                            backend::linear_backward(
                                &dshift_logit,
                                &tape.h1,
                                &b.gdn_ks_w,
                                &mut g.gdn_ks_w,
                                rows,
                                d,
                                b.n_heads,
                            )
                        } else {
                            backend::linear_backward(
                                &dshift_logit,
                                &tape.h1,
                                &b.ks_w,
                                &mut g.ks_w,
                                rows,
                                d,
                                b.n_heads,
                            )
                        };
                        dh1_g = backend::axpy(&dh1_g, &dh1_ks, 1.0);
                        dk_orig
                    } else {
                        dk_del
                    };
                    let da_log =
                        backend::sigmoid_bias_bwd(alpha, &dalpha, &mut g.gdn_b_a, rows, b.n_heads);
                    let dh1_a = backend::linear_backward(
                        &da_log,
                        &tape.h1,
                        &b.shift_w,
                        &mut g.shift_w,
                        rows,
                        d,
                        b.n_heads,
                    );
                    let db_log =
                        backend::sigmoid_bias_bwd(beta, &dbeta, &mut g.gdn_b_b, rows, b.n_heads);
                    let dh1_b = backend::linear_backward(
                        &db_log,
                        &tape.h1,
                        &b.beta_w,
                        &mut g.beta_w,
                        rows,
                        d,
                        b.n_heads,
                    );
                    dh1_g = backend::axpy(&dh1_g, &dh1_a, 1.0);
                    dh1_g = backend::axpy(&dh1_g, &dh1_b, 1.0);

                    let dv_del =
                        if let Some((ref q_c_pre, ref q_c, ref k_c_pre, ref k_c, ref v_c_pre, _)) =
                            tape.gdn_conv_tape
                        {
                            let dq_c = backend::rmsnorm_backward(
                                q_c,
                                &unit_gamma,
                                &dq_del,
                                &mut dummy_g,
                                rows * b.n_heads,
                                b.head_dim,
                                1e-6,
                            );
                            let dq_c_pre = backend::silu_backward(q_c_pre, &dq_c);
                            gdn_dq_raw_extra = Some(backend::canon4_bwd_batched(
                                &tape.q_raw,
                                &b.gdn_conv_q,
                                &dq_c_pre,
                                &mut g.gdn_conv_q,
                                tape.batch,
                                tape.seq_len,
                                d,
                            ));

                            let dk_c = backend::rmsnorm_backward(
                                k_c,
                                &unit_gamma,
                                &dk_del_pre,
                                &mut dummy_g,
                                rows * b.n_heads,
                                b.head_dim,
                                1e-6,
                            );
                            let dk_c_pre = backend::silu_backward(k_c_pre, &dk_c);
                            gdn_dk_raw_extra = Some(backend::canon4_bwd_batched(
                                &tape.k_raw,
                                &b.gdn_conv_k,
                                &dk_c_pre,
                                &mut g.gdn_conv_k,
                                tape.batch,
                                tape.seq_len,
                                d,
                            ));

                            let dv_c_pre = backend::silu_backward(v_c_pre, &dv_del_in);
                            backend::canon4_bwd_batched(
                                &tape.v_eff,
                                &b.gdn_conv_v,
                                &dv_c_pre,
                                &mut g.gdn_conv_v,
                                tape.batch,
                                tape.seq_len,
                                d,
                            )
                        } else {
                            gdn_dq_raw_extra = Some(backend::rmsnorm_backward(
                                &tape.q_raw,
                                &unit_gamma,
                                &dq_del,
                                &mut dummy_g,
                                rows * b.n_heads,
                                b.head_dim,
                                1e-6,
                            ));
                            gdn_dk_raw_extra = Some(backend::rmsnorm_backward(
                                &tape.k_raw,
                                &unit_gamma,
                                &dk_del_pre,
                                &mut dummy_g,
                                rows * b.n_heads,
                                b.head_dim,
                                1e-6,
                            ));
                            dv_del_in
                        };

                    if b.pure_global {
                        (
                            Buf::zeros(tape.q_rot.len()),
                            Buf::zeros(tape.k_rot.len()),
                            dv_del,
                            Some(dh1_g),
                        )
                    } else {
                        let gloc = tape.gloc.as_ref().unwrap();
                        let (do_swa, dgloc) = backend::head_gate_bwd(
                            &tape.o_swa,
                            gloc,
                            &d_attn_out,
                            rows,
                            b.n_heads,
                            b.head_dim,
                        );
                        let dh1_loc = backend::linear_backward(
                            &dgloc,
                            &tape.h1,
                            &b.gate_loc_w,
                            &mut g.gate_loc_w,
                            rows,
                            d,
                            b.n_heads,
                        );
                        dh1_g = backend::axpy(&dh1_g, &dh1_loc, 1.0);
                        let (mut dq_swa, mut dk_swa, dv_swa) =
                            backend::online_sdpa_backward_batched(
                                &tape.q_rot,
                                &tape.k_rot,
                                &tape.v_eff,
                                &tape.o_swa,
                                &do_swa,
                                &tape.lse_swa,
                                tape.batch,
                                tape.seq_len,
                                b.n_heads,
                                b.head_dim,
                                Some(b.swa_window),
                            );
                        Self::apply_pos_bwd(
                            b.pos_mode,
                            &mut dq_swa,
                            &mut dk_swa,
                            tape.batch,
                            tape.seq_len,
                            b.n_heads,
                            b.head_dim,
                        );
                        let dv_tot = backend::axpy(&dv_swa, &dv_del, 1.0);
                        (dq_swa, dk_swa, dv_tot, Some(dh1_g))
                    }
                }
            }
            AttnKind::GatedDsca
            | AttnKind::LiftingDsca
            | AttnKind::KvMergeDsca
            | AttnKind::KvMergeUnb
            | AttnKind::MesKv => {
                if b.swa_only {
                    let gloc = tape.gloc.as_ref().unwrap();
                    let (do_swa, dgloc) = backend::head_gate_bwd(
                        &tape.o_swa,
                        gloc,
                        &d_attn_out,
                        rows,
                        b.n_heads,
                        b.head_dim,
                    );
                    let dh1_loc = backend::linear_backward(
                        &dgloc,
                        &tape.h1,
                        &b.gate_loc_w,
                        &mut g.gate_loc_w,
                        rows,
                        d,
                        b.n_heads,
                    );
                    let (mut dq_swa, mut dk_swa, dv_swa) = backend::online_sdpa_backward_batched(
                        &tape.q_rot,
                        &tape.k_rot,
                        &tape.v_eff,
                        &tape.o_swa,
                        &do_swa,
                        &tape.lse_swa,
                        tape.batch,
                        tape.seq_len,
                        b.n_heads,
                        b.head_dim,
                        Some(b.swa_window),
                    );
                    Self::apply_pos_bwd(
                        b.pos_mode,
                        &mut dq_swa,
                        &mut dk_swa,
                        tape.batch,
                        tape.seq_len,
                        b.n_heads,
                        b.head_dim,
                    );
                    (dq_swa, dk_swa, dv_swa, Some(dh1_loc))
                } else {
                    let gglb = tape.gglb.as_ref().unwrap();
                    let o_lm = tape.o_lm.as_ref().unwrap();
                    let lse_lm = tape.lse_lm.as_ref().unwrap();

                    let use_lse =
                        b.attn_kind == AttnKind::MesKv && b.mes_use_lse_merge && !b.pure_global;
                    let (o_union_opt, do_lm, mut dh1_g, mut dq_swa, mut dk_swa, mut dv_swa) =
                        if use_lse {
                            let gloc = tape.gloc.as_ref().unwrap();
                            let (o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                                &tape.o_swa,
                                &tape.lse_swa,
                                o_lm,
                                lse_lm,
                                gloc,
                                gglb,
                                &d_attn_out,
                                tape.batch,
                                tape.seq_len,
                                b.n_heads,
                                b.head_dim,
                            );
                            let dh1_glb = backend::linear_backward(
                                &dgglb,
                                &tape.h1,
                                &b.gate_glb_w,
                                &mut g.gate_glb_w,
                                rows,
                                d,
                                b.n_heads,
                            );
                            let dh1_loc = backend::linear_backward(
                                &dgloc,
                                &tape.h1,
                                &b.gate_loc_w,
                                &mut g.gate_loc_w,
                                rows,
                                d,
                                b.n_heads,
                            );
                            let dh1_g = backend::axpy(&dh1_glb, &dh1_loc, 1.0);
                            let (dq_s, dk_s, dv_s) = backend::online_sdpa_backward_batched(
                                &tape.q_rot,
                                &tape.k_rot,
                                &tape.v_eff,
                                &o_union,
                                &do_swa,
                                &tape.lse_swa,
                                tape.batch,
                                tape.seq_len,
                                b.n_heads,
                                b.head_dim,
                                Some(b.swa_window),
                            );
                            (Some(o_union), do_lm, dh1_g, dq_s, dk_s, dv_s)
                        } else {
                            let (do_lm, dgglb) = backend::head_gate_bwd(
                                o_lm,
                                gglb,
                                &d_attn_out,
                                rows,
                                b.n_heads,
                                b.head_dim,
                            );
                            let mut dh1_g = backend::linear_backward(
                                &dgglb,
                                &tape.h1,
                                &b.gate_glb_w,
                                &mut g.gate_glb_w,
                                rows,
                                d,
                                b.n_heads,
                            );
                            let (dq_s, dk_s, dv_s) =
                                if b.pure_global && b.attn_kind == AttnKind::MesKv {
                                    (
                                        Buf::zeros(tape.q_rot.len()),
                                        Buf::zeros(tape.k_rot.len()),
                                        Buf::zeros(tape.v_eff.len()),
                                    )
                                } else {
                                    let gloc = tape.gloc.as_ref().unwrap();
                                    let (do_swa, dgloc) = backend::head_gate_bwd(
                                        &tape.o_swa,
                                        gloc,
                                        &d_attn_out,
                                        rows,
                                        b.n_heads,
                                        b.head_dim,
                                    );
                                    let dh1_loc = backend::linear_backward(
                                        &dgloc,
                                        &tape.h1,
                                        &b.gate_loc_w,
                                        &mut g.gate_loc_w,
                                        rows,
                                        d,
                                        b.n_heads,
                                    );
                                    dh1_g = backend::axpy(&dh1_g, &dh1_loc, 1.0);
                                    backend::online_sdpa_backward_batched(
                                        &tape.q_rot,
                                        &tape.k_rot,
                                        &tape.v_eff,
                                        &tape.o_swa,
                                        &do_swa,
                                        &tape.lse_swa,
                                        tape.batch,
                                        tape.seq_len,
                                        b.n_heads,
                                        b.head_dim,
                                        Some(b.swa_window),
                                    )
                                };
                            (None, do_lm, dh1_g, dq_s, dk_s, dv_s)
                        };
                    let o_lm_bwd = o_union_opt.as_ref().unwrap_or(o_lm);
                    let unb_chunk_sz = b.swa_window.clamp(32, 256);
                    let dq_lm = if b.attn_kind == AttnKind::MesKv {
                        if !b.pure_global {
                            Self::apply_pos_bwd(
                                b.pos_mode,
                                &mut dq_swa,
                                &mut dk_swa,
                                tape.batch,
                                tape.seq_len,
                                b.n_heads,
                                b.head_dim,
                            );
                            if b.global_key_shift && b.mes_indep_swa_ks {
                                if let Some((q_pre, k_pre, sl)) = tape.ks_tape.as_ref() {
                                    let mut dk_swa_orig = Buf::zeros(k_pre.len());
                                    let dsl = Self::apply_ks_bwd(
                                        k_pre,
                                        q_pre,
                                        sl,
                                        &dk_swa,
                                        &mut dk_swa_orig,
                                        &mut dq_swa,
                                        b.ks_use_k_prev,
                                        tape.batch,
                                        tape.seq_len,
                                        b.n_heads,
                                        b.head_dim,
                                    );
                                    let dh1_ks = backend::linear_backward(
                                        &dsl,
                                        &tape.h1,
                                        &b.ks_w,
                                        &mut g.ks_w,
                                        rows,
                                        d,
                                        b.n_heads,
                                    );
                                    dh1_g = backend::axpy(&dh1_g, &dh1_ks, 1.0);
                                    dk_swa = dk_swa_orig;
                                }
                            }
                        }
                        let qn = tape.mes_q_nope.as_ref().unwrap();
                        match mes_bwd_opt {
                            MesLoopBwdOpt::SharedRead(shared_tape, ext_gk, ext_gv) => {
                                backend::mes_kv_readonly_bwd(
                                    qn,
                                    shared_tape,
                                    o_lm_bwd,
                                    &do_lm,
                                    lse_lm,
                                    Some(ext_gk),
                                    Some(ext_gv),
                                    tape.batch,
                                    tape.seq_len,
                                    b.n_heads,
                                    b.head_dim,
                                )
                            }
                            MesLoopBwdOpt::SharedWrite(ext_gk, ext_gv) => {
                                let kn = tape.mes_k_nope.as_ref().unwrap();
                                let k_mes = tape.mes_k_mes.as_ref().unwrap();
                                let mut dk_mes = Buf::zeros(kn.len());
                                let (mut dq_mes, dbeta_logit) = backend::mes_kv_bwd_shared(
                                    qn,
                                    k_mes,
                                    &tape.v_eff,
                                    tape.mes_beta_logit.as_ref().unwrap(),
                                    tape.mes_shared_tape.as_ref().unwrap(),
                                    Some(ext_gk),
                                    Some(ext_gv),
                                    o_lm_bwd,
                                    &do_lm,
                                    lse_lm,
                                    &mut dk_mes,
                                    &mut dv_swa,
                                    tape.batch,
                                    tape.seq_len,
                                    b.n_heads,
                                    b.head_dim,
                                );
                                if let Some(s_logit) = tape.mes_shift_logit.as_ref() {
                                    let (dk_for_ks, mut dk_base) = if b.global_key_shift
                                        && !b.mes_indep_swa_ks
                                    {
                                        (backend::axpy(&dk_mes, &dk_swa, 1.0), Buf::zeros(kn.len()))
                                    } else {
                                        (dk_mes, dk_swa)
                                    };
                                    let dshift_logit = Self::apply_ks_bwd(
                                        kn,
                                        qn,
                                        s_logit,
                                        &dk_for_ks,
                                        &mut dk_base,
                                        &mut dq_mes,
                                        b.ks_use_k_prev,
                                        tape.batch,
                                        tape.seq_len,
                                        b.n_heads,
                                        b.head_dim,
                                    );
                                    dk_swa = dk_base;
                                    let dh1_shift = backend::linear_backward(
                                        &dshift_logit,
                                        &tape.h1,
                                        &b.shift_w,
                                        &mut g.shift_w,
                                        rows,
                                        d,
                                        b.n_heads,
                                    );
                                    dh1_g = backend::axpy(&dh1_g, &dh1_shift, 1.0);
                                } else {
                                    dk_swa = backend::axpy(&dk_swa, &dk_mes, 1.0);
                                }
                                if b.mes_fixed_beta.is_none() {
                                    let dh1_beta = backend::linear_backward(
                                        &dbeta_logit,
                                        &tape.h1,
                                        &b.beta_w,
                                        &mut g.beta_w,
                                        rows,
                                        d,
                                        b.n_heads,
                                    );
                                    dh1_g = backend::axpy(&dh1_g, &dh1_beta, 1.0);
                                }
                                dq_mes
                            }
                            MesLoopBwdOpt::Standard => {
                                tprof_add(tp_bsdpa, |s, ms| s.bwd_sdpa += ms);
                                let tp_bmes = tprof_mark();
                                let kn = tape.mes_k_nope.as_ref().unwrap();
                                let k_mes = tape.mes_k_mes.as_ref().unwrap();
                                let mut dk_mes = Buf::zeros(kn.len());
                                let (mut dq_mes, dbeta_logit) = backend::mes_kv_bwd(
                                    qn,
                                    k_mes,
                                    &tape.v_eff,
                                    tape.mes_beta_logit.as_ref().unwrap(),
                                    tape.mes_tape.as_ref().unwrap(),
                                    o_lm_bwd,
                                    &do_lm,
                                    lse_lm,
                                    &mut dk_mes,
                                    &mut dv_swa,
                                    tape.batch,
                                    tape.seq_len,
                                    b.n_heads,
                                    b.head_dim,
                                );
                                if let Some(s_logit) = tape.mes_shift_logit.as_ref() {
                                    let (dk_for_ks, mut dk_base) = if b.global_key_shift
                                        && !b.mes_indep_swa_ks
                                    {
                                        (backend::axpy(&dk_mes, &dk_swa, 1.0), Buf::zeros(kn.len()))
                                    } else {
                                        (dk_mes, dk_swa)
                                    };
                                    let dshift_logit = Self::apply_ks_bwd(
                                        kn,
                                        qn,
                                        s_logit,
                                        &dk_for_ks,
                                        &mut dk_base,
                                        &mut dq_mes,
                                        b.ks_use_k_prev,
                                        tape.batch,
                                        tape.seq_len,
                                        b.n_heads,
                                        b.head_dim,
                                    );
                                    dk_swa = dk_base;
                                    let dh1_shift = backend::linear_backward(
                                        &dshift_logit,
                                        &tape.h1,
                                        &b.shift_w,
                                        &mut g.shift_w,
                                        rows,
                                        d,
                                        b.n_heads,
                                    );
                                    dh1_g = backend::axpy(&dh1_g, &dh1_shift, 1.0);
                                } else {
                                    dk_swa = backend::axpy(&dk_swa, &dk_mes, 1.0);
                                }
                                if b.mes_fixed_beta.is_none() {
                                    let dh1_beta = backend::linear_backward(
                                        &dbeta_logit,
                                        &tape.h1,
                                        &b.beta_w,
                                        &mut g.beta_w,
                                        rows,
                                        d,
                                        b.n_heads,
                                    );
                                    dh1_g = backend::axpy(&dh1_g, &dh1_beta, 1.0);
                                }
                                tprof_add(tp_bmes, |s, ms| s.bwd_mes += ms);
                                dq_mes
                            }
                        }
                    } else if b.attn_kind == AttnKind::KvMergeUnb {
                        let kb = tape.kb.as_ref().unwrap();
                        let vb = tape.vb.as_ref().unwrap();
                        backend::rope_backward_inplace_batched(
                            &mut dq_swa,
                            tape.batch,
                            tape.seq_len,
                            b.n_heads,
                            b.head_dim,
                            0,
                            10000.0,
                        );
                        backend::rope_backward_inplace_batched(
                            &mut dk_swa,
                            tape.batch,
                            tape.seq_len,
                            b.n_heads,
                            b.head_dim,
                            0,
                            10000.0,
                        );
                        let mut qn = Buf::uninit(tape.q_rot.len());
                        qn.copy_range_from(0, &tape.q_rot, 0, tape.q_rot.len());
                        let mut kn = Buf::uninit(tape.k_rot.len());
                        kn.copy_range_from(0, &tape.k_rot, 0, tape.k_rot.len());
                        backend::rope_backward_inplace_batched(
                            &mut qn,
                            tape.batch,
                            tape.seq_len,
                            b.n_heads,
                            b.head_dim,
                            0,
                            10000.0,
                        );
                        backend::rope_backward_inplace_batched(
                            &mut kn,
                            tape.batch,
                            tape.seq_len,
                            b.n_heads,
                            b.head_dim,
                            0,
                            10000.0,
                        );
                        if let Some((fbk, fbv, fbs, bcap)) = stateful_final_bank {
                            backend::kvmerge_unb_stateful_bwd(
                                &qn,
                                &kn,
                                &tape.v_eff,
                                fbk,
                                fbv,
                                fbs,
                                tape.kv_assign.as_ref().unwrap(),
                                kb,
                                vb,
                                o_lm,
                                &do_lm,
                                lse_lm,
                                &mut dk_swa,
                                &mut dv_swa,
                                tape.batch,
                                tape.seq_len,
                                b.n_heads,
                                b.head_dim,
                                unb_chunk_sz,
                                bcap,
                            )
                        } else {
                            backend::kvmerge_unb_bwd(
                                &qn,
                                &kn,
                                &tape.v_eff,
                                tape.kv_assign.as_ref().unwrap(),
                                kb,
                                vb,
                                o_lm,
                                &do_lm,
                                lse_lm,
                                &mut dk_swa,
                                &mut dv_swa,
                                tape.batch,
                                tape.seq_len,
                                b.n_heads,
                                b.head_dim,
                                unb_chunk_sz,
                            )
                        }
                    } else if b.attn_kind == AttnKind::KvMergeDsca {
                        let kb = tape.kb.as_ref().unwrap();
                        let vb = tape.vb.as_ref().unwrap();
                        backend::rope_backward_inplace_batched(
                            &mut dq_swa,
                            tape.batch,
                            tape.seq_len,
                            b.n_heads,
                            b.head_dim,
                            0,
                            10000.0,
                        );
                        backend::rope_backward_inplace_batched(
                            &mut dk_swa,
                            tape.batch,
                            tape.seq_len,
                            b.n_heads,
                            b.head_dim,
                            0,
                            10000.0,
                        );
                        let qn = backend::unpack_bf16(tape.q_nope.as_ref().unwrap());
                        backend::kvmerge_attn_bwd(
                            &qn,
                            kb,
                            vb,
                            tape.kv_bank_s.as_ref().unwrap(),
                            tape.kv_bank_pos.as_ref().unwrap(),
                            tape.kv_assign.as_ref().unwrap(),
                            o_lm,
                            &do_lm,
                            lse_lm,
                            &mut dk_swa,
                            &mut dv_swa,
                            tape.batch,
                            tape.seq_len,
                            b.n_heads,
                            b.head_dim,
                            64,
                        )
                    } else if b.attn_kind == AttnKind::LiftingDsca {
                        let kb = tape.kb.as_ref().unwrap();
                        let vb = tape.vb.as_ref().unwrap();
                        backend::lifting_landmark_attn_bwd(
                            &tape.q_rot,
                            &tape.k_rot,
                            &tape.v_eff,
                            kb,
                            vb,
                            tape.pi_lift.as_ref().unwrap(),
                            &b.lift_w,
                            &b.lift_gamma,
                            o_lm,
                            &do_lm,
                            lse_lm,
                            &mut dk_swa,
                            &mut dv_swa,
                            &mut g.lift_w,
                            &mut g.lift_pos,
                            &mut g.lift_gamma,
                            tape.batch,
                            tape.seq_len,
                            b.n_heads,
                            b.head_dim,
                            b.blk_sz,
                        )
                    } else {
                        let kb = tape.kb.as_ref().unwrap();
                        let vb = tape.vb.as_ref().unwrap();
                        backend::landmark_attn_bwd(
                            &tape.q_rot,
                            kb,
                            vb,
                            o_lm,
                            &do_lm,
                            lse_lm,
                            &mut dk_swa,
                            &mut dv_swa,
                            tape.batch,
                            tape.seq_len,
                            b.n_heads,
                            b.head_dim,
                            b.blk_sz,
                        )
                    };
                    let dq = backend::axpy(&dq_swa, &dq_lm, 1.0);
                    (dq, dk_swa, dv_swa, Some(dh1_g))
                }
            }
        };

        if !is_std_mes {
            tprof_add(tp_bsdpa, |s, ms| s.bwd_sdpa += ms);
        }
        let tp_bqkv = tprof_mark();
        if !b.swa_only
            && b.attn_kind != AttnKind::KvMergeDsca
            && b.attn_kind != AttnKind::KvMergeUnb
            && b.attn_kind != AttnKind::MesKv
            && b.attn_kind != AttnKind::Gdn
        {
            Self::apply_pos_bwd(
                b.pos_mode,
                &mut dq_rot,
                &mut dk_rot,
                tape.batch,
                tape.seq_len,
                b.n_heads,
                b.head_dim,
            );
        }
        if let Some((q_pre, k_pre, sl)) = tape.ks_tape.as_ref() {
            if b.attn_kind == AttnKind::FullCausal
                || b.swa_only
                || (b.attn_kind == AttnKind::Gdn && b.gdn_fair_swa_ks && !b.pure_global)
            {
                let mut dk_orig = Buf::zeros(k_pre.len());
                let dshift_logit = Self::apply_ks_bwd(
                    k_pre,
                    q_pre,
                    sl,
                    &dk_rot,
                    &mut dk_orig,
                    &mut dq_rot,
                    b.ks_use_k_prev,
                    tape.batch,
                    tape.seq_len,
                    b.n_heads,
                    b.head_dim,
                );
                let dh1_ks = backend::linear_backward(
                    &dshift_logit,
                    &tape.h1,
                    &b.ks_w,
                    &mut g.ks_w,
                    rows,
                    d,
                    b.n_heads,
                );
                dh1_gates = Some(match dh1_gates {
                    Some(prev) => backend::axpy(&prev, &dh1_ks, 1.0),
                    None => dh1_ks,
                });
                dk_rot = dk_orig;
            }
        }

        let mut dq_raw = backend::rmsnorm_backward(
            &tape.q_raw,
            &b.q_norm,
            &dq_rot,
            &mut g.q_norm,
            rows * b.n_heads,
            b.head_dim,
            1e-6,
        );
        let mut dk_raw = backend::rmsnorm_backward(
            &tape.k_raw,
            &b.k_norm,
            &dk_rot,
            &mut g.k_norm,
            rows * b.n_heads,
            b.head_dim,
            1e-6,
        );
        if let Some(ref extra) = gdn_dq_raw_extra {
            dq_raw = backend::axpy(&dq_raw, extra, 1.0);
        }
        if let Some(ref extra) = gdn_dk_raw_extra {
            dk_raw = backend::axpy(&dk_raw, extra, 1.0);
        }

        let mut dv_raw = if let Some(v1) = v_first {
            let dv1 = backend::scaled_diff_backward(
                v1,
                &tape.v_raw,
                &b.v_res_alpha,
                &dv_eff,
                &mut g.v_res_alpha,
                rows,
                d,
            );
            if let Some(acc) = dv_first_acc.as_deref_mut() {
                let summed = backend::axpy(acc, &dv1, 1.0);
                *acc = summed;
            }
            backend::axpy(&dv_eff, &dv1, -1.0)
        } else {
            dv_eff
        };
        if let Some(dv_in) = dv_first_in {
            dv_raw = backend::axpy(&dv_raw, dv_in, 1.0);
        }

        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
        let mut dh1 =
            backend::linear_backward(&dqkv, &tape.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
        if let Some(dh1_g) = dh1_gates {
            dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
        }
        let dx_norm =
            backend::rmsnorm_backward(&tape.x, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        let dx_out = backend::axpy(&dx1, &dx_norm, 1.0);
        tprof_add(tp_bqkv, |s, ms| s.bwd_qkv += ms);
        dx_out
    }
}
