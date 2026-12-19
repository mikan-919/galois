#[allow(unused_imports)]
use super::*;

impl DsBlock {
    pub(crate) fn backward(
        &mut self,
        dx_out: &Buf,
        tp: &DsBlockTape,
        ds_ckpt_from_next: Option<&Buf>,
        d: usize,
        h: usize,
    ) -> (Buf, Option<Buf>) {
        let rows = tp.rows;
        let batch = tp.batch;
        let seq_len = tp.seq_len;
        let hd = d / h;
        let ug = unit_l2_gamma(hd);

        // Backward through Sandwich FFN
        let df2 = backend::rmsnorm_backward(
            &tp.f2,
            &self.post_norm2.w,
            dx_out,
            &mut self.post_norm2.g,
            rows,
            d,
            1e-6,
        );
        let df_act = backend::linear_backward(
            &df2,
            &tp.f_act,
            &self.ffn_w2.w,
            &mut self.ffn_w2.g,
            rows,
            self.ffn_d,
            d,
        );
        let df1 = backend::relu2_backward(&tp.f1, &df_act);
        let dh2 = backend::linear_backward(
            &df1,
            &tp.h2,
            &self.ffn_w1.w,
            &mut self.ffn_w1.g,
            rows,
            d,
            self.ffn_d,
        );
        let dx_mid_n = backend::rmsnorm_backward(
            &tp.x_mid,
            &self.norm2.w,
            &dh2,
            &mut self.norm2.g,
            rows,
            d,
            1e-6,
        );
        let dx_mid = backend::axpy(dx_out, &dx_mid_n, 1.0);

        // Backward through Sandwich Mixer projection
        let do_proj = backend::rmsnorm_backward(
            &tp.o_proj,
            &self.post_norm1.w,
            &dx_mid,
            &mut self.post_norm1.g,
            rows,
            d,
            1e-6,
        );
        let do_gated = backend::linear_backward(
            &do_proj,
            &tp.o_gated,
            &self.o_w.w,
            &mut self.o_w.g,
            rows,
            d,
            d,
        );

        let (dh1, dprev_ckpt_out) = match (&self.tier, &tp.tier_tape) {
            (
                DsTier::DeltaFlow {
                    qaks_mode,
                    use_stateflow,
                },
                DsTierTape::DeltaFlow {
                    qkv_lin,
                    qkv_conv,
                    q_pre,
                    k_pre,
                    v_pre,
                    q_normed,
                    k_normed,
                    k_eff,
                    k_inv,
                    gv,
                    alpha,
                    beta_sig,
                    prev_s_ckpt,
                    df_out,
                    o_norm,
                    g_out,
                },
            ) => {
                let (do_norm, dg_out) = backend::mul_silu_bwd(o_norm, g_out, &do_gated);
                let dh1_g = backend::linear_backward(
                    &dg_out,
                    &tp.h1,
                    &self.w_gate.w,
                    &mut self.w_gate.g,
                    rows,
                    d,
                    d,
                );
                let do_raw = backend::rmsnorm_backward(
                    &df_out.out,
                    &self.out_norm.w,
                    &do_norm,
                    &mut self.out_norm.g,
                    rows * h,
                    hd,
                    1e-6,
                );

                let k_for_df = k_eff.as_ref().unwrap_or(k_normed);
                let (gf_w, gf_g) = if *use_stateflow && prev_s_ckpt.is_some() {
                    let p = self.gamma_flow.as_mut().unwrap();
                    (Some(&p.w), Some(&mut p.g))
                } else {
                    (None, None)
                };
                // Take temporary clone of gamma_flow.w to avoid simultaneous borrow
                let gf_w_clone = gf_w.map(clone_buf);
                let dgf_mut = if *use_stateflow && prev_s_ckpt.is_some() {
                    Some(&mut self.gamma_flow.as_mut().unwrap().g)
                } else {
                    let _ = gf_g;
                    None
                };

                let mut df_grads = backend::ds11_deltaflow_bwd(
                    q_normed,
                    k_for_df,
                    v_pre,
                    alpha,
                    beta_sig,
                    prev_s_ckpt.as_ref(),
                    gf_w_clone.as_ref(),
                    &df_out.s_ckpt,
                    &df_out.res_norm,
                    &do_raw,
                    None,
                    None,
                    ds_ckpt_from_next,
                    dgf_mut,
                    batch,
                    seq_len,
                    h,
                    hd,
                );

                let mut dh1_qaks = None;
                let dk_normed = match *qaks_mode {
                    1 => {
                        let th = self.qaks_p.as_mut().unwrap();
                        backend::ds11_qaks_shift_bwd_accum(
                            k_normed,
                            q_normed,
                            k_eff.as_ref().unwrap(),
                            k_inv.as_ref().unwrap(),
                            &th.w,
                            &df_grads.dk,
                            &mut df_grads.dq,
                            &mut th.g,
                            batch,
                            seq_len,
                            h,
                            hd,
                        )
                    }
                    2 => {
                        let w_gv = self.qaks_p.as_mut().unwrap();
                        let (dk, dgv) = backend::ds11_qaks_swiglu_bwd_accum(
                            k_normed,
                            q_normed,
                            k_eff.as_ref().unwrap(),
                            k_inv.as_ref().unwrap(),
                            gv.as_ref().unwrap(),
                            &df_grads.dk,
                            &mut df_grads.dq,
                            batch,
                            seq_len,
                            h,
                            hd,
                        );
                        dh1_qaks = Some(backend::linear_backward(
                            &dgv,
                            &tp.h1,
                            &w_gv.w,
                            &mut w_gv.g,
                            rows,
                            d,
                            2 * h,
                        ));
                        dk
                    }
                    _ => df_grads.dk,
                };

                let da_log = backend::sigmoid_bias_bwd(
                    alpha,
                    &df_grads.dalpha_sig,
                    &mut self.b_a.as_mut().unwrap().g,
                    rows,
                    h,
                );
                let wa = self.w_a.as_mut().unwrap();
                let dh1_a = backend::linear_backward(&da_log, &tp.h1, &wa.w, &mut wa.g, rows, d, h);

                let db_log = backend::sigmoid_bias_bwd(
                    beta_sig,
                    &df_grads.dbeta_sig,
                    &mut self.b_b.as_mut().unwrap().g,
                    rows,
                    h,
                );
                let wb = self.w_b.as_mut().unwrap();
                let dh1_b = backend::linear_backward(&db_log, &tp.h1, &wb.w, &mut wb.g, rows, d, h);

                let mut dummy_g = Buf::zeros(hd);
                let dq_pre = backend::rmsnorm_backward(
                    q_pre,
                    &ug,
                    &df_grads.dq,
                    &mut dummy_g,
                    rows * h,
                    hd,
                    1e-6,
                );
                let dk_pre = backend::rmsnorm_backward(
                    k_pre,
                    &ug,
                    &dk_normed,
                    &mut dummy_g,
                    rows * h,
                    hd,
                    1e-6,
                );
                let dqkv_act = backend::qkv_merge(&dq_pre, &dk_pre, &df_grads.dv, rows, d);
                let dqkv_conv = backend::silu_backward(qkv_conv, &dqkv_act);
                let cw = self.conv4_w.as_mut().unwrap();
                let dqkv_lin = backend::canon4_bwd_batched(
                    qkv_lin,
                    &cw.w,
                    &dqkv_conv,
                    &mut cw.g,
                    batch,
                    seq_len,
                    3 * d,
                );

                let mut dh1 = backend::linear_backward(
                    &dqkv_lin,
                    &tp.h1,
                    &self.w_qkv.w,
                    &mut self.w_qkv.g,
                    rows,
                    d,
                    3 * d,
                );
                dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
                dh1 = backend::axpy(&dh1, &dh1_a, 1.0);
                dh1 = backend::axpy(&dh1, &dh1_b, 1.0);
                if let Some(ref dhq) = dh1_qaks {
                    dh1 = backend::axpy(&dh1, dhq, 1.0);
                }
                (dh1, df_grads.dprev_s_ckpt)
            }
            (
                DsTier::SynapseCore,
                DsTierTape::SynapseCore {
                    qkv_lin,
                    qkv_conv,
                    q_pre,
                    k_pre,
                    v_pre,
                    q_normed,
                    k_normed,
                    alpha,
                    eta_sig,
                    sc_out,
                    w_ckpt,
                    o_norm,
                    g_out,
                },
            ) => {
                let (do_norm, dg_out) = backend::mul_silu_bwd(o_norm, g_out, &do_gated);
                let dh1_g = backend::linear_backward(
                    &dg_out,
                    &tp.h1,
                    &self.w_gate.w,
                    &mut self.w_gate.g,
                    rows,
                    d,
                    d,
                );
                let do_raw = backend::rmsnorm_backward(
                    sc_out,
                    &self.out_norm.w,
                    &do_norm,
                    &mut self.out_norm.g,
                    rows * h,
                    hd,
                    1e-6,
                );

                let w0_p = self.w0_ttt.as_mut().unwrap();
                let (dq_n, dk_n, dv_p, dal, det) = backend::ds11_synapse_ttt_bwd(
                    q_normed,
                    k_normed,
                    v_pre,
                    alpha,
                    eta_sig,
                    &w0_p.w,
                    w_ckpt,
                    &do_raw,
                    &mut w0_p.g,
                    batch,
                    seq_len,
                    h,
                    hd,
                );

                let da_log = backend::sigmoid_bias_bwd(
                    alpha,
                    &dal,
                    &mut self.b_a.as_mut().unwrap().g,
                    rows,
                    h,
                );
                let wa = self.w_a.as_mut().unwrap();
                let dh1_a = backend::linear_backward(&da_log, &tp.h1, &wa.w, &mut wa.g, rows, d, h);

                let de_log = backend::sigmoid_bias_bwd(
                    eta_sig,
                    &det,
                    &mut self.b_b.as_mut().unwrap().g,
                    rows,
                    h,
                );
                let wb = self.w_b.as_mut().unwrap();
                let dh1_e = backend::linear_backward(&de_log, &tp.h1, &wb.w, &mut wb.g, rows, d, h);

                let mut dummy_g = Buf::zeros(hd);
                let dq_pre =
                    backend::rmsnorm_backward(q_pre, &ug, &dq_n, &mut dummy_g, rows * h, hd, 1e-6);
                let dk_pre =
                    backend::rmsnorm_backward(k_pre, &ug, &dk_n, &mut dummy_g, rows * h, hd, 1e-6);
                let dqkv_act = backend::qkv_merge(&dq_pre, &dk_pre, &dv_p, rows, d);
                let dqkv_conv = backend::silu_backward(qkv_conv, &dqkv_act);
                let cw = self.conv4_w.as_mut().unwrap();
                let dqkv_lin = backend::canon4_bwd_batched(
                    qkv_lin,
                    &cw.w,
                    &dqkv_conv,
                    &mut cw.g,
                    batch,
                    seq_len,
                    3 * d,
                );

                let mut dh1 = backend::linear_backward(
                    &dqkv_lin,
                    &tp.h1,
                    &self.w_qkv.w,
                    &mut self.w_qkv.g,
                    rows,
                    d,
                    3 * d,
                );
                dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
                dh1 = backend::axpy(&dh1, &dh1_a, 1.0);
                dh1 = backend::axpy(&dh1, &dh1_e, 1.0);
                (dh1, ds_ckpt_from_next.map(clone_buf))
            }
            (
                DsTier::MPersist { qaks_mode },
                DsTierTape::MPersist {
                    q_pre,
                    k_pre,
                    v_pre,
                    q_normed,
                    k_normed,
                    k_eff,
                    k_inv,
                    mp_out,
                    mp_tape,
                    o_norm,
                    g_out,
                },
            ) => {
                let (do_norm, dg_out) = backend::mul_silu_bwd(o_norm, g_out, &do_gated);
                let dh1_g = backend::linear_backward(
                    &dg_out,
                    &tp.h1,
                    &self.w_gate.w,
                    &mut self.w_gate.g,
                    rows,
                    d,
                    d,
                );
                let do_raw = backend::rmsnorm_backward(
                    mp_out,
                    &self.out_norm.w,
                    &do_norm,
                    &mut self.out_norm.g,
                    rows * h,
                    hd,
                    1e-6,
                );

                let k_for_mp = k_eff.as_ref().unwrap_or(k_normed);
                let ws_w = clone_buf(&self.w_surp.as_ref().unwrap().w);
                let bs_w = clone_buf(&self.b_surp.as_ref().unwrap().w);
                let (mut dq_n, dk_mp, dv_p) = backend::ds11_mpersist_bwd(
                    q_normed,
                    k_for_mp,
                    v_pre,
                    &ws_w,
                    &bs_w,
                    None,
                    mp_tape,
                    &do_raw,
                    None,
                    None,
                    &mut self.k0_slot.as_mut().unwrap().g,
                    &mut self.v0_slot.as_mut().unwrap().g,
                    &mut self.w_surp.as_mut().unwrap().g,
                    &mut self.b_surp.as_mut().unwrap().g,
                    1.0,
                    batch,
                    seq_len,
                    h,
                    hd,
                );

                let dk_n = if *qaks_mode == 1 {
                    let th = self.qaks_p.as_mut().unwrap();
                    backend::ds11_qaks_shift_bwd_accum(
                        k_normed,
                        q_normed,
                        k_eff.as_ref().unwrap(),
                        k_inv.as_ref().unwrap(),
                        &th.w,
                        &dk_mp,
                        &mut dq_n,
                        &mut th.g,
                        batch,
                        seq_len,
                        h,
                        hd,
                    )
                } else {
                    dk_mp
                };

                let mut dummy_g = Buf::zeros(hd);
                let dq_pre =
                    backend::rmsnorm_backward(q_pre, &ug, &dq_n, &mut dummy_g, rows * h, hd, 1e-6);
                let dk_pre =
                    backend::rmsnorm_backward(k_pre, &ug, &dk_n, &mut dummy_g, rows * h, hd, 1e-6);
                let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv_p, rows, d);
                let dh1_qkv = backend::linear_backward(
                    &dqkv,
                    &tp.h1,
                    &self.w_qkv.w,
                    &mut self.w_qkv.g,
                    rows,
                    d,
                    3 * d,
                );
                let dh1 = backend::axpy(&dh1_qkv, &dh1_g, 1.0);
                (dh1, ds_ckpt_from_next.map(clone_buf))
            }
            _ => unreachable!(),
        };

        let dx_in_n = backend::rmsnorm_backward(
            &tp.x_in,
            &self.norm1.w,
            &dh1,
            &mut self.norm1.g,
            rows,
            d,
            1e-6,
        );
        let dx_in = backend::axpy(&dx_mid, &dx_in_n, 1.0);
        (dx_in, dprev_ckpt_out)
    }
}

// =============================================================================
// Y-Axis: Strictly Causal DeltaStream-Hourglass (S = 4, outer = 2, Theorem 5)
// =============================================================================

pub(crate) fn hourglass_downsample_s4_fwd(x: &Buf, batch: usize, seq_len: usize, d: usize) -> Buf {
    assert_eq!(seq_len % 4, 0);
    let tc = seq_len / 4;
    let src = x.to_vec();
    let mut dst = vec![0.0f32; batch * tc * d];
    for b in 0..batch {
        for m in 0..tc {
            let out_off = (b * tc + m) * d;
            for u in 0..4 {
                let in_off = (b * seq_len + (4 * m + u)) * d;
                for i in 0..d {
                    dst[out_off + i] += 0.25 * src[in_off + i];
                }
            }
        }
    }
    Buf::from_slice(&dst)
}

pub(crate) fn hourglass_downsample_s4_bwd(dc: &Buf, batch: usize, seq_len: usize, d: usize) -> Buf {
    let tc = seq_len / 4;
    let src = dc.to_vec();
    let mut dst = vec![0.0f32; batch * seq_len * d];
    for b in 0..batch {
        for m in 0..tc {
            let in_off = (b * tc + m) * d;
            for u in 0..4 {
                let out_off = (b * seq_len + (4 * m + u)) * d;
                for i in 0..d {
                    dst[out_off + i] = 0.25 * src[in_off + i];
                }
            }
        }
    }
    Buf::from_slice(&dst)
}

/// Lean Theorem 5 `causalUpsampleBlock(4, t)`:
///   `t >= 4 => Some(t / 4 - 1)`, `t < 4 => None (0)` -> strictly `j < (t / 4) * 4 <= t`.
pub(crate) fn hourglass_shifted_upsample_s4_fwd(
    c: &Buf,
    batch: usize,
    seq_len: usize,
    d: usize,
) -> Buf {
    let tc = seq_len / 4;
    let src = c.to_vec();
    let mut dst = vec![0.0f32; batch * seq_len * d];
    for b in 0..batch {
        for t in 4..seq_len {
            let m = t / 4 - 1;
            let in_off = (b * tc + m) * d;
            let out_off = (b * seq_len + t) * d;
            dst[out_off..out_off + d].copy_from_slice(&src[in_off..in_off + d]);
        }
    }
    Buf::from_slice(&dst)
}

pub(crate) fn hourglass_shifted_upsample_s4_bwd(
    dy: &Buf,
    batch: usize,
    seq_len: usize,
    d: usize,
) -> Buf {
    let tc = seq_len / 4;
    let src = dy.to_vec();
    let mut dst = vec![0.0f32; batch * tc * d];
    for b in 0..batch {
        for t in 4..seq_len {
            let m = t / 4 - 1;
            let in_off = (b * seq_len + t) * d;
            let out_off = (b * tc + m) * d;
            for i in 0..d {
                dst[out_off + i] += src[in_off + i];
            }
        }
    }
    Buf::from_slice(&dst)
}
