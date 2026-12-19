#[allow(unused_imports)]
use super::*;

// =============================================================================
// LiftingMLP & CausalLiftingStage Training State
// =============================================================================

pub struct LiftingMLPGrads {
    pub norm: Buf,
    pub w1: Buf,
    pub w2: Buf,
}

impl LiftingMLPGrads {
    pub fn zeros_like(m: &LiftingMLP) -> Self {
        Self {
            norm: Buf::zeros(m.norm.len()),
            w1: Buf::zeros(m.w1.len()),
            w2: Buf::zeros(m.w2.len()),
        }
    }
    pub fn zero_fill(&mut self) {
        self.norm.zero_fill();
        self.w1.zero_fill();
        self.w2.zero_fill();
    }
}

pub struct LiftingMLPOpt {
    pub m: LiftingMLPGrads,
    pub v: LiftingMLPGrads,
}

impl LiftingMLPOpt {
    pub fn new(mlp: &LiftingMLP) -> Self {
        Self {
            m: LiftingMLPGrads::zeros_like(mlp),
            v: LiftingMLPGrads::zeros_like(mlp),
        }
    }
    pub fn step(
        &mut self,
        mlp: &mut LiftingMLP,
        g: &LiftingMLPGrads,
        lr: f32,
        wd: f32,
        step: usize,
        gscale: f32,
    ) {
        let (b1, b2, eps) = (0.9, 0.95, 1e-8);
        backend::adamw_step(
            &mut mlp.norm,
            &g.norm,
            &mut self.m.norm,
            &mut self.v.norm,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        backend::adamw_step(
            &mut mlp.w1,
            &g.w1,
            &mut self.m.w1,
            &mut self.v.w1,
            lr,
            b1,
            b2,
            eps,
            wd,
            step,
            gscale,
        );
        backend::adamw_step(
            &mut mlp.w2,
            &g.w2,
            &mut self.m.w2,
            &mut self.v.w2,
            lr,
            b1,
            b2,
            eps,
            wd,
            step,
            gscale,
        );
    }
}

pub(crate) struct LiftingMLPTape {
    pub(crate) x: Buf,
    pub(crate) h: Buf,
    pub(crate) pre_silu: Buf,
    pub(crate) post_silu: Buf,
    pub(crate) rows: usize,
}

pub(crate) fn lifting_mlp_fwd_train(
    mlp: &LiftingMLP,
    x: &Buf,
    rows: usize,
) -> (Buf, LiftingMLPTape) {
    let h = backend::rmsnorm(x, &mlp.norm, rows, mlp.dim, 1e-6);
    let pre_silu = backend::linear(&h, &mlp.w1, rows, mlp.dim, mlp.bottleneck);
    let mut post_silu = Buf::uninit(pre_silu.len());
    post_silu.copy_range_from(0, &pre_silu, 0, pre_silu.len());
    backend::silu_inplace(&mut post_silu);
    let out = backend::linear(&post_silu, &mlp.w2, rows, mlp.bottleneck, mlp.dim);
    let mut xc = Buf::uninit(x.len());
    xc.copy_range_from(0, x, 0, x.len());
    (
        out,
        LiftingMLPTape {
            x: xc,
            h,
            pre_silu,
            post_silu,
            rows,
        },
    )
}

pub(crate) fn lifting_mlp_bwd(
    mlp: &LiftingMLP,
    tape: &LiftingMLPTape,
    dout: &Buf,
    g: &mut LiftingMLPGrads,
) -> Buf {
    let dpost = backend::linear_backward(
        dout,
        &tape.post_silu,
        &mlp.w2,
        &mut g.w2,
        tape.rows,
        mlp.bottleneck,
        mlp.dim,
    );
    let dpre = backend::silu_backward(&tape.pre_silu, &dpost);
    let dh = backend::linear_backward(
        &dpre,
        &tape.h,
        &mlp.w1,
        &mut g.w1,
        tape.rows,
        mlp.dim,
        mlp.bottleneck,
    );
    backend::rmsnorm_backward(
        &tape.x,
        &mlp.norm,
        &dh,
        &mut g.norm,
        tape.rows,
        mlp.dim,
        1e-6,
    )
}

/// Tape for Dual-Scale Coarse FFN Recycling on the high-frequency detail stream.
pub(crate) struct RecycledFFNTape {
    pub(crate) detail: Buf,
    pub(crate) hd: Buf,
    pub(crate) ab: Buf,
    pub(crate) sw: Buf,
    pub(crate) mlp: Buf,
    pub(crate) rows: usize,
}

pub struct LiftingStageGrads {
    pub phase_init: Buf,
    pub predict: LiftingMLPGrads,
    pub update: LiftingMLPGrads,
    pub detail_mlp: LiftingMLPGrads,
    pub detail_norm: Buf,
    pub detail_scale: Buf,
    pub local_conv_w: Buf,
    pub local_scale: Buf,
    pub even_bias: Buf,
    pub odd_bias: Buf,
    pub coarse_scale: Buf,
    pub even_gate: Buf,
    pub coarse_blocks: Vec<BlockGrads>,
    pub sub_stage: Option<Box<LiftingStageGrads>>,
}

impl LiftingStageGrads {
    pub fn zeros_like(s: &CausalLiftingStage) -> Self {
        Self {
            phase_init: Buf::zeros(s.phase_init.len()),
            predict: LiftingMLPGrads::zeros_like(&s.predict),
            update: LiftingMLPGrads::zeros_like(&s.update),
            detail_mlp: LiftingMLPGrads::zeros_like(&s.detail_mlp),
            detail_norm: Buf::zeros(s.detail_norm.len()),
            detail_scale: Buf::zeros(s.detail_scale.len()),
            local_conv_w: Buf::zeros(s.local_conv_w.len()),
            local_scale: Buf::zeros(s.local_scale.len()),
            even_bias: Buf::zeros(s.even_bias.len()),
            odd_bias: Buf::zeros(s.odd_bias.len()),
            coarse_scale: Buf::zeros(s.coarse_scale.len()),
            even_gate: Buf::zeros(s.even_gate.len()),
            coarse_blocks: s.coarse_blocks.iter().map(BlockGrads::zeros_like).collect(),
            sub_stage: s
                .sub_stage
                .as_deref()
                .map(|sub| Box::new(Self::zeros_like(sub))),
        }
    }
    pub fn zero_fill(&mut self) {
        self.phase_init.zero_fill();
        self.predict.zero_fill();
        self.update.zero_fill();
        self.detail_mlp.zero_fill();
        self.detail_norm.zero_fill();
        self.detail_scale.zero_fill();
        self.local_conv_w.zero_fill();
        self.local_scale.zero_fill();
        self.even_bias.zero_fill();
        self.odd_bias.zero_fill();
        self.coarse_scale.zero_fill();
        self.even_gate.zero_fill();
        for b in &mut self.coarse_blocks {
            b.zero_fill();
        }
        if let Some(sub) = &mut self.sub_stage {
            sub.zero_fill();
        }
    }
}

pub struct LiftingStageOpt {
    pub m_pinit: Buf,
    pub v_pinit: Buf,
    pub predict: LiftingMLPOpt,
    pub update: LiftingMLPOpt,
    pub detail_mlp: LiftingMLPOpt,
    pub m_dnorm: Buf,
    pub v_dnorm: Buf,
    pub m_dscale: Buf,
    pub v_dscale: Buf,
    pub m_conv: Buf,
    pub v_conv: Buf,
    pub m_lscale: Buf,
    pub v_lscale: Buf,
    pub m_eb: Buf,
    pub v_eb: Buf,
    pub m_ob: Buf,
    pub v_ob: Buf,
    pub m_cs: Buf,
    pub v_cs: Buf,
    pub m_eg: Buf,
    pub v_eg: Buf,
    pub coarse_blocks: Vec<BlockOpt>,
    pub sub_stage: Option<Box<LiftingStageOpt>>,
}

impl LiftingStageOpt {
    pub fn new(s: &CausalLiftingStage) -> Self {
        Self {
            m_pinit: Buf::zeros(s.phase_init.len()),
            v_pinit: Buf::zeros(s.phase_init.len()),
            predict: LiftingMLPOpt::new(&s.predict),
            update: LiftingMLPOpt::new(&s.update),
            detail_mlp: LiftingMLPOpt::new(&s.detail_mlp),
            m_dnorm: Buf::zeros(s.detail_norm.len()),
            v_dnorm: Buf::zeros(s.detail_norm.len()),
            m_dscale: Buf::zeros(s.detail_scale.len()),
            v_dscale: Buf::zeros(s.detail_scale.len()),
            m_conv: Buf::zeros(s.local_conv_w.len()),
            v_conv: Buf::zeros(s.local_conv_w.len()),
            m_lscale: Buf::zeros(s.local_scale.len()),
            v_lscale: Buf::zeros(s.local_scale.len()),
            m_eb: Buf::zeros(s.even_bias.len()),
            v_eb: Buf::zeros(s.even_bias.len()),
            m_ob: Buf::zeros(s.odd_bias.len()),
            v_ob: Buf::zeros(s.odd_bias.len()),
            m_cs: Buf::zeros(s.coarse_scale.len()),
            v_cs: Buf::zeros(s.coarse_scale.len()),
            m_eg: Buf::zeros(s.even_gate.len()),
            v_eg: Buf::zeros(s.even_gate.len()),
            coarse_blocks: s.coarse_blocks.iter().map(BlockOpt::new).collect(),
            sub_stage: s.sub_stage.as_deref().map(|sub| Box::new(Self::new(sub))),
        }
    }

    pub fn step(
        &mut self,
        s: &mut CausalLiftingStage,
        g: &LiftingStageGrads,
        lr: f32,
        wd: f32,
        step: usize,
        gscale: f32,
    ) {
        let (b1, b2, eps) = (0.9, 0.95, 1e-8);
        backend::adamw_step(
            &mut s.phase_init,
            &g.phase_init,
            &mut self.m_pinit,
            &mut self.v_pinit,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        self.predict
            .step(&mut s.predict, &g.predict, lr, wd, step, gscale);
        self.update
            .step(&mut s.update, &g.update, lr, wd, step, gscale);
        if s.use_detail_mlp {
            self.detail_mlp
                .step(&mut s.detail_mlp, &g.detail_mlp, lr, wd, step, gscale);
        }
        if s.recycle_detail_ffn {
            backend::adamw_step(
                &mut s.detail_norm,
                &g.detail_norm,
                &mut self.m_dnorm,
                &mut self.v_dnorm,
                lr,
                b1,
                b2,
                eps,
                0.0,
                step,
                gscale,
            );
            backend::adamw_step(
                &mut s.detail_scale,
                &g.detail_scale,
                &mut self.m_dscale,
                &mut self.v_dscale,
                lr,
                b1,
                b2,
                eps,
                0.0,
                step,
                gscale,
            );
        }
        backend::adamw_step(
            &mut s.local_conv_w,
            &g.local_conv_w,
            &mut self.m_conv,
            &mut self.v_conv,
            lr,
            b1,
            b2,
            eps,
            wd,
            step,
            gscale,
        );
        backend::adamw_step(
            &mut s.local_scale,
            &g.local_scale,
            &mut self.m_lscale,
            &mut self.v_lscale,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        backend::adamw_step(
            &mut s.even_bias,
            &g.even_bias,
            &mut self.m_eb,
            &mut self.v_eb,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        backend::adamw_step(
            &mut s.odd_bias,
            &g.odd_bias,
            &mut self.m_ob,
            &mut self.v_ob,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        backend::adamw_step(
            &mut s.coarse_scale,
            &g.coarse_scale,
            &mut self.m_cs,
            &mut self.v_cs,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        backend::adamw_step(
            &mut s.even_gate,
            &g.even_gate,
            &mut self.m_eg,
            &mut self.v_eg,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        for ((bo, b), bg) in self
            .coarse_blocks
            .iter_mut()
            .zip(s.coarse_blocks.iter_mut())
            .zip(g.coarse_blocks.iter())
        {
            bo.step(b, bg, lr, wd, step, gscale);
        }
        if let (Some(so), Some(sub), Some(sg)) =
            (&mut self.sub_stage, &mut s.sub_stage, &g.sub_stage)
        {
            so.step(sub, sg, lr, wd, step, gscale);
        }
    }
}

pub struct LiftingStageTape {
    pub(crate) x_in: Buf,
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
    pub(crate) orig_seq_len: usize,
    pub(crate) eff_phase: usize,
    pub(crate) n_pairs: usize,
    pub(crate) has_tail: bool,
    pub(crate) fwd_p_tape: Option<LiftingMLPTape>,
    pub(crate) fwd_u_tape: Option<LiftingMLPTape>,
    pub(crate) detail_tape: Option<LiftingMLPTape>,
    pub(crate) recycled_ffn_tape: Option<RecycledFFNTape>,
    pub(crate) coarse: Option<Buf>,
    pub(crate) coarse_block_tapes: Vec<BlockTape>,
    pub(crate) sub_tape: Option<Box<LiftingStageTape>>,
    pub(crate) h_coarse: Option<Buf>,
    pub(crate) delta_c: Option<Buf>,
    pub(crate) inv_u_tape: Option<LiftingMLPTape>,
    pub(crate) inv_p_tape: Option<LiftingMLPTape>,
    pub(crate) last_dc_list: Vec<Buf>,
}

pub(crate) fn lifting_forward_train_raw(
    s: &CausalLiftingStage,
    x_in: &Buf,
    batch: usize,
    seq_len: usize,
    orig_seq_len: usize,
    eff_phase: usize,
) -> (Buf, LiftingStageTape) {
    let d = s.dim;
    let mut x_in_copy = Buf::uninit(x_in.len());
    x_in_copy.copy_range_from(0, x_in, 0, x_in.len());
    let x = backend::causal_conv5_prefill_batched(
        x_in,
        &s.local_conv_w,
        &s.local_scale,
        None,
        batch,
        seq_len,
        d,
    );

    let n_pairs = seq_len / 2;
    let has_tail = (seq_len % 2) == 1;

    if n_pairs > 0 {
        let pair_rows = batch * n_pairs;
        let (xe, xo) = backend::split_even_odd_batched(&x, batch, seq_len, n_pairs, d);
        let (p_e, fwd_p_tape) = lifting_mlp_fwd_train(&s.predict, &xe, pair_rows);
        let detail = backend::axpy(&xo, &p_e, -1.0);
        let (u_d, fwd_u_tape) = lifting_mlp_fwd_train(&s.update, &detail, pair_rows);
        let coarse = backend::axpy(&xe, &u_d, 1.0);

        let mut h_coarse = Buf::uninit(coarse.len());
        h_coarse.copy_range_from(0, &coarse, 0, coarse.len());
        let mut cb_tapes = Vec::with_capacity(s.n_loops * s.coarse_blocks.len());
        for _lp in 0..s.n_loops {
            for blk in &s.coarse_blocks {
                let (hc_next, bt) = block_forward_train(blk, &h_coarse, batch, n_pairs);
                h_coarse = hc_next;
                cb_tapes.push(bt);
            }
        }
        let sub_tape = if let Some(sub) = &s.sub_stage {
            let (hc_next, st) = lifting_forward_train_with_phase(sub, &h_coarse, batch, n_pairs, 0);
            h_coarse = hc_next;
            Some(Box::new(st))
        } else {
            None
        };

        let delta_c = backend::scaled_diff(&h_coarse, &coarse, &s.coarse_scale, pair_rows, d);
        let c_hat = backend::axpy(&coarse, &delta_c, 1.0);

        let (inv_u, inv_u_tape) = lifting_mlp_fwd_train(&s.update, &detail, pair_rows);
        let xe_hat = backend::axpy(&c_hat, &inv_u, -1.0);
        let (inv_p, inv_p_tape) = lifting_mlp_fwd_train(&s.predict, &xe_hat, pair_rows);

        let (detail_proc, detail_tape, recycled_ffn_tape) =
            if s.recycle_detail_ffn && !s.coarse_blocks.is_empty() {
                let blk = &s.coarse_blocks[0];
                let hd = backend::rmsnorm(&detail, &s.detail_norm, pair_rows, d, 1e-6);
                let ab = backend::linear(&hd, &blk.w12, pair_rows, d, 2 * blk.hidden);
                let sw = backend::swiglu(&ab, pair_rows, blk.hidden);
                let mlp = backend::linear(&sw, &blk.w3, pair_rows, blk.hidden, d);
                let zeros = Buf::zeros(mlp.len());
                let scaled = backend::scaled_diff(&mlp, &zeros, &s.detail_scale, pair_rows, d);
                let dp = backend::axpy(&detail, &scaled, 1.0);
                (
                    dp,
                    None,
                    Some(RecycledFFNTape {
                        detail,
                        hd,
                        ab,
                        sw,
                        mlp,
                        rows: pair_rows,
                    }),
                )
            } else if s.use_detail_mlp {
                let (dm, dt) = lifting_mlp_fwd_train(&s.detail_mlp, &detail, pair_rows);
                (backend::axpy(&detail, &dm, 1.0), Some(dt), None)
            } else {
                (detail, None, None)
            };
        let xo_out = backend::axpy(&detail_proc, &inv_p, 1.0);

        let mut out = backend::interleave_lifting_batched(
            &xe,
            &xo_out,
            &delta_c,
            &s.even_gate,
            &s.even_bias,
            &s.odd_bias,
            batch,
            seq_len,
            n_pairs,
            d,
        );

        let mut last_dc_list = Vec::new();
        if has_tail {
            last_dc_list.reserve(batch);
            for b in 0..batch {
                let mut ldc = Buf::uninit(d);
                ldc.copy_range_from(0, &delta_c, (b * n_pairs + n_pairs - 1) * d, d);
                let mut x_tail = Buf::uninit(d);
                x_tail.copy_range_from(0, &x, (b * seq_len + seq_len - 1) * d, d);
                let y_tail = backend::even_inject(&x_tail, &ldc, &s.even_gate, &s.even_bias, d);
                out.copy_range_from((b * seq_len + seq_len - 1) * d, &y_tail, 0, d);
                last_dc_list.push(ldc);
            }
        }

        let tape = LiftingStageTape {
            x_in: x_in_copy,
            batch,
            seq_len,
            orig_seq_len,
            eff_phase,
            n_pairs,
            has_tail,
            fwd_p_tape: Some(fwd_p_tape),
            fwd_u_tape: Some(fwd_u_tape),
            detail_tape,
            recycled_ffn_tape,
            coarse: Some(coarse),
            coarse_block_tapes: cb_tapes,
            sub_tape,
            h_coarse: Some(h_coarse),
            delta_c: Some(delta_c),
            inv_u_tape: Some(inv_u_tape),
            inv_p_tape: Some(inv_p_tape),
            last_dc_list,
        };
        (out, tape)
    } else {
        let mut out = Buf::uninit(batch * seq_len * d);
        let mut last_dc_list = Vec::with_capacity(batch);
        for b in 0..batch {
            let ldc = Buf::zeros(d);
            let mut x_tail = Buf::uninit(d);
            x_tail.copy_range_from(0, &x, b * seq_len * d, d);
            let y_tail = backend::even_inject(&x_tail, &ldc, &s.even_gate, &s.even_bias, d);
            out.copy_range_from(b * seq_len * d, &y_tail, 0, d);
            last_dc_list.push(ldc);
        }
        let tape = LiftingStageTape {
            x_in: x_in_copy,
            batch,
            seq_len,
            orig_seq_len,
            eff_phase,
            n_pairs: 0,
            has_tail: true,
            fwd_p_tape: None,
            fwd_u_tape: None,
            detail_tape: None,
            recycled_ffn_tape: None,
            coarse: None,
            coarse_block_tapes: Vec::new(),
            sub_tape: None,
            h_coarse: None,
            delta_c: None,
            inv_u_tape: None,
            inv_p_tape: None,
            last_dc_list,
        };
        (out, tape)
    }
}

pub fn lifting_forward_train_with_phase(
    s: &CausalLiftingStage,
    x_in: &Buf,
    batch: usize,
    seq_len: usize,
    eff_phase: usize,
) -> (Buf, LiftingStageTape) {
    if eff_phase == 1 {
        let x_shifted = backend::prepend_token_batched(x_in, &s.phase_init, batch, seq_len, s.dim);
        let (y_shifted, tape) =
            lifting_forward_train_raw(s, &x_shifted, batch, seq_len + 1, seq_len, 1);
        let y = backend::slice_drop_first_batched(&y_shifted, None, batch, seq_len, s.dim);
        (y, tape)
    } else {
        lifting_forward_train_raw(s, x_in, batch, seq_len, seq_len, 0)
    }
}

pub(crate) fn lifting_backward_raw(
    s: &CausalLiftingStage,
    tape: &LiftingStageTape,
    dout: &Buf,
    g: &mut LiftingStageGrads,
) -> Buf {
    let d = s.dim;
    let batch = tape.batch;
    let l = tape.seq_len;
    let n_pairs = tape.n_pairs;
    let pair_rows = batch * n_pairs;

    let mut dx_after_conv = Buf::zeros(batch * l * d);
    let mut d_delta_c = Buf::zeros(pair_rows.max(1) * d);

    if tape.has_tail {
        for b in 0..batch {
            let mut dy_tail = Buf::uninit(d);
            dy_tail.copy_range_from(0, dout, (b * l + l - 1) * d, d);
            let mut d_ldc = Buf::zeros(d);
            let dx_tail = backend::tail_even_inject_backward(
                &dy_tail,
                &tape.last_dc_list[b],
                &s.even_gate,
                &mut d_ldc,
                &mut g.even_gate,
                &mut g.even_bias,
                d,
            );
            dx_after_conv.copy_range_from((b * l + l - 1) * d, &dx_tail, 0, d);
            if n_pairs > 0 {
                d_delta_c.copy_range_from((b * n_pairs + n_pairs - 1) * d, &d_ldc, 0, d);
            }
        }
    }

    if n_pairs > 0 {
        let delta_c = tape.delta_c.as_ref().unwrap();
        let coarse = tape.coarse.as_ref().unwrap();
        let h_coarse = tape.h_coarse.as_ref().unwrap();

        let (mut dx_even, dx_odd_out) = backend::interleave_lifting_backward_batched(
            dout,
            delta_c,
            &s.even_gate,
            &mut d_delta_c,
            &mut g.even_gate,
            &mut g.even_bias,
            &mut g.odd_bias,
            batch,
            l,
            n_pairs,
            d,
        );

        // Backprop through Dual-Scale Recycled FFN or Detail MLP
        let mut d_detail = if let Some(ref rt) = tape.recycled_ffn_tape {
            let blk = &s.coarse_blocks[0];
            let g_blk = &mut g.coarse_blocks[0];
            let zeros = Buf::zeros(rt.mlp.len());
            let d_mlp = backend::scaled_diff_backward(
                &rt.mlp,
                &zeros,
                &s.detail_scale,
                &dx_odd_out,
                &mut g.detail_scale,
                rt.rows,
                d,
            );
            let d_sw = backend::linear_backward(
                &d_mlp,
                &rt.sw,
                &blk.w3,
                &mut g_blk.w3,
                rt.rows,
                blk.hidden,
                d,
            );
            let d_ab = backend::swiglu_backward(&rt.ab, &d_sw, rt.rows, blk.hidden);
            let d_hd = backend::linear_backward(
                &d_ab,
                &rt.hd,
                &blk.w12,
                &mut g_blk.w12,
                rt.rows,
                d,
                2 * blk.hidden,
            );
            let d_det_ffn = backend::rmsnorm_backward(
                &rt.detail,
                &s.detail_norm,
                &d_hd,
                &mut g.detail_norm,
                rt.rows,
                d,
                1e-6,
            );
            backend::axpy(&dx_odd_out, &d_det_ffn, 1.0)
        } else if let Some(ref dt) = tape.detail_tape {
            let d_dm = lifting_mlp_bwd(&s.detail_mlp, dt, &dx_odd_out, &mut g.detail_mlp);
            backend::axpy(&dx_odd_out, &d_dm, 1.0)
        } else {
            let mut dd = Buf::uninit(pair_rows * d);
            dd.copy_range_from(0, &dx_odd_out, 0, pair_rows * d);
            dd
        };

        let d_xe_hat = lifting_mlp_bwd(
            &s.predict,
            tape.inv_p_tape.as_ref().unwrap(),
            &dx_odd_out,
            &mut g.predict,
        );
        let d_c_hat = &d_xe_hat;
        let neg_d_xe_hat = backend::axpy(&Buf::zeros(d_xe_hat.len()), &d_xe_hat, -1.0);
        let d_detail_from_inv_u = lifting_mlp_bwd(
            &s.update,
            tape.inv_u_tape.as_ref().unwrap(),
            &neg_d_xe_hat,
            &mut g.update,
        );
        d_detail = backend::axpy(&d_detail, &d_detail_from_inv_u, 1.0);

        let d_delta_c_tot = backend::axpy(&d_delta_c, d_c_hat, 1.0);
        let mut dh_coarse = backend::scaled_diff_backward(
            h_coarse,
            coarse,
            &s.coarse_scale,
            &d_delta_c_tot,
            &mut g.coarse_scale,
            pair_rows,
            d,
        );
        let mut d_coarse = backend::axpy(d_c_hat, &dh_coarse, -1.0);

        if let (Some(sub), Some(st), Some(sg)) = (&s.sub_stage, &tape.sub_tape, &mut g.sub_stage) {
            dh_coarse = lifting_backward(sub, st, &dh_coarse, sg);
        }
        let n_blk = s.coarse_blocks.len();
        if n_blk > 0 {
            for t_idx in (0..tape.coarse_block_tapes.len()).rev() {
                let b_idx = t_idx % n_blk;
                dh_coarse = block_backward(
                    &s.coarse_blocks[b_idx],
                    &tape.coarse_block_tapes[t_idx],
                    &dh_coarse,
                    &mut g.coarse_blocks[b_idx],
                );
            }
        }
        d_coarse = backend::axpy(&d_coarse, &dh_coarse, 1.0);

        dx_even = backend::axpy(&dx_even, &d_coarse, 1.0);
        let d_detail_from_fwd_u = lifting_mlp_bwd(
            &s.update,
            tape.fwd_u_tape.as_ref().unwrap(),
            &d_coarse,
            &mut g.update,
        );
        d_detail = backend::axpy(&d_detail, &d_detail_from_fwd_u, 1.0);

        let dx_odd = d_detail;
        let neg_dx_odd = backend::axpy(&Buf::zeros(dx_odd.len()), &dx_odd, -1.0);
        let d_xe_from_fwd_p = lifting_mlp_bwd(
            &s.predict,
            tape.fwd_p_tape.as_ref().unwrap(),
            &neg_dx_odd,
            &mut g.predict,
        );
        dx_even = backend::axpy(&dx_even, &d_xe_from_fwd_p, 1.0);

        backend::merge_even_odd_batched(
            &dx_even,
            &dx_odd,
            &mut dx_after_conv,
            batch,
            l,
            n_pairs,
            d,
        );
    }

    backend::causal_conv5_backward_batched(
        &tape.x_in,
        &s.local_conv_w,
        &s.local_scale,
        &dx_after_conv,
        &mut g.local_conv_w,
        &mut g.local_scale,
        batch,
        l,
        d,
    )
}

pub fn lifting_backward(
    s: &CausalLiftingStage,
    tape: &LiftingStageTape,
    dout: &Buf,
    g: &mut LiftingStageGrads,
) -> Buf {
    if tape.eff_phase == 1 {
        let dout_shifted =
            backend::prepend_zero_batched(dout, tape.batch, tape.orig_seq_len, s.dim);
        let dx_shifted = lifting_backward_raw(s, tape, &dout_shifted, g);
        backend::slice_drop_first_batched(
            &dx_shifted,
            Some(&mut g.phase_init),
            tape.batch,
            tape.orig_seq_len,
            s.dim,
        )
    } else {
        lifting_backward_raw(s, tape, dout, g)
    }
}
