#[allow(unused_imports)]
use super::*;

// =============================================================================
// TransformerBlock Training State
// =============================================================================

pub struct BlockGrads {
    pub norm1: Buf,
    pub canon1_w: Buf,
    pub qkv_w: Buf,
    pub q_norm: Buf,
    pub k_norm: Buf,
    pub attn_gate_w: Buf,
    pub v_res_alpha: Buf,
    pub out_proj_w: Buf,
    pub norm2: Buf,
    pub canon2_w: Buf,
    pub w12: Buf,
    pub w3: Buf,
}

impl BlockGrads {
    pub fn zeros_like(b: &TransformerBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            canon1_w: Buf::zeros(b.canon1_w.len()),
            qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()),
            k_norm: Buf::zeros(b.k_norm.len()),
            attn_gate_w: Buf::zeros(b.attn_gate_w.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()),
            canon2_w: Buf::zeros(b.canon2_w.len()),
            w12: Buf::zeros(b.w12.len()),
            w3: Buf::zeros(b.w3.len()),
        }
    }

    pub fn zero_fill(&mut self) {
        self.norm1.zero_fill();
        self.canon1_w.zero_fill();
        self.qkv_w.zero_fill();
        self.q_norm.zero_fill();
        self.k_norm.zero_fill();
        self.attn_gate_w.zero_fill();
        self.v_res_alpha.zero_fill();
        self.out_proj_w.zero_fill();
        self.norm2.zero_fill();
        self.canon2_w.zero_fill();
        self.w12.zero_fill();
        self.w3.zero_fill();
    }
}

pub struct BlockOpt {
    pub use_normuon: bool,
    pub m: BlockGrads,
    pub v: BlockGrads,
}

impl BlockOpt {
    pub fn new(b: &TransformerBlock) -> Self {
        Self::new_ex(b, false)
    }

    pub fn new_ex(b: &TransformerBlock, use_normuon: bool) -> Self {
        let m = BlockGrads::zeros_like(b);
        let v = if use_normuon {
            // NorMuon stores only 1 scalar per row for 2D matrices -> 99.8% smaller v!
            let w12_rows = if b.use_relu2 { b.hidden } else { 2 * b.hidden };
            BlockGrads {
                norm1: Buf::zeros(b.norm1.len()),
                canon1_w: Buf::zeros(b.canon1_w.len()),
                qkv_w: Buf::zeros(3 * b.dim),
                q_norm: Buf::zeros(b.q_norm.len()),
                k_norm: Buf::zeros(b.k_norm.len()),
                attn_gate_w: Buf::zeros(b.attn_gate_w.len()),
                v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
                out_proj_w: Buf::zeros(b.dim),
                norm2: Buf::zeros(b.norm2.len()),
                canon2_w: Buf::zeros(b.canon2_w.len()),
                w12: Buf::zeros(w12_rows),
                w3: Buf::zeros(b.dim),
            }
        } else {
            BlockGrads::zeros_like(b)
        };
        Self { use_normuon, m, v }
    }

    pub fn step(
        &mut self,
        b: &mut TransformerBlock,
        g: &BlockGrads,
        lr: f32,
        wd: f32,
        step: usize,
        gscale: f32,
    ) {
        let (b1, b2, eps) = (0.9, 0.95, 1e-8);
        backend::adamw_step(
            &mut b.norm1,
            &g.norm1,
            &mut self.m.norm1,
            &mut self.v.norm1,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        if b.use_canon {
            backend::adamw_step(
                &mut b.canon1_w,
                &g.canon1_w,
                &mut self.m.canon1_w,
                &mut self.v.canon1_w,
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
            &mut b.q_norm,
            &g.q_norm,
            &mut self.m.q_norm,
            &mut self.v.q_norm,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        backend::adamw_step(
            &mut b.k_norm,
            &g.k_norm,
            &mut self.m.k_norm,
            &mut self.v.k_norm,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        if b.use_attn_gate {
            backend::adamw_step(
                &mut b.attn_gate_w,
                &g.attn_gate_w,
                &mut self.m.attn_gate_w,
                &mut self.v.attn_gate_w,
                lr,
                b1,
                b2,
                eps,
                wd,
                step,
                gscale,
            );
        }
        backend::adamw_step(
            &mut b.v_res_alpha,
            &g.v_res_alpha,
            &mut self.m.v_res_alpha,
            &mut self.v.v_res_alpha,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        backend::adamw_step(
            &mut b.norm2,
            &g.norm2,
            &mut self.m.norm2,
            &mut self.v.norm2,
            lr,
            b1,
            b2,
            eps,
            0.0,
            step,
            gscale,
        );
        if b.use_canon {
            backend::adamw_step(
                &mut b.canon2_w,
                &g.canon2_w,
                &mut self.m.canon2_w,
                &mut self.v.canon2_w,
                lr,
                b1,
                b2,
                eps,
                0.0,
                step,
                gscale,
            );
        }
        if self.use_normuon {
            // Safe NorMuon LR multiplier (6x AdamW LR -> ~0.007 peak with aspect=2, zero late-stage spikes!)
            let muon_lr = lr * 6.0;
            let w12_rows = if b.use_relu2 { b.hidden } else { 2 * b.hidden };
            backend::normuon_step(
                &mut b.qkv_w,
                &g.qkv_w,
                &mut self.m.qkv_w,
                &mut self.v.qkv_w,
                3 * b.dim,
                b.dim,
                muon_lr,
                wd,
                step,
                gscale,
            );
            backend::normuon_step(
                &mut b.out_proj_w,
                &g.out_proj_w,
                &mut self.m.out_proj_w,
                &mut self.v.out_proj_w,
                b.dim,
                b.dim,
                muon_lr,
                wd,
                step,
                gscale,
            );
            backend::normuon_step(
                &mut b.w12,
                &g.w12,
                &mut self.m.w12,
                &mut self.v.w12,
                w12_rows,
                b.dim,
                muon_lr,
                wd,
                step,
                gscale,
            );
            backend::normuon_step(
                &mut b.w3,
                &g.w3,
                &mut self.m.w3,
                &mut self.v.w3,
                b.dim,
                b.hidden,
                muon_lr,
                wd,
                step,
                gscale,
            );
        } else {
            backend::adamw_step(
                &mut b.qkv_w,
                &g.qkv_w,
                &mut self.m.qkv_w,
                &mut self.v.qkv_w,
                lr,
                b1,
                b2,
                eps,
                wd,
                step,
                gscale,
            );
            backend::adamw_step(
                &mut b.out_proj_w,
                &g.out_proj_w,
                &mut self.m.out_proj_w,
                &mut self.v.out_proj_w,
                lr,
                b1,
                b2,
                eps,
                wd,
                step,
                gscale,
            );
            backend::adamw_step(
                &mut b.w12,
                &g.w12,
                &mut self.m.w12,
                &mut self.v.w12,
                lr,
                b1,
                b2,
                eps,
                wd,
                step,
                gscale,
            );
            backend::adamw_step(
                &mut b.w3,
                &g.w3,
                &mut self.m.w3,
                &mut self.v.w3,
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
}

pub struct BlockTape {
    pub(crate) x: Buf,
    pub(crate) h1_norm: Option<Buf>,
    pub(crate) h1: Buf,
    pub(crate) q_raw: Buf,
    pub(crate) k_raw: Buf,
    pub(crate) v_raw: Buf,
    pub(crate) v_eff: Buf,
    pub(crate) q_rot: Buf,
    pub(crate) k_rot: Buf,
    pub(crate) attn_raw: Buf,
    pub(crate) gate_logits: Option<Buf>,
    pub(crate) attn_out: Buf,
    pub(crate) lse: Buf,
    pub(crate) x1: Buf,
    pub(crate) h2_norm: Option<Buf>,
    pub(crate) h2: Buf,
    pub(crate) ab: Buf,
    pub(crate) sw: Buf,
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
}

pub fn block_forward_train_ex(
    b: &TransformerBlock,
    x: &Buf,
    batch: usize,
    seq_len: usize,
    v_first: Option<&Buf>,
) -> (Buf, BlockTape, Buf) {
    let rows = batch * seq_len;
    let h1_raw = backend::rmsnorm(x, &b.norm1, rows, b.dim, 1e-6);
    let (h1_norm, h1) = if b.use_canon {
        let c1 = backend::canon4_fwd_batched(&h1_raw, &b.canon1_w, batch, seq_len, b.dim);
        (Some(h1_raw), c1)
    } else {
        (None, h1_raw)
    };
    let qkv = backend::linear(&h1, &b.qkv_w, rows, b.dim, 3 * b.dim);
    let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, b.dim);

    let mut v_raw_ret = Buf::uninit(v_raw.len());
    v_raw_ret.copy_range_from(0, &v_raw, 0, v_raw.len());

    let v_eff = if let Some(v1) = v_first {
        let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, rows, b.dim);
        backend::axpy(&v_raw, &diff, 1.0)
    } else {
        let mut vc = Buf::uninit(v_raw.len());
        vc.copy_range_from(0, &v_raw, 0, v_raw.len());
        vc
    };

    let mut q_rot = backend::rmsnorm(&q_raw, &b.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
    let mut k_rot = backend::rmsnorm(&k_raw, &b.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
    backend::rope_inplace_batched(
        &mut q_rot,
        batch,
        seq_len,
        b.n_heads,
        b.head_dim,
        0,
        b.rope_base,
    );
    backend::rope_inplace_batched(
        &mut k_rot,
        batch,
        seq_len,
        b.n_heads,
        b.head_dim,
        0,
        b.rope_base,
    );

    let (attn_raw, lse) = backend::online_sdpa_fwd_lse_batched(
        &q_rot,
        &k_rot,
        &v_eff,
        batch,
        seq_len,
        b.n_heads,
        b.head_dim,
        b.window_size,
    );
    let (gate_logits, attn_out) = if b.use_attn_gate {
        let gl = backend::linear(&h1, &b.attn_gate_w, rows, b.dim, b.n_heads);
        let gated = backend::head_gate_fwd(&attn_raw, &gl, rows, b.n_heads, b.head_dim);
        (Some(gl), gated)
    } else {
        let mut ac = Buf::uninit(attn_raw.len());
        ac.copy_range_from(0, &attn_raw, 0, attn_raw.len());
        (None, ac)
    };

    let proj = backend::linear(&attn_out, &b.out_proj_w, rows, b.dim, b.dim);
    let x1 = backend::axpy(x, &proj, 1.0);

    let h2_raw = backend::rmsnorm(&x1, &b.norm2, rows, b.dim, 1e-6);
    let (h2_norm, h2) = if b.use_canon {
        let c2 = backend::canon4_fwd_batched(&h2_raw, &b.canon2_w, batch, seq_len, b.dim);
        (Some(h2_raw), c2)
    } else {
        (None, h2_raw)
    };
    let (ab, sw, mlp_out) = if b.use_relu2 {
        let pre = backend::linear(&h2, &b.w12, rows, b.dim, b.hidden);
        let act = backend::relu2(&pre);
        let mo = backend::linear(&act, &b.w3, rows, b.hidden, b.dim);
        (pre, act, mo)
    } else {
        let ab = backend::linear(&h2, &b.w12, rows, b.dim, 2 * b.hidden);
        let sw = backend::swiglu(&ab, rows, b.hidden);
        let mo = backend::linear(&sw, &b.w3, rows, b.hidden, b.dim);
        (ab, sw, mo)
    };
    let out = backend::axpy(&x1, &mlp_out, 1.0);

    let mut x_copy = Buf::uninit(x.len());
    x_copy.copy_range_from(0, x, 0, x.len());
    let tape = BlockTape {
        x: x_copy,
        h1_norm,
        h1,
        q_raw,
        k_raw,
        v_raw,
        v_eff,
        q_rot,
        k_rot,
        attn_raw,
        gate_logits,
        attn_out,
        lse,
        x1,
        h2_norm,
        h2,
        ab,
        sw,
        batch,
        seq_len,
    };
    (out, tape, v_raw_ret)
}

pub fn block_forward_train(
    b: &TransformerBlock,
    x: &Buf,
    batch: usize,
    seq_len: usize,
) -> (Buf, BlockTape) {
    let (out, tape, _) = block_forward_train_ex(b, x, batch, seq_len, None);
    (out, tape)
}

#[allow(clippy::too_many_arguments)]
pub fn block_backward_ex(
    b: &TransformerBlock,
    tape: &BlockTape,
    dout: &Buf,
    g: &mut BlockGrads,
    v_first: Option<&Buf>,
    dv_first_accum: Option<&mut Buf>,
    dv_extra_in: Option<&Buf>,
) -> Buf {
    let batch = tape.batch;
    let l = tape.seq_len;
    let rows = batch * l;

    let dsw = backend::linear_backward(dout, &tape.sw, &b.w3, &mut g.w3, rows, b.hidden, b.dim);
    let dh2 = if b.use_relu2 {
        let dpre = backend::relu2_backward(&tape.ab, &dsw);
        backend::linear_backward(&dpre, &tape.h2, &b.w12, &mut g.w12, rows, b.dim, b.hidden)
    } else {
        let dab = backend::swiglu_backward(&tape.ab, &dsw, rows, b.hidden);
        backend::linear_backward(
            &dab,
            &tape.h2,
            &b.w12,
            &mut g.w12,
            rows,
            b.dim,
            2 * b.hidden,
        )
    };
    let dh2_norm = if let Some(ref h2n) = tape.h2_norm {
        backend::canon4_bwd_batched(h2n, &b.canon2_w, &dh2, &mut g.canon2_w, batch, l, b.dim)
    } else {
        dh2
    };
    let dx1_mlp = backend::rmsnorm_backward(
        &tape.x1,
        &b.norm2,
        &dh2_norm,
        &mut g.norm2,
        rows,
        b.dim,
        1e-6,
    );
    let dx1 = backend::axpy(dout, &dx1_mlp, 1.0);

    let d_attn_out = backend::linear_backward(
        &dx1,
        &tape.attn_out,
        &b.out_proj_w,
        &mut g.out_proj_w,
        rows,
        b.dim,
        b.dim,
    );
    let (d_attn_raw, dh1_gate) = if let Some(ref gl) = tape.gate_logits {
        let (da_raw, dgl) =
            backend::head_gate_bwd(&tape.attn_raw, gl, &d_attn_out, rows, b.n_heads, b.head_dim);
        let dh1_g = backend::linear_backward(
            &dgl,
            &tape.h1,
            &b.attn_gate_w,
            &mut g.attn_gate_w,
            rows,
            b.dim,
            b.n_heads,
        );
        (da_raw, Some(dh1_g))
    } else {
        (d_attn_out, None)
    };

    let (mut dq_rot, mut dk_rot, dv_eff) = backend::online_sdpa_backward_batched(
        &tape.q_rot,
        &tape.k_rot,
        &tape.v_eff,
        &tape.attn_raw,
        &d_attn_raw,
        &tape.lse,
        batch,
        l,
        b.n_heads,
        b.head_dim,
        b.window_size,
    );
    backend::rope_backward_inplace_batched(
        &mut dq_rot,
        batch,
        l,
        b.n_heads,
        b.head_dim,
        0,
        b.rope_base,
    );
    backend::rope_backward_inplace_batched(
        &mut dk_rot,
        batch,
        l,
        b.n_heads,
        b.head_dim,
        0,
        b.rope_base,
    );

    let mut dv_raw = if let (Some(v1), Some(dv1_acc)) = (v_first, dv_first_accum) {
        let dv_diff = backend::scaled_diff_backward(
            v1,
            &tape.v_raw,
            &b.v_res_alpha,
            &dv_eff,
            &mut g.v_res_alpha,
            rows,
            b.dim,
        );
        *dv1_acc = backend::axpy(dv1_acc, &dv_diff, 1.0);
        backend::axpy(&dv_eff, &dv_diff, -1.0)
    } else {
        dv_eff
    };
    if let Some(dve) = dv_extra_in {
        dv_raw = backend::axpy(&dv_raw, dve, 1.0);
    }

    let dq_raw = backend::rmsnorm_backward(
        &tape.q_raw,
        &b.q_norm,
        &dq_rot,
        &mut g.q_norm,
        rows * b.n_heads,
        b.head_dim,
        1e-6,
    );
    let dk_raw = backend::rmsnorm_backward(
        &tape.k_raw,
        &b.k_norm,
        &dk_rot,
        &mut g.k_norm,
        rows * b.n_heads,
        b.head_dim,
        1e-6,
    );
    let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, b.dim);
    let mut dh1 = backend::linear_backward(
        &dqkv,
        &tape.h1,
        &b.qkv_w,
        &mut g.qkv_w,
        rows,
        b.dim,
        3 * b.dim,
    );
    if let Some(dh1_g) = dh1_gate {
        dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
    }
    let dh1_norm = if let Some(ref h1n) = tape.h1_norm {
        backend::canon4_bwd_batched(h1n, &b.canon1_w, &dh1, &mut g.canon1_w, batch, l, b.dim)
    } else {
        dh1
    };
    let dx_attn = backend::rmsnorm_backward(
        &tape.x,
        &b.norm1,
        &dh1_norm,
        &mut g.norm1,
        rows,
        b.dim,
        1e-6,
    );
    backend::axpy(&dx1, &dx_attn, 1.0)
}

pub fn block_backward(
    b: &TransformerBlock,
    tape: &BlockTape,
    dout: &Buf,
    g: &mut BlockGrads,
) -> Buf {
    block_backward_ex(b, tape, dout, g, None, None, None)
}
