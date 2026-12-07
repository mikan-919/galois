//! Complete Batched Training Engine for Llama++ and Project Galois (v1 / v2 / v3 / v4).
//! Supports 2-Pass Staggered Outer-Loop BPTT, Dual-Scale Coarse FFN Recycling, Multi-Token Prediction (MTP),
//! Headwise Gated Attention, Same-Scale Value Residual, and Global Grad-Norm Clipping.

use crate::backend::{self, Buf};
use crate::model::{CausalLiftingStage, GaloisModel, LiftingMLP, LlamaModel, TransformerBlock};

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

    pub fn step(&mut self, b: &mut TransformerBlock, g: &BlockGrads, lr: f32, wd: f32, step: usize, gscale: f32) {
        let (b1, b2, eps) = (0.9, 0.95, 1e-8);
        backend::adamw_step(&mut b.norm1, &g.norm1, &mut self.m.norm1, &mut self.v.norm1, lr, b1, b2, eps, 0.0, step, gscale);
        if b.use_canon {
            backend::adamw_step(&mut b.canon1_w, &g.canon1_w, &mut self.m.canon1_w, &mut self.v.canon1_w, lr, b1, b2, eps, 0.0, step, gscale);
        }
        backend::adamw_step(&mut b.q_norm, &g.q_norm, &mut self.m.q_norm, &mut self.v.q_norm, lr, b1, b2, eps, 0.0, step, gscale);
        backend::adamw_step(&mut b.k_norm, &g.k_norm, &mut self.m.k_norm, &mut self.v.k_norm, lr, b1, b2, eps, 0.0, step, gscale);
        if b.use_attn_gate {
            backend::adamw_step(&mut b.attn_gate_w, &g.attn_gate_w, &mut self.m.attn_gate_w, &mut self.v.attn_gate_w, lr, b1, b2, eps, wd, step, gscale);
        }
        backend::adamw_step(&mut b.v_res_alpha, &g.v_res_alpha, &mut self.m.v_res_alpha, &mut self.v.v_res_alpha, lr, b1, b2, eps, 0.0, step, gscale);
        backend::adamw_step(&mut b.norm2, &g.norm2, &mut self.m.norm2, &mut self.v.norm2, lr, b1, b2, eps, 0.0, step, gscale);
        if b.use_canon {
            backend::adamw_step(&mut b.canon2_w, &g.canon2_w, &mut self.m.canon2_w, &mut self.v.canon2_w, lr, b1, b2, eps, 0.0, step, gscale);
        }
        if self.use_normuon {
            // Safe NorMuon LR multiplier (6x AdamW LR -> ~0.007 peak with aspect=2, zero late-stage spikes!)
            let muon_lr = lr * 6.0;
            let w12_rows = if b.use_relu2 { b.hidden } else { 2 * b.hidden };
            backend::normuon_step(&mut b.qkv_w, &g.qkv_w, &mut self.m.qkv_w, &mut self.v.qkv_w, 3 * b.dim, b.dim, muon_lr, wd, step, gscale);
            backend::normuon_step(&mut b.out_proj_w, &g.out_proj_w, &mut self.m.out_proj_w, &mut self.v.out_proj_w, b.dim, b.dim, muon_lr, wd, step, gscale);
            backend::normuon_step(&mut b.w12, &g.w12, &mut self.m.w12, &mut self.v.w12, w12_rows, b.dim, muon_lr, wd, step, gscale);
            backend::normuon_step(&mut b.w3, &g.w3, &mut self.m.w3, &mut self.v.w3, b.dim, b.hidden, muon_lr, wd, step, gscale);
        } else {
            backend::adamw_step(&mut b.qkv_w, &g.qkv_w, &mut self.m.qkv_w, &mut self.v.qkv_w, lr, b1, b2, eps, wd, step, gscale);
            backend::adamw_step(&mut b.out_proj_w, &g.out_proj_w, &mut self.m.out_proj_w, &mut self.v.out_proj_w, lr, b1, b2, eps, wd, step, gscale);
            backend::adamw_step(&mut b.w12, &g.w12, &mut self.m.w12, &mut self.v.w12, lr, b1, b2, eps, wd, step, gscale);
            backend::adamw_step(&mut b.w3, &g.w3, &mut self.m.w3, &mut self.v.w3, lr, b1, b2, eps, wd, step, gscale);
        }
    }
}

pub struct BlockTape {
    x: Buf,
    h1_norm: Option<Buf>,
    h1: Buf,
    q_raw: Buf,
    k_raw: Buf,
    v_raw: Buf,
    v_eff: Buf,
    q_rot: Buf,
    k_rot: Buf,
    attn_raw: Buf,
    gate_logits: Option<Buf>,
    attn_out: Buf,
    lse: Buf,
    x1: Buf,
    h2_norm: Option<Buf>,
    h2: Buf,
    ab: Buf,
    sw: Buf,
    batch: usize,
    seq_len: usize,
}

pub fn block_forward_train_ex(b: &TransformerBlock, x: &Buf, batch: usize, seq_len: usize, v_first: Option<&Buf>) -> (Buf, BlockTape, Buf) {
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
    backend::rope_inplace_batched(&mut q_rot, batch, seq_len, b.n_heads, b.head_dim, 0, b.rope_base);
    backend::rope_inplace_batched(&mut k_rot, batch, seq_len, b.n_heads, b.head_dim, 0, b.rope_base);

    let (attn_raw, lse) = backend::online_sdpa_fwd_lse_batched(&q_rot, &k_rot, &v_eff, batch, seq_len, b.n_heads, b.head_dim, b.window_size);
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
        x: x_copy, h1_norm, h1, q_raw, k_raw, v_raw, v_eff, q_rot, k_rot,
        attn_raw, gate_logits, attn_out, lse, x1, h2_norm, h2, ab, sw, batch, seq_len,
    };
    (out, tape, v_raw_ret)
}

pub fn block_forward_train(b: &TransformerBlock, x: &Buf, batch: usize, seq_len: usize) -> (Buf, BlockTape) {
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
        backend::linear_backward(&dab, &tape.h2, &b.w12, &mut g.w12, rows, b.dim, 2 * b.hidden)
    };
    let dh2_norm = if let Some(ref h2n) = tape.h2_norm {
        backend::canon4_bwd_batched(h2n, &b.canon2_w, &dh2, &mut g.canon2_w, batch, l, b.dim)
    } else {
        dh2
    };
    let dx1_mlp = backend::rmsnorm_backward(&tape.x1, &b.norm2, &dh2_norm, &mut g.norm2, rows, b.dim, 1e-6);
    let dx1 = backend::axpy(dout, &dx1_mlp, 1.0);

    let d_attn_out = backend::linear_backward(&dx1, &tape.attn_out, &b.out_proj_w, &mut g.out_proj_w, rows, b.dim, b.dim);
    let (d_attn_raw, dh1_gate) = if let Some(ref gl) = tape.gate_logits {
        let (da_raw, dgl) = backend::head_gate_bwd(&tape.attn_raw, gl, &d_attn_out, rows, b.n_heads, b.head_dim);
        let dh1_g = backend::linear_backward(&dgl, &tape.h1, &b.attn_gate_w, &mut g.attn_gate_w, rows, b.dim, b.n_heads);
        (da_raw, Some(dh1_g))
    } else {
        (d_attn_out, None)
    };

    let (mut dq_rot, mut dk_rot, dv_eff) = backend::online_sdpa_backward_batched(
        &tape.q_rot, &tape.k_rot, &tape.v_eff, &tape.attn_raw, &d_attn_raw, &tape.lse,
        batch, l, b.n_heads, b.head_dim, b.window_size,
    );
    backend::rope_backward_inplace_batched(&mut dq_rot, batch, l, b.n_heads, b.head_dim, 0, b.rope_base);
    backend::rope_backward_inplace_batched(&mut dk_rot, batch, l, b.n_heads, b.head_dim, 0, b.rope_base);

    let mut dv_raw = if let (Some(v1), Some(dv1_acc)) = (v_first, dv_first_accum) {
        let dv_diff = backend::scaled_diff_backward(v1, &tape.v_raw, &b.v_res_alpha, &dv_eff, &mut g.v_res_alpha, rows, b.dim);
        *dv1_acc = backend::axpy(dv1_acc, &dv_diff, 1.0);
        backend::axpy(&dv_eff, &dv_diff, -1.0)
    } else {
        dv_eff
    };
    if let Some(dve) = dv_extra_in {
        dv_raw = backend::axpy(&dv_raw, dve, 1.0);
    }

    let dq_raw = backend::rmsnorm_backward(&tape.q_raw, &b.q_norm, &dq_rot, &mut g.q_norm, rows * b.n_heads, b.head_dim, 1e-6);
    let dk_raw = backend::rmsnorm_backward(&tape.k_raw, &b.k_norm, &dk_rot, &mut g.k_norm, rows * b.n_heads, b.head_dim, 1e-6);
    let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, b.dim);
    let mut dh1 = backend::linear_backward(&dqkv, &tape.h1, &b.qkv_w, &mut g.qkv_w, rows, b.dim, 3 * b.dim);
    if let Some(dh1_g) = dh1_gate {
        dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
    }
    let dh1_norm = if let Some(ref h1n) = tape.h1_norm {
        backend::canon4_bwd_batched(h1n, &b.canon1_w, &dh1, &mut g.canon1_w, batch, l, b.dim)
    } else {
        dh1
    };
    let dx_attn = backend::rmsnorm_backward(&tape.x, &b.norm1, &dh1_norm, &mut g.norm1, rows, b.dim, 1e-6);
    backend::axpy(&dx1, &dx_attn, 1.0)
}

pub fn block_backward(b: &TransformerBlock, tape: &BlockTape, dout: &Buf, g: &mut BlockGrads) -> Buf {
    block_backward_ex(b, tape, dout, g, None, None, None)
}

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
        Self { norm: Buf::zeros(m.norm.len()), w1: Buf::zeros(m.w1.len()), w2: Buf::zeros(m.w2.len()) }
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
        Self { m: LiftingMLPGrads::zeros_like(mlp), v: LiftingMLPGrads::zeros_like(mlp) }
    }
    pub fn step(&mut self, mlp: &mut LiftingMLP, g: &LiftingMLPGrads, lr: f32, wd: f32, step: usize, gscale: f32) {
        let (b1, b2, eps) = (0.9, 0.95, 1e-8);
        backend::adamw_step(&mut mlp.norm, &g.norm, &mut self.m.norm, &mut self.v.norm, lr, b1, b2, eps, 0.0, step, gscale);
        backend::adamw_step(&mut mlp.w1, &g.w1, &mut self.m.w1, &mut self.v.w1, lr, b1, b2, eps, wd, step, gscale);
        backend::adamw_step(&mut mlp.w2, &g.w2, &mut self.m.w2, &mut self.v.w2, lr, b1, b2, eps, wd, step, gscale);
    }
}

struct LiftingMLPTape {
    x: Buf,
    h: Buf,
    pre_silu: Buf,
    post_silu: Buf,
    rows: usize,
}

fn lifting_mlp_fwd_train(mlp: &LiftingMLP, x: &Buf, rows: usize) -> (Buf, LiftingMLPTape) {
    let h = backend::rmsnorm(x, &mlp.norm, rows, mlp.dim, 1e-6);
    let pre_silu = backend::linear(&h, &mlp.w1, rows, mlp.dim, mlp.bottleneck);
    let mut post_silu = Buf::uninit(pre_silu.len());
    post_silu.copy_range_from(0, &pre_silu, 0, pre_silu.len());
    backend::silu_inplace(&mut post_silu);
    let out = backend::linear(&post_silu, &mlp.w2, rows, mlp.bottleneck, mlp.dim);
    let mut xc = Buf::uninit(x.len());
    xc.copy_range_from(0, x, 0, x.len());
    (out, LiftingMLPTape { x: xc, h, pre_silu, post_silu, rows })
}

fn lifting_mlp_bwd(mlp: &LiftingMLP, tape: &LiftingMLPTape, dout: &Buf, g: &mut LiftingMLPGrads) -> Buf {
    let dpost = backend::linear_backward(dout, &tape.post_silu, &mlp.w2, &mut g.w2, tape.rows, mlp.bottleneck, mlp.dim);
    let dpre = backend::silu_backward(&tape.pre_silu, &dpost);
    let dh = backend::linear_backward(&dpre, &tape.h, &mlp.w1, &mut g.w1, tape.rows, mlp.dim, mlp.bottleneck);
    backend::rmsnorm_backward(&tape.x, &mlp.norm, &dh, &mut g.norm, tape.rows, mlp.dim, 1e-6)
}

/// Tape for Dual-Scale Coarse FFN Recycling on the high-frequency detail stream.
struct RecycledFFNTape {
    detail: Buf,
    hd: Buf,
    ab: Buf,
    sw: Buf,
    mlp: Buf,
    rows: usize,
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
            sub_stage: s.sub_stage.as_deref().map(|sub| Box::new(Self::zeros_like(sub))),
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
        for b in &mut self.coarse_blocks { b.zero_fill(); }
        if let Some(sub) = &mut self.sub_stage { sub.zero_fill(); }
    }
}

pub struct LiftingStageOpt {
    pub m_pinit: Buf, pub v_pinit: Buf,
    pub predict: LiftingMLPOpt,
    pub update: LiftingMLPOpt,
    pub detail_mlp: LiftingMLPOpt,
    pub m_dnorm: Buf, pub v_dnorm: Buf,
    pub m_dscale: Buf, pub v_dscale: Buf,
    pub m_conv: Buf, pub v_conv: Buf,
    pub m_lscale: Buf, pub v_lscale: Buf,
    pub m_eb: Buf, pub v_eb: Buf,
    pub m_ob: Buf, pub v_ob: Buf,
    pub m_cs: Buf, pub v_cs: Buf,
    pub m_eg: Buf, pub v_eg: Buf,
    pub coarse_blocks: Vec<BlockOpt>,
    pub sub_stage: Option<Box<LiftingStageOpt>>,
}

impl LiftingStageOpt {
    pub fn new(s: &CausalLiftingStage) -> Self {
        Self {
            m_pinit: Buf::zeros(s.phase_init.len()), v_pinit: Buf::zeros(s.phase_init.len()),
            predict: LiftingMLPOpt::new(&s.predict),
            update: LiftingMLPOpt::new(&s.update),
            detail_mlp: LiftingMLPOpt::new(&s.detail_mlp),
            m_dnorm: Buf::zeros(s.detail_norm.len()), v_dnorm: Buf::zeros(s.detail_norm.len()),
            m_dscale: Buf::zeros(s.detail_scale.len()), v_dscale: Buf::zeros(s.detail_scale.len()),
            m_conv: Buf::zeros(s.local_conv_w.len()), v_conv: Buf::zeros(s.local_conv_w.len()),
            m_lscale: Buf::zeros(s.local_scale.len()), v_lscale: Buf::zeros(s.local_scale.len()),
            m_eb: Buf::zeros(s.even_bias.len()), v_eb: Buf::zeros(s.even_bias.len()),
            m_ob: Buf::zeros(s.odd_bias.len()), v_ob: Buf::zeros(s.odd_bias.len()),
            m_cs: Buf::zeros(s.coarse_scale.len()), v_cs: Buf::zeros(s.coarse_scale.len()),
            m_eg: Buf::zeros(s.even_gate.len()), v_eg: Buf::zeros(s.even_gate.len()),
            coarse_blocks: s.coarse_blocks.iter().map(BlockOpt::new).collect(),
            sub_stage: s.sub_stage.as_deref().map(|sub| Box::new(Self::new(sub))),
        }
    }

    pub fn step(&mut self, s: &mut CausalLiftingStage, g: &LiftingStageGrads, lr: f32, wd: f32, step: usize, gscale: f32) {
        let (b1, b2, eps) = (0.9, 0.95, 1e-8);
        backend::adamw_step(&mut s.phase_init, &g.phase_init, &mut self.m_pinit, &mut self.v_pinit, lr, b1, b2, eps, 0.0, step, gscale);
        self.predict.step(&mut s.predict, &g.predict, lr, wd, step, gscale);
        self.update.step(&mut s.update, &g.update, lr, wd, step, gscale);
        if s.use_detail_mlp {
            self.detail_mlp.step(&mut s.detail_mlp, &g.detail_mlp, lr, wd, step, gscale);
        }
        if s.recycle_detail_ffn {
            backend::adamw_step(&mut s.detail_norm, &g.detail_norm, &mut self.m_dnorm, &mut self.v_dnorm, lr, b1, b2, eps, 0.0, step, gscale);
            backend::adamw_step(&mut s.detail_scale, &g.detail_scale, &mut self.m_dscale, &mut self.v_dscale, lr, b1, b2, eps, 0.0, step, gscale);
        }
        backend::adamw_step(&mut s.local_conv_w, &g.local_conv_w, &mut self.m_conv, &mut self.v_conv, lr, b1, b2, eps, wd, step, gscale);
        backend::adamw_step(&mut s.local_scale, &g.local_scale, &mut self.m_lscale, &mut self.v_lscale, lr, b1, b2, eps, 0.0, step, gscale);
        backend::adamw_step(&mut s.even_bias, &g.even_bias, &mut self.m_eb, &mut self.v_eb, lr, b1, b2, eps, 0.0, step, gscale);
        backend::adamw_step(&mut s.odd_bias, &g.odd_bias, &mut self.m_ob, &mut self.v_ob, lr, b1, b2, eps, 0.0, step, gscale);
        backend::adamw_step(&mut s.coarse_scale, &g.coarse_scale, &mut self.m_cs, &mut self.v_cs, lr, b1, b2, eps, 0.0, step, gscale);
        backend::adamw_step(&mut s.even_gate, &g.even_gate, &mut self.m_eg, &mut self.v_eg, lr, b1, b2, eps, 0.0, step, gscale);
        for ((bo, b), bg) in self.coarse_blocks.iter_mut().zip(s.coarse_blocks.iter_mut()).zip(g.coarse_blocks.iter()) {
            bo.step(b, bg, lr, wd, step, gscale);
        }
        if let (Some(so), Some(sub), Some(sg)) = (&mut self.sub_stage, &mut s.sub_stage, &g.sub_stage) {
            so.step(sub, sg, lr, wd, step, gscale);
        }
    }
}

pub struct LiftingStageTape {
    x_in: Buf,
    batch: usize,
    seq_len: usize,
    orig_seq_len: usize,
    eff_phase: usize,
    n_pairs: usize,
    has_tail: bool,
    fwd_p_tape: Option<LiftingMLPTape>,
    fwd_u_tape: Option<LiftingMLPTape>,
    detail_tape: Option<LiftingMLPTape>,
    recycled_ffn_tape: Option<RecycledFFNTape>,
    coarse: Option<Buf>,
    coarse_block_tapes: Vec<BlockTape>,
    sub_tape: Option<Box<LiftingStageTape>>,
    h_coarse: Option<Buf>,
    delta_c: Option<Buf>,
    inv_u_tape: Option<LiftingMLPTape>,
    inv_p_tape: Option<LiftingMLPTape>,
    last_dc_list: Vec<Buf>,
}

fn lifting_forward_train_raw(s: &CausalLiftingStage, x_in: &Buf, batch: usize, seq_len: usize, orig_seq_len: usize, eff_phase: usize) -> (Buf, LiftingStageTape) {
    let d = s.dim;
    let mut x_in_copy = Buf::uninit(x_in.len());
    x_in_copy.copy_range_from(0, x_in, 0, x_in.len());
    let x = backend::causal_conv5_prefill_batched(x_in, &s.local_conv_w, &s.local_scale, None, batch, seq_len, d);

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

        let (detail_proc, detail_tape, recycled_ffn_tape) = if s.recycle_detail_ffn && !s.coarse_blocks.is_empty() {
            let blk = &s.coarse_blocks[0];
            let hd = backend::rmsnorm(&detail, &s.detail_norm, pair_rows, d, 1e-6);
            let ab = backend::linear(&hd, &blk.w12, pair_rows, d, 2 * blk.hidden);
            let sw = backend::swiglu(&ab, pair_rows, blk.hidden);
            let mlp = backend::linear(&sw, &blk.w3, pair_rows, blk.hidden, d);
            let zeros = Buf::zeros(mlp.len());
            let scaled = backend::scaled_diff(&mlp, &zeros, &s.detail_scale, pair_rows, d);
            let dp = backend::axpy(&detail, &scaled, 1.0);
            (dp, None, Some(RecycledFFNTape { detail, hd, ab, sw, mlp, rows: pair_rows }))
        } else if s.use_detail_mlp {
            let (dm, dt) = lifting_mlp_fwd_train(&s.detail_mlp, &detail, pair_rows);
            (backend::axpy(&detail, &dm, 1.0), Some(dt), None)
        } else {
            (detail, None, None)
        };
        let xo_out = backend::axpy(&detail_proc, &inv_p, 1.0);

        let mut out = backend::interleave_lifting_batched(&xe, &xo_out, &delta_c, &s.even_gate, &s.even_bias, &s.odd_bias, batch, seq_len, n_pairs, d);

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
            x_in: x_in_copy, batch, seq_len, orig_seq_len, eff_phase, n_pairs, has_tail,
            fwd_p_tape: Some(fwd_p_tape), fwd_u_tape: Some(fwd_u_tape), detail_tape, recycled_ffn_tape,
            coarse: Some(coarse), coarse_block_tapes: cb_tapes, sub_tape,
            h_coarse: Some(h_coarse), delta_c: Some(delta_c),
            inv_u_tape: Some(inv_u_tape), inv_p_tape: Some(inv_p_tape), last_dc_list,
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
            x_in: x_in_copy, batch, seq_len, orig_seq_len, eff_phase, n_pairs: 0, has_tail: true,
            fwd_p_tape: None, fwd_u_tape: None, detail_tape: None, recycled_ffn_tape: None,
            coarse: None, coarse_block_tapes: Vec::new(), sub_tape: None,
            h_coarse: None, delta_c: None, inv_u_tape: None, inv_p_tape: None, last_dc_list,
        };
        (out, tape)
    }
}

pub fn lifting_forward_train_with_phase(s: &CausalLiftingStage, x_in: &Buf, batch: usize, seq_len: usize, eff_phase: usize) -> (Buf, LiftingStageTape) {
    if eff_phase == 1 {
        let x_shifted = backend::prepend_token_batched(x_in, &s.phase_init, batch, seq_len, s.dim);
        let (y_shifted, tape) = lifting_forward_train_raw(s, &x_shifted, batch, seq_len + 1, seq_len, 1);
        let y = backend::slice_drop_first_batched(&y_shifted, None, batch, seq_len, s.dim);
        (y, tape)
    } else {
        lifting_forward_train_raw(s, x_in, batch, seq_len, seq_len, 0)
    }
}

fn lifting_backward_raw(s: &CausalLiftingStage, tape: &LiftingStageTape, dout: &Buf, g: &mut LiftingStageGrads) -> Buf {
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
                &dy_tail, &tape.last_dc_list[b], &s.even_gate,
                &mut d_ldc, &mut g.even_gate, &mut g.even_bias, d,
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
            dout, delta_c, &s.even_gate,
            &mut d_delta_c, &mut g.even_gate, &mut g.even_bias, &mut g.odd_bias,
            batch, l, n_pairs, d,
        );

        // Backprop through Dual-Scale Recycled FFN or Detail MLP
        let mut d_detail = if let Some(ref rt) = tape.recycled_ffn_tape {
            let blk = &s.coarse_blocks[0];
            let g_blk = &mut g.coarse_blocks[0];
            let zeros = Buf::zeros(rt.mlp.len());
            let d_mlp = backend::scaled_diff_backward(&rt.mlp, &zeros, &s.detail_scale, &dx_odd_out, &mut g.detail_scale, rt.rows, d);
            let d_sw = backend::linear_backward(&d_mlp, &rt.sw, &blk.w3, &mut g_blk.w3, rt.rows, blk.hidden, d);
            let d_ab = backend::swiglu_backward(&rt.ab, &d_sw, rt.rows, blk.hidden);
            let d_hd = backend::linear_backward(&d_ab, &rt.hd, &blk.w12, &mut g_blk.w12, rt.rows, d, 2 * blk.hidden);
            let d_det_ffn = backend::rmsnorm_backward(&rt.detail, &s.detail_norm, &d_hd, &mut g.detail_norm, rt.rows, d, 1e-6);
            backend::axpy(&dx_odd_out, &d_det_ffn, 1.0)
        } else if let Some(ref dt) = tape.detail_tape {
            let d_dm = lifting_mlp_bwd(&s.detail_mlp, dt, &dx_odd_out, &mut g.detail_mlp);
            backend::axpy(&dx_odd_out, &d_dm, 1.0)
        } else {
            let mut dd = Buf::uninit(pair_rows * d);
            dd.copy_range_from(0, &dx_odd_out, 0, pair_rows * d);
            dd
        };

        let d_xe_hat = lifting_mlp_bwd(&s.predict, tape.inv_p_tape.as_ref().unwrap(), &dx_odd_out, &mut g.predict);
        let d_c_hat = &d_xe_hat;
        let neg_d_xe_hat = backend::axpy(&Buf::zeros(d_xe_hat.len()), &d_xe_hat, -1.0);
        let d_detail_from_inv_u = lifting_mlp_bwd(&s.update, tape.inv_u_tape.as_ref().unwrap(), &neg_d_xe_hat, &mut g.update);
        d_detail = backend::axpy(&d_detail, &d_detail_from_inv_u, 1.0);

        let d_delta_c_tot = backend::axpy(&d_delta_c, d_c_hat, 1.0);
        let mut dh_coarse = backend::scaled_diff_backward(h_coarse, coarse, &s.coarse_scale, &d_delta_c_tot, &mut g.coarse_scale, pair_rows, d);
        let mut d_coarse = backend::axpy(d_c_hat, &dh_coarse, -1.0);

        if let (Some(sub), Some(st), Some(sg)) = (&s.sub_stage, &tape.sub_tape, &mut g.sub_stage) {
            dh_coarse = lifting_backward(sub, st, &dh_coarse, sg);
        }
        let n_blk = s.coarse_blocks.len();
        if n_blk > 0 {
            for t_idx in (0..tape.coarse_block_tapes.len()).rev() {
                let b_idx = t_idx % n_blk;
                dh_coarse = block_backward(&s.coarse_blocks[b_idx], &tape.coarse_block_tapes[t_idx], &dh_coarse, &mut g.coarse_blocks[b_idx]);
            }
        }
        d_coarse = backend::axpy(&d_coarse, &dh_coarse, 1.0);

        dx_even = backend::axpy(&dx_even, &d_coarse, 1.0);
        let d_detail_from_fwd_u = lifting_mlp_bwd(&s.update, tape.fwd_u_tape.as_ref().unwrap(), &d_coarse, &mut g.update);
        d_detail = backend::axpy(&d_detail, &d_detail_from_fwd_u, 1.0);

        let dx_odd = d_detail;
        let neg_dx_odd = backend::axpy(&Buf::zeros(dx_odd.len()), &dx_odd, -1.0);
        let d_xe_from_fwd_p = lifting_mlp_bwd(&s.predict, tape.fwd_p_tape.as_ref().unwrap(), &neg_dx_odd, &mut g.predict);
        dx_even = backend::axpy(&dx_even, &d_xe_from_fwd_p, 1.0);

        backend::merge_even_odd_batched(&dx_even, &dx_odd, &mut dx_after_conv, batch, l, n_pairs, d);
    }

    backend::causal_conv5_backward_batched(
        &tape.x_in, &s.local_conv_w, &s.local_scale, &dx_after_conv,
        &mut g.local_conv_w, &mut g.local_scale, batch, l, d,
    )
}

pub fn lifting_backward(s: &CausalLiftingStage, tape: &LiftingStageTape, dout: &Buf, g: &mut LiftingStageGrads) -> Buf {
    if tape.eff_phase == 1 {
        let dout_shifted = backend::prepend_zero_batched(dout, tape.batch, tape.orig_seq_len, s.dim);
        let dx_shifted = lifting_backward_raw(s, tape, &dout_shifted, g);
        backend::slice_drop_first_batched(&dx_shifted, Some(&mut g.phase_init), tape.batch, tape.orig_seq_len, s.dim)
    } else {
        lifting_backward_raw(s, tape, dout, g)
    }
}

// =============================================================================
// Full Trainers: LlamaTrainer & GaloisTrainer
// =============================================================================

pub struct LlamaTrainer {
    pub model: LlamaModel,
    pub g_emb: Buf,
    pub g_w_tail: Buf,
    pub g_p_tail: Buf,
    pub g_blocks: Vec<BlockGrads>,
    pub g_norm_f: Buf,
    pub m_emb: Buf,
    pub v_emb: Buf,
    pub m_w_tail: Buf,
    pub v_w_tail: Buf,
    pub m_p_tail: Buf,
    pub v_p_tail: Buf,
    pub opt_blocks: Vec<BlockOpt>,
    pub m_norm_f: Buf,
    pub v_norm_f: Buf,
    pub step_count: usize,
}

impl LlamaTrainer {
    pub fn new(model: LlamaModel) -> Self {
        let g_emb = Buf::zeros(model.tok_emb.len());
        let g_w_tail = Buf::zeros(model.w_tail.len());
        let g_p_tail = Buf::zeros(model.p_tail.len());
        let g_blocks = model.blocks.iter().map(BlockGrads::zeros_like).collect();
        let g_norm_f = Buf::zeros(model.norm_f.len());
        let m_emb = Buf::zeros(model.tok_emb.len());
        let v_emb = Buf::zeros(model.tok_emb.len());
        let m_w_tail = Buf::zeros(model.w_tail.len());
        let v_w_tail = Buf::zeros(model.w_tail.len());
        let m_p_tail = Buf::zeros(model.p_tail.len());
        let v_p_tail = Buf::zeros(model.p_tail.len());
        let use_nm = model.cfg.use_normuon;
        let opt_blocks = model.blocks.iter().map(|b| BlockOpt::new_ex(b, use_nm)).collect();
        let m_norm_f = Buf::zeros(model.norm_f.len());
        let v_norm_f = Buf::zeros(model.norm_f.len());
        Self {
            model, g_emb, g_w_tail, g_p_tail, g_blocks, g_norm_f,
            m_emb, v_emb, m_w_tail, v_w_tail, m_p_tail, v_p_tail,
            opt_blocks, m_norm_f, v_norm_f, step_count: 0,
        }
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        self.g_w_tail.zero_fill();
        self.g_p_tail.zero_fill();
        for b in &mut self.g_blocks { b.zero_fill(); }
        self.g_norm_f.zero_fill();
    }

    pub fn forward_backward_batched_accum(&mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32) -> f32 {
        let rows = batch * seq_len;
        let d = self.model.cfg.dim;
        let v = self.model.cfg.vocab_size;
        let vh = self.model.cfg.adaptive_head;

        // Input Embedding (save adaptive split if active for exact backward)
        let mut in_head_pos = Vec::new();
        let mut in_head_idx = Vec::new();
        let mut in_tail_pos = Vec::new();
        let mut in_tail_idx = Vec::new();
        let mut in_tail_emb: Option<Buf> = None;

        let mut x = if vh == 0 {
            backend::embed_lookup(&self.model.tok_emb, tokens, d)
        } else {
            let rt = self.model.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(rows * d);
            in_head_pos.reserve(rows);
            in_head_idx.reserve(rows);
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.model.tok_to_rank[tok];
                if r < vh {
                    in_head_pos.push(pos as i32);
                    in_head_idx.push(r as i32);
                } else {
                    in_tail_pos.push(pos as i32);
                    in_tail_idx.push((r - vh) as i32);
                }
            }
            if !in_head_idx.is_empty() {
                let h_emb = backend::gather_rows(&self.model.tok_emb, &in_head_idx, d);
                backend::scatter_rows(&h_emb, &in_head_pos, &mut out, d);
            }
            if !in_tail_idx.is_empty() {
                let t_emb = backend::gather_rows(&self.model.w_tail, &in_tail_idx, rt);
                let t_proj = backend::linear(&t_emb, &self.model.p_tail, in_tail_idx.len(), rt, d);
                backend::scatter_rows(&t_proj, &in_tail_pos, &mut out, d);
                in_tail_emb = Some(t_emb);
            }
            out
        };

        let mut tapes = Vec::with_capacity(self.model.blocks.len());
        let mut v_first: Option<Buf> = None;
        for (idx, blk) in self.model.blocks.iter().enumerate() {
            let vf_ref = if self.model.cfg.use_v_res && idx > 0 { v_first.as_ref() } else { None };
            let (xn, t, vr) = block_forward_train_ex(blk, &x, batch, seq_len, vf_ref);
            x = xn;
            tapes.push(t);
            if idx == 0 && self.model.cfg.use_v_res {
                v_first = Some(vr);
            }
        }
        let h_f = backend::rmsnorm(&x, &self.model.norm_f, rows, d, 1e-6);

        let (loss, dh_f) = if vh == 0 {
            backend::lm_head_cross_entropy_backward_accum(&h_f, &self.model.tok_emb, targets, &mut self.g_emb, rows, d, v, loss_scale)
        } else {
            let rt = self.model.cfg.tail_rank.max(64);
            let vt = v - vh;
            let mut head_tgts = Vec::with_capacity(rows);
            let mut tail_pos = Vec::new();
            let mut tail_tgts = Vec::new();
            for (pos, &tgt) in targets.iter().enumerate() {
                let r = self.model.tok_to_rank[tgt];
                if r < vh {
                    head_tgts.push(r);
                } else {
                    head_tgts.push(vh); // TAIL cluster class index
                    tail_pos.push(pos as i32);
                    tail_tgts.push(r - vh);
                }
            }
            // Stage 1: Head (V_h + 1) over all N tokens
            let (mut total_loss, mut dh) = backend::lm_head_cross_entropy_backward_accum(
                &h_f, &self.model.tok_emb, &head_tgts, &mut self.g_emb, rows, d, vh + 1, loss_scale,
            );
            // Stage 2: Tail (V_t) ONLY over tail tokens (~12%)!
            let n_tail = tail_pos.len();
            if n_tail > 0 {
                let tail_frac = (n_tail as f32) / (rows as f32);
                let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                // z_tail [n_tail, rt] = h_tail [n_tail, d] @ p_tail [d, rt]
                let z_tail = backend::matmul_nn(&h_tail, &self.model.p_tail, n_tail, d, rt);
                let (t_loss, dz_tail) = backend::lm_head_cross_entropy_backward_weighted(
                    &z_tail, &self.model.w_tail, &tail_tgts, &mut self.g_w_tail,
                    n_tail, rt, vt, loss_scale * tail_frac, tail_frac,
                );
                total_loss += t_loss;
                // dh_tail [n_tail, d] = dz_tail [n_tail, rt] @ p_tail^T [rt, d]
                let dh_tail = backend::linear(&dz_tail, &self.model.p_tail, n_tail, rt, d);
                // g_p_tail [d, rt] += h_tail^T [d, n_tail] @ dz_tail [n_tail, rt]
                let _ = backend::linear_backward(&h_tail, &dz_tail, &self.model.p_tail, &mut self.g_p_tail, n_tail, rt, d);
                backend::scatter_add_rows(&dh_tail, &tail_pos, &mut dh, d);
            }
            (total_loss, dh)
        };

        let mut dx = backend::rmsnorm_backward(&x, &self.model.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        let mut dv_first_acc = if v_first.is_some() { Some(Buf::zeros(rows * d)) } else { None };
        for i in (0..self.model.blocks.len()).rev() {
            dx = if i > 0 {
                block_backward_ex(&self.model.blocks[i], &tapes[i], &dx, &mut self.g_blocks[i], v_first.as_ref(), dv_first_acc.as_mut(), None)
            } else {
                block_backward_ex(&self.model.blocks[i], &tapes[i], &dx, &mut self.g_blocks[i], None, None, dv_first_acc.as_ref())
            };
        }

        if vh == 0 {
            backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        } else {
            let rt = self.model.cfg.tail_rank.max(64);
            if !in_head_pos.is_empty() {
                let dx_h = backend::gather_rows(&dx, &in_head_pos, d);
                backend::scatter_add_rows(&dx_h, &in_head_idx, &mut self.g_emb, d);
            }
            if let Some(ref t_emb) = in_tail_emb {
                let dx_t = backend::gather_rows(&dx, &in_tail_pos, d);
                let d_t_emb = backend::linear_backward(&dx_t, t_emb, &self.model.p_tail, &mut self.g_p_tail, in_tail_pos.len(), rt, d);
                backend::scatter_add_rows(&d_t_emb, &in_tail_idx, &mut self.g_w_tail, rt);
            }
        }
        loss
    }

    #[allow(dead_code)]
    pub fn forward_backward_batched(&mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize) -> f32 {
        backend::loss_reset();
        let cpu_loss = self.forward_backward_batched_accum(tokens, targets, batch, seq_len, 1.0);
        #[cfg(feature = "cuda")]
        { let _ = cpu_loss; backend::loss_read() }
        #[cfg(not(feature = "cuda"))]
        { cpu_loss }
    }

    #[allow(dead_code)]
    pub fn forward_backward(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        self.forward_backward_batched(tokens, targets, 1, tokens.len())
    }

    pub fn grad_refs(&self) -> Vec<&Buf> {
        let mut out = Vec::new();
        out.push(&self.g_emb);
        if self.model.cfg.adaptive_head > 0 {
            out.push(&self.g_w_tail);
            out.push(&self.g_p_tail);
        }
        out.push(&self.g_norm_f);
        for g in &self.g_blocks { push_block_grads_refs(g, &mut out); }
        out
    }

    pub fn step_adamw(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let gnorm = if max_grad_norm > 0.0 {
            let refs = self.grad_refs();
            backend::global_grad_norm(&refs, grad_scale)
        } else {
            0.0
        };
        let eff_scale = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            grad_scale * (max_grad_norm / (gnorm + 1e-6))
        } else {
            grad_scale
        };
        self.step_count += 1;
        let s = self.step_count;
        backend::adamw_step(&mut self.model.tok_emb, &self.g_emb, &mut self.m_emb, &mut self.v_emb, lr, 0.9, 0.95, 1e-8, wd, s, eff_scale);
        if self.model.cfg.adaptive_head > 0 {
            backend::adamw_step(&mut self.model.w_tail, &self.g_w_tail, &mut self.m_w_tail, &mut self.v_w_tail, lr, 0.9, 0.95, 1e-8, wd, s, eff_scale);
            backend::adamw_step(&mut self.model.p_tail, &self.g_p_tail, &mut self.m_p_tail, &mut self.v_p_tail, lr, 0.9, 0.95, 1e-8, wd, s, eff_scale);
        }
        backend::adamw_step(&mut self.model.norm_f, &self.g_norm_f, &mut self.m_norm_f, &mut self.v_norm_f, lr, 0.9, 0.95, 1e-8, 0.0, s, eff_scale);
        for ((bo, b), bg) in self.opt_blocks.iter_mut().zip(self.model.blocks.iter_mut()).zip(self.g_blocks.iter()) {
            bo.step(b, bg, lr, wd, s, eff_scale);
        }
        gnorm
    }

    pub fn eval_loss(&self, tokens: &[usize], targets: &[usize]) -> f32 {
        let vh = self.model.cfg.adaptive_head;
        if vh == 0 {
            let logits = self.model.forward_full(tokens);
            return backend::cross_entropy(&logits, targets, tokens.len(), self.model.cfg.vocab_size).0;
        }
        // Exact 2-Cluster Adaptive NLL = -log P(head_or_tail) - I[tail] * log P(y | tail)
        let n = tokens.len();
        let d = self.model.cfg.dim;
        let rt = self.model.cfg.tail_rank.max(64);
        let vt = self.model.cfg.vocab_size - vh;
        let h_f = self.model.forward_hidden(tokens);
        let mut head_tgts = Vec::with_capacity(n);
        let mut tail_pos = Vec::new();
        let mut tail_tgts = Vec::new();
        for (pos, &tgt) in targets.iter().enumerate() {
            let r = self.model.tok_to_rank[tgt];
            if r < vh {
                head_tgts.push(r);
            } else {
                head_tgts.push(vh);
                tail_pos.push(pos as i32);
                tail_tgts.push(r - vh);
            }
        }
        let head_logits = backend::linear(&h_f, &self.model.tok_emb, n, d, vh + 1);
        let mut total_loss = backend::cross_entropy(&head_logits, &head_tgts, n, vh + 1).0;
        if !tail_pos.is_empty() {
            let n_tail = tail_pos.len();
            let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
            let z_tail = backend::matmul_nn(&h_tail, &self.model.p_tail, n_tail, d, rt);
            let tail_logits = backend::linear(&z_tail, &self.model.w_tail, n_tail, rt, vt);
            let tail_ce = backend::cross_entropy(&tail_logits, &tail_tgts, n_tail, vt).0;
            total_loss += tail_ce * (n_tail as f32 / n as f32);
        }
        total_loss
    }
}

struct OuterPassTape {
    t_entry: Vec<BlockTape>,
    v_first: Option<Buf>,
    t_lifts: Vec<LiftingStageTape>,
    t_exit: Vec<BlockTape>,
}

pub struct GaloisTrainer {
    pub model: GaloisModel,
    pub g_emb: Buf,
    pub g_entry: Vec<BlockGrads>,
    pub g_liftings: Vec<LiftingStageGrads>,
    pub g_exit: Vec<BlockGrads>,
    pub g_norm_f: Buf,
    pub g_mtp_norm: Buf,
    pub g_mtp_w: Buf,
    pub m_emb: Buf,
    pub v_emb: Buf,
    pub opt_entry: Vec<BlockOpt>,
    pub opt_liftings: Vec<LiftingStageOpt>,
    pub opt_exit: Vec<BlockOpt>,
    pub m_norm_f: Buf,
    pub v_norm_f: Buf,
    pub m_mtp_norm: Buf,
    pub v_mtp_norm: Buf,
    pub m_mtp_w: Buf,
    pub v_mtp_w: Buf,
    pub step_count: usize,
}

impl GaloisTrainer {
    pub fn new(model: GaloisModel) -> Self {
        let g_emb = Buf::zeros(model.tok_emb.len());
        let g_entry = model.entry_blocks.iter().map(BlockGrads::zeros_like).collect();
        let g_liftings = model.liftings.iter().map(LiftingStageGrads::zeros_like).collect();
        let g_exit = model.exit_blocks.iter().map(BlockGrads::zeros_like).collect();
        let g_norm_f = Buf::zeros(model.norm_f.len());
        let g_mtp_norm = Buf::zeros(model.mtp_norm.len());
        let g_mtp_w = Buf::zeros(model.mtp_w.len());
        let m_emb = Buf::zeros(model.tok_emb.len());
        let v_emb = Buf::zeros(model.tok_emb.len());
        let opt_entry = model.entry_blocks.iter().map(BlockOpt::new).collect();
        let opt_liftings = model.liftings.iter().map(LiftingStageOpt::new).collect();
        let opt_exit = model.exit_blocks.iter().map(BlockOpt::new).collect();
        let m_norm_f = Buf::zeros(model.norm_f.len());
        let v_norm_f = Buf::zeros(model.norm_f.len());
        let m_mtp_norm = Buf::zeros(model.mtp_norm.len());
        let v_mtp_norm = Buf::zeros(model.mtp_norm.len());
        let m_mtp_w = Buf::zeros(model.mtp_w.len());
        let v_mtp_w = Buf::zeros(model.mtp_w.len());
        Self {
            model, g_emb, g_entry, g_liftings, g_exit, g_norm_f, g_mtp_norm, g_mtp_w,
            m_emb, v_emb, opt_entry, opt_liftings, opt_exit, m_norm_f, v_norm_f,
            m_mtp_norm, v_mtp_norm, m_mtp_w, v_mtp_w, step_count: 0,
        }
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for b in &mut self.g_entry { b.zero_fill(); }
        for l in &mut self.g_liftings { l.zero_fill(); }
        for b in &mut self.g_exit { b.zero_fill(); }
        self.g_norm_f.zero_fill();
        self.g_mtp_norm.zero_fill();
        self.g_mtp_w.zero_fill();
    }

    pub fn forward_backward_batched_accum(&mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize, loss_scale: f32) -> f32 {
        let rows = batch * seq_len;
        let d = self.model.cfg.dim;
        let v = self.model.cfg.vocab_size;
        let n_passes = self.model.cfg.outer_passes.max(1);

        let mut x = backend::embed_lookup(&self.model.tok_emb, tokens, d);
        let mut pass_tapes = Vec::with_capacity(n_passes);

        for p_idx in 0..n_passes {
            let mut t_entry = Vec::with_capacity(self.model.entry_blocks.len());
            let mut v_first: Option<Buf> = None;
            for (idx, blk) in self.model.entry_blocks.iter().enumerate() {
                let (xn, t, vr) = block_forward_train_ex(blk, &x, batch, seq_len, None);
                x = xn;
                t_entry.push(t);
                if idx == 0 && self.model.cfg.use_v_res {
                    v_first = Some(vr);
                }
            }
            let mut t_lifts = Vec::with_capacity(self.model.liftings.len());
            for (l_idx, lift) in self.model.liftings.iter().enumerate() {
                let eff_ph = self.model.eff_phase(p_idx, l_idx);
                let (xn, tl) = lifting_forward_train_with_phase(lift, &x, batch, seq_len, eff_ph);
                x = xn;
                t_lifts.push(tl);
            }
            let mut t_exit = Vec::with_capacity(self.model.exit_blocks.len());
            for blk in &self.model.exit_blocks {
                let (xn, t, _) = block_forward_train_ex(blk, &x, batch, seq_len, v_first.as_ref());
                x = xn;
                t_exit.push(t);
            }
            pass_tapes.push(OuterPassTape { t_entry, v_first, t_lifts, t_exit });
        }

        // Main Next-Token Prediction (t+1) loss & backward
        let h_f = backend::rmsnorm(&x, &self.model.norm_f, rows, d, 1e-6);
        let (loss, dh_f) = backend::lm_head_cross_entropy_backward_accum(&h_f, &self.model.tok_emb, targets, &mut self.g_emb, rows, d, v, loss_scale);
        let mut dx = backend::rmsnorm_backward(&x, &self.model.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);

        // Optional Multi-Token Prediction (t+2) auxiliary loss (training-only, 0 inference overhead!)
        if self.model.cfg.mtp_weight > 0.0 && seq_len > 1 {
            let l1 = seq_len - 1;
            let mtp_rows = batch * l1;
            let x_mtp = backend::slice_drop_last_batched(&x, batch, seq_len, d);
            let h_mtp = backend::rmsnorm(&x_mtp, &self.model.mtp_norm, mtp_rows, d, 1e-6);
            let proj_mtp = backend::linear(&h_mtp, &self.model.mtp_w, mtp_rows, d, d);
            let mut mtp_targets = Vec::with_capacity(mtp_rows);
            for b in 0..batch {
                for t in 0..l1 {
                    mtp_targets.push(targets[b * seq_len + t + 1]);
                }
            }
            let (_mtp_loss, d_proj_mtp) = backend::lm_head_cross_entropy_backward_weighted(
                &proj_mtp, &self.model.tok_emb, &mtp_targets, &mut self.g_emb,
                mtp_rows, d, v, 0.0, self.model.cfg.mtp_weight,
            );
            let dh_mtp = backend::linear_backward(&d_proj_mtp, &h_mtp, &self.model.mtp_w, &mut self.g_mtp_w, mtp_rows, d, d);
            let dx_mtp_short = backend::rmsnorm_backward(&x_mtp, &self.model.mtp_norm, &dh_mtp, &mut self.g_mtp_norm, mtp_rows, d, 1e-6);
            let dx_mtp = backend::pad_zero_last_batched(&dx_mtp_short, batch, seq_len, d);
            dx = backend::axpy(&dx, &dx_mtp, 1.0);
        }

        // Exact BPTT across outer passes in reverse order
        for pt in pass_tapes.iter().rev() {
            let mut dv_first_acc = if self.model.cfg.use_v_res { Some(Buf::zeros(rows * d)) } else { None };
            for i in (0..self.model.exit_blocks.len()).rev() {
                dx = block_backward_ex(
                    &self.model.exit_blocks[i], &pt.t_exit[i], &dx, &mut self.g_exit[i],
                    pt.v_first.as_ref(), dv_first_acc.as_mut(), None,
                );
            }
            for i in (0..self.model.liftings.len()).rev() {
                dx = lifting_backward(&self.model.liftings[i], &pt.t_lifts[i], &dx, &mut self.g_liftings[i]);
            }
            for i in (0..self.model.entry_blocks.len()).rev() {
                let dv_in = if i == 0 { dv_first_acc.as_ref() } else { None };
                dx = block_backward_ex(
                    &self.model.entry_blocks[i], &pt.t_entry[i], &dx, &mut self.g_entry[i],
                    None, None, dv_in,
                );
            }
        }

        backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        loss
    }

    #[allow(dead_code)]
    pub fn forward_backward_batched(&mut self, tokens: &[usize], targets: &[usize], batch: usize, seq_len: usize) -> f32 {
        backend::loss_reset();
        let cpu_loss = self.forward_backward_batched_accum(tokens, targets, batch, seq_len, 1.0);
        #[cfg(feature = "cuda")]
        { let _ = cpu_loss; backend::loss_read() }
        #[cfg(not(feature = "cuda"))]
        { cpu_loss }
    }

    #[allow(dead_code)]
    pub fn forward_backward(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        self.forward_backward_batched(tokens, targets, 1, tokens.len())
    }

    pub fn grad_refs(&self) -> Vec<&Buf> {
        let mut out = Vec::new();
        out.push(&self.g_emb);
        out.push(&self.g_norm_f);
        if self.model.cfg.mtp_weight > 0.0 {
            out.push(&self.g_mtp_norm);
            out.push(&self.g_mtp_w);
        }
        for g in &self.g_entry { push_block_grads_refs(g, &mut out); }
        for g in &self.g_liftings { push_lifting_grads_refs(g, &mut out); }
        for g in &self.g_exit { push_block_grads_refs(g, &mut out); }
        out
    }

    pub fn step_adamw(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let gnorm = if max_grad_norm > 0.0 {
            let refs = self.grad_refs();
            backend::global_grad_norm(&refs, grad_scale)
        } else {
            0.0
        };
        let eff_scale = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            grad_scale * (max_grad_norm / (gnorm + 1e-6))
        } else {
            grad_scale
        };
        self.step_count += 1;
        let s = self.step_count;
        backend::adamw_step(&mut self.model.tok_emb, &self.g_emb, &mut self.m_emb, &mut self.v_emb, lr, 0.9, 0.95, 1e-8, wd, s, eff_scale);
        backend::adamw_step(&mut self.model.norm_f, &self.g_norm_f, &mut self.m_norm_f, &mut self.v_norm_f, lr, 0.9, 0.95, 1e-8, 0.0, s, eff_scale);
        if self.model.cfg.mtp_weight > 0.0 {
            backend::adamw_step(&mut self.model.mtp_norm, &self.g_mtp_norm, &mut self.m_mtp_norm, &mut self.v_mtp_norm, lr, 0.9, 0.95, 1e-8, 0.0, s, eff_scale);
            backend::adamw_step(&mut self.model.mtp_w, &self.g_mtp_w, &mut self.m_mtp_w, &mut self.v_mtp_w, lr, 0.9, 0.95, 1e-8, wd, s, eff_scale);
        }
        for ((bo, b), bg) in self.opt_entry.iter_mut().zip(self.model.entry_blocks.iter_mut()).zip(self.g_entry.iter()) {
            bo.step(b, bg, lr, wd, s, eff_scale);
        }
        for ((lo, l), lg) in self.opt_liftings.iter_mut().zip(self.model.liftings.iter_mut()).zip(self.g_liftings.iter()) {
            lo.step(l, lg, lr, wd, s, eff_scale);
        }
        for ((bo, b), bg) in self.opt_exit.iter_mut().zip(self.model.exit_blocks.iter_mut()).zip(self.g_exit.iter()) {
            bo.step(b, bg, lr, wd, s, eff_scale);
        }
        gnorm
    }

    pub fn eval_loss(&self, tokens: &[usize], targets: &[usize]) -> f32 {
        let logits = self.model.forward_full(tokens);
        backend::cross_entropy(&logits, targets, tokens.len(), self.model.cfg.vocab_size).0
    }
}

// =============================================================================
// Full-State Serialization Helpers (Weights + AdamW Moments m & v)
// =============================================================================

fn push_block_refs<'a>(b: &'a TransformerBlock, out: &mut Vec<&'a Buf>) {
    out.push(&b.norm1); out.push(&b.qkv_w); out.push(&b.q_norm); out.push(&b.k_norm);
    out.push(&b.attn_gate_w); out.push(&b.v_res_alpha); out.push(&b.out_proj_w);
    out.push(&b.norm2); out.push(&b.w12); out.push(&b.w3);
}

fn push_block_mut<'a>(b: &'a mut TransformerBlock, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut b.norm1); out.push(&mut b.qkv_w); out.push(&mut b.q_norm); out.push(&mut b.k_norm);
    out.push(&mut b.attn_gate_w); out.push(&mut b.v_res_alpha); out.push(&mut b.out_proj_w);
    out.push(&mut b.norm2); out.push(&mut b.w12); out.push(&mut b.w3);
}

fn push_block_grads_refs<'a>(g: &'a BlockGrads, out: &mut Vec<&'a Buf>) {
    out.push(&g.norm1); out.push(&g.canon1_w); out.push(&g.qkv_w); out.push(&g.q_norm); out.push(&g.k_norm);
    out.push(&g.attn_gate_w); out.push(&g.v_res_alpha); out.push(&g.out_proj_w);
    out.push(&g.norm2); out.push(&g.canon2_w); out.push(&g.w12); out.push(&g.w3);
}

fn push_block_grads_mut<'a>(g: &'a mut BlockGrads, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut g.norm1); out.push(&mut g.canon1_w); out.push(&mut g.qkv_w); out.push(&mut g.q_norm); out.push(&mut g.k_norm);
    out.push(&mut g.attn_gate_w); out.push(&mut g.v_res_alpha); out.push(&mut g.out_proj_w);
    out.push(&mut g.norm2); out.push(&mut g.canon2_w); out.push(&mut g.w12); out.push(&mut g.w3);
}

fn push_block_opt_refs<'a>(o: &'a BlockOpt, out: &mut Vec<&'a Buf>) {
    push_block_grads_refs(&o.m, out);
    push_block_grads_refs(&o.v, out);
}

fn push_block_opt_mut<'a>(o: &'a mut BlockOpt, out: &mut Vec<&'a mut Buf>) {
    push_block_grads_mut(&mut o.m, out);
    push_block_grads_mut(&mut o.v, out);
}

fn push_mlp_refs<'a>(m: &'a LiftingMLP, out: &mut Vec<&'a Buf>) {
    out.push(&m.norm); out.push(&m.w1); out.push(&m.w2);
}

fn push_mlp_mut<'a>(m: &'a mut LiftingMLP, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut m.norm); out.push(&mut m.w1); out.push(&mut m.w2);
}

fn push_mlp_opt_refs<'a>(o: &'a LiftingMLPOpt, out: &mut Vec<&'a Buf>) {
    out.push(&o.m.norm); out.push(&o.m.w1); out.push(&o.m.w2);
    out.push(&o.v.norm); out.push(&o.v.w1); out.push(&o.v.w2);
}

fn push_mlp_opt_mut<'a>(o: &'a mut LiftingMLPOpt, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut o.m.norm); out.push(&mut o.m.w1); out.push(&mut o.m.w2);
    out.push(&mut o.v.norm); out.push(&mut o.v.w1); out.push(&mut o.v.w2);
}

fn push_lifting_refs<'a>(s: &'a CausalLiftingStage, out: &mut Vec<&'a Buf>) {
    out.push(&s.phase_init);
    push_mlp_refs(&s.predict, out);
    push_mlp_refs(&s.update, out);
    push_mlp_refs(&s.detail_mlp, out);
    out.push(&s.detail_norm); out.push(&s.detail_scale);
    out.push(&s.local_conv_w); out.push(&s.local_scale);
    out.push(&s.even_bias); out.push(&s.odd_bias);
    out.push(&s.coarse_scale); out.push(&s.even_gate);
    for b in &s.coarse_blocks { push_block_refs(b, out); }
    if let Some(sub) = &s.sub_stage { push_lifting_refs(sub, out); }
}

fn push_lifting_mut<'a>(s: &'a mut CausalLiftingStage, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut s.phase_init);
    push_mlp_mut(&mut s.predict, out);
    push_mlp_mut(&mut s.update, out);
    push_mlp_mut(&mut s.detail_mlp, out);
    out.push(&mut s.detail_norm); out.push(&mut s.detail_scale);
    out.push(&mut s.local_conv_w); out.push(&mut s.local_scale);
    out.push(&mut s.even_bias); out.push(&mut s.odd_bias);
    out.push(&mut s.coarse_scale); out.push(&mut s.even_gate);
    for b in &mut s.coarse_blocks { push_block_mut(b, out); }
    if let Some(sub) = &mut s.sub_stage { push_lifting_mut(sub, out); }
}

fn push_lifting_opt_refs<'a>(o: &'a LiftingStageOpt, out: &mut Vec<&'a Buf>) {
    out.push(&o.m_pinit); out.push(&o.v_pinit);
    push_mlp_opt_refs(&o.predict, out);
    push_mlp_opt_refs(&o.update, out);
    push_mlp_opt_refs(&o.detail_mlp, out);
    out.push(&o.m_dnorm); out.push(&o.v_dnorm);
    out.push(&o.m_dscale); out.push(&o.v_dscale);
    out.push(&o.m_conv); out.push(&o.v_conv);
    out.push(&o.m_lscale); out.push(&o.v_lscale);
    out.push(&o.m_eb); out.push(&o.v_eb);
    out.push(&o.m_ob); out.push(&o.v_ob);
    out.push(&o.m_cs); out.push(&o.v_cs);
    out.push(&o.m_eg); out.push(&o.v_eg);
    for b in &o.coarse_blocks { push_block_opt_refs(b, out); }
    if let Some(sub) = &o.sub_stage { push_lifting_opt_refs(sub, out); }
}

fn push_lifting_opt_mut<'a>(o: &'a mut LiftingStageOpt, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut o.m_pinit); out.push(&mut o.v_pinit);
    push_mlp_opt_mut(&mut o.predict, out);
    push_mlp_opt_mut(&mut o.update, out);
    push_mlp_opt_mut(&mut o.detail_mlp, out);
    out.push(&mut o.m_dnorm); out.push(&mut o.v_dnorm);
    out.push(&mut o.m_dscale); out.push(&mut o.v_dscale);
    out.push(&mut o.m_conv); out.push(&mut o.v_conv);
    out.push(&mut o.m_lscale); out.push(&mut o.v_lscale);
    out.push(&mut o.m_eb); out.push(&mut o.v_eb);
    out.push(&mut o.m_ob); out.push(&mut o.v_ob);
    out.push(&mut o.m_cs); out.push(&mut o.v_cs);
    out.push(&mut o.m_eg); out.push(&mut o.v_eg);
    for b in &mut o.coarse_blocks { push_block_opt_mut(b, out); }
    if let Some(sub) = &mut o.sub_stage { push_lifting_opt_mut(sub, out); }
}

fn push_lifting_grads_refs<'a>(g: &'a LiftingStageGrads, out: &mut Vec<&'a Buf>) {
    out.push(&g.phase_init);
    out.push(&g.predict.norm); out.push(&g.predict.w1); out.push(&g.predict.w2);
    out.push(&g.update.norm); out.push(&g.update.w1); out.push(&g.update.w2);
    out.push(&g.detail_mlp.norm); out.push(&g.detail_mlp.w1); out.push(&g.detail_mlp.w2);
    out.push(&g.detail_norm); out.push(&g.detail_scale);
    out.push(&g.local_conv_w); out.push(&g.local_scale);
    out.push(&g.even_bias); out.push(&g.odd_bias);
    out.push(&g.coarse_scale); out.push(&g.even_gate);
    for b in &g.coarse_blocks { push_block_grads_refs(b, out); }
    if let Some(sub) = &g.sub_stage { push_lifting_grads_refs(sub, out); }
}

impl LlamaTrainer {
    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut out = Vec::new();
        out.push(&self.model.tok_emb);
        out.push(&self.model.norm_f);
        for b in &self.model.blocks { push_block_refs(b, &mut out); }
        out.push(&self.m_emb); out.push(&self.v_emb);
        out.push(&self.m_norm_f); out.push(&self.v_norm_f);
        for o in &self.opt_blocks { push_block_opt_refs(o, &mut out); }
        out
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut out = Vec::new();
        out.push(&mut self.model.tok_emb);
        out.push(&mut self.model.norm_f);
        for b in &mut self.model.blocks { push_block_mut(b, &mut out); }
        out.push(&mut self.m_emb); out.push(&mut self.v_emb);
        out.push(&mut self.m_norm_f); out.push(&mut self.v_norm_f);
        for o in &mut self.opt_blocks { push_block_opt_mut(o, &mut out); }
        out
    }
}

impl GaloisTrainer {
    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut out = Vec::new();
        out.push(&self.model.tok_emb);
        out.push(&self.model.norm_f);
        out.push(&self.model.mtp_norm); out.push(&self.model.mtp_w);
        for b in &self.model.entry_blocks { push_block_refs(b, &mut out); }
        for l in &self.model.liftings { push_lifting_refs(l, &mut out); }
        for b in &self.model.exit_blocks { push_block_refs(b, &mut out); }
        out.push(&self.m_emb); out.push(&self.v_emb);
        out.push(&self.m_norm_f); out.push(&self.v_norm_f);
        out.push(&self.m_mtp_norm); out.push(&self.v_mtp_norm);
        out.push(&self.m_mtp_w); out.push(&self.v_mtp_w);
        for o in &self.opt_entry { push_block_opt_refs(o, &mut out); }
        for o in &self.opt_liftings { push_lifting_opt_refs(o, &mut out); }
        for o in &self.opt_exit { push_block_opt_refs(o, &mut out); }
        out
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut out = Vec::new();
        out.push(&mut self.model.tok_emb);
        out.push(&mut self.model.norm_f);
        out.push(&mut self.model.mtp_norm); out.push(&mut self.model.mtp_w);
        for b in &mut self.model.entry_blocks { push_block_mut(b, &mut out); }
        for l in &mut self.model.liftings { push_lifting_mut(l, &mut out); }
        for b in &mut self.model.exit_blocks { push_block_mut(b, &mut out); }
        out.push(&mut self.m_emb); out.push(&mut self.v_emb);
        out.push(&mut self.m_norm_f); out.push(&mut self.v_norm_f);
        out.push(&mut self.m_mtp_norm); out.push(&mut self.v_mtp_norm);
        out.push(&mut self.m_mtp_w); out.push(&mut self.v_mtp_w);
        for o in &mut self.opt_entry { push_block_opt_mut(o, &mut out); }
        for o in &mut self.opt_liftings { push_lifting_opt_mut(o, &mut out); }
        for o in &mut self.opt_exit { push_block_opt_mut(o, &mut out); }
        out
    }
}
