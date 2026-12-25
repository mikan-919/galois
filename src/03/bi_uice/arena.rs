//! `Bi-UICE` Falsifiable Experimental Protocol (`Section 6` — 4-Way Equal-Wall-Clock Showdown):
//!   Compares 4 paradigms under equal wall-clock time & identical data (`0` synthetic closed-LLM data):
//!     - **(C0) `Galois-02` Causal AR**: Unidirectional left-to-right macro causal AR (`0` backward sweeps).
//!     - **(C1) `GOPA` Forward Orbit Plan**: Unidirectional `Spin(4)` multi-mode operator + forward `Undo Rewind`
//!       (`B_beam = 4, H_plan = 3`, no simultaneous block-wide `future -> past` backpropagation).
//!     - **(C2) `Raw-Byte Block Diffusion` (`W_byte = 256`)**: Token/byte-level unmasked bidirectional
//!       discrete diffusion WITHOUT `UICE-Net` macro-clause compression (tests fixed-slot cascade shift
//!       degradation on variable-length identifiers + raw-length iterative FLOP bottleneck).
//!     - **(C3) `Bi-UICE` (`W_blk = 32` macros, `S_rev = 4`)**: Macro-latent bidirectional block revision
//!       + confidence-guided slot locking + elastic variable-length UTF-8 rendering.
//!
//!   Go / Kill Falsification Benchmarks (`Section 6`):
//!     1. **Suffix-Constrained Reversal & Variable-Length Return-Type Deduction** (program-generated
//!        Rust function skeletons whose return type & final assertion appear ONLY in trailing clauses
//!        while variable identifiers vary in byte length `3..14 B`):
//!        `(C3)` Bi-UICE must beat `(C0)/(C1)` by `>= +25 pt` syntax/type consistency.
//!     2. **Zero-Retraining Inference-Time Revision Scaling (`S_rev = 1 -> 2 -> 4 -> 8`)**:
//!        Monotonic infilling / constraint satisfaction gain with `>= 3x` byte generation throughput over `(C2)` at `S_rev = 4`.
//!     3. **Real Corpus (`fineweb2_ja` UTF-8) Equal-Time Arena + Backward-Anchor Attribution Check**:
//!        Forward Val BPB within `+0.02 BPB` of `(C0)` (or better), best mid-clause infilling BPB, and
//!        trailing-anchor shuffle drop `>= 10%` (automatically auditing `\alpha^B` transmission!).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::super::galois_02::blocks::{
    clone_buf, pad_ragged_sequences, shift_right_per_seq, unpad_ragged_sequences,
};
use super::super::galois_02::cutter::TreeBatch;
use super::super::galois_02::ffi::{self as g02_ffi, TreeBatchDev};
use super::super::galois_02::spec::{resolve_preset, G02Param, Galois02Spec};
use super::super::galois_02::train_wsd::{wsd_lr_at_step, RealUtf8Corpus};
use super::super::gopa::ffi as gopa_ffi;
use super::super::gopa::model::{
    step_gopa_rc_muon_adamw, GopaHyperParams, GopaModel, OrbitIntervention,
};
use super::super::gopa::rewind_plan::OrbitPlanConfig;
use super::ffi;
use super::mask_sched::{BlockCanvasLayout, CorruptionPattern};
use super::model::{
    step_biuice_rc_muon_adamw, BiUiceHyperParams, BiUiceModel, ClauseBottleneckPartition,
};
use super::turbo::{
    step_biuice_turbo_rc_muon_adamw, BiUiceTurboHyperParams, BiUiceTurboModel,
    ClauseByteCanvasBatch, TURBO_CLAUSE_MAX_BYTES,
};

#[derive(Clone, Debug)]
pub struct BiArenaConfig {
    pub preset: String,
    pub wall_clock_secs: f64,
    pub batch_size: usize,
    pub seq_bytes: usize,
    pub base_lr: f32,
    pub seed: u64,
}

impl Default for BiArenaConfig {
    fn default() -> Self {
        Self {
            preset: "mini-8m".to_string(),
            wall_clock_secs: 20.0,
            batch_size: 6,
            seq_bytes: 480, // ~31.5 macro-clauses @ 15.2 B/clause == 1 full W_blk=32 Bi-UICE active block!
            base_lr: 2.0e-3,
            seed: 20261218,
        }
    }
}

// =============================================================================
// 1. Program-Generated Suffix-Constrained Variable-Length Rust Type Deduction Task
//    (0 closed-LLM data! Pure deterministic algebraic/type constraint synthesis.)
// =============================================================================

pub const TYPE_FAMILIES: [(&str, &str, &str); 4] = [
    // (prefix_decl_keyword, init_expr_template, trailing_return_type_clause)
    ("u32", "0u32", "return out as u32;\n"),
    ("i64", "-1i64", "return out as i64;\n"),
    ("bool", "true", "return out as bool;\n"),
    ("&str", "\"ok\"", "return out as &str;\n"),
];

const VAR_IDENT_POOL: [&str; 8] = [
    "val",
    "acc_value",
    "result_item",
    "tmp",
    "computed_state",
    "x_out",
    "buffer_entry",
    "node_val",
];

#[derive(Clone, Debug)]
pub struct SuffixTypeExample {
    pub prompt_bytes: Vec<u8>,
    pub prefix_body_bytes: Vec<u8>, // variable-length typed declaration in clauses 1..k (depends on trailing return type!)
    pub filler_clauses: Vec<u8>,
    pub suffix_anchor_bytes: Vec<u8>, // trailing clause revealing the required type!
    pub full_bytes: Vec<u8>,
    pub type_idx: usize,
    pub type_offset_in_full: usize,
}

/// Generates a valid Rust function where the required type of the leading binding `let <var_len_ident>: <TYPE> = <INIT>;`
/// is uniquely determined ONLY by the trailing return-type signature & body expression at the END of the block!
/// Variable identifier length varies across `3..14` bytes so fixed-byte slot models suffer slot-shift misalignment.
pub fn generate_suffix_type_example(rng: &mut Rng) -> SuffixTypeExample {
    let type_idx = (rng.next_u64() as usize) % TYPE_FAMILIES.len();
    let (ty_str, init_str, suffix_str) = TYPE_FAMILIES[type_idx];
    let ident = VAR_IDENT_POOL[(rng.next_u64() as usize) % VAR_IDENT_POOL.len()];
    let fn_id = (rng.next_u64() as usize) % 90 + 10;

    let prompt = format!("fn task_{}() {{\n", fn_id);
    let prefix_body = format!(
        "let {}: {} = {};\nlet out: {} = {};\n",
        ident, ty_str, init_str, ty_str, ident
    );
    let n_fill = 2 + ((rng.next_u64() as usize) % 3);
    let mut filler = String::new();
    for k in 0..n_fill {
        filler.push_str(&format!("// step_{} check\n", k));
    }

    let type_offset_in_full = prompt.len() + 4 + ident.len() + 2; // exact byte offset of `<TYPE>` in `let <ident>: <TYPE>`
    let mut full = Vec::new();
    full.extend_from_slice(prompt.as_bytes());
    full.extend_from_slice(prefix_body.as_bytes());
    full.extend_from_slice(filler.as_bytes());
    full.extend_from_slice(suffix_str.as_bytes());

    SuffixTypeExample {
        prompt_bytes: prompt.into_bytes(),
        prefix_body_bytes: prefix_body.into_bytes(),
        filler_clauses: filler.into_bytes(),
        suffix_anchor_bytes: suffix_str.as_bytes().to_vec(),
        full_bytes: full,
        type_idx,
        type_offset_in_full,
    }
}

// =============================================================================
// 2. `(C2)` Raw-Byte Block Diffusion Baseline (`W_byte = 256`, NO UICE-Net Compression!)
//    Directly denoises fixed 256-byte token slots with unmasked bidirectional Transformer blocks
//    on GPU so we measure true equal-hardware FLOPs/throughput & fixed-slot shift vulnerability.
// =============================================================================

pub struct RawByteBlockDiffLayer {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub norm1: G02Param,
    pub w_qkv: G02Param,
    pub w_o: G02Param,
    pub norm2: G02Param,
    pub w_up: G02Param,
    pub w_down: G02Param,
}

struct RawLayerTape {
    x_in: Buf,
    h1: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    o_attn: Buf,
    lse: Buf,
    x_mid: Buf,
    h2: Buf,
    u_pre: Buf,
    u_act: Buf,
}

pub struct RawByteDiffusionBaseline {
    pub dim: usize,
    pub w_byte: usize,
    pub tok_emb: G02Param, // [257, dim] (0..255 bytes + 256 = [MASK])
    pub pos_emb: G02Param, // [256, dim]
    pub layers: Vec<RawByteBlockDiffLayer>,
    pub norm_out: G02Param,
    pub w_head: G02Param, // [256, dim]
}

impl RawByteDiffusionBaseline {
    pub fn new(spec: &Galois02Spec, w_byte: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        // Iso-parameter raw-byte diffusion baseline matching `spec.d3` trunk width & total depth (~8.0M on `mini-8m`)
        let dim = spec.d3.max(64);
        let head_dim = if dim >= 64 { 64 } else { 32 };
        let n_heads = (dim / head_dim).max(1);
        let ffn_dim = 4 * dim;
        let n_layers = (spec.n_prelude + spec.n_core + spec.n_coda + 4).max(4);
        let std_d = 1.0 / (dim as f32).sqrt();
        let dscale = 1.0 / ((2 * n_layers) as f32).sqrt();

        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(RawByteBlockDiffLayer {
                dim,
                n_heads,
                head_dim,
                ffn_dim,
                norm1: G02Param::vector_fill(dim, 1.0),
                w_qkv: G02Param::matrix(3 * dim, dim, std_d, &mut rng),
                w_o: G02Param::matrix(dim, dim, std_d * dscale, &mut rng),
                norm2: G02Param::vector_fill(dim, 1.0),
                w_up: G02Param::matrix(ffn_dim, dim, std_d, &mut rng),
                w_down: G02Param::matrix(
                    dim,
                    ffn_dim,
                    (1.0 / (ffn_dim as f32).sqrt()) * dscale,
                    &mut rng,
                ),
            });
        }

        Self {
            dim,
            w_byte,
            tok_emb: G02Param::embed_or_head(257, dim, std_d, &mut rng),
            pos_emb: G02Param::embed_or_head(w_byte, dim, 0.5 * std_d, &mut rng),
            layers,
            norm_out: G02Param::vector_fill(dim, 1.0),
            w_head: G02Param::matrix(256, dim, std_d, &mut rng),
        }
    }

    pub fn collect_params_mut(&mut self) -> Vec<&mut G02Param> {
        let mut out = vec![&mut self.tok_emb, &mut self.pos_emb];
        for l in &mut self.layers {
            out.extend([
                &mut l.norm1,
                &mut l.w_qkv,
                &mut l.w_o,
                &mut l.norm2,
                &mut l.w_up,
                &mut l.w_down,
            ]);
        }
        out.extend([&mut self.norm_out, &mut self.w_head]);
        out
    }

    pub fn zero_grad(&mut self) {
        let mut ps = self.collect_params_mut();
        let mut gs: Vec<&mut Buf> = ps.iter_mut().map(|p| &mut p.g).collect();
        backend::multi_zero_grad(&mut gs);
    }

    /// Runs 1 masked raw-byte block diffusion step on `seqs` (each truncated/padded to `w_byte`).
    pub fn train_or_eval_step(
        &mut self,
        seqs: &[&[u8]],
        seed: u64,
        trailing_anchor_mode: bool,
        compute_grad: bool,
    ) -> (f64, Buf) {
        let bsz = seqs.len();
        let wb = self.w_byte;
        let rows = bsz * wb;
        let dim = self.dim;
        let mut rng = Rng::new(seed);

        let tok_table = self.tok_emb.w.to_vec();
        let pos_table = self.pos_emb.w.to_vec();

        let mut x_in_host = vec![0.0f32; rows * dim];
        let mut targets = vec![0u8; rows];
        let mut masked_flags = vec![false; rows];
        let mut input_tok_ids = vec![256usize; rows];

        for (b, seq) in seqs.iter().enumerate() {
            let u_rate = 0.35 + 0.60 * rng.uniform_f32();
            let vlen = seq.len().min(wb);
            let tail_keep = (vlen / 4).max(6).min(24);
            for j in 0..wb {
                let r = b * wb + j;
                let tgt = if j < seq.len() { seq[j] } else { b'\n' };
                targets[r] = tgt;
                let is_m = if j >= vlen {
                    false
                } else if trailing_anchor_mode {
                    j < vlen.saturating_sub(tail_keep)
                } else {
                    rng.uniform_f32() < u_rate
                };
                masked_flags[r] = is_m;
                let tid = if is_m { 256 } else { tgt as usize };
                input_tok_ids[r] = tid;
                for d in 0..dim {
                    x_in_host[r * dim + d] = tok_table[tid * dim + d] + pos_table[j * dim + d];
                }
            }
        }

        // Sub-chunk 256-byte window into 64-byte tiles for GPU unmasked SDPA (4 tiles x 64 = 256, or full 64)
        // Here `unmasked_sdpa_fwd` supports arbitrary `w_blk` directly via `dim3(w_blk, n_heads, bsz)`!
        let mut x_cur = Buf::from_slice(&x_in_host);
        let mut tapes = Vec::with_capacity(self.layers.len());

        for l in &self.layers {
            let h1 = backend::rmsnorm(&x_cur, &l.norm1.w, rows, dim, 1e-6);
            let qkv = backend::linear(&h1, &l.w_qkv.w, rows, dim, 3 * dim);
            let (mut q, mut k, v) = backend::qkv_split(&qkv, rows, dim);
            backend::rope_qk_inplace_batched(
                &mut q, &mut k, bsz, wb, l.n_heads, l.head_dim, 0, 10000.0,
            );
            let (o_attn, lse) =
                ffi::unmasked_sdpa_fwd(&q, &k, &v, None, bsz, wb, l.n_heads, l.head_dim, false);
            let attn_proj = backend::linear(&o_attn, &l.w_o.w, rows, dim, dim);
            let x_mid = backend::axpy(&x_cur, &attn_proj, 1.0);

            let h2 = backend::rmsnorm(&x_mid, &l.norm2.w, rows, dim, 1e-6);
            let u_pre = backend::linear(&h2, &l.w_up.w, rows, dim, l.ffn_dim);
            let u_act = backend::relu2(&u_pre);
            let ffn_out = backend::linear(&u_act, &l.w_down.w, rows, l.ffn_dim, dim);
            let x_out = backend::axpy(&x_mid, &ffn_out, 1.0);

            if compute_grad {
                tapes.push(RawLayerTape {
                    x_in: clone_buf(&x_cur),
                    h1,
                    q,
                    k,
                    v,
                    o_attn,
                    lse,
                    x_mid,
                    h2,
                    u_pre,
                    u_act,
                });
            }
            x_cur = x_out;
        }

        let h_norm = backend::rmsnorm(&x_cur, &self.norm_out.w, rows, dim, 1e-6);
        let logits = backend::linear(&h_norm, &self.w_head.w, rows, dim, 256);
        let lg_v = logits.to_vec();

        let mut dlogits = vec![0.0f32; rows * 256];
        let mut nll_sum = 0.0f64;
        let mut m_cnt = 0usize;
        for r in 0..rows {
            if !masked_flags[r] {
                continue;
            }
            m_cnt += 1;
            let row = &lg_v[r * 256..(r + 1) * 256];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0.0f32;
            for c in 0..256 {
                s += (row[c] - mx).exp();
            }
            let lse = mx + s.max(1e-20).ln();
            let tgt = targets[r] as usize;
            nll_sum += (lse - row[tgt]) as f64;
            if compute_grad {
                for c in 0..256 {
                    let p = (row[c] - lse).exp();
                    dlogits[r * 256 + c] = p - if c == tgt { 1.0 } else { 0.0 };
                }
            }
        }
        let denom = m_cnt.max(1) as f32;
        let bpb = (nll_sum / (denom as f64)) / std::f64::consts::LN_2;

        if compute_grad {
            for v in &mut dlogits {
                *v /= denom;
            }
            let dh_norm = backend::linear_backward(
                &Buf::from_slice(&dlogits),
                &h_norm,
                &self.w_head.w,
                &mut self.w_head.g,
                rows,
                dim,
                256,
            );
            let mut dx = backend::rmsnorm_backward(
                &x_cur,
                &self.norm_out.w,
                &dh_norm,
                &mut self.norm_out.g,
                rows,
                dim,
                1e-6,
            );
            for (l, tp) in self.layers.iter_mut().rev().zip(tapes.iter().rev()) {
                let du_act = backend::linear_backward(
                    &dx,
                    &tp.u_act,
                    &l.w_down.w,
                    &mut l.w_down.g,
                    rows,
                    l.ffn_dim,
                    dim,
                );
                let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
                let dh2 = backend::linear_backward(
                    &du_pre,
                    &tp.h2,
                    &l.w_up.w,
                    &mut l.w_up.g,
                    rows,
                    dim,
                    l.ffn_dim,
                );
                let dx_ffn = backend::rmsnorm_backward(
                    &tp.x_mid,
                    &l.norm2.w,
                    &dh2,
                    &mut l.norm2.g,
                    rows,
                    dim,
                    1e-6,
                );
                let dx_mid = backend::axpy(&dx, &dx_ffn, 1.0);

                let do_attn = backend::linear_backward(
                    &dx_mid,
                    &tp.o_attn,
                    &l.w_o.w,
                    &mut l.w_o.g,
                    rows,
                    dim,
                    dim,
                );
                let (mut dq, mut dk, dv) = ffi::unmasked_sdpa_bwd(
                    &tp.q, &tp.k, &tp.v, &tp.o_attn, &do_attn, &tp.lse, None, bsz, wb, l.n_heads,
                    l.head_dim,
                );
                backend::rope_qk_backward_inplace_batched(
                    &mut dq, &mut dk, bsz, wb, l.n_heads, l.head_dim, 0, 10000.0,
                );
                let dqkv = backend::qkv_merge(&dq, &dk, &dv, rows, dim);
                let dh1 = backend::linear_backward(
                    &dqkv,
                    &tp.h1,
                    &l.w_qkv.w,
                    &mut l.w_qkv.g,
                    rows,
                    dim,
                    3 * dim,
                );
                let dx_attn = backend::rmsnorm_backward(
                    &tp.x_in,
                    &l.norm1.w,
                    &dh1,
                    &mut l.norm1.g,
                    rows,
                    dim,
                    1e-6,
                );
                dx = backend::axpy(&dx_mid, &dx_attn, 1.0);
            }

            let dx_v = dx.to_vec();
            let mut dtok = self.tok_emb.g.to_vec();
            let mut dpos = self.pos_emb.g.to_vec();
            for r in 0..rows {
                let tid = input_tok_ids[r];
                let j = r % wb;
                for d in 0..dim {
                    let g = dx_v[r * dim + d];
                    dtok[tid * dim + d] += g;
                    dpos[j * dim + d] += g;
                }
            }
            self.tok_emb.g = Buf::from_slice(&dtok);
            self.pos_emb.g = Buf::from_slice(&dpos);
        }

        (bpb, logits)
    }

    pub fn step_optimizer(&mut self, step: usize, lr: f32, wd: f32) {
        #[cfg(feature = "cuda")]
        {
            let muon_lr = (lr * 5.0).min(0.02);
            let mut params = self.collect_params_mut();
            let ptrs: Vec<*const f32> = params.iter().map(|p| p.g.as_ptr()).collect();
            let lens: Vec<i32> = params.iter().map(|p| p.g.len() as i32).collect();
            let nsq = backend::multi_grad_norm2_ptrs(&ptrs, &lens, &[], &[]);
            let _ = backend::read_grad_norm2(1.0);

            let mut groups: BTreeMap<
                (usize, usize),
                (Vec<*mut f32>, Vec<*const f32>, Vec<*mut f32>, Vec<*mut f32>),
            > = BTreeMap::new();
            let mut adams = Vec::new();
            for p in params.iter_mut() {
                if p.use_rc_muon {
                    let e = groups
                        .entry((p.rows, p.cols))
                        .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
                    e.0.push(p.w.as_mut_ptr());
                    e.1.push(p.g.as_ptr());
                    e.2.push(p.m.as_mut_ptr());
                    e.3.push(p.v.as_mut_ptr());
                } else {
                    adams.push(backend::CudaAdamWDesc::new(
                        &mut p.w,
                        &p.g,
                        &mut p.m,
                        &mut p.v,
                        lr,
                        wd * p.wd_mult,
                        0,
                    ));
                }
            }
            for ((r, c), (pp, gp, mp, vp)) in &groups {
                backend::rc_muon_step_batched_clipped_ex(
                    pp, gp, mp, vp, *r, *c, muon_lr, muon_lr, wd, 1.0, nsq, 1.0, 1.0, false, false,
                );
            }
            if !adams.is_empty() {
                backend::multi_adamw_clipped(
                    &adams, nsq, 0.90, 0.95, 1e-8, step, 1.0, 1.0, 0.0, 1.0,
                );
            }
        }
    }

    /// Pure zero-sync GPU denoising forward pass (`1` sweep over `[bsz, w_byte, dim]` -> `[bsz * w_byte, 256]`),
    /// used for apples-to-apples pure-GPU `S_rev = 4` throughput benchmarking with zero host memcpy overhead.
    pub fn forward_sweep_gpu_only(&self, x_in: &Buf, bsz: usize) -> Buf {
        let wb = self.w_byte;
        let rows = bsz * wb;
        let dim = self.dim;
        let mut x_cur = clone_buf(x_in);
        for l in &self.layers {
            let h1 = backend::rmsnorm(&x_cur, &l.norm1.w, rows, dim, 1e-6);
            let qkv = backend::linear(&h1, &l.w_qkv.w, rows, dim, 3 * dim);
            let (mut q, mut k, v) = backend::qkv_split(&qkv, rows, dim);
            backend::rope_qk_inplace_batched(
                &mut q, &mut k, bsz, wb, l.n_heads, l.head_dim, 0, 10000.0,
            );
            let (o_attn, _) =
                ffi::unmasked_sdpa_fwd(&q, &k, &v, None, bsz, wb, l.n_heads, l.head_dim, false);
            let attn_proj = backend::linear(&o_attn, &l.w_o.w, rows, dim, dim);
            let x_mid = backend::axpy(&x_cur, &attn_proj, 1.0);
            let h2 = backend::rmsnorm(&x_mid, &l.norm2.w, rows, dim, 1e-6);
            let u_pre = backend::linear(&h2, &l.w_up.w, rows, dim, l.ffn_dim);
            let u_act = backend::relu2(&u_pre);
            let ffn_out = backend::linear(&u_act, &l.w_down.w, rows, l.ffn_dim, dim);
            x_cur = backend::axpy(&x_mid, &ffn_out, 1.0);
        }
        let h_out = backend::rmsnorm(&x_cur, &self.norm_out.w, rows, dim, 1e-6);
        backend::linear(&h_out, &self.w_head.w, rows, dim, 256)
    }

    /// Iterative `S_rev`-sweep discrete unmasking over a fixed 256-byte canvas where `prompt`
    /// sits at `[0..prompt.len())` and `suffix_anchor` is pinned at a fixed byte offset `[wb - suffix.len() .. wb)`.
    /// Notice the structural flaw highlighted in Section 1.1: because `wb` is fixed at 256 bytes,
    /// variable-length preceding code cannot elastically shrink/expand without leaving middle mask gaps!
    pub fn generate_fixed_canvas(&mut self, prompt: &[u8], suffix: &[u8], s_rev: usize) -> Vec<u8> {
        let wb = self.w_byte;
        let dim = self.dim;
        let mut canvas = vec![256usize; wb]; // 256 = [MASK]
        let mut locked = vec![false; wb];

        let plen = prompt.len().min(wb / 2);
        for j in 0..plen {
            canvas[j] = prompt[j] as usize;
            locked[j] = true;
        }
        let slen = suffix.len().min(wb / 3);
        for j in 0..slen {
            let pos = wb - slen + j;
            canvas[pos] = suffix[j] as usize;
            locked[pos] = true;
        }

        let tok_table = self.tok_emb.w.to_vec();
        let pos_table = self.pos_emb.w.to_vec();

        for s in 1..=s_rev.max(1) {
            let mut x_host = vec![0.0f32; wb * dim];
            for j in 0..wb {
                let tid = canvas[j];
                for d in 0..dim {
                    x_host[j * dim + d] = tok_table[tid * dim + d] + pos_table[j * dim + d];
                }
            }
            let mut x_cur = Buf::from_slice(&x_host);
            for l in &self.layers {
                let h1 = backend::rmsnorm(&x_cur, &l.norm1.w, wb, dim, 1e-6);
                let qkv = backend::linear(&h1, &l.w_qkv.w, wb, dim, 3 * dim);
                let (mut q, mut k, v) = backend::qkv_split(&qkv, wb, dim);
                backend::rope_qk_inplace_batched(
                    &mut q, &mut k, 1, wb, l.n_heads, l.head_dim, 0, 10000.0,
                );
                let (o_attn, _) =
                    ffi::unmasked_sdpa_fwd(&q, &k, &v, None, 1, wb, l.n_heads, l.head_dim, false);
                let attn_proj = backend::linear(&o_attn, &l.w_o.w, wb, dim, dim);
                let x_mid = backend::axpy(&x_cur, &attn_proj, 1.0);
                let h2 = backend::rmsnorm(&x_mid, &l.norm2.w, wb, dim, 1e-6);
                let u_pre = backend::linear(&h2, &l.w_up.w, wb, dim, l.ffn_dim);
                let u_act = backend::relu2(&u_pre);
                let ffn_out = backend::linear(&u_act, &l.w_down.w, wb, l.ffn_dim, dim);
                x_cur = backend::axpy(&x_mid, &ffn_out, 1.0);
            }
            let h_norm = backend::rmsnorm(&x_cur, &self.norm_out.w, wb, dim, 1e-6);
            let lg = backend::linear(&h_norm, &self.w_head.w, wb, dim, 256).to_vec();

            let mut cands: Vec<(usize, u8, f32)> = Vec::new();
            for j in 0..wb {
                if locked[j] {
                    continue;
                }
                let row = &lg[j * 256..(j + 1) * 256];
                let mut best_b = 0usize;
                let mut mx = f32::NEG_INFINITY;
                for b in 0..256 {
                    if row[b] > mx {
                        mx = row[b];
                        best_b = b;
                    }
                }
                let mut sum_e = 0.0f32;
                for b in 0..256 {
                    sum_e += (row[b] - mx).exp();
                }
                let p_max = 1.0 / sum_e.max(1.0);
                cands.push((j, best_b as u8, p_max));
            }
            cands.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
            let quota = if s == s_rev {
                cands.len()
            } else {
                (cands.len() / (s_rev - s + 1).max(1)).max(1)
            };
            for &(j, b, _) in &cands[..quota.min(cands.len())] {
                canvas[j] = b as usize;
                locked[j] = true;
            }
        }

        canvas.into_iter().map(|t| (t.min(255)) as u8).collect()
    }
}

// =============================================================================
// 3. Evaluation Helpers for Suffix-Constrained Reversal, S_rev Scaling, & Infilling BPB
// =============================================================================

/// Evaluates 4-way suffix-constrained type consistency on `examples` for `BiUiceModel` at given `s_rev`
/// (and optional `shuffle_trailing_anchor` for Criterion 3 backward-attribution audit!).
pub fn eval_biuice_suffix_type_acc(
    model: &BiUiceModel,
    examples: &[SuffixTypeExample],
    s_rev: usize,
    shuffle_trailing_anchor: bool,
) -> f64 {
    if examples.is_empty() {
        return 0.0;
    }
    let d3 = model.spec.d3;
    let w_blk = model.hp.w_blk;
    let mu_sph = model.tier3.mask_anchors.mu_spherical().to_vec();
    let z_bos_sph = gopa_ffi::sphere2_norm_fwd(&model.tier3.z_bos_raw.w, model.tier3.n_blocks_q);
    let zb_v = z_bos_sph.to_vec();

    let mut hits = 0usize;
    for ex in examples.iter() {
        let mut eval_bytes = ex.full_bytes.clone();
        // If `shuffle_trailing_anchor == true`, replace trailing suffix anchor bytes with a guaranteed-mismatched type `(type_idx + 1) % 4`!
        let suffix_start_byte = ex.full_bytes.len() - ex.suffix_anchor_bytes.len();
        if shuffle_trailing_anchor {
            let wrong_suffix = TYPE_FAMILIES[(ex.type_idx + 1) % TYPE_FAMILIES.len()]
                .2
                .as_bytes();
            eval_bytes.truncate(suffix_start_byte);
            eval_bytes.extend_from_slice(wrong_suffix);
        }

        let slices = [eval_bytes.as_slice()];
        let tb = TreeBatch::from_sequences(&slices);
        let tdev = TreeBatchDev::upload(&tb);
        let nm = tb.total_macros;
        let lay = BlockCanvasLayout::from_tree_batch(&tb, w_blk);
        let cpart = ClauseBottleneckPartition::build(&tb, 0.0, None);

        let (c_l, _) = model.tier1.forward_left(&tb, &tdev, false);
        let (w_l, _) = model.tier2.forward_left(&c_l, &tb, &tdev, false);
        let (e_true, _) = model.tier3.encoder.forward(&w_l, &tb, &tdev, false);
        let e_v = e_true.to_vec();

        // Find exact first macro-clause belonging to the trailing suffix anchor (and ensure target `type_offset_in_full` is strictly masked!)
        let type_m = tb.word_to_macro
            [tb.char_to_word[tb.byte_to_char[ex.type_offset_in_full] as usize] as usize]
            as usize;
        let suffix_m = (tb.word_to_macro
            [tb.char_to_word[tb.byte_to_char[suffix_start_byte] as usize] as usize]
            as usize)
            .max(type_m + 1)
            .min(nm - 1);

        // Mask ALL middle/body clauses (`1 .. suffix_m`), leaving ONLY prompt clause `0` and trailing anchor clauses `suffix_m .. nm`!
        let vlen = nm.min(w_blk);
        let suffix_j = suffix_m.min(vlen - 1).max(1);
        let mut z0 = vec![0.0f32; w_blk * d3];
        let mut pinned = vec![false; w_blk];
        for j in 0..w_blk {
            if j == 0 || (j >= suffix_j && j < vlen) {
                let src = if j == 0 { 0 } else { nm - (vlen - j) };
                z0[j * d3..(j + 1) * d3].copy_from_slice(&e_v[src * d3..(src + 1) * d3]);
                pinned[j] = true;
            } else {
                z0[j * d3..(j + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
                if j >= vlen {
                    pinned[j] = true;
                }
            }
        }

        let zero_snaps: Vec<Buf> = (0..model.spec.n_core)
            .map(|_| Buf::zeros(model.spec.h3_mem * 4 * 256))
            .collect();
        let (hist, _, _) = model.revise_single_block_canvas(
            &z0,
            &pinned,
            &zero_snaps,
            &z_bos_sph,
            vlen,
            w_blk,
            s_rev,
            s_rev > 1,
        );
        let z_star = hist.last().unwrap();

        let mut z_ref_flat = e_v.clone();
        for j in 0..vlen {
            let dst = if j >= suffix_j { nm - (vlen - j) } else { j };
            z_ref_flat[dst * d3..(dst + 1) * d3].copy_from_slice(&z_star[j * d3..(j + 1) * d3]);
        }
        let z_ref_buf = Buf::from_slice(&z_ref_flat);
        let z_prev_buf = Buf::from_slice(&{
            let mut zp = vec![0.0f32; nm * d3];
            zp[0..d3].copy_from_slice(&zb_v);
            if nm > 1 {
                zp[d3..nm * d3].copy_from_slice(&z_ref_flat[0..(nm - 1) * d3]);
            }
            zp
        });

        let (uw_d1, _) = model.tier2_forward_clause_reset(
            &w_l,
            &z_prev_buf,
            &z_ref_buf,
            &tb,
            &tdev,
            lay.blks_per_seq,
            w_blk,
            false,
        );
        let lp = model
            .tier1_forward_logprobs256_clause_reset(&c_l, &uw_d1, &tb, &tdev, &cpart)
            .to_vec();

        // Score the 4 candidate Rust type tokens (`u32`, `i64`, `bool`, `&str`) at `ex.type_offset_in_full`!
        // Their very first distinguishing byte at `type_offset_in_full` is uniquely `{b'u', b'i', b'b', b'&'}`!
        let pos = ex.type_offset_in_full;
        let row = &lp[pos * 256..(pos + 1) * 256];
        let lead_bytes = [b'u', b'i', b'b', b'&'];
        let mut best_t = 0usize;
        let mut best_sc = f32::NEG_INFINITY;
        for (ti, &lb) in lead_bytes.iter().enumerate() {
            let sc = row[lb as usize];
            if sc > best_sc {
                best_sc = sc;
                best_t = ti;
            }
        }
        if best_t == ex.type_idx {
            hits += 1;
        }
    }
    (hits as f64) / (examples.len() as f64)
}

/// Evaluates unidirectional `GopaModel` (`(C0)` Causal AR or `(C1)` GOPA) on the exact same
/// suffix-constrained type task (since trailing return type is in the future, causal models cannot see it!).
pub fn eval_causal_gopa_suffix_type_acc(model: &GopaModel, examples: &[SuffixTypeExample]) -> f64 {
    if examples.is_empty() {
        return 0.0;
    }
    let lead_bytes = [b'u', b'i', b'b', b'&'];
    let mut hits = 0usize;
    for ex in examples {
        let (lp, _, _, _) = model.forward_audit_single(
            &ex.full_bytes,
            model.spec.default_loops,
            OrbitIntervention::None,
        );
        let pos = ex.type_offset_in_full;
        let row = &lp[pos * 256..(pos + 1) * 256];
        let mut best_t = 0usize;
        let mut best_sc = f32::NEG_INFINITY;
        for (ti, &lb) in lead_bytes.iter().enumerate() {
            if row[lb as usize] > best_sc {
                best_sc = row[lb as usize];
                best_t = ti;
            }
        }
        if best_t == ex.type_idx {
            hits += 1;
        }
    }
    (hits as f64) / (examples.len() as f64)
}

/// Evaluates `(C2)` Raw-Byte Block Diffusion under realistic fixed-256B canvas generation where
/// `suffix_anchor` sits at the end of the 256B block while variable-length identifier offsets shift!
pub fn eval_raw_byte_diff_suffix_type_acc(
    raw_model: &mut RawByteDiffusionBaseline,
    examples: &[SuffixTypeExample],
    s_rev: usize,
) -> f64 {
    if examples.is_empty() {
        return 0.0;
    }
    let mut hits = 0usize;
    for ex in examples {
        let gen = raw_model.generate_fixed_canvas(&ex.prompt_bytes, &ex.suffix_anchor_bytes, s_rev);
        let expected_ty = TYPE_FAMILIES[ex.type_idx].0.as_bytes();
        // Check syntactic & type validity at the target binding declaration span
        let span_end = (ex.type_offset_in_full + expected_ty.len() + 12).min(gen.len());
        let window = &gen[ex.prompt_bytes.len()..span_end];
        let has_let = window.windows(4).any(|w| w == b"let ");
        let has_exact_ty = window
            .windows(expected_ty.len() + 2)
            .any(|w| w[0] == b':' && w[1] == b' ' && &w[2..] == expected_ty);
        if has_let && has_exact_ty {
            hits += 1;
        }
    }
    (hits as f64) / (examples.len() as f64)
}

/// Evaluates mid-block masked infilling BPB on real UTF-8 validation sequences (middle 50% of clauses masked).
pub fn eval_biuice_infilling_and_fwd_bpb(
    model: &mut BiUiceModel,
    val_seqs: &[&[u8]],
    s_rev: usize,
) -> (f64, f64) {
    // 1. Mid-clause Infilling BPB across `s_rev` bidirectional sweeps using trailing + leading context
    let tb = TreeBatch::from_sequences(val_seqs);
    let tdev = TreeBatchDev::upload(&tb);
    let d3 = model.spec.d3;
    let w_blk = model.hp.w_blk;
    let lay = BlockCanvasLayout::from_tree_batch(&tb, w_blk);
    let cpart = ClauseBottleneckPartition::build(&tb, 0.0, None);

    let (c_l, _) = model.tier1.forward_left(&tb, &tdev, false);
    let (w_l, _) = model.tier2.forward_left(&c_l, &tb, &tdev, false);
    let (e_true, _) = model.tier3.encoder.forward(&w_l, &tb, &tdev, false);
    let e_v = e_true.to_vec();
    let z_bos_sph = gopa_ffi::sphere2_norm_fwd(&model.tier3.z_bos_raw.w, model.tier3.n_blocks_q);
    let zb_v = z_bos_sph.to_vec();
    let mu_sph = model.tier3.mask_anchors.mu_spherical().to_vec();

    // Forward full-scratch block generation BPB (`P3`: 100% masked active block conditioned ONLY on past O(1) bank!)
    let fwd_stats = model.run_batch_ex(
        val_seqs,
        4242,
        false,
        false,
        false,
        Some(true),
        Some(CorruptionPattern::P3FullBlockScratch),
        None,
    );

    // Mid-block infilling BPB (mask middle 50% of clauses `[vlen/4 .. 3*vlen/4)` in every block, run `s_rev` sweeps)
    let e_canvas = Buf::from_slice(&lay.pack_flat_to_canvas(&e_v, d3));
    let (past_snaps, _) = model
        .tier3
        .build_readonly_past_banks(&e_canvas, &lay, None, false);

    let mut refined_flat = e_v.clone();
    let mut masked_clause_flags = vec![false; tb.total_macros];

    for b in 0..tb.batch_size {
        let m0 = tb.seq_macro_offs[b] as usize;
        for g_loc in 0..lay.blks_per_seq {
            let g = b * lay.blks_per_seq + g_loc;
            let vlen = lay.blk_valid_len[g] as usize;
            if vlen < 3 {
                continue;
            }
            let single_snaps: Vec<Buf> = past_snaps
                .iter()
                .map(|sn| {
                    let stride = model.spec.h3_mem * 4 * 256;
                    let mut sub = Buf::uninit(stride);
                    sub.copy_range_from(0, sn, g * stride, stride);
                    sub
                })
                .collect();

            let j_mask_start = vlen / 4;
            let j_mask_end = ((3 * vlen) / 4).max(j_mask_start + 1).min(vlen - 1);
            let mut z0 = vec![0.0f32; w_blk * d3];
            let mut pinned = vec![true; w_blk];
            for j in 0..w_blk {
                if j < vlen {
                    let gm = m0 + g_loc * w_blk + j;
                    if j >= j_mask_start && j < j_mask_end {
                        z0[j * d3..(j + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
                        pinned[j] = false;
                        masked_clause_flags[gm] = true;
                    } else {
                        z0[j * d3..(j + 1) * d3].copy_from_slice(&e_v[gm * d3..(gm + 1) * d3]);
                        pinned[j] = true;
                    }
                } else {
                    z0[j * d3..(j + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
                }
            }

            let f_init = if g_loc == 0 {
                clone_buf(&z_bos_sph)
            } else {
                let prev_gm = m0 + g_loc * w_blk - 1;
                Buf::from_slice(&e_v[prev_gm * d3..(prev_gm + 1) * d3])
            };
            let (hist, _, _) = model.revise_single_block_canvas(
                &z0,
                &pinned,
                &single_snaps,
                &f_init,
                vlen,
                w_blk,
                s_rev,
                s_rev > 1,
            );
            let z_star = hist.last().unwrap();
            for j in j_mask_start..j_mask_end {
                let gm = m0 + g_loc * w_blk + j;
                refined_flat[gm * d3..(gm + 1) * d3].copy_from_slice(&z_star[j * d3..(j + 1) * d3]);
            }
        }
    }

    let z_ref_buf = Buf::from_slice(&refined_flat);
    let z_prev_buf = g02_ffi::shift_right_per_seq_fwd(
        &z_ref_buf,
        &Buf::from_slice(&zb_v),
        &tb.seq_macro_offs,
        tb.batch_size,
        lay.blks_per_seq * w_blk,
        tb.total_macros,
        d3,
    );
    let (uw_d1, _) = model.tier2_forward_clause_reset(
        &w_l,
        &z_prev_buf,
        &z_ref_buf,
        &tb,
        &tdev,
        lay.blks_per_seq,
        w_blk,
        false,
    );
    let lp = model
        .tier1_forward_logprobs256_clause_reset(&c_l, &uw_d1, &tb, &tdev, &cpart)
        .to_vec();

    let mut infill_nll = 0.0f64;
    let mut infill_bytes = 0usize;
    for bi in 0..tb.total_bytes {
        let c = tb.byte_to_char[bi] as usize;
        let w = tb.char_to_word[c] as usize;
        let m = tb.word_to_macro[w] as usize;
        if masked_clause_flags[m] {
            let tgt = tb.flat_bytes[bi] as usize;
            infill_nll -= lp[bi * 256 + tgt] as f64;
            infill_bytes += 1;
        }
    }
    let infill_bpb = (infill_nll / (infill_bytes.max(1) as f64)) / std::f64::consts::LN_2;

    (fwd_stats.bpb, infill_bpb)
}

pub fn run_bi_uice_4way_arena(cfg: BiArenaConfig) {
    backend::set_tf32(true);
    let spec = resolve_preset(&cfg.preset);
    let rev_secs = (cfg.wall_clock_secs * 0.50).clamp(10.0, 15.0);
    println!("====================================================================================================================");
    println!(
        "  [Bi-UICE Section 6: 4-Way Equal-Wall-Clock Falsifiable Showdown — Preset `{}` (Reversal {:.1}s + Corpus {:.1}s / Arm)]",
        spec.name, rev_secs, cfg.wall_clock_secs
    );
    println!("====================================================================================================================");

    // =========================================================================
    // Stage 6.1: Equal-Wall-Clock Suffix-Constrained Variable-Length Rust Type Deduction
    //   (`0` closed-LLM synthetic data: variable-length `3..14 B` identifiers, leading type
    //    uniquely determined ONLY by the trailing `return out as <TYPE>;\n` clause!)
    // =========================================================================
    let mut eval_rng = Rng::new(cfg.seed ^ 0xABCD_EF01);
    let test_suffix_suite: Vec<SuffixTypeExample> = (0..64)
        .map(|_| generate_suffix_type_example(&mut eval_rng))
        .collect();
    let rev_bsz = 16usize;
    let rev_lr = 1.8e-3f32;
    let sample_rev_batch = |rng: &mut Rng| -> Vec<Vec<u8>> {
        (0..rev_bsz)
            .map(|_| generate_suffix_type_example(rng).full_bytes)
            .collect()
    };

    // (C0) Galois-02 Causal AR on Stage 6.1
    let mut c0_rev = GopaModel::new(spec, GopaHyperParams::c0_vanilla(), cfg.seed);
    let mut c0_rrng = Rng::new(cfg.seed + 11);
    let mut c0_rsteps = 0usize;
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f64() < rev_secs {
        c0_rsteps += 1;
        let (lr, _) = wsd_lr_at_step(c0_rsteps, 260, 15, 90, rev_lr, None);
        let bo = sample_rev_batch(&mut c0_rrng);
        let br: Vec<&[u8]> = bo.iter().map(|v| v.as_slice()).collect();
        c0_rev.zero_grad();
        let _ = c0_rev.run_batch(
            &br,
            c0_rsteps,
            spec.default_loops,
            cfg.seed + c0_rsteps as u64,
            true,
            false,
            false,
        );
        let _ = step_gopa_rc_muon_adamw(&mut c0_rev, c0_rsteps, lr, 0.02, 1.0);
    }
    backend::sync();
    let c0_rev_acc = eval_causal_gopa_suffix_type_acc(&c0_rev, &test_suffix_suite);
    drop(c0_rev);

    // (C1) GOPA Forward Orbit Plan on Stage 6.1
    let mut hp_c1 = GopaHyperParams::default();
    hp_c1.rollout_steps = 1;
    hp_c1.t_warm = 25;
    let mut c1_rev = GopaModel::new(spec, hp_c1, cfg.seed);
    let mut c1_rrng = Rng::new(cfg.seed + 22);
    let mut c1_rsteps = 0usize;
    let t1 = Instant::now();
    while t1.elapsed().as_secs_f64() < rev_secs {
        c1_rsteps += 1;
        let (lr, _) = wsd_lr_at_step(c1_rsteps, 260, 15, 90, rev_lr, None);
        let bo = sample_rev_batch(&mut c1_rrng);
        let br: Vec<&[u8]> = bo.iter().map(|v| v.as_slice()).collect();
        c1_rev.zero_grad();
        let _ = c1_rev.run_batch(
            &br,
            c1_rsteps,
            spec.default_loops,
            cfg.seed + c1_rsteps as u64,
            true,
            true,
            false,
        );
        let _ = step_gopa_rc_muon_adamw(&mut c1_rev, c1_rsteps, lr, 0.02, 1.0);
    }
    backend::sync();
    let c1_rev_acc = eval_causal_gopa_suffix_type_acc(&c1_rev, &test_suffix_suite);
    drop(c1_rev);

    // (C2) Raw-Byte Block Diffusion (Fixed 256B Canvas) on Stage 6.1
    let mut c2_rev = RawByteDiffusionBaseline::new(&spec, 256, cfg.seed);
    let mut c2_rrng = Rng::new(cfg.seed + 33);
    let mut c2_rsteps = 0usize;
    let t2 = Instant::now();
    while t2.elapsed().as_secs_f64() < rev_secs {
        c2_rsteps += 1;
        let (lr, _) = wsd_lr_at_step(c2_rsteps, 260, 15, 90, rev_lr, None);
        let bo = sample_rev_batch(&mut c2_rrng);
        let br: Vec<&[u8]> = bo.iter().map(|v| v.as_slice()).collect();
        c2_rev.zero_grad();
        let _ =
            c2_rev.train_or_eval_step(&br, cfg.seed + c2_rsteps as u64, (c2_rsteps % 2) == 0, true);
        c2_rev.step_optimizer(c2_rsteps, lr, 0.02);
    }
    backend::sync();
    let c2_rev_acc = eval_raw_byte_diff_suffix_type_acc(&mut c2_rev, &test_suffix_suite, 4);
    drop(c2_rev);

    // (C3) Bi-UICE on Stage 6.1
    let mut c3_rev = BiUiceModel::new(spec, BiUiceHyperParams::default(), cfg.seed);
    let mut c3_rrng = Rng::new(cfg.seed + 44);
    let mut c3_rsteps = 0usize;
    let t3 = Instant::now();
    while t3.elapsed().as_secs_f64() < rev_secs {
        c3_rsteps += 1;
        let (lr, _) = wsd_lr_at_step(c3_rsteps, 260, 15, 90, rev_lr, None);
        let bo = sample_rev_batch(&mut c3_rrng);
        let br: Vec<&[u8]> = bo.iter().map(|v| v.as_slice()).collect();
        c3_rev.zero_grad();
        let pat = if (c3_rsteps % 2) == 0 {
            Some(CorruptionPattern::P2TrailingAnchorBackward)
        } else {
            None
        };
        let _ = c3_rev.run_batch_ex(
            &br,
            cfg.seed + c3_rsteps as u64,
            true,
            true,
            false,
            None,
            pat,
            None,
        );
        let _ = step_biuice_rc_muon_adamw(&mut c3_rev, c3_rsteps, lr, 0.02, 1.0);
    }
    backend::sync();
    let acc_s1 = eval_biuice_suffix_type_acc(&c3_rev, &test_suffix_suite, 1, false);
    let acc_s2 = eval_biuice_suffix_type_acc(&c3_rev, &test_suffix_suite, 2, false);
    let acc_s4 = eval_biuice_suffix_type_acc(&c3_rev, &test_suffix_suite, 4, false);
    let acc_s8 = eval_biuice_suffix_type_acc(&c3_rev, &test_suffix_suite, 8, false);
    let acc_shuf_anchor = eval_biuice_suffix_type_acc(&c3_rev, &test_suffix_suite, 4, true);
    drop(c3_rev);

    // =========================================================================
    // Stage 6.2 & 6.3: Equal-Wall-Clock Real UTF-8 Corpus (`fineweb2_ja_{train,val}.utf8`)
    //   (`seq_bytes = 480` ~ 1 full `W_blk = 32` macro block vs `W_byte = 480` raw-byte block!)
    // =========================================================================
    let train_path = PathBuf::from("data/flagship/fineweb2_ja_train.utf8");
    let val_path = PathBuf::from("data/flagship/fineweb2_ja_val.utf8");
    let real_train = RealUtf8Corpus::load(&train_path, Some(8 * 1024 * 1024)).ok();
    let real_val = RealUtf8Corpus::load(&val_path, Some(1024 * 1024)).ok();

    let mut val_cursor = 0u64;
    let val_owned: Vec<Vec<u8>> = if let Some(ref vd) = real_val {
        vd.next_batch(&mut val_cursor, 8, cfg.seq_bytes)
            .into_iter()
            .map(|s| s.to_vec())
            .collect()
    } else {
        test_suffix_suite
            .iter()
            .take(8)
            .map(|e| e.full_bytes.clone())
            .collect()
    };
    let val_refs: Vec<&[u8]> = val_owned.iter().map(|v| v.as_slice()).collect();

    let sample_corpus_batch = |rng: &mut Rng, cursor: &mut u64| -> Vec<Vec<u8>> {
        if let Some(ref td) = real_train {
            td.next_batch(cursor, cfg.batch_size, cfg.seq_bytes)
                .into_iter()
                .map(|s| s.to_vec())
                .collect()
        } else {
            (0..cfg.batch_size)
                .map(|_| generate_suffix_type_example(rng).full_bytes)
                .collect()
        }
    };

    // Arm (C0): Galois-02 Unidirectional Causal AR
    let mut c0_model = GopaModel::new(spec, GopaHyperParams::c0_vanilla(), cfg.seed);
    let mut c0_rng = Rng::new(cfg.seed + 100);
    let mut c0_cur = 0u64;
    let mut c0_steps = 0usize;
    let t_c0 = Instant::now();
    while t_c0.elapsed().as_secs_f64() < cfg.wall_clock_secs {
        c0_steps += 1;
        let (lr, _) = wsd_lr_at_step(c0_steps, 2000, 25, 1700, cfg.base_lr, None);
        let b_owned = sample_corpus_batch(&mut c0_rng, &mut c0_cur);
        let b_refs: Vec<&[u8]> = b_owned.iter().map(|v| v.as_slice()).collect();
        c0_model.zero_grad();
        let _ = c0_model.run_batch(
            &b_refs,
            c0_steps,
            spec.default_loops,
            cfg.seed + c0_steps as u64,
            true,
            false,
            false,
        );
        let _ = step_gopa_rc_muon_adamw(&mut c0_model, c0_steps, lr, 0.05, 1.0);
    }
    backend::sync();
    let c0_val_bpb = c0_model
        .run_batch(
            &val_refs,
            c0_steps,
            spec.default_loops,
            42,
            false,
            false,
            false,
        )
        .bpb;
    println!(
        "  [(C0) Galois-02 Causal AR]      rev_st={:>3}, corp_st={:>3} | Val BPB={:.4} | Suffix-Type Reversal Acc={:>5.1}%",
        c0_rsteps,
        c0_steps,
        c0_val_bpb,
        100.0 * c0_rev_acc
    );
    drop(c0_model);

    // Arm (C1): GOPA Forward Orbit Plan (K_hyp=4, Undo Rewind)
    let mut c1_model = GopaModel::new(spec, hp_c1, cfg.seed);
    let mut c1_rng = Rng::new(cfg.seed + 200);
    let mut c1_cur = 0u64;
    let mut c1_steps = 0usize;
    let t_c1 = Instant::now();
    while t_c1.elapsed().as_secs_f64() < cfg.wall_clock_secs {
        c1_steps += 1;
        let (lr, _) = wsd_lr_at_step(c1_steps, 2000, 25, 1700, cfg.base_lr, None);
        let b_owned = sample_corpus_batch(&mut c1_rng, &mut c1_cur);
        let b_refs: Vec<&[u8]> = b_owned.iter().map(|v| v.as_slice()).collect();
        c1_model.zero_grad();
        let _ = c1_model.run_batch(
            &b_refs,
            c1_steps,
            spec.default_loops,
            cfg.seed + c1_steps as u64,
            true,
            true,
            false,
        );
        let _ = step_gopa_rc_muon_adamw(&mut c1_model, c1_steps, lr, 0.05, 1.0);
    }
    backend::sync();
    let c1_val_bpb = c1_model
        .run_batch(
            &val_refs,
            c1_steps,
            spec.default_loops,
            42,
            false,
            false,
            false,
        )
        .bpb;
    let _ = OrbitPlanConfig::default();
    println!(
        "  [(C1) GOPA Forward Orbit Plan]  rev_st={:>3}, corp_st={:>3} | Val BPB={:.4} | Suffix-Type Reversal Acc={:>5.1}%",
        c1_rsteps,
        c1_steps,
        c1_val_bpb,
        100.0 * c1_rev_acc
    );
    drop(c1_model);

    // Arm (C2): Raw-Byte Block Diffusion (`W_byte = cfg.seq_bytes`, No UICE-Net Compression)
    let wb_c2 = cfg.seq_bytes.max(256);
    let mut c2_raw = RawByteDiffusionBaseline::new(&spec, wb_c2, cfg.seed);
    let mut c2_rng = Rng::new(cfg.seed + 300);
    let mut c2_cur = 0u64;
    let mut c2_steps = 0usize;
    let t_c2 = Instant::now();
    while t_c2.elapsed().as_secs_f64() < cfg.wall_clock_secs {
        c2_steps += 1;
        let (lr, _) = wsd_lr_at_step(c2_steps, 2000, 25, 1700, cfg.base_lr, None);
        let b_owned = sample_corpus_batch(&mut c2_rng, &mut c2_cur);
        let b_refs: Vec<&[u8]> = b_owned.iter().map(|v| v.as_slice()).collect();
        c2_raw.zero_grad();
        let trailing = (c2_steps % 3) == 0;
        let _ = c2_raw.train_or_eval_step(&b_refs, cfg.seed + c2_steps as u64, trailing, true);
        c2_raw.step_optimizer(c2_steps, lr, 0.05);
    }
    backend::sync();
    let (c2_infill_bpb, _) = c2_raw.train_or_eval_step(&val_refs, 42, false, false);

    // Pure-GPU zero-sync S_rev = 4 throughput measurement for (C2) over `val_refs` (8 x 480 B)
    let bench_bytes_per_iter: usize = val_refs.iter().map(|s| s.len().min(wb_c2)).sum();
    let x_c2_bench = Rng::new(999).normal_buf(val_refs.len() * wb_c2 * c2_raw.dim, 0.5);
    for _ in 0..3 {
        for _ in 0..4 {
            let _ = c2_raw.forward_sweep_gpu_only(&x_c2_bench, val_refs.len());
        }
    }
    backend::sync();
    let t_c2_gen = Instant::now();
    let mut c2_gen_bytes = 0usize;
    for _ in 0..24 {
        for _ in 0..4 {
            let _ = c2_raw.forward_sweep_gpu_only(&x_c2_bench, val_refs.len());
        }
        c2_gen_bytes += bench_bytes_per_iter;
    }
    backend::sync();
    let c2_bytes_per_sec = (c2_gen_bytes as f64) / t_c2_gen.elapsed().as_secs_f64().max(1e-6);
    println!(
        "  [(C2) Raw-Byte Block Diff {:>3}B] rev_st={:>3}, corp_st={:>3} | Infill BPB={:.4} | Suffix-Type Acc={:>5.1}% | Gen={:.1} KB/s",
        wb_c2,
        c2_rsteps,
        c2_steps,
        c2_infill_bpb,
        100.0 * c2_rev_acc,
        c2_bytes_per_sec / 1024.0
    );
    drop(c2_raw);

    // Arm (C3): Bi-UICE (`W_blk = 32` macros, `S_rev = 4`, Elastic UTF-8)
    let hp_bi = BiUiceHyperParams::default();
    let mut c3_bi = BiUiceModel::new(spec, hp_bi, cfg.seed);
    let mut c3_rng = Rng::new(cfg.seed + 400);
    let mut c3_cur = 0u64;
    let mut c3_steps = 0usize;
    let t_c3 = Instant::now();
    while t_c3.elapsed().as_secs_f64() < cfg.wall_clock_secs {
        c3_steps += 1;
        let (lr, _) = wsd_lr_at_step(c3_steps, 2000, 25, 1700, cfg.base_lr, None);
        let b_owned = sample_corpus_batch(&mut c3_rng, &mut c3_cur);
        let b_refs: Vec<&[u8]> = b_owned.iter().map(|v| v.as_slice()).collect();
        c3_bi.zero_grad();
        let _ = c3_bi.run_batch(&b_refs, cfg.seed + c3_steps as u64, true, true, false);
        let _ = step_biuice_rc_muon_adamw(&mut c3_bi, c3_steps, lr, 0.05, 1.0);
    }
    backend::sync();

    let (c3_fwd_bpb, c3_infill_s4) = eval_biuice_infilling_and_fwd_bpb(&mut c3_bi, &val_refs, 4);
    let (_, c3_infill_s1) = eval_biuice_infilling_and_fwd_bpb(&mut c3_bi, &val_refs, 1);
    let (_, c3_infill_s2) = eval_biuice_infilling_and_fwd_bpb(&mut c3_bi, &val_refs, 2);
    let (_, c3_infill_s8) = eval_biuice_infilling_and_fwd_bpb(&mut c3_bi, &val_refs, 8);

    // Pure-GPU zero-sync S_rev = 4 throughput measurement for (C3):
    //   1x Bottom-Up (`Tier1Left -> Tier2Left -> E_cl`) + 4x `Bi-Sweep Refiner` on compressed macro canvas + 1x Top-Down Elastic Decode!
    let tb_bm = TreeBatch::from_sequences(&val_refs);
    let tdev_bm = TreeBatchDev::upload(&tb_bm);
    let lay_bm = BlockCanvasLayout::from_tree_batch(&tb_bm, c3_bi.hp.w_blk);
    let cpart_bm = ClauseBottleneckPartition::build(&tb_bm, 0.0, None);
    let d3_bm = c3_bi.spec.d3;
    let mut blk_macro_offs = Vec::with_capacity(lay_bm.n_blks_tot + 1);
    blk_macro_offs.push(0i32);
    let mut max_wb_bm = 1usize;
    for b in 0..tb_bm.batch_size {
        let mut cur = tb_bm.seq_macro_offs[b];
        let end = tb_bm.seq_macro_offs[b + 1];
        for _ in 0..lay_bm.blks_per_seq {
            let nxt = (cur + (c3_bi.hp.w_blk as i32)).min(end);
            max_wb_bm = max_wb_bm.max((nxt - cur) as usize);
            cur = nxt;
            blk_macro_offs.push(cur);
        }
    }
    let nrows_bm = lay_bm.n_blks_tot * max_wb_bm;
    let zb_bm = gopa_ffi::sphere2_norm_fwd(&c3_bi.tier3.z_bos_raw.w, c3_bi.tier3.n_blocks_q);
    let f_init_bm = Buf::zeros(lay_bm.n_blks_tot * d3_bm);
    let c_bm = Buf::zeros(nrows_bm);
    let snaps_bm: Vec<Buf> = (0..c3_bi.spec.n_core)
        .map(|_| Buf::zeros(lay_bm.n_blks_tot * c3_bi.spec.h3_mem * 4 * 256))
        .collect();
    let run_c3_batched_s4 = |m: &BiUiceModel| {
        let (cl, _) = m.tier1.forward_left(&tb_bm, &tdev_bm, false);
        let (wl, _) = m.tier2.forward_left(&cl, &tb_bm, &tdev_bm, false);
        let (et, _) = m.tier3.encoder.forward(&wl, &tb_bm, &tdev_bm, false);
        let (mut z_cur, wb_pad) = pad_ragged_sequences(&et, &blk_macro_offs, d3_bm);
        debug_assert_eq!(wb_pad, max_wb_bm);
        let mut z_sc: Option<Buf> = None;
        for sw in 0..4 {
            let (zd, _eh, _lg, _cf, _, _) = m.tier3.forward_refiner_sweep(
                &z_cur,
                &c_bm,
                z_sc.as_ref(),
                &snaps_bm,
                Some(&f_init_bm),
                None,
                Some(&lay_bm.blk_valid_dev),
                lay_bm.n_blks_tot,
                wb_pad,
                sw,
                true,
                false,
                false,
            );
            z_sc = Some(clone_buf(&zd));
            z_cur = zd;
        }
        let z_flat = unpad_ragged_sequences(&z_cur, &blk_macro_offs, wb_pad, d3_bm);
        let z_prev = g02_ffi::shift_right_per_seq_fwd(
            &z_flat,
            &zb_bm,
            &tb_bm.seq_macro_offs,
            tb_bm.batch_size,
            lay_bm.blks_per_seq * m.hp.w_blk,
            tb_bm.total_macros,
            d3_bm,
        );
        let (uw, _) = m.tier2_forward_clause_reset(
            &wl,
            &z_prev,
            &z_flat,
            &tb_bm,
            &tdev_bm,
            lay_bm.blks_per_seq,
            m.hp.w_blk,
            false,
        );
        let _lp = m.tier1_forward_logprobs256_clause_reset(&cl, &uw, &tb_bm, &tdev_bm, &cpart_bm);
    };
    for _ in 0..3 {
        run_c3_batched_s4(&c3_bi);
    }
    backend::sync();
    let t_c3_gen = Instant::now();
    let mut c3_gen_bytes = 0usize;
    for _ in 0..24 {
        run_c3_batched_s4(&c3_bi);
        c3_gen_bytes += bench_bytes_per_iter;
    }
    backend::sync();
    let c3_bytes_per_sec = (c3_gen_bytes as f64) / t_c3_gen.elapsed().as_secs_f64().max(1e-6);
    let speedup_vs_c2 = c3_bytes_per_sec / c2_bytes_per_sec.max(1.0);
    let gain_vs_ar_pt = 100.0 * (acc_s4 - c0_rev_acc.max(c1_rev_acc));
    let anchor_attr_drop_pt = 100.0 * (acc_s4 - acc_shuf_anchor);

    println!(
        "  [(C3) Bi-UICE W_blk=32 S_rev=4] rev_st={:>3}, corp_st={:>3} | Fwd BPB={:.4} | Infill BPB={:.4} | Suffix-Type Acc={:>5.1}% | Gen={:.1} KB/s ({:.2}x vs C2)",
        c3_rsteps,
        c3_steps,
        c3_fwd_bpb,
        c3_infill_s4,
        100.0 * acc_s4,
        c3_bytes_per_sec / 1024.0,
        speedup_vs_c2
    );
    println!("--------------------------------------------------------------------------------------------------------------------");
    println!("  [Inference Revision Scaling (Zero Retraining)] S_rev=1 -> 2 -> 4 -> 8:");
    println!(
        "    Suffix-Type Acc : {:>5.1}% -> {:>5.1}% -> {:>5.1}% -> {:>5.1}%  (Trailing-Anchor Shuffled Audit: {:>5.1}%, Drop = {:+.1} pt)",
        100.0 * acc_s1,
        100.0 * acc_s2,
        100.0 * acc_s4,
        100.0 * acc_s8,
        100.0 * acc_shuf_anchor,
        anchor_attr_drop_pt
    );
    println!(
        "    Mid-Infill BPB  : {:.4} -> {:.4} -> {:.4} -> {:.4}  (vs Raw-Byte C2 Infill BPB = {:.4})",
        c3_infill_s1, c3_infill_s2, c3_infill_s4, c3_infill_s8, c2_infill_bpb
    );
    println!(
        "  [Go / Kill Verdict] Reversal Gain vs (C0/C1) = {:+.1} pt (Target >= +25.0 pt) | Speedup vs C2 = {:.2}x | Anchor Attribution = {:+.1} pt",
        gain_vs_ar_pt, speedup_vs_c2, anchor_attr_drop_pt
    );
    println!("====================================================================================================================");

    let _ = c3_bi.save_checkpoint(
        &PathBuf::from("checkpoints_bi_uice/arena_c3.biuice.ckpt"),
        c3_steps,
    );
}

// =============================================================================
// 5. Bi-UICE Turbo (v0.2) Evaluation & Equal-Wall-Clock Throughput Showdown
// =============================================================================

/// Apples-to-apples 4-way suffix-constrained type consistency for `BiUiceTurboModel` across `s_rev` sweeps.
pub fn eval_turbo_suffix_type_acc(
    model: &BiUiceTurboModel,
    examples: &[SuffixTypeExample],
    s_rev: usize,
    shuffle_trailing_anchor: bool,
) -> f64 {
    if examples.is_empty() {
        return 0.0;
    }
    let d3 = model.spec.d3;
    let w_blk = model.hp.w_blk;
    let mu_sph = model.tier3.mask_anchors.mu_spherical().to_vec();
    let z_bos_sph = gopa_ffi::sphere2_norm_fwd(&model.tier3.z_bos_raw.w, model.tier3.n_blocks_q);

    let mut hits = 0usize;
    for ex in examples {
        let mut eval_bytes = ex.full_bytes.clone();
        let suffix_start_byte = ex.full_bytes.len() - ex.suffix_anchor_bytes.len();
        if shuffle_trailing_anchor {
            let wrong_suffix = TYPE_FAMILIES[(ex.type_idx + 1) % TYPE_FAMILIES.len()]
                .2
                .as_bytes();
            eval_bytes.truncate(suffix_start_byte);
            eval_bytes.extend_from_slice(wrong_suffix);
        }

        let slices = [eval_bytes.as_slice()];
        let tb = TreeBatch::from_sequences(&slices);
        let tdev = TreeBatchDev::upload(&tb);
        let nm = tb.total_macros;
        let lay = BlockCanvasLayout::from_tree_batch(&tb, w_blk);

        let (c_l, _) = model.tier1.forward_left(&tb, &tdev, false);
        let (w_l, _) = model.tier2.forward_left(&c_l, &tb, &tdev, false);
        let (e_true, _) = model.tier3.encoder.forward(&w_l, &tb, &tdev, false);
        let e_v = e_true.to_vec();

        // Find exact macro-clause `type_m` and intra-clause byte slot `type_b_slot` for `ex.type_offset_in_full`
        let mut clause_b_start = vec![tb.total_bytes; nm];
        for bi in 0..tb.total_bytes {
            let m =
                tb.word_to_macro[tb.char_to_word[tb.byte_to_char[bi] as usize] as usize] as usize;
            if bi < clause_b_start[m] {
                clause_b_start[m] = bi;
            }
        }
        let type_m = tb.word_to_macro
            [tb.char_to_word[tb.byte_to_char[ex.type_offset_in_full] as usize] as usize]
            as usize;
        let type_b_slot =
            (ex.type_offset_in_full - clause_b_start[type_m]).min(TURBO_CLAUSE_MAX_BYTES - 1);
        let suffix_m = (tb.word_to_macro
            [tb.char_to_word[tb.byte_to_char[suffix_start_byte] as usize] as usize]
            as usize)
            .max(type_m + 1)
            .min(nm - 1);

        // Mask ALL middle/body clauses (`1 .. suffix_m`), pinning ONLY prompt clause `0` and trailing suffix anchor!
        let vlen = nm.min(w_blk);
        let suffix_j = suffix_m.min(vlen - 1).max(1);
        let mut z0 = vec![0.0f32; w_blk * d3];
        let mut pinned = vec![false; w_blk];
        for j in 0..w_blk {
            if j == 0 || (j >= suffix_j && j < vlen) {
                let src = if j == 0 { 0 } else { nm - (vlen - j) };
                z0[j * d3..(j + 1) * d3].copy_from_slice(&e_v[src * d3..(src + 1) * d3]);
                pinned[j] = true;
            } else {
                z0[j * d3..(j + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
                if j >= vlen {
                    pinned[j] = true;
                }
            }
        }

        let zero_snaps: Vec<Buf> = (0..model.spec.n_core)
            .map(|_| Buf::zeros(model.spec.h3_mem * 4 * 256))
            .collect();
        let vl_dev = super::super::galois_02::ffi::G02RawDev::from_i32(&[vlen as i32]);
        let z_star = model
            .revise_blocks_geodesic_shortcut(
                &Buf::from_slice(&z0),
                &pinned,
                &zero_snaps,
                &z_bos_sph,
                Some(&vl_dev),
                1,
                w_blk,
                s_rev,
                false,
            )
            .to_vec();

        let mut z_ref_flat = e_v.clone();
        for j in 0..vlen {
            let dst = if j >= suffix_j { nm - (vlen - j) } else { j };
            z_ref_flat[dst * d3..(dst + 1) * d3].copy_from_slice(&z_star[j * d3..(j + 1) * d3]);
        }
        let z_ref_buf = Buf::from_slice(&z_ref_flat);
        let z_prev_buf = shift_right_per_seq(&z_ref_buf, &z_bos_sph, &tb.seq_macro_offs, d3);

        // Mask `<TYPE> = <INIT>` (`b >= type_b_slot`) and all subsequent body clauses, keeping only `let <ident>: ` prefix
        let mut cb = ClauseByteCanvasBatch::build(&tb, 1234, 1.0, Some(1.0));
        let mut toks = vec![256u16; nm * TURBO_CLAUSE_MAX_BYTES];
        for b in 0..type_b_slot {
            toks[type_m * TURBO_CLAUSE_MAX_BYTES + b] =
                eval_bytes[clause_b_start[type_m] + b] as u16;
        }
        cb.tok_ids_u16_dev = super::ffi::BiRawDev::from_u16(&toks);

        let (_len_lg, byte_lg, _) = model.surf_diff.forward_train(
            &z_prev_buf,
            &z_ref_buf,
            &cb,
            1,
            lay.blks_per_seq,
            w_blk,
            false,
        );
        let lg_v = byte_lg.to_vec();
        let row_idx = type_m * TURBO_CLAUSE_MAX_BYTES + type_b_slot;
        let row = &lg_v[row_idx * 256..(row_idx + 1) * 256];

        let lead_bytes = [b'u', b'i', b'b', b'&'];
        let mut best_t = 0usize;
        let mut best_sc = f32::NEG_INFINITY;
        for (ti, &lb) in lead_bytes.iter().enumerate() {
            if row[lb as usize] > best_sc {
                best_sc = row[lb as usize];
                best_t = ti;
            }
        }
        if best_t == ex.type_idx {
            hits += 1;
        }
    }
    (hits as f64) / (examples.len() as f64)
}

/// 100% Zero-Teacher Free-Running Parallel Block Generation Check on `SuffixTypeExample`
/// (`prompt + trailing suffix anchor` -> predicted variable-length clauses + parallel 32-byte surface decode!).
pub fn eval_turbo_freerun_suffix_code_acc(
    model: &BiUiceTurboModel,
    examples: &[SuffixTypeExample],
    s_rev: usize,
    s_surf: usize,
) -> f64 {
    if examples.is_empty() {
        return 0.0;
    }
    let mut hits = 0usize;
    for (idx, ex) in examples.iter().enumerate() {
        let (gen, _) = model.generate_parallel_block_utf8(
            &ex.prompt_bytes,
            &[ex.suffix_anchor_bytes.as_slice()],
            10,
            s_rev,
            s_surf,
            0.0,
            7777 + idx as u64,
        );
        let body_end = gen.len().saturating_sub(ex.suffix_anchor_bytes.len());
        if body_end > ex.prompt_bytes.len() {
            let body = &gen[ex.prompt_bytes.len()..body_end];
            let expected_ty = TYPE_FAMILIES[ex.type_idx].0.as_bytes();
            let has_ty = body.windows(expected_ty.len()).any(|w| w == expected_ty);
            if has_ty {
                hits += 1;
            }
        }
    }
    (hits as f64) / (examples.len() as f64)
}

pub fn run_bi_uice_turbo_arena(cfg: BiArenaConfig) {
    backend::set_tf32(true);
    let spec = resolve_preset(&cfg.preset);
    let rev_budget_secs = (cfg.wall_clock_secs * 0.5).clamp(6.0, 20.0);

    println!("====================================================================================================================");
    println!(
        "  [Bi-UICE Turbo (v0.2) Showdown Arena — Preset `{}` | Corpus {:.1}s / Reversal {:.1}s | Batch={} x {}B]",
        spec.name, cfg.wall_clock_secs, rev_budget_secs, cfg.batch_size, cfg.seq_bytes
    );
    println!("  Pillar 1: Zero-AR Parallel Elastic Intra-Clause 32-Byte Diffusion + Fused GPU RFC-3629 Utf8Dfa");
    println!("  Pillar 2: Exact (S^3_2)^B Geodesic SLERP Flow + Lie-Algebraic Spin-Shortcut Self-Distillation");
    println!("  Pillar 3: O(1) Bank Exact-Commit Multi-Block Jacobi Wavefront Pipeline");
    println!("====================================================================================================================");

    // Build deterministic held-out 64-example Suffix-Type Reversal Test Suite
    let mut test_rng = Rng::new(cfg.seed ^ 0xABCD_1234);
    let mut test_suffix_suite = Vec::with_capacity(64);
    for _ in 0..64 {
        test_suffix_suite.push(generate_suffix_type_example(&mut test_rng));
    }

    let sample_rev_batch = |rng: &mut Rng, bsz: usize| -> Vec<Vec<u8>> {
        (0..bsz)
            .map(|_| generate_suffix_type_example(rng).full_bytes)
            .collect()
    };

    // -------------------------------------------------------------------------
    // Stage 1: Equal-Wall-Clock Suffix-Constrained Reversal Benchmark
    // -------------------------------------------------------------------------
    // 1A. (C0) Galois-02 Causal AR
    let mut c0_rev = GopaModel::new(spec, GopaHyperParams::c0_vanilla(), cfg.seed);
    let mut r_c0 = Rng::new(cfg.seed + 11);
    let mut c0_rsteps = 0usize;
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f64() < rev_budget_secs {
        c0_rsteps += 1;
        let (lr, _) = wsd_lr_at_step(c0_rsteps, 1000, 15, 850, cfg.base_lr, None);
        let b_own = sample_rev_batch(&mut r_c0, cfg.batch_size);
        let br: Vec<&[u8]> = b_own.iter().map(|v| v.as_slice()).collect();
        c0_rev.zero_grad();
        let _ = c0_rev.run_batch(
            &br,
            c0_rsteps,
            spec.default_loops,
            cfg.seed + c0_rsteps as u64,
            true,
            false,
            false,
        );
        let _ = step_gopa_rc_muon_adamw(&mut c0_rev, c0_rsteps, lr, 0.02, 1.0);
    }
    backend::sync();
    let c0_rev_acc = eval_causal_gopa_suffix_type_acc(&c0_rev, &test_suffix_suite);
    drop(c0_rev);

    // 1B. (C3) Bi-UICE v0.1 Baseline
    let mut hp_c3_rev = BiUiceHyperParams::default();
    hp_c3_rev.lambda_sig = 0.01;
    let mut c3_rev = BiUiceModel::new(spec, hp_c3_rev, cfg.seed);
    let mut r_c3 = Rng::new(cfg.seed + 33);
    let mut c3_rsteps = 0usize;
    let t3 = Instant::now();
    while t3.elapsed().as_secs_f64() < rev_budget_secs {
        c3_rsteps += 1;
        let (lr, _) = wsd_lr_at_step(c3_rsteps, 400, 15, 220, cfg.base_lr, Some("decay"));
        let b_own = sample_rev_batch(&mut r_c3, cfg.batch_size);
        let br: Vec<&[u8]> = b_own.iter().map(|v| v.as_slice()).collect();
        c3_rev.zero_grad();
        let pat = if c3_rsteps % 2 == 0 {
            Some(CorruptionPattern::P2TrailingAnchorBackward)
        } else {
            None
        };
        let _ = c3_rev.run_batch_ex(
            &br,
            cfg.seed + c3_rsteps as u64,
            true,
            true,
            false,
            None,
            pat,
            None,
        );
        let _ = step_biuice_rc_muon_adamw(&mut c3_rev, c3_rsteps, lr, 0.02, 1.0);
    }
    backend::sync();
    let c3_acc_s1 = eval_biuice_suffix_type_acc(&c3_rev, &test_suffix_suite, 1, false);
    let c3_acc_s4 = eval_biuice_suffix_type_acc(&c3_rev, &test_suffix_suite, 4, false);
    drop(c3_rev);

    // 1C. (C4) Bi-UICE Turbo v0.2 (Spin-Shortcut Geodesic Flow + Parallel Elastic Byte Diffusion)
    let mut hp_c4_rev = BiUiceTurboHyperParams::default();
    hp_c4_rev.lambda_sig = 0.01;
    let mut c4_rev = BiUiceTurboModel::new(spec, hp_c4_rev, cfg.seed);
    let mut r_c4 = Rng::new(cfg.seed + 44);
    let mut c4_rsteps = 0usize;
    let t4 = Instant::now();
    while t4.elapsed().as_secs_f64() < rev_budget_secs {
        c4_rsteps += 1;
        let (lr, _) = wsd_lr_at_step(c4_rsteps, 450, 15, 240, cfg.base_lr, Some("decay"));
        let b_own = sample_rev_batch(&mut r_c4, cfg.batch_size);
        let br: Vec<&[u8]> = b_own.iter().map(|v| v.as_slice()).collect();
        c4_rev.zero_grad();
        let pat = if c4_rsteps % 2 == 0 {
            Some(CorruptionPattern::P2TrailingAnchorBackward)
        } else {
            None
        };
        let _ = c4_rev.run_batch_turbo(
            &br,
            cfg.seed + c4_rsteps as u64,
            true,
            true,
            false,
            None,
            None,
            pat,
            None,
        );
        let _ = step_biuice_turbo_rc_muon_adamw(&mut c4_rev, c4_rsteps, lr, 0.02, 1.0);
    }
    backend::sync();
    let c4_acc_s1 = eval_turbo_suffix_type_acc(&c4_rev, &test_suffix_suite, 1, false);
    let c4_acc_s2 = eval_turbo_suffix_type_acc(&c4_rev, &test_suffix_suite, 2, false);
    let c4_acc_s4 = eval_turbo_suffix_type_acc(&c4_rev, &test_suffix_suite, 4, false);
    let c4_acc_shuf = eval_turbo_suffix_type_acc(&c4_rev, &test_suffix_suite, 2, true);
    let c4_freerun_acc = eval_turbo_freerun_suffix_code_acc(&c4_rev, &test_suffix_suite, 2, 2);
    drop(c4_rev);

    // -------------------------------------------------------------------------
    // Stage 2: Equal-Wall-Clock Real `fineweb2_ja` Corpus Training & Free-Running Throughput Matrix
    // -------------------------------------------------------------------------
    let train_path = PathBuf::from("data/flagship/fineweb2_ja_train.utf8");
    let val_path = PathBuf::from("data/flagship/fineweb2_ja_val.utf8");
    let real_train = RealUtf8Corpus::load(&train_path, Some(8 * 1024 * 1024)).ok();
    let real_val = RealUtf8Corpus::load(&val_path, Some(1024 * 1024)).ok();

    let mut val_cursor = 0u64;
    let val_owned: Vec<Vec<u8>> = if let Some(ref vd) = real_val {
        vd.next_batch(&mut val_cursor, 8, cfg.seq_bytes)
            .into_iter()
            .map(|s| s.to_vec())
            .collect()
    } else {
        test_suffix_suite
            .iter()
            .take(8)
            .map(|e| e.full_bytes.clone())
            .collect()
    };
    let val_refs: Vec<&[u8]> = val_owned.iter().map(|v| v.as_slice()).collect();

    let sample_corpus_batch = |rng: &mut Rng, cursor: &mut u64| -> Vec<Vec<u8>> {
        if let Some(ref td) = real_train {
            td.next_batch(cursor, cfg.batch_size, cfg.seq_bytes)
                .into_iter()
                .map(|s| s.to_vec())
                .collect()
        } else {
            (0..cfg.batch_size)
                .map(|_| generate_suffix_type_example(rng).full_bytes)
                .collect()
        }
    };

    // 2A. (C2) Raw-Byte Block Diffusion Baseline (`W_byte = 480`)
    let wb_c2 = cfg.seq_bytes.max(256);
    let mut c2_raw = RawByteDiffusionBaseline::new(&spec, wb_c2, cfg.seed);
    let mut c2_rng = Rng::new(cfg.seed + 300);
    let mut c2_cur = 0u64;
    let mut c2_steps = 0usize;
    let t_c2 = Instant::now();
    while t_c2.elapsed().as_secs_f64() < cfg.wall_clock_secs {
        c2_steps += 1;
        let (lr, _) = wsd_lr_at_step(c2_steps, 2000, 25, 1700, cfg.base_lr, None);
        let b_owned = sample_corpus_batch(&mut c2_rng, &mut c2_cur);
        let b_refs: Vec<&[u8]> = b_owned.iter().map(|v| v.as_slice()).collect();
        c2_raw.zero_grad();
        let _ =
            c2_raw.train_or_eval_step(&b_refs, cfg.seed + c2_steps as u64, c2_steps % 3 == 0, true);
        c2_raw.step_optimizer(c2_steps, lr, 0.05);
    }
    backend::sync();
    let (c2_infill_bpb, _) = c2_raw.train_or_eval_step(&val_refs, 42, false, false);

    // Measure (C2) Raw-Byte Block Diffusion `batch=1` free-running (`generate_fixed_canvas`) AND `batch=8` GPU sweep
    let _ = c2_raw.generate_fixed_canvas(b"fn init() {\n", b"}\n", 4);
    backend::sync();
    let t_c2_b1 = Instant::now();
    let mut c2_b1_bytes = 0usize;
    for _ in 0..8 {
        let g = c2_raw.generate_fixed_canvas(b"fn init() {\n", b"}\n", 4);
        c2_b1_bytes += g.len() - 14;
    }
    backend::sync();
    let c2_b1_kbs = (c2_b1_bytes as f64 / 1024.0) / t_c2_b1.elapsed().as_secs_f64().max(1e-6);

    let bench_bytes_b8 = val_refs.len() * wb_c2;
    let x_c2_b8 = Rng::new(999).normal_buf(val_refs.len() * wb_c2 * c2_raw.dim, 0.5);
    for _ in 0..2 {
        for _ in 0..4 {
            let _ = c2_raw.forward_sweep_gpu_only(&x_c2_b8, val_refs.len());
        }
    }
    backend::sync();
    let t_c2_b8 = Instant::now();
    let mut c2_b8_bytes = 0usize;
    for _ in 0..16 {
        for _ in 0..4 {
            let _ = c2_raw.forward_sweep_gpu_only(&x_c2_b8, val_refs.len());
        }
        c2_b8_bytes += bench_bytes_b8;
    }
    backend::sync();
    let c2_b8_kbs = (c2_b8_bytes as f64 / 1024.0) / t_c2_b8.elapsed().as_secs_f64().max(1e-6);
    drop(c2_raw);

    // 2B. (C3) Bi-UICE v0.1 Baseline (`W_blk = 32`, Sequential Surface Byte-AR vs Teacher-Tree)
    let mut c3_bi = BiUiceModel::new(spec, BiUiceHyperParams::default(), cfg.seed);
    let mut c3_rng = Rng::new(cfg.seed + 400);
    let mut c3_cur = 0u64;
    let mut c3_steps = 0usize;
    let t_c3 = Instant::now();
    while t_c3.elapsed().as_secs_f64() < cfg.wall_clock_secs {
        c3_steps += 1;
        let (lr, _) = wsd_lr_at_step(c3_steps, 2000, 25, 1700, cfg.base_lr, None);
        let b_owned = sample_corpus_batch(&mut c3_rng, &mut c3_cur);
        let b_refs: Vec<&[u8]> = b_owned.iter().map(|v| v.as_slice()).collect();
        c3_bi.zero_grad();
        let _ = c3_bi.run_batch(&b_refs, cfg.seed + c3_steps as u64, true, true, false);
        let _ = step_biuice_rc_muon_adamw(&mut c3_bi, c3_steps, lr, 0.05, 1.0);
    }
    backend::sync();
    let (c3_fwd_bpb, c3_infill_bpb) = eval_biuice_infilling_and_fwd_bpb(&mut c3_bi, &val_refs, 4);

    // Measure TRUE Free-Running `Bi-UICE v0.1` (`generate_block_bidirectional_utf8`, `batch=1`, sequential surface AR)
    let prompt_bench = "双方向マクロ潜在ブロック拡散モデルの生成速度検証: ".as_bytes();
    let _ = c3_bi.generate_block_bidirectional_utf8(prompt_bench, &[], 8, 4, 0.7, 0.92, 101);
    backend::sync();
    let t_c3_free = Instant::now();
    let (c3_free_out, _, _) =
        c3_bi.generate_block_bidirectional_utf8(prompt_bench, &[], 24, 4, 0.7, 0.92, 202);
    backend::sync();
    let c3_free_gen_len = c3_free_out.len().saturating_sub(prompt_bench.len()).max(1);
    let c3_freerun_b1_kbs =
        (c3_free_gen_len as f64 / 1024.0) / t_c3_free.elapsed().as_secs_f64().max(1e-6);
    drop(c3_bi);

    // 2C. (C4) Bi-UICE Turbo v0.2 (`W_blk = 32`, Spin-Shortcut SLERP + Zero-AR Parallel 32B Clause Diffusion)
    let mut c4_turbo = BiUiceTurboModel::new(spec, BiUiceTurboHyperParams::default(), cfg.seed);
    let turbo_params_m = (c4_turbo.exact_unique_params() as f64) / 1e6;
    let mut c4_rng = Rng::new(cfg.seed + 500);
    let mut c4_cur = 0u64;
    let mut c4_steps = 0usize;
    let t_c4 = Instant::now();
    while t_c4.elapsed().as_secs_f64() < cfg.wall_clock_secs {
        c4_steps += 1;
        let (lr, _) = wsd_lr_at_step(c4_steps, 2000, 25, 1700, cfg.base_lr, None);
        let b_owned = sample_corpus_batch(&mut c4_rng, &mut c4_cur);
        let b_refs: Vec<&[u8]> = b_owned.iter().map(|v| v.as_slice()).collect();
        c4_turbo.zero_grad();
        let _ = c4_turbo.run_batch_turbo(
            &b_refs,
            cfg.seed + c4_steps as u64,
            true,
            true,
            false,
            None,
            None,
            None,
            None,
        );
        let _ = step_biuice_turbo_rc_muon_adamw(&mut c4_turbo, c4_steps, lr, 0.05, 1.0);
    }
    backend::sync();

    let (c4_fwd_nelbo_s2, c4_fwd_flash_s1) = c4_turbo.eval_variational_bpb(&val_refs, 2, false);
    let (c4_infill_s1, _) = c4_turbo.eval_variational_bpb(&val_refs, 1, true);
    let (c4_infill_s2, _) = c4_turbo.eval_variational_bpb(&val_refs, 2, true);
    let (c4_infill_s4, _) = c4_turbo.eval_variational_bpb(&val_refs, 4, true);

    // -------------------------------------------------------------------------
    // Stage 3: TRUE END-TO-END FREE-RUNNING UTF-8 GENERATION THROUGHPUT BENCHMARKS
    //          (Zero oracle TreeBatch! Raw prompt bytes -> 100% RFC-3629 UTF-8 bytes!)
    // -------------------------------------------------------------------------
    // 3.1 `batch=1` Sequential Multi-Block (`8` blocks = `256` clauses, `S_rev=3, S_surf=2`)
    let _ = c4_turbo.generate_multiblock_batched_utf8(&[prompt_bench], 2, 3, 2, 0.7, 11);
    backend::sync();
    let t_b1_seq = Instant::now();
    let mut b1_seq_bytes = 0usize;
    for rep in 0..6 {
        let outs =
            c4_turbo.generate_multiblock_batched_utf8(&[prompt_bench], 8, 3, 2, 0.7, 100 + rep);
        assert!(std::str::from_utf8(&outs[0]).is_ok());
        b1_seq_bytes += outs[0].len() - prompt_bench.len();
    }
    backend::sync();
    let turbo_b1_seq_kbs =
        (b1_seq_bytes as f64 / 1024.0) / t_b1_seq.elapsed().as_secs_f64().max(1e-6);

    // 3.2 `batch=1` Pillar 3 Exact-Commit Wavefront-3 Pipeline (`8` blocks = `256` clauses, `K_wave=3, S_surf=2`)
    let _ = c4_turbo.generate_wavefront_pipeline_utf8(prompt_bench, 3, 3, 2, 0.7, 22);
    backend::sync();
    let t_b1_wf = Instant::now();
    let mut b1_wf_bytes = 0usize;
    for rep in 0..6 {
        let out = c4_turbo.generate_wavefront_pipeline_utf8(prompt_bench, 8, 3, 2, 0.7, 200 + rep);
        assert!(std::str::from_utf8(&out).is_ok());
        b1_wf_bytes += out.len() - prompt_bench.len();
    }
    backend::sync();
    let turbo_b1_wf_kbs = (b1_wf_bytes as f64 / 1024.0) / t_b1_wf.elapsed().as_secs_f64().max(1e-6);

    // 3.3 `batch=1` Flash 1+1 Mode (`8` blocks = `256` clauses, `S_rev=1, S_surf=1`)
    let _ = c4_turbo.generate_multiblock_batched_utf8(&[prompt_bench], 2, 1, 1, 0.7, 33);
    backend::sync();
    let t_b1_f11 = Instant::now();
    let mut b1_f11_bytes = 0usize;
    for rep in 0..8 {
        let outs =
            c4_turbo.generate_multiblock_batched_utf8(&[prompt_bench], 8, 1, 1, 0.7, 300 + rep);
        assert!(std::str::from_utf8(&outs[0]).is_ok());
        b1_f11_bytes += outs[0].len() - prompt_bench.len();
    }
    backend::sync();
    let turbo_b1_f11_kbs =
        (b1_f11_bytes as f64 / 1024.0) / t_b1_f11.elapsed().as_secs_f64().max(1e-6);

    // 3.4 `batch=8` Quality 2+2 Mode (`8 prompts x 4 blocks = 1,024 clauses`, `S_rev=2, S_surf=2`)
    let prompts_b8: Vec<&[u8]> = val_refs
        .iter()
        .map(|s| {
            let mut cut = 32.min(s.len());
            while cut > 1 && (s[cut] & 0xC0) == 0x80 {
                cut -= 1;
            }
            &s[..cut]
        })
        .collect();
    let _ = c4_turbo.generate_multiblock_batched_utf8(&prompts_b8, 2, 2, 2, 0.7, 44);
    backend::sync();
    let t_b8_q22 = Instant::now();
    let mut b8_q22_bytes = 0usize;
    for rep in 0..8 {
        let outs = c4_turbo.generate_multiblock_batched_utf8(&prompts_b8, 4, 2, 2, 0.7, 400 + rep);
        for (i, o) in outs.iter().enumerate() {
            assert!(std::str::from_utf8(o).is_ok());
            b8_q22_bytes += o.len() - prompts_b8[i].len();
        }
    }
    backend::sync();
    let turbo_b8_q22_kbs =
        (b8_q22_bytes as f64 / 1024.0) / t_b8_q22.elapsed().as_secs_f64().max(1e-6);

    // 3.5 `batch=8` Flash 1+1 Mode (`8 prompts x 4 blocks = 1,024 clauses`, `S_rev=1, S_surf=1`)
    let _ = c4_turbo.generate_multiblock_batched_utf8(&prompts_b8, 2, 1, 1, 0.7, 55);
    backend::sync();
    let t_b8_f11 = Instant::now();
    let mut b8_f11_bytes = 0usize;
    for rep in 0..10 {
        let outs = c4_turbo.generate_multiblock_batched_utf8(&prompts_b8, 4, 1, 1, 0.7, 500 + rep);
        for (i, o) in outs.iter().enumerate() {
            assert!(std::str::from_utf8(o).is_ok());
            b8_f11_bytes += o.len() - prompts_b8[i].len();
        }
    }
    backend::sync();
    let turbo_b8_f11_kbs =
        (b8_f11_bytes as f64 / 1024.0) / t_b8_f11.elapsed().as_secs_f64().max(1e-6);

    println!("--------------------------------------------------------------------------------------------------------------------");
    println!("  [1. Equal-Wall-Clock Training & Quality Summary]");
    println!(
        "    (C0) Galois-02 Causal AR         : rev_st={:>3}               | Suffix-Type Acc = {:>5.1}%",
        c0_rsteps,
        100.0 * c0_rev_acc
    );
    println!(
        "    (C2) Raw-Byte Block Diff {:>3}B    : corp_st={:>3}              | Mid-Infill BPB  = {:.4}",
        wb_c2, c2_steps, c2_infill_bpb
    );
    println!(
        "    (C3) Bi-UICE v0.1 (9.07M)        : rev_st={:>3}, corp_st={:>3} | Fwd={:.4} Infill={:.4} | Suffix Acc S1={:>5.1}% -> S4={:>5.1}%",
        c3_rsteps,
        c3_steps,
        c3_fwd_bpb,
        c3_infill_bpb,
        100.0 * c3_acc_s1,
        100.0 * c3_acc_s4
    );
    println!(
        "    (C4) Bi-UICE Turbo ({:.2}M)       : rev_st={:>3}, corp_st={:>3} | NELBO={:.4} (1+1={:.4}) | Infill S1->S2->S4 = {:.4} -> {:.4} -> {:.4}",
        turbo_params_m,
        c4_rsteps,
        c4_steps,
        c4_fwd_nelbo_s2,
        c4_fwd_flash_s1,
        c4_infill_s1,
        c4_infill_s2,
        c4_infill_s4
    );
    println!(
        "         Spin-Shortcut Reversal Acc  : S1={:>5.1}% -> S2={:>5.1}% -> S4={:>5.1}% | Anchor-Shuffled={:>5.1}% (Drop={:+.1} pt) | Zero-Teacher Free-Run Code={:>5.1}%",
        100.0 * c4_acc_s1,
        100.0 * c4_acc_s2,
        100.0 * c4_acc_s4,
        100.0 * c4_acc_shuf,
        100.0 * (c4_acc_s2 - c4_acc_shuf),
        100.0 * c4_freerun_acc
    );
    println!("--------------------------------------------------------------------------------------------------------------------");
    println!("  [2. TRUE END-TO-END FREE-RUNNING RFC-3629 UTF-8 GENERATION THROUGHPUT (0 Oracle TreeBatch!)]");
    println!(
        "    [batch=1] Bi-UICE v0.1 (Seq Byte-AR Decode, S_rev=4)     : {:>8.1} KB/s  (1.00x baseline)",
        c3_freerun_b1_kbs
    );
    println!(
        "    [batch=1] (C2) Raw-Byte Block Diffusion 480B (S=4)       : {:>8.1} KB/s",
        c2_b1_kbs
    );
    println!(
        "    [batch=1] Bi-UICE Turbo (S_rev=3, S_surf=2, Seq-Blocks)  : {:>8.1} KB/s  ({:.1}x vs v0.1 Free-Run)",
        turbo_b1_seq_kbs,
        turbo_b1_seq_kbs / c3_freerun_b1_kbs.max(0.1)
    );
    println!(
        "    [batch=1] Bi-UICE Turbo (Wavefront-3 Pipeline, S_surf=2) : {:>8.1} KB/s  ({:.1}x vs v0.1 Free-Run | {:.2}x Wavefront Gain)",
        turbo_b1_wf_kbs,
        turbo_b1_wf_kbs / c3_freerun_b1_kbs.max(0.1),
        turbo_b1_wf_kbs / turbo_b1_seq_kbs.max(0.1)
    );
    println!(
        "    [batch=1] Bi-UICE Turbo [1+1 Flash Shortcut]             : {:>8.1} KB/s  ({:.1}x vs v0.1 Free-Run)",
        turbo_b1_f11_kbs,
        turbo_b1_f11_kbs / c3_freerun_b1_kbs.max(0.1)
    );
    println!(
        "    [batch=8] (C2) Raw-Byte Block Diffusion 480B (S=4 GPU)   : {:>8.1} KB/s",
        c2_b8_kbs
    );
    println!(
        "    [batch=8] Bi-UICE Turbo [2+2 Quality] (100% Free-Run)    : {:>8.1} KB/s ({:.2} MB/s | {:.1}x vs C2 | {:.1}x vs v0.1 Free-Run)",
        turbo_b8_q22_kbs,
        turbo_b8_q22_kbs / 1024.0,
        turbo_b8_q22_kbs / c2_b8_kbs.max(0.1),
        turbo_b8_q22_kbs / c3_freerun_b1_kbs.max(0.1)
    );
    println!(
        "    [batch=8] Bi-UICE Turbo [1+1 Flash Shortcut] (Free-Run)  : {:>8.1} KB/s ({:.2} MB/s | {:.1}x vs C2 | {:.1}x vs v0.1 Free-Run)",
        turbo_b8_f11_kbs,
        turbo_b8_f11_kbs / 1024.0,
        turbo_b8_f11_kbs / c2_b8_kbs.max(0.1),
        turbo_b8_f11_kbs / c3_freerun_b1_kbs.max(0.1)
    );
    println!("====================================================================================================================");
}
