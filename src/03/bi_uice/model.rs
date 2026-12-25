//! Unified `Bi-UICE` (`Bidirectional Macro-Latent Block Revision`) End-to-End Model
//! (`src/next/bi_uice/model.rs`, extending `Galois-02` & `GOPA`):
//!   1. **Semi-Causal `O(1)` Inter-Block Memory `x` Bidirectional Intra-Block Canvas (`Section 2`)**:
//!      - Past blocks (`m < M_g`) are frozen in Read-Only `O(1)` Tier-3 Shared Bank (`[MES-KV x2, MES-TPR x2]`)
//!        and Block-Boundary Tier-2 `U-MES-KV` (128 slots).
//!      - Active block `B_g = [M_g, M_g + W_blk)` (`W_blk = 32` clauses `~ 487 B`) undergoes `S_rev`
//!        bidirectional refinement sweeps via `Bi-Sweep Spin-Gauge Refiner` (`ReadRO` + Unmasked
//!        `Spin-VO-RoPE` SDPA + Dual Forward-Backward `sm_120` Warp Scan).
//!   2. **Causal & Bottleneck Invariants I & II (`Section 2.1`)**:
//!      - Invariant I: `Tier2Right` and `Tier1Right` SWA & sibling-shifts reset strictly at EVERY
//!        macro-clause boundary `m`, conditioned ONLY on `(z_{m-1}^{(S*)}, z_m^{(S*)})`, past-block
//!        `U-MES-KV` (`m' < M_g`), and 3-byte UTF-8 boundary seam `prefix3` (`50%` masked in training).
//!      - Invariant II: Zero writes to `M_{<M_g}` across all `s = 1..S_rev` sweeps (`0.0` bit error).
//!   3. **Zero-BPTT Self-Conditioned Clipped Spherical Diffusion (`Section 4.1`)**:
//!      - At most 2 Tier-3 passes per training step (`1 sg` self-conditioning + `1` differentiable pass),
//!        combining `(P1)` Clipped Subset (`50%`), `(P2)` Trailing-Anchor Backward Force (`25%`), and
//!        `(P3)` Full-Block Scratch (`25%`), with `K_hyp = 4` `L_op` + `L_conf` + `SIGReg` + `RC-Muon`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::super::galois_02::blocks::{
    clone_buf, pad_ragged_sequences, shift_right_per_seq, shift_right_per_seq_bwd,
    unpad_ragged_sequences, LocalSwaTape, SpinSwaBlock,
};
use super::super::galois_02::cutter::{StreamCutterState, TreeBatch, UTF8_DFA};
use super::super::galois_02::ffi::{self as g02_ffi, G02RawDev, TreeBatchDev};
use super::super::galois_02::spec::{
    resolve_preset, G02Param, Galois02Spec, MAX_B_PER_CHAR, MAX_C_PER_WORD, MAX_LOOPS,
    MAX_W_PER_MACRO, UMES_TOTAL_DIM,
};
use super::super::galois_02::tier1_char::{Tier1RightTape, Tier1Wing};
use super::super::galois_02::tier2_word::Tier2Wing;
use super::super::galois_02::tier3_trunk::LoopedCoreBlock;
use super::super::gopa::ffi as gopa_ffi;
use super::super::gopa::model::sample_valid_utf8_byte;
use super::super::gopa::operator_head::{
    host_mode_probs, ClauseFiberEncoder, GaugeOperatorHead, OperatorStepTape,
};
use super::super::gopa::sigreg::{
    audit_representation_health, compute_dual_sigreg_loss, sample_unit_directions,
    RepresentationHealth, SIGREG_NUM_DIRS,
};
use super::bi_sweep::{BiWarpSweepLayer, BiWarpSweepTape};
use super::block_sdpa::{
    backward_block_bi_spin_sdpa, forward_block_bi_spin_sdpa, BlockBiSpinSdpaTape,
};
use super::ffi::{self, BlockUmesTape};
use super::mask_sched::{
    confidence_guided_lock_and_step, sample_block_corruption, BlockCanvasLayout, CorruptionPattern,
    MaskAnchorParams, BI_DEFAULT_W_BLK, BI_MAX_W_BLK,
};

pub const BI_UICE_CKPT_MAGIC: &[u8; 8] = b"BIUICE01";
pub const BI_UICE_CKPT_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug)]
pub struct BiUiceHyperParams {
    pub w_blk: usize,             // default 32 macro-clauses (~487 B), max 64
    pub s_rev_infer: usize,       // default 4 bidirectional sweeps at inference
    pub k_hyp: usize,             // default 4 multi-mode Spin(4) hypotheses
    pub tau_op: f32,              // 0.25
    pub delta_ok: f32,            // 0.35 geodesic squared distance threshold for confidence y_m = 1
    pub eps_halt: f32,            // 1e-3 early stopping threshold on max geodesic displacement
    pub p_self_cond: f32,         // 0.50 probability of 1-step sg self-conditioning in training
    pub p_mask_seam_prefix3: f32, // 0.50 probability of masking cross-clause 3-byte UTF-8 seam in training
    pub lambda_rev: f32,          // 1.00 weight on multi-mode L_op over corrupted set I_g
    pub lambda_bal: f32,          // 0.05 mode balance weight
    pub lambda_conf: f32,         // 0.20 weight on confidence BCE L_conf
    pub lambda_sig: f32,          // 0.20 weight on SIGReg Epps-Pulley 17-pt non-collapse quadrature
}

impl Default for BiUiceHyperParams {
    fn default() -> Self {
        Self {
            w_blk: BI_DEFAULT_W_BLK,
            s_rev_infer: 4,
            k_hyp: 4,
            tau_op: 0.25,
            delta_ok: 0.35,
            eps_halt: 1.0e-3,
            p_self_cond: 0.50,
            p_mask_seam_prefix3: 0.50,
            lambda_rev: 1.00,
            lambda_bal: 0.05,
            lambda_conf: 0.20,
            lambda_sig: 0.05,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BiUiceStepStats {
    pub total_loss: f64,
    pub byte_ce_nats: f64,
    pub bpb: f64,
    pub l_op_rev: f64,
    pub l_bal: f64,
    pub l_conf: f64,
    pub l_sigreg: f64,
    pub used_self_cond: bool,
    pub mean_conf_corrupt: f32,
    pub mean_conf_anchor: f32,
    pub mode_usage: Vec<f32>,
    pub expert_util: [f32; 4],
    pub pattern_counts: [usize; 3],
    pub avg_b_per_macro: f64,
    pub rep_health: Option<RepresentationHealth>,
}

/// Per-layer tape for 1 bidirectional `Bi-Sweep Spin-Gauge Refiner` core layer.
pub struct BiRefinerCoreLayerTape {
    pub x_in: Buf,
    pub h1: Buf,
    pub h_routed: Buf,
    pub sdpa_tape: BlockBiSpinSdpaTape,
    pub bisweep_tape: BiWarpSweepTape,
    pub q_mem: Buf,
    pub router_raw: Buf,
    pub y_mem: Buf,
    pub probs4: Buf,
    pub x_mid: Buf,
    pub h2: Buf,
    pub u_pre: Buf,
    pub u_act: Buf,
    pub ffn_bf16: bool,
}

/// Full differentiable tape for 1 complete `Bi-Sweep Spin-Gauge Refiner` sweep (`Prelude -> Core x L -> Coda -> Damped Spin(4)`).
pub struct BiRefinerSweepTape {
    pub n_blks: usize,
    pub w_blk: usize,
    pub z_in: Buf,
    pub c_in: Buf,
    pub z_sc_opt: Option<Buf>,
    pub x_canvas_in: Buf,
    pub prelude_tapes: Vec<BiPreludeCodaLayerTape>,
    pub core_tapes: Vec<BiRefinerCoreLayerTape>,
    pub coda_tapes: Vec<BiPreludeCodaLayerTape>,
    pub h_coda_out: Buf,
    pub h_ref: Buf,
    pub step_op_raw: Buf,
    pub z_damped: Buf,
    pub k_hyp_op_tape: OperatorStepTape,
    pub conf_logits: Buf,
}

pub struct BiPreludeCodaLayerTape {
    pub x_in: Buf,
    pub h1: Buf,
    pub sdpa_tape: BlockBiSpinSdpaTape,
    pub x_mid: Buf,
    pub h2: Buf,
    pub u_pre: Buf,
    pub u_act: Buf,
    pub ffn_bf16: bool,
}

/// Clause-boundary-reset `Tier2Right` tape (`Invariant I`: local word SWA & `w_prev` strictly inside clause `m`,
/// plus block-boundary `U-MES-KV` `m' < M_g`).
pub struct BiTier2ClauseRightTape {
    pub w_umes_n: Buf,
    pub k_write: Buf,
    pub v_write: Buf,
    pub beta_raw: Buf,
    pub w_prev: Buf,
    pub z_prev_d2: Buf,
    pub z_cur_d2: Buf,
    pub w_clause_max: usize,
    pub pre_tapes: Vec<LocalSwaTape>,
    pub r_mid: Buf,
    pub r_qn: Buf,
    pub q_read: Buf,
    pub umes_tape: BlockUmesTape,
    pub y_copy: Buf,
    pub post_tapes: Vec<LocalSwaTape>,
    pub r_out: Buf,
    pub r_norm: Buf,
}

/// Tier-3 `Bi-Sweep Spin-Gauge Refiner` Trunk (`Section 3.2` & `3.3`).
pub struct BiUiceTier3Trunk {
    pub d1: usize,
    pub d2: usize,
    pub d3: usize,
    pub n_blocks_q: usize,

    pub encoder: ClauseFiberEncoder,
    pub z_bos_raw: G02Param, // [1, d3] -> projected onto (S^3_2)^B
    pub mask_anchors: MaskAnchorParams,

    // Self-conditioning & confidence input adapters into active block canvas
    pub w_self_cond: G02Param, // [d3, d3] projects sg(\tilde{Z}^{[0]}) into refiner input
    pub w_conf_emb: G02Param,  // [1, d3] embeds scalar c_m^{(s-1)} into refiner input

    pub prelude: Vec<SpinSwaBlock>,
    pub core_blocks: Vec<LoopedCoreBlock>,
    pub bi_sweep: BiWarpSweepLayer, // 4 * d3^2 shared across the Core (Table 2: 4 d_3^2 / Core)

    pub sweep_emb: G02Param,  // [MAX_LOOPS, d3] sweep index s embedding
    pub beta_write: G02Param, // [1, 4] past-bank commit write bias

    pub coda: Vec<SpinSwaBlock>,
    pub norm_out: G02Param, // [1, d3]

    // Confidence-damped Spin(4) step update head (Eq. 5-6) + Confidence logit head + GOPA K_hyp=4 target head
    pub w_step_op: G02Param, // [10 * B, d3] single-step damped Spin(4) geodesic delta
    pub eta_step: G02Param,  // [1, B] tangent innovation step size
    pub w_conf_head: G02Param, // [1, d3] confidence logit \ell_{c,m}^{(s)}
    pub b_conf_head: G02Param, // [1, 1] confidence bias
    pub op_head: GaugeOperatorHead,

    // Dual-clause projection (\tilde{z}_{m-1}^{(S*)}, \tilde{z}_m^{(S*)}) + Slotted Unpacker + 1-Hop Tier-3->Tier-1 Highway (Invariant I)
    pub w_cur_to_t2: G02Param,    // [d2, d3]
    pub w_prev_to_t2: G02Param,   // [d2, d3]
    pub w_to_t2_slots: G02Param,  // [MAX_W_PER_MACRO * d2, d3]
    pub w_to_t1_direct: G02Param, // [MAX_W_PER_MACRO * d1, d3]
}

impl BiUiceTier3Trunk {
    pub fn new(spec: &Galois02Spec, k_hyp: usize, rng: &mut Rng) -> Self {
        let d1 = spec.d1;
        let d2 = spec.d2;
        let d3 = spec.d3;
        assert_eq!(d3 % 4, 0);
        let n_blocks_q = d3 / 4;
        let std_d3 = 1.0 / (d3 as f32).sqrt();
        let eff_layers = spec.n_prelude + spec.n_core * 2 + spec.n_coda;
        let dscale = 1.0 / ((2 * eff_layers.max(1)) as f32).sqrt();

        let encoder = ClauseFiberEncoder::new(d2, d3, rng);
        let z_bos_raw = G02Param::vector_normal(d3, std_d3, rng);
        let mask_anchors = MaskAnchorParams::new(d3, rng);

        let mut prelude = Vec::with_capacity(spec.n_prelude);
        for _ in 0..spec.n_prelude {
            prelude.push(SpinSwaBlock::new(
                d3,
                spec.h3,
                spec.ffn3_outer,
                spec.swa_t3,
                spec.rope_base,
                dscale,
                rng,
            ));
        }

        let mut core_blocks = Vec::with_capacity(spec.n_core);
        for _ in 0..spec.n_core {
            core_blocks.push(LoopedCoreBlock::new(spec, dscale, rng));
        }
        let bi_sweep = BiWarpSweepLayer::new(d3, dscale, rng);

        let mut coda = Vec::with_capacity(spec.n_coda);
        for _ in 0..spec.n_coda {
            coda.push(SpinSwaBlock::new(
                d3,
                spec.h3,
                spec.ffn3_outer,
                spec.swa_t3,
                spec.rope_base,
                dscale,
                rng,
            ));
        }

        let step_op_dim = 10 * n_blocks_q;
        // Initialize step Spin(4) bivectors small so initial refinement stays smoothly near the draft sphere
        let rand_step = rng.normal_buf(step_op_dim * d3, 0.25 * std_d3).to_vec();
        let use_rc = step_op_dim >= 16 && d3 >= 16;
        let v_len = if use_rc {
            step_op_dim.max(d3) + 2
        } else {
            step_op_dim * d3
        };
        let w_step_op = G02Param {
            w: Buf::from_slice(&rand_step),
            g: Buf::zeros(step_op_dim * d3),
            m: Buf::zeros(step_op_dim * d3),
            v: Buf::zeros(v_len),
            rows: step_op_dim,
            cols: d3,
            use_rc_muon: use_rc,
            wd_mult: 1.0,
            muon_chunks: 1,
        };

        let op_head = GaugeOperatorHead::new(d3, k_hyp, rng);

        Self {
            d1,
            d2,
            d3,
            n_blocks_q,
            encoder,
            z_bos_raw,
            mask_anchors,
            w_self_cond: G02Param::matrix(d3, d3, 0.35 * std_d3, rng),
            w_conf_emb: G02Param::vector_normal(d3, 0.25 * std_d3, rng),
            prelude,
            core_blocks,
            bi_sweep,
            sweep_emb: G02Param::vector_normal(MAX_LOOPS * d3, 0.25 * std_d3, rng),
            beta_write: G02Param {
                w: Buf::from_slice(&[0.40, 0.20, 0.45, 0.35]),
                g: Buf::zeros(4),
                m: Buf::zeros(4),
                v: Buf::zeros(4),
                rows: 1,
                cols: 4,
                use_rc_muon: false,
                wd_mult: 0.0,
                muon_chunks: 1,
            },
            coda,
            norm_out: G02Param::vector_fill(d3, 1.0),
            w_step_op,
            eta_step: G02Param::vector_fill(n_blocks_q, 0.15),
            w_conf_head: G02Param::embed_or_head(1, d3, 0.25 * std_d3, rng),
            b_conf_head: G02Param::vector_fill(1, 0.0),
            op_head,
            w_cur_to_t2: G02Param::matrix(d2, d3, std_d3, rng),
            w_prev_to_t2: G02Param::matrix(d2, d3, 0.5 * std_d3, rng),
            w_to_t2_slots: G02Param::matrix(MAX_W_PER_MACRO * d2, d3, std_d3, rng),
            w_to_t1_direct: G02Param::matrix(MAX_W_PER_MACRO * d1, d3, std_d3, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        self.encoder.collect_params(out);
        out.push(&self.z_bos_raw);
        self.mask_anchors.collect_params(out);
        out.extend([&self.w_self_cond, &self.w_conf_emb]);
        for blk in &self.prelude {
            blk.collect_params(out);
        }
        for blk in &self.core_blocks {
            blk.collect_params(out);
        }
        self.bi_sweep.collect_params(out);
        out.extend([&self.sweep_emb, &self.beta_write]);
        for blk in &self.coda {
            blk.collect_params(out);
        }
        out.extend([
            &self.norm_out,
            &self.w_step_op,
            &self.eta_step,
            &self.w_conf_head,
            &self.b_conf_head,
        ]);
        self.op_head.collect_params(out);
        out.extend([
            &self.w_cur_to_t2,
            &self.w_prev_to_t2,
            &self.w_to_t2_slots,
            &self.w_to_t1_direct,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        self.encoder.collect_params_mut(out);
        out.push(&mut self.z_bos_raw);
        self.mask_anchors.collect_params_mut(out);
        out.extend([&mut self.w_self_cond, &mut self.w_conf_emb]);
        for blk in &mut self.prelude {
            blk.collect_params_mut(out);
        }
        for blk in &mut self.core_blocks {
            blk.collect_params_mut(out);
        }
        self.bi_sweep.collect_params_mut(out);
        out.extend([&mut self.sweep_emb, &mut self.beta_write]);
        for blk in &mut self.coda {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.norm_out,
            &mut self.w_step_op,
            &mut self.eta_step,
            &mut self.w_conf_head,
            &mut self.b_conf_head,
        ]);
        self.op_head.collect_params_mut(out);
        out.extend([
            &mut self.w_cur_to_t2,
            &mut self.w_prev_to_t2,
            &mut self.w_to_t2_slots,
            &mut self.w_to_t1_direct,
        ]);
    }

    /// Precomputes Read-Only Past Shared-Bank snapshots `\mathcal{M}_{<M_g}` (`[n_core][n_blks_tot, h3_mem, 4, 256]`)
    /// from clean/committed past block fibers `e_clean_canvas [n_blks_tot * w_blk, d3]`.
    /// Also returns optional post-commit final banks `[n_core][bsz, h3_mem, 4, 256]`.
    pub fn build_readonly_past_banks(
        &self,
        e_clean_canvas: &Buf,
        layout: &BlockCanvasLayout,
        init_banks: Option<&[Buf]>,
        want_final_banks: bool,
    ) -> (Vec<Buf>, Vec<Buf>) {
        let rows = layout.n_blks_tot * layout.w_blk;
        let d3 = self.d3;
        let mut snaps_per_layer = Vec::with_capacity(self.core_blocks.len());
        let mut finals_per_layer = Vec::new();

        let fast = backend::is_fast_gemm() && rows > 0 && (d3 % 8 == 0);
        for (ell, blk) in self.core_blocks.iter().enumerate() {
            let h1 = backend::rmsnorm(e_clean_canvas, &blk.norm1.w, rows, d3, 1e-6);
            let h_routed = g02_ffi::add_row_slice(&h1, &self.sweep_emb.w, 0, rows, d3);
            let (k_mem, v_mem, q_mem, r_raw, w_raw) = if fast && (blk.d_mem % 8 == 0) {
                let mut km = Buf::uninit(rows * blk.d_mem);
                let mut vm = Buf::uninit(rows * blk.d_mem);
                backend::multi_linear_fwd_bf16(
                    &h1,
                    &[(&blk.w_k_mem.w, blk.d_mem), (&blk.w_v_mem.w, blk.d_mem)],
                    &mut [(&mut km, blk.d_mem), (&mut vm, blk.d_mem)],
                    rows,
                    d3,
                );
                let mut qm = Buf::uninit(rows * blk.d_mem);
                let mut rr = Buf::uninit(rows * 4);
                let mut wr = Buf::uninit(rows * blk.h_mem);
                backend::multi_linear_fwd_bf16(
                    &h_routed,
                    &[
                        (&blk.w_q_mem.w, blk.d_mem),
                        (&blk.w_router.w, 4),
                        (&blk.w_write_gate.w, blk.h_mem),
                    ],
                    &mut [(&mut qm, blk.d_mem), (&mut rr, 4), (&mut wr, blk.h_mem)],
                    rows,
                    d3,
                );
                (km, vm, qm, rr, wr)
            } else {
                let qm = backend::linear(&h_routed, &blk.w_q_mem.w, rows, d3, blk.d_mem);
                let km = backend::linear(&h1, &blk.w_k_mem.w, rows, d3, blk.d_mem);
                let vm = backend::linear(&h1, &blk.w_v_mem.w, rows, d3, blk.d_mem);
                let rr = backend::linear(&h_routed, &blk.w_router.w, rows, d3, 4);
                let wr = backend::linear(&h_routed, &blk.w_write_gate.w, rows, d3, blk.h_mem);
                (km, vm, qm, rr, wr)
            };
            let r_cap = g02_ffi::tanh_cap_fwd(&r_raw, 2.5);
            let init_opt = init_banks.map(|ibs| &ibs[ell]);

            let (snaps, fin_opt) = ffi::past_bank_commit_blocks(
                &k_mem,
                &v_mem,
                &q_mem,
                &blk.theta_qaks.w,
                &r_cap,
                &w_raw,
                &self.beta_write.w,
                init_opt,
                Some(&layout.blk_valid_dev),
                want_final_banks,
                layout.bsz,
                layout.blks_per_seq,
                layout.w_blk,
                blk.h_mem,
            );
            snaps_per_layer.push(snaps);
            if let Some(fb) = fin_opt {
                finals_per_layer.push(fb);
            }
        }
        (snaps_per_layer, finals_per_layer)
    }

    fn forward_bi_outer_block(
        blk: &SpinSwaBlock,
        x_in: &Buf,
        blk_valid_len: Option<&G02RawDev>,
        n_blks: usize,
        w_blk: usize,
        allow_bf16: bool,
        keep_tape: bool,
    ) -> (Buf, Option<BiPreludeCodaLayerTape>) {
        let rows = n_blks * w_blk;
        let h1 = backend::rmsnorm(x_in, &blk.norm1.w, rows, blk.dim, 1e-6);
        let (attn_proj, sdpa_tp) = forward_block_bi_spin_sdpa(
            &h1,
            &blk.w_qkv,
            &blk.w_omega,
            &blk.w_o,
            blk_valid_len,
            n_blks,
            w_blk,
            blk.dim,
            blk.n_heads,
            blk.head_dim,
            blk.omega_dim,
            blk.rope_base,
            allow_bf16,
            keep_tape,
        );
        let x_mid = backend::axpy(x_in, &attn_proj, 1.0);
        let h2 = backend::rmsnorm(&x_mid, &blk.norm2.w, rows, blk.dim, 1e-6);
        let fast_ffn = backend::is_fast_gemm()
            && rows > 0
            && (blk.dim % 8 == 0)
            && (blk.ffn_dim % 8 == 0)
            && ((rows * blk.ffn_dim) % 2 == 0);
        let (x_out, u_pre, u_act) = if fast_ffn {
            let mut xo = clone_buf(&x_mid);
            let u_bf = backend::ffn_relu2_fwd_bf16(
                &h2,
                &blk.w_up.w,
                &blk.w_down.w,
                &mut xo,
                rows,
                blk.dim,
                blk.ffn_dim,
            );
            (xo, u_bf, Buf::uninit(0))
        } else {
            let up = backend::linear(&h2, &blk.w_up.w, rows, blk.dim, blk.ffn_dim);
            let ua = backend::relu2(&up);
            let ffn_out = backend::linear(&ua, &blk.w_down.w, rows, blk.ffn_dim, blk.dim);
            let xo = backend::axpy(&x_mid, &ffn_out, 1.0);
            (xo, up, ua)
        };

        let tape = sdpa_tp.map(|sdpa_tape| BiPreludeCodaLayerTape {
            x_in: clone_buf(x_in),
            h1,
            sdpa_tape,
            x_mid,
            h2,
            u_pre,
            u_act,
            ffn_bf16: fast_ffn,
        });
        (x_out, tape)
    }

    fn backward_bi_outer_block(
        blk: &mut SpinSwaBlock,
        dx_out: &Buf,
        blk_valid_len: Option<&G02RawDev>,
        tp: &BiPreludeCodaLayerTape,
    ) -> Buf {
        let rows = tp.sdpa_tape.n_blks * tp.sdpa_tape.w_blk;
        let dh2 = if tp.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(
                dx_out,
                &tp.h2,
                &tp.u_pre,
                &blk.w_up.w,
                &blk.w_down.w,
                &mut blk.w_up.g,
                &mut blk.w_down.g,
                rows,
                blk.dim,
                blk.ffn_dim,
            )
        } else {
            let du_act = backend::linear_backward(
                dx_out,
                &tp.u_act,
                &blk.w_down.w,
                &mut blk.w_down.g,
                rows,
                blk.ffn_dim,
                blk.dim,
            );
            let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
            backend::linear_backward(
                &du_pre,
                &tp.h2,
                &blk.w_up.w,
                &mut blk.w_up.g,
                rows,
                blk.dim,
                blk.ffn_dim,
            )
        };
        let dx_ffn = backend::rmsnorm_backward(
            &tp.x_mid,
            &blk.norm2.w,
            &dh2,
            &mut blk.norm2.g,
            rows,
            blk.dim,
            1e-6,
        );
        let dx_mid = backend::axpy(dx_out, &dx_ffn, 1.0);

        let dh1 = backward_block_bi_spin_sdpa(
            &dx_mid,
            &mut blk.w_qkv,
            &mut blk.w_omega,
            &mut blk.w_o,
            blk_valid_len,
            &tp.sdpa_tape,
            blk.dim,
            blk.n_heads,
            blk.head_dim,
            blk.omega_dim,
            blk.rope_base,
        );
        let dx_attn = backend::rmsnorm_backward(
            &tp.x_in,
            &blk.norm1.w,
            &dh1,
            &mut blk.norm1.g,
            rows,
            blk.dim,
            1e-6,
        );
        backend::axpy(&dx_mid, &dx_attn, 1.0)
    }

    /// Runs 1 complete `Bi-Sweep Spin-Gauge Refiner` sweep `s in 0..MAX_LOOPS`:
    ///   Input:
    ///     - `z_in`: `[n_rows, d3]` current block canvas in `(S^3_2)^B`
    ///     - `c_in`: `[n_rows]` current slot confidences in `[0, 1]` (`1.0` on pinned anchors!)
    ///     - `z_self_cond`: optional `sg(\tilde{Z})` `[n_rows, d3]`
    ///     - `past_bank_snaps`: `&[Buf]` (`[n_core][n_blks_tot, h3_mem, 4, 256]`, strictly Read-Only!)
    ///     - `f_init_opt`: optional past-block forward boundary state `[n_blks_tot, d3]`
    ///   Returns:
    ///     `(z_damped_next, e_hat_khyp, mode_logits, conf_logits, expert_util, Option<BiRefinerSweepTape>)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_refiner_sweep(
        &self,
        z_in: &Buf,
        c_in: &Buf,
        z_self_cond: Option<&Buf>,
        past_bank_snaps: &[Buf],
        f_init_opt: Option<&Buf>,
        b_init_opt: Option<&Buf>,
        blk_valid_len: Option<&G02RawDev>,
        n_blks: usize,
        w_blk: usize,
        sweep_idx: usize,
        allow_bf16_flash64: bool,
        keep_tape: bool,
        collect_telem: bool,
    ) -> (Buf, Buf, Buf, Buf, [f32; 4], Option<BiRefinerSweepTape>) {
        self.forward_refiner_sweep_ex(
            z_in,
            c_in,
            z_self_cond,
            None,
            past_bank_snaps,
            f_init_opt,
            b_init_opt,
            blk_valid_len,
            n_blks,
            w_blk,
            sweep_idx,
            allow_bf16_flash64,
            keep_tape,
            collect_telem,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_refiner_sweep_ex(
        &self,
        z_in: &Buf,
        c_in: &Buf,
        z_self_cond: Option<&Buf>,
        extra_canvas_cond: Option<&Buf>,
        past_bank_snaps: &[Buf],
        f_init_opt: Option<&Buf>,
        b_init_opt: Option<&Buf>,
        blk_valid_len: Option<&G02RawDev>,
        n_blks: usize,
        w_blk: usize,
        sweep_idx: usize,
        allow_bf16_flash64: bool,
        keep_tape: bool,
        collect_telem: bool,
    ) -> (Buf, Buf, Buf, Buf, [f32; 4], Option<BiRefinerSweepTape>) {
        let rows = n_blks * w_blk;
        let d3 = self.d3;
        let s_idx = sweep_idx.min(MAX_LOOPS - 1);

        // Build canvas input x = z_in + c_in * w_conf_emb (+ W_sc * z_self_cond) (+ psi(t, d))
        let c_emb = backend::linear(c_in, &self.w_conf_emb.w, rows, 1, d3);
        let mut x_cur = backend::axpy(z_in, &c_emb, 1.0);
        if let Some(z_sc) = z_self_cond {
            let sc_proj = backend::linear(z_sc, &self.w_self_cond.w, rows, d3, d3);
            x_cur = backend::axpy(&x_cur, &sc_proj, 1.0);
        }
        if let Some(ext) = extra_canvas_cond {
            x_cur = backend::axpy(&x_cur, ext, 1.0);
        }
        let x_canvas_in = clone_buf(&x_cur);

        // 1. Bidirectional Prelude
        let mut prelude_tapes = if keep_tape {
            Vec::with_capacity(self.prelude.len())
        } else {
            Vec::new()
        };
        for blk in &self.prelude {
            let (nx, tp) = Self::forward_bi_outer_block(
                blk,
                &x_cur,
                blk_valid_len,
                n_blks,
                w_blk,
                allow_bf16_flash64,
                keep_tape,
            );
            x_cur = nx;
            if let Some(t) = tp {
                prelude_tapes.push(t);
            }
        }

        // 2. Bi-Sweep Core Layers (ReadRO Past Bank + Unmasked Bi-Spin-SDPA + Dual Forward-Backward Warp Scan + ReLU² FFN)
        let mut core_tapes = if keep_tape {
            Vec::with_capacity(self.core_blocks.len())
        } else {
            Vec::new()
        };
        let mut expert_acc = [0.0f64; 4];
        let mut expert_cnt = 0usize;

        for (ell, blk) in self.core_blocks.iter().enumerate() {
            let h1 = backend::rmsnorm(&x_cur, &blk.norm1.w, rows, d3, 1e-6);
            let h_routed = g02_ffi::add_row_slice(&h1, &self.sweep_emb.w, s_idx, rows, d3);

            // (a) Unmasked Intra-Block Bidirectional Spin-VO-RoPE SDPA
            let (attn_proj, sdpa_tp) = forward_block_bi_spin_sdpa(
                &h1,
                &blk.w_qkv,
                &blk.w_omega,
                &blk.w_o_swa,
                blk_valid_len,
                n_blks,
                w_blk,
                d3,
                blk.n_heads,
                blk.head_dim,
                blk.omega_dim,
                blk.rope_base,
                allow_bf16_flash64,
                keep_tape,
            );

            // (b) Dual Forward-Backward sm_120 Warp-Shuffle Gated Scan (\vec{f}_j + \cev{b}_j)
            let (fb_scan, bisw_tp) = self.bi_sweep.forward(
                &h1,
                f_init_opt,
                b_init_opt,
                blk_valid_len,
                n_blks,
                w_blk,
                keep_tape,
            );

            // (c) Strictly Read-Only Past O(1) Shared-Bank Query (`const` past_bank_snaps[ell])
            let fast_core = backend::is_fast_gemm()
                && rows > 0
                && (d3 % 8 == 0)
                && (blk.d_mem % 8 == 0)
                && (blk.ffn_dim % 8 == 0)
                && ((rows * blk.ffn_dim) % 2 == 0);
            let (q_mem, router_raw) = if fast_core {
                let mut qm = Buf::uninit(rows * blk.d_mem);
                let mut rr = Buf::uninit(rows * 4);
                backend::multi_linear_fwd_bf16(
                    &h_routed,
                    &[(&blk.w_q_mem.w, blk.d_mem), (&blk.w_router.w, 4)],
                    &mut [(&mut qm, blk.d_mem), (&mut rr, 4)],
                    rows,
                    d3,
                );
                (qm, rr)
            } else {
                (
                    backend::linear(&h_routed, &blk.w_q_mem.w, rows, d3, blk.d_mem),
                    backend::linear(&h_routed, &blk.w_router.w, rows, d3, 4),
                )
            };
            let router_cap = g02_ffi::tanh_cap_fwd(&router_raw, 2.5);
            let (y_mem, probs4) = ffi::past_bank_ro_query_fwd(
                &q_mem,
                &router_cap,
                &past_bank_snaps[ell],
                blk_valid_len,
                n_blks,
                w_blk,
                blk.h_mem,
            );
            if collect_telem {
                let pv = probs4.to_vec();
                for r in 0..rows {
                    for e in 0..4 {
                        expert_acc[e] += pv[r * 4 + e] as f64;
                    }
                    expert_cnt += 1;
                }
            }
            let mem_proj = if fast_core {
                let mut mp = Buf::uninit(rows * d3);
                backend::multi_linear_fwd_bf16(
                    &y_mem,
                    &[(&blk.w_o_mem.w, d3)],
                    &mut [(&mut mp, d3)],
                    rows,
                    blk.d_mem,
                );
                mp
            } else {
                backend::linear(&y_mem, &blk.w_o_mem.w, rows, blk.d_mem, d3)
            };

            // Fuse residual + Unmasked Bi-Spin-SDPA + Dual Warp Scan + Past RO Bank
            let mut x_mid = backend::axpy(&x_cur, &attn_proj, 1.0);
            x_mid = backend::axpy(&x_mid, &fb_scan, 1.0);
            x_mid = backend::axpy(&x_mid, &mem_proj, 1.0);

            // (d) ReLU² FFN
            let h2 = backend::rmsnorm(&x_mid, &blk.norm2.w, rows, d3, 1e-6);
            let (x_out, u_pre, u_act) = if fast_core {
                let mut xo = clone_buf(&x_mid);
                let u_bf = backend::ffn_relu2_fwd_bf16(
                    &h2,
                    &blk.w_up.w,
                    &blk.w_down.w,
                    &mut xo,
                    rows,
                    d3,
                    blk.ffn_dim,
                );
                (xo, u_bf, Buf::uninit(0))
            } else {
                let up = backend::linear(&h2, &blk.w_up.w, rows, d3, blk.ffn_dim);
                let ua = backend::relu2(&up);
                let ffn_out = backend::linear(&ua, &blk.w_down.w, rows, blk.ffn_dim, d3);
                let xo = backend::axpy(&x_mid, &ffn_out, 1.0);
                (xo, up, ua)
            };

            if keep_tape {
                core_tapes.push(BiRefinerCoreLayerTape {
                    x_in: clone_buf(&x_cur),
                    h1,
                    h_routed,
                    sdpa_tape: sdpa_tp.unwrap(),
                    bisweep_tape: bisw_tp.unwrap(),
                    q_mem,
                    router_raw,
                    y_mem,
                    probs4,
                    x_mid,
                    h2,
                    u_pre,
                    u_act,
                    ffn_bf16: fast_core,
                });
            }
            x_cur = x_out;
        }

        // 3. Bidirectional Coda -> h_ref
        let mut coda_tapes = if keep_tape {
            Vec::with_capacity(self.coda.len())
        } else {
            Vec::new()
        };
        for blk in &self.coda {
            let (nx, tp) = Self::forward_bi_outer_block(
                blk,
                &x_cur,
                blk_valid_len,
                n_blks,
                w_blk,
                allow_bf16_flash64,
                keep_tape,
            );
            x_cur = nx;
            if let Some(t) = tp {
                coda_tapes.push(t);
            }
        }
        let h_coda_out = clone_buf(&x_cur);
        let h_ref = backend::rmsnorm(&h_coda_out, &self.norm_out.w, rows, d3, 1e-6);

        // 4. Confidence-Damped Spin(4) Geodesic Update (Eq. 5-6) -> z_damped in (S^3_2)^B
        let step_op_raw =
            backend::linear(&h_ref, &self.w_step_op.w, rows, d3, 10 * self.n_blocks_q);
        let z_damped = ffi::damped_spin4_fwd(
            z_in,
            c_in,
            &step_op_raw,
            &self.eta_step.w,
            rows,
            self.n_blocks_q,
        );

        // 5. GOPA Multi-Mode K_hyp=4 Final Target Predictor Head on (z_damped, h_ref) + Confidence Head
        let (e_hat_khyp, mode_logits, op_tp_opt) = self
            .op_head
            .forward_operators(&z_damped, &h_ref, rows, keep_tape);

        let conf_lin = backend::linear(&h_ref, &self.w_conf_head.w, rows, d3, 1);
        let conf_logits = g02_ffi::add_row_slice(&conf_lin, &self.b_conf_head.w, 0, rows, 1);

        let expert_util = if expert_cnt > 0 {
            let inv = 1.0 / (expert_cnt as f64);
            [
                (expert_acc[0] * inv) as f32,
                (expert_acc[1] * inv) as f32,
                (expert_acc[2] * inv) as f32,
                (expert_acc[3] * inv) as f32,
            ]
        } else {
            [0.25; 4]
        };

        let tape = if keep_tape {
            Some(BiRefinerSweepTape {
                n_blks,
                w_blk,
                z_in: clone_buf(z_in),
                c_in: clone_buf(c_in),
                z_sc_opt: z_self_cond.map(clone_buf),
                x_canvas_in,
                prelude_tapes,
                core_tapes,
                coda_tapes,
                h_coda_out,
                h_ref,
                step_op_raw,
                z_damped: clone_buf(&z_damped),
                k_hyp_op_tape: op_tp_opt.unwrap(),
                conf_logits: clone_buf(&conf_logits),
            })
        } else {
            None
        };

        (
            z_damped,
            e_hat_khyp,
            mode_logits,
            conf_logits,
            expert_util,
            tape,
        )
    }

    /// Exact analytical backward of `forward_refiner_sweep` -> returns `dz_in [rows, d3]`.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_refiner_sweep(
        &mut self,
        dz_damped_ext: Option<&Buf>,
        de_hat_khyp: &Buf,
        dmode_logits: &Buf,
        dconf_logits: &Buf,
        past_bank_snaps: &[Buf],
        f_init_opt: Option<&Buf>,
        b_init_opt: Option<&Buf>,
        blk_valid_len: Option<&G02RawDev>,
        sweep_idx: usize,
        tp: &BiRefinerSweepTape,
    ) -> Buf {
        let (dz_in, _) = self.backward_refiner_sweep_ex(
            dz_damped_ext,
            de_hat_khyp,
            dmode_logits,
            dconf_logits,
            past_bank_snaps,
            f_init_opt,
            b_init_opt,
            blk_valid_len,
            sweep_idx,
            tp,
        );
        dz_in
    }

    /// Exact analytical backward returning `(dz_in [rows, d3], dx_canvas_in [rows, d3])`.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_refiner_sweep_ex(
        &mut self,
        dz_damped_ext: Option<&Buf>,
        de_hat_khyp: &Buf,
        dmode_logits: &Buf,
        dconf_logits: &Buf,
        past_bank_snaps: &[Buf],
        f_init_opt: Option<&Buf>,
        b_init_opt: Option<&Buf>,
        blk_valid_len: Option<&G02RawDev>,
        sweep_idx: usize,
        tp: &BiRefinerSweepTape,
    ) -> (Buf, Buf) {
        let rows = tp.n_blks * tp.w_blk;
        let d3 = self.d3;
        let s_idx = sweep_idx.min(MAX_LOOPS - 1);

        // 5. Confidence head & K_hyp GaugeOperatorHead backward
        g02_ffi::reduce_rows_to_slice(dconf_logits, &mut self.b_conf_head.g, 0, rows, 1);
        let dh_conf = backend::linear_backward(
            dconf_logits,
            &tp.h_ref,
            &self.w_conf_head.w,
            &mut self.w_conf_head.g,
            rows,
            d3,
            1,
        );

        let (mut dz_damped, dh_op) =
            self.op_head
                .backward_operators(de_hat_khyp, dmode_logits, &tp.k_hyp_op_tape);
        if let Some(dz_ext) = dz_damped_ext {
            dz_damped = backend::axpy(&dz_damped, dz_ext, 1.0);
        }

        // 4. Confidence-Damped Spin(4) Geodesic Update backward
        let (dz_from_spin, dstep_op_raw, _dc_in) = ffi::damped_spin4_bwd(
            &tp.z_in,
            &tp.c_in,
            &tp.step_op_raw,
            &self.eta_step.w,
            &dz_damped,
            &mut self.eta_step.g,
            false,
            rows,
            self.n_blocks_q,
        );
        let dh_step = backend::linear_backward(
            &dstep_op_raw,
            &tp.h_ref,
            &self.w_step_op.w,
            &mut self.w_step_op.g,
            rows,
            d3,
            10 * self.n_blocks_q,
        );

        let mut dh_ref = backend::axpy(&dh_conf, &dh_op, 1.0);
        dh_ref = backend::axpy(&dh_ref, &dh_step, 1.0);

        // 3. Bidirectional Coda backward
        let mut dx_cur = backend::rmsnorm_backward(
            &tp.h_coda_out,
            &self.norm_out.w,
            &dh_ref,
            &mut self.norm_out.g,
            rows,
            d3,
            1e-6,
        );
        for (blk, c_tp) in self.coda.iter_mut().rev().zip(tp.coda_tapes.iter().rev()) {
            dx_cur = Self::backward_bi_outer_block(blk, &dx_cur, blk_valid_len, c_tp);
        }

        // 2. Bi-Sweep Core Layers backward
        for ell in (0..self.core_blocks.len()).rev() {
            let ctp = &tp.core_tapes[ell];
            let blk = &mut self.core_blocks[ell];
            let bisw = &mut self.bi_sweep;

            let dh2 = if ctp.ffn_bf16 {
                backend::ffn_relu2_bwd_bf16(
                    &dx_cur,
                    &ctp.h2,
                    &ctp.u_pre,
                    &blk.w_up.w,
                    &blk.w_down.w,
                    &mut blk.w_up.g,
                    &mut blk.w_down.g,
                    rows,
                    d3,
                    blk.ffn_dim,
                )
            } else {
                let du_act = backend::linear_backward(
                    &dx_cur,
                    &ctp.u_act,
                    &blk.w_down.w,
                    &mut blk.w_down.g,
                    rows,
                    blk.ffn_dim,
                    d3,
                );
                let du_pre = backend::relu2_backward(&ctp.u_pre, &du_act);
                backend::linear_backward(
                    &du_pre,
                    &ctp.h2,
                    &blk.w_up.w,
                    &mut blk.w_up.g,
                    rows,
                    d3,
                    blk.ffn_dim,
                )
            };
            let dx_ffn = backend::rmsnorm_backward(
                &ctp.x_mid,
                &blk.norm2.w,
                &dh2,
                &mut blk.norm2.g,
                rows,
                d3,
                1e-6,
            );
            let dx_mid = backend::axpy(&dx_cur, &dx_ffn, 1.0);

            // (c) Read-Only Past Bank Query backward
            let dy_mem = if ctp.ffn_bf16 {
                let mut dym = Buf::uninit(rows * blk.d_mem);
                backend::multi_linear_bwd_bf16(
                    &ctp.y_mem,
                    &mut [(&blk.w_o_mem.w, &mut blk.w_o_mem.g, d3)],
                    &[(&dx_mid, d3)],
                    &mut dym,
                    0.0,
                    rows,
                    blk.d_mem,
                );
                dym
            } else {
                backend::linear_backward(
                    &dx_mid,
                    &ctp.y_mem,
                    &blk.w_o_mem.w,
                    &mut blk.w_o_mem.g,
                    rows,
                    blk.d_mem,
                    d3,
                )
            };
            let (dq_mem, drouter_cap) = ffi::past_bank_ro_query_bwd(
                &ctp.q_mem,
                &ctp.probs4,
                &past_bank_snaps[ell],
                &dy_mem,
                blk_valid_len,
                tp.n_blks,
                tp.w_blk,
                blk.h_mem,
            );
            let drouter_raw = g02_ffi::tanh_cap_bwd(&ctp.router_raw, &drouter_cap, 2.5);
            let dh_routed = if ctp.ffn_bf16 {
                let mut dhr = Buf::uninit(rows * d3);
                backend::multi_linear_bwd_bf16(
                    &ctp.h_routed,
                    &mut [
                        (&blk.w_q_mem.w, &mut blk.w_q_mem.g, blk.d_mem),
                        (&blk.w_router.w, &mut blk.w_router.g, 4),
                    ],
                    &[(&dq_mem, blk.d_mem), (&drouter_raw, 4)],
                    &mut dhr,
                    0.0,
                    rows,
                    d3,
                );
                dhr
            } else {
                let dhr_q = backend::linear_backward(
                    &dq_mem,
                    &ctp.h_routed,
                    &blk.w_q_mem.w,
                    &mut blk.w_q_mem.g,
                    rows,
                    d3,
                    blk.d_mem,
                );
                let dhr_r = backend::linear_backward(
                    &drouter_raw,
                    &ctp.h_routed,
                    &blk.w_router.w,
                    &mut blk.w_router.g,
                    rows,
                    d3,
                    4,
                );
                backend::axpy(&dhr_q, &dhr_r, 1.0)
            };
            g02_ffi::reduce_rows_to_slice(&dh_routed, &mut self.sweep_emb.g, s_idx, rows, d3);

            // (b) Dual Forward-Backward Warp Scan backward
            let (dh1_scan, _dfi, _dbi) = bisw.backward(
                &dx_mid,
                f_init_opt,
                b_init_opt,
                blk_valid_len,
                &ctp.bisweep_tape,
            );

            // (a) Unmasked Intra-Block Bidirectional Spin-VO-RoPE SDPA backward
            let dh1_sdpa = backward_block_bi_spin_sdpa(
                &dx_mid,
                &mut blk.w_qkv,
                &mut blk.w_omega,
                &mut blk.w_o_swa,
                blk_valid_len,
                &ctp.sdpa_tape,
                d3,
                blk.n_heads,
                blk.head_dim,
                blk.omega_dim,
                blk.rope_base,
            );

            let mut dh1 = backend::axpy(&dh_routed, &dh1_scan, 1.0);
            dh1 = backend::axpy(&dh1, &dh1_sdpa, 1.0);
            let dx_in_blk = backend::rmsnorm_backward(
                &ctp.x_in,
                &blk.norm1.w,
                &dh1,
                &mut blk.norm1.g,
                rows,
                d3,
                1e-6,
            );
            dx_cur = backend::axpy(&dx_mid, &dx_in_blk, 1.0);
        }

        // 1. Bidirectional Prelude backward
        for (blk, p_tp) in self
            .prelude
            .iter_mut()
            .rev()
            .zip(tp.prelude_tapes.iter().rev())
        {
            dx_cur = Self::backward_bi_outer_block(blk, &dx_cur, blk_valid_len, p_tp);
        }

        // Input adapter gradients (w_conf_emb, w_self_cond)
        let _dc_ignore = backend::linear_backward(
            &dx_cur,
            &tp.c_in,
            &self.w_conf_emb.w,
            &mut self.w_conf_emb.g,
            rows,
            1,
            d3,
        );
        if let Some(ref z_sc) = tp.z_sc_opt {
            let _dsc_ignore = backend::linear_backward(
                &dx_cur,
                z_sc,
                &self.w_self_cond.w,
                &mut self.w_self_cond.g,
                rows,
                d3,
                d3,
            );
        }

        let dz_in = backend::axpy(&dz_from_spin, &dx_cur, 1.0);
        (dz_in, dx_cur)
    }
}

/// Auxiliary clause-partitioned offsets & seam-masked device buffers enforcing **Invariant I**
/// (`Section 2.1`: `Tier2Right` and `Tier1Right` SWA & sibling-shifts reset strictly at EVERY
/// macro-clause boundary `m` so intra-block future-to-past coherence MUST route 100% through `Z^{(S*)}`).
pub struct ClauseBottleneckPartition {
    pub macro_char_offs: Vec<i32>, // [total_macros + 1]
    pub byte_prev012_masked_dev: G02RawDev,
}

impl ClauseBottleneckPartition {
    pub fn build(tb: &TreeBatch, p_mask_seam: f32, rng: Option<&mut Rng>) -> Self {
        let nm = tb.total_macros;
        let nc = tb.total_chars;
        let nb = tb.total_bytes;

        // 1. Build `macro_char_offs [nm + 1]` from `macro_word_offs` & `char_to_word`
        let mut word_first_char = vec![nc as i32; tb.total_words + 1];
        for c in (0..nc).rev() {
            let w = tb.char_to_word[c] as usize;
            word_first_char[w] = c as i32;
        }
        let mut macro_char_offs = Vec::with_capacity(nm + 1);
        for m in 0..=nm {
            let w_idx = tb.macro_word_offs[m] as usize;
            macro_char_offs.push(word_first_char[w_idx]);
        }

        // 2. Build `macro_byte_offs [nm + 1]` to locate the 3-byte boundary seam at the start of each clause m
        let mut char_first_byte = vec![nb as i32; nc + 1];
        for b_idx in (0..nb).rev() {
            let c = tb.byte_to_char[b_idx] as usize;
            char_first_byte[c] = b_idx as i32;
        }

        let mut p012 = tb.byte_prev012_u16.clone();
        if let Some(r) = rng {
            if p_mask_seam > 0.0 {
                for m in 0..nm {
                    let b0 = char_first_byte[macro_char_offs[m] as usize] as usize;
                    let b1 = char_first_byte[macro_char_offs[m + 1] as usize] as usize;
                    if b0 < b1 && r.uniform_f32() < p_mask_seam {
                        // Mask cross-clause preceding bytes (`< b0`) to BOS sentinel `256`!
                        for step in 0..3usize.min(b1 - b0) {
                            let bi = b0 + step;
                            for lag in step..3 {
                                p012[bi * 3 + lag] = 256u16;
                            }
                        }
                    }
                }
            }
        } else if p_mask_seam >= 1.0 {
            for m in 0..nm {
                let b0 = char_first_byte[macro_char_offs[m] as usize] as usize;
                let b1 = char_first_byte[macro_char_offs[m + 1] as usize] as usize;
                for step in 0..3usize.min(b1 - b0) {
                    let bi = b0 + step;
                    for lag in step..3 {
                        p012[bi * 3 + lag] = 256u16;
                    }
                }
            }
        }

        Self {
            macro_char_offs,
            byte_prev012_masked_dev: G02RawDev::from_u16(&p012),
        }
    }
}

pub struct BiUiceModel {
    pub spec: Galois02Spec,
    pub hp: BiUiceHyperParams,
    pub tier1: Tier1Wing,
    pub tier2: Tier2Wing,
    pub tier3: BiUiceTier3Trunk,
}

impl BiUiceModel {
    pub fn new(spec: Galois02Spec, hp: BiUiceHyperParams, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let tier1 = Tier1Wing::new(&spec, &mut rng);
        let tier2 = Tier2Wing::new(&spec, &mut rng);
        let tier3 = BiUiceTier3Trunk::new(&spec, hp.k_hyp, &mut rng);
        Self {
            spec,
            hp,
            tier1,
            tier2,
            tier3,
        }
    }

    pub fn collect_params(&self) -> Vec<&G02Param> {
        let mut out = Vec::new();
        self.tier1.collect_params(&mut out);
        self.tier2.collect_params(&mut out);
        self.tier3.collect_params(&mut out);
        out
    }

    pub fn collect_params_mut(&mut self) -> Vec<&mut G02Param> {
        let mut out = Vec::new();
        self.tier1.collect_params_mut(&mut out);
        self.tier2.collect_params_mut(&mut out);
        self.tier3.collect_params_mut(&mut out);
        out
    }

    pub fn exact_unique_params(&self) -> usize {
        self.collect_params().iter().map(|p| p.w.len()).sum()
    }

    pub fn zero_grad(&mut self) {
        let mut params = self.collect_params_mut();
        let mut grads: Vec<&mut Buf> = params.iter_mut().map(|p| &mut p.g).collect();
        backend::multi_zero_grad(&mut grads);
    }

    /// Invariant I Clause-Reset `Tier2Right`:
    ///   - Local word `w_prev` shift and `LocalSwaBlock` attention reset at EVERY macro-clause `m`
    ///     (`tb.macro_word_offs`, `nm` independent small clauses of `2..=5` words!).
    ///   - Receives dual macro latent pair `(\tilde{z}_{m-1}^{(S*)}, \tilde{z}_m^{(S*)})` +
    ///     Block-Boundary Delayed `U-MES-KV` (`m' < M_g`).
    pub fn tier2_forward_clause_reset(
        &self,
        w_left: &Buf,
        z_prev_macro: &Buf,
        z_cur_macro: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        blks_per_seq: usize,
        w_blk: usize,
        keep_tape: bool,
    ) -> (Buf, Option<BiTier2ClauseRightTape>) {
        let d2 = self.tier2.d2;
        let d3 = self.tier3.d3;
        let nm = tb.total_macros;
        let nw = tb.total_words;

        let z_cur_d2 = backend::linear(z_cur_macro, &self.tier3.w_cur_to_t2.w, nm, d3, d2);
        let z_prev_d2 = backend::linear(z_prev_macro, &self.tier3.w_prev_to_t2.w, nm, d3, d2);
        let z_pair_d2 = backend::axpy(&z_cur_d2, &z_prev_d2, 1.0);

        let w_umes_n = backend::rmsnorm(w_left, &self.tier2.norm_umes_w.w, nw, d2, 1e-6);
        let k_write = backend::linear(&w_umes_n, &self.tier2.w_umes_k.w, nw, d2, UMES_TOTAL_DIM);
        let v_write = backend::linear(&w_umes_n, &self.tier2.w_umes_v.w, nw, d2, UMES_TOTAL_DIM);
        let beta_raw = backend::linear(&w_umes_n, &self.tier2.w_umes_beta.w, nw, d2, 4);

        // STRICT CLAUSE-BOUNDARY RESET (`tb.macro_word_offs`): word 0 of clause m sees `w_bos`, NOT clause m-1's tail word!
        let w_prev = shift_right_per_seq(w_left, &self.tier2.w_bos.w, &tb.macro_word_offs, d2);
        let w_prev_proj = backend::linear(&w_prev, &self.tier2.w_prev_word.w, nw, d2, d2);
        let z_slots_d2 = backend::linear(
            z_cur_macro,
            &self.tier3.w_to_t2_slots.w,
            nm,
            d3,
            MAX_W_PER_MACRO * d2,
        );
        let z_word_slot_d2 = g02_ffi::slot_pack_bwd(
            &z_slots_d2,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            MAX_W_PER_MACRO,
            d2,
        );
        let w_prev_plus_slot = backend::axpy(&w_prev_proj, &z_word_slot_d2, 1.0);
        let r_in_flat = g02_ffi::parent_bcast_add_fwd(
            &z_pair_d2,
            &self.tier2.word_slot_emb.w,
            &w_prev_plus_slot,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            MAX_W_PER_MACRO,
            d2,
        );

        let (mut r_pad, w_clause_max) = pad_ragged_sequences(&r_in_flat, &tb.macro_word_offs, d2);
        let mut pre_tapes = if keep_tape {
            Vec::with_capacity(self.tier2.n_pre_right)
        } else {
            Vec::new()
        };
        for blk in &self.tier2.right_blocks[..self.tier2.n_pre_right] {
            let (next_r, tp) = blk.forward(&r_pad, nm, w_clause_max, keep_tape);
            r_pad = next_r;
            if let Some(t) = tp {
                pre_tapes.push(t);
            }
        }
        let r_mid = unpad_ragged_sequences(&r_pad, &tb.macro_word_offs, w_clause_max, d2);

        // Block-Boundary Delayed O(1) 128-Slot U-MES-KV (`m' < M_g` strictly prior blocks only!)
        let r_qn = backend::rmsnorm(&r_mid, &self.tier2.norm_umes_q.w, nw, d2, 1e-6);
        let q_read = backend::linear(&r_qn, &self.tier2.w_umes_q.w, nw, d2, UMES_TOTAL_DIM);
        let (y_copy, umes_tp_opt) = ffi::block_umes_fwd(
            &q_read,
            &k_write,
            &v_write,
            &beta_raw,
            &self.tier2.umes_proto.w,
            &self.tier2.umes_init_k.w,
            &self.tier2.umes_init_v.w,
            tdev,
            tb.batch_size,
            nw,
            blks_per_seq,
            w_blk,
            keep_tape,
        );
        let copy_proj = backend::linear(&y_copy, &self.tier2.w_umes_out.w, nw, UMES_TOTAL_DIM, d2);
        let r_fused = backend::axpy(&r_mid, &copy_proj, 1.0);

        let n_post = self.tier2.right_blocks.len() - self.tier2.n_pre_right;
        let mut post_tapes = if keep_tape {
            Vec::with_capacity(n_post)
        } else {
            Vec::new()
        };
        let r_out = if n_post > 0 {
            let (mut rp2, _) = pad_ragged_sequences(&r_fused, &tb.macro_word_offs, d2);
            for blk in &self.tier2.right_blocks[self.tier2.n_pre_right..] {
                let (next_r, tp) = blk.forward(&rp2, nm, w_clause_max, keep_tape);
                rp2 = next_r;
                if let Some(t) = tp {
                    post_tapes.push(t);
                }
            }
            unpad_ragged_sequences(&rp2, &tb.macro_word_offs, w_clause_max, d2)
        } else {
            r_fused
        };

        let r_norm = backend::rmsnorm(&r_out, &self.tier2.norm_to_t1.w, nw, d2, 1e-6);
        let u_word_t2 = backend::linear(&r_norm, &self.tier2.w_to_t1.w, nw, d2, self.tier2.d1);
        let z_slots_d1 = backend::linear(
            z_cur_macro,
            &self.tier3.w_to_t1_direct.w,
            nm,
            d3,
            MAX_W_PER_MACRO * self.tier2.d1,
        );
        let z_word_t1_direct = g02_ffi::slot_pack_bwd(
            &z_slots_d1,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            MAX_W_PER_MACRO,
            self.tier2.d1,
        );
        let u_word_d1 = backend::axpy(&u_word_t2, &z_word_t1_direct, 1.0);

        let tape = umes_tp_opt.map(|umes_tape| BiTier2ClauseRightTape {
            w_umes_n,
            k_write,
            v_write,
            beta_raw,
            w_prev,
            z_prev_d2,
            z_cur_d2,
            w_clause_max,
            pre_tapes,
            r_mid,
            r_qn,
            q_read,
            umes_tape,
            y_copy,
            post_tapes,
            r_out,
            r_norm,
        });
        (u_word_d1, tape)
    }

    pub fn tier2_backward_clause_reset(
        &mut self,
        du_word_d1: &Buf,
        w_left: &Buf,
        z_prev_macro: &Buf,
        z_cur_macro: &Buf,
        tp: &BiTier2ClauseRightTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> (Buf, Buf, Buf) {
        let d2 = self.tier2.d2;
        let d3 = self.tier3.d3;
        let nm = tb.total_macros;
        let nw = tb.total_words;

        let d1 = self.tier2.d1;
        let dz_slots_d1 = g02_ffi::slot_pack_fwd(
            du_word_d1,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            nm,
            MAX_W_PER_MACRO,
            d1,
        );
        let dz_cur_t1_direct = backend::linear_backward(
            &dz_slots_d1,
            z_cur_macro,
            &self.tier3.w_to_t1_direct.w,
            &mut self.tier3.w_to_t1_direct.g,
            nm,
            d3,
            MAX_W_PER_MACRO * d1,
        );

        let dr_norm = backend::linear_backward(
            du_word_d1,
            &tp.r_norm,
            &self.tier2.w_to_t1.w,
            &mut self.tier2.w_to_t1.g,
            nw,
            d2,
            d1,
        );
        let dr_out = backend::rmsnorm_backward(
            &tp.r_out,
            &self.tier2.norm_to_t1.w,
            &dr_norm,
            &mut self.tier2.norm_to_t1.g,
            nw,
            d2,
            1e-6,
        );

        let dr_fused = if self.tier2.right_blocks.len() > self.tier2.n_pre_right {
            let (mut dr_pad, _) = pad_ragged_sequences(&dr_out, &tb.macro_word_offs, d2);
            for (blk, blk_tp) in self.tier2.right_blocks[self.tier2.n_pre_right..]
                .iter_mut()
                .rev()
                .zip(tp.post_tapes.iter().rev())
            {
                dr_pad = blk.backward(&dr_pad, blk_tp);
            }
            unpad_ragged_sequences(&dr_pad, &tb.macro_word_offs, tp.w_clause_max, d2)
        } else {
            dr_out
        };

        let dy_copy = backend::linear_backward(
            &dr_fused,
            &tp.y_copy,
            &self.tier2.w_umes_out.w,
            &mut self.tier2.w_umes_out.g,
            nw,
            UMES_TOTAL_DIM,
            d2,
        );
        let (dq_read, dk_write, dv_write, dbeta_raw) = ffi::block_umes_bwd(
            &tp.q_read,
            &tp.k_write,
            &tp.v_write,
            &tp.beta_raw,
            &self.tier2.umes_proto.w,
            &tp.umes_tape,
            &dy_copy,
            tdev,
            &mut self.tier2.umes_proto.g,
            &mut self.tier2.umes_init_k.g,
            &mut self.tier2.umes_init_v.g,
            tb.batch_size,
            nw,
        );
        let dr_qn = backend::linear_backward(
            &dq_read,
            &tp.r_qn,
            &self.tier2.w_umes_q.w,
            &mut self.tier2.w_umes_q.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dr_mid_q = backend::rmsnorm_backward(
            &tp.r_mid,
            &self.tier2.norm_umes_q.w,
            &dr_qn,
            &mut self.tier2.norm_umes_q.g,
            nw,
            d2,
            1e-6,
        );
        let dr_mid = backend::axpy(&dr_fused, &dr_mid_q, 1.0);

        let (mut dr_pad1, _) = pad_ragged_sequences(&dr_mid, &tb.macro_word_offs, d2);
        for (blk, blk_tp) in self.tier2.right_blocks[..self.tier2.n_pre_right]
            .iter_mut()
            .rev()
            .zip(tp.pre_tapes.iter().rev())
        {
            dr_pad1 = blk.backward(&dr_pad1, blk_tp);
        }
        let dr_in_flat = unpad_ragged_sequences(&dr_pad1, &tb.macro_word_offs, tp.w_clause_max, d2);

        let (dz_pair_d2, dw_prev_plus_slot) = g02_ffi::parent_bcast_add_bwd(
            &dr_in_flat,
            &tdev.word_to_macro,
            &tdev.word_slot,
            &mut self.tier2.word_slot_emb.g,
            nw,
            nm,
            MAX_W_PER_MACRO,
            d2,
        );
        let dz_slots_d2 = g02_ffi::slot_pack_fwd(
            &dw_prev_plus_slot,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            nm,
            MAX_W_PER_MACRO,
            d2,
        );
        let dz_cur_t2_slots = backend::linear_backward(
            &dz_slots_d2,
            z_cur_macro,
            &self.tier3.w_to_t2_slots.w,
            &mut self.tier3.w_to_t2_slots.g,
            nm,
            d3,
            MAX_W_PER_MACRO * d2,
        );
        let dz_cur_base = backend::linear_backward(
            &dz_pair_d2,
            z_cur_macro,
            &self.tier3.w_cur_to_t2.w,
            &mut self.tier3.w_cur_to_t2.g,
            nm,
            d3,
            d2,
        );
        let mut dz_cur_macro = backend::axpy(&dz_cur_base, &dz_cur_t2_slots, 1.0);
        dz_cur_macro = backend::axpy(&dz_cur_macro, &dz_cur_t1_direct, 1.0);
        let dz_prev_macro = backend::linear_backward(
            &dz_pair_d2,
            z_prev_macro,
            &self.tier3.w_prev_to_t2.w,
            &mut self.tier3.w_prev_to_t2.g,
            nm,
            d3,
            d2,
        );

        let dw_prev = backend::linear_backward(
            &dw_prev_plus_slot,
            &tp.w_prev,
            &self.tier2.w_prev_word.w,
            &mut self.tier2.w_prev_word.g,
            nw,
            d2,
            d2,
        );
        let dw_left_prev =
            shift_right_per_seq_bwd(&dw_prev, &mut self.tier2.w_bos.g, &tb.macro_word_offs, d2);

        let dw_uk = backend::linear_backward(
            &dk_write,
            &tp.w_umes_n,
            &self.tier2.w_umes_k.w,
            &mut self.tier2.w_umes_k.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dw_uv = backend::linear_backward(
            &dv_write,
            &tp.w_umes_n,
            &self.tier2.w_umes_v.w,
            &mut self.tier2.w_umes_v.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dw_ub = backend::linear_backward(
            &dbeta_raw,
            &tp.w_umes_n,
            &self.tier2.w_umes_beta.w,
            &mut self.tier2.w_umes_beta.g,
            nw,
            d2,
            4,
        );
        let mut dw_umes_n = backend::axpy(&dw_uk, &dw_uv, 1.0);
        dw_umes_n = backend::axpy(&dw_umes_n, &dw_ub, 1.0);
        let dw_left_umes = backend::rmsnorm_backward(
            w_left,
            &self.tier2.norm_umes_w.w,
            &dw_umes_n,
            &mut self.tier2.norm_umes_w.g,
            nw,
            d2,
            1e-6,
        );

        (
            dz_prev_macro,
            dz_cur_macro,
            backend::axpy(&dw_left_prev, &dw_left_umes, 1.0),
        )
    }

    /// Invariant I Clause-Reset `Tier1Right` (`c_prev` and `LocalSwaBlock` reset at `macro_char_offs`,
    /// `prefix3` uses `cpart.byte_prev012_masked_dev`).
    fn tier1_compute_s_byte_clause_reset(
        &self,
        c_left: &Buf,
        u_word_d1: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        cpart: &ClauseBottleneckPartition,
        keep_tape: bool,
    ) -> (Buf, Option<Tier1ClauseAuxTape>) {
        let d1 = self.tier1.d1;
        let nm = tb.total_macros;
        let nb = tb.total_bytes;

        let c_prev = shift_right_per_seq(c_left, &self.tier1.c_bos.w, &cpart.macro_char_offs, d1);
        let c_prev_n = backend::rmsnorm(
            &c_prev,
            &self.tier1.norm_char_skip.w,
            tb.total_chars,
            d1,
            1e-6,
        );
        let c_skip = backend::linear(&c_prev_n, &self.tier1.w_char_skip.w, tb.total_chars, d1, d1);

        let r_in_flat = g02_ffi::parent_bcast_add_fwd(
            u_word_d1,
            &self.tier1.char_slot_emb.w,
            &c_skip,
            &tdev.char_to_word,
            &tdev.char_slot,
            tb.total_chars,
            MAX_C_PER_WORD,
            d1,
        );

        let (mut r_pad, c_clause_max) =
            pad_ragged_sequences(&r_in_flat, &cpart.macro_char_offs, d1);
        let mut right_tapes = if keep_tape {
            Vec::with_capacity(self.tier1.right_blocks.len())
        } else {
            Vec::new()
        };
        for blk in &self.tier1.right_blocks {
            let (next_r, tp) = blk.forward(&r_pad, nm, c_clause_max, keep_tape);
            r_pad = next_r;
            if let Some(t) = tp {
                right_tapes.push(t);
            }
        }
        let h_char = unpad_ragged_sequences(&r_pad, &cpart.macro_char_offs, c_clause_max, d1);

        let p_sum = g02_ffi::prefix3_embed_fwd(
            &self.tier1.prefix_emb0.w,
            &self.tier1.prefix_emb1.w,
            &self.tier1.prefix_emb2.w,
            &cpart.byte_prev012_masked_dev,
            nb,
            d1,
        );

        let b_in = g02_ffi::parent_bcast_add_fwd(
            &h_char,
            &self.tier1.byte_slot_emb.w,
            &p_sum,
            &tdev.byte_to_char,
            &tdev.byte_slot,
            nb,
            MAX_B_PER_CHAR,
            d1,
        );
        let b_norm = backend::rmsnorm(&b_in, &self.tier1.norm_byte.w, nb, d1, 1e-6);
        let b_up_pre = backend::linear(
            &b_norm,
            &self.tier1.w_byte_up.w,
            nb,
            d1,
            self.tier1.byte_ffn_dim,
        );
        let b_up_act = backend::relu2(&b_up_pre);
        let b_down = backend::linear(
            &b_up_act,
            &self.tier1.w_byte_down.w,
            nb,
            self.tier1.byte_ffn_dim,
            d1,
        );
        let b_post = backend::axpy(&b_in, &b_down, 1.0);
        let s_byte = backend::rmsnorm(&b_post, &self.tier1.norm_head.w, nb, d1, 1e-6);

        let aux = if keep_tape {
            Some(Tier1ClauseAuxTape {
                c_prev,
                c_prev_n,
                c_clause_max,
                right_tapes,
                b_in,
                b_norm,
                b_up_pre,
                b_up_act,
                b_post,
            })
        } else {
            None
        };
        (s_byte, aux)
    }

    pub fn tier1_forward_loss_clause_reset(
        &mut self,
        c_left: &Buf,
        u_word_d1: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        cpart: &ClauseBottleneckPartition,
        compute_grad: bool,
    ) -> (f64, Option<Tier1RightTape>) {
        let (s_byte, aux) = self.tier1_compute_s_byte_clause_reset(
            c_left,
            u_word_d1,
            tb,
            tdev,
            cpart,
            compute_grad,
        );
        let inv_n = 1.0f32 / (tb.total_bytes.max(1) as f32);
        let grads_opt = if compute_grad {
            Some((&mut self.tier1.w_hi.g, &mut self.tier1.w_lo.g))
        } else {
            None
        };
        let (total_nll, ds_opt) = g02_ffi::nibble_dfa_ce_fwd_bwd(
            &s_byte,
            &tdev.targets_u8,
            &tdev.dfa_states_u8,
            &self.tier1.w_hi.w,
            &self.tier1.w_lo.w,
            self.tier1.dfa_penalty,
            inv_n,
            grads_opt,
            tb.total_bytes,
            self.tier1.d1,
        );
        let bpb = total_nll / ((tb.total_bytes.max(1) as f64) * std::f64::consts::LN_2);
        let tape = match (aux, ds_opt) {
            (Some(a), Some(ds_byte)) => Some(Tier1RightTape {
                c_prev: a.c_prev,
                c_prev_n: a.c_prev_n,
                c_max: a.c_clause_max,
                right_tapes: a.right_tapes,
                b_in: a.b_in,
                b_norm: a.b_norm,
                b_up_pre: a.b_up_pre,
                b_up_act: a.b_up_act,
                b_post: a.b_post,
                ds_byte,
            }),
            _ => None,
        };
        (bpb, tape)
    }

    pub fn tier1_forward_logprobs256_clause_reset(
        &self,
        c_left: &Buf,
        u_word_d1: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        cpart: &ClauseBottleneckPartition,
    ) -> Buf {
        let (s_byte, _) =
            self.tier1_compute_s_byte_clause_reset(c_left, u_word_d1, tb, tdev, cpart, false);
        g02_ffi::nibble_dfa_logprobs256(
            &s_byte,
            &tdev.dfa_states_u8,
            &self.tier1.w_hi.w,
            &self.tier1.w_lo.w,
            self.tier1.dfa_penalty,
            tb.total_bytes,
            self.tier1.d1,
        )
    }

    pub fn tier1_backward_clause_reset(
        &mut self,
        tp: &Tier1RightTape,
        c_left: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        cpart: &ClauseBottleneckPartition,
    ) -> (Buf, Buf) {
        let d1 = self.tier1.d1;
        let nb = tb.total_bytes;

        let db_post = backend::rmsnorm_backward(
            &tp.b_post,
            &self.tier1.norm_head.w,
            &tp.ds_byte,
            &mut self.tier1.norm_head.g,
            nb,
            d1,
            1e-6,
        );
        let db_up_act = backend::linear_backward(
            &db_post,
            &tp.b_up_act,
            &self.tier1.w_byte_down.w,
            &mut self.tier1.w_byte_down.g,
            nb,
            self.tier1.byte_ffn_dim,
            d1,
        );
        let db_up_pre = backend::relu2_backward(&tp.b_up_pre, &db_up_act);
        let db_norm = backend::linear_backward(
            &db_up_pre,
            &tp.b_norm,
            &self.tier1.w_byte_up.w,
            &mut self.tier1.w_byte_up.g,
            nb,
            d1,
            self.tier1.byte_ffn_dim,
        );
        let db_in_ffn = backend::rmsnorm_backward(
            &tp.b_in,
            &self.tier1.norm_byte.w,
            &db_norm,
            &mut self.tier1.norm_byte.g,
            nb,
            d1,
            1e-6,
        );
        let db_in = backend::axpy(&db_post, &db_in_ffn, 1.0);

        let (dh_char, dp_sum) = g02_ffi::parent_bcast_add_bwd(
            &db_in,
            &tdev.byte_to_char,
            &tdev.byte_slot,
            &mut self.tier1.byte_slot_emb.g,
            nb,
            tb.total_chars,
            MAX_B_PER_CHAR,
            d1,
        );
        g02_ffi::prefix3_embed_bwd(
            &dp_sum,
            &cpart.byte_prev012_masked_dev,
            &mut self.tier1.prefix_emb0.g,
            &mut self.tier1.prefix_emb1.g,
            &mut self.tier1.prefix_emb2.g,
            nb,
            d1,
        );

        let (mut dr_pad, c_max) = pad_ragged_sequences(&dh_char, &cpart.macro_char_offs, d1);
        debug_assert_eq!(c_max, tp.c_max);
        for (blk, blk_tp) in self
            .tier1
            .right_blocks
            .iter_mut()
            .rev()
            .zip(tp.right_tapes.iter().rev())
        {
            dr_pad = blk.backward(&dr_pad, blk_tp);
        }
        let dr_in_flat = unpad_ragged_sequences(&dr_pad, &cpart.macro_char_offs, tp.c_max, d1);

        let (du_word_d1, dc_skip) = g02_ffi::parent_bcast_add_bwd(
            &dr_in_flat,
            &tdev.char_to_word,
            &tdev.char_slot,
            &mut self.tier1.char_slot_emb.g,
            tb.total_chars,
            tb.total_words,
            MAX_C_PER_WORD,
            d1,
        );
        let dc_prev_n = backend::linear_backward(
            &dc_skip,
            &tp.c_prev_n,
            &self.tier1.w_char_skip.w,
            &mut self.tier1.w_char_skip.g,
            tb.total_chars,
            d1,
            d1,
        );
        let dc_prev = backend::rmsnorm_backward(
            &tp.c_prev,
            &self.tier1.norm_char_skip.w,
            &dc_prev_n,
            &mut self.tier1.norm_char_skip.g,
            tb.total_chars,
            d1,
            1e-6,
        );
        let dc_left = shift_right_per_seq_bwd(
            &dc_prev,
            &mut self.tier1.c_bos.g,
            &cpart.macro_char_offs,
            d1,
        );
        let _ = c_left;
        (du_word_d1, dc_left)
    }

    /// Runs 1 Zero-BPTT Self-Conditioned Bidirectional Block Diffusion training/eval step (`Section 4.1`):
    ///   - Encodes `bytes -> Tier1Left -> Tier2Left -> E_cl -> e_true in (S^3_2)^B` (once!)
    ///   - Commits strictly past blocks into Read-Only snapshots `\mathcal{M}_{<M_g}` (Invariant II)
    ///   - Corrupts each block via `(P1)/(P2)/(P3)`, runs optional `1-step sg` self-conditioning + `1`
    ///     differentiable `Bi-Sweep Refiner` pass
    ///   - Renders `Tier2Right -> Tier1Right` once under Invariant I clause-boundary reset.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_ex(
        &mut self,
        seqs: &[&[u8]],
        step_seed: u64,
        compute_grad: bool,
        enable_stochastic_drop: bool,
        collect_telem: bool,
        force_self_cond: Option<bool>,
        force_pattern: Option<CorruptionPattern>,
        frozen_target_sg: Option<&Buf>,
    ) -> BiUiceStepStats {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let nm = tb.total_macros;
        let d3 = self.spec.d3;
        let b_q = d3 / 4;
        let k_hyp = self.hp.k_hyp;
        let w_blk = self.hp.w_blk.clamp(1, BI_MAX_W_BLK);

        let mut rng = Rng::new(step_seed);
        let seam_p = if enable_stochastic_drop {
            self.hp.p_mask_seam_prefix3
        } else {
            0.0
        };
        let cpart = ClauseBottleneckPartition::build(
            &tb,
            seam_p,
            if enable_stochastic_drop {
                Some(&mut rng)
            } else {
                None
            },
        );

        // 1. Bottom-Up Encode ONCE: bytes -> Tier1Left -> Tier2Left -> E_cl -> e_true in (S^3_2)^B
        let (c_left, t1_l_opt) = self.tier1.forward_left(&tb, &tdev, compute_grad);
        let (w_left, t2_l_opt) = self.tier2.forward_left(&c_left, &tb, &tdev, compute_grad);
        let (e_true, enc_tp_opt) = self
            .tier3
            .encoder
            .forward(&w_left, &tb, &tdev, compute_grad);
        let z_bos_sphere =
            gopa_ffi::sphere2_norm_fwd(&self.tier3.z_bos_raw.w, self.tier3.n_blocks_q);

        let layout = BlockCanvasLayout::from_tree_batch(&tb, w_blk);
        let n_rows_canvas = layout.n_blks_tot * w_blk;

        let e_true_host = e_true.to_vec();
        let e_target_sg_host = if let Some(ft) = frozen_target_sg {
            ft.to_vec()
        } else {
            e_true_host.clone()
        };
        let e_target_canvas_sg =
            Buf::from_slice(&layout.pack_flat_to_canvas(&e_target_sg_host, d3));

        // 2. Build Read-Only Past Shared-Bank Snapshots M_{<M_g} from detached clean past blocks (Invariant II)
        let (past_bank_snaps, _) =
            self.tier3
                .build_readonly_past_banks(&e_target_canvas_sg, &layout, None, false);

        // Also build forward boundary state f_init [n_blks_tot, d3] from last clause of previous block (or z_bos at block 0)
        let zb_v = z_bos_sphere.to_vec();
        let mut f_init_host = vec![0.0f32; layout.n_blks_tot * d3];
        for b in 0..tb.batch_size {
            let m0 = tb.seq_macro_offs[b] as usize;
            let m1 = tb.seq_macro_offs[b + 1] as usize;
            let mlen = m1 - m0;
            for g_loc in 0..layout.blks_per_seq {
                let g = b * layout.blks_per_seq + g_loc;
                if g_loc == 0 {
                    f_init_host[g * d3..(g + 1) * d3].copy_from_slice(&zb_v);
                } else {
                    let prev_tail = g_loc * w_blk - 1;
                    if prev_tail < mlen {
                        let src_m = m0 + prev_tail;
                        f_init_host[g * d3..(g + 1) * d3]
                            .copy_from_slice(&e_target_sg_host[src_m * d3..(src_m + 1) * d3]);
                    }
                }
            }
        }
        let f_init_buf = Buf::from_slice(&f_init_host);

        // 3. Sample (P1)/(P2)/(P3) Block Corruption
        let mu_sph_buf = self.tier3.mask_anchors.mu_spherical();
        let mu_sph_host = mu_sph_buf.to_vec();
        let corrupt = sample_block_corruption(
            &e_target_sg_host,
            &mu_sph_host,
            &layout,
            d3,
            step_seed ^ 0xB101_CE26,
            force_pattern,
        );

        let use_sc = match force_self_cond {
            Some(v) => v,
            None => enable_stochastic_drop && rng.uniform_f32() < self.hp.p_self_cond,
        };

        // Optional Pass 1: Gradient-stopped Self-Conditioning Draft \tilde{Z}^{[0]} = sg(R_theta(Z^{[t]}, None, M_{<M_g}))
        let z_sc_opt: Option<Buf> = if use_sc {
            let (_zd0, e_hat0, logits0, _cl0, _eu0, _) = self.tier3.forward_refiner_sweep(
                &corrupt.z_corrupt,
                &corrupt.c_init,
                None,
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                layout.n_blks_tot,
                w_blk,
                0,
                false,
                false,
                false,
            );
            let pi0 = Buf::from_slice(&host_mode_probs(&logits0.to_vec(), k_hyp));
            let (z_sel0, _) = self.tier3.op_head.select_fiber_fwd(
                &e_hat0,
                &pi0,
                n_rows_canvas,
                false,
                self.hp.tau_op,
                false,
            );
            Some(z_sel0)
        } else {
            None
        };

        // Pass 2: Differentiable Bi-Sweep Spin-Gauge Refiner Pass \hat{Z} = R_theta(Z^{[t]}, \tilde{Z}^{[0]}, M_{<M_g})
        let sweep_idx = usize::from(use_sc);
        let (_z_damped, e_hat, mode_logits, conf_logits, expert_util, ref_tp_opt) =
            self.tier3.forward_refiner_sweep(
                &corrupt.z_corrupt,
                &corrupt.c_init,
                z_sc_opt.as_ref(),
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                layout.n_blks_tot,
                w_blk,
                sweep_idx,
                false,
                compute_grad,
                collect_telem,
            );

        // 4. Multi-Mode K_hyp=4 Soft-Minimum Mixture Energy L_op on corrupted subset I_g
        let (l_op_rev, l_bal, pi_buf, _resp_buf, mix_grads_opt) = gopa_ffi::mixture_loss_fwd_bwd(
            &e_hat,
            &e_target_canvas_sg,
            &mode_logits,
            Some(&corrupt.loss_weight_mask),
            self.hp.tau_op,
            self.hp.lambda_bal,
            self.hp.lambda_rev,
            compute_grad,
            n_rows_canvas,
            k_hyp,
            d3,
        );

        let (z_hat_canvas, prior_sel_tp_opt) = self.tier3.op_head.select_fiber_fwd(
            &e_hat,
            &pi_buf,
            n_rows_canvas,
            false,
            self.hp.tau_op,
            compute_grad,
        );

        // On clamped clean anchor slots (`c_init == 1.0`), preserve exact clamped anchor fiber `z_corrupt`!
        let c_init_v = corrupt.c_init.to_vec();
        let z_hat_cv = z_hat_canvas.to_vec();
        let z_cor_cv = corrupt.z_corrupt.to_vec();
        let mut z_final_cv = vec![0.0f32; n_rows_canvas * d3];
        for r in 0..n_rows_canvas {
            if c_init_v[r] >= 0.9999 {
                z_final_cv[r * d3..(r + 1) * d3].copy_from_slice(&z_cor_cv[r * d3..(r + 1) * d3]);
            } else {
                z_final_cv[r * d3..(r + 1) * d3].copy_from_slice(&z_hat_cv[r * d3..(r + 1) * d3]);
            }
        }

        // 5. Confidence BCE Loss L_conf on valid slots (`d_H(sg(z_hat), sg(e_target))^2 < delta_ok`)
        let (l_conf, conf_prob_buf, dconf_opt) = ffi::conf_bce_fwd_bwd(
            &z_hat_canvas,
            &e_target_canvas_sg,
            &conf_logits,
            Some(&corrupt.valid_slot_mask),
            self.hp.delta_ok,
            self.hp.lambda_conf,
            compute_grad,
            n_rows_canvas,
            d3,
        );

        // Unpack refined block canvas Z^{(S*)} back to flat [nm, d3] for Top-Down Elastic UTF-8 Rendering
        let z_refined_flat_vec = layout.unpack_canvas_to_flat(&z_final_cv, d3);
        let z_refined_flat = Buf::from_slice(&z_refined_flat_vec);
        let z_prev_refined =
            shift_right_per_seq(&z_refined_flat, &z_bos_sphere, &tb.seq_macro_offs, d3);

        // 6. SIGReg Epps-Pulley 17-Point Quadrature on (e_true, z_refined_flat)
        let u_sig = sample_unit_directions(SIGREG_NUM_DIRS, d3, step_seed ^ 0x5162_E617);
        let mut de_true_sig = if compute_grad {
            Some(Buf::zeros(nm * d3))
        } else {
            None
        };
        let mut dz_ref_sig = if compute_grad {
            Some(Buf::zeros(nm * d3))
        } else {
            None
        };
        let l_sigreg = compute_dual_sigreg_loss(
            &e_true,
            &z_refined_flat,
            &u_sig,
            None,
            self.hp.lambda_sig,
            de_true_sig.as_mut(),
            dz_ref_sig.as_mut(),
            nm,
            d3,
            SIGREG_NUM_DIRS,
        );

        // 7. Elastic Variable-Length Top-Down Rendering ONCE (Invariant I Clause-Reset Tier2Right -> Tier1Right)
        let (u_word_d1, t2_r_opt) = self.tier2_forward_clause_reset(
            &w_left,
            &z_prev_refined,
            &z_refined_flat,
            &tb,
            &tdev,
            layout.blks_per_seq,
            w_blk,
            compute_grad,
        );
        let (bpb, t1_r_opt) = self.tier1_forward_loss_clause_reset(
            &c_left,
            &u_word_d1,
            &tb,
            &tdev,
            &cpart,
            compute_grad,
        );
        let byte_ce_nats = bpb * std::f64::consts::LN_2;

        let total_loss = byte_ce_nats
            + (self.hp.lambda_rev as f64) * (l_op_rev + (self.hp.lambda_bal as f64) * l_bal)
            + (self.hp.lambda_conf as f64) * l_conf
            + (self.hp.lambda_sig as f64) * l_sigreg;

        let mut mean_conf_corrupt = 0.5f32;
        let mut mean_conf_anchor = 0.5f32;
        let mut mode_usage = vec![1.0 / (k_hyp.max(1) as f32); k_hyp];
        if collect_telem {
            let cp = conf_prob_buf.to_vec();
            let vm = corrupt.valid_slot_mask.to_vec();
            let mut sum_c = 0.0f32;
            let mut cnt_c = 0usize;
            let mut sum_a = 0.0f32;
            let mut cnt_a = 0usize;
            for r in 0..n_rows_canvas {
                if vm[r] > 0.5 {
                    if c_init_v[r] >= 0.9999 {
                        sum_a += cp[r];
                        cnt_a += 1;
                    } else {
                        sum_c += cp[r];
                        cnt_c += 1;
                    }
                }
            }
            if cnt_c > 0 {
                mean_conf_corrupt = sum_c / (cnt_c as f32);
            }
            if cnt_a > 0 {
                mean_conf_anchor = sum_a / (cnt_a as f32);
            }

            let pv = pi_buf.to_vec();
            mode_usage.fill(0.0);
            let mut vcnt = 0usize;
            for r in 0..n_rows_canvas {
                if vm[r] > 0.5 {
                    for k in 0..k_hyp {
                        mode_usage[k] += pv[r * k_hyp + k];
                    }
                    vcnt += 1;
                }
            }
            if vcnt > 0 {
                for v in &mut mode_usage {
                    *v /= vcnt as f32;
                }
            }
        }

        // 8. Analytical Backpropagation (Zero-BPTT: 1 refiner backward + 1 surface decoder/encoder backward!)
        if compute_grad {
            let (du_word_d1, dc_from_r) =
                self.tier1_backward_clause_reset(&t1_r_opt.unwrap(), &c_left, &tb, &tdev, &cpart);
            let (dz_prev_ref, dz_cur_ref, dw_from_r) = self.tier2_backward_clause_reset(
                &du_word_d1,
                &w_left,
                &z_prev_refined,
                &z_refined_flat,
                &t2_r_opt.unwrap(),
                &tb,
                &tdev,
            );

            let mut dz_bos_sph = Buf::zeros(d3);
            let dz_from_shift =
                shift_right_per_seq_bwd(&dz_prev_ref, &mut dz_bos_sph, &tb.seq_macro_offs, d3);
            let mut dz_refined_flat = backend::axpy(&dz_cur_ref, &dz_from_shift, 1.0);
            dz_refined_flat = backend::axpy(&dz_refined_flat, &dz_ref_sig.unwrap(), 1.0);

            let dz_bos_raw = gopa_ffi::sphere2_norm_bwd(
                &self.tier3.z_bos_raw.w,
                &dz_bos_sph,
                self.tier3.n_blocks_q,
            );
            self.tier3.z_bos_raw.g = backend::axpy(&self.tier3.z_bos_raw.g, &dz_bos_raw, 1.0);

            // Pack dz_refined_flat back to block canvas, routing non-anchor slots to dz_hat_canvas
            // and clamped anchor slots (`c_init == 1.0`, when `frozen_target_sg.is_none()`) to encoder e_true!
            let dz_final_cv = layout.pack_flat_to_canvas(&dz_refined_flat.to_vec(), d3);
            let mut dz_hat_cv = vec![0.0f32; n_rows_canvas * d3];
            let mut de_anchor_cv = vec![0.0f32; n_rows_canvas * d3];
            for r in 0..n_rows_canvas {
                if c_init_v[r] >= 0.9999 {
                    de_anchor_cv[r * d3..(r + 1) * d3]
                        .copy_from_slice(&dz_final_cv[r * d3..(r + 1) * d3]);
                } else {
                    dz_hat_cv[r * d3..(r + 1) * d3]
                        .copy_from_slice(&dz_final_cv[r * d3..(r + 1) * d3]);
                }
            }
            let dz_hat_buf = Buf::from_slice(&dz_hat_cv);

            let (mut de_hat_buf, mut dlogits_buf) = mix_grads_opt.unwrap();
            self.tier3.op_head.select_fiber_bwd_gpu(
                &dz_hat_buf,
                &e_hat,
                None,
                &prior_sel_tp_opt.unwrap(),
                &mut de_hat_buf,
                &mut dlogits_buf,
                n_rows_canvas,
            );

            let dz_corrupt = self.tier3.backward_refiner_sweep(
                None,
                &de_hat_buf,
                &dlogits_buf,
                &dconf_opt.unwrap(),
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                sweep_idx,
                &ref_tp_opt.unwrap(),
            );

            // Backprop dz_corrupt through pre_norm_u -> sphere2_norm into learnable slot anchors \mu_raw
            // (and into unmasked/partially interpolated encoder e_true when frozen_target_sg is None!)
            let dpre_u =
                gopa_ffi::sphere2_norm_bwd(&corrupt.pre_norm_u, &dz_corrupt, n_rows_canvas * b_q)
                    .to_vec();
            let mut dmu_sph = vec![0.0f32; BI_MAX_W_BLK * d3];
            for g in 0..layout.n_blks_tot {
                let vlen = layout.blk_valid_len[g] as usize;
                for j in 0..vlen {
                    let row = g * w_blk + j;
                    let w_mu = corrupt.mu_replace_flags[row];
                    if w_mu > 0.0 {
                        for d in 0..d3 {
                            dmu_sph[j * d3 + d] += w_mu * dpre_u[row * d3 + d];
                        }
                    }
                }
            }
            let dmu_raw = gopa_ffi::sphere2_norm_bwd(
                &self.tier3.mask_anchors.mu_raw.w,
                &Buf::from_slice(&dmu_sph),
                BI_MAX_W_BLK * b_q,
            );
            self.tier3.mask_anchors.mu_raw.g =
                backend::axpy(&self.tier3.mask_anchors.mu_raw.g, &dmu_raw, 1.0);

            // Backprop encoder e_true from SIGReg (+ anchor/clean slots if not frozen_target_sg)
            let mut de_true_tot = de_true_sig.unwrap();
            if frozen_target_sg.is_none() {
                // Anchor slots where z_corrupt == e_true directly (radius 2 -> sphere2_norm is identity on tangent,
                // plus decoder direct bypass `de_anchor_cv`):
                let mut de_from_canvas = de_anchor_cv;
                for g in 0..layout.n_blks_tot {
                    let vlen = layout.blk_valid_len[g] as usize;
                    for j in 0..vlen {
                        let row = g * w_blk + j;
                        if c_init_v[row] >= 0.9999 {
                            for d in 0..d3 {
                                de_from_canvas[row * d3 + d] += dpre_u[row * d3 + d];
                            }
                        } else {
                            let one_m_t = c_init_v[row];
                            if one_m_t > 0.0 {
                                for d in 0..d3 {
                                    de_from_canvas[row * d3 + d] += one_m_t * dpre_u[row * d3 + d];
                                }
                            }
                        }
                    }
                }
                let de_flat_anc =
                    Buf::from_slice(&layout.unpack_canvas_to_flat(&de_from_canvas, d3));
                de_true_tot = backend::axpy(&de_true_tot, &de_flat_anc, 1.0);
            }

            let dw_from_t3 = self.tier3.encoder.backward(
                &de_true_tot,
                &w_left,
                &enc_tp_opt.unwrap(),
                &tb,
                &tdev,
            );
            let dw_tot = backend::axpy(&dw_from_r, &dw_from_t3, 1.0);
            let dc_from_t2 = self
                .tier2
                .backward_left(&dw_tot, &t2_l_opt.unwrap(), &tb, &tdev);
            let dc_tot = backend::axpy(&dc_from_r, &dc_from_t2, 1.0);
            self.tier1
                .backward_left(&dc_tot, &t1_l_opt.unwrap(), &tb, &tdev);
        }

        BiUiceStepStats {
            total_loss,
            byte_ce_nats,
            bpb,
            l_op_rev,
            l_bal,
            l_conf,
            l_sigreg,
            used_self_cond: use_sc,
            mean_conf_corrupt,
            mean_conf_anchor,
            mode_usage,
            expert_util,
            pattern_counts: corrupt.pattern_counts,
            avg_b_per_macro: tb.avg_bytes_per_macro(),
            rep_health: if collect_telem {
                Some(audit_representation_health(&e_true, nm, d3))
            } else {
                None
            },
        }
    }

    pub fn run_batch(
        &mut self,
        seqs: &[&[u8]],
        step_seed: u64,
        compute_grad: bool,
        enable_stochastic_drop: bool,
        collect_telem: bool,
    ) -> BiUiceStepStats {
        self.run_batch_ex(
            seqs,
            step_seed,
            compute_grad,
            enable_stochastic_drop,
            collect_telem,
            None,
            None,
            None,
        )
    }

    /// Runs `S_rev` iterative bidirectional sweeps on an active block `Z^{(0)} -> Z^{(1)} -> ... -> Z^{(S*)}`
    /// against Read-Only `past_bank_snaps` (`Algorithm 1`, Step 2), returning
    /// `(all_sweep_states: Vec<Vec<f32>>, final_conf: Vec<f32>, sweeps_run: usize)`.
    #[allow(clippy::too_many_arguments)]
    pub fn revise_single_block_canvas(
        &self,
        z_init_blk: &[f32],      // [w_blk * d3]
        pinned_anchors: &[bool], // [w_blk]
        past_bank_snaps: &[Buf], // [n_core][1, h3_mem, 4, 256] (STRICTLY READ-ONLY!)
        f_init_blk: &Buf,        // [1, d3]
        vlen: usize,
        w_blk: usize,
        s_rev: usize,
        use_lock_schedule: bool,
    ) -> (Vec<Vec<f32>>, Vec<f32>, usize) {
        let d3 = self.spec.d3;
        let k_hyp = self.hp.k_hyp;
        let vlen_dev = G02RawDev::from_i32(&[vlen as i32]);
        let mu_sph = self.tier3.mask_anchors.mu_spherical().to_vec();

        let mut z_cur = z_init_blk.to_vec();
        let mut locked = pinned_anchors.to_vec();
        let mut c_cur: Vec<f32> = (0..w_blk)
            .map(|j| {
                if j >= vlen || pinned_anchors[j] {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let mut z_sc_prev: Option<Buf> = None;
        let mut history = Vec::with_capacity(s_rev + 1);
        history.push(z_cur.clone());

        let mut final_conf = c_cur.clone();
        let mut sweeps_executed = 0usize;

        for s in 1..=s_rev.max(1) {
            sweeps_executed = s;
            let z_buf = Buf::from_slice(&z_cur);
            let c_buf = Buf::from_slice(&c_cur);
            // Match `run_batch_ex` training distribution 1-to-1:
            //   - `sweep_idx = 0` when `z_sc_prev.is_none()` (`s == 1`), `sweep_idx = 1` when `z_sc_prev.is_some()` (`s >= 2`)
            //   - `z_khyp` (`op_head` output on `(z_damped, h_ref)`) is the denoised target fiber `\hat{z}_m`!
            let sweep_trained_idx = usize::from(z_sc_prev.is_some());
            let (z_damped, e_hat, mode_logits, conf_logits, _, _) =
                self.tier3.forward_refiner_sweep(
                    &z_buf,
                    &c_buf,
                    z_sc_prev.as_ref(),
                    past_bank_snaps,
                    Some(f_init_blk),
                    None,
                    Some(&vlen_dev),
                    1,
                    w_blk,
                    sweep_trained_idx,
                    false,
                    false,
                    false,
                );

            let pi_host = host_mode_probs(&mode_logits.to_vec(), k_hyp);
            let (z_khyp, _) = self.tier3.op_head.select_fiber_fwd(
                &e_hat,
                &Buf::from_slice(&pi_host),
                w_blk,
                false,
                self.hp.tau_op,
                false,
            );
            let zk_raw_v = gopa_ffi::sphere2_norm_fwd(&z_khyp, w_blk * (d3 / 4)).to_vec();
            let z_cand_v = if let Some(ref prev_sc_buf) = z_sc_prev {
                let pv = prev_sc_buf.to_vec();
                let mut blend = vec![0.0f32; w_blk * d3];
                let alpha = (1.0 / (s as f32)).clamp(0.25, 0.50);
                for i in 0..(w_blk * d3) {
                    blend[i] = (1.0 - alpha) * pv[i] + alpha * zk_raw_v[i];
                }
                gopa_ffi::sphere2_norm_fwd(&Buf::from_slice(&blend), w_blk * (d3 / 4)).to_vec()
            } else {
                zk_raw_v
            };
            let _ = z_damped;

            // Preserve already-locked / pinned anchor fibers inside `z_sc_prev` so self-conditioning sees exact locked context!
            let mut sc_full = z_cand_v.clone();
            for j in 0..vlen {
                if locked[j] || pinned_anchors[j] {
                    sc_full[j * d3..(j + 1) * d3].copy_from_slice(&z_cur[j * d3..(j + 1) * d3]);
                }
            }
            z_sc_prev = Some(Buf::from_slice(&sc_full));

            let cl_v = conf_logits.to_vec();
            let conf_prob: Vec<f32> = cl_v.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
            final_conf = conf_prob.clone();

            if use_lock_schedule {
                let (zn, cn, max_disp) = confidence_guided_lock_and_step(
                    &z_cur,
                    &z_cand_v,
                    &conf_prob,
                    &mut locked,
                    pinned_anchors,
                    &mu_sph,
                    vlen,
                    w_blk,
                    d3,
                    s,
                    s_rev,
                );
                z_cur = zn;
                c_cur = cn;
                history.push(z_cur.clone());
                if s >= 2 && max_disp < self.hp.eps_halt && locked[..vlen].iter().all(|&lk| lk) {
                    break;
                }
            } else {
                // Continuous confidence-damped Spin(4) trajectory (used in Gate B1/B2/B4 deterministic audits)
                for j in 0..vlen {
                    if !pinned_anchors[j] {
                        z_cur[j * d3..(j + 1) * d3]
                            .copy_from_slice(&z_cand_v[j * d3..(j + 1) * d3]);
                        c_cur[j] =
                            (conf_prob[j] * ((s as f32) / (s_rev.max(1) as f32))).clamp(0.0, 0.90);
                    }
                }
                history.push(z_cur.clone());
            }
        }

        (history, final_conf, sweeps_executed)
    }

    /// Evaluates block-by-block causal sequence processing (`Gate B0`):
    ///   For each block `g = 0 .. blks_per_seq - 1`:
    ///     1) Queries strictly Read-Only past bank `\mathcal{M}_{<M_g}`,
    ///     2) Runs `s_rev` bidirectional sweeps inside block `g` (given `anchor_mask_per_clause`),
    ///     3) Causally commits block `g`'s true fibers into `\mathcal{M}_{<M_{g+1}}`!
    ///   Returns `(per_block_histories [blks_per_seq][s_rev+1][w_blk*d3], per_block_past_snaps, byte_logprobs256)`.
    pub fn forward_sequence_blocks_audit(
        &self,
        seq: &[u8],
        anchor_clause_flags: Option<&[bool]>,
        s_rev: usize,
    ) -> (Vec<Vec<Vec<f32>>>, Vec<Vec<Buf>>, Vec<f32>) {
        let slices = [seq];
        let tb = TreeBatch::from_sequences(&slices);
        let tdev = TreeBatchDev::upload(&tb);
        let nm = tb.total_macros;
        let d3 = self.spec.d3;
        let w_blk = self.hp.w_blk.clamp(1, BI_MAX_W_BLK);

        let (c_left, _) = self.tier1.forward_left(&tb, &tdev, false);
        let (w_left, _) = self.tier2.forward_left(&c_left, &tb, &tdev, false);
        let (e_true, _) = self.tier3.encoder.forward(&w_left, &tb, &tdev, false);
        let e_true_v = e_true.to_vec();
        let z_bos_sph = gopa_ffi::sphere2_norm_fwd(&self.tier3.z_bos_raw.w, self.tier3.n_blocks_q);
        let zb_v = z_bos_sph.to_vec();

        let layout = BlockCanvasLayout::from_tree_batch(&tb, w_blk);
        let mu_sph = self.tier3.mask_anchors.mu_spherical().to_vec();

        let mut running_banks: Option<Vec<Buf>> = None;
        let mut f_prev_tail = zb_v.clone();

        let mut all_blk_histories = Vec::with_capacity(layout.blks_per_seq);
        let mut all_blk_past_snaps = Vec::with_capacity(layout.blks_per_seq);
        let mut refined_flat = vec![0.0f32; nm * d3];

        for g in 0..layout.blks_per_seq {
            let vlen = layout.blk_valid_len[g] as usize;
            let m_start = g * w_blk;

            // Build single-block layout & commit/snapshot past bank M_{<M_g} -> M_{<M_{g+1}}
            let mut blk_e_canvas = vec![0.0f32; w_blk * d3];
            for j in 0..vlen {
                let m = m_start + j;
                blk_e_canvas[j * d3..(j + 1) * d3].copy_from_slice(&e_true_v[m * d3..(m + 1) * d3]);
            }
            let single_layout = BlockCanvasLayout {
                bsz: 1,
                w_blk,
                blks_per_seq: 1,
                n_blks_tot: 1,
                blk_valid_len: vec![vlen as i32],
                blk_valid_dev: G02RawDev::from_i32(&[vlen as i32]),
                flat_to_canvas_slot: (0..vlen).collect(),
            };
            let (past_snaps_g, next_banks_g) = self.tier3.build_readonly_past_banks(
                &Buf::from_slice(&blk_e_canvas),
                &single_layout,
                running_banks.as_deref(),
                true,
            );

            // Build initial draft Z^{(0)}_{B_g} (clamped on `anchor_clause_flags`, `\mu_j` elsewhere)
            let mut z0 = vec![0.0f32; w_blk * d3];
            let mut pinned = vec![false; w_blk];
            for j in 0..w_blk {
                if j < vlen {
                    let is_anc = anchor_clause_flags
                        .and_then(|fl| fl.get(m_start + j).copied())
                        .unwrap_or(false);
                    if is_anc {
                        z0[j * d3..(j + 1) * d3]
                            .copy_from_slice(&blk_e_canvas[j * d3..(j + 1) * d3]);
                        pinned[j] = true;
                    } else {
                        z0[j * d3..(j + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
                    }
                } else {
                    z0[j * d3..(j + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
                    pinned[j] = true;
                }
            }

            let f_init_buf = Buf::from_slice(&f_prev_tail);
            let (hist_g, _conf_g, _) = self.revise_single_block_canvas(
                &z0,
                &pinned,
                &past_snaps_g,
                &f_init_buf,
                vlen,
                w_blk,
                s_rev,
                false,
            );
            let z_star = hist_g.last().unwrap();
            for j in 0..vlen {
                refined_flat[(m_start + j) * d3..(m_start + j + 1) * d3]
                    .copy_from_slice(&z_star[j * d3..(j + 1) * d3]);
            }

            if vlen > 0 {
                f_prev_tail.copy_from_slice(&blk_e_canvas[(vlen - 1) * d3..vlen * d3]);
            }
            all_blk_histories.push(hist_g);
            all_blk_past_snaps.push(past_snaps_g);
            running_banks = Some(next_banks_g);
        }

        let z_ref_buf = Buf::from_slice(&refined_flat);
        let z_prev_buf = shift_right_per_seq(&z_ref_buf, &z_bos_sph, &tb.seq_macro_offs, d3);
        let cpart = ClauseBottleneckPartition::build(&tb, 0.0, None);
        let (u_word_d1, _) = self.tier2_forward_clause_reset(
            &w_left,
            &z_prev_buf,
            &z_ref_buf,
            &tb,
            &tdev,
            layout.blks_per_seq,
            w_blk,
            false,
        );
        let logp = self
            .tier1_forward_logprobs256_clause_reset(&c_left, &u_word_d1, &tb, &tdev, &cpart)
            .to_vec();

        (all_blk_histories, all_blk_past_snaps, logp)
    }

    /// Algorithm 1 (`Bi-UICE Confidence-Guided Bidirectional Block Generation`):
    ///   1. Encodes prompt into committed past blocks (`O(1)` Read-Only Past Bank `\mathcal{M}_{<M_g}`).
    ///   2. Optionally pins trailing/infilling suffix anchor clauses `m \in \mathcal{A}` at the end of the active block!
    ///   3. Runs `S_rev` bidirectional sweeps with confidence-guided slot locking (`future <-> past`).
    ///   4. Elasticaly renders each clause `j = 0 .. n_gen_clauses - 1` into variable-length (`1..32+ B`)
    ///      100% RFC-3629 valid UTF-8 via `Tier2Right -> Tier1Right` (`Utf8Dfa` Nibble Peeler),
    ///      propagating the 3-byte `prefix3` seam across clauses and appending pinned anchor bytes verbatim.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_block_bidirectional_utf8(
        &self,
        prompt: &[u8],
        suffix_anchor_clauses: &[&[u8]], // optional trailing constraints clamped at end of block!
        n_free_clauses: usize, // number of preceding/free clauses in active block to revise & render
        s_rev: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> (Vec<u8>, Vec<usize>, usize) {
        let mut rng = Rng::new(seed);
        let d3 = self.spec.d3;
        let w_blk = self.hp.w_blk.clamp(4, BI_MAX_W_BLK);
        let total_blk_clauses = (n_free_clauses + suffix_anchor_clauses.len()).clamp(1, w_blk);
        let free_cnt = total_blk_clauses.saturating_sub(suffix_anchor_clauses.len());

        let base_prompt: Vec<u8> = if prompt.is_empty() {
            vec![b' ']
        } else {
            prompt.to_vec()
        };

        // 1. Encode prompt clauses & commit into Read-Only Past Shared Bank M_{<M_g}
        let tb_p = TreeBatch::from_sequences(&[base_prompt.as_slice()]);
        let tdev_p = TreeBatchDev::upload(&tb_p);
        let (cp, _) = self.tier1.forward_left(&tb_p, &tdev_p, false);
        let (wp, _) = self.tier2.forward_left(&cp, &tb_p, &tdev_p, false);
        let (ep, _) = self.tier3.encoder.forward(&wp, &tb_p, &tdev_p, false);
        let ep_v = ep.to_vec();
        let z_bos_sph =
            gopa_ffi::sphere2_norm_fwd(&self.tier3.z_bos_raw.w, self.tier3.n_blocks_q).to_vec();

        let lay_p = BlockCanvasLayout::from_tree_batch(&tb_p, w_blk);
        let ep_canvas = Buf::from_slice(&lay_p.pack_flat_to_canvas(&ep_v, d3));
        let (_, past_committed_banks) = self
            .tier3
            .build_readonly_past_banks(&ep_canvas, &lay_p, None, true);
        let f_init_vec = if tb_p.total_macros > 0 {
            ep_v[(tb_p.total_macros - 1) * d3..tb_p.total_macros * d3].to_vec()
        } else {
            z_bos_sph.clone()
        };
        let f_init_buf = Buf::from_slice(&f_init_vec);

        // 2. Initialize Active Block Canvas Z^{(0)} (`mu_j` on free slots, `E_cl(anchor)` on trailing anchors)
        let mu_sph = self.tier3.mask_anchors.mu_spherical().to_vec();
        let mut z0 = vec![0.0f32; w_blk * d3];
        let mut pinned = vec![false; w_blk];
        for j in 0..w_blk {
            z0[j * d3..(j + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
            if j >= total_blk_clauses {
                pinned[j] = true;
            }
        }
        for (a_idx, &anc_bytes) in suffix_anchor_clauses.iter().enumerate() {
            let slot_j = free_cnt + a_idx;
            if slot_j < total_blk_clauses && !anc_bytes.is_empty() {
                let tb_a = TreeBatch::from_sequences(&[anc_bytes]);
                let tdev_a = TreeBatchDev::upload(&tb_a);
                let (ca, _) = self.tier1.forward_left(&tb_a, &tdev_a, false);
                let (wa, _) = self.tier2.forward_left(&ca, &tb_a, &tdev_a, false);
                let (ea, _) = self.tier3.encoder.forward(&wa, &tb_a, &tdev_a, false);
                let ea_v = ea.to_vec();
                // Pin using final/pooled clause fiber of the anchor snippet
                let last_m = tb_a.total_macros - 1;
                z0[slot_j * d3..(slot_j + 1) * d3]
                    .copy_from_slice(&ea_v[last_m * d3..(last_m + 1) * d3]);
                pinned[slot_j] = true;
            }
        }

        // 3. Bidirectional Revision & Confidence-Guided Locking (s = 1 .. s_rev)
        let use_lock = s_rev > 1 && suffix_anchor_clauses.is_empty();
        let (hist, _final_conf, sweeps_used) = self.revise_single_block_canvas(
            &z0,
            &pinned,
            &past_committed_banks,
            &f_init_buf,
            total_blk_clauses,
            w_blk,
            s_rev,
            use_lock,
        );
        let z_star = hist.last().unwrap();

        // 4. Elastic Variable-Length Top-Down Burst Rendering (`1..32+ B` per clause, 100% RFC-3629 UTF-8!)
        let mut out_bytes = base_prompt;
        let mut clause_byte_lengths = Vec::with_capacity(total_blk_clauses);
        let mut z_prev_clause = f_init_vec;

        for j in 0..free_cnt {
            let z_cur_clause = &z_star[j * d3..(j + 1) * d3];
            let clause_start_len = out_bytes.len();
            let mut st_clause = StreamCutterState::new();
            let max_clause_bytes = 36usize;

            for step_b in 0..max_clause_bytes {
                // Keep a compact tail context for Tier-2 U-MES-KV + seamless 3-byte UTF-8 prefix3
                let mut ctx_start = out_bytes.len().saturating_sub(256);
                while ctx_start < out_bytes.len() && (out_bytes[ctx_start] & 0xC0) == 0x80 {
                    ctx_start += 1;
                }
                let mut query = Vec::with_capacity(out_bytes.len() - ctx_start + 1);
                query.extend_from_slice(&out_bytes[ctx_start..]);
                query.push(0u8);

                let tb_q = TreeBatch::from_sequences(&[query.as_slice()]);
                let tdev_q = TreeBatchDev::upload(&tb_q);
                let nm_q = tb_q.total_macros;
                let lay_q = BlockCanvasLayout::from_tree_batch(&tb_q, w_blk);
                let cpart_q = ClauseBottleneckPartition::build(&tb_q, 0.0, None);

                let (cq, _) = self.tier1.forward_left(&tb_q, &tdev_q, false);
                let (wq, _) = self.tier2.forward_left(&cq, &tb_q, &tdev_q, false);
                let (eq, _) = self.tier3.encoder.forward(&wq, &tb_q, &tdev_q, false);

                let mut z_cur_all = eq.to_vec();
                let mut z_prev_all = shift_right_per_seq(
                    &eq,
                    &Buf::from_slice(&z_bos_sph),
                    &tb_q.seq_macro_offs,
                    d3,
                )
                .to_vec();

                // Inject bidirectionally revised pair (\tilde{z}_{m-1}^{(S*)}, \tilde{z}_m^{(S*)}) at active tail clause!
                z_cur_all[(nm_q - 1) * d3..nm_q * d3].copy_from_slice(z_cur_clause);
                z_prev_all[(nm_q - 1) * d3..nm_q * d3].copy_from_slice(&z_prev_clause);

                let (uw_d1, _) = self.tier2_forward_clause_reset(
                    &wq,
                    &Buf::from_slice(&z_prev_all),
                    &Buf::from_slice(&z_cur_all),
                    &tb_q,
                    &tdev_q,
                    lay_q.blks_per_seq,
                    w_blk,
                    false,
                );
                let lp_all = self
                    .tier1_forward_logprobs256_clause_reset(&cq, &uw_d1, &tb_q, &tdev_q, &cpart_q)
                    .to_vec();
                let lp = &lp_all[(query.len() - 1) * 256..query.len() * 256];

                let next_b =
                    sample_valid_utf8_byte(lp, st_clause.dfa_state, temperature, top_p, &mut rng);
                let bnd = st_clause.push_byte(next_b);
                out_bytes.push(next_b);

                // Elastic self-synchronizing clause end (at clean UTF-8 codepoint boundary `dfa_state == 0`!)
                if bnd.macro_completed && st_clause.dfa_state == 0 {
                    break;
                }
                if step_b + 4 >= max_clause_bytes && st_clause.dfa_state == 0 {
                    break;
                }
            }

            // Finish any open multi-byte UTF-8 codepoint before closing clause j
            while st_clause.dfa_state != 0 {
                let mut ctx_start = out_bytes.len().saturating_sub(128);
                while ctx_start < out_bytes.len() && (out_bytes[ctx_start] & 0xC0) == 0x80 {
                    ctx_start += 1;
                }
                let mut query = out_bytes[ctx_start..].to_vec();
                query.push(0u8);
                let tb_q = TreeBatch::from_sequences(&[query.as_slice()]);
                let tdev_q = TreeBatchDev::upload(&tb_q);
                let nm_q = tb_q.total_macros;
                let lay_q = BlockCanvasLayout::from_tree_batch(&tb_q, w_blk);
                let cpart_q = ClauseBottleneckPartition::build(&tb_q, 0.0, None);
                let (cq, _) = self.tier1.forward_left(&tb_q, &tdev_q, false);
                let (wq, _) = self.tier2.forward_left(&cq, &tb_q, &tdev_q, false);
                let (eq, _) = self.tier3.encoder.forward(&wq, &tb_q, &tdev_q, false);
                let mut z_cur_all = eq.to_vec();
                let mut z_prev_all = shift_right_per_seq(
                    &eq,
                    &Buf::from_slice(&z_bos_sph),
                    &tb_q.seq_macro_offs,
                    d3,
                )
                .to_vec();
                z_cur_all[(nm_q - 1) * d3..nm_q * d3].copy_from_slice(z_cur_clause);
                z_prev_all[(nm_q - 1) * d3..nm_q * d3].copy_from_slice(&z_prev_clause);
                let (uw_d1, _) = self.tier2_forward_clause_reset(
                    &wq,
                    &Buf::from_slice(&z_prev_all),
                    &Buf::from_slice(&z_cur_all),
                    &tb_q,
                    &tdev_q,
                    lay_q.blks_per_seq,
                    w_blk,
                    false,
                );
                let lp_all = self
                    .tier1_forward_logprobs256_clause_reset(&cq, &uw_d1, &tb_q, &tdev_q, &cpart_q)
                    .to_vec();
                let lp = &lp_all[(query.len() - 1) * 256..query.len() * 256];
                let next_b =
                    sample_valid_utf8_byte(lp, st_clause.dfa_state, temperature, top_p, &mut rng);
                st_clause.push_byte(next_b);
                out_bytes.push(next_b);
            }

            clause_byte_lengths.push(out_bytes.len() - clause_start_len);
            z_prev_clause.copy_from_slice(z_cur_clause);
        }

        // Append any pinned trailing anchor clauses verbatim (maintaining 100% valid UTF-8)
        for &anc_bytes in suffix_anchor_clauses {
            if std::str::from_utf8(anc_bytes).is_ok() {
                out_bytes.extend_from_slice(anc_bytes);
                clause_byte_lengths.push(anc_bytes.len());
            }
        }

        // Final safety check on global UTF-8 DFA state
        let mut dfa_chk = 0u8;
        for &b in &out_bytes {
            dfa_chk = UTF8_DFA.step(dfa_chk, b);
        }
        debug_assert_eq!(dfa_chk, 0);

        (out_bytes, clause_byte_lengths, sweeps_used)
    }

    pub fn save_checkpoint(&self, path: &Path, step: usize) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("biuice.tmp");
        {
            let f = File::create(&tmp)?;
            let mut w = BufWriter::new(f);
            w.write_all(BI_UICE_CKPT_MAGIC)?;
            w.write_all(&BI_UICE_CKPT_VERSION.to_le_bytes())?;
            let pname = self.spec.name.as_bytes();
            w.write_all(&(pname.len() as u32).to_le_bytes())?;
            w.write_all(pname)?;
            w.write_all(&(self.hp.w_blk as u32).to_le_bytes())?;
            w.write_all(&(self.hp.k_hyp as u32).to_le_bytes())?;
            w.write_all(&(step as u64).to_le_bytes())?;

            let params = self.collect_params();
            w.write_all(&(params.len() as u64).to_le_bytes())?;
            for p in params {
                write_f32s(&mut w, &p.w.to_vec())?;
                write_f32s(&mut w, &p.m.to_vec())?;
                write_f32s(&mut w, &p.v.to_vec())?;
            }
            w.flush()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_checkpoint(path: &Path) -> std::io::Result<(Self, usize)> {
        let f = File::open(path)?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != BI_UICE_CKPT_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid Bi-UICE checkpoint magic",
            ));
        }
        let ver = read_u32(&mut r)?;
        if ver != BI_UICE_CKPT_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Unsupported Bi-UICE checkpoint version",
            ));
        }
        let nlen = read_u32(&mut r)? as usize;
        let mut nbuf = vec![0u8; nlen];
        r.read_exact(&mut nbuf)?;
        let preset_name = String::from_utf8_lossy(&nbuf).into_owned();
        let w_blk = read_u32(&mut r)? as usize;
        let k_hyp = read_u32(&mut r)? as usize;
        let step = read_u64(&mut r)? as usize;

        let spec = resolve_preset(&preset_name);
        let mut hp = BiUiceHyperParams::default();
        hp.w_blk = w_blk;
        hp.k_hyp = k_hyp;
        let mut model = Self::new(spec, hp, 42);

        let n_tensors = read_u64(&mut r)? as usize;
        let mut params = model.collect_params_mut();
        if n_tensors != params.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Bi-UICE tensor count mismatch",
            ));
        }
        for p in &mut params {
            p.w = Buf::from_slice(&read_f32s(&mut r)?);
            p.m = Buf::from_slice(&read_f32s(&mut r)?);
            p.v = Buf::from_slice(&read_f32s(&mut r)?);
        }
        Ok((model, step))
    }
}

struct Tier1ClauseAuxTape {
    c_prev: Buf,
    c_prev_n: Buf,
    c_clause_max: usize,
    right_tapes: Vec<LocalSwaTape>,
    b_in: Buf,
    b_norm: Buf,
    b_up_pre: Buf,
    b_up_act: Buf,
    b_post: Buf,
}

/// Fused `RC-Muon + AdamW` clipped optimizer step across all `BiUiceModel` parameters (`0 B` extra 2D VRAM).
pub fn step_biuice_rc_muon_adamw(
    model: &mut BiUiceModel,
    step: usize,
    lr: f32,
    wd: f32,
    max_grad_norm: f32,
) -> f32 {
    #[cfg(feature = "cuda")]
    {
        let gamma_ptr = model.tier3.op_head.gamma.w.as_ptr();
        let w_pi_ptr = model.tier3.op_head.w_pi.w.as_ptr();
        let eta_ptr = model.tier3.eta_step.w.as_ptr();
        let muon_lr = (lr * 6.0).min(0.025);

        let mut params = model.collect_params_mut();
        let main_ptrs: Vec<*const f32> = params.iter().map(|p| p.g.as_ptr()).collect();
        let main_lens: Vec<i32> = params.iter().map(|p| p.g.len() as i32).collect();
        let norm_sq_dev = backend::multi_grad_norm2_ptrs(&main_ptrs, &main_lens, &[], &[]);
        let (grad_norm, _) = backend::read_grad_norm2(1.0);

        let mut muon_groups: BTreeMap<
            (usize, usize),
            (Vec<*mut f32>, Vec<*const f32>, Vec<*mut f32>, Vec<*mut f32>),
        > = BTreeMap::new();
        let mut adam_descs: Vec<backend::CudaAdamWDesc> = Vec::new();

        for p in params.iter_mut() {
            if p.use_rc_muon {
                let entry = muon_groups
                    .entry((p.rows, p.cols))
                    .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
                entry.0.push(p.w.as_mut_ptr());
                entry.1.push(p.g.as_ptr());
                entry.2.push(p.m.as_mut_ptr());
                entry.3.push(p.v.as_mut_ptr());
            } else {
                let p_ptr = p.w.as_ptr();
                let p_lr = if p_ptr == gamma_ptr || p_ptr == w_pi_ptr || p_ptr == eta_ptr {
                    muon_lr
                } else {
                    lr
                };
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut p.w,
                    &p.g,
                    &mut p.m,
                    &mut p.v,
                    p_lr,
                    wd * p.wd_mult,
                    0,
                ));
            }
        }

        for ((rows, cols), (p_ptrs, g_ptrs, m_ptrs, v_ptrs)) in &muon_groups {
            backend::rc_muon_step_batched_clipped_ex(
                p_ptrs,
                g_ptrs,
                m_ptrs,
                v_ptrs,
                *rows,
                *cols,
                muon_lr,
                muon_lr,
                wd,
                1.0,
                norm_sq_dev,
                1.0,
                max_grad_norm,
                false,
                false,
            );
        }

        if !adam_descs.is_empty() {
            backend::multi_adamw_clipped(
                &adam_descs,
                norm_sq_dev,
                0.90,
                0.95,
                1e-8,
                step,
                1.0,
                max_grad_norm,
                0.0,
                1.0,
            );
        }
        grad_norm
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (model, step, lr, wd, max_grad_norm);
        0.0
    }
}

fn write_f32s<W: Write>(w: &mut W, xs: &[f32]) -> std::io::Result<()> {
    w.write_all(&(xs.len() as u64).to_le_bytes())?;
    for &x in xs {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32s<R: Read>(r: &mut R) -> std::io::Result<Vec<f32>> {
    let n = read_u64(r)? as usize;
    let mut out = Vec::with_capacity(n);
    let mut b = [0u8; 4];
    for _ in 0..n {
        r.read_exact(&mut b)?;
        out.push(f32::from_le_bytes(b));
    }
    Ok(out)
}
