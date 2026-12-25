//! `Galois-03` Axis 3 — Native 3-Clock Zero-Backprop Continuum Plasticity (`src/next/galois_03/zbt_cms.rs`, ZBT v0.2).
//!
//! Unifies `GOPA` and `ZBT v0.2` into a single self-supervised predictive-coding loop with **0 backward pass**
//! through network layers and **`M = 0, V = 0`** optimizer state at test time:
//!   - **Clock-0 (`tau_0 = 1`)**: `ByteWing` Delayed 128-slot `U-MES-KV` + `WordTrunk` 4-Expert Shared Bank.
//!   - **Clock-1 (`tau_1 = C` words)**: Orthonormal low-rank fast deltas `Delta W^fast = A B^T`
//!     accelerated via Exact `C x C` Factored Low-Rank `NS5(beta=3.4445)`:
//!     * `layers[0]` (`fl_lat [d3, d3]` in `null(P_d3^T)`): Spherical fiber residual adapter on `z_pred`
//!       driven by GOPA's single-forward operator error `(z_pred_eff - e_true)`.
//!     * `layers[1]` (`fl_ctx [d_byte, d3]` in `null(P_d3^T)`): Word-to-Byte context readout adapter on
//!       `w_to_byte_ctx` driven by zero-sync GPU residual-stream feedback alignment `\sum_{b \in w} ds_head[b]`.
//!     * `layers[2]` (`fl_nibble [272, d_byte]` in `null(P_d2^T)`): Direct 2-level UTF-8 Nibble-DFA output
//!       head adapter `[Delta W_hi (16); Delta W_lo (256)]` with **Active-Support Negative-Class Row Masking**
//!       so unobserved UTF-8 script bands suffer zero softmax pushdown.
//!   - **Clock-2 (`tau_2 = K_cons` chunks)**: **Subspace-Split Spherical Geodesic Sleep Consolidation** into
//!     long-term base weights (`||W_base||_F == ||W_0||_F` AND `W_base P_d3 == W_0 P_d3` to `< 1e-5`),
//!     gated by `pi_prov in {0, 1}`.

use std::io;
use std::path::Path;

use crate::backend::{self, Buf};

use super::super::galois_02::blocks::{
    clone_buf, pad_ragged_sequences, shift_right_per_seq, unpad_ragged_sequences,
};
use super::super::galois_02::byte_wing::ByteWing;
use super::super::galois_02::cutter::TreeBatch;
use super::super::galois_02::ffi::{self as g02_ffi, TreeBatchDev};
use super::super::galois_02::spec::{
    engram_hd_for_dbyte, ENGRAM_SLOTS, MAX_B_PER_WORD, UMES_TOTAL_DIM,
};
use super::super::gopa::ffi as gopa_ffi;
use super::super::zbt::fast_delta::{Clock1Bank, FastDeltaLayer};
use super::super::zbt::ffi as zbt_ffi;
use super::super::zbt::prot_subspace::{CovarianceAccumulator, ProtectedSubspace};
use super::super::zbt::provenance::{ProvenanceGate, ProvenanceMask, ProvenanceMode, VerifierHook};
use super::super::zbt::sleep_merge::SleepConsolidator;
use super::spec::Galois03Config;

pub const ZBT_NIBBLE_ROWS: usize = 16 + 256;

#[derive(Clone, Copy, Debug, Default)]
pub struct ZbtStepReport {
    pub gamma_latent: f32,
    pub gamma_ctx: f32,
    pub gamma_nibble: f32,
    pub mean_surprise: f32,
    pub plastic_words: usize,
    pub sleep_merged: bool,
}

/// Evaluates `ByteWing`'s pre-head feature stream `s_byte [nb, d_byte]` in pure forward mode (`0` tapes)
/// without modifying `src/next/galois_02/`.
pub fn eval_byte_wing_s_byte_forward(
    bw: &ByteWing,
    x_byte_left: &Buf,
    w_left: &Buf,
    z_word_d2: &Buf,
    z_byte_slot_d2: &Buf,
    tb: &TreeBatch,
    tdev: &TreeBatchDev,
) -> Buf {
    let db = bw.d_byte;
    let hd_eng = engram_hd_for_dbyte(db);
    let cat_eng = 4 * hd_eng;
    let nb = tb.total_bytes;
    let nw = tb.total_words;

    let w_umes_n = backend::rmsnorm(w_left, &bw.norm_umes_w.w, nw, db, 1e-6);
    let (k_write, v_write, beta_raw) = if backend::is_fast_gemm() && nw > 0 && (db % 8 == 0) {
        let mut kw = Buf::uninit(nw * UMES_TOTAL_DIM);
        let mut vw = Buf::uninit(nw * UMES_TOTAL_DIM);
        let mut br = Buf::uninit(nw * 4);
        backend::multi_linear_fwd_bf16(
            &w_umes_n,
            &[
                (&bw.w_umes_k.w, UMES_TOTAL_DIM),
                (&bw.w_umes_v.w, UMES_TOTAL_DIM),
                (&bw.w_umes_beta.w, 4),
            ],
            &mut [
                (&mut kw, UMES_TOTAL_DIM),
                (&mut vw, UMES_TOTAL_DIM),
                (&mut br, 4),
            ],
            nw,
            db,
        );
        (kw, vw, br)
    } else {
        let kw = backend::linear(&w_umes_n, &bw.w_umes_k.w, nw, db, UMES_TOTAL_DIM);
        let vw = backend::linear(&w_umes_n, &bw.w_umes_v.w, nw, db, UMES_TOTAL_DIM);
        let br = backend::linear(&w_umes_n, &bw.w_umes_beta.w, nw, db, 4);
        (kw, vw, br)
    };

    let w_prev_raw = shift_right_per_seq(w_left, &bw.w_bos.w, &tb.seq_word_offs, db);
    let w_prev = backend::rmsnorm(&w_prev_raw, &bw.norm_prev_word.w, nw, db, 1e-6);
    let w_prev_proj = backend::linear(&w_prev, &bw.w_prev_word.w, nw, db, db);

    let q_src = backend::axpy(z_word_d2, &w_prev_proj, 1.0);
    let q_n = backend::rmsnorm(&q_src, &bw.norm_umes_q.w, nw, db, 1e-6);
    let q_read = backend::linear(&q_n, &bw.w_umes_q.w, nw, db, UMES_TOTAL_DIM);
    let (y_copy, _, _, _) = g02_ffi::delayed_umes_fwd(
        &q_read,
        &k_write,
        &v_write,
        &beta_raw,
        &bw.umes_proto.w,
        &bw.umes_init_k.w,
        &bw.umes_init_v.w,
        false,
        tdev,
        tb.batch_size,
        nw,
        tb.total_macros,
        false,
    );
    let copy_proj = backend::linear(&y_copy, &bw.w_umes_out.w, nw, UMES_TOTAL_DIM, db);
    let u_word_ctx = backend::axpy(&q_src, &copy_proj, 1.0);

    let x_prev = shift_right_per_seq(x_byte_left, &bw.byte_bos.w, &tb.seq_byte_offs, db);
    let p_sum = g02_ffi::prefix3_embed_fwd(
        &bw.prefix_emb0.w,
        &bw.prefix_emb1.w,
        &bw.prefix_emb2.w,
        &tdev.byte_prev012_u16,
        nb,
        db,
    );
    let ec = g02_ffi::engram4_embed_fwd(
        &bw.engram0.w,
        &bw.engram1.w,
        &bw.engram2.w,
        &bw.engram3.w,
        &tdev.targets_u8,
        &tdev.seq_byte_offs,
        tb.batch_size,
        nb,
        ENGRAM_SLOTS,
        hd_eng,
    );
    let eng_proj = backend::linear(&ec, &bw.w_engram_proj.w, nb, cat_eng, db);
    let local_unmasked = backend::axpy(&backend::axpy(&x_prev, &p_sum, 1.0), &eng_proj, 1.0);
    let b_local = backend::axpy(&local_unmasked, z_byte_slot_d2, 1.0);
    let dec_in_flat = g02_ffi::parent_bcast_add_fwd(
        &u_word_ctx,
        &bw.byte_word_slot_emb.w,
        &b_local,
        &tdev.byte_to_word,
        &tdev.byte_word_slot,
        nb,
        MAX_B_PER_WORD,
        db,
    );

    let (mut r_pad, b_max) = pad_ragged_sequences(&dec_in_flat, &tb.seq_byte_offs, db);
    for blk in &bw.right_blocks {
        let (next_r, _) = blk.forward(&r_pad, tb.batch_size, b_max, false);
        r_pad = next_r;
    }
    let dec_out = unpad_ragged_sequences(&r_pad, &tb.seq_byte_offs, b_max, db);
    backend::rmsnorm(&dec_out, &bw.norm_head.w, nb, db, 1e-6)
}

/// Native 3-Clock Zero-BP Continuum Plasticity module embedded inside `Galois03Model`.
pub struct Galois03ZbtContinuum {
    pub enabled: bool,
    pub lat_active: bool,
    pub nib_active: bool,
    pub d_byte: usize,
    pub d3: usize,
    pub r_prot: usize,
    pub r_fast: usize,
    pub r_prot_d2: usize,
    pub r_fast_d2: usize,

    /// Protected general-language principal basis `P_d3 [d3, r_prot]` (`P_d3^T P_d3 = I`).
    pub prot_d3: ProtectedSubspace,
    /// Protected general-language byte-head principal basis `P_d2 [d_byte, r_prot_d2]` (`P_d2^T P_d2 = I`).
    pub prot_d2: ProtectedSubspace,
    /// Clock-1 Bank:
    ///   - `layers[0]`: Spherical operator fiber residual adapter `Delta W_lat [d3, d3]` on `z_pred` in `null(P_d3^T)`
    ///   - `layers[1]`: Word-to-Byte context adapter `Delta W_ctx [d_byte, d3]` on `w_to_byte_ctx` in `null(P_d3^T)`
    ///   - `layers[2]`: Nibble-DFA output head adapter `Delta W_nib [272, d_byte]` on `[W_hi; W_lo]` in `null(P_d2^T)`
    pub clock1: Clock1Bank,
    /// Clock-2 Subspace-Split Spherical Geodesic Sleep Consolidator locking BOTH `||w_to_byte_ctx||_F == ||W_0||_F`
    /// AND `w_to_byte_ctx * P_d3 == W_0 * P_d3`.
    pub sleep_ctx: SleepConsolidator,
    pub provenance: ProvenanceGate,

    pub eta_fast: f32,
    pub eta_slow: f32,
    pub lambda_dec: f32,
    pub tau_s: f32,
    pub beta_margin: f32,
    pub gamma_min: f32,
    pub s_bar_lat: f32,
    pub s_bar_ctx: f32,
    pub s_bar_nib: f32,
    pub chunk_tick: usize,
    sleep_prot_dirty: bool,

    // Pre-allocated steady-state GPU workspaces (`+0 B` runtime growth for Gate G3-5!)
    ws_gamma: Buf,
    ws_e_ctx: Buf,
    ws_g_lat: Buf,
    ws_u_lat: Buf,
    ws_g_ctx: Buf,
    ws_u_ctx: Buf,
    ws_g_nib: Buf,
    ws_u_nib: Buf,
    ws_dw_hi: Buf,
    ws_dw_lo: Buf,
}

impl Galois03ZbtContinuum {
    pub fn new(cfg: &Galois03Config, w_to_byte_ctx_base: &Buf, seed: u64) -> Self {
        let d_byte = cfg.base.d2;
        let d3 = cfg.base.d3;
        let r_prot = cfg.r_prot.min(d3 / 2);
        let r_fast = cfg.r_fast.min(d3 - r_prot).max(2);
        let r_prot_d2 = (cfg.r_prot / 2).max(4).min(d_byte / 2);
        let r_fast_d2 = cfg.r_fast.min(d_byte - r_prot_d2).max(2);

        zbt_ffi::prewarm_workspace(
            ZBT_NIBBLE_ROWS.max(d3).max(d_byte),
            d3.max(d_byte),
            r_fast.max(r_prot).max(r_fast_d2).max(r_prot_d2).max(256),
        );

        let prot_d3 =
            ProtectedSubspace::random_orthonormal(d3, r_prot, seed ^ 0x517C_C1B7_2722_0A95);
        let prot_d2 =
            ProtectedSubspace::random_orthonormal(d_byte, r_prot_d2, seed ^ 0xC6BC_2796_92B5_C323);
        let fl_lat =
            FastDeltaLayer::new(d3, d3, r_fast, Some(&prot_d3), seed ^ 0x9E37_79B9_7F4A_7C15);
        let fl_ctx = FastDeltaLayer::new(
            d_byte,
            d3,
            r_fast,
            Some(&prot_d3),
            seed ^ 0xD1B5_4A32_D192_ED03,
        );
        let fl_nib = FastDeltaLayer::new(
            ZBT_NIBBLE_ROWS,
            d_byte,
            r_fast_d2,
            Some(&prot_d2),
            seed ^ 0x94D0_49BB_1331_11EB,
        );
        let mut sleep_ctx = SleepConsolidator::new(
            &[w_to_byte_ctx_base],
            cfg.k_cons_chunks,
            (r_fast / 2).max(1),
        );
        sleep_ctx.bind_layer_protected_subspace(
            0,
            w_to_byte_ctx_base,
            Some(&prot_d3),
            d_byte,
            d3,
            r_fast,
            false,
        );

        Self {
            enabled: true,
            lat_active: false,
            nib_active: false,
            d_byte,
            d3,
            r_prot,
            r_fast,
            r_prot_d2,
            r_fast_d2,
            prot_d3,
            prot_d2,
            clock1: Clock1Bank {
                layers: vec![fl_lat, fl_ctx, fl_nib],
            },
            sleep_ctx,
            provenance: ProvenanceGate::new(),
            eta_fast: cfg.eta_fast,
            eta_slow: cfg.eta_slow,
            lambda_dec: cfg.lambda_dec,
            tau_s: cfg.tau_s,
            beta_margin: cfg.beta_margin,
            gamma_min: cfg.gamma_min,
            s_bar_lat: 1.50,
            s_bar_ctx: 1.00,
            s_bar_nib: 3.50,
            chunk_tick: 0,
            sleep_prot_dirty: false,
            ws_gamma: Buf::zeros(512),
            ws_e_ctx: Buf::zeros(512 * d_byte),
            ws_g_lat: Buf::zeros(d3 * d3),
            ws_u_lat: Buf::zeros(d3 * d3),
            ws_g_ctx: Buf::zeros(d_byte * d3),
            ws_u_ctx: Buf::zeros(d_byte * d3),
            ws_g_nib: Buf::zeros(ZBT_NIBBLE_ROWS * d_byte),
            ws_u_nib: Buf::zeros(ZBT_NIBBLE_ROWS * d_byte),
            ws_dw_hi: Buf::zeros(16 * d_byte),
            ws_dw_lo: Buf::zeros(256 * d_byte),
        }
    }

    /// Re-snapshots `||w_ctx_base||_F` and `M_{||,0} = w_ctx_base * P_d3` into pre-allocated `sleep_ctx`
    /// buffers (`+0 B` allocation) after pretraining or protected-subspace calibration.
    pub fn rebind_sleep_base(&mut self, w_ctx_base: &Buf) {
        self.sleep_ctx.bind_layer_protected_subspace(
            0,
            w_ctx_base,
            Some(&self.prot_d3),
            self.d_byte,
            self.d3,
            self.r_fast,
            false,
        );
        self.sleep_prot_dirty = false;
    }

    /// Extracts general-language protected subspaces `P_d3 [d3, r_prot]` and `P_d2 [d_byte, r_prot_d2]`
    /// from empirical `(h_norm, s_byte)` activations and resets Clock-1 right factors into `null(P^T)`.
    pub fn calibrate_from_activations_dual(
        &mut self,
        h_batches: &[Buf],
        s_byte_batches: &[Buf],
        seed: u64,
    ) {
        if self.r_prot > 0 && !h_batches.is_empty() {
            let mut acc = CovarianceAccumulator::new(self.d3);
            for h in h_batches {
                let n_words = h.len() / self.d3;
                if n_words > 0 {
                    acc.observe_activations(h, n_words);
                }
            }
            if acc.total_tokens > 0 {
                self.prot_d3 = acc.finalize_subspace(self.r_prot, 24, seed);
                self.sleep_prot_dirty = true;
            }
        }
        if self.r_prot_d2 > 0 && !s_byte_batches.is_empty() {
            let mut acc2 = CovarianceAccumulator::new(self.d_byte);
            for sb in s_byte_batches {
                let nb = sb.len() / self.d_byte;
                if nb > 0 {
                    acc2.observe_activations(sb, nb);
                }
            }
            if acc2.total_tokens > 0 {
                self.prot_d2 =
                    acc2.finalize_subspace(self.r_prot_d2, 24, seed ^ 0x7F4A_7C15_9E37_79B9);
            }
        }
        self.reset_session_delta();
    }

    pub fn calibrate_from_activations(&mut self, h_batches: &[Buf], seed: u64) {
        self.calibrate_from_activations_dual(h_batches, &[], seed);
    }

    /// Resets Clock-1 session delta `Delta W^fast -> 0` instantaneously without touching `W^base`.
    pub fn reset_session_delta(&mut self) {
        self.clock1.layers[0].reset_zero(Some(&self.prot_d3));
        self.clock1.layers[1].reset_zero(Some(&self.prot_d3));
        self.clock1.layers[2].reset_zero(Some(&self.prot_d2));
        self.lat_active = false;
        self.nib_active = false;
    }

    pub fn save_delta_snapshot(&self, path: &Path) -> io::Result<()> {
        self.clock1.save_snapshot(path)
    }

    pub fn load_delta_snapshot(&mut self, path: &Path) -> io::Result<()> {
        self.clock1.load_snapshot(path)?;
        self.lat_active = zbt_ffi::frob_norm_f64(&self.clock1.layers[0].a_left) > 1e-12;
        self.nib_active = zbt_ffi::frob_norm_f64(&self.clock1.layers[2].a_left) > 1e-12;
        Ok(())
    }

    /// Applies Clock-1 spherical operator residual adapter onto `z_pred`:
    /// `z_pred_eff = sphere2(z_pred + (h_norm * B_lat) * A_lat^T) in (S^3_2)^B`.
    /// When `!lat_active` (step 0 / after reset) or `!enabled`, returns `z_pred` bit-identically.
    pub fn apply_latent_delta_to_zpred(&self, z_pred: &Buf, h_norm: &Buf, n_words: usize) -> Buf {
        if !self.enabled || !self.lat_active || n_words == 0 {
            return clone_buf(z_pred);
        }
        let fl = &self.clock1.layers[0];
        let mut hb = Buf::zeros(n_words * fl.r_fast);
        let mut delta = Buf::zeros(n_words * self.d3);
        zbt_ffi::gemm_into(
            false,
            false,
            n_words,
            fl.r_fast,
            self.d3,
            1.0,
            h_norm,
            &fl.b_right,
            0.0,
            &mut hb,
        );
        zbt_ffi::gemm_into(
            false, true, n_words, self.d3, fl.r_fast, 1.0, &hb, &fl.a_left, 0.0, &mut delta,
        );
        let z_raw = backend::axpy(z_pred, &delta, 1.0);
        gopa_ffi::sphere2_norm_fwd(&z_raw, n_words * (self.d3 / 4))
    }

    /// Applies Clock-1 + Clock-2 effective `w_to_byte_ctx` linear readout:
    /// `z_word_d2 = h_plan * W_ctx^T + (h_plan * B_ctx) * A_ctx^T`.
    pub fn forward_effective_word_ctx(
        &self,
        h_plan: &Buf,
        w_ctx_base: &Buf,
        n_words: usize,
    ) -> Buf {
        if !self.enabled {
            return backend::linear(h_plan, w_ctx_base, n_words, self.d3, self.d_byte);
        }
        let fl = &self.clock1.layers[1];
        let mut y = Buf::zeros(n_words * self.d_byte);
        zbt_ffi::effective_linear_fwd_into(
            h_plan,
            w_ctx_base,
            Some(&fl.a_left),
            Some(&fl.b_right),
            &mut y,
            n_words,
            self.d_byte,
            self.d3,
            fl.r_fast,
            false,
        );
        y
    }

    /// Materializes effective Nibble-DFA head weights `(w_hi_eff [16, d_byte], w_lo_eff [256, d_byte])`
    /// including Clock-1 `fl_nibble` in `null(P_d2^T)`.
    pub fn effective_nibble_head_weights(&self, w_hi_base: &Buf, w_lo_base: &Buf) -> (Buf, Buf) {
        if !self.enabled || !self.nib_active {
            return (clone_buf(w_hi_base), clone_buf(w_lo_base));
        }
        let dw_nib = self.clock1.layers[2].materialize_dense();
        let hi_len = 16 * self.d_byte;
        let lo_len = 256 * self.d_byte;
        let mut dw_hi = Buf::uninit(hi_len);
        let mut dw_lo = Buf::uninit(lo_len);
        dw_hi.copy_range_from(0, &dw_nib, 0, hi_len);
        dw_lo.copy_range_from(0, &dw_nib, hi_len, lo_len);
        (
            backend::axpy(w_hi_base, &dw_hi, 1.0),
            backend::axpy(w_lo_base, &dw_lo, 1.0),
        )
    }

    /// Evaluates exact causal BPB through `ByteWing` including active Clock-1 `fl_nibble` head delta.
    pub fn eval_right_bpb_with_head(
        &self,
        bw: &ByteWing,
        x_byte_left: &Buf,
        w_left: &Buf,
        z_word_d2: &Buf,
        z_byte_slot_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> f64 {
        let s_byte = eval_byte_wing_s_byte_forward(
            bw,
            x_byte_left,
            w_left,
            z_word_d2,
            z_byte_slot_d2,
            tb,
            tdev,
        );
        let (w_hi_eff, w_lo_eff) = self.effective_nibble_head_weights(&bw.w_hi.w, &bw.w_lo.w);
        let inv_n = 1.0f32 / (tb.total_bytes.max(1) as f32);
        let (total_nll, _) = g02_ffi::nibble_dfa_ce_fwd_bwd(
            &s_byte,
            &tdev.targets_u8,
            &tdev.dfa_states_u8,
            &w_hi_eff,
            &w_lo_eff,
            bw.dfa_penalty,
            inv_n,
            None,
            tb.total_bytes,
            bw.d_byte,
        );
        total_nll / ((tb.total_bytes.max(1) as f64) * std::f64::consts::LN_2)
    }

    /// Evaluates 256-way conditional byte log-probabilities `[nb, 256]` including Clock-1 `fl_nibble`.
    pub fn eval_right_logprobs256_with_head(
        &self,
        bw: &ByteWing,
        x_byte_left: &Buf,
        w_left: &Buf,
        z_word_d2: &Buf,
        z_byte_slot_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        let s_byte = eval_byte_wing_s_byte_forward(
            bw,
            x_byte_left,
            w_left,
            z_word_d2,
            z_byte_slot_d2,
            tb,
            tdev,
        );
        let (w_hi_eff, w_lo_eff) = self.effective_nibble_head_weights(&bw.w_hi.w, &bw.w_lo.w);
        g02_ffi::nibble_dfa_logprobs256(
            &s_byte,
            &tdev.dfa_states_u8,
            &w_hi_eff,
            &w_lo_eff,
            bw.dfa_penalty,
            tb.total_bytes,
            bw.d_byte,
        )
    }

    /// Executes 100% Zero-Backprop (`M=0, V=0`) ZBT v0.2 3-Clock Nullspace-NS5 weight update from a single
    /// forward pass using GOPA's spherical operator prediction residual `(z_pred - e_true)`,
    /// zero-sync GPU residual-stream feedback alignment `e_ctx`, and active-support masked local Nibble-DFA
    /// softmax residual on `s_byte`:
    ///   - Strictly no-op (`0x00000000` diff) when `prov` has all `pi_prov == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_zero_bp_from_gopa(
        &mut self,
        bw: &ByteWing,
        x_byte_left: &Buf,
        w_left: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        h_norm_in: &Buf,
        h_plan_in: &Buf,
        z_pred: &Buf,
        e_true: &Buf,
        z_word_pred_d2: &Buf,
        z_byte_slot_d2: &Buf,
        s_word_surprise: &Buf,
        word_prov: &ProvenanceMask,
        w_ctx_base: &mut Buf,
        allow_sleep_merge: bool,
    ) -> ZbtStepReport {
        if !self.enabled || !word_prov.any_plastic() {
            return ZbtStepReport::default();
        }
        let nw = s_word_surprise.len();
        let nb = tb.total_bytes;
        if nw == 0 || nb == 0 {
            return ZbtStepReport::default();
        }
        if self.sleep_prot_dirty {
            self.rebind_sleep_base(w_ctx_base);
        }
        if self.ws_gamma.len() < nw {
            self.ws_gamma = Buf::zeros(nw.next_power_of_two().max(512));
        }
        if self.ws_e_ctx.len() < nw * self.d_byte {
            self.ws_e_ctx = Buf::zeros(nw.next_power_of_two().max(512) * self.d_byte);
        }

        // 1. Latent GOPA operator error `e_lat = z_pred_eff - e_true` `[nw, d3]` in `null(P_d3^T)`
        let e_lat = backend::axpy(z_pred, e_true, -1.0);
        let (gamma_lat, s_mean, cnt) =
            if self.clock1.layers[0].can_use_factored(nw, Some(&self.prot_d3)) {
                let (did_upd, gl, sm, pc) = self.clock1.layers[0].step_clock1_factored(
                    s_word_surprise,
                    Some(word_prov.as_bytes()),
                    &e_lat,
                    h_norm_in,
                    Some(&self.prot_d3),
                    &mut self.ws_gamma,
                    nw,
                    self.s_bar_lat,
                    self.beta_margin,
                    self.tau_s,
                    self.gamma_min,
                    0.35 * self.eta_fast,
                    self.lambda_dec,
                );
                if did_upd {
                    self.lat_active = true;
                }
                (gl, sm, pc)
            } else {
                let (gl, sm, pc) = zbt_ffi::surprise_outer_grad_into(
                    s_word_surprise,
                    Some(word_prov.as_bytes()),
                    &e_lat,
                    h_norm_in,
                    &mut self.ws_gamma,
                    &mut self.ws_g_lat,
                    nw,
                    self.d3,
                    self.d3,
                    self.s_bar_lat,
                    self.beta_margin,
                    self.tau_s,
                );
                if gl > self.gamma_min {
                    zbt_ffi::nullspace_ns5_into(
                        &self.ws_g_lat,
                        Some(&self.prot_d3.p_basis),
                        &mut self.ws_u_lat,
                        self.d3,
                        self.d3,
                        self.prot_d3.r_prot,
                    );
                    self.clock1.layers[0].step_clock1(
                        &self.ws_u_lat,
                        Some(&self.prot_d3),
                        gl,
                        0.35 * self.eta_fast,
                        self.lambda_dec,
                    );
                    self.lat_active = true;
                }
                (gl, sm, pc)
            };
        if cnt > 0 {
            self.s_bar_lat = 0.96 * self.s_bar_lat + 0.04 * s_mean;
        }

        // 2. Single-Forward Local Nibble-DFA Softmax Residual on `s_byte [nb, d_byte]` (`0` layer backprop!)
        let s_byte = eval_byte_wing_s_byte_forward(
            bw,
            x_byte_left,
            w_left,
            z_word_pred_d2,
            z_byte_slot_d2,
            tb,
            tdev,
        );
        let (w_hi_eff, w_lo_eff) = self.effective_nibble_head_weights(&bw.w_hi.w, &bw.w_lo.w);
        self.ws_dw_hi.zero_fill();
        self.ws_dw_lo.zero_fill();
        let inv_nb = 1.0f32 / (nb as f32);
        let (total_nll, ds_opt) = g02_ffi::nibble_dfa_ce_fwd_bwd(
            &s_byte,
            &tdev.targets_u8,
            &tdev.dfa_states_u8,
            &w_hi_eff,
            &w_lo_eff,
            bw.dfa_penalty,
            inv_nb,
            Some((&mut self.ws_dw_hi, &mut self.ws_dw_lo)),
            nb,
            self.d_byte,
        );
        let ds_byte = ds_opt.expect("ds_byte local head residual");

        let tau_eff = self.tau_s.max(1e-4);
        let s_nib = (total_nll / (nb as f64)) as f32;
        let prov_frac = (cnt as f32) / (nw.max(1) as f32);
        let z_gate = (s_nib - self.s_bar_nib - self.beta_margin) / tau_eff;
        let mut gamma_nib = prov_frac / (1.0 + (-z_gate.clamp(-20.0, 20.0)).exp());
        if self.s_bar_nib > 0.05 {
            let z_out = (s_nib - self.s_bar_nib) / tau_eff;
            if z_out > 6.5 {
                let dz = (z_out - 6.5).min(12.0);
                gamma_nib *= (-0.15 * dz * dz).exp();
            }
        }
        if cnt > 0 {
            let s_nib_win = s_nib.clamp(
                (self.s_bar_nib - 4.5 * tau_eff).max(0.0),
                self.s_bar_nib + 4.5 * tau_eff,
            );
            self.s_bar_nib = 0.96 * self.s_bar_nib + 0.04 * s_nib_win;
        }
        if gamma_nib > self.gamma_min {
            let hi_len = 16 * self.d_byte;
            let lo_len = 256 * self.d_byte;
            self.ws_g_nib.copy_range_from(0, &self.ws_dw_hi, 0, hi_len);
            self.ws_g_nib
                .copy_range_from(hi_len, &self.ws_dw_lo, 0, lo_len);
            // ZBT v0.2 Active-Support Nibble-DFA Negative-Class Row Masking & Zero-Sum Active-Band Centering!
            zbt_ffi::mask_active_nibble_rows_inplace(
                &tdev.targets_u8,
                &tb.flat_bytes,
                nb,
                self.d_byte,
                &mut self.ws_g_nib,
            );
            zbt_ffi::nullspace_ns5_into(
                &self.ws_g_nib,
                Some(&self.prot_d2.p_basis),
                &mut self.ws_u_nib,
                ZBT_NIBBLE_ROWS,
                self.d_byte,
                self.prot_d2.r_prot,
            );
            self.clock1.layers[2].step_clock1(
                &self.ws_u_nib,
                Some(&self.prot_d2),
                gamma_nib,
                self.eta_fast,
                self.lambda_dec,
            );
            self.nib_active = true;
        }

        // 3. Zero-Sync GPU Byte-to-Word Residual Reduction `e_ctx [nw, d_byte]` (`+0 B` alloc, `0` host copies!)
        zbt_ffi::reduce_bytes_to_words_into(
            &ds_byte,
            &tdev.byte_to_word,
            &tdev.byte_word_slot,
            &tb.byte_to_word,
            &tb.byte_word_slot,
            nb,
            nw,
            MAX_B_PER_WORD,
            self.d_byte,
            nb as f32,
            &mut self.ws_e_ctx,
        );

        let (gamma_ctx, s_ctx_mean, cnt2) =
            if self.clock1.layers[1].can_use_factored(nw, Some(&self.prot_d3)) {
                let (_, gc, scm, pc2) = self.clock1.layers[1].step_clock1_factored(
                    s_word_surprise,
                    Some(word_prov.as_bytes()),
                    &self.ws_e_ctx,
                    h_plan_in,
                    Some(&self.prot_d3),
                    &mut self.ws_gamma,
                    nw,
                    self.s_bar_ctx,
                    self.beta_margin,
                    self.tau_s,
                    self.gamma_min,
                    0.35 * self.eta_fast,
                    self.lambda_dec,
                );
                (gc, scm, pc2)
            } else {
                let (gc, scm, pc2) = zbt_ffi::surprise_outer_grad_into(
                    s_word_surprise,
                    Some(word_prov.as_bytes()),
                    &self.ws_e_ctx,
                    h_plan_in,
                    &mut self.ws_gamma,
                    &mut self.ws_g_ctx,
                    nw,
                    self.d_byte,
                    self.d3,
                    self.s_bar_ctx,
                    self.beta_margin,
                    self.tau_s,
                );
                if gc > self.gamma_min {
                    zbt_ffi::nullspace_ns5_into(
                        &self.ws_g_ctx,
                        Some(&self.prot_d3.p_basis),
                        &mut self.ws_u_ctx,
                        self.d_byte,
                        self.d3,
                        self.prot_d3.r_prot,
                    );
                    self.clock1.layers[1].step_clock1(
                        &self.ws_u_ctx,
                        Some(&self.prot_d3),
                        gc,
                        0.35 * self.eta_fast,
                        self.lambda_dec,
                    );
                }
                (gc, scm, pc2)
            };
        if cnt2 > 0 {
            self.s_bar_ctx = 0.96 * self.s_bar_ctx + 0.04 * s_ctx_mean;
        }

        // 4. Clock-2 Subspace-Split Spherical Geodesic Sleep Consolidation
        //    (`||W_ctx^base||_F == ||W_0||_F` AND `W_ctx^base * P_d3 == W_0 * P_d3`)
        self.chunk_tick += 1;
        let mut sleep_merged = false;
        if allow_sleep_merge && self.chunk_tick % self.sleep_ctx.k_cons_chunks == 0 {
            self.sleep_ctx.consolidate_layer_split(
                0,
                w_ctx_base,
                &mut self.clock1.layers[1],
                Some(&self.prot_d3),
                self.eta_slow,
                false,
            );
            sleep_merged = true;
        }

        ZbtStepReport {
            gamma_latent: gamma_lat,
            gamma_ctx,
            gamma_nibble: gamma_nib,
            mean_surprise: s_mean,
            plastic_words: cnt,
            sleep_merged,
        }
    }

    /// Audits `||W_ctx^base * P_d3 - W_ctx^(0) * P_d3||_F` (`Gate G3-5`: `< 1e-5` zero protected cosine shrinkage!).
    pub fn protected_base_projection_drift_frob(&self, w_ctx_base: &Buf) -> f64 {
        self.sleep_ctx.protected_projection_drift_frob(
            0,
            w_ctx_base,
            &self.prot_d3,
            self.d_byte,
            self.d3,
            false,
        )
    }

    /// Maximum mechanical leak `max_l ||Delta W_l^fast * P_l||_F` across all Clock-1 layers (`Gate G3-5`: `< 1e-6`).
    pub fn max_protected_leak_frob(&self) -> f64 {
        let mut mx = 0.0f64;
        for (idx, fl) in self.clock1.layers.iter().enumerate() {
            let dw = fl.materialize_dense();
            let lk = if idx < 2 {
                self.prot_d3.right_projection_leak_frob(&dw, fl.d_out)
            } else {
                self.prot_d2.right_projection_leak_frob(&dw, fl.d_out)
            };
            if lk > mx {
                mx = lk;
            }
        }
        mx
    }

    /// Verifies candidate bytes with `verifier` (`rustc` / structural) and returns a
    /// word-level `ProvenanceMask(1)` ONLY if accepted (`Mini-RSI` zero-BP online commit hook).
    pub fn verify_candidate_words<V: VerifierHook>(
        &mut self,
        candidate_bytes: &[u8],
        n_words: usize,
        verifier: &V,
    ) -> ProvenanceMask {
        if self
            .provenance
            .verify_for_commit(candidate_bytes, verifier)
            .is_some()
        {
            ProvenanceMask::uniform(n_words, ProvenanceMode::CommitVerified)
        } else {
            ProvenanceMask::uniform(n_words, ProvenanceMode::GenerateUnverified)
        }
    }
}
