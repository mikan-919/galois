//! Unified `Galois-02` Model (`3-Tier Self-Sync UICE-Net x Shared-Bank Looped 4-Expert MES-MoE`),
//! End-to-End Forward/Backward, Autoregressive UTF-8 Generation, and Atomic Binary Checkpointing.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::byte_wing::{ByteLeftTape, ByteRightTape, ByteWing};
use super::cutter::TreeBatch;
use super::ffi::{self, TreeBatchDev};
use super::spec::{G02Param, Galois02Spec, ParamBreakdown};
use super::tier3_trunk::{TrunkTelemetry, WordTrunk, WordTrunkTape};

pub const G02_CKPT_MAGIC: &[u8; 8] = b"GAL02CK1";
pub const G02_CKPT_VERSION: u32 = 5;
pub const G02_CKPT_VERSION_MOE: u32 = 6;

#[derive(Clone, Debug)]
pub struct CheckpointMeta {
    pub preset_name: String,
    pub step: usize,
    pub active_loops: usize,
    pub dataset_cursor: u64,
    pub rng_state: u64,
    pub best_val_bpb: f64,
    pub wsd_phase: String, // "warmup", "stable", or "decay"
    pub decay_start_step: usize,
    pub total_steps: usize,
    pub base_lr: f32,
    pub total_bytes_seen: u64,
}

impl Default for CheckpointMeta {
    fn default() -> Self {
        Self {
            preset_name: "gate-48m".to_string(),
            step: 0,
            active_loops: 1,
            dataset_cursor: 0,
            rng_state: 20261218,
            best_val_bpb: 99.0,
            wsd_phase: "warmup".to_string(),
            decay_start_step: 0,
            total_steps: 1000,
            base_lr: 1.5e-3,
            total_bytes_seen: 0,
        }
    }
}

pub struct Galois02Model {
    pub spec: Galois02Spec,
    pub byte_wing: ByteWing,
    pub tier3: WordTrunk,
}

pub struct Galois02StepStats {
    pub bpb: f64,
    pub avg_b_per_char: f64,
    pub avg_b_per_word: f64,
    pub avg_b_per_macro: f64,
    pub trunk: TrunkTelemetry,
}

#[allow(dead_code)]
struct FullModelTape {
    bw_l: ByteLeftTape,
    t3: WordTrunkTape,
    bw_r: ByteRightTape,
}

impl Galois02Model {
    pub fn new(spec: Galois02Spec, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let byte_wing = ByteWing::new(&spec, &mut rng);
        let tier3 = WordTrunk::new(&spec, &mut rng);
        Self {
            spec,
            byte_wing,
            tier3,
        }
    }

    pub fn collect_params(&self) -> Vec<&G02Param> {
        let mut out = Vec::new();
        self.byte_wing.collect_params(&mut out);
        self.tier3.collect_params(&mut out);
        out
    }

    pub fn collect_params_mut(&mut self) -> Vec<&mut G02Param> {
        let mut out = Vec::new();
        self.byte_wing.collect_params_mut(&mut out);
        self.tier3.collect_params_mut(&mut out);
        out
    }

    pub fn exact_unique_params(&self) -> usize {
        self.collect_params().iter().map(|p| p.w.len()).sum()
    }

    pub fn breakdown(&self, r_loops: usize) -> ParamBreakdown {
        self.spec.breakdown(r_loops)
    }

    pub fn zero_grad(&mut self) {
        self.zero_grad_selective(true);
    }

    pub fn zero_grad_selective(&mut self, zero_routed_experts: bool) {
        self.zero_grad_selective_ex(zero_routed_experts, true);
    }

    /// Zeros all Backbone gradients, optionally preserving in-place accumulated Routed Top-2 MoE
    /// expert gradients (`p.use_rc_muon && p.muon_chunks > 1`) and/or MoE device load counters
    /// across `K_exp` Backbone steps in Zero-Sync Multi-Rate Data-Clock `RC-Muon`.
    pub fn zero_grad_selective_ex(&mut self, zero_routed_experts: bool, reset_moe_load: bool) {
        let mut params = self.collect_params_mut();
        let mut grads: Vec<&mut Buf> = params
            .iter_mut()
            .filter(|p| zero_routed_experts || !(p.use_rc_muon && p.muon_chunks > 1))
            .map(|p| &mut p.g)
            .collect();
        backend::multi_zero_grad(&mut grads);
        if reset_moe_load
            && self
                .tier3
                .core_blocks
                .first()
                .map(|b| b.topk_moe_ffn.is_some())
                .unwrap_or(false)
        {
            super::ffi::moe_zero_load();
        }
    }

    pub fn reset_optimizer_moments(&mut self) {
        for p in self.collect_params_mut() {
            let nm = p.m.len();
            let nv = p.v.len();
            p.m = Buf::zeros(nm);
            p.v = Buf::zeros(nv);
        }
    }

    /// Runs a 2-Tier forward pass with custom per-byte loss/gradient weights (`scale_fn`),
    /// executing full analytical GPU backward when `compute_grad == true`.
    pub fn forward_custom_batch<F>(
        &mut self,
        seqs: &[&[u8]],
        r_loops: usize,
        drop_seed: u64,
        p_local_drop: f32,
        compute_grad: bool,
        scale_fn: F,
    ) -> (TreeBatch, Vec<f64>)
    where
        F: FnOnce(&TreeBatch, &[f64]) -> Vec<f32>,
    {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);

        let (x_byte_left, w_left, bw_l_opt) = self.byte_wing.forward_left(&tb, &tdev, compute_grad);
        let (z_word_d2, z_byte_slot_d2, t3_opt, _) =
            self.tier3
                .forward(&w_left, &tb, &tdev, r_loops, compute_grad, false);
        let tb_ref = &tb;
        let (nll_bytes, bw_r_opt) = self.byte_wing.forward_right_custom_loss(
            &x_byte_left,
            &w_left,
            &z_word_d2,
            &z_byte_slot_d2,
            &tb,
            &tdev,
            drop_seed,
            p_local_drop,
            compute_grad,
            |nlls| scale_fn(tb_ref, nlls),
        );

        if compute_grad {
            let bw_l = bw_l_opt.expect("bw_l tape");
            let mut t3 = t3_opt.expect("t3 tape");
            let bw_r = bw_r_opt.expect("bw_r tape");
            let (dz_word_d2, dz_byte_slot_d2, dw_left_from_r, dx_byte_left_skip) = self
                .byte_wing
                .backward_right(&bw_l.w_left, &bw_r, &tb, &tdev);
            drop(bw_r);
            let dw_left_from_t3 = self.tier3.backward(
                &dz_word_d2,
                &dz_byte_slot_d2,
                &bw_l.w_left,
                &mut t3,
                &tb,
                &tdev,
            );
            drop(t3);
            let dw_left_total = backend::axpy(&dw_left_from_r, &dw_left_from_t3, 1.0);
            self.byte_wing
                .backward_left(&dw_left_total, &dx_byte_left_skip, &bw_l, &tb, &tdev);
        }
        (tb, nll_bytes)
    }

    /// Computes normalized 256-way conditional byte log-probabilities at the LAST byte position of each sequence in `seqs`.
    pub fn forward_last_logprobs256_batch(
        &self,
        seqs: &[&[u8]],
        r_loops: usize,
    ) -> Vec<[f32; 256]> {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let (z_word_d2, z_byte_slot_d2, _, _) = self
            .tier3
            .forward(&w_left, &tb, &tdev, r_loops, false, false);
        let lp_all = self
            .byte_wing
            .forward_right_logprobs256(
                &x_byte_left,
                &w_left,
                &z_word_d2,
                &z_byte_slot_d2,
                &tb,
                &tdev,
            )
            .to_vec();
        let mut out = Vec::with_capacity(seqs.len());
        for i in 0..seqs.len() {
            let last_idx = (tb.seq_byte_offs[i + 1] as usize).saturating_sub(1);
            let mut arr = [0.0f32; 256];
            arr.copy_from_slice(&lp_all[last_idx * 256..(last_idx + 1) * 256]);
            out.push(arr);
        }
        out
    }

    /// Runs a complete 2-Tier Plan-A forward + analytical backward pass (`1.0 B/step ByteWing` x `~4.20 B/word Looped WordTrunk`).
    pub fn forward_backward_batch(
        &mut self,
        seqs: &[&[u8]],
        r_loops: usize,
        collect_telemetry: bool,
    ) -> Galois02StepStats {
        self.forward_backward_batch_with_drop(seqs, r_loops, collect_telemetry, 0, 0.0)
    }

    /// Forward + analytical backward pass with optional word-synchronized Local-Byte Dropout (`p_local_drop`)
    /// so cross-word prediction gradients route cleanly into `WordTrunk` and `Delayed 128-slot U-MES-KV`.
    pub fn forward_backward_batch_with_drop(
        &mut self,
        seqs: &[&[u8]],
        r_loops: usize,
        collect_telemetry: bool,
        drop_seed: u64,
        p_local_drop: f32,
    ) -> Galois02StepStats {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);

        let (x_byte_left, w_left, bw_l_opt) = self.byte_wing.forward_left(&tb, &tdev, true);
        let (z_word_d2, z_byte_slot_d2, t3_opt, mut trunk_telem) =
            self.tier3
                .forward(&w_left, &tb, &tdev, r_loops, true, collect_telemetry);
        let (_deferred_bpb, bw_r_opt) = self.byte_wing.forward_right_loss_ex(
            &x_byte_left,
            &w_left,
            &z_word_d2,
            &z_byte_slot_d2,
            &tb,
            &tdev,
            drop_seed,
            p_local_drop,
            true,
            true,
        );

        let bw_l = bw_l_opt.expect("bw_l tape");
        let mut t3 = t3_opt.expect("t3 tape");
        let bw_r = bw_r_opt.expect("bw_r tape");

        let (dz_word_d2, dz_byte_slot_d2, dw_left_from_r, dx_byte_left_skip) = self
            .byte_wing
            .backward_right(&bw_l.w_left, &bw_r, &tb, &tdev);
        drop(bw_r);
        let dw_left_from_t3 = self.tier3.backward(
            &dz_word_d2,
            &dz_byte_slot_d2,
            &bw_l.w_left,
            &mut t3,
            &tb,
            &tdev,
        );
        drop(t3);
        let dw_left_total = backend::axpy(&dw_left_from_r, &dw_left_from_t3, 1.0);
        self.byte_wing
            .backward_left(&dw_left_total, &dx_byte_left_skip, &bw_l, &tb, &tdev);

        let total_nll = ffi::read_last_nll();
        let bpb = total_nll / ((tb.total_bytes.max(1) as f64) * std::f64::consts::LN_2);
        let (mean_util, per_blk_util) = ffi::read_expert_util_blocks(self.tier3.core_blocks.len());
        trunk_telem.expert_util = mean_util;
        trunk_telem.per_blk_expert_util = per_blk_util;

        Galois02StepStats {
            bpb,
            avg_b_per_char: 1.0,
            avg_b_per_word: tb.avg_bytes_per_word(),
            avg_b_per_macro: tb.avg_bytes_per_word(),
            trunk: trunk_telem,
        }
    }

    /// Evaluates exact mean BPB (`bits per UTF-8 byte`) at specified loop depth `r_loops` without gradient allocation.
    pub fn eval_bpb_batch(&mut self, seqs: &[&[u8]], r_loops: usize) -> Galois02StepStats {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);

        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let (z_word_d2, z_byte_slot_d2, _, trunk_telem) = self
            .tier3
            .forward(&w_left, &tb, &tdev, r_loops, false, true);
        let (bpb, _) = self.byte_wing.forward_right_loss(
            &x_byte_left,
            &w_left,
            &z_word_d2,
            &z_byte_slot_d2,
            &tb,
            &tdev,
            false,
        );

        Galois02StepStats {
            bpb,
            avg_b_per_char: 1.0,
            avg_b_per_word: tb.avg_bytes_per_word(),
            avg_b_per_macro: tb.avg_bytes_per_word(),
            trunk: trunk_telem,
        }
    }

    /// Runs 6-way pathway contribution ablation on the 2-Tier Plan-A architecture (`1.0 B/step ByteWing` x `~4.20 B/word WordTrunk`).
    pub fn diagnose_pathways(&mut self, seqs: &[&[u8]], r_loops: usize) {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);

        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let (z_r1_w, z_r1_b, _, _) = self.tier3.forward(&w_left, &tb, &tdev, 1, false, false);
        let (z_word_d2, z_byte_slot_d2, _, telem) = self
            .tier3
            .forward(&w_left, &tb, &tdev, r_loops, false, true);

        let (bpb_full, _) = self.byte_wing.forward_right_loss(
            &x_byte_left,
            &w_left,
            &z_word_d2,
            &z_byte_slot_d2,
            &tb,
            &tdev,
            false,
        );
        let (bpb_r1, _) = self.byte_wing.forward_right_loss(
            &x_byte_left,
            &w_left,
            &z_r1_w,
            &z_r1_b,
            &tb,
            &tdev,
            false,
        );

        let zero_zw = Buf::zeros(z_word_d2.len());
        let zero_zb = Buf::zeros(z_byte_slot_d2.len());
        let (bpb_no_trunk, _) = self.byte_wing.forward_right_loss(
            &x_byte_left,
            &w_left,
            &zero_zw,
            &zero_zb,
            &tb,
            &tdev,
            false,
        );

        let (bpb_no_bslot, _) = self.byte_wing.forward_right_loss(
            &x_byte_left,
            &w_left,
            &z_word_d2,
            &zero_zb,
            &tb,
            &tdev,
            false,
        );

        let zero_w = Buf::zeros(w_left.len());
        let (bpb_no_umes_wprev, _) = self.byte_wing.forward_right_loss(
            &x_byte_left,
            &zero_w,
            &z_word_d2,
            &z_byte_slot_d2,
            &tb,
            &tdev,
            false,
        );

        let zero_xl = Buf::zeros(x_byte_left.len());
        let (bpb_no_xl, _) = self.byte_wing.forward_right_loss(
            &zero_xl,
            &w_left,
            &z_word_d2,
            &z_byte_slot_d2,
            &tb,
            &tdev,
            false,
        );

        let (bpb_no_engram, _) = self.byte_wing.forward_right_loss_ex(
            &x_byte_left,
            &w_left,
            &z_word_d2,
            &z_byte_slot_d2,
            &tb,
            &tdev,
            0,
            0.0,
            false,
            false,
        );

        let (bpb_local_byte_only, _) = self.byte_wing.forward_right_loss(
            &x_byte_left,
            &zero_w,
            &zero_zw,
            &zero_zb,
            &tb,
            &tdev,
            false,
        );

        println!("=========================================================================================");
        println!(
            "  [Galois-02 Plan-A 2-Tier Pathway Audit] preset={} | ByteWing=1.00 B/step (d_byte={}) | WordTrunk={:.2} B/word (d3={})",
            self.spec.name,
            self.spec.d2,
            tb.avg_bytes_per_word(),
            self.spec.d3
        );
        println!(
            "  Full 2-Tier Model (R={})             : {:.5} BPB  (R=1: {:.5} BPB, Δ(R1->R{}) = {:+.5} BPB)",
            r_loops,
            bpb_full,
            bpb_r1,
            r_loops,
            bpb_full - bpb_r1
        );
        println!(
            "  Ablate WordTrunk All (`z_trunk = 0`): {:.5} BPB  (WordTrunk Total ΔBPB     = {:+.5})",
            bpb_no_trunk,
            bpb_no_trunk - bpb_full
        );
        println!(
            "  Ablate Byte-Slot Unpacker (`z_b=0`) : {:.5} BPB  (Byte-Slot Unpacker ΔBPB  = {:+.5})",
            bpb_no_bslot,
            bpb_no_bslot - bpb_full
        );
        println!(
            "  Ablate U-MES-KV + w_prev (`w_l=0`)  : {:.5} BPB  (U-MES-KV + w_prev ΔBPB   = {:+.5})",
            bpb_no_umes_wprev,
            bpb_no_umes_wprev - bpb_full
        );
        println!(
            "  Ablate Engram4 (N=2,3,4,6)          : {:.5} BPB  (Causal Engram4 ΔBPB      = {:+.5})",
            bpb_no_engram,
            bpb_no_engram - bpb_full
        );
        println!(
            "  Ablate Byte-Left 1B Skip (`x_l=0`)  : {:.5} BPB  (Byte-Left 1B Skip ΔBPB   = {:+.5})",
            bpb_no_xl,
            bpb_no_xl - bpb_full
        );
        println!(
            "  Byte-Right SWA(6) + Local Byte Only : {:.5} BPB  | Mean 4-Expert=[{:.1}%,{:.1}%,{:.1}%,{:.1}%]",
            bpb_local_byte_only,
            telem.expert_util[0] * 100.0,
            telem.expert_util[1] * 100.0,
            telem.expert_util[2] * 100.0,
            telem.expert_util[3] * 100.0,
        );
        for (ell, bu) in telem.per_blk_expert_util.iter().enumerate() {
            println!(
                "    CoreBlk[{ell}] 4-Expert               : [{:5.1}%, {:5.1}%, {:5.1}%, {:5.1}%]",
                bu[0] * 100.0,
                bu[1] * 100.0,
                bu[2] * 100.0,
                bu[3] * 100.0,
            );
        }
        println!("=========================================================================================");
    }

    /// Computes normalized 256-way conditional byte log-probabilities `[L, 256]` for sequence `seq`.
    pub fn forward_logprobs256(&self, seq: &[u8], r_loops: usize) -> Vec<f32> {
        let slices = [seq];
        let tb = TreeBatch::from_sequences(&slices);
        let tdev = TreeBatchDev::upload(&tb);

        let (x_byte_left, w_left, _) = self.byte_wing.forward_left(&tb, &tdev, false);
        let (z_word_d2, z_byte_slot_d2, _, _) = self
            .tier3
            .forward(&w_left, &tb, &tdev, r_loops, false, false);
        self.byte_wing
            .forward_right_logprobs256(
                &x_byte_left,
                &w_left,
                &z_word_d2,
                &z_byte_slot_d2,
                &tb,
                &tdev,
            )
            .to_vec()
    }
    /// Autoregressively generates `max_new_bytes` valid UTF-8 bytes from `prompt`, closing any open multi-byte codepoint cleanly.
    pub fn generate_utf8(
        &self,
        prompt: &[u8],
        max_new_bytes: usize,
        r_loops: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
    ) -> Vec<u8> {
        let mut rng = Rng::new(seed);
        let mut buf: Vec<u8> = if prompt.is_empty() {
            vec![b' ']
        } else {
            prompt.to_vec()
        };
        let max_ctx_bytes = 512usize;

        let mut added = 0usize;
        while added < max_new_bytes {
            // Keep UTF-8 codepoint-aligned context window
            let mut start = buf.len().saturating_sub(max_ctx_bytes);
            while start < buf.len() && (buf[start] & 0xC0) == 0x80 {
                start += 1;
            }
            let mut query = Vec::with_capacity(buf.len() - start + 1);
            query.extend_from_slice(&buf[start..]);
            query.push(0u8); // placeholder byte at position `last`; s_byte[last] depends strictly on `< last`!

            let lp_all = self.forward_logprobs256(&query, r_loops);
            let last_off = (query.len() - 1) * 256;
            let lp = &lp_all[last_off..last_off + 256];

            // Compute current RFC-3629 UTF-8 DFA state after `buf[start..]` so output is 100% valid UTF-8!
            let mut dfa_st = 0u8;
            for &b in &buf[start..] {
                dfa_st = super::cutter::UTF8_DFA.step(dfa_st, b);
            }

            let next_b = sample_next_utf8_byte(lp, dfa_st, temperature, top_p, &mut rng);
            buf.push(next_b);
            added += 1;
        }

        // Finish any in-progress multi-byte UTF-8 codepoint (`<= 3` extra continuation bytes)
        for _ in 0..3 {
            let mut dfa_st = 0u8;
            for &b in &buf {
                dfa_st = super::cutter::UTF8_DFA.step(dfa_st, b);
            }
            if dfa_st == 0 {
                break;
            }
            let mut start = buf.len().saturating_sub(max_ctx_bytes);
            while start < buf.len() && (buf[start] & 0xC0) == 0x80 {
                start += 1;
            }
            let mut query = buf[start..].to_vec();
            query.push(0u8);
            let lp_all = self.forward_logprobs256(&query, r_loops);
            let lp = &lp_all[(query.len() - 1) * 256..query.len() * 256];
            let next_b = sample_next_utf8_byte(lp, dfa_st, temperature, top_p, &mut rng);
            buf.push(next_b);
        }
        buf
    }

    /// Atomically saves full resumable training state (`weights + RC-Muon/AdamW moments + WSD/cursor/RNG`) via `.tmp` rename.
    /// Writes v5 for Dense models (100% backward-compatible) and v6 when `CoarseTopKMoEFFN` is active (including `router_bias`).
    pub fn save_checkpoint(&self, path: &Path, meta: &CheckpointMeta) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let moe_dims: Option<(u32, u32, u32)> = self
            .tier3
            .core_blocks
            .first()
            .and_then(|b| b.topk_moe_ffn.as_ref())
            .map(|m| (m.n_routed as u32, m.f_shared as u32, m.f_exp as u32));
        let ckpt_ver = if moe_dims.is_some() {
            G02_CKPT_VERSION_MOE
        } else {
            G02_CKPT_VERSION
        };

        let tmp_path = path.with_extension("galois02.tmp");
        {
            let f = File::create(&tmp_path)?;
            let mut w = BufWriter::new(f);
            w.write_all(G02_CKPT_MAGIC)?;
            w.write_all(&ckpt_ver.to_le_bytes())?;

            write_str(&mut w, &meta.preset_name)?;
            w.write_all(&(meta.step as u64).to_le_bytes())?;
            w.write_all(&(meta.active_loops as u64).to_le_bytes())?;
            w.write_all(&meta.dataset_cursor.to_le_bytes())?;
            w.write_all(&meta.rng_state.to_le_bytes())?;
            w.write_all(&meta.best_val_bpb.to_le_bytes())?;
            write_str(&mut w, &meta.wsd_phase)?;
            w.write_all(&(meta.decay_start_step as u64).to_le_bytes())?;
            w.write_all(&(meta.total_steps as u64).to_le_bytes())?;
            w.write_all(&meta.base_lr.to_le_bytes())?;
            w.write_all(&meta.total_bytes_seen.to_le_bytes())?;

            if let Some((nr, fs_d, fe_d)) = moe_dims {
                w.write_all(&nr.to_le_bytes())?;
                w.write_all(&fs_d.to_le_bytes())?;
                w.write_all(&fe_d.to_le_bytes())?;
            }

            let params = self.collect_params();
            w.write_all(&(params.len() as u64).to_le_bytes())?;
            for p in params {
                write_f32_slice(&mut w, &p.w.to_vec())?;
                write_f32_slice(&mut w, &p.m.to_vec())?;
                write_f32_slice(&mut w, &p.v.to_vec())?;
            }
            if moe_dims.is_some() {
                for blk in &self.tier3.core_blocks {
                    if let Some(ref moe) = blk.topk_moe_ffn {
                        write_f32_slice(&mut w, &moe.router_bias.to_vec())?;
                    }
                }
            }
            w.flush()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    pub fn peek_checkpoint_header(path: &Path) -> Option<(String, usize)> {
        let f = File::open(path).ok()?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).ok()?;
        if &magic != G02_CKPT_MAGIC {
            return None;
        }
        let ver = read_u32(&mut r).ok()?;
        if ver != G02_CKPT_VERSION && ver != G02_CKPT_VERSION_MOE {
            return None;
        }
        let preset_name = read_str(&mut r).ok()?;
        let step = read_u64(&mut r).ok()? as usize;
        Some((preset_name, step))
    }

    pub fn load_checkpoint(path: &Path) -> std::io::Result<(Self, CheckpointMeta)> {
        let f = File::open(path)?;
        let mut r = BufReader::new(f);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != G02_CKPT_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid Galois-02 checkpoint magic",
            ));
        }
        let ver = read_u32(&mut r)?;
        if ver != G02_CKPT_VERSION && ver != G02_CKPT_VERSION_MOE {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported Galois-02 checkpoint version {}", ver),
            ));
        }

        let preset_name = read_str(&mut r)?;
        let step = read_u64(&mut r)? as usize;
        let active_loops = read_u64(&mut r)? as usize;
        let dataset_cursor = read_u64(&mut r)?;
        let rng_state = read_u64(&mut r)?;
        let best_val_bpb = read_f64(&mut r)?;
        let wsd_phase = read_str(&mut r)?;
        let decay_start_step = read_u64(&mut r)? as usize;
        let total_steps = read_u64(&mut r)? as usize;
        let base_lr = read_f32(&mut r)?;
        let total_bytes_seen = read_u64(&mut r)?;

        let spec = super::spec::resolve_preset(&preset_name);
        let mut model = Self::new(spec, 42);
        if ver == G02_CKPT_VERSION_MOE {
            let n_routed = read_u32(&mut r)? as usize;
            let f_shared = read_u32(&mut r)? as usize;
            let f_exp = read_u32(&mut r)? as usize;
            model
                .tier3
                .enable_coarse_topk_moe(n_routed, f_shared, f_exp, 0.16, 42);
        }
        let n_tensors = read_u64(&mut r)? as usize;
        let mut params = model.collect_params_mut();
        if n_tensors != params.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "Tensor count mismatch: ckpt={} vs model={}",
                    n_tensors,
                    params.len()
                ),
            ));
        }
        for p in &mut params {
            let wv = read_f32_vec(&mut r)?;
            let mv = read_f32_vec(&mut r)?;
            let vv = read_f32_vec(&mut r)?;
            if wv.len() != p.w.len() || mv.len() != p.m.len() || vv.len() < p.v.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Parameter buffer length mismatch in checkpoint",
                ));
            }
            p.w = Buf::from_slice(&wv);
            p.m = Buf::from_slice(&mv);
            p.v = Buf::from_slice(&vv[..p.v.len()]);
        }
        drop(params);
        if ver == G02_CKPT_VERSION_MOE {
            for blk in &mut model.tier3.core_blocks {
                if let Some(ref mut moe) = blk.topk_moe_ffn {
                    let bv = read_f32_vec(&mut r)?;
                    if bv.len() != moe.n_routed {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "MoE router_bias length mismatch in checkpoint",
                        ));
                    }
                    moe.router_bias = Buf::from_slice(&bv);
                }
            }
            ffi::moe_invalidate_wcache();
        }
        backend::sync();

        let meta = CheckpointMeta {
            preset_name,
            step,
            active_loops,
            dataset_cursor,
            rng_state,
            best_val_bpb,
            wsd_phase,
            decay_start_step,
            total_steps,
            base_lr,
            total_bytes_seen,
        };
        Ok((model, meta))
    }
}

pub(super) fn sample_next_utf8_byte(
    logp256: &[f32],
    dfa_state: u8,
    temperature: f32,
    top_p: f32,
    rng: &mut Rng,
) -> u8 {
    let mut cands: Vec<(u8, f32)> = (0u16..256)
        .filter_map(|b| {
            let bu = b as u8;
            if super::cutter::UTF8_DFA.is_valid(dfa_state, bu) {
                Some((bu, logp256[b as usize]))
            } else {
                None
            }
        })
        .collect();
    if cands.is_empty() {
        return b' ';
    }
    if temperature <= 1e-4 {
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        return cands[0].0;
    }
    let inv_t = 1.0 / temperature;
    let mx = cands
        .iter()
        .map(|c| c.1 * inv_t)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for c in &mut cands {
        c.1 = (c.1 * inv_t - mx).exp();
        sum += c.1;
    }
    for c in &mut cands {
        c.1 /= sum.max(1e-12);
    }
    cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let cutoff = top_p.clamp(0.05, 1.0);
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for c in &cands {
        cum += c.1;
        keep += 1;
        if cum >= cutoff {
            break;
        }
    }
    let kept = &cands[..keep.max(1)];
    let u = rng.uniform_f32() * cum.max(1e-12);
    let mut acc = 0.0f32;
    for &(b, p) in kept {
        acc += p;
        if u <= acc {
            return b;
        }
    }
    kept[0].0
}

fn write_str<W: Write>(w: &mut W, s: &str) -> std::io::Result<()> {
    let bytes = s.as_bytes();
    w.write_all(&(bytes.len() as u32).to_le_bytes())?;
    w.write_all(bytes)
}

fn read_str<R: Read>(r: &mut R) -> std::io::Result<String> {
    let len = read_u32(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> std::io::Result<()> {
    w.write_all(&(data.len() as u64).to_le_bytes())?;
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    w.write_all(bytes)
}

fn read_f32_vec<R: Read>(r: &mut R) -> std::io::Result<Vec<f32>> {
    let len = read_u64(r)? as usize;
    let mut out = vec![0.0f32; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 4) };
    r.read_exact(bytes)?;
    Ok(out)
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

fn read_f32<R: Read>(r: &mut R) -> std::io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> std::io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}
