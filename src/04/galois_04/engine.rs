//! Unified Multi-Block Galois-04 Engine (`ICE 1 -> ICE 2` × `B`-Block 3-Stage Loop Trunk × `De-ICE` + L2 `T=2`).
//! Supports true multi-sequence parallel GPU batching (`B x H` parallel WY32 + StridedBatched V-Free RC-Muon).

use std::collections::BTreeMap;
use std::time::Instant;

use crate::backend::{self, Buf, Rng};

use super::blueprint;
use super::de_ice::{
    async_loss_acc_read, async_loss_acc_reset, DeIcePyramidDecoder, DeIceWbSource,
};
use super::ice::HierarchicalIceEncoder;
use super::spec::Galois04Config;
use super::trunk_stage1::{
    CausalWhiteboardTape, Stage1BatchSpec, Stage1Cache, TrunkStage1GopaWhiteboard,
};
use super::trunk_stage2::{Stage2Cache, TrunkStage2MesMoe, VFreeRcMuonSlot};
use super::trunk_stage3::{compact_rows, Stage3Cache, TrunkStage3ZbtArl};
use super::types::{
    clone_buf_d2d, i32_slice_to_buf, load_open_utf8_sample, GateReport, IceHierarchyTape,
    ParamGradRef, WhiteboardBank,
};

pub struct TrunkBlock {
    pub stage1: TrunkStage1GopaWhiteboard,
    pub stage2: TrunkStage2MesMoe,
}

impl TrunkBlock {
    pub fn new(cfg: &Galois04Config, rng: &mut Rng) -> Self {
        Self {
            stage1: TrunkStage1GopaWhiteboard::new(cfg, rng),
            stage2: TrunkStage2MesMoe::new(cfg, rng),
        }
    }

    pub fn zero_grad(&mut self) {
        self.zero_grad_selective(true);
    }

    pub fn zero_grad_selective(&mut self, zero_routed_experts: bool) {
        self.stage1.zero_grad();
        self.stage2.zero_grad_selective(zero_routed_experts);
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<ParamGradRef<'a>>) {
        self.stage1.collect_params(out);
        self.stage2.collect_params(out);
    }
}

pub(crate) struct BlockStepCache {
    pub(crate) st1: Stage1Cache,
    pub(crate) st2: Stage2Cache,
}

pub(crate) struct LoopStepCache {
    pub(crate) blocks: Vec<BlockStepCache>,
    pub(crate) st3: Stage3Cache,
}

pub(crate) struct StepProf {
    enabled: bool,
    t_mark: Instant,
    ms_ice_fwd: f64,
    ms_st1_fwd: f64,
    ms_st2_fwd: f64,
    ms_st3_fwd: f64,
    ms_deice_fwd: f64,
    ms_deice_bwd: f64,
    ms_st3_bwd: f64,
    ms_st2_bwd: f64,
    ms_st1_bwd: f64,
}

impl StepProf {
    pub(crate) fn begin() -> Self {
        let enabled = std::env::var_os("G04_PROF").is_some();
        if enabled {
            backend::sync();
        }
        Self {
            enabled,
            t_mark: Instant::now(),
            ms_ice_fwd: 0.0,
            ms_st1_fwd: 0.0,
            ms_st2_fwd: 0.0,
            ms_st3_fwd: 0.0,
            ms_deice_fwd: 0.0,
            ms_deice_bwd: 0.0,
            ms_st3_bwd: 0.0,
            ms_st2_bwd: 0.0,
            ms_st1_bwd: 0.0,
        }
    }

    fn lap(&mut self) -> f64 {
        if self.enabled {
            backend::sync();
        }
        let ms = self.t_mark.elapsed().as_secs_f64() * 1000.0;
        self.t_mark = Instant::now();
        ms
    }

    pub(crate) fn mark_ice_fwd(&mut self) {
        self.ms_ice_fwd = self.lap();
    }

    pub(crate) fn mark_deice_fwd(&mut self) {
        self.ms_deice_fwd = self.lap();
    }

    pub(crate) fn mark_deice_bwd(&mut self) {
        self.ms_deice_bwd = self.lap();
    }

    fn finish_and_print(&mut self, tape: &IceHierarchyTape) {
        if self.enabled {
            let ms_ice_bwd = self.lap();
            println!(
                "    [G04_PROF B={} {}B->{}w->{}p] FWD(ice={:.1} st1={:.1} st2={:.1} st3={:.1} deice={:.1}) BWD(deice={:.1} st3={:.1} st2={:.1} st1={:.1} ice={:.1}) ms",
                tape.n_seqs,
                tape.raw_bytes.len(),
                tape.word_spans.len(),
                tape.phrase_spans.len(),
                self.ms_ice_fwd,
                self.ms_st1_fwd,
                self.ms_st2_fwd,
                self.ms_st3_fwd,
                self.ms_deice_fwd,
                self.ms_deice_bwd,
                self.ms_st3_bwd,
                self.ms_st2_bwd,
                self.ms_st1_bwd,
                ms_ice_bwd
            );
        }
    }
}

pub(crate) struct LoopRuntime {
    n_seqs: usize,
    np: usize,
    d3: usize,
    ne: usize,
    n_heads: usize,
    head_dim: usize,
    n_blks: usize,
    pub(crate) max_loops: usize,
    wbs: Vec<WhiteboardBank>,
    used_histories: Vec<Buf>,
    pub(crate) committed_y: Buf,
    active_indices: Vec<i32>,
    active_alphas: Option<Vec<f32>>,
    active_idx_dev: Option<Buf>,
    active_seq_ids: Vec<i32>,
    active_seq_ids_dev: Buf,
    z_active: Buf,
    total_phrase_loops: usize,
    loops_executed: usize,
    sigreg_acc: f32,
}

impl LoopRuntime {
    pub(crate) fn new(cfg: &Galois04Config, tape: &IceHierarchyTape, n_blks: usize) -> Self {
        let n_seqs = tape.n_seqs;
        let np = tape.phrase_spans.len();
        let d3 = cfg.d3_phrase;
        let ne = cfg.n_routed_experts;
        Self {
            n_seqs,
            np,
            d3,
            ne,
            n_heads: cfg.n_heads,
            head_dim: cfg.head_dim,
            n_blks,
            max_loops: cfg.max_arl_loops_train.max(cfg.min_arl_loops),
            wbs: (0..n_blks)
                .map(|_| WhiteboardBank::new_batched_zeros(n_seqs, cfg.n_heads, cfg.head_dim))
                .collect(),
            used_histories: (0..n_blks).map(|_| Buf::zeros(np * ne)).collect(),
            committed_y: Buf::zeros(np * d3),
            active_indices: (0..np as i32).collect(),
            active_alphas: None,
            active_idx_dev: None,
            active_seq_ids: tape.phrase_seq_ids.clone(),
            active_seq_ids_dev: clone_buf_d2d(&tape.phrase_seq_ids_dev),
            z_active: clone_buf_d2d(&tape.phrase_z0),
            total_phrase_loops: 0,
            loops_executed: 0,
            sigreg_acc: 0.0,
        }
    }

    pub(crate) fn active_rows(&self) -> usize {
        self.active_indices.len()
    }

    pub(crate) fn mean_loop_depth(&self) -> f32 {
        (self.total_phrase_loops as f32) / (self.np.max(1) as f32)
    }

    pub(crate) fn begin_loop(&mut self, loop_idx: usize) -> Buf {
        let rows = self.active_indices.len();
        self.total_phrase_loops += rows;
        self.active_idx_dev = if loop_idx > 0 && rows != self.np {
            Some(i32_slice_to_buf(&self.active_indices))
        } else {
            None
        };
        std::mem::replace(&mut self.z_active, Buf::zeros(0))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_stage1(
        &mut self,
        blk: &mut TrunkBlock,
        b_idx: usize,
        loop_idx: usize,
        z_cur: &Buf,
        tape: &IceHierarchyTape,
        loop_caches: &[LoopStepCache],
        compute_diag: bool,
        prof: &mut StepProf,
    ) -> (Buf, Stage1Cache) {
        let rows = self.active_indices.len();
        let diag_here = compute_diag && b_idx + 1 == self.n_blks && loop_idx == 0;
        let t0 = Instant::now();
        let (z_s1, st1_c) = if loop_idx == 0 {
            let batch_spec = (self.n_seqs > 1).then(|| Stage1BatchSpec {
                n_seqs: self.n_seqs,
                total_wy_chunks: tape.total_wy_chunks,
                seq_phrase_offs: &tape.seq_phrase_offs,
                seq_phrase_offs_dev: &tape.seq_phrase_offs_dev,
                seq_chunk_offs_dev: &tape.seq_chunk_offs_dev,
                active_seq_ids: &self.active_seq_ids,
                active_seq_ids_dev: &self.active_seq_ids_dev,
            });
            blk.stage1.forward_batched(
                z_cur,
                rows,
                0,
                batch_spec.as_ref(),
                &mut self.wbs[b_idx],
                diag_here,
            )
        } else {
            let loop0_ct =
                loop_caches[0].blocks[b_idx]
                    .st1
                    .as_causal_tape(tape, self.n_heads, self.head_dim);
            let act_dev_ref = self
                .active_idx_dev
                .as_ref()
                .unwrap_or(&tape.identity_phrase_ids_dev);
            blk.stage1.forward_loop_ge1(
                z_cur,
                rows,
                loop_idx,
                &loop0_ct,
                &self.active_indices,
                act_dev_ref,
            )
        };
        if prof.enabled {
            backend::sync();
            prof.ms_st1_fwd += t0.elapsed().as_secs_f64() * 1000.0;
        }
        if diag_here {
            self.sigreg_acc = st1_c.sigreg_loss;
        }
        (z_s1, st1_c)
    }

    pub(crate) fn run_stage2(
        &mut self,
        blk: &mut TrunkBlock,
        b_idx: usize,
        loop_idx: usize,
        z_s1: &Buf,
        mem_out: &Buf,
        prof: &mut StepProf,
    ) -> (Buf, Stage2Cache) {
        self.run_stage2_ext(blk, b_idx, z_s1, mem_out, loop_idx == 0, prof)
    }

    pub(crate) fn run_stage2_ext(
        &mut self,
        blk: &mut TrunkBlock,
        b_idx: usize,
        z_s1: &Buf,
        mem_out: &Buf,
        update_bias: bool,
        prof: &mut StepProf,
    ) -> (Buf, Stage2Cache) {
        let t0 = Instant::now();
        let out = blk.stage2.forward(
            z_s1,
            mem_out,
            &mut self.used_histories[b_idx],
            self.active_indices.len(),
            update_bias,
        );
        if prof.enabled {
            backend::sync();
            prof.ms_st2_fwd += t0.elapsed().as_secs_f64() * 1000.0;
        }
        out
    }

    pub(crate) fn finish_loop_stage3(
        &mut self,
        stage3: &mut TrunkStage3ZbtArl,
        loop_idx: usize,
        z_cur: &Buf,
        tau_exit: f32,
        prof: &mut StepProf,
    ) -> (Stage3Cache, bool) {
        let t0 = Instant::now();
        let eff_tau = if loop_idx + 1 == self.max_loops {
            2.0
        } else {
            tau_exit
        };
        let (next_global, surv_pos_local, next_alphas, st3_c) = stage3.forward_loop_end(
            z_cur,
            &mut self.committed_y,
            &self.active_indices,
            self.active_alphas.as_deref(),
            loop_idx,
            eff_tau,
        );
        if prof.enabled {
            backend::sync();
            prof.ms_st3_fwd += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let is_last = loop_idx + 1 == self.max_loops || next_global.is_empty();
        self.z_active = if !is_last {
            for uh in &mut self.used_histories {
                *uh = compact_rows(uh, &surv_pos_local, self.ne);
            }
            if self.n_seqs > 1 {
                self.active_seq_ids = surv_pos_local
                    .iter()
                    .map(|&p| self.active_seq_ids[p as usize])
                    .collect();
                self.active_seq_ids_dev = i32_slice_to_buf(&self.active_seq_ids);
            }
            compact_rows(z_cur, &surv_pos_local, self.d3)
        } else {
            Buf::zeros(0)
        };
        self.active_alphas = if !is_last { next_alphas } else { None };
        self.active_indices = next_global;
        prof.t_mark = Instant::now();
        (st3_c, is_last)
    }

    pub(crate) fn assert_min_arl_loops(&mut self, cfg: &Galois04Config, loops_executed: usize) {
        assert!(
            loops_executed >= cfg.min_arl_loops,
            "ARL violated R >= 2 minimum loop depth!"
        );
        self.loops_executed = loops_executed;
    }

    pub(crate) fn final_causal_whiteboard<'a>(
        &self,
        tape: &'a IceHierarchyTape,
        loop_caches: &'a [LoopStepCache],
    ) -> CausalWhiteboardTape<'a> {
        loop_caches[0].blocks[self.n_blks - 1]
            .st1
            .as_causal_tape(tape, self.n_heads, self.head_dim)
    }

    pub(crate) fn backward_trunk_loops(
        &self,
        blocks: &mut [TrunkBlock],
        stage3: &mut TrunkStage3ZbtArl,
        tape: &IceHierarchyTape,
        mut loop_caches: Vec<LoopStepCache>,
        d_committed_y: &Buf,
        prof: &mut StepProf,
    ) -> Option<Buf> {
        let mut d_z_next_surv: Option<Buf> = None;
        let mut d_alpha_next_surv: Option<Vec<f32>> = None;
        for lc_idx in (0..self.loops_executed).rev() {
            let lc = loop_caches.pop().expect("loop_caches underflow");
            let tb3 = Instant::now();
            let (mut dz_cur, d_alpha_prev) = stage3.backward_loop_end(
                &lc.st3,
                d_committed_y,
                d_z_next_surv.as_ref(),
                d_alpha_next_surv.as_deref(),
            );
            d_alpha_next_surv = d_alpha_prev;
            if prof.enabled {
                backend::sync();
                prof.ms_st3_bwd += tb3.elapsed().as_secs_f64() * 1000.0;
            }
            for (b_idx, (blk, bc)) in blocks.iter_mut().zip(lc.blocks).enumerate().rev() {
                let tb2 = Instant::now();
                let (dz_s1, d_mem_s2) = blk.stage2.backward(&bc.st2, &bc.st1.mem_out, &dz_cur);
                // Free Stage 2 activation buffers immediately before Stage 1 allocates backward buffers!
                drop(bc.st2);
                if prof.enabled {
                    backend::sync();
                    prof.ms_st2_bwd += tb2.elapsed().as_secs_f64() * 1000.0;
                }
                let tb1 = Instant::now();
                let loop0_opt = (lc_idx > 0).then(|| {
                    loop_caches[0].blocks[b_idx].st1.as_causal_tape(
                        tape,
                        self.n_heads,
                        self.head_dim,
                    )
                });
                dz_cur = blk.stage1.backward_with_causal_tape(
                    &bc.st1,
                    loop0_opt.as_ref(),
                    &dz_s1,
                    Some(&d_mem_s2),
                );
                if prof.enabled {
                    backend::sync();
                    prof.ms_st1_bwd += tb1.elapsed().as_secs_f64() * 1000.0;
                }
            }
            d_z_next_surv = Some(dz_cur);
        }
        prof.t_mark = Instant::now();
        d_z_next_surv
    }

    pub(crate) fn into_metrics(self, loss: f32, tape: &IceHierarchyTape) -> StepMetrics {
        StepMetrics {
            total_loss: loss,
            val_bpb_equiv: loss / std::f32::consts::LN_2,
            sigreg_loss: self.sigreg_acc,
            grad_norm: 0.0,
            n_bytes: tape.raw_bytes.len(),
            n_words: tape.word_spans.len(),
            n_phrases: self.np,
            loops_executed: self.loops_executed,
            mean_loop_depth: (self.total_phrase_loops as f32) / (self.np.max(1) as f32),
        }
    }
}

pub enum ParamOptimSlot {
    /// 2D Matrix (`min(rows, cols) >= 16`): `8 B/param` V-Free RC-Muon (5-step BF16 Tensor-Core Newton-Schulz, NO FP8).
    VFreeRcMuon(VFreeRcMuonSlot),
    /// Small 1D norm/bias vector: lightweight FP32 AdamW.
    VectorAdamW { m: Buf, v: Buf },
}

#[derive(Clone, Debug)]
pub struct StepMetrics {
    pub total_loss: f32,
    pub val_bpb_equiv: f32,
    pub sigreg_loss: f32,
    pub grad_norm: f32,
    pub n_bytes: usize,
    pub n_words: usize,
    pub n_phrases: usize,
    pub loops_executed: usize,
    pub mean_loop_depth: f32,
}

pub struct Galois04Engine {
    pub cfg: Galois04Config,
    pub ice: HierarchicalIceEncoder,
    pub blocks: Vec<TrunkBlock>,
    pub stage3: TrunkStage3ZbtArl,
    pub de_ice: DeIcePyramidDecoder,
    pub optim_slots: Vec<ParamOptimSlot>,
    pub step_count: usize,
    pub expert_accum_steps: usize,
}

impl Galois04Engine {
    pub fn new(cfg: Galois04Config, seed: u64) -> Self {
        cfg.validate_invariants()
            .expect("Galois04Config hard architectural invariant violated");
        let mut rng = Rng::new(seed);
        let ice = HierarchicalIceEncoder::new(&cfg, &mut rng);
        let blocks = (0..cfg.trunk_blocks)
            .map(|_| TrunkBlock::new(&cfg, &mut rng))
            .collect();
        let stage3 = TrunkStage3ZbtArl::new(&cfg, &mut rng);
        let de_ice = DeIcePyramidDecoder::new(&cfg, &mut rng);

        let mut eng = Self {
            cfg,
            ice,
            blocks,
            stage3,
            de_ice,
            optim_slots: Vec::new(),
            step_count: 0,
            expert_accum_steps: 0,
        };
        eng.init_optimizer_slots();
        eng
    }

    fn init_optimizer_slots(&mut self) {
        let mut params = Vec::new();
        self.collect_all_params_inner(&mut params);
        self.optim_slots = params.iter().map(blueprint::optimizer_routing).collect();
    }

    fn collect_all_params_inner<'a>(&'a mut self, out: &mut Vec<ParamGradRef<'a>>) {
        self.ice.collect_params(out);
        for blk in &mut self.blocks {
            blk.collect_params(out);
        }
        self.stage3.collect_params(out);
        self.de_ice.collect_params(out);
    }

    /// Exact live unique parameter count summed across all allocated `Buf` tensors in `Galois04Engine`.
    pub fn actual_total_unique_params(&mut self) -> usize {
        let mut params = Vec::new();
        self.collect_all_params_inner(&mut params);
        params.iter().map(|p| p.w.len()).sum()
    }

    pub fn zero_grad(&mut self) {
        self.zero_grad_selective(true);
    }

    pub fn zero_grad_selective(&mut self, zero_routed_experts: bool) {
        self.ice.zero_grad();
        for blk in &mut self.blocks {
            blk.zero_grad_selective(zero_routed_experts);
        }
        self.stage3.zero_grad();
        self.de_ice.zero_grad();
    }

    /// Resets V-Free `RC-Muon` BF16 momentum and `AdamW` `(m, v)` states for clean Stage-2 SFT / Stage-3 DPO transitions.
    pub fn reset_optimizer_moments(&mut self) {
        self.step_count = 0;
        self.expert_accum_steps = 0;
        for slot in &mut self.optim_slots {
            match slot {
                ParamOptimSlot::VFreeRcMuon(muon) => {
                    muon.mom_bf16_packed.zero_fill();
                }
                ParamOptimSlot::VectorAdamW { m, v } => {
                    m.zero_fill();
                    v.zero_fill();
                }
            }
        }
    }

    pub fn reset_async_loss(&self) {
        async_loss_acc_reset();
    }

    pub fn read_async_loss_bpb(&self) -> f32 {
        async_loss_acc_read() / std::f32::consts::LN_2
    }

    pub fn forward_backward_accum(
        &mut self,
        utf8_bytes: &[u8],
        tau_exit: f32,
        compute_diag: bool,
    ) -> StepMetrics {
        self.forward_backward_accum_slices_ext(&[utf8_bytes], tau_exit, compute_diag, true, 1.0)
    }

    pub fn forward_backward_accum_batch(
        &mut self,
        seqs: &[Vec<u8>],
        tau_exit: f32,
        compute_diag: bool,
    ) -> StepMetrics {
        let refs: Vec<&[u8]> = seqs.iter().map(|v| v.as_slice()).collect();
        self.forward_backward_accum_slices_ext(&refs, tau_exit, compute_diag, true, 1.0)
    }

    pub fn forward_backward_accum_batch_async(
        &mut self,
        seqs: &[Vec<u8>],
        tau_exit: f32,
        compute_diag: bool,
        sync_loss: bool,
        loss_weight: f32,
    ) -> StepMetrics {
        let refs: Vec<&[u8]> = seqs.iter().map(|v| v.as_slice()).collect();
        self.forward_backward_accum_slices_ext(
            &refs,
            tau_exit,
            compute_diag,
            sync_loss,
            loss_weight,
        )
    }

    /// Runs 1-pass Forward + Backward across `B >= 1` packed UTF-8 sequences simultaneously on GPU
    /// (with 0.0% cross-sequence leakage and full `B x H` parallel WY32 + BF16 Tensor-Core Grouped MoE).
    pub fn forward_backward_accum_slices(
        &mut self,
        seqs: &[&[u8]],
        tau_exit: f32,
        compute_diag: bool,
    ) -> StepMetrics {
        self.forward_backward_accum_slices_ext(seqs, tau_exit, compute_diag, true, 1.0)
    }

    pub fn forward_backward_accum_slices_ext(
        &mut self,
        seqs: &[&[u8]],
        tau_exit: f32,
        compute_diag: bool,
        sync_loss: bool,
        loss_weight: f32,
    ) -> StepMetrics {
        blueprint::forward_backward_step(self, seqs, tau_exit, compute_diag, sync_loss, loss_weight)
    }

    /// Post-training (`SFT` / `DPO`) forward + optional custom row-weighted backward pass:
    /// - `weight_fn(&tape, &nll_per_byte)` returns `Some((byte_row_mults, word_row_mults, phrase_row_mults))`
    ///   when `need_backward == true` (multiplying `De-ICE`'s `(1 / nb)`-normalized `d_byte_logits`,
    ///   `d_blen_scaled`, and `d_wlen_scaled` rows directly on GPU).
    /// - Returns `(seq_byte_offs, nll_per_byte, mean_arl_depth)`.
    pub fn forward_custom_weighted_batch<F>(
        &mut self,
        seqs: &[&[u8]],
        max_loops: usize,
        tau_exit: f32,
        update_moe_bias: bool,
        need_backward: bool,
        weight_fn: F,
    ) -> (Vec<i32>, Vec<f32>, f32)
    where
        F: FnOnce(&IceHierarchyTape, &[f32]) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    {
        let mut prof = StepProf::begin();
        let tape = blueprint::icenet_pyramid_forward(&self.ice, seqs);
        prof.mark_ice_fwd();

        let mut rt = LoopRuntime::new(&self.cfg, &tape, self.blocks.len());
        rt.max_loops = max_loops.max(self.cfg.min_arl_loops);
        let mut loop_caches: Vec<LoopStepCache> = Vec::with_capacity(rt.max_loops);

        for loop_idx in 0..rt.max_loops {
            if rt.active_rows() == 0 {
                break;
            }
            let mut z = rt.begin_loop(loop_idx);
            let mut blk_caches = Vec::with_capacity(self.blocks.len());
            for (b_idx, blk) in self.blocks.iter_mut().enumerate() {
                let (z_s1, st1) = rt.run_stage1(
                    blk,
                    b_idx,
                    loop_idx,
                    &z,
                    &tape,
                    &loop_caches,
                    false,
                    &mut prof,
                );
                let upd = need_backward && update_moe_bias && loop_idx == 0;
                let (z_s2, st2) =
                    rt.run_stage2_ext(blk, b_idx, &z_s1, &st1.mem_out, upd, &mut prof);
                z = z_s2;
                blk_caches.push(BlockStepCache { st1, st2 });
            }
            let (st3, should_stop) =
                rt.finish_loop_stage3(&mut self.stage3, loop_idx, &z, tau_exit, &mut prof);
            loop_caches.push(LoopStepCache {
                blocks: blk_caches,
                st3,
            });
            if should_stop {
                break;
            }
        }
        rt.assert_min_arl_loops(&self.cfg, loop_caches.len());
        let mean_depth = rt.mean_loop_depth();

        let final_wb = rt.final_causal_whiteboard(&tape, &loop_caches);
        let (_, mut deice_cache) = blueprint::de_ice_pyramid_forward(
            &self.de_ice,
            &rt.committed_y,
            DeIceWbSource::CausalTape(final_wb),
            &tape,
            false,
            false,
            0.0,
        );
        prof.mark_deice_fwd();

        let nlls = deice_cache.nll_per_byte_dev.to_vec();
        let seq_byte_offs = tape.seq_byte_offs.clone();
        let weights_opt = weight_fn(&tape, &nlls);

        if need_backward {
            let (byte_mults, word_mults, phrase_mults) =
                weights_opt.expect("weight_fn must return row multipliers when need_backward=true");
            let nb = deice_cache.n_bytes;
            let nw = deice_cache.n_words;
            let np = deice_cache.n_phrases;
            assert_eq!(byte_mults.len(), nb);
            assert_eq!(word_mults.len(), nw);
            assert_eq!(phrase_mults.len(), np);

            let b_dev = Buf::from_slice(&byte_mults);
            deice_cache.d_byte_logits = super::trunk_stage3::scale_rows(
                &deice_cache.d_byte_logits,
                &b_dev,
                &byte_mults,
                nb,
                256,
            );
            let w_dev = Buf::from_slice(&word_mults);
            deice_cache.d_blen_scaled = super::trunk_stage3::scale_rows(
                &deice_cache.d_blen_scaled,
                &w_dev,
                &word_mults,
                nw,
                self.de_ice.max_bytes,
            );
            let p_dev = Buf::from_slice(&phrase_mults);
            deice_cache.d_wlen_scaled = super::trunk_stage3::scale_rows(
                &deice_cache.d_wlen_scaled,
                &p_dev,
                &phrase_mults,
                np,
                self.de_ice.max_words,
            );

            let final_wb_bwd = rt.final_causal_whiteboard(&tape, &loop_caches);
            let (d_committed_y, d_word_h, d_b2_toll) = self
                .de_ice
                .backward_train(DeIceWbSource::CausalTape(final_wb_bwd), &deice_cache);
            drop(deice_cache);
            prof.mark_deice_bwd();

            let d_z0 = rt.backward_trunk_loops(
                &mut self.blocks,
                &mut self.stage3,
                &tape,
                loop_caches,
                &d_committed_y,
                &mut prof,
            );
            self.backward_ice_and_update_toll(
                &tape, d_z0, &d_word_h, &d_b2_toll, mean_depth, 0.0, &mut prof,
            );
        }

        (seq_byte_offs, nlls, mean_depth)
    }

    /// Knowledge-distillation (`Byte-Trie Logit KD`) forward + custom `[nb, 256]` byte-logit gradient backward pass:
    /// - `grad_fn(&tape, byte_logits_opt, &nll_per_byte)` returns `Some((custom_d_byte_logits, word_mults, phrase_mults))`
    ///   when `need_backward == true`.
    /// - Saves `[nb, 256]` byte logits only when `save_logits == true`.
    pub fn forward_custom_logit_grad_batch<F>(
        &mut self,
        seqs: &[&[u8]],
        max_loops: usize,
        tau_exit: f32,
        update_moe_bias: bool,
        save_logits: bool,
        need_backward: bool,
        grad_fn: F,
    ) -> (Vec<i32>, Vec<f32>, f32)
    where
        F: FnOnce(&IceHierarchyTape, Option<&Buf>, &[f32]) -> Option<(Buf, Vec<f32>, Vec<f32>)>,
    {
        let mut prof = StepProf::begin();
        let tape = blueprint::icenet_pyramid_forward(&self.ice, seqs);
        prof.mark_ice_fwd();

        let mut rt = LoopRuntime::new(&self.cfg, &tape, self.blocks.len());
        rt.max_loops = max_loops.max(self.cfg.min_arl_loops);
        let mut loop_caches: Vec<LoopStepCache> = Vec::with_capacity(rt.max_loops);

        for loop_idx in 0..rt.max_loops {
            if rt.active_rows() == 0 {
                break;
            }
            let mut z = rt.begin_loop(loop_idx);
            let mut blk_caches = Vec::with_capacity(self.blocks.len());
            for (b_idx, blk) in self.blocks.iter_mut().enumerate() {
                let (z_s1, st1) = rt.run_stage1(
                    blk,
                    b_idx,
                    loop_idx,
                    &z,
                    &tape,
                    &loop_caches,
                    false,
                    &mut prof,
                );
                let upd = need_backward && update_moe_bias && loop_idx == 0;
                let (z_s2, st2) =
                    rt.run_stage2_ext(blk, b_idx, &z_s1, &st1.mem_out, upd, &mut prof);
                z = z_s2;
                blk_caches.push(BlockStepCache { st1, st2 });
            }
            let (st3, should_stop) =
                rt.finish_loop_stage3(&mut self.stage3, loop_idx, &z, tau_exit, &mut prof);
            loop_caches.push(LoopStepCache {
                blocks: blk_caches,
                st3,
            });
            if should_stop {
                break;
            }
        }
        rt.assert_min_arl_loops(&self.cfg, loop_caches.len());
        let mean_depth = rt.mean_loop_depth();

        let final_wb = rt.final_causal_whiteboard(&tape, &loop_caches);
        let (_, mut deice_cache) = blueprint::de_ice_pyramid_forward(
            &self.de_ice,
            &rt.committed_y,
            DeIceWbSource::CausalTape(final_wb),
            &tape,
            save_logits,
            false,
            0.0,
        );
        prof.mark_deice_fwd();

        let nlls = deice_cache.nll_per_byte_dev.to_vec();
        let seq_byte_offs = tape.seq_byte_offs.clone();
        let grads_opt = grad_fn(&tape, deice_cache.byte_logits_saved.as_ref(), &nlls);

        if need_backward {
            let (custom_d_byte_logits, word_mults, phrase_mults) =
                grads_opt.expect("grad_fn must return custom gradients when need_backward=true");
            let nb = deice_cache.n_bytes;
            let nw = deice_cache.n_words;
            let np = deice_cache.n_phrases;
            assert_eq!(custom_d_byte_logits.len(), nb * 256);
            assert_eq!(word_mults.len(), nw);
            assert_eq!(phrase_mults.len(), np);

            deice_cache.d_byte_logits = custom_d_byte_logits;
            let w_dev = Buf::from_slice(&word_mults);
            deice_cache.d_blen_scaled = super::trunk_stage3::scale_rows(
                &deice_cache.d_blen_scaled,
                &w_dev,
                &word_mults,
                nw,
                self.de_ice.max_bytes,
            );
            let p_dev = Buf::from_slice(&phrase_mults);
            deice_cache.d_wlen_scaled = super::trunk_stage3::scale_rows(
                &deice_cache.d_wlen_scaled,
                &p_dev,
                &phrase_mults,
                np,
                self.de_ice.max_words,
            );

            let final_wb_bwd = rt.final_causal_whiteboard(&tape, &loop_caches);
            let (d_committed_y, d_word_h, d_b2_toll) = self
                .de_ice
                .backward_train(DeIceWbSource::CausalTape(final_wb_bwd), &deice_cache);
            drop(deice_cache);
            prof.mark_deice_bwd();

            let d_z0 = rt.backward_trunk_loops(
                &mut self.blocks,
                &mut self.stage3,
                &tape,
                loop_caches,
                &d_committed_y,
                &mut prof,
            );
            self.backward_ice_and_update_toll(
                &tape, d_z0, &d_word_h, &d_b2_toll, mean_depth, 0.0, &mut prof,
            );
        }

        (seq_byte_offs, nlls, mean_depth)
    }

    /// Evaluates exact causal next-byte log-probabilities (`[n_seqs][256]`) at the final byte index of each
    /// sequence in `seqs_with_dummy_tail` (`[context_bytes, dummy_byte]`, verified `0.00e0` future leakage by `G4-7`).
    pub fn forward_last_logprobs256_batch(
        &mut self,
        seqs_with_dummy_tail: &[&[u8]],
        max_loops: usize,
        tau_exit: f32,
    ) -> Vec<[f32; 256]> {
        let mut prof = StepProf::begin();
        let tape = blueprint::icenet_pyramid_forward(&self.ice, seqs_with_dummy_tail);
        let mut rt = LoopRuntime::new(&self.cfg, &tape, self.blocks.len());
        rt.max_loops = max_loops.max(self.cfg.min_arl_loops);
        let mut loop_caches: Vec<LoopStepCache> = Vec::with_capacity(rt.max_loops);

        for loop_idx in 0..rt.max_loops {
            if rt.active_rows() == 0 {
                break;
            }
            let mut z = rt.begin_loop(loop_idx);
            let mut blk_caches = Vec::with_capacity(self.blocks.len());
            for (b_idx, blk) in self.blocks.iter_mut().enumerate() {
                let (z_s1, st1) = rt.run_stage1(
                    blk,
                    b_idx,
                    loop_idx,
                    &z,
                    &tape,
                    &loop_caches,
                    false,
                    &mut prof,
                );
                let (z_s2, st2) =
                    rt.run_stage2_ext(blk, b_idx, &z_s1, &st1.mem_out, false, &mut prof);
                z = z_s2;
                blk_caches.push(BlockStepCache { st1, st2 });
            }
            let (st3, should_stop) =
                rt.finish_loop_stage3(&mut self.stage3, loop_idx, &z, tau_exit, &mut prof);
            loop_caches.push(LoopStepCache {
                blocks: blk_caches,
                st3,
            });
            if should_stop {
                break;
            }
        }
        rt.assert_min_arl_loops(&self.cfg, loop_caches.len());

        let final_wb = rt.final_causal_whiteboard(&tape, &loop_caches);
        let (_, deice_cache) = blueprint::de_ice_pyramid_forward(
            &self.de_ice,
            &rt.committed_y,
            DeIceWbSource::CausalTape(final_wb),
            &tape,
            true,
            false,
            0.0,
        );
        let byte_logits = deice_cache
            .byte_logits_saved
            .as_ref()
            .expect("save_logits=true");
        let last_indices: Vec<i32> = (0..tape.n_seqs)
            .map(|b| tape.seq_byte_offs[b + 1] - 1)
            .collect();
        let gathered = compact_rows(byte_logits, &last_indices, 256).to_vec();

        let mut out = Vec::with_capacity(tape.n_seqs);
        for b in 0..tape.n_seqs {
            let row = &gathered[b * 256..(b + 1) * 256];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx
                + row
                    .iter()
                    .map(|&v| (v - mx).exp())
                    .sum::<f32>()
                    .max(1e-30)
                    .ln();
            let mut lps = [0.0f32; 256];
            for c in 0..256 {
                lps[c] = row[c] - lse;
            }
            out.push(lps);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_ice_and_update_toll(
        &mut self,
        tape: &IceHierarchyTape,
        d_z0: Option<Buf>,
        d_word_h_from_deice: &Buf,
        d_b2_toll: &Buf,
        mean_arl_depth: f32,
        loss_weight: f32,
        prof: &mut StepProf,
    ) {
        let np = tape.phrase_spans.len();
        if let Some(dz0) = d_z0 {
            assert_eq!(dz0.len(), np * self.cfg.d3_phrase);
            self.ice
                .backward(tape, &dz0, Some(d_word_h_from_deice), Some(d_b2_toll));
        }
        if np > 0 && loss_weight > 0.0 {
            let actual_w_per_p = (tape.word_spans.len() as f32) / (np as f32);
            let rate_err = actual_w_per_p - self.cfg.target_words_per_phrase;
            self.ice.toll_bias =
                (self.ice.toll_bias + 2e-3 * loss_weight * rate_err).clamp(-2.5, 2.5);
            if self.cfg.max_arl_loops_train > self.cfg.min_arl_loops {
                let arl_err = self.cfg.target_arl_depth - mean_arl_depth;
                self.stage3.arl_bias =
                    (self.stage3.arl_bias + 4e-3 * loss_weight * arl_err).clamp(-2.5, 2.5);
            }
        }
        prof.finish_and_print(tape);
    }

    /// Clips global gradient norm and steps `8 B/param` V-Free RC-Muon via StridedBatched Newton-Schulz + AdamW.
    pub fn step_optimizers(
        &mut self,
        lr_muon: f32,
        lr_vec: f32,
        wd: f32,
        grad_scale: f32,
        max_grad_norm: f32,
    ) -> f32 {
        self.step_optimizers_multirate(lr_muon, lr_vec, wd, grad_scale, max_grad_norm, true)
    }

    /// Asynchronous Multi-Rate Data-Clock V-Free `RC-Muon`:
    /// Steps Shared Trunk / Stage 1 / Shared Expert / Router / Stage 3 / ICENet / De-ICE on EVERY step,
    /// while stepping the `E` Sparse Routed Experts once every `K_exp` steps (`update_routed_experts == true`)
    /// with trust-region Data-Clock scaling `lr_exp = min(lr_muon * sqrt(m_exp), 0.012)`.
    pub fn step_optimizers_multirate(
        &mut self,
        lr_muon: f32,
        lr_vec: f32,
        wd: f32,
        grad_scale: f32,
        max_grad_norm: f32,
        update_routed_experts: bool,
    ) -> f32 {
        self.step_count += 1;
        self.expert_accum_steps += 1;
        let step_n = self.step_count;
        let m_exp = self.expert_accum_steps.max(1) as f32;
        if update_routed_experts {
            self.expert_accum_steps = 0;
        }
        let Self {
            ice,
            blocks,
            stage3,
            de_ice,
            optim_slots,
            ..
        } = self;

        let mut params = Vec::with_capacity(optim_slots.len());
        ice.collect_params(&mut params);
        for blk in blocks.iter_mut() {
            blk.collect_params(&mut params);
        }
        stage3.collect_params(&mut params);
        de_ice.collect_params(&mut params);

        let prof = std::env::var_os("G04_PROF").is_some();
        if prof {
            backend::sync();
        }
        let t_opt = Instant::now();

        let shared_grads: Vec<&Buf> = params
            .iter()
            .zip(optim_slots.iter())
            .filter_map(|(p, slot)| match slot {
                ParamOptimSlot::VFreeRcMuon(muon) if muon.n_groups > 1 => None,
                _ => Some(&*p.g),
            })
            .collect();
        let gnorm = backend::global_grad_norm(&shared_grads, grad_scale);
        let clip_mult = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            max_grad_norm / gnorm.max(1e-8)
        } else {
            1.0
        };
        let eff_scale = grad_scale * clip_mult;

        let (exp_eff_scale, lr_muon_exp) = if update_routed_experts {
            let exp_grads: Vec<&Buf> = params
                .iter()
                .zip(optim_slots.iter())
                .filter_map(|(p, slot)| match slot {
                    ParamOptimSlot::VFreeRcMuon(muon) if muon.n_groups > 1 => Some(&*p.g),
                    _ => None,
                })
                .collect();
            let exp_scale_raw = grad_scale / m_exp;
            let exp_gnorm = if exp_grads.is_empty() {
                0.0
            } else {
                backend::global_grad_norm(&exp_grads, exp_scale_raw)
            };
            let exp_clip = if max_grad_norm > 0.0 && exp_gnorm > max_grad_norm {
                max_grad_norm / exp_gnorm.max(1e-8)
            } else {
                1.0
            };
            let lr_dtau = (lr_muon * m_exp.sqrt()).min(0.012);
            (exp_scale_raw * exp_clip, lr_dtau)
        } else {
            (0.0, lr_muon)
        };

        #[cfg(feature = "cuda")]
        {
            struct MuonPtrEntry {
                master: *mut f32,
                grad: *const f32,
                mom: *mut std::ffi::c_void,
                view: *mut std::ffi::c_void,
            }
            let mut shared_buckets: BTreeMap<(usize, usize), Vec<MuonPtrEntry>> = BTreeMap::new();
            let mut expert_buckets: BTreeMap<(usize, usize), Vec<MuonPtrEntry>> = BTreeMap::new();

            for (p, slot) in params.iter_mut().zip(optim_slots.iter_mut()) {
                match slot {
                    ParamOptimSlot::VFreeRcMuon(muon) => {
                        let is_routed = muon.n_groups > 1;
                        if is_routed && !update_routed_experts {
                            continue;
                        }
                        let grp_rows = p.rows / muon.n_groups;
                        let grp_elems = grp_rows * p.cols;
                        let grp_words = grp_elems / 2;
                        let target_map = if is_routed {
                            &mut expert_buckets
                        } else {
                            &mut shared_buckets
                        };
                        let entry_list = target_map.entry((grp_rows, p.cols)).or_default();
                        unsafe {
                            for g in 0..muon.n_groups {
                                entry_list.push(MuonPtrEntry {
                                    master: p.w.as_mut_ptr().add(g * grp_elems),
                                    grad: p.g.as_ptr().add(g * grp_elems),
                                    mom: muon.mom_bf16_packed.as_mut_ptr().add(g * grp_words)
                                        as *mut std::ffi::c_void,
                                    view: muon.view_bf16_packed.as_mut_ptr().add(g * grp_words)
                                        as *mut std::ffi::c_void,
                                });
                            }
                        }
                    }
                    ParamOptimSlot::VectorAdamW { m, v } => {
                        backend::adamw_step(
                            p.w, p.g, m, v, lr_vec, 0.9, 0.99, 1e-8, 0.0, step_n, eff_scale,
                        );
                    }
                }
            }

            for ((grp_rows, cols), list) in &shared_buckets {
                let masters: Vec<*mut f32> = list.iter().map(|e| e.master).collect();
                let grads: Vec<*const f32> = list.iter().map(|e| e.grad).collect();
                let moms: Vec<*mut std::ffi::c_void> = list.iter().map(|e| e.mom).collect();
                let views: Vec<*mut std::ffi::c_void> = list.iter().map(|e| e.view).collect();
                unsafe {
                    super::trunk_stage2::step_muon_bucket_batched_bf16(
                        &masters, &grads, &moms, &views, *grp_rows, *cols, lr_muon, 0.90, wd,
                        eff_scale,
                    );
                }
            }
            for ((grp_rows, cols), list) in &expert_buckets {
                let masters: Vec<*mut f32> = list.iter().map(|e| e.master).collect();
                let grads: Vec<*const f32> = list.iter().map(|e| e.grad).collect();
                let moms: Vec<*mut std::ffi::c_void> = list.iter().map(|e| e.mom).collect();
                let views: Vec<*mut std::ffi::c_void> = list.iter().map(|e| e.view).collect();
                unsafe {
                    super::trunk_stage2::step_muon_bucket_batched_bf16(
                        &masters,
                        &grads,
                        &moms,
                        &views,
                        *grp_rows,
                        *cols,
                        lr_muon_exp,
                        0.90,
                        wd,
                        exp_eff_scale,
                    );
                }
            }
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = BTreeMap::<usize, usize>::new();
            for (p, slot) in params.iter_mut().zip(optim_slots.iter_mut()) {
                match slot {
                    ParamOptimSlot::VFreeRcMuon(muon) => {
                        if muon.n_groups > 1 {
                            if update_routed_experts {
                                muon.step_matrix_bf16(
                                    p.w,
                                    p.g,
                                    p.rows,
                                    p.cols,
                                    lr_muon_exp,
                                    0.90,
                                    wd,
                                    exp_eff_scale,
                                );
                            }
                        } else {
                            muon.step_matrix_bf16(
                                p.w, p.g, p.rows, p.cols, lr_muon, 0.90, wd, eff_scale,
                            );
                        }
                    }
                    ParamOptimSlot::VectorAdamW { m, v } => {
                        backend::adamw_step(
                            p.w, p.g, m, v, lr_vec, 0.9, 0.99, 1e-8, 0.0, step_n, eff_scale,
                        );
                    }
                }
            }
        }

        if prof {
            backend::sync();
            println!(
                "    [G04_PROF OPTIM exp={}] step_optimizers={:.1} ms",
                update_routed_experts,
                t_opt.elapsed().as_secs_f64() * 1000.0
            );
        }

        gnorm
    }

    pub fn train_step(
        &mut self,
        utf8_bytes: &[u8],
        lr_muon: f32,
        lr_vec: f32,
        tau_exit: f32,
    ) -> StepMetrics {
        self.zero_grad();
        let mut m = self.forward_backward_accum(utf8_bytes, tau_exit, true);
        m.grad_norm = self.step_optimizers(lr_muon, lr_vec, 0.01, 1.0, 1.0);
        m
    }

    /// Evaluates loss (`bpb`) and mean ARL loop depth across a batch of `B` sequences in 1 GPU sweep.
    pub fn eval_batch(&mut self, seqs: &[Vec<u8>], tau_exit: f32) -> (f32, f32) {
        let refs: Vec<&[u8]> = seqs.iter().map(|v| v.as_slice()).collect();
        let tape = self.ice.forward_slices(&refs);
        let n_seqs = tape.n_seqs;
        let np = tape.phrase_spans.len();
        let d3 = self.cfg.d3_phrase;
        let ne = self.cfg.n_routed_experts;
        let n_blks = self.blocks.len();

        let mut wbs: Vec<WhiteboardBank> = (0..n_blks)
            .map(|_| WhiteboardBank::new_batched_zeros(n_seqs, self.cfg.n_heads, self.cfg.head_dim))
            .collect();
        let mut used_histories: Vec<Buf> = (0..n_blks).map(|_| Buf::zeros(np * ne)).collect();
        let mut committed_y = Buf::zeros(np * d3);
        let mut active_indices: Vec<i32> = (0..np as i32).collect();
        let mut active_alphas: Option<Vec<f32>> = None;
        let mut active_seq_ids: Vec<i32> = tape.phrase_seq_ids.clone();
        let mut active_seq_ids_dev: Buf = clone_buf_d2d(&tape.phrase_seq_ids_dev);
        let mut z_active = clone_buf_d2d(&tape.phrase_z0);
        let mut loop0_st1_caches: Vec<Stage1Cache> = Vec::with_capacity(n_blks);

        let max_loops = self.cfg.max_arl_loops_eval.max(self.cfg.min_arl_loops);
        let mut total_phrase_loops = 0usize;
        for loop_idx in 0..max_loops {
            let rows = active_indices.len();
            if rows == 0 {
                break;
            }
            total_phrase_loops += rows;
            let batch_spec = if n_seqs > 1 {
                Some(Stage1BatchSpec {
                    n_seqs,
                    total_wy_chunks: tape.total_wy_chunks,
                    seq_phrase_offs: &tape.seq_phrase_offs,
                    seq_phrase_offs_dev: &tape.seq_phrase_offs_dev,
                    seq_chunk_offs_dev: &tape.seq_chunk_offs_dev,
                    active_seq_ids: &active_seq_ids,
                    active_seq_ids_dev: &active_seq_ids_dev,
                })
            } else {
                None
            };
            let active_idx_dev = if loop_idx > 0 {
                Some(i32_slice_to_buf(&active_indices))
            } else {
                None
            };
            let mut z_cur = z_active;
            for (b_idx, blk) in self.blocks.iter_mut().enumerate() {
                let (z_s1, st1_c) = if loop_idx == 0 {
                    blk.stage1.forward_batched(
                        &z_cur,
                        rows,
                        0,
                        batch_spec.as_ref(),
                        &mut wbs[b_idx],
                        false,
                    )
                } else {
                    let loop0_ct = loop0_st1_caches[b_idx].as_causal_tape(
                        &tape,
                        self.cfg.n_heads,
                        self.cfg.head_dim,
                    );
                    blk.stage1.forward_loop_ge1(
                        &z_cur,
                        rows,
                        loop_idx,
                        &loop0_ct,
                        &active_indices,
                        active_idx_dev.as_ref().unwrap(),
                    )
                };
                let (z_s2, _) = blk.stage2.forward(
                    &z_s1,
                    &st1_c.mem_out,
                    &mut used_histories[b_idx],
                    rows,
                    false,
                );
                if loop_idx == 0 {
                    loop0_st1_caches.push(st1_c);
                }
                z_cur = z_s2;
            }
            let eff_tau = if loop_idx + 1 == max_loops {
                2.0
            } else {
                tau_exit
            };
            let (next_global, surv_pos, next_alphas, _) = self.stage3.forward_loop_end(
                &z_cur,
                &mut committed_y,
                &active_indices,
                active_alphas.as_deref(),
                loop_idx,
                eff_tau,
            );
            active_indices = next_global;
            active_alphas = next_alphas;
            if active_indices.is_empty() || loop_idx + 1 == max_loops {
                z_active = Buf::zeros(0);
                break;
            }
            for uh in &mut used_histories {
                *uh = compact_rows(uh, &surv_pos, ne);
            }
            if n_seqs > 1 {
                active_seq_ids = surv_pos
                    .iter()
                    .map(|&p| active_seq_ids[p as usize])
                    .collect();
                active_seq_ids_dev = i32_slice_to_buf(&active_seq_ids);
            }
            z_active = compact_rows(&z_cur, &surv_pos, d3);
        }
        let _ = z_active;
        let final_blk_ct =
            loop0_st1_caches[n_blks - 1].as_causal_tape(&tape, self.cfg.n_heads, self.cfg.head_dim);
        let (loss, _) =
            self.de_ice
                .forward_train(&committed_y, DeIceWbSource::CausalTape(final_blk_ct), &tape);
        let mean_depth = (total_phrase_loops as f32) / (np.max(1) as f32);
        (loss / std::f32::consts::LN_2, mean_depth)
    }

    /// Evaluates loss (`bpb`) and optionally executes 1-pass parallel `De-ICE + T=2` causal decode on 1 sequence.
    pub fn eval_sequence(
        &mut self,
        utf8_bytes: &[u8],
        tau_exit: f32,
        run_decode: bool,
    ) -> (f32, f32, Vec<u8>) {
        if !run_decode {
            let (bpb, depth) = self.eval_batch(&[utf8_bytes.to_vec()], tau_exit);
            return (bpb, depth, Vec::new());
        }
        let tape = self.ice.forward(utf8_bytes);
        let np = tape.phrase_spans.len();
        let d3 = self.cfg.d3_phrase;
        let ne = self.cfg.n_routed_experts;
        let n_blks = self.blocks.len();

        let mut wbs: Vec<WhiteboardBank> = (0..n_blks)
            .map(|_| WhiteboardBank::new_zeros(self.cfg.n_heads, self.cfg.head_dim))
            .collect();
        let mut used_histories: Vec<Buf> = (0..n_blks).map(|_| Buf::zeros(np * ne)).collect();
        let mut committed_y = Buf::zeros(np * d3);
        let mut active_indices: Vec<i32> = (0..np as i32).collect();
        let mut active_alphas: Option<Vec<f32>> = None;
        let mut z_active = clone_buf_d2d(&tape.phrase_z0);
        let mut loop0_st1_caches: Vec<Stage1Cache> = Vec::with_capacity(n_blks);

        let max_loops = self.cfg.max_arl_loops_eval.max(self.cfg.min_arl_loops);
        let mut total_phrase_loops = 0usize;
        for loop_idx in 0..max_loops {
            let rows = active_indices.len();
            if rows == 0 {
                break;
            }
            total_phrase_loops += rows;
            let active_idx_dev = if loop_idx > 0 {
                Some(i32_slice_to_buf(&active_indices))
            } else {
                None
            };
            let mut z_cur = z_active;
            for (b_idx, blk) in self.blocks.iter_mut().enumerate() {
                let (z_s1, st1_c) = if loop_idx == 0 {
                    blk.stage1
                        .forward_seq(&z_cur, rows, 0, &mut wbs[b_idx], false)
                } else {
                    let loop0_ct = loop0_st1_caches[b_idx].as_causal_tape(
                        &tape,
                        self.cfg.n_heads,
                        self.cfg.head_dim,
                    );
                    blk.stage1.forward_loop_ge1(
                        &z_cur,
                        rows,
                        loop_idx,
                        &loop0_ct,
                        &active_indices,
                        active_idx_dev.as_ref().unwrap(),
                    )
                };
                let (z_s2, _) = blk.stage2.forward(
                    &z_s1,
                    &st1_c.mem_out,
                    &mut used_histories[b_idx],
                    rows,
                    false,
                );
                if loop_idx == 0 {
                    loop0_st1_caches.push(st1_c);
                }
                z_cur = z_s2;
            }
            let eff_tau = if loop_idx + 1 == max_loops {
                2.0
            } else {
                tau_exit
            };
            let (next_global, surv_pos, next_alphas, _) = self.stage3.forward_loop_end(
                &z_cur,
                &mut committed_y,
                &active_indices,
                active_alphas.as_deref(),
                loop_idx,
                eff_tau,
            );
            active_indices = next_global;
            active_alphas = next_alphas;
            if active_indices.is_empty() || loop_idx + 1 == max_loops {
                z_active = Buf::zeros(0);
                break;
            }
            for uh in &mut used_histories {
                *uh = compact_rows(uh, &surv_pos, ne);
            }
            z_active = compact_rows(&z_cur, &surv_pos, d3);
        }
        let _ = z_active;
        let final_blk_ct =
            loop0_st1_caches[n_blks - 1].as_causal_tape(&tape, self.cfg.n_heads, self.cfg.head_dim);
        let (loss, _) =
            self.de_ice
                .forward_train(&committed_y, DeIceWbSource::CausalTape(final_blk_ct), &tape);
        let decoded = self.de_ice.decode_parallel(
            &self.ice,
            &committed_y,
            DeIceWbSource::CausalTape(final_blk_ct),
            np,
        );
        let mean_depth = (total_phrase_loops as f32) / (np.max(1) as f32);
        (loss / std::f32::consts::LN_2, mean_depth, decoded)
    }

    /// Runs a strictly causal forward probe returning `(tape, committed_y, loop0_final_st1_cache, train_byte_logits)`.
    fn causal_probe_single(
        &mut self,
        utf8_bytes: &[u8],
        tau_exit: f32,
    ) -> (super::types::IceHierarchyTape, Buf, Stage1Cache, Vec<f32>) {
        let tape = self.ice.forward(utf8_bytes);
        let np = tape.phrase_spans.len();
        let d3 = self.cfg.d3_phrase;
        let ne = self.cfg.n_routed_experts;
        let n_blks = self.blocks.len();

        let mut wbs: Vec<WhiteboardBank> = (0..n_blks)
            .map(|_| WhiteboardBank::new_zeros(self.cfg.n_heads, self.cfg.head_dim))
            .collect();
        let mut used_histories: Vec<Buf> = (0..n_blks).map(|_| Buf::zeros(np * ne)).collect();
        let mut committed_y = Buf::zeros(np * d3);
        let mut active_indices: Vec<i32> = (0..np as i32).collect();
        let mut active_alphas: Option<Vec<f32>> = None;
        let mut z_active = clone_buf_d2d(&tape.phrase_z0);
        let mut loop0_st1_caches: Vec<Stage1Cache> = Vec::with_capacity(n_blks);

        let max_loops = self.cfg.max_arl_loops_eval.max(self.cfg.min_arl_loops);
        for loop_idx in 0..max_loops {
            let rows = active_indices.len();
            if rows == 0 {
                break;
            }
            let active_idx_dev = if loop_idx > 0 {
                Some(i32_slice_to_buf(&active_indices))
            } else {
                None
            };
            let mut z_cur = z_active;
            for (b_idx, blk) in self.blocks.iter_mut().enumerate() {
                let (z_s1, st1_c) = if loop_idx == 0 {
                    blk.stage1
                        .forward_seq(&z_cur, rows, 0, &mut wbs[b_idx], false)
                } else {
                    let loop0_ct = loop0_st1_caches[b_idx].as_causal_tape(
                        &tape,
                        self.cfg.n_heads,
                        self.cfg.head_dim,
                    );
                    blk.stage1.forward_loop_ge1(
                        &z_cur,
                        rows,
                        loop_idx,
                        &loop0_ct,
                        &active_indices,
                        active_idx_dev.as_ref().unwrap(),
                    )
                };
                let (z_s2, _) = blk.stage2.forward(
                    &z_s1,
                    &st1_c.mem_out,
                    &mut used_histories[b_idx],
                    rows,
                    false,
                );
                if loop_idx == 0 {
                    loop0_st1_caches.push(st1_c);
                }
                z_cur = z_s2;
            }
            let eff_tau = if loop_idx + 1 == max_loops {
                2.0
            } else {
                tau_exit
            };
            let (next_global, surv_pos, next_alphas, _) = self.stage3.forward_loop_end(
                &z_cur,
                &mut committed_y,
                &active_indices,
                active_alphas.as_deref(),
                loop_idx,
                eff_tau,
            );
            active_indices = next_global;
            active_alphas = next_alphas;
            if active_indices.is_empty() || loop_idx + 1 == max_loops {
                break;
            }
            for uh in &mut used_histories {
                *uh = compact_rows(uh, &surv_pos, ne);
            }
            z_active = compact_rows(&z_cur, &surv_pos, d3);
        }

        let last_st1 = loop0_st1_caches.pop().expect("must have >= 1 block");
        let train_logits = {
            let ct = last_st1.as_causal_tape(&tape, self.cfg.n_heads, self.cfg.head_dim);
            let (_, dc) = self.de_ice.forward_train_inner(
                &committed_y,
                DeIceWbSource::CausalTape(ct),
                &tape,
                true,
            );
            dc.byte_logits_saved.unwrap().to_vec()
        };
        (tape, committed_y, last_st1, train_logits)
    }
}

pub fn run_gate_g4_6(cfg: &Galois04Config) -> GateReport {
    let t0 = Instant::now();
    let sample = load_open_utf8_sample(512, 512);
    let mut eng = Galois04Engine::new(cfg.clone(), 0x0406_2026);
    let live_params = eng.actual_total_unique_params();
    let est_params = cfg.estimate_params_and_vram().total_unique_params;

    // Also benchmark multi-sequence parallel batching (`B = 8` sequences in 1 GPU sweep)
    let batch_samples: Vec<Vec<u8>> = (0..8)
        .map(|b| load_open_utf8_sample(1024, 1024 + b * 1024))
        .collect();

    let first = eng.train_step(&sample, 4e-3, 1.5e-3, 0.45);
    let mut last = first.val_bpb_equiv;
    for _ in 1..14 {
        let m = eng.train_step(&sample, 4e-3, 1.5e-3, 0.45);
        last = m.val_bpb_equiv;
    }

    // Warmup + timed batched sweep
    eng.zero_grad();
    let _ = eng.forward_backward_accum_batch(&batch_samples, 0.45, false);
    let _ = eng.step_optimizers(2e-3, 1e-3, 0.01, 1.0, 1.0);
    backend::sync();

    let t_batched = Instant::now();
    let mut batched_bytes = 0usize;
    for _ in 0..4 {
        eng.zero_grad();
        let mb = eng.forward_backward_accum_batch(&batch_samples, 0.45, false);
        let _ = eng.step_optimizers(2e-3, 1e-3, 0.01, 1.0, 1.0);
        batched_bytes += mb.n_bytes;
    }
    backend::sync();
    let train_kb_s = (batched_bytes as f64 / 1024.0) / t_batched.elapsed().as_secs_f64().max(1e-6);

    let t_dec = Instant::now();
    let (eval_bpb, mean_depth, decoded) = eng.eval_sequence(&sample, 0.45, true);
    backend::sync();
    let eval_kb_s = (decoded.len() as f64 / 1024.0) / t_dec.elapsed().as_secs_f64().max(1e-6);

    let passed = live_params == est_params
        && first.loops_executed >= 2
        && mean_depth >= 2.0
        && last.is_finite()
        && eval_bpb.is_finite()
        && last < first.val_bpb_equiv * 0.72
        && !decoded.is_empty();

    GateReport {
        gate_id: "G4-6",
        title: "Iso-Wallclock Convergence vs Galois-03",
        passed,
        metrics_summary: format!(
            "{} blks ({:.2}M exact), bpb {:.3}->{:.3} (eval={:.3}), ARL_depth={:.2}, batched_train={:.1} KB/s, decode={:.1} KB/s",
            cfg.trunk_blocks,
            live_params as f64 / 1e6,
            first.val_bpb_equiv,
            last,
            eval_bpb,
            mean_depth,
            train_kb_s,
            eval_kb_s
        ),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

pub fn run_gate_g4_7(cfg: &Galois04Config) -> GateReport {
    let t0 = Instant::now();
    let mut eng = Galois04Engine::new(cfg.clone(), 0x0407_2026);
    let seq_a = load_open_utf8_sample(1024, 256);
    let alt_tail = load_open_utf8_sample(1024, 5120);

    let (init_bpb, _) = eng.eval_batch(&[seq_a.clone()], 0.45);
    let (tape_a, y_a, st1_a, train_logits_a) = eng.causal_probe_single(&seq_a, 0.35);
    let np_a = tape_a.phrase_spans.len();
    assert!(np_a >= 6, "G4-7 sample must produce >= 6 phrases");
    let p_cut = np_a / 2;
    let split_byte_1 = tape_a.phrase_spans[p_cut].byte_start + tape_a.phrase_spans[p_cut].byte_len;
    let split_byte_2 =
        tape_a.phrase_spans[p_cut + 1].byte_start + tape_a.phrase_spans[p_cut + 1].byte_len;

    // 1. Adversarial suffix replacement right after `p_cut`: must NOT affect `0..=p_cut` or predicted `p_cut + 1`!
    let mut seq_b = seq_a[..split_byte_1].to_vec();
    seq_b.extend_from_slice(&alt_tail[..alt_tail.len().min(512)]);
    assert_ne!(&seq_a[split_byte_1..], &seq_b[split_byte_1..]);

    let (tape_b, y_b, st1_b, _) = eng.causal_probe_single(&seq_b, 0.35);
    let spans_match = tape_b.phrase_spans.len() > p_cut
        && tape_a.phrase_spans[..=p_cut] == tape_b.phrase_spans[..=p_cut];

    let d3 = cfg.d3_phrase;
    let ya_vec = y_a.to_vec();
    let yb_vec = y_b.to_vec();
    let pref_elems = (p_cut + 1) * d3;
    let max_diff_y = ya_vec[..pref_elems]
        .iter()
        .zip(yb_vec[..pref_elems].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    let mut y_cut_a = Buf::zeros(d3);
    let mut y_cut_b = Buf::zeros(d3);
    y_cut_a.copy_range_from(0, &y_a, p_cut * d3, d3);
    y_cut_b.copy_range_from(0, &y_b, p_cut * d3, d3);

    let ct_a = st1_a.as_causal_tape(&tape_a, cfg.n_heads, cfg.head_dim);
    let ct_b = st1_b.as_causal_tape(&tape_b, cfg.n_heads, cfg.head_dim);
    let end_w_a = tape_a.phrase_spans[p_cut].word_start + tape_a.phrase_spans[p_cut].word_len;
    let end_w_b = tape_b.phrase_spans[p_cut].word_start + tape_b.phrase_spans[p_cut].word_len;
    let (next_logits_a, next_bytes_a) = eng.de_ice.decode_next_phrase_with_logits(
        &eng.ice,
        &y_cut_a,
        DeIceWbSource::CausalTape(ct_a),
        p_cut as i32,
        Some((&seq_a[..split_byte_1], &tape_a.word_spans[..end_w_a])),
    );
    let (next_logits_b, next_bytes_b) = eng.de_ice.decode_next_phrase_with_logits(
        &eng.ice,
        &y_cut_b,
        DeIceWbSource::CausalTape(ct_b),
        p_cut as i32,
        Some((&seq_b[..split_byte_1], &tape_b.word_spans[..end_w_b])),
    );
    let max_diff_next_logits = if next_logits_a.len() == next_logits_b.len() {
        next_logits_a
            .iter()
            .zip(next_logits_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    } else {
        f32::INFINITY
    };

    // 2. Teacher-forced `forward_train` prefix logits invariance BOTH at phrase boundary (`0..split_byte_2`)
    //    AND mid-phrase / mid-word (`0..=mid_byte`) when mutating all subsequent bytes!
    let mut seq_c = seq_a[..split_byte_2].to_vec();
    seq_c.extend_from_slice(&alt_tail[..alt_tail.len().min(512)]);
    let (tape_c, _, _, train_logits_c) = eng.causal_probe_single(&seq_c, 0.35);
    let spans_c_match = tape_c.phrase_spans.len() > p_cut + 1
        && tape_a.phrase_spans[..=p_cut + 1] == tape_c.phrase_spans[..=p_cut + 1];
    let logit_pref_elems = (split_byte_2 + 1) * 256;
    let max_diff_train_logits = train_logits_a[..logit_pref_elems]
        .iter()
        .zip(train_logits_c[..logit_pref_elems].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    // Mid-phrase UTF-8 boundary cut strictly inside `p_cut + 1` (proves 0.0% intra-phrase / intra-word byte lookahead!)
    let ps_target = tape_a.phrase_spans[p_cut + 1];
    let mut mid_byte = ps_target.byte_start + (ps_target.byte_len / 2).max(1);
    while mid_byte < split_byte_2 && (seq_a[mid_byte] & 0xC0) == 0x80 {
        mid_byte += 1;
    }
    if mid_byte >= split_byte_2 {
        mid_byte = ps_target.byte_start;
    }
    let mut seq_d = seq_a[..mid_byte].to_vec();
    seq_d.extend_from_slice(&alt_tail[..alt_tail.len().min(512)]);
    assert_ne!(&seq_a[mid_byte..], &seq_d[mid_byte..]);
    let (_, _, _, train_logits_d) = eng.causal_probe_single(&seq_d, 0.35);
    let mid_logit_elems = (mid_byte + 1) * 256;
    let max_diff_mid_logits = train_logits_a[..mid_logit_elems]
        .iter()
        .zip(train_logits_d[..mid_logit_elems].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    let cos_vec = |a: &[f32], b: &[f32]| -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
    };
    let cos_y = cos_vec(&ya_vec[..pref_elems], &yb_vec[..pref_elems]);
    let cos_next = if next_logits_a.len() == next_logits_b.len() {
        cos_vec(&next_logits_a, &next_logits_b)
    } else {
        0.0
    };
    let cos_tf = cos_vec(
        &train_logits_a[..logit_pref_elems],
        &train_logits_c[..logit_pref_elems],
    );
    let cos_mid = cos_vec(
        &train_logits_a[..mid_logit_elems],
        &train_logits_d[..mid_logit_elems],
    );
    backend::sync();

    // BF16 Tensor-Core 7-bit mantissa (`1 ULP ~ 3.9e-3`): cuBLAS M-tile Split-K differs by ~1..3e-3 (`cos >= 0.99995`),
    // whereas any real future-token leakage drops `cos` below `0.95` and blows up `max_diff > 0.5`.
    // At untrained random init, greedy argmax across 256 nearly-uniform byte logits can hit a <1e-2 BF16 ULP tie.
    let next_bytes_iso = next_bytes_a.len() == next_bytes_b.len()
        && next_logits_a.len() == next_bytes_a.len() * 256
        && next_bytes_a
            .iter()
            .zip(next_bytes_b.iter())
            .enumerate()
            .all(|(t, (&ba, &bb))| {
                ba == bb
                    || (next_logits_a[t * 256 + ba as usize] - next_logits_a[t * 256 + bb as usize])
                        .abs()
                        < 3.5e-2
            });
    let passed = spans_match
        && spans_c_match
        && next_bytes_iso
        && cos_y > 0.99995
        && cos_next > 0.99995
        && cos_tf > 0.99995
        && cos_mid > 0.99995
        && max_diff_y < 2.0e-2
        && max_diff_next_logits < 3.5e-2
        && max_diff_train_logits < 3.5e-2
        && max_diff_mid_logits < 3.5e-2
        && (7.2..=10.5).contains(&init_bpb);

    GateReport {
        gate_id: "G4-7",
        title: "Strict Causal Zero-Future-Leakage",
        passed,
        metrics_summary: format!(
            "spans_iso={}, cos(y/next/tf/mid)={:.6}/{:.6}/{:.6}/{:.6}, max|d(next/tf/mid)|={:.2e}/{:.2e}/{:.2e}, init_bpb={:.3}",
            spans_match && spans_c_match,
            cos_y,
            cos_next,
            cos_tf,
            cos_mid,
            max_diff_next_logits,
            max_diff_train_logits,
            max_diff_mid_logits,
            init_bpb
        ),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

pub fn run_all_gates(preset: &str) -> bool {
    let Some(cfg) = Galois04Config::from_preset(preset) else {
        eprintln!(
            "[galois-04] unknown preset '{preset}' (expected: mini | base-200m | gate | base-1b)"
        );
        return false;
    };
    cfg.validate_invariants()
        .expect("Galois-04 invariant check failed");
    println!(
        "=== Running Galois-04 Verification Suite (G4-0..G4-7) on preset '{}' ({}) ===",
        cfg.preset,
        backend::backend_name()
    );
    let reports = vec![
        super::ice::run_gate_g4_0(&cfg),
        super::trunk_stage1::run_gate_g4_1(&cfg),
        super::trunk_stage2::run_gate_g4_2(&cfg),
        super::trunk_stage2::run_gate_g4_3(&cfg),
        super::trunk_stage3::run_gate_g4_4(&cfg),
        super::de_ice::run_gate_g4_5(&cfg),
        run_gate_g4_6(&cfg),
        run_gate_g4_7(&cfg),
    ];
    let mut n_pass = 0usize;
    for rep in &reports {
        rep.print_line();
        if rep.passed {
            n_pass += 1;
        }
    }
    println!(
        "=== Galois-04 Gates Summary: {}/{} PASSED (VRAM used: {:.1} MiB) ===",
        n_pass,
        reports.len(),
        backend::vram_used_mb()
    );
    n_pass == reports.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v04::galois_04::types::ParamKind;

    #[test]
    fn explicit_param_kind_preserves_gal04ck3_optimizer_layout() {
        for preset in ["mini", "base-200m", "gate"] {
            let cfg = Galois04Config::from_preset(preset).expect("valid preset");
            let ne = cfg.n_routed_experts;
            let inter = cfg.moe_inter_dim;
            let d3 = cfg.d3_phrase;
            let mut eng = Galois04Engine::new(cfg, 0x2026_0400);

            let mut params = Vec::new();
            eng.ice.collect_params(&mut params);
            for blk in &mut eng.blocks {
                blk.collect_params(&mut params);
            }
            eng.stage3.collect_params(&mut params);
            eng.de_ice.collect_params(&mut params);

            assert_eq!(params.len(), eng.optim_slots.len());
            for (idx, (p, slot)) in params.iter().zip(eng.optim_slots.iter()).enumerate() {
                assert_eq!(p.w.len(), p.rows * p.cols, "preset={preset} idx={idx}");
                // Old shape heuristic where fake `rows: 1` existed on embedding/dw_conv tables:
                let was_fake_row1 = matches!(p.kind, ParamKind::VectorAdamW)
                    && (p.rows == 256 || p.rows == 272 || p.rows == 17);
                let legacy_muon = !was_fake_row1 && p.rows >= 16 && p.cols >= 16;
                let legacy_groups = if (p.rows == ne * 2 * inter && p.cols == d3)
                    || (p.rows == ne * d3 && p.cols == inter)
                {
                    ne
                } else {
                    1
                };
                match slot {
                    ParamOptimSlot::VFreeRcMuon(muon) => {
                        assert!(legacy_muon, "preset={preset} idx={idx} unexpected Muon");
                        assert_eq!(muon.n_groups, legacy_groups, "preset={preset} idx={idx}");
                        assert_eq!(muon.n_params, p.rows * p.cols);
                    }
                    ParamOptimSlot::VectorAdamW { m, v } => {
                        assert!(!legacy_muon, "preset={preset} idx={idx} unexpected AdamW");
                        assert_eq!(m.len(), p.rows * p.cols);
                        assert_eq!(v.len(), p.rows * p.cols);
                    }
                }
            }
        }
    }
}
