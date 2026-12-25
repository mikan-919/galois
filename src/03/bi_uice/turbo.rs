//! `Bi-UICE Turbo` (`v0.2` — `src/next/bi_uice/turbo.rs`):
//! True Two-Scale Hierarchical Diffusion Language Model combining:
//!   1. **Pillar 1 — Block-Diagonal Parallel Elastic Intra-Clause Byte Diffusion (`MAX_CLAUSE_BYTES = 32`)**:
//!      - Replaces sequential byte-by-byte surface autoregression (`Tier2Right -> Tier1Right`) with:
//!        * Clause-Level Block-Boundary 128-Slot `U-MES-KV` (`O(1)` past-block exact entity recall, `0` `TreeBatch` needed at decode),
//!        * Elastic Clause Byte-Length Predictor (`\hat{L}_m \in \{1, \dots, 32\}` preserving slot-shift-free `\Delta\text{bytes} \neq 0`),
//!        * 8-Subslot Macro-Fiber Unpacker + 1-Warp-Per-(Clause, Head) Fused RoPE $32 \times 32$ Unmasked Bidirectional Diffuser,
//!        * 100% GPU Low-Confidence + `Utf8Dfa` Remasking (`S_surf = 1..2`) & Final RFC-3629 `Utf8Dfa` Codepoint Projection.
//!   2. **Pillar 2 — Exact `(S^3_2)^B` Geodesic SLERP Flow & Lie-Algebraic Spin-Shortcut Self-Distillation**:
//!      - Continuous `(t_m, d_m)` Fourier time-and-step-size conditioning + exact quaternion-block SLERP paths
//!        `z_m(t) = slerp2(e_m, \mu_j; t)` + 2-half-step `= 1`-full-step Spin-Shortcut consistency loss `\mathcal{L}_{\mathrm{shortcut}}`.
//!   3. **Pillar 3 — `O(1)` Bank Exact-Commit Multi-Block Jacobi Wavefront Pipeline**:
//!      - Batches `K_wave` pipeline stages at `batch = 1` so every retired block finishes its final sweep against
//!        its exact causally committed past bank while saturating `sm_120` Tensor Cores.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::super::galois_02::blocks::{clone_buf, shift_right_per_seq, shift_right_per_seq_bwd};
use super::super::galois_02::cutter::{TreeBatch, UTF8_DFA};
use super::super::galois_02::ffi::{self as g02_ffi, G02RawDev, TreeBatchDev};
use super::super::galois_02::spec::{resolve_preset, G02Param, Galois02Spec};
use super::super::galois_02::tier1_char::Tier1Wing;
use super::super::galois_02::tier2_word::Tier2Wing;
use super::super::gopa::ffi as gopa_ffi;
use super::super::gopa::sigreg::{
    audit_representation_health, compute_dual_sigreg_loss, sample_unit_directions,
    RepresentationHealth, SIGREG_NUM_DIRS,
};
use super::ffi::{self, BiRawDev, BlockUmesTape};
use super::mask_sched::{BlockCanvasLayout, CorruptionPattern, BI_DEFAULT_W_BLK, BI_MAX_W_BLK};
use super::model::BiUiceTier3Trunk;

pub const TURBO_CLAUSE_MAX_BYTES: usize = 32;
pub const TURBO_SUBSLOTS: usize = 8;
pub const TURBO_TD_FEATS: usize = 16;
pub const BI_UICE_TURBO_CKPT_MAGIC: &[u8; 8] = b"BIUICET2";
pub const BI_UICE_TURBO_CKPT_VERSION: u32 = 3;
pub const TURBO_PHASE4_ROWS: usize = 4 + 3 * 256;

#[derive(Clone, Debug)]
pub struct TurboBlockGenDetail {
    pub full_bytes: Vec<u8>,
    pub free_clauses: Vec<String>,
    pub free_byte_lens: Vec<usize>,
    pub anchor_text: String,
    pub n_anchor_macros: usize,
    pub elapsed_ms: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct BiUiceTurboHyperParams {
    pub w_blk: usize,             // default 32 macro-clauses (~487 B), max 64
    pub s_rev_infer: usize,       // default 2 (or 1 in 1+1 Flash mode!)
    pub s_surf_infer: usize,      // default 2 (or 1 in 1+1 Flash mode!)
    pub remask_ratio: f32, // default 0.30 fraction of lowest-confidence bytes remasked on Sweep 1->2
    pub k_hyp: usize,      // default 4 Spin(4) operator modes
    pub tau_op: f32,       // 0.25
    pub delta_ok: f32,     // 0.35 geodesic squared distance threshold for confidence BCE
    pub p_self_cond: f32,  // 0.50 self-conditioning probability on non-shortcut steps
    pub p_shortcut: f32, // 0.25 probability of Spin-Shortcut 2-half-step = 1-full-step distillation
    pub p_mask_seam_prefix3: f32, // 0.60 probability of masking cross-clause 3-byte seam in training
    pub lambda_rev: f32,          // 1.00 multi-mode L_op weight
    pub lambda_shortcut: f32,     // 0.50 Spin-Shortcut geodesic self-consistency weight
    pub lambda_bal: f32,          // 0.05 mode balance weight
    pub lambda_conf: f32,         // 0.20 confidence BCE weight
    pub lambda_sig: f32,          // 0.05 SIGReg Epps-Pulley quadrature weight
    pub lambda_len: f32,          // 0.35 elastic clause byte-length CE weight
    pub lambda_byte_diff: f32,    // 1.00 parallel intra-clause discrete byte diffusion CE weight
}

impl Default for BiUiceTurboHyperParams {
    fn default() -> Self {
        Self {
            w_blk: BI_DEFAULT_W_BLK,
            s_rev_infer: 2,
            s_surf_infer: 2,
            remask_ratio: 0.30,
            k_hyp: 4,
            tau_op: 0.25,
            delta_ok: 0.35,
            p_self_cond: 0.30,
            p_shortcut: 0.125,
            p_mask_seam_prefix3: 0.60,
            lambda_rev: 1.00,
            lambda_shortcut: 0.50,
            lambda_bal: 0.05,
            lambda_conf: 0.20,
            lambda_sig: 0.05,
            lambda_len: 0.35,
            lambda_byte_diff: 1.00,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct BiUiceTurboStepStats {
    pub total_loss: f64,
    pub byte_diff_nll_per_tok: f64,
    pub len_ce_nll: f64,
    pub approx_bpb: f64,
    pub l_op_rev: f64,
    pub l_shortcut: f64,
    pub l_conf: f64,
    pub l_sigreg: f64,
    pub used_shortcut: bool,
    pub used_self_cond: bool,
    pub avg_b_per_macro: f64,
    pub rep_health: Option<RepresentationHealth>,
}

// =============================================================================
// 1. Continuous `(t_m, d_m)` Fourier Time & Step-Size Conditioner (`Pillar 2`)
// =============================================================================

pub struct SpinTimeStepConditioner {
    pub d_hid: usize,
    pub d3: usize,
    pub w_td1: G02Param, // [d_hid, 16]
    pub w_td2: G02Param, // [d3, d_hid]
}

pub struct SpinTimeStepTape {
    pub feats: Buf,
    pub h_pre: Buf,
    pub h_act: Buf,
}

impl SpinTimeStepConditioner {
    pub fn new(d3: usize, rng: &mut Rng) -> Self {
        let d_hid = 64usize;
        let s1 = 1.0 / (TURBO_TD_FEATS as f32).sqrt();
        let s2 = 0.25 / (d_hid as f32).sqrt();
        Self {
            d_hid,
            d3,
            w_td1: G02Param::matrix(d_hid, TURBO_TD_FEATS, s1, rng),
            w_td2: G02Param::matrix(d3, d_hid, s2, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([&self.w_td1, &self.w_td2]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([&mut self.w_td1, &mut self.w_td2]);
    }

    pub fn build_fourier_features(t_slice: &[f32], d_slice: &[f32]) -> Buf {
        assert_eq!(t_slice.len(), d_slice.len());
        let n = t_slice.len();
        let mut f = vec![0.0f32; n * TURBO_TD_FEATS];
        let pi = std::f32::consts::PI;
        for i in 0..n {
            let t = t_slice[i].clamp(0.0, 1.0);
            let d = d_slice[i].clamp(0.0, 1.0);
            // Zero features on pinned/locked slots (t == 0) so pinned anchors get psi == 0!
            if t <= 1e-6 {
                continue;
            }
            let base = i * TURBO_TD_FEATS;
            f[base + 0] = t;
            f[base + 1] = d;
            f[base + 2] = (pi * t).sin();
            f[base + 3] = (pi * t).cos();
            f[base + 4] = (2.0 * pi * t).sin();
            f[base + 5] = (2.0 * pi * t).cos();
            f[base + 6] = (4.0 * pi * t).sin();
            f[base + 7] = (4.0 * pi * t).cos();
            f[base + 8] = (pi * d).sin();
            f[base + 9] = (pi * d).cos();
            f[base + 10] = (2.0 * pi * d).sin();
            f[base + 11] = (2.0 * pi * d).cos();
            f[base + 12] = (4.0 * pi * d).sin();
            f[base + 13] = (4.0 * pi * d).cos();
            f[base + 14] = t * (1.0 - t);
            f[base + 15] = t - d;
        }
        Buf::from_slice(&f)
    }

    pub fn forward(
        &self,
        t_slice: &[f32],
        d_slice: &[f32],
        keep_tape: bool,
    ) -> (Buf, Option<SpinTimeStepTape>) {
        let rows = t_slice.len();
        let feats = Self::build_fourier_features(t_slice, d_slice);
        let h_pre = backend::linear(&feats, &self.w_td1.w, rows, TURBO_TD_FEATS, self.d_hid);
        let h_act = backend::relu2(&h_pre);
        let psi = backend::linear(&h_act, &self.w_td2.w, rows, self.d_hid, self.d3);
        let tape = if keep_tape {
            Some(SpinTimeStepTape {
                feats,
                h_pre,
                h_act,
            })
        } else {
            None
        };
        (psi, tape)
    }

    pub fn forward_gpu(&self, t_buf: &Buf, d_buf: &Buf, rows: usize) -> Buf {
        let feats = ffi::turbo_fourier_td_gpu(t_buf, d_buf, rows);
        let h_pre = backend::linear(&feats, &self.w_td1.w, rows, TURBO_TD_FEATS, self.d_hid);
        let h_act = backend::relu2(&h_pre);
        backend::linear(&h_act, &self.w_td2.w, rows, self.d_hid, self.d3)
    }

    pub fn forward_gpu_with_tape(
        &self,
        t_buf: &Buf,
        d_buf: &Buf,
        rows: usize,
        keep_tape: bool,
    ) -> (Buf, Option<SpinTimeStepTape>) {
        let feats = ffi::turbo_fourier_td_gpu(t_buf, d_buf, rows);
        let h_pre = backend::linear(&feats, &self.w_td1.w, rows, TURBO_TD_FEATS, self.d_hid);
        let h_act = backend::relu2(&h_pre);
        let psi = backend::linear(&h_act, &self.w_td2.w, rows, self.d_hid, self.d3);
        let tape = if keep_tape {
            Some(SpinTimeStepTape {
                feats,
                h_pre,
                h_act,
            })
        } else {
            None
        };
        (psi, tape)
    }

    pub fn backward(&mut self, dpsi: &Buf, tp: &SpinTimeStepTape, rows: usize) {
        let dh_act = backend::linear_backward(
            dpsi,
            &tp.h_act,
            &self.w_td2.w,
            &mut self.w_td2.g,
            rows,
            self.d_hid,
            self.d3,
        );
        let dh_pre = backend::relu2_backward(&tp.h_pre, &dh_act);
        let _dfeats = backend::linear_backward(
            &dh_pre,
            &tp.feats,
            &self.w_td1.w,
            &mut self.w_td1.g,
            rows,
            TURBO_TD_FEATS,
            self.d_hid,
        );
    }
}

// =============================================================================
// 2. Geodesic SLERP Block Corruption Sampler (`(S^3_2)^B` Geodesics)
// =============================================================================

pub struct SampledGeodesicCorruption {
    pub z_corrupt: Buf,
    pub c_init: Buf,
    pub t_vec: Vec<f32>,
    pub d_vec: Vec<f32>,
    pub d_half_vec: Vec<f32>,
    pub mu_canvas: Buf,
    pub t_buf: Buf,
    pub d_buf: Buf,
    pub d_half_buf: Buf,
    pub loss_weight_mask: Buf,
    pub valid_slot_mask: Buf,
    pub is_shortcut_step: bool,
}

pub fn sample_geodesic_slerp_corruption(
    e_target_canvas_sg: &Buf,
    mu_sph_buf: &Buf,
    layout: &BlockCanvasLayout,
    d3: usize,
    seed: u64,
    p_shortcut: f32,
    force_pattern: Option<CorruptionPattern>,
    force_shortcut: Option<bool>,
) -> SampledGeodesicCorruption {
    let mut rng = Rng::new(seed);
    let n_blks = layout.n_blks_tot;
    let w_blk = layout.w_blk;
    let n_rows = n_blks * w_blk;
    let b_q = d3 / 4;

    let is_shortcut_step = force_shortcut.unwrap_or_else(|| rng.uniform_f32() < p_shortcut);
    let mu_canvas = ffi::tile_mu_canvas_gpu(mu_sph_buf, n_blks, w_blk, d3);

    let mut t_vec = vec![0.0f32; n_rows];
    let mut d_vec = vec![0.0f32; n_rows];
    let mut d_half_vec = vec![0.0f32; n_rows];
    let mut c_init = vec![1.0f32; n_rows];
    let mut loss_w = vec![0.0f32; n_rows];
    let mut valid_m = vec![0.0f32; n_rows];

    for g in 0..n_blks {
        let vlen = layout.blk_valid_len[g] as usize;
        if vlen == 0 {
            continue;
        }

        let mut span_mode = 0u8; // 0 = pattern, 1 = prefix-only span, 2 = prefix+suffix span
        let pat = if let Some(fp) = force_pattern {
            fp
        } else {
            let u = rng.uniform_f32();
            if u < 0.18 && vlen >= 3 {
                span_mode = 1;
                CorruptionPattern::P1ClippedSubset
            } else if u < 0.36 && vlen >= 4 {
                span_mode = 2;
                CorruptionPattern::P2TrailingAnchorBackward
            } else if u < 0.66 {
                CorruptionPattern::P1ClippedSubset
            } else if u < 0.82 {
                CorruptionPattern::P2TrailingAnchorBackward
            } else {
                CorruptionPattern::P3FullBlockScratch
            }
        };

        // Sample trajectory step size d in {1.0, 0.5, 0.25} (or {1.0, 0.5} on shortcut steps so d_half = d/2 >= 0.25)
        let (t_blk, d_blk) = if is_shortcut_step {
            if rng.uniform_f32() < 0.65 {
                (1.0f32, 1.0f32) // 2 half-steps of 0.5 == 1 full-step of 1.0!
            } else {
                (0.5f32, 0.5f32) // 2 quarter-steps of 0.25 == 1 half-step of 0.5!
            }
        } else {
            let u = rng.uniform_f32();
            let d_pick = if u < 0.40 {
                1.0f32
            } else if u < 0.75 {
                0.5f32
            } else {
                0.25f32
            };
            // Sample on-grid or continuous time t >= d_pick (preserve exact 0.55 RNG stream when force_pattern.is_some()!)
            let t1_prob = if force_pattern.is_some() { 0.55 } else { 0.72 };
            let t_pick = if span_mode > 0 || d_pick >= 0.99 || rng.uniform_f32() < t1_prob {
                1.0f32
            } else if d_pick >= 0.49 {
                0.5f32
            } else {
                let k = 1 + ((rng.next_u64() as usize) % 4);
                (k as f32) * 0.25f32
            };
            (t_pick, d_pick)
        };

        let u_rate = 0.35 + 0.60 * rng.uniform_f32();
        let anchor_tail = if vlen > 3 {
            let max_t = (vlen / 3).min(8).max(1);
            1 + ((rng.next_u64() as usize) % max_t)
        } else {
            1usize.min(vlen.saturating_sub(1))
        };
        let prefix_keep = if span_mode > 0 && vlen > 2 {
            let max_p = (vlen / 2).min(8).max(1);
            1 + ((rng.next_u64() as usize) % max_p)
        } else {
            0usize
        };
        let suffix_keep = if span_mode == 2 && vlen > prefix_keep + 2 {
            let rem = (vlen - prefix_keep - 1).min(7).max(1);
            1 + ((rng.next_u64() as usize) % rem)
        } else {
            0usize
        };
        let p2_prefix = if matches!(pat, CorruptionPattern::P2TrailingAnchorBackward)
            && span_mode == 0
            && vlen >= 5
            && rng.uniform_f32() < 0.50
        {
            (1 + ((rng.next_u64() as usize) % 2)).min(vlen.saturating_sub(anchor_tail + 1))
        } else {
            0usize
        };

        let mut any_masked = false;
        for j in 0..vlen {
            let row = g * w_blk + j;
            valid_m[row] = 1.0;

            let is_masked_slot = if span_mode == 1 {
                j >= prefix_keep
            } else if span_mode == 2 {
                j >= prefix_keep && j < vlen.saturating_sub(suffix_keep)
            } else {
                match pat {
                    CorruptionPattern::P1ClippedSubset => rng.uniform_f32() < u_rate,
                    CorruptionPattern::P2TrailingAnchorBackward => {
                        j >= p2_prefix && j < vlen.saturating_sub(anchor_tail)
                    }
                    CorruptionPattern::P3FullBlockScratch => true,
                }
            };

            if is_masked_slot {
                any_masked = true;
                let tm = if is_shortcut_step || span_mode > 0 {
                    t_blk
                } else if matches!(pat, CorruptionPattern::P1ClippedSubset)
                    && force_pattern.is_some()
                    && rng.uniform_f32() < 0.5
                {
                    (0.25 + 0.75 * rng.uniform_f32()).max(d_blk.min(1.0))
                } else if matches!(pat, CorruptionPattern::P1ClippedSubset)
                    && force_pattern.is_none()
                    && rng.uniform_f32() < 0.25
                {
                    (0.25 + 0.75 * rng.uniform_f32()).max(d_blk.min(1.0))
                } else {
                    t_blk
                };
                let dm = d_blk.min(tm);
                t_vec[row] = tm;
                d_vec[row] = dm;
                d_half_vec[row] = 0.5 * dm;
                c_init[row] = (1.0 - tm).clamp(0.0, 0.90);
                loss_w[row] = 0.5 + tm;
            }
        }

        if !any_masked && vlen > 0 {
            let row = g * w_blk;
            t_vec[row] = 1.0;
            d_vec[row] = if is_shortcut_step { 1.0 } else { d_blk };
            d_half_vec[row] = 0.5 * d_vec[row];
            c_init[row] = 0.0;
            loss_w[row] = 1.5;
        }
    }

    let t_buf = Buf::from_slice(&t_vec);
    let d_buf = Buf::from_slice(&d_vec);
    let d_half_buf = Buf::from_slice(&d_half_vec);
    let z_corrupt = ffi::slerp2_fwd(e_target_canvas_sg, &mu_canvas, &t_buf, n_rows, b_q);

    SampledGeodesicCorruption {
        z_corrupt,
        c_init: Buf::from_slice(&c_init),
        t_vec,
        d_vec,
        d_half_vec,
        mu_canvas,
        t_buf,
        d_buf,
        d_half_buf,
        loss_weight_mask: Buf::from_slice(&loss_w),
        valid_slot_mask: Buf::from_slice(&valid_m),
        is_shortcut_step,
    }
}

// =============================================================================
// 3. Clause-32 Parallel Discrete Byte Diffusion Batch Packer (`Pillar 1`)
// =============================================================================

pub struct ClauseByteCanvasBatch {
    pub n_clauses: usize,
    pub total_bytes_covered: usize,
    pub n_act_pad: usize,
    pub clause_lens_host: Vec<i32>,
    pub clause_lens_dev: BiRawDev,
    pub targets_u8_dev: BiRawDev,
    pub tok_ids_u16_dev: BiRawDev,
    pub seam_prev3_u16_dev: BiRawDev,
    pub slot_weights_buf: Buf,
    pub clause_b_offs_dev: BiRawDev,
    pub compact_meta_i32_dev: BiRawDev,
    pub compact_tok_u16_dev: BiRawDev,
    pub compact_targets_u8_dev: BiRawDev,
    pub compact_weights_buf: Buf,
    pub blind_len_weights_buf: Buf,
    pub seq_macro_offs_dev: BiRawDev,
    pub identity_macro_offs_dev: BiRawDev,
}

impl ClauseByteCanvasBatch {
    #[allow(clippy::too_many_arguments)]
    fn pack_from_host(
        nm: usize,
        total_covered: usize,
        clause_lens: Vec<i32>,
        targets_u8: &[u8],
        tok_ids_u16: &[u16],
        seam_prev3: &[u16],
        slot_weights: &[f32],
        seq_macro_offs: &[i32],
    ) -> Self {
        let n_act_pad = ((total_covered + 7) & !7).max(8);
        let mut clause_b_offs = Vec::with_capacity(nm + 1);
        let mut compact_meta = vec![-1i32; n_act_pad];
        let mut compact_tok = vec![256u16; n_act_pad];
        let mut compact_tgt = vec![0u8; n_act_pad];
        let mut compact_w = vec![0.0f32; n_act_pad];
        let mut blind_len_w = vec![1.0f32; nm];

        let mut cur_off = 0usize;
        for m in 0..nm {
            clause_b_offs.push(cur_off as i32);
            let l_m = (clause_lens[m] as usize).clamp(1, TURBO_CLAUSE_MAX_BYTES);
            let lm1 = (l_m - 1) as i32;
            let mut any_vis = false;
            for b in 0..l_m {
                let src = m * TURBO_CLAUSE_MAX_BYTES + b;
                let dst = cur_off + b;
                let tid = tok_ids_u16[src];
                if tid < 256 {
                    any_vis = true;
                }
                compact_meta[dst] = ((m as i32) << 10) | (lm1 << 5) | (b as i32);
                compact_tok[dst] = tid;
                compact_tgt[dst] = targets_u8[src];
                compact_w[dst] = slot_weights[src];
            }
            if any_vis {
                blind_len_w[m] = 0.15;
            }
            cur_off += l_m;
        }
        clause_b_offs.push(cur_off as i32);
        debug_assert_eq!(cur_off, total_covered);

        let id_offs: Vec<i32> = (0..=(nm as i32)).collect();
        Self {
            n_clauses: nm,
            total_bytes_covered: total_covered,
            n_act_pad,
            clause_lens_dev: BiRawDev::from_i32(&clause_lens),
            clause_lens_host: clause_lens,
            targets_u8_dev: BiRawDev::from_u8(targets_u8),
            tok_ids_u16_dev: BiRawDev::from_u16(tok_ids_u16),
            seam_prev3_u16_dev: BiRawDev::from_u16(seam_prev3),
            slot_weights_buf: Buf::from_slice(slot_weights),
            clause_b_offs_dev: BiRawDev::from_i32(&clause_b_offs),
            compact_meta_i32_dev: BiRawDev::from_i32(&compact_meta),
            compact_tok_u16_dev: BiRawDev::from_u16(&compact_tok),
            compact_targets_u8_dev: BiRawDev::from_u8(&compact_tgt),
            compact_weights_buf: Buf::from_slice(&compact_w),
            blind_len_weights_buf: Buf::from_slice(&blind_len_w),
            seq_macro_offs_dev: BiRawDev::from_i32(seq_macro_offs),
            identity_macro_offs_dev: BiRawDev::from_i32(&id_offs),
        }
    }
    /// Packs `TreeBatch` into `[total_macros, 32]` parallel discrete diffusion canvases.
    /// `fixed_mask_rate`:
    ///   - `None`: training mixture (`40%` full-scratch `r = 1.0` + `60%` partial `r ~ U[0.12, 0.98]` with clipped `1/r` weight)
    ///   - `Some(r)`: unbiased MDLM NELBO evaluation at exact mask rate `r in (0, 1]` with exact unclipped `1/r` weight!
    pub fn build(
        tb: &TreeBatch,
        seed: u64,
        p_mask_seam: f32,
        fixed_mask_rate: Option<f32>,
    ) -> Self {
        Self::build_with_block_mask(tb, seed, p_mask_seam, fixed_mask_rate, None, false, None)
    }

    /// Block-aware, antithetic-capable, zero-seam-leakage MDLM canvas builder (`v0.5`).
    /// Guarantees that intra-block `seam_prev3` NEVER exposes a byte that was masked (`tok_id == 256`)
    /// in the preceding clause of the active block, while preserving committed past-block boundary seams.
    pub fn build_with_block_mask(
        tb: &TreeBatch,
        seed: u64,
        p_mask_seam: f32,
        fixed_mask_rate: Option<f32>,
        w_blk_opt: Option<usize>,
        antithetic_flip: bool,
        pinned_clause_mask_opt: Option<&[bool]>,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let nm = tb.total_macros;
        let nb = tb.total_bytes;

        let mut clause_b_start = vec![nb; nm];
        let mut clause_b_end = vec![0usize; nm];
        let mut byte_to_macro = vec![0usize; nb];
        for b_idx in 0..nb {
            let c = tb.byte_to_char[b_idx] as usize;
            let w = tb.char_to_word[c] as usize;
            let m = tb.word_to_macro[w] as usize;
            byte_to_macro[b_idx] = m;
            if b_idx < clause_b_start[m] {
                clause_b_start[m] = b_idx;
            }
            if b_idx + 1 > clause_b_end[m] {
                clause_b_end[m] = b_idx + 1;
            }
        }

        let mut clause_seq_idx = vec![0usize; nm];
        let mut clause_seq_m0 = vec![0usize; nm];
        for s in 0..tb.batch_size {
            let m0 = tb.seq_macro_offs[s] as usize;
            let m1 = tb.seq_macro_offs[s + 1] as usize;
            for m in m0..m1 {
                clause_seq_idx[m] = s;
                clause_seq_m0[m] = m0;
            }
        }

        // Optional block-coherent training mask rates so Tier-3 sees uniform block visibility `1 - r_g` matching NELBO strata
        let mut blk_rates: BTreeMap<(usize, usize), (f32, f32)> = BTreeMap::new();
        if fixed_mask_rate.is_none() {
            if let Some(wb) = w_blk_opt {
                let wb_eff = wb.max(1);
                for s in 0..tb.batch_size {
                    let m0 = tb.seq_macro_offs[s] as usize;
                    let m1 = tb.seq_macro_offs[s + 1] as usize;
                    let n_b = (m1.saturating_sub(m0) + wb_eff - 1) / wb_eff;
                    for g_loc in 0..n_b {
                        let pair = if rng.uniform_f32() < 0.22 {
                            (1.0f32, 1.0f32)
                        } else {
                            let r = 0.12 + 0.86 * rng.uniform_f32();
                            (r, (1.0 / r).min(5.0))
                        };
                        blk_rates.insert((s, g_loc), pair);
                    }
                }
            }
        }

        let mut clause_lens = vec![1i32; nm];
        let mut targets_u8 = vec![0u8; nm * TURBO_CLAUSE_MAX_BYTES];
        let mut tok_ids_u16 = vec![256u16; nm * TURBO_CLAUSE_MAX_BYTES];
        let mut seam_prev3 = vec![256u16; nm * 3];
        let mut slot_weights = vec![0.0f32; nm * TURBO_CLAUSE_MAX_BYTES];
        let mut flat_byte_masked = vec![false; nb];
        let mut drop_seam = vec![false; nm];
        let mut total_covered = 0usize;

        for m in 0..nm {
            let bs = clause_b_start[m].min(nb);
            let be = clause_b_end[m].max(bs).min(nb);
            let mut raw_len = (be - bs).min(TURBO_CLAUSE_MAX_BYTES);
            // Ensure clean UTF-8 boundary if raw_len ever hit 32
            if be - bs > TURBO_CLAUSE_MAX_BYTES {
                while raw_len > 1 && (tb.flat_bytes[bs + raw_len] & 0xC0) == 0x80 {
                    raw_len -= 1;
                }
            }
            let l_m = raw_len.max(1);
            clause_lens[m] = l_m as i32;
            total_covered += l_m;

            for b in 0..l_m {
                if bs + b < nb {
                    targets_u8[m * TURBO_CLAUSE_MAX_BYTES + b] = tb.flat_bytes[bs + b];
                }
            }

            let is_pinned = pinned_clause_mask_opt.map_or(false, |pm| pm[m]);
            if is_pinned {
                drop_seam[m] = false;
                for b in 0..l_m {
                    let idx = m * TURBO_CLAUSE_MAX_BYTES + b;
                    tok_ids_u16[idx] = targets_u8[idx] as u16;
                    slot_weights[idx] = 0.0;
                    if bs + b < nb {
                        flat_byte_masked[bs + b] = false;
                    }
                }
                continue;
            }

            let (r_m, exact_mdlm_weight, force_seam_mask) = if let Some(fr) = fixed_mask_rate {
                let r = fr.clamp(0.05, 1.0);
                let seam_drop = p_mask_seam > 0.0 && rng.uniform_f32() < p_mask_seam;
                (r, 1.0 / r, seam_drop)
            } else if let Some(wb) = w_blk_opt {
                let s = clause_seq_idx[m];
                let g_loc = (m - clause_seq_m0[m]) / wb.max(1);
                let &(rb, wb_w) = blk_rates.get(&(s, g_loc)).unwrap_or(&(1.0, 1.0));
                let seam_drop = if rb >= 0.999 {
                    rng.uniform_f32() < p_mask_seam.max(0.5)
                } else {
                    rng.uniform_f32() < p_mask_seam
                };
                (rb, wb_w, seam_drop)
            } else if rng.uniform_f32() < 0.40 {
                (1.0f32, 1.0f32, rng.uniform_f32() < p_mask_seam.max(0.5))
            } else {
                let r = 0.12 + 0.86 * rng.uniform_f32();
                (r, (1.0 / r).min(5.0), rng.uniform_f32() < p_mask_seam)
            };
            drop_seam[m] = force_seam_mask;

            let n_slots = (l_m + 3) / 4;
            let mut masked_slots = 0usize;
            for q in 0..n_slots {
                let u_raw = rng.uniform_f32();
                let u_eff = if antithetic_flip { 1.0 - u_raw } else { u_raw };
                let is_m = if r_m >= 0.999 { true } else { u_eff < r_m };
                if is_m {
                    masked_slots += 1;
                }
                let b_lo = q * 4;
                let b_hi = (b_lo + 4).min(l_m);
                for b in b_lo..b_hi {
                    let idx = m * TURBO_CLAUSE_MAX_BYTES + b;
                    if is_m {
                        tok_ids_u16[idx] = 256u16;
                        slot_weights[idx] = exact_mdlm_weight;
                    } else {
                        tok_ids_u16[idx] = targets_u8[idx] as u16;
                        slot_weights[idx] = 0.0;
                    }
                    if bs + b < nb {
                        flat_byte_masked[bs + b] = is_m;
                    }
                }
            }
            // Only enforce >=1 masked micro-slot per clause during stochastic training (`fixed_mask_rate == None`);
            // during NELBO quadrature (`fixed_mask_rate == Some(r)`), strict Bernoulli(r) ensures 0.000% upward bias!
            if masked_slots == 0 && fixed_mask_rate.is_none() {
                let pick_q = (rng.next_u64() as usize) % n_slots;
                let b_lo = pick_q * 4;
                let b_hi = (b_lo + 4).min(l_m);
                for b in b_lo..b_hi {
                    let idx = m * TURBO_CLAUSE_MAX_BYTES + b;
                    tok_ids_u16[idx] = 256u16;
                    slot_weights[idx] = exact_mdlm_weight;
                    if bs + b < nb {
                        flat_byte_masked[bs + b] = true;
                    }
                }
            }
        }

        // Populate zero-leakage cross-clause 3-byte seam:
        //   - Past-block committed bytes (`blk(m_prev) < blk(m)`) are already finalized and visible (unless dropped by training dropout).
        //   - Intra-block bytes (`blk(m_prev) == blk(m)`) are visible ONLY if unmasked (`!flat_byte_masked[pos]`) in this draw!
        for m in 0..nm {
            if drop_seam[m] {
                continue;
            }
            let bs = clause_b_start[m].min(nb);
            if bs >= nb {
                continue;
            }
            let seq_m0 = clause_seq_m0[m];
            for k in 0..3usize {
                let prev_tok = tb.byte_prev012_u16[bs * 3 + k];
                if prev_tok < 256 && bs >= k + 1 {
                    let pos = bs - 1 - k;
                    let m_prev = byte_to_macro[pos];
                    let is_past_blk = if let Some(wb) = w_blk_opt {
                        let wb_eff = wb.max(1);
                        ((m_prev.saturating_sub(seq_m0)) / wb_eff)
                            < ((m.saturating_sub(seq_m0)) / wb_eff)
                    } else {
                        false
                    };
                    if is_past_blk || !flat_byte_masked[pos] {
                        seam_prev3[m * 3 + k] = prev_tok;
                    }
                }
            }
        }

        Self::pack_from_host(
            nm,
            total_covered,
            clause_lens,
            &targets_u8,
            &tok_ids_u16,
            &seam_prev3,
            &slot_weights,
            &tb.seq_macro_offs,
        )
    }

    /// Returns zero-sync pre-uploaded per-clause length loss weights (`1.0` on blind clauses, `0.15` on partially visible clauses).
    pub fn blind_calibrated_len_weights(&self) -> Buf {
        clone_buf(&self.blind_len_weights_buf)
    }

    /// Builds a Complementary Mask Pair `(batch_a, batch_b)` guaranteeing **100% UTF-8 byte gradient coverage**
    /// on every single step while reusing the bottom-up encoder, `O(1)` past banks, and `U-MES-KV` projections!
    pub fn build_complementary_pair(tb: &TreeBatch, seed: u64, p_mask_seam: f32) -> (Self, Self) {
        let mut rng = Rng::new(seed);
        let nm = tb.total_macros;
        let nb = tb.total_bytes;

        let mut clause_b_start = vec![nb; nm];
        let mut clause_b_end = vec![0usize; nm];
        for b_idx in 0..nb {
            let c = tb.byte_to_char[b_idx] as usize;
            let w = tb.char_to_word[c] as usize;
            let m = tb.word_to_macro[w] as usize;
            if b_idx < clause_b_start[m] {
                clause_b_start[m] = b_idx;
            }
            if b_idx + 1 > clause_b_end[m] {
                clause_b_end[m] = b_idx + 1;
            }
        }

        let mut clause_lens = vec![1i32; nm];
        let mut targets_u8 = vec![0u8; nm * TURBO_CLAUSE_MAX_BYTES];
        let mut tok_a = vec![256u16; nm * TURBO_CLAUSE_MAX_BYTES];
        let mut tok_b = vec![256u16; nm * TURBO_CLAUSE_MAX_BYTES];
        let mut seam_a = vec![256u16; nm * 3];
        let mut seam_b = vec![256u16; nm * 3];
        let mut weights_a = vec![0.0f32; nm * TURBO_CLAUSE_MAX_BYTES];
        let mut weights_b = vec![0.0f32; nm * TURBO_CLAUSE_MAX_BYTES];
        let mut flat_masked_a = vec![false; nb];
        let mut flat_masked_b = vec![false; nb];
        let mut drop_seam_a = vec![false; nm];
        let mut drop_seam_b = vec![false; nm];
        let mut total_covered = 0usize;

        for m in 0..nm {
            let bs = clause_b_start[m].min(nb);
            let be = clause_b_end[m].max(bs).min(nb);
            let mut raw_len = (be - bs).min(TURBO_CLAUSE_MAX_BYTES);
            if be - bs > TURBO_CLAUSE_MAX_BYTES {
                while raw_len > 1 && (tb.flat_bytes[bs + raw_len] & 0xC0) == 0x80 {
                    raw_len -= 1;
                }
            }
            let l_m = raw_len.max(1);
            clause_lens[m] = l_m as i32;
            total_covered += l_m;

            for b in 0..l_m {
                if bs + b < nb {
                    targets_u8[m * TURBO_CLAUSE_MAX_BYTES + b] = tb.flat_bytes[bs + b];
                }
            }

            drop_seam_a[m] = rng.uniform_f32() < p_mask_seam;
            drop_seam_b[m] = rng.uniform_f32() < p_mask_seam * 0.5;

            let n_slots = (l_m + 3) / 4;
            if n_slots == 1 {
                for b in 0..l_m {
                    let idx = m * TURBO_CLAUSE_MAX_BYTES + b;
                    tok_a[idx] = 256u16;
                    tok_b[idx] = 256u16;
                    weights_a[idx] = 1.0;
                    weights_b[idx] = 1.0;
                    if bs + b < nb {
                        flat_masked_a[bs + b] = true;
                        flat_masked_b[bs + b] = true;
                    }
                }
            } else {
                let mut slot_in_a = [false; 8];
                let u_branch = rng.uniform_f32();
                if u_branch < 0.65 {
                    let r_q = 0.35 + 0.30 * rng.uniform_f32();
                    let mut cnt_a = 0usize;
                    for q in 0..n_slots {
                        if rng.uniform_f32() < r_q {
                            slot_in_a[q] = true;
                            cnt_a += 1;
                        }
                    }
                    if cnt_a == 0 {
                        slot_in_a[(rng.next_u64() as usize) % n_slots] = true;
                    } else if cnt_a == n_slots {
                        slot_in_a[(rng.next_u64() as usize) % n_slots] = false;
                    }
                } else {
                    let split_q = (n_slots / 2).max(1);
                    for q in split_q..n_slots {
                        slot_in_a[q] = true;
                    }
                }

                for q in 0..n_slots {
                    let b_lo = q * 4;
                    let b_hi = (b_lo + 4).min(l_m);
                    let in_a = slot_in_a[q];
                    for b in b_lo..b_hi {
                        let idx = m * TURBO_CLAUSE_MAX_BYTES + b;
                        if in_a {
                            tok_a[idx] = 256u16;
                            weights_a[idx] = 2.0;
                            tok_b[idx] = targets_u8[idx] as u16;
                            weights_b[idx] = 0.0;
                        } else {
                            tok_a[idx] = targets_u8[idx] as u16;
                            weights_a[idx] = 0.0;
                            tok_b[idx] = 256u16;
                            weights_b[idx] = 2.0;
                        }
                        if bs + b < nb {
                            flat_masked_a[bs + b] = in_a;
                            flat_masked_b[bs + b] = !in_a;
                        }
                    }
                }
            }
        }

        for m in 0..nm {
            let bs = clause_b_start[m].min(nb);
            if bs >= nb {
                continue;
            }
            for k in 0..3usize {
                let prev_tok = tb.byte_prev012_u16[bs * 3 + k];
                if prev_tok < 256 && bs >= k + 1 {
                    let pos = bs - 1 - k;
                    if !drop_seam_a[m] && !flat_masked_a[pos] {
                        seam_a[m * 3 + k] = prev_tok;
                    }
                    if !drop_seam_b[m] && !flat_masked_b[pos] {
                        seam_b[m * 3 + k] = prev_tok;
                    }
                }
            }
        }

        let batch_a = Self::pack_from_host(
            nm,
            total_covered,
            clause_lens.clone(),
            &targets_u8,
            &tok_a,
            &seam_a,
            &weights_a,
            &tb.seq_macro_offs,
        );
        let batch_b = Self::pack_from_host(
            nm,
            total_covered,
            clause_lens,
            &targets_u8,
            &tok_b,
            &seam_b,
            &weights_b,
            &tb.seq_macro_offs,
        );
        (batch_a, batch_b)
    }
}

// =============================================================================
// 4. Parallel Elastic Intra-Clause 32-Byte Discrete Diffuser (`Pillar 1`)
// =============================================================================

pub struct ClauseDiffLayer {
    pub d1: usize,
    pub n_heads: usize,
    pub ffn_dim: usize,
    pub rope_base: f32,
    pub norm1: G02Param,
    pub w_qkv: G02Param, // [3 * d1, d1]
    pub w_o: G02Param,   // [d1, d1]
    pub norm2: G02Param,
    pub w_up: G02Param,   // [ffn_dim, d1]
    pub w_down: G02Param, // [d1, ffn_dim]
}

pub struct ClauseDiffLayerTape {
    pub x_in: Buf,
    pub h1: Buf,
    pub qkv: Buf,
    pub attn_out: Buf,
    pub lse: Buf,
    pub x_mid: Buf,
    pub h2: Buf,
    pub u_pre: Buf,
    pub u_act: Buf,
    pub ffn_bf16: bool,
}

impl ClauseDiffLayer {
    pub fn new(d1: usize, ffn_dim: usize, rope_base: f32, dscale: f32, rng: &mut Rng) -> Self {
        assert_eq!(
            d1 % 32,
            0,
            "ParallelElasticByteDiffuser requires d1 divisible by 32"
        );
        let n_heads = d1 / 32;
        let std_d1 = 1.0 / (d1 as f32).sqrt();
        let std_ffn = 1.0 / (ffn_dim as f32).sqrt();
        Self {
            d1,
            n_heads,
            ffn_dim,
            rope_base,
            norm1: G02Param::vector_fill(d1, 1.0),
            w_qkv: G02Param::matrix(3 * d1, d1, std_d1, rng),
            w_o: G02Param::matrix(d1, d1, std_d1 * dscale, rng),
            norm2: G02Param::vector_fill(d1, 1.0),
            w_up: G02Param::matrix(ffn_dim, d1, std_d1, rng),
            w_down: G02Param::matrix(d1, ffn_dim, std_ffn * dscale, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([
            &self.norm1,
            &self.w_qkv,
            &self.w_o,
            &self.norm2,
            &self.w_up,
            &self.w_down,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.norm1,
            &mut self.w_qkv,
            &mut self.w_o,
            &mut self.norm2,
            &mut self.w_up,
            &mut self.w_down,
        ]);
    }

    pub fn forward(
        &self,
        x_in: &Buf,
        clause_lens: &BiRawDev,
        n_clauses: usize,
        keep_tape: bool,
    ) -> (Buf, Option<ClauseDiffLayerTape>) {
        let rows = n_clauses * TURBO_CLAUSE_MAX_BYTES;
        let h1 = backend::rmsnorm(x_in, &self.norm1.w, rows, self.d1, 1e-6);
        let qkv = backend::linear(&h1, &self.w_qkv.w, rows, self.d1, 3 * self.d1);
        let (attn_out, lse_opt) = ffi::warp32x32_bi_attn_fwd(
            &qkv,
            clause_lens,
            n_clauses,
            self.n_heads,
            self.rope_base,
            keep_tape,
        );
        let attn_proj = backend::linear(&attn_out, &self.w_o.w, rows, self.d1, self.d1);
        let x_mid = backend::axpy(x_in, &attn_proj, 1.0);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, self.d1, 1e-6);
        let u_pre = backend::linear(&h2, &self.w_up.w, rows, self.d1, self.ffn_dim);
        let u_act = backend::relu2(&u_pre);
        let ffn_out = backend::linear(&u_act, &self.w_down.w, rows, self.ffn_dim, self.d1);
        let x_out = backend::axpy(&x_mid, &ffn_out, 1.0);

        let tape = lse_opt.map(|lse| ClauseDiffLayerTape {
            x_in: clone_buf(x_in),
            h1,
            qkv,
            attn_out,
            lse,
            x_mid,
            h2,
            u_pre,
            u_act,
            ffn_bf16: false,
        });
        (x_out, tape)
    }

    pub fn forward_compact(
        &self,
        x_in: &Buf,
        clause_b_offs: &BiRawDev,
        n_act_pad: usize,
        n_clauses: usize,
        keep_tape: bool,
    ) -> (Buf, Option<ClauseDiffLayerTape>) {
        let rows = n_act_pad;
        let fast = backend::is_fast_gemm()
            && rows > 0
            && (self.d1 % 8 == 0)
            && (self.ffn_dim % 8 == 0)
            && ((rows * self.ffn_dim) % 2 == 0);
        let h1 = backend::rmsnorm(x_in, &self.norm1.w, rows, self.d1, 1e-6);
        let qkv = backend::linear(&h1, &self.w_qkv.w, rows, self.d1, 3 * self.d1);
        let (attn_out, lse_opt) = ffi::warp32x32_compact_bi_attn_fwd(
            &qkv,
            clause_b_offs,
            rows,
            n_clauses,
            self.n_heads,
            self.rope_base,
            keep_tape,
        );
        let attn_proj = backend::linear(&attn_out, &self.w_o.w, rows, self.d1, self.d1);
        let x_mid = backend::axpy(x_in, &attn_proj, 1.0);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, self.d1, 1e-6);
        let (x_out, u_pre, u_act) = if fast {
            let mut xo = clone_buf(&x_mid);
            let u_bf = backend::ffn_relu2_fwd_bf16(
                &h2,
                &self.w_up.w,
                &self.w_down.w,
                &mut xo,
                rows,
                self.d1,
                self.ffn_dim,
            );
            (xo, u_bf, Buf::uninit(0))
        } else {
            let up = backend::linear(&h2, &self.w_up.w, rows, self.d1, self.ffn_dim);
            let ua = backend::relu2(&up);
            let ffn_out = backend::linear(&ua, &self.w_down.w, rows, self.ffn_dim, self.d1);
            let xo = backend::axpy(&x_mid, &ffn_out, 1.0);
            (xo, up, ua)
        };

        let tape = lse_opt.map(|lse| ClauseDiffLayerTape {
            x_in: clone_buf(x_in),
            h1,
            qkv,
            attn_out,
            lse,
            x_mid,
            h2,
            u_pre,
            u_act,
            ffn_bf16: fast,
        });
        (x_out, tape)
    }

    pub fn backward_compact(
        &mut self,
        dx_out: &Buf,
        clause_b_offs: &BiRawDev,
        n_act_pad: usize,
        n_clauses: usize,
        tp: &ClauseDiffLayerTape,
    ) -> Buf {
        let rows = n_act_pad;
        let dh2 = if tp.ffn_bf16 {
            backend::ffn_relu2_bwd_bf16(
                dx_out,
                &tp.h2,
                &tp.u_pre,
                &self.w_up.w,
                &self.w_down.w,
                &mut self.w_up.g,
                &mut self.w_down.g,
                rows,
                self.d1,
                self.ffn_dim,
            )
        } else {
            let du_act = backend::linear_backward(
                dx_out,
                &tp.u_act,
                &self.w_down.w,
                &mut self.w_down.g,
                rows,
                self.ffn_dim,
                self.d1,
            );
            let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
            backend::linear_backward(
                &du_pre,
                &tp.h2,
                &self.w_up.w,
                &mut self.w_up.g,
                rows,
                self.d1,
                self.ffn_dim,
            )
        };
        let dx_ffn = backend::rmsnorm_backward(
            &tp.x_mid,
            &self.norm2.w,
            &dh2,
            &mut self.norm2.g,
            rows,
            self.d1,
            1e-6,
        );
        let dx_mid = backend::axpy(dx_out, &dx_ffn, 1.0);

        let dattn_out = backend::linear_backward(
            &dx_mid,
            &tp.attn_out,
            &self.w_o.w,
            &mut self.w_o.g,
            rows,
            self.d1,
            self.d1,
        );
        let dqkv = ffi::warp32x32_compact_bi_attn_bwd(
            &tp.qkv,
            &tp.attn_out,
            &dattn_out,
            &tp.lse,
            clause_b_offs,
            rows,
            n_clauses,
            self.n_heads,
            self.rope_base,
        );
        let dh1 = backend::linear_backward(
            &dqkv,
            &tp.h1,
            &self.w_qkv.w,
            &mut self.w_qkv.g,
            rows,
            self.d1,
            3 * self.d1,
        );
        let dx_attn = backend::rmsnorm_backward(
            &tp.x_in,
            &self.norm1.w,
            &dh1,
            &mut self.norm1.g,
            rows,
            self.d1,
            1e-6,
        );
        backend::axpy(&dx_mid, &dx_attn, 1.0)
    }

    pub fn backward(
        &mut self,
        dx_out: &Buf,
        clause_lens: &BiRawDev,
        n_clauses: usize,
        tp: &ClauseDiffLayerTape,
    ) -> Buf {
        let rows = n_clauses * TURBO_CLAUSE_MAX_BYTES;
        let du_act = backend::linear_backward(
            dx_out,
            &tp.u_act,
            &self.w_down.w,
            &mut self.w_down.g,
            rows,
            self.ffn_dim,
            self.d1,
        );
        let du_pre = backend::relu2_backward(&tp.u_pre, &du_act);
        let dh2 = backend::linear_backward(
            &du_pre,
            &tp.h2,
            &self.w_up.w,
            &mut self.w_up.g,
            rows,
            self.d1,
            self.ffn_dim,
        );
        let dx_ffn = backend::rmsnorm_backward(
            &tp.x_mid,
            &self.norm2.w,
            &dh2,
            &mut self.norm2.g,
            rows,
            self.d1,
            1e-6,
        );
        let dx_mid = backend::axpy(dx_out, &dx_ffn, 1.0);

        let dattn_out = backend::linear_backward(
            &dx_mid,
            &tp.attn_out,
            &self.w_o.w,
            &mut self.w_o.g,
            rows,
            self.d1,
            self.d1,
        );
        let dqkv = ffi::warp32x32_bi_attn_bwd(
            &tp.qkv,
            &tp.attn_out,
            &dattn_out,
            &tp.lse,
            clause_lens,
            n_clauses,
            self.n_heads,
            self.rope_base,
        );
        let dh1 = backend::linear_backward(
            &dqkv,
            &tp.h1,
            &self.w_qkv.w,
            &mut self.w_qkv.g,
            rows,
            self.d1,
            3 * self.d1,
        );
        let dx_attn = backend::rmsnorm_backward(
            &tp.x_in,
            &self.norm1.w,
            &dh1,
            &mut self.norm1.g,
            rows,
            self.d1,
            1e-6,
        );
        backend::axpy(&dx_mid, &dx_attn, 1.0)
    }
}

pub struct ParallelElasticByteDiffuser {
    pub d1: usize,
    pub d2: usize,
    pub d3: usize,

    // Pairwise macro-clause projections (z_{m-1}, z_m) -> d2
    pub w_cur_d2: G02Param,  // [d2, d3]
    pub w_prev_d2: G02Param, // [d2, d3]
    pub norm_pair: G02Param, // [d2]

    // Clause-Level Block-Boundary O(1) 128-Slot U-MES-KV (`4 heads x 32 slots x 16 hd`)
    pub norm_umes_w: G02Param,  // [d3]
    pub w_umes_k: G02Param,     // [64, d3]
    pub w_umes_v: G02Param,     // [64, d3]
    pub w_umes_beta: G02Param,  // [4, d3]
    pub umes_proto: G02Param,   // [4 * 32 * 16]
    pub umes_init_k: G02Param,  // [4 * 32 * 16]
    pub umes_init_v: G02Param,  // [4 * 32 * 16]
    pub w_umes_q: G02Param,     // [64, d2]
    pub w_umes_to_d2: G02Param, // [d2, 64]
    pub w_umes_to_d1: G02Param, // [d1, 64]

    // Elastic Clause Byte-Length Predictor (\hat{L}_m in 1..=32)
    pub w_len1: G02Param, // [d2, d2]
    pub w_len2: G02Param, // [32, d2]
    pub b_len2: G02Param, // [1, 32]

    // 8-Subslot Macro-Fiber Unpacker + Global Clause Context -> d1
    pub w_cur_subslots: G02Param, // [8 * d1, d3]
    pub w_cur_d1: G02Param,       // [d1, d3]
    pub w_prev_d1: G02Param,      // [d1, d3]

    // Discrete 32-Byte Canvas Embeddings + Parallel 1-Warp RoPE Diffusion Layers + 256-Way Head
    pub tok_emb: G02Param,   // [257, d1] (0..255 bytes + 256 = [MASK])
    pub pos_emb: G02Param,   // [32, d1]
    pub len_emb: G02Param,   // [32, d1]
    pub seam_emb0: G02Param, // [257, d1]
    pub seam_emb1: G02Param, // [257, d1]
    pub seam_emb2: G02Param, // [257, d1]
    pub layers: Vec<ClauseDiffLayer>,
    pub norm_out: G02Param,         // [d1]
    pub phase4_gate_emb: G02Param,  // [772, d1] (4-byte micro-slot causal FiLM gate)
    pub phase4_shift_emb: G02Param, // [772, d1] (4-byte micro-slot causal FiLM shift)
    pub w_byte_head: G02Param,      // [256, d1]
}

pub type CanvasAuxTape = (Vec<ClauseDiffLayerTape>, Buf, Buf, Buf, Buf);

pub struct ParallelDiffuserTape {
    pub z_prev: Buf,
    pub z_cur: Buf,
    pub h_pair: Buf,
    pub h_pair_n: Buf,
    pub z_umes_n: Buf,
    pub q_umes: Buf,
    pub k_umes: Buf,
    pub v_umes: Buf,
    pub beta_umes: Buf,
    pub umes_tape: BlockUmesTape,
    pub y_umes: Buf,
    pub h_len_in: Buf,
    pub len_h_pre: Buf,
    pub len_h_act: Buf,
    pub z_subslots: Buf,
    pub z_global: Buf,
    pub layer_tapes: Vec<ClauseDiffLayerTape>,
    pub x_last: Buf,
    pub h_base: Buf,
    pub tanh_g: Buf,
    pub h_coupled: Buf,
    pub fast_bf16: bool,
}

impl ParallelElasticByteDiffuser {
    pub fn new(spec: &Galois02Spec, rng: &mut Rng) -> Self {
        let d1 = spec.d1;
        let d2 = spec.d2;
        let d3 = spec.d3;
        let std_d1 = 1.0 / (d1 as f32).sqrt();
        let std_d2 = 1.0 / (d2 as f32).sqrt();
        let std_d3 = 1.0 / (d3 as f32).sqrt();
        let std_64 = 1.0 / 8.0f32;

        let n_layers = (spec.n_t1_right + 1).clamp(2, 3);
        let dscale = 1.0 / ((2 * n_layers) as f32).sqrt();
        let ffn_dim = spec.ffn1.max(2 * d1);
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(ClauseDiffLayer::new(
                d1,
                ffn_dim,
                spec.rope_base,
                dscale,
                rng,
            ));
        }

        Self {
            d1,
            d2,
            d3,
            w_cur_d2: G02Param::matrix(d2, d3, std_d3, rng),
            w_prev_d2: G02Param::matrix(d2, d3, 0.5 * std_d3, rng),
            norm_pair: G02Param::vector_fill(d2, 1.0),

            norm_umes_w: G02Param::vector_fill(d3, 1.0),
            w_umes_k: G02Param::matrix(64, d3, std_d3, rng),
            w_umes_v: G02Param::matrix(64, d3, std_d3, rng),
            w_umes_beta: G02Param::embed_or_head(4, d3, 0.25 * std_d3, rng),
            umes_proto: G02Param::vector_normal(4 * 32 * 16, 0.25, rng),
            umes_init_k: G02Param::vector_normal(4 * 32 * 16, 0.15, rng),
            umes_init_v: G02Param::vector_normal(4 * 32 * 16, 0.15, rng),
            w_umes_q: G02Param::matrix(64, d2, std_d2, rng),
            w_umes_to_d2: G02Param::matrix(d2, 64, 0.35 * std_64, rng),
            w_umes_to_d1: G02Param::matrix(d1, 64, 0.35 * std_64, rng),

            w_len1: G02Param::matrix(d2, d2, std_d2, rng),
            w_len2: G02Param::embed_or_head(TURBO_CLAUSE_MAX_BYTES, d2, 0.5 * std_d2, rng),
            b_len2: G02Param::vector_fill(TURBO_CLAUSE_MAX_BYTES, 0.0),

            w_cur_subslots: G02Param::matrix(TURBO_SUBSLOTS * d1, d3, std_d3, rng),
            w_cur_d1: G02Param::matrix(d1, d3, std_d3, rng),
            w_prev_d1: G02Param::matrix(d1, d3, 0.5 * std_d3, rng),

            tok_emb: G02Param::embed_or_head(257, d1, std_d1, rng),
            pos_emb: G02Param::embed_or_head(TURBO_CLAUSE_MAX_BYTES, d1, 0.5 * std_d1, rng),
            len_emb: G02Param::embed_or_head(TURBO_CLAUSE_MAX_BYTES, d1, 0.35 * std_d1, rng),
            seam_emb0: G02Param::embed_or_head(257, d1, 0.35 * std_d1, rng),
            seam_emb1: G02Param::embed_or_head(257, d1, 0.25 * std_d1, rng),
            seam_emb2: G02Param::embed_or_head(257, d1, 0.20 * std_d1, rng),
            layers,
            norm_out: G02Param::vector_fill(d1, 1.0),
            phase4_gate_emb: G02Param::embed_or_head(TURBO_PHASE4_ROWS, d1, 0.15 * std_d1, rng),
            phase4_shift_emb: G02Param::embed_or_head(TURBO_PHASE4_ROWS, d1, 0.20 * std_d1, rng),
            w_byte_head: G02Param::embed_or_head(256, d1, std_d1, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([
            &self.w_cur_d2,
            &self.w_prev_d2,
            &self.norm_pair,
            &self.norm_umes_w,
            &self.w_umes_k,
            &self.w_umes_v,
            &self.w_umes_beta,
            &self.umes_proto,
            &self.umes_init_k,
            &self.umes_init_v,
            &self.w_umes_q,
            &self.w_umes_to_d2,
            &self.w_umes_to_d1,
            &self.w_len1,
            &self.w_len2,
            &self.b_len2,
            &self.w_cur_subslots,
            &self.w_cur_d1,
            &self.w_prev_d1,
            &self.tok_emb,
            &self.pos_emb,
            &self.len_emb,
            &self.seam_emb0,
            &self.seam_emb1,
            &self.seam_emb2,
        ]);
        for l in &self.layers {
            l.collect_params(out);
        }
        out.extend([
            &self.norm_out,
            &self.phase4_gate_emb,
            &self.phase4_shift_emb,
            &self.w_byte_head,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.w_cur_d2,
            &mut self.w_prev_d2,
            &mut self.norm_pair,
            &mut self.norm_umes_w,
            &mut self.w_umes_k,
            &mut self.w_umes_v,
            &mut self.w_umes_beta,
            &mut self.umes_proto,
            &mut self.umes_init_k,
            &mut self.umes_init_v,
            &mut self.w_umes_q,
            &mut self.w_umes_to_d2,
            &mut self.w_umes_to_d1,
            &mut self.w_len1,
            &mut self.w_len2,
            &mut self.b_len2,
            &mut self.w_cur_subslots,
            &mut self.w_cur_d1,
            &mut self.w_prev_d1,
            &mut self.tok_emb,
            &mut self.pos_emb,
            &mut self.len_emb,
            &mut self.seam_emb0,
            &mut self.seam_emb1,
            &mut self.seam_emb2,
        ]);
        for l in &mut self.layers {
            l.collect_params_mut(out);
        }
        out.extend([
            &mut self.norm_out,
            &mut self.phase4_gate_emb,
            &mut self.phase4_shift_emb,
            &mut self.w_byte_head,
        ]);
    }

    /// Broadcasts `[1, 4*32*16]` initial U-MES-KV state across `bsz` sequences `[bsz, 4, 32, 16]`.
    pub fn init_umes_states(&self, bsz: usize) -> (Buf, Buf) {
        let ik = self.umes_init_k.w.to_vec();
        let iv = self.umes_init_v.w.to_vec();
        let sz = 4 * 32 * 16;
        let mut sk = vec![0.0f32; bsz * sz];
        let mut sv = vec![0.0f32; bsz * sz];
        for b in 0..bsz {
            sk[b * sz..(b + 1) * sz].copy_from_slice(&ik);
            sv[b * sz..(b + 1) * sz].copy_from_slice(&iv);
        }
        (Buf::from_slice(&sk), Buf::from_slice(&sv))
    }

    /// Commits a block `[bsz * w_blk, d3]` of clean/converged clause fibers into stateful 128-slot `U-MES-KV`.
    pub fn commit_umes_block_state(
        &self,
        z_blk: &Buf,
        blk_valid_len: Option<&G02RawDev>,
        state_k: &mut Buf,
        state_v: &mut Buf,
        bsz: usize,
        w_blk: usize,
    ) {
        let rows = bsz * w_blk;
        let zn = backend::rmsnorm(z_blk, &self.norm_umes_w.w, rows, self.d3, 1e-6);
        let kw = backend::linear(&zn, &self.w_umes_k.w, rows, self.d3, 64);
        let vw = backend::linear(&zn, &self.w_umes_v.w, rows, self.d3, 64);
        let br = backend::linear(&zn, &self.w_umes_beta.w, rows, self.d3, 4);
        ffi::umes_state_commit(
            &kw,
            &vw,
            &br,
            &self.umes_proto.w,
            blk_valid_len,
            state_k,
            state_v,
            bsz,
            w_blk,
        );
    }

    /// Inference backbone forward returning `h_base [n_clauses * 32, d1]` (`0` `[nm * 32, 256]` logit materialization!).
    pub fn forward_canvas_backbone_only(
        &self,
        tok_ids_u16: &BiRawDev,
        clause_lens: &BiRawDev,
        seam_prev3_u16: Option<&BiRawDev>,
        z_subslots: &Buf,
        z_global: &Buf,
        n_clauses: usize,
    ) -> Buf {
        let rows = n_clauses * TURBO_CLAUSE_MAX_BYTES;
        let mut x_cur = ffi::clause32_embed_fwd(
            tok_ids_u16,
            clause_lens,
            seam_prev3_u16,
            &self.tok_emb.w,
            &self.pos_emb.w,
            &self.len_emb.w,
            z_subslots,
            z_global,
            &self.seam_emb0.w,
            &self.seam_emb1.w,
            &self.seam_emb2.w,
            n_clauses,
            self.d1,
        );
        for l in &self.layers {
            let (nx, _) = l.forward(&x_cur, clause_lens, n_clauses, false);
            x_cur = nx;
        }
        backend::rmsnorm(&x_cur, &self.norm_out.w, rows, self.d1, 1e-6)
    }

    /// Runs the 32-byte parallel canvas layers + 4-Phase Micro-Slot Bilinear FiLM Head (`v0.6`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_canvas_only(
        &self,
        tok_ids_u16: &BiRawDev,
        targets_u8: &BiRawDev,
        clause_lens: &BiRawDev,
        seam_prev3_u16: Option<&BiRawDev>,
        z_subslots: &Buf,
        z_global: &Buf,
        n_clauses: usize,
        keep_tape: bool,
    ) -> (Buf, Option<CanvasAuxTape>) {
        let rows = n_clauses * TURBO_CLAUSE_MAX_BYTES;
        let mut x_cur = ffi::clause32_embed_fwd(
            tok_ids_u16,
            clause_lens,
            seam_prev3_u16,
            &self.tok_emb.w,
            &self.pos_emb.w,
            &self.len_emb.w,
            z_subslots,
            z_global,
            &self.seam_emb0.w,
            &self.seam_emb1.w,
            &self.seam_emb2.w,
            n_clauses,
            self.d1,
        );
        let mut layer_tapes = if keep_tape {
            Vec::with_capacity(self.layers.len())
        } else {
            Vec::new()
        };
        for l in &self.layers {
            let (nx, tp) = l.forward(&x_cur, clause_lens, n_clauses, keep_tape);
            x_cur = nx;
            if let Some(t) = tp {
                layer_tapes.push(t);
            }
        }
        let x_last = clone_buf(&x_cur);
        let h_base = backend::rmsnorm(&x_last, &self.norm_out.w, rows, self.d1, 1e-6);
        let (h_coupled, tanh_opt) = ffi::phase4_film_fwd_gpu(
            &h_base,
            targets_u8,
            None,
            Some(clause_lens),
            &self.phase4_gate_emb.w,
            &self.phase4_shift_emb.w,
            rows,
            self.d1,
            keep_tape,
        );
        let logits256 = backend::linear(&h_coupled, &self.w_byte_head.w, rows, self.d1, 256);

        let aux = if keep_tape {
            Some((layer_tapes, x_last, h_base, tanh_opt.unwrap(), h_coupled))
        } else {
            None
        };
        (logits256, aux)
    }

    /// Compacted Active-Byte Canvas Forward (`[n_act_pad, d1]`, 0 padding rows through GEMM/FFN/4-Phase FiLM/256-way Head!).
    pub fn forward_canvas_compact(
        &self,
        cbatch: &ClauseByteCanvasBatch,
        z_subslots: &Buf,
        z_global: &Buf,
        keep_tape: bool,
    ) -> (Buf, Option<CanvasAuxTape>) {
        let nm = cbatch.n_clauses;
        let rows = cbatch.n_act_pad;
        let fast = backend::is_fast_gemm() && rows > 0 && (self.d1 % 8 == 0);
        let mut x_cur = ffi::clause_compact_embed_fwd(
            &cbatch.compact_meta_i32_dev,
            &cbatch.compact_tok_u16_dev,
            Some(&cbatch.seam_prev3_u16_dev),
            &self.tok_emb.w,
            &self.pos_emb.w,
            &self.len_emb.w,
            z_subslots,
            z_global,
            &self.seam_emb0.w,
            &self.seam_emb1.w,
            &self.seam_emb2.w,
            rows,
            self.d1,
        );
        let mut layer_tapes = if keep_tape {
            Vec::with_capacity(self.layers.len())
        } else {
            Vec::new()
        };
        for l in &self.layers {
            let (nx, tp) =
                l.forward_compact(&x_cur, &cbatch.clause_b_offs_dev, rows, nm, keep_tape);
            x_cur = nx;
            if let Some(t) = tp {
                layer_tapes.push(t);
            }
        }
        let x_last = clone_buf(&x_cur);
        let h_base = backend::rmsnorm(&x_last, &self.norm_out.w, rows, self.d1, 1e-6);
        let (h_coupled, tanh_opt) = ffi::phase4_film_fwd_gpu(
            &h_base,
            &cbatch.compact_targets_u8_dev,
            Some(&cbatch.compact_meta_i32_dev),
            None,
            &self.phase4_gate_emb.w,
            &self.phase4_shift_emb.w,
            rows,
            self.d1,
            keep_tape,
        );
        let _ = fast;
        let logits256 = backend::linear(&h_coupled, &self.w_byte_head.w, rows, self.d1, 256);

        let aux = if keep_tape {
            Some((layer_tapes, x_last, h_base, tanh_opt.unwrap(), h_coupled))
        } else {
            None
        };
        (logits256, aux)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_canvas_compact(
        &mut self,
        dlogits256: &Buf,
        cbatch: &ClauseByteCanvasBatch,
        layer_tapes: &[ClauseDiffLayerTape],
        x_last: &Buf,
        h_base: &Buf,
        tanh_g: &Buf,
        h_coupled: &Buf,
        fast_bf16: bool,
    ) -> (Buf, Buf) {
        let nm = cbatch.n_clauses;
        let rows = cbatch.n_act_pad;
        let _ = fast_bf16;
        let dh_coupled = backend::linear_backward(
            dlogits256,
            h_coupled,
            &self.w_byte_head.w,
            &mut self.w_byte_head.g,
            rows,
            self.d1,
            256,
        );
        let dh_base = ffi::phase4_film_bwd_gpu(
            &dh_coupled,
            h_base,
            tanh_g,
            &cbatch.compact_targets_u8_dev,
            Some(&cbatch.compact_meta_i32_dev),
            None,
            &mut self.phase4_gate_emb.g,
            &mut self.phase4_shift_emb.g,
            rows,
            self.d1,
        );
        let mut dx_cur = backend::rmsnorm_backward(
            x_last,
            &self.norm_out.w,
            &dh_base,
            &mut self.norm_out.g,
            rows,
            self.d1,
            1e-6,
        );
        for (l, ltp) in self.layers.iter_mut().rev().zip(layer_tapes.iter().rev()) {
            dx_cur = l.backward_compact(&dx_cur, &cbatch.clause_b_offs_dev, rows, nm, ltp);
        }
        ffi::clause_compact_embed_bwd(
            &cbatch.compact_tok_u16_dev,
            &cbatch.clause_b_offs_dev,
            Some(&cbatch.seam_prev3_u16_dev),
            &dx_cur,
            &mut self.tok_emb.g,
            &mut self.pos_emb.g,
            &mut self.len_emb.g,
            &mut self.seam_emb0.g,
            &mut self.seam_emb1.g,
            &mut self.seam_emb2.g,
            nm,
            self.d1,
        )
    }

    /// Full training/eval forward pass: returns `(len_logits32, logits256, Option<ParallelDiffuserTape>)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_train(
        &self,
        z_prev: &Buf,
        z_cur: &Buf,
        cbatch: &ClauseByteCanvasBatch,
        n_seq: usize,
        blks_per_seq: usize,
        w_blk: usize,
        keep_tape: bool,
    ) -> (Buf, Buf, Option<ParallelDiffuserTape>) {
        let nm = cbatch.n_clauses;

        // 1. Pairwise clause representation h_pair
        let hc_d2 = backend::linear(z_cur, &self.w_cur_d2.w, nm, self.d3, self.d2);
        let hp_d2 = backend::linear(z_prev, &self.w_prev_d2.w, nm, self.d3, self.d2);
        let h_pair = backend::axpy(&hc_d2, &hp_d2, 1.0);
        let h_pair_n = backend::rmsnorm(&h_pair, &self.norm_pair.w, nm, self.d2, 1e-6);

        // 2. Clause-level Block-Boundary 128-Slot U-MES-KV (reads strictly past blocks m' < M_g!)
        let q_umes = backend::linear(&h_pair_n, &self.w_umes_q.w, nm, self.d2, 64);
        let z_umes_n = backend::rmsnorm(z_cur, &self.norm_umes_w.w, nm, self.d3, 1e-6);
        let k_umes = backend::linear(&z_umes_n, &self.w_umes_k.w, nm, self.d3, 64);
        let v_umes = backend::linear(&z_umes_n, &self.w_umes_v.w, nm, self.d3, 64);
        let beta_umes = backend::linear(&z_umes_n, &self.w_umes_beta.w, nm, self.d3, 4);

        let (y_umes, umes_tp_opt) = ffi::clause_block_umes_fwd(
            &q_umes,
            &k_umes,
            &v_umes,
            &beta_umes,
            &self.umes_proto.w,
            &self.umes_init_k.w,
            &self.umes_init_v.w,
            &cbatch.seq_macro_offs_dev,
            &cbatch.identity_macro_offs_dev,
            n_seq,
            nm,
            blks_per_seq,
            w_blk,
            keep_tape,
        );

        // 3. Elastic Clause Byte-Length Predictor (\hat{L}_m in 1..=32)
        let y_to_d2 = backend::linear(&y_umes, &self.w_umes_to_d2.w, nm, 64, self.d2);
        let h_len_in = backend::axpy(&h_pair_n, &y_to_d2, 1.0);
        let len_h_pre = backend::linear(&h_len_in, &self.w_len1.w, nm, self.d2, self.d2);
        let len_h_act = backend::relu2(&len_h_pre);
        let len_lin = backend::linear(
            &len_h_act,
            &self.w_len2.w,
            nm,
            self.d2,
            TURBO_CLAUSE_MAX_BYTES,
        );
        let len_logits32 =
            g02_ffi::add_row_slice(&len_lin, &self.b_len2.w, 0, nm, TURBO_CLAUSE_MAX_BYTES);

        // 4. 8-Subslot Unpacker + Global Context -> Parallel 32-Byte Canvas Diffuser
        let z_subslots = backend::linear(
            z_cur,
            &self.w_cur_subslots.w,
            nm,
            self.d3,
            TURBO_SUBSLOTS * self.d1,
        );
        let zc_d1 = backend::linear(z_cur, &self.w_cur_d1.w, nm, self.d3, self.d1);
        let zp_d1 = backend::linear(z_prev, &self.w_prev_d1.w, nm, self.d3, self.d1);
        let yu_d1 = backend::linear(&y_umes, &self.w_umes_to_d1.w, nm, 64, self.d1);
        let mut z_global = backend::axpy(&zc_d1, &zp_d1, 1.0);
        z_global = backend::axpy(&z_global, &yu_d1, 1.0);

        let (logits256, aux_opt) = self.forward_canvas_only(
            &cbatch.tok_ids_u16_dev,
            &cbatch.targets_u8_dev,
            &cbatch.clause_lens_dev,
            Some(&cbatch.seam_prev3_u16_dev),
            &z_subslots,
            &z_global,
            nm,
            keep_tape,
        );

        let tape = match (umes_tp_opt, aux_opt) {
            (Some(umes_tape), Some((layer_tapes, x_last, h_base, tanh_g, h_coupled))) => {
                Some(ParallelDiffuserTape {
                    z_prev: clone_buf(z_prev),
                    z_cur: clone_buf(z_cur),
                    h_pair,
                    h_pair_n,
                    z_umes_n,
                    q_umes,
                    k_umes,
                    v_umes,
                    beta_umes,
                    umes_tape,
                    y_umes,
                    h_len_in,
                    len_h_pre,
                    len_h_act,
                    z_subslots,
                    z_global,
                    layer_tapes,
                    x_last,
                    h_base,
                    tanh_g,
                    h_coupled,
                    fast_bf16: false,
                })
            }
            _ => None,
        };

        (len_logits32, logits256, tape)
    }

    /// Compacted Active-Byte + Fused BF16 Tensor-Core Training Forward Pass:
    ///   - Fuses `(w_cur_d2, w_cur_subslots, w_cur_d1)`, `(w_prev_d2, w_prev_d1)`,
    ///     `(w_umes_k, w_umes_v, w_umes_beta)`, and `(w_umes_to_d2, w_umes_to_d1)` via `multi_linear_fwd_bf16` when `is_fast_gemm()`,
    ///   - Runs the 32-byte discrete byte diffuser on `cbatch.n_act_pad` active bytes (`~3.5x` fewer rows than `32 * nm`!).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_train_compact(
        &self,
        z_prev: &Buf,
        z_cur: &Buf,
        cbatch: &ClauseByteCanvasBatch,
        n_seq: usize,
        blks_per_seq: usize,
        w_blk: usize,
        keep_tape: bool,
    ) -> (Buf, Buf, Option<ParallelDiffuserTape>) {
        let nm = cbatch.n_clauses;
        let fast = backend::is_fast_gemm()
            && nm > 0
            && (self.d1 % 8 == 0)
            && (self.d2 % 8 == 0)
            && (self.d3 % 8 == 0);

        let (hc_d2, z_subslots, zc_d1, hp_d2, zp_d1) = if fast {
            let mut hcd = Buf::uninit(nm * self.d2);
            let mut zsub = Buf::uninit(nm * TURBO_SUBSLOTS * self.d1);
            let mut zcd = Buf::uninit(nm * self.d1);
            backend::multi_linear_fwd_bf16(
                z_cur,
                &[
                    (&self.w_cur_d2.w, self.d2),
                    (&self.w_cur_subslots.w, TURBO_SUBSLOTS * self.d1),
                    (&self.w_cur_d1.w, self.d1),
                ],
                &mut [
                    (&mut hcd, self.d2),
                    (&mut zsub, TURBO_SUBSLOTS * self.d1),
                    (&mut zcd, self.d1),
                ],
                nm,
                self.d3,
            );
            let mut hpd = Buf::uninit(nm * self.d2);
            let mut zpd = Buf::uninit(nm * self.d1);
            backend::multi_linear_fwd_bf16(
                z_prev,
                &[(&self.w_prev_d2.w, self.d2), (&self.w_prev_d1.w, self.d1)],
                &mut [(&mut hpd, self.d2), (&mut zpd, self.d1)],
                nm,
                self.d3,
            );
            (hcd, zsub, zcd, hpd, zpd)
        } else {
            (
                backend::linear(z_cur, &self.w_cur_d2.w, nm, self.d3, self.d2),
                backend::linear(
                    z_cur,
                    &self.w_cur_subslots.w,
                    nm,
                    self.d3,
                    TURBO_SUBSLOTS * self.d1,
                ),
                backend::linear(z_cur, &self.w_cur_d1.w, nm, self.d3, self.d1),
                backend::linear(z_prev, &self.w_prev_d2.w, nm, self.d3, self.d2),
                backend::linear(z_prev, &self.w_prev_d1.w, nm, self.d3, self.d1),
            )
        };

        let h_pair = backend::axpy(&hc_d2, &hp_d2, 1.0);
        let h_pair_n = backend::rmsnorm(&h_pair, &self.norm_pair.w, nm, self.d2, 1e-6);

        let q_umes = backend::linear(&h_pair_n, &self.w_umes_q.w, nm, self.d2, 64);
        let z_umes_n = backend::rmsnorm(z_cur, &self.norm_umes_w.w, nm, self.d3, 1e-6);
        let (k_umes, v_umes, beta_umes) = if fast {
            let mut ku = Buf::uninit(nm * 64);
            let mut vu = Buf::uninit(nm * 64);
            let mut bu = Buf::uninit(nm * 4);
            backend::multi_linear_fwd_bf16(
                &z_umes_n,
                &[
                    (&self.w_umes_k.w, 64),
                    (&self.w_umes_v.w, 64),
                    (&self.w_umes_beta.w, 4),
                ],
                &mut [(&mut ku, 64), (&mut vu, 64), (&mut bu, 4)],
                nm,
                self.d3,
            );
            (ku, vu, bu)
        } else {
            (
                backend::linear(&z_umes_n, &self.w_umes_k.w, nm, self.d3, 64),
                backend::linear(&z_umes_n, &self.w_umes_v.w, nm, self.d3, 64),
                backend::linear(&z_umes_n, &self.w_umes_beta.w, nm, self.d3, 4),
            )
        };

        let (y_umes, umes_tp_opt) = ffi::clause_block_umes_fwd(
            &q_umes,
            &k_umes,
            &v_umes,
            &beta_umes,
            &self.umes_proto.w,
            &self.umes_init_k.w,
            &self.umes_init_v.w,
            &cbatch.seq_macro_offs_dev,
            &cbatch.identity_macro_offs_dev,
            n_seq,
            nm,
            blks_per_seq,
            w_blk,
            keep_tape,
        );

        let (y_to_d2, yu_d1) = if fast {
            let mut yd2 = Buf::uninit(nm * self.d2);
            let mut yd1 = Buf::uninit(nm * self.d1);
            backend::multi_linear_fwd_bf16(
                &y_umes,
                &[
                    (&self.w_umes_to_d2.w, self.d2),
                    (&self.w_umes_to_d1.w, self.d1),
                ],
                &mut [(&mut yd2, self.d2), (&mut yd1, self.d1)],
                nm,
                64,
            );
            (yd2, yd1)
        } else {
            (
                backend::linear(&y_umes, &self.w_umes_to_d2.w, nm, 64, self.d2),
                backend::linear(&y_umes, &self.w_umes_to_d1.w, nm, 64, self.d1),
            )
        };
        let h_len_in = backend::axpy(&h_pair_n, &y_to_d2, 1.0);
        let len_h_pre = backend::linear(&h_len_in, &self.w_len1.w, nm, self.d2, self.d2);
        let len_h_act = backend::relu2(&len_h_pre);
        let len_lin = backend::linear(
            &len_h_act,
            &self.w_len2.w,
            nm,
            self.d2,
            TURBO_CLAUSE_MAX_BYTES,
        );
        let len_logits32 =
            g02_ffi::add_row_slice(&len_lin, &self.b_len2.w, 0, nm, TURBO_CLAUSE_MAX_BYTES);

        let mut z_global = backend::axpy(&zc_d1, &zp_d1, 1.0);
        z_global = backend::axpy(&z_global, &yu_d1, 1.0);

        let (logits256_compact, aux_opt) =
            self.forward_canvas_compact(cbatch, &z_subslots, &z_global, keep_tape);

        let tape = match (umes_tp_opt, aux_opt) {
            (Some(umes_tape), Some((layer_tapes, x_last, h_base, tanh_g, h_coupled))) => {
                Some(ParallelDiffuserTape {
                    z_prev: clone_buf(z_prev),
                    z_cur: clone_buf(z_cur),
                    h_pair,
                    h_pair_n,
                    z_umes_n,
                    q_umes,
                    k_umes,
                    v_umes,
                    beta_umes,
                    umes_tape,
                    y_umes,
                    h_len_in,
                    len_h_pre,
                    len_h_act,
                    z_subslots,
                    z_global,
                    layer_tapes,
                    x_last,
                    h_base,
                    tanh_g,
                    h_coupled,
                    fast_bf16: fast,
                })
            }
            _ => None,
        };

        (len_logits32, logits256_compact, tape)
    }

    /// Evaluation-only compacted forward pass where strictly past blocks `< g` commit clean committed `z_past_clean`
    /// into the 128-slot `U-MES-KV` bank (matching `BD3-BPE` & `prefill_prompts_to_o1_banks` 1-to-1),
    /// while active block `g` queries `U-MES-KV` and unpacks bytes solely from revised `(z_prev, z_cur)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_eval_compact_with_past_umes(
        &self,
        z_prev: &Buf,
        z_cur: &Buf,
        z_past_clean: &Buf,
        cbatch: &ClauseByteCanvasBatch,
        n_seq: usize,
        blks_per_seq: usize,
        w_blk: usize,
    ) -> (Buf, Buf) {
        let nm = cbatch.n_clauses;
        let hc_d2 = backend::linear(z_cur, &self.w_cur_d2.w, nm, self.d3, self.d2);
        let z_subslots = backend::linear(
            z_cur,
            &self.w_cur_subslots.w,
            nm,
            self.d3,
            TURBO_SUBSLOTS * self.d1,
        );
        let zc_d1 = backend::linear(z_cur, &self.w_cur_d1.w, nm, self.d3, self.d1);
        let hp_d2 = backend::linear(z_prev, &self.w_prev_d2.w, nm, self.d3, self.d2);
        let zp_d1 = backend::linear(z_prev, &self.w_prev_d1.w, nm, self.d3, self.d1);

        let h_pair = backend::axpy(&hc_d2, &hp_d2, 1.0);
        let h_pair_n = backend::rmsnorm(&h_pair, &self.norm_pair.w, nm, self.d2, 1e-6);
        let q_umes = backend::linear(&h_pair_n, &self.w_umes_q.w, nm, self.d2, 64);

        let z_umes_n = backend::rmsnorm(z_past_clean, &self.norm_umes_w.w, nm, self.d3, 1e-6);
        let k_umes = backend::linear(&z_umes_n, &self.w_umes_k.w, nm, self.d3, 64);
        let v_umes = backend::linear(&z_umes_n, &self.w_umes_v.w, nm, self.d3, 64);
        let beta_umes = backend::linear(&z_umes_n, &self.w_umes_beta.w, nm, self.d3, 4);

        let (y_umes, _) = ffi::clause_block_umes_fwd(
            &q_umes,
            &k_umes,
            &v_umes,
            &beta_umes,
            &self.umes_proto.w,
            &self.umes_init_k.w,
            &self.umes_init_v.w,
            &cbatch.seq_macro_offs_dev,
            &cbatch.identity_macro_offs_dev,
            n_seq,
            nm,
            blks_per_seq,
            w_blk,
            false,
        );

        let y_to_d2 = backend::linear(&y_umes, &self.w_umes_to_d2.w, nm, 64, self.d2);
        let yu_d1 = backend::linear(&y_umes, &self.w_umes_to_d1.w, nm, 64, self.d1);

        let h_len_in = backend::axpy(&h_pair_n, &y_to_d2, 1.0);
        let len_h_pre = backend::linear(&h_len_in, &self.w_len1.w, nm, self.d2, self.d2);
        let len_h_act = backend::relu2(&len_h_pre);
        let len_lin = backend::linear(
            &len_h_act,
            &self.w_len2.w,
            nm,
            self.d2,
            TURBO_CLAUSE_MAX_BYTES,
        );
        let len_logits32 =
            g02_ffi::add_row_slice(&len_lin, &self.b_len2.w, 0, nm, TURBO_CLAUSE_MAX_BYTES);

        let mut z_global = backend::axpy(&zc_d1, &zp_d1, 1.0);
        z_global = backend::axpy(&z_global, &yu_d1, 1.0);

        let (logits256_compact, _) =
            self.forward_canvas_compact(cbatch, &z_subslots, &z_global, false);
        (len_logits32, logits256_compact)
    }

    pub fn backward_train_compact(
        &mut self,
        dlen_logits32: &Buf,
        dlogits256_compact: &Buf,
        cbatch: &ClauseByteCanvasBatch,
        comp_pass: Option<(&ClauseByteCanvasBatch, &Buf, &CanvasAuxTape)>,
        n_seq: usize,
        tp: &ParallelDiffuserTape,
    ) -> (Buf, Buf) {
        let nm = cbatch.n_clauses;
        let fast = tp.fast_bf16;
        let (mut dz_subslots, mut dz_global) = self.backward_canvas_compact(
            dlogits256_compact,
            cbatch,
            &tp.layer_tapes,
            &tp.x_last,
            &tp.h_base,
            &tp.tanh_g,
            &tp.h_coupled,
            fast,
        );
        if let Some((cb_b, dbyte_b, (lt_b, xl_b, hb_b, tg_b, hc_b))) = comp_pass {
            let (dz_sub_b, dz_glob_b) =
                self.backward_canvas_compact(dbyte_b, cb_b, lt_b, xl_b, hb_b, tg_b, hc_b, fast);
            dz_subslots = backend::axpy(&dz_subslots, &dz_sub_b, 1.0);
            dz_global = backend::axpy(&dz_global, &dz_glob_b, 1.0);
        }

        // Elastic Length Head backward
        g02_ffi::reduce_rows_to_slice(
            dlen_logits32,
            &mut self.b_len2.g,
            0,
            nm,
            TURBO_CLAUSE_MAX_BYTES,
        );
        let dlen_act = backend::linear_backward(
            dlen_logits32,
            &tp.len_h_act,
            &self.w_len2.w,
            &mut self.w_len2.g,
            nm,
            self.d2,
            TURBO_CLAUSE_MAX_BYTES,
        );
        let dlen_pre = backend::relu2_backward(&tp.len_h_pre, &dlen_act);
        let dh_len_in = backend::linear_backward(
            &dlen_pre,
            &tp.h_len_in,
            &self.w_len1.w,
            &mut self.w_len1.g,
            nm,
            self.d2,
            self.d2,
        );

        let dy_umes_tot = if fast {
            let mut dyu = Buf::uninit(nm * 64);
            backend::multi_linear_bwd_bf16(
                &tp.y_umes,
                &mut [
                    (&self.w_umes_to_d2.w, &mut self.w_umes_to_d2.g, self.d2),
                    (&self.w_umes_to_d1.w, &mut self.w_umes_to_d1.g, self.d1),
                ],
                &[(&dh_len_in, self.d2), (&dz_global, self.d1)],
                &mut dyu,
                0.0,
                nm,
                64,
            );
            dyu
        } else {
            let dy_d1 = backend::linear_backward(
                &dz_global,
                &tp.y_umes,
                &self.w_umes_to_d1.w,
                &mut self.w_umes_to_d1.g,
                nm,
                64,
                self.d1,
            );
            let dy_d2 = backend::linear_backward(
                &dh_len_in,
                &tp.y_umes,
                &self.w_umes_to_d2.w,
                &mut self.w_umes_to_d2.g,
                nm,
                64,
                self.d2,
            );
            backend::axpy(&dy_d1, &dy_d2, 1.0)
        };

        let (dq_umes, dk_umes, dv_umes, dbeta_umes) = ffi::clause_block_umes_bwd(
            &tp.q_umes,
            &tp.k_umes,
            &tp.v_umes,
            &tp.beta_umes,
            &self.umes_proto.w,
            &tp.umes_tape,
            &dy_umes_tot,
            &cbatch.seq_macro_offs_dev,
            &cbatch.identity_macro_offs_dev,
            &mut self.umes_proto.g,
            &mut self.umes_init_k.g,
            &mut self.umes_init_v.g,
            n_seq,
            nm,
        );

        let dz_umes_n = if fast {
            let mut dzun = Buf::uninit(nm * self.d3);
            backend::multi_linear_bwd_bf16(
                &tp.z_umes_n,
                &mut [
                    (&self.w_umes_k.w, &mut self.w_umes_k.g, 64),
                    (&self.w_umes_v.w, &mut self.w_umes_v.g, 64),
                    (&self.w_umes_beta.w, &mut self.w_umes_beta.g, 4),
                ],
                &[(&dk_umes, 64), (&dv_umes, 64), (&dbeta_umes, 4)],
                &mut dzun,
                0.0,
                nm,
                self.d3,
            );
            dzun
        } else {
            let dz_un_k = backend::linear_backward(
                &dk_umes,
                &tp.z_umes_n,
                &self.w_umes_k.w,
                &mut self.w_umes_k.g,
                nm,
                self.d3,
                64,
            );
            let dz_un_v = backend::linear_backward(
                &dv_umes,
                &tp.z_umes_n,
                &self.w_umes_v.w,
                &mut self.w_umes_v.g,
                nm,
                self.d3,
                64,
            );
            let dz_un_b = backend::linear_backward(
                &dbeta_umes,
                &tp.z_umes_n,
                &self.w_umes_beta.w,
                &mut self.w_umes_beta.g,
                nm,
                self.d3,
                4,
            );
            let mut s = backend::axpy(&dz_un_k, &dz_un_v, 1.0);
            s = backend::axpy(&s, &dz_un_b, 1.0);
            s
        };
        let dz_cur_umes = backend::rmsnorm_backward(
            &tp.z_cur,
            &self.norm_umes_w.w,
            &dz_umes_n,
            &mut self.norm_umes_w.g,
            nm,
            self.d3,
            1e-6,
        );

        let dh_pair_q = backend::linear_backward(
            &dq_umes,
            &tp.h_pair_n,
            &self.w_umes_q.w,
            &mut self.w_umes_q.g,
            nm,
            self.d2,
            64,
        );
        let dh_pair_n = backend::axpy(&dh_len_in, &dh_pair_q, 1.0);
        let dh_pair = backend::rmsnorm_backward(
            &tp.h_pair,
            &self.norm_pair.w,
            &dh_pair_n,
            &mut self.norm_pair.g,
            nm,
            self.d2,
            1e-6,
        );

        let (dz_prev, dz_cur_lin) = if fast {
            let mut dzc = Buf::uninit(nm * self.d3);
            backend::multi_linear_bwd_bf16(
                &tp.z_cur,
                &mut [
                    (&self.w_cur_d2.w, &mut self.w_cur_d2.g, self.d2),
                    (
                        &self.w_cur_subslots.w,
                        &mut self.w_cur_subslots.g,
                        TURBO_SUBSLOTS * self.d1,
                    ),
                    (&self.w_cur_d1.w, &mut self.w_cur_d1.g, self.d1),
                ],
                &[
                    (&dh_pair, self.d2),
                    (&dz_subslots, TURBO_SUBSLOTS * self.d1),
                    (&dz_global, self.d1),
                ],
                &mut dzc,
                0.0,
                nm,
                self.d3,
            );
            let mut dzp = Buf::uninit(nm * self.d3);
            backend::multi_linear_bwd_bf16(
                &tp.z_prev,
                &mut [
                    (&self.w_prev_d2.w, &mut self.w_prev_d2.g, self.d2),
                    (&self.w_prev_d1.w, &mut self.w_prev_d1.g, self.d1),
                ],
                &[(&dh_pair, self.d2), (&dz_global, self.d1)],
                &mut dzp,
                0.0,
                nm,
                self.d3,
            );
            (dzp, dzc)
        } else {
            let dz_cur_sub = backend::linear_backward(
                &dz_subslots,
                &tp.z_cur,
                &self.w_cur_subslots.w,
                &mut self.w_cur_subslots.g,
                nm,
                self.d3,
                TURBO_SUBSLOTS * self.d1,
            );
            let dz_cur_g1 = backend::linear_backward(
                &dz_global,
                &tp.z_cur,
                &self.w_cur_d1.w,
                &mut self.w_cur_d1.g,
                nm,
                self.d3,
                self.d1,
            );
            let dz_cur_d2 = backend::linear_backward(
                &dh_pair,
                &tp.z_cur,
                &self.w_cur_d2.w,
                &mut self.w_cur_d2.g,
                nm,
                self.d3,
                self.d2,
            );
            let dz_prev_g1 = backend::linear_backward(
                &dz_global,
                &tp.z_prev,
                &self.w_prev_d1.w,
                &mut self.w_prev_d1.g,
                nm,
                self.d3,
                self.d1,
            );
            let dz_prev_d2 = backend::linear_backward(
                &dh_pair,
                &tp.z_prev,
                &self.w_prev_d2.w,
                &mut self.w_prev_d2.g,
                nm,
                self.d3,
                self.d2,
            );
            let dzp = backend::axpy(&dz_prev_g1, &dz_prev_d2, 1.0);
            let mut dzc = backend::axpy(&dz_cur_sub, &dz_cur_g1, 1.0);
            dzc = backend::axpy(&dzc, &dz_cur_d2, 1.0);
            (dzp, dzc)
        };

        let dz_cur = backend::axpy(&dz_cur_lin, &dz_cur_umes, 1.0);
        (dz_prev, dz_cur)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn backward_canvas_only(
        &mut self,
        dlogits256: &Buf,
        cbatch: &ClauseByteCanvasBatch,
        layer_tapes: &[ClauseDiffLayerTape],
        x_last: &Buf,
        h_base: &Buf,
        tanh_g: &Buf,
        h_coupled: &Buf,
    ) -> (Buf, Buf) {
        let nm = cbatch.n_clauses;
        let rows = nm * TURBO_CLAUSE_MAX_BYTES;
        let dh_coupled = backend::linear_backward(
            dlogits256,
            h_coupled,
            &self.w_byte_head.w,
            &mut self.w_byte_head.g,
            rows,
            self.d1,
            256,
        );
        let dh_base = ffi::phase4_film_bwd_gpu(
            &dh_coupled,
            h_base,
            tanh_g,
            &cbatch.targets_u8_dev,
            None,
            Some(&cbatch.clause_lens_dev),
            &mut self.phase4_gate_emb.g,
            &mut self.phase4_shift_emb.g,
            rows,
            self.d1,
        );
        let mut dx_cur = backend::rmsnorm_backward(
            x_last,
            &self.norm_out.w,
            &dh_base,
            &mut self.norm_out.g,
            rows,
            self.d1,
            1e-6,
        );
        for (l, ltp) in self.layers.iter_mut().rev().zip(layer_tapes.iter().rev()) {
            dx_cur = l.backward(&dx_cur, &cbatch.clause_lens_dev, nm, ltp);
        }
        ffi::clause32_embed_bwd(
            &cbatch.tok_ids_u16_dev,
            &cbatch.clause_lens_dev,
            Some(&cbatch.seam_prev3_u16_dev),
            &dx_cur,
            &mut self.tok_emb.g,
            &mut self.pos_emb.g,
            &mut self.len_emb.g,
            &mut self.seam_emb0.g,
            &mut self.seam_emb1.g,
            &mut self.seam_emb2.g,
            nm,
            self.d1,
        )
    }

    /// Exact analytical backward of `forward_train` (with optional complementary mask second canvas pass!).
    pub fn backward_train_ex(
        &mut self,
        dlen_logits32: &Buf,
        dlogits256: &Buf,
        cbatch: &ClauseByteCanvasBatch,
        comp_pass: Option<(&ClauseByteCanvasBatch, &Buf, &CanvasAuxTape)>,
        n_seq: usize,
        tp: &ParallelDiffuserTape,
    ) -> (Buf, Buf) {
        let nm = cbatch.n_clauses;
        let (mut dz_subslots, mut dz_global) = self.backward_canvas_only(
            dlogits256,
            cbatch,
            &tp.layer_tapes,
            &tp.x_last,
            &tp.h_base,
            &tp.tanh_g,
            &tp.h_coupled,
        );
        if let Some((cb_b, dbyte_b, (lt_b, xl_b, hb_b, tg_b, hc_b))) = comp_pass {
            let (dz_sub_b, dz_glob_b) =
                self.backward_canvas_only(dbyte_b, cb_b, lt_b, xl_b, hb_b, tg_b, hc_b);
            dz_subslots = backend::axpy(&dz_subslots, &dz_sub_b, 1.0);
            dz_global = backend::axpy(&dz_global, &dz_glob_b, 1.0);
        }

        let dz_cur_sub = backend::linear_backward(
            &dz_subslots,
            &tp.z_cur,
            &self.w_cur_subslots.w,
            &mut self.w_cur_subslots.g,
            nm,
            self.d3,
            TURBO_SUBSLOTS * self.d1,
        );
        let dz_cur_g1 = backend::linear_backward(
            &dz_global,
            &tp.z_cur,
            &self.w_cur_d1.w,
            &mut self.w_cur_d1.g,
            nm,
            self.d3,
            self.d1,
        );
        let dz_prev_g1 = backend::linear_backward(
            &dz_global,
            &tp.z_prev,
            &self.w_prev_d1.w,
            &mut self.w_prev_d1.g,
            nm,
            self.d3,
            self.d1,
        );
        let dy_umes_d1 = backend::linear_backward(
            &dz_global,
            &tp.y_umes,
            &self.w_umes_to_d1.w,
            &mut self.w_umes_to_d1.g,
            nm,
            64,
            self.d1,
        );

        // 3. Elastic Length Head backward
        g02_ffi::reduce_rows_to_slice(
            dlen_logits32,
            &mut self.b_len2.g,
            0,
            nm,
            TURBO_CLAUSE_MAX_BYTES,
        );
        let dlen_act = backend::linear_backward(
            dlen_logits32,
            &tp.len_h_act,
            &self.w_len2.w,
            &mut self.w_len2.g,
            nm,
            self.d2,
            TURBO_CLAUSE_MAX_BYTES,
        );
        let dlen_pre = backend::relu2_backward(&tp.len_h_pre, &dlen_act);
        let dh_len_in = backend::linear_backward(
            &dlen_pre,
            &tp.h_len_in,
            &self.w_len1.w,
            &mut self.w_len1.g,
            nm,
            self.d2,
            self.d2,
        );
        let dy_umes_d2 = backend::linear_backward(
            &dh_len_in,
            &tp.y_umes,
            &self.w_umes_to_d2.w,
            &mut self.w_umes_to_d2.g,
            nm,
            64,
            self.d2,
        );
        let dy_umes_tot = backend::axpy(&dy_umes_d1, &dy_umes_d2, 1.0);

        // 2. Clause-level Block-Boundary U-MES-KV backward
        let (dq_umes, dk_umes, dv_umes, dbeta_umes) = ffi::clause_block_umes_bwd(
            &tp.q_umes,
            &tp.k_umes,
            &tp.v_umes,
            &tp.beta_umes,
            &self.umes_proto.w,
            &tp.umes_tape,
            &dy_umes_tot,
            &cbatch.seq_macro_offs_dev,
            &cbatch.identity_macro_offs_dev,
            &mut self.umes_proto.g,
            &mut self.umes_init_k.g,
            &mut self.umes_init_v.g,
            n_seq,
            nm,
        );

        let dz_un_k = backend::linear_backward(
            &dk_umes,
            &tp.z_umes_n,
            &self.w_umes_k.w,
            &mut self.w_umes_k.g,
            nm,
            self.d3,
            64,
        );
        let dz_un_v = backend::linear_backward(
            &dv_umes,
            &tp.z_umes_n,
            &self.w_umes_v.w,
            &mut self.w_umes_v.g,
            nm,
            self.d3,
            64,
        );
        let dz_un_b = backend::linear_backward(
            &dbeta_umes,
            &tp.z_umes_n,
            &self.w_umes_beta.w,
            &mut self.w_umes_beta.g,
            nm,
            self.d3,
            4,
        );
        let mut dz_umes_n = backend::axpy(&dz_un_k, &dz_un_v, 1.0);
        dz_umes_n = backend::axpy(&dz_umes_n, &dz_un_b, 1.0);
        let dz_cur_umes = backend::rmsnorm_backward(
            &tp.z_cur,
            &self.norm_umes_w.w,
            &dz_umes_n,
            &mut self.norm_umes_w.g,
            nm,
            self.d3,
            1e-6,
        );

        // 1. Pairwise conditioning backward
        let dh_pair_q = backend::linear_backward(
            &dq_umes,
            &tp.h_pair_n,
            &self.w_umes_q.w,
            &mut self.w_umes_q.g,
            nm,
            self.d2,
            64,
        );
        let dh_pair_n = backend::axpy(&dh_len_in, &dh_pair_q, 1.0);
        let dh_pair = backend::rmsnorm_backward(
            &tp.h_pair,
            &self.norm_pair.w,
            &dh_pair_n,
            &mut self.norm_pair.g,
            nm,
            self.d2,
            1e-6,
        );
        let dz_cur_d2 = backend::linear_backward(
            &dh_pair,
            &tp.z_cur,
            &self.w_cur_d2.w,
            &mut self.w_cur_d2.g,
            nm,
            self.d3,
            self.d2,
        );
        let dz_prev_d2 = backend::linear_backward(
            &dh_pair,
            &tp.z_prev,
            &self.w_prev_d2.w,
            &mut self.w_prev_d2.g,
            nm,
            self.d3,
            self.d2,
        );

        let dz_prev = backend::axpy(&dz_prev_g1, &dz_prev_d2, 1.0);
        let mut dz_cur = backend::axpy(&dz_cur_sub, &dz_cur_g1, 1.0);
        dz_cur = backend::axpy(&dz_cur, &dz_cur_umes, 1.0);
        dz_cur = backend::axpy(&dz_cur, &dz_cur_d2, 1.0);
        (dz_prev, dz_cur)
    }

    /// 100% GPU Zero-AR Parallel Elastic Intra-Clause Byte Diffusion Decode (`S_surf = 1` or `2` sweeps!):
    ///   Given `[bsz * w_blk, d3]` converged macro fibers `(z_prev_blk, z_cur_blk)` and stateful `[bsz, 4, 32, 16]` `umes_k, umes_v`,
    ///   predicts elastic clause lengths `\hat{L}_m \in [1, 32]`, runs `s_surf` parallel 32-byte diffusion sweeps across all
    ///   `bsz * w_blk` clauses simultaneously on GPU, and projects onto 100% RFC-3629 valid UTF-8!
    #[allow(clippy::too_many_arguments)]
    pub fn decode_blocks_parallel_gpu(
        &self,
        z_prev_blk: &Buf,
        z_cur_blk: &Buf,
        umes_state_k: &Buf,
        umes_state_v: &Buf,
        init_seam_prev3_opt: Option<&[u16]>, // optional [bsz * w_blk * 3] initial seam
        pinned_lens_opt: Option<&BiRawDev>,
        pinned_bytes32_opt: Option<&BiRawDev>,
        is_pinned_clause_opt: Option<&BiRawDev>,
        bsz: usize,
        w_blk: usize,
        s_surf: usize,
        remask_ratio: f32,
        temperature: f32,
        seed: u64,
    ) -> (BiRawDev, BiRawDev) {
        let nm = bsz * w_blk;

        // 1. Pairwise clause features + O(1) stateful U-MES-KV read
        let hc_d2 = backend::linear(z_cur_blk, &self.w_cur_d2.w, nm, self.d3, self.d2);
        let hp_d2 = backend::linear(z_prev_blk, &self.w_prev_d2.w, nm, self.d3, self.d2);
        let h_pair = backend::axpy(&hc_d2, &hp_d2, 1.0);
        let h_pair_n = backend::rmsnorm(&h_pair, &self.norm_pair.w, nm, self.d2, 1e-6);

        let q_umes = backend::linear(&h_pair_n, &self.w_umes_q.w, nm, self.d2, 64);
        let y_umes = ffi::umes_state_read(&q_umes, umes_state_k, umes_state_v, bsz, w_blk);

        // 2. Elastic Clause Byte-Length Prediction on GPU (\hat{L}_m in 1..=32)
        let y_to_d2 = backend::linear(&y_umes, &self.w_umes_to_d2.w, nm, 64, self.d2);
        let h_len_in = backend::axpy(&h_pair_n, &y_to_d2, 1.0);
        let len_h_act = backend::relu2(&backend::linear(
            &h_len_in,
            &self.w_len1.w,
            nm,
            self.d2,
            self.d2,
        ));
        let len_lin = backend::linear(
            &len_h_act,
            &self.w_len2.w,
            nm,
            self.d2,
            TURBO_CLAUSE_MAX_BYTES,
        );
        let len_logits32 =
            g02_ffi::add_row_slice(&len_lin, &self.b_len2.w, 0, nm, TURBO_CLAUSE_MAX_BYTES);
        let (pred_lens_dev, mut tok_ids_dev) =
            ffi::predict_clause_lens_gpu(&len_logits32, pinned_lens_opt, 1, 24, nm);

        // 3. 8-Subslot Unpacker + Global Clause Context (computed ONCE across all S_surf sweeps!)
        let z_subslots = backend::linear(
            z_cur_blk,
            &self.w_cur_subslots.w,
            nm,
            self.d3,
            TURBO_SUBSLOTS * self.d1,
        );
        let zc_d1 = backend::linear(z_cur_blk, &self.w_cur_d1.w, nm, self.d3, self.d1);
        let zp_d1 = backend::linear(z_prev_blk, &self.w_prev_d1.w, nm, self.d3, self.d1);
        let yu_d1 = backend::linear(&y_umes, &self.w_umes_to_d1.w, nm, 64, self.d1);
        let mut z_global = backend::axpy(&zc_d1, &zp_d1, 1.0);
        z_global = backend::axpy(&z_global, &yu_d1, 1.0);

        let default_seam;
        let seam_slice = if let Some(s) = init_seam_prev3_opt {
            s
        } else {
            default_seam = vec![256u16; nm * 3];
            &default_seam
        };
        let mut seam_dev = BiRawDev::from_u16(seam_slice);

        // 4. S_surf Parallel Discrete Diffusion Sweeps (Fused 4-Phase Micro-Slot FiLM + Utf8Dfa, ZERO host roundtrips!)
        let sweeps = s_surf.max(1);
        let mut h_base = self.forward_canvas_backbone_only(
            &tok_ids_dev,
            &pred_lens_dev,
            Some(&seam_dev),
            &z_subslots,
            &z_global,
            nm,
        );
        for sw in 1..sweeps {
            let sched_ratio = if sweeps == 2 {
                remask_ratio
            } else if sweeps == 3 {
                if sw == 1 {
                    0.65
                } else {
                    0.32
                }
            } else {
                let lin = 1.0 - (sw as f32) / (sweeps as f32);
                if sw == 1 {
                    lin.min(0.65)
                } else if sw == 2 {
                    lin.min(0.38)
                } else if sw == 3 {
                    lin.min(0.32)
                } else {
                    lin.max(remask_ratio * 0.35)
                }
            };
            ffi::phase4_low_conf_remask_gpu(
                &h_base,
                &self.phase4_gate_emb.w,
                &self.phase4_shift_emb.w,
                &self.w_byte_head.w,
                &pred_lens_dev,
                sched_ratio,
                temperature,
                seed ^ ((sw as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
                w_blk,
                &mut tok_ids_dev,
                Some(&mut seam_dev),
                nm,
                self.d1,
            );
            h_base = self.forward_canvas_backbone_only(
                &tok_ids_dev,
                &pred_lens_dev,
                Some(&seam_dev),
                &z_subslots,
                &z_global,
                nm,
            );
        }

        // 5. Final Fused GPU 4-Phase Micro-Slot FiLM + RFC-3629 `Utf8Dfa` Projection & SUBS Carry-Over Decode
        ffi::phase4_utf8_clause_decode_gpu(
            &h_base,
            &self.phase4_gate_emb.w,
            &self.phase4_shift_emb.w,
            &self.w_byte_head.w,
            &pred_lens_dev,
            if sweeps > 1 { Some(&tok_ids_dev) } else { None },
            pinned_bytes32_opt,
            is_pinned_clause_opt,
            temperature,
            seed,
            nm,
            self.d1,
        )
    }
}

// =============================================================================
// 5. Zero-Leakage `MaskedByteEvidenceEncoder` & Unified `BiUiceTurboModel` (`v0.5`)
// =============================================================================

pub struct MaskedByteEvidenceTape {
    pub h_obs: Buf,
    pub h_obs_n: Buf,
    pub h1_pre: Buf,
    pub h1_act: Buf,
    pub e_obs_pre: Buf,
}

/// Strictly Zero-Leakage Masked-Byte Bottom-Up Evidence Encoder (`v0.5`):
///   - Reads ONLY `cbatch.compact_tok_u16_dev` (`0..255` visible bytes; `256` `[MASK]` is skipped completely!)
///     and `cbatch.clause_b_offs_dev` (never accepts `targets_u8`!).
///   - Projects visible-byte evidence onto `(S^3_2)^B` quaternion-block fibers `e_obs [nm, d3]` + `vis_frac [nm]`,
///     enabling `Tier-3` `Spin-VO-RoPE + WarpBiScan` to propagate partial byte observations bidirectionally across the block.
pub struct MaskedByteEvidenceEncoder {
    pub d1: usize,
    pub d2: usize,
    pub d3: usize,
    pub n_blocks_q: usize,
    pub obs_tok_emb: G02Param, // [256, d1]
    pub obs_pos_emb: G02Param, // [TURBO_CLAUSE_MAX_BYTES, d1]
    pub norm_obs: G02Param,    // [d1]
    pub w_obs1: G02Param,      // [d2, d1]
    pub w_obs2: G02Param,      // [d3, d2]
    pub b_obs2: G02Param,      // [d3] (non-zero prior anchor before sphere2_norm when vis_cnt == 0)
}

impl MaskedByteEvidenceEncoder {
    pub fn new(spec: &Galois02Spec, rng: &mut Rng) -> Self {
        let d1 = spec.d1;
        let d2 = spec.d2;
        let d3 = spec.d3;
        let std_d1 = (1.0 / (d1 as f32)).sqrt();
        let std_d2 = (1.0 / (d2 as f32)).sqrt();
        Self {
            d1,
            d2,
            d3,
            n_blocks_q: d3 / 4,
            obs_tok_emb: G02Param::embed_or_head(256, d1, std_d1, rng),
            obs_pos_emb: G02Param::embed_or_head(TURBO_CLAUSE_MAX_BYTES, d1, 0.5 * std_d1, rng),
            norm_obs: G02Param::vector_fill(d1, 1.0),
            w_obs1: G02Param::matrix(d2, d1, std_d1, rng),
            w_obs2: G02Param::matrix(d3, d2, std_d2, rng),
            b_obs2: G02Param::vector_fill(d3, 0.5),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([
            &self.obs_tok_emb,
            &self.obs_pos_emb,
            &self.norm_obs,
            &self.w_obs1,
            &self.w_obs2,
            &self.b_obs2,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.obs_tok_emb,
            &mut self.obs_pos_emb,
            &mut self.norm_obs,
            &mut self.w_obs1,
            &mut self.w_obs2,
            &mut self.b_obs2,
        ]);
    }

    pub fn forward(
        &self,
        cbatch: &ClauseByteCanvasBatch,
        keep_tape: bool,
    ) -> (Buf, Buf, Option<MaskedByteEvidenceTape>) {
        let nm = cbatch.n_clauses;
        let (h_obs, vis_frac) = ffi::masked_evidence_pool_fwd_gpu(
            &cbatch.compact_tok_u16_dev,
            &cbatch.clause_b_offs_dev,
            &self.obs_tok_emb.w,
            &self.obs_pos_emb.w,
            nm,
            self.d1,
        );
        let h_obs_n = backend::rmsnorm(&h_obs, &self.norm_obs.w, nm, self.d1, 1e-6);
        let h1_pre = backend::linear(&h_obs_n, &self.w_obs1.w, nm, self.d1, self.d2);
        let h1_act = backend::relu2(&h1_pre);
        let e_obs_lin = backend::linear(&h1_act, &self.w_obs2.w, nm, self.d2, self.d3);
        let e_obs_pre = g02_ffi::add_row_slice(&e_obs_lin, &self.b_obs2.w, 0, nm, self.d3);
        let e_obs = gopa_ffi::sphere2_norm_fwd(&e_obs_pre, nm * self.n_blocks_q);

        let tape = if keep_tape {
            Some(MaskedByteEvidenceTape {
                h_obs,
                h_obs_n,
                h1_pre,
                h1_act,
                e_obs_pre,
            })
        } else {
            None
        };
        (e_obs, vis_frac, tape)
    }

    pub fn backward(
        &mut self,
        de_obs: &Buf,
        cbatch: &ClauseByteCanvasBatch,
        tp: &MaskedByteEvidenceTape,
    ) {
        let nm = cbatch.n_clauses;
        let de_obs_pre = gopa_ffi::sphere2_norm_bwd(&tp.e_obs_pre, de_obs, nm * self.n_blocks_q);
        g02_ffi::reduce_rows_to_slice(&de_obs_pre, &mut self.b_obs2.g, 0, nm, self.d3);
        let dh1_act = backend::linear_backward(
            &de_obs_pre,
            &tp.h1_act,
            &self.w_obs2.w,
            &mut self.w_obs2.g,
            nm,
            self.d2,
            self.d3,
        );
        let dh1_pre = backend::relu2_backward(&tp.h1_pre, &dh1_act);
        let dh_obs_n = backend::linear_backward(
            &dh1_pre,
            &tp.h_obs_n,
            &self.w_obs1.w,
            &mut self.w_obs1.g,
            nm,
            self.d1,
            self.d2,
        );
        let dh_obs = backend::rmsnorm_backward(
            &tp.h_obs,
            &self.norm_obs.w,
            &dh_obs_n,
            &mut self.norm_obs.g,
            nm,
            self.d1,
            1e-6,
        );
        ffi::masked_evidence_pool_bwd_gpu(
            &cbatch.compact_tok_u16_dev,
            &cbatch.clause_b_offs_dev,
            &dh_obs,
            &mut self.obs_tok_emb.g,
            &mut self.obs_pos_emb.g,
            nm,
            self.d1,
        );
    }
}

pub struct BiUiceTurboModel {
    pub spec: Galois02Spec,
    pub hp: BiUiceTurboHyperParams,
    pub tier1: Tier1Wing,
    pub tier2: Tier2Wing,
    pub tier3: BiUiceTier3Trunk,
    pub time_cond: SpinTimeStepConditioner,
    pub surf_diff: ParallelElasticByteDiffuser,
    pub evidence_enc: MaskedByteEvidenceEncoder,
    pub sigreg_dirs_d3: Buf,
}

impl BiUiceTurboModel {
    pub fn new(spec: Galois02Spec, hp: BiUiceTurboHyperParams, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let tier1 = Tier1Wing::new(&spec, &mut rng);
        let tier2 = Tier2Wing::new(&spec, &mut rng);
        let tier3 = BiUiceTier3Trunk::new(&spec, hp.k_hyp, &mut rng);
        let time_cond = SpinTimeStepConditioner::new(spec.d3, &mut rng);
        let surf_diff = ParallelElasticByteDiffuser::new(&spec, &mut rng);
        let evidence_enc = MaskedByteEvidenceEncoder::new(&spec, &mut rng);
        let sigreg_dirs_d3 = sample_unit_directions(SIGREG_NUM_DIRS, spec.d3, seed ^ 0x5162_7582);

        Self {
            spec,
            hp,
            tier1,
            tier2,
            tier3,
            time_cond,
            surf_diff,
            evidence_enc,
            sigreg_dirs_d3,
        }
    }

    /// Collects strictly the active unique parameters of `BiUiceTurboModel` (`0` dead parameters!).
    pub fn collect_params(&self) -> Vec<&G02Param> {
        let mut out = Vec::with_capacity(256);
        // 1. Tier-1 Left Bottom-Up Encoder
        out.extend([
            &self.tier1.byte_emb,
            &self.tier1.w_char_pack,
            &self.tier1.norm_left,
        ]);
        for b in &self.tier1.left_blocks {
            b.collect_params(&mut out);
        }
        // 2. Tier-2 Left Bottom-Up Encoder
        out.extend([&self.tier2.w_word_pack, &self.tier2.norm_left]);
        for b in &self.tier2.left_blocks {
            b.collect_params(&mut out);
        }
        // 3. Tier-3 Bi-Sweep Spin-Gauge Refiner (active core + encoder + anchors + heads)
        self.tier3.encoder.collect_params(&mut out);
        out.push(&self.tier3.z_bos_raw);
        self.tier3.mask_anchors.collect_params(&mut out);
        out.extend([&self.tier3.w_self_cond, &self.tier3.w_conf_emb]);
        for b in &self.tier3.prelude {
            b.collect_params(&mut out);
        }
        for b in &self.tier3.core_blocks {
            b.collect_params(&mut out);
        }
        self.tier3.bi_sweep.collect_params(&mut out);
        out.extend([&self.tier3.sweep_emb, &self.tier3.beta_write]);
        for b in &self.tier3.coda {
            b.collect_params(&mut out);
        }
        out.extend([
            &self.tier3.norm_out,
            &self.tier3.w_step_op,
            &self.tier3.eta_step,
            &self.tier3.w_conf_head,
            &self.tier3.b_conf_head,
        ]);
        self.tier3.op_head.collect_params(&mut out);
        // 4. Continuous Spin-Shortcut Time/Step Conditioner + Parallel Elastic Byte Diffuser + Masked-Byte Evidence Encoder
        self.time_cond.collect_params(&mut out);
        self.surf_diff.collect_params(&mut out);
        self.evidence_enc.collect_params(&mut out);
        out
    }

    pub fn collect_params_mut(&mut self) -> Vec<&mut G02Param> {
        let mut out = Vec::with_capacity(256);
        out.extend([
            &mut self.tier1.byte_emb,
            &mut self.tier1.w_char_pack,
            &mut self.tier1.norm_left,
        ]);
        for b in &mut self.tier1.left_blocks {
            b.collect_params_mut(&mut out);
        }
        out.extend([&mut self.tier2.w_word_pack, &mut self.tier2.norm_left]);
        for b in &mut self.tier2.left_blocks {
            b.collect_params_mut(&mut out);
        }
        self.tier3.encoder.collect_params_mut(&mut out);
        out.push(&mut self.tier3.z_bos_raw);
        self.tier3.mask_anchors.collect_params_mut(&mut out);
        out.extend([&mut self.tier3.w_self_cond, &mut self.tier3.w_conf_emb]);
        for b in &mut self.tier3.prelude {
            b.collect_params_mut(&mut out);
        }
        for b in &mut self.tier3.core_blocks {
            b.collect_params_mut(&mut out);
        }
        self.tier3.bi_sweep.collect_params_mut(&mut out);
        out.extend([&mut self.tier3.sweep_emb, &mut self.tier3.beta_write]);
        for b in &mut self.tier3.coda {
            b.collect_params_mut(&mut out);
        }
        out.extend([
            &mut self.tier3.norm_out,
            &mut self.tier3.w_step_op,
            &mut self.tier3.eta_step,
            &mut self.tier3.w_conf_head,
            &mut self.tier3.b_conf_head,
        ]);
        self.tier3.op_head.collect_params_mut(&mut out);
        self.time_cond.collect_params_mut(&mut out);
        self.surf_diff.collect_params_mut(&mut out);
        self.evidence_enc.collect_params_mut(&mut out);
        out
    }

    pub fn exact_unique_params(&self) -> usize {
        self.collect_params().iter().map(|p| p.w.len()).sum()
    }

    pub fn zero_grad(&mut self) {
        let mut ps = self.collect_params_mut();
        let mut gs: Vec<&mut Buf> = ps.iter_mut().map(|p| &mut p.g).collect();
        backend::multi_zero_grad(&mut gs);
    }

    /// Runs 1 complete End-to-End `Bi-UICE Turbo` Training / Eval Step:
    ///   - Bottom-Up `Tier1Left -> Tier2Left -> ClauseFiberEncoder` (`once`)
    ///   - Read-Only Past Shared-Bank Snapshots `M_{<M_g}` (`Invariant II`)
    ///   - Exact `(S^3_2)^B` Geodesic SLERP Corruption + Spin-Shortcut Geodesic Self-Distillation (`25%`)
    ///   - Parallel Elastic Intra-Clause 32-Byte Discrete Diffusion (`L_len + L_byte_diff`)
    ///   - Full analytical CUDA backpropagation across all active parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_turbo(
        &mut self,
        seqs: &[&[u8]],
        step_seed: u64,
        compute_grad: bool,
        enable_stochastic_drop: bool,
        collect_telem: bool,
        force_self_cond: Option<bool>,
        force_shortcut: Option<bool>,
        force_pattern: Option<CorruptionPattern>,
        frozen_target_sg: Option<&Buf>,
    ) -> BiUiceTurboStepStats {
        self.run_batch_turbo_ex(
            seqs,
            step_seed,
            compute_grad,
            enable_stochastic_drop,
            collect_telem,
            force_self_cond,
            force_shortcut,
            force_pattern,
            frozen_target_sg,
            None,
        )
    }

    /// Extended End-to-End `Bi-UICE Turbo v0.5` Training / Eval Step with joint Masked-Byte Bottom-Up Evidence conditioning:
    ///   - On `50%` of non-shortcut stochastic steps (or `force_byte_evidence == Some(true)`), conditions `Tier-3`
    ///     solely on visible unmasked bytes via `MaskedByteEvidenceEncoder` (`0` masked-byte leakage!) and backprops
    ///     end-to-end through `surf_diff -> Tier-3 -> slerp2 -> (mu_raw, evidence_enc)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_batch_turbo_ex(
        &mut self,
        seqs: &[&[u8]],
        step_seed: u64,
        compute_grad: bool,
        enable_stochastic_drop: bool,
        collect_telem: bool,
        force_self_cond: Option<bool>,
        force_shortcut: Option<bool>,
        force_pattern: Option<CorruptionPattern>,
        frozen_target_sg: Option<&Buf>,
        force_byte_evidence: Option<bool>,
    ) -> BiUiceTurboStepStats {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let nm = tb.total_macros;
        let d3 = self.spec.d3;
        let b_q = d3 / 4;
        let k_hyp = self.hp.k_hyp;
        let w_blk = self.hp.w_blk.clamp(1, BI_MAX_W_BLK);

        // 1. Bottom-Up Encode ONCE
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
        let fast_bf16 = backend::is_fast_gemm();

        let flat_to_slot_i32: Vec<i32> = layout
            .flat_to_canvas_slot
            .iter()
            .map(|&s| s as i32)
            .collect();
        let flat_to_slot_dev = BiRawDev::from_i32(&flat_to_slot_i32);
        let e_target_src = frozen_target_sg.unwrap_or(&e_true);
        let (e_target_canvas_sg, f_init_buf) = ffi::pack_canvas_and_finit_gpu(
            e_target_src,
            &z_bos_sphere,
            &flat_to_slot_dev,
            &layout.blk_valid_dev,
            nm,
            tb.batch_size,
            layout.blks_per_seq,
            w_blk,
            d3,
        );

        // 2. Read-Only Past Shared-Bank Snapshots M_{<M_g} (`0` host syncs!)
        let (past_bank_snaps, _) =
            self.tier3
                .build_readonly_past_banks(&e_target_canvas_sg, &layout, None, false);

        // 3. Exact Geodesic SLERP Corruption OR Zero-Leakage Masked-Byte Evidence Conditioning
        let mu_sph_buf = self.tier3.mask_anchors.mu_spherical();
        let mut rng = Rng::new(step_seed ^ 0x9911_2233);
        let seam_p = if enable_stochastic_drop {
            self.hp.p_mask_seam_prefix3
        } else {
            0.0
        };

        let p_sc_use = if enable_stochastic_drop && force_byte_evidence != Some(true) {
            self.hp.p_shortcut
        } else {
            0.0
        };
        let corrupt = sample_geodesic_slerp_corruption(
            &e_target_canvas_sg,
            &mu_sph_buf,
            &layout,
            d3,
            step_seed ^ 0x702B_0260,
            p_sc_use,
            force_pattern,
            force_shortcut,
        );

        let use_byte_evidence = match force_byte_evidence {
            Some(v) => v && !corrupt.is_shortcut_step,
            None => {
                !corrupt.is_shortcut_step
                    && enable_stochastic_drop
                    && force_pattern.is_none()
                    && rng.uniform_f32() < 0.40
            }
        };

        let (cbatch, comp_cb_opt, len_clause_weights_opt) = if use_byte_evidence {
            let cb = ClauseByteCanvasBatch::build_with_block_mask(
                &tb,
                step_seed ^ 0xCAFE_BEEF,
                seam_p,
                None,
                Some(w_blk),
                false,
                None,
            );
            let lw = cb.blind_calibrated_len_weights();
            (cb, None, Some(lw))
        } else if enable_stochastic_drop {
            let (cba, cbb) = ClauseByteCanvasBatch::build_complementary_pair(
                &tb,
                step_seed ^ 0xCAFE_BEEF,
                seam_p,
            );
            (cba, Some(cbb), None)
        } else {
            (
                ClauseByteCanvasBatch::build(&tb, step_seed ^ 0xCAFE_BEEF, seam_p, None),
                None,
                None,
            )
        };

        let mut ev_pack_opt: Option<(Buf, Buf, Buf, Option<MaskedByteEvidenceTape>)> = None;
        let (
            active_z_corrupt,
            active_c_init,
            active_t_buf,
            active_d_buf,
            active_loss_w_mask,
            active_valid_mask,
        ) = if use_byte_evidence {
            let ev_mu_canvas = ffi::tile_mu_canvas_gpu(&mu_sph_buf, layout.n_blks_tot, w_blk, d3);
            let (e_obs, vis_frac, ev_tp) = self.evidence_enc.forward(&cbatch, compute_grad);
            let (e_obs_canvas, ev_alpha, ev_t, ev_d, ev_c, ev_lw, ev_val) =
                ffi::pack_evidence_canvas_gpu(
                    &ev_mu_canvas,
                    &e_obs,
                    &vis_frac,
                    &flat_to_slot_dev,
                    0.85,
                    1.0,
                    nm,
                    n_rows_canvas,
                    d3,
                );
            let z_ev = ffi::slerp2_fwd(&ev_mu_canvas, &e_obs_canvas, &ev_alpha, n_rows_canvas, b_q);
            ev_pack_opt = Some((ev_mu_canvas, e_obs_canvas, ev_alpha, ev_tp));
            (z_ev, ev_c, ev_t, ev_d, ev_lw, ev_val)
        } else {
            (
                clone_buf(&corrupt.z_corrupt),
                clone_buf(&corrupt.c_init),
                clone_buf(&corrupt.t_buf),
                clone_buf(&corrupt.d_buf),
                clone_buf(&corrupt.loss_weight_mask),
                clone_buf(&corrupt.valid_slot_mask),
            )
        };

        let use_sc = match force_self_cond {
            Some(v) => v,
            None => {
                !corrupt.is_shortcut_step
                    && enable_stochastic_drop
                    && rng.uniform_f32() < self.hp.p_self_cond
            }
        };

        // Optional Spin-Shortcut Teacher Target (2 half-steps of size d_half == 1 full-step of size d!)
        let mut shortcut_target_opt: Option<Buf> = None;
        let mut z_sc_opt: Option<Buf> = None;

        if corrupt.is_shortcut_step {
            // Half-step 1 (`sg`): t -> t - d_half
            let psi_h1 =
                self.time_cond
                    .forward_gpu(&corrupt.t_buf, &corrupt.d_half_buf, n_rows_canvas);
            let (_zd1, eh1, lg1, _cl1, _, _) = self.tier3.forward_refiner_sweep_ex(
                &corrupt.z_corrupt,
                &corrupt.c_init,
                None,
                Some(&psi_h1),
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                layout.n_blks_tot,
                w_blk,
                0,
                fast_bf16,
                false,
                false,
            );
            let pi1 = ffi::turbo_mode_softmax_gpu(&lg1, n_rows_canvas, k_hyp);
            let (e0_h1, _) = self.tier3.op_head.select_fiber_fwd(
                &eh1,
                &pi1,
                n_rows_canvas,
                true,
                self.hp.tau_op,
                false,
            );

            let mut gamma1 = vec![0.0f32; n_rows_canvas];
            let mut t_mid = vec![0.0f32; n_rows_canvas];
            let mut c_mid = vec![1.0f32; n_rows_canvas];
            for r in 0..n_rows_canvas {
                let tr = corrupt.t_vec[r];
                let dh = corrupt.d_half_vec[r];
                if tr > 1e-6 {
                    let g1 = (dh / tr).clamp(0.0, 1.0);
                    gamma1[r] = g1;
                    t_mid[r] = tr * (1.0 - g1);
                    c_mid[r] = (1.0 - t_mid[r]).clamp(0.0, 1.0);
                }
            }
            let z_mid = ffi::slerp2_fwd(
                &corrupt.z_corrupt,
                &e0_h1,
                &Buf::from_slice(&gamma1),
                n_rows_canvas,
                b_q,
            );

            // Half-step 2 (`sg`): t - d_half -> t - 2*d_half
            let t_mid_buf = Buf::from_slice(&t_mid);
            let psi_h2 = self
                .time_cond
                .forward_gpu(&t_mid_buf, &corrupt.d_half_buf, n_rows_canvas);
            let (_zd2, eh2, lg2, _cl2, _, _) = self.tier3.forward_refiner_sweep_ex(
                &z_mid,
                &Buf::from_slice(&c_mid),
                Some(&e0_h1),
                Some(&psi_h2),
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                layout.n_blks_tot,
                w_blk,
                1,
                fast_bf16,
                false,
                false,
            );
            let pi2 = ffi::turbo_mode_softmax_gpu(&lg2, n_rows_canvas, k_hyp);
            let (e0_h2, _) = self.tier3.op_head.select_fiber_fwd(
                &eh2,
                &pi2,
                n_rows_canvas,
                true,
                self.hp.tau_op,
                false,
            );
            let mut gamma2 = vec![0.0f32; n_rows_canvas];
            for r in 0..n_rows_canvas {
                let tm = t_mid[r];
                let dh = corrupt.d_half_vec[r];
                if tm > 1e-6 {
                    gamma2[r] = (dh / tm).clamp(0.0, 1.0);
                }
            }
            let z_two_half = ffi::slerp2_fwd(
                &z_mid,
                &e0_h2,
                &Buf::from_slice(&gamma2),
                n_rows_canvas,
                b_q,
            );
            shortcut_target_opt = Some(z_two_half);
        } else if use_sc {
            let psi0 = self
                .time_cond
                .forward_gpu(&active_t_buf, &active_d_buf, n_rows_canvas);
            let (_zd0, eh0, lg0, _cl0, _, _) = self.tier3.forward_refiner_sweep_ex(
                &active_z_corrupt,
                &active_c_init,
                None,
                Some(&psi0),
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                layout.n_blks_tot,
                w_blk,
                0,
                fast_bf16,
                false,
                false,
            );
            let pi0 = if k_hyp > 1 {
                ffi::turbo_mode_one_hot_gpu(&lg0, 0.0, 0, n_rows_canvas, k_hyp)
            } else {
                ffi::turbo_mode_softmax_gpu(&lg0, n_rows_canvas, 1)
            };
            let (z_sel0, _) = self.tier3.op_head.select_fiber_fwd(
                &eh0,
                &pi0,
                n_rows_canvas,
                false,
                self.hp.tau_op,
                false,
            );
            z_sc_opt = Some(z_sel0);
        }

        // 4. Differentiable Tier-3 Bi-Sweep Spin-Gauge Refiner Pass
        let (psi_main, td_tp_opt) = self.time_cond.forward_gpu_with_tape(
            &active_t_buf,
            &active_d_buf,
            n_rows_canvas,
            compute_grad,
        );
        let sweep_idx = usize::from(z_sc_opt.is_some());
        let (_z_damped, e_hat, mode_logits, conf_logits, _eu, ref_tp_opt) =
            self.tier3.forward_refiner_sweep_ex(
                &active_z_corrupt,
                &active_c_init,
                z_sc_opt.as_ref(),
                Some(&psi_main),
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                layout.n_blks_tot,
                w_blk,
                sweep_idx,
                fast_bf16,
                compute_grad,
                collect_telem,
            );

        // Multi-mode L_op on active slots
        let (l_op_rev, l_bal, pi_buf, resp_buf, mix_grads_opt) = gopa_ffi::mixture_loss_fwd_bwd(
            &e_hat,
            &e_target_canvas_sg,
            &mode_logits,
            Some(&active_loss_w_mask),
            self.hp.tau_op,
            self.hp.lambda_bal,
            self.hp.lambda_rev,
            compute_grad,
            n_rows_canvas,
            k_hyp,
            d3,
        );

        // Route via differentiable prior `pi_buf` on evidence steps & half of standard steps so `w_pi`
        // receives live analytical Byte-Diffusion & Length-CE gradients (matching `eval_variational_bpb` 1-to-1!),
        // while keeping discrete posterior 1-hot on alternating standard steps to sharpen multi-mode specialization.
        let mode_select_weights =
            if enable_stochastic_drop && !use_byte_evidence && k_hyp > 1 && (step_seed & 1) == 1 {
                ffi::turbo_mode_one_hot_gpu(&resp_buf, 0.0, 0, n_rows_canvas, k_hyp)
            } else {
                clone_buf(&pi_buf)
            };

        let (z_sel_canvas, sel_tp_opt) = self.tier3.op_head.select_fiber_fwd(
            &e_hat,
            &mode_select_weights,
            n_rows_canvas,
            false,
            self.hp.tau_op,
            compute_grad,
        );

        // Spin-Shortcut Geodesic Consistency Loss L_shortcut (matching 1 full-step slerp2(z_t, z_sel; d/t) to sg(z_two_half)!)
        let mut dz_sel_from_sc: Option<Buf> = None;
        let mut dz_corrupt_from_sc: Option<Buf> = None;
        let l_shortcut = if let Some(ref z_tgt_sc) = shortcut_target_opt {
            let mut gf = vec![0.0f32; n_rows_canvas];
            for r in 0..n_rows_canvas {
                if corrupt.t_vec[r] > 1e-6 {
                    gf[r] = (corrupt.d_vec[r] / corrupt.t_vec[r]).clamp(0.0, 1.0);
                }
            }
            let gf_buf = Buf::from_slice(&gf);
            let z_one_big = ffi::slerp2_fwd(
                &corrupt.z_corrupt,
                &z_sel_canvas,
                &gf_buf,
                n_rows_canvas,
                b_q,
            );
            let (l_sc, dz_big_opt) = ffi::shortcut_loss_fwd_bwd(
                &z_one_big,
                z_tgt_sc,
                Some(&corrupt.loss_weight_mask),
                self.hp.lambda_shortcut,
                compute_grad,
                n_rows_canvas,
                d3,
            );
            if let Some(dz_big) = dz_big_opt {
                let (dza, dzb) = ffi::slerp2_bwd(
                    &corrupt.z_corrupt,
                    &z_sel_canvas,
                    &gf_buf,
                    &dz_big,
                    true,
                    true,
                    n_rows_canvas,
                    b_q,
                );
                dz_corrupt_from_sc = dza;
                dz_sel_from_sc = dzb;
            }
            let _ = &gf_buf;
            l_sc
        } else {
            0.0
        };

        // Confidence BCE Loss L_conf
        let (l_conf, _conf_prob, dconf_opt) = ffi::conf_bce_fwd_bwd(
            &z_sel_canvas,
            &e_target_canvas_sg,
            &conf_logits,
            Some(&active_valid_mask),
            self.hp.delta_ok,
            self.hp.lambda_conf,
            compute_grad,
            n_rows_canvas,
            d3,
        );

        // Unpack refined fibers on active slots + clean e_true on uncorrupted slots -> z_surface [nm, d3] (`0` host syncs!)
        let z_surf_buf = ffi::gather_z_surf_fwd_gpu(
            &z_sel_canvas,
            &e_true,
            &active_loss_w_mask,
            &flat_to_slot_dev,
            nm,
            d3,
        );
        let z_prev_surf = shift_right_per_seq(&z_surf_buf, &z_bos_sphere, &tb.seq_macro_offs, d3);

        // 5. Compacted Active-Byte Parallel Discrete Diffusion Forward & Loss (`~3.5x` fewer GEMM/FFN/Softmax rows!)
        let (len_logits32, logits256_compact, surf_tp_opt) = self.surf_diff.forward_train_compact(
            &z_prev_surf,
            &z_surf_buf,
            &cbatch,
            tb.batch_size,
            layout.blks_per_seq,
            w_blk,
            compute_grad,
        );

        let (len_ce_nll, sum_len_nll, dlen_opt) = ffi::len32_ce_fwd_bwd(
            &len_logits32,
            &cbatch.clause_lens_dev,
            len_clause_weights_opt.as_ref(),
            self.hp.lambda_len,
            compute_grad,
            nm,
        );
        let byte_loss_scale = if comp_cb_opt.is_some() {
            0.5 * self.hp.lambda_byte_diff
        } else {
            self.hp.lambda_byte_diff
        };
        let (byte_stats, dbyte_opt) = ffi::masked_byte_ce_fwd_bwd(
            &logits256_compact,
            &cbatch.compact_targets_u8_dev,
            &cbatch.compact_weights_buf,
            byte_loss_scale,
            None,
            compute_grad,
            cbatch.n_act_pad,
        );

        let mut comp_bwd_pack: Option<(ClauseByteCanvasBatch, Buf, CanvasAuxTape)> = None;
        let (byte_diff_loss, raw_byte_nll_per_tok) = if let Some(cbb) = comp_cb_opt {
            let (z_sub_ref, z_glob_ref) = if let Some(ref stp) = surf_tp_opt {
                (clone_buf(&stp.z_subslots), clone_buf(&stp.z_global))
            } else {
                let zs = backend::linear(
                    &z_surf_buf,
                    &self.surf_diff.w_cur_subslots.w,
                    nm,
                    d3,
                    TURBO_SUBSLOTS * self.spec.d1,
                );
                let zg = backend::linear(
                    &z_surf_buf,
                    &self.surf_diff.w_cur_d1.w,
                    nm,
                    d3,
                    self.spec.d1,
                );
                (zs, zg)
            };
            let (lg_b, aux_b_opt) =
                self.surf_diff
                    .forward_canvas_compact(&cbb, &z_sub_ref, &z_glob_ref, compute_grad);
            let (bst_b, dbyte_b_opt) = ffi::masked_byte_ce_fwd_bwd(
                &lg_b,
                &cbb.compact_targets_u8_dev,
                &cbb.compact_weights_buf,
                byte_loss_scale,
                None,
                compute_grad,
                cbb.n_act_pad,
            );
            if let (Some(dbb), Some(aux_b)) = (dbyte_b_opt, aux_b_opt) {
                comp_bwd_pack = Some((cbb, dbb, aux_b));
            }
            let loss_ab =
                0.5 * (byte_stats[0] / byte_stats[1].max(1.0) + bst_b[0] / bst_b[1].max(1.0));
            let nll_ab = (byte_stats[2] + bst_b[2]) / (byte_stats[3] + bst_b[3]).max(1.0);
            (loss_ab, nll_ab)
        } else {
            (
                byte_stats[0] / byte_stats[1].max(1.0),
                byte_stats[2] / byte_stats[3].max(1.0),
            )
        };
        let approx_bpb = ((raw_byte_nll_per_tok * (cbatch.total_bytes_covered as f64)
            + sum_len_nll)
            / ((tb.total_bytes.max(1) as f64) * std::f64::consts::LN_2))
            .max(0.0);

        // 6. SIGReg Epps-Pulley Quadrature on e_true & z_surf
        let u_sig_owned;
        let u_sig_ref: &Buf = if enable_stochastic_drop && fast_bf16 && (step_seed & 3) != 0 {
            &self.sigreg_dirs_d3
        } else {
            u_sig_owned = sample_unit_directions(SIGREG_NUM_DIRS, d3, step_seed ^ 0x5162_E617);
            &u_sig_owned
        };
        let mut de_sig_opt = if compute_grad {
            Some(Buf::zeros(nm * d3))
        } else {
            None
        };
        let mut dz_sig_opt = if compute_grad {
            Some(Buf::zeros(nm * d3))
        } else {
            None
        };
        let l_sigreg = compute_dual_sigreg_loss(
            &e_true,
            &z_surf_buf,
            u_sig_ref,
            None,
            self.hp.lambda_sig,
            de_sig_opt.as_mut(),
            dz_sig_opt.as_mut(),
            nm,
            d3,
            SIGREG_NUM_DIRS,
        );

        // 7. Full Analytical Zero-Sync CUDA Backpropagation
        if compute_grad {
            let surf_tp = surf_tp_opt.as_ref().unwrap();
            let comp_ref = comp_bwd_pack
                .as_ref()
                .map(|(cb_b, db_b, aux_b)| (cb_b, db_b, aux_b));
            let (dz_prev_s, mut dz_cur_s) = self.surf_diff.backward_train_compact(
                dlen_opt.as_ref().unwrap(),
                dbyte_opt.as_ref().unwrap(),
                &cbatch,
                comp_ref,
                tb.batch_size,
                surf_tp,
            );
            if let Some(ref dz_sig) = dz_sig_opt {
                dz_cur_s = backend::axpy(&dz_cur_s, dz_sig, 1.0);
            }

            let mut dz_bos_raw = Buf::zeros(d3);
            let dz_from_shift =
                shift_right_per_seq_bwd(&dz_prev_s, &mut dz_bos_raw, &tb.seq_macro_offs, d3);
            let dz_bos_pre = gopa_ffi::sphere2_norm_bwd(
                &self.tier3.z_bos_raw.w,
                &dz_bos_raw,
                self.tier3.n_blocks_q,
            );
            self.tier3.z_bos_raw.g = backend::axpy(&self.tier3.z_bos_raw.g, &dz_bos_pre, 1.0);

            let dz_surf_tot = backend::axpy(&dz_cur_s, &dz_from_shift, 1.0);
            let (mut dz_sel_canvas, mut de_true) = ffi::scatter_dz_surf_bwd_gpu(
                &dz_surf_tot,
                &active_loss_w_mask,
                &flat_to_slot_dev,
                nm,
                n_rows_canvas,
                d3,
            );
            if let Some(ref dz_sc_b) = dz_sel_from_sc {
                dz_sel_canvas = backend::axpy(&dz_sel_canvas, dz_sc_b, 1.0);
            }
            if let Some(ref de_sig) = de_sig_opt {
                de_true = backend::axpy(&de_true, de_sig, 1.0);
            }

            // Backprop through select_fiber_bwd_gpu + mixture_loss + Spin-Gauge Refiner + TimeConditioner + SLERP mu_j / evidence_enc
            let (mut de_hat_tot, mut dmode_logits) = mix_grads_opt.unwrap();
            self.tier3.op_head.select_fiber_bwd_gpu(
                &dz_sel_canvas,
                &e_hat,
                None,
                sel_tp_opt.as_ref().unwrap(),
                &mut de_hat_tot,
                &mut dmode_logits,
                n_rows_canvas,
            );

            let (mut dz_corrupt, dx_canvas_in) = self.tier3.backward_refiner_sweep_ex(
                None,
                &de_hat_tot,
                &dmode_logits,
                dconf_opt.as_ref().unwrap(),
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                sweep_idx,
                ref_tp_opt.as_ref().unwrap(),
            );
            self.time_cond
                .backward(&dx_canvas_in, td_tp_opt.as_ref().unwrap(), n_rows_canvas);

            if let Some(ref dz_sc_a) = dz_corrupt_from_sc {
                dz_corrupt = backend::axpy(&dz_corrupt, dz_sc_a, 1.0);
            }

            if let Some((ev_mu_canvas, e_obs_canvas, ev_alpha, ev_tp_opt)) = ev_pack_opt {
                let (dmu_canvas_opt, de_obs_canvas_opt) = ffi::slerp2_bwd(
                    &ev_mu_canvas,
                    &e_obs_canvas,
                    &ev_alpha,
                    &dz_corrupt,
                    true,
                    true,
                    n_rows_canvas,
                    b_q,
                );
                if let Some(dmu_canvas) = dmu_canvas_opt {
                    let dmu_sph = ffi::reduce_dmu_blocks_gpu(
                        &dmu_canvas,
                        layout.n_blks_tot,
                        w_blk,
                        BI_MAX_W_BLK,
                        d3,
                    );
                    let dmu_raw = gopa_ffi::sphere2_norm_bwd(
                        &self.tier3.mask_anchors.mu_raw.w,
                        &dmu_sph,
                        BI_MAX_W_BLK * b_q,
                    );
                    self.tier3.mask_anchors.mu_raw.g =
                        backend::axpy(&self.tier3.mask_anchors.mu_raw.g, &dmu_raw, 1.0);
                }
                if let Some(de_obs_canvas) = de_obs_canvas_opt {
                    let de_obs = ffi::gather_evidence_canvas_bwd_gpu(
                        &de_obs_canvas,
                        &flat_to_slot_dev,
                        nm,
                        n_rows_canvas,
                        d3,
                    );
                    self.evidence_enc
                        .backward(&de_obs, &cbatch, ev_tp_opt.as_ref().unwrap());
                }
            } else {
                // Backprop through `slerp2_fwd(&e_target_canvas_sg, &mu_canvas, &t_buf)` into `mu_raw` (and `e_true` when unfrozen)! (`0` host syncs!)
                let want_da = frozen_target_sg.is_none();
                let (da_canvas_opt, dmu_canvas_opt) = ffi::slerp2_bwd(
                    &e_target_canvas_sg,
                    &corrupt.mu_canvas,
                    &corrupt.t_buf,
                    &dz_corrupt,
                    want_da,
                    true,
                    n_rows_canvas,
                    b_q,
                );
                if let Some(da_canvas) = da_canvas_opt {
                    ffi::unpack_canvas_add_gpu(&da_canvas, &flat_to_slot_dev, &mut de_true, nm, d3);
                }
                if let Some(dmu_canvas) = dmu_canvas_opt {
                    let dmu_sph = ffi::reduce_dmu_blocks_gpu(
                        &dmu_canvas,
                        layout.n_blks_tot,
                        w_blk,
                        BI_MAX_W_BLK,
                        d3,
                    );
                    let dmu_raw = gopa_ffi::sphere2_norm_bwd(
                        &self.tier3.mask_anchors.mu_raw.w,
                        &dmu_sph,
                        BI_MAX_W_BLK * b_q,
                    );
                    self.tier3.mask_anchors.mu_raw.g =
                        backend::axpy(&self.tier3.mask_anchors.mu_raw.g, &dmu_raw, 1.0);
                }
            }

            // Backprop into Bottom-Up Encoder (`E_cl -> Tier2Left -> Tier1Left`)
            let dw_left = self.tier3.encoder.backward(
                &de_true,
                &w_left,
                enc_tp_opt.as_ref().unwrap(),
                &tb,
                &tdev,
            );
            let dc_left =
                self.tier2
                    .backward_left(&dw_left, t2_l_opt.as_ref().unwrap(), &tb, &tdev);
            self.tier1
                .backward_left(&dc_left, t1_l_opt.as_ref().unwrap(), &tb, &tdev);
        }

        let rep_health = if collect_telem {
            let _ = &self.sigreg_dirs_d3;
            Some(audit_representation_health(&z_surf_buf, nm, d3))
        } else {
            None
        };

        let total_loss = (self.hp.lambda_byte_diff as f64) * byte_diff_loss
            + (self.hp.lambda_len as f64) * len_ce_nll
            + (self.hp.lambda_rev as f64) * (l_op_rev + (self.hp.lambda_bal as f64) * l_bal)
            + (self.hp.lambda_shortcut as f64) * l_shortcut
            + (self.hp.lambda_conf as f64) * l_conf
            + (self.hp.lambda_sig as f64) * l_sigreg;

        BiUiceTurboStepStats {
            total_loss,
            byte_diff_nll_per_tok: raw_byte_nll_per_tok,
            len_ce_nll,
            approx_bpb,
            l_op_rev,
            l_shortcut,
            l_conf,
            l_sigreg,
            used_shortcut: corrupt.is_shortcut_step,
            used_self_cond: use_sc,
            avg_b_per_macro: tb.avg_bytes_per_macro(),
            rep_health,
        }
    }

    /// Runs `S_rev` geodesic SLERP Spin-Shortcut refinement sweeps on `n_blks` active blocks simultaneously.
    #[allow(clippy::too_many_arguments)]
    pub fn revise_blocks_geodesic_shortcut(
        &self,
        z0_canvas: &Buf,
        pinned_flags: &[bool], // [n_blks * w_blk]
        past_bank_snaps: &[Buf],
        f_init_buf: &Buf,
        blk_valid_dev: Option<&G02RawDev>,
        n_blks: usize,
        w_blk: usize,
        s_rev: usize,
        allow_bf16_flash64: bool,
    ) -> Buf {
        let rows = n_blks * w_blk;
        let d3 = self.spec.d3;
        let b_q = d3 / 4;
        let sweeps = s_rev.max(1);
        let d_step = 1.0f32 / (sweeps as f32);

        // Keep `z_in = z0_canvas` fixed as the Spin(4) base gauge frame (`\mu_j` on unpinned, `e_anchor` on pinned)
        // matching `run_batch_turbo` self-conditioning 1-to-1 (zero Spin(4) rotational overshoot across S_rev=1..8!),
        // while advancing `z_sc` along `(S^3_2)^B` SLERP geodesics!
        let mut t_host = vec![1.0f32; rows];
        let mut d_host = vec![d_step; rows];
        let mut c_host = vec![0.0f32; rows];
        let mut pin_alpha_host = vec![0.0f32; rows];
        for r in 0..rows {
            if pinned_flags[r] {
                t_host[r] = 0.0;
                d_host[r] = 0.0;
                c_host[r] = 1.0;
                pin_alpha_host[r] = 1.0;
            }
        }
        let t_buf = Buf::from_slice(&t_host);
        let d_buf = Buf::from_slice(&d_host);
        let c_buf = Buf::from_slice(&c_host);
        let pin_alpha_buf = Buf::from_slice(&pin_alpha_host);
        let psi = self.time_cond.forward_gpu(&t_buf, &d_buf, rows);

        let mut z_sc: Option<Buf> = None;
        let sc_blend = Buf::from_slice(&vec![0.65f32; rows]);

        for _sw in 0..sweeps {
            let s_idx = usize::from(z_sc.is_some());
            let (_zd, eh, lg, _conf_lg, _, _) = self.tier3.forward_refiner_sweep_ex(
                z0_canvas,
                &c_buf,
                z_sc.as_ref(),
                Some(&psi),
                past_bank_snaps,
                Some(f_init_buf),
                None,
                blk_valid_dev,
                n_blks,
                w_blk,
                s_idx,
                allow_bf16_flash64,
                false,
                false,
            );
            let pi = ffi::turbo_mode_softmax_gpu(&lg, rows, self.hp.k_hyp);
            let (e0_pred, _) =
                self.tier3
                    .op_head
                    .select_fiber_fwd(&eh, &pi, rows, false, self.hp.tau_op, false);
            let e0_anchored = ffi::slerp2_fwd(&e0_pred, z0_canvas, &pin_alpha_buf, rows, b_q);

            z_sc = Some(if let Some(ref prev_sc) = z_sc {
                ffi::slerp2_fwd(prev_sc, &e0_anchored, &sc_blend, rows, b_q)
            } else {
                e0_anchored
            });
        }

        z_sc.unwrap_or_else(|| clone_buf(z0_canvas))
    }

    /// Zero-Leakage Masked-Byte Bottom-Up Evidence Revision (`v0.5`):
    ///   Conditions `Tier-3` solely on visible unmasked bytes (`tok_id < 256`) in `cbatch`
    ///   (plus optional pinned outer context slots for `mid_block_infilling`), running `s_rev`
    ///   discrete 1-hot geodesic refinement sweeps with `0` access to masked target bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn revise_blocks_from_evidence(
        &self,
        cbatch: &ClauseByteCanvasBatch,
        lay: &BlockCanvasLayout,
        past_bank_snaps: &[Buf],
        f_init_buf: &Buf,
        mu_canvas: &Buf,
        flat_to_slot_dev: &BiRawDev,
        pinned_opt: Option<(&Buf, &[bool])>,
        s_rev: usize,
        allow_bf16_flash64: bool,
    ) -> Buf {
        let nm = cbatch.n_clauses;
        let w_blk = lay.w_blk;
        let rows = lay.n_blks_tot * w_blk;
        let d3 = self.spec.d3;
        let b_q = d3 / 4;
        let sweeps = s_rev.max(1);
        let inv_sweeps = 1.0f32 / (sweeps as f32);

        let (e_obs, vis_frac, _) = self.evidence_enc.forward(cbatch, false);
        let (e_obs_canvas, alpha_buf, mut t_buf, mut d_buf, mut c_buf, _, _) =
            ffi::pack_evidence_canvas_gpu(
                mu_canvas,
                &e_obs,
                &vis_frac,
                flat_to_slot_dev,
                0.85,
                inv_sweeps,
                nm,
                rows,
                d3,
            );
        let mut z0_canvas = ffi::slerp2_fwd(mu_canvas, &e_obs_canvas, &alpha_buf, rows, b_q);

        let pin_alpha_opt = if let Some((pin_canvas, pin_flags)) = pinned_opt {
            let mut tv = t_buf.to_vec();
            let mut dv = d_buf.to_vec();
            let mut cv = c_buf.to_vec();
            let mut pa = vec![0.0f32; rows];
            for r in 0..rows {
                if pin_flags[r] {
                    tv[r] = 0.0;
                    dv[r] = 0.0;
                    cv[r] = 1.0;
                    pa[r] = 1.0;
                }
            }
            t_buf = Buf::from_slice(&tv);
            d_buf = Buf::from_slice(&dv);
            c_buf = Buf::from_slice(&cv);
            let pa_buf = Buf::from_slice(&pa);
            z0_canvas = ffi::slerp2_fwd(&z0_canvas, pin_canvas, &pa_buf, rows, b_q);
            Some(pa_buf)
        } else {
            None
        };

        let psi = self.time_cond.forward_gpu(&t_buf, &d_buf, rows);
        let mut z_sc: Option<Buf> = None;
        let mut z_final: Option<Buf> = None;
        let sc_blend = Buf::from_slice(&vec![0.70f32; rows]);

        for sw in 0..sweeps {
            let s_idx = usize::from(z_sc.is_some());
            let (_zd, eh, lg, _conf_lg, _, _) = self.tier3.forward_refiner_sweep_ex(
                &z0_canvas,
                &c_buf,
                z_sc.as_ref(),
                Some(&psi),
                past_bank_snaps,
                Some(f_init_buf),
                None,
                Some(&lay.blk_valid_dev),
                lay.n_blks_tot,
                w_blk,
                s_idx,
                allow_bf16_flash64,
                false,
                false,
            );
            let pi = ffi::turbo_mode_softmax_gpu(&lg, rows, self.hp.k_hyp);
            let (e0_pred, _) =
                self.tier3
                    .op_head
                    .select_fiber_fwd(&eh, &pi, rows, false, self.hp.tau_op, false);
            let e0_anchored = if let Some(ref pa_buf) = pin_alpha_opt {
                ffi::slerp2_fwd(&e0_pred, &z0_canvas, pa_buf, rows, b_q)
            } else {
                e0_pred
            };

            if sw + 1 == sweeps {
                z_final = Some(e0_anchored);
            } else {
                z_sc = Some(if let Some(ref prev_sc) = z_sc {
                    ffi::slerp2_fwd(prev_sc, &e0_anchored, &sc_blend, rows, b_q)
                } else {
                    e0_anchored
                });
            }
        }

        z_final.unwrap_or_else(|| z_sc.unwrap_or_else(|| z0_canvas))
    }

    /// Zero-Sync GPU Discrete 1-Hot Mode-Committed Geodesic Revision (`v0.3`):
    ///   - Uses Sweep-Consistent Gumbel-Max Coupling (`seed` fixed across sweeps of the same block)
    ///     with `min_p` mode nucleus filtering (`k_biuice_turbo_mode_one_hot_f32`),
    ///   - Commits the exact discrete 1-hot mode fiber `e0_anchored` on the final sweep (`0` centroid averaging!).
    #[allow(clippy::too_many_arguments)]
    pub fn revise_blocks_geodesic_discrete(
        &self,
        z0_canvas: &Buf,
        pinned_flags: &[bool],
        past_bank_snaps: &[Buf],
        f_init_buf: &Buf,
        blk_valid_dev: Option<&G02RawDev>,
        n_blks: usize,
        w_blk: usize,
        s_rev: usize,
        temperature: f32,
        seed: u64,
        allow_bf16_flash64: bool,
    ) -> Buf {
        let rows = n_blks * w_blk;
        let d3 = self.spec.d3;
        let b_q = d3 / 4;
        let sweeps = s_rev.max(1);
        let d_step = 1.0f32 / (sweeps as f32);
        let mode_temp = (temperature * 0.85).clamp(0.0, 0.90);
        let coupled_seed = seed ^ 0xD15C_1F07_2026_0003;

        let mut t_host = vec![1.0f32; rows];
        let mut d_host = vec![d_step; rows];
        let mut c_host = vec![0.0f32; rows];
        let mut pin_alpha_host = vec![0.0f32; rows];
        for r in 0..rows {
            if pinned_flags[r] {
                t_host[r] = 0.0;
                d_host[r] = 0.0;
                c_host[r] = 1.0;
                pin_alpha_host[r] = 1.0;
            }
        }
        let t_buf = Buf::from_slice(&t_host);
        let d_buf = Buf::from_slice(&d_host);
        let c_buf = Buf::from_slice(&c_host);
        let pin_alpha_buf = Buf::from_slice(&pin_alpha_host);
        let psi = self.time_cond.forward_gpu(&t_buf, &d_buf, rows);

        let mut z_sc: Option<Buf> = None;
        let mut z_final: Option<Buf> = None;
        let sc_blend = Buf::from_slice(&vec![0.70f32; rows]);

        for sw in 0..sweeps {
            let s_idx = usize::from(z_sc.is_some());
            let (_zd, eh, lg, _conf_lg, _, _) = self.tier3.forward_refiner_sweep_ex(
                z0_canvas,
                &c_buf,
                z_sc.as_ref(),
                Some(&psi),
                past_bank_snaps,
                Some(f_init_buf),
                None,
                blk_valid_dev,
                n_blks,
                w_blk,
                s_idx,
                allow_bf16_flash64,
                false,
                false,
            );
            let one_hot =
                ffi::turbo_mode_one_hot_gpu(&lg, mode_temp, coupled_seed, rows, self.hp.k_hyp);
            let (e0_pred, _) = self.tier3.op_head.select_fiber_fwd(
                &eh,
                &one_hot,
                rows,
                false,
                self.hp.tau_op,
                false,
            );
            let e0_anchored = ffi::slerp2_fwd(&e0_pred, z0_canvas, &pin_alpha_buf, rows, b_q);

            if sw + 1 == sweeps {
                z_final = Some(e0_anchored);
            } else {
                z_sc = Some(if let Some(ref prev_sc) = z_sc {
                    ffi::slerp2_fwd(prev_sc, &e0_anchored, &sc_blend, rows, b_q)
                } else {
                    e0_anchored
                });
            }
        }

        z_final.unwrap_or_else(|| z_sc.unwrap_or_else(|| clone_buf(z0_canvas)))
    }

    /// Prefills a batch of prompts `prompts: &[&[u8]]` into committed Tier-3 `O(1)` Shared Banks,
    /// `O(1)` 128-slot `U-MES-KV` states, tail fiber `f_init [bsz, d3]`, and tail 3-byte `seam3 [bsz, 3]`.
    pub fn prefill_prompts_to_o1_banks(
        &self,
        prompts: &[&[u8]],
    ) -> (Vec<Buf>, Buf, Buf, Buf, Vec<[u16; 3]>) {
        let bsz = prompts.len();
        let d3 = self.spec.d3;
        let w_blk = self.hp.w_blk.clamp(4, BI_MAX_W_BLK);

        let safe_prompts: Vec<Vec<u8>> = prompts
            .iter()
            .map(|p| if p.is_empty() { vec![b' '] } else { p.to_vec() })
            .collect();
        let refs: Vec<&[u8]> = safe_prompts.iter().map(|v| v.as_slice()).collect();

        let tb = TreeBatch::from_sequences(&refs);
        let tdev = TreeBatchDev::upload(&tb);
        let (cl, _) = self.tier1.forward_left(&tb, &tdev, false);
        let (wl, _) = self.tier2.forward_left(&cl, &tb, &tdev, false);
        let (ep, _) = self.tier3.encoder.forward(&wl, &tb, &tdev, false);
        let ep_v = ep.to_vec();

        let lay = BlockCanvasLayout::from_tree_batch(&tb, w_blk);
        let ep_canvas = Buf::from_slice(&lay.pack_flat_to_canvas(&ep_v, d3));
        let (_, tier3_banks) = self
            .tier3
            .build_readonly_past_banks(&ep_canvas, &lay, None, true);

        let (mut umes_k, mut umes_v) = self.surf_diff.init_umes_states(bsz);
        for g_loc in 0..lay.blks_per_seq {
            let mut blk_slice = vec![0.0f32; bsz * w_blk * d3];
            let mut vlens = vec![0i32; bsz];
            let ep_c_v = ep_canvas.to_vec();
            for b in 0..bsz {
                let g = b * lay.blks_per_seq + g_loc;
                vlens[b] = lay.blk_valid_len[g];
                blk_slice[b * w_blk * d3..(b + 1) * w_blk * d3]
                    .copy_from_slice(&ep_c_v[g * w_blk * d3..(g + 1) * w_blk * d3]);
            }
            let vl_dev = G02RawDev::from_i32(&vlens);
            self.surf_diff.commit_umes_block_state(
                &Buf::from_slice(&blk_slice),
                Some(&vl_dev),
                &mut umes_k,
                &mut umes_v,
                bsz,
                w_blk,
            );
        }

        let zb =
            gopa_ffi::sphere2_norm_fwd(&self.tier3.z_bos_raw.w, self.tier3.n_blocks_q).to_vec();
        let mut f_init = vec![0.0f32; bsz * d3];
        let mut tail_seams = vec![[256u16; 3]; bsz];
        for b in 0..bsz {
            let m0 = tb.seq_macro_offs[b] as usize;
            let m1 = tb.seq_macro_offs[b + 1] as usize;
            if m1 > m0 {
                f_init[b * d3..(b + 1) * d3].copy_from_slice(&ep_v[(m1 - 1) * d3..m1 * d3]);
            } else {
                f_init[b * d3..(b + 1) * d3].copy_from_slice(&zb);
            }
            let sp = &safe_prompts[b];
            let n = sp.len();
            tail_seams[b] = [
                sp[n - 1] as u16,
                if n >= 2 { sp[n - 2] as u16 } else { 256 },
                if n >= 3 { sp[n - 3] as u16 } else { 256 },
            ];
        }

        (
            tier3_banks,
            umes_k,
            umes_v,
            Buf::from_slice(&f_init),
            tail_seams,
        )
    }

    /// True Zero-AR Parallel Block UTF-8 Generation (Single Block + Optional Trailing Suffix Constraints):
    ///   Generates `n_free_clauses` variable-length UTF-8 clauses + optional `suffix_anchor_clauses`
    ///   in **`s_rev` Tier-3 sweeps + `s_surf` Parallel Intra-Clause Diffusion sweeps (`0` byte-AR loops!)**.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_parallel_block_utf8(
        &self,
        prompt: &[u8],
        suffix_anchor_clauses: &[&[u8]],
        n_free_clauses: usize,
        s_rev: usize,
        s_surf: usize,
        temperature: f32,
        seed: u64,
    ) -> (Vec<u8>, Vec<usize>) {
        let det = self.generate_parallel_block_detailed(
            prompt,
            suffix_anchor_clauses,
            n_free_clauses,
            s_rev,
            s_surf,
            temperature,
            seed,
        );
        let mut lens = det.free_byte_lens;
        for &anc_bytes in suffix_anchor_clauses {
            if std::str::from_utf8(anc_bytes).is_ok() {
                lens.push(anc_bytes.len());
            }
        }
        (det.full_bytes, lens)
    }

    /// Detailed single-block parallel generation returning exact per-clause UTF-8 segments,
    /// elastic byte lengths, and synchronized GPU wall-clock latency in milliseconds.
    /// Automatically pins intra-block prompt tail clauses at `j = 0..rem_p` when they fit inside `w_blk`
    /// so prompt, generated body, and trailing anchor interact via full unmasked Spin-VO-RoPE + WarpBiScan!
    #[allow(clippy::too_many_arguments)]
    pub fn generate_parallel_block_detailed(
        &self,
        prompt: &[u8],
        suffix_anchor_clauses: &[&[u8]],
        n_free_clauses: usize,
        s_rev: usize,
        s_surf: usize,
        temperature: f32,
        seed: u64,
    ) -> TurboBlockGenDetail {
        backend::sync();
        let t0 = Instant::now();
        let d3 = self.spec.d3;
        let w_blk = self.hp.w_blk.clamp(4, BI_MAX_W_BLK);

        let base_prompt: Vec<u8> = if prompt.is_empty() {
            vec![b' ']
        } else {
            prompt.to_vec()
        };

        let mut anchor_fibers: Vec<Vec<f32>> = Vec::new();
        for &anc_bytes in suffix_anchor_clauses {
            if !anc_bytes.is_empty() {
                let tb_a = TreeBatch::from_sequences(&[anc_bytes]);
                let tdev_a = TreeBatchDev::upload(&tb_a);
                let (ca, _) = self.tier1.forward_left(&tb_a, &tdev_a, false);
                let (wa, _) = self.tier2.forward_left(&ca, &tb_a, &tdev_a, false);
                let (ea, _) = self.tier3.encoder.forward(&wa, &tb_a, &tdev_a, false);
                let ea_v = ea.to_vec();
                for m in 0..tb_a.total_macros {
                    anchor_fibers.push(ea_v[m * d3..(m + 1) * d3].to_vec());
                }
            }
        }

        // Encode prompt macro-clauses to check if trailing `rem_p = M_p % w_blk` clauses fit inside the active block!
        let tb_p = TreeBatch::from_sequences(&[base_prompt.as_slice()]);
        let tdev_p = TreeBatchDev::upload(&tb_p);
        let (cp, _) = self.tier1.forward_left(&tb_p, &tdev_p, false);
        let (wp, _) = self.tier2.forward_left(&cp, &tb_p, &tdev_p, false);
        let (ep, _) = self.tier3.encoder.forward(&wp, &tb_p, &tdev_p, false);
        let ep_v = ep.to_vec();
        let mp = tb_p.total_macros;
        let full_p_blks = mp / w_blk;
        let rem_p_cand = mp % w_blk;

        let min_anc_slots = usize::from(!anchor_fibers.is_empty());
        let use_intrablock_prompt =
            rem_p_cand > 0 && (rem_p_cand + n_free_clauses + min_anc_slots <= w_blk);

        let (past_banks, umes_k, umes_v, f_init_buf, prompt_slots, free_cnt, n_anc) =
            if use_intrablock_prompt {
                let rem_p = rem_p_cand;
                let keep_free = n_free_clauses.min(w_blk.saturating_sub(rem_p + min_anc_slots));
                let na = anchor_fibers
                    .len()
                    .min(w_blk.saturating_sub(rem_p + keep_free));

                let mut past_b: Vec<Buf> = (0..self.spec.n_core)
                    .map(|_| Buf::zeros(self.spec.h3_mem * 4 * 256))
                    .collect();
                let (mut uk, mut uv) = self.surf_diff.init_umes_states(1);
                let zb = gopa_ffi::sphere2_norm_fwd(&self.tier3.z_bos_raw.w, self.tier3.n_blocks_q);
                let mut fi = zb;

                if full_p_blks > 0 {
                    let full_macros = full_p_blks * w_blk;
                    let full_lay = BlockCanvasLayout {
                        bsz: 1,
                        w_blk,
                        blks_per_seq: full_p_blks,
                        n_blks_tot: full_p_blks,
                        blk_valid_len: vec![w_blk as i32; full_p_blks],
                        blk_valid_dev: G02RawDev::from_i32(&vec![w_blk as i32; full_p_blks]),
                        flat_to_canvas_slot: (0..full_macros).collect(),
                    };
                    let full_buf = Buf::from_slice(&ep_v[0..full_macros * d3]);
                    let (_, committed_b) = self
                        .tier3
                        .build_readonly_past_banks(&full_buf, &full_lay, None, true);
                    past_b = committed_b;
                    let one_vl = G02RawDev::from_i32(&[w_blk as i32]);
                    for g in 0..full_p_blks {
                        let sl = Buf::from_slice(&ep_v[g * w_blk * d3..(g + 1) * w_blk * d3]);
                        self.surf_diff.commit_umes_block_state(
                            &sl,
                            Some(&one_vl),
                            &mut uk,
                            &mut uv,
                            1,
                            w_blk,
                        );
                    }
                    fi = Buf::from_slice(&ep_v[(full_macros - 1) * d3..full_macros * d3]);
                }
                (past_b, uk, uv, fi, rem_p, keep_free, na)
            } else {
                let (pb, uk, uv, fi, _) =
                    self.prefill_prompts_to_o1_banks(&[base_prompt.as_slice()]);
                let keep_free = n_free_clauses.min(w_blk.saturating_sub(min_anc_slots));
                let na = anchor_fibers.len().min(w_blk.saturating_sub(keep_free));
                (pb, uk, uv, fi, 0usize, keep_free, na)
            };

        let anchor_slice = &anchor_fibers[anchor_fibers.len() - n_anc..];
        let total_blk_clauses = (prompt_slots + free_cnt + n_anc).clamp(1, w_blk);

        let mu_sph = self.tier3.mask_anchors.mu_spherical().to_vec();
        let mut z0 = vec![0.0f32; w_blk * d3];
        let mut pinned = vec![false; w_blk];
        for j in 0..w_blk {
            z0[j * d3..(j + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
            if j >= total_blk_clauses {
                pinned[j] = true;
            }
        }
        for j in 0..prompt_slots {
            let src_m = full_p_blks * w_blk + j;
            z0[j * d3..(j + 1) * d3].copy_from_slice(&ep_v[src_m * d3..(src_m + 1) * d3]);
            pinned[j] = true;
        }
        for (a_idx, af) in anchor_slice.iter().enumerate() {
            let slot_j = prompt_slots + free_cnt + a_idx;
            if slot_j < total_blk_clauses {
                z0[slot_j * d3..(slot_j + 1) * d3].copy_from_slice(af);
                pinned[slot_j] = true;
            }
        }

        let vl_dev = G02RawDev::from_i32(&[total_blk_clauses as i32]);
        // When `s_rev >= 3`, run Confidence & Boundary-Guided Bidirectional Wave Unmasking + 1-Hot Discrete Mode Commit!
        // When `s_rev <= 2` (1+1 Flash & deterministic Gate T2), run Zero-Sync `revise_blocks_geodesic_shortcut`!
        let z_star = if s_rev >= 3 && self.hp.k_hyp > 1 {
            let sweeps = s_rev;
            let k_hyp = self.hp.k_hyp;
            let mut z_work = z0.clone();
            let mut locked = pinned.clone();
            let mut z_sc_opt: Option<Buf> = None;
            let mut mode_rng = Rng::new(seed ^ 0x5A17_C0DE);
            let mode_temp = (temperature * 0.90).clamp(0.0, 0.90);

            for sw in 0..sweeps {
                let rem_sweeps = (sweeps - sw).max(1);
                let d_cur = 1.0f32 / (rem_sweeps as f32);
                let mut t_h = vec![0.0f32; w_blk];
                let mut d_h = vec![0.0f32; w_blk];
                let mut c_h = vec![1.0f32; w_blk];
                for j in 0..w_blk {
                    if !locked[j] {
                        t_h[j] = 1.0;
                        d_h[j] = d_cur;
                        c_h[j] = 0.0;
                    }
                }
                let psi = self.time_cond.forward_gpu(
                    &Buf::from_slice(&t_h),
                    &Buf::from_slice(&d_h),
                    w_blk,
                );
                let (_zd, eh, lg, conf_lg, _, _) = self.tier3.forward_refiner_sweep_ex(
                    &Buf::from_slice(&z_work),
                    &Buf::from_slice(&c_h),
                    z_sc_opt.as_ref(),
                    Some(&psi),
                    &past_banks,
                    Some(&f_init_buf),
                    None,
                    Some(&vl_dev),
                    1,
                    w_blk,
                    usize::from(z_sc_opt.is_some()),
                    true,
                    false,
                    false,
                );

                let lg_v = lg.to_vec();
                let conf_v = conf_lg.to_vec();
                let mut one_hot = vec![0.0f32; w_blk * k_hyp];
                for j in 0..w_blk {
                    let row_lg = &lg_v[j * k_hyp..(j + 1) * k_hyp];
                    let row_mx = row_lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let min_cut = row_mx - 2.5;
                    let mut best_k = 0usize;
                    let mut best_sc = f32::NEG_INFINITY;
                    for k in 0..k_hyp {
                        let raw_l = row_lg[k];
                        if mode_temp <= 1e-4 || raw_l >= min_cut {
                            let mut sc = raw_l;
                            if mode_temp > 1e-4 {
                                let u = mode_rng.uniform_f32().clamp(1e-6, 1.0 - 1e-6);
                                let gumbel = -(-u.ln()).ln();
                                sc = (sc / mode_temp) + gumbel;
                            }
                            if sc > best_sc {
                                best_sc = sc;
                                best_k = k;
                            }
                        }
                    }
                    one_hot[j * k_hyp + best_k] = 1.0;
                }
                let (e0_disc, _) = self.tier3.op_head.select_fiber_fwd(
                    &eh,
                    &Buf::from_slice(&one_hot),
                    w_blk,
                    false,
                    self.hp.tau_op,
                    false,
                );
                let e0_v = e0_disc.to_vec();

                let mut sc_host = e0_v.clone();
                for j in 0..w_blk {
                    if locked[j] {
                        sc_host[j * d3..(j + 1) * d3]
                            .copy_from_slice(&z_work[j * d3..(j + 1) * d3]);
                    }
                }
                z_sc_opt = Some(Buf::from_slice(&sc_host));

                let mut cand: Vec<(usize, f32)> = Vec::new();
                for j in 0..total_blk_clauses {
                    if !locked[j] {
                        let left_adj = j > 0 && locked[j - 1];
                        let right_adj = j + 1 < total_blk_clauses && locked[j + 1];
                        let bonus = if left_adj && right_adj {
                            1.25
                        } else if left_adj || right_adj {
                            0.75
                        } else {
                            0.0
                        };
                        cand.push((j, conf_v[j] + bonus));
                    }
                }
                if cand.is_empty() {
                    break;
                }
                cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let n_commit = if sw + 1 == sweeps {
                    cand.len()
                } else {
                    ((cand.len() + rem_sweeps - 1) / rem_sweeps).max(1)
                };
                for &(j, _) in cand.iter().take(n_commit) {
                    z_work[j * d3..(j + 1) * d3].copy_from_slice(&e0_v[j * d3..(j + 1) * d3]);
                    locked[j] = true;
                }
            }
            Buf::from_slice(&z_work)
        } else if temperature > 1e-4 && self.hp.k_hyp > 1 {
            self.revise_blocks_geodesic_discrete(
                &Buf::from_slice(&z0),
                &pinned,
                &past_banks,
                &f_init_buf,
                Some(&vl_dev),
                1,
                w_blk,
                s_rev,
                temperature,
                seed,
                true,
            )
        } else {
            self.revise_blocks_geodesic_shortcut(
                &Buf::from_slice(&z0),
                &pinned,
                &past_banks,
                &f_init_buf,
                Some(&vl_dev),
                1,
                w_blk,
                s_rev,
                true,
            )
        };
        let z_prev_blk = ffi::shift_block_prev_gpu(&z_star, &f_init_buf, 1, w_blk, d3);
        let mut seam_init = vec![256u16; w_blk * 3];
        let pn = base_prompt.len();
        let p_tail_seam = [
            base_prompt[pn - 1] as u16,
            if pn >= 2 {
                base_prompt[pn - 2] as u16
            } else {
                256
            },
            if pn >= 3 {
                base_prompt[pn - 3] as u16
            } else {
                256
            },
        ];
        seam_init[prompt_slots * 3..prompt_slots * 3 + 3].copy_from_slice(&p_tail_seam);

        let (bytes32_dev, lens_dev) = self.surf_diff.decode_blocks_parallel_gpu(
            &z_prev_blk,
            &z_star,
            &umes_k,
            &umes_v,
            Some(&seam_init),
            None,
            None,
            None,
            1,
            w_blk,
            s_surf,
            self.hp.remask_ratio,
            temperature,
            seed,
        );
        let bytes32 = bytes32_dev.to_u8_vec(w_blk * TURBO_CLAUSE_MAX_BYTES);
        let eff_lens = lens_dev.to_i32_vec(w_blk);
        backend::sync();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut out_bytes = base_prompt;
        let mut free_clauses = Vec::with_capacity(free_cnt);
        let mut free_byte_lens = Vec::with_capacity(free_cnt);
        for k in 0..free_cnt {
            let j = prompt_slots + k;
            let l = (eff_lens[j] as usize).clamp(1, TURBO_CLAUSE_MAX_BYTES);
            let sl = &bytes32[j * TURBO_CLAUSE_MAX_BYTES..j * TURBO_CLAUSE_MAX_BYTES + l];
            out_bytes.extend_from_slice(sl);
            free_clauses.push(String::from_utf8_lossy(sl).into_owned());
            free_byte_lens.push(l);
        }
        let mut anchor_text = String::new();
        for &anc_bytes in suffix_anchor_clauses {
            if let Ok(s) = std::str::from_utf8(anc_bytes) {
                out_bytes.extend_from_slice(anc_bytes);
                anchor_text.push_str(s);
            }
        }

        let mut dfa_chk = 0u8;
        for &b in &out_bytes {
            dfa_chk = UTF8_DFA.step(dfa_chk, b);
        }
        debug_assert_eq!(dfa_chk, 0);

        TurboBlockGenDetail {
            full_bytes: out_bytes,
            free_clauses,
            free_byte_lens,
            anchor_text,
            n_anchor_macros: n_anc,
            elapsed_ms,
        }
    }

    pub fn save_checkpoint(&self, path: &Path, step: usize) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("biuicet.tmp");
        {
            let f = File::create(&tmp)?;
            let mut w = BufWriter::new(f);
            w.write_all(BI_UICE_TURBO_CKPT_MAGIC)?;
            w.write_all(&BI_UICE_TURBO_CKPT_VERSION.to_le_bytes())?;
            let pname = self.spec.name.as_bytes();
            w.write_all(&(pname.len() as u32).to_le_bytes())?;
            w.write_all(pname)?;
            w.write_all(&(self.hp.w_blk as u32).to_le_bytes())?;
            w.write_all(&(self.hp.k_hyp as u32).to_le_bytes())?;
            w.write_all(&(step as u64).to_le_bytes())?;

            let params = self.collect_params();
            w.write_all(&(params.len() as u64).to_le_bytes())?;
            for p in params {
                let write_v = |w: &mut BufWriter<File>, sl: &[f32]| -> std::io::Result<()> {
                    w.write_all(&(sl.len() as u64).to_le_bytes())?;
                    let bytes = unsafe {
                        std::slice::from_raw_parts(sl.as_ptr() as *const u8, sl.len() * 4)
                    };
                    w.write_all(bytes)
                };
                write_v(&mut w, &p.w.to_vec())?;
                write_v(&mut w, &p.m.to_vec())?;
                write_v(&mut w, &p.v.to_vec())?;
            }
            w.flush()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_checkpoint(path: &Path) -> std::io::Result<(Self, usize)> {
        let f = File::open(path)?;
        let mut r = BufReader::new(f);
        let read_u32_le = |r: &mut BufReader<File>| -> std::io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let read_u64_le = |r: &mut BufReader<File>| -> std::io::Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let read_v = |r: &mut BufReader<File>| -> std::io::Result<Vec<f32>> {
            let n = read_u64_le(r)? as usize;
            let mut out = vec![0.0f32; n];
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
            r.read_exact(bytes)?;
            Ok(out)
        };

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != BI_UICE_TURBO_CKPT_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid Bi-UICE Turbo checkpoint magic",
            ));
        }
        let ver = read_u32_le(&mut r)?;
        if ver != BI_UICE_TURBO_CKPT_VERSION {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Unsupported Bi-UICE Turbo checkpoint version",
            ));
        }
        let nlen = read_u32_le(&mut r)? as usize;
        let mut nbuf = vec![0u8; nlen];
        r.read_exact(&mut nbuf)?;
        let preset_name = String::from_utf8_lossy(&nbuf).into_owned();
        let w_blk = read_u32_le(&mut r)? as usize;
        let k_hyp = read_u32_le(&mut r)? as usize;
        let step = read_u64_le(&mut r)? as usize;

        let spec = resolve_preset(&preset_name);
        let mut hp = BiUiceTurboHyperParams::default();
        hp.w_blk = w_blk;
        hp.k_hyp = k_hyp;
        let mut model = Self::new(spec, hp, 42);

        let n_tensors = read_u64_le(&mut r)? as usize;
        let mut params = model.collect_params_mut();
        if n_tensors != params.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Bi-UICE Turbo tensor count mismatch",
            ));
        }
        for p in &mut params {
            p.w = Buf::from_slice(&read_v(&mut r)?);
            p.m = Buf::from_slice(&read_v(&mut r)?);
            p.v = Buf::from_slice(&read_v(&mut r)?);
        }
        Ok((model, step))
    }

    /// True Zero-AR Multi-Block Batched Free-Running UTF-8 Generation (`bsz` prompts x `n_blocks` blocks of `W_blk` clauses!):
    ///   - Zero ground-truth `TreeBatch` and zero host-GPU syncs across all `n_blocks` block sweeps!
    ///   - Advances strictly via `O(1)` Tier-3 Shared-Bank commits + `O(1)` 128-slot `U-MES-KV` commits,
    ///     followed by ONE single batched parallel surface diffusion decode over all `n_blocks * bsz` blocks!
    pub fn generate_multiblock_batched_utf8(
        &self,
        prompts: &[&[u8]],
        n_blocks: usize,
        s_rev: usize,
        s_surf: usize,
        temperature: f32,
        seed: u64,
    ) -> Vec<Vec<u8>> {
        let bsz = prompts.len();
        assert!(bsz > 0 && n_blocks > 0);
        let d3 = self.spec.d3;
        let w_blk = self.hp.w_blk.clamp(4, BI_MAX_W_BLK);
        let rows = bsz * w_blk;
        let tot_blks = n_blocks * bsz;
        let blk_f32 = w_blk * d3;
        let um_f32 = 4 * 32 * 16;

        let (mut tier3_banks, mut umes_k, mut umes_v, mut f_init_buf, tail_seams) =
            self.prefill_prompts_to_o1_banks(prompts);

        let mu_sph = self.tier3.mask_anchors.mu_spherical().to_vec();
        let mut z0_host = vec![0.0f32; rows * d3];
        for b in 0..bsz {
            z0_host[b * w_blk * d3..(b + 1) * w_blk * d3].copy_from_slice(&mu_sph[0..w_blk * d3]);
        }
        let z0_template = Buf::from_slice(&z0_host);
        let pinned_none = vec![false; rows];
        let step_layout = BlockCanvasLayout {
            bsz,
            w_blk,
            blks_per_seq: 1,
            n_blks_tot: bsz,
            blk_valid_len: vec![w_blk as i32; bsz],
            blk_valid_dev: G02RawDev::from_i32(&vec![w_blk as i32; bsz]),
            flat_to_canvas_slot: (0..rows).collect(),
        };

        let mut all_z = Buf::uninit(tot_blks * blk_f32);
        let mut all_z_prev = Buf::uninit(tot_blks * blk_f32);
        let mut all_umes_k = Buf::uninit(tot_blks * um_f32);
        let mut all_umes_v = Buf::uninit(tot_blks * um_f32);

        for g_step in 0..n_blocks {
            let z_star = self.revise_blocks_geodesic_discrete(
                &z0_template,
                &pinned_none,
                &tier3_banks,
                &f_init_buf,
                Some(&step_layout.blk_valid_dev),
                bsz,
                w_blk,
                s_rev,
                temperature,
                seed ^ ((g_step as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                true,
            );
            let z_prev_blk = ffi::shift_block_prev_gpu(&z_star, &f_init_buf, bsz, w_blk, d3);

            ffi::copy_d2d_slice(
                &mut all_z,
                g_step * bsz * blk_f32,
                &z_star,
                0,
                bsz * blk_f32,
            );
            ffi::copy_d2d_slice(
                &mut all_z_prev,
                g_step * bsz * blk_f32,
                &z_prev_blk,
                0,
                bsz * blk_f32,
            );
            ffi::copy_d2d_slice(
                &mut all_umes_k,
                g_step * bsz * um_f32,
                &umes_k,
                0,
                bsz * um_f32,
            );
            ffi::copy_d2d_slice(
                &mut all_umes_v,
                g_step * bsz * um_f32,
                &umes_v,
                0,
                bsz * um_f32,
            );

            if g_step + 1 < n_blocks {
                let (_, next_t3_banks) = self.tier3.build_readonly_past_banks(
                    &z_star,
                    &step_layout,
                    Some(&tier3_banks),
                    true,
                );
                tier3_banks = next_t3_banks;
                self.surf_diff.commit_umes_block_state(
                    &z_star,
                    Some(&step_layout.blk_valid_dev),
                    &mut umes_k,
                    &mut umes_v,
                    bsz,
                    w_blk,
                );
                f_init_buf = ffi::extract_block_tails_gpu(&z_star, bsz, w_blk, d3);
            }
        }

        let mut seam_all = vec![256u16; tot_blks * w_blk * 3];
        for b in 0..bsz {
            seam_all[(b * w_blk) * 3..(b * w_blk) * 3 + 3].copy_from_slice(&tail_seams[b]);
        }

        let (bytes32_dev, lens_dev) = self.surf_diff.decode_blocks_parallel_gpu(
            &all_z_prev,
            &all_z,
            &all_umes_k,
            &all_umes_v,
            Some(&seam_all),
            None,
            None,
            None,
            tot_blks,
            w_blk,
            s_surf,
            self.hp.remask_ratio,
            temperature,
            seed,
        );

        let tot_clauses = tot_blks * w_blk;
        let bytes32 = bytes32_dev.to_u8_vec(tot_clauses * TURBO_CLAUSE_MAX_BYTES);
        let eff_lens = lens_dev.to_i32_vec(tot_clauses);

        let mut results: Vec<Vec<u8>> = prompts.iter().map(|p| p.to_vec()).collect();
        for g_step in 0..n_blocks {
            for b in 0..bsz {
                let blk_idx = g_step * bsz + b;
                for j in 0..w_blk {
                    let m = blk_idx * w_blk + j;
                    let l = (eff_lens[m] as usize).clamp(1, TURBO_CLAUSE_MAX_BYTES);
                    results[b].extend_from_slice(
                        &bytes32[m * TURBO_CLAUSE_MAX_BYTES..m * TURBO_CLAUSE_MAX_BYTES + l],
                    );
                }
            }
        }

        results
    }

    /// **Pillar 3 — Exact-Commit `O(1)` Bank Multi-Block Jacobi Wavefront Pipeline (`batch = 1`)**:
    ///   100% Zero-Sync GPU D2D wavefront pipeline retiring Stage 0 against its exact committed `O(1)` past bank
    ///   while executing `k_wave` active lookahead blocks in 1 batched Tensor-Core launch per tick!
    pub fn generate_wavefront_pipeline_utf8(
        &self,
        prompt: &[u8],
        n_blocks: usize,
        k_wave: usize,
        s_surf: usize,
        temperature: f32,
        seed: u64,
    ) -> Vec<u8> {
        let kw = k_wave.clamp(1, 6);
        if kw == 1 || n_blocks == 1 {
            return self
                .generate_multiblock_batched_utf8(
                    &[prompt],
                    n_blocks,
                    kw,
                    s_surf,
                    temperature,
                    seed,
                )
                .into_iter()
                .next()
                .unwrap();
        }

        let d3 = self.spec.d3;
        let b_q = d3 / 4;
        let w_blk = self.hp.w_blk.clamp(4, BI_MAX_W_BLK);
        let d_step = 1.0f32 / (kw as f32);
        let blk_f32 = w_blk * d3;
        let bank_f32 = self.spec.h3_mem * 4 * 256;
        let um_f32 = 4 * 32 * 16;

        let (mut exact_past_bank, mut umes_k, mut umes_v, mut exact_f_init_gpu, tail_seams0) =
            self.prefill_prompts_to_o1_banks(&[prompt]);

        let mu_sph = self.tier3.mask_anchors.mu_spherical().to_vec();
        let mu_blk_buf = Buf::from_slice(&mu_sph[0..blk_f32]);

        let mut blk_z_gpu: Vec<Buf> = (0..n_blocks).map(|_| clone_buf(&mu_blk_buf)).collect();
        let mut blk_sc_gpu: Vec<Buf> = (0..n_blocks).map(|_| Buf::zeros(blk_f32)).collect();
        let mut blk_sweeps_done = vec![0usize; n_blocks];

        let one_blk_layout = BlockCanvasLayout {
            bsz: 1,
            w_blk,
            blks_per_seq: 1,
            n_blks_tot: 1,
            blk_valid_len: vec![w_blk as i32],
            blk_valid_dev: G02RawDev::from_i32(&[w_blk as i32]),
            flat_to_canvas_slot: (0..w_blk).collect(),
        };

        let mut retired_z_all = Buf::uninit(n_blocks * blk_f32);
        let mut retired_z_prev_all = Buf::uninit(n_blocks * blk_f32);
        let mut retired_umes_k_all = Buf::uninit(n_blocks * um_f32);
        let mut retired_umes_v_all = Buf::uninit(n_blocks * um_f32);

        let total_ticks = n_blocks + kw - 1;
        let mut next_retire_g = 0usize;

        for _tick in 0..total_ticks {
            let g_start = next_retire_g;
            let g_end = (g_start + kw).min(n_blocks);
            if g_start >= g_end {
                break;
            }
            let win_len = g_end - g_start;
            let win_rows = win_len * w_blk;

            let mut win_snap_bufs: Vec<Buf> = (0..self.spec.n_core)
                .map(|_| Buf::uninit(win_len * bank_f32))
                .collect();
            let mut win_f_init_gpu = Buf::uninit(win_len * d3);

            let mut cur_bank: Vec<Buf> = exact_past_bank.iter().map(clone_buf).collect();
            let mut cur_fi_gpu = clone_buf(&exact_f_init_gpu);
            for s_idx in 0..win_len {
                let g = g_start + s_idx;
                ffi::copy_d2d_slice(&mut win_f_init_gpu, s_idx * d3, &cur_fi_gpu, 0, d3);
                for ell in 0..self.spec.n_core {
                    ffi::copy_d2d_slice(
                        &mut win_snap_bufs[ell],
                        s_idx * bank_f32,
                        &cur_bank[ell],
                        0,
                        bank_f32,
                    );
                }
                if s_idx + 1 < win_len {
                    let (_, next_b) = self.tier3.build_readonly_past_banks(
                        &blk_z_gpu[g],
                        &one_blk_layout,
                        Some(&cur_bank),
                        true,
                    );
                    cur_bank = next_b;
                    cur_fi_gpu = ffi::extract_block_tails_gpu(&blk_z_gpu[g], 1, w_blk, d3);
                }
            }

            let mut z_in_win_gpu = Buf::uninit(win_rows * d3);
            let mut sc_in_win_gpu = Buf::uninit(win_rows * d3);
            let mut mu_win_gpu = Buf::uninit(win_rows * d3);
            let mut t_win = vec![0.0f32; win_rows];
            let mut d_win = vec![0.0f32; win_rows];
            let mut c_win = vec![0.0f32; win_rows];
            let mut t_next_win = vec![0.0f32; win_rows];
            let mut any_has_sc = false;

            for s_idx in 0..win_len {
                let g = g_start + s_idx;
                let sw = blk_sweeps_done[g];
                // Keep `z_in_win_gpu = mu_blk_buf` fixed as Spin(4) base gauge frame (zero rotational overshoot!)
                ffi::copy_d2d_slice(&mut z_in_win_gpu, s_idx * blk_f32, &mu_blk_buf, 0, blk_f32);
                ffi::copy_d2d_slice(
                    &mut sc_in_win_gpu,
                    s_idx * blk_f32,
                    &blk_sc_gpu[g],
                    0,
                    blk_f32,
                );
                ffi::copy_d2d_slice(&mut mu_win_gpu, s_idx * blk_f32, &mu_blk_buf, 0, blk_f32);
                if sw > 0 {
                    any_has_sc = true;
                }
                for j in 0..w_blk {
                    let r = s_idx * w_blk + j;
                    t_win[r] = 1.0;
                    d_win[r] = d_step;
                    c_win[r] = 0.0;
                    t_next_win[r] = if sw == 0 || sw + 1 >= kw { 1.0 } else { 0.70 };
                }
            }

            let win_vl_dev = G02RawDev::from_i32(&vec![w_blk as i32; win_len]);
            let psi_win = self.time_cond.forward_gpu(
                &Buf::from_slice(&t_win),
                &Buf::from_slice(&d_win),
                win_rows,
            );

            let (_zd, eh_win, lg_win, _, _, _) = self.tier3.forward_refiner_sweep_ex(
                &z_in_win_gpu,
                &Buf::from_slice(&c_win),
                if any_has_sc {
                    Some(&sc_in_win_gpu)
                } else {
                    None
                },
                Some(&psi_win),
                &win_snap_bufs,
                Some(&win_f_init_gpu),
                None,
                Some(&win_vl_dev),
                win_len,
                w_blk,
                usize::from(any_has_sc),
                true,
                false,
                false,
            );
            let pi_win = ffi::turbo_mode_one_hot_gpu(
                &lg_win,
                (temperature * 0.85).clamp(0.0, 0.90),
                seed ^ ((g_start as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                win_rows,
                self.hp.k_hyp,
            );
            let (e0_win, _) = self.tier3.op_head.select_fiber_fwd(
                &eh_win,
                &pi_win,
                win_rows,
                false,
                self.hp.tau_op,
                false,
            );

            let z_next_win = ffi::slerp2_fwd(
                &sc_in_win_gpu,
                &e0_win,
                &Buf::from_slice(&t_next_win),
                win_rows,
                b_q,
            );

            for s_idx in 0..win_len {
                let g = g_start + s_idx;
                ffi::copy_d2d_slice(&mut blk_z_gpu[g], 0, &z_next_win, s_idx * blk_f32, blk_f32);
                ffi::copy_d2d_slice(&mut blk_sc_gpu[g], 0, &z_next_win, s_idx * blk_f32, blk_f32);
                blk_sweeps_done[g] += 1;
            }

            if blk_sweeps_done[g_start] >= kw {
                let g = g_start;
                let z_prev_g =
                    ffi::shift_block_prev_gpu(&blk_z_gpu[g], &exact_f_init_gpu, 1, w_blk, d3);
                ffi::copy_d2d_slice(&mut retired_z_all, g * blk_f32, &blk_z_gpu[g], 0, blk_f32);
                ffi::copy_d2d_slice(&mut retired_z_prev_all, g * blk_f32, &z_prev_g, 0, blk_f32);
                ffi::copy_d2d_slice(&mut retired_umes_k_all, g * um_f32, &umes_k, 0, um_f32);
                ffi::copy_d2d_slice(&mut retired_umes_v_all, g * um_f32, &umes_v, 0, um_f32);

                if g + 1 < n_blocks {
                    let (_, next_exact) = self.tier3.build_readonly_past_banks(
                        &blk_z_gpu[g],
                        &one_blk_layout,
                        Some(&exact_past_bank),
                        true,
                    );
                    exact_past_bank = next_exact;
                    self.surf_diff.commit_umes_block_state(
                        &blk_z_gpu[g],
                        Some(&one_blk_layout.blk_valid_dev),
                        &mut umes_k,
                        &mut umes_v,
                        1,
                        w_blk,
                    );
                    exact_f_init_gpu = ffi::extract_block_tails_gpu(&blk_z_gpu[g], 1, w_blk, d3);
                }
                next_retire_g += 1;
            }
        }

        let mut seam_all = vec![256u16; n_blocks * w_blk * 3];
        seam_all[0..3].copy_from_slice(&tail_seams0[0]);

        let (bytes32_dev, lens_dev) = self.surf_diff.decode_blocks_parallel_gpu(
            &retired_z_prev_all,
            &retired_z_all,
            &retired_umes_k_all,
            &retired_umes_v_all,
            Some(&seam_all),
            None,
            None,
            None,
            n_blocks,
            w_blk,
            s_surf,
            self.hp.remask_ratio,
            temperature,
            seed,
        );

        let tot_clauses = n_blocks * w_blk;
        let bytes32 = bytes32_dev.to_u8_vec(tot_clauses * TURBO_CLAUSE_MAX_BYTES);
        let eff_lens = lens_dev.to_i32_vec(tot_clauses);

        let mut out = prompt.to_vec();
        for m in 0..tot_clauses {
            let l = (eff_lens[m] as usize).clamp(1, TURBO_CLAUSE_MAX_BYTES);
            out.extend_from_slice(
                &bytes32[m * TURBO_CLAUSE_MAX_BYTES..m * TURBO_CLAUSE_MAX_BYTES + l],
            );
        }
        out
    }

    /// Rigorous Information-Theoretic Variational NELBO BPB + 1-Sweep Parallel Flash BPB:
    ///   Includes **both** the 32-way Clause Byte-Length NLL AND the stratified MDLM `1/r`-weighted
    ///   Byte Diffusion NLL over `s_rev` macro sweeps (`P3` Full-Block Scratch or `Mid-Block Infilling`)!
    pub fn eval_variational_bpb(
        &self,
        seqs: &[&[u8]],
        s_rev: usize,
        mid_block_infilling: bool,
    ) -> (f64, f64) {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let nm = tb.total_macros;
        let d3 = self.spec.d3;
        let w_blk = self.hp.w_blk.clamp(1, BI_MAX_W_BLK);

        let (cl, _) = self.tier1.forward_left(&tb, &tdev, false);
        let (wl, _) = self.tier2.forward_left(&cl, &tb, &tdev, false);
        let (e_true, _) = self.tier3.encoder.forward(&wl, &tb, &tdev, false);
        let e_v = e_true.to_vec();

        let z_bos_sph = gopa_ffi::sphere2_norm_fwd(&self.tier3.z_bos_raw.w, self.tier3.n_blocks_q);
        let zb_v = z_bos_sph.to_vec();
        let mu_sph = self.tier3.mask_anchors.mu_spherical().to_vec();

        let lay = BlockCanvasLayout::from_tree_batch(&tb, w_blk);
        let e_canvas_v = lay.pack_flat_to_canvas(&e_v, d3);
        let e_canvas_buf = Buf::from_slice(&e_canvas_v);
        let (past_snaps, _) =
            self.tier3
                .build_readonly_past_banks(&e_canvas_buf, &lay, None, false);

        let mut f_init_host = vec![0.0f32; lay.n_blks_tot * d3];
        for b in 0..tb.batch_size {
            let m0 = tb.seq_macro_offs[b] as usize;
            let m1 = tb.seq_macro_offs[b + 1] as usize;
            let mlen = m1 - m0;
            for g_loc in 0..lay.blks_per_seq {
                let g = b * lay.blks_per_seq + g_loc;
                if g_loc == 0 {
                    f_init_host[g * d3..(g + 1) * d3].copy_from_slice(&zb_v);
                } else {
                    let prev_tail = g_loc * w_blk - 1;
                    if prev_tail < mlen {
                        let src_m = m0 + prev_tail;
                        f_init_host[g * d3..(g + 1) * d3]
                            .copy_from_slice(&e_v[src_m * d3..(src_m + 1) * d3]);
                    }
                }
            }
        }

        let n_rows = lay.n_blks_tot * w_blk;
        let f_init_buf = Buf::from_slice(&f_init_host);
        let mu_sph_buf = self.tier3.mask_anchors.mu_spherical();
        let mu_canvas = ffi::tile_mu_canvas_gpu(&mu_sph_buf, lay.n_blks_tot, w_blk, d3);
        let flat_to_slot_i32: Vec<i32> =
            lay.flat_to_canvas_slot.iter().map(|&s| s as i32).collect();
        let flat_to_slot_dev = BiRawDev::from_i32(&flat_to_slot_i32);

        let mut z0 = vec![0.0f32; n_rows * d3];
        let mut pinned = vec![false; n_rows];
        for g in 0..lay.n_blks_tot {
            let vlen = lay.blk_valid_len[g] as usize;
            let mid_lo = vlen / 4;
            let mid_hi = ((3 * vlen + 3) / 4).max(mid_lo + 1).min(vlen);
            for j in 0..w_blk {
                let r = g * w_blk + j;
                if j >= vlen {
                    z0[r * d3..(r + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
                    pinned[r] = true;
                } else if mid_block_infilling && (j < mid_lo || j >= mid_hi) {
                    z0[r * d3..(r + 1) * d3].copy_from_slice(&e_canvas_v[r * d3..(r + 1) * d3]);
                    pinned[r] = true;
                } else {
                    z0[r * d3..(r + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
                }
            }
        }

        // If mid_block_infilling, measure BPB specifically over the infilled middle clauses!
        let mut eval_clause_mask = vec![1.0f32; nm];
        let mut is_pinned_clause = vec![false; nm];
        let mut eval_total_bytes = 0usize;
        for m in 0..nm {
            let slot = lay.flat_to_canvas_slot[m];
            if mid_block_infilling && pinned[slot] {
                eval_clause_mask[m] = 0.0;
                is_pinned_clause[m] = true;
            }
        }
        let eval_clause_mask_buf = Buf::from_slice(&eval_clause_mask);
        let pinned_clause_opt = if mid_block_infilling {
            Some(is_pinned_clause.as_slice())
        } else {
            None
        };

        // Step 1 (`100%` Blind Prior, `r = 1.0`, `0` visible bytes in evaluated clauses):
        //   Scores BOTH the exact 32-way Clause-Length Prior NLL `-log p(L_g | B_{<g})`
        //   AND the `r = 1.0` 1-Step Parallel Flash Byte NLL `-log p(X_g | L_g, B_{<g})`!
        let z_blind_canvas = self.revise_blocks_geodesic_shortcut(
            &Buf::from_slice(&z0),
            &pinned,
            &past_snaps,
            &f_init_buf,
            Some(&lay.blk_valid_dev),
            lay.n_blks_tot,
            w_blk,
            s_rev,
            false,
        );
        let z_prev_blind_canvas =
            ffi::shift_block_prev_gpu(&z_blind_canvas, &f_init_buf, lay.n_blks_tot, w_blk, d3);
        let z_cur_blind =
            ffi::gather_evidence_canvas_bwd_gpu(&z_blind_canvas, &flat_to_slot_dev, nm, n_rows, d3);
        let z_prev_blind = ffi::gather_evidence_canvas_bwd_gpu(
            &z_prev_blind_canvas,
            &flat_to_slot_dev,
            nm,
            n_rows,
            d3,
        );

        let cb_blind = ClauseByteCanvasBatch::build_with_block_mask(
            &tb,
            7000 + 4 * 137,
            0.0,
            Some(1.0),
            Some(w_blk),
            false,
            pinned_clause_opt,
        );
        for m in 0..nm {
            if !is_pinned_clause[m] {
                eval_total_bytes += cb_blind.clause_lens_host[m] as usize;
            }
        }

        let (len_lg_blind, byte_lg_blind) = self.surf_diff.forward_eval_compact_with_past_umes(
            &z_prev_blind,
            &z_cur_blind,
            &e_true,
            &cb_blind,
            tb.batch_size,
            lay.blks_per_seq,
            w_blk,
        );
        let (_, len_nll_total, _) = ffi::len32_ce_fwd_bwd(
            &len_lg_blind,
            &cb_blind.clause_lens_dev,
            Some(&eval_clause_mask_buf),
            1.0,
            false,
            nm,
        );
        let (b_st_blind, _) = ffi::masked_byte_ce_fwd_bwd(
            &byte_lg_blind,
            &cb_blind.compact_targets_u8_dev,
            &cb_blind.compact_weights_buf,
            1.0,
            None,
            false,
            cb_blind.n_act_pad,
        );
        let flash1_byte_nll = b_st_blind[2];

        // Step 2: Stratified 5-point MDLM quadrature over r in {0.20, 0.40, 0.60, 0.80} + r = 1.00 above,
        //   using 2 antithetic Bernoulli(r) draws per partial stratum (matching `BD3-BPE` 1-to-1) and
        //   conditioning `Tier-3` strictly on visible unmasked bytes via `revise_blocks_from_evidence` (`0` masked-byte access!).
        let partial_rates = [0.20f32, 0.40, 0.60, 0.80];
        let mut nelbo_byte_nll_sum = b_st_blind[0];
        let pin_canvas_pair = if mid_block_infilling {
            Some((&e_canvas_buf, pinned.as_slice()))
        } else {
            None
        };

        for (ri, &r) in partial_rates.iter().enumerate() {
            let mut stratum_nll = 0.0f64;
            let seed_r = 7000 + (ri as u64) * 137;
            for draw in 0..2usize {
                let cb = ClauseByteCanvasBatch::build_with_block_mask(
                    &tb,
                    seed_r,
                    0.0,
                    Some(r),
                    Some(w_blk),
                    draw == 1,
                    pinned_clause_opt,
                );
                let z_r_canvas = self.revise_blocks_from_evidence(
                    &cb,
                    &lay,
                    &past_snaps,
                    &f_init_buf,
                    &mu_canvas,
                    &flat_to_slot_dev,
                    pin_canvas_pair,
                    1,
                    false,
                );
                let z_prev_r_canvas =
                    ffi::shift_block_prev_gpu(&z_r_canvas, &f_init_buf, lay.n_blks_tot, w_blk, d3);
                let z_cur_r = ffi::gather_evidence_canvas_bwd_gpu(
                    &z_r_canvas,
                    &flat_to_slot_dev,
                    nm,
                    n_rows,
                    d3,
                );
                let z_prev_r = ffi::gather_evidence_canvas_bwd_gpu(
                    &z_prev_r_canvas,
                    &flat_to_slot_dev,
                    nm,
                    n_rows,
                    d3,
                );
                let (_len_lg_r, byte_lg_r) = self.surf_diff.forward_eval_compact_with_past_umes(
                    &z_prev_r,
                    &z_cur_r,
                    &e_true,
                    &cb,
                    tb.batch_size,
                    lay.blks_per_seq,
                    w_blk,
                );
                let (b_st, _) = ffi::masked_byte_ce_fwd_bwd(
                    &byte_lg_r,
                    &cb.compact_targets_u8_dev,
                    &cb.compact_weights_buf,
                    1.0,
                    None,
                    false,
                    cb.n_act_pad,
                );
                stratum_nll += b_st[0];
            }
            nelbo_byte_nll_sum += 0.5 * stratum_nll;
        }

        let denom = (eval_total_bytes.max(1) as f64) * std::f64::consts::LN_2;
        let nelbo_bpb = ((nelbo_byte_nll_sum / 5.0) + len_nll_total) / denom;
        let flash1_bpb = (flash1_byte_nll + len_nll_total) / denom;
        (nelbo_bpb, flash1_bpb)
    }
}

/// Fused `RC-Muon + AdamW` clipped optimizer step across all active `BiUiceTurboModel` parameters.
pub fn step_biuice_turbo_rc_muon_adamw(
    model: &mut BiUiceTurboModel,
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
        let head_ptr = model.surf_diff.w_byte_head.w.as_ptr();
        let len_head_ptr = model.surf_diff.w_len2.w.as_ptr();
        let tok_emb_ptr = model.surf_diff.tok_emb.w.as_ptr();
        let pos_emb_ptr = model.surf_diff.pos_emb.w.as_ptr();
        let len_emb_ptr = model.surf_diff.len_emb.w.as_ptr();
        let seam0_ptr = model.surf_diff.seam_emb0.w.as_ptr();
        let seam1_ptr = model.surf_diff.seam_emb1.w.as_ptr();
        let seam2_ptr = model.surf_diff.seam_emb2.w.as_ptr();
        let ph4_gate_ptr = model.surf_diff.phase4_gate_emb.w.as_ptr();
        let ph4_shift_ptr = model.surf_diff.phase4_shift_emb.w.as_ptr();
        let obs_tok_ptr = model.evidence_enc.obs_tok_emb.w.as_ptr();
        let obs_pos_ptr = model.evidence_enc.obs_pos_emb.w.as_ptr();
        let muon_lr = (lr * 6.0).min(0.025);
        let head_adam_lr = (lr * 2.5).min(0.010);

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
            let p_ptr = p.w.as_ptr();
            if p.use_rc_muon {
                let entry = muon_groups
                    .entry((p.rows, p.cols))
                    .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new(), Vec::new()));
                entry.0.push(p.w.as_mut_ptr());
                entry.1.push(p.g.as_ptr());
                entry.2.push(p.m.as_mut_ptr());
                entry.3.push(p.v.as_mut_ptr());
            } else {
                debug_assert_eq!(
                    p.v.len(),
                    p.w.len(),
                    "AdamW requires full-size second-moment buffer v"
                );
                let p_lr = if p_ptr == gamma_ptr || p_ptr == w_pi_ptr || p_ptr == eta_ptr {
                    muon_lr
                } else if p_ptr == head_ptr
                    || p_ptr == len_head_ptr
                    || p_ptr == tok_emb_ptr
                    || p_ptr == pos_emb_ptr
                    || p_ptr == len_emb_ptr
                    || p_ptr == seam0_ptr
                    || p_ptr == seam1_ptr
                    || p_ptr == seam2_ptr
                    || p_ptr == ph4_gate_ptr
                    || p_ptr == ph4_shift_ptr
                    || p_ptr == obs_tok_ptr
                    || p_ptr == obs_pos_ptr
                {
                    head_adam_lr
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
