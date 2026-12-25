//! Word-level block canvas layout, `Bi-UICE Turbo v0.4` geodesic SLERP corruption sampler,
//! zero-sync GPU Straight-Through 1-hot mode selector, and canonical ragged word padding.

use super::*;

pub struct WordBlockLayout {
    pub bsz: usize,
    pub w_blk: usize,
    pub blks_per_seq: usize,
    pub n_blks_tot: usize,
    pub blk_valid_len: Vec<i32>,
    pub blk_valid_dev: G02RawDev,
    pub flat_to_canvas_slot: Vec<usize>,
    pub flat_to_slot_dev: BiRawDev,
}

impl WordBlockLayout {
    pub fn from_tree_batch(tb: &TreeBatch, w_blk: usize) -> Self {
        assert!((1..=BI_MAX_W_BLK).contains(&w_blk));
        let bsz = tb.batch_size;
        let mut max_words = 1usize;
        for b in 0..bsz {
            let wlen = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
            if wlen > max_words {
                max_words = wlen;
            }
        }
        let blks_per_seq = ((max_words + w_blk - 1) / w_blk).max(1);
        let n_blks_tot = bsz * blks_per_seq;
        let mut blk_valid_len = vec![0i32; n_blks_tot];
        let mut flat_to_canvas_slot = vec![0usize; tb.total_words];
        let mut flat_to_slot_i32 = vec![0i32; tb.total_words];

        for b in 0..bsz {
            let w0 = tb.seq_word_offs[b] as usize;
            let w1 = tb.seq_word_offs[b + 1] as usize;
            let wlen = w1 - w0;
            for g_loc in 0..blks_per_seq {
                let start = g_loc * w_blk;
                let vlen = if start < wlen {
                    (wlen - start).min(w_blk)
                } else {
                    0
                };
                let g = b * blks_per_seq + g_loc;
                blk_valid_len[g] = vlen as i32;
                for j in 0..vlen {
                    let slot = g * w_blk + j;
                    flat_to_canvas_slot[w0 + start + j] = slot;
                    flat_to_slot_i32[w0 + start + j] = slot as i32;
                }
            }
        }

        let blk_valid_dev = G02RawDev::from_i32(&blk_valid_len);
        let flat_to_slot_dev = BiRawDev::from_i32(&flat_to_slot_i32);
        Self {
            bsz,
            w_blk,
            blks_per_seq,
            n_blks_tot,
            blk_valid_len,
            blk_valid_dev,
            flat_to_canvas_slot,
            flat_to_slot_dev,
        }
    }

    pub fn pack_flat_to_canvas(&self, flat: &[f32], d3: usize) -> Vec<f32> {
        let mut canvas = vec![0.0f32; self.n_blks_tot * self.w_blk * d3];
        for (w, &slot) in self.flat_to_canvas_slot.iter().enumerate() {
            canvas[slot * d3..(slot + 1) * d3].copy_from_slice(&flat[w * d3..(w + 1) * d3]);
        }
        canvas
    }
}

pub struct WordGeodesicCorruption {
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

/// Samples Zero-Sync GPU `(S^3_2)^B` Geodesic SLERP corruption `z_w(t) = slerp2(e_w, \mu_j; t)`
/// matching `Bi-UICE Turbo v0.4` (`tile_mu_canvas_gpu` + Spin-Shortcut `(t, d, d/2)` + `p2_prefix`
/// Prefix+Suffix boundary conditioning for `let x: <TYPE> = <LIT>;` infill & suffix reversal!).
pub fn sample_word_geodesic_corruption(
    e_target_canvas_sg: &Buf,
    mu_sph_buf: &Buf,
    layout: &WordBlockLayout,
    d3: usize,
    seed: u64,
    p_shortcut: f32,
    force_pattern: Option<CorruptionPattern>,
    force_shortcut: Option<bool>,
) -> WordGeodesicCorruption {
    let mut rng = Rng::new(seed);
    let n_blks = layout.n_blks_tot;
    let w_blk = layout.w_blk;
    let n_rows = n_blks * w_blk;
    let b_q = d3 / 4;

    let is_shortcut_step = force_shortcut.unwrap_or_else(|| rng.uniform_f32() < p_shortcut);
    let mu_canvas = bi_ffi::tile_mu_canvas_gpu(mu_sph_buf, n_blks, w_blk, d3);

    let mut t_vec = vec![0.0f32; n_rows];
    let mut d_vec = vec![0.0f32; n_rows];
    let mut d_half_vec = vec![0.0f32; n_rows];
    let mut c_init = vec![1.0f32; n_rows];
    let mut loss_w = vec![0.0f32; n_rows];
    let mut valid_m = vec![0.0f32; n_rows];

    for g in 0..n_blks {
        let vlen = layout.blk_valid_len[g] as usize;
        if vlen == 0 {
            for j in 0..w_blk {
                t_vec[g * w_blk + j] = 1.0;
            }
            continue;
        }

        let mut span_mode = 0u8;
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
            } else if u < 0.84 {
                CorruptionPattern::P2TrailingAnchorBackward
            } else {
                CorruptionPattern::P3FullBlockScratch
            }
        };

        let (t_blk, d_blk) = if is_shortcut_step {
            if rng.uniform_f32() < 0.65 {
                (1.0f32, 1.0f32)
            } else {
                (0.5f32, 0.5f32)
            }
        } else {
            let u = rng.uniform_f32();
            let d_pick = if u < 0.42 {
                1.0f32
            } else if u < 0.78 {
                0.5f32
            } else {
                0.25f32
            };
            let t_pick = if span_mode > 0 || d_pick >= 0.99 || rng.uniform_f32() < 0.70 {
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
            let is_masked = if span_mode == 1 {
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
            if is_masked {
                any_masked = true;
                let tw = if is_shortcut_step || span_mode > 0 {
                    t_blk
                } else if matches!(pat, CorruptionPattern::P1ClippedSubset)
                    && rng.uniform_f32() < 0.25
                {
                    (0.25 + 0.75 * rng.uniform_f32()).max(d_blk.min(1.0))
                } else {
                    t_blk
                };
                let dw = d_blk.min(tw);
                t_vec[row] = tw;
                d_vec[row] = dw;
                d_half_vec[row] = 0.5 * dw;
                c_init[row] = (1.0 - tw).clamp(0.0, 1.0);
                loss_w[row] = (1.0 / tw.max(0.25)).min(3.0);
            }
        }
        if !any_masked {
            let pick = (rng.next_u64() as usize) % vlen;
            let row = g * w_blk + pick;
            t_vec[row] = 1.0;
            d_vec[row] = d_blk;
            d_half_vec[row] = 0.5 * d_blk;
            c_init[row] = 0.0;
            loss_w[row] = 1.0;
        }
        for j in vlen..w_blk {
            t_vec[g * w_blk + j] = 1.0;
        }
    }

    let t_buf = Buf::from_slice(&t_vec);
    let d_buf = Buf::from_slice(&d_vec);
    let d_half_buf = Buf::from_slice(&d_half_vec);
    let z_corrupt = bi_ffi::slerp2_fwd(e_target_canvas_sg, &mu_canvas, &t_buf, n_rows, b_q);

    WordGeodesicCorruption {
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
// 2. Zero-Sync GPU Straight-Through Hard 1-Hot Mode Selector (`v0.3/v0.4`)
// =============================================================================

pub struct StHardModeTape {
    pub soft_tape: ModeSelectTape,
    pub hard_1hot_used: bool,
}

/// Zero-Sync GPU Straight-Through Hard 1-Hot Mode Selector:
///   - `pi_prior` is computed strictly from `mode_logits` via `turbo_mode_softmax_gpu` (NEVER from `e_true`!),
///     guaranteeing `0.000000e0` causal future leak in Mode A!
///   - When `hard_1hot = true`: Forward commits on GPU via `turbo_mode_one_hot_gpu(mode_logits, 0.0, 0)`
///     to the exact winning mode `\hat{e}_w^{(k^*)}` (`0` host D2H syncs, `0` centroid averaging!),
///     while Backward routes smoothly through `soft_tape`!
pub fn select_mode_st1hot_gpu_fwd(
    op_head: &GaugeOperatorHead,
    e_hat: &Buf,
    mode_logits: &Buf,
    pi_prior: &Buf,
    n_rows: usize,
    tau_op: f32,
    hard_1hot: bool,
    keep_tape: bool,
) -> (Buf, Option<StHardModeTape>) {
    let k_hyp = op_head.k_hyp;
    let (z_soft, soft_tp) =
        op_head.select_fiber_fwd(e_hat, pi_prior, n_rows, false, tau_op, keep_tape);
    if !hard_1hot || k_hyp <= 1 {
        let tp = soft_tp.map(|soft_tape| StHardModeTape {
            soft_tape,
            hard_1hot_used: false,
        });
        return (z_soft, tp);
    }
    let hard_w_buf = bi_ffi::turbo_mode_one_hot_gpu(mode_logits, 0.0, 0, n_rows, k_hyp);
    let z_hard = gopa_ffi::mode_mix_fwd(e_hat, &hard_w_buf, n_rows, k_hyp, op_head.d3);
    let tp = soft_tp.map(|soft_tape| StHardModeTape {
        soft_tape,
        hard_1hot_used: true,
    });
    (z_hard, tp)
}

// =============================================================================
// 3. Tapes & Canonical 64-Word Padding for Dual-Mode `Galois03WordTrunk`
// =============================================================================

#[inline]
pub fn max_word_len_g03(seq_offs: &[i32]) -> usize {
    let mut max_len = 1usize;
    for i in 0..(seq_offs.len().saturating_sub(1)) {
        let len = (seq_offs[i + 1] - seq_offs[i]).max(0) as usize;
        if len > max_len {
            max_len = len;
        }
    }
    if max_len <= 16 {
        max_len
    } else if max_len <= 64 {
        64
    } else {
        (max_len + 63) & !63
    }
}

#[inline]
pub fn pad_ragged_words_g03(flat: &Buf, seq_offs: &[i32], dim: usize) -> (Buf, usize) {
    let bsz = seq_offs.len() - 1;
    let max_len = max_word_len_g03(seq_offs);
    let padded = g02_ffi::pad_ragged(flat, seq_offs, bsz, max_len, dim);
    (padded, max_len)
}
