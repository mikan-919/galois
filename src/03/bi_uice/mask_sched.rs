//! `Bi-UICE` Zero-BPTT Clipped Spherical Diffusion Sampler & Confidence-Guided Lock Scheduler
//! (`Section 3.1`, `Section 4.1`, & `Algorithm 1`):
//!   - Learnable relative block-slot spherical anchors `\mu_j \in (S^3_2)^B` (`W_max * d3`) +
//!     self-conditioning embedding (`d3`), matching `W_max * d3 + d3` in Table 2.
//!   - 3-Pattern Corruption Sampler (`(P1)` Clipped Random-Subset `50%`, `(P2)` Trailing-Anchor
//!     Backward Force `25%`, `(P3)` Full-Block Scratch Masking `25%`).
//!   - Inference-time Confidence-Guided Lock & Re-Interpolation Step (`Algorithm 1`, Step 2):
//!     locks top `\lceil |B_g \setminus A| / S_rev \rceil` highest-confidence unlocked slots per sweep
//!     (whether at suffix, middle, or prefix!) and re-interpolates remaining slots at `\tau_s = 1 - s / S_rev`.

use crate::backend::Buf;
use crate::model::Rng;

use super::super::galois_02::cutter::TreeBatch;
use super::super::galois_02::ffi::G02RawDev;
use super::super::galois_02::spec::G02Param;
use super::super::gopa::ffi as gopa_ffi;

pub const BI_MAX_W_BLK: usize = 64;
pub const BI_DEFAULT_W_BLK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorruptionPattern {
    P1ClippedSubset,
    P2TrailingAnchorBackward,
    P3FullBlockScratch,
}

/// Learnable slot anchor fibers `\mu_{0..W_max}` (`W_max * d3`) + self-conditioning gate vector (`d3`).
pub struct MaskAnchorParams {
    pub d3: usize,
    pub n_blocks_q: usize,
    pub mu_raw: G02Param,      // [BI_MAX_W_BLK, d3] -> projected onto (S^3_2)^B
    pub sc_gate_raw: G02Param, // [1, d3]
}

impl MaskAnchorParams {
    pub fn new(d3: usize, rng: &mut Rng) -> Self {
        assert_eq!(d3 % 4, 0);
        let std_d3 = 1.0 / (d3 as f32).sqrt();
        Self {
            d3,
            n_blocks_q: d3 / 4,
            mu_raw: G02Param::embed_or_head(BI_MAX_W_BLK, d3, std_d3, rng),
            sc_gate_raw: G02Param::vector_fill(d3, 0.0),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([&self.mu_raw, &self.sc_gate_raw]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([&mut self.mu_raw, &mut self.sc_gate_raw]);
    }

    /// Projects `\mu_{0..BI_MAX_W_BLK}` onto `(S^3_2)^B` (`||mu_{j,b}||_2 = 2`).
    pub fn mu_spherical(&self) -> Buf {
        gopa_ffi::sphere2_norm_fwd(&self.mu_raw.w, BI_MAX_W_BLK * self.n_blocks_q)
    }
}

/// Block-partitioned layout of a `TreeBatch` into fixed-width `W_blk` macro-clause blocks per sequence.
pub struct BlockCanvasLayout {
    pub bsz: usize,
    pub w_blk: usize,
    pub blks_per_seq: usize,
    pub n_blks_tot: usize,
    pub blk_valid_len: Vec<i32>, // [n_blks_tot] in 0..=w_blk
    pub blk_valid_dev: G02RawDev,
    /// Maps each valid flat macro index `m in 0..tb.total_macros` to its block-canvas slot `g * w_blk + j`.
    pub flat_to_canvas_slot: Vec<usize>,
}

impl BlockCanvasLayout {
    pub fn from_tree_batch(tb: &TreeBatch, w_blk: usize) -> Self {
        assert!((1..=BI_MAX_W_BLK).contains(&w_blk));
        let bsz = tb.batch_size;
        let mut max_macros = 1usize;
        for b in 0..bsz {
            let mlen = (tb.seq_macro_offs[b + 1] - tb.seq_macro_offs[b]) as usize;
            if mlen > max_macros {
                max_macros = mlen;
            }
        }
        let blks_per_seq = ((max_macros + w_blk - 1) / w_blk).max(1);
        let n_blks_tot = bsz * blks_per_seq;
        let mut blk_valid_len = vec![0i32; n_blks_tot];
        let mut flat_to_canvas_slot = vec![0usize; tb.total_macros];

        for b in 0..bsz {
            let m0 = tb.seq_macro_offs[b] as usize;
            let m1 = tb.seq_macro_offs[b + 1] as usize;
            let mlen = m1 - m0;
            for g_loc in 0..blks_per_seq {
                let start = g_loc * w_blk;
                let vlen = if start < mlen {
                    (mlen - start).min(w_blk)
                } else {
                    0
                };
                let g = b * blks_per_seq + g_loc;
                blk_valid_len[g] = vlen as i32;
                for j in 0..vlen {
                    flat_to_canvas_slot[m0 + start + j] = g * w_blk + j;
                }
            }
        }

        let blk_valid_dev = G02RawDev::from_i32(&blk_valid_len);
        Self {
            bsz,
            w_blk,
            blks_per_seq,
            n_blks_tot,
            blk_valid_len,
            blk_valid_dev,
            flat_to_canvas_slot,
        }
    }

    /// Packs flat `[total_macros, d3]` fibers into block canvas `[n_blks_tot * w_blk, d3]`.
    pub fn pack_flat_to_canvas(&self, flat: &[f32], d3: usize) -> Vec<f32> {
        let mut canvas = vec![0.0f32; self.n_blks_tot * self.w_blk * d3];
        for (m, &slot) in self.flat_to_canvas_slot.iter().enumerate() {
            canvas[slot * d3..(slot + 1) * d3].copy_from_slice(&flat[m * d3..(m + 1) * d3]);
        }
        canvas
    }

    /// Unpacks block canvas `[n_blks_tot * w_blk, d3]` back to flat `[total_macros, d3]`.
    pub fn unpack_canvas_to_flat(&self, canvas: &[f32], d3: usize) -> Vec<f32> {
        let nm = self.flat_to_canvas_slot.len();
        let mut flat = vec![0.0f32; nm * d3];
        for (m, &slot) in self.flat_to_canvas_slot.iter().enumerate() {
            flat[m * d3..(m + 1) * d3].copy_from_slice(&canvas[slot * d3..(slot + 1) * d3]);
        }
        flat
    }
}

/// Sampled Zero-BPTT block corruption batch (`Section 4.1`):
///   - `z_corrupt`: `[n_rows, d3]` in `(S^3_2)^B` (`n_rows = n_blks_tot * w_blk`)
///   - `c_init`: `[n_rows]` (`1.0` for uncorrupted / pinned trailing-anchor slots, `1.0 - t_m` or `0.0` for corrupted slots)
///   - `loss_weight_mask`: `[n_rows]` (`w(t_m) > 0` on corrupted valid slots `m in I_g`, `0.0` on uncorrupted/padded slots)
///   - `valid_slot_mask`: `[n_rows]` (`1.0` on valid slots `j < vlen`, `0.0` on padding)
///   - `dmu_gather_weights`: `[n_rows]` (`1.0` where slot was replaced by `\mu_j`, `0.0` otherwise, for exact `\mu_j` gradient!)
pub struct SampledBlockCorruption {
    pub z_corrupt: Buf,
    pub c_init: Buf,
    pub loss_weight_mask: Buf,
    pub valid_slot_mask: Buf,
    pub mu_replace_flags: Vec<f32>, // [n_rows]: weight of mu_j before sphere projection (or exact replacement)
    pub pre_norm_u: Buf, // [n_rows, d3] pre-projection vector so dmu_raw backprops cleanly!
    pub pattern_counts: [usize; 3],
}

/// Samples `(P1)` Clipped Random-Subset (`50%`), `(P2)` Trailing-Anchor Backward Force (`25%`),
/// and `(P3)` Full-Block Scratch Masking (`25%`) across all blocks in `layout`.
pub fn sample_block_corruption(
    e_true_flat: &[f32],
    mu_sph_host: &[f32],
    layout: &BlockCanvasLayout,
    d3: usize,
    seed: u64,
    force_pattern: Option<CorruptionPattern>,
) -> SampledBlockCorruption {
    let mut rng = Rng::new(seed);
    let n_blks = layout.n_blks_tot;
    let w_blk = layout.w_blk;
    let n_rows = n_blks * w_blk;
    let b_q = d3 / 4;

    let e_canvas = layout.pack_flat_to_canvas(e_true_flat, d3);
    let mut pre_u = vec![0.0f32; n_rows * d3];
    let mut c_init = vec![1.0f32; n_rows];
    let mut loss_w = vec![0.0f32; n_rows];
    let mut valid_m = vec![0.0f32; n_rows];
    let mut mu_flags = vec![0.0f32; n_rows];
    let mut pattern_counts = [0usize; 3];

    // Pre-generate isotropic Gaussian noise projected onto (S^3_2)^B
    let xi_raw = rng.normal_buf(n_rows * d3, 1.0);
    let xi_sph = gopa_ffi::sphere2_norm_fwd(&xi_raw, n_rows * b_q).to_vec();

    for g in 0..n_blks {
        let vlen = layout.blk_valid_len[g] as usize;
        if vlen == 0 {
            for j in 0..w_blk {
                let row = g * w_blk + j;
                c_init[row] = 1.0;
                // Keep dummy valid radius-2 vector in padding so sphere_norm never sees 0
                pre_u[row * d3..(row + 1) * d3].copy_from_slice(&mu_sph_host[j * d3..(j + 1) * d3]);
            }
            continue;
        }

        let pat = if let Some(fp) = force_pattern {
            fp
        } else {
            let u = rng.uniform_f32();
            if u < 0.50 {
                CorruptionPattern::P1ClippedSubset
            } else if u < 0.75 {
                CorruptionPattern::P2TrailingAnchorBackward
            } else {
                CorruptionPattern::P3FullBlockScratch
            }
        };

        match pat {
            CorruptionPattern::P1ClippedSubset => pattern_counts[0] += 1,
            CorruptionPattern::P2TrailingAnchorBackward => pattern_counts[1] += 1,
            CorruptionPattern::P3FullBlockScratch => pattern_counts[2] += 1,
        }

        // Determine per-slot corruption mask & noise time t_m in [0, 1]
        let u_rate = 0.30 + 0.65 * rng.uniform_f32(); // U[0.30, 0.95]
        let anchor_tail = if vlen > 3 {
            let max_t = (vlen / 3).min(8).max(1);
            1 + ((rng.next_u64() as usize) % max_t)
        } else {
            1usize.min(vlen.saturating_sub(1))
        };

        let mut any_masked = false;
        for j in 0..w_blk {
            let row = g * w_blk + j;
            if j >= vlen {
                c_init[row] = 1.0;
                pre_u[row * d3..(row + 1) * d3].copy_from_slice(&mu_sph_host[j * d3..(j + 1) * d3]);
                continue;
            }
            valid_m[row] = 1.0;

            let is_corrupt = match pat {
                CorruptionPattern::P1ClippedSubset => rng.uniform_f32() < u_rate,
                CorruptionPattern::P2TrailingAnchorBackward => j < vlen.saturating_sub(anchor_tail),
                CorruptionPattern::P3FullBlockScratch => true,
            };

            if !is_corrupt {
                // Clean clamped anchor slot (c_m = 1.0)
                pre_u[row * d3..(row + 1) * d3]
                    .copy_from_slice(&e_canvas[row * d3..(row + 1) * d3]);
                c_init[row] = 1.0;
                loss_w[row] = 0.0;
            } else {
                any_masked = true;
                let (t_m, use_mu) = match pat {
                    CorruptionPattern::P1ClippedSubset => {
                        let tm = 0.20 + 0.80 * rng.uniform_f32();
                        (tm, rng.uniform_f32() < 0.50)
                    }
                    CorruptionPattern::P2TrailingAnchorBackward
                    | CorruptionPattern::P3FullBlockScratch => (1.0f32, true),
                };

                if use_mu {
                    // Replace with learned relative slot anchor \mu_j (or interpolate toward \mu_j)
                    let one_m_t = 1.0 - t_m;
                    for d in 0..d3 {
                        pre_u[row * d3 + d] =
                            one_m_t * e_canvas[row * d3 + d] + t_m * mu_sph_host[j * d3 + d];
                    }
                    mu_flags[row] = t_m;
                } else {
                    let one_m_t = 1.0 - t_m;
                    for d in 0..d3 {
                        pre_u[row * d3 + d] =
                            one_m_t * e_canvas[row * d3 + d] + t_m * xi_sph[row * d3 + d];
                    }
                    mu_flags[row] = 0.0;
                }
                c_init[row] = (1.0 - t_m).clamp(0.0, 0.85);
                // Clipped SNR weight w(t_m) in [0.5, 1.5] emphasizing medium-to-high noise revision
                loss_w[row] = 0.5 + t_m;
            }
        }

        // Guarantee at least 1 masked slot per valid block so |I_g| >= 1
        if !any_masked && vlen > 0 {
            let row = g * w_blk;
            pre_u[row * d3..(row + 1) * d3].copy_from_slice(&mu_sph_host[0..d3]);
            mu_flags[row] = 1.0;
            c_init[row] = 0.0;
            loss_w[row] = 1.5;
        }
    }

    let pre_norm_u = Buf::from_slice(&pre_u);
    let z_corrupt = gopa_ffi::sphere2_norm_fwd(&pre_norm_u, n_rows * b_q);

    SampledBlockCorruption {
        z_corrupt,
        c_init: Buf::from_slice(&c_init),
        loss_weight_mask: Buf::from_slice(&loss_w),
        valid_slot_mask: Buf::from_slice(&valid_m),
        mu_replace_flags: mu_flags,
        pre_norm_u,
        pattern_counts,
    }
}

/// Algorithm 1 (Step 2): Confidence-Guided Slot Locking & Geodesic Re-Interpolation
/// for 1 active block of length `vlen <= w_blk` at inference sweep `s in 1..=s_rev`.
///   - `z_prev`: `[w_blk * d3]` canvas before sweep `s`
///   - `z_cand`: `[w_blk * d3]` refined candidate `\hat{Z}^{(s)}`
///   - `conf_prob`: `[w_blk]` confidence scores `c_m^{(s)} in (0, 1)`
///   - `locked`: `&mut [bool]` (`w_blk`, initialized `true` on pinned anchors `A`, `false` on `B_g \ A`)
///   - `mu_sph`: `[BI_MAX_W_BLK * d3]` learned slot anchors
///   Returns `(z_next [w_blk * d3], c_next [w_blk], max_geodesic_disp)`.
pub fn confidence_guided_lock_and_step(
    z_prev: &[f32],
    z_cand: &[f32],
    conf_prob: &[f32],
    locked: &mut [bool],
    pinned_anchors: &[bool],
    mu_sph: &[f32],
    vlen: usize,
    w_blk: usize,
    d3: usize,
    s_cur: usize,
    s_rev: usize,
) -> (Vec<f32>, Vec<f32>, f32) {
    let b_q = d3 / 4;
    let mut z_next = z_prev.to_vec();
    let mut c_next = vec![1.0f32; w_blk];

    // Collect unlocked valid slots
    let mut unlocked: Vec<(usize, f32)> = Vec::new();
    let mut total_unpinned = 0usize;
    for j in 0..vlen {
        if !pinned_anchors[j] {
            total_unpinned += 1;
        }
        if !locked[j] {
            unlocked.push((j, conf_prob[j]));
        }
    }

    let prev_locked: Vec<bool> = locked.to_vec();

    // Lock top ceil(|B_g \ A| / S_rev) highest-confidence slots (prefix, middle, OR suffix!)
    unlocked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let quota = if s_cur >= s_rev {
        unlocked.len()
    } else {
        ((total_unpinned + s_rev - 1) / s_rev)
            .max(1)
            .min(unlocked.len())
    };
    for &(j, cf) in &unlocked[..quota] {
        if s_cur >= s_rev || cf >= 0.72 {
            locked[j] = true;
        }
    }

    let tau_s = if s_cur >= s_rev {
        0.0f32
    } else {
        (1.0 - (s_cur as f32) / (s_rev.max(1) as f32)).clamp(0.0, 1.0)
    };

    let mut max_disp = 0.0f32;
    for j in 0..vlen {
        if pinned_anchors[j] || prev_locked[j] {
            // Clamped anchor or previously locked slot stays strictly frozen (`z_next[j] == z_prev[j]`)!
            c_next[j] = 1.0;
            continue;
        }

        if locked[j] {
            // Newly locked slot on sweep `s_cur` commits refined candidate `z_cand`
            let mut sq = 0.0f32;
            for d in 0..d3 {
                let nv = z_cand[j * d3 + d];
                let df = nv - z_prev[j * d3 + d];
                sq += df * df;
                z_next[j * d3 + d] = nv;
            }
            let disp = (sq / (b_q as f32)).sqrt();
            if disp > max_disp {
                max_disp = disp;
            }
            c_next[j] = 1.0;
        } else {
            // Still-unlocked slot: keep clean mask anchor `\mu_j` (`c_next = 0.0`) on `z_in` while
            // `z_self_cond` carries the continuous prediction `z_cand`, matching `run_batch_ex` Pass 2 (`sweep_idx = 1`) 1-to-1!
            let _ = tau_s;
            z_next[j * d3..(j + 1) * d3].copy_from_slice(&mu_sph[j * d3..(j + 1) * d3]);
            let mut sq = 0.0f32;
            for d in 0..d3 {
                let df = z_cand[j * d3 + d] - z_prev[j * d3 + d];
                sq += df * df;
            }
            let disp = (sq / (b_q as f32)).sqrt();
            if disp > max_disp {
                max_disp = disp;
            }
            c_next[j] = 0.0;
        }
    }

    (z_next, c_next, max_disp)
}
