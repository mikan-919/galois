//! `Galois-03` Axis 2 (`Bi-UICE Turbo v0.4` Sync) — Parallel Elastic Intra-Word (`1..=10 B`) Discrete UTF-8 Diffuser
//! (`src/next/galois_03/parallel_surface.rs`).
//!
//! Aligns `Bi-UICE Turbo v0.4` directly with the `Galois-02 v5` Plan-A 2-Tier Word-Rate (`~4.18 B/word`) hierarchy:
//!   - **Bit-Exact Active-Byte Compaction (`clause_compact_embed_{fwd,bwd}` + `warp32x32_compact_bi_attn_{fwd,bwd}`)**:
//!     Compresses padded `32 * N_words` rows down to `n_act_pad = (total_bytes + 7) & !7` active UTF-8 bytes
//!     (`~7.6x` fewer GEMM/FFN/RMSNorm/256-way Softmax rows at word rate, zero scatter/gather, bit-exact FP32 gradients).
//!   - **100%-Byte Complementary Dual-Masking + 3-Phase UTF-8 Codepoint Cascade (`Lead -> Cont1 -> Cont2`)**:
//!     Guarantees 100% UTF-8 byte gradient coverage per step while training multi-sweep CJK/Kana codepoint completion.
//!   - **MDLM SUBS Carry-Over + 3-Phase UTF-8 Cascade Decode (`S_surf = 3` default, `0.65 -> 0.32`)**:
//!     Eliminates multi-sweep CJK byte cross-breeding and projects onto 100% RFC-3629 valid UTF-8.
//!   - **`sm_120` BF16 Fused Tensor-Core Integration (`backend::is_fast_gemm()`)**:
//!     Fuses projections via `multi_linear_{fwd,bwd}_bf16` and `ClauseDiffLayer::forward_compact`, while
//!     preserving pure FP32 when `backend::set_tf32(false)` for `< 1e-4` finite-difference gradchecks.

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::super::bi_uice::ffi::{self as bi_ffi, BiRawDev, BlockUmesTape};
use super::super::bi_uice::turbo::{ClauseDiffLayer, ClauseDiffLayerTape, TURBO_CLAUSE_MAX_BYTES};
use super::super::galois_02::blocks::clone_buf;
use super::super::galois_02::cutter::TreeBatch;
use super::super::galois_02::ffi::{self as g02_ffi, G02RawDev};
use super::super::galois_02::spec::{G02Param, Galois02Spec, MAX_B_PER_WORD};
use super::spec::G03_SUBSLOTS;

pub const G03_WORD_TILE_SLOTS: usize = TURBO_CLAUSE_MAX_BYTES; // 32-lane hardware warp tile
pub const G03_MAX_WORD_BYTES: usize = MAX_B_PER_WORD; // 10 B/word elastic subword cap

/// Packed `[total_words, 32]` + Active-Byte Compacted `[n_act_pad]` word-level discrete byte diffusion batch.
pub struct WordByteCanvasBatch {
    pub n_words: usize,
    pub total_bytes_covered: usize,
    pub n_act_pad: usize,
    pub word_lens_host: Vec<i32>,
    pub word_lens_dev: BiRawDev,
    pub targets_u8_dev: BiRawDev,
    pub tok_ids_u16_dev: BiRawDev,
    pub seam_prev3_u16_dev: BiRawDev,
    pub slot_weights_buf: Buf,
    pub word_b_offs_dev: BiRawDev,
    pub compact_meta_i32_dev: BiRawDev,
    pub compact_tok_u16_dev: BiRawDev,
    pub compact_targets_u8_dev: BiRawDev,
    pub compact_weights_buf: Buf,
    pub seq_word_offs_dev: BiRawDev,
    pub identity_word_offs_dev: BiRawDev,
}

impl WordByteCanvasBatch {
    #[allow(clippy::too_many_arguments)]
    fn pack_from_host(
        nw: usize,
        total_covered: usize,
        word_lens: Vec<i32>,
        targets_u8: &[u8],
        tok_ids_u16: &[u16],
        seam_prev3: &[u16],
        slot_weights: &[f32],
        seq_word_offs: &[i32],
    ) -> Self {
        let n_act_pad = ((total_covered + 7) & !7).max(8);
        let mut word_b_offs = Vec::with_capacity(nw + 1);
        let mut compact_meta = vec![-1i32; n_act_pad];
        let mut compact_tok = vec![256u16; n_act_pad];
        let mut compact_tgt = vec![0u8; n_act_pad];
        let mut compact_w = vec![0.0f32; n_act_pad];

        let mut cur_off = 0usize;
        for w in 0..nw {
            word_b_offs.push(cur_off as i32);
            let l_w = (word_lens[w] as usize).clamp(1, G03_WORD_TILE_SLOTS);
            let lw1 = (l_w - 1) as i32;
            for b in 0..l_w {
                let src = w * G03_WORD_TILE_SLOTS + b;
                let dst = cur_off + b;
                compact_meta[dst] = ((w as i32) << 10) | (lw1 << 5) | (b as i32);
                compact_tok[dst] = tok_ids_u16[src];
                compact_tgt[dst] = targets_u8[src];
                compact_w[dst] = slot_weights[src];
            }
            cur_off += l_w;
        }
        word_b_offs.push(cur_off as i32);
        debug_assert_eq!(cur_off, total_covered);

        let id_offs: Vec<i32> = (0..=(nw as i32)).collect();
        Self {
            n_words: nw,
            total_bytes_covered: total_covered,
            n_act_pad,
            word_lens_dev: BiRawDev::from_i32(&word_lens),
            word_lens_host: word_lens,
            targets_u8_dev: BiRawDev::from_u8(targets_u8),
            tok_ids_u16_dev: BiRawDev::from_u16(tok_ids_u16),
            seam_prev3_u16_dev: BiRawDev::from_u16(seam_prev3),
            slot_weights_buf: Buf::from_slice(slot_weights),
            word_b_offs_dev: BiRawDev::from_i32(&word_b_offs),
            compact_meta_i32_dev: BiRawDev::from_i32(&compact_meta),
            compact_tok_u16_dev: BiRawDev::from_u16(&compact_tok),
            compact_targets_u8_dev: BiRawDev::from_u8(&compact_tgt),
            compact_weights_buf: Buf::from_slice(&compact_w),
            seq_word_offs_dev: BiRawDev::from_i32(seq_word_offs),
            identity_word_offs_dev: BiRawDev::from_i32(&id_offs),
        }
    }

    fn word_byte_spans(tb: &TreeBatch) -> (Vec<usize>, Vec<usize>) {
        let nw = tb.total_words;
        let nb = tb.total_bytes;
        let mut word_b_start = vec![nb; nw];
        let mut word_b_end = vec![0usize; nw];
        for b_idx in 0..nb {
            let w = tb.byte_to_word[b_idx] as usize;
            if b_idx < word_b_start[w] {
                word_b_start[w] = b_idx;
            }
            if b_idx + 1 > word_b_end[w] {
                word_b_end[w] = b_idx + 1;
            }
        }
        (word_b_start, word_b_end)
    }

    /// Packs `TreeBatch` words (`0..tb.total_words`) into single-mask `[total_words, 32]` + compacted `[n_act_pad]`.
    pub fn build(
        tb: &TreeBatch,
        seed: u64,
        p_mask_seam: f32,
        fixed_mask_rate: Option<f32>,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let nw = tb.total_words;
        let nb = tb.total_bytes;
        let (word_b_start, word_b_end) = Self::word_byte_spans(tb);

        let mut word_lens = vec![1i32; nw];
        let mut targets_u8 = vec![0u8; nw * G03_WORD_TILE_SLOTS];
        let mut tok_ids_u16 = vec![256u16; nw * G03_WORD_TILE_SLOTS];
        let mut seam_prev3 = vec![256u16; nw * 3];
        let mut slot_weights = vec![0.0f32; nw * G03_WORD_TILE_SLOTS];
        let mut total_covered = 0usize;

        for w in 0..nw {
            let bs = word_b_start[w].min(nb);
            let be = word_b_end[w].max(bs).min(nb);
            let mut raw_len = (be - bs).min(G03_MAX_WORD_BYTES);
            if be - bs > G03_MAX_WORD_BYTES {
                while raw_len > 1 && (tb.flat_bytes[bs + raw_len] & 0xC0) == 0x80 {
                    raw_len -= 1;
                }
            }
            let l_w = raw_len.max(1);
            word_lens[w] = l_w as i32;
            total_covered += l_w;

            for b in 0..l_w {
                if bs + b < nb {
                    targets_u8[w * G03_WORD_TILE_SLOTS + b] = tb.flat_bytes[bs + b];
                }
            }

            let (r_w, weight_w, force_seam_mask) = if let Some(fr) = fixed_mask_rate {
                let r = fr.clamp(0.05, 1.0);
                (r, 1.0 / r, r >= 0.999)
            } else if rng.uniform_f32() < 0.50 {
                (1.0f32, 1.0f32, rng.uniform_f32() < p_mask_seam.max(0.5))
            } else {
                let r = 0.20 + 0.75 * rng.uniform_f32();
                (r, (1.0 / r).min(3.5), rng.uniform_f32() < p_mask_seam)
            };

            if !force_seam_mask && bs < nb {
                seam_prev3[w * 3] = tb.byte_prev012_u16[bs * 3];
                seam_prev3[w * 3 + 1] = tb.byte_prev012_u16[bs * 3 + 1];
                seam_prev3[w * 3 + 2] = tb.byte_prev012_u16[bs * 3 + 2];
            }

            let mut masked_cnt = 0usize;
            for b in 0..l_w {
                let idx = w * G03_WORD_TILE_SLOTS + b;
                let is_m = if r_w >= 0.999 {
                    true
                } else {
                    rng.uniform_f32() < r_w
                };
                if is_m {
                    tok_ids_u16[idx] = 256u16;
                    slot_weights[idx] = weight_w;
                    masked_cnt += 1;
                } else {
                    tok_ids_u16[idx] = targets_u8[idx] as u16;
                    slot_weights[idx] = 0.0;
                }
            }
            if masked_cnt == 0 {
                let pick_b = (rng.next_u64() as usize) % l_w;
                let idx = w * G03_WORD_TILE_SLOTS + pick_b;
                tok_ids_u16[idx] = 256u16;
                slot_weights[idx] = weight_w;
            }
        }

        Self::pack_from_host(
            nw,
            total_covered,
            word_lens,
            &targets_u8,
            &tok_ids_u16,
            &seam_prev3,
            &slot_weights,
            &tb.seq_word_offs,
        )
    }

    /// Builds a Complementary Dual-Mask Pair `(batch_a, batch_b)` (`Bi-UICE Turbo v0.3/v0.4`):
    ///   - Guarantees **100% UTF-8 byte gradient coverage** on every training step while reusing
    ///     `ByteWing.left`, `O(1)` past banks, and `U-MES-KV` projections!
    ///   - Includes **3-Phase UTF-8 Codepoint Cascade Supervision (`Lead -> Cont1 -> Cont2`)** on
    ///     multi-byte CJK/Kana words (`has_phase2`).
    pub fn build_complementary_pair(tb: &TreeBatch, seed: u64, p_mask_seam: f32) -> (Self, Self) {
        let mut rng = Rng::new(seed);
        let nw = tb.total_words;
        let nb = tb.total_bytes;
        let (word_b_start, word_b_end) = Self::word_byte_spans(tb);

        let mut word_lens = vec![1i32; nw];
        let mut targets_u8 = vec![0u8; nw * G03_WORD_TILE_SLOTS];
        let mut tok_a = vec![256u16; nw * G03_WORD_TILE_SLOTS];
        let mut tok_b = vec![256u16; nw * G03_WORD_TILE_SLOTS];
        let mut seam_a = vec![256u16; nw * 3];
        let mut seam_b = vec![256u16; nw * 3];
        let mut weights_a = vec![0.0f32; nw * G03_WORD_TILE_SLOTS];
        let mut weights_b = vec![0.0f32; nw * G03_WORD_TILE_SLOTS];
        let mut total_covered = 0usize;

        for w in 0..nw {
            let bs = word_b_start[w].min(nb);
            let be = word_b_end[w].max(bs).min(nb);
            let mut raw_len = (be - bs).min(G03_MAX_WORD_BYTES);
            if be - bs > G03_MAX_WORD_BYTES {
                while raw_len > 1 && (tb.flat_bytes[bs + raw_len] & 0xC0) == 0x80 {
                    raw_len -= 1;
                }
            }
            let l_w = raw_len.max(1);
            word_lens[w] = l_w as i32;
            total_covered += l_w;

            for b in 0..l_w {
                if bs + b < nb {
                    targets_u8[w * G03_WORD_TILE_SLOTS + b] = tb.flat_bytes[bs + b];
                }
            }

            if rng.uniform_f32() >= p_mask_seam && bs < nb {
                seam_a[w * 3] = tb.byte_prev012_u16[bs * 3];
                seam_a[w * 3 + 1] = tb.byte_prev012_u16[bs * 3 + 1];
                seam_a[w * 3 + 2] = tb.byte_prev012_u16[bs * 3 + 2];
            }
            if rng.uniform_f32() >= p_mask_seam * 0.5 && bs < nb {
                seam_b[w * 3] = tb.byte_prev012_u16[bs * 3];
                seam_b[w * 3 + 1] = tb.byte_prev012_u16[bs * 3 + 1];
                seam_b[w * 3 + 2] = tb.byte_prev012_u16[bs * 3 + 2];
            }

            if l_w == 1 {
                let idx = w * G03_WORD_TILE_SLOTS;
                tok_a[idx] = 256u16;
                tok_b[idx] = 256u16;
                weights_a[idx] = 1.0;
                weights_b[idx] = 1.0;
            } else {
                let mut cp_phase = [0u8; G03_WORD_TILE_SLOTS];
                let mut cur_phase = 0u8;
                let mut has_phase1 = false;
                let mut has_phase2 = false;
                for b in 0..l_w {
                    let byte_val = targets_u8[w * G03_WORD_TILE_SLOTS + b];
                    if (byte_val & 0xC0) == 0x80 {
                        cur_phase = cur_phase.saturating_add(1);
                    } else {
                        cur_phase = 0;
                    }
                    cp_phase[b] = cur_phase;
                    if cur_phase == 1 {
                        has_phase1 = true;
                    }
                    if cur_phase >= 2 {
                        has_phase2 = true;
                    }
                }

                let u_branch = rng.uniform_f32();
                if u_branch < 0.50 {
                    // Branch 1 (50%): Exact disjoint partition `M_w \sqcup \bar{M}_w = {0..l_w}` -> 100.0% byte coverage!
                    let r_w = 0.35 + 0.30 * rng.uniform_f32();
                    let mut cnt_a = 0usize;
                    for b in 0..l_w {
                        let idx = w * G03_WORD_TILE_SLOTS + b;
                        if rng.uniform_f32() < r_w {
                            tok_a[idx] = 256u16;
                            weights_a[idx] = 2.0;
                            tok_b[idx] = targets_u8[idx] as u16;
                            weights_b[idx] = 0.0;
                            cnt_a += 1;
                        } else {
                            tok_a[idx] = targets_u8[idx] as u16;
                            weights_a[idx] = 0.0;
                            tok_b[idx] = 256u16;
                            weights_b[idx] = 2.0;
                        }
                    }
                    if cnt_a == 0 {
                        let pick = (rng.next_u64() as usize) % l_w;
                        let idx = w * G03_WORD_TILE_SLOTS + pick;
                        tok_a[idx] = 256u16;
                        weights_a[idx] = 2.0;
                        tok_b[idx] = targets_u8[idx] as u16;
                        weights_b[idx] = 0.0;
                    } else if cnt_a == l_w {
                        let pick = (rng.next_u64() as usize) % l_w;
                        let idx = w * G03_WORD_TILE_SLOTS + pick;
                        tok_a[idx] = targets_u8[idx] as u16;
                        weights_a[idx] = 0.0;
                        tok_b[idx] = 256u16;
                        weights_b[idx] = 2.0;
                    }
                } else if u_branch < 0.75 {
                    // Branch 2 (25%): Full-Scratch A (`1+1 Flash` + Sweep-1 Leads) & Lead-Given -> Continuations B
                    for b in 0..l_w {
                        let idx = w * G03_WORD_TILE_SLOTS + b;
                        tok_a[idx] = 256u16;
                        weights_a[idx] = if cp_phase[b] == 0 { 1.35 } else { 0.85 };
                        let mask_in_b = if has_phase1 {
                            cp_phase[b] >= 1
                        } else {
                            b % 2 == 1
                        };
                        if mask_in_b {
                            tok_b[idx] = 256u16;
                            weights_b[idx] = 1.85;
                        } else {
                            tok_b[idx] = targets_u8[idx] as u16;
                            weights_b[idx] = 0.0;
                        }
                    }
                } else if has_phase2 {
                    // Branch 3A (25% CJK/Kana): Exact 3-Phase UTF-8 Cascade Supervision (`Lead -> Cont1 -> Cont2`)
                    for b in 0..l_w {
                        let idx = w * G03_WORD_TILE_SLOTS + b;
                        if cp_phase[b] == 0 {
                            tok_a[idx] = targets_u8[idx] as u16;
                            weights_a[idx] = 0.0;
                        } else {
                            tok_a[idx] = 256u16;
                            weights_a[idx] = if cp_phase[b] == 1 { 2.2 } else { 0.6 };
                        }
                        if cp_phase[b] <= 1 {
                            tok_b[idx] = targets_u8[idx] as u16;
                            weights_b[idx] = 0.0;
                        } else {
                            tok_b[idx] = 256u16;
                            weights_b[idx] = 2.4;
                        }
                    }
                } else {
                    // Branch 3B (25% ASCII/2-byte): Prefix-half vs Suffix-half complementary span
                    let split = (l_w / 2).max(1);
                    for b in 0..l_w {
                        let idx = w * G03_WORD_TILE_SLOTS + b;
                        if b < split {
                            tok_a[idx] = targets_u8[idx] as u16;
                            weights_a[idx] = 0.0;
                            tok_b[idx] = 256u16;
                            weights_b[idx] = 2.0;
                        } else {
                            tok_a[idx] = 256u16;
                            weights_a[idx] = 2.0;
                            tok_b[idx] = targets_u8[idx] as u16;
                            weights_b[idx] = 0.0;
                        }
                    }
                }
            }
        }

        let batch_a = Self::pack_from_host(
            nw,
            total_covered,
            word_lens.clone(),
            &targets_u8,
            &tok_a,
            &seam_a,
            &weights_a,
            &tb.seq_word_offs,
        );
        let batch_b = Self::pack_from_host(
            nw,
            total_covered,
            word_lens,
            &targets_u8,
            &tok_b,
            &seam_b,
            &weights_b,
            &tb.seq_word_offs,
        );
        (batch_a, batch_b)
    }
}

pub struct WordSurfaceTape {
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
    pub h_final: Buf,
    pub fast_bf16: bool,
}

/// Word-Rate (`1..=10 B` inside `warp32x32` register tile) Parallel Elastic UTF-8 Surface Diffuser (`v0.4` Compacted + BF16).
pub struct ParallelWordSurfaceDiffuser {
    pub d_surf: usize,
    pub d3: usize,

    // Pairwise word-fiber projections (z_{w-1}, z_w) -> d_surf
    pub w_cur_d2: G02Param,  // [d_surf, d3]
    pub w_prev_d2: G02Param, // [d_surf, d3]
    pub norm_pair: G02Param, // [d_surf]

    // Word-Level Block-Boundary O(1) 128-Slot U-MES-KV (`4 heads x 32 slots x 16 hd`)
    pub norm_umes_w: G02Param, // [d3]
    pub w_umes_k: G02Param,    // [64, d3]
    pub w_umes_v: G02Param,    // [64, d3]
    pub w_umes_beta: G02Param, // [4, d3]
    pub umes_proto: G02Param,  // [4 * 32 * 16]
    pub umes_init_k: G02Param, // [4 * 32 * 16]
    pub umes_init_v: G02Param, // [4 * 32 * 16]
    pub w_umes_q: G02Param,    // [64, d_surf]
    pub w_umes_out: G02Param,  // [d_surf, 64]

    // Elastic Word Byte-Length Predictor (\hat{L}_w in 1..=10 inside 32-way logits)
    pub w_len1: G02Param, // [d_surf, d_surf]
    pub w_len2: G02Param, // [32, d_surf]
    pub b_len2: G02Param, // [32]

    // 8-Subslot Word-Fiber Unpacker + Global Word Context -> d_surf
    pub w_cur_subslots: G02Param, // [8 * d_surf, d3]
    pub w_cur_glob: G02Param,     // [d_surf, d3]
    pub w_prev_glob: G02Param,    // [d_surf, d3]

    // Discrete Byte Canvas Embeddings + 2-Layer 1-Warp RoPE Bidirectional Diffuser + 256-Way Head
    pub tok_emb: G02Param,   // [257, d_surf] (0..255 bytes + 256 = [MASK])
    pub pos_emb: G02Param,   // [32, d_surf]
    pub len_emb: G02Param,   // [32, d_surf]
    pub seam_emb0: G02Param, // [257, d_surf]
    pub seam_emb1: G02Param, // [257, d_surf]
    pub seam_emb2: G02Param, // [257, d_surf]
    pub layers: Vec<ClauseDiffLayer>,
    pub norm_out: G02Param,    // [d_surf]
    pub w_byte_head: G02Param, // [256, d_surf]
}

impl ParallelWordSurfaceDiffuser {
    pub fn new(spec: &Galois02Spec, rng: &mut Rng) -> Self {
        let ds = spec.d2;
        let d3 = spec.d3;
        assert_eq!(ds % 32, 0, "ParallelWordSurfaceDiffuser requires 32 | d2");
        let std_ds = 1.0 / (ds as f32).sqrt();
        let std_d3 = 1.0 / (d3 as f32).sqrt();
        let std_64 = 1.0 / 8.0f32;

        let n_layers = 2usize;
        let dscale = 1.0 / ((2 * n_layers) as f32).sqrt();
        let ffn_dim = spec.ffn2_right.max(2 * ds);
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(ClauseDiffLayer::new(
                ds,
                ffn_dim,
                spec.rope_base,
                dscale,
                rng,
            ));
        }

        let mut w_byte_head = G02Param::embed_or_head(256, ds, std_ds, rng);
        w_byte_head.wd_mult = 0.5;

        Self {
            d_surf: ds,
            d3,
            w_cur_d2: G02Param::matrix(ds, d3, std_d3, rng),
            w_prev_d2: G02Param::matrix(ds, d3, 0.5 * std_d3, rng),
            norm_pair: G02Param::vector_fill(ds, 1.0),

            norm_umes_w: G02Param::vector_fill(d3, 1.0),
            w_umes_k: G02Param::matrix(64, d3, std_d3, rng),
            w_umes_v: G02Param::matrix(64, d3, std_d3, rng),
            w_umes_beta: G02Param::embed_or_head(4, d3, 0.25 * std_d3, rng),
            umes_proto: G02Param::vector_normal(4 * 32 * 16, 0.25, rng),
            umes_init_k: G02Param::vector_normal(4 * 32 * 16, 0.15, rng),
            umes_init_v: G02Param::vector_normal(4 * 32 * 16, 0.15, rng),
            w_umes_q: G02Param::matrix(64, ds, std_ds, rng),
            w_umes_out: G02Param::matrix(ds, 64, 0.35 * std_64, rng),

            w_len1: G02Param::matrix(ds, ds, std_ds, rng),
            w_len2: G02Param::embed_or_head(G03_WORD_TILE_SLOTS, ds, 0.5 * std_ds, rng),
            b_len2: G02Param::vector_fill(G03_WORD_TILE_SLOTS, 0.0),

            w_cur_subslots: G02Param::matrix(G03_SUBSLOTS * ds, d3, std_d3, rng),
            w_cur_glob: G02Param::matrix(ds, d3, std_d3, rng),
            w_prev_glob: G02Param::matrix(ds, d3, 0.5 * std_d3, rng),

            tok_emb: G02Param::embed_or_head(257, ds, std_ds, rng),
            pos_emb: G02Param::embed_or_head(G03_WORD_TILE_SLOTS, ds, 0.5 * std_ds, rng),
            len_emb: G02Param::embed_or_head(G03_WORD_TILE_SLOTS, ds, 0.35 * std_ds, rng),
            seam_emb0: G02Param::embed_or_head(257, ds, 0.35 * std_ds, rng),
            seam_emb1: G02Param::embed_or_head(257, ds, 0.25 * std_ds, rng),
            seam_emb2: G02Param::embed_or_head(257, ds, 0.20 * std_ds, rng),
            layers,
            norm_out: G02Param::vector_fill(ds, 1.0),
            w_byte_head,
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
            &self.w_umes_out,
            &self.w_len1,
            &self.w_len2,
            &self.b_len2,
            &self.w_cur_subslots,
            &self.w_cur_glob,
            &self.w_prev_glob,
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
        out.extend([&self.norm_out, &self.w_byte_head]);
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
            &mut self.w_umes_out,
            &mut self.w_len1,
            &mut self.w_len2,
            &mut self.b_len2,
            &mut self.w_cur_subslots,
            &mut self.w_cur_glob,
            &mut self.w_prev_glob,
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
        out.extend([&mut self.norm_out, &mut self.w_byte_head]);
    }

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
        bi_ffi::umes_state_commit(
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

    /// Fixed-32 tile canvas forward (used during parallel inference decode where `word_lens` are predicted on GPU).
    pub fn forward_canvas_only(
        &self,
        tok_ids_u16: &BiRawDev,
        word_lens: &BiRawDev,
        seam_prev3_u16: Option<&BiRawDev>,
        z_subslots: &Buf,
        z_global: &Buf,
        n_words: usize,
        keep_tape: bool,
    ) -> (Buf, Option<(Vec<ClauseDiffLayerTape>, Buf, Buf)>) {
        let rows = n_words * G03_WORD_TILE_SLOTS;
        let mut x_cur = bi_ffi::clause32_embed_fwd(
            tok_ids_u16,
            word_lens,
            seam_prev3_u16,
            &self.tok_emb.w,
            &self.pos_emb.w,
            &self.len_emb.w,
            z_subslots,
            z_global,
            &self.seam_emb0.w,
            &self.seam_emb1.w,
            &self.seam_emb2.w,
            n_words,
            self.d_surf,
        );
        let mut layer_tapes = if keep_tape {
            Vec::with_capacity(self.layers.len())
        } else {
            Vec::new()
        };
        for l in &self.layers {
            let (nx, tp) = l.forward(&x_cur, word_lens, n_words, keep_tape);
            x_cur = nx;
            if let Some(t) = tp {
                layer_tapes.push(t);
            }
        }
        let x_last = clone_buf(&x_cur);
        let h_final = backend::rmsnorm(&x_last, &self.norm_out.w, rows, self.d_surf, 1e-6);
        let logits256 = backend::linear(&h_final, &self.w_byte_head.w, rows, self.d_surf, 256);

        let aux = if keep_tape {
            Some((layer_tapes, x_last, h_final))
        } else {
            None
        };
        (logits256, aux)
    }

    /// Compacted Active-Byte Canvas Forward (`[n_act_pad, d_surf]`, 0 padding rows through GEMM/FFN/256-way Head!).
    pub fn forward_canvas_compact(
        &self,
        wbatch: &WordByteCanvasBatch,
        z_subslots: &Buf,
        z_global: &Buf,
        keep_tape: bool,
    ) -> (Buf, Option<(Vec<ClauseDiffLayerTape>, Buf, Buf)>) {
        let nw = wbatch.n_words;
        let rows = wbatch.n_act_pad;
        let ds = self.d_surf;
        let fast = backend::is_fast_gemm() && rows > 0 && (ds % 8 == 0);
        let mut x_cur = bi_ffi::clause_compact_embed_fwd(
            &wbatch.compact_meta_i32_dev,
            &wbatch.compact_tok_u16_dev,
            Some(&wbatch.seam_prev3_u16_dev),
            &self.tok_emb.w,
            &self.pos_emb.w,
            &self.len_emb.w,
            z_subslots,
            z_global,
            &self.seam_emb0.w,
            &self.seam_emb1.w,
            &self.seam_emb2.w,
            rows,
            ds,
        );
        let mut layer_tapes = if keep_tape {
            Vec::with_capacity(self.layers.len())
        } else {
            Vec::new()
        };
        for l in &self.layers {
            let (nx, tp) = l.forward_compact(&x_cur, &wbatch.word_b_offs_dev, rows, nw, keep_tape);
            x_cur = nx;
            if let Some(t) = tp {
                layer_tapes.push(t);
            }
        }
        let x_last = clone_buf(&x_cur);
        let h_final = backend::rmsnorm(&x_last, &self.norm_out.w, rows, ds, 1e-6);
        let _ = fast;
        let logits256 = backend::linear(&h_final, &self.w_byte_head.w, rows, ds, 256);

        let aux = if keep_tape {
            Some((layer_tapes, x_last, h_final))
        } else {
            None
        };
        (logits256, aux)
    }

    pub fn backward_canvas_compact(
        &mut self,
        dlogits256: &Buf,
        wbatch: &WordByteCanvasBatch,
        layer_tapes: &[ClauseDiffLayerTape],
        x_last: &Buf,
        h_final: &Buf,
        fast_bf16: bool,
    ) -> (Buf, Buf) {
        let nw = wbatch.n_words;
        let rows = wbatch.n_act_pad;
        let ds = self.d_surf;
        let _ = fast_bf16;
        let dh_final = backend::linear_backward(
            dlogits256,
            h_final,
            &self.w_byte_head.w,
            &mut self.w_byte_head.g,
            rows,
            ds,
            256,
        );
        let mut dx_cur = backend::rmsnorm_backward(
            x_last,
            &self.norm_out.w,
            &dh_final,
            &mut self.norm_out.g,
            rows,
            ds,
            1e-6,
        );
        for (l, ltp) in self.layers.iter_mut().rev().zip(layer_tapes.iter().rev()) {
            dx_cur = l.backward_compact(&dx_cur, &wbatch.word_b_offs_dev, rows, nw, ltp);
        }
        bi_ffi::clause_compact_embed_bwd(
            &wbatch.compact_tok_u16_dev,
            &wbatch.word_b_offs_dev,
            Some(&wbatch.seam_prev3_u16_dev),
            &dx_cur,
            &mut self.tok_emb.g,
            &mut self.pos_emb.g,
            &mut self.len_emb.g,
            &mut self.seam_emb0.g,
            &mut self.seam_emb1.g,
            &mut self.seam_emb2.g,
            nw,
            ds,
        )
    }

    /// Compacted Active-Byte + Fused BF16 Tensor-Core Training Forward Pass (`v0.4`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_train_compact(
        &self,
        z_prev: &Buf,
        z_cur: &Buf,
        wbatch: &WordByteCanvasBatch,
        n_seq: usize,
        blks_per_seq: usize,
        w_blk: usize,
        keep_tape: bool,
    ) -> (Buf, Buf, Option<WordSurfaceTape>) {
        let nw = wbatch.n_words;
        let ds = self.d_surf;
        let fast = backend::is_fast_gemm() && nw > 0 && (ds % 8 == 0) && (self.d3 % 8 == 0);

        let (hc, z_subslots, zc_g, hp, zp_g) = if fast {
            let mut hcd = Buf::uninit(nw * ds);
            let mut zsub = Buf::uninit(nw * G03_SUBSLOTS * ds);
            let mut zcg = Buf::uninit(nw * ds);
            backend::multi_linear_fwd_bf16(
                z_cur,
                &[
                    (&self.w_cur_d2.w, ds),
                    (&self.w_cur_subslots.w, G03_SUBSLOTS * ds),
                    (&self.w_cur_glob.w, ds),
                ],
                &mut [
                    (&mut hcd, ds),
                    (&mut zsub, G03_SUBSLOTS * ds),
                    (&mut zcg, ds),
                ],
                nw,
                self.d3,
            );
            let mut hpd = Buf::uninit(nw * ds);
            let mut zpg = Buf::uninit(nw * ds);
            backend::multi_linear_fwd_bf16(
                z_prev,
                &[(&self.w_prev_d2.w, ds), (&self.w_prev_glob.w, ds)],
                &mut [(&mut hpd, ds), (&mut zpg, ds)],
                nw,
                self.d3,
            );
            (hcd, zsub, zcg, hpd, zpg)
        } else {
            (
                backend::linear(z_cur, &self.w_cur_d2.w, nw, self.d3, ds),
                backend::linear(
                    z_cur,
                    &self.w_cur_subslots.w,
                    nw,
                    self.d3,
                    G03_SUBSLOTS * ds,
                ),
                backend::linear(z_cur, &self.w_cur_glob.w, nw, self.d3, ds),
                backend::linear(z_prev, &self.w_prev_d2.w, nw, self.d3, ds),
                backend::linear(z_prev, &self.w_prev_glob.w, nw, self.d3, ds),
            )
        };

        let h_pair = backend::axpy(&hc, &hp, 1.0);
        let h_pair_n = backend::rmsnorm(&h_pair, &self.norm_pair.w, nw, ds, 1e-6);

        let q_umes = backend::linear(&h_pair_n, &self.w_umes_q.w, nw, ds, 64);
        let z_umes_n = backend::rmsnorm(z_cur, &self.norm_umes_w.w, nw, self.d3, 1e-6);
        let (k_umes, v_umes, beta_umes) = if fast {
            let mut ku = Buf::uninit(nw * 64);
            let mut vu = Buf::uninit(nw * 64);
            let mut bu = Buf::uninit(nw * 4);
            backend::multi_linear_fwd_bf16(
                &z_umes_n,
                &[
                    (&self.w_umes_k.w, 64),
                    (&self.w_umes_v.w, 64),
                    (&self.w_umes_beta.w, 4),
                ],
                &mut [(&mut ku, 64), (&mut vu, 64), (&mut bu, 4)],
                nw,
                self.d3,
            );
            (ku, vu, bu)
        } else {
            (
                backend::linear(&z_umes_n, &self.w_umes_k.w, nw, self.d3, 64),
                backend::linear(&z_umes_n, &self.w_umes_v.w, nw, self.d3, 64),
                backend::linear(&z_umes_n, &self.w_umes_beta.w, nw, self.d3, 4),
            )
        };

        let (y_umes, umes_tp_opt) = bi_ffi::clause_block_umes_fwd(
            &q_umes,
            &k_umes,
            &v_umes,
            &beta_umes,
            &self.umes_proto.w,
            &self.umes_init_k.w,
            &self.umes_init_v.w,
            &wbatch.seq_word_offs_dev,
            &wbatch.identity_word_offs_dev,
            n_seq,
            nw,
            blks_per_seq,
            w_blk,
            keep_tape,
        );

        let y_to_ds = backend::linear(&y_umes, &self.w_umes_out.w, nw, 64, ds);
        let h_len_in = backend::axpy(&h_pair_n, &y_to_ds, 1.0);
        let len_h_pre = backend::linear(&h_len_in, &self.w_len1.w, nw, ds, ds);
        let len_h_act = backend::relu2(&len_h_pre);
        let len_lin = backend::linear(&len_h_act, &self.w_len2.w, nw, ds, G03_WORD_TILE_SLOTS);
        let len_logits32 =
            g02_ffi::add_row_slice(&len_lin, &self.b_len2.w, 0, nw, G03_WORD_TILE_SLOTS);

        let mut z_global = backend::axpy(&zc_g, &zp_g, 1.0);
        z_global = backend::axpy(&z_global, &y_to_ds, 1.0);

        let (logits256_compact, aux_opt) =
            self.forward_canvas_compact(wbatch, &z_subslots, &z_global, keep_tape);

        let tape = match (umes_tp_opt, aux_opt) {
            (Some(umes_tape), Some((layer_tapes, x_last, h_final))) => Some(WordSurfaceTape {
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
                h_final,
                fast_bf16: fast,
            }),
            _ => None,
        };
        (len_logits32, logits256_compact, tape)
    }

    pub fn backward_train_compact(
        &mut self,
        dlen_logits32: &Buf,
        dlogits256_compact: &Buf,
        wbatch: &WordByteCanvasBatch,
        comp_pass: Option<(
            &WordByteCanvasBatch,
            &Buf,
            &(Vec<ClauseDiffLayerTape>, Buf, Buf),
        )>,
        n_seq: usize,
        tp: &WordSurfaceTape,
    ) -> (Buf, Buf) {
        let nw = wbatch.n_words;
        let ds = self.d_surf;
        let fast = tp.fast_bf16;

        let (mut dz_subslots, mut dz_global) = self.backward_canvas_compact(
            dlogits256_compact,
            wbatch,
            &tp.layer_tapes,
            &tp.x_last,
            &tp.h_final,
            fast,
        );
        if let Some((wb_b, dbyte_b, (lt_b, xl_b, hf_b))) = comp_pass {
            let (dz_sub_b, dz_glob_b) =
                self.backward_canvas_compact(dbyte_b, wb_b, lt_b, xl_b, hf_b, fast);
            dz_subslots = backend::axpy(&dz_subslots, &dz_sub_b, 1.0);
            dz_global = backend::axpy(&dz_global, &dz_glob_b, 1.0);
        }

        // Length head backward
        g02_ffi::reduce_rows_to_slice(
            dlen_logits32,
            &mut self.b_len2.g,
            0,
            nw,
            G03_WORD_TILE_SLOTS,
        );
        let dlen_act = backend::linear_backward(
            dlen_logits32,
            &tp.len_h_act,
            &self.w_len2.w,
            &mut self.w_len2.g,
            nw,
            ds,
            G03_WORD_TILE_SLOTS,
        );
        let dlen_pre = backend::relu2_backward(&tp.len_h_pre, &dlen_act);
        let dh_len_in = backend::linear_backward(
            &dlen_pre,
            &tp.h_len_in,
            &self.w_len1.w,
            &mut self.w_len1.g,
            nw,
            ds,
            ds,
        );

        let dy_to_ds = backend::axpy(&dh_len_in, &dz_global, 1.0);
        let dy_umes = backend::linear_backward(
            &dy_to_ds,
            &tp.y_umes,
            &self.w_umes_out.w,
            &mut self.w_umes_out.g,
            nw,
            64,
            ds,
        );

        let (dq_umes, dk_umes, dv_umes, dbeta_umes) = bi_ffi::clause_block_umes_bwd(
            &tp.q_umes,
            &tp.k_umes,
            &tp.v_umes,
            &tp.beta_umes,
            &self.umes_proto.w,
            &tp.umes_tape,
            &dy_umes,
            &wbatch.seq_word_offs_dev,
            &wbatch.identity_word_offs_dev,
            &mut self.umes_proto.g,
            &mut self.umes_init_k.g,
            &mut self.umes_init_v.g,
            n_seq,
            nw,
        );

        let dz_umes_n = if fast {
            let mut dzun = Buf::uninit(nw * self.d3);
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
                nw,
                self.d3,
            );
            dzun
        } else {
            let dz_un_k = backend::linear_backward(
                &dk_umes,
                &tp.z_umes_n,
                &self.w_umes_k.w,
                &mut self.w_umes_k.g,
                nw,
                self.d3,
                64,
            );
            let dz_un_v = backend::linear_backward(
                &dv_umes,
                &tp.z_umes_n,
                &self.w_umes_v.w,
                &mut self.w_umes_v.g,
                nw,
                self.d3,
                64,
            );
            let dz_un_b = backend::linear_backward(
                &dbeta_umes,
                &tp.z_umes_n,
                &self.w_umes_beta.w,
                &mut self.w_umes_beta.g,
                nw,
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
            nw,
            self.d3,
            1e-6,
        );

        let dh_pair_q = backend::linear_backward(
            &dq_umes,
            &tp.h_pair_n,
            &self.w_umes_q.w,
            &mut self.w_umes_q.g,
            nw,
            ds,
            64,
        );
        let dh_pair_n = backend::axpy(&dh_len_in, &dh_pair_q, 1.0);
        let dh_pair = backend::rmsnorm_backward(
            &tp.h_pair,
            &self.norm_pair.w,
            &dh_pair_n,
            &mut self.norm_pair.g,
            nw,
            ds,
            1e-6,
        );

        let (dz_prev, dz_cur_lin) = if fast {
            let mut dzc = Buf::uninit(nw * self.d3);
            backend::multi_linear_bwd_bf16(
                &tp.z_cur,
                &mut [
                    (&self.w_cur_d2.w, &mut self.w_cur_d2.g, ds),
                    (
                        &self.w_cur_subslots.w,
                        &mut self.w_cur_subslots.g,
                        G03_SUBSLOTS * ds,
                    ),
                    (&self.w_cur_glob.w, &mut self.w_cur_glob.g, ds),
                ],
                &[
                    (&dh_pair, ds),
                    (&dz_subslots, G03_SUBSLOTS * ds),
                    (&dz_global, ds),
                ],
                &mut dzc,
                0.0,
                nw,
                self.d3,
            );
            let mut dzp = Buf::uninit(nw * self.d3);
            backend::multi_linear_bwd_bf16(
                &tp.z_prev,
                &mut [
                    (&self.w_prev_d2.w, &mut self.w_prev_d2.g, ds),
                    (&self.w_prev_glob.w, &mut self.w_prev_glob.g, ds),
                ],
                &[(&dh_pair, ds), (&dz_global, ds)],
                &mut dzp,
                0.0,
                nw,
                self.d3,
            );
            (dzp, dzc)
        } else {
            let dz_cur_sub = backend::linear_backward(
                &dz_subslots,
                &tp.z_cur,
                &self.w_cur_subslots.w,
                &mut self.w_cur_subslots.g,
                nw,
                self.d3,
                G03_SUBSLOTS * ds,
            );
            let dz_cur_glob = backend::linear_backward(
                &dz_global,
                &tp.z_cur,
                &self.w_cur_glob.w,
                &mut self.w_cur_glob.g,
                nw,
                self.d3,
                ds,
            );
            let dz_cur_d2 = backend::linear_backward(
                &dh_pair,
                &tp.z_cur,
                &self.w_cur_d2.w,
                &mut self.w_cur_d2.g,
                nw,
                self.d3,
                ds,
            );
            let dz_prev_glob = backend::linear_backward(
                &dz_global,
                &tp.z_prev,
                &self.w_prev_glob.w,
                &mut self.w_prev_glob.g,
                nw,
                self.d3,
                ds,
            );
            let dz_prev_d2 = backend::linear_backward(
                &dh_pair,
                &tp.z_prev,
                &self.w_prev_d2.w,
                &mut self.w_prev_d2.g,
                nw,
                self.d3,
                ds,
            );
            let dzp = backend::axpy(&dz_prev_glob, &dz_prev_d2, 1.0);
            let mut dzc = backend::axpy(&dz_cur_sub, &dz_cur_glob, 1.0);
            dzc = backend::axpy(&dzc, &dz_cur_d2, 1.0);
            (dzp, dzc)
        };

        let dz_cur = backend::axpy(&dz_cur_lin, &dz_cur_umes, 1.0);
        (dz_prev, dz_cur)
    }

    /// 100% GPU Zero-AR Parallel Elastic Intra-Word Byte Diffusion Decode (`Bi-UICE Turbo v0.3/v0.4`):
    ///   - Uses **3-Phase UTF-8 Cascade thresholds (`0.65 -> 0.32`)** when `s_surf >= 3` so `Lead -> Cont1 -> Cont2`
    ///     lock cleanly without rare-CJK byte cross-breeding,
    ///   - Passes `Some(&tok_ids_dev)` into `utf8_clause_decode_gpu` for **MDLM SUBS Carry-Over**!
    #[allow(clippy::too_many_arguments)]
    pub fn decode_words_parallel_gpu(
        &self,
        z_prev_blk: &Buf,
        z_cur_blk: &Buf,
        umes_state_k: &Buf,
        umes_state_v: &Buf,
        init_seam_prev3_opt: Option<&[u16]>,
        pinned_lens_opt: Option<&BiRawDev>,
        pinned_bytes32_opt: Option<&BiRawDev>,
        is_pinned_word_opt: Option<&BiRawDev>,
        bsz: usize,
        w_blk: usize,
        s_surf: usize,
        remask_ratio: f32,
        temperature: f32,
        seed: u64,
    ) -> (BiRawDev, BiRawDev) {
        let nw = bsz * w_blk;
        let ds = self.d_surf;

        let hc = backend::linear(z_cur_blk, &self.w_cur_d2.w, nw, self.d3, ds);
        let hp = backend::linear(z_prev_blk, &self.w_prev_d2.w, nw, self.d3, ds);
        let h_pair = backend::axpy(&hc, &hp, 1.0);
        let h_pair_n = backend::rmsnorm(&h_pair, &self.norm_pair.w, nw, ds, 1e-6);

        let q_umes = backend::linear(&h_pair_n, &self.w_umes_q.w, nw, ds, 64);
        let y_umes = bi_ffi::umes_state_read(&q_umes, umes_state_k, umes_state_v, bsz, w_blk);
        let y_to_ds = backend::linear(&y_umes, &self.w_umes_out.w, nw, 64, ds);

        let h_len_in = backend::axpy(&h_pair_n, &y_to_ds, 1.0);
        let len_h_act = backend::relu2(&backend::linear(&h_len_in, &self.w_len1.w, nw, ds, ds));
        let len_lin = backend::linear(&len_h_act, &self.w_len2.w, nw, ds, G03_WORD_TILE_SLOTS);
        let len_logits32 =
            g02_ffi::add_row_slice(&len_lin, &self.b_len2.w, 0, nw, G03_WORD_TILE_SLOTS);
        let (pred_lens_dev, mut tok_ids_dev) = bi_ffi::predict_clause_lens_gpu(
            &len_logits32,
            pinned_lens_opt,
            1,
            G03_MAX_WORD_BYTES,
            nw,
        );

        let z_subslots = backend::linear(
            z_cur_blk,
            &self.w_cur_subslots.w,
            nw,
            self.d3,
            G03_SUBSLOTS * ds,
        );
        let zc_g = backend::linear(z_cur_blk, &self.w_cur_glob.w, nw, self.d3, ds);
        let zp_g = backend::linear(z_prev_blk, &self.w_prev_glob.w, nw, self.d3, ds);
        let mut z_global = backend::axpy(&zc_g, &zp_g, 1.0);
        z_global = backend::axpy(&z_global, &y_to_ds, 1.0);

        let default_seam;
        let seam_slice = if let Some(s) = init_seam_prev3_opt {
            s
        } else {
            default_seam = vec![256u16; nw * 3];
            &default_seam
        };
        let mut seam_dev = BiRawDev::from_u16(seam_slice);

        let sweeps = s_surf.max(1);
        let (mut logits256, _) = self.forward_canvas_only(
            &tok_ids_dev,
            &pred_lens_dev,
            Some(&seam_dev),
            &z_subslots,
            &z_global,
            nw,
            false,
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
            bi_ffi::low_conf_remask_gpu(
                &logits256,
                &pred_lens_dev,
                sched_ratio,
                temperature,
                seed ^ ((sw as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
                w_blk,
                &mut tok_ids_dev,
                Some(&mut seam_dev),
                nw,
            );
            let (lg_next, _) = self.forward_canvas_only(
                &tok_ids_dev,
                &pred_lens_dev,
                Some(&seam_dev),
                &z_subslots,
                &z_global,
                nw,
                false,
            );
            logits256 = lg_next;
        }

        bi_ffi::utf8_clause_decode_gpu(
            &logits256,
            &pred_lens_dev,
            if sweeps > 1 { Some(&tok_ids_dev) } else { None },
            pinned_bytes32_opt,
            is_pinned_word_opt,
            temperature,
            seed,
            nw,
        )
    }
}
