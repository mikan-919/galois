//! Tier 2 — Word / Subword Syntactic Wing (`~4.2 B/step`, L2-SRAM Resident)
//! + Delayed (`m' <= M - 2`) O(1) 128-Slot `U-MES-KV` Exact Copy Bridge:
//!   - Left: Packs `1..=4` Tier-1 chars into lexical embeddings via `2L` Causal SWA + RoPE.
//!   - Bridge 2: 128-slot content-addressed Erase-Copy bank with `>= 2` macro-clause write delay.
//!   - Right: Autoregressive word-by-word causal decoder fusing Tier-3 Macro Plan `z_M`,
//!     strictly prior word `w_{prev}`, local SWA, and Delayed `U-MES-KV` readout.

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::blocks::{
    clone_buf, pad_ragged_sequences, shift_right_per_seq, shift_right_per_seq_bwd,
    unpad_ragged_sequences, LocalSwaBlock, LocalSwaTape,
};
use super::cutter::TreeBatch;
use super::ffi::{self, DelayedUmesTape, TreeBatchDev};
use super::spec::{G02Param, Galois02Spec, MAX_C_PER_WORD, MAX_W_PER_MACRO, UMES_TOTAL_DIM};

pub struct Tier2Wing {
    pub d1: usize,
    pub d2: usize,
    pub n_pre_right: usize,

    // Tier 2 Left
    pub w_word_pack: G02Param, // [d2, 4 * d1]
    pub norm_left: G02Param,   // [d2]
    pub left_blocks: Vec<LocalSwaBlock>,

    // Delayed O(1) 128-Slot U-MES-KV Copy Bridge (`4 heads x 32 slots x 16 hd`)
    pub norm_umes_w: G02Param, // [d2]
    pub w_umes_k: G02Param,    // [64, d2]
    pub w_umes_v: G02Param,    // [64, d2]
    pub w_umes_beta: G02Param, // [4, d2]
    pub umes_proto: G02Param,  // [4 * 32 * 16]
    pub umes_init_k: G02Param, // [4 * 32 * 16]
    pub umes_init_v: G02Param, // [4 * 32 * 16]
    pub norm_umes_q: G02Param, // [d2]
    pub w_umes_q: G02Param,    // [64, d2]
    pub w_umes_out: G02Param,  // [d2, 64]

    // Tier 2 Right (Autoregressive Word Decoder + Slot-Specific Char Unpacker)
    pub w_bos: G02Param,          // [d2]
    pub norm_prev_word: G02Param, // [d2] RMSNorm bounding local word skip
    pub w_prev_word: G02Param,    // [d2, d2]
    pub word_slot_emb: G02Param,  // [5, d2]
    pub right_blocks: Vec<LocalSwaBlock>,
    pub norm_to_t1: G02Param,    // [d2]
    pub w_to_t1: G02Param,       // [d1, d2]
    pub w_to_t1_slots: G02Param, // [MAX_C_PER_WORD * d1, d2] slot-specific char unpacker
}

pub struct Tier2LeftTape {
    pub w_packed: Buf,
    pub w_proj: Buf,
    pub w_max: usize,
    pub left_tapes: Vec<LocalSwaTape>,
    pub w_left: Buf,
}

pub struct Tier2RightTape {
    pub w_umes_n: Buf,
    pub k_write: Buf,
    pub v_write: Buf,
    pub beta_raw: Buf,
    pub w_prev: Buf,
    pub w_max: usize,
    pub pre_tapes: Vec<LocalSwaTape>,
    pub r_mid: Buf,
    pub r_qn: Buf,
    pub q_read: Buf,
    pub umes_tape: DelayedUmesTape,
    pub y_copy: Buf,
    pub post_tapes: Vec<LocalSwaTape>,
    pub r_out: Buf,
    pub r_norm: Buf,
}

pub struct Tier2RightSlottedTape {
    pub w_prev_raw: Buf,
    pub inner: Tier2RightTape,
}

impl Tier2Wing {
    pub fn new(spec: &Galois02Spec, rng: &mut Rng) -> Self {
        let d1 = spec.d1;
        let d2 = spec.d2;
        let std_d2 = 1.0 / (d2 as f32).sqrt();
        let std_pack = 1.0 / ((MAX_C_PER_WORD * d1) as f32).sqrt();
        let std_umes = 1.0 / (UMES_TOTAL_DIM as f32).sqrt();
        let dscale_l = 1.0 / ((2 * spec.n_t2_left.max(1)) as f32).sqrt();
        let dscale_r = 1.0 / ((2 * spec.n_t2_right.max(1)) as f32).sqrt();

        let win_left = spec.swa_t2.max(2);
        let mut left_blocks = Vec::with_capacity(spec.n_t2_left);
        for _ in 0..spec.n_t2_left {
            left_blocks.push(LocalSwaBlock::new(
                d2,
                spec.h2,
                spec.ffn2_left,
                win_left,
                spec.rope_base,
                dscale_l,
                rng,
            ));
        }
        let mut right_blocks = Vec::with_capacity(spec.n_t2_right);
        for _ in 0..spec.n_t2_right {
            right_blocks.push(LocalSwaBlock::new(
                d2,
                spec.h2,
                spec.ffn2_right,
                spec.swa_t2,
                spec.rope_base,
                dscale_r,
                rng,
            ));
        }
        let n_pre_right = (spec.n_t2_right / 2).max(1).min(spec.n_t2_right);

        Self {
            d1,
            d2,
            n_pre_right,
            w_word_pack: G02Param::matrix(d2, MAX_C_PER_WORD * d1, std_pack, rng),
            norm_left: G02Param::vector_fill(d2, 1.0),
            left_blocks,
            norm_umes_w: G02Param::vector_fill(d2, 1.0),
            w_umes_k: G02Param::matrix(UMES_TOTAL_DIM, d2, std_d2, rng),
            w_umes_v: G02Param::matrix(UMES_TOTAL_DIM, d2, std_d2, rng),
            w_umes_beta: G02Param::embed_or_head(4, d2, 0.25 * std_d2, rng),
            umes_proto: G02Param::vector_normal(4 * 32 * 16, 0.25, rng),
            umes_init_k: G02Param::vector_normal(4 * 32 * 16, 0.15, rng),
            umes_init_v: G02Param::vector_normal(4 * 32 * 16, 0.15, rng),
            norm_umes_q: G02Param::vector_fill(d2, 1.0),
            w_umes_q: G02Param::matrix(UMES_TOTAL_DIM, d2, std_d2, rng),
            w_umes_out: G02Param::matrix(d2, UMES_TOTAL_DIM, 0.5 * std_umes, rng),
            w_bos: G02Param::vector_normal(d2, std_d2, rng),
            norm_prev_word: G02Param::vector_fill(d2, 1.0),
            w_prev_word: G02Param::matrix(d2, d2, 0.35 * std_d2, rng),
            word_slot_emb: G02Param::embed_or_head(MAX_W_PER_MACRO, d2, 0.5 * std_d2, rng),
            right_blocks,
            norm_to_t1: G02Param::vector_fill(d2, 1.0),
            w_to_t1: G02Param::matrix(d1, d2, std_d2, rng),
            w_to_t1_slots: G02Param::matrix(MAX_C_PER_WORD * d1, d2, std_d2, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([&self.w_word_pack, &self.norm_left]);
        for blk in &self.left_blocks {
            blk.collect_params(out);
        }
        out.extend([
            &self.norm_umes_w,
            &self.w_umes_k,
            &self.w_umes_v,
            &self.w_umes_beta,
            &self.umes_proto,
            &self.umes_init_k,
            &self.umes_init_v,
            &self.norm_umes_q,
            &self.w_umes_q,
            &self.w_umes_out,
            &self.w_bos,
            &self.norm_prev_word,
            &self.w_prev_word,
            &self.word_slot_emb,
        ]);
        for blk in &self.right_blocks {
            blk.collect_params(out);
        }
        out.extend([&self.norm_to_t1, &self.w_to_t1, &self.w_to_t1_slots]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([&mut self.w_word_pack, &mut self.norm_left]);
        for blk in &mut self.left_blocks {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.norm_umes_w,
            &mut self.w_umes_k,
            &mut self.w_umes_v,
            &mut self.w_umes_beta,
            &mut self.umes_proto,
            &mut self.umes_init_k,
            &mut self.umes_init_v,
            &mut self.norm_umes_q,
            &mut self.w_umes_q,
            &mut self.w_umes_out,
            &mut self.w_bos,
            &mut self.norm_prev_word,
            &mut self.w_prev_word,
            &mut self.word_slot_emb,
        ]);
        for blk in &mut self.right_blocks {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.norm_to_t1,
            &mut self.w_to_t1,
            &mut self.w_to_t1_slots,
        ]);
    }

    pub fn forward_left(
        &self,
        c_left: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        keep_tape: bool,
    ) -> (Buf, Option<Tier2LeftTape>) {
        let d1 = self.d1;
        let d2 = self.d2;
        let w_packed = ffi::slot_pack_fwd(
            c_left,
            &tdev.char_to_word,
            &tdev.char_slot,
            tb.total_chars,
            tb.total_words,
            MAX_C_PER_WORD,
            d1,
        );
        let w_proj = backend::linear(
            &w_packed,
            &self.w_word_pack.w,
            tb.total_words,
            MAX_C_PER_WORD * d1,
            d2,
        );
        let w_norm = backend::rmsnorm(&w_proj, &self.norm_left.w, tb.total_words, d2, 1e-6);

        let (mut h_pad, w_max) = pad_ragged_sequences(&w_norm, &tb.seq_word_offs, d2);
        let mut left_tapes = if keep_tape {
            Vec::with_capacity(self.left_blocks.len())
        } else {
            Vec::new()
        };
        for blk in &self.left_blocks {
            let (next_h, tp) = blk.forward(&h_pad, tb.batch_size, w_max, keep_tape);
            h_pad = next_h;
            if let Some(t) = tp {
                left_tapes.push(t);
            }
        }
        let w_left = unpad_ragged_sequences(&h_pad, &tb.seq_word_offs, w_max, d2);

        let tape = if keep_tape {
            Some(Tier2LeftTape {
                w_packed,
                w_proj,
                w_max,
                left_tapes,
                w_left: clone_buf(&w_left),
            })
        } else {
            None
        };
        (w_left, tape)
    }

    pub fn forward_right(
        &self,
        w_left: &Buf,
        z_macro_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        keep_tape: bool,
    ) -> (Buf, Option<Tier2RightTape>) {
        let d2 = self.d2;
        let nw = tb.total_words;

        // Delayed U-MES-KV Write Projections (committed strictly for m' <= M - 2 inside kernel)
        let w_umes_n = backend::rmsnorm(w_left, &self.norm_umes_w.w, nw, d2, 1e-6);
        let k_write = backend::linear(&w_umes_n, &self.w_umes_k.w, nw, d2, UMES_TOTAL_DIM);
        let v_write = backend::linear(&w_umes_n, &self.w_umes_v.w, nw, d2, UMES_TOTAL_DIM);
        let beta_raw = backend::linear(&w_umes_n, &self.w_umes_beta.w, nw, d2, 4);

        // Autoregressive Causal Word Conditioning (`w' = w - 1 < w` + Tier-3 Plan `z_M`)
        let w_prev = shift_right_per_seq(w_left, &self.w_bos.w, &tb.seq_word_offs, d2);
        let w_prev_proj = backend::linear(&w_prev, &self.w_prev_word.w, nw, d2, d2);
        let r_in_flat = ffi::parent_bcast_add_fwd(
            z_macro_d2,
            &self.word_slot_emb.w,
            &w_prev_proj,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            MAX_W_PER_MACRO,
            d2,
        );

        let (mut r_pad, w_max) = pad_ragged_sequences(&r_in_flat, &tb.seq_word_offs, d2);
        let mut pre_tapes = if keep_tape {
            Vec::with_capacity(self.n_pre_right)
        } else {
            Vec::new()
        };
        for blk in &self.right_blocks[..self.n_pre_right] {
            let (next_r, tp) = blk.forward(&r_pad, tb.batch_size, w_max, keep_tape);
            r_pad = next_r;
            if let Some(t) = tp {
                pre_tapes.push(t);
            }
        }
        let r_mid = unpad_ragged_sequences(&r_pad, &tb.seq_word_offs, w_max, d2);

        // Query Delayed O(1) 128-Slot U-MES-KV Bridge
        let r_qn = backend::rmsnorm(&r_mid, &self.norm_umes_q.w, nw, d2, 1e-6);
        let q_read = backend::linear(&r_qn, &self.w_umes_q.w, nw, d2, UMES_TOTAL_DIM);
        let (y_copy, umes_tape_opt, _fk, _fv) = ffi::delayed_umes_fwd(
            &q_read,
            &k_write,
            &v_write,
            &beta_raw,
            &self.umes_proto.w,
            &self.umes_init_k.w,
            &self.umes_init_v.w,
            false,
            tdev,
            tb.batch_size,
            nw,
            tb.total_macros,
            keep_tape,
        );
        let copy_proj = backend::linear(&y_copy, &self.w_umes_out.w, nw, UMES_TOTAL_DIM, d2);
        let r_fused = backend::axpy(&r_mid, &copy_proj, 1.0);

        let n_post = self.right_blocks.len() - self.n_pre_right;
        let mut post_tapes = if keep_tape {
            Vec::with_capacity(n_post)
        } else {
            Vec::new()
        };
        let r_out = if n_post > 0 {
            let (mut rp2, wm2) = pad_ragged_sequences(&r_fused, &tb.seq_word_offs, d2);
            debug_assert_eq!(wm2, w_max);
            for blk in &self.right_blocks[self.n_pre_right..] {
                let (next_r, tp) = blk.forward(&rp2, tb.batch_size, w_max, keep_tape);
                rp2 = next_r;
                if let Some(t) = tp {
                    post_tapes.push(t);
                }
            }
            unpad_ragged_sequences(&rp2, &tb.seq_word_offs, w_max, d2)
        } else {
            r_fused
        };

        let r_norm = backend::rmsnorm(&r_out, &self.norm_to_t1.w, nw, d2, 1e-6);
        let u_word_d1 = backend::linear(&r_norm, &self.w_to_t1.w, nw, d2, self.d1);

        let tape = if let Some(umes_tape) = umes_tape_opt {
            Some(Tier2RightTape {
                w_umes_n,
                k_write,
                v_write,
                beta_raw,
                w_prev,
                w_max,
                pre_tapes,
                r_mid,
                r_qn,
                q_read,
                umes_tape,
                y_copy,
                post_tapes,
                r_out,
                r_norm,
            })
        } else {
            None
        };
        (u_word_d1, tape)
    }

    /// Slot-specific 3-Tier forward right: accepts both macro context `z_macro_d2 [N_macros, d2]`
    /// and word-slot-unpacked target `z_word_slot_d2 [N_words, d2]`, and outputs both word-level
    /// `u_word_d1 [N_words, d1]` and char-slot-unpacked `u_char_slot_d1 [N_chars, d1]`.
    pub fn forward_right_slotted(
        &self,
        w_left: &Buf,
        z_macro_d2: &Buf,
        z_word_slot_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        keep_tape: bool,
    ) -> (Buf, Buf, Option<Tier2RightSlottedTape>) {
        let d2 = self.d2;
        let nw = tb.total_words;
        let nc = tb.total_chars;

        let w_umes_n = backend::rmsnorm(w_left, &self.norm_umes_w.w, nw, d2, 1e-6);
        let k_write = backend::linear(&w_umes_n, &self.w_umes_k.w, nw, d2, UMES_TOTAL_DIM);
        let v_write = backend::linear(&w_umes_n, &self.w_umes_v.w, nw, d2, UMES_TOTAL_DIM);
        let beta_raw = backend::linear(&w_umes_n, &self.w_umes_beta.w, nw, d2, 4);

        let w_prev_raw = shift_right_per_seq(w_left, &self.w_bos.w, &tb.seq_word_offs, d2);
        let w_prev = backend::rmsnorm(&w_prev_raw, &self.norm_prev_word.w, nw, d2, 1e-6);
        let w_prev_proj = backend::linear(&w_prev, &self.w_prev_word.w, nw, d2, d2);
        let w_plus_zslot = backend::axpy(&w_prev_proj, z_word_slot_d2, 1.0);

        let r_in_flat = ffi::parent_bcast_add_fwd(
            z_macro_d2,
            &self.word_slot_emb.w,
            &w_plus_zslot,
            &tdev.word_to_macro,
            &tdev.word_slot,
            nw,
            MAX_W_PER_MACRO,
            d2,
        );

        let (mut r_pad, w_max) = pad_ragged_sequences(&r_in_flat, &tb.seq_word_offs, d2);
        let mut pre_tapes = if keep_tape {
            Vec::with_capacity(self.n_pre_right)
        } else {
            Vec::new()
        };
        for blk in &self.right_blocks[..self.n_pre_right] {
            let (next_r, tp) = blk.forward(&r_pad, tb.batch_size, w_max, keep_tape);
            r_pad = next_r;
            if let Some(t) = tp {
                pre_tapes.push(t);
            }
        }
        let r_mid = unpad_ragged_sequences(&r_pad, &tb.seq_word_offs, w_max, d2);

        let r_qn = backend::rmsnorm(&r_mid, &self.norm_umes_q.w, nw, d2, 1e-6);
        let q_read = backend::linear(&r_qn, &self.w_umes_q.w, nw, d2, UMES_TOTAL_DIM);
        let (y_copy, umes_tape_opt, _fk, _fv) = ffi::delayed_umes_fwd(
            &q_read,
            &k_write,
            &v_write,
            &beta_raw,
            &self.umes_proto.w,
            &self.umes_init_k.w,
            &self.umes_init_v.w,
            false,
            tdev,
            tb.batch_size,
            nw,
            tb.total_macros,
            keep_tape,
        );
        let copy_proj = backend::linear(&y_copy, &self.w_umes_out.w, nw, UMES_TOTAL_DIM, d2);
        let r_fused = backend::axpy(&r_mid, &copy_proj, 1.0);

        let n_post = self.right_blocks.len() - self.n_pre_right;
        let mut post_tapes = if keep_tape {
            Vec::with_capacity(n_post)
        } else {
            Vec::new()
        };
        let r_out = if n_post > 0 {
            let (mut rp2, wm2) = pad_ragged_sequences(&r_fused, &tb.seq_word_offs, d2);
            debug_assert_eq!(wm2, w_max);
            for blk in &self.right_blocks[self.n_pre_right..] {
                let (next_r, tp) = blk.forward(&rp2, tb.batch_size, w_max, keep_tape);
                rp2 = next_r;
                if let Some(t) = tp {
                    post_tapes.push(t);
                }
            }
            unpad_ragged_sequences(&rp2, &tb.seq_word_offs, w_max, d2)
        } else {
            r_fused
        };

        let r_norm = backend::rmsnorm(&r_out, &self.norm_to_t1.w, nw, d2, 1e-6);
        let u_word_d1 = backend::linear(&r_norm, &self.w_to_t1.w, nw, d2, self.d1);
        let u_slots_flat = backend::linear(
            &r_norm,
            &self.w_to_t1_slots.w,
            nw,
            d2,
            MAX_C_PER_WORD * self.d1,
        );
        let u_char_slot_d1 = ffi::slot_pack_bwd(
            &u_slots_flat,
            &tdev.char_to_word,
            &tdev.char_slot,
            nc,
            MAX_C_PER_WORD,
            self.d1,
        );

        let tape = umes_tape_opt.map(|umes_tape| Tier2RightSlottedTape {
            w_prev_raw,
            inner: Tier2RightTape {
                w_umes_n,
                k_write,
                v_write,
                beta_raw,
                w_prev,
                w_max,
                pre_tapes,
                r_mid,
                r_qn,
                q_read,
                umes_tape,
                y_copy,
                post_tapes,
                r_out,
                r_norm,
            },
        });
        (u_word_d1, u_char_slot_d1, tape)
    }

    /// Returns `(dz_macro_d2 [N_macros, d2], dz_word_slot_d2 [N_words, d2], dw_left_from_right [N_words, d2])`.
    pub fn backward_right_slotted(
        &mut self,
        du_word_d1: &Buf,
        du_char_slot_d1: &Buf,
        w_left: &Buf,
        stp: &Tier2RightSlottedTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> (Buf, Buf, Buf) {
        let d2 = self.d2;
        let nw = tb.total_words;
        let nc = tb.total_chars;
        let tp = &stp.inner;

        let dr_norm_base = backend::linear_backward(
            du_word_d1,
            &tp.r_norm,
            &self.w_to_t1.w,
            &mut self.w_to_t1.g,
            nw,
            d2,
            self.d1,
        );
        let du_slots_flat = ffi::slot_pack_fwd(
            du_char_slot_d1,
            &tdev.char_to_word,
            &tdev.char_slot,
            nc,
            nw,
            MAX_C_PER_WORD,
            self.d1,
        );
        let dr_norm_slots = backend::linear_backward(
            &du_slots_flat,
            &tp.r_norm,
            &self.w_to_t1_slots.w,
            &mut self.w_to_t1_slots.g,
            nw,
            d2,
            MAX_C_PER_WORD * self.d1,
        );
        let dr_norm = backend::axpy(&dr_norm_base, &dr_norm_slots, 1.0);

        let dr_out = backend::rmsnorm_backward(
            &tp.r_out,
            &self.norm_to_t1.w,
            &dr_norm,
            &mut self.norm_to_t1.g,
            nw,
            d2,
            1e-6,
        );

        let dr_fused = if self.right_blocks.len() > self.n_pre_right {
            let (mut dr_pad, wm2) = pad_ragged_sequences(&dr_out, &tb.seq_word_offs, d2);
            debug_assert_eq!(wm2, tp.w_max);
            for (blk, blk_tp) in self.right_blocks[self.n_pre_right..]
                .iter_mut()
                .rev()
                .zip(tp.post_tapes.iter().rev())
            {
                dr_pad = blk.backward(&dr_pad, blk_tp);
            }
            unpad_ragged_sequences(&dr_pad, &tb.seq_word_offs, tp.w_max, d2)
        } else {
            dr_out
        };

        let dy_copy = backend::linear_backward(
            &dr_fused,
            &tp.y_copy,
            &self.w_umes_out.w,
            &mut self.w_umes_out.g,
            nw,
            UMES_TOTAL_DIM,
            d2,
        );
        let (dq_read, dk_write, dv_write, dbeta_raw) = ffi::delayed_umes_bwd(
            &tp.q_read,
            &tp.k_write,
            &tp.v_write,
            &tp.beta_raw,
            &self.umes_proto.w,
            &tp.umes_tape,
            &dy_copy,
            tdev,
            &mut self.umes_proto.g,
            &mut self.umes_init_k.g,
            &mut self.umes_init_v.g,
            tb.batch_size,
            nw,
        );
        let dr_qn = backend::linear_backward(
            &dq_read,
            &tp.r_qn,
            &self.w_umes_q.w,
            &mut self.w_umes_q.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dr_mid_q = backend::rmsnorm_backward(
            &tp.r_mid,
            &self.norm_umes_q.w,
            &dr_qn,
            &mut self.norm_umes_q.g,
            nw,
            d2,
            1e-6,
        );
        let dr_mid = backend::axpy(&dr_fused, &dr_mid_q, 1.0);

        let (mut dr_pad1, wm1) = pad_ragged_sequences(&dr_mid, &tb.seq_word_offs, d2);
        debug_assert_eq!(wm1, tp.w_max);
        for (blk, blk_tp) in self.right_blocks[..self.n_pre_right]
            .iter_mut()
            .rev()
            .zip(tp.pre_tapes.iter().rev())
        {
            dr_pad1 = blk.backward(&dr_pad1, blk_tp);
        }
        let dr_in_flat = unpad_ragged_sequences(&dr_pad1, &tb.seq_word_offs, tp.w_max, d2);

        let (dz_macro_d2, dw_plus_zslot) = ffi::parent_bcast_add_bwd(
            &dr_in_flat,
            &tdev.word_to_macro,
            &tdev.word_slot,
            &mut self.word_slot_emb.g,
            nw,
            tb.total_macros,
            MAX_W_PER_MACRO,
            d2,
        );
        let dw_prev = backend::linear_backward(
            &dw_plus_zslot,
            &tp.w_prev,
            &self.w_prev_word.w,
            &mut self.w_prev_word.g,
            nw,
            d2,
            d2,
        );
        let dw_prev_raw = backend::rmsnorm_backward(
            &stp.w_prev_raw,
            &self.norm_prev_word.w,
            &dw_prev,
            &mut self.norm_prev_word.g,
            nw,
            d2,
            1e-6,
        );
        let dw_left_prev =
            shift_right_per_seq_bwd(&dw_prev_raw, &mut self.w_bos.g, &tb.seq_word_offs, d2);

        let dw_uk = backend::linear_backward(
            &dk_write,
            &tp.w_umes_n,
            &self.w_umes_k.w,
            &mut self.w_umes_k.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dw_uv = backend::linear_backward(
            &dv_write,
            &tp.w_umes_n,
            &self.w_umes_v.w,
            &mut self.w_umes_v.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dw_ub = backend::linear_backward(
            &dbeta_raw,
            &tp.w_umes_n,
            &self.w_umes_beta.w,
            &mut self.w_umes_beta.g,
            nw,
            d2,
            4,
        );
        let mut dw_umes_n = backend::axpy(&dw_uk, &dw_uv, 1.0);
        dw_umes_n = backend::axpy(&dw_umes_n, &dw_ub, 1.0);
        let dw_left_umes = backend::rmsnorm_backward(
            w_left,
            &self.norm_umes_w.w,
            &dw_umes_n,
            &mut self.norm_umes_w.g,
            nw,
            d2,
            1e-6,
        );

        let dw_left_tot = backend::axpy(&dw_left_prev, &dw_left_umes, 1.0);
        (dz_macro_d2, dw_plus_zslot, dw_left_tot)
    }

    /// Returns `(dz_macro_d2 [N_macros, d2], dw_left_from_right [N_words, d2])`.
    pub fn backward_right(
        &mut self,
        du_word_d1: &Buf,
        w_left: &Buf,
        tp: &Tier2RightTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> (Buf, Buf) {
        let d2 = self.d2;
        let nw = tb.total_words;

        let dr_norm = backend::linear_backward(
            du_word_d1,
            &tp.r_norm,
            &self.w_to_t1.w,
            &mut self.w_to_t1.g,
            nw,
            d2,
            self.d1,
        );
        let dr_out = backend::rmsnorm_backward(
            &tp.r_out,
            &self.norm_to_t1.w,
            &dr_norm,
            &mut self.norm_to_t1.g,
            nw,
            d2,
            1e-6,
        );

        let dr_fused = if self.right_blocks.len() > self.n_pre_right {
            let (mut dr_pad, wm2) = pad_ragged_sequences(&dr_out, &tb.seq_word_offs, d2);
            debug_assert_eq!(wm2, tp.w_max);
            for (blk, blk_tp) in self.right_blocks[self.n_pre_right..]
                .iter_mut()
                .rev()
                .zip(tp.post_tapes.iter().rev())
            {
                dr_pad = blk.backward(&dr_pad, blk_tp);
            }
            unpad_ragged_sequences(&dr_pad, &tb.seq_word_offs, tp.w_max, d2)
        } else {
            dr_out
        };

        // Backward through Delayed O(1) 128-Slot U-MES-KV Bridge
        let dy_copy = backend::linear_backward(
            &dr_fused,
            &tp.y_copy,
            &self.w_umes_out.w,
            &mut self.w_umes_out.g,
            nw,
            UMES_TOTAL_DIM,
            d2,
        );
        let (dq_read, dk_write, dv_write, dbeta_raw) = ffi::delayed_umes_bwd(
            &tp.q_read,
            &tp.k_write,
            &tp.v_write,
            &tp.beta_raw,
            &self.umes_proto.w,
            &tp.umes_tape,
            &dy_copy,
            tdev,
            &mut self.umes_proto.g,
            &mut self.umes_init_k.g,
            &mut self.umes_init_v.g,
            tb.batch_size,
            nw,
        );
        let dr_qn = backend::linear_backward(
            &dq_read,
            &tp.r_qn,
            &self.w_umes_q.w,
            &mut self.w_umes_q.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dr_mid_q = backend::rmsnorm_backward(
            &tp.r_mid,
            &self.norm_umes_q.w,
            &dr_qn,
            &mut self.norm_umes_q.g,
            nw,
            d2,
            1e-6,
        );
        let dr_mid = backend::axpy(&dr_fused, &dr_mid_q, 1.0);

        // Backward through pre-bridge Right LocalSwaBlocks
        let (mut dr_pad1, wm1) = pad_ragged_sequences(&dr_mid, &tb.seq_word_offs, d2);
        debug_assert_eq!(wm1, tp.w_max);
        for (blk, blk_tp) in self.right_blocks[..self.n_pre_right]
            .iter_mut()
            .rev()
            .zip(tp.pre_tapes.iter().rev())
        {
            dr_pad1 = blk.backward(&dr_pad1, blk_tp);
        }
        let dr_in_flat = unpad_ragged_sequences(&dr_pad1, &tb.seq_word_offs, tp.w_max, d2);

        let (dz_macro_d2, dw_prev_proj) = ffi::parent_bcast_add_bwd(
            &dr_in_flat,
            &tdev.word_to_macro,
            &tdev.word_slot,
            &mut self.word_slot_emb.g,
            nw,
            tb.total_macros,
            MAX_W_PER_MACRO,
            d2,
        );
        let dw_prev = backend::linear_backward(
            &dw_prev_proj,
            &tp.w_prev,
            &self.w_prev_word.w,
            &mut self.w_prev_word.g,
            nw,
            d2,
            d2,
        );
        let dw_left_prev =
            shift_right_per_seq_bwd(&dw_prev, &mut self.w_bos.g, &tb.seq_word_offs, d2);

        // Backward through Delayed U-MES-KV Write Projections into w_left
        let dw_uk = backend::linear_backward(
            &dk_write,
            &tp.w_umes_n,
            &self.w_umes_k.w,
            &mut self.w_umes_k.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dw_uv = backend::linear_backward(
            &dv_write,
            &tp.w_umes_n,
            &self.w_umes_v.w,
            &mut self.w_umes_v.g,
            nw,
            d2,
            UMES_TOTAL_DIM,
        );
        let dw_ub = backend::linear_backward(
            &dbeta_raw,
            &tp.w_umes_n,
            &self.w_umes_beta.w,
            &mut self.w_umes_beta.g,
            nw,
            d2,
            4,
        );
        let mut dw_umes_n = backend::axpy(&dw_uk, &dw_uv, 1.0);
        dw_umes_n = backend::axpy(&dw_umes_n, &dw_ub, 1.0);
        let dw_left_umes = backend::rmsnorm_backward(
            w_left,
            &self.norm_umes_w.w,
            &dw_umes_n,
            &mut self.norm_umes_w.g,
            nw,
            d2,
            1e-6,
        );

        let dw_left_tot = backend::axpy(&dw_left_prev, &dw_left_umes, 1.0);
        (dz_macro_d2, dw_left_tot)
    }

    pub fn backward_left(
        &mut self,
        dw_left: &Buf,
        tp: &Tier2LeftTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        let d1 = self.d1;
        let d2 = self.d2;
        let (mut dh_pad, w_max) = pad_ragged_sequences(dw_left, &tb.seq_word_offs, d2);
        debug_assert_eq!(w_max, tp.w_max);
        for (blk, blk_tp) in self
            .left_blocks
            .iter_mut()
            .rev()
            .zip(tp.left_tapes.iter().rev())
        {
            dh_pad = blk.backward(&dh_pad, blk_tp);
        }
        let dw_norm = unpad_ragged_sequences(&dh_pad, &tb.seq_word_offs, tp.w_max, d2);
        let dw_proj = backend::rmsnorm_backward(
            &tp.w_proj,
            &self.norm_left.w,
            &dw_norm,
            &mut self.norm_left.g,
            tb.total_words,
            d2,
            1e-6,
        );
        let dw_packed = backend::linear_backward(
            &dw_proj,
            &tp.w_packed,
            &self.w_word_pack.w,
            &mut self.w_word_pack.g,
            tb.total_words,
            MAX_C_PER_WORD * d1,
            d2,
        );
        ffi::slot_pack_bwd(
            &dw_packed,
            &tdev.char_to_word,
            &tdev.char_slot,
            tb.total_chars,
            MAX_C_PER_WORD,
            d1,
        )
    }
}
