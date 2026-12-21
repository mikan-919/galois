//! Tier 1 — UTF-8 Character Wing (`~1.7–2.8 B/step`, L2-SRAM Resident):
//!   - Left: Deterministic UTF-8 codepoint byte-slot packing (`1..=4 B`) + Local Causal SWA.
//!   - Bridge 1: Strict causal intra-subword character skip (`c' < c`).
//!   - Right: Conditioned on Tier-2 word state `u_{M,j}`, 3-byte intra-codepoint prefix,
//!     nonlinear `ReLU²` Byte-Slot FFN, and Full-Rank 256-Way (`16 hi x 16 lo`) Nibble Peeler
//!     + RFC-3629 UTF-8 DFA Mask (`0.00 BPB` boundary tax, zero rank bottleneck).

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::blocks::{
    clone_buf, pad_ragged_sequences, shift_right_per_seq, shift_right_per_seq_bwd,
    unpad_ragged_sequences, LocalSwaBlock, LocalSwaTape,
};
use super::cutter::TreeBatch;
use super::ffi::{self, TreeBatchDev};
use super::spec::{G02Param, Galois02Spec, MAX_B_PER_CHAR, MAX_C_PER_WORD};

pub struct Tier1Wing {
    pub d1: usize,
    pub byte_ffn_dim: usize,
    pub dfa_penalty: f32,

    // Tier 1 Left
    pub byte_emb: G02Param,    // [256, d1]
    pub w_char_pack: G02Param, // [d1, 4 * d1]
    pub norm_left: G02Param,   // [d1]
    pub left_blocks: Vec<LocalSwaBlock>,

    // Bridge 1 & Tier 1 Right
    pub c_bos: G02Param,          // [d1]
    pub norm_char_skip: G02Param, // [d1] RMSNorm bounding local char skip so it cannot drown Tier 2/3
    pub w_char_skip: G02Param,    // [d1, d1]
    pub char_slot_emb: G02Param,  // [4, d1]
    pub right_blocks: Vec<LocalSwaBlock>,

    // Nonlinear ReLU² Byte-Slot Conditioner + Full-Rank 256-Way (16x16) Nibble Peeler
    pub prefix_emb0: G02Param,   // [257, d1]
    pub prefix_emb1: G02Param,   // [257, d1]
    pub prefix_emb2: G02Param,   // [257, d1]
    pub byte_slot_emb: G02Param, // [4, d1]
    pub norm_byte: G02Param,     // [d1]
    pub w_byte_up: G02Param,     // [2 * d1, d1]
    pub w_byte_down: G02Param,   // [d1, 2 * d1]
    pub norm_head: G02Param,     // [d1]
    pub w_hi: G02Param,          // [16, d1]
    pub w_lo: G02Param,          // [256, d1] (`[16 hi, 16 lo, d1]`)
}

pub struct Tier1LeftTape {
    pub c_packed: Buf,
    pub c_proj: Buf,
    pub c_max: usize,
    pub left_tapes: Vec<LocalSwaTape>,
    pub c_left: Buf,
}

pub struct Tier1RightTape {
    pub c_prev: Buf,
    pub c_prev_n: Buf,
    pub c_max: usize,
    pub right_tapes: Vec<LocalSwaTape>,
    pub b_in: Buf,
    pub b_norm: Buf,
    pub b_up_pre: Buf,
    pub b_up_act: Buf,
    pub b_post: Buf,
    pub ds_byte: Buf,
}

struct ByteAuxTape {
    c_prev: Buf,
    c_prev_n: Buf,
    c_max: usize,
    right_tapes: Vec<LocalSwaTape>,
    b_in: Buf,
    b_norm: Buf,
    b_up_pre: Buf,
    b_up_act: Buf,
    b_post: Buf,
}

impl Tier1Wing {
    pub fn new(spec: &Galois02Spec, rng: &mut Rng) -> Self {
        let d1 = spec.d1;
        let byte_ffn_dim = 2 * d1;
        let std_d1 = 1.0 / (d1 as f32).sqrt();
        let std_bffn = 1.0 / (byte_ffn_dim as f32).sqrt();
        let std_pack = 1.0 / ((MAX_B_PER_CHAR * d1) as f32).sqrt();
        let dscale_l = 1.0 / ((2 * spec.n_t1_left.max(1)) as f32).sqrt();
        let dscale_r = 1.0 / ((2 * spec.n_t1_right.max(1)) as f32).sqrt();

        let win_left = spec.swa_t1.max(2);
        let mut left_blocks = Vec::with_capacity(spec.n_t1_left);
        for _ in 0..spec.n_t1_left {
            left_blocks.push(LocalSwaBlock::new(
                d1,
                spec.h1,
                spec.ffn1,
                win_left,
                spec.rope_base,
                dscale_l,
                rng,
            ));
        }
        let mut right_blocks = Vec::with_capacity(spec.n_t1_right);
        for _ in 0..spec.n_t1_right {
            right_blocks.push(LocalSwaBlock::new(
                d1,
                spec.h1,
                spec.ffn1,
                spec.swa_t1,
                spec.rope_base,
                dscale_r,
                rng,
            ));
        }

        Self {
            d1,
            byte_ffn_dim,
            dfa_penalty: spec.dfa_penalty,
            byte_emb: G02Param::embed_or_head(256, d1, std_d1, rng),
            w_char_pack: G02Param::matrix(d1, MAX_B_PER_CHAR * d1, std_pack, rng),
            norm_left: G02Param::vector_fill(d1, 1.0),
            left_blocks,
            c_bos: G02Param::vector_normal(d1, std_d1, rng),
            norm_char_skip: G02Param::vector_fill(d1, 1.0),
            w_char_skip: G02Param::matrix(d1, d1, 0.35 * std_d1, rng),
            char_slot_emb: G02Param::embed_or_head(MAX_C_PER_WORD, d1, 0.5 * std_d1, rng),
            right_blocks,
            prefix_emb0: G02Param::embed_or_head(257, d1, 0.5 * std_d1, rng),
            prefix_emb1: G02Param::embed_or_head(257, d1, 0.5 * std_d1, rng),
            prefix_emb2: G02Param::embed_or_head(257, d1, 0.5 * std_d1, rng),
            byte_slot_emb: G02Param::embed_or_head(MAX_B_PER_CHAR, d1, 0.5 * std_d1, rng),
            norm_byte: G02Param::vector_fill(d1, 1.0),
            w_byte_up: G02Param::matrix(byte_ffn_dim, d1, std_d1, rng),
            w_byte_down: G02Param::matrix(d1, byte_ffn_dim, 0.5 * std_bffn, rng),
            norm_head: G02Param::vector_fill(d1, 1.0),
            w_hi: G02Param::embed_or_head(16, d1, std_d1, rng),
            w_lo: G02Param::embed_or_head(256, d1, std_d1, rng),
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([&self.byte_emb, &self.w_char_pack, &self.norm_left]);
        for blk in &self.left_blocks {
            blk.collect_params(out);
        }
        out.extend([
            &self.c_bos,
            &self.norm_char_skip,
            &self.w_char_skip,
            &self.char_slot_emb,
        ]);
        for blk in &self.right_blocks {
            blk.collect_params(out);
        }
        out.extend([
            &self.prefix_emb0,
            &self.prefix_emb1,
            &self.prefix_emb2,
            &self.byte_slot_emb,
            &self.norm_byte,
            &self.w_byte_up,
            &self.w_byte_down,
            &self.norm_head,
            &self.w_hi,
            &self.w_lo,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([
            &mut self.byte_emb,
            &mut self.w_char_pack,
            &mut self.norm_left,
        ]);
        for blk in &mut self.left_blocks {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.c_bos,
            &mut self.norm_char_skip,
            &mut self.w_char_skip,
            &mut self.char_slot_emb,
        ]);
        for blk in &mut self.right_blocks {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.prefix_emb0,
            &mut self.prefix_emb1,
            &mut self.prefix_emb2,
            &mut self.byte_slot_emb,
            &mut self.norm_byte,
            &mut self.w_byte_up,
            &mut self.w_byte_down,
            &mut self.norm_head,
            &mut self.w_hi,
            &mut self.w_lo,
        ]);
    }

    pub fn forward_left(
        &self,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        keep_tape: bool,
    ) -> (Buf, Option<Tier1LeftTape>) {
        let d1 = self.d1;
        let x_byte = ffi::embed_u8_fwd(&self.byte_emb.w, &tdev.targets_u8, tb.total_bytes, d1);
        let c_packed = ffi::slot_pack_fwd(
            &x_byte,
            &tdev.byte_to_char,
            &tdev.byte_slot,
            tb.total_bytes,
            tb.total_chars,
            MAX_B_PER_CHAR,
            d1,
        );
        let c_proj = backend::linear(
            &c_packed,
            &self.w_char_pack.w,
            tb.total_chars,
            MAX_B_PER_CHAR * d1,
            d1,
        );
        let c_norm = backend::rmsnorm(&c_proj, &self.norm_left.w, tb.total_chars, d1, 1e-6);

        let (mut h_pad, c_max) = pad_ragged_sequences(&c_norm, &tb.seq_char_offs, d1);
        let mut left_tapes = if keep_tape {
            Vec::with_capacity(self.left_blocks.len())
        } else {
            Vec::new()
        };
        for blk in &self.left_blocks {
            let (next_h, tp) = blk.forward(&h_pad, tb.batch_size, c_max, keep_tape);
            h_pad = next_h;
            if let Some(t) = tp {
                left_tapes.push(t);
            }
        }
        let c_left = unpad_ragged_sequences(&h_pad, &tb.seq_char_offs, c_max, d1);

        let tape = if keep_tape {
            Some(Tier1LeftTape {
                c_packed,
                c_proj,
                c_max,
                left_tapes,
                c_left: clone_buf(&c_left),
            })
        } else {
            None
        };
        (c_left, tape)
    }

    fn compute_s_byte(
        &self,
        c_left: &Buf,
        u_word_d1: &Buf,
        u_char_slot_opt: Option<&Buf>,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        keep_tape: bool,
    ) -> (Buf, Option<ByteAuxTape>) {
        let d1 = self.d1;
        let nb = tb.total_bytes;
        let c_prev = shift_right_per_seq(c_left, &self.c_bos.w, &tb.seq_char_offs, d1);
        let c_prev_n = backend::rmsnorm(&c_prev, &self.norm_char_skip.w, tb.total_chars, d1, 1e-6);
        let c_skip = backend::linear(&c_prev_n, &self.w_char_skip.w, tb.total_chars, d1, d1);
        let c_base = if let Some(u_slot) = u_char_slot_opt {
            backend::axpy(&c_skip, u_slot, 1.0)
        } else {
            c_skip
        };

        let r_in_flat = ffi::parent_bcast_add_fwd(
            u_word_d1,
            &self.char_slot_emb.w,
            &c_base,
            &tdev.char_to_word,
            &tdev.char_slot,
            tb.total_chars,
            MAX_C_PER_WORD,
            d1,
        );

        let (mut r_pad, c_max) = pad_ragged_sequences(&r_in_flat, &tb.seq_char_offs, d1);
        let mut right_tapes = if keep_tape {
            Vec::with_capacity(self.right_blocks.len())
        } else {
            Vec::new()
        };
        for blk in &self.right_blocks {
            let (next_r, tp) = blk.forward(&r_pad, tb.batch_size, c_max, keep_tape);
            r_pad = next_r;
            if let Some(t) = tp {
                right_tapes.push(t);
            }
        }
        let h_char = unpad_ragged_sequences(&r_pad, &tb.seq_char_offs, c_max, d1);

        let p_sum = ffi::prefix3_embed_fwd(
            &self.prefix_emb0.w,
            &self.prefix_emb1.w,
            &self.prefix_emb2.w,
            &tdev.byte_prev012_u16,
            nb,
            d1,
        );

        let b_in = ffi::parent_bcast_add_fwd(
            &h_char,
            &self.byte_slot_emb.w,
            &p_sum,
            &tdev.byte_to_char,
            &tdev.byte_slot,
            nb,
            MAX_B_PER_CHAR,
            d1,
        );
        // Nonlinear ReLU² Byte-Slot MLP fuses `(h_char, byte_slot, prev_byte_0..2)`
        let b_norm = backend::rmsnorm(&b_in, &self.norm_byte.w, nb, d1, 1e-6);
        let b_up_pre = backend::linear(&b_norm, &self.w_byte_up.w, nb, d1, self.byte_ffn_dim);
        let b_up_act = backend::relu2(&b_up_pre);
        let b_down = backend::linear(&b_up_act, &self.w_byte_down.w, nb, self.byte_ffn_dim, d1);
        let b_post = backend::axpy(&b_in, &b_down, 1.0);
        let s_byte = backend::rmsnorm(&b_post, &self.norm_head.w, nb, d1, 1e-6);

        let aux = if keep_tape {
            Some(ByteAuxTape {
                c_prev,
                c_prev_n,
                c_max,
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

    pub fn forward_right_loss(
        &mut self,
        c_left: &Buf,
        u_word_d1: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        compute_grad: bool,
    ) -> (f64, Option<Tier1RightTape>) {
        self.forward_right_loss_slotted(c_left, u_word_d1, None, tb, tdev, compute_grad)
    }

    pub fn forward_right_loss_slotted(
        &mut self,
        c_left: &Buf,
        u_word_d1: &Buf,
        u_char_slot_opt: Option<&Buf>,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        compute_grad: bool,
    ) -> (f64, Option<Tier1RightTape>) {
        let (s_byte, aux) =
            self.compute_s_byte(c_left, u_word_d1, u_char_slot_opt, tb, tdev, compute_grad);
        let inv_n = 1.0f32 / (tb.total_bytes.max(1) as f32);
        let grads_opt = if compute_grad {
            Some((&mut self.w_hi.g, &mut self.w_lo.g))
        } else {
            None
        };
        let (total_nll, ds_opt) = ffi::nibble_dfa_ce_fwd_bwd(
            &s_byte,
            &tdev.targets_u8,
            &tdev.dfa_states_u8,
            &self.w_hi.w,
            &self.w_lo.w,
            self.dfa_penalty,
            inv_n,
            grads_opt,
            tb.total_bytes,
            self.d1,
        );
        let bpb = total_nll / ((tb.total_bytes.max(1) as f64) * std::f64::consts::LN_2);
        let tape = if let (Some(a), Some(ds_byte)) = (aux, ds_opt) {
            Some(Tier1RightTape {
                c_prev: a.c_prev,
                c_prev_n: a.c_prev_n,
                c_max: a.c_max,
                right_tapes: a.right_tapes,
                b_in: a.b_in,
                b_norm: a.b_norm,
                b_up_pre: a.b_up_pre,
                b_up_act: a.b_up_act,
                b_post: a.b_post,
                ds_byte,
            })
        } else {
            None
        };
        (bpb, tape)
    }

    pub fn forward_right_logprobs256(
        &self,
        c_left: &Buf,
        u_word_d1: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        self.forward_right_logprobs256_slotted(c_left, u_word_d1, None, tb, tdev)
    }

    pub fn forward_right_logprobs256_slotted(
        &self,
        c_left: &Buf,
        u_word_d1: &Buf,
        u_char_slot_opt: Option<&Buf>,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        let (s_byte, _) = self.compute_s_byte(c_left, u_word_d1, u_char_slot_opt, tb, tdev, false);
        ffi::nibble_dfa_logprobs256(
            &s_byte,
            &tdev.dfa_states_u8,
            &self.w_hi.w,
            &self.w_lo.w,
            self.dfa_penalty,
            tb.total_bytes,
            self.d1,
        )
    }

    pub fn backward_right(
        &mut self,
        tp: &Tier1RightTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> (Buf, Buf) {
        let (du_word_d1, _du_char_slot, dc_left) = self.backward_right_slotted(tp, tb, tdev);
        (du_word_d1, dc_left)
    }

    pub fn backward_right_slotted(
        &mut self,
        tp: &Tier1RightTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> (Buf, Buf, Buf) {
        let d1 = self.d1;
        let nb = tb.total_bytes;

        let db_post = backend::rmsnorm_backward(
            &tp.b_post,
            &self.norm_head.w,
            &tp.ds_byte,
            &mut self.norm_head.g,
            nb,
            d1,
            1e-6,
        );
        let db_up_act = backend::linear_backward(
            &db_post,
            &tp.b_up_act,
            &self.w_byte_down.w,
            &mut self.w_byte_down.g,
            nb,
            self.byte_ffn_dim,
            d1,
        );
        let db_up_pre = backend::relu2_backward(&tp.b_up_pre, &db_up_act);
        let db_norm = backend::linear_backward(
            &db_up_pre,
            &tp.b_norm,
            &self.w_byte_up.w,
            &mut self.w_byte_up.g,
            nb,
            d1,
            self.byte_ffn_dim,
        );
        let db_in_ffn = backend::rmsnorm_backward(
            &tp.b_in,
            &self.norm_byte.w,
            &db_norm,
            &mut self.norm_byte.g,
            nb,
            d1,
            1e-6,
        );
        let db_in = backend::axpy(&db_post, &db_in_ffn, 1.0);

        let (dh_char, dp_sum) = ffi::parent_bcast_add_bwd(
            &db_in,
            &tdev.byte_to_char,
            &tdev.byte_slot,
            &mut self.byte_slot_emb.g,
            nb,
            tb.total_chars,
            MAX_B_PER_CHAR,
            d1,
        );
        ffi::prefix3_embed_bwd(
            &dp_sum,
            &tdev.byte_prev012_u16,
            &mut self.prefix_emb0.g,
            &mut self.prefix_emb1.g,
            &mut self.prefix_emb2.g,
            nb,
            d1,
        );

        let (mut dr_pad, c_max) = pad_ragged_sequences(&dh_char, &tb.seq_char_offs, d1);
        debug_assert_eq!(c_max, tp.c_max);
        for (blk, blk_tp) in self
            .right_blocks
            .iter_mut()
            .rev()
            .zip(tp.right_tapes.iter().rev())
        {
            dr_pad = blk.backward(&dr_pad, blk_tp);
        }
        let dr_in_flat = unpad_ragged_sequences(&dr_pad, &tb.seq_char_offs, tp.c_max, d1);

        let (du_word_d1, dc_base) = ffi::parent_bcast_add_bwd(
            &dr_in_flat,
            &tdev.char_to_word,
            &tdev.char_slot,
            &mut self.char_slot_emb.g,
            tb.total_chars,
            tb.total_words,
            MAX_C_PER_WORD,
            d1,
        );
        let dc_prev_n = backend::linear_backward(
            &dc_base,
            &tp.c_prev_n,
            &self.w_char_skip.w,
            &mut self.w_char_skip.g,
            tb.total_chars,
            d1,
            d1,
        );
        let dc_prev = backend::rmsnorm_backward(
            &tp.c_prev,
            &self.norm_char_skip.w,
            &dc_prev_n,
            &mut self.norm_char_skip.g,
            tb.total_chars,
            d1,
            1e-6,
        );
        let dc_left_from_skip =
            shift_right_per_seq_bwd(&dc_prev, &mut self.c_bos.g, &tb.seq_char_offs, d1);
        (du_word_d1, dc_base, dc_left_from_skip)
    }

    pub fn backward_left(
        &mut self,
        dc_left: &Buf,
        tp: &Tier1LeftTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) {
        let d1 = self.d1;
        let (mut dh_pad, c_max) = pad_ragged_sequences(dc_left, &tb.seq_char_offs, d1);
        debug_assert_eq!(c_max, tp.c_max);
        for (blk, blk_tp) in self
            .left_blocks
            .iter_mut()
            .rev()
            .zip(tp.left_tapes.iter().rev())
        {
            dh_pad = blk.backward(&dh_pad, blk_tp);
        }
        let dc_norm = unpad_ragged_sequences(&dh_pad, &tb.seq_char_offs, tp.c_max, d1);
        let dc_proj = backend::rmsnorm_backward(
            &tp.c_proj,
            &self.norm_left.w,
            &dc_norm,
            &mut self.norm_left.g,
            tb.total_chars,
            d1,
            1e-6,
        );
        let dc_packed = backend::linear_backward(
            &dc_proj,
            &tp.c_packed,
            &self.w_char_pack.w,
            &mut self.w_char_pack.g,
            tb.total_chars,
            MAX_B_PER_CHAR * d1,
            d1,
        );
        let dx_byte = ffi::slot_pack_bwd(
            &dc_packed,
            &tdev.byte_to_char,
            &tdev.byte_slot,
            tb.total_bytes,
            MAX_B_PER_CHAR,
            d1,
        );
        ffi::embed_u8_bwd(
            &dx_byte,
            &tdev.targets_u8,
            &mut self.byte_emb.g,
            tb.total_bytes,
            d1,
        );
    }
}
