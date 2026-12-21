//! Plan-A 2-Tier Unified Byte Causal Wing (`1.0 B/step`, L2-SRAM Resident)
//! + Delayed (`m' <= M - 2`) O(1) 128-Slot `U-MES-KV` Exact Copy Bridge:
//!   - **Byte Left (`1.0 B/step`, width `d_byte = d2`)**:
//!     Embeds raw UTF-8 bytes, runs short-window Causal Byte SWA (`win = 8` B), and packs
//!     each self-synchronizing subword (`1..=9 B`, `~4.20 B/word`, `0%` phase drift) into `w_left`.
//!   - **Bridge (`Delayed O(1) 128-Slot U-MES-KV`)**:
//!     Commits completed subwords from earlier phrases (`m' <= M - 2`) into 128 content-addressed
//!     Erase-Copy slots so exact identifiers and Kanji compounds copy in O(1) without shortcutting.
//!   - **Byte Right (`1.0 B/step`, width `d_byte = d2`, `n_t2_right` = 2..4 Causal Byte SWA layers)**:
//!     Fuses slot-specific Trunk byte targets `z_byte_slot [N_bytes, d_byte]`, Trunk word plan +
//!     `U-MES-KV` copy `u_word_ctx [N_words, d_byte]`, and continuous causal 3-byte rolling prefix
//!     `[b[t-1], b[t-2], b[t-3]]`, then runs multi-layer **Byte-Level Causal Self-Attention + ReLU² FFN**
//!     (`win = 16` B) into the Full-Rank 256-Way (`16 x 16`) Nibble + RFC-3629 UTF-8 DFA Head!

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::blocks::{
    pad_ragged_sequences, shift_right_per_seq, shift_right_per_seq_bwd, unpad_ragged_sequences,
    LocalSwaBlock, LocalSwaTape,
};
use super::cutter::TreeBatch;
use super::ffi::{self, DelayedUmesTape, TreeBatchDev};
use super::spec::{
    engram_hd_for_dbyte, G02Param, Galois02Spec, ENGRAM_SLOTS, MAX_B_PER_WORD, UMES_TOTAL_DIM,
};

pub struct ByteWing {
    pub d_byte: usize,
    pub dfa_penalty: f32,

    // Byte Left Causal Encoder (`1.0 B/step` -> `~4.20 B/word`)
    pub byte_emb: G02Param, // [256, d_byte]
    pub left_blocks: Vec<LocalSwaBlock>,
    pub w_word_pack: G02Param,    // [d_byte, MAX_B_PER_WORD * d_byte]
    pub norm_word_left: G02Param, // [d_byte]

    // Delayed O(1) 128-Slot U-MES-KV Copy Bridge (`4 heads x 32 slots x 16 hd`)
    pub norm_umes_w: G02Param, // [d_byte]
    pub w_umes_k: G02Param,    // [64, d_byte]
    pub w_umes_v: G02Param,    // [64, d_byte]
    pub w_umes_beta: G02Param, // [4, d_byte]
    pub umes_proto: G02Param,  // [4 * 32 * 16]
    pub umes_init_k: G02Param, // [4 * 32 * 16]
    pub umes_init_v: G02Param, // [4 * 32 * 16]

    // Word-Transition & U-MES-KV Readout
    pub w_bos: G02Param,          // [d_byte]
    pub norm_prev_word: G02Param, // [d_byte]
    pub w_prev_word: G02Param,    // [d_byte, d_byte]
    pub norm_umes_q: G02Param,    // [d_byte]
    pub w_umes_q: G02Param,       // [64, d_byte]
    pub w_umes_out: G02Param,     // [d_byte, 64]

    // Multi-Layer Byte-Level Causal SWA Right Decoder (`1.0 B/step`) + 4-Order Engram + Full-Rank 256-Way Head
    pub byte_bos: G02Param, // [d_byte] causal 1-byte shift BOS for x_byte_left residual
    pub prefix_emb0: G02Param, // [257, d_byte] (`b[t-1]`, 256 = BOS)
    pub prefix_emb1: G02Param, // [257, d_byte] (`b[t-2]`, 256 = BOS)
    pub prefix_emb2: G02Param, // [257, d_byte] (`b[t-3]`, 256 = BOS)
    pub engram0: G02Param,  // [4096, hd_eng] (`N = 2` causal byte bigram)
    pub engram1: G02Param,  // [4096, hd_eng] (`N = 3` 1-char UTF-8 trigram)
    pub engram2: G02Param,  // [4096, hd_eng] (`N = 4` char + next lead byte)
    pub engram3: G02Param,  // [4096, hd_eng] (`N = 6` 2-Kanji compound / particle pair)
    pub w_engram_proj: G02Param, // [d_byte, 4 * hd_eng] RC-Muon orthogonalized projection
    pub byte_word_slot_emb: G02Param, // [MAX_B_PER_WORD, d_byte]
    pub right_blocks: Vec<LocalSwaBlock>,
    pub norm_head: G02Param, // [d_byte]
    pub w_hi: G02Param,      // [16, d_byte]
    pub w_lo: G02Param,      // [256, d_byte] (`[16 hi, 16 lo, d_byte]`)
}

pub struct ByteLeftTape {
    pub b_max: usize,
    pub left_tapes: Vec<LocalSwaTape>,
    pub w_packed: Buf,
    pub w_proj: Buf,
    pub w_left: Buf,
}

struct ByteDecAuxTape {
    w_umes_n: Buf,
    k_write: Buf,
    v_write: Buf,
    beta_raw: Buf,
    w_prev_raw: Buf,
    w_prev: Buf,
    q_src: Buf,
    q_n: Buf,
    q_read: Buf,
    umes_tape: DelayedUmesTape,
    y_copy: Buf,
    eng_cat: Buf,
    drop_seed: u64,
    p_local_drop: f32,
    use_engram: bool,
    b_max: usize,
    right_tapes: Vec<LocalSwaTape>,
    dec_out: Buf,
}

pub struct ByteRightTape {
    aux: ByteDecAuxTape,
    ds_byte: Buf,
}

impl ByteWing {
    pub fn new(spec: &Galois02Spec, rng: &mut Rng) -> Self {
        let db = spec.d2;
        let hb = spec.h2;
        let hd_eng = engram_hd_for_dbyte(db);
        let cat_eng = 4 * hd_eng;
        let std_db = 1.0 / (db as f32).sqrt();
        let std_eng = 1.0 / (cat_eng as f32).sqrt();
        let std_pack = 1.0 / ((MAX_B_PER_WORD * db) as f32).sqrt();
        let std_umes = 1.0 / (UMES_TOTAL_DIM as f32).sqrt();

        let n_bl = spec.n_t2_left.min(2).max(1);
        let n_br = spec.n_t2_right;
        let win_bl = 4usize; // Strict short anti-shortcut encoder window (<= 1 UTF-8 char)
        let win_br = 6usize; // Tight intra-word spelling window (~1.5 words) so cross-word load goes 100% to WordTrunk!
        let dscale_l = 1.0 / ((2 * n_bl) as f32).sqrt();
        let dscale_r = 1.0 / ((2 * n_br.max(1)) as f32).sqrt();

        let mut left_blocks = Vec::with_capacity(n_bl);
        for _ in 0..n_bl {
            left_blocks.push(LocalSwaBlock::new(
                db,
                hb,
                spec.ffn2_left,
                win_bl,
                spec.rope_base,
                dscale_l,
                rng,
            ));
        }

        let mut right_blocks = Vec::with_capacity(n_br);
        for _ in 0..n_br {
            right_blocks.push(LocalSwaBlock::new(
                db,
                hb,
                spec.ffn2_right,
                win_br,
                spec.rope_base,
                dscale_r,
                rng,
            ));
        }

        let mut w_hi = G02Param::embed_or_head(16, db, std_db, rng);
        w_hi.wd_mult = 0.5;
        let mut w_lo = G02Param::embed_or_head(256, db, std_db, rng);
        w_lo.wd_mult = 0.5;

        Self {
            d_byte: db,
            dfa_penalty: spec.dfa_penalty,
            byte_emb: G02Param::embed_or_head(256, db, std_db, rng),
            left_blocks,
            w_word_pack: G02Param::matrix(db, MAX_B_PER_WORD * db, std_pack, rng),
            norm_word_left: G02Param::vector_fill(db, 1.0),
            norm_umes_w: G02Param::vector_fill(db, 1.0),
            w_umes_k: G02Param::matrix(UMES_TOTAL_DIM, db, std_db, rng),
            w_umes_v: G02Param::matrix(UMES_TOTAL_DIM, db, std_db, rng),
            w_umes_beta: G02Param::embed_or_head(4, db, 0.25 * std_db, rng),
            umes_proto: G02Param::vector_normal(4 * 32 * 16, 0.25, rng),
            umes_init_k: G02Param::vector_normal(4 * 32 * 16, 0.15, rng),
            umes_init_v: G02Param::vector_normal(4 * 32 * 16, 0.15, rng),
            w_bos: G02Param::vector_normal(db, std_db, rng),
            norm_prev_word: G02Param::vector_fill(db, 1.0),
            w_prev_word: G02Param::matrix(db, db, 0.35 * std_db, rng),
            norm_umes_q: G02Param::vector_fill(db, 1.0),
            w_umes_q: G02Param::matrix(UMES_TOTAL_DIM, db, std_db, rng),
            w_umes_out: G02Param::matrix(db, UMES_TOTAL_DIM, 0.5 * std_umes, rng),
            byte_bos: G02Param::vector_normal(db, std_db, rng),
            prefix_emb0: G02Param::embed_or_head(257, db, 0.5 * std_db, rng),
            prefix_emb1: G02Param::embed_or_head(257, db, 0.5 * std_db, rng),
            prefix_emb2: G02Param::embed_or_head(257, db, 0.5 * std_db, rng),
            engram0: G02Param::embed_or_head(ENGRAM_SLOTS, hd_eng, 0.5 * std_db, rng),
            engram1: G02Param::embed_or_head(ENGRAM_SLOTS, hd_eng, 0.5 * std_db, rng),
            engram2: G02Param::embed_or_head(ENGRAM_SLOTS, hd_eng, 0.5 * std_db, rng),
            engram3: G02Param::embed_or_head(ENGRAM_SLOTS, hd_eng, 0.5 * std_db, rng),
            w_engram_proj: G02Param::matrix(db, cat_eng, 0.5 * std_eng, rng),
            byte_word_slot_emb: G02Param::embed_or_head(MAX_B_PER_WORD, db, 0.5 * std_db, rng),
            right_blocks,
            norm_head: G02Param::vector_fill(db, 1.0),
            w_hi,
            w_lo,
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.push(&self.byte_emb);
        for blk in &self.left_blocks {
            blk.collect_params(out);
        }
        out.extend([
            &self.w_word_pack,
            &self.norm_word_left,
            &self.norm_umes_w,
            &self.w_umes_k,
            &self.w_umes_v,
            &self.w_umes_beta,
            &self.umes_proto,
            &self.umes_init_k,
            &self.umes_init_v,
            &self.w_bos,
            &self.norm_prev_word,
            &self.w_prev_word,
            &self.norm_umes_q,
            &self.w_umes_q,
            &self.w_umes_out,
            &self.byte_bos,
            &self.prefix_emb0,
            &self.prefix_emb1,
            &self.prefix_emb2,
            &self.engram0,
            &self.engram1,
            &self.engram2,
            &self.engram3,
            &self.w_engram_proj,
            &self.byte_word_slot_emb,
        ]);
        for blk in &self.right_blocks {
            blk.collect_params(out);
        }
        out.extend([&self.norm_head, &self.w_hi, &self.w_lo]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.push(&mut self.byte_emb);
        for blk in &mut self.left_blocks {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.w_word_pack,
            &mut self.norm_word_left,
            &mut self.norm_umes_w,
            &mut self.w_umes_k,
            &mut self.w_umes_v,
            &mut self.w_umes_beta,
            &mut self.umes_proto,
            &mut self.umes_init_k,
            &mut self.umes_init_v,
            &mut self.w_bos,
            &mut self.norm_prev_word,
            &mut self.w_prev_word,
            &mut self.norm_umes_q,
            &mut self.w_umes_q,
            &mut self.w_umes_out,
            &mut self.byte_bos,
            &mut self.prefix_emb0,
            &mut self.prefix_emb1,
            &mut self.prefix_emb2,
            &mut self.engram0,
            &mut self.engram1,
            &mut self.engram2,
            &mut self.engram3,
            &mut self.w_engram_proj,
            &mut self.byte_word_slot_emb,
        ]);
        for blk in &mut self.right_blocks {
            blk.collect_params_mut(out);
        }
        out.extend([&mut self.norm_head, &mut self.w_hi, &mut self.w_lo]);
    }

    pub fn forward_left(
        &self,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        keep_tape: bool,
    ) -> (Buf, Buf, Option<ByteLeftTape>) {
        let db = self.d_byte;
        let nb = tb.total_bytes;
        let nw = tb.total_words;

        let x0 = ffi::embed_u8_fwd(&self.byte_emb.w, &tdev.targets_u8, nb, db);
        let (mut h_pad, b_max) = pad_ragged_sequences(&x0, &tb.seq_byte_offs, db);
        let mut left_tapes = if keep_tape {
            Vec::with_capacity(self.left_blocks.len())
        } else {
            Vec::new()
        };
        for blk in &self.left_blocks {
            let (next_h, tp) = blk.forward(&h_pad, tb.batch_size, b_max, keep_tape);
            h_pad = next_h;
            if let Some(t) = tp {
                left_tapes.push(t);
            }
        }
        let x_byte_left = unpad_ragged_sequences(&h_pad, &tb.seq_byte_offs, b_max, db);

        let w_packed = ffi::slot_pack_fwd(
            &x_byte_left,
            &tdev.byte_to_word,
            &tdev.byte_word_slot,
            nb,
            nw,
            MAX_B_PER_WORD,
            db,
        );
        let w_proj = backend::linear(&w_packed, &self.w_word_pack.w, nw, MAX_B_PER_WORD * db, db);
        let w_left = backend::rmsnorm(&w_proj, &self.norm_word_left.w, nw, db, 1e-6);

        let tape = if keep_tape {
            Some(ByteLeftTape {
                b_max,
                left_tapes,
                w_packed,
                w_proj,
                w_left: super::blocks::clone_buf(&w_left),
            })
        } else {
            None
        };
        (x_byte_left, w_left, tape)
    }

    pub fn backward_left(
        &mut self,
        dw_left: &Buf,
        dx_byte_left_skip: &Buf,
        tp: &ByteLeftTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) {
        let db = self.d_byte;
        let nb = tb.total_bytes;
        let nw = tb.total_words;

        let dw_proj = backend::rmsnorm_backward(
            &tp.w_proj,
            &self.norm_word_left.w,
            dw_left,
            &mut self.norm_word_left.g,
            nw,
            db,
            1e-6,
        );
        let dw_packed = if backend::is_fast_gemm() && nw > 0 && (db % 8 == 0) {
            let nw_cap = if nw >= 256 { (nw + 4095) & !4095 } else { nw };
            let mut dwp = Buf::uninit(nw_cap * MAX_B_PER_WORD * db);
            backend::multi_linear_bwd_bf16(
                &tp.w_packed,
                &mut [(&self.w_word_pack.w, &mut self.w_word_pack.g, db)],
                &[(&dw_proj, db)],
                &mut dwp,
                0.0,
                nw,
                MAX_B_PER_WORD * db,
            );
            dwp
        } else {
            backend::linear_backward(
                &dw_proj,
                &tp.w_packed,
                &self.w_word_pack.w,
                &mut self.w_word_pack.g,
                nw,
                MAX_B_PER_WORD * db,
                db,
            )
        };
        let dx_from_pack = ffi::slot_pack_bwd(
            &dw_packed,
            &tdev.byte_to_word,
            &tdev.byte_word_slot,
            nb,
            MAX_B_PER_WORD,
            db,
        );
        let dx_byte_left = backend::axpy(&dx_from_pack, dx_byte_left_skip, 1.0);

        let (mut dh_pad, b_max) = pad_ragged_sequences(&dx_byte_left, &tb.seq_byte_offs, db);
        debug_assert_eq!(b_max, tp.b_max);
        for (blk, blk_tp) in self
            .left_blocks
            .iter_mut()
            .rev()
            .zip(tp.left_tapes.iter().rev())
        {
            dh_pad = blk.backward(&dh_pad, blk_tp);
        }
        let dx0 = unpad_ragged_sequences(&dh_pad, &tb.seq_byte_offs, tp.b_max, db);
        ffi::embed_u8_bwd(&dx0, &tdev.targets_u8, &mut self.byte_emb.g, nb, db);
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_s_byte(
        &self,
        x_byte_left: &Buf,
        w_left: &Buf,
        z_word_d2: &Buf,
        z_byte_slot_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        drop_seed: u64,
        p_local_drop: f32,
        use_engram: bool,
        keep_tape: bool,
    ) -> (Buf, Option<ByteDecAuxTape>) {
        let db = self.d_byte;
        let hd_eng = engram_hd_for_dbyte(db);
        let cat_eng = 4 * hd_eng;
        let nb = tb.total_bytes;
        let nw = tb.total_words;

        // 1. Delayed O(1) 128-Slot U-MES-KV Write & Query (`m' <= M(W) - 2`, 0.00e0 leak)
        let w_umes_n = backend::rmsnorm(w_left, &self.norm_umes_w.w, nw, db, 1e-6);
        let (k_write, v_write, beta_raw) = if backend::is_fast_gemm() && nw > 0 && (db % 8 == 0) {
            let mut kw = Buf::uninit(nw * UMES_TOTAL_DIM);
            let mut vw = Buf::uninit(nw * UMES_TOTAL_DIM);
            let mut br = Buf::uninit(nw * 4);
            backend::multi_linear_fwd_bf16(
                &w_umes_n,
                &[
                    (&self.w_umes_k.w, UMES_TOTAL_DIM),
                    (&self.w_umes_v.w, UMES_TOTAL_DIM),
                    (&self.w_umes_beta.w, 4),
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
            let kw = backend::linear(&w_umes_n, &self.w_umes_k.w, nw, db, UMES_TOTAL_DIM);
            let vw = backend::linear(&w_umes_n, &self.w_umes_v.w, nw, db, UMES_TOTAL_DIM);
            let br = backend::linear(&w_umes_n, &self.w_umes_beta.w, nw, db, 4);
            (kw, vw, br)
        };

        let w_prev_raw = shift_right_per_seq(w_left, &self.w_bos.w, &tb.seq_word_offs, db);
        let w_prev = backend::rmsnorm(&w_prev_raw, &self.norm_prev_word.w, nw, db, 1e-6);
        let w_prev_proj = backend::linear(&w_prev, &self.w_prev_word.w, nw, db, db);

        let q_src = backend::axpy(z_word_d2, &w_prev_proj, 1.0);
        let q_n = backend::rmsnorm(&q_src, &self.norm_umes_q.w, nw, db, 1e-6);
        let q_read = backend::linear(&q_n, &self.w_umes_q.w, nw, db, UMES_TOTAL_DIM);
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
        let copy_proj = backend::linear(&y_copy, &self.w_umes_out.w, nw, UMES_TOTAL_DIM, db);
        let u_word_ctx = backend::axpy(&q_src, &copy_proj, 1.0);

        // 2. ICENet-style 1-byte shifted causal residual (`x_prev[t] = x_byte_left[t-1]`, win=4 B, 0.00e0 leak!)
        //    + 3-byte prefix + 4-Order Causal Engram (`N = 2, 3, 4, 6`)
        //    + Word-synchronized 25% Local-Byte Dropout (training only) so cross-word prediction goes 100% to WordTrunk!
        let x_prev = shift_right_per_seq(x_byte_left, &self.byte_bos.w, &tb.seq_byte_offs, db);
        let p_sum = ffi::prefix3_embed_fwd(
            &self.prefix_emb0.w,
            &self.prefix_emb1.w,
            &self.prefix_emb2.w,
            &tdev.byte_prev012_u16,
            nb,
            db,
        );
        let (eng_cat, local_unmasked) = if use_engram {
            let ec = ffi::engram4_embed_fwd(
                &self.engram0.w,
                &self.engram1.w,
                &self.engram2.w,
                &self.engram3.w,
                &tdev.targets_u8,
                &tdev.seq_byte_offs,
                tb.batch_size,
                nb,
                ENGRAM_SLOTS,
                hd_eng,
            );
            let eng_proj = backend::linear(&ec, &self.w_engram_proj.w, nb, cat_eng, db);
            let loc = backend::axpy(&backend::axpy(&x_prev, &p_sum, 1.0), &eng_proj, 1.0);
            (ec, loc)
        } else {
            (Buf::zeros(1), backend::axpy(&x_prev, &p_sum, 1.0))
        };
        let local_dropped = if drop_seed != 0 && p_local_drop > 0.0 {
            ffi::word_dropout_scale(
                &local_unmasked,
                &tdev.byte_to_word,
                drop_seed,
                p_local_drop,
                nb,
                db,
            )
        } else {
            local_unmasked
        };
        let b_local = backend::axpy(&local_dropped, z_byte_slot_d2, 1.0);
        let dec_in_flat = ffi::parent_bcast_add_fwd(
            &u_word_ctx,
            &self.byte_word_slot_emb.w,
            &b_local,
            &tdev.byte_to_word,
            &tdev.byte_word_slot,
            nb,
            MAX_B_PER_WORD,
            db,
        );

        let (mut r_pad, b_max) = pad_ragged_sequences(&dec_in_flat, &tb.seq_byte_offs, db);
        let mut right_tapes = if keep_tape {
            Vec::with_capacity(self.right_blocks.len())
        } else {
            Vec::new()
        };
        for blk in &self.right_blocks {
            let (next_r, tp) = blk.forward(&r_pad, tb.batch_size, b_max, keep_tape);
            r_pad = next_r;
            if let Some(t) = tp {
                right_tapes.push(t);
            }
        }
        let dec_out = unpad_ragged_sequences(&r_pad, &tb.seq_byte_offs, b_max, db);
        let s_byte = backend::rmsnorm(&dec_out, &self.norm_head.w, nb, db, 1e-6);

        let aux = if let Some(umes_tape) = umes_tape_opt {
            Some(ByteDecAuxTape {
                w_umes_n,
                k_write,
                v_write,
                beta_raw,
                w_prev_raw,
                w_prev,
                q_src,
                q_n,
                q_read,
                umes_tape,
                y_copy,
                eng_cat,
                drop_seed,
                p_local_drop,
                use_engram,
                b_max,
                right_tapes,
                dec_out,
            })
        } else {
            None
        };
        (s_byte, aux)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_right_loss_ex(
        &mut self,
        x_byte_left: &Buf,
        w_left: &Buf,
        z_word_d2: &Buf,
        z_byte_slot_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        drop_seed: u64,
        p_local_drop: f32,
        use_engram: bool,
        compute_grad: bool,
    ) -> (f64, Option<ByteRightTape>) {
        self.forward_right_loss_scaled(
            x_byte_left,
            w_left,
            z_word_d2,
            z_byte_slot_d2,
            tb,
            tdev,
            drop_seed,
            p_local_drop,
            use_engram,
            1.0,
            compute_grad,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_right_loss_scaled(
        &mut self,
        x_byte_left: &Buf,
        w_left: &Buf,
        z_word_d2: &Buf,
        z_byte_slot_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        drop_seed: u64,
        p_local_drop: f32,
        use_engram: bool,
        grad_mult: f32,
        compute_grad: bool,
    ) -> (f64, Option<ByteRightTape>) {
        let (s_byte, aux_opt) = self.compute_s_byte(
            x_byte_left,
            w_left,
            z_word_d2,
            z_byte_slot_d2,
            tb,
            tdev,
            drop_seed,
            p_local_drop,
            use_engram,
            compute_grad,
        );
        let inv_n = grad_mult / (tb.total_bytes.max(1) as f32);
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
            self.d_byte,
        );
        let bpb = total_nll / ((tb.total_bytes.max(1) as f64) * std::f64::consts::LN_2);
        let tape = if let (Some(aux), Some(ds_byte)) = (aux_opt, ds_opt) {
            Some(ByteRightTape { aux, ds_byte })
        } else {
            None
        };
        (bpb, tape)
    }

    pub fn forward_right_loss(
        &mut self,
        x_byte_left: &Buf,
        w_left: &Buf,
        z_word_d2: &Buf,
        z_byte_slot_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        compute_grad: bool,
    ) -> (f64, Option<ByteRightTape>) {
        self.forward_right_loss_ex(
            x_byte_left,
            w_left,
            z_word_d2,
            z_byte_slot_d2,
            tb,
            tdev,
            0,
            0.0,
            true,
            compute_grad,
        )
    }

    pub fn forward_right_logprobs256(
        &self,
        x_byte_left: &Buf,
        w_left: &Buf,
        z_word_d2: &Buf,
        z_byte_slot_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Buf {
        let (s_byte, _) = self.compute_s_byte(
            x_byte_left,
            w_left,
            z_word_d2,
            z_byte_slot_d2,
            tb,
            tdev,
            0,
            0.0,
            true,
            false,
        );
        ffi::nibble_dfa_logprobs256(
            &s_byte,
            &tdev.dfa_states_u8,
            &self.w_hi.w,
            &self.w_lo.w,
            self.dfa_penalty,
            tb.total_bytes,
            self.d_byte,
        )
    }

    /// Evaluates per-byte NLL on GPU and returns quantized `u8` (`round(nll * 24.0)`) for fast `Rho-1` reference scoring.
    pub fn forward_right_per_byte_nll_u8(
        &self,
        x_byte_left: &Buf,
        w_left: &Buf,
        z_word_d2: &Buf,
        z_byte_slot_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> Vec<u8> {
        let (s_byte, _) = self.compute_s_byte(
            x_byte_left,
            w_left,
            z_word_d2,
            z_byte_slot_d2,
            tb,
            tdev,
            0,
            0.0,
            true,
            false,
        );
        ffi::nibble_per_byte_nll_u8(
            &s_byte,
            &tdev.targets_u8,
            &tdev.dfa_states_u8,
            &self.w_hi.w,
            &self.w_lo.w,
            self.dfa_penalty,
            tb.total_bytes,
            self.d_byte,
        )
    }

    /// Zero-CPU-sync GPU Word-Coherent `Rho-1` Excess-Loss Nibble-DFA Cross-Entropy forward+backward.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_right_rho1_loss_gpu(
        &mut self,
        x_byte_left: &Buf,
        w_left: &Buf,
        z_word_d2: &Buf,
        z_byte_slot_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        d_ref_nll_u8: &ffi::G02RawDev,
        keep_frac: f32,
        w_floor: f32,
        drop_seed: u64,
        p_local_drop: f32,
        defer_nll_read: bool,
        compute_grad: bool,
    ) -> (f64, Option<ByteRightTape>) {
        let (s_byte, aux_opt) = self.compute_s_byte(
            x_byte_left,
            w_left,
            z_word_d2,
            z_byte_slot_d2,
            tb,
            tdev,
            drop_seed,
            p_local_drop,
            true,
            compute_grad,
        );
        let grads_opt = if compute_grad {
            Some((&mut self.w_hi.g, &mut self.w_lo.g))
        } else {
            None
        };
        let (total_nll, ds_opt, _) = ffi::nibble_dfa_rho1_ce_fwd_bwd(
            &s_byte,
            &tdev.targets_u8,
            &tdev.dfa_states_u8,
            &self.w_hi.w,
            &self.w_lo.w,
            d_ref_nll_u8,
            &tdev.seq_byte_offs,
            &tdev.seq_word_offs,
            &tdev.byte_to_word,
            self.dfa_penalty,
            keep_frac,
            w_floor,
            tb.batch_size,
            grads_opt,
            defer_nll_read,
            false,
            tb.total_bytes,
            self.d_byte,
        );
        let bpb = total_nll / ((tb.total_bytes.max(1) as f64) * std::f64::consts::LN_2);
        let tape = if let (Some(aux), Some(ds_byte)) = (aux_opt, ds_opt) {
            Some(ByteRightTape { aux, ds_byte })
        } else {
            None
        };
        (bpb, tape)
    }

    /// Evaluates exact per-byte NLL (in nats) and optionally computes custom per-byte weighted
    /// analytical gradients (`scale_fn(&nll_per_byte) -> Vec<f32>`) for response-masked SFT and DPO.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_right_custom_loss<F>(
        &mut self,
        x_byte_left: &Buf,
        w_left: &Buf,
        z_word_d2: &Buf,
        z_byte_slot_d2: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        drop_seed: u64,
        p_local_drop: f32,
        compute_grad: bool,
        scale_fn: F,
    ) -> (Vec<f64>, Option<ByteRightTape>)
    where
        F: FnOnce(&[f64]) -> Vec<f32>,
    {
        let db = self.d_byte;
        let nb = tb.total_bytes;
        let (s_byte, aux_opt) = self.compute_s_byte(
            x_byte_left,
            w_left,
            z_word_d2,
            z_byte_slot_d2,
            tb,
            tdev,
            drop_seed,
            p_local_drop,
            true,
            compute_grad,
        );
        let s_host = s_byte.to_vec();
        let whi = self.w_hi.w.to_vec();
        let wlo = self.w_lo.w.to_vec();
        let pen = self.dfa_penalty;

        let mut p_hi_all = vec![[0.0f32; 16]; nb];
        let mut p_lo_all = vec![[0.0f32; 16]; nb];
        let mut nll_bytes = vec![0.0f64; nb];

        for i in 0..nb {
            let s_row = &s_host[i * db..(i + 1) * db];
            let tgt = tb.flat_bytes[i];
            let st = tb.flat_dfa_states[i];
            let hi_t = ((tgt >> 4) & 15) as usize;
            let lo_t = (tgt & 15) as usize;

            let mut l_hi = [0.0f32; 16];
            let mut mx_hi = f32::NEG_INFINITY;
            for h in 0..16 {
                let wh = &whi[h * db..(h + 1) * db];
                let mut acc = 0.0f32;
                for d in 0..db {
                    acc += s_row[d] * wh[d];
                }
                let valid_h =
                    (0u8..16).any(|l| super::cutter::UTF8_DFA.is_valid(st, ((h as u8) << 4) | l));
                if pen > 0.0 && !valid_h {
                    acc -= pen;
                }
                l_hi[h] = acc;
                if acc > mx_hi {
                    mx_hi = acc;
                }
            }
            let mut sum_hi = 0.0f32;
            for h in 0..16 {
                p_hi_all[i][h] = (l_hi[h] - mx_hi).exp();
                sum_hi += p_hi_all[i][h];
            }
            let inv_hi = 1.0 / sum_hi.max(1e-20);
            for h in 0..16 {
                p_hi_all[i][h] *= inv_hi;
            }
            let nll_hi = -((l_hi[hi_t] - mx_hi - sum_hi.ln()) as f64);

            let any_lo_valid =
                (0u8..16).any(|l| super::cutter::UTF8_DFA.is_valid(st, ((hi_t as u8) << 4) | l));
            let mut l_lo = [0.0f32; 16];
            let mut mx_lo = f32::NEG_INFINITY;
            let lo_base = hi_t * 16;
            for l in 0..16 {
                let wl = &wlo[(lo_base + l) * db..(lo_base + l + 1) * db];
                let mut acc = 0.0f32;
                for d in 0..db {
                    acc += s_row[d] * wl[d];
                }
                let cand_b = ((hi_t as u8) << 4) | (l as u8);
                if pen > 0.0 && any_lo_valid && !super::cutter::UTF8_DFA.is_valid(st, cand_b) {
                    acc -= pen;
                }
                l_lo[l] = acc;
                if acc > mx_lo {
                    mx_lo = acc;
                }
            }
            let mut sum_lo = 0.0f32;
            for l in 0..16 {
                p_lo_all[i][l] = (l_lo[l] - mx_lo).exp();
                sum_lo += p_lo_all[i][l];
            }
            let inv_lo = 1.0 / sum_lo.max(1e-20);
            for l in 0..16 {
                p_lo_all[i][l] *= inv_lo;
            }
            let nll_lo = -((l_lo[lo_t] - mx_lo - sum_lo.ln()) as f64);
            nll_bytes[i] = nll_hi + nll_lo;
        }

        let scales = scale_fn(&nll_bytes);
        if !compute_grad {
            return (nll_bytes, None);
        }

        assert_eq!(scales.len(), nb, "scale_fn must return one weight per byte");
        let mut ds_host = vec![0.0f32; nb * db];
        let mut dwh_host = vec![0.0f32; 16 * db];
        let mut dwl_host = vec![0.0f32; 256 * db];

        for i in 0..nb {
            let sc = scales[i];
            if sc == 0.0 {
                continue;
            }
            let s_row = &s_host[i * db..(i + 1) * db];
            let ds_row = &mut ds_host[i * db..(i + 1) * db];
            let tgt = tb.flat_bytes[i];
            let hi_t = ((tgt >> 4) & 15) as usize;
            let lo_t = (tgt & 15) as usize;
            let lo_base = hi_t * 16;

            for h in 0..16 {
                let dl = sc * (p_hi_all[i][h] - if h == hi_t { 1.0 } else { 0.0 });
                let wh = &whi[h * db..(h + 1) * db];
                let dwh = &mut dwh_host[h * db..(h + 1) * db];
                for d in 0..db {
                    ds_row[d] += dl * wh[d];
                    dwh[d] += dl * s_row[d];
                }
            }
            for l in 0..16 {
                let dl = sc * (p_lo_all[i][l] - if l == lo_t { 1.0 } else { 0.0 });
                let idx_lo = lo_base + l;
                let wl = &wlo[idx_lo * db..(idx_lo + 1) * db];
                let dwl = &mut dwl_host[idx_lo * db..(idx_lo + 1) * db];
                for d in 0..db {
                    ds_row[d] += dl * wl[d];
                    dwl[d] += dl * s_row[d];
                }
            }
        }

        self.w_hi.g = backend::axpy(&self.w_hi.g, &Buf::from_slice(&dwh_host), 1.0);
        self.w_lo.g = backend::axpy(&self.w_lo.g, &Buf::from_slice(&dwl_host), 1.0);
        let ds_byte = Buf::from_slice(&ds_host);
        let tape = aux_opt.map(|aux| ByteRightTape { aux, ds_byte });
        (nll_bytes, tape)
    }

    /// Returns `(dz_word_d2 [nw, db], dz_byte_slot_d2 [nb, db], dw_left_from_right [nw, db], dx_byte_left_skip [nb, db])`.
    pub fn backward_right(
        &mut self,
        w_left: &Buf,
        tp: &ByteRightTape,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
    ) -> (Buf, Buf, Buf, Buf) {
        let db = self.d_byte;
        let nb = tb.total_bytes;
        let nw = tb.total_words;
        let a = &tp.aux;

        let ddec_out = backend::rmsnorm_backward(
            &a.dec_out,
            &self.norm_head.w,
            &tp.ds_byte,
            &mut self.norm_head.g,
            nb,
            db,
            1e-6,
        );
        let (mut dr_pad, b_max) = pad_ragged_sequences(&ddec_out, &tb.seq_byte_offs, db);
        debug_assert_eq!(b_max, a.b_max);
        for (blk, blk_tp) in self
            .right_blocks
            .iter_mut()
            .rev()
            .zip(a.right_tapes.iter().rev())
        {
            dr_pad = blk.backward(&dr_pad, blk_tp);
        }
        let ddec_in_flat = unpad_ragged_sequences(&dr_pad, &tb.seq_byte_offs, a.b_max, db);

        let (du_word_ctx, db_local) = ffi::parent_bcast_add_bwd(
            &ddec_in_flat,
            &tdev.byte_to_word,
            &tdev.byte_word_slot,
            &mut self.byte_word_slot_emb.g,
            nb,
            nw,
            MAX_B_PER_WORD,
            db,
        );
        let dlocal_unmasked = if a.drop_seed != 0 && a.p_local_drop > 0.0 {
            ffi::word_dropout_scale(
                &db_local,
                &tdev.byte_to_word,
                a.drop_seed,
                a.p_local_drop,
                nb,
                db,
            )
        } else {
            super::blocks::clone_buf(&db_local)
        };
        ffi::prefix3_embed_bwd(
            &dlocal_unmasked,
            &tdev.byte_prev012_u16,
            &mut self.prefix_emb0.g,
            &mut self.prefix_emb1.g,
            &mut self.prefix_emb2.g,
            nb,
            db,
        );
        if a.use_engram {
            let hd_eng = engram_hd_for_dbyte(db);
            let cat_eng = 4 * hd_eng;
            let deng_cat = backend::linear_backward(
                &dlocal_unmasked,
                &a.eng_cat,
                &self.w_engram_proj.w,
                &mut self.w_engram_proj.g,
                nb,
                cat_eng,
                db,
            );
            ffi::engram4_embed_bwd(
                &deng_cat,
                &tdev.targets_u8,
                &tdev.seq_byte_offs,
                &mut self.engram0.g,
                &mut self.engram1.g,
                &mut self.engram2.g,
                &mut self.engram3.g,
                tb.batch_size,
                nb,
                ENGRAM_SLOTS,
                hd_eng,
            );
        }
        let dx_byte_left_skip = shift_right_per_seq_bwd(
            &dlocal_unmasked,
            &mut self.byte_bos.g,
            &tb.seq_byte_offs,
            db,
        );
        let dz_byte_slot_d2 = db_local;

        // Backward through Delayed O(1) 128-Slot U-MES-KV Readout
        let dy_copy = backend::linear_backward(
            &du_word_ctx,
            &a.y_copy,
            &self.w_umes_out.w,
            &mut self.w_umes_out.g,
            nw,
            UMES_TOTAL_DIM,
            db,
        );
        let (dq_read, dk_write, dv_write, dbeta_raw) = ffi::delayed_umes_bwd(
            &a.q_read,
            &a.k_write,
            &a.v_write,
            &a.beta_raw,
            &self.umes_proto.w,
            &a.umes_tape,
            &dy_copy,
            tdev,
            &mut self.umes_proto.g,
            &mut self.umes_init_k.g,
            &mut self.umes_init_v.g,
            tb.batch_size,
            nw,
        );
        let dq_n = backend::linear_backward(
            &dq_read,
            &a.q_n,
            &self.w_umes_q.w,
            &mut self.w_umes_q.g,
            nw,
            db,
            UMES_TOTAL_DIM,
        );
        let dq_src_from_umes = backend::rmsnorm_backward(
            &a.q_src,
            &self.norm_umes_q.w,
            &dq_n,
            &mut self.norm_umes_q.g,
            nw,
            db,
            1e-6,
        );
        let dq_src = backend::axpy(&du_word_ctx, &dq_src_from_umes, 1.0);

        let dw_prev = backend::linear_backward(
            &dq_src,
            &a.w_prev,
            &self.w_prev_word.w,
            &mut self.w_prev_word.g,
            nw,
            db,
            db,
        );
        let dw_prev_raw = backend::rmsnorm_backward(
            &a.w_prev_raw,
            &self.norm_prev_word.w,
            &dw_prev,
            &mut self.norm_prev_word.g,
            nw,
            db,
            1e-6,
        );
        let dw_left_prev =
            shift_right_per_seq_bwd(&dw_prev_raw, &mut self.w_bos.g, &tb.seq_word_offs, db);

        let dw_umes_n = if backend::is_fast_gemm() && nw > 0 && (db % 8 == 0) {
            let mut dw_un = Buf::uninit(nw * db);
            backend::multi_linear_bwd_bf16(
                &a.w_umes_n,
                &mut [
                    (&self.w_umes_k.w, &mut self.w_umes_k.g, UMES_TOTAL_DIM),
                    (&self.w_umes_v.w, &mut self.w_umes_v.g, UMES_TOTAL_DIM),
                    (&self.w_umes_beta.w, &mut self.w_umes_beta.g, 4),
                ],
                &[
                    (&dk_write, UMES_TOTAL_DIM),
                    (&dv_write, UMES_TOTAL_DIM),
                    (&dbeta_raw, 4),
                ],
                &mut dw_un,
                0.0,
                nw,
                db,
            );
            dw_un
        } else {
            let dw_uk = backend::linear_backward(
                &dk_write,
                &a.w_umes_n,
                &self.w_umes_k.w,
                &mut self.w_umes_k.g,
                nw,
                db,
                UMES_TOTAL_DIM,
            );
            let dw_uv = backend::linear_backward(
                &dv_write,
                &a.w_umes_n,
                &self.w_umes_v.w,
                &mut self.w_umes_v.g,
                nw,
                db,
                UMES_TOTAL_DIM,
            );
            let dw_ub = backend::linear_backward(
                &dbeta_raw,
                &a.w_umes_n,
                &self.w_umes_beta.w,
                &mut self.w_umes_beta.g,
                nw,
                db,
                4,
            );
            backend::axpy(&backend::axpy(&dw_uk, &dw_uv, 1.0), &dw_ub, 1.0)
        };
        let dw_left_umes = backend::rmsnorm_backward(
            w_left,
            &self.norm_umes_w.w,
            &dw_umes_n,
            &mut self.norm_umes_w.g,
            nw,
            db,
            1e-6,
        );
        let dw_left_tot = backend::axpy(&dw_left_prev, &dw_left_umes, 1.0);

        (dq_src, dz_byte_slot_d2, dw_left_tot, dx_byte_left_skip)
    }
}
