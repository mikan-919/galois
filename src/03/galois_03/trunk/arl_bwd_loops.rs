//! Mode A (`ARL`): Consuming (`O(1)`-depth checkpointed) and non-consuming ARL loop backward passes.

use super::*;

impl Galois03WordTrunk {
    /// Consuming (`O(1)`-depth activation memory) variant of `backward_arl_loops`:
    /// pops `core_ckpts` / `core_tapes` / `prelude_tapes` in reverse order and frees each block's
    /// activation buffers immediately after its backward step completes.
    pub fn backward_arl_loops_owned(
        &mut self,
        dy_at_loops: &[Option<Buf>],
        dz_prev_ext: &Buf,
        de_true_ext: &Buf,
        w_left: &Buf,
        mut tp: Galois03ArlLoopTape,
        tb: &TreeBatch,
    ) -> Buf {
        let db = self.d_byte;
        let d3 = self.d3;
        let nw = tb.total_words;
        let bsz = tb.batch_size;
        let w_max = tp.w_max;
        let n_pad = bsz * w_max;
        let n_core = self.core_blocks.len();
        let has_ckpts = !tp.core_ckpts.is_empty();

        let mut dh_pad = match tp.loop_tapes {
            ArlLoopTapes::Single(mut st_list) => {
                let r_active = st_list.len();
                let mut dz_carry = Buf::zeros(n_pad * d3);
                let mut dbank_carry: Option<Buf> = None;

                for r in (0..r_active).rev() {
                    if let Some(Some(ref dy_ext)) = dy_at_loops.get(r) {
                        dz_carry = backend::axpy(&dz_carry, dy_ext, 1.0);
                    }
                    let mut lt = st_list.pop().expect("single_tape");
                    let (dh_bypass, mut dh_core) = g02_ffi::gated_lerp_bwd(
                        &dz_carry,
                        &lt.z_prev,
                        &lt.z_core,
                        &self.alpha_loop.w,
                        &mut self.alpha_loop.g,
                        r,
                    );
                    drop(lt.z_prev);
                    drop(lt.z_core);

                    if has_ckpts {
                        let mut cur_ckpts = tp.core_ckpts.pop().expect("loop core_ckpts");
                        for ell in (0..n_core).rev() {
                            let ck = cur_ckpts.pop().expect("core_ckpt");
                            let prev_bank_ref = if ell > 0 {
                                cur_ckpts.last().map(|c| &c.bank_out)
                            } else {
                                tp.core_ckpts
                                    .iter()
                                    .rev()
                                    .find(|v| !v.is_empty())
                                    .and_then(|v| v.last())
                                    .map(|c| &c.bank_out)
                            };
                            let (_, _, _, st_opt) = Self::core_block_fwd_compacted_ex(
                                &self.core_blocks[ell],
                                &ck.x_in,
                                &self.loop_emb.w,
                                &self.beta_write.w,
                                &self.lambda_loop.w,
                                &self.router_bal_bias.w,
                                prev_bank_ref,
                                None,
                                Some((&tp.d_seq_word_offs, nw)),
                                Some(ck.bank_out),
                                bsz,
                                w_max,
                                r,
                                ell,
                                true,
                                false,
                                self.force_fp32,
                            );
                            drop(ck.x_in);
                            let st = st_opt.expect("recomputed CompactCoreStepTape");
                            let (dx_prev, dprev_bank) = Self::core_block_bwd_compacted_ragged(
                                &mut self.core_blocks[ell],
                                &dh_core,
                                dbank_carry.as_ref(),
                                prev_bank_ref,
                                None,
                                Some((&tp.d_seq_word_offs, nw)),
                                &self.beta_write.w,
                                &self.lambda_loop.w,
                                &mut self.beta_write.g,
                                &mut self.loop_emb.g,
                                &mut self.lambda_loop.g,
                                &st,
                                r,
                                bsz,
                                w_max,
                                self.force_fp32,
                            );
                            drop(st);
                            dh_core = dx_prev;
                            dbank_carry = dprev_bank;
                        }
                    } else {
                        for ell in (0..n_core).rev() {
                            let st = lt.core_tapes.pop().expect("core_tape");
                            let prev_bank_ref = if ell > 0 {
                                lt.core_tapes.last().map(|t| &t.bank_out)
                            } else {
                                st_list
                                    .last()
                                    .and_then(|plt| plt.core_tapes.last())
                                    .map(|t| &t.bank_out)
                            };
                            let (dx_prev, dprev_bank) = Self::core_block_bwd_compacted_ragged(
                                &mut self.core_blocks[ell],
                                &dh_core,
                                dbank_carry.as_ref(),
                                prev_bank_ref,
                                None,
                                Some((&tp.d_seq_word_offs, nw)),
                                &self.beta_write.w,
                                &self.lambda_loop.w,
                                &mut self.beta_write.g,
                                &mut self.loop_emb.g,
                                &mut self.lambda_loop.g,
                                &st,
                                r,
                                bsz,
                                w_max,
                                self.force_fp32,
                            );
                            drop(st);
                            dh_core = dx_prev;
                            dbank_carry = dprev_bank;
                        }
                    }
                    dz_carry = backend::axpy(&dh_core, &dh_bypass, 1.0);
                }
                dz_carry
            }

            ArlLoopTapes::Dual(mut dt_list) => {
                let r_active = dt_list.len();
                let mut dz_carry = Buf::zeros(n_pad * d3);
                let mut dy_carry = Buf::zeros(n_pad * d3);
                let mut dbank_carry: Option<Buf> = None;

                for r in (0..r_active).rev() {
                    if let Some(Some(ref dy_ext)) = dy_at_loops.get(r) {
                        dy_carry = backend::axpy(&dy_carry, dy_ext, 1.0);
                    }
                    let mut lt = dt_list.pop().expect("dual_tape");
                    let mut cur_ckpts = if has_ckpts {
                        tp.core_ckpts.pop().unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    if lt.skipped {
                        continue;
                    }

                    let (dy_prev, dp, dz_from_v) = arl_ffi::commit_bwd(
                        &dy_carry,
                        &lt.y_prev,
                        &lt.z_new,
                        &lt.p_buf,
                        &lt.surv_buf,
                        &lt.c_tilde,
                        &self.w_commit_p.w,
                        &self.w_commit_delta.w,
                        &mut self.w_commit_p.g,
                        &mut self.w_commit_delta.g,
                        &mut self.b_commit.g,
                        &tp.d_seq_word_offs,
                        r,
                        bsz,
                        w_max,
                        d3,
                    );
                    dy_carry = dy_prev;
                    drop(lt.y_prev);
                    drop(lt.z_new);
                    drop(lt.p_buf);
                    drop(lt.c_tilde);

                    let br_tp = lt.bridge_tape.take().expect("bridge_tape present");
                    let dz_from_adapter =
                        self.bridge_bwd(&dp, lt.act_idx_dev.as_ref(), &br_tp, n_pad);
                    drop(br_tp);
                    let mut dz_new_tot = backend::axpy(&dz_carry, &dz_from_v, 1.0);
                    dz_new_tot = backend::axpy(&dz_new_tot, &dz_from_adapter, 1.0);

                    let (dz_bypass, mut dh_core) = arl_ffi::z_update_bwd(
                        &dz_new_tot,
                        &dp,
                        &lt.z_prev,
                        &lt.z_core,
                        &lt.surv_buf,
                        &self.alpha_loop.w,
                        &mut self.alpha_loop.g,
                        r,
                        n_pad,
                        d3,
                    );
                    drop(lt.z_prev);
                    drop(lt.z_core);
                    drop(lt.surv_buf);

                    if has_ckpts {
                        for ell in (0..n_core).rev() {
                            let ck = cur_ckpts.pop().expect("core_ckpt");
                            let prev_bank_ref = if ell > 0 {
                                cur_ckpts.last().map(|c| &c.bank_out)
                            } else {
                                tp.core_ckpts
                                    .iter()
                                    .rev()
                                    .find(|v| !v.is_empty())
                                    .and_then(|v| v.last())
                                    .map(|c| &c.bank_out)
                            };
                            let (_, _, _, st_opt) = Self::core_block_fwd_compacted_ex(
                                &self.core_blocks[ell],
                                &ck.x_in,
                                &self.loop_emb.w,
                                &self.beta_write.w,
                                &self.lambda_loop.w,
                                &self.router_bal_bias.w,
                                prev_bank_ref,
                                None,
                                Some((&tp.d_seq_word_offs, nw)),
                                Some(ck.bank_out),
                                bsz,
                                w_max,
                                r,
                                ell,
                                true,
                                false,
                                self.force_fp32,
                            );
                            drop(ck.x_in);
                            let st = st_opt.expect("recomputed CompactCoreStepTape");
                            let (dx_prev, dprev_bank) = Self::core_block_bwd_compacted_ragged(
                                &mut self.core_blocks[ell],
                                &dh_core,
                                dbank_carry.as_ref(),
                                prev_bank_ref,
                                lt.act_idx_dev.as_ref(),
                                Some((&tp.d_seq_word_offs, nw)),
                                &self.beta_write.w,
                                &self.lambda_loop.w,
                                &mut self.beta_write.g,
                                &mut self.loop_emb.g,
                                &mut self.lambda_loop.g,
                                &st,
                                r,
                                bsz,
                                w_max,
                                self.force_fp32,
                            );
                            drop(st);
                            dh_core = dx_prev;
                            dbank_carry = dprev_bank;
                        }
                    } else {
                        for ell in (0..n_core).rev() {
                            let st = lt.core_tapes.pop().expect("core_tape");
                            let prev_bank_ref = if ell > 0 {
                                lt.core_tapes.last().map(|t| &t.bank_out)
                            } else {
                                dt_list
                                    .iter()
                                    .rev()
                                    .find(|prev_lt| {
                                        !prev_lt.skipped && !prev_lt.core_tapes.is_empty()
                                    })
                                    .and_then(|prev_lt| prev_lt.core_tapes.last())
                                    .map(|t| &t.bank_out)
                            };
                            let (dx_prev, dprev_bank) = Self::core_block_bwd_compacted_ragged(
                                &mut self.core_blocks[ell],
                                &dh_core,
                                dbank_carry.as_ref(),
                                prev_bank_ref,
                                lt.act_idx_dev.as_ref(),
                                Some((&tp.d_seq_word_offs, nw)),
                                &self.beta_write.w,
                                &self.lambda_loop.w,
                                &mut self.beta_write.g,
                                &mut self.loop_emb.g,
                                &mut self.lambda_loop.g,
                                &st,
                                r,
                                bsz,
                                w_max,
                                self.force_fp32,
                            );
                            drop(st);
                            dh_core = dx_prev;
                            dbank_carry = dprev_bank;
                        }
                    }
                    dz_carry = backend::axpy(&dh_core, &dz_bypass, 1.0);
                }

                backend::axpy(&dz_carry, &dy_carry, 1.0)
            }
        };

        for blk in self.prelude.iter_mut().rev() {
            let blk_tp = tp.prelude_tapes.pop().expect("prelude tape");
            dh_pad = blk.backward(&dh_pad, &blk_tp);
            drop(blk_tp);
        }

        let dz_prev_from_trunk = unpad_ragged_sequences(&dh_pad, &tb.seq_word_offs, w_max, d3);
        let dz_prev_tot = backend::axpy(&dz_prev_from_trunk, dz_prev_ext, 1.0);

        let mut dz_bos_sph = Buf::zeros(d3);
        let de_from_shift =
            shift_right_per_seq_bwd(&dz_prev_tot, &mut dz_bos_sph, &tb.seq_word_offs, d3);
        let dz_bos_raw =
            gopa_ffi::sphere2_norm_bwd(&self.z_bos_raw.w, &dz_bos_sph, self.n_blocks_q);
        self.z_bos_raw.g = backend::axpy(&self.z_bos_raw.g, &dz_bos_raw, 1.0);

        let de_true_tot = backend::axpy(&de_from_shift, de_true_ext, 1.0);
        let du_word_raw =
            gopa_ffi::sphere2_norm_bwd(&tp.u_word_raw, &de_true_tot, nw * self.n_blocks_q);
        backend::linear_backward(
            &du_word_raw,
            w_left,
            &self.w_word_in.w,
            &mut self.w_word_in.g,
            nw,
            db,
            d3,
        )
    }

    /// Backpropagates multi-horizon readout gradients `dy_at_loops[0..r_active]` plus external
    /// `(dz_prev_ext, de_true_ext)` through ARL Write-on-Ready loops + Prelude + Spherical Fiber Encoder -> `dw_left`.
    pub fn backward_arl_loops(
        &mut self,
        dy_at_loops: &[Option<Buf>],
        dz_prev_ext: &Buf,
        de_true_ext: &Buf,
        w_left: &Buf,
        tp: &Galois03ArlLoopTape,
        tb: &TreeBatch,
    ) -> Buf {
        let db = self.d_byte;
        let d3 = self.d3;
        let nw = tb.total_words;
        let bsz = tb.batch_size;
        let n_pad = bsz * tp.w_max;
        let n_core = self.core_blocks.len();

        let mut dh_pad = match &tp.loop_tapes {
            ArlLoopTapes::Single(st_list) => {
                let r_active = st_list.len();
                let mut dz_carry = Buf::zeros(n_pad * d3);
                let mut dbank_carry: Option<Buf> = None;

                for r in (0..r_active).rev() {
                    if let Some(Some(ref dy_ext)) = dy_at_loops.get(r) {
                        dz_carry = backend::axpy(&dz_carry, dy_ext, 1.0);
                    }
                    let lt = &st_list[r];
                    let (dh_bypass, mut dh_core) = g02_ffi::gated_lerp_bwd(
                        &dz_carry,
                        &lt.z_prev,
                        &lt.z_core,
                        &self.alpha_loop.w,
                        &mut self.alpha_loop.g,
                        r,
                    );
                    for ell in (0..n_core).rev() {
                        let prev_bank_ref = if ell > 0 {
                            Some(&lt.core_tapes[ell - 1].bank_out)
                        } else if r > 0 {
                            st_list[r - 1].core_tapes.last().map(|t| &t.bank_out)
                        } else {
                            None
                        };
                        let (dx_prev, dprev_bank) = Self::core_block_bwd_compacted(
                            &mut self.core_blocks[ell],
                            &dh_core,
                            dbank_carry.as_ref(),
                            prev_bank_ref,
                            None,
                            &self.beta_write.w,
                            &self.lambda_loop.w,
                            &mut self.beta_write.g,
                            &mut self.loop_emb.g,
                            &mut self.lambda_loop.g,
                            &lt.core_tapes[ell],
                            r,
                            bsz,
                            tp.w_max,
                            self.force_fp32,
                        );
                        dh_core = dx_prev;
                        dbank_carry = dprev_bank;
                    }
                    dz_carry = backend::axpy(&dh_core, &dh_bypass, 1.0);
                }
                dz_carry
            }

            ArlLoopTapes::Dual(dt_list) => {
                let r_active = dt_list.len();
                let mut dz_carry = Buf::zeros(n_pad * d3);
                let mut dy_carry = Buf::zeros(n_pad * d3);
                let mut dbank_carry: Option<Buf> = None;

                for r in (0..r_active).rev() {
                    if let Some(Some(ref dy_ext)) = dy_at_loops.get(r) {
                        dy_carry = backend::axpy(&dy_carry, dy_ext, 1.0);
                    }
                    let lt = &dt_list[r];
                    if lt.skipped {
                        continue;
                    }

                    let (dy_prev, dp, dz_from_v) = arl_ffi::commit_bwd(
                        &dy_carry,
                        &lt.y_prev,
                        &lt.z_new,
                        &lt.p_buf,
                        &lt.surv_buf,
                        &lt.c_tilde,
                        &self.w_commit_p.w,
                        &self.w_commit_delta.w,
                        &mut self.w_commit_p.g,
                        &mut self.w_commit_delta.g,
                        &mut self.b_commit.g,
                        &tp.d_seq_word_offs,
                        r,
                        bsz,
                        tp.w_max,
                        d3,
                    );
                    dy_carry = dy_prev;

                    let br_tp = lt.bridge_tape.as_ref().expect("bridge_tape present");
                    let dz_from_adapter =
                        self.bridge_bwd(&dp, lt.act_idx_dev.as_ref(), br_tp, n_pad);
                    let mut dz_new_tot = backend::axpy(&dz_carry, &dz_from_v, 1.0);
                    dz_new_tot = backend::axpy(&dz_new_tot, &dz_from_adapter, 1.0);

                    let (dz_bypass, mut dh_core) = arl_ffi::z_update_bwd(
                        &dz_new_tot,
                        &dp,
                        &lt.z_prev,
                        &lt.z_core,
                        &lt.surv_buf,
                        &self.alpha_loop.w,
                        &mut self.alpha_loop.g,
                        r,
                        n_pad,
                        d3,
                    );

                    for ell in (0..n_core).rev() {
                        let prev_bank_ref = if ell > 0 {
                            Some(&lt.core_tapes[ell - 1].bank_out)
                        } else {
                            dt_list[..r]
                                .iter()
                                .rev()
                                .find(|prev_lt| !prev_lt.skipped && !prev_lt.core_tapes.is_empty())
                                .and_then(|prev_lt| prev_lt.core_tapes.last())
                                .map(|t| &t.bank_out)
                        };
                        let (dx_prev, dprev_bank) = Self::core_block_bwd_compacted(
                            &mut self.core_blocks[ell],
                            &dh_core,
                            dbank_carry.as_ref(),
                            prev_bank_ref,
                            lt.act_idx_dev.as_ref(),
                            &self.beta_write.w,
                            &self.lambda_loop.w,
                            &mut self.beta_write.g,
                            &mut self.loop_emb.g,
                            &mut self.lambda_loop.g,
                            &lt.core_tapes[ell],
                            r,
                            bsz,
                            tp.w_max,
                            self.force_fp32,
                        );
                        dh_core = dx_prev;
                        dbank_carry = dprev_bank;
                    }
                    dz_carry = backend::axpy(&dh_core, &dz_bypass, 1.0);
                }

                // At r = 0, both z^(0)_prev and y^(0)_prev branched from h_prelude!
                backend::axpy(&dz_carry, &dy_carry, 1.0)
            }
        };

        for (blk, blk_tp) in self
            .prelude
            .iter_mut()
            .rev()
            .zip(tp.prelude_tapes.iter().rev())
        {
            dh_pad = blk.backward(&dh_pad, blk_tp);
        }

        let dz_prev_from_trunk = unpad_ragged_sequences(&dh_pad, &tb.seq_word_offs, tp.w_max, d3);
        let dz_prev_tot = backend::axpy(&dz_prev_from_trunk, dz_prev_ext, 1.0);

        let mut dz_bos_sph = Buf::zeros(d3);
        let de_from_shift =
            shift_right_per_seq_bwd(&dz_prev_tot, &mut dz_bos_sph, &tb.seq_word_offs, d3);
        let dz_bos_raw =
            gopa_ffi::sphere2_norm_bwd(&self.z_bos_raw.w, &dz_bos_sph, self.n_blocks_q);
        self.z_bos_raw.g = backend::axpy(&self.z_bos_raw.g, &dz_bos_raw, 1.0);

        let de_true_tot = backend::axpy(&de_from_shift, de_true_ext, 1.0);
        let du_word_raw =
            gopa_ffi::sphere2_norm_bwd(&tp.u_word_raw, &de_true_tot, nw * self.n_blocks_q);
        backend::linear_backward(
            &du_word_raw,
            w_left,
            &self.w_word_in.w,
            &mut self.w_word_in.g,
            nw,
            db,
            d3,
        )
    }
}
