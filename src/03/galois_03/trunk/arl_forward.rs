//! Mode A (`Causal + ARL`): Dual-state Write-on-Ready trajectory forward (`z^(r)` working thought vs `y^(r)` committed readout).

use super::*;

impl Galois03WordTrunk {
    /// Runs causal spherical fiber encoding + `Prelude` + `ARL` Dual-State Write-on-Ready Loop
    /// (`z^(r)` working thought vs `y^(r)` committed readout bus + Active-Row GPU FFN/Bridge Compaction),
    /// returning `(e_true, z_prev, y_pad_per_loop, w_max, Option<Galois03ArlLoopTape>, ArlTelemetry)`.
    pub fn forward_arl_trajectory(
        &self,
        w_left: &Buf,
        tb: &TreeBatch,
        tdev: &TreeBatchDev,
        policy: &ArlExecPolicy,
        keep_tape: bool,
        need_router_tape: bool,
        collect_telemetry: bool,
    ) -> (
        Buf,
        Buf,
        Vec<Buf>,
        usize,
        Option<Galois03ArlLoopTape>,
        ArlTelemetry,
    ) {
        let d3 = self.d3;
        let nw = tb.total_words;
        let bsz = tb.batch_size;

        let (e_true, u_word_raw) = self.encode_word_fibers(w_left, nw);
        let z_bos_sph = self.z_bos_spherical();
        let z_prev = shift_right_per_seq(&e_true, &z_bos_sph, &tb.seq_word_offs, d3);
        let (mut h_pad, w_max) = pad_ragged_words_g03(&z_prev, &tb.seq_word_offs, d3);
        let n_pad = bsz * w_max;
        let d_seq_word_offs = G02RawDev::from_i32(&tb.seq_word_offs);

        let mut prelude_tapes = if keep_tape {
            Vec::with_capacity(self.prelude.len())
        } else {
            Vec::new()
        };
        for blk in &self.prelude {
            let (nh, tp) = blk.forward(&h_pad, bsz, w_max, keep_tape);
            h_pad = nh;
            if let Some(t) = tp {
                prelude_tapes.push(t);
            }
        }

        let track_util = keep_tape || collect_telemetry;
        if track_util {
            g02_ffi::zero_expert_util();
        }
        let mut telem = ArlTelemetry::default();
        let n_core = self.core_blocks.len();

        match policy {
            ArlExecPolicy::SingleRegister { r_loops } => {
                let r_active = (*r_loops).clamp(1, MAX_LOOPS);
                let use_core_ckpt = keep_tape
                    && !self.force_fp32
                    && backend::is_fast_gemm()
                    && (n_pad * r_active * n_core * d3 > 8_000_000);
                let mut z_pad = h_pad;
                let mut y_pad_hist = Vec::with_capacity(r_active);
                let mut single_tapes = if keep_tape {
                    Vec::with_capacity(r_active)
                } else {
                    Vec::new()
                };
                let mut all_core_ckpts: Vec<Vec<G03CoreStepCkpt>> = if use_core_ckpt {
                    Vec::with_capacity(r_active)
                } else {
                    Vec::new()
                };
                let mut prev_bank: Option<Buf> = None;

                for r in 0..r_active {
                    let z_before = clone_buf(&z_pad);
                    let z0_host = if collect_telemetry {
                        Some(z_before.to_vec())
                    } else {
                        None
                    };
                    let mut core_tapes = if keep_tape && !use_core_ckpt {
                        Vec::with_capacity(n_core)
                    } else {
                        Vec::new()
                    };
                    let mut cur_ckpts: Vec<G03CoreStepCkpt> = if use_core_ckpt {
                        Vec::with_capacity(n_core)
                    } else {
                        Vec::new()
                    };

                    for (ell, blk) in self.core_blocks.iter().enumerate() {
                        if use_core_ckpt {
                            let prev_ref: Option<&Buf> = if ell > 0 {
                                cur_ckpts.last().map(|c| &c.bank_out)
                            } else {
                                all_core_ckpts
                                    .iter()
                                    .rev()
                                    .find(|v| !v.is_empty())
                                    .and_then(|v| v.last())
                                    .map(|c| &c.bank_out)
                            };
                            let x_step_in = clone_buf(&z_pad);
                            let (nh, bank_opt, probs4, _) = Self::core_block_fwd_compacted_ex(
                                blk,
                                &z_pad,
                                &self.loop_emb.w,
                                &self.beta_write.w,
                                &self.lambda_loop.w,
                                &self.router_bal_bias.w,
                                prev_ref,
                                None,
                                Some((&d_seq_word_offs, nw)),
                                None,
                                bsz,
                                w_max,
                                r,
                                ell,
                                false,
                                true,
                                self.force_fp32,
                            );
                            z_pad = nh;
                            if track_util {
                                g02_ffi::accum_expert_probs4(
                                    &probs4,
                                    &tdev.seq_word_offs,
                                    ell,
                                    bsz,
                                    w_max,
                                );
                            }
                            cur_ckpts.push(G03CoreStepCkpt {
                                x_in: x_step_in,
                                bank_out: bank_opt.expect("ckpt bank_out"),
                            });
                        } else {
                            let prev_ref: Option<&Buf> = if keep_tape {
                                if ell > 0 {
                                    core_tapes.last().map(|t: &CompactCoreStepTape| &t.bank_out)
                                } else {
                                    single_tapes
                                        .last()
                                        .and_then(|lt: &SingleLoopStepTape| lt.core_tapes.last())
                                        .map(|t| &t.bank_out)
                                }
                            } else {
                                prev_bank.as_ref()
                            };
                            let need_bank = (r + 1 < r_active) || (ell + 1 < n_core);
                            let (nh, bank_opt, probs4, tp) = Self::core_block_fwd_compacted_ex(
                                blk,
                                &z_pad,
                                &self.loop_emb.w,
                                &self.beta_write.w,
                                &self.lambda_loop.w,
                                &self.router_bal_bias.w,
                                prev_ref,
                                None,
                                Some((&d_seq_word_offs, nw)),
                                None,
                                bsz,
                                w_max,
                                r,
                                ell,
                                keep_tape,
                                need_bank,
                                self.force_fp32,
                            );
                            z_pad = nh;
                            if !keep_tape {
                                prev_bank = bank_opt;
                            }
                            if track_util {
                                g02_ffi::accum_expert_probs4(
                                    &probs4,
                                    &tdev.seq_word_offs,
                                    ell,
                                    bsz,
                                    w_max,
                                );
                            }
                            if let Some(t) = tp {
                                core_tapes.push(t);
                            }
                        }
                    }
                    if use_core_ckpt {
                        all_core_ckpts.push(cur_ckpts);
                    }

                    let z_core = z_pad;
                    z_pad = g02_ffi::gated_lerp_fwd(&z_before, &z_core, &self.alpha_loop.w, r);
                    y_pad_hist.push(clone_buf(&z_pad));

                    if let Some(h0) = z0_host {
                        let rel = compute_masked_rel_residual(
                            &h0,
                            &z_pad.to_vec(),
                            &tb.seq_word_offs,
                            w_max,
                            d3,
                        );
                        telem.z_rel_residuals.push(rel);
                        telem.y_rel_residuals.push(rel);
                        telem.z_y_divergence.push(0.0);
                    }
                    if keep_tape {
                        single_tapes.push(SingleLoopStepTape {
                            z_prev: z_before,
                            z_core,
                            core_tapes,
                        });
                    }
                }

                telem.r_executed = r_active;
                telem.mean_loops_per_word = r_active as f32;
                telem.active_ffn_frac = 1.0;
                telem.depth_occupancy = vec![1.0; r_active];
                telem.per_word_loops = vec![r_active as f32; nw];
                if collect_telemetry && !keep_tape {
                    let (eu, pbu) = g02_ffi::read_expert_util_blocks(n_core);
                    telem.expert_util = eu;
                    telem.per_blk_expert_util = pbu;
                }

                let tape = if keep_tape {
                    Some(Galois03ArlLoopTape {
                        u_word_raw,
                        e_true: clone_buf(&e_true),
                        z_prev: clone_buf(&z_prev),
                        w_max,
                        d_seq_word_offs,
                        prelude_tapes,
                        loop_tapes: ArlLoopTapes::Single(single_tapes),
                        core_ckpts: all_core_ckpts,
                    })
                } else {
                    None
                };
                (e_true, z_prev, y_pad_hist, w_max, tape, telem)
            }

            _ => {
                let (r_max, use_compaction, dynamic_route, gpu_zero_sync_surv) = match policy {
                    ArlExecPolicy::DualUnthrottled {
                        r_loops,
                        use_compaction,
                    } => (
                        (*r_loops).clamp(1, MAX_LOOPS),
                        *use_compaction,
                        false,
                        false,
                    ),
                    ArlExecPolicy::DualAdaptiveBudget { r_max, .. } => {
                        ((*r_max).clamp(1, MAX_LOOPS), false, true, !self.force_fp32)
                    }
                    ArlExecPolicy::DualThresholdInfer { r_max, .. } => {
                        ((*r_max).clamp(1, MAX_LOOPS), true, true, false)
                    }
                    ArlExecPolicy::DualFixedSurvival {
                        r_max,
                        use_compaction,
                        ..
                    } => ((*r_max).clamp(1, MAX_LOOPS), *use_compaction, false, false),
                    ArlExecPolicy::SingleRegister { .. } => unreachable!(),
                };

                let use_core_ckpt = keep_tape
                    && !use_compaction
                    && !self.force_fp32
                    && backend::is_fast_gemm()
                    && (n_pad * r_max * n_core * d3 > 8_000_000);

                let mut z_pad = clone_buf(&h_pad);
                let mut y_pad = h_pad;
                let mut y_pad_hist = Vec::with_capacity(r_max);
                let keep_any_tape = keep_tape || need_router_tape;
                let mut dual_tapes: Vec<DualLoopStepTape> = if keep_any_tape {
                    Vec::with_capacity(r_max)
                } else {
                    Vec::new()
                };
                let mut all_core_ckpts: Vec<Vec<G03CoreStepCkpt>> = if use_core_ckpt {
                    Vec::with_capacity(r_max)
                } else {
                    Vec::new()
                };
                let mut prev_bank: Option<Buf> = None;

                let mut gpu_surv_live: Option<Buf> = if gpu_zero_sync_surv {
                    Some(arl_ffi::init_surv_gpu(&d_seq_word_offs, bsz, w_max))
                } else {
                    None
                };

                let mut alive = vec![0.0f32; if gpu_zero_sync_surv { 0 } else { n_pad }];
                if !gpu_zero_sync_surv {
                    for b in 0..bsz {
                        let w_len = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                        for t in 0..w_len {
                            alive[b * w_max + t] = 1.0;
                        }
                    }
                }
                let static_unthrottled_surv =
                    if matches!(policy, ArlExecPolicy::DualUnthrottled { .. }) {
                        Some(arl_ffi::init_surv_gpu(&d_seq_word_offs, bsz, w_max))
                    } else {
                        None
                    };

                let mut per_word_loops = vec![0.0f32; if collect_telemetry { nw } else { 0 }];
                let mut total_active_word_steps = 0.0f32;

                for r in 0..r_max {
                    let forced_full_surv =
                        matches!(policy, ArlExecPolicy::DualAdaptiveBudget { .. })
                            && r < self.target_occupancy.len()
                            && self.target_occupancy[r] >= 0.9999;
                    let run_router = r >= 1
                        && ((dynamic_route && !forced_full_surv)
                            || need_router_tape
                            || collect_telemetry);
                    let (router_q_opt, router_dh_opt) = if run_router {
                        let (rq, rdh) = arl_ffi::router_fwd(
                            &z_pad,
                            &y_pad,
                            &self.w_route_z.w,
                            &self.w_route_gap.w,
                            &self.scale_route_gap.w,
                            &self.bias_route.w,
                            &d_seq_word_offs,
                            r,
                            bsz,
                            w_max,
                            d3,
                        );
                        (Some(rq), Some(rdh))
                    } else {
                        (None, None)
                    };

                    let mut mean_dh_r = 0.0f32;
                    let (n_act, occ_r, surv_buf, act_idx_dev) = if let Some(ref mut g_surv) =
                        gpu_surv_live
                    {
                        let occ = if r >= 1 && !forced_full_surv {
                            let tau_t = match policy {
                                ArlExecPolicy::DualAdaptiveBudget { tau_target, .. } => *tau_target,
                                _ => 0.0,
                            };
                            let (occ_sum, dh_sum) = arl_ffi::update_surv_inplace_gpu(
                                g_surv,
                                router_dh_opt.as_ref().expect("rdh for DualAdaptiveBudget"),
                                &d_seq_word_offs,
                                self.budget_bias[r],
                                tau_t,
                                collect_telemetry,
                                bsz,
                                w_max,
                            );
                            if collect_telemetry && nw > 0 {
                                mean_dh_r = dh_sum / (nw as f32);
                                occ_sum / (nw as f32)
                            } else {
                                self.target_occupancy[r]
                            }
                        } else {
                            1.0
                        };
                        total_active_word_steps += occ * (nw as f32);
                        (nw, occ, clone_buf(g_surv), None)
                    } else {
                        if let Some(ref rdh) = router_dh_opt {
                            if dynamic_route || collect_telemetry {
                                let dh_host = rdh.to_vec();
                                let mut sum_dh = 0.0f32;
                                for b in 0..bsz {
                                    let w_len =
                                        (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                                    for t in 0..w_len {
                                        sum_dh += dh_host[b * w_max + t];
                                    }
                                }
                                mean_dh_r = if nw > 0 { sum_dh / (nw as f32) } else { 0.0 };

                                match policy {
                                    ArlExecPolicy::DualAdaptiveBudget { tau_target, .. }
                                        if !forced_full_surv =>
                                    {
                                        let b_off = self.budget_bias[r];
                                        for b in 0..bsz {
                                            let w_len = (tb.seq_word_offs[b + 1]
                                                - tb.seq_word_offs[b])
                                                as usize;
                                            for t in 0..w_len {
                                                let idx = b * w_max + t;
                                                if alive[idx] > 0.5
                                                    && (dh_host[idx] + b_off <= *tau_target)
                                                {
                                                    alive[idx] = 0.0;
                                                }
                                            }
                                        }
                                    }
                                    ArlExecPolicy::DualThresholdInfer { tau_bpb, .. } => {
                                        for b in 0..bsz {
                                            let w_len = (tb.seq_word_offs[b + 1]
                                                - tb.seq_word_offs[b])
                                                as usize;
                                            for t in 0..w_len {
                                                let idx = b * w_max + t;
                                                if alive[idx] > 0.5 && (dh_host[idx] <= *tau_bpb) {
                                                    alive[idx] = 0.0;
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }

                        if let ArlExecPolicy::DualFixedSurvival { surv_per_loop, .. } = policy {
                            if r < surv_per_loop.len() {
                                let sl = &surv_per_loop[r];
                                if sl.len() == n_pad {
                                    alive.copy_from_slice(sl);
                                } else if bsz == 1 && sl.len() <= n_pad {
                                    alive.fill(0.0);
                                    alive[..sl.len()].copy_from_slice(sl);
                                }
                            }
                        }

                        let mut act_rows: Vec<i32> =
                            Vec::with_capacity(if use_compaction { nw } else { 0 });
                        let mut sum_surv = 0.0f32;
                        for b in 0..bsz {
                            let w_off = tb.seq_word_offs[b] as usize;
                            let w_len = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                            for t in 0..w_len {
                                let row = b * w_max + t;
                                let sv = alive[row];
                                if sv > 0.0 {
                                    if use_compaction {
                                        act_rows.push(row as i32);
                                    }
                                    sum_surv += sv;
                                    if collect_telemetry {
                                        per_word_loops[w_off + t] += sv;
                                    }
                                }
                            }
                        }
                        let na = if use_compaction { act_rows.len() } else { nw };
                        let occ = if nw > 0 { sum_surv / (nw as f32) } else { 0.0 };
                        total_active_word_steps += sum_surv;

                        if use_compaction && na == 0 {
                            y_pad_hist.push(clone_buf(&y_pad));
                            telem.depth_occupancy.push(occ);
                            if r >= 1 {
                                telem.mean_delta_hat.push(mean_dh_r);
                            }
                            telem.mean_commit_gate.push(0.0);
                            if collect_telemetry {
                                telem.z_rel_residuals.push(0.0);
                                telem.y_rel_residuals.push(0.0);
                                telem.z_y_divergence.push(0.0);
                            }
                            if use_core_ckpt {
                                all_core_ckpts.push(Vec::new());
                            }
                            if keep_any_tape {
                                dual_tapes.push(DualLoopStepTape {
                                    skipped: true,
                                    n_act: 0,
                                    act_idx_dev: None,
                                    surv_buf: Buf::from_slice(&alive),
                                    z_prev: clone_buf(&z_pad),
                                    y_prev: clone_buf(&y_pad),
                                    z_core: Buf::uninit(1),
                                    z_new: Buf::uninit(1),
                                    p_buf: Buf::uninit(1),
                                    c_tilde: Buf::uninit(1),
                                    bridge_tape: None,
                                    core_tapes: Vec::new(),
                                    router_q: router_q_opt,
                                    router_delta_hat: router_dh_opt,
                                });
                            }
                            continue;
                        }

                        let sb = if let Some(ref s_const) = static_unthrottled_surv {
                            clone_buf(s_const)
                        } else {
                            Buf::from_slice(&alive)
                        };
                        let aid = if use_compaction {
                            Some(G02RawDev::from_i32(&act_rows))
                        } else {
                            None
                        };
                        (na, occ, sb, aid)
                    };

                    telem.depth_occupancy.push(occ_r);
                    if r >= 1 {
                        telem.mean_delta_hat.push(mean_dh_r);
                    }
                    let act_ref = act_idx_dev.as_ref().map(|d| (d, n_act));

                    let z_prev_saved = clone_buf(&z_pad);
                    let y_prev_saved = clone_buf(&y_pad);
                    let z0_host = if collect_telemetry {
                        Some(z_prev_saved.to_vec())
                    } else {
                        None
                    };
                    let y0_host = if collect_telemetry {
                        Some(y_prev_saved.to_vec())
                    } else {
                        None
                    };

                    let mut core_tapes: Vec<CompactCoreStepTape> = if keep_tape && !use_core_ckpt {
                        Vec::with_capacity(n_core)
                    } else {
                        Vec::new()
                    };
                    let mut cur_ckpts: Vec<G03CoreStepCkpt> = if use_core_ckpt {
                        Vec::with_capacity(n_core)
                    } else {
                        Vec::new()
                    };
                    let mut z_cur = z_pad;
                    for (ell, blk) in self.core_blocks.iter().enumerate() {
                        if use_core_ckpt {
                            let prev_ref: Option<&Buf> = if ell > 0 {
                                cur_ckpts.last().map(|c| &c.bank_out)
                            } else {
                                all_core_ckpts
                                    .iter()
                                    .rev()
                                    .find(|v| !v.is_empty())
                                    .and_then(|v| v.last())
                                    .map(|c| &c.bank_out)
                            };
                            let x_step_in = clone_buf(&z_cur);
                            let (nh, bank_opt, probs4, _) = Self::core_block_fwd_compacted_ex(
                                blk,
                                &z_cur,
                                &self.loop_emb.w,
                                &self.beta_write.w,
                                &self.lambda_loop.w,
                                &self.router_bal_bias.w,
                                prev_ref,
                                None,
                                Some((&d_seq_word_offs, nw)),
                                None,
                                bsz,
                                w_max,
                                r,
                                ell,
                                false,
                                true,
                                self.force_fp32,
                            );
                            z_cur = nh;
                            if track_util {
                                g02_ffi::accum_expert_probs4(
                                    &probs4,
                                    &tdev.seq_word_offs,
                                    ell,
                                    bsz,
                                    w_max,
                                );
                            }
                            cur_ckpts.push(G03CoreStepCkpt {
                                x_in: x_step_in,
                                bank_out: bank_opt.expect("ckpt bank_out"),
                            });
                        } else {
                            let prev_ref: Option<&Buf> = if keep_tape {
                                if ell > 0 {
                                    core_tapes.last().map(|t| &t.bank_out)
                                } else {
                                    dual_tapes
                                        .iter()
                                        .rev()
                                        .find(|lt| !lt.skipped && !lt.core_tapes.is_empty())
                                        .and_then(|lt| lt.core_tapes.last())
                                        .map(|t| &t.bank_out)
                                }
                            } else {
                                prev_bank.as_ref()
                            };
                            let need_bank = (r + 1 < r_max) || (ell + 1 < n_core);
                            let (nh, bank_opt, probs4, tp) = Self::core_block_fwd_compacted_ex(
                                blk,
                                &z_cur,
                                &self.loop_emb.w,
                                &self.beta_write.w,
                                &self.lambda_loop.w,
                                &self.router_bal_bias.w,
                                prev_ref,
                                act_ref,
                                Some((&d_seq_word_offs, nw)),
                                None,
                                bsz,
                                w_max,
                                r,
                                ell,
                                keep_tape,
                                need_bank,
                                self.force_fp32,
                            );
                            z_cur = nh;
                            if !keep_tape {
                                prev_bank = bank_opt;
                            }
                            if track_util {
                                g02_ffi::accum_expert_probs4(
                                    &probs4,
                                    &tdev.seq_word_offs,
                                    ell,
                                    bsz,
                                    w_max,
                                );
                            }
                            if let Some(t) = tp {
                                core_tapes.push(t);
                            }
                        }
                    }
                    if use_core_ckpt {
                        all_core_ckpts.push(cur_ckpts);
                    }

                    let z_core = z_cur;
                    let (z_next, dz_step) = arl_ffi::z_update_fwd(
                        &z_prev_saved,
                        &z_core,
                        &surv_buf,
                        &self.alpha_loop.w,
                        r,
                        n_pad,
                        d3,
                    );
                    z_pad = z_next;

                    let (p_buf, bridge_tape) =
                        self.bridge_fwd(&dz_step, &z_pad, act_ref, n_pad, keep_tape);
                    let (y_new, c_tilde) = arl_ffi::commit_fwd(
                        &y_prev_saved,
                        &z_pad,
                        &p_buf,
                        &surv_buf,
                        &self.w_commit_p.w,
                        &self.w_commit_delta.w,
                        &self.b_commit.w,
                        &d_seq_word_offs,
                        r,
                        bsz,
                        w_max,
                        d3,
                    );
                    y_pad = y_new;
                    y_pad_hist.push(clone_buf(&y_pad));

                    if collect_telemetry {
                        let surv_host = surv_buf.to_vec();
                        let sig_host = c_tilde.to_vec();
                        let mut c_sum = 0.0f32;
                        let mut c_cnt = 0usize;
                        for b in 0..bsz {
                            let w_off = tb.seq_word_offs[b] as usize;
                            let w_len = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
                            for t in 0..w_len {
                                let row = b * w_max + t;
                                if surv_host[row] > 0.0 {
                                    c_sum += surv_host[row] * sig_host[row];
                                    c_cnt += 1;
                                    if gpu_zero_sync_surv {
                                        per_word_loops[w_off + t] += surv_host[row];
                                    }
                                }
                            }
                        }
                        telem.mean_commit_gate.push(if c_cnt > 0 {
                            c_sum / (c_cnt as f32)
                        } else {
                            0.0
                        });

                        let z1_host = z_pad.to_vec();
                        let y1_host = y_pad.to_vec();
                        if let Some(z0) = z0_host {
                            telem.z_rel_residuals.push(compute_masked_rel_residual(
                                &z0,
                                &z1_host,
                                &tb.seq_word_offs,
                                w_max,
                                d3,
                            ));
                        }
                        if let Some(y0) = y0_host {
                            telem.y_rel_residuals.push(compute_masked_rel_residual(
                                &y0,
                                &y1_host,
                                &tb.seq_word_offs,
                                w_max,
                                d3,
                            ));
                        }
                        telem.z_y_divergence.push(compute_masked_rel_residual(
                            &y1_host,
                            &z1_host,
                            &tb.seq_word_offs,
                            w_max,
                            d3,
                        ));
                    }

                    if keep_any_tape {
                        dual_tapes.push(DualLoopStepTape {
                            skipped: false,
                            n_act,
                            act_idx_dev,
                            surv_buf,
                            z_prev: z_prev_saved,
                            y_prev: y_prev_saved,
                            z_core,
                            z_new: if keep_tape {
                                clone_buf(&z_pad)
                            } else {
                                Buf::uninit(1)
                            },
                            p_buf: if keep_tape { p_buf } else { Buf::uninit(1) },
                            c_tilde: if keep_tape { c_tilde } else { Buf::uninit(1) },
                            bridge_tape,
                            core_tapes,
                            router_q: router_q_opt,
                            router_delta_hat: router_dh_opt,
                        });
                    }
                }

                telem.r_executed = r_max;
                telem.mean_loops_per_word = if nw > 0 {
                    total_active_word_steps / (nw as f32)
                } else {
                    0.0
                };
                telem.active_ffn_frac = if nw > 0 && r_max > 0 {
                    total_active_word_steps / ((nw * r_max) as f32)
                } else {
                    0.0
                };
                telem.per_word_loops = per_word_loops;
                if collect_telemetry && !keep_tape {
                    let (eu, pbu) = g02_ffi::read_expert_util_blocks(n_core);
                    telem.expert_util = eu;
                    telem.per_blk_expert_util = pbu;
                }

                let tape = if keep_any_tape {
                    Some(Galois03ArlLoopTape {
                        u_word_raw,
                        e_true: clone_buf(&e_true),
                        z_prev: clone_buf(&z_prev),
                        w_max,
                        d_seq_word_offs,
                        prelude_tapes,
                        loop_tapes: ArlLoopTapes::Dual(dual_tapes),
                        core_ckpts: all_core_ckpts,
                    })
                } else {
                    None
                };
                (e_true, z_prev, y_pad_hist, w_max, tape, telem)
            }
        }
    }
}

fn compute_masked_rel_residual(
    a: &[f32],
    b: &[f32],
    seq_offs: &[i32],
    w_max: usize,
    d3: usize,
) -> f32 {
    let bsz = seq_offs.len().saturating_sub(1);
    let mut diff_sq = 0.0f64;
    let mut base_sq = 0.0f64;
    for s in 0..bsz {
        let w_len = (seq_offs[s + 1] - seq_offs[s]) as usize;
        let start = s * w_max * d3;
        let end = start + w_len * d3;
        for i in start..end {
            let df = (b[i] - a[i]) as f64;
            let bs = a[i] as f64;
            diff_sq += df * df;
            base_sq += bs * bs;
        }
    }
    (diff_sq.sqrt() / (base_sq.sqrt() + 1e-6)) as f32
}
