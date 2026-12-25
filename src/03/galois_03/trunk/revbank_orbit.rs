//! Mode C (`GOPA` x `ARL`): `< 20 us` reversible shared-bank single-word rollout and speculative orbit planning.

use super::*;

impl Galois03WordTrunk {
    pub fn forward_single_word_revbank(
        &self,
        seq_fibers: &Buf,
        seq_len: usize,
        bank: &mut ReversibleSharedBank,
        max_loops: usize,
        record_undo: bool,
    ) -> (Buf, Buf, f32) {
        let (zp, hn, ovw, _loops) = self.forward_single_word_revbank_arl(
            seq_fibers,
            seq_len,
            bank,
            max_loops,
            0.0,
            record_undo,
        );
        (zp, hn, ovw)
    }

    pub fn forward_single_word_revbank_arl(
        &self,
        seq_fibers: &Buf,
        seq_len: usize,
        bank: &mut ReversibleSharedBank,
        max_loops: usize,
        tau_arl: f32,
        record_undo: bool,
    ) -> (Buf, Buf, f32, usize) {
        let d3 = self.d3;
        let last_off = (seq_len - 1) * d3;
        let r_cap = max_loops.clamp(1, MAX_LOOPS);

        let mut z_prev_last = Buf::uninit(d3);
        z_prev_last.copy_range_from(0, seq_fibers, last_off, d3);

        let mut h_seq = clone_buf(seq_fibers);
        for blk in &self.prelude {
            let (nh, _) = blk.forward(&h_seq, 1, seq_len, false);
            h_seq = nh;
        }

        let le_all = self.loop_emb.w.to_vec();
        let bw_all = self.beta_write.w.to_vec();
        let d_seq_offs = G02RawDev::from_i32(&[0, seq_len as i32]);
        let surv_ones = Buf::from_slice(&vec![1.0f32; seq_len]);

        let mut z_seq = clone_buf(&h_seq);
        let mut y_seq = h_seq;
        let mut ovw_total = 0.0f32;
        let mut loops_ran = 0usize;

        for r in 0..r_cap {
            if r >= 1 && tau_arl > 0.0 {
                let (_rq, rdh) = arl_ffi::router_fwd(
                    &z_seq,
                    &y_seq,
                    &self.w_route_z.w,
                    &self.w_route_gap.w,
                    &self.scale_route_gap.w,
                    &self.bias_route.w,
                    &d_seq_offs,
                    r,
                    1,
                    seq_len,
                    d3,
                );
                let dh_v = rdh.to_vec();
                if dh_v[seq_len - 1] <= tau_arl {
                    break;
                }
            }

            let z_before = clone_buf(&z_seq);
            let y_before = clone_buf(&y_seq);
            let le_r = Buf::from_slice(&le_all[r * d3..(r + 1) * d3]);
            let bw_r = Buf::from_slice(&bw_all[r * 4..(r + 1) * 4]);

            for blk in &self.core_blocks {
                let h1 = backend::rmsnorm(&z_seq, &blk.norm1.w, seq_len, d3, 1e-6);
                let qkv = backend::linear(&h1, &blk.w_qkv.w, seq_len, d3, 3 * d3);
                let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, seq_len, d3);
                let omega_raw = backend::linear(&h1, &blk.w_omega.w, seq_len, d3, blk.omega_dim);
                let (q_spin, k_spin, v_spin, spin_tape) = backend::spin_qkv_fwd_mode(
                    &q_raw,
                    &k_raw,
                    &v_raw,
                    &omega_raw,
                    None,
                    None,
                    1,
                    seq_len,
                    blk.n_heads,
                    blk.n_heads,
                    blk.head_dim,
                    blk.rope_base,
                    1,
                    0.25,
                    3,
                );
                let (o_sdpa, _) = backend::online_sdpa_fwd_lse_batched(
                    &q_spin,
                    &k_spin,
                    &v_spin,
                    1,
                    seq_len,
                    blk.n_heads,
                    blk.head_dim,
                    Some(blk.window),
                );
                let o_pull = backend::spin_o_pullback_fwd(
                    &o_sdpa,
                    &spin_tape,
                    1,
                    seq_len,
                    blk.n_heads,
                    blk.head_dim,
                );
                let swa_proj = backend::linear(&o_pull, &blk.w_o_swa.w, seq_len, d3, d3);

                let mut h1_last = Buf::uninit(d3);
                h1_last.copy_range_from(0, &h1, last_off, d3);
                let h_routed_last = backend::axpy(&h1_last, &le_r, 1.0);
                let q_mem = backend::linear(&h_routed_last, &blk.w_q_mem.w, 1, d3, blk.d_mem);
                let k_mem = backend::linear(&h1_last, &blk.w_k_mem.w, 1, d3, blk.d_mem);
                let v_mem = backend::linear(&h1_last, &blk.w_v_mem.w, 1, d3, blk.d_mem);
                let router_logits = backend::linear(&h_routed_last, &blk.w_router.w, 1, d3, 4);
                let write_raw =
                    backend::linear(&h_routed_last, &blk.w_write_gate.w, 1, d3, blk.h_mem);

                let (y_mem_last, _p4, ovw_step) = bank.step_read_write(
                    &q_mem,
                    &k_mem,
                    &v_mem,
                    &blk.theta_qaks.w,
                    &router_logits,
                    &write_raw,
                    &bw_r,
                    record_undo,
                );
                ovw_total += ovw_step;
                let mem_proj_last = backend::linear(&y_mem_last, &blk.w_o_mem.w, 1, blk.d_mem, d3);

                let mut mem_padded = Buf::zeros(seq_len * d3);
                mem_padded.copy_range_from(last_off, &mem_proj_last, 0, d3);
                let x_after_swa = backend::axpy(&z_seq, &swa_proj, 1.0);
                let x_mid = backend::axpy(&x_after_swa, &mem_padded, 1.0);

                let h2 = backend::rmsnorm(&x_mid, &blk.norm2.w, seq_len, d3, 1e-6);
                let u_pre = backend::linear(&h2, &blk.w_up.w, seq_len, d3, blk.ffn_dim);
                let u_act = backend::relu2(&u_pre);
                let ffn_out = backend::linear(&u_act, &blk.w_down.w, seq_len, blk.ffn_dim, d3);
                z_seq = backend::axpy(&x_mid, &ffn_out, 1.0);
            }

            let z_core = z_seq;
            let (z_next, dz_step) = arl_ffi::z_update_fwd(
                &z_before,
                &z_core,
                &surv_ones,
                &self.alpha_loop.w,
                r,
                seq_len,
                d3,
            );
            z_seq = z_next;
            let (p_buf, _) = self.bridge_fwd(&dz_step, &z_seq, None, seq_len, false);
            let (y_next, _) = arl_ffi::commit_fwd(
                &y_before,
                &z_seq,
                &p_buf,
                &surv_ones,
                &self.w_commit_p.w,
                &self.w_commit_delta.w,
                &self.b_commit.w,
                &d_seq_offs,
                r,
                1,
                seq_len,
                d3,
            );
            y_seq = y_next;
            loops_ran += 1;
        }

        let mut c_seq = y_seq;
        for blk in &self.coda {
            let (nh, _) = blk.forward(&c_seq, 1, seq_len, false);
            c_seq = nh;
        }
        let mut h_last_raw = Buf::uninit(d3);
        h_last_raw.copy_range_from(0, &c_seq, last_off, d3);
        let h_norm_last = backend::rmsnorm(&h_last_raw, &self.norm_out.w, 1, d3, 1e-6);
        (z_prev_last, h_norm_last, ovw_total, loops_ran.max(1))
    }

    pub fn plan_next_word_orbit(
        &self,
        prefix_fibers: &[f32],
        bank: &mut ReversibleSharedBank,
        cfg: &OrbitPlanConfig,
    ) -> OrbitPlanDecision {
        self.plan_next_word_orbit_arl(prefix_fibers, bank, cfg, 0.0)
    }

    pub fn plan_next_word_orbit_arl(
        &self,
        prefix_fibers: &[f32],
        bank: &mut ReversibleSharedBank,
        cfg: &OrbitPlanConfig,
        tau_arl: f32,
    ) -> OrbitPlanDecision {
        let d3 = self.d3;
        let k_hyp = self.op_head.k_hyp;
        let n_prefix = prefix_fibers.len() / d3;
        assert!(n_prefix >= 1 && prefix_fibers.len() == n_prefix * d3);

        let prefix_buf = Buf::from_slice(prefix_fibers);
        let (z_prev_w, h_norm_w, ovw_w, root_loops) = self.forward_single_word_revbank_arl(
            &prefix_buf,
            n_prefix,
            bank,
            cfg.max_loops,
            tau_arl,
            true,
        );
        let (e_hat_w_buf, logits_w_buf, _) = self
            .op_head
            .forward_operators(&z_prev_w, &h_norm_w, 1, false);
        let e_hat_w = e_hat_w_buf.to_vec();
        let pi_w = host_mode_probs(&logits_w_buf.to_vec(), k_hyp);

        let mut cands: Vec<(usize, f32)> = (0..k_hyp).map(|k| (k, pi_w[k])).collect();
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let eff_beam = cfg.b_beam.clamp(1, k_hyp);
        if cfg.h_plan <= 1 || k_hyp <= 1 {
            let best_k = cands[0].0;
            let energy = -pi_w[best_k].max(1e-12).ln() + cfg.alpha_ovw * ovw_w;
            bank.commit_and_clear_undo();
            return OrbitPlanDecision {
                chosen_mode: best_k,
                chosen_fiber: e_hat_w[best_k * d3..(best_k + 1) * d3].to_vec(),
                min_energy: energy,
                branch_energies: vec![(best_k, energy)],
                rewinds_executed: 0,
                avg_loops_used: root_loops as f32,
            };
        }

        let after_root_snap = bank.snapshot();
        let root_ovw_cost = cfg.alpha_ovw * ovw_w;
        let inv_h = 1.0f32 / (cfg.h_plan.max(1) as f32);

        let mut branch_energies = Vec::with_capacity(eff_beam);
        let mut best_k = cands[0].0;
        let mut best_energy = f32::INFINITY;
        let mut rewinds_executed = 0usize;
        let mut total_loops_acc = root_loops;
        let mut total_steps_acc = 1usize;

        for &(k0, p0) in &cands[..eff_beam] {
            let mut energy = -p0.max(1e-12).ln() + root_ovw_cost;
            let mut spec_seq = prefix_fibers.to_vec();
            spec_seq.extend_from_slice(&e_hat_w[k0 * d3..(k0 + 1) * d3]);

            for _h in 1..cfg.h_plan {
                let cur_len = spec_seq.len() / d3;
                let spec_buf = Buf::from_slice(&spec_seq);
                let (zp_h, hn_h, ovw_h, h_loops) = self.forward_single_word_revbank_arl(
                    &spec_buf,
                    cur_len,
                    bank,
                    cfg.max_loops,
                    tau_arl,
                    true,
                );
                total_loops_acc += h_loops;
                total_steps_acc += 1;
                let (eh_h_buf, lg_h_buf, _) =
                    self.op_head.forward_operators(&zp_h, &hn_h, 1, false);
                let eh_h = eh_h_buf.to_vec();
                let pi_h = host_mode_probs(&lg_h_buf.to_vec(), k_hyp);
                let mut kh_best = 0usize;
                for k in 1..k_hyp {
                    if pi_h[k] > pi_h[kh_best] {
                        kh_best = k;
                    }
                }
                energy += -pi_h[kh_best].max(1e-12).ln() + cfg.alpha_ovw * ovw_h;
                spec_seq.extend_from_slice(&eh_h[kh_best * d3..(kh_best + 1) * d3]);
            }

            bank.rewind_to(after_root_snap);
            if eff_beam > 1 {
                rewinds_executed += 1;
            }
            let mean_e = energy * inv_h;
            branch_energies.push((k0, mean_e));
            if mean_e < best_energy {
                best_energy = mean_e;
                best_k = k0;
            }
        }

        bank.commit_and_clear_undo();
        OrbitPlanDecision {
            chosen_mode: best_k,
            chosen_fiber: e_hat_w[best_k * d3..(best_k + 1) * d3].to_vec(),
            min_energy: best_energy,
            branch_energies,
            rewinds_executed,
            avg_loops_used: (total_loops_acc as f32) / (total_steps_acc.max(1) as f32),
        }
    }
}
