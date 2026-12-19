#[allow(unused_imports)]
use super::*;

impl RtcZCore {
    pub(crate) fn backward(&mut self, dx_out: &Buf, tp: &RtcTape, d: usize, h: usize) -> Buf {
        let batch = tp.batch;
        let seq_len = tp.seq_len;
        let rows = batch * seq_len;
        let hd = d / h;
        let ug = unit_l2_gamma(hd);
        let cc_len = self.cfg.commit_chunk.max(4);

        let dz_proj = backend::rmsnorm_backward(
            &tp.z_proj,
            &self.post_norm_z.w,
            dx_out,
            &mut self.post_norm_z.g,
            rows,
            d,
            1e-6,
        );
        let mut dh = backend::linear_backward(
            &dz_proj,
            &tp.h_final,
            &self.w_post.w,
            &mut self.w_post.g,
            rows,
            d,
            d,
        );

        let gsm = self.gates_sm.w.to_vec();
        let g_s = gsm[0];
        let g_m = if self.cfg.dual_tier { gsm[1] } else { 0.0 };
        let mut dg_s_acc = 0.0f32;
        let mut dg_m_acc = 0.0f32;

        let mut dk_eff0_acc = Buf::zeros(rows * d);
        let mut dv_mem0_acc = Buf::zeros(rows * d);
        let mut dal_mem_acc = Buf::zeros(rows * h);
        let mut dbe_mem_acc = Buf::zeros(rows * h);
        let mut dmp_base_acc = if self.cfg.dual_tier {
            Some(Buf::zeros(rows * d))
        } else {
            None
        };

        let mut dw_commit_acc = [0.0f32; 4];
        let mut dval_commits: Vec<Vec<f32>> = tp.commits.iter().map(|_| vec![0.0f32; d]).collect();

        for (step_idx, st) in tp.steps.iter().enumerate().rev() {
            let z = step_idx + 1;
            let dh_halted_saved = if let Some(ref sch) = tp.chunk_z_schedule {
                let saved = dh.to_vec();
                let mut active = saved.clone();
                for b in 0..batch {
                    for t in 0..seq_len {
                        let cc = t / cc_len;
                        let z_lim = sch.get(cc).copied().unwrap_or(z);
                        if z > z_lim {
                            let off = (b * seq_len + t) * d;
                            for j in 0..d {
                                active[off + j] = 0.0;
                            }
                        }
                    }
                }
                dh = Buf::from_slice(&active);
                Some(saved)
            } else {
                None
            };

            let (dh_lerp, dr_proj, du_gate) = gated_lerp_bwd(&st.h_in, &st.r_proj, &st.u_gate, &dh);
            let dr_from_proj = backend::linear_backward(
                &dr_proj,
                &st.r_comb,
                &self.w_r.w,
                &mut self.w_r.g,
                rows,
                d,
                d,
            );
            let du_pre = backend::sigmoid_bias_bwd(&st.u_gate, &du_gate, &mut self.b_u.g, rows, d);
            let dh_from_u = backend::linear_backward(
                &du_pre,
                &st.h_in,
                &self.w_uh.w,
                &mut self.w_uh.g,
                rows,
                d,
                d,
            );
            let dr_from_u = backend::linear_backward(
                &du_pre,
                &st.r_comb,
                &self.w_ur.w,
                &mut self.w_ur.g,
                rows,
                d,
                d,
            );
            let dr_comb = backend::axpy(&dr_from_proj, &dr_from_u, 1.0);

            dg_s_acc += inner_prod(&dr_comb, &st.s_normed);
            let mut ds_normed = Buf::zeros(rows * d);
            ds_normed = backend::axpy(&ds_normed, &dr_comb, g_s);
            let ddf_out = backend::rmsnorm_backward(
                &st.df_out.out,
                &self.norm_tier_s.w,
                &ds_normed,
                &mut self.norm_tier_s.g,
                rows,
                d,
                1e-6,
            );

            let mut dq_hat_extra = Buf::zeros(rows * d);
            if self.cfg.dual_tier {
                let mn = st.m_normed.as_ref().unwrap();
                dg_m_acc += inner_prod(&dr_comb, mn);
                let mut dm_normed = Buf::zeros(rows * d);
                dm_normed = backend::axpy(&dm_normed, &dr_comb, g_m);
                let ntm = self.norm_tier_m.as_mut().unwrap();
                let dm_raw = backend::rmsnorm_backward(
                    st.m_raw.as_ref().unwrap(),
                    &ntm.w,
                    &dm_normed,
                    &mut ntm.g,
                    rows,
                    d,
                    1e-6,
                );
                if let Some(ref mut dmp) = dmp_base_acc {
                    *dmp = backend::axpy(dmp, &dm_raw, 1.0);
                }
                if !tp.commits.is_empty() {
                    let dq_c = rtc_commit_readout_bwd(
                        &st.q_hat,
                        &tp.commits,
                        &dm_raw,
                        &mut dw_commit_acc,
                        &mut dval_commits,
                        batch,
                        seq_len,
                        h,
                        hd,
                        cc_len,
                    );
                    dq_hat_extra = backend::axpy(&dq_hat_extra, &dq_c, 1.0);
                }
            }

            let mut dh_mut_mem = None;
            let dq_hat = if self.cfg.immutable_mem || z == 1 {
                let grads = backend::ds11_deltaflow_bwd(
                    &st.q_hat,
                    &tp.k_eff0,
                    &tp.v_mem0,
                    &tp.al_mem,
                    &tp.be_mem,
                    None,
                    None,
                    &st.df_out.s_ckpt,
                    &st.df_out.res_norm,
                    &ddf_out,
                    None,
                    None,
                    None,
                    None,
                    batch,
                    seq_len,
                    h,
                    hd,
                );
                dk_eff0_acc = backend::axpy(&dk_eff0_acc, &grads.dk, 1.0);
                dv_mem0_acc = backend::axpy(&dv_mem0_acc, &grads.dv, 1.0);
                dal_mem_acc = backend::axpy(&dal_mem_acc, &grads.dalpha_sig, 1.0);
                dbe_mem_acc = backend::axpy(&dbe_mem_acc, &grads.dbeta_sig, 1.0);
                backend::axpy(&grads.dq, &dq_hat_extra, 1.0)
            } else {
                let ke = st.mut_k_eff.as_ref().unwrap();
                let ki = st.mut_k_inv.as_ref().unwrap();
                let kn = st.mut_k_norm.as_ref().unwrap();
                let kr = st.mut_k_raw.as_ref().unwrap();
                let vm = st.mut_v_mem.as_ref().unwrap();
                let hzm = st.mut_hz_mem.as_ref().unwrap();
                let grads = backend::ds11_deltaflow_bwd(
                    &st.q_hat,
                    ke,
                    vm,
                    &tp.al_mem,
                    &tp.be_mem,
                    None,
                    None,
                    &st.df_out.s_ckpt,
                    &st.df_out.res_norm,
                    &ddf_out,
                    None,
                    None,
                    None,
                    None,
                    batch,
                    seq_len,
                    h,
                    hd,
                );
                dal_mem_acc = backend::axpy(&dal_mem_acc, &grads.dalpha_sig, 1.0);
                dbe_mem_acc = backend::axpy(&dbe_mem_acc, &grads.dbeta_sig, 1.0);

                let mut dkn_q = Buf::zeros(rows * d);
                let dkn_k = backend::ds11_qaks_shift_bwd_accum(
                    kn,
                    kn,
                    ke,
                    ki,
                    &self.theta_mem.w,
                    &grads.dk,
                    &mut dkn_q,
                    &mut self.theta_mem.g,
                    batch,
                    seq_len,
                    h,
                    hd,
                );
                let dkn = backend::axpy(&dkn_k, &dkn_q, 1.0);
                let mut dummy_g = Buf::zeros(hd);
                let dkr =
                    backend::rmsnorm_backward(kr, &ug, &dkn, &mut dummy_g, rows * h, hd, 1e-6);
                let dhzm_k = if self.cfg.tied_wq {
                    backend::linear_backward(&dkr, hzm, &self.w_q.w, &mut self.w_q.g, rows, d, d)
                } else {
                    let wk = self.w_k_untied.as_mut().unwrap();
                    backend::linear_backward(&dkr, hzm, &wk.w, &mut wk.g, rows, d, d)
                };
                let dhzm_v = backend::linear_backward(
                    &grads.dv,
                    hzm,
                    &self.w_v_mem.w,
                    &mut self.w_v_mem.g,
                    rows,
                    d,
                    d,
                );
                let dhzm = backend::axpy(&dhzm_k, &dhzm_v, 1.0);
                dh_mut_mem = Some(backend::rmsnorm_backward(
                    &st.h_in,
                    &self.norm_mem.w,
                    &dhzm,
                    &mut self.norm_mem.g,
                    rows,
                    d,
                    1e-6,
                ));
                backend::axpy(&grads.dq, &dq_hat_extra, 1.0)
            };

            let mut dummy_g = Buf::zeros(hd);
            let dq_raw = backend::rmsnorm_backward(
                &st.q_raw,
                &ug,
                &dq_hat,
                &mut dummy_g,
                rows * h,
                hd,
                1e-6,
            );
            let dhz =
                backend::linear_backward(&dq_raw, &st.hz, &self.w_q.w, &mut self.w_q.g, rows, d, d);
            let dh_from_q = backend::rmsnorm_backward(
                &st.h_in,
                &self.norm_z.w,
                &dhz,
                &mut self.norm_z.g,
                rows,
                d,
                1e-6,
            );

            dh = backend::axpy(&dh_lerp, &dh_from_u, 1.0);
            dh = backend::axpy(&dh, &dh_from_q, 1.0);
            if let Some(ref dhm) = dh_mut_mem {
                dh = backend::axpy(&dh, dhm, 1.0);
            }

            if let (Some(ref sch), Some(saved)) = (&tp.chunk_z_schedule, dh_halted_saved) {
                let mut cur = dh.to_vec();
                for b in 0..batch {
                    for t in 0..seq_len {
                        let cc = t / cc_len;
                        let z_lim = sch.get(cc).copied().unwrap_or(z);
                        if z > z_lim {
                            let off = (b * seq_len + t) * d;
                            cur[off..off + d].copy_from_slice(&saved[off..off + d]);
                        }
                    }
                }
                dh = Buf::from_slice(&cur);
            }
        }

        // Accumulate scalar gate gradients (g_S, g_M) and 3-signal Single-Commit gate gradients
        {
            let mut g_cur = self.gates_sm.g.to_vec();
            g_cur[0] += dg_s_acc;
            if self.cfg.dual_tier {
                g_cur[1] += dg_m_acc;
            }
            self.gates_sm.g = Buf::from_slice(&g_cur);
        }
        if !tp.commits.is_empty() {
            let mut wc_g = self.w_commit.g.to_vec();
            for i in 0..4 {
                wc_g[i] += dw_commit_acc[i];
            }
            self.w_commit.g = Buf::from_slice(&wc_g);

            // 1-chunk TBPTT gradient into W_v_commit from committed values (stop_grad on halted h^(Z*))
            let mut dv_active = Vec::new();
            let mut hz_active = Vec::new();
            let mut n_active = 0usize;
            for (ev, dv_row) in tp.commits.iter().zip(dval_commits.iter()) {
                if ev.g_commit > 0.0 && dv_row.iter().any(|&v| v != 0.0) {
                    dv_active.extend_from_slice(dv_row);
                    hz_active.extend_from_slice(&ev.h_z_sg);
                    n_active += 1;
                }
            }
            if n_active > 0 {
                let _ = backend::linear_backward(
                    &Buf::from_slice(&dv_active),
                    &Buf::from_slice(&hz_active),
                    &self.w_v_commit.w,
                    &mut self.w_v_commit.g,
                    n_active,
                    d,
                    d,
                );
            }
        }

        // Backprop through Dual-Tier base M_persist and initial memory build from h0
        let mut dk_norm0_extra = Buf::zeros(rows * d);
        if self.cfg.dual_tier {
            let dmp_out = dmp_base_acc.unwrap();
            let ws_w = clone_buf(&self.ws_z.as_ref().unwrap().w);
            let bs_w = clone_buf(&self.bs_z.as_ref().unwrap().w);
            let (dq_mp, dk_mp, dv_mp) = backend::ds11_mpersist_bwd(
                &tp.k_norm0,
                &tp.k_eff0,
                &tp.v_mem0,
                &ws_w,
                &bs_w,
                None,
                tp.mp_base_tape.as_ref().unwrap(),
                &dmp_out,
                None,
                None,
                &mut self.k0_z.as_mut().unwrap().g,
                &mut self.v0_z.as_mut().unwrap().g,
                &mut self.ws_z.as_mut().unwrap().g,
                &mut self.bs_z.as_mut().unwrap().g,
                1.0,
                batch,
                seq_len,
                h,
                hd,
            );
            dk_norm0_extra = backend::axpy(&dk_norm0_extra, &dq_mp, 1.0);
            dk_eff0_acc = backend::axpy(&dk_eff0_acc, &dk_mp, 1.0);
            dv_mem0_acc = backend::axpy(&dv_mem0_acc, &dv_mp, 1.0);
        }

        let _ = backend::sigmoid_bias_bwd(&tp.al_mem, &dal_mem_acc, &mut self.b_a_mem.g, rows, h);
        let _ = backend::sigmoid_bias_bwd(&tp.be_mem, &dbe_mem_acc, &mut self.b_b_mem.g, rows, h);

        let mut dkn0_q = dk_norm0_extra;
        let dkn0_k = backend::ds11_qaks_shift_bwd_accum(
            &tp.k_norm0,
            &tp.k_norm0,
            &tp.k_eff0,
            &tp.k_inv0,
            &self.theta_mem.w,
            &dk_eff0_acc,
            &mut dkn0_q,
            &mut self.theta_mem.g,
            batch,
            seq_len,
            h,
            hd,
        );
        let dk_norm0 = backend::axpy(&dkn0_k, &dkn0_q, 1.0);
        let mut dummy_g = Buf::zeros(hd);
        let dk_raw0 =
            backend::rmsnorm_backward(&tp.k_raw0, &ug, &dk_norm0, &mut dummy_g, rows * h, hd, 1e-6);

        let dhz0_k = if self.cfg.tied_wq {
            backend::linear_backward(&dk_raw0, &tp.hz0, &self.w_q.w, &mut self.w_q.g, rows, d, d)
        } else {
            let wk = self.w_k_untied.as_mut().unwrap();
            backend::linear_backward(&dk_raw0, &tp.hz0, &wk.w, &mut wk.g, rows, d, d)
        };
        let dhz0_v = backend::linear_backward(
            &dv_mem0_acc,
            &tp.hz0,
            &self.w_v_mem.w,
            &mut self.w_v_mem.g,
            rows,
            d,
            d,
        );
        let dhz0 = backend::axpy(&dhz0_k, &dhz0_v, 1.0);
        let dh0_mem = backend::rmsnorm_backward(
            &tp.h0,
            &self.norm_mem.w,
            &dhz0,
            &mut self.norm_mem.g,
            rows,
            d,
            1e-6,
        );

        let mut dh0 = backend::axpy(dx_out, &dh, 1.0);
        dh0 = backend::axpy(&dh0, &dh0_mem, 1.0);
        dh0
    }
}

pub(crate) fn gated_lerp_fwd(h_prev: &Buf, r_proj: &Buf, u_gate: &Buf) -> Buf {
    let hp = h_prev.to_vec();
    let rp = r_proj.to_vec();
    let ug = u_gate.to_vec();
    let out: Vec<f32> = hp
        .iter()
        .zip(rp.iter())
        .zip(ug.iter())
        .map(|((&h, &r), &u)| (1.0 - u) * h + u * r)
        .collect();
    Buf::from_slice(&out)
}

pub(crate) fn gated_lerp_bwd(
    h_prev: &Buf,
    r_proj: &Buf,
    u_gate: &Buf,
    dout: &Buf,
) -> (Buf, Buf, Buf) {
    let hp = h_prev.to_vec();
    let rp = r_proj.to_vec();
    let ug = u_gate.to_vec();
    let dy = dout.to_vec();
    let n = dy.len();
    let mut dh = Vec::with_capacity(n);
    let mut dr = Vec::with_capacity(n);
    let mut du = Vec::with_capacity(n);
    for i in 0..n {
        let d = dy[i];
        let u = ug[i];
        dh.push(d * (1.0 - u));
        dr.push(d * u);
        du.push(d * (rp[i] - hp[i]));
    }
    (
        Buf::from_slice(&dh),
        Buf::from_slice(&dr),
        Buf::from_slice(&du),
    )
}

pub(crate) fn mask_halted_chunks(
    h_prev: &Buf,
    h_next: &Buf,
    sch: &[usize],
    z: usize,
    batch: usize,
    seq_len: usize,
    cc_len: usize,
    d: usize,
) -> Buf {
    let hp = h_prev.to_vec();
    let mut hn = h_next.to_vec();
    for b in 0..batch {
        for t in 0..seq_len {
            let cc = t / cc_len;
            let z_lim = sch.get(cc).copied().unwrap_or(z);
            if z > z_lim {
                let off = (b * seq_len + t) * d;
                hn[off..off + d].copy_from_slice(&hp[off..off + d]);
            }
        }
    }
    Buf::from_slice(&hn)
}

pub(crate) fn inner_prod(a: &Buf, b: &Buf) -> f32 {
    a.to_vec()
        .iter()
        .zip(b.to_vec().iter())
        .map(|(&x, &y)| x * y)
        .sum()
}
