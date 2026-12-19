#[allow(unused_imports)]
use super::*;

// =============================================================================
// Tied-Key Shared-Bank Looped 4-Expert Memory MoE Core (`LoopedMesMoeCore`)
// =============================================================================
//
// Combines Galois's `Shared-Bank Looped MES-KV` (`mes_kv_fwd_shared` + `mes_kv_readonly_fwd`)
// with our 4-Expert Key-Query Aligned Router (`[MESKV #0, MESKV #1, FastWeight/TPR #0, #1]`)
// and Tied-Key `W_q` invariance so multi-hop reasoning extrapolates zero-shot to arbitrary Z!

#[derive(Clone, Copy)]
pub struct LoopedMoeConfig {
    pub z_steps: usize,
    pub chunk_kv: usize,
    pub cap_kv: usize,
    pub tau_kv: f32,
}

pub(crate) struct LoopedMesMoeCore {
    pub(crate) cfg: LoopedMoeConfig,
    pub(crate) norm_mem: MoeParam,
    // Tied W_q for MESKV #0,#1 [d, d_kv] and FastWeight/TPR #0,#1 [d, d_fw]
    pub(crate) w_q_kv: MoeParam,
    pub(crate) w_v_kv: MoeParam,
    pub(crate) theta_kv: MoeParam,
    pub(crate) w_beta_kv: MoeParam,
    pub(crate) gloc_z: MoeParam,
    pub(crate) gglb_z: MoeParam,
    pub(crate) norm_out_kv: MoeParam,

    pub(crate) w_q_fw: MoeParam,
    pub(crate) w_v_fw: MoeParam,
    pub(crate) theta_fw: MoeParam,
    pub(crate) b_a_fw: MoeParam,
    pub(crate) b_b_fw: MoeParam,
    pub(crate) norm_out_fw: MoeParam,

    // 4-Expert Key-Query Aligned Router inside Looped Core
    pub(crate) r_wfam: MoeParam,
    pub(crate) r_bfam: MoeParam,
    pub(crate) r_wkv_sh: MoeParam,
    pub(crate) r_wfw_sh: MoeParam,

    // Stationary gated step update (no step embedding!)
    pub(crate) norm_z: MoeParam,
    pub(crate) w_uh: MoeParam,
    pub(crate) w_ur: MoeParam,
    pub(crate) b_u: MoeParam,
    pub(crate) w_r: MoeParam,
    pub(crate) w_post: MoeParam,
    pub(crate) post_norm_z: MoeParam,
}

pub(crate) struct LoopedStepTape {
    pub(crate) h_in: Buf,
    pub(crate) hz: Buf,
    pub(crate) q_raw_kv: Buf,
    pub(crate) q_kv: Buf,
    pub(crate) q_raw_fw: Buf,
    pub(crate) q_fw: Buf,
    pub(crate) o_swa: Buf,
    pub(crate) lse_swa: Buf,
    pub(crate) o_ro: Buf,
    pub(crate) lse_ro: Buf,
    pub(crate) y_kv_raw: Buf,
    pub(crate) y_kv_n: Buf,
    pub(crate) df_out: DeltaFlowV11Out,
    pub(crate) y_fw_n: Buf,
    pub(crate) p_kv: Vec<f32>,
    pub(crate) s_kv0_r: Vec<f32>,
    pub(crate) s_fw0_r: Vec<f32>,
    pub(crate) uq_kv: Vec<f32>,
    pub(crate) uq_fw: Vec<f32>,
    pub(crate) r_routed: Buf,
    pub(crate) u_gate: Buf,
    pub(crate) r_proj: Buf,
}

#[allow(dead_code)]
pub(crate) struct LoopedMoeTape {
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
    pub(crate) d_kv: usize,
    pub(crate) h_kv: usize,
    pub(crate) hd_kv: usize,
    pub(crate) d_fw: usize,
    pub(crate) h_fw: usize,
    pub(crate) hd_fw: usize,
    pub(crate) h0: Buf,
    pub(crate) hz0: Buf,
    pub(crate) k_raw_kv0: Buf,
    pub(crate) k_norm_kv0: Buf,
    pub(crate) k_eff_kv0: Buf,
    pub(crate) k_inv_kv0: Buf,
    pub(crate) v_kv0: Buf,
    pub(crate) beta_kv_raw: Buf,
    pub(crate) beta_kv_routed: Buf,
    pub(crate) s_kv0_w: Vec<f32>,
    pub(crate) uk_kv_w: Vec<f32>,
    pub(crate) shared_kv: MesKvSharedTape,
    pub(crate) gloc_bcast: Buf,
    pub(crate) gglb_bcast: Buf,
    pub(crate) k_raw_fw0: Buf,
    pub(crate) k_norm_fw0: Buf,
    pub(crate) k_eff_fw0: Buf,
    pub(crate) k_inv_fw0: Buf,
    pub(crate) v_fw0: Buf,
    pub(crate) al_fw: Buf,
    pub(crate) be_fw_raw: Buf,
    pub(crate) be_fw_routed: Buf,
    pub(crate) s_fw0_w: Vec<f32>,
    pub(crate) uk_fw_w: Vec<f32>,
    pub(crate) steps: Vec<LoopedStepTape>,
    pub(crate) h_final: Buf,
    pub(crate) z_proj: Buf,
}

impl LoopedMesMoeCore {
    pub(crate) fn new(cfg: LoopedMoeConfig, d: usize, rng: &mut Rng) -> Self {
        let d_kv = d / 2;
        let hd_kv = 32usize;
        let h_kv = d_kv / hd_kv; // e.g., d=128 -> h_kv=2; d=256 -> h_kv=4
        let d_fw = d / 2;
        let hd_fw = 32usize;
        let h_fw = d_fw / hd_fw;
        let std_d = 1.0 / (d as f32).sqrt();
        let std_ke = 1.0 / ((d_kv / 2) as f32).sqrt();

        Self {
            cfg,
            norm_mem: MoeParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            w_q_kv: MoeParam::new(rng.normal_buf(d * d_kv, std_d), 1.0, 1.5),
            w_v_kv: MoeParam::new(rng.normal_buf(d * d_kv, std_d), 1.0, 1.5),
            theta_kv: MoeParam::new(Buf::from_slice(&vec![2.8f32; h_kv]), 0.0, 3.0),
            w_beta_kv: MoeParam::new(rng.normal_buf(d * h_kv, 0.1 * std_d), 1.0, 1.0),
            gloc_z: MoeParam::new(Buf::from_slice(&vec![0.5f32; h_kv]), 0.0, 1.0),
            gglb_z: MoeParam::new(Buf::from_slice(&vec![0.5f32; h_kv]), 0.0, 1.0),
            norm_out_kv: MoeParam::new(Buf::from_slice(&vec![1.0; d_kv]), 0.0, 1.0),

            w_q_fw: MoeParam::new(rng.normal_buf(d * d_fw, std_d), 1.0, 1.5),
            w_v_fw: MoeParam::new(rng.normal_buf(d * d_fw, std_d), 1.0, 1.5),
            theta_fw: MoeParam::new(Buf::from_slice(&vec![2.8f32; h_fw]), 0.0, 3.0),
            b_a_fw: MoeParam::new(Buf::from_slice(&vec![4.2f32; h_fw]), 0.0, 1.0),
            b_b_fw: MoeParam::new(Buf::from_slice(&vec![0.0f32; h_fw]), 0.0, 1.0),
            norm_out_fw: MoeParam::new(Buf::from_slice(&vec![1.0; d_fw]), 0.0, 1.0),

            r_wfam: MoeParam::new(rng.normal_buf(d, 0.2 * std_d), 0.0, 2.0),
            r_bfam: MoeParam::new(Buf::from_slice(&[0.0f32]), 0.0, 2.0),
            r_wkv_sh: MoeParam::new(rng.normal_buf(d_kv / 2, 0.5 * std_ke), 0.0, 2.0),
            r_wfw_sh: MoeParam::new(rng.normal_buf(d_fw / 2, 0.5 * std_ke), 0.0, 2.0),

            norm_z: MoeParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            w_uh: MoeParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            w_ur: MoeParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            b_u: MoeParam::new(Buf::from_slice(&vec![0.5f32; d]), 0.0, 1.0),
            w_r: MoeParam::new(rng.normal_buf(d * d, std_d), 1.0, 1.0),
            w_post: MoeParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            post_norm_z: MoeParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
        }
    }

    pub(crate) fn collect_params<'a>(&'a self, out: &mut Vec<&'a MoeParam>) {
        out.extend([
            &self.norm_mem,
            &self.w_q_kv,
            &self.w_v_kv,
            &self.theta_kv,
            &self.w_beta_kv,
            &self.gloc_z,
            &self.gglb_z,
            &self.norm_out_kv,
            &self.w_q_fw,
            &self.w_v_fw,
            &self.theta_fw,
            &self.b_a_fw,
            &self.b_b_fw,
            &self.norm_out_fw,
            &self.r_wfam,
            &self.r_bfam,
            &self.r_wkv_sh,
            &self.r_wfw_sh,
            &self.norm_z,
            &self.w_uh,
            &self.w_ur,
            &self.b_u,
            &self.w_r,
            &self.w_post,
            &self.post_norm_z,
        ]);
    }

    pub(crate) fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut MoeParam>) {
        out.extend([
            &mut self.norm_mem,
            &mut self.w_q_kv,
            &mut self.w_v_kv,
            &mut self.theta_kv,
            &mut self.w_beta_kv,
            &mut self.gloc_z,
            &mut self.gglb_z,
            &mut self.norm_out_kv,
            &mut self.w_q_fw,
            &mut self.w_v_fw,
            &mut self.theta_fw,
            &mut self.b_a_fw,
            &mut self.b_b_fw,
            &mut self.norm_out_fw,
            &mut self.r_wfam,
            &mut self.r_bfam,
            &mut self.r_wkv_sh,
            &mut self.r_wfw_sh,
            &mut self.norm_z,
            &mut self.w_uh,
            &mut self.w_ur,
            &mut self.b_u,
            &mut self.w_r,
            &mut self.w_post,
            &mut self.post_norm_z,
        ]);
    }

    pub(crate) fn forward(
        &self,
        h0: &Buf,
        batch: usize,
        seq_len: usize,
        d: usize,
        z_override: Option<usize>,
        keep_tape: bool,
    ) -> (Buf, Option<LoopedMoeTape>) {
        let z_steps = z_override.unwrap_or(self.cfg.z_steps);
        if z_steps == 0 {
            return (clone_buf(h0), None);
        }
        let rows = batch * seq_len;
        let d_kv = d / 2;
        let hd_kv = 32usize;
        let h_kv = d_kv / hd_kv;
        let d_ke = d_kv / 2;
        let d_fw = d / 2;
        let hd_fw = 32usize;
        let h_fw = d_fw / hd_fw;
        let d_fe = d_fw / 2;
        let ug = unit_l2_gamma(32);

        // Loop 0: Write & Snapshot immutable causal 4-Expert states `[MESKV #0, MESKV #1, FW #0, FW #1]`
        let hz0 = backend::rmsnorm(h0, &self.norm_mem.w, rows, d, 1e-6);
        let k_raw_kv0 = backend::linear(&hz0, &self.w_q_kv.w, rows, d, d_kv);
        let k_norm_kv0 = backend::rmsnorm(&k_raw_kv0, &ug, rows * h_kv, hd_kv, 1e-6);
        let (k_eff_kv0, k_inv_kv0) = backend::ds11_qaks_shift_fwd(
            &k_norm_kv0,
            &k_norm_kv0,
            &self.theta_kv.w,
            batch,
            seq_len,
            h_kv,
            hd_kv,
        );
        let v_kv0 = backend::linear(&hz0, &self.w_v_kv.w, rows, d, d_kv);
        let beta_kv_raw = backend::linear(&hz0, &self.w_beta_kv.w, rows, d, h_kv);

        let k_raw_fw0 = backend::linear(&hz0, &self.w_q_fw.w, rows, d, d_fw);
        let k_norm_fw0 = backend::rmsnorm(&k_raw_fw0, &ug, rows * h_fw, hd_fw, 1e-6);
        let (k_eff_fw0, k_inv_fw0) = backend::ds11_qaks_shift_fwd(
            &k_norm_fw0,
            &k_norm_fw0,
            &self.theta_fw.w,
            batch,
            seq_len,
            h_fw,
            hd_fw,
        );
        let v_fw0 = backend::linear(&hz0, &self.w_v_fw.w, rows, d, d_fw);
        let zeros_fw = Buf::zeros(rows * h_fw);
        let al_fw = backend::sigmoid_bias(&zeros_fw, &self.b_a_fw.w, rows, h_fw);
        let be_fw_raw = backend::sigmoid_bias(&zeros_fw, &self.b_b_fw.w, rows, h_fw);

        // Key-Aligned Write Shard Routing for Loop 0
        let kv_k_v = k_eff_kv0.to_vec();
        let fw_k_v = k_eff_fw0.to_vec();
        let bkv_v = beta_kv_raw.to_vec();
        let bfw_v = be_fw_raw.to_vec();
        let wks = self.r_wkv_sh.w.to_vec();
        let wfs = self.r_wfw_sh.w.to_vec();

        let mut s_kv0_w = Vec::with_capacity(rows);
        let mut uk_kv_w = vec![0.0f32; rows * d_ke];
        let mut beta_kv_routed_v = vec![0.0f32; rows * h_kv];
        let mut s_fw0_w = Vec::with_capacity(rows);
        let mut uk_fw_w = vec![0.0f32; rows * d_fe];
        let mut be_fw_routed_v = vec![0.0f32; rows * h_fw];

        for n in 0..rows {
            let mut dkw = 0.0f32;
            for j in 0..d_ke {
                let u = kv_k_v[n * d_kv + j] + kv_k_v[n * d_kv + d_ke + j];
                uk_kv_w[n * d_ke + j] = u;
                dkw += u * wks[j];
            }
            let skw = 1.0 / (1.0 + (-dkw).exp());
            s_kv0_w.push(skw);
            let sh0 = GAMMA_SHARD_KV * (2.0 * skw - 1.0);
            for h in 0..(h_kv / 2) {
                beta_kv_routed_v[n * h_kv + h] = bkv_v[n * h_kv + h] + sh0;
            }
            for h in (h_kv / 2)..h_kv {
                beta_kv_routed_v[n * h_kv + h] = bkv_v[n * h_kv + h] - sh0;
            }

            let mut dfw = 0.0f32;
            for j in 0..d_fe {
                let u = fw_k_v[n * d_fw + j] + fw_k_v[n * d_fw + d_fe + j];
                uk_fw_w[n * d_fe + j] = u;
                dfw += u * wfs[j];
            }
            let sfw = 1.0 / (1.0 + (-dfw).exp());
            s_fw0_w.push(sfw);
            let sc0 = 0.5 + 0.5 * sfw;
            let sc1 = 0.5 + 0.5 * (1.0 - sfw);
            for h in 0..(h_fw / 2) {
                be_fw_routed_v[n * h_fw + h] = bfw_v[n * h_fw + h] * sc0;
            }
            for h in (h_fw / 2)..h_fw {
                be_fw_routed_v[n * h_fw + h] = bfw_v[n * h_fw + h] * sc1;
            }
        }
        let beta_kv_routed = Buf::from_slice(&beta_kv_routed_v);
        let be_fw_routed = Buf::from_slice(&be_fw_routed_v);

        let (shared_kv, _o0, _lse0) = backend::mes_kv_fwd_shared(
            &k_norm_kv0,
            &k_eff_kv0,
            &v_kv0,
            &beta_kv_routed,
            batch,
            seq_len,
            h_kv,
            hd_kv,
            self.cfg.chunk_kv,
            self.cfg.cap_kv,
            self.cfg.tau_kv,
        );

        let gl_v = self.gloc_z.w.to_vec();
        let gg_v = self.gglb_z.w.to_vec();
        let mut gl_b = vec![0.0f32; rows * h_kv];
        let mut gg_b = vec![0.0f32; rows * h_kv];
        for n in 0..rows {
            for h in 0..h_kv {
                gl_b[n * h_kv + h] = gl_v[h];
                gg_b[n * h_kv + h] = gg_v[h];
            }
        }
        let gloc_bcast = Buf::from_slice(&gl_b);
        let gglb_bcast = Buf::from_slice(&gg_b);

        // Loops z = 1..=z_steps: Stationary Tied-Key Read-Only 4-Expert Routed Hops
        let mut h_cur = clone_buf(h0);
        let mut steps = if keep_tape {
            Vec::with_capacity(z_steps)
        } else {
            Vec::new()
        };
        let bf0 = self.r_bfam.w.to_vec()[0];

        for _z in 1..=z_steps {
            let h_in = clone_buf(&h_cur);
            let hz = backend::rmsnorm(&h_in, &self.norm_z.w, rows, d, 1e-6);

            let q_raw_kv = backend::linear(&hz, &self.w_q_kv.w, rows, d, d_kv);
            let q_kv = backend::rmsnorm(&q_raw_kv, &ug, rows * h_kv, hd_kv, 1e-6);
            let q_raw_fw = backend::linear(&hz, &self.w_q_fw.w, rows, d, d_fw);
            let q_fw = backend::rmsnorm(&q_raw_fw, &ug, rows * h_fw, hd_fw, 1e-6);

            // Read-Only MESKV #0 + #1 (intra-chunk window + cross-chunk BF16 snapshot bank)
            let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(
                &q_kv,
                &k_eff_kv0,
                &v_kv0,
                batch,
                seq_len,
                h_kv,
                hd_kv,
                Some(self.cfg.chunk_kv),
            );
            let (o_ro, lse_ro) =
                backend::mes_kv_readonly_fwd(&q_kv, &shared_kv, batch, seq_len, h_kv, hd_kv);
            let y_kv_raw = backend::mes_lse_merge_fwd(
                &o_swa,
                &lse_swa,
                &o_ro,
                &lse_ro,
                &gloc_bcast,
                &gglb_bcast,
                batch,
                seq_len,
                h_kv,
                hd_kv,
            );
            let y_kv_n = backend::rmsnorm(&y_kv_raw, &self.norm_out_kv.w, rows, d_kv, 1e-6);

            // Read-Only FastWeight/TPR #0 + #1
            let df_out = backend::ds11_deltaflow_fwd(
                &q_fw,
                &k_eff_fw0,
                &v_fw0,
                &al_fw,
                &be_fw_routed,
                None,
                None,
                batch,
                seq_len,
                h_fw,
                hd_fw,
            );
            let y_fw_n = backend::rmsnorm(&df_out.out, &self.norm_out_fw.w, rows, d_fw, 1e-6);

            // 4-Expert Readout Routing at Hop z
            let z_fam_v = backend::linear(&hz, &self.r_wfam.w, rows, d, 1).to_vec();
            let qkv_v = q_kv.to_vec();
            let qfw_v = q_fw.to_vec();
            let yk_v = y_kv_n.to_vec();
            let yf_v = y_fw_n.to_vec();

            let mut p_kv = Vec::with_capacity(rows);
            let mut s_kv0_r = Vec::with_capacity(rows);
            let mut s_fw0_r = Vec::with_capacity(rows);
            let mut uq_kv = vec![0.0f32; rows * d_ke];
            let mut uq_fw = vec![0.0f32; rows * d_fe];
            let mut r_routed_v = vec![0.0f32; rows * d];

            for n in 0..rows {
                let pk = 1.0 / (1.0 + (-(z_fam_v[n] + bf0)).exp());
                let pt = 1.0 - pk;
                p_kv.push(pk);

                let mut dqr = 0.0f32;
                for j in 0..d_ke {
                    let u = qkv_v[n * d_kv + j] + qkv_v[n * d_kv + d_ke + j];
                    uq_kv[n * d_ke + j] = u;
                    dqr += u * wks[j];
                }
                let skr = 1.0 / (1.0 + (-dqr).exp());
                s_kv0_r.push(skr);

                let mut dfr = 0.0f32;
                for j in 0..d_fe {
                    let u = qfw_v[n * d_fw + j] + qfw_v[n * d_fw + d_fe + j];
                    uq_fw[n * d_fe + j] = u;
                    dfr += u * wfs[j];
                }
                let sfr = 1.0 / (1.0 + (-dfr).exp());
                s_fw0_r.push(sfr);

                let g0 = 4.0 * pk * skr;
                let g1 = 4.0 * pk * (1.0 - skr);
                let g2 = 4.0 * pt * sfr;
                let g3 = 4.0 * pt * (1.0 - sfr);
                for j in 0..d_ke {
                    r_routed_v[n * d + j] = g0 * yk_v[n * d_kv + j];
                    r_routed_v[n * d + d_ke + j] = g1 * yk_v[n * d_kv + d_ke + j];
                }
                for j in 0..d_fe {
                    r_routed_v[n * d + d_kv + j] = g2 * yf_v[n * d_fw + j];
                    r_routed_v[n * d + d_kv + d_fe + j] = g3 * yf_v[n * d_fw + d_fe + j];
                }
            }
            let r_routed = Buf::from_slice(&r_routed_v);

            let uh = backend::linear(&h_in, &self.w_uh.w, rows, d, d);
            let ur = backend::linear(&r_routed, &self.w_ur.w, rows, d, d);
            let u_pre = backend::axpy(&uh, &ur, 1.0);
            let u_gate = backend::sigmoid_bias(&u_pre, &self.b_u.w, rows, d);
            let r_proj = backend::linear(&r_routed, &self.w_r.w, rows, d, d);

            let hp = h_in.to_vec();
            let rp = r_proj.to_vec();
            let ug_v = u_gate.to_vec();
            let hn: Vec<f32> = hp
                .iter()
                .zip(rp.iter())
                .zip(ug_v.iter())
                .map(|((&h, &r), &u)| (1.0 - u) * h + u * r)
                .collect();
            h_cur = Buf::from_slice(&hn);

            if keep_tape {
                steps.push(LoopedStepTape {
                    h_in,
                    hz,
                    q_raw_kv,
                    q_kv,
                    q_raw_fw,
                    q_fw,
                    o_swa,
                    lse_swa,
                    o_ro,
                    lse_ro,
                    y_kv_raw,
                    y_kv_n,
                    df_out,
                    y_fw_n,
                    p_kv,
                    s_kv0_r,
                    s_fw0_r,
                    uq_kv,
                    uq_fw,
                    r_routed,
                    u_gate,
                    r_proj,
                });
            }
        }

        let z_proj = backend::linear(&h_cur, &self.w_post.w, rows, d, d);
        let z_sand = backend::rmsnorm(&z_proj, &self.post_norm_z.w, rows, d, 1e-6);
        let x_out = backend::axpy(h0, &z_sand, 1.0);

        let tape = if keep_tape {
            Some(LoopedMoeTape {
                batch,
                seq_len,
                d_kv,
                h_kv,
                hd_kv,
                d_fw,
                h_fw,
                hd_fw,
                h0: clone_buf(h0),
                hz0,
                k_raw_kv0,
                k_norm_kv0,
                k_eff_kv0,
                k_inv_kv0,
                v_kv0,
                beta_kv_raw,
                beta_kv_routed,
                s_kv0_w,
                uk_kv_w,
                shared_kv,
                gloc_bcast,
                gglb_bcast,
                k_raw_fw0,
                k_norm_fw0,
                k_eff_fw0,
                k_inv_fw0,
                v_fw0,
                al_fw,
                be_fw_raw,
                be_fw_routed,
                s_fw0_w,
                uk_fw_w,
                steps,
                h_final: h_cur,
                z_proj,
            })
        } else {
            None
        };
        (x_out, tape)
    }

    pub(crate) fn backward(&mut self, dx_out: &Buf, tp: &LoopedMoeTape, d: usize) -> Buf {
        let batch = tp.batch;
        let seq_len = tp.seq_len;
        let rows = batch * seq_len;
        let d_kv = tp.d_kv;
        let h_kv = tp.h_kv;
        let hd_kv = tp.hd_kv;
        let d_ke = d_kv / 2;
        let d_fw = tp.d_fw;
        let h_fw = tp.h_fw;
        let hd_fw = tp.hd_fw;
        let d_fe = d_fw / 2;
        let ug = unit_l2_gamma(32);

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

        let n_chunks = tp.shared_kv.n_chunks;
        let mut ext_gk_acc = Buf::zeros(n_chunks * batch * h_kv * self.cfg.cap_kv * hd_kv);
        let mut ext_gv_acc = Buf::zeros(n_chunks * batch * h_kv * self.cfg.cap_kv * hd_kv);
        let mut dk_eff_kv0_acc = Buf::zeros(rows * d_kv);
        let mut dv_kv0_acc = Buf::zeros(rows * d_kv);
        let mut dgloc_acc = vec![0.0f32; h_kv];
        let mut dgglb_acc = vec![0.0f32; h_kv];

        let mut dk_eff_fw0_acc = Buf::zeros(rows * d_fw);
        let mut dv_fw0_acc = Buf::zeros(rows * d_fw);
        let mut dal_fw_acc = Buf::zeros(rows * h_fw);
        let mut dbe_fw_routed_acc = Buf::zeros(rows * h_fw);

        for st in tp.steps.iter().rev() {
            // Gated lerp backward
            let hp = st.h_in.to_vec();
            let rp = st.r_proj.to_vec();
            let ug_v = st.u_gate.to_vec();
            let dy = dh.to_vec();
            let mut dh_lerp = Vec::with_capacity(rows * d);
            let mut dr_proj = Vec::with_capacity(rows * d);
            let mut du_gate = Vec::with_capacity(rows * d);
            for i in 0..(rows * d) {
                let g = dy[i];
                let u = ug_v[i];
                dh_lerp.push(g * (1.0 - u));
                dr_proj.push(g * u);
                du_gate.push(g * (rp[i] - hp[i]));
            }
            let dh_lerp = Buf::from_slice(&dh_lerp);
            let dr_proj = Buf::from_slice(&dr_proj);
            let du_gate = Buf::from_slice(&du_gate);

            let dr_from_p = backend::linear_backward(
                &dr_proj,
                &st.r_routed,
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
                &st.r_routed,
                &self.w_ur.w,
                &mut self.w_ur.g,
                rows,
                d,
                d,
            );
            let dr_routed = backend::axpy(&dr_from_p, &dr_from_u, 1.0);

            // 4-Expert Readout Router backward at Hop z
            let dr_v = dr_routed.to_vec();
            let yk_v = st.y_kv_n.to_vec();
            let yf_v = st.y_fw_n.to_vec();
            let wks = self.r_wkv_sh.w.to_vec();
            let wfs = self.r_wfw_sh.w.to_vec();
            let mut dw_ks = self.r_wkv_sh.g.to_vec();
            let mut dw_fs = self.r_wfw_sh.g.to_vec();

            let mut dy_kv_n = vec![0.0f32; rows * d_kv];
            let mut dy_fw_n = vec![0.0f32; rows * d_fw];
            let mut dz_fam_v = vec![0.0f32; rows];
            let mut db_fam_acc = 0.0f32;
            let mut dq_kv_extra = vec![0.0f32; rows * d_kv];
            let mut dq_fw_extra = vec![0.0f32; rows * d_fw];

            for n in 0..rows {
                let pk = st.p_kv[n];
                let pt = 1.0 - pk;
                let skr = st.s_kv0_r[n];
                let sfr = st.s_fw0_r[n];
                let g0 = 4.0 * pk * skr;
                let g1 = 4.0 * pk * (1.0 - skr);
                let g2 = 4.0 * pt * sfr;
                let g3 = 4.0 * pt * (1.0 - sfr);

                let mut dot0 = 0.0f32;
                let mut dot1 = 0.0f32;
                for j in 0..d_ke {
                    let dy0 = dr_v[n * d + j];
                    let dy1 = dr_v[n * d + d_ke + j];
                    dy_kv_n[n * d_kv + j] = g0 * dy0;
                    dy_kv_n[n * d_kv + d_ke + j] = g1 * dy1;
                    dot0 += dy0 * yk_v[n * d_kv + j];
                    dot1 += dy1 * yk_v[n * d_kv + d_ke + j];
                }
                let mut dot2 = 0.0f32;
                let mut dot3 = 0.0f32;
                for j in 0..d_fe {
                    let dy2 = dr_v[n * d + d_kv + j];
                    let dy3 = dr_v[n * d + d_kv + d_fe + j];
                    dy_fw_n[n * d_fw + j] = g2 * dy2;
                    dy_fw_n[n * d_fw + d_fe + j] = g3 * dy3;
                    dot2 += dy2 * yf_v[n * d_fw + j];
                    dot3 += dy3 * yf_v[n * d_fw + d_fe + j];
                }
                let dg0 = 4.0 * dot0;
                let dg1 = 4.0 * dot1;
                let dg2 = 4.0 * dot2;
                let dg3 = 4.0 * dot3;

                let dp_kv = dg0 * skr + dg1 * (1.0 - skr) - dg2 * sfr - dg3 * (1.0 - sfr);
                let dz_f = dp_kv * pk * pt;
                dz_fam_v[n] = dz_f;
                db_fam_acc += dz_f;

                let dz_kr = pk * (dg0 - dg1) * skr * (1.0 - skr);
                for j in 0..d_ke {
                    dw_ks[j] += dz_kr * st.uq_kv[n * d_ke + j];
                    let gq = dz_kr * wks[j];
                    dq_kv_extra[n * d_kv + j] += gq;
                    dq_kv_extra[n * d_kv + d_ke + j] += gq;
                }
                let dz_fr = pt * (dg2 - dg3) * sfr * (1.0 - sfr);
                for j in 0..d_fe {
                    dw_fs[j] += dz_fr * st.uq_fw[n * d_fe + j];
                    let gq = dz_fr * wfs[j];
                    dq_fw_extra[n * d_fw + j] += gq;
                    dq_fw_extra[n * d_fw + d_fe + j] += gq;
                }
            }
            let mut bf_g = self.r_bfam.g.to_vec();
            bf_g[0] += db_fam_acc;
            self.r_bfam.g = Buf::from_slice(&bf_g);
            self.r_wkv_sh.g = Buf::from_slice(&dw_ks);
            self.r_wfw_sh.g = Buf::from_slice(&dw_fs);

            let dhz_fam = backend::linear_backward(
                &Buf::from_slice(&dz_fam_v),
                &st.hz,
                &self.r_wfam.w,
                &mut self.r_wfam.g,
                rows,
                d,
                1,
            );

            // Backward through Read-Only MESKV #0 + #1
            let dy_kv_raw = backend::rmsnorm_backward(
                &st.y_kv_raw,
                &self.norm_out_kv.w,
                &Buf::from_slice(&dy_kv_n),
                &mut self.norm_out_kv.g,
                rows,
                d_kv,
                1e-6,
            );
            let (o_union, do_swa, do_ro, dgloc_b, dgglb_b) = backend::mes_lse_merge_bwd(
                &st.o_swa,
                &st.lse_swa,
                &st.o_ro,
                &st.lse_ro,
                &tp.gloc_bcast,
                &tp.gglb_bcast,
                &dy_kv_raw,
                batch,
                seq_len,
                h_kv,
                hd_kv,
            );
            let dgl_v = dgloc_b.to_vec();
            let dgg_v = dgglb_b.to_vec();
            for n in 0..rows {
                for h in 0..h_kv {
                    dgloc_acc[h] += dgl_v[n * h_kv + h];
                    dgglb_acc[h] += dgg_v[n * h_kv + h];
                }
            }
            let (dq_swa, dk_swa, dv_swa) = backend::online_sdpa_backward_batched(
                &st.q_kv,
                &tp.k_eff_kv0,
                &tp.v_kv0,
                &o_union,
                &do_swa,
                &st.lse_swa,
                batch,
                seq_len,
                h_kv,
                hd_kv,
                Some(self.cfg.chunk_kv),
            );
            dk_eff_kv0_acc = backend::axpy(&dk_eff_kv0_acc, &dk_swa, 1.0);
            dv_kv0_acc = backend::axpy(&dv_kv0_acc, &dv_swa, 1.0);

            let dq_ro = backend::mes_kv_readonly_bwd(
                &st.q_kv,
                &tp.shared_kv,
                &o_union,
                &do_ro,
                &st.lse_ro,
                Some(&mut ext_gk_acc),
                Some(&mut ext_gv_acc),
                batch,
                seq_len,
                h_kv,
                hd_kv,
            );
            let mut dq_kv = backend::axpy(&dq_swa, &dq_ro, 1.0);
            dq_kv = backend::axpy(&dq_kv, &Buf::from_slice(&dq_kv_extra), 1.0);

            // Backward through Read-Only FastWeight/TPR #0 + #1
            let dy_fw_raw = backend::rmsnorm_backward(
                &st.df_out.out,
                &self.norm_out_fw.w,
                &Buf::from_slice(&dy_fw_n),
                &mut self.norm_out_fw.g,
                rows,
                d_fw,
                1e-6,
            );
            let df_grads = backend::ds11_deltaflow_bwd(
                &st.q_fw,
                &tp.k_eff_fw0,
                &tp.v_fw0,
                &tp.al_fw,
                &tp.be_fw_routed,
                None,
                None,
                &st.df_out.s_ckpt,
                &st.df_out.res_norm,
                &dy_fw_raw,
                None,
                None,
                None,
                None,
                batch,
                seq_len,
                h_fw,
                hd_fw,
            );
            dk_eff_fw0_acc = backend::axpy(&dk_eff_fw0_acc, &df_grads.dk, 1.0);
            dv_fw0_acc = backend::axpy(&dv_fw0_acc, &df_grads.dv, 1.0);
            dal_fw_acc = backend::axpy(&dal_fw_acc, &df_grads.dalpha_sig, 1.0);
            dbe_fw_routed_acc = backend::axpy(&dbe_fw_routed_acc, &df_grads.dbeta_sig, 1.0);
            let dq_fw = backend::axpy(&df_grads.dq, &Buf::from_slice(&dq_fw_extra), 1.0);

            let mut dummy_g = Buf::zeros(32);
            let dq_raw_kv = backend::rmsnorm_backward(
                &st.q_raw_kv,
                &ug,
                &dq_kv,
                &mut dummy_g,
                rows * h_kv,
                hd_kv,
                1e-6,
            );
            let dhz_kv = backend::linear_backward(
                &dq_raw_kv,
                &st.hz,
                &self.w_q_kv.w,
                &mut self.w_q_kv.g,
                rows,
                d,
                d_kv,
            );

            let dq_raw_fw = backend::rmsnorm_backward(
                &st.q_raw_fw,
                &ug,
                &dq_fw,
                &mut dummy_g,
                rows * h_fw,
                hd_fw,
                1e-6,
            );
            let dhz_fw = backend::linear_backward(
                &dq_raw_fw,
                &st.hz,
                &self.w_q_fw.w,
                &mut self.w_q_fw.g,
                rows,
                d,
                d_fw,
            );

            let mut dhz = backend::axpy(&dhz_kv, &dhz_fw, 1.0);
            dhz = backend::axpy(&dhz, &dhz_fam, 1.0);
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
        }

        // Accumulate gloc_z, gglb_z
        {
            let mut glg = self.gloc_z.g.to_vec();
            let mut ggg = self.gglb_z.g.to_vec();
            for h in 0..h_kv {
                glg[h] += dgloc_acc[h];
                ggg[h] += dgglb_acc[h];
            }
            self.gloc_z.g = Buf::from_slice(&glg);
            self.gglb_z.g = Buf::from_slice(&ggg);
        }

        // Backward through Loop 0 Shared-Bank MES-KV write (`mes_kv_bwd_shared` with dout = 0, propagating ext_gk/ext_gv!)
        let zero_o = Buf::zeros(rows * d_kv);
        let zero_lse = Buf::zeros(batch * h_kv * seq_len);
        let (_dq_dummy, dbeta_kv_routed) = backend::mes_kv_bwd_shared(
            &tp.k_norm_kv0,
            &tp.k_eff_kv0,
            &tp.v_kv0,
            &tp.beta_kv_routed,
            &tp.shared_kv,
            Some(&ext_gk_acc),
            Some(&ext_gv_acc),
            &zero_o,
            &zero_o,
            &zero_lse,
            &mut dk_eff_kv0_acc,
            &mut dv_kv0_acc,
            batch,
            seq_len,
            h_kv,
            hd_kv,
        );

        // Backward through Loop 0 Write Shard Routing
        let db_kv_v = dbeta_kv_routed.to_vec();
        let db_fw_v = dbe_fw_routed_acc.to_vec();
        let bfw_raw_v = tp.be_fw_raw.to_vec();
        let wks = self.r_wkv_sh.w.to_vec();
        let wfs = self.r_wfw_sh.w.to_vec();
        let mut dw_ks = self.r_wkv_sh.g.to_vec();
        let mut dw_fs = self.r_wfw_sh.g.to_vec();
        let mut dk_kv_v = dk_eff_kv0_acc.to_vec();
        let mut dk_fw_v = dk_eff_fw0_acc.to_vec();
        let mut dbe_fw_raw_v = vec![0.0f32; rows * h_fw];

        for n in 0..rows {
            let skw = tp.s_kv0_w[n];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            for h in 0..(h_kv / 2) {
                s0 += db_kv_v[n * h_kv + h];
            }
            for h in (h_kv / 2)..h_kv {
                s1 += db_kv_v[n * h_kv + h];
            }
            let dz_kw = 2.0 * GAMMA_SHARD_KV * (s0 - s1) * skw * (1.0 - skw);
            for j in 0..d_ke {
                dw_ks[j] += dz_kw * tp.uk_kv_w[n * d_ke + j];
                let gk = dz_kw * wks[j];
                dk_kv_v[n * d_kv + j] += gk;
                dk_kv_v[n * d_kv + d_ke + j] += gk;
            }

            let sfw = tp.s_fw0_w[n];
            let sc0 = 0.5 + 0.5 * sfw;
            let sc1 = 0.5 + 0.5 * (1.0 - sfw);
            let mut dsfw = 0.0f32;
            for h in 0..(h_fw / 2) {
                let g = db_fw_v[n * h_fw + h];
                dbe_fw_raw_v[n * h_fw + h] = g * sc0;
                dsfw += g * bfw_raw_v[n * h_fw + h] * 0.5;
            }
            for h in (h_fw / 2)..h_fw {
                let g = db_fw_v[n * h_fw + h];
                dbe_fw_raw_v[n * h_fw + h] = g * sc1;
                dsfw -= g * bfw_raw_v[n * h_fw + h] * 0.5;
            }
            let dz_fw = dsfw * sfw * (1.0 - sfw);
            for j in 0..d_fe {
                dw_fs[j] += dz_fw * tp.uk_fw_w[n * d_fe + j];
                let gk = dz_fw * wfs[j];
                dk_fw_v[n * d_fw + j] += gk;
                dk_fw_v[n * d_fw + d_fe + j] += gk;
            }
        }
        self.r_wkv_sh.g = Buf::from_slice(&dw_ks);
        self.r_wfw_sh.g = Buf::from_slice(&dw_fs);
        dk_eff_kv0_acc = Buf::from_slice(&dk_kv_v);
        dk_eff_fw0_acc = Buf::from_slice(&dk_fw_v);

        let _ = backend::sigmoid_bias_bwd(&tp.al_fw, &dal_fw_acc, &mut self.b_a_fw.g, rows, h_fw);
        let _ = backend::sigmoid_bias_bwd(
            &tp.be_fw_raw,
            &Buf::from_slice(&dbe_fw_raw_v),
            &mut self.b_b_fw.g,
            rows,
            h_fw,
        );

        let mut dkn_kv_q = Buf::zeros(rows * d_kv);
        let dkn_kv_k = backend::ds11_qaks_shift_bwd_accum(
            &tp.k_norm_kv0,
            &tp.k_norm_kv0,
            &tp.k_eff_kv0,
            &tp.k_inv_kv0,
            &self.theta_kv.w,
            &dk_eff_kv0_acc,
            &mut dkn_kv_q,
            &mut self.theta_kv.g,
            batch,
            seq_len,
            h_kv,
            hd_kv,
        );
        let dkn_kv = backend::axpy(&dkn_kv_k, &dkn_kv_q, 1.0);

        let mut dkn_fw_q = Buf::zeros(rows * d_fw);
        let dkn_fw_k = backend::ds11_qaks_shift_bwd_accum(
            &tp.k_norm_fw0,
            &tp.k_norm_fw0,
            &tp.k_eff_fw0,
            &tp.k_inv_fw0,
            &self.theta_fw.w,
            &dk_eff_fw0_acc,
            &mut dkn_fw_q,
            &mut self.theta_fw.g,
            batch,
            seq_len,
            h_fw,
            hd_fw,
        );
        let dkn_fw = backend::axpy(&dkn_fw_k, &dkn_fw_q, 1.0);

        let mut dummy_g = Buf::zeros(32);
        let dkr_kv = backend::rmsnorm_backward(
            &tp.k_raw_kv0,
            &ug,
            &dkn_kv,
            &mut dummy_g,
            rows * h_kv,
            hd_kv,
            1e-6,
        );
        let dkr_fw = backend::rmsnorm_backward(
            &tp.k_raw_fw0,
            &ug,
            &dkn_fw,
            &mut dummy_g,
            rows * h_fw,
            hd_fw,
            1e-6,
        );

        let mut dhz0 = backend::linear_backward(
            &dkr_kv,
            &tp.hz0,
            &self.w_q_kv.w,
            &mut self.w_q_kv.g,
            rows,
            d,
            d_kv,
        );
        let dhz0_vk = backend::linear_backward(
            &dv_kv0_acc,
            &tp.hz0,
            &self.w_v_kv.w,
            &mut self.w_v_kv.g,
            rows,
            d,
            d_kv,
        );
        let dhz0_bk = backend::linear_backward(
            &dbeta_kv_routed,
            &tp.hz0,
            &self.w_beta_kv.w,
            &mut self.w_beta_kv.g,
            rows,
            d,
            h_kv,
        );
        let dhz0_kf = backend::linear_backward(
            &dkr_fw,
            &tp.hz0,
            &self.w_q_fw.w,
            &mut self.w_q_fw.g,
            rows,
            d,
            d_fw,
        );
        let dhz0_vf = backend::linear_backward(
            &dv_fw0_acc,
            &tp.hz0,
            &self.w_v_fw.w,
            &mut self.w_v_fw.g,
            rows,
            d,
            d_fw,
        );

        dhz0 = backend::axpy(&dhz0, &dhz0_vk, 1.0);
        dhz0 = backend::axpy(&dhz0, &dhz0_bk, 1.0);
        dhz0 = backend::axpy(&dhz0, &dhz0_kf, 1.0);
        dhz0 = backend::axpy(&dhz0, &dhz0_vf, 1.0);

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
