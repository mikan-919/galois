#[allow(unused_imports)]
use super::*;

// =============================================================================
// Z-Axis: Read–Think–Consolidate (RTC) Dual-Tier Immutable Tied-Key Z-Core
// =============================================================================

#[derive(Clone, Copy)]
pub struct RtcConfig {
    pub z_steps: usize,
    pub tied_wq: bool,
    pub immutable_mem: bool,
    pub dual_tier: bool,
    pub rtc_commit: bool,
    pub commit_chunk: usize,
    pub commit_bias_init: f32,
}

impl RtcConfig {
    pub fn v11_default(z_steps: usize) -> Self {
        Self {
            z_steps,
            tied_wq: true,
            immutable_mem: true,
            dual_tier: true,
            rtc_commit: false,
            commit_chunk: 16,
            commit_bias_init: -3.0, // Paper Sec 5.1 cold-start protection b_0 = -3.0
        }
    }
}

pub(crate) struct RtcZCore {
    pub(crate) cfg: RtcConfig,
    pub(crate) norm_mem: DsParam,
    pub(crate) w_q: DsParam, // Shared Tied-Key projection W_q [d, d]
    pub(crate) w_k_untied: Option<DsParam>, // Only present when cfg.tied_wq == false (Table 9 ablation)
    pub(crate) w_v_mem: DsParam,            // Memory value projection [d, d]
    pub(crate) theta_mem: DsParam,          // QAKS interior key-shift angle [H]
    pub(crate) b_a_mem: DsParam,            // Memory retention bias [H]
    pub(crate) b_b_mem: DsParam,            // Memory write rate bias [H]

    // Dual-Tier persistent anchors + per-tier RMSNorm + learned scalar gates (g_S, g_M)
    pub(crate) k0_z: Option<DsParam>,
    pub(crate) v0_z: Option<DsParam>,
    pub(crate) ws_z: Option<DsParam>,
    pub(crate) bs_z: Option<DsParam>,
    pub(crate) norm_tier_s: DsParam,
    pub(crate) norm_tier_m: Option<DsParam>,
    pub(crate) gates_sm: DsParam, // [2]: g_S, g_M

    // Stationary Z-step working register update (no step embedding e_z!)
    pub(crate) norm_z: DsParam,
    pub(crate) w_uh: DsParam,
    pub(crate) w_ur: DsParam,
    pub(crate) b_u: DsParam,
    pub(crate) w_r: DsParam,

    // Outer post-projection + Sandwich RMSNorm
    pub(crate) w_post: DsParam,
    pub(crate) post_norm_z: DsParam,

    // DeltaLossController (marginal-loss halting predictor) & 3-signal Single-Commit gate
    pub(crate) w_halt: DsParam,     // [d, 1]
    pub(crate) b_halt: DsParam,     // [1]
    pub(crate) w_commit: DsParam,   // [4]: w1*(-dL_hat), w2*(-H_norm), w3*(||h^Z - h^0||_2), b0
    pub(crate) w_v_commit: DsParam, // [d, d]: projects halted h^(Z*) into Tier-B consolidated value space
}

pub(crate) struct RtcStepTape {
    pub(crate) h_in: Buf,
    pub(crate) hz: Buf,
    pub(crate) q_raw: Buf,
    pub(crate) q_hat: Buf,
    // Memory state used at this step (cloned only if mutable ablation; shared ref from ZCoreTape if immutable)
    pub(crate) mut_hz_mem: Option<Buf>,
    pub(crate) mut_k_raw: Option<Buf>,
    pub(crate) mut_k_norm: Option<Buf>,
    pub(crate) mut_k_eff: Option<Buf>,
    pub(crate) mut_k_inv: Option<Buf>,
    pub(crate) mut_v_mem: Option<Buf>,
    pub(crate) df_out: DeltaFlowV11Out,
    pub(crate) s_normed: Buf,
    pub(crate) m_raw: Option<Buf>,
    pub(crate) m_normed: Option<Buf>,
    pub(crate) r_comb: Buf,
    pub(crate) u_gate: Buf,
    pub(crate) r_proj: Buf,
}

#[allow(dead_code)]
pub(crate) struct RtcCommitEvent {
    pub(crate) chunk_idx: usize,
    pub(crate) end_row: usize,
    pub(crate) s1: f32,
    pub(crate) s2: f32,
    pub(crate) s3: f32,
    pub(crate) g_commit: f32,
    pub(crate) tag_k: Vec<f32>, // [d] L2-normalized per head (stop_grad tag)
    pub(crate) h_z_sg: Vec<f32>, // [d] stop_grad halted working register h^(Z*) for 1-chunk TBPTT
    pub(crate) val_v: Vec<f32>, // [d] W_v_commit * h_z_sg
}

#[allow(dead_code)]
pub(crate) struct RtcTape {
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
    pub(crate) chunk_z_schedule: Option<Vec<usize>>,
    pub(crate) h0: Buf,
    pub(crate) hz0: Buf,
    pub(crate) k_raw0: Buf,
    pub(crate) k_norm0: Buf,
    pub(crate) k_eff0: Buf,
    pub(crate) k_inv0: Buf,
    pub(crate) v_mem0: Buf,
    pub(crate) al_mem: Buf,
    pub(crate) be_mem: Buf,
    pub(crate) mp_base_out: Option<Buf>,
    pub(crate) mp_base_tape: Option<MPersistTape>,
    pub(crate) steps: Vec<RtcStepTape>,
    pub(crate) commits: Vec<RtcCommitEvent>,
    pub(crate) h_final: Buf,
    pub(crate) z_proj: Buf,
}

/// Pure causal read-only query against chunk-boundary committed RTC slots (`rtcReadableCommitBlock`):
/// Token `(b, t)` in chunk `c = t / commit_chunk` reads ONLY committed entries from chunks `b_c < c`
/// (`future_leak == 0.0000e0` per Lean Theorem 8!).
pub(crate) fn rtc_commit_readout_fwd(
    q_hat: &Buf,
    commits: &[RtcCommitEvent],
    batch: usize,
    seq_len: usize,
    h: usize,
    hd: usize,
    commit_chunk: usize,
) -> Buf {
    let d = h * hd;
    if commits.is_empty() {
        return Buf::zeros(batch * seq_len * d);
    }
    let qv = q_hat.to_vec();
    let mut out = vec![0.0f32; batch * seq_len * d];
    let scale = 8.0f32;
    let null_logit = 3.0f32;
    let n_cc = (seq_len + commit_chunk - 1) / commit_chunk;

    for b in 0..batch {
        for t in 0..seq_len {
            let cur_c = t / commit_chunk;
            if cur_c == 0 {
                continue;
            }
            let row = b * seq_len + t;
            for hi in 0..h {
                let q_off = row * d + hi * hd;
                // Collect commits for batch `b` with `chunk_idx < cur_c`
                let base_ev = b * n_cc;
                let avail = cur_c.min(n_cc);
                let mut scores = Vec::with_capacity(avail);
                let mut mx = f32::NEG_INFINITY;
                for cc in 0..avail {
                    let idx = base_ev + cc;
                    if idx < commits.len() && commits[idx].g_commit > 0.0 {
                        let tk = &commits[idx].tag_k[hi * hd..(hi + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qv[q_off + j] * tk[j];
                        }
                        let sc = dot * scale;
                        if sc > mx {
                            mx = sc;
                        }
                        scores.push((idx, sc));
                    }
                }
                if scores.is_empty() {
                    continue;
                }
                // Null anchor at cosine = 0.375 (logit 3.0) so unit-L2 tag matches sharpen cleanly while non-matches vanish
                let mx_all = mx.max(null_logit);
                let mut sum_e = (null_logit - mx_all).exp();
                for &(_, sc) in &scores {
                    sum_e += (sc - mx_all).exp();
                }
                for &(idx, sc) in &scores {
                    let w = (sc - mx_all).exp() / sum_e;
                    let gc = commits[idx].g_commit;
                    let vv = &commits[idx].val_v[hi * hd..(hi + 1) * hd];
                    for j in 0..hd {
                        out[q_off + j] += w * gc * vv[j];
                    }
                }
            }
        }
    }
    Buf::from_slice(&out)
}

pub(crate) fn rtc_commit_readout_bwd(
    q_hat: &Buf,
    commits: &[RtcCommitEvent],
    dout: &Buf,
    dw_commit: &mut [f32; 4],
    dval_commits: &mut [Vec<f32>],
    batch: usize,
    seq_len: usize,
    h: usize,
    hd: usize,
    commit_chunk: usize,
) -> Buf {
    let d = h * hd;
    if commits.is_empty() {
        return Buf::zeros(batch * seq_len * d);
    }
    let qv = q_hat.to_vec();
    let dov = dout.to_vec();
    let mut dq = vec![0.0f32; batch * seq_len * d];
    let scale = 8.0f32;
    let null_logit = 3.0f32;
    let n_cc = (seq_len + commit_chunk - 1) / commit_chunk;

    for b in 0..batch {
        for t in 0..seq_len {
            let cur_c = t / commit_chunk;
            if cur_c == 0 {
                continue;
            }
            let row = b * seq_len + t;
            for hi in 0..h {
                let q_off = row * d + hi * hd;
                let base_ev = b * n_cc;
                let avail = cur_c.min(n_cc);
                let mut scores = Vec::with_capacity(avail);
                let mut mx = null_logit;
                for cc in 0..avail {
                    let idx = base_ev + cc;
                    if idx < commits.len() && commits[idx].g_commit > 0.0 {
                        let tk = &commits[idx].tag_k[hi * hd..(hi + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qv[q_off + j] * tk[j];
                        }
                        let sc = dot * scale;
                        if sc > mx {
                            mx = sc;
                        }
                        scores.push((idx, sc));
                    }
                }
                if scores.is_empty() {
                    continue;
                }
                let mut sum_e = (null_logit - mx).exp();
                for &(_, sc) in &scores {
                    sum_e += (sc - mx).exp();
                }
                let mut weights = Vec::with_capacity(scores.len());
                let mut dw_list = Vec::with_capacity(scores.len());
                let mut dot_w_dw = 0.0f32;
                for &(idx, sc) in &scores {
                    let w = (sc - mx).exp() / sum_e;
                    let gc = commits[idx].g_commit;
                    let vv = &commits[idx].val_v[hi * hd..(hi + 1) * hd];
                    let mut d_w = 0.0f32;
                    let mut d_gc = 0.0f32;
                    for j in 0..hd {
                        let dy = dov[q_off + j];
                        d_w += dy * gc * vv[j];
                        d_gc += dy * w * vv[j];
                        dval_commits[idx][hi * hd + j] += dy * w * gc;
                    }
                    let dz_c = d_gc * gc * (1.0 - gc);
                    dw_commit[0] += dz_c * commits[idx].s1;
                    dw_commit[1] += dz_c * commits[idx].s2;
                    dw_commit[2] += dz_c * commits[idx].s3;
                    dw_commit[3] += dz_c;
                    dot_w_dw += w * d_w;
                    weights.push((idx, w));
                    dw_list.push(d_w);
                }
                for ((idx, w), d_w) in weights.into_iter().zip(dw_list.into_iter()) {
                    let dsc = w * (d_w - dot_w_dw) * scale;
                    let tk = &commits[idx].tag_k[hi * hd..(hi + 1) * hd];
                    for j in 0..hd {
                        dq[q_off + j] += dsc * tk[j];
                    }
                }
            }
        }
    }
    Buf::from_slice(&dq)
}

impl RtcZCore {
    pub(crate) fn new(cfg: RtcConfig, d: usize, h: usize, rng: &mut Rng) -> Self {
        let hd = d / h;
        let std_d = 1.0 / (d as f32).sqrt();
        let w_k_untied = if cfg.tied_wq {
            None
        } else {
            Some(DsParam::new(rng.normal_buf(d * d, std_d), 1.0, 1.0))
        };
        let (k0_z, v0_z, ws_z, bs_z, norm_tier_m) = if cfg.dual_tier {
            (
                Some(DsParam::new(init_l2_slots(h, hd, rng), 0.0, 2.0)),
                Some(DsParam::new(
                    rng.normal_buf(h * DS11_SLOTS * hd, 0.04),
                    0.0,
                    2.0,
                )),
                Some(DsParam::new(Buf::from_slice(&vec![1.0f32; h]), 0.0, 2.0)),
                Some(DsParam::new(Buf::from_slice(&vec![-0.3f32; h]), 0.0, 2.0)),
                Some(DsParam::new(Buf::from_slice(&vec![1.0f32; d]), 0.0, 1.0)),
            )
        } else {
            (None, None, None, None, None)
        };
        let gates_init = if cfg.dual_tier {
            vec![0.75f32, 0.45f32]
        } else {
            vec![1.0f32, 0.0f32]
        };
        Self {
            cfg,
            norm_mem: DsParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            w_q: DsParam::new(rng.normal_buf(d * d, std_d), 1.0, 1.0),
            w_k_untied,
            w_v_mem: DsParam::new(rng.normal_buf(d * d, std_d), 1.0, 1.0),
            // +2.8 -> ~84.8 deg QAKS shift so adjacent (u, f(u)) pairs bind cleanly into S_coarse
            theta_mem: DsParam::new(Buf::from_slice(&vec![2.8f32; h]), 0.0, 3.0),
            b_a_mem: DsParam::new(Buf::from_slice(&vec![4.2f32; h]), 0.0, 1.0), // alpha ~ 0.985
            b_b_mem: DsParam::new(Buf::from_slice(&vec![0.0f32; h]), 0.0, 1.0), // beta = 2*alpha*0.5 ~ 0.985
            k0_z,
            v0_z,
            ws_z,
            bs_z,
            norm_tier_s: DsParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            norm_tier_m,
            gates_sm: DsParam::new(Buf::from_slice(&gates_init), 0.0, 2.0),
            norm_z: DsParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            w_uh: DsParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            w_ur: DsParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            b_u: DsParam::new(Buf::from_slice(&vec![0.5f32; d]), 0.0, 1.0),
            w_r: DsParam::new(rng.normal_buf(d * d, std_d), 1.0, 1.0),
            w_post: DsParam::new(rng.normal_buf(d * d, 0.5 * std_d), 1.0, 1.0),
            post_norm_z: DsParam::new(Buf::from_slice(&vec![1.0; d]), 0.0, 1.0),
            w_halt: DsParam::new(rng.normal_buf(d, 0.1 * std_d), 0.0, 2.0),
            b_halt: DsParam::new(Buf::from_slice(&[0.2f32]), 0.0, 2.0),
            w_commit: DsParam::new(
                Buf::from_slice(&[1.0f32, 1.0f32, 1.5f32, cfg.commit_bias_init]),
                0.0,
                3.0,
            ),
            w_v_commit: DsParam::new(rng.normal_buf(d * d, std_d), 1.0, 2.0),
        }
    }

    pub(crate) fn collect_params<'a>(&'a self, out: &mut Vec<&'a DsParam>) {
        out.push(&self.norm_mem);
        out.push(&self.w_q);
        if let Some(ref p) = self.w_k_untied {
            out.push(p);
        }
        out.push(&self.w_v_mem);
        out.push(&self.theta_mem);
        out.push(&self.b_a_mem);
        out.push(&self.b_b_mem);
        if let Some(ref p) = self.k0_z {
            out.push(p);
        }
        if let Some(ref p) = self.v0_z {
            out.push(p);
        }
        if let Some(ref p) = self.ws_z {
            out.push(p);
        }
        if let Some(ref p) = self.bs_z {
            out.push(p);
        }
        out.push(&self.norm_tier_s);
        if let Some(ref p) = self.norm_tier_m {
            out.push(p);
        }
        out.push(&self.gates_sm);
        out.push(&self.norm_z);
        out.push(&self.w_uh);
        out.push(&self.w_ur);
        out.push(&self.b_u);
        out.push(&self.w_r);
        out.push(&self.w_post);
        out.push(&self.post_norm_z);
        out.push(&self.w_halt);
        out.push(&self.b_halt);
        out.push(&self.w_commit);
        out.push(&self.w_v_commit);
    }

    pub(crate) fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut DsParam>) {
        out.push(&mut self.norm_mem);
        out.push(&mut self.w_q);
        if let Some(ref mut p) = self.w_k_untied {
            out.push(p);
        }
        out.push(&mut self.w_v_mem);
        out.push(&mut self.theta_mem);
        out.push(&mut self.b_a_mem);
        out.push(&mut self.b_b_mem);
        if let Some(ref mut p) = self.k0_z {
            out.push(p);
        }
        if let Some(ref mut p) = self.v0_z {
            out.push(p);
        }
        if let Some(ref mut p) = self.ws_z {
            out.push(p);
        }
        if let Some(ref mut p) = self.bs_z {
            out.push(p);
        }
        out.push(&mut self.norm_tier_s);
        if let Some(ref mut p) = self.norm_tier_m {
            out.push(p);
        }
        out.push(&mut self.gates_sm);
        out.push(&mut self.norm_z);
        out.push(&mut self.w_uh);
        out.push(&mut self.w_ur);
        out.push(&mut self.b_u);
        out.push(&mut self.w_r);
        out.push(&mut self.w_post);
        out.push(&mut self.post_norm_z);
        out.push(&mut self.w_halt);
        out.push(&mut self.b_halt);
        out.push(&mut self.w_commit);
        out.push(&mut self.w_v_commit);
    }

    pub(crate) fn predict_delta_loss(&self, h_z: &Buf, rows: usize, d: usize) -> Vec<f32> {
        let raw = backend::linear(h_z, &self.w_halt.w, rows, d, 1).to_vec();
        let b0 = self.b_halt.w.to_vec()[0];
        raw.into_iter()
            .map(|v| {
                let z = v + b0;
                if z > 20.0 {
                    z
                } else {
                    (1.0 + z.exp()).ln()
                }
            })
            .collect()
    }

    pub(crate) fn forward(
        &self,
        h0: &Buf,
        batch: usize,
        seq_len: usize,
        d: usize,
        h: usize,
        z_override: Option<usize>,
        chunk_z_schedule: Option<&[usize]>, // optional per-commit-chunk Z* schedule (e.g. [4, 1] for RTC memoization test!)
        keep_tape: bool,
    ) -> (Buf, Option<RtcTape>) {
        let z_steps = z_override.unwrap_or(self.cfg.z_steps);
        if z_steps == 0 {
            return (clone_buf(h0), None);
        }
        let rows = batch * seq_len;
        let hd = d / h;
        let ug = unit_l2_gamma(hd);

        // 1. Build immutable memory (S_coarse, M_persist) once from clean h0
        let hz0 = backend::rmsnorm(h0, &self.norm_mem.w, rows, d, 1e-6);
        let wk_ref = if self.cfg.tied_wq {
            &self.w_q.w
        } else {
            &self.w_k_untied.as_ref().unwrap().w
        };
        let k_raw0 = backend::linear(&hz0, wk_ref, rows, d, d);
        let k_norm0 = backend::rmsnorm(&k_raw0, &ug, rows * h, hd, 1e-6);
        let (k_eff0, k_inv0) = backend::ds11_qaks_shift_fwd(
            &k_norm0,
            &k_norm0,
            &self.theta_mem.w,
            batch,
            seq_len,
            h,
            hd,
        );
        let v_mem0 = backend::linear(&hz0, &self.w_v_mem.w, rows, d, d);

        let zeros_rh = Buf::zeros(rows * h);
        let al_mem = backend::sigmoid_bias(&zeros_rh, &self.b_a_mem.w, rows, h);
        let be_mem = backend::sigmoid_bias(&zeros_rh, &self.b_b_mem.w, rows, h);

        let (mp_base_out, mp_base_tape) = if self.cfg.dual_tier {
            let (mo, mt) = backend::ds11_mpersist_fwd(
                &k_norm0,
                &k_eff0,
                &v_mem0,
                &self.k0_z.as_ref().unwrap().w,
                &self.v0_z.as_ref().unwrap().w,
                &self.ws_z.as_ref().unwrap().w,
                &self.bs_z.as_ref().unwrap().w,
                None,
                1.0,
                batch,
                seq_len,
                h,
                hd,
            );
            (Some(mo), Some(mt))
        } else {
            (None, None)
        };

        let gsm = self.gates_sm.w.to_vec();
        let g_s = gsm[0];
        let g_m = if self.cfg.dual_tier { gsm[1] } else { 0.0 };

        // Precompute RTC commit events if rtc_commit is enabled and z_steps >= 2 (or chunk_z_schedule provided)
        // Two-pass causal chunk simulation when rtc_commit is enabled:
        //   Chunk c runs up to z_c, commits (tag_c, val_c) at end of chunk c if z_c >= 2,
        //   making it strictly readable to chunks c' > c (`rtcReadableCommitBlock`).
        let cc_len = self.cfg.commit_chunk.max(4);
        let n_cc = (seq_len + cc_len - 1) / cc_len;
        let mut commits: Vec<RtcCommitEvent> = Vec::new();

        if self.cfg.rtc_commit && self.cfg.dual_tier && n_cc >= 2 {
            // Initialize empty slots for (b, cc)
            let wc = self.w_commit.w.to_vec();
            let h0_vec = h0.to_vec();
            // Run causal chunk-by-chunk forward to populate strictly causal chunk-boundary commits
            // Note: because commit_readout for chunk `cc` only reads `chunk_idx < cc`, we can
            // populate `commits` chunk-by-chunk for `cc = 0 .. n_cc - 1`!
            for _ in 0..(batch * n_cc) {
                commits.push(RtcCommitEvent {
                    chunk_idx: 0,
                    end_row: 0,
                    s1: 0.0,
                    s2: 0.0,
                    s3: 0.0,
                    g_commit: 0.0,
                    tag_k: vec![0.0; d],
                    h_z_sg: vec![0.0; d],
                    val_v: vec![0.0; d],
                });
            }
            for cc in 0..(n_cc - 1) {
                let z_cc = chunk_z_schedule
                    .and_then(|sch| sch.get(cc).copied())
                    .unwrap_or(z_steps);
                if z_cc < 2 {
                    continue;
                }
                let mut h_cur = clone_buf(h0);
                let mut q1_vec = Vec::new();
                for z in 1..=z_cc {
                    let hz = backend::rmsnorm(&h_cur, &self.norm_z.w, rows, d, 1e-6);
                    let q_raw = backend::linear(&hz, &self.w_q.w, rows, d, d);
                    let q_hat = backend::rmsnorm(&q_raw, &ug, rows * h, hd, 1e-6);
                    if z == 1 {
                        q1_vec = q_hat.to_vec();
                    }
                    let df_z = backend::ds11_deltaflow_fwd(
                        &q_hat, &k_eff0, &v_mem0, &al_mem, &be_mem, None, None, batch, seq_len, h,
                        hd,
                    );
                    let s_n = backend::rmsnorm(&df_z.out, &self.norm_tier_s.w, rows, d, 1e-6);
                    let c_ro =
                        rtc_commit_readout_fwd(&q_hat, &commits, batch, seq_len, h, hd, cc_len);
                    let m_sum = backend::axpy(mp_base_out.as_ref().unwrap(), &c_ro, 1.0);
                    let m_n = backend::rmsnorm(
                        &m_sum,
                        &self.norm_tier_m.as_ref().unwrap().w,
                        rows,
                        d,
                        1e-6,
                    );
                    let mut r_c = Buf::zeros(rows * d);
                    r_c = backend::axpy(&r_c, &s_n, g_s);
                    r_c = backend::axpy(&r_c, &m_n, g_m);

                    let uh = backend::linear(&h_cur, &self.w_uh.w, rows, d, d);
                    let ur = backend::linear(&r_c, &self.w_ur.w, rows, d, d);
                    let u_pre = backend::axpy(&uh, &ur, 1.0);
                    let u_gate = backend::sigmoid_bias(&u_pre, &self.b_u.w, rows, d);
                    let r_proj = backend::linear(&r_c, &self.w_r.w, rows, d, d);
                    let h_next_c = gated_lerp_fwd(&h_cur, &r_proj, &u_gate);
                    h_cur = if let Some(sch) = chunk_z_schedule {
                        mask_halted_chunks(&h_cur, &h_next_c, sch, z, batch, seq_len, cc_len, d)
                    } else {
                        h_next_c
                    };
                }
                let dl_pred = self.predict_delta_loss(&h_cur, rows, d);
                let v_comm_all = backend::linear(&h_cur, &self.w_v_commit.w, rows, d, d).to_vec();
                let h_cur_vec = h_cur.to_vec();

                for b in 0..batch {
                    let t_end = ((cc + 1) * cc_len - 1).min(seq_len - 1);
                    let end_row = b * seq_len + t_end;
                    let s1 = -dl_pred[end_row];
                    // Normalized L2 energy dispersion proxy for predictive certainty
                    let mut disp2 = 0.0f32;
                    let mut energy2 = 1e-6f32;
                    for j in 0..d {
                        let hj = h_cur_vec[end_row * d + j];
                        let diff = hj - h0_vec[end_row * d + j];
                        disp2 += diff * diff;
                        energy2 += hj * hj;
                    }
                    let s2 = -(1.0 / (energy2 / d as f32).sqrt()).min(2.0);
                    let s3 = (disp2 / d as f32).sqrt();
                    let logit_c = wc[0] * s1 + wc[1] * s2 + wc[2] * s3 + wc[3];
                    let g_c = 1.0 / (1.0 + (-logit_c).exp());
                    let idx = b * n_cc + cc;
                    commits[idx] = RtcCommitEvent {
                        chunk_idx: cc,
                        end_row,
                        s1,
                        s2,
                        s3,
                        g_commit: g_c,
                        tag_k: q1_vec[end_row * d..(end_row + 1) * d].to_vec(),
                        h_z_sg: h_cur_vec[end_row * d..(end_row + 1) * d].to_vec(),
                        val_v: v_comm_all[end_row * d..(end_row + 1) * d].to_vec(),
                    };
                }
            }
        }

        // 2. Main Z-iteration loop (recording full analytical tape)
        let mut h_cur = clone_buf(h0);
        let mut steps = if keep_tape {
            Vec::with_capacity(z_steps)
        } else {
            Vec::new()
        };

        // Optional per-token halting mask if chunk_z_schedule specifies different Z per chunk
        for z in 1..=z_steps {
            let h_in = clone_buf(&h_cur);
            let hz = backend::rmsnorm(&h_in, &self.norm_z.w, rows, d, 1e-6);
            let q_raw = backend::linear(&hz, &self.w_q.w, rows, d, d);
            let q_hat = backend::rmsnorm(&q_raw, &ug, rows * h, hd, 1e-6);

            let (df_out, mut_hz_mem, mut_k_raw, mut_k_norm, mut_k_eff, mut_k_inv, mut_v_mem) =
                if self.cfg.immutable_mem || z == 1 {
                    let dfo = backend::ds11_deltaflow_fwd(
                        &q_hat, &k_eff0, &v_mem0, &al_mem, &be_mem, None, None, batch, seq_len, h,
                        hd,
                    );
                    (dfo, None, None, None, None, None, None)
                } else {
                    // Table 9 ablation cell: Recomputed / Mutable S from current h_{z-1}
                    let hzm = backend::rmsnorm(&h_in, &self.norm_mem.w, rows, d, 1e-6);
                    let kr = backend::linear(&hzm, wk_ref, rows, d, d);
                    let kn = backend::rmsnorm(&kr, &ug, rows * h, hd, 1e-6);
                    let (ke, ki) = backend::ds11_qaks_shift_fwd(
                        &kn,
                        &kn,
                        &self.theta_mem.w,
                        batch,
                        seq_len,
                        h,
                        hd,
                    );
                    let vm = backend::linear(&hzm, &self.w_v_mem.w, rows, d, d);
                    let dfo = backend::ds11_deltaflow_fwd(
                        &q_hat, &ke, &vm, &al_mem, &be_mem, None, None, batch, seq_len, h, hd,
                    );
                    (
                        dfo,
                        Some(hzm),
                        Some(kr),
                        Some(kn),
                        Some(ke),
                        Some(ki),
                        Some(vm),
                    )
                };

            let s_normed = backend::rmsnorm(&df_out.out, &self.norm_tier_s.w, rows, d, 1e-6);
            let (m_raw, m_normed, r_comb) = if self.cfg.dual_tier {
                let c_ro = rtc_commit_readout_fwd(&q_hat, &commits, batch, seq_len, h, hd, cc_len);
                let mr = backend::axpy(mp_base_out.as_ref().unwrap(), &c_ro, 1.0);
                let mn =
                    backend::rmsnorm(&mr, &self.norm_tier_m.as_ref().unwrap().w, rows, d, 1e-6);
                let mut rc = Buf::zeros(rows * d);
                rc = backend::axpy(&rc, &s_normed, g_s);
                rc = backend::axpy(&rc, &mn, g_m);
                (Some(mr), Some(mn), rc)
            } else {
                let mut rc = Buf::zeros(rows * d);
                rc = backend::axpy(&rc, &s_normed, g_s);
                (None, None, rc)
            };

            let uh = backend::linear(&h_in, &self.w_uh.w, rows, d, d);
            let ur = backend::linear(&r_comb, &self.w_ur.w, rows, d, d);
            let u_pre = backend::axpy(&uh, &ur, 1.0);
            let u_gate = backend::sigmoid_bias(&u_pre, &self.b_u.w, rows, d);
            let r_proj = backend::linear(&r_comb, &self.w_r.w, rows, d, d);
            let mut h_next = gated_lerp_fwd(&h_in, &r_proj, &u_gate);

            if let Some(sch) = chunk_z_schedule {
                h_next = mask_halted_chunks(&h_in, &h_next, sch, z, batch, seq_len, cc_len, d);
            }

            if keep_tape {
                steps.push(RtcStepTape {
                    h_in,
                    hz,
                    q_raw,
                    q_hat,
                    mut_hz_mem,
                    mut_k_raw,
                    mut_k_norm,
                    mut_k_eff,
                    mut_k_inv,
                    mut_v_mem,
                    df_out,
                    s_normed,
                    m_raw,
                    m_normed,
                    r_comb,
                    u_gate,
                    r_proj,
                });
            }
            h_cur = h_next;
        }

        let z_proj = backend::linear(&h_cur, &self.w_post.w, rows, d, d);
        let z_sand = backend::rmsnorm(&z_proj, &self.post_norm_z.w, rows, d, 1e-6);
        let x_out = backend::axpy(h0, &z_sand, 1.0);

        let tape = if keep_tape {
            Some(RtcTape {
                batch,
                seq_len,
                chunk_z_schedule: chunk_z_schedule.map(|s| s.to_vec()),
                h0: clone_buf(h0),
                hz0,
                k_raw0,
                k_norm0,
                k_eff0,
                k_inv0,
                v_mem0,
                al_mem,
                be_mem,
                mp_base_out,
                mp_base_tape,
                steps,
                commits,
                h_final: h_cur,
                z_proj,
            })
        } else {
            None
        };

        (x_out, tape)
    }
}
