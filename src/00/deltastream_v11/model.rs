#[allow(unused_imports)]
use super::*;

// =============================================================================
// Complete DeltaStream v1.1 Sequence Model (X x Y x Z + RTC)
// =============================================================================

#[allow(dead_code)]
pub struct DeltaStreamV11Model {
    pub in_vocab: usize,
    pub out_vocab: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub hourglass_s4: bool,
    pub(crate) emb: DsParam,
    pub(crate) blocks: Vec<DsBlock>,
    pub(crate) rtc: Option<RtcZCore>,
    pub(crate) norm_f: DsParam,
    pub(crate) head_w: DsParam,
}

pub struct DsModelTape {
    pub(crate) entry_tapes: Vec<DsBlockTape>,
    pub(crate) coarse_tapes: Vec<DsBlockTape>,
    pub(crate) exit_tapes: Vec<DsBlockTape>,
    pub(crate) x_skip_hg: Option<Buf>,
    pub(crate) rtc_tape: Option<RtcTape>,
    pub(crate) x_pre_nf: Buf,
    pub(crate) x_f: Buf,
}

impl DeltaStreamV11Model {
    pub fn new(
        in_vocab: usize,
        out_vocab: usize,
        dim: usize,
        n_heads: usize,
        tiers: &[(DsTier, usize)],
        hourglass_s4: bool,
        rtc_cfg: Option<RtcConfig>,
        seed: u64,
    ) -> Self {
        assert_eq!(dim % n_heads, 0);
        let head_dim = dim / n_heads;
        let mut rng = Rng::new(seed);
        let std_d = 1.0 / (dim as f32).sqrt();
        let n_layers = tiers.len();

        let emb = DsParam::new(rng.normal_buf(in_vocab * dim, 0.05), 1.0, 1.0);
        let mut blocks = Vec::with_capacity(n_layers);
        for &(tier, ffn_d) in tiers {
            blocks.push(DsBlock::new(tier, dim, n_heads, n_layers, ffn_d, &mut rng));
        }
        let rtc = rtc_cfg.map(|rc| RtcZCore::new(rc, dim, n_heads, &mut rng));
        let norm_f = DsParam::new(Buf::from_slice(&vec![1.0; dim]), 0.0, 1.0);
        let head_w = DsParam::new(rng.normal_buf(dim * out_vocab, std_d), 1.0, 1.0);

        Self {
            in_vocab,
            out_vocab,
            dim,
            n_heads,
            head_dim,
            hourglass_s4,
            emb,
            blocks,
            rtc,
            norm_f,
            head_w,
        }
    }

    pub fn param_count(&self) -> usize {
        let mut params = Vec::new();
        params.push(&self.emb);
        for b in &self.blocks {
            b.collect_params(&mut params);
        }
        if let Some(ref r) = self.rtc {
            r.collect_params(&mut params);
        }
        params.push(&self.norm_f);
        params.push(&self.head_w);
        params.into_iter().map(|p| p.w.len()).sum()
    }

    /// Exact O(1) inference state footprint in bytes (BF16 = 2 bytes/element), excluding KV cache (`kv_layers = 0`).
    pub fn o1_state_bytes_bf16(&self) -> usize {
        let h = self.n_heads;
        let hd = self.head_dim;
        let mut elems = 0usize;
        for b in &self.blocks {
            match b.tier {
                DsTier::DeltaFlow { .. } => {
                    elems += h * hd * hd + 3 * 3 * self.dim; // S [H, HD, HD] + ShortConv k=4 state (3 lags)
                }
                DsTier::SynapseCore => {
                    elems += h * hd * hd + 3 * 3 * self.dim; // W [H, HD, HD] + ShortConv k=4 state
                }
                DsTier::MPersist { .. } => {
                    elems += 2 * h * DS11_SLOTS * hd + h * DS11_SLOTS; // (K_s, V_s, occ_s), N_s = 64
                }
            }
        }
        if let Some(ref r) = self.rtc {
            elems += h * hd * hd; // S_coarse
            if r.cfg.dual_tier {
                elems += 2 * h * DS11_SLOTS * hd; // M_persist
            }
        }
        elems * 2 // BF16 bytes
    }

    pub fn zero_grad(&mut self) {
        let mut params = Vec::new();
        params.push(&mut self.emb);
        for b in &mut self.blocks {
            b.collect_params_mut(&mut params);
        }
        if let Some(ref mut r) = self.rtc {
            r.collect_params_mut(&mut params);
        }
        params.push(&mut self.norm_f);
        params.push(&mut self.head_w);
        for p in params {
            p.zero_grad();
        }
    }

    pub fn forward_eval(&self, tokens: &[usize], batch: usize, seq_len: usize) -> Buf {
        let (logits, _) = self.forward_mode(tokens, batch, seq_len, None, None, false);
        logits
    }

    pub fn forward_eval_z(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        z_override: Option<usize>,
        chunk_z_schedule: Option<&[usize]>,
    ) -> Buf {
        let (logits, _) =
            self.forward_mode(tokens, batch, seq_len, z_override, chunk_z_schedule, false);
        logits
    }

    pub fn forward_mode(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        z_override: Option<usize>,
        chunk_z_schedule: Option<&[usize]>,
        keep_tape: bool,
    ) -> (Buf, Option<DsModelTape>) {
        let rows = batch * seq_len;
        let d = self.dim;
        let h = self.n_heads;
        let mut x = backend::embed_lookup(&self.emb.w, tokens, d);

        let use_hg =
            self.hourglass_s4 && self.blocks.len() >= 5 && seq_len >= 8 && seq_len % 4 == 0;
        let mut entry_tapes = Vec::new();
        let mut coarse_tapes = Vec::new();
        let mut exit_tapes = Vec::new();
        let mut x_skip_hg = None;

        if use_hg {
            let outer = 2usize;
            let n_total = self.blocks.len();
            let mut df_ckpt: Option<Buf> = None;
            for blk in &self.blocks[..outer] {
                let (xn, ck, tp) =
                    blk.forward(&x, df_ckpt.as_ref(), batch, seq_len, d, h, keep_tape);
                x = xn;
                df_ckpt = ck;
                if let Some(t) = tp {
                    entry_tapes.push(t);
                }
            }
            let x_skip = clone_buf(&x);
            let mut xc = hourglass_downsample_s4_fwd(&x, batch, seq_len, d);
            let tc = seq_len / 4;
            let mut df_ckpt_c: Option<Buf> = None;
            for blk in &self.blocks[outer..n_total - outer] {
                let (xn, ck, tp) = blk.forward(&xc, df_ckpt_c.as_ref(), batch, tc, d, h, keep_tape);
                xc = xn;
                df_ckpt_c = ck;
                if let Some(t) = tp {
                    coarse_tapes.push(t);
                }
            }
            let x_up = hourglass_shifted_upsample_s4_fwd(&xc, batch, seq_len, d);
            x = backend::axpy(&x_skip, &x_up, 1.0);
            if keep_tape {
                x_skip_hg = Some(x_skip);
            }

            let mut df_ckpt_exit: Option<Buf> = None;
            for blk in &self.blocks[n_total - outer..] {
                let (xn, ck, tp) =
                    blk.forward(&x, df_ckpt_exit.as_ref(), batch, seq_len, d, h, keep_tape);
                x = xn;
                df_ckpt_exit = ck;
                if let Some(t) = tp {
                    exit_tapes.push(t);
                }
            }
        } else {
            let mut df_ckpt: Option<Buf> = None;
            for blk in &self.blocks {
                let (xn, ck, tp) =
                    blk.forward(&x, df_ckpt.as_ref(), batch, seq_len, d, h, keep_tape);
                x = xn;
                df_ckpt = ck;
                if let Some(t) = tp {
                    entry_tapes.push(t);
                }
            }
        }

        let rtc_tape = if let Some(ref rtc) = self.rtc {
            let (xr, rt) = rtc.forward(
                &x,
                batch,
                seq_len,
                d,
                h,
                z_override,
                chunk_z_schedule,
                keep_tape,
            );
            x = xr;
            rt
        } else {
            None
        };

        let x_f = backend::rmsnorm(&x, &self.norm_f.w, rows, d, 1e-6);
        let logits = backend::linear(&x_f, &self.head_w.w, rows, d, self.out_vocab);

        let tape = if keep_tape {
            Some(DsModelTape {
                entry_tapes,
                coarse_tapes,
                exit_tapes,
                x_skip_hg,
                rtc_tape,
                x_pre_nf: x,
                x_f,
            })
        } else {
            None
        };
        (logits, tape)
    }

    pub fn backward(
        &mut self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        dlogits: &Buf,
        tp: &DsModelTape,
    ) {
        let rows = batch * seq_len;
        let d = self.dim;
        let h = self.n_heads;

        let dx_f = backend::linear_backward(
            dlogits,
            &tp.x_f,
            &self.head_w.w,
            &mut self.head_w.g,
            rows,
            d,
            self.out_vocab,
        );
        let mut dx = backend::rmsnorm_backward(
            &tp.x_pre_nf,
            &self.norm_f.w,
            &dx_f,
            &mut self.norm_f.g,
            rows,
            d,
            1e-6,
        );

        if let (Some(ref mut rtc), Some(ref rt)) = (&mut self.rtc, &tp.rtc_tape) {
            // Optional stop-grad training of DeltaLossController halting predictor
            if rt.steps.len() >= 1 {
                let dl_pred = rtc.predict_delta_loss(&rt.h_final, rows, d);
                let h0_v = rt.h0.to_vec();
                let hf_v = rt.h_final.to_vec();
                let mut d_wh = rtc.w_halt.g.to_vec();
                let mut d_bh = rtc.b_halt.g.to_vec();
                let inv_r = 0.05f32 / (rows.max(1) as f32);
                for r in 0..rows {
                    let mut disp = 0.0f32;
                    for j in 0..d {
                        let df = hf_v[r * d + j] - h0_v[r * d + j];
                        disp += df * df;
                    }
                    let target_dl = (disp / d as f32).sqrt();
                    let pred = dl_pred[r];
                    let sig = 1.0 - (-pred).exp();
                    let g = 2.0 * (pred - target_dl) * sig * inv_r;
                    d_bh[0] += g;
                    for j in 0..d {
                        d_wh[j] += g * hf_v[r * d + j];
                    }
                }
                rtc.w_halt.g = Buf::from_slice(&d_wh);
                rtc.b_halt.g = Buf::from_slice(&d_bh);
            }
            dx = rtc.backward(&dx, rt, d, h);
        }

        if tp.x_skip_hg.is_some() {
            let outer = 2usize;
            let n_total = self.blocks.len();
            let mut ds_next: Option<Buf> = None;
            for (idx, blk) in self.blocks[n_total - outer..].iter_mut().enumerate().rev() {
                let (dx_prev, dsc) = blk.backward(&dx, &tp.exit_tapes[idx], ds_next.as_ref(), d, h);
                dx = dx_prev;
                ds_next = dsc;
            }
            let dxc_up = hourglass_shifted_upsample_s4_bwd(&dx, batch, seq_len, d);
            let mut dxc = dxc_up;
            let mut ds_next_c: Option<Buf> = None;
            for (idx, blk) in self.blocks[outer..n_total - outer]
                .iter_mut()
                .enumerate()
                .rev()
            {
                let (dx_prev, dsc) =
                    blk.backward(&dxc, &tp.coarse_tapes[idx], ds_next_c.as_ref(), d, h);
                dxc = dx_prev;
                ds_next_c = dsc;
            }
            let dx_down = hourglass_downsample_s4_bwd(&dxc, batch, seq_len, d);
            dx = backend::axpy(&dx, &dx_down, 1.0);

            let mut ds_next_e: Option<Buf> = None;
            for (idx, blk) in self.blocks[..outer].iter_mut().enumerate().rev() {
                let (dx_prev, dsc) =
                    blk.backward(&dx, &tp.entry_tapes[idx], ds_next_e.as_ref(), d, h);
                dx = dx_prev;
                ds_next_e = dsc;
            }
        } else {
            let mut ds_next: Option<Buf> = None;
            for (idx, blk) in self.blocks.iter_mut().enumerate().rev() {
                let (dx_prev, dsc) =
                    blk.backward(&dx, &tp.entry_tapes[idx], ds_next.as_ref(), d, h);
                dx = dx_prev;
                ds_next = dsc;
            }
        }

        backend::embed_backward(&dx, tokens, &mut self.emb.g, d);
    }

    pub fn step(&mut self, lr: f32, wd: f32, step: usize) -> f32 {
        let mut grad_refs: Vec<&Buf> = Vec::new();
        grad_refs.push(&self.emb.g);
        let mut block_params = Vec::new();
        for b in &self.blocks {
            b.collect_params(&mut block_params);
        }
        if let Some(ref r) = self.rtc {
            r.collect_params(&mut block_params);
        }
        for p in &block_params {
            grad_refs.push(&p.g);
        }
        grad_refs.push(&self.norm_f.g);
        grad_refs.push(&self.head_w.g);

        let gnorm = backend::global_grad_norm(&grad_refs, 1.0);
        let gscale = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 };
        drop(block_params);

        let mut mut_params = Vec::new();
        mut_params.push(&mut self.emb);
        for b in &mut self.blocks {
            b.collect_params_mut(&mut mut_params);
        }
        if let Some(ref mut r) = self.rtc {
            r.collect_params_mut(&mut mut_params);
        }
        mut_params.push(&mut self.norm_f);
        mut_params.push(&mut self.head_w);

        for p in mut_params {
            p.step(lr, wd, step, gscale);
        }
        gnorm
    }

    pub fn train_step_masked(
        &mut self,
        tokens: &[usize],
        targets: &[Option<usize>],
        batch: usize,
        seq_len: usize,
        lr: f32,
        step: usize,
        z_override: Option<usize>,
        chunk_z_schedule: Option<&[usize]>,
    ) -> (f32, f32) {
        self.zero_grad();
        let (logits, tape_opt) =
            self.forward_mode(tokens, batch, seq_len, z_override, chunk_z_schedule, true);
        let lv = logits.to_vec();
        let v = self.out_vocab;
        let rows = batch * seq_len;
        let mut dlogits = vec![0.0f32; rows * v];
        let mut loss = 0.0f32;
        let mut correct = 0usize;
        let mut count = 0usize;
        for i in 0..rows {
            if let Some(tgt) = targets[i] {
                let row = &lv[i * v..(i + 1) * v];
                let mut mx = f32::NEG_INFINITY;
                let mut argm = 0usize;
                for (c, &val) in row.iter().enumerate() {
                    if val > mx {
                        mx = val;
                        argm = c;
                    }
                }
                if argm == tgt {
                    correct += 1;
                }
                let mut sum_e = 0.0f32;
                for &val in row {
                    sum_e += (val - mx).exp();
                }
                let log_z = mx + sum_e.ln();
                loss += log_z - row[tgt];
                count += 1;
                for c in 0..v {
                    let p = (row[c] - log_z).exp();
                    dlogits[i * v + c] = p - if c == tgt { 1.0 } else { 0.0 };
                }
            }
        }
        let inv = 1.0 / (count.max(1) as f32);
        for val in &mut dlogits {
            *val *= inv;
        }
        let dlogits_buf = Buf::from_slice(&dlogits);
        self.backward(
            tokens,
            batch,
            seq_len,
            &dlogits_buf,
            tape_opt.as_ref().unwrap(),
        );
        let _gnorm = self.step(lr, 0.01, step);
        (loss * inv, correct as f32 / count.max(1) as f32)
    }

    pub fn eval_masked_z(
        &self,
        tokens: &[usize],
        targets: &[Option<usize>],
        batch: usize,
        seq_len: usize,
        z_override: Option<usize>,
        chunk_z_schedule: Option<&[usize]>,
    ) -> f32 {
        let logits = self.forward_eval_z(tokens, batch, seq_len, z_override, chunk_z_schedule);
        let lv = logits.to_vec();
        let v = self.out_vocab;
        let mut correct = 0usize;
        let mut count = 0usize;
        for (i, tgt_opt) in targets.iter().enumerate() {
            if let Some(tgt) = *tgt_opt {
                let row = &lv[i * v..(i + 1) * v];
                let mut mx = f32::NEG_INFINITY;
                let mut argm = 0usize;
                for (c, &val) in row.iter().enumerate() {
                    if val > mx {
                        mx = val;
                        argm = c;
                    }
                }
                if argm == tgt {
                    correct += 1;
                }
                count += 1;
            }
        }
        correct as f32 / count.max(1) as f32
    }
}

// =============================================================================
// Standard Layer Schedules for DeltaStream v1.1
// =============================================================================

pub fn make_deltaflow_schedule(
    n_layers: usize,
    d: usize,
    h: usize,
    qaks_mode: u8,
) -> Vec<(DsTier, usize)> {
    (0..n_layers)
        .map(|l| {
            let tier = DsTier::DeltaFlow {
                qaks_mode,
                use_stateflow: l > 0,
            };
            (tier, ds_iso_ffn_d(tier, d, h, 4))
        })
        .collect()
}

/// DeltaStream v1.1 Three-Tier Schedule (~67-75% DeltaFlow + interleaved SynapseCore + MPersist)
pub fn make_ds11_3tier_schedule(
    n_layers: usize,
    d: usize,
    h: usize,
    qaks_mode: u8,
) -> Vec<(DsTier, usize)> {
    let sc_idx = (n_layers / 2).saturating_sub(1);
    let mp_idx = n_layers.saturating_sub(2).max(sc_idx + 1).min(n_layers - 1);
    let mut seen_df = false;
    (0..n_layers)
        .map(|l| {
            let tier = if n_layers >= 3 && l == sc_idx {
                DsTier::SynapseCore
            } else if n_layers >= 2 && l == mp_idx {
                DsTier::MPersist { qaks_mode: 1 }
            } else {
                let sf = seen_df;
                seen_df = true;
                DsTier::DeltaFlow {
                    qaks_mode,
                    use_stateflow: sf,
                }
            };
            (tier, ds_iso_ffn_d(tier, d, h, 4))
        })
        .collect()
}
