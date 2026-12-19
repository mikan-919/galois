#[allow(unused_imports)]
use super::*;

// =============================================================================
// Full MesMoeLM Model (Supports Pure MesMoe, SWA + MesMoe Hybrid, & Looped-MesMoe)
// =============================================================================

pub struct MesMoeLM {
    pub in_vocab: usize,
    pub out_vocab: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub(crate) emb: MoeParam,
    pub(crate) blocks: Vec<MesMoeBlock>,
    pub(crate) looped: Option<LoopedMesMoeCore>,
    pub(crate) norm_f: MoeParam,
    pub(crate) head_w: MoeParam,
}

pub struct MesMoeModelTape {
    pub(crate) block_tapes: Vec<MoeBlockTape>,
    pub(crate) looped_tape: Option<LoopedMoeTape>,
    pub(crate) x_pre_nf: Buf,
    pub(crate) x_f: Buf,
}

impl MesMoeLM {
    pub fn new(
        in_vocab: usize,
        out_vocab: usize,
        dim: usize,
        n_heads: usize,
        layers: &[(MoeLayerSpec, usize)],
        looped_cfg: Option<LoopedMoeConfig>,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let std_d = 1.0 / (dim as f32).sqrt();
        let n_layers = layers.len();
        let emb = MoeParam::new(rng.normal_buf(in_vocab * dim, 0.05), 1.0, 1.0);
        let mut blocks = Vec::with_capacity(n_layers);
        for &(spec, ffn_d) in layers {
            blocks.push(MesMoeBlock::new(
                spec, dim, n_heads, n_layers, ffn_d, &mut rng,
            ));
        }
        let looped = looped_cfg.map(|lc| LoopedMesMoeCore::new(lc, dim, &mut rng));
        let norm_f = MoeParam::new(Buf::from_slice(&vec![1.0; dim]), 0.0, 1.0);
        let head_w = MoeParam::new(rng.normal_buf(dim * out_vocab, std_d), 1.0, 1.0);
        Self {
            in_vocab,
            out_vocab,
            dim,
            n_heads,
            emb,
            blocks,
            looped,
            norm_f,
            head_w,
        }
    }

    pub fn param_count(&self) -> usize {
        let mut ps = Vec::new();
        ps.push(&self.emb);
        for b in &self.blocks {
            b.collect_params(&mut ps);
        }
        if let Some(ref lp) = self.looped {
            lp.collect_params(&mut ps);
        }
        ps.push(&self.norm_f);
        ps.push(&self.head_w);
        ps.into_iter().map(|p| p.w.len()).sum()
    }

    pub fn o1_state_bytes_bf16(&self) -> usize {
        let d = self.dim;
        let mut bytes = 0usize;
        for b in &self.blocks {
            match b.spec {
                MoeLayerSpec::Swa { window } => {
                    bytes += 2 * window * d * 2;
                }
                MoeLayerSpec::MesMoe {
                    chunk_kv,
                    cap_kv,
                    cap_tpr,
                    use_tpr_bank,
                    half_tpr,
                    ..
                } => {
                    let d_kv = d;
                    let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 {
                        64
                    } else {
                        32
                    };
                    let h_kv = d_kv / hd_kv;
                    let d_tpr = if half_tpr { d / 2 } else { d };
                    let h_tpr = d_tpr / 16;
                    let kv_b =
                        (2 * chunk_kv * d_kv + 2 * cap_kv * d_kv) * 2 + 2 * h_kv * cap_kv * 4;
                    let tpr_bank_b = if use_tpr_bank {
                        h_tpr * cap_tpr * 48
                    } else {
                        0
                    };
                    let tpr_b = (h_tpr * 4096 + tpr_bank_b) * 2;
                    bytes += kv_b + tpr_b;
                }
            }
        }
        if let Some(ref lp) = self.looped {
            let d_kv = d / 2;
            let d_fw = d / 2;
            bytes += (2 * lp.cfg.chunk_kv * d_kv + 2 * lp.cfg.cap_kv * d_kv) * 2
                + (d_fw / 32) * 32 * 32 * 2;
        }
        bytes
    }

    /// Post-hoc zero-retraining elastic capacity expansion across all 4 experts!
    pub fn set_elastic_caps(&mut self, cap_kv: usize, cap_tpr: usize) {
        for b in &mut self.blocks {
            if let MoeLayerSpec::MesMoe {
                cap_kv: ref mut ck,
                cap_tpr: ref mut ct,
                ..
            } = b.spec
            {
                *ck = cap_kv;
                *ct = cap_tpr;
            }
        }
        if let Some(ref mut lp) = self.looped {
            lp.cfg.cap_kv = cap_kv;
        }
    }

    pub fn avg_expert_gates(&self) -> [f32; 4] {
        let mut sum = [0.0f32; 4];
        let mut cnt = 0usize;
        for b in &self.blocks {
            if matches!(b.spec, MoeLayerSpec::MesMoe { .. }) {
                let g = b.last_gates.get();
                for i in 0..4 {
                    sum[i] += g[i];
                }
                cnt += 1;
            }
        }
        if cnt == 0 {
            return [0.25; 4];
        }
        let inv = 1.0 / cnt as f32;
        [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv]
    }

    pub fn zero_grad(&mut self) {
        let mut ps = Vec::new();
        ps.push(&mut self.emb);
        for b in &mut self.blocks {
            b.collect_params_mut(&mut ps);
        }
        if let Some(ref mut lp) = self.looped {
            lp.collect_params_mut(&mut ps);
        }
        ps.push(&mut self.norm_f);
        ps.push(&mut self.head_w);
        for p in ps {
            p.zero_grad();
        }
    }

    pub fn forward_mode(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        z_override: Option<usize>,
        keep_tape: bool,
        update_balance: bool,
    ) -> (Buf, Option<MesMoeModelTape>) {
        let rows = batch * seq_len;
        let d = self.dim;
        let mut x = backend::embed_lookup(&self.emb.w, tokens, d);
        let mut block_tapes = if keep_tape {
            Vec::with_capacity(self.blocks.len())
        } else {
            Vec::new()
        };
        for blk in &self.blocks {
            let (xn, tp) = blk.forward(
                &x,
                batch,
                seq_len,
                d,
                self.n_heads,
                keep_tape,
                update_balance,
            );
            x = xn;
            if let Some(t) = tp {
                block_tapes.push(t);
            }
        }
        let looped_tape = if let Some(ref lp) = self.looped {
            let (xl, lt) = lp.forward(&x, batch, seq_len, d, z_override, keep_tape);
            x = xl;
            lt
        } else {
            None
        };
        let x_f = backend::rmsnorm(&x, &self.norm_f.w, rows, d, 1e-6);
        let logits = backend::linear(&x_f, &self.head_w.w, rows, d, self.out_vocab);
        let tape = if keep_tape {
            Some(MesMoeModelTape {
                block_tapes,
                looped_tape,
                x_pre_nf: x,
                x_f,
            })
        } else {
            None
        };
        (logits, tape)
    }

    pub fn forward_eval(&self, tokens: &[usize], batch: usize, seq_len: usize) -> Buf {
        self.forward_mode(tokens, batch, seq_len, None, false, false)
            .0
    }

    pub fn backward(
        &mut self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        dlogits: &Buf,
        tp: &MesMoeModelTape,
    ) {
        let rows = batch * seq_len;
        let d = self.dim;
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
        if let (Some(ref mut lp), Some(ref lt)) = (&mut self.looped, &tp.looped_tape) {
            dx = lp.backward(&dx, lt, d);
        }
        for (idx, blk) in self.blocks.iter_mut().enumerate().rev() {
            dx = blk.backward(&dx, &tp.block_tapes[idx], d, self.n_heads);
        }
        backend::embed_backward(&dx, tokens, &mut self.emb.g, d);
    }

    pub fn step(&mut self, lr: f32, wd: f32, step: usize) -> f32 {
        let mut grefs: Vec<&Buf> = Vec::new();
        grefs.push(&self.emb.g);
        let mut bps = Vec::new();
        for b in &self.blocks {
            b.collect_params(&mut bps);
        }
        if let Some(ref lp) = self.looped {
            lp.collect_params(&mut bps);
        }
        for p in &bps {
            grefs.push(&p.g);
        }
        grefs.push(&self.norm_f.g);
        grefs.push(&self.head_w.g);
        let gnorm = backend::global_grad_norm(&grefs, 1.0);
        let gscale = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 };
        drop(bps);

        let mut mps = Vec::new();
        mps.push(&mut self.emb);
        for b in &mut self.blocks {
            b.collect_params_mut(&mut mps);
        }
        if let Some(ref mut lp) = self.looped {
            lp.collect_params_mut(&mut mps);
        }
        mps.push(&mut self.norm_f);
        mps.push(&mut self.head_w);
        for p in mps {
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
    ) -> (f32, f32) {
        self.zero_grad();
        let (logits, tape_opt) = self.forward_mode(tokens, batch, seq_len, z_override, true, true);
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
                    dlogits[i * v + c] = (row[c] - log_z).exp() - if c == tgt { 1.0 } else { 0.0 };
                }
            }
        }
        let inv = 1.0 / (count.max(1) as f32);
        for val in &mut dlogits {
            *val *= inv;
        }
        self.backward(
            tokens,
            batch,
            seq_len,
            &Buf::from_slice(&dlogits),
            tape_opt.as_ref().unwrap(),
        );
        self.step(lr, 0.01, step);
        (loss * inv, correct as f32 / count.max(1) as f32)
    }

    pub fn eval_masked_z(
        &self,
        tokens: &[usize],
        targets: &[Option<usize>],
        batch: usize,
        seq_len: usize,
        z_override: Option<usize>,
    ) -> f32 {
        let logits = self
            .forward_mode(tokens, batch, seq_len, z_override, false, false)
            .0;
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

pub fn make_mes_moe_full_ex(
    n_layers: usize,
    d: usize,
    n_heads: usize,
    chunk_kv: usize,
    cap_kv: usize,
    tau_kv: f32,
    cap_tpr: usize,
    topk_tpr: u8,
    use_kv_qaks: bool,
    use_tpr_bank: bool,
    half_tpr: bool,
) -> Vec<(MoeLayerSpec, usize)> {
    let spec = MoeLayerSpec::MesMoe {
        chunk_kv,
        cap_kv,
        tau_kv,
        cap_tpr,
        topk_tpr,
        use_kv_qaks,
        use_tpr_bank,
        half_tpr,
        use_balance: true,
    };
    let fd = moe_iso_ffn_d(spec, d, n_heads, 4);
    (0..n_layers).map(|_| (spec, fd)).collect()
}

pub fn make_mes_moe_full(
    n_layers: usize,
    d: usize,
    n_heads: usize,
    chunk_kv: usize,
    cap_kv: usize,
    tau_kv: f32,
    cap_tpr: usize,
) -> Vec<(MoeLayerSpec, usize)> {
    make_mes_moe_full_ex(
        n_layers, d, n_heads, chunk_kv, cap_kv, tau_kv, cap_tpr, 4, false, true, false,
    )
}

/// Early-placed SWA + MesMoe Hybrid: places a 4-Expert `MesMoe` layer at `l == 0` (so dense burst KV writes
/// enter `MESKV #0, #1` directly before local SWA smoothing!) and every 6th layer thereafter (`l % 6 == 0` or `l == n_layers/2`).
pub fn make_swa_mes_moe_hybrid_ex(
    n_layers: usize,
    d: usize,
    n_heads: usize,
    swa_win: usize,
    chunk_kv: usize,
    cap_kv: usize,
    tau_kv: f32,
    cap_tpr: usize,
    topk_tpr: u8,
    use_kv_qaks: bool,
    use_tpr_bank: bool,
    half_tpr: bool,
    two_moe_in_6l: bool,
) -> Vec<(MoeLayerSpec, usize)> {
    let swa = MoeLayerSpec::Swa { window: swa_win };
    let moe = MoeLayerSpec::MesMoe {
        chunk_kv,
        cap_kv,
        tau_kv,
        cap_tpr,
        topk_tpr,
        use_kv_qaks,
        use_tpr_bank,
        half_tpr,
        use_balance: true,
    };
    let fd_swa = moe_iso_ffn_d(swa, d, n_heads, 4);
    let fd_moe = moe_iso_ffn_d(moe, d, n_heads, 4);
    (0..n_layers)
        .map(|l| {
            let is_m = if two_moe_in_6l {
                l == 0 || l == n_layers / 2
            } else {
                l % 6 == 0
            };
            if is_m {
                (moe, fd_moe)
            } else {
                (swa, fd_swa)
            }
        })
        .collect()
}

pub fn make_swa_mes_moe_hybrid(
    n_layers: usize,
    d: usize,
    n_heads: usize,
    swa_win: usize,
    chunk_kv: usize,
    cap_kv: usize,
    tau_kv: f32,
    cap_tpr: usize,
    two_moe_in_6l: bool,
) -> Vec<(MoeLayerSpec, usize)> {
    make_swa_mes_moe_hybrid_ex(
        n_layers,
        d,
        n_heads,
        swa_win,
        chunk_kv,
        cap_kv,
        tau_kv,
        cap_tpr,
        4,
        false,
        true,
        false,
        two_moe_in_6l,
    )
}
