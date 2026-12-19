#[allow(unused_imports)]
use super::*;

// =============================================================================
// Full Trainers: LlamaTrainer & GaloisTrainer
// =============================================================================

pub struct LlamaTrainer {
    pub model: LlamaModel,
    pub g_emb: Buf,
    pub g_w_tail: Buf,
    pub g_p_tail: Buf,
    pub g_blocks: Vec<BlockGrads>,
    pub g_norm_f: Buf,
    pub m_emb: Buf,
    pub v_emb: Buf,
    pub m_w_tail: Buf,
    pub v_w_tail: Buf,
    pub m_p_tail: Buf,
    pub v_p_tail: Buf,
    pub opt_blocks: Vec<BlockOpt>,
    pub m_norm_f: Buf,
    pub v_norm_f: Buf,
    pub step_count: usize,
}

impl LlamaTrainer {
    pub fn new(model: LlamaModel) -> Self {
        let g_emb = Buf::zeros(model.tok_emb.len());
        let g_w_tail = Buf::zeros(model.w_tail.len());
        let g_p_tail = Buf::zeros(model.p_tail.len());
        let g_blocks = model.blocks.iter().map(BlockGrads::zeros_like).collect();
        let g_norm_f = Buf::zeros(model.norm_f.len());
        let m_emb = Buf::zeros(model.tok_emb.len());
        let v_emb = Buf::zeros(model.tok_emb.len());
        let m_w_tail = Buf::zeros(model.w_tail.len());
        let v_w_tail = Buf::zeros(model.w_tail.len());
        let m_p_tail = Buf::zeros(model.p_tail.len());
        let v_p_tail = Buf::zeros(model.p_tail.len());
        let use_nm = model.cfg.use_normuon;
        let opt_blocks = model
            .blocks
            .iter()
            .map(|b| BlockOpt::new_ex(b, use_nm))
            .collect();
        let m_norm_f = Buf::zeros(model.norm_f.len());
        let v_norm_f = Buf::zeros(model.norm_f.len());
        Self {
            model,
            g_emb,
            g_w_tail,
            g_p_tail,
            g_blocks,
            g_norm_f,
            m_emb,
            v_emb,
            m_w_tail,
            v_w_tail,
            m_p_tail,
            v_p_tail,
            opt_blocks,
            m_norm_f,
            v_norm_f,
            step_count: 0,
        }
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        self.g_w_tail.zero_fill();
        self.g_p_tail.zero_fill();
        for b in &mut self.g_blocks {
            b.zero_fill();
        }
        self.g_norm_f.zero_fill();
    }

    pub fn forward_backward_batched_accum(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let d = self.model.cfg.dim;
        let v = self.model.cfg.vocab_size;
        let vh = self.model.cfg.adaptive_head;

        // Input Embedding (save adaptive split if active for exact backward)
        let mut in_head_pos = Vec::new();
        let mut in_head_idx = Vec::new();
        let mut in_tail_pos = Vec::new();
        let mut in_tail_idx = Vec::new();
        let mut in_tail_emb: Option<Buf> = None;

        let mut x = if vh == 0 {
            backend::embed_lookup(&self.model.tok_emb, tokens, d)
        } else {
            let rt = self.model.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(rows * d);
            in_head_pos.reserve(rows);
            in_head_idx.reserve(rows);
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.model.tok_to_rank[tok];
                if r < vh {
                    in_head_pos.push(pos as i32);
                    in_head_idx.push(r as i32);
                } else {
                    in_tail_pos.push(pos as i32);
                    in_tail_idx.push((r - vh) as i32);
                }
            }
            if !in_head_idx.is_empty() {
                let h_emb = backend::gather_rows(&self.model.tok_emb, &in_head_idx, d);
                backend::scatter_rows(&h_emb, &in_head_pos, &mut out, d);
            }
            if !in_tail_idx.is_empty() {
                let t_emb = backend::gather_rows(&self.model.w_tail, &in_tail_idx, rt);
                let t_proj = backend::linear(&t_emb, &self.model.p_tail, in_tail_idx.len(), rt, d);
                backend::scatter_rows(&t_proj, &in_tail_pos, &mut out, d);
                in_tail_emb = Some(t_emb);
            }
            out
        };

        let mut tapes = Vec::with_capacity(self.model.blocks.len());
        let mut v_first: Option<Buf> = None;
        for (idx, blk) in self.model.blocks.iter().enumerate() {
            let vf_ref = if self.model.cfg.use_v_res && idx > 0 {
                v_first.as_ref()
            } else {
                None
            };
            let (xn, t, vr) = block_forward_train_ex(blk, &x, batch, seq_len, vf_ref);
            x = xn;
            tapes.push(t);
            if idx == 0 && self.model.cfg.use_v_res {
                v_first = Some(vr);
            }
        }
        let h_f = backend::rmsnorm(&x, &self.model.norm_f, rows, d, 1e-6);

        let (loss, dh_f) = if vh == 0 {
            backend::lm_head_cross_entropy_backward_accum(
                &h_f,
                &self.model.tok_emb,
                targets,
                &mut self.g_emb,
                rows,
                d,
                v,
                loss_scale,
            )
        } else {
            let rt = self.model.cfg.tail_rank.max(64);
            let vt = v - vh;
            let mut head_tgts = Vec::with_capacity(rows);
            let mut tail_pos = Vec::new();
            let mut tail_tgts = Vec::new();
            for (pos, &tgt) in targets.iter().enumerate() {
                let r = self.model.tok_to_rank[tgt];
                if r < vh {
                    head_tgts.push(r);
                } else {
                    head_tgts.push(vh); // TAIL cluster class index
                    tail_pos.push(pos as i32);
                    tail_tgts.push(r - vh);
                }
            }
            // Stage 1: Head (V_h + 1) over all N tokens
            let (mut total_loss, mut dh) = backend::lm_head_cross_entropy_backward_accum(
                &h_f,
                &self.model.tok_emb,
                &head_tgts,
                &mut self.g_emb,
                rows,
                d,
                vh + 1,
                loss_scale,
            );
            // Stage 2: Tail (V_t) ONLY over tail tokens (~12%)!
            let n_tail = tail_pos.len();
            if n_tail > 0 {
                let tail_frac = (n_tail as f32) / (rows as f32);
                let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                // z_tail [n_tail, rt] = h_tail [n_tail, d] @ p_tail [d, rt]
                let z_tail = backend::matmul_nn(&h_tail, &self.model.p_tail, n_tail, d, rt);
                let (t_loss, dz_tail) = backend::lm_head_cross_entropy_backward_weighted(
                    &z_tail,
                    &self.model.w_tail,
                    &tail_tgts,
                    &mut self.g_w_tail,
                    n_tail,
                    rt,
                    vt,
                    loss_scale * tail_frac,
                    tail_frac,
                );
                total_loss += t_loss;
                // dh_tail [n_tail, d] = dz_tail [n_tail, rt] @ p_tail^T [rt, d]
                let dh_tail = backend::linear(&dz_tail, &self.model.p_tail, n_tail, rt, d);
                // g_p_tail [d, rt] += h_tail^T [d, n_tail] @ dz_tail [n_tail, rt]
                let _ = backend::linear_backward(
                    &h_tail,
                    &dz_tail,
                    &self.model.p_tail,
                    &mut self.g_p_tail,
                    n_tail,
                    rt,
                    d,
                );
                backend::scatter_add_rows(&dh_tail, &tail_pos, &mut dh, d);
            }
            (total_loss, dh)
        };

        let mut dx = backend::rmsnorm_backward(
            &x,
            &self.model.norm_f,
            &dh_f,
            &mut self.g_norm_f,
            rows,
            d,
            1e-6,
        );
        let mut dv_first_acc = if v_first.is_some() {
            Some(Buf::zeros(rows * d))
        } else {
            None
        };
        for i in (0..self.model.blocks.len()).rev() {
            dx = if i > 0 {
                block_backward_ex(
                    &self.model.blocks[i],
                    &tapes[i],
                    &dx,
                    &mut self.g_blocks[i],
                    v_first.as_ref(),
                    dv_first_acc.as_mut(),
                    None,
                )
            } else {
                block_backward_ex(
                    &self.model.blocks[i],
                    &tapes[i],
                    &dx,
                    &mut self.g_blocks[i],
                    None,
                    None,
                    dv_first_acc.as_ref(),
                )
            };
        }

        if vh == 0 {
            backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        } else {
            let rt = self.model.cfg.tail_rank.max(64);
            if !in_head_pos.is_empty() {
                let dx_h = backend::gather_rows(&dx, &in_head_pos, d);
                backend::scatter_add_rows(&dx_h, &in_head_idx, &mut self.g_emb, d);
            }
            if let Some(ref t_emb) = in_tail_emb {
                let dx_t = backend::gather_rows(&dx, &in_tail_pos, d);
                let d_t_emb = backend::linear_backward(
                    &dx_t,
                    t_emb,
                    &self.model.p_tail,
                    &mut self.g_p_tail,
                    in_tail_pos.len(),
                    rt,
                    d,
                );
                backend::scatter_add_rows(&d_t_emb, &in_tail_idx, &mut self.g_w_tail, rt);
            }
        }
        loss
    }

    #[allow(dead_code)]
    pub fn forward_backward_batched(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> f32 {
        backend::loss_reset();
        let cpu_loss = self.forward_backward_batched_accum(tokens, targets, batch, seq_len, 1.0);
        #[cfg(feature = "cuda")]
        {
            let _ = cpu_loss;
            backend::loss_read()
        }
        #[cfg(not(feature = "cuda"))]
        {
            cpu_loss
        }
    }

    #[allow(dead_code)]
    pub fn forward_backward(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        self.forward_backward_batched(tokens, targets, 1, tokens.len())
    }

    pub fn grad_refs(&self) -> Vec<&Buf> {
        let mut out = Vec::new();
        out.push(&self.g_emb);
        if self.model.cfg.adaptive_head > 0 {
            out.push(&self.g_w_tail);
            out.push(&self.g_p_tail);
        }
        out.push(&self.g_norm_f);
        for g in &self.g_blocks {
            push_block_grads_refs(g, &mut out);
        }
        out
    }

    pub fn step_adamw(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let gnorm = if max_grad_norm > 0.0 {
            let refs = self.grad_refs();
            backend::global_grad_norm(&refs, grad_scale)
        } else {
            0.0
        };
        let eff_scale = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            grad_scale * (max_grad_norm / (gnorm + 1e-6))
        } else {
            grad_scale
        };
        self.step_count += 1;
        let s = self.step_count;
        backend::adamw_step(
            &mut self.model.tok_emb,
            &self.g_emb,
            &mut self.m_emb,
            &mut self.v_emb,
            lr,
            0.9,
            0.95,
            1e-8,
            wd,
            s,
            eff_scale,
        );
        if self.model.cfg.adaptive_head > 0 {
            backend::adamw_step(
                &mut self.model.w_tail,
                &self.g_w_tail,
                &mut self.m_w_tail,
                &mut self.v_w_tail,
                lr,
                0.9,
                0.95,
                1e-8,
                wd,
                s,
                eff_scale,
            );
            backend::adamw_step(
                &mut self.model.p_tail,
                &self.g_p_tail,
                &mut self.m_p_tail,
                &mut self.v_p_tail,
                lr,
                0.9,
                0.95,
                1e-8,
                wd,
                s,
                eff_scale,
            );
        }
        backend::adamw_step(
            &mut self.model.norm_f,
            &self.g_norm_f,
            &mut self.m_norm_f,
            &mut self.v_norm_f,
            lr,
            0.9,
            0.95,
            1e-8,
            0.0,
            s,
            eff_scale,
        );
        for ((bo, b), bg) in self
            .opt_blocks
            .iter_mut()
            .zip(self.model.blocks.iter_mut())
            .zip(self.g_blocks.iter())
        {
            bo.step(b, bg, lr, wd, s, eff_scale);
        }
        gnorm
    }

    pub fn eval_loss(&self, tokens: &[usize], targets: &[usize]) -> f32 {
        let vh = self.model.cfg.adaptive_head;
        if vh == 0 {
            let logits = self.model.forward_full(tokens);
            return backend::cross_entropy(
                &logits,
                targets,
                tokens.len(),
                self.model.cfg.vocab_size,
            )
            .0;
        }
        // Exact 2-Cluster Adaptive NLL = -log P(head_or_tail) - I[tail] * log P(y | tail)
        let n = tokens.len();
        let d = self.model.cfg.dim;
        let rt = self.model.cfg.tail_rank.max(64);
        let vt = self.model.cfg.vocab_size - vh;
        let h_f = self.model.forward_hidden(tokens);
        let mut head_tgts = Vec::with_capacity(n);
        let mut tail_pos = Vec::new();
        let mut tail_tgts = Vec::new();
        for (pos, &tgt) in targets.iter().enumerate() {
            let r = self.model.tok_to_rank[tgt];
            if r < vh {
                head_tgts.push(r);
            } else {
                head_tgts.push(vh);
                tail_pos.push(pos as i32);
                tail_tgts.push(r - vh);
            }
        }
        let head_logits = backend::linear(&h_f, &self.model.tok_emb, n, d, vh + 1);
        let mut total_loss = backend::cross_entropy(&head_logits, &head_tgts, n, vh + 1).0;
        if !tail_pos.is_empty() {
            let n_tail = tail_pos.len();
            let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
            let z_tail = backend::matmul_nn(&h_tail, &self.model.p_tail, n_tail, d, rt);
            let tail_logits = backend::linear(&z_tail, &self.model.w_tail, n_tail, rt, vt);
            let tail_ce = backend::cross_entropy(&tail_logits, &tail_tgts, n_tail, vt).0;
            total_loss += tail_ce * (n_tail as f32 / n as f32);
        }
        total_loss
    }
}

pub(crate) struct OuterPassTape {
    pub(crate) t_entry: Vec<BlockTape>,
    pub(crate) v_first: Option<Buf>,
    pub(crate) t_lifts: Vec<LiftingStageTape>,
    pub(crate) t_exit: Vec<BlockTape>,
}

pub struct GaloisTrainer {
    pub model: GaloisModel,
    pub g_emb: Buf,
    pub g_entry: Vec<BlockGrads>,
    pub g_liftings: Vec<LiftingStageGrads>,
    pub g_exit: Vec<BlockGrads>,
    pub g_norm_f: Buf,
    pub g_mtp_norm: Buf,
    pub g_mtp_w: Buf,
    pub m_emb: Buf,
    pub v_emb: Buf,
    pub opt_entry: Vec<BlockOpt>,
    pub opt_liftings: Vec<LiftingStageOpt>,
    pub opt_exit: Vec<BlockOpt>,
    pub m_norm_f: Buf,
    pub v_norm_f: Buf,
    pub m_mtp_norm: Buf,
    pub v_mtp_norm: Buf,
    pub m_mtp_w: Buf,
    pub v_mtp_w: Buf,
    pub step_count: usize,
}

impl GaloisTrainer {
    pub fn new(model: GaloisModel) -> Self {
        let g_emb = Buf::zeros(model.tok_emb.len());
        let g_entry = model
            .entry_blocks
            .iter()
            .map(BlockGrads::zeros_like)
            .collect();
        let g_liftings = model
            .liftings
            .iter()
            .map(LiftingStageGrads::zeros_like)
            .collect();
        let g_exit = model
            .exit_blocks
            .iter()
            .map(BlockGrads::zeros_like)
            .collect();
        let g_norm_f = Buf::zeros(model.norm_f.len());
        let g_mtp_norm = Buf::zeros(model.mtp_norm.len());
        let g_mtp_w = Buf::zeros(model.mtp_w.len());
        let m_emb = Buf::zeros(model.tok_emb.len());
        let v_emb = Buf::zeros(model.tok_emb.len());
        let opt_entry = model.entry_blocks.iter().map(BlockOpt::new).collect();
        let opt_liftings = model.liftings.iter().map(LiftingStageOpt::new).collect();
        let opt_exit = model.exit_blocks.iter().map(BlockOpt::new).collect();
        let m_norm_f = Buf::zeros(model.norm_f.len());
        let v_norm_f = Buf::zeros(model.norm_f.len());
        let m_mtp_norm = Buf::zeros(model.mtp_norm.len());
        let v_mtp_norm = Buf::zeros(model.mtp_norm.len());
        let m_mtp_w = Buf::zeros(model.mtp_w.len());
        let v_mtp_w = Buf::zeros(model.mtp_w.len());
        Self {
            model,
            g_emb,
            g_entry,
            g_liftings,
            g_exit,
            g_norm_f,
            g_mtp_norm,
            g_mtp_w,
            m_emb,
            v_emb,
            opt_entry,
            opt_liftings,
            opt_exit,
            m_norm_f,
            v_norm_f,
            m_mtp_norm,
            v_mtp_norm,
            m_mtp_w,
            v_mtp_w,
            step_count: 0,
        }
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for b in &mut self.g_entry {
            b.zero_fill();
        }
        for l in &mut self.g_liftings {
            l.zero_fill();
        }
        for b in &mut self.g_exit {
            b.zero_fill();
        }
        self.g_norm_f.zero_fill();
        self.g_mtp_norm.zero_fill();
        self.g_mtp_w.zero_fill();
    }

    pub fn forward_backward_batched_accum(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let d = self.model.cfg.dim;
        let v = self.model.cfg.vocab_size;
        let n_passes = self.model.cfg.outer_passes.max(1);

        let mut x = backend::embed_lookup(&self.model.tok_emb, tokens, d);
        let mut pass_tapes = Vec::with_capacity(n_passes);

        for p_idx in 0..n_passes {
            let mut t_entry = Vec::with_capacity(self.model.entry_blocks.len());
            let mut v_first: Option<Buf> = None;
            for (idx, blk) in self.model.entry_blocks.iter().enumerate() {
                let (xn, t, vr) = block_forward_train_ex(blk, &x, batch, seq_len, None);
                x = xn;
                t_entry.push(t);
                if idx == 0 && self.model.cfg.use_v_res {
                    v_first = Some(vr);
                }
            }
            let mut t_lifts = Vec::with_capacity(self.model.liftings.len());
            for (l_idx, lift) in self.model.liftings.iter().enumerate() {
                let eff_ph = self.model.eff_phase(p_idx, l_idx);
                let (xn, tl) = lifting_forward_train_with_phase(lift, &x, batch, seq_len, eff_ph);
                x = xn;
                t_lifts.push(tl);
            }
            let mut t_exit = Vec::with_capacity(self.model.exit_blocks.len());
            for blk in &self.model.exit_blocks {
                let (xn, t, _) = block_forward_train_ex(blk, &x, batch, seq_len, v_first.as_ref());
                x = xn;
                t_exit.push(t);
            }
            pass_tapes.push(OuterPassTape {
                t_entry,
                v_first,
                t_lifts,
                t_exit,
            });
        }

        // Main Next-Token Prediction (t+1) loss & backward
        let h_f = backend::rmsnorm(&x, &self.model.norm_f, rows, d, 1e-6);
        let (loss, dh_f) = backend::lm_head_cross_entropy_backward_accum(
            &h_f,
            &self.model.tok_emb,
            targets,
            &mut self.g_emb,
            rows,
            d,
            v,
            loss_scale,
        );
        let mut dx = backend::rmsnorm_backward(
            &x,
            &self.model.norm_f,
            &dh_f,
            &mut self.g_norm_f,
            rows,
            d,
            1e-6,
        );

        // Optional Multi-Token Prediction (t+2) auxiliary loss (training-only, 0 inference overhead!)
        if self.model.cfg.mtp_weight > 0.0 && seq_len > 1 {
            let l1 = seq_len - 1;
            let mtp_rows = batch * l1;
            let x_mtp = backend::slice_drop_last_batched(&x, batch, seq_len, d);
            let h_mtp = backend::rmsnorm(&x_mtp, &self.model.mtp_norm, mtp_rows, d, 1e-6);
            let proj_mtp = backend::linear(&h_mtp, &self.model.mtp_w, mtp_rows, d, d);
            let mut mtp_targets = Vec::with_capacity(mtp_rows);
            for b in 0..batch {
                for t in 0..l1 {
                    mtp_targets.push(targets[b * seq_len + t + 1]);
                }
            }
            let (_mtp_loss, d_proj_mtp) = backend::lm_head_cross_entropy_backward_weighted(
                &proj_mtp,
                &self.model.tok_emb,
                &mtp_targets,
                &mut self.g_emb,
                mtp_rows,
                d,
                v,
                0.0,
                self.model.cfg.mtp_weight,
            );
            let dh_mtp = backend::linear_backward(
                &d_proj_mtp,
                &h_mtp,
                &self.model.mtp_w,
                &mut self.g_mtp_w,
                mtp_rows,
                d,
                d,
            );
            let dx_mtp_short = backend::rmsnorm_backward(
                &x_mtp,
                &self.model.mtp_norm,
                &dh_mtp,
                &mut self.g_mtp_norm,
                mtp_rows,
                d,
                1e-6,
            );
            let dx_mtp = backend::pad_zero_last_batched(&dx_mtp_short, batch, seq_len, d);
            dx = backend::axpy(&dx, &dx_mtp, 1.0);
        }

        // Exact BPTT across outer passes in reverse order
        for pt in pass_tapes.iter().rev() {
            let mut dv_first_acc = if self.model.cfg.use_v_res {
                Some(Buf::zeros(rows * d))
            } else {
                None
            };
            for i in (0..self.model.exit_blocks.len()).rev() {
                dx = block_backward_ex(
                    &self.model.exit_blocks[i],
                    &pt.t_exit[i],
                    &dx,
                    &mut self.g_exit[i],
                    pt.v_first.as_ref(),
                    dv_first_acc.as_mut(),
                    None,
                );
            }
            for i in (0..self.model.liftings.len()).rev() {
                dx = lifting_backward(
                    &self.model.liftings[i],
                    &pt.t_lifts[i],
                    &dx,
                    &mut self.g_liftings[i],
                );
            }
            for i in (0..self.model.entry_blocks.len()).rev() {
                let dv_in = if i == 0 { dv_first_acc.as_ref() } else { None };
                dx = block_backward_ex(
                    &self.model.entry_blocks[i],
                    &pt.t_entry[i],
                    &dx,
                    &mut self.g_entry[i],
                    None,
                    None,
                    dv_in,
                );
            }
        }

        backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        loss
    }

    #[allow(dead_code)]
    pub fn forward_backward_batched(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> f32 {
        backend::loss_reset();
        let cpu_loss = self.forward_backward_batched_accum(tokens, targets, batch, seq_len, 1.0);
        #[cfg(feature = "cuda")]
        {
            let _ = cpu_loss;
            backend::loss_read()
        }
        #[cfg(not(feature = "cuda"))]
        {
            cpu_loss
        }
    }

    #[allow(dead_code)]
    pub fn forward_backward(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        self.forward_backward_batched(tokens, targets, 1, tokens.len())
    }

    pub fn grad_refs(&self) -> Vec<&Buf> {
        let mut out = Vec::new();
        out.push(&self.g_emb);
        out.push(&self.g_norm_f);
        if self.model.cfg.mtp_weight > 0.0 {
            out.push(&self.g_mtp_norm);
            out.push(&self.g_mtp_w);
        }
        for g in &self.g_entry {
            push_block_grads_refs(g, &mut out);
        }
        for g in &self.g_liftings {
            push_lifting_grads_refs(g, &mut out);
        }
        for g in &self.g_exit {
            push_block_grads_refs(g, &mut out);
        }
        out
    }

    pub fn step_adamw(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let gnorm = if max_grad_norm > 0.0 {
            let refs = self.grad_refs();
            backend::global_grad_norm(&refs, grad_scale)
        } else {
            0.0
        };
        let eff_scale = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            grad_scale * (max_grad_norm / (gnorm + 1e-6))
        } else {
            grad_scale
        };
        self.step_count += 1;
        let s = self.step_count;
        backend::adamw_step(
            &mut self.model.tok_emb,
            &self.g_emb,
            &mut self.m_emb,
            &mut self.v_emb,
            lr,
            0.9,
            0.95,
            1e-8,
            wd,
            s,
            eff_scale,
        );
        backend::adamw_step(
            &mut self.model.norm_f,
            &self.g_norm_f,
            &mut self.m_norm_f,
            &mut self.v_norm_f,
            lr,
            0.9,
            0.95,
            1e-8,
            0.0,
            s,
            eff_scale,
        );
        if self.model.cfg.mtp_weight > 0.0 {
            backend::adamw_step(
                &mut self.model.mtp_norm,
                &self.g_mtp_norm,
                &mut self.m_mtp_norm,
                &mut self.v_mtp_norm,
                lr,
                0.9,
                0.95,
                1e-8,
                0.0,
                s,
                eff_scale,
            );
            backend::adamw_step(
                &mut self.model.mtp_w,
                &self.g_mtp_w,
                &mut self.m_mtp_w,
                &mut self.v_mtp_w,
                lr,
                0.9,
                0.95,
                1e-8,
                wd,
                s,
                eff_scale,
            );
        }
        for ((bo, b), bg) in self
            .opt_entry
            .iter_mut()
            .zip(self.model.entry_blocks.iter_mut())
            .zip(self.g_entry.iter())
        {
            bo.step(b, bg, lr, wd, s, eff_scale);
        }
        for ((lo, l), lg) in self
            .opt_liftings
            .iter_mut()
            .zip(self.model.liftings.iter_mut())
            .zip(self.g_liftings.iter())
        {
            lo.step(l, lg, lr, wd, s, eff_scale);
        }
        for ((bo, b), bg) in self
            .opt_exit
            .iter_mut()
            .zip(self.model.exit_blocks.iter_mut())
            .zip(self.g_exit.iter())
        {
            bo.step(b, bg, lr, wd, s, eff_scale);
        }
        gnorm
    }

    pub fn eval_loss(&self, tokens: &[usize], targets: &[usize]) -> f32 {
        let logits = self.model.forward_full(tokens);
        backend::cross_entropy(&logits, targets, tokens.len(), self.model.cfg.vocab_size).0
    }
}

// =============================================================================
// Full-State Serialization Helpers (Weights + AdamW Moments m & v)
// =============================================================================

pub(crate) fn push_block_refs<'a>(b: &'a TransformerBlock, out: &mut Vec<&'a Buf>) {
    out.push(&b.norm1);
    out.push(&b.qkv_w);
    out.push(&b.q_norm);
    out.push(&b.k_norm);
    out.push(&b.attn_gate_w);
    out.push(&b.v_res_alpha);
    out.push(&b.out_proj_w);
    out.push(&b.norm2);
    out.push(&b.w12);
    out.push(&b.w3);
}

pub(crate) fn push_block_mut<'a>(b: &'a mut TransformerBlock, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut b.norm1);
    out.push(&mut b.qkv_w);
    out.push(&mut b.q_norm);
    out.push(&mut b.k_norm);
    out.push(&mut b.attn_gate_w);
    out.push(&mut b.v_res_alpha);
    out.push(&mut b.out_proj_w);
    out.push(&mut b.norm2);
    out.push(&mut b.w12);
    out.push(&mut b.w3);
}

pub(crate) fn push_block_grads_refs<'a>(g: &'a BlockGrads, out: &mut Vec<&'a Buf>) {
    out.push(&g.norm1);
    out.push(&g.canon1_w);
    out.push(&g.qkv_w);
    out.push(&g.q_norm);
    out.push(&g.k_norm);
    out.push(&g.attn_gate_w);
    out.push(&g.v_res_alpha);
    out.push(&g.out_proj_w);
    out.push(&g.norm2);
    out.push(&g.canon2_w);
    out.push(&g.w12);
    out.push(&g.w3);
}

pub(crate) fn push_block_grads_mut<'a>(g: &'a mut BlockGrads, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut g.norm1);
    out.push(&mut g.canon1_w);
    out.push(&mut g.qkv_w);
    out.push(&mut g.q_norm);
    out.push(&mut g.k_norm);
    out.push(&mut g.attn_gate_w);
    out.push(&mut g.v_res_alpha);
    out.push(&mut g.out_proj_w);
    out.push(&mut g.norm2);
    out.push(&mut g.canon2_w);
    out.push(&mut g.w12);
    out.push(&mut g.w3);
}

pub(crate) fn push_block_opt_refs<'a>(o: &'a BlockOpt, out: &mut Vec<&'a Buf>) {
    push_block_grads_refs(&o.m, out);
    push_block_grads_refs(&o.v, out);
}

pub(crate) fn push_block_opt_mut<'a>(o: &'a mut BlockOpt, out: &mut Vec<&'a mut Buf>) {
    push_block_grads_mut(&mut o.m, out);
    push_block_grads_mut(&mut o.v, out);
}

pub(crate) fn push_mlp_refs<'a>(m: &'a LiftingMLP, out: &mut Vec<&'a Buf>) {
    out.push(&m.norm);
    out.push(&m.w1);
    out.push(&m.w2);
}

pub(crate) fn push_mlp_mut<'a>(m: &'a mut LiftingMLP, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut m.norm);
    out.push(&mut m.w1);
    out.push(&mut m.w2);
}

pub(crate) fn push_mlp_opt_refs<'a>(o: &'a LiftingMLPOpt, out: &mut Vec<&'a Buf>) {
    out.push(&o.m.norm);
    out.push(&o.m.w1);
    out.push(&o.m.w2);
    out.push(&o.v.norm);
    out.push(&o.v.w1);
    out.push(&o.v.w2);
}

pub(crate) fn push_mlp_opt_mut<'a>(o: &'a mut LiftingMLPOpt, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut o.m.norm);
    out.push(&mut o.m.w1);
    out.push(&mut o.m.w2);
    out.push(&mut o.v.norm);
    out.push(&mut o.v.w1);
    out.push(&mut o.v.w2);
}

pub(crate) fn push_lifting_refs<'a>(s: &'a CausalLiftingStage, out: &mut Vec<&'a Buf>) {
    out.push(&s.phase_init);
    push_mlp_refs(&s.predict, out);
    push_mlp_refs(&s.update, out);
    push_mlp_refs(&s.detail_mlp, out);
    out.push(&s.detail_norm);
    out.push(&s.detail_scale);
    out.push(&s.local_conv_w);
    out.push(&s.local_scale);
    out.push(&s.even_bias);
    out.push(&s.odd_bias);
    out.push(&s.coarse_scale);
    out.push(&s.even_gate);
    for b in &s.coarse_blocks {
        push_block_refs(b, out);
    }
    if let Some(sub) = &s.sub_stage {
        push_lifting_refs(sub, out);
    }
}

pub(crate) fn push_lifting_mut<'a>(s: &'a mut CausalLiftingStage, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut s.phase_init);
    push_mlp_mut(&mut s.predict, out);
    push_mlp_mut(&mut s.update, out);
    push_mlp_mut(&mut s.detail_mlp, out);
    out.push(&mut s.detail_norm);
    out.push(&mut s.detail_scale);
    out.push(&mut s.local_conv_w);
    out.push(&mut s.local_scale);
    out.push(&mut s.even_bias);
    out.push(&mut s.odd_bias);
    out.push(&mut s.coarse_scale);
    out.push(&mut s.even_gate);
    for b in &mut s.coarse_blocks {
        push_block_mut(b, out);
    }
    if let Some(sub) = &mut s.sub_stage {
        push_lifting_mut(sub, out);
    }
}

pub(crate) fn push_lifting_opt_refs<'a>(o: &'a LiftingStageOpt, out: &mut Vec<&'a Buf>) {
    out.push(&o.m_pinit);
    out.push(&o.v_pinit);
    push_mlp_opt_refs(&o.predict, out);
    push_mlp_opt_refs(&o.update, out);
    push_mlp_opt_refs(&o.detail_mlp, out);
    out.push(&o.m_dnorm);
    out.push(&o.v_dnorm);
    out.push(&o.m_dscale);
    out.push(&o.v_dscale);
    out.push(&o.m_conv);
    out.push(&o.v_conv);
    out.push(&o.m_lscale);
    out.push(&o.v_lscale);
    out.push(&o.m_eb);
    out.push(&o.v_eb);
    out.push(&o.m_ob);
    out.push(&o.v_ob);
    out.push(&o.m_cs);
    out.push(&o.v_cs);
    out.push(&o.m_eg);
    out.push(&o.v_eg);
    for b in &o.coarse_blocks {
        push_block_opt_refs(b, out);
    }
    if let Some(sub) = &o.sub_stage {
        push_lifting_opt_refs(sub, out);
    }
}

pub(crate) fn push_lifting_opt_mut<'a>(o: &'a mut LiftingStageOpt, out: &mut Vec<&'a mut Buf>) {
    out.push(&mut o.m_pinit);
    out.push(&mut o.v_pinit);
    push_mlp_opt_mut(&mut o.predict, out);
    push_mlp_opt_mut(&mut o.update, out);
    push_mlp_opt_mut(&mut o.detail_mlp, out);
    out.push(&mut o.m_dnorm);
    out.push(&mut o.v_dnorm);
    out.push(&mut o.m_dscale);
    out.push(&mut o.v_dscale);
    out.push(&mut o.m_conv);
    out.push(&mut o.v_conv);
    out.push(&mut o.m_lscale);
    out.push(&mut o.v_lscale);
    out.push(&mut o.m_eb);
    out.push(&mut o.v_eb);
    out.push(&mut o.m_ob);
    out.push(&mut o.v_ob);
    out.push(&mut o.m_cs);
    out.push(&mut o.v_cs);
    out.push(&mut o.m_eg);
    out.push(&mut o.v_eg);
    for b in &mut o.coarse_blocks {
        push_block_opt_mut(b, out);
    }
    if let Some(sub) = &mut o.sub_stage {
        push_lifting_opt_mut(sub, out);
    }
}

pub(crate) fn push_lifting_grads_refs<'a>(g: &'a LiftingStageGrads, out: &mut Vec<&'a Buf>) {
    out.push(&g.phase_init);
    out.push(&g.predict.norm);
    out.push(&g.predict.w1);
    out.push(&g.predict.w2);
    out.push(&g.update.norm);
    out.push(&g.update.w1);
    out.push(&g.update.w2);
    out.push(&g.detail_mlp.norm);
    out.push(&g.detail_mlp.w1);
    out.push(&g.detail_mlp.w2);
    out.push(&g.detail_norm);
    out.push(&g.detail_scale);
    out.push(&g.local_conv_w);
    out.push(&g.local_scale);
    out.push(&g.even_bias);
    out.push(&g.odd_bias);
    out.push(&g.coarse_scale);
    out.push(&g.even_gate);
    for b in &g.coarse_blocks {
        push_block_grads_refs(b, out);
    }
    if let Some(sub) = &g.sub_stage {
        push_lifting_grads_refs(sub, out);
    }
}

impl LlamaTrainer {
    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut out = Vec::new();
        out.push(&self.model.tok_emb);
        out.push(&self.model.norm_f);
        for b in &self.model.blocks {
            push_block_refs(b, &mut out);
        }
        out.push(&self.m_emb);
        out.push(&self.v_emb);
        out.push(&self.m_norm_f);
        out.push(&self.v_norm_f);
        for o in &self.opt_blocks {
            push_block_opt_refs(o, &mut out);
        }
        out
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut out = Vec::new();
        out.push(&mut self.model.tok_emb);
        out.push(&mut self.model.norm_f);
        for b in &mut self.model.blocks {
            push_block_mut(b, &mut out);
        }
        out.push(&mut self.m_emb);
        out.push(&mut self.v_emb);
        out.push(&mut self.m_norm_f);
        out.push(&mut self.v_norm_f);
        for o in &mut self.opt_blocks {
            push_block_opt_mut(o, &mut out);
        }
        out
    }
}

impl GaloisTrainer {
    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut out = Vec::new();
        out.push(&self.model.tok_emb);
        out.push(&self.model.norm_f);
        out.push(&self.model.mtp_norm);
        out.push(&self.model.mtp_w);
        for b in &self.model.entry_blocks {
            push_block_refs(b, &mut out);
        }
        for l in &self.model.liftings {
            push_lifting_refs(l, &mut out);
        }
        for b in &self.model.exit_blocks {
            push_block_refs(b, &mut out);
        }
        out.push(&self.m_emb);
        out.push(&self.v_emb);
        out.push(&self.m_norm_f);
        out.push(&self.v_norm_f);
        out.push(&self.m_mtp_norm);
        out.push(&self.v_mtp_norm);
        out.push(&self.m_mtp_w);
        out.push(&self.v_mtp_w);
        for o in &self.opt_entry {
            push_block_opt_refs(o, &mut out);
        }
        for o in &self.opt_liftings {
            push_lifting_opt_refs(o, &mut out);
        }
        for o in &self.opt_exit {
            push_block_opt_refs(o, &mut out);
        }
        out
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut out = Vec::new();
        out.push(&mut self.model.tok_emb);
        out.push(&mut self.model.norm_f);
        out.push(&mut self.model.mtp_norm);
        out.push(&mut self.model.mtp_w);
        for b in &mut self.model.entry_blocks {
            push_block_mut(b, &mut out);
        }
        for l in &mut self.model.liftings {
            push_lifting_mut(l, &mut out);
        }
        for b in &mut self.model.exit_blocks {
            push_block_mut(b, &mut out);
        }
        out.push(&mut self.m_emb);
        out.push(&mut self.v_emb);
        out.push(&mut self.m_norm_f);
        out.push(&mut self.v_norm_f);
        out.push(&mut self.m_mtp_norm);
        out.push(&mut self.v_mtp_norm);
        out.push(&mut self.m_mtp_w);
        out.push(&mut self.v_mtp_w);
        for o in &mut self.opt_entry {
            push_block_opt_mut(o, &mut out);
        }
        for o in &mut self.opt_liftings {
            push_lifting_opt_mut(o, &mut out);
        }
        for o in &mut self.opt_exit {
            push_block_opt_mut(o, &mut out);
        }
        out
    }
}
