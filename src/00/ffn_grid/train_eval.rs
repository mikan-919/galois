use super::*;

impl FfnGridTrainer {
    pub fn forward_backward_batched_accum(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let vh = self.cfg.adaptive_head;

        let mut in_head_pos = Vec::new();
        let mut in_head_idx = Vec::new();
        let mut in_tail_pos = Vec::new();
        let mut in_tail_idx = Vec::new();
        let mut in_tail_emb: Option<Buf> = None;
        let tp_femb = tprof_mark();
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(rows * d);
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh {
                    in_head_pos.push(pos as i32);
                    in_head_idx.push(r as i32);
                } else {
                    in_tail_pos.push(pos as i32);
                    in_tail_idx.push((r - vh) as i32);
                }
            }
            if !in_head_idx.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &in_head_idx, d);
                backend::scatter_rows(&he, &in_head_pos, &mut out, d);
            }
            if !in_tail_idx.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &in_tail_idx, rt);
                let tproj = backend::linear(&te, &self.p_tail, in_tail_idx.len(), rt, d);
                backend::scatter_rows(&tproj, &in_tail_pos, &mut out, d);
                in_tail_emb = Some(te);
            }
            out
        };
        tprof_add(tp_femb, |s, ms| s.fwd_emb += ms);

        let (engram_ids, engram_raw) = if let Some(ref eg) = self.engram {
            let ids = hash_engram_ids(tokens, batch, seq_len, eg.n_slots, eg.is_v2);
            let e_raw = gather_engram_raw(eg, &ids, rows);
            (Some((ids, eg.head_dim, eg.is_v2)), Some(e_raw))
        } else {
            (None, None)
        };

        if self.local_blocks && vh == 0 && !self.stateful_kv && self.blocks.len() >= 4 {
            let n_l = self.blocks.len();
            let segments: Vec<(usize, usize)> = if n_l >= 6 {
                // 3-way Staggered Block-Local (max ceil(L/3) layers in VRAM; for L=24: [0..8, 8..16, 16..24] / [0..4, 4..12, 12..20, 20..24])
                if self.step_count % 2 == 0 {
                    let c1 = n_l / 3;
                    let c2 = (2 * n_l) / 3;
                    vec![(0, c1), (c1, c2), (c2, n_l)]
                } else {
                    let s1 = (n_l / 6).max(1);
                    let s2 = n_l / 2;
                    let s3 = (n_l - s1).max(s2 + 1);
                    vec![(0, s1), (s1, s2), (s2, s3), (s3, n_l)]
                }
            } else if self.step_count % 2 == 0 {
                let mid = n_l / 2;
                vec![(0, mid), (mid, n_l)]
            } else {
                let q1 = (n_l / 4).max(1);
                let q3 = (n_l - q1).max(q1 + 1);
                vec![(0, q1), (q1, q3), (q3, n_l)]
            };
            let mut v_first: Option<Buf> = None;
            let mut final_loss = 0.0f32;
            for (seg_start, seg_end) in segments {
                let mut seg_tapes: Vec<GridTape> = Vec::with_capacity(seg_end - seg_start);
                for idx in seg_start..seg_end {
                    let (nx, tape, vr) = Self::forward_block(
                        &mut self.blocks[idx],
                        self.moe_bank.as_ref(),
                        engram_raw.as_ref(),
                        &x,
                        batch,
                        seq_len,
                        if idx > 0 { v_first.as_ref() } else { None },
                        true,
                        None,
                    );
                    x = nx;
                    seg_tapes.push(tape);
                    if idx == 0 {
                        v_first = Some(vr);
                    }
                }
                let h_seg = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);
                let dh_seg = if seg_end < n_l {
                    let (_aux_l, dh) = backend::lm_head_cross_entropy_backward_weighted(
                        &h_seg,
                        &self.tok_emb,
                        targets,
                        &mut self.g_emb,
                        rows,
                        d,
                        v,
                        0.0,
                        0.5,
                    );
                    dh
                } else {
                    let (l, dh) = backend::lm_head_cross_entropy_backward_accum(
                        &h_seg,
                        &self.tok_emb,
                        targets,
                        &mut self.g_emb,
                        rows,
                        d,
                        v,
                        loss_scale,
                    );
                    final_loss = l;
                    dh
                };
                let mut dx = backend::rmsnorm_backward(
                    &x,
                    &self.norm_f,
                    &dh_seg,
                    &mut self.g_norm_f,
                    rows,
                    d,
                    1e-6,
                );
                let mut dv_first_acc = if seg_start == 0 && v_first.is_some() {
                    Some(Buf::zeros(rows * d))
                } else {
                    None
                };
                for i in (seg_start..seg_end).rev() {
                    let tape_ref = &seg_tapes[i - seg_start];
                    dx = if i > 0 {
                        Self::backward_block(
                            &self.blocks[i],
                            self.moe_bank.as_ref(),
                            engram_raw.as_ref(),
                            tape_ref,
                            &dx,
                            &mut self.g_blocks[i],
                            self.g_moe_bank.as_mut(),
                            None,
                            v_first.as_ref(),
                            dv_first_acc.as_mut(),
                            None,
                            None,
                        )
                    } else {
                        Self::backward_block(
                            &self.blocks[i],
                            self.moe_bank.as_ref(),
                            engram_raw.as_ref(),
                            tape_ref,
                            &dx,
                            &mut self.g_blocks[i],
                            self.g_moe_bank.as_mut(),
                            None,
                            None,
                            None,
                            dv_first_acc.as_ref(),
                            None,
                        )
                    };
                }
                if seg_start == 0 {
                    backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
                }
                drop(seg_tapes);
            }
            return final_loss;
        }

        let mut tapes: Vec<Option<Vec<GridTape>>> = Vec::with_capacity(self.blocks.len());
        let mut ckpt_xs: Vec<Buf> = if self.grad_ckpt {
            Vec::with_capacity(self.blocks.len())
        } else {
            Vec::new()
        };
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        let loop_mode = self.loop_mode;
        let loop_iters = self.loop_iters.max(1);
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            if self.grad_ckpt {
                let mut x_save = Buf::uninit(x.len());
                x_save.copy_range_from(0, &x, 0, x.len());
                ckpt_xs.push(x_save);
            }
            let st_arg = if self.stateful_kv {
                Some((
                    &mut self.st_bk[idx],
                    &mut self.st_bv[idx],
                    &mut self.st_bs[idx],
                    &mut self.st_bp[idx],
                    &mut self.st_act[idx],
                    self.reset_lanes.as_slice(),
                    self.bank_cap,
                ))
            } else {
                None
            };
            let is_looped = loop_mode != LoopMode::None
                && loop_iters > 1
                && b.attn_kind == AttnKind::MesKv
                && !b.swa_only
                && !self.stateful_kv;
            if is_looped {
                let mut btapes = Vec::with_capacity(loop_iters);
                match loop_mode {
                    LoopMode::SharedBank => {
                        let (nx, tape0, vr) = Self::forward_block_ex(
                            b,
                            moe_ref,
                            engram_raw.as_ref(),
                            &x,
                            batch,
                            seq_len,
                            if idx > 0 { v_first.as_ref() } else { None },
                            true,
                            None,
                            MesLoopFwdOpt::SharedWrite,
                        );
                        x = nx;
                        if idx == 0 {
                            v_first = Some(vr);
                        }
                        btapes.push(tape0);
                        for _ in 1..loop_iters {
                            let st = btapes[0].mes_shared_tape.as_ref().unwrap();
                            let (nx_l, tape_l, _vr_l) = Self::forward_block_ex(
                                b,
                                moe_ref,
                                engram_raw.as_ref(),
                                &x,
                                batch,
                                seq_len,
                                if idx > 0 { v_first.as_ref() } else { None },
                                true,
                                None,
                                MesLoopFwdOpt::SharedRead(st),
                            );
                            x = nx_l;
                            btapes.push(tape_l);
                        }
                    }
                    LoopMode::FullWrite => {
                        for iter in 0..loop_iters {
                            let opt = if iter == 0 {
                                MesLoopFwdOpt::Standard
                            } else {
                                MesLoopFwdOpt::FullWriteOffset(-1.5)
                            };
                            let (nx, tape, vr) = Self::forward_block_ex(
                                b,
                                moe_ref,
                                engram_raw.as_ref(),
                                &x,
                                batch,
                                seq_len,
                                if idx > 0 { v_first.as_ref() } else { None },
                                true,
                                None,
                                opt,
                            );
                            x = nx;
                            btapes.push(tape);
                            if idx == 0 && iter == 0 {
                                v_first = Some(vr);
                            }
                        }
                    }
                    LoopMode::None => unreachable!(),
                }
                if self.grad_ckpt {
                    tapes.push(None);
                } else {
                    tapes.push(Some(btapes));
                }
            } else {
                let (nx, tape, vr) = Self::forward_block(
                    b,
                    moe_ref,
                    engram_raw.as_ref(),
                    &x,
                    batch,
                    seq_len,
                    if idx > 0 { v_first.as_ref() } else { None },
                    true,
                    st_arg,
                );
                x = nx;
                if self.grad_ckpt {
                    tapes.push(None);
                } else {
                    tapes.push(Some(vec![tape]));
                }
                if idx == 0 {
                    v_first = Some(vr);
                }
            }
        }
        let tp_lm = tprof_mark();
        let h_f = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);

        let (loss, dh_f) = if vh == 0 {
            backend::lm_head_cross_entropy_backward_accum(
                &h_f,
                &self.tok_emb,
                targets,
                &mut self.g_emb,
                rows,
                d,
                v,
                loss_scale,
            )
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = v - vh;
            let mut head_tgts = Vec::with_capacity(rows);
            let mut tail_pos = Vec::new();
            let mut tail_tgts = Vec::new();
            for (pos, &tgt) in targets.iter().enumerate() {
                let r = self.tok_to_rank[tgt];
                if r < vh {
                    head_tgts.push(r);
                } else {
                    head_tgts.push(vh);
                    tail_pos.push(pos as i32);
                    tail_tgts.push(r - vh);
                }
            }
            let (mut total_loss, mut dh) = backend::lm_head_cross_entropy_backward_accum(
                &h_f,
                &self.tok_emb,
                &head_tgts,
                &mut self.g_emb,
                rows,
                d,
                vh + 1,
                loss_scale,
            );
            let n_tail = tail_pos.len();
            if n_tail > 0 {
                let tail_frac = (n_tail as f32) / (rows as f32);
                let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
                let (t_loss, dz_tail) = backend::lm_head_cross_entropy_backward_weighted(
                    &z_tail,
                    &self.w_tail,
                    &tail_tgts,
                    &mut self.g_w_tail,
                    n_tail,
                    rt,
                    vt,
                    loss_scale * tail_frac,
                    tail_frac,
                );
                total_loss += t_loss;
                let dh_tail = backend::linear(&dz_tail, &self.p_tail, n_tail, rt, d);
                let _ = backend::linear_backward(
                    &h_tail,
                    &dz_tail,
                    &self.p_tail,
                    &mut self.g_p_tail,
                    n_tail,
                    rt,
                    d,
                );
                backend::scatter_add_rows(&dh_tail, &tail_pos, &mut dh, d);
            }
            (total_loss, dh)
        };

        let mut dx =
            backend::rmsnorm_backward(&x, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        tprof_add(tp_lm, |s, ms| s.lm_head += ms);
        let mut dv_first_acc = if v_first.is_some() {
            Some(Buf::zeros(rows * d))
        } else {
            None
        };
        let mut d_engram_acc = self
            .engram
            .as_ref()
            .map(|eg| Buf::zeros(rows * eg.tables.len() * eg.head_dim));
        for i in (0..self.blocks.len()).rev() {
            let st_fin = if self.stateful_kv {
                Some((
                    &self.st_bk[i],
                    &self.st_bv[i],
                    &self.st_bs[i],
                    self.bank_cap,
                ))
            } else {
                None
            };
            let recomputed_tapes = if self.grad_ckpt {
                let (_nx, t_re, _vr) = Self::forward_block(
                    &mut self.blocks[i],
                    self.moe_bank.as_ref(),
                    engram_raw.as_ref(),
                    &ckpt_xs[i],
                    batch,
                    seq_len,
                    if i > 0 { v_first.as_ref() } else { None },
                    false,
                    None,
                );
                Some(vec![t_re])
            } else {
                None
            };
            let btapes = if let Some(ref tr) = recomputed_tapes {
                tr.as_slice()
            } else {
                tapes[i].as_ref().unwrap().as_slice()
            };
            if btapes.len() > 1 && loop_mode == LoopMode::SharedBank {
                let st = btapes[0].mes_shared_tape.as_ref().unwrap();
                let ext_len = st.n_chunks
                    * batch
                    * self.blocks[i].n_heads
                    * st.tape.bank_cap
                    * self.blocks[i].head_dim;
                let mut ext_gk = Buf::zeros(ext_len);
                let mut ext_gv = Buf::zeros(ext_len);
                for iter in (1..btapes.len()).rev() {
                    dx = Self::backward_block_ex(
                        &self.blocks[i],
                        self.moe_bank.as_ref(),
                        engram_raw.as_ref(),
                        &btapes[iter],
                        &dx,
                        &mut self.g_blocks[i],
                        self.g_moe_bank.as_mut(),
                        d_engram_acc.as_mut(),
                        if i > 0 { v_first.as_ref() } else { None },
                        if i > 0 { dv_first_acc.as_mut() } else { None },
                        None,
                        None,
                        MesLoopBwdOpt::SharedRead(st, &mut ext_gk, &mut ext_gv),
                    );
                }
                dx = if i > 0 {
                    Self::backward_block_ex(
                        &self.blocks[i],
                        self.moe_bank.as_ref(),
                        engram_raw.as_ref(),
                        &btapes[0],
                        &dx,
                        &mut self.g_blocks[i],
                        self.g_moe_bank.as_mut(),
                        d_engram_acc.as_mut(),
                        v_first.as_ref(),
                        dv_first_acc.as_mut(),
                        None,
                        None,
                        MesLoopBwdOpt::SharedWrite(&ext_gk, &ext_gv),
                    )
                } else {
                    Self::backward_block_ex(
                        &self.blocks[i],
                        self.moe_bank.as_ref(),
                        engram_raw.as_ref(),
                        &btapes[0],
                        &dx,
                        &mut self.g_blocks[i],
                        self.g_moe_bank.as_mut(),
                        d_engram_acc.as_mut(),
                        None,
                        None,
                        dv_first_acc.as_ref(),
                        None,
                        MesLoopBwdOpt::SharedWrite(&ext_gk, &ext_gv),
                    )
                };
            } else {
                for iter in (0..btapes.len()).rev() {
                    dx = if i > 0 {
                        Self::backward_block(
                            &self.blocks[i],
                            self.moe_bank.as_ref(),
                            engram_raw.as_ref(),
                            &btapes[iter],
                            &dx,
                            &mut self.g_blocks[i],
                            self.g_moe_bank.as_mut(),
                            d_engram_acc.as_mut(),
                            v_first.as_ref(),
                            dv_first_acc.as_mut(),
                            None,
                            st_fin,
                        )
                    } else {
                        Self::backward_block(
                            &self.blocks[i],
                            self.moe_bank.as_ref(),
                            engram_raw.as_ref(),
                            &btapes[iter],
                            &dx,
                            &mut self.g_blocks[i],
                            self.g_moe_bank.as_mut(),
                            d_engram_acc.as_mut(),
                            None,
                            None,
                            if iter == 0 {
                                dv_first_acc.as_ref()
                            } else {
                                None
                            },
                            st_fin,
                        )
                    };
                }
            }
        }
        if let (Some((ids, hd, is_v2)), Some(de_raw), Some(ref mut geg)) =
            (engram_ids, d_engram_acc, &mut self.g_engram)
        {
            scatter_engram_grads(geg, &ids, &de_raw, rows, hd, is_v2);
        }

        let tp_bemb = tprof_mark();
        if vh == 0 {
            backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        } else {
            let rt = self.cfg.tail_rank.max(64);
            if !in_head_pos.is_empty() {
                let dx_h = backend::gather_rows(&dx, &in_head_pos, d);
                backend::scatter_add_rows(&dx_h, &in_head_idx, &mut self.g_emb, d);
            }
            if let Some(ref t_emb) = in_tail_emb {
                let dx_t = backend::gather_rows(&dx, &in_tail_pos, d);
                let d_t_emb = backend::linear_backward(
                    &dx_t,
                    t_emb,
                    &self.p_tail,
                    &mut self.g_p_tail,
                    in_tail_pos.len(),
                    rt,
                    d,
                );
                backend::scatter_add_rows(&d_t_emb, &in_tail_idx, &mut self.g_w_tail, rt);
            }
        }
        tprof_add(tp_bemb, |s, ms| s.bwd_emb += ms);
        loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        let mut refs: Vec<&Buf> = vec![&self.g_emb, &self.g_norm_f];
        if self.cfg.adaptive_head > 0 {
            refs.push(&self.g_w_tail);
            refs.push(&self.g_p_tail);
        }
        if let Some(ref gmb) = self.g_moe_bank {
            for e in 0..MOE_EXPERTS {
                refs.push(&gmb.w1[e]);
                refs.push(&gmb.w2[e]);
            }
        }
        if let Some(ref geg) = self.g_engram {
            for t in &geg.tables {
                refs.push(t);
            }
        }
        for (b, g) in self.blocks.iter().zip(self.g_blocks.iter()) {
            refs.push(&g.norm1);
            refs.push(&g.qkv_w);
            refs.push(&g.q_norm);
            refs.push(&g.k_norm);
            refs.push(&g.v_res_alpha);
            refs.push(&g.out_proj_w);
            refs.push(&g.norm2);
            if b.attn_kind != AttnKind::FullCausal {
                refs.push(&g.gate_loc_w);
                refs.push(&g.gate_glb_w);
            }
            if (b.attn_kind == AttnKind::MesKv || b.attn_kind == AttnKind::Gdn) && !b.swa_only {
                refs.push(&g.beta_w);
                refs.push(&g.shift_w);
            }
            if b.attn_kind == AttnKind::Gdn && !b.swa_only {
                refs.push(&g.gdn_b_a);
                refs.push(&g.gdn_b_b);
                refs.push(&g.gdn_norm);
                if b.gdn_short_conv && b.gdn_conv_q.len() > 1 {
                    refs.push(&g.gdn_conv_q);
                    refs.push(&g.gdn_conv_k);
                    refs.push(&g.gdn_conv_v);
                }
                if b.gdn_ks_w.len() > 1 {
                    refs.push(&g.gdn_ks_w);
                }
            }
            if b.global_key_shift && b.ks_w.len() > 1 {
                refs.push(&g.ks_w);
            }
            if b.attn_kind == AttnKind::LiftingDsca {
                refs.push(&g.lift_w);
                refs.push(&g.lift_pos);
                refs.push(&g.lift_gamma);
            }
            if b.spec.dense_w > 0 || b.spec.looped_w > 0 || b.spec.clifford_w > 0 {
                refs.push(&g.w1);
                refs.push(&g.w2);
            }
            if b.spec.looped_w > 0 {
                refs.push(&g.film_g0);
                refs.push(&g.film_b0);
                refs.push(&g.gate0);
                refs.push(&g.film_g1);
                refs.push(&g.film_b1);
                refs.push(&g.gate1);
            }
            if b.spec.moe_d_e > 0 {
                refs.push(&g.router_w);
                refs.push(&g.moe_scale);
            }
            if b.spec.pkm_rank > 0 {
                refs.push(&g.k1_w);
                refs.push(&g.k2_w);
                refs.push(&g.u_w);
                refs.push(&g.val_bank);
            }
            if b.spec.use_engram {
                refs.push(&g.engram_proj);
                refs.push(&g.engram_gate);
            }
        }
        let tp_gn = tprof_mark();
        let gnorm = if max_grad_norm > 0.0 {
            backend::global_grad_norm(&refs, grad_scale)
        } else {
            0.0
        };
        tprof_add(tp_gn, |s, ms| s.opt_gnorm += ms);
        let tp_os = tprof_mark();
        let eff = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            grad_scale * (max_grad_norm / (gnorm + 1e-6))
        } else {
            grad_scale
        };
        self.step_count += 1;
        let s = self.step_count;
        self.opt_emb
            .step(&mut self.tok_emb, &self.g_emb, lr, wd, s, eff);
        if self.cfg.adaptive_head > 0 {
            self.opt_w_tail
                .step(&mut self.w_tail, &self.g_w_tail, lr, wd, s, eff);
            self.opt_p_tail
                .step(&mut self.p_tail, &self.g_p_tail, lr, wd, s, eff);
        }
        self.opt_norm_f
            .step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        if let (Some(ref mut omb), Some(ref mut mb), Some(ref gmb)) =
            (&mut self.opt_moe_bank, &mut self.moe_bank, &self.g_moe_bank)
        {
            omb.step(mb, gmb, lr, wd, s, eff);
        }
        if let (Some(ref mut oeg), Some(ref mut eg), Some(ref geg)) =
            (&mut self.opt_engram, &mut self.engram, &self.g_engram)
        {
            for ((o, t), g) in oeg
                .tables
                .iter_mut()
                .zip(eg.tables.iter_mut())
                .zip(geg.tables.iter())
            {
                o.step(t, g, lr * 4.0, 0.0, s, eff);
            }
        }
        #[cfg(feature = "cuda")]
        let use_batched_nm =
            self.cfg.use_normuon && backend::is_fast_gemm() && self.blocks.len() > 1;
        #[cfg(not(feature = "cuda"))]
        let use_batched_nm = false;

        for ((o, b), g) in self
            .opt_blocks
            .iter_mut()
            .zip(self.blocks.iter_mut())
            .zip(self.g_blocks.iter())
        {
            o.step(b, g, lr, wd, s, eff, use_batched_nm);
        }
        #[cfg(feature = "cuda")]
        if use_batched_nm {
            let nm_lr = lr * 6.0;
            // Batch 1: qkv_w across all blocks
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);
            for ((o, b), g) in self
                .opt_blocks
                .iter_mut()
                .zip(self.blocks.iter_mut())
                .zip(self.g_blocks.iter())
            {
                if o.qkv_w.use_normuon {
                    sh = (o.qkv_w.rows, o.qkv_w.cols);
                    pp.push(b.qkv_w.as_mut_ptr());
                    gp.push(g.qkv_w.as_ptr());
                    mp.push(o.qkv_w.m.as_mut_ptr());
                    vp.push(o.qkv_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() {
                backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
            }

            // Batch 2: out_proj_w across all blocks
            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            for ((o, b), g) in self
                .opt_blocks
                .iter_mut()
                .zip(self.blocks.iter_mut())
                .zip(self.g_blocks.iter())
            {
                if o.out_proj_w.use_normuon {
                    sh = (o.out_proj_w.rows, o.out_proj_w.cols);
                    pp.push(b.out_proj_w.as_mut_ptr());
                    gp.push(g.out_proj_w.as_ptr());
                    mp.push(o.out_proj_w.m.as_mut_ptr());
                    vp.push(o.out_proj_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() {
                backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
            }

            // Batch 3 & 4: w1 and w2 grouped by shape
            use std::collections::BTreeMap;
            let mut w1_groups: BTreeMap<
                (usize, usize),
                (Vec<*mut f32>, Vec<*const f32>, Vec<*mut f32>, Vec<*mut f32>),
            > = BTreeMap::new();
            let mut w2_groups: BTreeMap<
                (usize, usize),
                (Vec<*mut f32>, Vec<*const f32>, Vec<*mut f32>, Vec<*mut f32>),
            > = BTreeMap::new();
            for ((o, b), g) in self
                .opt_blocks
                .iter_mut()
                .zip(self.blocks.iter_mut())
                .zip(self.g_blocks.iter())
            {
                if b.spec.dense_w > 0 || b.spec.looped_w > 0 || b.spec.clifford_w > 0 {
                    if o.w1.use_normuon {
                        let e = w1_groups.entry((o.w1.rows, o.w1.cols)).or_default();
                        e.0.push(b.w1.as_mut_ptr());
                        e.1.push(g.w1.as_ptr());
                        e.2.push(o.w1.m.as_mut_ptr());
                        e.3.push(o.w1.v.as_mut_ptr());
                    }
                    if o.w2.use_normuon {
                        let e = w2_groups.entry((o.w2.rows, o.w2.cols)).or_default();
                        e.0.push(b.w2.as_mut_ptr());
                        e.1.push(g.w2.as_ptr());
                        e.2.push(o.w2.m.as_mut_ptr());
                        e.3.push(o.w2.v.as_mut_ptr());
                    }
                }
            }
            for ((r, c), (pp, gp, mp, vp)) in w1_groups {
                backend::normuon_step_batched(&pp, &gp, &mp, &vp, r, c, nm_lr, wd, s, eff);
            }
            for ((r, c), (pp, gp, mp, vp)) in w2_groups {
                backend::normuon_step_batched(&pp, &gp, &mp, &vp, r, c, nm_lr, wd, s, eff);
            }
        }
        tprof_add(tp_os, |s, ms| s.opt_step += ms);
        if tprof_active() {
            TPROF.with(|p| {
                let st = p.borrow();
                let fwd_sum = st.fwd_emb + st.fwd_qkv + st.fwd_mes + st.fwd_sdpa + st.fwd_oproj + st.fwd_ffn;
                let bwd_sum = st.bwd_ffn + st.bwd_oproj + st.bwd_sdpa + st.bwd_mes + st.bwd_qkv + st.bwd_emb;
                let opt_sum = st.zero_grad + st.opt_gnorm + st.opt_step;
                let tot = fwd_sum + st.lm_head + bwd_sum + opt_sum;
                println!("  [TRAIN_PROF step=6 tot={:.2}ms] FWD={:.2}ms (emb={:.2} qkv+prep={:.2} mes={:.2} sdpa={:.2} oproj={:.2} ffn={:.2}) | LM_HEAD={:.2}ms | BWD={:.2}ms (ffn={:.2} oproj={:.2} sdpa={:.2} mes={:.2} qkv+prep={:.2} emb={:.2}) | OPT={:.2}ms (zero={:.2} gnorm={:.2} adamw={:.2})",
                    tot, fwd_sum, st.fwd_emb, st.fwd_qkv, st.fwd_mes, st.fwd_sdpa, st.fwd_oproj, st.fwd_ffn,
                    st.lm_head,
                    bwd_sum, st.bwd_ffn, st.bwd_oproj, st.bwd_sdpa, st.bwd_mes, st.bwd_qkv, st.bwd_emb,
                    opt_sum, st.zero_grad, st.opt_gnorm, st.opt_step);
            });
        }
        gnorm
    }

    pub fn eval_loss(&mut self, tokens: &[usize], targets: &[usize]) -> f32 {
        let l = tokens.len();
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(l * d);
            let mut hp = Vec::new();
            let mut hi = Vec::new();
            let mut tp = Vec::new();
            let mut ti = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh {
                    hp.push(pos as i32);
                    hi.push(r as i32);
                } else {
                    tp.push(pos as i32);
                    ti.push((r - vh) as i32);
                }
            }
            if !hi.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &hi, d);
                backend::scatter_rows(&he, &hp, &mut out, d);
            }
            if !ti.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &ti, rt);
                let tproj = backend::linear(&te, &self.p_tail, ti.len(), rt, d);
                backend::scatter_rows(&tproj, &tp, &mut out, d);
            }
            out
        };
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, 1, l, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, l)
        });
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        let loop_mode = self.loop_mode;
        let loop_iters = self.loop_iters.max(1);
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let is_looped = loop_mode != LoopMode::None
                && loop_iters > 1
                && b.attn_kind == AttnKind::MesKv
                && !b.swa_only;
            if is_looped {
                match loop_mode {
                    LoopMode::SharedBank => {
                        let (nx, tape0, vr) = Self::forward_block_ex(
                            b,
                            moe_ref,
                            engram_raw.as_ref(),
                            &x,
                            1,
                            l,
                            if idx > 0 { v_first.as_ref() } else { None },
                            false,
                            None,
                            MesLoopFwdOpt::SharedWrite,
                        );
                        x = nx;
                        if idx == 0 {
                            v_first = Some(vr);
                        }
                        let st = tape0.mes_shared_tape.as_ref().unwrap();
                        for _ in 1..loop_iters {
                            let (nx_l, _tape_l, _vr_l) = Self::forward_block_ex(
                                b,
                                moe_ref,
                                engram_raw.as_ref(),
                                &x,
                                1,
                                l,
                                if idx > 0 { v_first.as_ref() } else { None },
                                false,
                                None,
                                MesLoopFwdOpt::SharedRead(st),
                            );
                            x = nx_l;
                        }
                    }
                    LoopMode::FullWrite => {
                        for iter in 0..loop_iters {
                            let opt = if iter == 0 {
                                MesLoopFwdOpt::Standard
                            } else {
                                MesLoopFwdOpt::FullWriteOffset(-1.5)
                            };
                            let (nx, _tape, vr) = Self::forward_block_ex(
                                b,
                                moe_ref,
                                engram_raw.as_ref(),
                                &x,
                                1,
                                l,
                                if idx > 0 { v_first.as_ref() } else { None },
                                false,
                                None,
                                opt,
                            );
                            x = nx;
                            if idx == 0 && iter == 0 {
                                v_first = Some(vr);
                            }
                        }
                    }
                    LoopMode::None => unreachable!(),
                }
            } else {
                let (nx, _tape, vr) = Self::forward_block(
                    b,
                    moe_ref,
                    engram_raw.as_ref(),
                    &x,
                    1,
                    l,
                    if idx > 0 { v_first.as_ref() } else { None },
                    false,
                    None,
                );
                x = nx;
                if idx == 0 {
                    v_first = Some(vr);
                }
            }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        if vh == 0 {
            let logits = backend::linear(&h_f, &self.tok_emb, l, d, self.cfg.vocab_size);
            backend::cross_entropy(&logits, targets, l, self.cfg.vocab_size).0
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = self.cfg.vocab_size - vh;
            let mut head_tgts = Vec::with_capacity(l);
            let mut tail_pos = Vec::new();
            let mut tail_tgts = Vec::new();
            for (pos, &tgt) in targets.iter().enumerate() {
                let r = self.tok_to_rank[tgt];
                if r < vh {
                    head_tgts.push(r);
                } else {
                    head_tgts.push(vh);
                    tail_pos.push(pos as i32);
                    tail_tgts.push(r - vh);
                }
            }
            let logits_h = backend::linear(&h_f, &self.tok_emb, l, d, vh + 1);
            let mut total_loss = backend::cross_entropy(&logits_h, &head_tgts, l, vh + 1).0;
            let n_tail = tail_pos.len();
            if n_tail > 0 {
                let tail_frac = (n_tail as f32) / (l as f32);
                let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
                let logits_t = backend::linear(&z_tail, &self.w_tail, n_tail, rt, vt);
                let t_loss = backend::cross_entropy(&logits_t, &tail_tgts, n_tail, vt).0;
                total_loss += t_loss * tail_frac;
            }
            total_loss
        }
    }

    /// Evaluate loss on a single sequence while collecting per-layer MES-KV merge/evict/drop statistics.
    pub fn eval_loss_with_mes_stats(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
    ) -> (f32, Vec<MesLayerStat>) {
        let l = tokens.len();
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(l * d);
            let mut hp = Vec::new();
            let mut hi = Vec::new();
            let mut tp = Vec::new();
            let mut ti = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh {
                    hp.push(pos as i32);
                    hi.push(r as i32);
                } else {
                    tp.push(pos as i32);
                    ti.push((r - vh) as i32);
                }
            }
            if !hi.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &hi, d);
                backend::scatter_rows(&he, &hp, &mut out, d);
            }
            if !ti.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &ti, rt);
                let tproj = backend::linear(&te, &self.p_tail, ti.len(), rt, d);
                backend::scatter_rows(&tproj, &tp, &mut out, d);
            }
            out
        };
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, 1, l, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, l)
        });
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        let mut stats = Vec::new();
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let (nx, tape, vr) = Self::forward_block(
                b,
                moe_ref,
                engram_raw.as_ref(),
                &x,
                1,
                l,
                if idx > 0 { v_first.as_ref() } else { None },
                false,
                None,
            );
            if let Some(ref mt) = tape.mes_tape {
                let n_heads = b.n_heads;
                let bank_cap = mt.bank_cap;
                let chunk_sz = mt.chunk_sz;
                let n_chunks = (l + chunk_sz - 1) / chunk_sz;
                let upd_len = if n_chunks > 1 {
                    ((n_chunks - 1) * chunk_sz).min(l)
                } else {
                    0
                };
                let raw_f = mt.assign.to_vec();
                let mut inserts = 0usize;
                let mut merges = 0usize;
                let mut evicts = 0usize;
                let mut drops = 0usize;
                let mut active_slots_sum = 0usize;
                let mut seen = vec![false; bank_cap];
                for h in 0..n_heads {
                    seen.fill(false);
                    let base = h * l;
                    for t in 0..upd_len {
                        let raw = raw_f[base + t].to_bits() as i32;
                        if raw == -1_000_000 {
                            drops += 1;
                        } else if raw >= 0 {
                            merges += 1;
                        } else {
                            let m = (-raw - 1) as usize;
                            if m < bank_cap {
                                if !seen[m] {
                                    seen[m] = true;
                                    inserts += 1;
                                } else {
                                    evicts += 1;
                                }
                            }
                        }
                    }
                    active_slots_sum += seen.iter().filter(|&&v| v).count();
                }
                stats.push(MesLayerStat {
                    layer_idx: idx,
                    n_heads,
                    bank_cap,
                    updated_tokens: upd_len * n_heads,
                    inserts,
                    merges,
                    evicts,
                    drops,
                    active_slots_sum,
                });
            }
            x = nx;
            if idx == 0 {
                v_first = Some(vr);
            }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let loss = if vh == 0 {
            let logits = backend::linear(&h_f, &self.tok_emb, l, d, self.cfg.vocab_size);
            backend::cross_entropy(&logits, targets, l, self.cfg.vocab_size).0
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = self.cfg.vocab_size - vh;
            let mut head_tgts = Vec::with_capacity(l);
            let mut tail_pos = Vec::new();
            let mut tail_tgts = Vec::new();
            for (pos, &tgt) in targets.iter().enumerate() {
                let r = self.tok_to_rank[tgt];
                if r < vh {
                    head_tgts.push(r);
                } else {
                    head_tgts.push(vh);
                    tail_pos.push(pos as i32);
                    tail_tgts.push(r - vh);
                }
            }
            let logits_h = backend::linear(&h_f, &self.tok_emb, l, d, vh + 1);
            let mut total_loss = backend::cross_entropy(&logits_h, &head_tgts, l, vh + 1).0;
            let n_tail = tail_pos.len();
            if n_tail > 0 {
                let tail_frac = (n_tail as f32) / (l as f32);
                let h_tail = backend::gather_rows(&h_f, &tail_pos, d);
                let z_tail = backend::matmul_nn(&h_tail, &self.p_tail, n_tail, d, rt);
                let logits_t = backend::linear(&z_tail, &self.w_tail, n_tail, rt, vt);
                let t_loss = backend::cross_entropy(&logits_t, &tail_tgts, n_tail, vt).0;
                total_loss += t_loss * tail_frac;
            }
            total_loss
        };
        (loss, stats)
    }

    /// Evaluate exact-match accuracy and cross-entropy loss at specific `query_positions`.
    /// Works seamlessly at any evaluation sequence length (e.g., 4x length extrapolation).
    pub fn eval_positions_acc(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        query_positions: &[usize],
    ) -> (f32, usize, usize) {
        let l = tokens.len();
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, 1, l, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, l)
        });
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        let loop_mode = self.loop_mode;
        let loop_iters = self.loop_iters.max(1);
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let is_looped = loop_mode != LoopMode::None
                && loop_iters > 1
                && b.attn_kind == AttnKind::MesKv
                && !b.swa_only;
            if is_looped {
                match loop_mode {
                    LoopMode::SharedBank => {
                        let (nx, tape0, vr) = Self::forward_block_ex(
                            b,
                            moe_ref,
                            engram_raw.as_ref(),
                            &x,
                            1,
                            l,
                            if idx > 0 { v_first.as_ref() } else { None },
                            false,
                            None,
                            MesLoopFwdOpt::SharedWrite,
                        );
                        x = nx;
                        if idx == 0 {
                            v_first = Some(vr);
                        }
                        let st = tape0.mes_shared_tape.as_ref().unwrap();
                        for _ in 1..loop_iters {
                            let (nx_l, _tape_l, _vr_l) = Self::forward_block_ex(
                                b,
                                moe_ref,
                                engram_raw.as_ref(),
                                &x,
                                1,
                                l,
                                if idx > 0 { v_first.as_ref() } else { None },
                                false,
                                None,
                                MesLoopFwdOpt::SharedRead(st),
                            );
                            x = nx_l;
                        }
                    }
                    LoopMode::FullWrite => {
                        for iter in 0..loop_iters {
                            let opt = if iter == 0 {
                                MesLoopFwdOpt::Standard
                            } else {
                                MesLoopFwdOpt::FullWriteOffset(-1.5)
                            };
                            let (nx, _tape, vr) = Self::forward_block_ex(
                                b,
                                moe_ref,
                                engram_raw.as_ref(),
                                &x,
                                1,
                                l,
                                if idx > 0 { v_first.as_ref() } else { None },
                                false,
                                None,
                                opt,
                            );
                            x = nx;
                            if idx == 0 && iter == 0 {
                                v_first = Some(vr);
                            }
                        }
                    }
                    LoopMode::None => unreachable!(),
                }
            } else {
                let (nx, _tape, vr) = Self::forward_block(
                    b,
                    moe_ref,
                    engram_raw.as_ref(),
                    &x,
                    1,
                    l,
                    if idx > 0 { v_first.as_ref() } else { None },
                    false,
                    None,
                );
                x = nx;
                if idx == 0 {
                    v_first = Some(vr);
                }
            }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let q_i32: Vec<i32> = query_positions.iter().map(|&p| p as i32).collect();
        let h_q = backend::gather_rows(&h_f, &q_i32, d);
        let logits_q = backend::linear(&h_q, &self.tok_emb, query_positions.len(), d, v);
        let l_host = logits_q.to_vec();
        let mut ce_sum = 0.0f64;
        let mut correct = 0usize;
        for (qi, &pos) in query_positions.iter().enumerate() {
            let row = &l_host[qi * v..(qi + 1) * v];
            let tgt = targets[pos];
            let mut max_v = f32::NEG_INFINITY;
            let mut argmax = 0usize;
            for (i, &val) in row.iter().enumerate() {
                if val > max_v {
                    max_v = val;
                    argmax = i;
                }
            }
            if argmax == tgt {
                correct += 1;
            }
            let sum_exp: f64 = row.iter().map(|&val| ((val - max_v) as f64).exp()).sum();
            let log_p = (row[tgt] - max_v) as f64 - sum_exp.ln();
            ce_sum -= log_p;
        }
        let n = query_positions.len().max(1);
        ((ce_sum / n as f64) as f32, correct, query_positions.len())
    }

    /// Forward + backward computing Cross-Entropy loss ONLY at `query_positions` (indices in `0..batch*seq_len`).
    /// Eliminates random noise token gradient dilution on synthetic recall/state-tracking benchmarks.
    pub fn forward_backward_masked(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        query_positions: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> f32 {
        let rows = batch * seq_len;
        let d = self.cfg.dim;
        let v = self.cfg.vocab_size;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, batch, seq_len, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, rows)
        });
        let mut tapes: Vec<Vec<GridTape>> = Vec::with_capacity(self.blocks.len());
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        let loop_mode = self.loop_mode;
        let loop_iters = self.loop_iters.max(1);
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let is_looped = loop_mode != LoopMode::None
                && loop_iters > 1
                && b.attn_kind == AttnKind::MesKv
                && !b.swa_only;
            let mut btapes = Vec::with_capacity(if is_looped { loop_iters } else { 1 });
            if is_looped {
                match loop_mode {
                    LoopMode::SharedBank => {
                        let (nx, tape0, vr) = Self::forward_block_ex(
                            b,
                            moe_ref,
                            engram_raw.as_ref(),
                            &x,
                            batch,
                            seq_len,
                            if idx > 0 { v_first.as_ref() } else { None },
                            true,
                            None,
                            MesLoopFwdOpt::SharedWrite,
                        );
                        x = nx;
                        if idx == 0 {
                            v_first = Some(vr);
                        }
                        btapes.push(tape0);
                        for _ in 1..loop_iters {
                            let st = btapes[0].mes_shared_tape.as_ref().unwrap();
                            let (nx_l, tape_l, _vr_l) = Self::forward_block_ex(
                                b,
                                moe_ref,
                                engram_raw.as_ref(),
                                &x,
                                batch,
                                seq_len,
                                if idx > 0 { v_first.as_ref() } else { None },
                                true,
                                None,
                                MesLoopFwdOpt::SharedRead(st),
                            );
                            x = nx_l;
                            btapes.push(tape_l);
                        }
                    }
                    LoopMode::FullWrite => {
                        for iter in 0..loop_iters {
                            let opt = if iter == 0 {
                                MesLoopFwdOpt::Standard
                            } else {
                                MesLoopFwdOpt::FullWriteOffset(-1.5)
                            };
                            let (nx, tape, vr) = Self::forward_block_ex(
                                b,
                                moe_ref,
                                engram_raw.as_ref(),
                                &x,
                                batch,
                                seq_len,
                                if idx > 0 { v_first.as_ref() } else { None },
                                true,
                                None,
                                opt,
                            );
                            x = nx;
                            btapes.push(tape);
                            if idx == 0 && iter == 0 {
                                v_first = Some(vr);
                            }
                        }
                    }
                    LoopMode::None => unreachable!(),
                }
            } else {
                let (nx, tape, vr) = Self::forward_block(
                    b,
                    moe_ref,
                    engram_raw.as_ref(),
                    &x,
                    batch,
                    seq_len,
                    if idx > 0 { v_first.as_ref() } else { None },
                    true,
                    None,
                );
                x = nx;
                btapes.push(tape);
                if idx == 0 {
                    v_first = Some(vr);
                }
            }
            tapes.push(btapes);
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);

        let q_pos_i32: Vec<i32> = query_positions.iter().map(|&p| p as i32).collect();
        let q_tgts: Vec<usize> = query_positions.iter().map(|&p| targets[p]).collect();
        let n_q = query_positions.len();
        let h_q = backend::gather_rows(&h_f, &q_pos_i32, d);
        let (loss, dh_q) = backend::lm_head_cross_entropy_backward_accum(
            &h_q,
            &self.tok_emb,
            &q_tgts,
            &mut self.g_emb,
            n_q,
            d,
            v,
            1.0,
        );
        let mut dh_f = Buf::zeros(rows * d);
        backend::scatter_rows(&dh_q, &q_pos_i32, &mut dh_f, d);

        let mut dx =
            backend::rmsnorm_backward(&x, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        let mut dv_first_acc = if v_first.is_some() {
            Some(Buf::zeros(rows * d))
        } else {
            None
        };
        let mut d_engram_acc = self
            .engram
            .as_ref()
            .map(|eg| Buf::zeros(rows * eg.tables.len() * eg.head_dim));
        for i in (0..self.blocks.len()).rev() {
            let btapes = &tapes[i];
            if btapes.len() > 1 && loop_mode == LoopMode::SharedBank {
                let st = btapes[0].mes_shared_tape.as_ref().unwrap();
                let ext_len = st.n_chunks
                    * batch
                    * self.blocks[i].n_heads
                    * st.tape.bank_cap
                    * self.blocks[i].head_dim;
                let mut ext_gk = Buf::zeros(ext_len);
                let mut ext_gv = Buf::zeros(ext_len);
                for iter in (1..btapes.len()).rev() {
                    dx = Self::backward_block_ex(
                        &self.blocks[i],
                        self.moe_bank.as_ref(),
                        engram_raw.as_ref(),
                        &btapes[iter],
                        &dx,
                        &mut self.g_blocks[i],
                        self.g_moe_bank.as_mut(),
                        d_engram_acc.as_mut(),
                        if i > 0 { v_first.as_ref() } else { None },
                        if i > 0 { dv_first_acc.as_mut() } else { None },
                        None,
                        None,
                        MesLoopBwdOpt::SharedRead(st, &mut ext_gk, &mut ext_gv),
                    );
                }
                dx = if i > 0 {
                    Self::backward_block_ex(
                        &self.blocks[i],
                        self.moe_bank.as_ref(),
                        engram_raw.as_ref(),
                        &btapes[0],
                        &dx,
                        &mut self.g_blocks[i],
                        self.g_moe_bank.as_mut(),
                        d_engram_acc.as_mut(),
                        v_first.as_ref(),
                        dv_first_acc.as_mut(),
                        None,
                        None,
                        MesLoopBwdOpt::SharedWrite(&ext_gk, &ext_gv),
                    )
                } else {
                    Self::backward_block_ex(
                        &self.blocks[i],
                        self.moe_bank.as_ref(),
                        engram_raw.as_ref(),
                        &btapes[0],
                        &dx,
                        &mut self.g_blocks[i],
                        self.g_moe_bank.as_mut(),
                        d_engram_acc.as_mut(),
                        None,
                        None,
                        dv_first_acc.as_ref(),
                        None,
                        MesLoopBwdOpt::SharedWrite(&ext_gk, &ext_gv),
                    )
                };
            } else {
                for iter in (0..btapes.len()).rev() {
                    dx = if i > 0 {
                        Self::backward_block(
                            &self.blocks[i],
                            self.moe_bank.as_ref(),
                            engram_raw.as_ref(),
                            &btapes[iter],
                            &dx,
                            &mut self.g_blocks[i],
                            self.g_moe_bank.as_mut(),
                            d_engram_acc.as_mut(),
                            v_first.as_ref(),
                            dv_first_acc.as_mut(),
                            None,
                            None,
                        )
                    } else {
                        Self::backward_block(
                            &self.blocks[i],
                            self.moe_bank.as_ref(),
                            engram_raw.as_ref(),
                            &btapes[iter],
                            &dx,
                            &mut self.g_blocks[i],
                            self.g_moe_bank.as_mut(),
                            d_engram_acc.as_mut(),
                            None,
                            None,
                            if iter == 0 {
                                dv_first_acc.as_ref()
                            } else {
                                None
                            },
                            None,
                        )
                    };
                }
            }
        }
        backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        loss
    }

    pub fn sample_next_token(
        &mut self,
        tokens: &[usize],
        temp: f32,
        top_k: usize,
        rng: &mut Rng,
    ) -> usize {
        let l = tokens.len();
        let d = self.cfg.dim;
        let vh = self.cfg.adaptive_head;
        let mut x = if vh == 0 {
            backend::embed_lookup(&self.tok_emb, tokens, d)
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let mut out = Buf::zeros(l * d);
            let mut hp = Vec::new();
            let mut hi = Vec::new();
            let mut tp = Vec::new();
            let mut ti = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let r = self.tok_to_rank[tok];
                if r < vh {
                    hp.push(pos as i32);
                    hi.push(r as i32);
                } else {
                    tp.push(pos as i32);
                    ti.push((r - vh) as i32);
                }
            }
            if !hi.is_empty() {
                let he = backend::gather_rows(&self.tok_emb, &hi, d);
                backend::scatter_rows(&he, &hp, &mut out, d);
            }
            if !ti.is_empty() {
                let te = backend::gather_rows(&self.w_tail, &ti, rt);
                let tproj = backend::linear(&te, &self.p_tail, ti.len(), rt, d);
                backend::scatter_rows(&tproj, &tp, &mut out, d);
            }
            out
        };
        let engram_raw = self.engram.as_ref().map(|eg| {
            let ids = hash_engram_ids(tokens, 1, l, eg.n_slots, eg.is_v2);
            gather_engram_raw(eg, &ids, l)
        });
        let mut v_first: Option<Buf> = None;
        let moe_ref = self.moe_bank.as_ref();
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            let (nx, _tape, vr) = Self::forward_block(
                b,
                moe_ref,
                engram_raw.as_ref(),
                &x,
                1,
                l,
                if idx > 0 { v_first.as_ref() } else { None },
                false,
                None,
            );
            x = nx;
            if idx == 0 {
                v_first = Some(vr);
            }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, l, d, 1e-6);
        let h_last = backend::gather_rows(&h_f, &[(l - 1) as i32], d);

        let v = self.cfg.vocab_size;
        let log_probs: Vec<f32> = if vh == 0 {
            let logits = backend::linear(&h_last, &self.tok_emb, 1, d, v).to_vec();
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = mx + logits.iter().map(|&z| (z - mx).exp()).sum::<f32>().ln();
            logits.into_iter().map(|z| z - lse).collect()
        } else {
            let rt = self.cfg.tail_rank.max(64);
            let vt = v - vh;
            let lh = backend::linear(&h_last, &self.tok_emb, 1, d, vh + 1).to_vec();
            let mxh = lh.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lseh = mxh + lh.iter().map(|&z| (z - mxh).exp()).sum::<f32>().ln();
            let log_p_tail_cls = lh[vh] - lseh;

            let z_tail = backend::matmul_nn(&h_last, &self.p_tail, 1, d, rt);
            let lt = backend::linear(&z_tail, &self.w_tail, 1, rt, vt).to_vec();
            let mxt = lt.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lset = mxt + lt.iter().map(|&z| (z - mxt).exp()).sum::<f32>().ln();

            let mut lp = vec![f32::NEG_INFINITY; v];
            for tok in 0..v {
                let r = self.tok_to_rank[tok];
                lp[tok] = if r < vh {
                    lh[r] - lseh
                } else {
                    log_p_tail_cls + (lt[r - vh] - lset)
                };
            }
            lp
        };

        if temp <= 1e-4 {
            return log_probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0);
        }
        let mut pairs: Vec<(usize, f32)> = log_probs
            .into_iter()
            .enumerate()
            .map(|(i, lp)| (i, lp / temp))
            .collect();
        let k = top_k.min(pairs.len()).max(1);
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap());
        pairs.truncate(k);
        let mx = pairs
            .iter()
            .map(|&(_, s)| s)
            .fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = pairs.iter().map(|&(_, s)| (s - mx).exp()).collect();
        let sum: f32 = weights.iter().sum();
        let mut r = rng.uniform_f32() * sum;
        for (idx, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return pairs[idx].0;
            }
        }
        pairs[0].0
    }

    pub fn state_refs(&self) -> Vec<&Buf> {
        let mut r: Vec<&Buf> = vec![&self.tok_emb, &self.w_tail, &self.p_tail, &self.norm_f];
        self.opt_emb.push_refs(&mut r);
        self.opt_w_tail.push_refs(&mut r);
        self.opt_p_tail.push_refs(&mut r);
        self.opt_norm_f.push_refs(&mut r);
        if let (Some(ref mb), Some(ref omb)) = (&self.moe_bank, &self.opt_moe_bank) {
            for e in 0..MOE_EXPERTS {
                r.push(&mb.w1[e]);
                r.push(&mb.w2[e]);
                omb.w1[e].push_refs(&mut r);
                omb.w2[e].push_refs(&mut r);
            }
        }
        if let (Some(ref eg), Some(ref oeg)) = (&self.engram, &self.opt_engram) {
            for (t, o) in eg.tables.iter().zip(oeg.tables.iter()) {
                r.push(t);
                o.push_refs(&mut r);
            }
        }
        for (b, o) in self.blocks.iter().zip(self.opt_blocks.iter()) {
            r.push(&b.norm1);
            r.push(&b.qkv_w);
            r.push(&b.q_norm);
            r.push(&b.k_norm);
            r.push(&b.v_res_alpha);
            r.push(&b.lift_w);
            r.push(&b.lift_pos);
            r.push(&b.lift_gamma);
            r.push(&b.gate_loc_w);
            r.push(&b.gate_glb_w);
            r.push(&b.out_proj_w);
            r.push(&b.norm2);
            r.push(&b.w1);
            r.push(&b.w2);
            r.push(&b.film_g0);
            r.push(&b.film_b0);
            r.push(&b.gate0);
            r.push(&b.film_g1);
            r.push(&b.film_b1);
            r.push(&b.gate1);
            r.push(&b.router_w);
            r.push(&b.moe_scale);
            r.push(&b.k1_w);
            r.push(&b.k2_w);
            r.push(&b.u_w);
            r.push(&b.val_bank);
            r.push(&b.engram_proj);
            r.push(&b.engram_gate);
            o.norm1.push_refs(&mut r);
            o.qkv_w.push_refs(&mut r);
            o.q_norm.push_refs(&mut r);
            o.k_norm.push_refs(&mut r);
            o.v_res_alpha.push_refs(&mut r);
            o.lift_w.push_refs(&mut r);
            o.lift_pos.push_refs(&mut r);
            o.lift_gamma.push_refs(&mut r);
            o.gate_loc_w.push_refs(&mut r);
            o.gate_glb_w.push_refs(&mut r);
            o.out_proj_w.push_refs(&mut r);
            o.norm2.push_refs(&mut r);
            o.w1.push_refs(&mut r);
            o.w2.push_refs(&mut r);
            o.film_g0.push_refs(&mut r);
            o.film_b0.push_refs(&mut r);
            o.gate0.push_refs(&mut r);
            o.film_g1.push_refs(&mut r);
            o.film_b1.push_refs(&mut r);
            o.gate1.push_refs(&mut r);
            o.router_w.push_refs(&mut r);
            o.moe_scale.push_refs(&mut r);
            o.k1_w.push_refs(&mut r);
            o.k2_w.push_refs(&mut r);
            o.u_w.push_refs(&mut r);
            o.val_bank.push_refs(&mut r);
            o.engram_proj.push_refs(&mut r);
            o.engram_gate.push_refs(&mut r);
            if b.attn_kind == AttnKind::MesKv {
                r.push(&b.beta_w);
                o.beta_w.push_refs(&mut r);
                r.push(&b.shift_w);
                o.shift_w.push_refs(&mut r);
            }
            if b.global_key_shift && b.ks_w.len() > 1 {
                r.push(&b.ks_w);
                o.ks_w.push_refs(&mut r);
            }
        }
        r
    }

    pub fn state_mut(&mut self) -> Vec<&mut Buf> {
        let mut r: Vec<&mut Buf> = vec![
            &mut self.tok_emb,
            &mut self.w_tail,
            &mut self.p_tail,
            &mut self.norm_f,
        ];
        self.opt_emb.push_mut(&mut r);
        self.opt_w_tail.push_mut(&mut r);
        self.opt_p_tail.push_mut(&mut r);
        self.opt_norm_f.push_mut(&mut r);
        if let (Some(ref mut mb), Some(ref mut omb)) = (&mut self.moe_bank, &mut self.opt_moe_bank)
        {
            for (((w1, w2), ow1), ow2) in mb
                .w1
                .iter_mut()
                .zip(mb.w2.iter_mut())
                .zip(omb.w1.iter_mut())
                .zip(omb.w2.iter_mut())
            {
                r.push(w1);
                r.push(w2);
                ow1.push_mut(&mut r);
                ow2.push_mut(&mut r);
            }
        }
        if let (Some(ref mut eg), Some(ref mut oeg)) = (&mut self.engram, &mut self.opt_engram) {
            for (t, o) in eg.tables.iter_mut().zip(oeg.tables.iter_mut()) {
                r.push(t);
                o.push_mut(&mut r);
            }
        }
        for (b, o) in self.blocks.iter_mut().zip(self.opt_blocks.iter_mut()) {
            let is_mes = b.attn_kind == AttnKind::MesKv;
            r.push(&mut b.norm1);
            r.push(&mut b.qkv_w);
            r.push(&mut b.q_norm);
            r.push(&mut b.k_norm);
            r.push(&mut b.v_res_alpha);
            r.push(&mut b.lift_w);
            r.push(&mut b.lift_pos);
            r.push(&mut b.lift_gamma);
            r.push(&mut b.gate_loc_w);
            r.push(&mut b.gate_glb_w);
            r.push(&mut b.out_proj_w);
            r.push(&mut b.norm2);
            r.push(&mut b.w1);
            r.push(&mut b.w2);
            r.push(&mut b.film_g0);
            r.push(&mut b.film_b0);
            r.push(&mut b.gate0);
            r.push(&mut b.film_g1);
            r.push(&mut b.film_b1);
            r.push(&mut b.gate1);
            r.push(&mut b.router_w);
            r.push(&mut b.moe_scale);
            r.push(&mut b.k1_w);
            r.push(&mut b.k2_w);
            r.push(&mut b.u_w);
            r.push(&mut b.val_bank);
            r.push(&mut b.engram_proj);
            r.push(&mut b.engram_gate);
            o.norm1.push_mut(&mut r);
            o.qkv_w.push_mut(&mut r);
            o.q_norm.push_mut(&mut r);
            o.k_norm.push_mut(&mut r);
            o.v_res_alpha.push_mut(&mut r);
            o.lift_w.push_mut(&mut r);
            o.lift_pos.push_mut(&mut r);
            o.lift_gamma.push_mut(&mut r);
            o.gate_loc_w.push_mut(&mut r);
            o.gate_glb_w.push_mut(&mut r);
            o.out_proj_w.push_mut(&mut r);
            o.norm2.push_mut(&mut r);
            o.w1.push_mut(&mut r);
            o.w2.push_mut(&mut r);
            o.film_g0.push_mut(&mut r);
            o.film_b0.push_mut(&mut r);
            o.gate0.push_mut(&mut r);
            o.film_g1.push_mut(&mut r);
            o.film_b1.push_mut(&mut r);
            o.gate1.push_mut(&mut r);
            o.router_w.push_mut(&mut r);
            o.moe_scale.push_mut(&mut r);
            o.k1_w.push_mut(&mut r);
            o.k2_w.push_mut(&mut r);
            o.u_w.push_mut(&mut r);
            o.val_bank.push_mut(&mut r);
            o.engram_proj.push_mut(&mut r);
            o.engram_gate.push_mut(&mut r);
            let has_ks = b.global_key_shift && b.ks_w.len() > 1;
            if is_mes {
                r.push(&mut b.beta_w);
                o.beta_w.push_mut(&mut r);
                r.push(&mut b.shift_w);
                o.shift_w.push_mut(&mut r);
            }
            if has_ks {
                r.push(&mut b.ks_w);
                o.ks_w.push_mut(&mut r);
            }
        }
        r
    }
}
