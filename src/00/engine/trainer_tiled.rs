#[allow(unused_imports)]
use super::*;

impl FlagshipTrainer {
    /// 3-Phase Tiled Stage-0 -> Single High-`M` Packed Stage-1 & Stage-2 Core Trunk -> Tiled Stage-0 Backward
    /// with 100% GPU-Resident Router-1, Router-2, Device Gather/Scatter/EMA, and GPU `TollMlp` Supervision.
    ///
    /// - Phase 1 sweeps `n_tiles` Stage-0 tiles (`b_tile x seq_len`, `keep_tape = false` when `n_tiles > 1`)
    ///   completely asynchronously on GPU (`0` CPU syncs across all `n_tiles`!).
    /// - Phase 2 runs Stage-1 `mid_enc`, GPU Router-2, Stage-2 Deep Core Trunk (`18/28/36` layers), and
    ///   Stage-1 `mid_dec` **ONCE** across all `b_super = n_tiles * b_tile` sequences at high Tensor Core `M`!
    /// - Phase 3 sweeps `n_tiles` Stage-0 Decoder tiles one at a time (`O(1 tile)` Stage-0 tape VRAM!),
    ///   executes GPU `TollMlp` supervision + High-`M` Core Backward ONCE, and finishes 1-layer Stage-0
    ///   `enc_block` backward per tile.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_tiled_core(
        &mut self,
        tokens_all: &[usize],
        targets_all: &[usize],
        n_tiles: usize,
        b_tile: usize,
        seq_len: usize,
        loss_scale: f32,
        update_router_sup: bool,
        defer_loss_read: bool,
    ) -> f32 {
        #[cfg(not(feature = "cuda"))]
        {
            let mut tot = 0.0f32;
            let tr = b_tile * seq_len;
            let sc = loss_scale / (n_tiles.max(1) as f32);
            for k in 0..n_tiles {
                tot += self.forward_backward_accum_cpu_route(
                    &tokens_all[k * tr..(k + 1) * tr],
                    &targets_all[k * tr..(k + 1) * tr],
                    None,
                    b_tile,
                    seq_len,
                    sc,
                    update_router_sup && (k + 1 == n_tiles),
                    defer_loss_read,
                );
            }
            self.last_step_bytes = n_tiles.max(1) * tr;
            return tot;
        }

        #[cfg(feature = "cuda")]
        {
            let n_tiles = n_tiles.max(1);
            let tile_rows = b_tile * seq_len;
            let b_super = n_tiles * b_tile;
            let total_rows = b_super * seq_len;
            self.last_step_bytes = total_rows;
            let dl = self.model.cfg.d_local;
            let ds1 = self.model.cfg.d_stage1();
            let dt = self.model.cfg.d_trunk;
            let eg_in = 4 * self.model.cfg.engram_hd;
            let ks = self.model.cfg.dechunk_slots;
            let is_ms = self.model.cfg.is_multiscale();
            let use_toll = self.model.cfg.use_toll;
            let tile_loss_scale = loss_scale / (n_tiles as f32);

            // =========================================================================
            // Phase 1: Tiled Stage-0 Encoder + 100% GPU Router-1 Scan (Zero D2H Sync!)
            // =========================================================================
            backend::stage_tiles_begin(n_tiles, tile_rows, b_tile);
            let mut x_enc_all = Buf::uninit(total_rows * dl);
            let mut single_enc_tape: Option<(Buf, LocalTape)> = None;

            for k in 0..n_tiles {
                let r0 = k * tile_rows;
                let r1_off = r0 + tile_rows;
                backend::stage_tile_tokens_reuse(
                    k,
                    &tokens_all[r0..r1_off],
                    &targets_all[r0..r1_off],
                    VOCAB_PAD,
                    &mut self.tok_i32_scratch,
                    &mut self.tgt_i32_scratch,
                );
                let x0 = backend::embed_lookup_staged(
                    &self.model.tok_emb,
                    &tokens_all[r0..r1_off],
                    tile_rows,
                    dl,
                    IN_VOCAB,
                );
                let eraw = backend::engram4_build_and_gather_4tbl_staged(
                    &self.model.engram_tables,
                    &tokens_all[r0..r1_off],
                    b_tile,
                    seq_len,
                    self.model.cfg.engram_hd,
                    self.model.cfg.engram_slots,
                );
                let keep_enc_tape = n_tiles == 1;
                let (x_enc_k, enc_tp_opt) = FlagshipModel::fwd_local(
                    &self.model.enc_block,
                    &eraw,
                    &x0,
                    b_tile,
                    seq_len,
                    keep_enc_tape,
                );
                let h_aux_k = backend::rmsnorm(&x_enc_k, &self.model.aux_norm, tile_rows, dl, 1e-6);
                backend::gpu_router1_tile_prep_and_scan(
                    k,
                    &h_aux_k,
                    &self.model.w_aux,
                    if use_toll {
                        Some(&self.model.w_route1)
                    } else {
                        None
                    },
                    &self.d_mlp1_state,
                    b_tile,
                    seq_len,
                    dl,
                    self.model.cfg.span_slots,
                    self.model.cfg.h1_bits,
                    use_toll,
                );
                x_enc_all.copy_range_from(r0 * dl, &x_enc_k, 0, tile_rows * dl);
                if keep_enc_tape {
                    single_enc_tape = Some((eraw, enc_tp_opt.unwrap()));
                }
            }

            let align1_base = if is_ms {
                self.model.cfg.mid_chunk_kv.max(16)
            } else {
                self.model.cfg.chunk_kv.max(16)
            };
            let align1 = if b_super >= 16 && seq_len >= 512 {
                align1_base.max(64)
            } else {
                align1_base
            };
            let r1 = backend::gpu_router1_finalize(b_super, seq_len, align1, ks);
            let m1_step = r1.m1_step;
            let total_m1 = b_super * m1_step;
            let uncapped_rate1 = (r1.uncapped_fires as f32) / (total_rows.max(1) as f32);
            self.last_m1_step = m1_step;
            self.last_c1_bytes = 1.0 / uncapped_rate1.max(1e-3);

            // =========================================================================
            // Phase 2: Single High-`M` Stage-1 & Stage-2 Deep Core Trunk Forward
            // =========================================================================
            let c1_bnd =
                unsafe { backend::gather_rows_dev(&x_enc_all, r1.d_sel_idx, 0, total_m1, dl) };
            let mut c1_pool_sum = Buf::zeros((total_m1 + 1) * dl);
            unsafe {
                backend::scatter_add_rows_dev(
                    &x_enc_all,
                    r1.d_pool_dst,
                    0,
                    &mut c1_pool_sum,
                    total_rows,
                    dl,
                );
            }
            let c1_pool_norm =
                backend::rmsnorm(&c1_pool_sum, &self.model.pool_norm, total_m1, dl, 1e-6);
            let c1_byte = backend::vec_scale_add_fwd(
                &c1_bnd,
                &c1_pool_norm,
                &self.model.pool_scale,
                total_m1,
                dl,
            );
            let c1_up = backend::linear(&c1_byte, &self.model.w_up, total_m1, dl, ds1);

            let s0 = unsafe {
                backend::gather_rows_dev(
                    &self.model.span_tables[0],
                    r1.d_span_h0,
                    0,
                    total_m1,
                    self.model.cfg.span_hd,
                )
            };
            let s1 = unsafe {
                backend::gather_rows_dev(
                    &self.model.span_tables[1],
                    r1.d_span_h1,
                    0,
                    total_m1,
                    self.model.cfg.span_hd,
                )
            };
            let s_raw = backend::concat_halves(&s0, &s1, total_m1, self.model.cfg.span_hd);
            let s_proj = backend::linear(
                &s_raw,
                &self.model.w_span_proj,
                total_m1,
                2 * self.model.cfg.span_hd,
                ds1,
            );
            let c1_in = backend::ctx_gate_add_fwd(
                &c1_up,
                &c1_up,
                &s_proj,
                &self.model.span_gate,
                total_m1,
                ds1,
            );

            struct GpuMsStage2Ctx {
                dm: usize,
                ks2: usize,
                m2_step: usize,
                total_m2: usize,
                r2: backend::GpuRoute2Dev,
                h_r2_opt: Option<Buf>,
                r2_proj8_opt: Option<Buf>,
                c1_enc: Buf,
                c2_pool_sum: Buf,
                c2_pool_norm: Buf,
                c2_mid: Buf,
                c2_up: Buf,
                sp2_raw: Buf,
                sp2_proj: Buf,
                c2_bar: Buf,
                c2_full: Buf,
                mid_enc_ckpt: Vec<(Buf, [f32; 3])>,
                mid_enc_tapes: Vec<TrunkBlockTape>,
                trunk_ckpt: Vec<(Buf, [f32; 3])>,
                trunk_tapes: Vec<TrunkBlockTape>,
                mid_dec_ckpt: Vec<(Buf, [f32; 3])>,
                mid_dec_tapes: Vec<TrunkBlockTape>,
            }

            let n_trunk = self.model.trunk_blocks.len();
            let mut ckpt_inputs_1s: Vec<(Buf, [f32; 3])> = Vec::new();
            let mut full_tapes_1s: Vec<TrunkBlockTape> = Vec::new();
            let mut ms_ctx_opt: Option<GpuMsStage2Ctx> = None;

            let c1_out = if !is_ms {
                let mut c_cur = clone_buf(&c1_in);
                if self.grad_ckpt {
                    ckpt_inputs_1s.reserve(n_trunk);
                    for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                        let bal_snap = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                        ckpt_inputs_1s.push((clone_buf(&c_cur), bal_snap));
                        let (nx, _) = tb.forward(&c_cur, b_super, m1_step, false, Some(l_idx));
                        c_cur = nx;
                    }
                } else {
                    full_tapes_1s.reserve(n_trunk);
                    for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                        let (nx, tp) = tb.forward(&c_cur, b_super, m1_step, true, Some(l_idx));
                        c_cur = nx;
                        full_tapes_1s.push(tp.unwrap());
                    }
                }
                self.last_m2_step = m1_step;
                self.last_c2_bytes = self.last_c1_bytes;
                self.last_core_tokens = r1.uncapped_fires.max(1);
                c_cur
            } else {
                let dm = self.model.cfg.d_mid;
                let ks2 = self.model.cfg.dechunk2_slots.max(1);
                let n_me = self.model.mid_enc_blocks.len();
                let n_md = self.model.mid_dec_blocks.len();

                let mut mid_enc_ckpt = Vec::new();
                let mut mid_enc_tapes = Vec::new();
                let mut c1_enc = clone_buf(&c1_in);
                if self.grad_ckpt {
                    mid_enc_ckpt.reserve(n_me);
                    for (l_idx, mb) in self.model.mid_enc_blocks.iter().enumerate() {
                        let bal_snap = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                        mid_enc_ckpt.push((clone_buf(&c1_enc), bal_snap));
                        let (nx, _) = mb.forward(&c1_enc, b_super, m1_step, false, Some(l_idx));
                        c1_enc = nx;
                    }
                } else {
                    mid_enc_tapes.reserve(n_me);
                    for (l_idx, mb) in self.model.mid_enc_blocks.iter().enumerate() {
                        let (nx, tp) = mb.forward(&c1_enc, b_super, m1_step, true, Some(l_idx));
                        c1_enc = nx;
                        mid_enc_tapes.push(tp.unwrap());
                    }
                }

                let (h_r2_opt, r2_proj8_opt) = if use_toll {
                    let hr2 = backend::rmsnorm(
                        &c1_enc,
                        self.model.route2_norm.as_ref().unwrap(),
                        total_m1,
                        dm,
                        1e-6,
                    );
                    let p8 = backend::linear(
                        &hr2,
                        self.model.w_route2.as_ref().unwrap(),
                        total_m1,
                        dm,
                        8,
                    );
                    (Some(hr2), Some(p8))
                } else {
                    (None, None)
                };
                let align2_base = self.model.cfg.chunk_kv.max(16);
                let align2 = if b_super >= 16 && seq_len >= 512 {
                    align2_base.max(32)
                } else {
                    align2_base
                };
                let r2 = backend::gpu_router2_run(
                    r2_proj8_opt.as_ref(),
                    self.d_mlp2_state.as_ref(),
                    b_super,
                    m1_step,
                    align2,
                    ks2,
                    self.model.cfg.span_slots,
                    self.model.cfg.h1_bits,
                    self.model.cfg.h2_bits,
                    use_toll,
                );
                let m2_step = r2.m2_step;
                let total_m2 = b_super * m2_step;
                let uncapped_rate2 = (r2.uncapped_fires2 as f32) / (r2.tot_act1.max(1) as f32);
                self.last_m2_step = m2_step;
                self.last_c2_bytes = self.last_c1_bytes / uncapped_rate2.max(1e-3);
                self.last_core_tokens = r2.uncapped_fires2.max(1);

                let c2_bnd =
                    unsafe { backend::gather_rows_dev(&c1_enc, r2.d_sel2_idx, 0, total_m2, dm) };
                let mut c2_pool_sum = Buf::zeros((total_m2 + 1) * dm);
                unsafe {
                    backend::scatter_add_rows_dev(
                        &c1_enc,
                        r2.d_pool2_dst,
                        0,
                        &mut c2_pool_sum,
                        total_m1,
                        dm,
                    );
                }
                let c2_pool_norm = backend::rmsnorm(
                    &c2_pool_sum,
                    self.model.pool2_norm.as_ref().unwrap(),
                    total_m2,
                    dm,
                    1e-6,
                );
                let c2_mid = backend::vec_scale_add_fwd(
                    &c2_bnd,
                    &c2_pool_norm,
                    self.model.pool2_scale.as_ref().unwrap(),
                    total_m2,
                    dm,
                );
                let c2_up = backend::linear(
                    &c2_mid,
                    self.model.w_up2.as_ref().unwrap(),
                    total_m2,
                    dm,
                    dt,
                );

                let sp2_0 = unsafe {
                    backend::gather_rows_dev(
                        &self.model.span2_tables[0],
                        r2.d_span2_h0,
                        0,
                        total_m2,
                        self.model.cfg.span_hd,
                    )
                };
                let sp2_1 = unsafe {
                    backend::gather_rows_dev(
                        &self.model.span2_tables[1],
                        r2.d_span2_h1,
                        0,
                        total_m2,
                        self.model.cfg.span_hd,
                    )
                };
                let sp2_raw =
                    backend::concat_halves(&sp2_0, &sp2_1, total_m2, self.model.cfg.span_hd);
                let sp2_proj = backend::linear(
                    &sp2_raw,
                    self.model.w_span2_proj.as_ref().unwrap(),
                    total_m2,
                    2 * self.model.cfg.span_hd,
                    dt,
                );
                let mut c2_cur = backend::ctx_gate_add_fwd(
                    &c2_up,
                    &c2_up,
                    &sp2_proj,
                    self.model.span2_gate.as_ref().unwrap(),
                    total_m2,
                    dt,
                );

                let mut trunk_ckpt = Vec::new();
                let mut trunk_tapes = Vec::new();
                if self.grad_ckpt {
                    trunk_ckpt.reserve(n_trunk);
                    for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                        let bal_snap = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                        trunk_ckpt.push((clone_buf(&c2_cur), bal_snap));
                        let (nx, _) =
                            tb.forward(&c2_cur, b_super, m2_step, false, Some(n_me + l_idx));
                        c2_cur = nx;
                    }
                } else {
                    trunk_tapes.reserve(n_trunk);
                    for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                        let (nx, tp) =
                            tb.forward(&c2_cur, b_super, m2_step, true, Some(n_me + l_idx));
                        c2_cur = nx;
                        trunk_tapes.push(tp.unwrap());
                    }
                }
                let c2_out = c2_cur;

                let c2_bar = unsafe {
                    backend::hnet_ema_fwd_dev(
                        &c2_out,
                        r2.d_p2_sel,
                        r2.d_seq2_offs,
                        b_super,
                        total_m2,
                        dt,
                    )
                };
                let c2_bar_dm = backend::linear(
                    &c2_bar,
                    self.model.w_down2.as_ref().unwrap(),
                    total_m2,
                    dt,
                    ks2 * dm,
                );
                let c2_full = unsafe {
                    backend::gather_rows_dev(&c2_bar_dm, r2.d_subslot2_idx, 0, total_m1, dm)
                };

                let c1_dec0 = backend::vec_scale_add_fwd(
                    &c1_enc,
                    &c2_full,
                    self.model.coarse_scale2.as_ref().unwrap(),
                    total_m1,
                    dm,
                );
                let pos2_emb = unsafe {
                    backend::embed_lookup_dev(
                        self.model.chunk2_pos_emb.as_ref().unwrap(),
                        r2.d_chunk2_pos,
                        0,
                        total_m1,
                        dm,
                        MAX_S2_CHUNK,
                    )
                };
                let mut c1_dec = backend::axpy(&c1_dec0, &pos2_emb, 1.0);

                let mut mid_dec_ckpt = Vec::new();
                let mut mid_dec_tapes = Vec::new();
                if self.grad_ckpt {
                    mid_dec_ckpt.reserve(n_md);
                    for (l_idx, mb) in self.model.mid_dec_blocks.iter().enumerate() {
                        let bal_snap = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                        mid_dec_ckpt.push((clone_buf(&c1_dec), bal_snap));
                        let (nx, _) = mb.forward(
                            &c1_dec,
                            b_super,
                            m1_step,
                            false,
                            Some(n_me + n_trunk + l_idx),
                        );
                        c1_dec = nx;
                    }
                } else {
                    mid_dec_tapes.reserve(n_md);
                    for (l_idx, mb) in self.model.mid_dec_blocks.iter().enumerate() {
                        let (nx, tp) = mb.forward(
                            &c1_dec,
                            b_super,
                            m1_step,
                            true,
                            Some(n_me + n_trunk + l_idx),
                        );
                        c1_dec = nx;
                        mid_dec_tapes.push(tp.unwrap());
                    }
                }

                ms_ctx_opt = Some(GpuMsStage2Ctx {
                    dm,
                    ks2,
                    m2_step,
                    total_m2,
                    r2,
                    h_r2_opt,
                    r2_proj8_opt,
                    c1_enc,
                    c2_pool_sum,
                    c2_pool_norm,
                    c2_mid,
                    c2_up,
                    sp2_raw,
                    sp2_proj,
                    c2_bar,
                    c2_full,
                    mid_enc_ckpt,
                    mid_enc_tapes,
                    trunk_ckpt,
                    trunk_tapes,
                    mid_dec_ckpt,
                    mid_dec_tapes,
                });
                c1_dec
            };

            let c1_bar = unsafe {
                backend::hnet_ema_fwd_dev(
                    &c1_out,
                    r1.d_p_sel,
                    r1.d_seq_offs,
                    b_super,
                    total_m1,
                    ds1,
                )
            };
            drop(c1_out);
            let c1_bar_dl = backend::linear(&c1_bar, &self.model.w_down, total_m1, ds1, ks * dl);

            // =========================================================================
            // Phase 3: Tiled Stage-0 Decoder Fwd+Bwd -> High-`M` Core Bwd -> Stage-0 Enc Bwd
            // =========================================================================
            if !defer_loss_read {
                backend::fast_loss_reset();
                backend::loss_reset();
            }
            self.last_did_route1_sup = false;
            self.last_did_route2_sup = false;
            let do_route_sup = update_router_sup
                && use_toll
                && (seq_len <= 512 || self.step < 240 || (self.step % 4 == 0));
            let warm = (self.toll_warmup_frac / 0.15).clamp(0.0, 1.0);
            let eff_l1 = 0.05 * (1.0 - warm) + self.model.cfg.toll_bits * warm;
            if do_route_sup {
                backend::gpu_route_sup_reset(total_rows);
            }

            let mut d_c1_bar_dl = Buf::zeros(total_m1 * ks * dl);
            let mut dx_enc_all = Buf::uninit(total_rows * dl);
            let mut x_enc_k = Buf::uninit(tile_rows * dl);
            let s_ce = if tile_rows > 0 {
                tile_loss_scale / (tile_rows as f32)
            } else {
                0.0
            };

            for k in 0..n_tiles {
                let r0 = k * tile_rows;
                let r1_off = r0 + tile_rows;
                backend::bind_staged_tile(k, tile_rows);
                x_enc_k.copy_range_from(0, &x_enc_all, r0 * dl, tile_rows * dl);

                let eraw_k = if n_tiles == 1 {
                    clone_buf(&single_enc_tape.as_ref().unwrap().0)
                } else {
                    backend::engram4_build_and_gather_4tbl_staged(
                        &self.model.engram_tables,
                        &tokens_all[r0..r1_off],
                        b_tile,
                        seq_len,
                        self.model.cfg.engram_hd,
                        self.model.cfg.engram_slots,
                    )
                };

                let c1_full_k = unsafe {
                    backend::gather_rows_dev(&c1_bar_dl, r1.d_subslot_idx, r0, tile_rows, dl)
                };
                let x_dec0 = backend::vec_scale_add_fwd(
                    &x_enc_k,
                    &c1_full_k,
                    &self.model.coarse_scale,
                    tile_rows,
                    dl,
                );
                let pos_emb = unsafe {
                    backend::embed_lookup_dev(
                        &self.model.chunk_pos_emb,
                        r1.d_chunk_pos,
                        r0,
                        tile_rows,
                        dl,
                        MAX_S1_CHUNK,
                    )
                };
                let mut x_dec = backend::axpy(&x_dec0, &pos_emb, 1.0);

                let mut dec_tapes = Vec::with_capacity(self.model.dec_blocks.len());
                for db in &self.model.dec_blocks {
                    let (nx, tp) =
                        FlagshipModel::fwd_local(db, &eraw_k, &x_dec, b_tile, seq_len, true);
                    x_dec = nx;
                    dec_tapes.push(tp.unwrap());
                }

                let out_e_proj =
                    backend::linear(&eraw_k, &self.model.out_engram_proj, tile_rows, eg_in, dl);
                let x_final = backend::ctx_gate_add_fwd(
                    &x_dec,
                    &x_dec,
                    &out_e_proj,
                    &self.model.out_engram_gate,
                    tile_rows,
                    dl,
                );
                let h_f = backend::rmsnorm(&x_final, &self.model.norm_f, tile_rows, dl, 1e-6);
                let h_aux_k = backend::rmsnorm(&x_enc_k, &self.model.aux_norm, tile_rows, dl, 1e-6);

                if do_route_sup {
                    backend::gpu_route1_sup_tile(
                        k,
                        &h_f,
                        &self.model.lm_head,
                        &h_aux_k,
                        &mut self.g_w_route1,
                        &self.d_mlp1_state,
                        n_tiles,
                        b_tile,
                        seq_len,
                        dl,
                        VOCAB_PAD,
                        eff_l1,
                    );
                }

                let (_, dh_f) = backend::lm_ce_bwd_reuse(
                    &h_f,
                    &self.model.lm_head,
                    &targets_all[r0..r1_off],
                    &mut self.g_lm_head,
                    tile_rows,
                    dl,
                    VOCAB_PAD,
                    VOCAB_PAD,
                    s_ce,
                    s_ce,
                );
                let dh_aux = backend::aux_ce_bwd_from_cached(
                    &h_aux_k,
                    &self.model.w_aux,
                    &targets_all[r0..r1_off],
                    &mut self.g_w_aux,
                    tile_rows,
                    dl,
                    tile_loss_scale,
                );

                let dx_final = backend::rmsnorm_backward(
                    &x_final,
                    &self.model.norm_f,
                    &dh_f,
                    &mut self.g_norm_f,
                    tile_rows,
                    dl,
                    1e-6,
                );
                let (dx_dec_ctx, d_out_e_proj) = backend::ctx_gate_bwd(
                    &x_dec,
                    &out_e_proj,
                    &self.model.out_engram_gate,
                    &dx_final,
                    &mut self.g_out_engram_gate,
                    tile_rows,
                    dl,
                );
                let mut dx_dec = backend::axpy(&dx_final, &dx_dec_ctx, 1.0);
                let mut d_eraw_k = backend::linear_backward(
                    &d_out_e_proj,
                    &eraw_k,
                    &self.model.out_engram_proj,
                    &mut self.g_out_engram_proj,
                    tile_rows,
                    eg_in,
                    dl,
                );

                for idx in (0..self.model.dec_blocks.len()).rev() {
                    dx_dec = FlagshipModel::bwd_local(
                        &self.model.dec_blocks[idx],
                        &eraw_k,
                        &dec_tapes[idx],
                        &dx_dec,
                        &mut self.g_dec[idx],
                        &mut d_eraw_k,
                    );
                }
                drop(dec_tapes);
                backend::engram4_scatter_add_4tbl_staged(
                    &mut self.g_engram_tables,
                    &tokens_all[r0..r1_off],
                    &d_eraw_k,
                    b_tile,
                    seq_len,
                    self.model.cfg.engram_hd,
                    self.model.cfg.engram_slots,
                );

                unsafe {
                    backend::embed_bwd_dev(
                        &dx_dec,
                        r1.d_chunk_pos,
                        r0,
                        &mut self.g_chunk_pos_emb,
                        tile_rows,
                        dl,
                        MAX_S1_CHUNK,
                    );
                }
                let d_c1_full_k = backend::vec_scale_bwd(
                    &c1_full_k,
                    &self.model.coarse_scale,
                    &dx_dec,
                    &mut self.g_coarse_scale,
                    tile_rows,
                    dl,
                );
                unsafe {
                    backend::scatter_add_rows_dev(
                        &d_c1_full_k,
                        r1.d_subslot_idx,
                        r0,
                        &mut d_c1_bar_dl,
                        tile_rows,
                        dl,
                    );
                }

                let dx_enc_aux = backend::rmsnorm_backward(
                    &x_enc_k,
                    &self.model.aux_norm,
                    &dh_aux,
                    &mut self.g_aux_norm,
                    tile_rows,
                    dl,
                    1e-6,
                );
                let dx_enc_k = if !self.decouple_aux_opt {
                    backend::axpy(&dx_dec, &dx_enc_aux, 1.0)
                } else {
                    dx_dec
                };
                dx_enc_all.copy_range_from(r0 * dl, &dx_enc_k, 0, tile_rows * dl);
            }

            drop(c1_bar_dl);
            drop(x_enc_all);

            if do_route_sup {
                self.last_did_route1_sup = true;
                backend::gpu_route1_adam_step(&mut self.d_mlp1_state, b_super, seq_len, self.step);
                self.mlp_gpu_dirty = true;

                if let Some(ref ms) = ms_ctx_opt {
                    if let (Some(ref hr2), Some(ref p8_buf)) = (&ms.h_r2_opt, &ms.r2_proj8_opt) {
                        self.last_did_route2_sup = true;
                        let eff_l2 = 0.06 * (1.0 - warm) + self.model.cfg.toll2_bits * warm;
                        let dhr2 = backend::gpu_route2_sup_and_adam(
                            p8_buf,
                            hr2,
                            self.model.w_route2.as_ref().unwrap(),
                            self.g_w_route2.as_mut().unwrap(),
                            self.d_mlp2_state.as_mut().unwrap(),
                            b_super,
                            m1_step,
                            total_rows,
                            ms.dm,
                            eff_l2,
                            self.step,
                        );
                        let _ = backend::rmsnorm_backward(
                            &ms.c1_enc,
                            self.model.route2_norm.as_ref().unwrap(),
                            &dhr2,
                            self.g_route2_norm.as_mut().unwrap(),
                            total_m1,
                            ms.dm,
                            1e-6,
                        );
                    }
                }
            }

            // High-`M` Dechunk-1 + Stage-1 + Stage-2 Core + Chunk-1 Backward (runs ONCE!)
            let d_c1_bar = backend::linear_backward_opt_bf16g(
                &d_c1_bar_dl,
                &c1_bar,
                &self.model.w_down,
                &mut self.g_w_down,
                total_m1,
                ds1,
                ks * dl,
                self.bf16_heavy_g,
            );
            drop(d_c1_bar_dl);
            drop(c1_bar);
            let dc1_out = unsafe {
                backend::hnet_ema_bwd_dev_nodp(
                    r1.d_p_sel,
                    r1.d_seq_offs,
                    &d_c1_bar,
                    b_super,
                    total_m1,
                    ds1,
                )
            };
            drop(d_c1_bar);

            let dc1_in = if let Some(ms) = ms_ctx_opt {
                let dm = ms.dm;
                let ks2 = ms.ks2;
                let m2_step = ms.m2_step;
                let total_m2 = ms.total_m2;
                let n_me = self.model.mid_enc_blocks.len();
                let n_md = self.model.mid_dec_blocks.len();

                let mut dc1_dec = dc1_out;
                if self.grad_ckpt {
                    for l in (0..n_md).rev() {
                        let mb = &self.model.mid_dec_blocks[l];
                        let (ref x_in_l, bal_snap) = ms.mid_dec_ckpt[l];
                        let post_bal = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                        mb.bal_fam.set(bal_snap[0]);
                        mb.bal_kv.set(bal_snap[1]);
                        mb.bal_tpr.set(bal_snap[2]);
                        let (_re, tp_opt) = mb.forward(x_in_l, b_super, m1_step, true, None);
                        mb.bal_fam.set(post_bal[0]);
                        mb.bal_kv.set(post_bal[1]);
                        mb.bal_tpr.set(post_bal[2]);
                        dc1_dec = mb.backward(&dc1_dec, &tp_opt.unwrap(), &mut self.g_mid_dec[l]);
                    }
                } else {
                    for l in (0..n_md).rev() {
                        dc1_dec = self.model.mid_dec_blocks[l].backward(
                            &dc1_dec,
                            &ms.mid_dec_tapes[l],
                            &mut self.g_mid_dec[l],
                        );
                    }
                }

                unsafe {
                    backend::embed_bwd_dev(
                        &dc1_dec,
                        ms.r2.d_chunk2_pos,
                        0,
                        self.g_chunk2_pos_emb.as_mut().unwrap(),
                        total_m1,
                        dm,
                        MAX_S2_CHUNK,
                    );
                }
                let d_c2_full = backend::vec_scale_bwd(
                    &ms.c2_full,
                    self.model.coarse_scale2.as_ref().unwrap(),
                    &dc1_dec,
                    self.g_coarse_scale2.as_mut().unwrap(),
                    total_m1,
                    dm,
                );
                let mut dc1_enc = dc1_dec;

                let mut d_c2_bar_dm = Buf::zeros(total_m2 * ks2 * dm);
                unsafe {
                    backend::scatter_add_rows_dev(
                        &d_c2_full,
                        ms.r2.d_subslot2_idx,
                        0,
                        &mut d_c2_bar_dm,
                        total_m1,
                        dm,
                    );
                }
                drop(d_c2_full);
                let d_c2_bar = backend::linear_backward_opt_bf16g(
                    &d_c2_bar_dm,
                    &ms.c2_bar,
                    self.model.w_down2.as_ref().unwrap(),
                    self.g_w_down2.as_mut().unwrap(),
                    total_m2,
                    dt,
                    ks2 * dm,
                    self.bf16_heavy_g,
                );
                drop(d_c2_bar_dm);
                let mut dc2_cur = unsafe {
                    backend::hnet_ema_bwd_dev_nodp(
                        ms.r2.d_p2_sel,
                        ms.r2.d_seq2_offs,
                        &d_c2_bar,
                        b_super,
                        total_m2,
                        dt,
                    )
                };
                drop(d_c2_bar);

                if self.grad_ckpt {
                    for l in (0..n_trunk).rev() {
                        let tb = &self.model.trunk_blocks[l];
                        let (ref x_in_l, bal_snap) = ms.trunk_ckpt[l];
                        let post_bal = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                        tb.bal_fam.set(bal_snap[0]);
                        tb.bal_kv.set(bal_snap[1]);
                        tb.bal_tpr.set(bal_snap[2]);
                        let (_re, tp_opt) = tb.forward(x_in_l, b_super, m2_step, true, None);
                        tb.bal_fam.set(post_bal[0]);
                        tb.bal_kv.set(post_bal[1]);
                        tb.bal_tpr.set(post_bal[2]);
                        dc2_cur = tb.backward(&dc2_cur, &tp_opt.unwrap(), &mut self.g_trunk[l]);
                    }
                } else {
                    for l in (0..n_trunk).rev() {
                        dc2_cur = self.model.trunk_blocks[l].backward(
                            &dc2_cur,
                            &ms.trunk_tapes[l],
                            &mut self.g_trunk[l],
                        );
                    }
                }

                let (dc2_up_g, dsp2_proj) = backend::ctx_gate_bwd(
                    &ms.c2_up,
                    &ms.sp2_proj,
                    self.model.span2_gate.as_ref().unwrap(),
                    &dc2_cur,
                    self.g_span2_gate.as_mut().unwrap(),
                    total_m2,
                    dt,
                );
                let dc2_up = backend::axpy(&dc2_cur, &dc2_up_g, 1.0);
                let dsp2_raw = backend::linear_backward(
                    &dsp2_proj,
                    &ms.sp2_raw,
                    self.model.w_span2_proj.as_ref().unwrap(),
                    self.g_w_span2_proj.as_mut().unwrap(),
                    total_m2,
                    2 * self.model.cfg.span_hd,
                    dt,
                );
                let (dsp2_0, dsp2_1) =
                    backend::split_halves(&dsp2_raw, total_m2, self.model.cfg.span_hd);
                unsafe {
                    backend::scatter_add_rows_dev(
                        &dsp2_0,
                        ms.r2.d_span2_h0,
                        0,
                        &mut self.g_span2_tables[0],
                        total_m2,
                        self.model.cfg.span_hd,
                    );
                    backend::scatter_add_rows_dev(
                        &dsp2_1,
                        ms.r2.d_span2_h1,
                        0,
                        &mut self.g_span2_tables[1],
                        total_m2,
                        self.model.cfg.span_hd,
                    );
                }

                let dc2_mid = backend::linear_backward_opt_bf16g(
                    &dc2_up,
                    &ms.c2_mid,
                    self.model.w_up2.as_ref().unwrap(),
                    self.g_w_up2.as_mut().unwrap(),
                    total_m2,
                    dm,
                    dt,
                    self.bf16_heavy_g,
                );
                let dc2_pool_norm = backend::vec_scale_bwd(
                    &ms.c2_pool_norm,
                    self.model.pool2_scale.as_ref().unwrap(),
                    &dc2_mid,
                    self.g_pool2_scale.as_mut().unwrap(),
                    total_m2,
                    dm,
                );
                let dc2_bnd = dc2_mid;
                let dc2_pool_active = backend::rmsnorm_backward(
                    &ms.c2_pool_sum,
                    self.model.pool2_norm.as_ref().unwrap(),
                    &dc2_pool_norm,
                    self.g_pool2_norm.as_mut().unwrap(),
                    total_m2,
                    dm,
                    1e-6,
                );
                let mut dc2_pool_pad = Buf::zeros((total_m2 + 1) * dm);
                dc2_pool_pad.copy_range_from(0, &dc2_pool_active, 0, total_m2 * dm);
                let dc1_from_pool = unsafe {
                    backend::gather_rows_dev(&dc2_pool_pad, ms.r2.d_pool2_dst, 0, total_m1, dm)
                };
                dc1_enc = backend::axpy(&dc1_enc, &dc1_from_pool, 1.0);
                unsafe {
                    backend::scatter_add_rows_dev(
                        &dc2_bnd,
                        ms.r2.d_sel2_idx,
                        0,
                        &mut dc1_enc,
                        total_m2,
                        dm,
                    );
                }

                if self.grad_ckpt {
                    for l in (0..n_me).rev() {
                        let mb = &self.model.mid_enc_blocks[l];
                        let (ref x_in_l, bal_snap) = ms.mid_enc_ckpt[l];
                        let post_bal = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                        mb.bal_fam.set(bal_snap[0]);
                        mb.bal_kv.set(bal_snap[1]);
                        mb.bal_tpr.set(bal_snap[2]);
                        let (_re, tp_opt) = mb.forward(x_in_l, b_super, m1_step, true, None);
                        mb.bal_fam.set(post_bal[0]);
                        mb.bal_kv.set(post_bal[1]);
                        mb.bal_tpr.set(post_bal[2]);
                        dc1_enc = mb.backward(&dc1_enc, &tp_opt.unwrap(), &mut self.g_mid_enc[l]);
                    }
                } else {
                    for l in (0..n_me).rev() {
                        dc1_enc = self.model.mid_enc_blocks[l].backward(
                            &dc1_enc,
                            &ms.mid_enc_tapes[l],
                            &mut self.g_mid_enc[l],
                        );
                    }
                }
                dc1_enc
            } else {
                let mut dc_cur = dc1_out;
                if self.grad_ckpt {
                    for l in (0..n_trunk).rev() {
                        let tb = &self.model.trunk_blocks[l];
                        let (ref x_in_l, bal_snap) = ckpt_inputs_1s[l];
                        let post_bal = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                        tb.bal_fam.set(bal_snap[0]);
                        tb.bal_kv.set(bal_snap[1]);
                        tb.bal_tpr.set(bal_snap[2]);
                        let (_re_out, tp_opt) = tb.forward(x_in_l, b_super, m1_step, true, None);
                        tb.bal_fam.set(post_bal[0]);
                        tb.bal_kv.set(post_bal[1]);
                        tb.bal_tpr.set(post_bal[2]);
                        dc_cur = tb.backward(&dc_cur, &tp_opt.unwrap(), &mut self.g_trunk[l]);
                    }
                } else {
                    for l in (0..n_trunk).rev() {
                        dc_cur = self.model.trunk_blocks[l].backward(
                            &dc_cur,
                            &full_tapes_1s[l],
                            &mut self.g_trunk[l],
                        );
                    }
                }
                dc_cur
            };

            let (dc1_up_g, ds_proj) = backend::ctx_gate_bwd(
                &c1_up,
                &s_proj,
                &self.model.span_gate,
                &dc1_in,
                &mut self.g_span_gate,
                total_m1,
                ds1,
            );
            let dc1_up = backend::axpy(&dc1_in, &dc1_up_g, 1.0);
            let ds_raw = backend::linear_backward(
                &ds_proj,
                &s_raw,
                &self.model.w_span_proj,
                &mut self.g_w_span_proj,
                total_m1,
                2 * self.model.cfg.span_hd,
                ds1,
            );
            let (ds0, ds1_h) = backend::split_halves(&ds_raw, total_m1, self.model.cfg.span_hd);
            unsafe {
                backend::scatter_add_rows_dev(
                    &ds0,
                    r1.d_span_h0,
                    0,
                    &mut self.g_span_tables[0],
                    total_m1,
                    self.model.cfg.span_hd,
                );
                backend::scatter_add_rows_dev(
                    &ds1_h,
                    r1.d_span_h1,
                    0,
                    &mut self.g_span_tables[1],
                    total_m1,
                    self.model.cfg.span_hd,
                );
            }

            let dc1_byte = backend::linear_backward_opt_bf16g(
                &dc1_up,
                &c1_byte,
                &self.model.w_up,
                &mut self.g_w_up,
                total_m1,
                dl,
                ds1,
                self.bf16_heavy_g,
            );
            let dc1_pool_norm = backend::vec_scale_bwd(
                &c1_pool_norm,
                &self.model.pool_scale,
                &dc1_byte,
                &mut self.g_pool_scale,
                total_m1,
                dl,
            );
            let dc1_bnd = dc1_byte;
            let dc1_pool_active = backend::rmsnorm_backward(
                &c1_pool_sum,
                &self.model.pool_norm,
                &dc1_pool_norm,
                &mut self.g_pool_norm,
                total_m1,
                dl,
                1e-6,
            );
            let mut dc1_pool_pad = Buf::zeros((total_m1 + 1) * dl);
            dc1_pool_pad.copy_range_from(0, &dc1_pool_active, 0, total_m1 * dl);
            let dx_from_pool = unsafe {
                backend::gather_rows_dev(&dc1_pool_pad, r1.d_pool_dst, 0, total_rows, dl)
            };
            dx_enc_all = backend::axpy(&dx_enc_all, &dx_from_pool, 1.0);
            unsafe {
                backend::scatter_add_rows_dev(
                    &dc1_bnd,
                    r1.d_sel_idx,
                    0,
                    &mut dx_enc_all,
                    total_m1,
                    dl,
                );
            }
            drop(dc1_pool_pad);
            drop(dx_from_pool);
            drop(dc1_bnd);

            // Tiled 1-Layer Stage-0 `enc_block` Backward (recomputed per tile when `n_tiles > 1`)
            let mut dx_enc_k = Buf::uninit(tile_rows * dl);
            for k in 0..n_tiles {
                let r0 = k * tile_rows;
                let r1_off = r0 + tile_rows;
                backend::bind_staged_tile(k, tile_rows);
                dx_enc_k.copy_range_from(0, &dx_enc_all, r0 * dl, tile_rows * dl);

                let (eraw_k, enc_tape_k) = if n_tiles == 1 {
                    let (er, tp) = single_enc_tape.take().unwrap();
                    let _ = backend::engram4_build_and_gather_4tbl_staged(
                        &self.model.engram_tables,
                        &tokens_all[r0..r1_off],
                        b_tile,
                        seq_len,
                        self.model.cfg.engram_hd,
                        self.model.cfg.engram_slots,
                    );
                    (er, tp)
                } else {
                    let x0 = backend::embed_lookup_staged(
                        &self.model.tok_emb,
                        &tokens_all[r0..r1_off],
                        tile_rows,
                        dl,
                        IN_VOCAB,
                    );
                    let er = backend::engram4_build_and_gather_4tbl_staged(
                        &self.model.engram_tables,
                        &tokens_all[r0..r1_off],
                        b_tile,
                        seq_len,
                        self.model.cfg.engram_hd,
                        self.model.cfg.engram_slots,
                    );
                    let (_, tp_opt) = FlagshipModel::fwd_local(
                        &self.model.enc_block,
                        &er,
                        &x0,
                        b_tile,
                        seq_len,
                        true,
                    );
                    (er, tp_opt.unwrap())
                };

                let mut d_eraw_enc = Buf::zeros(tile_rows * eg_in);
                let dx0 = FlagshipModel::bwd_local(
                    &self.model.enc_block,
                    &eraw_k,
                    &enc_tape_k,
                    &dx_enc_k,
                    &mut self.g_enc,
                    &mut d_eraw_enc,
                );
                backend::engram4_scatter_add_4tbl_staged(
                    &mut self.g_engram_tables,
                    &tokens_all[r0..r1_off],
                    &d_eraw_enc,
                    b_tile,
                    seq_len,
                    self.model.cfg.engram_hd,
                    self.model.cfg.engram_slots,
                );
                backend::embed_bwd_staged(
                    &dx0,
                    &tokens_all[r0..r1_off],
                    &mut self.g_emb,
                    tile_rows,
                    dl,
                    IN_VOCAB,
                );
            }

            if defer_loss_read {
                0.0
            } else {
                backend::fast_loss_read()
            }
        }
    }
}
