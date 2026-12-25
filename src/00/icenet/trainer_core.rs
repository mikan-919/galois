#[allow(unused_imports)]
use super::*;

// =============================================================================
// 6. IceNetTrainer (`O(1)` MES-KV + DTPR-H Trunk + Tied FactorEngram + 2-Stage)
// =============================================================================

pub struct IceNetTrainer {
    pub mode: IceRouteMode,
    pub trunk_arch: TrunkArch,
    pub use_factor_engram: bool,
    pub utf8_dfa: bool,
    pub decouple_aux_opt: bool,
    pub dechunk_slots: usize,
    pub hourglass_front_back: Option<(usize, usize)>,
    pub d_local: usize,
    pub d_trunk: usize,
    pub tau_pi1: f32,
    pub last_c1_bytes: f32,
    pub last_c2_bytes: f32,
    pub last_m1_step: usize,
    pub last_m2_step: usize,
    pub toll_warmup_frac: f32,
    pub(crate) last_did_route1_sup: bool,
    pub(crate) last_did_route2_sup: bool,

    pub(crate) engram_n_slots: usize,
    pub(crate) engram_hd: usize,
    pub(crate) span_n_slots: usize,
    pub(crate) span_hd: usize,

    pub(crate) tok_emb: Buf,
    pub(crate) engram_tables: Vec<Buf>,
    pub(crate) enc_block: LocalBlock,
    pub(crate) aux_norm: Buf,
    pub(crate) w_aux: Buf,

    pub(crate) w_route1: Buf,
    pub(crate) mlp1: TollMlp,

    pub(crate) span_tables: Vec<Buf>,
    pub(crate) w_span_proj: Buf,
    pub(crate) span_gate: Buf,
    pub(crate) pool_norm: Buf,
    pub(crate) pool_scale: Buf,
    pub(crate) w_up: Buf,

    pub(crate) trunk_blocks: Vec<TrunkBlock>,

    pub(crate) s2_norm: Buf,
    pub(crate) w_aux2: Buf,
    pub(crate) w_aux_b1: Buf,
    pub(crate) w_route2: Buf,
    pub(crate) mlp2: TollMlp,
    pub(crate) pool_norm2: Buf,
    pub(crate) pool_scale2: Buf,
    pub(crate) coarse_scale2: Buf,
    pub(crate) s2_pos_emb: Buf,

    pub(crate) w_down: Buf,
    pub(crate) coarse_scale: Buf,
    pub(crate) chunk_pos_emb: Buf,
    pub(crate) dec_block: LocalBlock,
    pub(crate) extra_dec_blocks: Vec<LocalBlock>,
    pub(crate) out_engram_proj: Buf,
    pub(crate) out_engram_gate: Buf,
    pub(crate) factor_q_norm: Buf,
    pub(crate) d_dict: Buf,
    pub(crate) factor_scale: Buf,
    pub(crate) norm_f: Buf,
    pub(crate) lm_head: Buf,

    // Gradients
    pub(crate) g_emb: Buf,
    pub(crate) g_engram_tables: Vec<Buf>,
    pub(crate) g_enc: LocalGrads,
    pub(crate) g_aux_norm: Buf,
    pub(crate) g_w_aux: Buf,
    pub(crate) g_w_route1: Buf,
    pub(crate) g_span_tables: Vec<Buf>,
    pub(crate) g_w_span_proj: Buf,
    pub(crate) g_span_gate: Buf,
    pub(crate) g_pool_norm: Buf,
    pub(crate) g_pool_scale: Buf,
    pub(crate) g_w_up: Buf,
    pub(crate) g_trunk: Vec<TrunkGrads>,
    pub(crate) g_s2_norm: Buf,
    pub(crate) g_w_aux2: Buf,
    pub(crate) g_w_aux_b1: Buf,
    pub(crate) g_w_route2: Buf,
    pub(crate) g_pool_norm2: Buf,
    pub(crate) g_pool_scale2: Buf,
    pub(crate) g_coarse_scale2: Buf,
    pub(crate) g_s2_pos_emb: Buf,
    pub(crate) g_w_down: Buf,
    pub(crate) g_coarse_scale: Buf,
    pub(crate) g_chunk_pos_emb: Buf,
    pub(crate) g_dec: LocalGrads,
    pub(crate) g_extra_dec: Vec<LocalGrads>,
    pub(crate) g_out_engram_proj: Buf,
    pub(crate) g_out_engram_gate: Buf,
    pub(crate) g_factor_q_norm: Buf,
    pub(crate) g_d_dict: Buf,
    pub(crate) g_factor_scale: Buf,
    pub(crate) g_norm_f: Buf,
    pub(crate) g_lm_head: Buf,

    // Optimizers
    pub(crate) step: usize,
    pub(crate) o_emb: Opt1D,
    pub(crate) o_engram: Vec<Opt1D>,
    pub(crate) o_enc: LocalOpt,
    pub(crate) o_aux_norm: Opt1D,
    pub(crate) o_w_aux: Opt2D,
    pub(crate) o_w_route1: Opt1D,
    pub(crate) o_span: Vec<Opt1D>,
    pub(crate) o_w_span_proj: Opt2D,
    pub(crate) o_span_gate: Opt1D,
    pub(crate) o_pool_norm: Opt1D,
    pub(crate) o_pool_scale: Opt1D,
    pub(crate) o_w_up: Opt2D,
    pub(crate) o_trunk: Vec<TrunkOpt>,
    pub(crate) o_s2_norm: Opt1D,
    pub(crate) o_w_aux2: Opt2D,
    pub(crate) o_w_aux_b1: Opt2D,
    pub(crate) o_w_route2: Opt1D,
    pub(crate) o_pool_norm2: Opt1D,
    pub(crate) o_pool_scale2: Opt1D,
    pub(crate) o_coarse_scale2: Opt1D,
    pub(crate) o_s2_pos_emb: Opt1D,
    pub(crate) o_w_down: Opt2D,
    pub(crate) o_coarse_scale: Opt1D,
    pub(crate) o_chunk_pos_emb: Opt1D,
    pub(crate) o_dec: LocalOpt,
    pub(crate) o_extra_dec: Vec<LocalOpt>,
    pub(crate) o_out_engram_proj: Opt2D,
    pub(crate) o_out_engram_gate: Opt1D,
    pub(crate) o_factor_q_norm: Opt1D,
    pub(crate) o_d_dict: Opt2D,
    pub(crate) o_factor_scale: Opt1D,
    pub(crate) o_norm_f: Opt1D,
    pub(crate) o_lm_head: Opt2D,
}

impl IceNetTrainer {
    pub fn new(
        d_local: usize,
        d_trunk: usize,
        n_heads: usize,
        dec_swa: usize,
        mode: IceRouteMode,
        trunk_arch: TrunkArch,
        use_factor_engram: bool,
        seed: u64,
    ) -> Self {
        Self::new_with_depth(
            d_local,
            d_trunk,
            3,
            n_heads,
            dec_swa,
            mode,
            trunk_arch,
            use_factor_engram,
            seed,
        )
    }

    pub fn new_with_depth(
        d_local: usize,
        d_trunk: usize,
        n_trunk: usize,
        n_heads: usize,
        dec_swa: usize,
        mode: IceRouteMode,
        trunk_arch: TrunkArch,
        use_factor_engram: bool,
        seed: u64,
    ) -> Self {
        Self::new_configured(
            d_local,
            d_trunk,
            n_trunk,
            n_heads,
            dec_swa,
            1,
            1,
            131072,
            None,
            mode,
            trunk_arch,
            use_factor_engram,
            seed,
        )
    }

    pub fn new_configured(
        d_local: usize,
        d_trunk: usize,
        n_trunk: usize,
        n_heads: usize,
        dec_swa: usize,
        dechunk_slots: usize,
        n_dec: usize,
        engram_n_slots: usize,
        hourglass_front_back: Option<(usize, usize)>,
        mode: IceRouteMode,
        trunk_arch: TrunkArch,
        use_factor_engram: bool,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let use_nm = true;
        let dechunk_slots = dechunk_slots.max(1);
        let n_dec = n_dec.max(1);
        let engram_hd = 32usize;
        let eg_in = 4 * engram_hd;
        let span_n_slots = 16384usize;
        let span_hd = 32usize;
        let span_in = 2 * span_hd;
        let local_heads = (d_local / 64).max(2);

        let tok_emb = rng.normal_buf(256 * d_local, 0.02);
        let engram_tables: Vec<Buf> = (0..4)
            .map(|_| rng.normal_buf(engram_n_slots * engram_hd, 0.02))
            .collect();
        let enc_block = LocalBlock::new(d_local, local_heads, 0, eg_in, true, &mut rng);
        let aux_norm = Buf::from_slice(&vec![1.0; d_local]);
        let w_aux = rng.normal_buf(256 * d_local, 0.02);
        let w_route1 = rng.normal_buf(4 * d_local, (1.0 / d_local as f32).sqrt() * 0.25);
        let mlp1 = TollMlp::new(&mut rng);

        let span_tables: Vec<Buf> = (0..2)
            .map(|_| rng.normal_buf(span_n_slots * span_hd, 0.02))
            .collect();
        let w_span_proj = rng.normal_buf(d_trunk * span_in, (1.0 / span_in as f32).sqrt() * 0.5);
        let span_gate = Buf::from_slice(&vec![0.25; d_trunk]);
        let pool_norm = Buf::from_slice(&vec![1.0; d_local]);
        let pool_scale = Buf::from_slice(&vec![0.50; d_local]);
        let w_up = rng.normal_buf(d_trunk * d_local, (1.0 / d_local as f32).sqrt());

        let lmodes = trunk_arch.layer_modes_for_depth(n_trunk);
        let res_scale = 1.0 / ((lmodes.len() as f32 / 3.0).max(1.0)).sqrt();
        let trunk_blocks: Vec<TrunkBlock> = lmodes
            .iter()
            .map(|&m| TrunkBlock::new_scaled(d_trunk, n_heads, m, res_scale, &mut rng))
            .collect();

        let s2_norm = Buf::from_slice(&vec![1.0; d_trunk]);
        let w_aux2 = rng.normal_buf(256 * d_trunk, 0.02);
        let w_aux_b1 = rng.normal_buf(256 * d_trunk, 0.02);
        let w_route2 = rng.normal_buf(4 * d_trunk, (1.0 / d_trunk as f32).sqrt() * 0.25);
        let mlp2 = TollMlp::new(&mut rng);
        let pool_norm2 = Buf::from_slice(&vec![1.0; d_trunk]);
        let pool_scale2 = Buf::from_slice(&vec![0.50; d_trunk]);
        let coarse_scale2 = Buf::from_slice(&vec![0.50; d_trunk]);
        let s2_pos_emb = rng.normal_buf(MAX_M1_PER_S2 * d_trunk, 0.02);

        let w_down = rng.normal_buf(
            dechunk_slots * d_local * d_trunk,
            (1.0 / d_trunk as f32).sqrt() * 0.5,
        );
        let coarse_scale = Buf::from_slice(&vec![0.50; d_local]);
        let chunk_pos_emb = rng.normal_buf(MAX_S1_CHUNK * d_local, 0.02);
        let dec_block = LocalBlock::new(d_local, local_heads, dec_swa, eg_in, false, &mut rng);
        let extra_dec_blocks: Vec<LocalBlock> = (1..n_dec)
            .map(|_| LocalBlock::new(d_local, local_heads, dec_swa, eg_in, false, &mut rng))
            .collect();

        let out_engram_proj = if use_factor_engram {
            Buf::zeros(1)
        } else {
            rng.normal_buf(d_local * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5)
        };
        let out_engram_gate = if use_factor_engram {
            Buf::zeros(1)
        } else {
            Buf::from_slice(&vec![0.50; d_local])
        };
        let inv_sqrt_dl = 1.0 / (d_local as f32).sqrt();
        let factor_q_norm = if use_factor_engram {
            Buf::from_slice(&vec![inv_sqrt_dl; d_local])
        } else {
            Buf::zeros(1)
        };
        let d_dict = if use_factor_engram {
            rng.normal_buf(eg_in * d_local, (1.0 / d_local as f32).sqrt() * 0.5)
        } else {
            Buf::zeros(1)
        };
        let factor_scale = if use_factor_engram {
            Buf::from_slice(&vec![0.45f32; d_local])
        } else {
            Buf::zeros(1)
        };

        let norm_f = Buf::from_slice(&vec![1.0; d_local]);
        let lm_head = rng.normal_buf(256 * d_local, 0.02);

        let g_emb = Buf::zeros(tok_emb.len());
        let g_engram_tables: Vec<Buf> = engram_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_enc = LocalGrads::new(&enc_block);
        let g_aux_norm = Buf::zeros(d_local);
        let g_w_aux = Buf::zeros(w_aux.len());
        let g_w_route1 = Buf::zeros(4 * d_local);
        let g_span_tables: Vec<Buf> = span_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_w_span_proj = Buf::zeros(w_span_proj.len());
        let g_span_gate = Buf::zeros(d_trunk);
        let g_pool_norm = Buf::zeros(d_local);
        let g_pool_scale = Buf::zeros(d_local);
        let g_w_up = Buf::zeros(w_up.len());
        let g_trunk: Vec<TrunkGrads> = trunk_blocks.iter().map(TrunkGrads::new).collect();
        let g_s2_norm = Buf::zeros(d_trunk);
        let g_w_aux2 = Buf::zeros(w_aux2.len());
        let g_w_aux_b1 = Buf::zeros(w_aux_b1.len());
        let g_w_route2 = Buf::zeros(4 * d_trunk);
        let g_pool_norm2 = Buf::zeros(d_trunk);
        let g_pool_scale2 = Buf::zeros(d_trunk);
        let g_coarse_scale2 = Buf::zeros(d_trunk);
        let g_s2_pos_emb = Buf::zeros(s2_pos_emb.len());
        let g_w_down = Buf::zeros(w_down.len());
        let g_coarse_scale = Buf::zeros(d_local);
        let g_chunk_pos_emb = Buf::zeros(chunk_pos_emb.len());
        let g_dec = LocalGrads::new(&dec_block);
        let g_extra_dec: Vec<LocalGrads> = extra_dec_blocks.iter().map(LocalGrads::new).collect();
        let g_out_engram_proj = Buf::zeros(out_engram_proj.len());
        let g_out_engram_gate = Buf::zeros(out_engram_gate.len());
        let g_factor_q_norm = Buf::zeros(factor_q_norm.len());
        let g_d_dict = Buf::zeros(d_dict.len());
        let g_factor_scale = Buf::zeros(factor_scale.len());
        let g_norm_f = Buf::zeros(d_local);
        let g_lm_head = Buf::zeros(lm_head.len());

        let o_emb = Opt1D::new(tok_emb.len());
        let o_engram: Vec<Opt1D> = engram_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_enc = LocalOpt::new(&enc_block, use_nm);
        let o_aux_norm = Opt1D::new(d_local);
        let o_w_aux = Opt2D::new(256, d_local, false);
        let o_w_route1 = Opt1D::new(4 * d_local);
        let o_span: Vec<Opt1D> = span_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_w_span_proj = Opt2D::new(d_trunk, span_in, use_nm);
        let o_span_gate = Opt1D::new(d_trunk);
        let o_pool_norm = Opt1D::new(d_local);
        let o_pool_scale = Opt1D::new(d_local);
        let o_w_up = Opt2D::new(d_trunk, d_local, use_nm);
        let o_trunk: Vec<TrunkOpt> = trunk_blocks
            .iter()
            .map(|b| TrunkOpt::new(b, use_nm))
            .collect();
        let o_s2_norm = Opt1D::new(d_trunk);
        let o_w_aux2 = Opt2D::new(256, d_trunk, false);
        let o_w_aux_b1 = Opt2D::new(256, d_trunk, false);
        let o_w_route2 = Opt1D::new(4 * d_trunk);
        let o_pool_norm2 = Opt1D::new(d_trunk);
        let o_pool_scale2 = Opt1D::new(d_trunk);
        let o_coarse_scale2 = Opt1D::new(d_trunk);
        let o_s2_pos_emb = Opt1D::new(s2_pos_emb.len());
        let o_w_down = Opt2D::new(dechunk_slots * d_local, d_trunk, use_nm);
        let o_coarse_scale = Opt1D::new(d_local);
        let o_chunk_pos_emb = Opt1D::new(chunk_pos_emb.len());
        let o_dec = LocalOpt::new(&dec_block, use_nm);
        let o_extra_dec: Vec<LocalOpt> = extra_dec_blocks
            .iter()
            .map(|b| LocalOpt::new(b, use_nm))
            .collect();
        let o_out_engram_proj = if use_factor_engram {
            Opt2D::new(1, 1, false)
        } else {
            Opt2D::new(d_local, eg_in, use_nm)
        };
        let o_out_engram_gate = Opt1D::new(out_engram_gate.len());
        let o_factor_q_norm = Opt1D::new(factor_q_norm.len());
        let o_d_dict = if use_factor_engram {
            Opt2D::new(eg_in, d_local, use_nm)
        } else {
            Opt2D::new(1, 1, false)
        };
        let o_factor_scale = Opt1D::new(factor_scale.len());
        let o_norm_f = Opt1D::new(d_local);
        let o_lm_head = Opt2D::new(256, d_local, false);

        Self {
            mode,
            trunk_arch,
            use_factor_engram,
            utf8_dfa: false,
            decouple_aux_opt: false,
            dechunk_slots,
            hourglass_front_back,
            d_local,
            d_trunk,
            tau_pi1: 10.0,
            last_c1_bytes: 3.0,
            last_c2_bytes: 10.0,
            last_m1_step: 384,
            last_m2_step: 128,
            toll_warmup_frac: 1.0,
            last_did_route1_sup: false,
            last_did_route2_sup: false,
            engram_n_slots,
            engram_hd,
            span_n_slots,
            span_hd,
            tok_emb,
            engram_tables,
            enc_block,
            aux_norm,
            w_aux,
            w_route1,
            mlp1,
            span_tables,
            w_span_proj,
            span_gate,
            pool_norm,
            pool_scale,
            w_up,
            trunk_blocks,
            s2_norm,
            w_aux2,
            w_aux_b1,
            w_route2,
            mlp2,
            pool_norm2,
            pool_scale2,
            coarse_scale2,
            s2_pos_emb,
            w_down,
            coarse_scale,
            chunk_pos_emb,
            dec_block,
            extra_dec_blocks,
            out_engram_proj,
            out_engram_gate,
            factor_q_norm,
            d_dict,
            factor_scale,
            norm_f,
            lm_head,
            g_emb,
            g_engram_tables,
            g_enc,
            g_aux_norm,
            g_w_aux,
            g_w_route1,
            g_span_tables,
            g_w_span_proj,
            g_span_gate,
            g_pool_norm,
            g_pool_scale,
            g_w_up,
            g_trunk,
            g_s2_norm,
            g_w_aux2,
            g_w_aux_b1,
            g_w_route2,
            g_pool_norm2,
            g_pool_scale2,
            g_coarse_scale2,
            g_s2_pos_emb,
            g_w_down,
            g_coarse_scale,
            g_chunk_pos_emb,
            g_dec,
            g_extra_dec,
            g_out_engram_proj,
            g_out_engram_gate,
            g_factor_q_norm,
            g_d_dict,
            g_factor_scale,
            g_norm_f,
            g_lm_head,
            step: 0,
            o_emb,
            o_engram,
            o_enc,
            o_aux_norm,
            o_w_aux,
            o_w_route1,
            o_span,
            o_w_span_proj,
            o_span_gate,
            o_pool_norm,
            o_pool_scale,
            o_w_up,
            o_trunk,
            o_s2_norm,
            o_w_aux2,
            o_w_aux_b1,
            o_w_route2,
            o_pool_norm2,
            o_pool_scale2,
            o_coarse_scale2,
            o_s2_pos_emb,
            o_w_down,
            o_coarse_scale,
            o_chunk_pos_emb,
            o_dec,
            o_extra_dec,
            o_out_engram_proj,
            o_out_engram_gate,
            o_factor_q_norm,
            o_d_dict,
            o_factor_scale,
            o_norm_f,
            o_lm_head,
        }
    }

    pub fn with_utf8_dfa(mut self, enabled: bool) -> Self {
        self.utf8_dfa = enabled;
        self
    }

    pub fn with_decoupled_aux(mut self, enabled: bool) -> Self {
        self.decouple_aux_opt = enabled;
        self
    }

    pub fn with_hourglass(mut self, n_front: usize, n_back: usize) -> Self {
        self.hourglass_front_back = Some((n_front, n_back));
        self
    }

    #[inline]
    pub(crate) fn effective_hg_split(&self) -> (usize, usize) {
        let nt = self.trunk_blocks.len();
        if !self.mode.is_two_stage() || nt < 2 {
            return (nt, 0);
        }
        if let Some((nf, nb)) = self.hourglass_front_back {
            let nf_c = nf.max(1).min(nt.saturating_sub(1));
            let nb_c = nb.min(nt.saturating_sub(nf_c + 1));
            (nf_c, nb_c)
        } else {
            (1, 0)
        }
    }

    #[inline]
    pub(crate) fn subslot_indices(&self, route1: &Stage1Route) -> Vec<i32> {
        let ks = self.dechunk_slots;
        if ks <= 1 {
            return route1.chunk_of_tok.clone();
        }
        let ks_i = ks as i32;
        route1
            .chunk_of_tok
            .iter()
            .zip(route1.chunk_pos.iter())
            .map(|(&c, &p)| c * ks_i + (p.min(ks - 1) as i32))
            .collect()
    }

    pub fn num_params(&self) -> usize {
        let exit_eg = if self.use_factor_engram {
            self.factor_q_norm.len() + self.d_dict.len() + self.factor_scale.len()
        } else {
            self.out_engram_proj.len() + self.out_engram_gate.len()
        };
        let extra_dec_p: usize = self.extra_dec_blocks.iter().map(|b| b.num_params()).sum();
        let mut n = self.tok_emb.len()
            + self.aux_norm.len()
            + self.w_aux.len()
            + self.w_span_proj.len()
            + self.span_gate.len()
            + self.pool_norm.len()
            + self.pool_scale.len()
            + self.w_up.len()
            + self.w_down.len()
            + self.coarse_scale.len()
            + self.chunk_pos_emb.len()
            + self.enc_block.num_params()
            + self.dec_block.num_params()
            + extra_dec_p
            + exit_eg
            + self.norm_f.len()
            + self.lm_head.len();
        if self.mode.toll1().is_some() {
            n += self.w_route1.len() + TollMlp::num_params();
        }
        if self.mode.is_two_stage() {
            n += self.s2_norm.len()
                + self.w_aux2.len()
                + self.pool_norm2.len()
                + self.pool_scale2.len()
                + self.coarse_scale2.len()
                + self.s2_pos_emb.len();
        }
        if self.mode.toll2().is_some() {
            n += self.w_aux_b1.len() + self.w_route2.len() + TollMlp::num_params();
        }
        for t in &self.engram_tables {
            n += t.len();
        }
        for t in &self.span_tables {
            n += t.len();
        }
        for b in &self.trunk_blocks {
            n += b.num_params();
        }
        n
    }

    /// Runtime inference KV + recurrent state bytes (BF16 KV / FP32 state) at sequence byte length `byte_len`.
    pub fn active_state_kv_bytes(&self, byte_len: usize, avg_c1: f32, avg_c2: f32) -> usize {
        let enc_b = 3 * self.d_local * 2;
        let n_dec_layers = 1 + self.extra_dec_blocks.len();
        let dec_b =
            n_dec_layers * (3 * self.d_local + 2 * self.dec_block.swa_window * self.d_local) * 2;
        let m1_est = ((byte_len as f32) / avg_c1.max(1.0)).ceil() as usize;
        let m2_est = if self.mode.is_two_stage() {
            ((byte_len as f32) / avg_c2.max(1.0)).ceil() as usize
        } else {
            m1_est
        };
        let (nf, nb) = self.effective_hg_split();
        let nt = self.trunk_blocks.len();
        let mut trunk_b = 0usize;
        for (idx, b) in self.trunk_blocks.iter().enumerate() {
            let m_layer = if !self.mode.is_two_stage() || idx < nf || idx >= nt.saturating_sub(nb) {
                m1_est
            } else {
                m2_est
            };
            match b.mode {
                0 => {
                    // Unbounded FullCausal KV cache: 2 * M * d_trunk * 2 bytes
                    trunk_b += 2 * m_layer * b.dim * 2;
                }
                1 => {
                    // Constant DTPR-H 16x16 matrix per head (BF16/FP32)
                    let h_tpr = (b.dim / 2) / 16;
                    trunk_b += h_tpr * 16 * 16 * 4;
                }
                2 => {
                    // Constant SWA128 + 64-slot MES-KV bank
                    trunk_b += (2 * MES_SWA_CHUNK * b.dim + 2 * MES_BANK_CAP * b.dim) * 2
                        + 2 * b.n_heads * MES_BANK_CAP * 4;
                }
                3 => {
                    // Constant SWA256 only
                    trunk_b += 2 * SWA_ONLY_WIN * b.dim * 2;
                }
                _ => {}
            }
        }
        enc_b + dec_b + trunk_b
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_engram_tables {
            g.zero_fill();
        }
        for g in &mut self.g_span_tables {
            g.zero_fill();
        }
        self.g_enc.zero_fill();
        self.g_aux_norm.zero_fill();
        self.g_w_aux.zero_fill();
        self.g_w_route1.zero_fill();
        self.g_w_span_proj.zero_fill();
        self.g_span_gate.zero_fill();
        self.g_pool_norm.zero_fill();
        self.g_pool_scale.zero_fill();
        self.g_w_up.zero_fill();
        for g in &mut self.g_trunk {
            g.zero_fill();
        }
        self.g_s2_norm.zero_fill();
        self.g_w_aux2.zero_fill();
        self.g_w_aux_b1.zero_fill();
        self.g_w_route2.zero_fill();
        self.g_pool_norm2.zero_fill();
        self.g_pool_scale2.zero_fill();
        self.g_coarse_scale2.zero_fill();
        self.g_s2_pos_emb.zero_fill();
        self.g_w_down.zero_fill();
        self.g_coarse_scale.zero_fill();
        self.g_chunk_pos_emb.zero_fill();
        self.g_dec.zero_fill();
        for g in &mut self.g_extra_dec {
            g.zero_fill();
        }
        self.g_out_engram_proj.zero_fill();
        self.g_out_engram_gate.zero_fill();
        self.g_factor_q_norm.zero_fill();
        self.g_d_dict.zero_fill();
        self.g_factor_scale.zero_fill();
        self.g_norm_f.zero_fill();
        self.g_lm_head.zero_fill();
    }

    pub(crate) fn fwd_local(
        b: &LocalBlock,
        eraw: &Buf,
        x: &Buf,
        batch: usize,
        seq_len: usize,
    ) -> (Buf, LocalTape) {
        let rows = batch * seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let c4 = backend::canon4_fwd_batched(&h1, &b.canon_w, batch, seq_len, d);
        let (swa, x1) = if b.swa_window > 0 {
            let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
            let (q_raw, k_raw, v) = backend::qkv_split(&qkv, rows, d);
            let q_n = backend::rmsnorm(&q_raw, &b.q_norm, rows * nh, hd, 1e-6);
            let k_n = backend::rmsnorm(&k_raw, &b.k_norm, rows * nh, hd, 1e-6);
            let ks_logit = backend::linear(&h1, &b.ks_w, rows, d, nh);
            let k_ks = backend::mes_key_shift_fwd(&k_n, &q_n, &ks_logit, batch, seq_len, nh, hd);
            let mut q_rope = clone_buf(&q_n);
            let mut k_rope = clone_buf(&k_ks);
            backend::rope_qk_inplace_batched(
                &mut q_rope,
                &mut k_rope,
                batch,
                seq_len,
                nh,
                hd,
                0,
                10000.0,
            );
            let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(
                &q_rope,
                &k_rope,
                &v,
                batch,
                seq_len,
                nh,
                hd,
                Some(b.swa_window),
            );
            let g_swa = backend::linear(&h1, &b.gate_w, rows, d, nh);
            let attn_comb = backend::head_gate_fwd(&o_swa, &g_swa, rows, nh, hd);
            let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
            let x1_a = backend::axpy(x, &attn_out, 1.0);
            (
                Some(LocalSwaSubTape {
                    q_raw,
                    k_raw,
                    v,
                    q_n,
                    k_n,
                    ks_logit,
                    k_ks,
                    q_rope,
                    k_rope,
                    o_swa,
                    lse_swa,
                    g_swa,
                    attn_comb,
                }),
                backend::axpy(&x1_a, &c4, 1.0),
            )
        } else {
            (None, backend::axpy(x, &c4, 1.0))
        };

        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let (x_plus_ffn, ffn_u, ffn_a, ffn_bf16) = if b.no_ffn {
            (clone_buf(&x1), Buf::zeros(1), None, false)
        } else if backend::is_fast_gemm()
            && (rows * d * 2 * d) >= 4_000_000
            && (rows * 2 * d) % 2 == 0
        {
            let mut x_pf = clone_buf(&x1);
            let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut x_pf, rows, d, 2 * d);
            (x_pf, u_bf, None, true)
        } else {
            let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
            let a = backend::relu2(&u);
            let out = backend::linear(&a, &b.w2, rows, 2 * d, d);
            (backend::axpy(&x1, &out, 1.0), u, Some(a), false)
        };
        let e_proj = backend::linear(eraw, &b.engram_proj, rows, b.eg_in, d);
        let x_out = backend::ctx_gate_add_fwd(&x_plus_ffn, &h2, &e_proj, &b.engram_gate, rows, d);
        (
            x_out,
            LocalTape {
                x_in: clone_buf(x),
                h1,
                swa,
                x1,
                h2,
                ffn_u,
                ffn_a,
                ffn_bf16,
                e_proj,
                batch,
                seq_len,
            },
        )
    }

    pub(crate) fn bwd_local(
        b: &LocalBlock,
        eraw: &Buf,
        t: &LocalTape,
        dout: &Buf,
        g: &mut LocalGrads,
        d_eraw: &mut Buf,
    ) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let (dh2_eg, de_proj) = backend::ctx_gate_bwd(
            &t.h2,
            &t.e_proj,
            &b.engram_gate,
            dout,
            &mut g.engram_gate,
            rows,
            d,
        );
        let de_local = backend::linear_backward(
            &de_proj,
            eraw,
            &b.engram_proj,
            &mut g.engram_proj,
            rows,
            b.eg_in,
            d,
        );
        *d_eraw = backend::axpy(d_eraw, &de_local, 1.0);
        let dh2 = if b.no_ffn {
            dh2_eg
        } else {
            let dh2_ffn = if t.ffn_bf16 {
                backend::ffn_relu2_bwd_bf16(
                    dout,
                    &t.h2,
                    &t.ffn_u,
                    &b.w1,
                    &b.w2,
                    &mut g.w1,
                    &mut g.w2,
                    rows,
                    d,
                    2 * d,
                )
            } else {
                let da = backend::linear_backward(
                    dout,
                    t.ffn_a.as_ref().unwrap(),
                    &b.w2,
                    &mut g.w2,
                    rows,
                    2 * d,
                    d,
                );
                let du = backend::relu2_backward(&t.ffn_u, &da);
                backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 2 * d)
            };
            backend::axpy(&dh2_ffn, &dh2_eg, 1.0)
        };
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        let dh1_c4 = backend::canon4_bwd_batched(
            &t.h1,
            &b.canon_w,
            &dx1,
            &mut g.canon_w,
            t.batch,
            t.seq_len,
            d,
        );
        let dh1 = if let Some(ref sw) = t.swa {
            let d_comb = backend::linear_backward(
                &dx1,
                &sw.attn_comb,
                &b.out_proj_w,
                &mut g.out_proj_w,
                rows,
                d,
                d,
            );
            let (do_swa, dg_swa) =
                backend::head_gate_bwd(&sw.o_swa, &sw.g_swa, &d_comb, rows, nh, hd);
            let dh1_g =
                backend::linear_backward(&dg_swa, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, nh);
            let (mut dq_rope, mut dk_rope, dv) = backend::online_sdpa_backward_batched(
                &sw.q_rope,
                &sw.k_rope,
                &sw.v,
                &sw.o_swa,
                &do_swa,
                &sw.lse_swa,
                t.batch,
                t.seq_len,
                nh,
                hd,
                Some(b.swa_window),
            );
            backend::rope_qk_backward_inplace_batched(
                &mut dq_rope,
                &mut dk_rope,
                t.batch,
                t.seq_len,
                nh,
                hd,
                0,
                10000.0,
            );
            let mut dq_n = dq_rope;
            let mut dk_n = Buf::zeros(rows * d);
            let dks_logit = backend::mes_key_shift_bwd(
                &sw.k_n,
                &sw.q_n,
                &sw.ks_logit,
                &dk_rope,
                &mut dk_n,
                &mut dq_n,
                t.batch,
                t.seq_len,
                nh,
                hd,
            );
            let dh1_ks =
                backend::linear_backward(&dks_logit, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, nh);
            let dq_raw = backend::rmsnorm_backward(
                &sw.q_raw,
                &b.q_norm,
                &dq_n,
                &mut g.q_norm,
                rows * nh,
                hd,
                1e-6,
            );
            let dk_raw = backend::rmsnorm_backward(
                &sw.k_raw,
                &b.k_norm,
                &dk_n,
                &mut g.k_norm,
                rows * nh,
                hd,
                1e-6,
            );
            let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv, rows, d);
            let dh1_qkv =
                backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
            let mut s1 = backend::axpy(&dh1_c4, &dh1_qkv, 1.0);
            s1 = backend::axpy(&s1, &dh1_g, 1.0);
            backend::axpy(&s1, &dh1_ks, 1.0)
        } else {
            dh1_c4
        };

        let dx_norm =
            backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }

    pub(crate) fn fwd_trunk(
        b: &TrunkBlock,
        x: &Buf,
        batch: usize,
        seq_len: usize,
        v_first: Option<&Buf>,
    ) -> (Buf, TrunkTape, Buf) {
        let rows = batch * seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);

        let (
            q_raw,
            k_raw,
            v_raw,
            v_eff,
            q_n,
            k_n,
            ks_logit,
            k_ks,
            q_rope,
            k_rope,
            o_swa,
            lse_swa,
            g_swa,
            attn_comb,
            dtpr,
            mes,
            x1,
            vr_ret,
        ) = if b.mode == 1 {
            // Mode 1: Householder DTPR-H with Dyn-SwiGLU QAKS-R1Only (Altena 2026 unit-sphere rotation)
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let proj = backend::linear(&h1, &b.qkv_w, rows, d, 5 * d_tpr);
            let gates_raw = backend::linear(&h1, &b.ks_w, rows, d, 2 * h_tpr);
            let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta) =
                backend::tpr_prep_fwd(&proj, &gates_raw, rows, h_tpr, 1, 0);
            let gv_qaks = backend::linear(&h1, &b.qaks_w, rows, d, 2 * h_tpr);
            let (r1_sh, r1_sh_inv) =
                backend::qaks_swiglu_fwd(&r1, &q1, &gv_qaks, None, batch, seq_len, h_tpr);
            let (y_out, s_ckpt) = backend::tri_delta_tpr_fwd(
                &r1_sh, &r2, &q1, &q2, &f, &gamma, &beta, batch, seq_len, h_tpr,
            );
            let attn_out = backend::linear(&y_out, &b.out_proj_w, rows, d_tpr, d);
            let x1_d = backend::axpy(x, &attn_out, 1.0);
            let sub = DtprSubTape {
                r1,
                r1_inv,
                r2,
                r2_inv,
                gv_qaks,
                r1_sh,
                r1_sh_inv,
                q1,
                q1_inv,
                q2,
                q2_inv,
                f,
                gamma,
                beta,
                s_ckpt,
                y_out,
            };
            (
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Buf::zeros(1),
                Some(sub),
                None,
                x1_d,
                Buf::zeros(1),
            )
        } else {
            let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
            let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, d);
            let vr_ret = clone_buf(&v_raw);
            let v_eff = if let Some(v1) = v_first {
                let diff = backend::scaled_diff(v1, &v_raw, &b.v_res_alpha, rows, d);
                backend::axpy(&v_raw, &diff, 1.0)
            } else {
                clone_buf(&v_raw)
            };
            let q_n = backend::rmsnorm(&q_raw, &b.q_norm, rows * nh, hd, 1e-6);
            let k_n = backend::rmsnorm(&k_raw, &b.k_norm, rows * nh, hd, 1e-6);
            let ks_logit = backend::linear(&h1, &b.ks_w, rows, d, nh);
            let k_ks = backend::mes_key_shift_fwd(&k_n, &q_n, &ks_logit, batch, seq_len, nh, hd);
            let mut q_rope = clone_buf(&q_n);
            let mut k_rope = clone_buf(&k_ks);
            backend::rope_qk_inplace_batched(
                &mut q_rope,
                &mut k_rope,
                batch,
                seq_len,
                nh,
                hd,
                0,
                10000.0,
            );

            let win = match b.mode {
                0 => None,
                2 => Some(MES_SWA_CHUNK),
                _ => Some(SWA_ONLY_WIN),
            };
            let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(
                &q_rope, &k_rope, &v_eff, batch, seq_len, nh, hd, win,
            );

            let (attn_pre_gate, mes_opt) = if b.mode == 2 {
                // O(1) NoPE MES-KV(64) Eviction Bank + RoPE SWA(128) LogSumExp Union!
                let beta_logit = backend::linear(&h1, &b.beta_w, rows, d, nh);
                let gloc = backend::linear(&h1, &b.gloc_w, rows, d, nh);
                let gglb = backend::linear(&h1, &b.gglb_w, rows, d, nh);
                let (mes_tape, o_lm, lse_lm) = backend::mes_kv_fwd(
                    &q_n,
                    &k_ks,
                    &v_eff,
                    &beta_logit,
                    batch,
                    seq_len,
                    nh,
                    hd,
                    MES_SWA_CHUNK,
                    MES_BANK_CAP,
                    0.0,
                );
                let o_merged = backend::mes_lse_merge_fwd(
                    &o_swa, &lse_swa, &o_lm, &lse_lm, &gloc, &gglb, batch, seq_len, nh, hd,
                );
                let o_m_clone = clone_buf(&o_merged);
                (
                    o_m_clone,
                    Some(MesSubTape {
                        mes_tape,
                        beta_logit,
                        gloc,
                        gglb,
                        o_lm,
                        lse_lm,
                        o_merged,
                    }),
                )
            } else {
                (clone_buf(&o_swa), None)
            };

            let g_swa = backend::linear(&h1, &b.gate_w, rows, d, nh);
            let attn_comb = backend::head_gate_fwd(&attn_pre_gate, &g_swa, rows, nh, hd);
            let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
            let x1 = backend::axpy(x, &attn_out, 1.0);
            (
                q_raw, k_raw, v_raw, v_eff, q_n, k_n, ks_logit, k_ks, q_rope, k_rope, o_swa,
                lse_swa, g_swa, attn_comb, None, mes_opt, x1, vr_ret,
            )
        };

        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let (x_out, ffn_u, ffn_a, ffn_bf16) = if backend::is_fast_gemm()
            && (rows * d * 3 * d) >= 4_000_000
            && (rows * 3 * d) % 2 == 0
        {
            let mut xo = clone_buf(&x1);
            let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut xo, rows, d, 3 * d);
            (xo, u_bf, None, true)
        } else {
            let u = backend::linear(&h2, &b.w1, rows, d, 3 * d);
            let a = backend::relu2(&u);
            let out = backend::linear(&a, &b.w2, rows, 3 * d, d);
            (backend::axpy(&x1, &out, 1.0), u, Some(a), false)
        };

        let tape = TrunkTape {
            x_in: clone_buf(x),
            h1,
            q_raw,
            k_raw,
            v_raw,
            v_eff,
            q_n,
            k_n,
            ks_logit,
            k_ks,
            q_rope,
            k_rope,
            o_swa,
            lse_swa,
            g_swa,
            attn_comb,
            dtpr,
            mes,
            x1,
            h2,
            ffn_u,
            ffn_a,
            ffn_bf16,
            batch,
            seq_len,
        };
        (x_out, tape, vr_ret)
    }
}
