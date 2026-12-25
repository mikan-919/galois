#[allow(unused_imports)]
use super::*;

// =============================================================================
// 6. Inference-Clean `FlagshipModel` + `.galois` (`GALFLAG1`) Checkpoint Save/Load
// =============================================================================

pub struct Stage1Route {
    pub m1_step: usize,
    pub n_active: Vec<usize>,
    pub sel_idx: Vec<i32>,
    pub p_sel: Vec<f32>,
    pub ev_s_bits: Vec<f32>,
    pub chunk_of_tok: Vec<i32>,
    pub chunk_pos: Vec<usize>,
    pub pool_dst: Vec<i32>,
    pub seq_offs: Vec<i32>,
    pub span_h0: Vec<i32>,
    pub span_h1: Vec<i32>,
    pub fired_mask: Vec<bool>,
    pub uncapped_rate: f32,
}

pub struct Stage2Route {
    pub m2_step: usize,
    pub n_active2: Vec<usize>,
    pub sel2_idx: Vec<i32>,
    pub p2_sel: Vec<f32>,
    pub chunk2_of_c1: Vec<i32>,
    pub chunk2_pos: Vec<usize>,
    pub pool2_dst: Vec<i32>,
    pub seq2_offs: Vec<i32>,
    pub span2_h0: Vec<i32>,
    pub span2_h1: Vec<i32>,
    pub fired2_mask: Vec<bool>,
    pub s2_bits_trace: Vec<f32>,
    pub dcos_trace: Vec<f32>,
    pub uncapped_rate2: f32,
}

pub struct FlagshipModel {
    pub cfg: FlagshipConfig,
    pub tok_emb: Buf,
    pub engram_tables: Vec<Buf>,
    pub enc_block: LocalBlock,
    pub aux_norm: Buf,
    pub w_aux: Buf,
    pub w_route1: Buf,
    pub mlp1: TollMlp,
    pub span_tables: Vec<Buf>,
    pub w_span_proj: Buf,
    pub span_gate: Buf,
    pub pool_norm: Buf,
    pub pool_scale: Buf,
    pub w_up: Buf,
    // Stage-1 Asymmetric Mid-Scale Word/Phrase Bridge (`Some` / non-empty iff `cfg.d_mid > 0`)
    pub mid_enc_blocks: Vec<FlagshipTrunkBlock>,
    pub route2_norm: Option<Buf>,
    pub w_route2: Option<Buf>,
    pub mlp2: Option<TollMlp>,
    pub span2_tables: Vec<Buf>,
    pub w_span2_proj: Option<Buf>,
    pub span2_gate: Option<Buf>,
    pub pool2_norm: Option<Buf>,
    pub pool2_scale: Option<Buf>,
    pub w_up2: Option<Buf>,
    // Stage-2 Deep Core O(1) MES-MoE Trunk (or Stage-1 Trunk when `cfg.d_mid == 0`)
    pub trunk_blocks: Vec<FlagshipTrunkBlock>,
    // Stage-2 -> Stage-1 Super-Chunk 4-Slot Dechunking & Thick Mid-Decoder (`Some` / non-empty iff `cfg.d_mid > 0`)
    pub w_down2: Option<Buf>,
    pub coarse_scale2: Option<Buf>,
    pub chunk2_pos_emb: Option<Buf>,
    pub mid_dec_blocks: Vec<FlagshipTrunkBlock>,
    // Stage-1 -> Stage-0 Sub-Chunk 4-Slot Dechunking & Raw Byte Decoder
    pub w_down: Buf,
    pub coarse_scale: Buf,
    pub chunk_pos_emb: Buf,
    pub dec_blocks: Vec<LocalBlock>,
    pub out_engram_proj: Buf,
    pub out_engram_gate: Buf,
    pub norm_f: Buf,
    pub lm_head: Buf,
}

impl FlagshipModel {
    pub fn new(cfg: FlagshipConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let dl = cfg.d_local;
        let ds1 = cfg.d_stage1();
        let dt = cfg.d_trunk;
        let eg_in = 4 * cfg.engram_hd;
        let span_in = 2 * cfg.span_hd;
        let n_trunk = cfg.layer_is_moe.len();
        let n_mid_tot = cfg.mid_enc_is_moe.len() + cfg.mid_dec_is_moe.len();

        let tok_emb = rng.normal_buf(IN_VOCAB * dl, 0.02);
        let engram_tables: Vec<Buf> = (0..4)
            .map(|_| rng.normal_buf(cfg.engram_slots * cfg.engram_hd, 0.02))
            .collect();
        let enc_block = LocalBlock::new(dl, cfg.local_heads, cfg.enc_swa, eg_in, &mut rng);
        let aux_norm = Buf::from_slice(&vec![1.0; dl]);
        let w_aux = rng.normal_buf(256 * dl, 0.02);
        let w_route1 = rng.normal_buf(4 * dl, (1.0 / dl as f32).sqrt() * 0.25);
        let mlp1 = TollMlp::new(&mut rng);

        let span_tables: Vec<Buf> = (0..2)
            .map(|_| rng.normal_buf(cfg.span_slots * cfg.span_hd, 0.02))
            .collect();
        let w_span_proj = rng.normal_buf(ds1 * span_in, (1.0 / span_in as f32).sqrt() * 0.5);
        let span_gate = Buf::from_slice(&vec![0.50; ds1]);
        let pool_norm = Buf::from_slice(&vec![1.0; dl]);
        let pool_scale = Buf::from_slice(&vec![0.50; dl]);
        let w_up = rng.normal_buf(ds1 * dl, (1.0 / dl as f32).sqrt() * 0.5);

        let (
            mid_enc_blocks,
            route2_norm,
            w_route2,
            mlp2,
            span2_tables,
            w_span2_proj,
            span2_gate,
            pool2_norm,
            pool2_scale,
            w_up2,
        ) = if cfg.is_multiscale() {
            let dm = cfg.d_mid;
            let ckv_m = cfg.mid_chunk_kv.max(16);
            let menc: Vec<FlagshipTrunkBlock> = cfg
                .mid_enc_is_moe
                .iter()
                .map(|&is_moe| {
                    FlagshipTrunkBlock::new(
                        is_moe,
                        cfg.spin_swa,
                        cfg.mem_kind,
                        dm,
                        cfg.mid_heads,
                        n_mid_tot.max(1),
                        cfg.mid_ffn_d,
                        cfg.mid_swa_win,
                        ckv_m,
                        cfg.cap_kv,
                        cfg.tau_kv,
                        &mut rng,
                    )
                })
                .collect();
            let r2n = Some(Buf::from_slice(&vec![1.0; dm]));
            let wr2 = Some(rng.normal_buf(8 * dm, (1.0 / dm as f32).sqrt() * 0.25));
            let m2 = Some(TollMlp::new(&mut rng));
            let s2t: Vec<Buf> = (0..2)
                .map(|_| rng.normal_buf(cfg.span_slots * cfg.span_hd, 0.02))
                .collect();
            let ws2 = Some(rng.normal_buf(dt * span_in, (1.0 / span_in as f32).sqrt() * 0.5));
            let sg2 = Some(Buf::from_slice(&vec![0.50; dt]));
            let p2n = Some(Buf::from_slice(&vec![1.0; dm]));
            let p2s = Some(Buf::from_slice(&vec![0.50; dm]));
            let wu2 = Some(rng.normal_buf(dt * dm, (1.0 / dm as f32).sqrt() * 0.5));
            (menc, r2n, wr2, m2, s2t, ws2, sg2, p2n, p2s, wu2)
        } else {
            (
                Vec::new(),
                None,
                None,
                None,
                Vec::new(),
                None,
                None,
                None,
                None,
                None,
            )
        };

        let trunk_blocks: Vec<FlagshipTrunkBlock> = cfg
            .layer_is_moe
            .iter()
            .map(|&is_moe| {
                FlagshipTrunkBlock::new(
                    is_moe,
                    cfg.spin_swa,
                    cfg.mem_kind,
                    dt,
                    cfg.trunk_heads,
                    n_trunk,
                    cfg.ffn_d,
                    cfg.swa_trunk_win,
                    cfg.chunk_kv,
                    cfg.cap_kv,
                    cfg.tau_kv,
                    &mut rng,
                )
            })
            .collect();

        let (w_down2, coarse_scale2, chunk2_pos_emb, mid_dec_blocks) = if cfg.is_multiscale() {
            let dm = cfg.d_mid;
            let ks2 = cfg.dechunk2_slots.max(1);
            let ckv_m = cfg.mid_chunk_kv.max(16);
            let wd2 = Some(rng.normal_buf(ks2 * dm * dt, (1.0 / dt as f32).sqrt() * 0.5));
            let cs2 = Some(Buf::from_slice(&vec![0.50; dm]));
            let cp2 = Some(rng.normal_buf(MAX_S2_CHUNK * dm, 0.02));
            let mdec: Vec<FlagshipTrunkBlock> = cfg
                .mid_dec_is_moe
                .iter()
                .map(|&is_moe| {
                    FlagshipTrunkBlock::new(
                        is_moe,
                        cfg.spin_swa,
                        cfg.mem_kind,
                        dm,
                        cfg.mid_heads,
                        n_mid_tot.max(1),
                        cfg.mid_ffn_d,
                        cfg.mid_swa_win,
                        ckv_m,
                        cfg.cap_kv,
                        cfg.tau_kv,
                        &mut rng,
                    )
                })
                .collect();
            (wd2, cs2, cp2, mdec)
        } else {
            (None, None, None, Vec::new())
        };

        let w_down = rng.normal_buf(
            cfg.dechunk_slots * dl * ds1,
            (1.0 / ds1 as f32).sqrt() * 0.5,
        );
        let coarse_scale = Buf::from_slice(&vec![0.50; dl]);
        let chunk_pos_emb = rng.normal_buf(MAX_S1_CHUNK * dl, 0.02);
        let dec_blocks: Vec<LocalBlock> = (0..cfg.n_dec)
            .map(|_| LocalBlock::new(dl, cfg.local_heads, cfg.dec_swa, eg_in, &mut rng))
            .collect();
        let out_engram_proj = rng.normal_buf(dl * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5);
        let out_engram_gate = Buf::from_slice(&vec![0.50; dl]);
        let norm_f = Buf::from_slice(&vec![1.0; dl]);
        let lm_head = rng.normal_buf(VOCAB_PAD * dl, 0.02);

        Self {
            cfg,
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
            mid_enc_blocks,
            route2_norm,
            w_route2,
            mlp2,
            span2_tables,
            w_span2_proj,
            span2_gate,
            pool2_norm,
            pool2_scale,
            w_up2,
            trunk_blocks,
            w_down2,
            coarse_scale2,
            chunk2_pos_emb,
            mid_dec_blocks,
            w_down,
            coarse_scale,
            chunk_pos_emb,
            dec_blocks,
            out_engram_proj,
            out_engram_gate,
            norm_f,
            lm_head,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut ws = Vec::new();
        self.collect_weights(&mut ws);
        let n_mlp = if self.cfg.use_toll {
            TollMlp::num_params() * if self.cfg.is_multiscale() { 2 } else { 1 }
        } else {
            0
        };
        ws.into_iter().map(|b| b.len()).sum::<usize>() + n_mlp
    }

    pub fn trunk_params(&self) -> usize {
        self.trunk_blocks.iter().map(|b| b.num_params()).sum()
    }

    pub fn mid_params(&self) -> usize {
        self.mid_enc_blocks
            .iter()
            .chain(self.mid_dec_blocks.iter())
            .map(|b| b.num_params())
            .sum()
    }

    /// Zero-retraining post-hoc elastic MES-KV bank capacity expansion across all MoE Mid & Core Trunk layers!
    pub fn set_elastic_kv_cap(&mut self, new_cap: usize) {
        self.cfg.cap_kv = new_cap;
        for b in self
            .mid_enc_blocks
            .iter_mut()
            .chain(self.trunk_blocks.iter_mut())
            .chain(self.mid_dec_blocks.iter_mut())
        {
            if b.is_moe {
                b.cap_kv = new_cap;
            }
        }
    }

    pub fn avg_expert_gates(&self) -> [f32; 4] {
        let mut sum = [0.0f32; 4];
        let mut cnt = 0usize;
        for b in self
            .mid_enc_blocks
            .iter()
            .chain(self.trunk_blocks.iter())
            .chain(self.mid_dec_blocks.iter())
        {
            if b.is_moe {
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
        let inv = 1.0 / (cnt as f32);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv]
    }

    pub(crate) fn collect_weights<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.tok_emb);
        for t in &self.engram_tables {
            out.push(t);
        }
        self.enc_block.collect_weights(out);
        out.extend([&self.aux_norm, &self.w_aux, &self.w_route1]);
        for t in &self.span_tables {
            out.push(t);
        }
        out.extend([
            &self.w_span_proj,
            &self.span_gate,
            &self.pool_norm,
            &self.pool_scale,
            &self.w_up,
        ]);
        for mb in &self.mid_enc_blocks {
            mb.collect_weights(out);
        }
        for opt in [&self.route2_norm, &self.w_route2] {
            if let Some(ref b) = opt {
                out.push(b);
            }
        }
        for t in &self.span2_tables {
            out.push(t);
        }
        for opt in [
            &self.w_span2_proj,
            &self.span2_gate,
            &self.pool2_norm,
            &self.pool2_scale,
            &self.w_up2,
        ] {
            if let Some(ref b) = opt {
                out.push(b);
            }
        }
        for tb in &self.trunk_blocks {
            tb.collect_weights(out);
        }
        for opt in [&self.w_down2, &self.coarse_scale2, &self.chunk2_pos_emb] {
            if let Some(ref b) = opt {
                out.push(b);
            }
        }
        for mb in &self.mid_dec_blocks {
            mb.collect_weights(out);
        }
        out.extend([&self.w_down, &self.coarse_scale, &self.chunk_pos_emb]);
        for db in &self.dec_blocks {
            db.collect_weights(out);
        }
        out.extend([
            &self.out_engram_proj,
            &self.out_engram_gate,
            &self.norm_f,
            &self.lm_head,
        ]);
    }

    pub(crate) fn collect_weights_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.push(&mut self.tok_emb);
        for t in &mut self.engram_tables {
            out.push(t);
        }
        self.enc_block.collect_weights_mut(out);
        out.extend([&mut self.aux_norm, &mut self.w_aux, &mut self.w_route1]);
        for t in &mut self.span_tables {
            out.push(t);
        }
        out.extend([
            &mut self.w_span_proj,
            &mut self.span_gate,
            &mut self.pool_norm,
            &mut self.pool_scale,
            &mut self.w_up,
        ]);
        for mb in &mut self.mid_enc_blocks {
            mb.collect_weights_mut(out);
        }
        for opt in [&mut self.route2_norm, &mut self.w_route2] {
            if let Some(ref mut b) = opt {
                out.push(b);
            }
        }
        for t in &mut self.span2_tables {
            out.push(t);
        }
        for opt in [
            &mut self.w_span2_proj,
            &mut self.span2_gate,
            &mut self.pool2_norm,
            &mut self.pool2_scale,
            &mut self.w_up2,
        ] {
            if let Some(ref mut b) = opt {
                out.push(b);
            }
        }
        for tb in &mut self.trunk_blocks {
            tb.collect_weights_mut(out);
        }
        for opt in [
            &mut self.w_down2,
            &mut self.coarse_scale2,
            &mut self.chunk2_pos_emb,
        ] {
            if let Some(ref mut b) = opt {
                out.push(b);
            }
        }
        for mb in &mut self.mid_dec_blocks {
            mb.collect_weights_mut(out);
        }
        out.extend([
            &mut self.w_down,
            &mut self.coarse_scale,
            &mut self.chunk_pos_emb,
        ]);
        for db in &mut self.dec_blocks {
            db.collect_weights_mut(out);
        }
        out.extend([
            &mut self.out_engram_proj,
            &mut self.out_engram_gate,
            &mut self.norm_f,
            &mut self.lm_head,
        ]);
    }

    pub fn save_weights<P: AsRef<Path>>(
        &self,
        path: P,
        step: usize,
        val_bpb: f64,
    ) -> io::Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let is_v2 = self.cfg.is_multiscale();
        let is_g1 = self.cfg.is_galois1();
        let ver = if is_g1 {
            CKPT_VERSION_V3
        } else if is_v2 {
            CKPT_VERSION_V2
        } else {
            CKPT_VERSION
        };
        let tmp_path = path.with_extension("galois.tmp");
        {
            let file = File::create(&tmp_path)?;
            let mut f = BufWriter::with_capacity(8 * 1024 * 1024, file);
            f.write_all(CKPT_MAGIC)?;
            f.write_all(&ver.to_le_bytes())?;
            f.write_all(&(step as u64).to_le_bytes())?;
            f.write_all(&val_bpb.to_le_bytes())?;

            let tn = self.cfg.tier_name.as_bytes();
            f.write_all(&(tn.len() as u32).to_le_bytes())?;
            f.write_all(tn)?;

            for &u in &[
                self.cfg.d_local,
                self.cfg.local_heads,
                self.cfg.enc_swa,
                self.cfg.dec_swa,
                self.cfg.n_dec,
                self.cfg.dechunk_slots,
                self.cfg.engram_slots,
                self.cfg.engram_hd,
                self.cfg.span_slots,
                self.cfg.span_hd,
                self.cfg.d_trunk,
                self.cfg.trunk_heads,
                self.cfg.ffn_d,
                self.cfg.swa_trunk_win,
                self.cfg.chunk_kv,
                self.cfg.cap_kv,
                self.cfg.layer_is_moe.len(),
            ] {
                f.write_all(&(u as u32).to_le_bytes())?;
            }
            f.write_all(&self.cfg.tau_kv.to_le_bytes())?;
            f.write_all(&self.cfg.h1_bits.to_le_bytes())?;
            f.write_all(&self.cfg.toll_bits.to_le_bytes())?;
            f.write_all(&[if self.cfg.use_toll { 1u8 } else { 0u8 }])?;
            for &m in &self.cfg.layer_is_moe {
                f.write_all(&[if m { 1u8 } else { 0u8 }])?;
            }
            if ver == CKPT_VERSION_V3 {
                f.write_all(&[
                    if is_v2 { 1u8 } else { 0u8 },
                    if self.cfg.spin_swa { 1u8 } else { 0u8 },
                    self.cfg.mem_kind,
                ])?;
            }

            if is_v2 {
                for &u in &[
                    self.cfg.d_mid,
                    self.cfg.mid_heads,
                    self.cfg.mid_ffn_d,
                    self.cfg.mid_swa_win,
                    self.cfg.mid_chunk_kv,
                    self.cfg.dechunk2_slots,
                    self.cfg.mid_enc_is_moe.len(),
                    self.cfg.mid_dec_is_moe.len(),
                ] {
                    f.write_all(&(u as u32).to_le_bytes())?;
                }
                f.write_all(&self.cfg.h2_bits.to_le_bytes())?;
                f.write_all(&self.cfg.toll2_bits.to_le_bytes())?;
                for &m in &self.cfg.mid_enc_is_moe {
                    f.write_all(&[if m { 1u8 } else { 0u8 }])?;
                }
                for &m in &self.cfg.mid_dec_is_moe {
                    f.write_all(&[if m { 1u8 } else { 0u8 }])?;
                }
            }

            // TollMlp weights + running MoE router balance biases
            for &v in &self.mlp1.w1 {
                f.write_all(&v.to_le_bytes())?;
            }
            for &v in &self.mlp1.b1 {
                f.write_all(&v.to_le_bytes())?;
            }
            for &v in &self.mlp1.w2 {
                f.write_all(&v.to_le_bytes())?;
            }
            f.write_all(&self.mlp1.b2.to_le_bytes())?;

            if is_v2 {
                let m2 = self.mlp2.as_ref().unwrap();
                for &v in &m2.w1 {
                    f.write_all(&v.to_le_bytes())?;
                }
                for &v in &m2.b1 {
                    f.write_all(&v.to_le_bytes())?;
                }
                for &v in &m2.w2 {
                    f.write_all(&v.to_le_bytes())?;
                }
                f.write_all(&m2.b2.to_le_bytes())?;
            }

            for tb in self
                .mid_enc_blocks
                .iter()
                .chain(self.trunk_blocks.iter())
                .chain(self.mid_dec_blocks.iter())
            {
                f.write_all(&tb.bal_fam.get().to_le_bytes())?;
                f.write_all(&tb.bal_kv.get().to_le_bytes())?;
                f.write_all(&tb.bal_tpr.get().to_le_bytes())?;
            }

            let mut ws = Vec::new();
            self.collect_weights(&mut ws);
            f.write_all(&(ws.len() as u32).to_le_bytes())?;
            for t in ws {
                let host = t.to_vec();
                f.write_all(&(host.len() as u64).to_le_bytes())?;
                let raw: &[u8] = unsafe {
                    std::slice::from_raw_parts(host.as_ptr() as *const u8, host.len() * 4)
                };
                f.write_all(raw)?;
            }
            f.flush()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    pub fn load_weights<P: AsRef<Path>>(path: P) -> io::Result<(Self, usize, f64)> {
        let file = File::open(path)?;
        let mut f = BufReader::with_capacity(8 * 1024 * 1024, file);
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != CKPT_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid GALFLAG1 checkpoint magic",
            ));
        }

        let rd_u32 = |r: &mut BufReader<File>| -> io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let rd_u64 = |r: &mut BufReader<File>| -> io::Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let rd_f32 = |r: &mut BufReader<File>| -> io::Result<f32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(f32::from_le_bytes(b))
        };
        let rd_f64 = |r: &mut BufReader<File>| -> io::Result<f64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(f64::from_le_bytes(b))
        };

        let ver = rd_u32(&mut f)?;
        if ver != CKPT_VERSION && ver != CKPT_VERSION_V2 && ver != CKPT_VERSION_V3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Unsupported GALFLAG1 version",
            ));
        }
        let step = rd_u64(&mut f)? as usize;
        let val_bpb = rd_f64(&mut f)?;

        let tn_len = rd_u32(&mut f)? as usize;
        let mut tn_buf = vec![0u8; tn_len];
        f.read_exact(&mut tn_buf)?;
        let tier_name = String::from_utf8_lossy(&tn_buf).into_owned();

        let d_local = rd_u32(&mut f)? as usize;
        let local_heads = rd_u32(&mut f)? as usize;
        let enc_swa = rd_u32(&mut f)? as usize;
        let dec_swa = rd_u32(&mut f)? as usize;
        let n_dec = rd_u32(&mut f)? as usize;
        let dechunk_slots = rd_u32(&mut f)? as usize;
        let engram_slots = rd_u32(&mut f)? as usize;
        let engram_hd = rd_u32(&mut f)? as usize;
        let span_slots = rd_u32(&mut f)? as usize;
        let span_hd = rd_u32(&mut f)? as usize;
        let d_trunk = rd_u32(&mut f)? as usize;
        let trunk_heads = rd_u32(&mut f)? as usize;
        let ffn_d = rd_u32(&mut f)? as usize;
        let swa_trunk_win = rd_u32(&mut f)? as usize;
        let chunk_kv = rd_u32(&mut f)? as usize;
        let cap_kv = rd_u32(&mut f)? as usize;
        let n_trunk = rd_u32(&mut f)? as usize;
        let tau_kv = rd_f32(&mut f)?;
        let h1_bits = rd_f32(&mut f)?;
        let toll_bits = rd_f32(&mut f)?;
        let mut b1 = [0u8; 1];
        f.read_exact(&mut b1)?;
        let use_toll = b1[0] != 0;
        let mut layer_is_moe = Vec::with_capacity(n_trunk);
        for _ in 0..n_trunk {
            f.read_exact(&mut b1)?;
            layer_is_moe.push(b1[0] != 0);
        }
        let (has_multiscale, spin_swa, mem_kind) = if ver == CKPT_VERSION_V3 {
            let mut b3 = [0u8; 3];
            f.read_exact(&mut b3)?;
            (b3[0] != 0, b3[1] != 0, b3[2])
        } else {
            (ver == CKPT_VERSION_V2, false, 0u8)
        };

        let (
            d_mid,
            mid_heads,
            mid_ffn_d,
            mid_swa_win,
            mid_chunk_kv,
            dechunk2_slots,
            mid_enc_is_moe,
            mid_dec_is_moe,
            h2_bits,
            toll2_bits,
        ) = if has_multiscale {
            let dm = rd_u32(&mut f)? as usize;
            let mh = rd_u32(&mut f)? as usize;
            let mf = rd_u32(&mut f)? as usize;
            let msw = rd_u32(&mut f)? as usize;
            let mck = rd_u32(&mut f)? as usize;
            let d2s = rd_u32(&mut f)? as usize;
            let n_me = rd_u32(&mut f)? as usize;
            let n_md = rd_u32(&mut f)? as usize;
            let h2b = rd_f32(&mut f)?;
            let t2b = rd_f32(&mut f)?;
            let mut me_moe = Vec::with_capacity(n_me);
            for _ in 0..n_me {
                f.read_exact(&mut b1)?;
                me_moe.push(b1[0] != 0);
            }
            let mut md_moe = Vec::with_capacity(n_md);
            for _ in 0..n_md {
                f.read_exact(&mut b1)?;
                md_moe.push(b1[0] != 0);
            }
            (dm, mh, mf, msw, mck, d2s, me_moe, md_moe, h2b, t2b)
        } else {
            (0, 0, 0, 0, 0, 0, Vec::new(), Vec::new(), 0.0, 0.0)
        };

        let cfg = FlagshipConfig {
            tier_name,
            d_local,
            local_heads,
            enc_swa,
            dec_swa,
            n_dec,
            dechunk_slots,
            engram_slots,
            engram_hd,
            span_slots,
            span_hd,
            d_mid,
            mid_heads,
            mid_ffn_d,
            mid_swa_win,
            mid_chunk_kv,
            dechunk2_slots,
            mid_enc_is_moe,
            mid_dec_is_moe,
            h2_bits,
            toll2_bits,
            d_trunk,
            trunk_heads,
            ffn_d,
            swa_trunk_win,
            chunk_kv,
            cap_kv,
            tau_kv,
            layer_is_moe,
            h1_bits,
            toll_bits,
            use_toll,
            spin_swa,
            mem_kind,
        };

        let mut model = Self::new(cfg, 42);
        for v in &mut model.mlp1.w1 {
            *v = rd_f32(&mut f)?;
        }
        for v in &mut model.mlp1.b1 {
            *v = rd_f32(&mut f)?;
        }
        for v in &mut model.mlp1.w2 {
            *v = rd_f32(&mut f)?;
        }
        model.mlp1.b2 = rd_f32(&mut f)?;

        if has_multiscale {
            let m2 = model.mlp2.as_mut().unwrap();
            for v in &mut m2.w1 {
                *v = rd_f32(&mut f)?;
            }
            for v in &mut m2.b1 {
                *v = rd_f32(&mut f)?;
            }
            for v in &mut m2.w2 {
                *v = rd_f32(&mut f)?;
            }
            m2.b2 = rd_f32(&mut f)?;
        }

        for tb in model
            .mid_enc_blocks
            .iter()
            .chain(model.trunk_blocks.iter())
            .chain(model.mid_dec_blocks.iter())
        {
            tb.bal_fam.set(rd_f32(&mut f)?);
            tb.bal_kv.set(rd_f32(&mut f)?);
            tb.bal_tpr.set(rd_f32(&mut f)?);
        }

        let cnt = rd_u32(&mut f)? as usize;
        let mut ws = Vec::new();
        model.collect_weights_mut(&mut ws);
        if cnt != ws.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Tensor count mismatch in GALFLAG1",
            ));
        }
        for t in ws.iter_mut() {
            let len = rd_u64(&mut f)? as usize;
            if len != t.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Tensor shape mismatch in GALFLAG1",
                ));
            }
            let mut floats = vec![0.0f32; len];
            let raw: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(floats.as_mut_ptr() as *mut u8, len * 4) };
            f.read_exact(raw)?;
            **t = Buf::from_slice(&floats);
        }
        Ok((model, step, val_bpb))
    }

    pub fn sync_and_update_moe_balances(&self) {
        #[cfg(feature = "cuda")]
        {
            let total_layers =
                self.mid_enc_blocks.len() + self.trunk_blocks.len() + self.mid_dec_blocks.len();
            let (means, cnts) = backend::moe4_gates_sync_read(total_layers);
            for (l, tb) in self
                .mid_enc_blocks
                .iter()
                .chain(self.trunk_blocks.iter())
                .chain(self.mid_dec_blocks.iter())
                .enumerate()
            {
                if l < cnts.len() && tb.is_moe && cnts[l] > 0 {
                    tb.apply_moe_balance_means(means[l]);
                }
            }
        }
    }

    pub(crate) fn fwd_local(
        b: &LocalBlock,
        eraw: &Buf,
        x: &Buf,
        batch: usize,
        seq_len: usize,
        keep_tape: bool,
    ) -> (Buf, Option<LocalTape>) {
        let rows = batch * seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let c4 = backend::canon4_fwd_batched(&h1, &b.canon_w, batch, seq_len, d);
        let (q_raw, k_raw, v, ks_logit, g_swa) = if backend::is_fast_gemm() {
            let (mut qr, mut kr, mut vb, mut ks, mut gs) = (
                Buf::uninit(rows * d),
                Buf::uninit(rows * d),
                Buf::uninit(rows * d),
                Buf::uninit(rows * nh),
                Buf::uninit(rows * nh),
            );
            backend::multi_linear_fwd_bf16(
                &h1,
                &[(&b.qkv_w, 3 * d), (&b.ks_w, nh), (&b.gate_w, nh)],
                &mut [
                    (&mut qr, d),
                    (&mut kr, d),
                    (&mut vb, d),
                    (&mut ks, nh),
                    (&mut gs, nh),
                ],
                rows,
                d,
            );
            (qr, kr, vb, ks, gs)
        } else {
            let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
            let (qr, kr, vb) = backend::qkv_split(&qkv, rows, d);
            let ks = backend::linear(&h1, &b.ks_w, rows, d, nh);
            let gs = backend::linear(&h1, &b.gate_w, rows, d, nh);
            (qr, kr, vb, ks, gs)
        };
        let q_n = backend::rmsnorm(&q_raw, &b.q_norm, rows * nh, hd, 1e-6);
        let k_n = backend::rmsnorm(&k_raw, &b.k_norm, rows * nh, hd, 1e-6);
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
        let attn_comb = backend::head_gate_fwd(&o_swa, &g_swa, rows, nh, hd);
        let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
        let (x1, h2) = backend::flagship_add3_rmsnorm(x, &attn_out, &c4, &b.norm2, rows, d, 1e-6);

        let (x_plus_ffn, ffn_u, ffn_a, ffn_bf16) = if backend::is_fast_gemm()
            && (rows * d * 2 * d) >= 4_000_000
            && (rows * 2 * d) % 2 == 0
        {
            let mut x_pf = clone_buf(&x1);
            let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut x_pf, rows, d, 2 * d);
            (
                x_pf,
                if keep_tape { u_bf } else { Buf::uninit(0) },
                None,
                true,
            )
        } else {
            let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
            let a = backend::relu2(&u);
            let out = backend::linear(&a, &b.w2, rows, 2 * d, d);
            (
                backend::axpy(&x1, &out, 1.0),
                if keep_tape { u } else { Buf::uninit(0) },
                if keep_tape { Some(a) } else { None },
                false,
            )
        };
        let e_proj = backend::linear(eraw, &b.engram_proj, rows, b.eg_in, d);
        let x_out = backend::ctx_gate_add_fwd(&x_plus_ffn, &h2, &e_proj, &b.engram_gate, rows, d);

        let tape = if keep_tape {
            Some(LocalTape {
                x_in: clone_buf(x),
                h1,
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
                x1,
                h2,
                ffn_u,
                ffn_a,
                ffn_bf16,
                e_proj,
                batch,
                seq_len,
            })
        } else {
            None
        };
        (x_out, tape)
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
        backend::linear_backward_accum(
            &de_proj,
            eraw,
            &b.engram_proj,
            d_eraw,
            &mut g.engram_proj,
            rows,
            b.eg_in,
            d,
            1.0,
        );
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
        let dh2 = backend::axpy(&dh2_ffn, &dh2_eg, 1.0);
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        let mut dh1 = backend::canon4_bwd_batched(
            &t.h1,
            &b.canon_w,
            &dx1,
            &mut g.canon_w,
            t.batch,
            t.seq_len,
            d,
        );
        let d_comb = backend::linear_backward(
            &dx1,
            &t.attn_comb,
            &b.out_proj_w,
            &mut g.out_proj_w,
            rows,
            d,
            d,
        );
        let (do_swa, dg_swa) = backend::head_gate_bwd(&t.o_swa, &t.g_swa, &d_comb, rows, nh, hd);
        let (mut dq_rope, mut dk_rope, dv) = backend::online_sdpa_backward_batched(
            &t.q_rope,
            &t.k_rope,
            &t.v,
            &t.o_swa,
            &do_swa,
            &t.lse_swa,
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
            &t.k_n,
            &t.q_n,
            &t.ks_logit,
            &dk_rope,
            &mut dk_n,
            &mut dq_n,
            t.batch,
            t.seq_len,
            nh,
            hd,
        );
        let dq_raw = backend::rmsnorm_backward(
            &t.q_raw,
            &b.q_norm,
            &dq_n,
            &mut g.q_norm,
            rows * nh,
            hd,
            1e-6,
        );
        let dk_raw = backend::rmsnorm_backward(
            &t.k_raw,
            &b.k_norm,
            &dk_n,
            &mut g.k_norm,
            rows * nh,
            hd,
            1e-6,
        );
        if backend::is_fast_gemm() {
            backend::multi_linear_bwd_bf16(
                &t.h1,
                &mut [
                    (&b.qkv_w, &mut g.qkv_w, 3 * d),
                    (&b.ks_w, &mut g.ks_w, nh),
                    (&b.gate_w, &mut g.gate_w, nh),
                ],
                &[
                    (&dq_raw, d),
                    (&dk_raw, d),
                    (&dv, d),
                    (&dks_logit, nh),
                    (&dg_swa, nh),
                ],
                &mut dh1,
                1.0,
                rows,
                d,
            );
        } else {
            let dh1_g =
                backend::linear_backward(&dg_swa, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, nh);
            let dh1_ks =
                backend::linear_backward(&dks_logit, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, nh);
            let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv, rows, d);
            let dh1_qkv =
                backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
            dh1 = backend::axpy(&dh1, &dh1_qkv, 1.0);
            dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
            dh1 = backend::axpy(&dh1, &dh1_ks, 1.0);
        }

        let dx_norm =
            backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }
}
