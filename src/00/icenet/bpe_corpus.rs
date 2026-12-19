#[allow(unused_imports)]
use super::*;

// =============================================================================
// 8. Matched BPE-32K Baseline Trainer (Iso-Param `FC+DTPR` or `O(1) MES+DTPR`)
// =============================================================================

#[allow(dead_code)]
pub(crate) struct BpeBaselineTrainer {
    pub(crate) vocab: usize,
    pub(crate) dim: usize,
    pub(crate) trunk_arch: TrunkArch,
    pub(crate) tok_emb: Buf,
    pub(crate) blocks: Vec<TrunkBlock>,
    pub(crate) norm_f: Buf,
    pub(crate) g_emb: Buf,
    pub(crate) g_blocks: Vec<TrunkGrads>,
    pub(crate) g_norm_f: Buf,
    pub(crate) o_emb: Opt1D,
    pub(crate) o_blocks: Vec<TrunkOpt>,
    pub(crate) o_norm_f: Opt1D,
    pub(crate) step: usize,
}

impl BpeBaselineTrainer {
    pub(crate) fn new(
        vocab: usize,
        dim: usize,
        n_heads: usize,
        n_layers: usize,
        trunk_arch: TrunkArch,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let tok_emb = rng.normal_buf(vocab * dim, 0.02);
        let non_dtpr_mode = match trunk_arch {
            TrunkArch::FullCausalDtpr => 0,
            TrunkArch::ConstantSwaDtpr => 3,
            TrunkArch::ConstantMesDtpr => 2,
        };
        let res_scale = if n_layers > 8 {
            1.0 / ((n_layers as f32 / 6.0).max(1.0)).sqrt()
        } else {
            1.0
        };
        let blocks: Vec<TrunkBlock> = (0..n_layers)
            .map(|l| {
                let is_dtpr = if n_layers <= 10 {
                    l == n_layers / 2
                } else {
                    (l + 2) % 4 == 0 && l + 1 < n_layers
                };
                TrunkBlock::new_scaled(
                    dim,
                    n_heads,
                    if is_dtpr { 1 } else { non_dtpr_mode },
                    res_scale,
                    &mut rng,
                )
            })
            .collect();
        let norm_f = Buf::from_slice(&vec![1.0; dim]);

        let g_emb = Buf::zeros(tok_emb.len());
        let g_blocks: Vec<TrunkGrads> = blocks.iter().map(TrunkGrads::new).collect();
        let g_norm_f = Buf::zeros(dim);

        let o_emb = Opt1D::new(tok_emb.len());
        let o_blocks: Vec<TrunkOpt> = blocks.iter().map(|b| TrunkOpt::new(b, true)).collect();
        let o_norm_f = Opt1D::new(dim);

        Self {
            vocab,
            dim,
            trunk_arch,
            tok_emb,
            blocks,
            norm_f,
            g_emb,
            g_blocks,
            g_norm_f,
            o_emb,
            o_blocks,
            o_norm_f,
            step: 0,
        }
    }

    pub(crate) fn num_params(&self) -> usize {
        self.tok_emb.len()
            + self.norm_f.len()
            + self.blocks.iter().map(|b| b.num_params()).sum::<usize>()
    }

    pub(crate) fn active_state_kv_bytes(&self, bpe_tokens: usize) -> usize {
        let mut tot = 0usize;
        for b in &self.blocks {
            match b.mode {
                0 => tot += 2 * bpe_tokens * b.dim * 2,
                1 => tot += ((b.dim / 2) / 16) * 16 * 16 * 4,
                2 => {
                    tot += (2 * MES_SWA_CHUNK * b.dim + 2 * MES_BANK_CAP * b.dim) * 2
                        + 2 * b.n_heads * MES_BANK_CAP * 4
                }
                3 => tot += 2 * MES_SWA_CHUNK * b.dim * 2,
                _ => {}
            }
        }
        tot
    }

    pub(crate) fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_blocks {
            g.zero_fill();
        }
        self.g_norm_f.zero_fill();
    }

    pub(crate) fn forward_backward_batched_accum(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let d = self.dim;
        let mut x = backend::embed_lookup(&self.tok_emb, tokens, d);
        let mut tapes = Vec::with_capacity(self.blocks.len());
        let mut v_first: Option<Buf> = None;
        for (l, b) in self.blocks.iter().enumerate() {
            let vf = if l > 0 && b.mode != 1 {
                v_first.as_ref()
            } else {
                None
            };
            let (nx, tape, vr) = IceNetTrainer::fwd_trunk(b, &x, batch, seq_len, vf);
            x = nx;
            tapes.push(tape);
            if l == 0 {
                v_first = Some(vr);
            }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, rows, d, 1e-6);

        backend::loss_reset();
        let (loss_cpu, dh_f) = backend::lm_head_cross_entropy_backward_accum(
            &h_f,
            &self.tok_emb,
            targets,
            &mut self.g_emb,
            rows,
            d,
            self.vocab,
            loss_scale,
        );
        let loss = if cfg!(feature = "cuda") {
            backend::loss_read()
        } else {
            loss_cpu
        };

        let mut dx =
            backend::rmsnorm_backward(&x, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, d, 1e-6);
        let mut dv0_acc = Buf::zeros(rows * d);
        for l in (0..self.blocks.len()).rev() {
            let b = &self.blocks[l];
            dx = if l > 0 && b.mode != 1 {
                IceNetTrainer::bwd_trunk(
                    b,
                    &tapes[l],
                    &dx,
                    &mut self.g_blocks[l],
                    v_first.as_ref(),
                    Some(&mut dv0_acc),
                    None,
                )
            } else if l > 0 {
                IceNetTrainer::bwd_trunk(b, &tapes[l], &dx, &mut self.g_blocks[l], None, None, None)
            } else {
                IceNetTrainer::bwd_trunk(
                    b,
                    &tapes[l],
                    &dx,
                    &mut self.g_blocks[l],
                    None,
                    None,
                    Some(&dv0_acc),
                )
            };
        }
        backend::embed_backward(&dx, tokens, &mut self.g_emb, d);
        loss
    }

    pub(crate) fn step_opt(
        &mut self,
        lr: f32,
        wd: f32,
        grad_scale: f32,
        max_grad_norm: f32,
    ) -> f32 {
        self.step += 1;
        let s = self.step;
        let mut all_g: Vec<&Buf> = Vec::with_capacity(112);
        all_g.push(&self.g_emb);
        all_g.push(&self.g_norm_f);
        for (b, g) in self.blocks.iter().zip(self.g_blocks.iter()) {
            if b.mode == 1 {
                all_g.extend([
                    &g.norm1,
                    &g.qkv_w,
                    &g.ks_w,
                    &g.qaks_w,
                    &g.out_proj_w,
                    &g.norm2,
                    &g.w1,
                    &g.w2,
                ]);
            } else {
                all_g.extend([
                    &g.norm1,
                    &g.qkv_w,
                    &g.q_norm,
                    &g.k_norm,
                    &g.v_res_alpha,
                    &g.ks_w,
                    &g.gate_w,
                    &g.out_proj_w,
                    &g.norm2,
                    &g.w1,
                    &g.w2,
                ]);
                if b.mode == 2 {
                    all_g.extend([&g.beta_w, &g.gloc_w, &g.gglb_w]);
                }
            }
        }
        let gnorm = backend::global_grad_norm(&all_g, grad_scale);
        let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            max_grad_norm / gnorm
        } else {
            1.0
        };
        let eff = grad_scale * clip;
        let use_batched_nm = backend::is_fast_gemm();

        self.o_emb
            .step(&mut self.tok_emb, &self.g_emb, lr * 1.5, 0.01, s, eff);
        self.o_norm_f
            .step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        for i in 0..self.blocks.len() {
            self.o_blocks[i].step(
                &mut self.blocks[i],
                &self.g_blocks[i],
                lr,
                wd,
                s,
                eff,
                use_batched_nm,
            );
        }

        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sh = (0usize, 0usize);

            for ((o, b), g) in self
                .o_blocks
                .iter_mut()
                .zip(self.blocks.iter_mut())
                .zip(self.g_blocks.iter())
            {
                if b.mode != 1 && o.qkv_w.use_normuon {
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

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            for ((o, b), g) in self
                .o_blocks
                .iter_mut()
                .zip(self.blocks.iter_mut())
                .zip(self.g_blocks.iter())
            {
                if b.mode != 1 && o.out_proj_w.use_normuon {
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

            for ((o, b), g) in self
                .o_blocks
                .iter_mut()
                .zip(self.blocks.iter_mut())
                .zip(self.g_blocks.iter())
            {
                if b.mode == 1 {
                    o.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
                    o.out_proj_w
                        .step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
                }
            }

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            for ((o, b), g) in self
                .o_blocks
                .iter_mut()
                .zip(self.blocks.iter_mut())
                .zip(self.g_blocks.iter())
            {
                sh = (o.w1.rows, o.w1.cols);
                pp.push(b.w1.as_mut_ptr());
                gp.push(g.w1.as_ptr());
                mp.push(o.w1.m.as_mut_ptr());
                vp.push(o.w1.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);

            pp.clear();
            gp.clear();
            mp.clear();
            vp.clear();
            for ((o, b), g) in self
                .o_blocks
                .iter_mut()
                .zip(self.blocks.iter_mut())
                .zip(self.g_blocks.iter())
            {
                sh = (o.w2.rows, o.w2.cols);
                pp.push(b.w2.as_mut_ptr());
                gp.push(g.w2.as_ptr());
                mp.push(o.w2.m.as_mut_ptr());
                vp.push(o.w2.v.as_mut_ptr());
            }
            backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff);
        }
        gnorm
    }

    pub(crate) fn eval_window_nll_nats(&self, bpe_tokens: &[usize]) -> f64 {
        let n = bpe_tokens.len().saturating_sub(1);
        if n == 0 {
            return 0.0;
        }
        let m64 = (((n + 63) / 64) * 64).max(64);
        let mut x_pad = vec![bpe_tokens[n]; m64];
        x_pad[..n].copy_from_slice(&bpe_tokens[..n]);

        let mut x = backend::embed_lookup(&self.tok_emb, &x_pad, self.dim);
        let mut v_first: Option<Buf> = None;
        for (l, b) in self.blocks.iter().enumerate() {
            let vf = if l > 0 && b.mode != 1 {
                v_first.as_ref()
            } else {
                None
            };
            let (nx, _, vr) = IceNetTrainer::fwd_trunk(b, &x, 1, m64, vf);
            x = nx;
            if l == 0 {
                v_first = Some(vr);
            }
        }
        let h_f = backend::rmsnorm(&x, &self.norm_f, m64, self.dim, 1e-6);
        let mut h_valid = Buf::uninit(n * self.dim);
        h_valid.copy_range_from(0, &h_f, 0, n * self.dim);
        let logits = backend::linear(&h_valid, &self.tok_emb, n, self.dim, self.vocab);
        let (ce_per_tok, _) = backend::cross_entropy(&logits, &bpe_tokens[1..=n], n, self.vocab);
        (ce_per_tok as f64) * (n as f64)
    }
}

// =============================================================================
// 9. Corpus, Evaluation & Formatting Helpers
// =============================================================================

pub(crate) fn format_2stage_utf8(
    text: &str,
    fired1: &[bool],
    fired2: Option<&[bool]>,
) -> (String, usize) {
    let mut out = String::with_capacity(text.len() * 2);
    let mut mid_utf8_cuts = 0usize;
    if !fired1.is_empty() && fired1[0] {
        let f2_0 = fired2.map(|m| !m.is_empty() && m[0]).unwrap_or(false);
        out.push(if f2_0 { '‖' } else { '|' });
    }
    for (off, ch) in text.char_indices() {
        let ulen = ch.len_utf8();
        for inner in 0..ulen.saturating_sub(1) {
            let idx = off + inner;
            if idx > 0 && idx < fired1.len() && fired1[idx] {
                mid_utf8_cuts += 1;
                let inner_f2 = fired2.map(|m| idx < m.len() && m[idx]).unwrap_or(false);
                out.push(if inner_f2 { '‡' } else { '¦' });
            }
        }
        if ch == '\n' {
            out.push('⏎');
        } else {
            out.push(ch);
        }
        let end_idx = off + ulen - 1;
        if end_idx > 0 && end_idx < fired1.len() && fired1[end_idx] {
            let end_f2 = fired2
                .map(|m| end_idx < m.len() && m[end_idx])
                .unwrap_or(false);
            out.push(if end_f2 { '‖' } else { '|' });
        }
    }
    (out, mid_utf8_cuts)
}

pub(crate) fn read_bytes_slice(path: &str, offset: u64, len: usize) -> Vec<u8> {
    let mut f = File::open(path).unwrap_or_else(|e| panic!("failed to open {}: {}", path, e));
    let file_len = f.metadata().expect("metadata").len();
    let start = offset.min(file_len.saturating_sub(1));
    let avail = (file_len - start) as usize;
    let take = len.min(avail);
    f.seek(SeekFrom::Start(start)).expect("seek");
    let mut buf = vec![0u8; take];
    f.read_exact(&mut buf).expect("read_exact");
    buf
}

pub(crate) fn to_valid_utf8(raw: &[u8]) -> String {
    let mut s = 0;
    while s < raw.len() && (raw[s] & 0b1100_0000) == 0b1000_0000 {
        s += 1;
    }
    let slice = &raw[s..];
    match std::str::from_utf8(slice) {
        Ok(valid) => valid.to_string(),
        Err(e) => {
            let valid_up_to = e.valid_up_to();
            if valid_up_to > 0 {
                String::from_utf8_lossy(&slice[..valid_up_to]).into_owned()
            } else {
                String::from_utf8_lossy(slice).into_owned()
            }
        }
    }
}

pub(crate) fn load_ja_utf8_split(ja_shard_path: &str, tok: &BpeTokenizer) -> (String, String) {
    let raw = fs::read(ja_shard_path).expect("read data/val_ja.bin");
    let n_toks = raw.len() / 2;
    let mut ids = Vec::with_capacity(n_toks);
    for i in 0..n_toks {
        let id = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as usize;
        if id != 0 {
            ids.push(id);
        }
    }
    let split = (ids.len() * 80) / 100;
    let ja_train = tok.decode(&ids[..split]);
    let ja_val = tok.decode(&ids[split..]);
    (ja_train, ja_val)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DomainTag {
    En,
    Ja,
    Code,
}

pub(crate) struct DomainWindow {
    pub(crate) domain: DomainTag,
    pub(crate) text: String,
    pub(crate) raw_bytes: Vec<usize>,
}

pub(crate) struct BpeValWin {
    pub(crate) domain: DomainTag,
    pub(crate) text: String,
    pub(crate) raw_bytes: Vec<usize>,
    pub(crate) bpe_tokens: Vec<usize>,
    pub(crate) first_tok_bytes: usize,
}

pub(crate) fn slice_strided_windows(
    text: &str,
    domain: DomainTag,
    n_wins: usize,
    win_bytes: usize,
) -> Vec<DomainWindow> {
    let bytes = text.as_bytes();
    let max_off = bytes.len().saturating_sub(win_bytes + 32);
    let stride = (max_off / n_wins.max(1)).max(1);
    let mut out = Vec::with_capacity(n_wins);
    for w in 0..n_wins {
        let mut s = (w * stride).min(max_off);
        while s < text.len() && !text.is_char_boundary(s) {
            s += 1;
        }
        let mut e = (s + win_bytes).min(text.len());
        while e > s && !text.is_char_boundary(e) {
            e -= 1;
        }
        if e - s >= 512 {
            let sub = text[s..e].to_string();
            let raw_bytes: Vec<usize> = sub.as_bytes().iter().map(|&b| b as usize).collect();
            out.push(DomainWindow {
                domain,
                text: sub,
                raw_bytes,
            });
        }
    }
    out
}

pub(crate) fn make_bpe_val_win(w: &DomainWindow, tok: &BpeTokenizer) -> BpeValWin {
    let bpe_tokens = tok.encode(&w.text);
    let first_tok_bytes = if !bpe_tokens.is_empty() {
        tok.token_bytes(bpe_tokens[0]).len()
    } else {
        1
    };
    BpeValWin {
        domain: w.domain,
        text: w.text.clone(),
        raw_bytes: w.raw_bytes.clone(),
        bpe_tokens,
        first_tok_bytes,
    }
}

pub(crate) fn inject_realistic_typos(text: &str, rng: &mut Rng) -> String {
    let mut chars: Vec<char> = text.chars().collect();
    let mut i = 2usize;
    while i + 2 < chars.len() {
        if (rng.next_u64() % 1000) < 35 {
            let c = chars[i];
            let next_c = chars[i + 1];
            if c.is_ascii_alphabetic() && next_c.is_ascii_alphabetic() {
                chars.swap(i, i + 1);
                i += 4;
                continue;
            } else if ('\u{3041}'..='\u{3093}').contains(&c) {
                let off = ((c as u32) - 0x3041 + 3) % 75;
                if let Some(nc) = char::from_u32(0x3041 + off) {
                    chars[i] = nc;
                    i += 3;
                    continue;
                }
            }
        }
        i += 1;
    }
    chars.into_iter().collect()
}

pub(crate) fn cosine_lr_time(frac: f64, max_lr: f32) -> f32 {
    let f = frac.clamp(0.0, 1.0);
    if f < 0.08 {
        max_lr * ((f / 0.08).max(0.05) as f32)
    } else {
        let p = (f - 0.08) / 0.92;
        let min_lr = max_lr * 0.1;
        min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * p).cos() as f32)
    }
}

pub(crate) struct MultilingualCorpus {
    pub(crate) tok: BpeTokenizer,
    pub(crate) vocab_bpe: usize,
    pub(crate) en_train: String,
    pub(crate) ja_train: String,
    pub(crate) code_train: String,
    pub(crate) en_bpe: Vec<usize>,
    pub(crate) ja_bpe: Vec<usize>,
    pub(crate) cd_bpe: Vec<usize>,
    pub(crate) en_bpt: f64,
    pub(crate) ja_bpt: f64,
    pub(crate) cd_bpt: f64,
    pub(crate) mean_bpt: f64,
    pub(crate) clean_wins: Vec<BpeValWin>,
    pub(crate) typo_wins: Vec<BpeValWin>,
    pub(crate) bin_noise_probe: Vec<usize>,
    pub(crate) b64_noise_probe: Vec<usize>,
}

impl MultilingualCorpus {
    pub(crate) fn load(win_bytes: usize) -> Self {
        let tok =
            BpeTokenizer::load_from_json("data/tokenizer_ja.json").expect("load tokenizer_ja.json");
        let vocab_bpe = tok.vocab_size();
        let en_train = to_valid_utf8(&read_bytes_slice(
            "/home/nixos/.hyph/data/train.bin",
            0,
            10 * 1024 * 1024,
        ));
        let en_val = to_valid_utf8(&read_bytes_slice(
            "/home/nixos/.hyph/data/val.bin",
            0,
            1024 * 1024,
        ));
        let (ja_train, ja_val) = load_ja_utf8_split("data/val_ja.bin", &tok);

        let mut code_train = String::new();
        for p in [
            "src/galois_hnet.rs",
            "src/mes_moe.rs",
            "src/deltastream_v11.rs",
            "src/omni_hnet.rs",
        ] {
            if let Ok(s) = fs::read_to_string(p) {
                code_train.push_str(&s);
                code_train.push('\n');
            }
        }
        let mut code_val = String::new();
        for p in ["src/bpe.rs", "src/hnet_arena.rs"] {
            if let Ok(s) = fs::read_to_string(p) {
                code_val.push_str(&s);
                code_val.push('\n');
            }
        }

        let en_bpe = tok.encode(&en_train);
        let ja_bpe = tok.encode(&ja_train);
        let cd_bpe = tok.encode(&code_train);
        let en_bpt = en_train.len() as f64 / en_bpe.len().max(1) as f64;
        let ja_bpt = ja_train.len() as f64 / ja_bpe.len().max(1) as f64;
        let cd_bpt = code_train.len() as f64 / cd_bpe.len().max(1) as f64;
        let mean_bpt = 0.50 * en_bpt + 0.30 * ja_bpt + 0.20 * cd_bpt;

        let mut raw_wins = Vec::new();
        raw_wins.extend(slice_strided_windows(&en_val, DomainTag::En, 8, win_bytes));
        raw_wins.extend(slice_strided_windows(&ja_val, DomainTag::Ja, 6, win_bytes));
        raw_wins.extend(slice_strided_windows(
            &code_val,
            DomainTag::Code,
            4,
            win_bytes,
        ));
        let clean_wins: Vec<BpeValWin> =
            raw_wins.iter().map(|w| make_bpe_val_win(w, &tok)).collect();

        let mut typo_rng = Rng::new(314159);
        let mut typo_wins: Vec<BpeValWin> = Vec::new();
        for idx in [0usize, 1, 8, 9, 14, 15] {
            if idx < raw_wins.len() {
                let p_txt = inject_realistic_typos(&raw_wins[idx].text, &mut typo_rng);
                let p_raw: Vec<usize> = p_txt.as_bytes().iter().map(|&b| b as usize).collect();
                let dw = DomainWindow {
                    domain: raw_wins[idx].domain,
                    text: p_txt,
                    raw_bytes: p_raw,
                };
                typo_wins.push(make_bpe_val_win(&dw, &tok));
            }
        }

        // Probe 1: 1024B Cryptographic Random Binary Packet
        let mut nrng = Rng::new(77777);
        let mut bin_noise_probe = vec![0usize; 1024];
        bin_noise_probe[0] = 0xFE;
        bin_noise_probe[1] = 0xCA;
        bin_noise_probe[2] = 0xFE;
        bin_noise_probe[3] = 0x00;
        for t in 4..1024 {
            bin_noise_probe[t] = (nrng.next_u64() as usize) & 0xFF;
        }

        // Probe 2: 1024B High-Entropy ASCII Base64 / SHA-256 Digest Stream (valid UTF-8 ASCII!)
        const B64_CHARS: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut b64_noise_probe = vec![0usize; 1024];
        for (t, slot) in b64_noise_probe.iter_mut().enumerate() {
            *slot = if t % 65 == 64 {
                b'\n' as usize
            } else {
                B64_CHARS[(nrng.next_u64() as usize) & 63] as usize
            };
        }

        Self {
            tok,
            vocab_bpe,
            en_train,
            ja_train,
            code_train,
            en_bpe,
            ja_bpe,
            cd_bpe,
            en_bpt,
            ja_bpt,
            cd_bpt,
            mean_bpt,
            clean_wins,
            typo_wins,
            bin_noise_probe,
            b64_noise_probe,
        }
    }
}

pub(crate) struct FullEvalMetrics {
    pub(crate) bpb_all: f64,
    pub(crate) bpb_en: f64,
    pub(crate) bpb_ja: f64,
    pub(crate) bpb_code: f64,
    pub(crate) bpb_typo: f64,
    pub(crate) delta_typo: f64,
    pub(crate) c1_en: f32,
    pub(crate) c1_ja: f32,
    pub(crate) c1_code: f32,
    pub(crate) c2_all: f32,
    pub(crate) ja_fractures: usize,
    pub(crate) c1_bin_noise: f32,
    pub(crate) c1_b64_noise: f32,
    pub(crate) noise_trunk_call_pct: f32,
}

pub(crate) fn eval_icenet_full(tr: &IceNetTrainer, corp: &MultilingualCorpus) -> FullEvalMetrics {
    let eval_win = |w: &BpeValWin| -> (f64, usize, Stage1Route, Option<Stage2Route>) {
        let nb = w.raw_bytes.len().saturating_sub(1);
        let m64 = (((nb + 63) / 64) * 64).max(64);
        let mut x_pad = vec![w.raw_bytes[nb]; m64];
        x_pad[..nb].copy_from_slice(&w.raw_bytes[..nb]);
        let (lg_full, r1, r2_opt) = tr.eval_logits_and_routes(&x_pad);
        let mut lg_valid = Buf::uninit(nb * 256);
        lg_valid.copy_range_from(0, &lg_full, 0, nb * 256);
        let (ce_b, _) = backend::cross_entropy(&lg_valid, &w.raw_bytes[1..=nb], nb, 256);
        ((ce_b as f64) * (nb as f64), nb, r1, r2_opt)
    };

    let (mut n_en, mut b_en, mut f1_en) = (0.0, 0usize, 0usize);
    let (mut n_ja, mut b_ja, mut f1_ja, mut ja_fractures) = (0.0, 0usize, 0usize, 0usize);
    let (mut n_cd, mut b_cd, mut f1_cd) = (0.0, 0usize, 0usize);
    let mut f2_tot = 0usize;

    for w in &corp.clean_wins {
        let (nats, nb, r1, r2_opt) = eval_win(w);
        let c1f = r1.fired_mask[..nb].iter().filter(|&&f| f).count().max(1);
        let c2f = r2_opt
            .as_ref()
            .map(|r| {
                r.fired_byte_mask[..nb]
                    .iter()
                    .filter(|&&f| f)
                    .count()
                    .max(1)
            })
            .unwrap_or(c1f);
        f2_tot += c2f;
        match w.domain {
            DomainTag::En => {
                n_en += nats;
                b_en += nb;
                f1_en += c1f;
            }
            DomainTag::Ja => {
                n_ja += nats;
                b_ja += nb;
                f1_ja += c1f;
                let mut full_cut = nb.min(w.text.len());
                while full_cut > 0 && !w.text.is_char_boundary(full_cut) {
                    full_cut -= 1;
                }
                let (_, frac_cnt) = format_2stage_utf8(
                    &w.text[..full_cut],
                    &r1.fired_mask[..full_cut],
                    r2_opt.as_ref().map(|r| &r.fired_byte_mask[..full_cut]),
                );
                ja_fractures += frac_cnt;
            }
            DomainTag::Code => {
                n_cd += nats;
                b_cd += nb;
                f1_cd += c1f;
            }
        }
    }

    let (mut n_ty, mut b_ty, mut n_ty_clean, mut b_ty_clean) = (0.0, 0usize, 0.0, 0usize);
    for (k, &orig_idx) in [0usize, 1, 8, 9, 14, 15].iter().enumerate() {
        if k < corp.typo_wins.len() && orig_idx < corp.clean_wins.len() {
            let (nt, bt, _, _) = eval_win(&corp.typo_wins[k]);
            let (nc, bc, _, _) = eval_win(&corp.clean_wins[orig_idx]);
            n_ty += nt;
            b_ty += bt;
            n_ty_clean += nc;
            b_ty_clean += bc;
        }
    }

    let (_, r1_bin, _) = tr.eval_logits_and_routes(&corp.bin_noise_probe);
    let bin_len = corp.bin_noise_probe.len() - 16;
    let f1_bin = r1_bin.fired_mask[16..]
        .iter()
        .filter(|&&f| f)
        .count()
        .max(1);
    let c1_bin_noise = (bin_len as f32) / (f1_bin as f32);

    let (_, r1_b64, _) = tr.eval_logits_and_routes(&corp.b64_noise_probe);
    let b64_len = corp.b64_noise_probe.len() - 16;
    let f1_b64 = r1_b64.fired_mask[16..]
        .iter()
        .filter(|&&f| f)
        .count()
        .max(1);
    let c1_b64_noise = (b64_len as f32) / (f1_b64 as f32);

    let b_tot = (b_en + b_ja + b_cd).max(1);
    let bpb_all = (n_en + n_ja + n_cd) / (b_tot as f64 * LN2);
    let bpb_typo = n_ty / (b_ty.max(1) as f64 * LN2);
    let bpb_sub_clean = n_ty_clean / (b_ty_clean.max(1) as f64 * LN2);

    FullEvalMetrics {
        bpb_all,
        bpb_en: n_en / (b_en.max(1) as f64 * LN2),
        bpb_ja: n_ja / (b_ja.max(1) as f64 * LN2),
        bpb_code: n_cd / (b_cd.max(1) as f64 * LN2),
        bpb_typo,
        delta_typo: bpb_typo - bpb_sub_clean,
        c1_en: (b_en as f32) / (f1_en.max(1) as f32),
        c1_ja: (b_ja as f32) / (f1_ja.max(1) as f32),
        c1_code: (b_cd as f32) / (f1_cd.max(1) as f32),
        c2_all: (b_tot as f32) / (f2_tot.max(1) as f32),
        ja_fractures,
        c1_bin_noise,
        c1_b64_noise,
        noise_trunk_call_pct: 100.0 * ((f1_bin + f1_b64) as f32) / ((bin_len + b64_len) as f32),
    }
}

pub(crate) fn eval_bpe_full(tr: &BpeBaselineTrainer, corp: &MultilingualCorpus) -> FullEvalMetrics {
    let (mut n_en, mut b_en, mut n_ja, mut b_ja, mut n_cd, mut b_cd) =
        (0.0, 0usize, 0.0, 0usize, 0.0, 0usize);
    for w in &corp.clean_wins {
        let nats = tr.eval_window_nll_nats(&w.bpe_tokens);
        let pred_b = w.text.len().saturating_sub(w.first_tok_bytes).max(1);
        match w.domain {
            DomainTag::En => {
                n_en += nats;
                b_en += pred_b;
            }
            DomainTag::Ja => {
                n_ja += nats;
                b_ja += pred_b;
            }
            DomainTag::Code => {
                n_cd += nats;
                b_cd += pred_b;
            }
        }
    }
    let (mut n_ty, mut b_ty, mut n_ty_clean, mut b_ty_clean) = (0.0, 0usize, 0.0, 0usize);
    for (k, &orig_idx) in [0usize, 1, 8, 9, 14, 15].iter().enumerate() {
        if k < corp.typo_wins.len() && orig_idx < corp.clean_wins.len() {
            let tw = &corp.typo_wins[k];
            let cw = &corp.clean_wins[orig_idx];
            n_ty += tr.eval_window_nll_nats(&tw.bpe_tokens);
            b_ty += tw.text.len().saturating_sub(tw.first_tok_bytes).max(1);
            n_ty_clean += tr.eval_window_nll_nats(&cw.bpe_tokens);
            b_ty_clean += cw.text.len().saturating_sub(cw.first_tok_bytes).max(1);
        }
    }
    let b64_str: String = corp
        .b64_noise_probe
        .iter()
        .map(|&b| (b as u8) as char)
        .collect();
    let b64_toks = corp.tok.encode(&b64_str);
    let c1_b64 = (corp.b64_noise_probe.len() as f32) / (b64_toks.len().max(1) as f32);

    let bpb_all = (n_en + n_ja + n_cd) / ((b_en + b_ja + b_cd).max(1) as f64 * LN2);
    let bpb_typo = n_ty / (b_ty.max(1) as f64 * LN2);
    let bpb_sub_clean = n_ty_clean / (b_ty_clean.max(1) as f64 * LN2);

    FullEvalMetrics {
        bpb_all,
        bpb_en: n_en / (b_en.max(1) as f64 * LN2),
        bpb_ja: n_ja / (b_ja.max(1) as f64 * LN2),
        bpb_code: n_cd / (b_cd.max(1) as f64 * LN2),
        bpb_typo,
        delta_typo: bpb_typo - bpb_sub_clean,
        c1_en: corp.en_bpt as f32,
        c1_ja: corp.ja_bpt as f32,
        c1_code: corp.cd_bpt as f32,
        c2_all: corp.mean_bpt as f32,
        ja_fractures: 0,
        c1_bin_noise: 1.0,
        c1_b64_noise: c1_b64,
        noise_trunk_call_pct: 100.0 / c1_b64.max(1.0),
    }
}
