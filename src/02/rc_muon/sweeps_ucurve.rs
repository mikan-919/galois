#[allow(unused_imports)]
use super::*;

// =============================================================================
// 3. Audit Suites: LR Sweeps, Factorized Ablations, Batched MoE Timing & Multi-Seed
// =============================================================================

#[derive(Clone, Copy)]
pub(crate) enum DynRule {
    Static(f32),
    SqrtDtau,
    LinearDtau,
}

pub(crate) struct SpecConfig {
    pub(crate) label: &'static str,
    pub(crate) opt: OptKind,
    pub(crate) rule: DynRule,
}

pub(crate) const AUDIT_CONFIGS: &[SpecConfig] = &[
    // Baselines: Global Static LR Sweep + Dynamic Token-Heuristic Rules on Step-Indexed NorMuon
    SpecConfig {
        label: "NorMuon Static 1.0x LR                 ",
        opt: OptKind::NorMuon,
        rule: DynRule::Static(1.0),
    },
    SpecConfig {
        label: "NorMuon Static 1.5x LR                 ",
        opt: OptKind::NorMuon,
        rule: DynRule::Static(1.5),
    },
    SpecConfig {
        label: "NorMuon Static 2.0x LR                 ",
        opt: OptKind::NorMuon,
        rule: DynRule::Static(2.0),
    },
    SpecConfig {
        label: "NorMuon Static 2.5x LR                 ",
        opt: OptKind::NorMuon,
        rule: DynRule::Static(2.5),
    },
    SpecConfig {
        label: "NorMuon Static 3.0x LR                 ",
        opt: OptKind::NorMuon,
        rule: DynRule::Static(3.0),
    },
    SpecConfig {
        label: "NorMuon Static 4.0x LR                 ",
        opt: OptKind::NorMuon,
        rule: DynRule::Static(4.0),
    },
    SpecConfig {
        label: "NorMuon Dynamic Sqrt(dtau) LR          ",
        opt: OptKind::NorMuon,
        rule: DynRule::SqrtDtau,
    },
    SpecConfig {
        label: "NorMuon Dynamic Linear(dtau) LR        ",
        opt: OptKind::NorMuon,
        rule: DynRule::LinearDtau,
    },
    // Factorized RC-Muon Ablation Ladder (all at base 1.0x LR, zero retuning!)
    SpecConfig {
        label: "Abl 1: Data-Clock Only (mult=1.0)      ",
        opt: OptKind::RcMuon(1),
        rule: DynRule::Static(1.0),
    },
    SpecConfig {
        label: "Abl 2: Data-Clock + Sqrt (dtau^0.50)   ",
        opt: OptKind::RcMuon(2),
        rule: DynRule::Static(1.0),
    },
    SpecConfig {
        label: "Abl 3: Data-Clock + Fixed (dtau^0.74)  ",
        opt: OptKind::RcMuon(3),
        rule: DynRule::Static(1.0),
    },
    SpecConfig {
        label: "Abl 4: Data-Clock + SNR (No AlignGate) ",
        opt: OptKind::RcMuon(4),
        rule: DynRule::Static(1.0),
    },
    SpecConfig {
        label: "Orig : Full RC-Muon (+NS5 AlignGate)   ",
        opt: OptKind::RcMuon(0),
        rule: DynRule::Static(1.0),
    },
    // Constant-Slimmed Analytic Formulations (Exact bit-for-bit dtau=1 NorMuon degeneracy!)
    SpecConfig {
        label: "Slim-0: 0-Const Analytic [0.50..1.00]  ",
        opt: OptKind::RcMuon(5),
        rule: DynRule::Static(1.0),
    },
    SpecConfig {
        label: "Slim-1: 1-Const Analytic [0.75..1.00]  ",
        opt: OptKind::RcMuon(6),
        rule: DynRule::Static(1.0),
    },
];

pub(crate) fn eval_rule_lr(base_cos_lr: f32, dtau: f32, rule: DynRule) -> f32 {
    match rule {
        DynRule::Static(m) => base_cos_lr * m,
        DynRule::SqrtDtau => base_cos_lr * dtau.clamp(0.10, 16.0).sqrt(),
        DynRule::LinearDtau => base_cos_lr * dtau.clamp(0.10, 16.0),
    }
}

pub(crate) fn run_dense_sweep(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let (dim, heads, layers, ffn_d) = (384usize, 6usize, 6usize, 1024usize);
    let (tile_b, seq_len) = (32usize, 256usize);
    let tile_bytes = tile_b * seq_len; // 8,192 B
    let total_tiles = 400usize; // 3.28 MB exact shared stream
    let total_bytes = total_tiles * tile_bytes;
    let base_lr = 4.5e-4f32;
    let wd = 0.05f32;
    let eval_win = 64usize; // 64 * 256 = 16,384 B per domain (49,152 B total held-out eval)

    let mut rng_stream = Rng::new(20261214);
    let mut stream_x = Vec::with_capacity(total_bytes);
    let mut stream_y = Vec::with_capacity(total_bytes);
    for _ in 0..total_tiles {
        let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_stream);
        stream_x.extend_from_slice(&tx);
        stream_y.extend_from_slice(&ty);
    }

    println!("==========================================================================================");
    println!(
        "  SUITE 1 AUDIT: 6L DENSE ROPE (10.82M) | ISO-DATA 3.28 MB | EVAL 49.2 KB (64 win/dom)"
    );
    println!("==========================================================================================");

    // First: Check Exact Degeneracy at Fixed 1-Tile (dtau = 1.0)
    println!(
        "\n  --- [Suite 1A] Fixed 1-Tile Degeneracy Check (8 KB/step, 400 steps, dtau == 1.0) ---"
    );
    for &(label, opt) in &[
        ("NorMuon Static 1.0x LR                 ", OptKind::NorMuon),
        (
            "Orig : Full RC-Muon (+NS5 AlignGate)   ",
            OptKind::RcMuon(0),
        ),
        (
            "Abl 4: Data-Clock + SNR (No AlignGate) ",
            OptKind::RcMuon(4),
        ),
        (
            "Slim-0: 0-Const Analytic [0.50..1.00]  ",
            OptKind::RcMuon(5),
        ),
        (
            "Slim-1: 1-Const Analytic [0.75..1.00]  ",
            OptKind::RcMuon(6),
        ),
    ] {
        backend::clear_pool();
        let mut model = DenseTransformer::new(dim, heads, layers, ffn_d, 20261214);
        backend::sync();
        let t0 = Instant::now();
        let mut last_tm = (1.0f32, 0.0f32, 0.0f32);
        for st in 0..total_tiles {
            let byte_off = st * tile_bytes;
            let frac = (byte_off as f32) / (total_bytes as f32);
            let cos_lr = if frac < 0.08 {
                base_lr * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let read_t = st + 1 == total_tiles;
            let (_, tm) = model.train_step_full(
                &stream_x[byte_off..byte_off + tile_bytes],
                &stream_y[byte_off..byte_off + tile_bytes],
                tile_b,
                seq_len,
                cos_lr,
                wd,
                opt,
                1.0,
                read_t,
            );
            if read_t {
                last_tm = tm;
            }
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let en = model.eval_bpb(en_val, 256, eval_win);
        let ja = model.eval_bpb(ja_va, 256, eval_win);
        let cd = model.eval_bpb(cd_va, 256, eval_win);
        println!(
            "  {} | {:4.1}s | All={:.4} (EN={:.4} JA={:.4} Code={:.4}) [mult=x{:.4}]",
            label,
            secs,
            (en + ja + cd) / 3.0,
            en,
            ja,
            cd,
            last_tm.0
        );
        let _ = io::stdout().flush();
    }

    // Suite 1B (4-Tile Packed) & Suite 1C (Dynamic Multi-Rate [1t, 4t, 2t, 3t])
    let regimes: [(&str, &[usize]); 2] = [
        (
            "[Suite 1B] 4-Tile Packed (32 KB/step, 100 steps, dtau = 4.0)",
            &[4usize],
        ),
        (
            "[Suite 1C] Dynamic Multi-Rate ([1t, 4t, 2t, 3t] = 8..32 KB/step, 160 steps)",
            &[1usize, 4, 2, 3],
        ),
    ];

    for (title, sched) in regimes {
        println!("\n  --- {} ---", title);
        let mut step_tiles = Vec::new();
        let mut acc = 0usize;
        let mut si = 0usize;
        while acc < total_tiles {
            let nt = sched[si % sched.len()].min(total_tiles - acc);
            step_tiles.push(nt);
            acc += nt;
            si += 1;
        }
        let n_steps = step_tiles.len();

        for cfg in AUDIT_CONFIGS {
            // On constant dtau=4.0, SqrtDtau == Static 2.0x and LinearDtau == Static 4.0x, skip exact duplicates
            if sched.len() == 1 && matches!(cfg.rule, DynRule::SqrtDtau | DynRule::LinearDtau) {
                continue;
            }
            backend::clear_pool();
            let mut model = DenseTransformer::new(dim, heads, layers, ffn_d, 20261214);
            backend::sync();
            let t0 = Instant::now();
            let mut byte_off = 0usize;
            let mut last_tm = (1.0f32, 0.0f32, 0.0f32);
            for (st, &nt) in step_tiles.iter().enumerate() {
                let sb = nt * tile_bytes;
                let frac = (byte_off as f32) / (total_bytes as f32);
                let cos_lr = if frac < 0.08 {
                    base_lr * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let dtau = nt as f32;
                let eff_lr = eval_rule_lr(cos_lr, dtau, cfg.rule);
                let read_t =
                    matches!(cfg.opt, OptKind::RcMuon(_)) && (st + 1 == n_steps || nt == 4);
                let (_, tm) = model.train_step_full(
                    &stream_x[byte_off..byte_off + sb],
                    &stream_y[byte_off..byte_off + sb],
                    nt * tile_b,
                    seq_len,
                    eff_lr,
                    wd,
                    cfg.opt,
                    dtau,
                    read_t,
                );
                if read_t && nt == 4 {
                    last_tm = tm;
                }
                byte_off += sb;
            }
            backend::sync();
            let secs = t0.elapsed().as_secs_f64();
            let en = model.eval_bpb(en_val, 256, eval_win);
            let ja = model.eval_bpb(ja_va, 256, eval_win);
            let cd = model.eval_bpb(cd_va, 256, eval_win);
            let note = if matches!(cfg.opt, OptKind::RcMuon(_)) {
                format!(" [4t-mult=x{:.2} snr={:.2}]", last_tm.0, last_tm.1)
            } else {
                String::new()
            };
            println!(
                "  {} | {:4.1}s | All={:.4} (EN={:.4} JA={:.4} Code={:.4}){}",
                cfg.label,
                secs,
                (en + ja + cd) / 3.0,
                en,
                ja,
                cd,
                note
            );
            let _ = io::stdout().flush();
        }
    }
}

pub(crate) fn run_sft_sweep(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let (dim, heads, layers, ffn_d) = (384usize, 6usize, 6usize, 1024usize);
    let (tile_b, seq_len) = (32usize, 256usize);
    let m_ref_sft = 4096.0f32;
    let eval_win = 64usize; // 64 windows/domain

    println!("\n==========================================================================================");
    println!("  SUITE 2 AUDIT: CONVERGED-BASE PROMPT-MASKED SFT / CoT (33.5x M_act SWING, 400-STEP BASE)");
    println!("==========================================================================================");

    // Pretrain base model for 400 steps (3.28 MB) so SFT starts from a genuinely trained base (~2.11 BPB), not step 80!
    let mut base_model = DenseTransformer::new(dim, heads, layers, ffn_d, 20261214);
    let mut rng_warm = Rng::new(11111);
    for st in 0..400 {
        let frac = st as f32 / 400.0;
        let lr = if frac < 0.08 {
            4.5e-4 * (frac / 0.08).max(0.1)
        } else {
            let p = (frac - 0.08) / 0.92;
            4.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
        };
        let (x, y) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_warm);
        let _ = base_model.train_step_full(
            &x,
            &y,
            tile_b,
            seq_len,
            lr,
            0.05,
            OptKind::NorMuon,
            1.0,
            false,
        );
    }
    let init_en = base_model.eval_response_bpb(en_val, 256, 96, eval_win);
    let init_ja = base_model.eval_response_bpb(ja_va, 256, 96, eval_win);
    let init_cd = base_model.eval_response_bpb(cd_va, 256, 96, eval_win);
    println!(
        "  [Converged Base @ step 400 (3.28 MB)] Response Val BPB: All={:.4} (EN={:.4} JA={:.4} Code={:.4})",
        (init_en + init_ja + init_cd) / 3.0, init_en, init_ja, init_cd
    );

    struct SftBatch {
        x: Vec<usize>,
        y: Vec<usize>,
        act: Vec<usize>,
        batch: usize,
    }
    let sft_steps = 160usize;
    let mut sft_stream = Vec::with_capacity(sft_steps);
    let mut rng_sft = Rng::new(7772026);
    let mut tot_active_bytes = 0usize;
    let specs: [(usize, usize); 4] = [
        (1, 230), // 832 active B (dtau = 0.203)
        (4, 38),  // 27,904 active B (dtau = 6.813)
        (1, 225), // 992 active B (dtau = 0.242)
        (2, 89),  // 10,688 active B (dtau = 2.609)
    ];
    for st in 0..sft_steps {
        let (nt, prompt_toks) = specs[st % 4];
        let b_sz = nt * tile_b;
        let mut x = Vec::with_capacity(b_sz * seq_len);
        let mut y = Vec::with_capacity(b_sz * seq_len);
        let mut act = Vec::new();
        for b in 0..b_sz {
            let pick = (rng_sft.next_u64() % 100) as usize;
            let dom = if pick < 34 {
                0
            } else if pick < 67 {
                1
            } else {
                2
            };
            let data = corpora[dom];
            let start = (rng_sft.next_u64() as usize) % (data.len() - seq_len - 2);
            for i in 0..seq_len {
                x.push(data[start + i] as usize);
                y.push(data[start + i + 1] as usize);
                if i >= prompt_toks {
                    act.push(b * seq_len + i);
                }
            }
        }
        tot_active_bytes += act.len();
        sft_stream.push(SftBatch {
            x,
            y,
            act,
            batch: b_sz,
        });
    }

    // Post-training base LR on converged checkpoint (2.5e-4, standard post-training scale)
    let sft_lr = 2.5e-4f32;
    for cfg in AUDIT_CONFIGS {
        backend::clear_pool();
        let mut m = base_model.clone_weights();
        backend::sync();
        let t0 = Instant::now();
        let mut seen_act = 0usize;
        let mut last_tm = (1.0f32, 0.0f32, 0.0f32);
        for sb in &sft_stream {
            let frac = (seen_act as f32) / (tot_active_bytes as f32);
            let cos_lr = if frac < 0.06 {
                sft_lr * (frac / 0.06).max(0.15)
            } else {
                let p = (frac - 0.06) / 0.94;
                sft_lr * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let dtau = (sb.act.len() as f32) / m_ref_sft;
            let eff_lr = eval_rule_lr(cos_lr, dtau, cfg.rule);
            let read_t = matches!(cfg.opt, OptKind::RcMuon(_)) && sb.batch == 4 * tile_b;
            let (_, tm) = m.train_step_masked(
                &sb.x, &sb.y, &sb.act, sb.batch, seq_len, eff_lr, 0.05, cfg.opt, dtau, read_t,
            );
            if read_t {
                last_tm = tm;
            }
            seen_act += sb.act.len();
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let en = m.eval_response_bpb(en_val, 256, 96, eval_win);
        let ja = m.eval_response_bpb(ja_va, 256, 96, eval_win);
        let cd = m.eval_response_bpb(cd_va, 256, 96, eval_win);
        let note = if matches!(cfg.opt, OptKind::RcMuon(_)) {
            format!(" [CoT-4t mult=x{:.2}]", last_tm.0)
        } else {
            String::new()
        };
        println!(
            "  {} | {:4.1}s | All={:.4} (EN={:.4} JA={:.4} Code={:.4}){}",
            cfg.label,
            secs,
            (en + ja + cd) / 3.0,
            en,
            ja,
            cd,
            note
        );
        let _ = io::stdout().flush();
    }
}

pub(crate) fn run_moe_sweep(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let (tile_b, seq_len) = (32usize, 256usize);
    let moe_tiles = 300usize; // 2.46 MB
    let eval_win = 64usize;
    let mut rng_moe = Rng::new(2026888);

    struct MoeBatch {
        x: Vec<usize>,
        y: Vec<usize>,
        batch: usize,
        nt: usize,
        burst_dom: usize,
    }
    let mut moe_stream = Vec::with_capacity(150);
    let cyc_tiles = [1usize, 3, 2];
    for step_i in 0..150 {
        let nt = cyc_tiles[step_i % 3];
        let b_sz = nt * tile_b;
        let mut x = Vec::with_capacity(b_sz * seq_len);
        let mut y = Vec::with_capacity(b_sz * seq_len);
        // Decouple domain burst cycle (6-step period: 2 EN, 2 JA, 2 Code) from tile-count cycle [1t, 3t, 2t]!
        // Wait: first test the exact original [step_i % 3] stream so numbers compare 1-to-1 with Table 3!
        let burst_dom = step_i % 3;
        for _ in 0..b_sz {
            let pick = (rng_moe.next_u64() % 100) as usize;
            let dom = if pick < 75 {
                burst_dom
            } else {
                (rng_moe.next_u64() % 3) as usize
            };
            let data = corpora[dom];
            let start = (rng_moe.next_u64() as usize) % (data.len() - seq_len - 2);
            for i in 0..seq_len {
                x.push(data[start + i] as usize);
                y.push(data[start + i + 1] as usize);
            }
        }
        moe_stream.push(MoeBatch {
            x,
            y,
            batch: b_sz,
            nt,
            burst_dom,
        });
    }
    let moe_total_bytes = moe_tiles * tile_b * seq_len;
    let moe_base_lr = 4.5e-4f32;
    let ref_attn = (tile_b * seq_len) as f32;
    let ref_exp = ref_attn / 4.0;

    println!("\n==========================================================================================");
    println!(
        "  SUITE 3 AUDIT: BATCHED SPARSE MoE (1 Shared + 8 Routed Top-1) | TIMING & FULL LR SWEEP"
    );
    println!("==========================================================================================");

    for cfg in AUDIT_CONFIGS {
        backend::clear_pool();
        let mut model = SparseMoeTransformer::new(256, 4, 4, 384, 20261214);
        let n_params = model.param_count();
        backend::sync();
        let t0 = Instant::now();
        let mut seen_b = 0usize;
        let mut obs_min_dt = f32::INFINITY;
        let mut obs_max_dt = 0.0f32;
        let mut code_after_code_burst = 0.0f32;
        let mut code_after_prose_burst = 0.0f32;

        for (si, mb) in moe_stream.iter().enumerate() {
            let frac = (seen_b as f32) / (moe_total_bytes as f32);
            let cos_lr = if frac < 0.08 {
                moe_base_lr * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                moe_base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let eff_lr = eval_rule_lr(cos_lr, mb.nt as f32, cfg.rule);
            let (_, mn_d, mx_d) = model.train_step(
                &mb.x, &mb.y, mb.batch, seq_len, eff_lr, 0.05, cfg.opt, ref_attn, ref_exp,
            );
            obs_min_dt = obs_min_dt.min(mn_d);
            obs_max_dt = obs_max_dt.max(mx_d);
            seen_b += mb.batch * seq_len;
            let _ = mb.burst_dom;
            // Measure Code BPB right after step 146 (Code burst, 146 % 3 == 2) vs step 148 (EN+JA off-domain steps 147, 148)
            if si == 146 {
                code_after_code_burst = model.eval_bpb(cd_va, 256, 16);
            } else if si == 148 {
                code_after_prose_burst = model.eval_bpb(cd_va, 256, 16);
            }
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let en = model.eval_bpb(en_val, 256, eval_win);
        let ja = model.eval_bpb(ja_va, 256, eval_win);
        let cd = model.eval_bpb(cd_va, 256, eval_win);
        let all = (en + ja + cd) / 3.0;
        let drift = code_after_prose_burst - code_after_code_burst;
        let dt_note = if matches!(cfg.opt, OptKind::RcMuon(_)) {
            format!(" [dt_e={:.2}..{:.1}]", obs_min_dt, obs_max_dt)
        } else {
            String::new()
        };
        println!(
            "  {} | {:.2}M | {:4.1}s | All={:.4} (EN={:.4} JA={:.4} Code={:.4}) | OffBurstDrift={:+.4}{}",
            cfg.label, n_params as f64 / 1e6, secs, all, en, ja, cd, drift, dt_note
        );
        let _ = io::stdout().flush();
    }
}

pub(crate) fn run_multiseed_rigor(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let seeds = [20261214u64, 20261215, 20261216];
    let eval_win = 64usize;
    let (tile_b, seq_len) = (32usize, 256usize);
    let tile_bytes = tile_b * seq_len;

    println!("\n==========================================================================================");
    println!("  3-SEED STATISTICAL RIGOR SUITE (seeds = 20261214..20261216, Eval = 64 win/dom = 49.2 KB)");
    println!("==========================================================================================");

    let contenders: &[(&str, OptKind, DynRule)] = &[
        (
            "NorMuon Static 1.0x LR       ",
            OptKind::NorMuon,
            DynRule::Static(1.0),
        ),
        (
            "NorMuon Static 2.0x LR       ",
            OptKind::NorMuon,
            DynRule::Static(2.0),
        ),
        (
            "NorMuon Static 3.0x LR       ",
            OptKind::NorMuon,
            DynRule::Static(3.0),
        ),
        (
            "NorMuon Dynamic Sqrt(dtau)   ",
            OptKind::NorMuon,
            DynRule::SqrtDtau,
        ),
        (
            "NorMuon Dynamic Linear(dtau) ",
            OptKind::NorMuon,
            DynRule::LinearDtau,
        ),
        (
            "Slim-0 RC-Muon (0-Constant)  ",
            OptKind::RcMuon(5),
            DynRule::Static(1.0),
        ),
        (
            "Slim-1 RC-Muon (1-Constant)  ",
            OptKind::RcMuon(6),
            DynRule::Static(1.0),
        ),
        (
            "Orig   RC-Muon (Full)        ",
            OptKind::RcMuon(0),
            DynRule::Static(1.0),
        ),
    ];

    // 1. Multi-Rate Dense [1t, 4t, 2t, 3t] across 3 seeds
    println!("\n  --- [3-Seed Suite 1C] Dense 10.82M Dynamic Multi-Rate [1t, 4t, 2t, 3t] ---");
    for &(label, opt, rule) in contenders {
        let mut all_v = Vec::new();
        for &sd in &seeds {
            let mut rng_s = Rng::new(sd);
            let mut sx = Vec::with_capacity(400 * tile_bytes);
            let mut sy = Vec::with_capacity(400 * tile_bytes);
            for _ in 0..400 {
                let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_s);
                sx.extend_from_slice(&tx);
                sy.extend_from_slice(&ty);
            }
            backend::clear_pool();
            let mut m = DenseTransformer::new(384, 6, 6, 1024, sd);
            let sched = [1usize, 4, 2, 3];
            let mut off_t = 0usize;
            let mut si = 0usize;
            while off_t < 400 {
                let nt = sched[si % 4].min(400 - off_t);
                let bo = off_t * tile_bytes;
                let sb = nt * tile_bytes;
                let frac = (off_t as f32) / 400.0;
                let cos_lr = if frac < 0.08 {
                    4.5e-4 * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    4.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let eff_lr = eval_rule_lr(cos_lr, nt as f32, rule);
                let _ = m.train_step_full(
                    &sx[bo..bo + sb],
                    &sy[bo..bo + sb],
                    nt * tile_b,
                    seq_len,
                    eff_lr,
                    0.05,
                    opt,
                    nt as f32,
                    false,
                );
                off_t += nt;
                si += 1;
            }
            let en = m.eval_bpb(en_val, 256, eval_win);
            let ja = m.eval_bpb(ja_va, 256, eval_win);
            let cd = m.eval_bpb(cd_va, 256, eval_win);
            all_v.push((en + ja + cd) / 3.0);
        }
        let (mu, sd) = mean_std(&all_v);
        println!(
            "  {} | Mean BPB = {:.4} +/- {:.4}  (runs: {:.4}, {:.4}, {:.4})",
            label, mu, sd, all_v[0], all_v[1], all_v[2]
        );
        let _ = io::stdout().flush();
    }

    // 2. Batched Sparse MoE across 3 seeds
    println!("\n  --- [3-Seed Suite 3] Shared + 8-Routed Sparse MoE Domain-Burst ---");
    for &(label, opt, rule) in contenders {
        let mut all_v = Vec::new();
        let mut cd_v = Vec::new();
        for &sd in &seeds {
            let mut rng_m = Rng::new(sd ^ 0x9E3779B9);
            backend::clear_pool();
            let mut model = SparseMoeTransformer::new(256, 4, 4, 384, sd);
            let cyc = [1usize, 3, 2];
            let tot_b = 300 * tile_bytes;
            let mut seen_b = 0usize;
            for step_i in 0..150 {
                let nt = cyc[step_i % 3];
                let b_sz = nt * tile_b;
                let mut x = Vec::with_capacity(b_sz * seq_len);
                let mut y = Vec::with_capacity(b_sz * seq_len);
                let burst_dom = step_i % 3;
                for _ in 0..b_sz {
                    let pick = (rng_m.next_u64() % 100) as usize;
                    let dom = if pick < 75 {
                        burst_dom
                    } else {
                        (rng_m.next_u64() % 3) as usize
                    };
                    let data = corpora[dom];
                    let start = (rng_m.next_u64() as usize) % (data.len() - seq_len - 2);
                    for i in 0..seq_len {
                        x.push(data[start + i] as usize);
                        y.push(data[start + i + 1] as usize);
                    }
                }
                let frac = (seen_b as f32) / (tot_b as f32);
                let cos_lr = if frac < 0.08 {
                    4.5e-4 * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    4.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let eff_lr = eval_rule_lr(cos_lr, nt as f32, rule);
                let _ = model.train_step(
                    &x,
                    &y,
                    b_sz,
                    seq_len,
                    eff_lr,
                    0.05,
                    opt,
                    tile_bytes as f32,
                    (tile_bytes as f32) / 4.0,
                );
                seen_b += b_sz * seq_len;
            }
            let en = model.eval_bpb(en_val, 256, eval_win);
            let ja = model.eval_bpb(ja_va, 256, eval_win);
            let cd = model.eval_bpb(cd_va, 256, eval_win);
            all_v.push((en + ja + cd) / 3.0);
            cd_v.push(cd);
        }
        let (mu, sd) = mean_std(&all_v);
        let (cmu, csd) = mean_std(&cd_v);
        println!(
            "  {} | All = {:.4} +/- {:.4} | Code = {:.4} +/- {:.4}",
            label, mu, sd, cmu, csd
        );
        let _ = io::stdout().flush();
    }
}

pub(crate) fn run_calibrated_ucurve_and_sft3seed(
    corpora: &[&[u8]; 3],
    en_val: &[u8],
    ja_va: &[u8],
    cd_va: &[u8],
) {
    let eval_win = 64usize;
    let (tile_b, seq_len) = (32usize, 256usize);
    let tile_bytes = tile_b * seq_len;

    // =========================================================================
    // PART A: 3-Seed Converged-Base SFT / CoT (seeds = 20261214..20261216)
    // =========================================================================
    println!("\n==========================================================================================");
    println!(
        "  CALIBRATED AUDIT PART A: 3-SEED CONVERGED-BASE SFT / CoT (400-step Base, 33.5x M_act)"
    );
    println!("==========================================================================================");
    let seeds = [20261214u64, 20261215, 20261216];
    let sft_contenders: &[(&str, OptKind, DynRule)] = &[
        (
            "NorMuon Static 1.0x (Oracle Static)",
            OptKind::NorMuon,
            DynRule::Static(1.0),
        ),
        (
            "NorMuon Static 1.5x                ",
            OptKind::NorMuon,
            DynRule::Static(1.5),
        ),
        (
            "NorMuon Dynamic Sqrt(dtau)         ",
            OptKind::NorMuon,
            DynRule::SqrtDtau,
        ),
        (
            "NorMuon Dynamic Linear(dtau)       ",
            OptKind::NorMuon,
            DynRule::LinearDtau,
        ),
        (
            "Abl 1: Data-Clock Only (0-Const)   ",
            OptKind::RcMuon(1),
            DynRule::Static(1.0),
        ),
        (
            "Slim-0: 0-Const Analytic [0.5..1.0]",
            OptKind::RcMuon(5),
            DynRule::Static(1.0),
        ),
        (
            "Slim-1: 1-Const Analytic [0.75..1] ",
            OptKind::RcMuon(6),
            DynRule::Static(1.0),
        ),
    ];
    let mut sft_scores: Vec<Vec<f32>> = vec![Vec::new(); sft_contenders.len()];
    let mut base_bpb_seeds = Vec::new();
    let specs: [(usize, usize); 4] = [(1, 230), (4, 38), (1, 225), (2, 89)];

    for &sd in &seeds {
        backend::clear_pool();
        let mut base_m = DenseTransformer::new(384, 6, 6, 1024, sd);
        let mut rng_w = Rng::new(sd ^ 0x11111);
        for st in 0..400 {
            let frac = st as f32 / 400.0;
            let lr = if frac < 0.08 {
                4.5e-4 * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                4.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (x, y) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_w);
            let _ = base_m.train_step_full(
                &x,
                &y,
                tile_b,
                seq_len,
                lr,
                0.05,
                OptKind::NorMuon,
                1.0,
                false,
            );
        }
        let b_all = (base_m.eval_response_bpb(en_val, 256, 96, eval_win)
            + base_m.eval_response_bpb(ja_va, 256, 96, eval_win)
            + base_m.eval_response_bpb(cd_va, 256, 96, eval_win))
            / 3.0;
        base_bpb_seeds.push(b_all);

        struct SftB {
            x: Vec<usize>,
            y: Vec<usize>,
            act: Vec<usize>,
            batch: usize,
        }
        let mut stream = Vec::with_capacity(160);
        let mut rng_s = Rng::new(sd ^ 0x7772026);
        let mut tot_act = 0usize;
        for st in 0..160 {
            let (nt, ptoks) = specs[st % 4];
            let b_sz = nt * tile_b;
            let mut x = Vec::with_capacity(b_sz * seq_len);
            let mut y = Vec::with_capacity(b_sz * seq_len);
            let mut act = Vec::new();
            for b in 0..b_sz {
                let pick = (rng_s.next_u64() % 100) as usize;
                let dom = if pick < 34 {
                    0
                } else if pick < 67 {
                    1
                } else {
                    2
                };
                let data = corpora[dom];
                let start = (rng_s.next_u64() as usize) % (data.len() - seq_len - 2);
                for i in 0..seq_len {
                    x.push(data[start + i] as usize);
                    y.push(data[start + i + 1] as usize);
                    if i >= ptoks {
                        act.push(b * seq_len + i);
                    }
                }
            }
            tot_act += act.len();
            stream.push(SftB {
                x,
                y,
                act,
                batch: b_sz,
            });
        }

        for (ci, &(_, opt, rule)) in sft_contenders.iter().enumerate() {
            backend::clear_pool();
            let mut m = base_m.clone_weights();
            let mut seen = 0usize;
            for sb in &stream {
                let frac = seen as f32 / tot_act as f32;
                let cos_lr = if frac < 0.06 {
                    2.5e-4 * (frac / 0.06).max(0.15)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let dtau = sb.act.len() as f32 / 4096.0;
                let eff_lr = eval_rule_lr(cos_lr, dtau, rule);
                let _ = m.train_step_masked(
                    &sb.x, &sb.y, &sb.act, sb.batch, seq_len, eff_lr, 0.05, opt, dtau, false,
                );
                seen += sb.act.len();
            }
            let v = (m.eval_response_bpb(en_val, 256, 96, eval_win)
                + m.eval_response_bpb(ja_va, 256, 96, eval_win)
                + m.eval_response_bpb(cd_va, 256, 96, eval_win))
                / 3.0;
            sft_scores[ci].push(v);
        }
    }
    let (b_mu, b_sd) = mean_std(&base_bpb_seeds);
    println!(
        "  [Pretrained Base @ 400 steps]      | Mean Response BPB = {:.4} +/- {:.4}",
        b_mu, b_sd
    );
    for (ci, &(lbl, _, _)) in sft_contenders.iter().enumerate() {
        let (mu, sd) = mean_std(&sft_scores[ci]);
        println!(
            "  {}  | Mean Response BPB = {:.4} +/- {:.4}  (seeds: {:.4}, {:.4}, {:.4})",
            lbl, mu, sd, sft_scores[ci][0], sft_scores[ci][1], sft_scores[ci][2]
        );
        let _ = io::stdout().flush();
    }

    // =========================================================================
    // PART B: True 1-Tile U-Curve Calibration -> Multi-Rate & 4-Tile at eta*(1)
    // =========================================================================
    println!("\n==========================================================================================");
    println!(
        "  CALIBRATED AUDIT PART B: 1-TILE U-CURVE OPTIMUM eta*(1) -> PACKED & MULTI-RATE TRANSFER"
    );
    println!("==========================================================================================");
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;
    let mut rng_st = Rng::new(20261214);
    let mut sx = Vec::with_capacity(total_bytes);
    let mut sy = Vec::with_capacity(total_bytes);
    for _ in 0..total_tiles {
        let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_st);
        sx.extend_from_slice(&tx);
        sy.extend_from_slice(&ty);
    }

    let grid_1t = [1.0e-3f32, 2.0e-3, 3.0e-3, 4.5e-3, 6.5e-3, 9.0e-3];
    let mut best_1t_lr = grid_1t[0];
    let mut best_1t_bpb = f32::INFINITY;
    println!(
        "  --- Step B1: Finding NorMuon's True 1-Tile Optimal LR eta*(1) (400 steps, 3.28 MB) ---"
    );
    for &cand_lr in &grid_1t {
        backend::clear_pool();
        let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        for st in 0..total_tiles {
            let bo = st * tile_bytes;
            let frac = bo as f32 / total_bytes as f32;
            let cos_lr = if frac < 0.08 {
                cand_lr * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                cand_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let _ = m.train_step_full(
                &sx[bo..bo + tile_bytes],
                &sy[bo..bo + tile_bytes],
                tile_b,
                seq_len,
                cos_lr,
                0.05,
                OptKind::NorMuon,
                1.0,
                false,
            );
        }
        let en = m.eval_bpb(en_val, 256, eval_win);
        let ja = m.eval_bpb(ja_va, 256, eval_win);
        let cd = m.eval_bpb(cd_va, 256, eval_win);
        let all = (en + ja + cd) / 3.0;
        println!("  1-Tile NorMuon base_lr = {:.2e} | Val BPB All = {:.4} (EN={:.4} JA={:.4} Code={:.4})", cand_lr, all, en, ja, cd);
        let _ = io::stdout().flush();
        if all < best_1t_bpb {
            best_1t_bpb = all;
            best_1t_lr = cand_lr;
        }
    }
    println!(
        "  => Selected True 1-Tile Optimal Operating Point: eta*(1) = {:.2e} (1-Tile BPB = {:.4})",
        best_1t_lr, best_1t_bpb
    );

    let xfer_cells: &[(&str, OptKind, DynRule)] = &[
        (
            "NorMuon Static 0.75x eta*(1)       ",
            OptKind::NorMuon,
            DynRule::Static(0.75),
        ),
        (
            "NorMuon Static 1.00x eta*(1)       ",
            OptKind::NorMuon,
            DynRule::Static(1.00),
        ),
        (
            "NorMuon Static 1.50x eta*(1)       ",
            OptKind::NorMuon,
            DynRule::Static(1.50),
        ),
        (
            "NorMuon Static 2.00x eta*(1)       ",
            OptKind::NorMuon,
            DynRule::Static(2.00),
        ),
        (
            "NorMuon Static 3.00x eta*(1)       ",
            OptKind::NorMuon,
            DynRule::Static(3.00),
        ),
        (
            "NorMuon Dynamic Sqrt(dtau)*eta*(1) ",
            OptKind::NorMuon,
            DynRule::SqrtDtau,
        ),
        (
            "NorMuon Dynamic Lin(dtau)*eta*(1)  ",
            OptKind::NorMuon,
            DynRule::LinearDtau,
        ),
        (
            "Abl 1: Data-Clock Only @ eta*(1)   ",
            OptKind::RcMuon(1),
            DynRule::Static(1.00),
        ),
        (
            "Slim-0: 0-Const Analytic @ eta*(1) ",
            OptKind::RcMuon(5),
            DynRule::Static(1.00),
        ),
        (
            "Slim-1: 1-Const Analytic @ eta*(1) ",
            OptKind::RcMuon(6),
            DynRule::Static(1.00),
        ),
    ];

    for &(reg_lbl, sched) in &[
        (
            "Step B2: 4-Tile Packed (dtau=4.0) Anchored at True eta*(1)",
            &[4usize][..],
        ),
        (
            "Step B3: Dynamic Multi-Rate [1t,4t,2t,3t] Anchored at True eta*(1)",
            &[1usize, 4, 2, 3][..],
        ),
    ] {
        println!("\n  --- {} ---", reg_lbl);
        let mut step_tiles = Vec::new();
        let mut acc = 0usize;
        let mut si = 0usize;
        while acc < total_tiles {
            let nt = sched[si % sched.len()].min(total_tiles - acc);
            step_tiles.push(nt);
            acc += nt;
            si += 1;
        }
        for &(lbl, opt, rule) in xfer_cells {
            if sched.len() == 1 && matches!(rule, DynRule::SqrtDtau) {
                continue;
            }
            backend::clear_pool();
            let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
            let mut bo = 0usize;
            let mut last_tm = (1.0f32, 0.0f32, 0.0f32);
            for &nt in &step_tiles {
                let sb = nt * tile_bytes;
                let frac = bo as f32 / total_bytes as f32;
                let cos_lr = if frac < 0.08 {
                    best_1t_lr * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    best_1t_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let dtau = nt as f32;
                let eff_lr = eval_rule_lr(cos_lr, dtau, rule);
                let rd = matches!(opt, OptKind::RcMuon(_)) && nt == 4;
                let (_, tm) = m.train_step_full(
                    &sx[bo..bo + sb],
                    &sy[bo..bo + sb],
                    nt * tile_b,
                    seq_len,
                    eff_lr,
                    0.05,
                    opt,
                    dtau,
                    rd,
                );
                if rd {
                    last_tm = tm;
                }
                bo += sb;
            }
            let en = m.eval_bpb(en_val, 256, eval_win);
            let ja = m.eval_bpb(ja_va, 256, eval_win);
            let cd = m.eval_bpb(cd_va, 256, eval_win);
            let note = if matches!(opt, OptKind::RcMuon(_)) {
                format!(" [4t-mult=x{:.2} snr={:.2}]", last_tm.0, last_tm.1)
            } else {
                String::new()
            };
            println!(
                "  {} | All={:.4} (EN={:.4} JA={:.4} Code={:.4}){}",
                lbl,
                (en + ja + cd) / 3.0,
                en,
                ja,
                cd,
                note
            );
            let _ = io::stdout().flush();
        }
    }

    // =========================================================================
    // PART C: Converged Sparse MoE Continual Prose-Burst Specialist Retention
    // =========================================================================
    println!("\n==========================================================================================");
    println!("  CALIBRATED AUDIT PART C: CONVERGED SPARSE MoE CONTINUAL PROSE-BURST SPECIALIST RETENTION");
    println!("==========================================================================================");
    backend::clear_pool();
    let mut moe_base = SparseMoeTransformer::new(256, 4, 4, 384, 20261214);
    let mut rng_mb = Rng::new(5552026);
    for st in 0..300 {
        let frac = st as f32 / 300.0;
        let lr = if frac < 0.08 {
            3.0e-3 * (frac / 0.08).max(0.1)
        } else {
            let p = (frac - 0.08) / 0.92;
            3.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
        };
        let (x, y) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_mb);
        let _ = moe_base.train_step(
            &x,
            &y,
            tile_b,
            seq_len,
            lr,
            0.05,
            OptKind::NorMuon,
            tile_bytes as f32,
            (tile_bytes as f32) / 4.0,
        );
    }
    let b_en = moe_base.eval_bpb(en_val, 256, eval_win);
    let b_ja = moe_base.eval_bpb(ja_va, 256, eval_win);
    let b_cd = moe_base.eval_bpb(cd_va, 256, eval_win);
    println!(
        "  [Converged MoE Base @ 300 steps (lr=3e-3)] All={:.4} (EN={:.4} JA={:.4} Code={:.4})",
        (b_en + b_ja + b_cd) / 3.0,
        b_en,
        b_ja,
        b_cd
    );

    // Continual Prose-Burst Adaptation Stream: 60 steps cycling [1t, 3t, 2t] of 96% EN/JA + 4% trickle Code!
    struct ContB {
        x: Vec<usize>,
        y: Vec<usize>,
        batch: usize,
        nt: usize,
    }
    let mut cstream = Vec::with_capacity(60);
    let mut rng_cs = Rng::new(9992026);
    let cyc = [1usize, 3, 2];
    for si in 0..60 {
        let nt = cyc[si % 3];
        let b_sz = nt * tile_b;
        let mut x = Vec::with_capacity(b_sz * seq_len);
        let mut y = Vec::with_capacity(b_sz * seq_len);
        for _ in 0..b_sz {
            let pick = (rng_cs.next_u64() % 100) as usize;
            let dom = if pick < 48 {
                0
            } else if pick < 96 {
                1
            } else {
                2
            }; // 4% trickle Code!
            let data = corpora[dom];
            let start = (rng_cs.next_u64() as usize) % (data.len() - seq_len - 2);
            for i in 0..seq_len {
                x.push(data[start + i] as usize);
                y.push(data[start + i + 1] as usize);
            }
        }
        cstream.push(ContB {
            x,
            y,
            batch: b_sz,
            nt,
        });
    }

    let cont_lr = 1.2e-3f32;
    for &(lbl, opt, rule) in &[
        (
            "NorMuon Static 1.0x LR       ",
            OptKind::NorMuon,
            DynRule::Static(1.0),
        ),
        (
            "NorMuon Static 1.5x LR       ",
            OptKind::NorMuon,
            DynRule::Static(1.5),
        ),
        (
            "NorMuon Static 2.0x LR       ",
            OptKind::NorMuon,
            DynRule::Static(2.0),
        ),
        (
            "NorMuon Dynamic Sqrt(dtau)   ",
            OptKind::NorMuon,
            DynRule::SqrtDtau,
        ),
        (
            "Abl 1: Data-Clock Only       ",
            OptKind::RcMuon(1),
            DynRule::Static(1.0),
        ),
        (
            "Slim-0: 0-Const Analytic     ",
            OptKind::RcMuon(5),
            DynRule::Static(1.0),
        ),
        (
            "Slim-1: 1-Const Analytic     ",
            OptKind::RcMuon(6),
            DynRule::Static(1.0),
        ),
    ] {
        backend::clear_pool();
        let mut m = moe_base.clone_weights();
        for (si, cb) in cstream.iter().enumerate() {
            let frac = si as f32 / 60.0;
            let cos_lr = cont_lr * (0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
            let eff_lr = eval_rule_lr(cos_lr, cb.nt as f32, rule);
            let _ = m.train_step(
                &cb.x,
                &cb.y,
                cb.batch,
                seq_len,
                eff_lr,
                0.05,
                opt,
                tile_bytes as f32,
                (tile_bytes as f32) / 4.0,
            );
        }
        let en = m.eval_bpb(en_val, 256, eval_win);
        let ja = m.eval_bpb(ja_va, 256, eval_win);
        let cd = m.eval_bpb(cd_va, 256, eval_win);
        let all = (en + ja + cd) / 3.0;
        println!(
            "  {} | All={:.4} (EN={:.4} JA={:.4} Code={:.4}) | Code Forgetting dBPB={:+.4}",
            lbl,
            all,
            en,
            ja,
            cd,
            cd - b_cd
        );
        let _ = io::stdout().flush();
    }
}
