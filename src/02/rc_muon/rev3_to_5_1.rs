#[allow(unused_imports)]
use super::*;

pub(crate) fn run_rev3_audit(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let eval_win = 64usize;
    let (tile_b, seq_len) = (32usize, 256usize);
    let tile_bytes = tile_b * seq_len; // 8,192 B
    let seeds = [20261214u64, 20261215, 20261216];

    // =========================================================================
    // PART R1: 3-Seed Calibrated Suite 1 at eta*(1) = 2.00e-3 (incl. DC-Muon + Sqrt)
    // =========================================================================
    println!("\n==========================================================================================");
    println!(
        "  REV3 AUDIT R1: 3-SEED CALIBRATED SUITE 1 @ eta*(1) = 2.00e-3 (3.28 MB, 49.2 KB EVAL)"
    );
    println!("==========================================================================================");
    let eta_star = 2.00e-3f32;
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;

    // Pre-generate 3 shared byte streams (one per seed)
    let mut streams: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(3);
    for &sd in &seeds {
        let mut rng_st = Rng::new(sd);
        let mut sx = Vec::with_capacity(total_bytes);
        let mut sy = Vec::with_capacity(total_bytes);
        for _ in 0..total_tiles {
            let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_st);
            sx.extend_from_slice(&tx);
            sy.extend_from_slice(&ty);
        }
        streams.push((sx, sy));
    }

    // 1A: 1-Tile 3-Seed Degeneracy Check at eta*(1)
    println!("\n  --- [R1-A] 3-Seed Fixed 1-Tile (400 steps, dtau=1.0) @ eta*(1) = 2.00e-3 ---");
    for &(lbl, opt) in &[
        ("NorMuon Static 1.00x eta*(1)       ", OptKind::NorMuon),
        ("DC-Muon + Sqrt (0-Const, rc=8)     ", OptKind::RcMuon(8)),
        ("RC-Muon + SNR  (0-Const, rc=5)     ", OptKind::RcMuon(5)),
    ] {
        let mut vals = Vec::new();
        let mut last_mult = 1.0f32;
        for (si, &sd) in seeds.iter().enumerate() {
            backend::clear_pool();
            let mut m = DenseTransformer::new(384, 6, 6, 1024, sd);
            let (sx, sy) = &streams[si];
            for st in 0..total_tiles {
                let bo = st * tile_bytes;
                let frac = bo as f32 / total_bytes as f32;
                let cos_lr = if frac < 0.08 {
                    eta_star * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let rd = matches!(opt, OptKind::RcMuon(_)) && st + 1 == total_tiles;
                let (_, tm) = m.train_step_full(
                    &sx[bo..bo + tile_bytes],
                    &sy[bo..bo + tile_bytes],
                    tile_b,
                    seq_len,
                    cos_lr,
                    0.05,
                    opt,
                    1.0,
                    rd,
                );
                if rd {
                    last_mult = tm.0;
                }
            }
            let all = (m.eval_bpb(en_val, 256, eval_win)
                + m.eval_bpb(ja_va, 256, eval_win)
                + m.eval_bpb(cd_va, 256, eval_win))
                / 3.0;
            vals.push(all);
        }
        let (mu, sd) = mean_std(&vals);
        println!(
            "  {} | {:.4} +/- {:.4}  (seeds: {:.4}, {:.4}, {:.4}) [mult=x{:.4}]",
            lbl, mu, sd, vals[0], vals[1], vals[2], last_mult
        );
        let _ = io::stdout().flush();
    }

    // 1B & 1C: 4-Tile Packed and Dynamic Multi-Rate across 3 seeds
    let r1_cells: &[(&str, OptKind, DynRule)] = &[
        (
            "NorMuon Static 1.00x eta*(1)       ",
            OptKind::NorMuon,
            DynRule::Static(1.00),
        ),
        (
            "NorMuon Static 1.50x (Oracle Best) ",
            OptKind::NorMuon,
            DynRule::Static(1.50),
        ),
        (
            "NorMuon Static 2.00x               ",
            OptKind::NorMuon,
            DynRule::Static(2.00),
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
            "DC-Muon Only (mu=1, 0-Const, rc=7) ",
            OptKind::RcMuon(7),
            DynRule::Static(1.00),
        ),
        (
            "DC-Muon + Sqrt (dtau^0.5, rc=8)    ",
            OptKind::RcMuon(8),
            DynRule::Static(1.00),
        ),
        (
            "RC-Muon + SNR  ([0.5..1.0], rc=5)  ",
            OptKind::RcMuon(5),
            DynRule::Static(1.00),
        ),
    ];

    for &(reg_lbl, sched) in &[
        (
            "[R1-B] 3-Seed 4-Tile Packed (100 steps, dtau=4.0) @ eta*(1)",
            &[4usize][..],
        ),
        (
            "[R1-C] 3-Seed Dynamic Multi-Rate [1t,4t,2t,3t] (160 steps) @ eta*(1)",
            &[1usize, 4, 2, 3][..],
        ),
    ] {
        println!("\n  --- {} ---", reg_lbl);
        let mut step_tiles = Vec::new();
        let mut acc = 0usize;
        let mut idx = 0usize;
        while acc < total_tiles {
            let nt = sched[idx % sched.len()].min(total_tiles - acc);
            step_tiles.push(nt);
            acc += nt;
            idx += 1;
        }
        for &(lbl, opt, rule) in r1_cells {
            if sched.len() == 1 && matches!(rule, DynRule::SqrtDtau) {
                continue;
            }
            let mut vals = Vec::new();
            let mut sum_mult = 0.0f32;
            let mut sum_snr = 0.0f32;
            let mut cnt_tm = 0usize;
            for (si, &sd) in seeds.iter().enumerate() {
                backend::clear_pool();
                let mut m = DenseTransformer::new(384, 6, 6, 1024, sd);
                let (sx, sy) = &streams[si];
                let mut bo = 0usize;
                for &nt in &step_tiles {
                    let sb = nt * tile_bytes;
                    let frac = bo as f32 / total_bytes as f32;
                    let cos_lr = if frac < 0.08 {
                        eta_star * (frac / 0.08).max(0.1)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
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
                        sum_mult += tm.0;
                        sum_snr += tm.1;
                        cnt_tm += 1;
                    }
                    bo += sb;
                }
                let all = (m.eval_bpb(en_val, 256, eval_win)
                    + m.eval_bpb(ja_va, 256, eval_win)
                    + m.eval_bpb(cd_va, 256, eval_win))
                    / 3.0;
                vals.push(all);
            }
            let (mu, sd) = mean_std(&vals);
            let note = if cnt_tm > 0 {
                format!(
                    " [mean_4t_mult=x{:.3} snr={:.3}]",
                    sum_mult / cnt_tm as f32,
                    sum_snr / cnt_tm as f32
                )
            } else {
                String::new()
            };
            println!(
                "  {} | {:.4} +/- {:.4}  (seeds: {:.4}, {:.4}, {:.4}){}",
                lbl, mu, sd, vals[0], vals[1], vals[2], note
            );
            let _ = io::stdout().flush();
        }
    }

    // =========================================================================
    // PART R2: 3-Seed SFT (400-step Pretrained Base) DC-Muon Only vs +Sqrt vs +SNR + M_ref Sensitivity
    // =========================================================================
    println!("\n==========================================================================================");
    println!("  REV3 AUDIT R2: 3-SEED SFT (400-STEP PRETRAINED BASE) & M_ref SENSITIVITY");
    println!("==========================================================================================");
    let specs: [(usize, usize); 4] = [(1, 230), (4, 38), (1, 225), (2, 89)];
    let cycle_act: usize = specs
        .iter()
        .map(|&(nt, pt)| nt * tile_b * (seq_len - pt))
        .sum();
    let cycle_tiles: usize = specs.iter().map(|&(nt, _)| nt).sum();
    println!(
        "  [SFT Mixture Telemetry] 4-step cycle = {} active B across {} tiles => Exact 1-Tile Mean Active = {:.1} B (50%-mask 1-Tile = 4096.0 B)",
        cycle_act, cycle_tiles, cycle_act as f64 / cycle_tiles as f64
    );

    let sft_r2_cells: &[(&str, OptKind, DynRule, f32)] = &[
        (
            "DC-Muon Only (rc=7, M_ref=4096 B)  ",
            OptKind::RcMuon(7),
            DynRule::Static(1.0),
            4096.0,
        ),
        (
            "DC-Muon + Sqrt (rc=8, M_ref=4096 B)",
            OptKind::RcMuon(8),
            DynRule::Static(1.0),
            4096.0,
        ),
        (
            "RC-Muon + SNR  (rc=5, M_ref=4096 B)",
            OptKind::RcMuon(5),
            DynRule::Static(1.0),
            4096.0,
        ),
        (
            "DC-Muon + Sqrt (rc=8, M_ref=2048 B)",
            OptKind::RcMuon(8),
            DynRule::Static(1.0),
            2048.0,
        ),
        (
            "DC-Muon + Sqrt (rc=8, M_ref=5052 B)",
            OptKind::RcMuon(8),
            DynRule::Static(1.0),
            5052.0,
        ),
        (
            "DC-Muon + Sqrt (rc=8, M_ref=8192 B)",
            OptKind::RcMuon(8),
            DynRule::Static(1.0),
            8192.0,
        ),
        (
            "DC-Muon Only   (rc=7, M_ref=2048 B)",
            OptKind::RcMuon(7),
            DynRule::Static(1.0),
            2048.0,
        ),
        (
            "DC-Muon Only   (rc=7, M_ref=8192 B)",
            OptKind::RcMuon(7),
            DynRule::Static(1.0),
            8192.0,
        ),
    ];
    let mut sft_r2_scores: Vec<Vec<f32>> = vec![Vec::new(); sft_r2_cells.len()];
    let mut sft_r2_snr: Vec<f32> = vec![0.0; sft_r2_cells.len()];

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

        for (ci, &(_, opt, rule, m_ref)) in sft_r2_cells.iter().enumerate() {
            backend::clear_pool();
            let mut m = base_m.clone_weights();
            let mut seen = 0usize;
            let mut snr_acc = 0.0f32;
            let mut snr_n = 0usize;
            for (si_b, sb) in stream.iter().enumerate() {
                let frac = seen as f32 / tot_act as f32;
                let cos_lr = if frac < 0.06 {
                    2.5e-4 * (frac / 0.06).max(0.15)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let dtau = sb.act.len() as f32 / m_ref;
                let eff_lr = eval_rule_lr(cos_lr, dtau, rule);
                let rd = si_b % 4 == 1;
                let (_, tm) = m.train_step_masked(
                    &sb.x, &sb.y, &sb.act, sb.batch, seq_len, eff_lr, 0.05, opt, dtau, rd,
                );
                if rd {
                    snr_acc += tm.1;
                    snr_n += 1;
                }
                seen += sb.act.len();
            }
            let v = (m.eval_response_bpb(en_val, 256, 96, eval_win)
                + m.eval_response_bpb(ja_va, 256, 96, eval_win)
                + m.eval_response_bpb(cd_va, 256, 96, eval_win))
                / 3.0;
            sft_r2_scores[ci].push(v);
            if snr_n > 0 {
                sft_r2_snr[ci] += snr_acc / snr_n as f32;
            }
        }
    }
    for (ci, &(lbl, _, _, _)) in sft_r2_cells.iter().enumerate() {
        let (mu, sd) = mean_std(&sft_r2_scores[ci]);
        println!(
            "  {} | {:.4} +/- {:.4}  (seeds: {:.4}, {:.4}, {:.4}) [CoT_snr={:.3}]",
            lbl,
            mu,
            sd,
            sft_r2_scores[ci][0],
            sft_r2_scores[ci][1],
            sft_r2_scores[ci][2],
            sft_r2_snr[ci] / 3.0
        );
        let _ = io::stdout().flush();
    }

    // =========================================================================
    // PART R3: 3-Seed Pretrained Sparse MoE Continual Prose-Burst & M_ref_exp Sensitivity
    // =========================================================================
    println!("\n==========================================================================================");
    println!(
        "  REV3 AUDIT R3: 3-SEED PRETRAINED SPARSE MoE (300-STEP BASE) & M_ref_exp SENSITIVITY"
    );
    println!("==========================================================================================");
    let moe_cells: &[(&str, OptKind, DynRule, f32)] = &[
        (
            "NorMuon Static 1.0x LR             ",
            OptKind::NorMuon,
            DynRule::Static(1.0),
            1024.0,
        ),
        (
            "NorMuon Static 1.5x LR             ",
            OptKind::NorMuon,
            DynRule::Static(1.5),
            1024.0,
        ),
        (
            "NorMuon Static 2.0x LR             ",
            OptKind::NorMuon,
            DynRule::Static(2.0),
            1024.0,
        ),
        (
            "NorMuon Dynamic Sqrt(dtau_batch)   ",
            OptKind::NorMuon,
            DynRule::SqrtDtau,
            1024.0,
        ),
        (
            "DC-Muon Only (rc=7, K/E=1024 B)    ",
            OptKind::RcMuon(7),
            DynRule::Static(1.0),
            1024.0,
        ),
        (
            "DC-Muon + Sqrt (rc=8, K/E=1024 B)  ",
            OptKind::RcMuon(8),
            DynRule::Static(1.0),
            1024.0,
        ),
        (
            "RC-Muon + SNR  (rc=5, K/E=1024 B)  ",
            OptKind::RcMuon(5),
            DynRule::Static(1.0),
            1024.0,
        ),
        (
            "DC-Muon Only (rc=7, M_ref=512 B)   ",
            OptKind::RcMuon(7),
            DynRule::Static(1.0),
            512.0,
        ),
        (
            "DC-Muon Only (rc=7, M_ref=2048 B)  ",
            OptKind::RcMuon(7),
            DynRule::Static(1.0),
            2048.0,
        ),
        (
            "DC-Muon Only (rc=7, M_ref=4096 B)  ",
            OptKind::RcMuon(7),
            DynRule::Static(1.0),
            4096.0,
        ),
        (
            "DC-Muon + Sqrt (rc=8, M_ref=512 B) ",
            OptKind::RcMuon(8),
            DynRule::Static(1.0),
            512.0,
        ),
        (
            "DC-Muon + Sqrt (rc=8, M_ref=2048 B)",
            OptKind::RcMuon(8),
            DynRule::Static(1.0),
            2048.0,
        ),
        (
            "DC-Muon + Sqrt (rc=8, M_ref=4096 B)",
            OptKind::RcMuon(8),
            DynRule::Static(1.0),
            4096.0,
        ),
    ];
    let mut moe_all: Vec<Vec<f32>> = vec![Vec::new(); moe_cells.len()];
    let mut moe_pr: Vec<Vec<f32>> = vec![Vec::new(); moe_cells.len()];
    let mut moe_cd: Vec<Vec<f32>> = vec![Vec::new(); moe_cells.len()];
    let mut moe_fg: Vec<Vec<f32>> = vec![Vec::new(); moe_cells.len()];
    let mut base_moe_all = Vec::new();
    let mut base_moe_cd = Vec::new();

    for &sd in &seeds {
        backend::clear_pool();
        let mut moe_base = SparseMoeTransformer::new(256, 4, 4, 384, sd);
        let mut rng_mb = Rng::new(sd ^ 0x5552026);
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
                1024.0,
            );
        }
        let b_en = moe_base.eval_bpb(en_val, 256, eval_win);
        let b_ja = moe_base.eval_bpb(ja_va, 256, eval_win);
        let b_cd = moe_base.eval_bpb(cd_va, 256, eval_win);
        base_moe_all.push((b_en + b_ja + b_cd) / 3.0);
        base_moe_cd.push(b_cd);

        struct ContB {
            x: Vec<usize>,
            y: Vec<usize>,
            batch: usize,
            nt: usize,
        }
        let mut cstream = Vec::with_capacity(60);
        let mut rng_cs = Rng::new(sd ^ 0x9992026);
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
                };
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
        for (ci, &(_, opt, rule, m_ref_exp)) in moe_cells.iter().enumerate() {
            backend::clear_pool();
            let mut m = moe_base.clone_weights();
            for (si, cb) in cstream.iter().enumerate() {
                let frac = si as f32 / 60.0;
                let cos_lr =
                    cont_lr * (0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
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
                    m_ref_exp,
                );
            }
            let en = m.eval_bpb(en_val, 256, eval_win);
            let ja = m.eval_bpb(ja_va, 256, eval_win);
            let cd = m.eval_bpb(cd_va, 256, eval_win);
            moe_all[ci].push((en + ja + cd) / 3.0);
            moe_pr[ci].push(0.5 * (en + ja));
            moe_cd[ci].push(cd);
            moe_fg[ci].push(cd - b_cd);
        }
    }
    let (bm_a, bm_asd) = mean_std(&base_moe_all);
    let (bm_c, bm_csd) = mean_std(&base_moe_cd);
    println!(
        "  [300-Step Pretrained MoE Base]      | All={:.4}+/-{:.4} | Code={:.4}+/-{:.4}",
        bm_a, bm_asd, bm_c, bm_csd
    );
    for (ci, &(lbl, _, _, _)) in moe_cells.iter().enumerate() {
        let (ma, sa) = mean_std(&moe_all[ci]);
        let (mp, sp) = mean_std(&moe_pr[ci]);
        let (mc, sc) = mean_std(&moe_cd[ci]);
        let (mf, sf) = mean_std(&moe_fg[ci]);
        println!(
            "  {} | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Code={:.4}+/-{:.4} | Forget={:+.4}+/-{:.4}",
            lbl, ma, sa, mp, sp, mc, sc, mf, sf
        );
        let _ = io::stdout().flush();
    }

    // =========================================================================
    // PART R4: Dense Multi-Rate M_ref Sensitivity (0.5x = 4096, 1.0x = 8192, 2.0x = 16384 B)
    // =========================================================================
    println!("\n==========================================================================================");
    println!("  REV3 AUDIT R4: SUITE 1C DENSE MULTI-RATE M_ref SENSITIVITY @ eta*(1) = 2.00e-3");
    println!("==========================================================================================");
    let sched_mr = [1usize, 4, 2, 3];
    let mut step_tiles_mr = Vec::new();
    let mut acc_mr = 0usize;
    let mut idx_mr = 0usize;
    while acc_mr < total_tiles {
        let nt = sched_mr[idx_mr % 4].min(total_tiles - acc_mr);
        step_tiles_mr.push(nt);
        acc_mr += nt;
        idx_mr += 1;
    }
    for &(lbl, opt, m_ref_bytes) in &[
        (
            "DC-Muon Only   (rc=7, M_ref= 4096 B [0.5x])",
            OptKind::RcMuon(7),
            4096.0f32,
        ),
        (
            "DC-Muon Only   (rc=7, M_ref= 8192 B [1.0x])",
            OptKind::RcMuon(7),
            8192.0f32,
        ),
        (
            "DC-Muon Only   (rc=7, M_ref=16384 B [2.0x])",
            OptKind::RcMuon(7),
            16384.0f32,
        ),
        (
            "DC-Muon + Sqrt (rc=8, M_ref= 4096 B [0.5x])",
            OptKind::RcMuon(8),
            4096.0f32,
        ),
        (
            "DC-Muon + Sqrt (rc=8, M_ref= 8192 B [1.0x])",
            OptKind::RcMuon(8),
            8192.0f32,
        ),
        (
            "DC-Muon + Sqrt (rc=8, M_ref=16384 B [2.0x])",
            OptKind::RcMuon(8),
            16384.0f32,
        ),
    ] {
        backend::clear_pool();
        let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        let (sx, sy) = &streams[0];
        let mut bo = 0usize;
        for &nt in &step_tiles_mr {
            let sb = nt * tile_bytes;
            let frac = bo as f32 / total_bytes as f32;
            let cos_lr = if frac < 0.08 {
                eta_star * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let dtau = (sb as f32) / m_ref_bytes;
            let _ = m.train_step_full(
                &sx[bo..bo + sb],
                &sy[bo..bo + sb],
                nt * tile_b,
                seq_len,
                cos_lr,
                0.05,
                opt,
                dtau,
                false,
            );
            bo += sb;
        }
        let all = (m.eval_bpb(en_val, 256, eval_win)
            + m.eval_bpb(ja_va, 256, eval_win)
            + m.eval_bpb(cd_va, 256, eval_win))
            / 3.0;
        println!("  {} | Val BPB All = {:.4}", lbl, all);
        let _ = io::stdout().flush();
    }

    // =========================================================================
    // PART R5: High-SNR Super-Critical Diagnostic (B >= B_noise, Zero-Variance Target Shard)
    // =========================================================================
    run_rev3_r5_high_snr(cd_va);
}

pub(crate) fn run_rev3_r5_high_snr(cd_va: &[u8]) {
    let seq_len = 256usize;
    println!("\n==========================================================================================");
    println!("  REV3 AUDIT R5: HIGH-SNR COHERENCE DIAGNOSTIC (B >= B_noise STRUCTURED CODE SHARD)");
    println!("==========================================================================================");
    // Deterministic 4-sequence (1 KB) coherent systems-code micro-shard (mini-batch variance V = 0)
    // Packed into batch = 128 (32,768 B/step <= 65,535 row limit; dtau = 8.0 vs 4,096 B 1-Tile ref)
    let mut shard_x = Vec::with_capacity(4 * seq_len);
    let mut shard_y = Vec::with_capacity(4 * seq_len);
    for k in 0..4 {
        let off = 1024 + k * 512;
        for i in 0..seq_len {
            shard_x.push(cd_va[off + i] as usize);
            shard_y.push(cd_va[off + i + 1] as usize);
        }
    }
    let mut big_x = Vec::with_capacity(128 * seq_len);
    let mut big_y = Vec::with_capacity(128 * seq_len);
    for rep in 0..128 {
        let s_off = (rep % 4) * seq_len;
        big_x.extend_from_slice(&shard_x[s_off..s_off + seq_len]);
        big_y.extend_from_slice(&shard_y[s_off..s_off + seq_len]);
    }
    assert_eq!(big_x.len(), 128 * seq_len);
    assert_eq!(big_y.len(), 128 * seq_len);
    for &(reg_lbl, hi_snr_lr) in &[
        (
            "Regime R5-A: Zero-Variance Smooth Drift (lr=1.5e-4, dtau=8.0, 40 steps)",
            1.5e-4f32,
        ),
        (
            "Regime R5-B: Zero-Variance Polar Edge-of-Stability (lr=1.5e-3, dtau=8.0, 40 steps)",
            1.5e-3f32,
        ),
    ] {
        println!("\n  --- {} ---", reg_lbl);
        for &(lbl, opt, rule) in &[
            (
                "High-SNR 8T NorMuon Static 1.00x   ",
                OptKind::NorMuon,
                DynRule::Static(1.0),
            ),
            (
                "High-SNR 8T NorMuon Sqrt (2.83x)   ",
                OptKind::NorMuon,
                DynRule::SqrtDtau,
            ),
            (
                "High-SNR 8T NorMuon Linear (8.00x) ",
                OptKind::NorMuon,
                DynRule::LinearDtau,
            ),
            (
                "High-SNR 8T DC-Muon + Sqrt (rc=8)  ",
                OptKind::RcMuon(8),
                DynRule::Static(1.0),
            ),
            (
                "High-SNR 8T RC-Muon + SNR  (rc=5)  ",
                OptKind::RcMuon(5),
                DynRule::Static(1.0),
            ),
        ] {
            backend::clear_pool();
            let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
            let mut sum_mult = 0.0f32;
            let mut sum_snr = 0.0f32;
            let mut sum_cos = 0.0f32;
            let mut last_loss = 0.0f32;
            for _st in 0..40 {
                let eff_lr = eval_rule_lr(hi_snr_lr, 8.0, rule);
                let rd = matches!(opt, OptKind::RcMuon(_));
                let (ls, tm) =
                    m.train_step_full(&big_x, &big_y, 128, seq_len, eff_lr, 0.01, opt, 8.0, rd);
                last_loss = ls;
                if rd {
                    sum_mult += tm.0;
                    sum_snr += tm.1;
                    sum_cos += tm.2;
                }
            }
            let target_bpb = last_loss / std::f32::consts::LN_2;
            if matches!(opt, OptKind::RcMuon(_)) {
                println!(
                    "  {} | Final Shard BPB = {:.4} | mean_mult=x{:.3} mean_c_snr={:.3} mean_cos={:+.3}",
                    lbl, target_bpb, sum_mult / 40.0, sum_snr / 40.0, sum_cos / 40.0
                );
            } else {
                println!("  {} | Final Shard BPB = {:.4}", lbl, target_bpb);
            }
            let _ = io::stdout().flush();
        }
    }
}

pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut mx = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > mx {
            mx = d;
        }
    }
    mx
}

pub(crate) fn run_rev4_audit(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win = 64usize;
    let seeds: [u64; 3] = [20261214, 20261215, 20261216];

    println!("\n==========================================================================================");
    println!("  REV4 AUDIT 1A: DETERMINISTIC 10-STEP EXACTNESS AT dtau = 1.0 (10.82M DENSE MODEL)");
    println!("==========================================================================================");
    backend::clear_pool();
    let base0 = DenseTransformer::new(384, 6, 6, 1024, 20261214);
    let mut m_nm = base0.clone_weights();
    let mut m_dc = base0.clone_weights();
    let mut m_rc = base0.clone_weights();
    let mut m_sn = base0.clone_weights();

    for st in 1..=10usize {
        let mut grng = Rng::new(0x5EED_0000 + st as u64);
        let mut g_snapshots: Vec<Buf> = Vec::new();
        base0.clone_weights().for_each_param_mut(|p| {
            g_snapshots.push(grng.normal_buf(p.len(), 0.02));
        });
        for m in [&mut m_nm, &mut m_dc, &mut m_rc, &mut m_sn] {
            let mut idx = 0usize;
            m.for_each_param_mut(|p| {
                p.g.copy_range_from(0, &g_snapshots[idx], 0, p.len());
                idx += 1;
            });
        }
        let lr_t = 2.0e-3f32;
        let _ = m_nm.apply_optimizer(lr_t, 0.05, OptKind::NorMuon, 1.0, false);
        let t_dc = m_dc.apply_optimizer(lr_t, 0.05, OptKind::RcMuon(7), 1.0, true);
        let t_rc = m_rc.apply_optimizer(lr_t, 0.05, OptKind::RcMuon(8), 1.0, true);
        let t_sn = m_sn.apply_optimizer(lr_t, 0.05, OptKind::RcMuon(5), 1.0, true);

        if st == 1 || st == 5 || st == 10 {
            let (w2_nm, wa_nm) = m_nm.collect_2d_and_all_weights();
            let (w2_dc, wa_dc) = m_dc.collect_2d_and_all_weights();
            let (w2_rc, wa_rc) = m_rc.collect_2d_and_all_weights();
            let (w2_sn, wa_sn) = m_sn.collect_2d_and_all_weights();
            println!(
                "  Step {:2} | max|RC-DC| 2D={:.3e} All={:.3e} | max|RC-SNR| 2D={:.3e} All={:.3e} | max|RC-NorMuon| 2D={:.3e} All={:.3e} | mult=(dc:{:.6}, rc:{:.6}, snr:{:.6})",
                st,
                max_abs_diff(&w2_rc, &w2_dc), max_abs_diff(&wa_rc, &wa_dc),
                max_abs_diff(&w2_rc, &w2_sn), max_abs_diff(&wa_rc, &wa_sn),
                max_abs_diff(&w2_rc, &w2_nm), max_abs_diff(&wa_rc, &wa_nm),
                t_dc.0, t_rc.0, t_sn.0
            );
            let _ = io::stdout().flush();
        }
    }

    println!("\n  --- [REV4-1B] 3 Repeated Runs of Identical NorMuon 1.0x on Seed 20261214 (400 steps, CUDA atomicAdd dispersion) ---");
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;
    let eta_star = 2.00e-3f32;
    let mut rng_st = Rng::new(20261214 ^ 0xA5A5_5A5A);
    let mut sx0 = Vec::with_capacity(total_bytes);
    let mut sy0 = Vec::with_capacity(total_bytes);
    for _ in 0..total_tiles {
        let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_st);
        sx0.extend_from_slice(&tx);
        sy0.extend_from_slice(&ty);
    }
    let mut rep_vals = Vec::new();
    for rep in 0..3 {
        backend::clear_pool();
        let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        for st in 0..total_tiles {
            let bo = st * tile_bytes;
            let frac = bo as f32 / total_bytes as f32;
            let cos_lr = if frac < 0.08 {
                eta_star * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let _ = m.train_step_full(
                &sx0[bo..bo + tile_bytes],
                &sy0[bo..bo + tile_bytes],
                tile_b,
                seq_len,
                cos_lr,
                0.05,
                OptKind::NorMuon,
                1.0,
                false,
            );
        }
        let v = (m.eval_bpb(en_val, 256, eval_win)
            + m.eval_bpb(ja_va, 256, eval_win)
            + m.eval_bpb(cd_va, 256, eval_win))
            / 3.0;
        println!(
            "  NorMuon Repeat #{} (identical seed & stream) | Val BPB = {:.4}",
            rep + 1,
            v
        );
        let _ = io::stdout().flush();
        rep_vals.push(v);
    }
    let (rmu, rsd) = mean_std(&rep_vals);
    println!(
        "  Identical-Seed CUDA Run-to-Run Dispersion | {:.4} +/- {:.4}",
        rmu, rsd
    );
    let _ = io::stdout().flush();

    println!("\n==========================================================================================");
    println!(
        "  REV4 AUDIT 2: 3-SEED SFT AT EXACT RULE M_ref,sft = 5052 B + TOKEN-BUDGETED GRAD ACCUM"
    );
    println!("==========================================================================================");
    let specs: [(usize, usize); 4] = [(1, 230), (4, 38), (1, 225), (2, 89)];
    let m_ref_exact = 5052.0f32;

    // Micro-batch (no accumulation) variants at exact M_ref,sft = 5,052 B
    let direct_cells: &[(&str, OptKind, DynRule)] = &[
        (
            "NorMuon Static 1.0x (160 st, Oracle Static) ",
            OptKind::NorMuon,
            DynRule::Static(1.0),
        ),
        (
            "NorMuon Dynamic Sqrt(M_act/5052) (160 st)   ",
            OptKind::NorMuon,
            DynRule::SqrtDtau,
        ),
        (
            "NorMuon Dynamic Linear(M_act/5052) (160 st) ",
            OptKind::NorMuon,
            DynRule::LinearDtau,
        ),
        (
            "DC-Muon Only (Abl: alpha=0, M_ref=5052 B)   ",
            OptKind::RcMuon(7),
            DynRule::Static(1.0),
        ),
        (
            "RC-Muon (Canonical: alpha=1/2, M_ref=5052 B)",
            OptKind::RcMuon(8),
            DynRule::Static(1.0),
        ),
        (
            "RC-Muon + Opt Persistence (M_ref=5052 B)    ",
            OptKind::RcMuon(5),
            DynRule::Static(1.0),
        ),
    ];
    let mut direct_scores: Vec<Vec<f32>> = vec![Vec::new(); direct_cells.len()];
    let mut direct_times: Vec<f64> = vec![0.0; direct_cells.len()];

    // Token-Budgeted Gradient Accumulation NorMuon cells: (label, target_active_bytes, lr_mult)
    let accum_cells: &[(&str, usize, f32)] = &[
        ("Token-Accum NorMuon (>= 5052 B, 1.0x LR)    ", 5052, 1.0),
        ("Token-Accum NorMuon (>= 5052 B, 1.5x LR)    ", 5052, 1.5),
        ("Token-Accum NorMuon (>= 5052 B, 2.0x LR)    ", 5052, 2.0),
        ("Token-Accum NorMuon (>= 5052 B, 2.5x LR)    ", 5052, 2.5),
        ("Token-Accum NorMuon (>=40416 B, 1.0x LR)    ", 40416, 1.0),
        ("Token-Accum NorMuon (>=40416 B, 1.5x LR)    ", 40416, 1.5),
        ("Token-Accum NorMuon (>=40416 B, 2.0x LR)    ", 40416, 2.0),
        ("Token-Accum NorMuon (>=40416 B, 3.0x LR)    ", 40416, 3.0),
    ];
    let mut accum_scores: Vec<Vec<f32>> = vec![Vec::new(); accum_cells.len()];
    let mut accum_steps: Vec<usize> = vec![0; accum_cells.len()];
    let mut accum_times: Vec<f64> = vec![0.0; accum_cells.len()];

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

        for (ci, &(_, opt, rule)) in direct_cells.iter().enumerate() {
            backend::clear_pool();
            let mut m = base_m.clone_weights();
            let mut seen = 0usize;
            let t0 = Instant::now();
            for sb in &stream {
                let frac = seen as f32 / tot_act as f32;
                let cos_lr = if frac < 0.06 {
                    2.5e-4 * (frac / 0.06).max(0.15)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let dtau = sb.act.len() as f32 / m_ref_exact;
                let eff_lr = eval_rule_lr(cos_lr, dtau, rule);
                let _ = m.train_step_masked(
                    &sb.x, &sb.y, &sb.act, sb.batch, seq_len, eff_lr, 0.05, opt, dtau, false,
                );
                seen += sb.act.len();
            }
            direct_times[ci] += t0.elapsed().as_secs_f64();
            let v = (m.eval_response_bpb(en_val, 256, 96, eval_win)
                + m.eval_response_bpb(ja_va, 256, 96, eval_win)
                + m.eval_response_bpb(cd_va, 256, 96, eval_win))
                / 3.0;
            direct_scores[ci].push(v);
        }

        for (ai, &(_, target_toks, lr_mult)) in accum_cells.iter().enumerate() {
            backend::clear_pool();
            let mut m = base_m.clone_weights();
            let mut acc_bufs: Vec<Buf> = Vec::new();
            m.for_each_param_mut(|p| acc_bufs.push(Buf::zeros(p.len())));
            let mut acc_toks = 0usize;
            let mut seen_start_of_acc = 0usize;
            let mut seen = 0usize;
            let mut n_upd = 0usize;
            let t0 = Instant::now();

            for (bi, sb) in stream.iter().enumerate() {
                if acc_toks == 0 {
                    seen_start_of_acc = seen;
                }
                let m_act = sb.act.len();
                let _ = m.forward_backward_masked(&sb.x, &sb.y, &sb.act, sb.batch, seq_len);
                let mut idx = 0usize;
                m.for_each_param_mut(|p| {
                    acc_bufs[idx] = backend::axpy(&acc_bufs[idx], &p.g, m_act as f32);
                    idx += 1;
                });
                acc_toks += m_act;
                seen += m_act;

                if acc_toks >= target_toks || bi + 1 == stream.len() {
                    let inv = 1.0f32 / (acc_toks as f32);
                    let mut idx2 = 0usize;
                    m.for_each_param_mut(|p| {
                        p.g.zero_fill();
                        p.g = backend::axpy(&p.g, &acc_bufs[idx2], inv);
                        acc_bufs[idx2].zero_fill();
                        idx2 += 1;
                    });
                    let frac = seen_start_of_acc as f32 / tot_act as f32;
                    let cos_lr = if frac < 0.06 {
                        2.5e-4 * (frac / 0.06).max(0.15)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let _ = m.apply_optimizer(cos_lr * lr_mult, 0.05, OptKind::NorMuon, 1.0, false);
                    acc_toks = 0;
                    n_upd += 1;
                }
            }
            accum_times[ai] += t0.elapsed().as_secs_f64();
            accum_steps[ai] = n_upd;
            let v = (m.eval_response_bpb(en_val, 256, 96, eval_win)
                + m.eval_response_bpb(ja_va, 256, 96, eval_win)
                + m.eval_response_bpb(cd_va, 256, 96, eval_win))
                / 3.0;
            accum_scores[ai].push(v);
        }
    }

    println!("\n  --- Direct Per-Microbatch SFT @ Exact Rule M_ref,sft = 5052 B (3 Seeds) ---");
    for (ci, &(lbl, _, _)) in direct_cells.iter().enumerate() {
        let (mu, sd) = mean_std(&direct_scores[ci]);
        println!(
            "  {} | {:.4} +/- {:.4}  (seeds: {:.4}, {:.4}, {:.4}) [{:.1}s]",
            lbl,
            mu,
            sd,
            direct_scores[ci][0],
            direct_scores[ci][1],
            direct_scores[ci][2],
            direct_times[ci] / 3.0
        );
    }
    println!(
        "\n  --- Token-Budgeted Gradient Accumulation NorMuon Baselines (3 Seeds, LR-Swept) ---"
    );
    for (ai, &(lbl, _, _)) in accum_cells.iter().enumerate() {
        let (mu, sd) = mean_std(&accum_scores[ai]);
        println!(
            "  {} | {:2} steps | {:.4} +/- {:.4}  (seeds: {:.4}, {:.4}, {:.4}) [{:.1}s]",
            lbl,
            accum_steps[ai],
            mu,
            sd,
            accum_scores[ai][0],
            accum_scores[ai][1],
            accum_scores[ai][2],
            accum_times[ai] / 3.0
        );
    }
    println!("\n[REV4 AUDIT COMPLETE]");
    let _ = io::stdout().flush();
}

pub(crate) fn count_bit_diffs(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .filter(|(&x, &y)| x.to_bits() != y.to_bits())
        .count()
}
