#[allow(unused_imports)]
use super::*;

pub(crate) fn run_rev6_audit(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win = 64usize;
    let eta_star = 2.00e-3f32;
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;

    println!("\n==========================================================================================");
    println!(
        "  REV6 PART A: STREAM-SEED & SAMPLER FORENSICS (FIXED INIT 20261214, 14 STREAM SEEDS)"
    );
    println!("==========================================================================================");
    let mut stream_cases: Vec<(String, u64)> = vec![
        ("orig_20261214".into(), 20261214),
        ("orig_20261215".into(), 20261215),
        ("orig_20261216".into(), 20261216),
        ("xor_A5A55A5A ".into(), 20261214 ^ 0xA5A5_5A5A),
    ];
    for k in 0..10u64 {
        stream_cases.push((format!("indep_sm64_{:02}", k), splitmix64(2026_5000 + k)));
    }

    let mut indep_alls = Vec::new();
    let mut indep_cds = Vec::new();
    for (idx, (lbl, ssd)) in stream_cases.iter().enumerate() {
        let mut rng_st = Rng::new(*ssd);
        let mut sx = Vec::with_capacity(total_bytes);
        let mut sy = Vec::with_capacity(total_bytes);
        let mut dom_cnt = [0usize; 3];
        for _ in 0..total_tiles {
            for _ in 0..tile_b {
                let pick = (rng_st.next_u64() % 100) as usize;
                let dom = if pick < 34 {
                    0
                } else if pick < 67 {
                    1
                } else {
                    2
                };
                dom_cnt[dom] += 1;
                let data = corpora[dom];
                let start = (rng_st.next_u64() as usize) % (data.len() - seq_len - 2);
                for i in 0..seq_len {
                    sx.push(data[start + i] as usize);
                    sy.push(data[start + i + 1] as usize);
                }
            }
        }
        backend::clear_pool();
        let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        let mut l_mid = 0.0f32;
        let mut l_end = 0.0f32;
        let mut max_loss = 0.0f32;
        let mut max_step = 0usize;
        for st in 0..total_tiles {
            let bo = st * tile_bytes;
            let frac = bo as f32 / total_bytes as f32;
            let cos_lr = if frac < 0.08 {
                eta_star * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (loss, _) = m.train_step_full(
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
            let bpb_tr = loss / std::f32::consts::LN_2;
            if st >= 20 && bpb_tr > max_loss {
                max_loss = bpb_tr;
                max_step = st;
            }
            if (200..220).contains(&st) {
                l_mid += bpb_tr / 20.0;
            }
            if st >= 380 {
                l_end += bpb_tr / 20.0;
            }
        }
        let en = m.eval_bpb(en_val, 256, eval_win);
        let ja = m.eval_bpb(ja_va, 256, eval_win);
        let cd = m.eval_bpb(cd_va, 256, eval_win);
        let all = (en + ja + cd) / 3.0;
        println!(
            "  {} | All={:.4} (EN={:.4} JA={:.4} Code={:.4}) | tr_mid={:.3} tr_end={:.3} peak={:.3}@st{:3} | dom=({},{},{})",
            lbl, all, en, ja, cd, l_mid, l_end, max_loss, max_step, dom_cnt[0], dom_cnt[1], dom_cnt[2]
        );
        let _ = io::stdout().flush();
        if idx >= 4 {
            indep_alls.push(all);
            indep_cds.push(cd);
        }
    }
    let (imu, isd) = mean_std(&indep_alls);
    let (cmu, csd) = mean_std(&indep_cds);
    println!("  [10 Independent SplitMix64 Stream Seeds Summary] All = {:.4} +/- {:.4} | Code = {:.4} +/- {:.4}", imu, isd, cmu, csd);
    let _ = io::stdout().flush();

    println!("\n==========================================================================================");
    println!("  REV6 PART B: SUITE 1 RANKING INVARIANCE ON XOR STREAM (20261214 ^ 0xA5A5_5A5A)");
    println!("==========================================================================================");
    {
        let mut rng_x = Rng::new(20261214 ^ 0xA5A5_5A5A);
        let mut sx_x = Vec::with_capacity(total_bytes);
        let mut sy_x = Vec::with_capacity(total_bytes);
        for _ in 0..total_tiles {
            let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_x);
            sx_x.extend_from_slice(&tx);
            sy_x.extend_from_slice(&ty);
        }
        let s1_cells: &[(&str, OptKind, DynRule)] = &[
            (
                "NorMuon Static 1.00x eta*(1)       ",
                OptKind::NorMuon,
                DynRule::Static(1.00),
            ),
            (
                "NorMuon Static 2.00x (Oracle)      ",
                OptKind::NorMuon,
                DynRule::Static(2.00),
            ),
            (
                "NorMuon Dynamic Sqrt(dtau)*eta*(1) ",
                OptKind::NorMuon,
                DynRule::SqrtDtau,
            ),
            (
                "DC-Muon Only (Abl: mu=1, rc=7)     ",
                OptKind::RcMuon(7),
                DynRule::Static(1.00),
            ),
            (
                "Canonical RC-Muon (alpha=1/2, rc=8)",
                OptKind::RcMuon(8),
                DynRule::Static(1.00),
            ),
        ];
        for &(reg_lbl, sched) in &[
            (
                "4-Tile Packed (100 st, dtau=4.0) on XOR Stream",
                &[4usize][..],
            ),
            (
                "Multi-Rate [1t,4t,2t,3t] (160 st) on XOR Stream",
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
            for &(lbl, opt, rule) in s1_cells {
                backend::clear_pool();
                let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
                let mut bo = 0usize;
                for &nt in &step_tiles {
                    let nb = nt * tile_bytes;
                    let frac = bo as f32 / total_bytes as f32;
                    let cos_lr = if frac < 0.08 {
                        eta_star * (frac / 0.08).max(0.1)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let dtau = nt as f32;
                    let eff_lr = eval_rule_lr(cos_lr, dtau, rule);
                    let _ = m.train_step_full(
                        &sx_x[bo..bo + nb],
                        &sy_x[bo..bo + nb],
                        nt * tile_b,
                        seq_len,
                        eff_lr,
                        0.05,
                        opt,
                        dtau,
                        false,
                    );
                    bo += nb;
                }
                let en = m.eval_bpb(en_val, 256, eval_win);
                let ja = m.eval_bpb(ja_va, 256, eval_win);
                let cd = m.eval_bpb(cd_va, 256, eval_win);
                println!(
                    "  {} | All={:.4} (EN={:.4} JA={:.4} Code={:.4})",
                    lbl,
                    (en + ja + cd) / 3.0,
                    en,
                    ja,
                    cd
                );
                let _ = io::stdout().flush();
            }
        }
    }

    println!("\n==========================================================================================");
    println!(
        "  REV6 PART C: SFT REPEAT-RUN DETERMINISM CHECK & 10-SEED PAIRED SFT + XOR STREAM CHECK"
    );
    println!("==========================================================================================");
    let specs: [(usize, usize); 4] = [(1, 230), (4, 38), (1, 225), (2, 89)];
    let m_ref_exact = 5052.0f32;

    // 10 independent seeds: 20261214..=20261223, plus 11th diagnostic slot = XOR stream on seed 20261214
    let seeds10: [u64; 10] = [
        20261214, 20261215, 20261216, 20261217, 20261218, 20261219, 20261220, 20261221, 20261222,
        20261223,
    ];

    let direct_sft: &[(&str, OptKind, DynRule)] = &[
        (
            "NorMuon Static 1.0x (160 st, Oracle Static)      ",
            OptKind::NorMuon,
            DynRule::Static(1.0),
        ),
        (
            "NorMuon Dynamic Sqrt(M_act/5052) (160 st)        ",
            OptKind::NorMuon,
            DynRule::SqrtDtau,
        ),
        (
            "DC-Muon Only (Abl: alpha=0, M_ref=5052 B, 160 st)",
            OptKind::RcMuon(7),
            DynRule::Static(1.0),
        ),
        (
            "Canonical RC-Muon (alpha=1/2, M_ref=5052 B,160st)",
            OptKind::RcMuon(8),
            DynRule::Static(1.0),
        ),
        (
            "RC-Muon + Opt Persistence (M_ref=5052 B, 160 st) ",
            OptKind::RcMuon(5),
            DynRule::Static(1.0),
        ),
    ];
    let accum_sft: &[(&str, usize, f32, bool)] = &[
        (
            "Token-Accum (>= 5052 B, 80 st, 1.0x Unadjusted)  ",
            5052,
            1.0,
            false,
        ),
        (
            "Token-Accum (>= 5052 B, 80 st, 2.0x Oracle LR)   ",
            5052,
            2.0,
            false,
        ),
        (
            "Token-Accum (>= 5052 B, 80 st, Sqrt(M_acc/5052)) ",
            5052,
            1.0,
            true,
        ),
        (
            "Token-Accum (>=40416 B, 40 st, Sqrt(M_acc/5052)) ",
            40416,
            1.0,
            true,
        ),
    ];
    let mut s10_direct: Vec<Vec<f32>> = vec![Vec::new(); direct_sft.len()];
    let mut s10_accum: Vec<Vec<f32>> = vec![Vec::new(); accum_sft.len()];

    for (s_idx, &sd) in seeds10.iter().enumerate() {
        backend::clear_pool();
        let mut base_m = DenseTransformer::new(384, 6, 6, 1024, sd);
        let mut rng_w = Rng::new(sd ^ 0x11111);
        for st in 0..400 {
            if st % 64 == 0 {
                backend::clear_pool();
            }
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

        // On Seed 0 (20261214), run Canonical RC-Muon 3 times from the exact same base_m to measure SFT-only sigma_run on the new kernel!
        if s_idx == 0 {
            let mut rep_sft = Vec::new();
            for r in 0..3 {
                backend::clear_pool();
                let mut m = base_m.clone_weights();
                let mut seen = 0usize;
                for (bi, sb) in stream.iter().enumerate() {
                    if bi % 32 == 0 {
                        backend::clear_pool();
                    }
                    let frac = seen as f32 / tot_act as f32;
                    let cos_lr = if frac < 0.06 {
                        2.5e-4 * (frac / 0.06).max(0.15)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let dtau = sb.act.len() as f32 / m_ref_exact;
                    let _ = m.train_step_masked(
                        &sb.x,
                        &sb.y,
                        &sb.act,
                        sb.batch,
                        seq_len,
                        cos_lr,
                        0.05,
                        OptKind::RcMuon(8),
                        dtau,
                        false,
                    );
                    seen += sb.act.len();
                }
                let v = (m.eval_response_bpb(en_val, 256, 96, eval_win)
                    + m.eval_response_bpb(ja_va, 256, 96, eval_win)
                    + m.eval_response_bpb(cd_va, 256, 96, eval_win))
                    / 3.0;
                rep_sft.push(v);
                println!(
                    "  [New-Kernel SFT Repeat #{} from identical base_m] RC-Muon = {:.6}",
                    r + 1,
                    v
                );
            }
            let (smu, ssd) = mean_std(&rep_sft);
            println!(
                "  [New-Kernel SFT-Only Dispersion (N=3)] {:.6} +/- {:.6}",
                smu, ssd
            );
            let _ = io::stdout().flush();
        }

        for (ci, &(_, opt, rule)) in direct_sft.iter().enumerate() {
            backend::clear_pool();
            let mut m = base_m.clone_weights();
            let mut seen = 0usize;
            for (bi, sb) in stream.iter().enumerate() {
                if bi % 32 == 0 {
                    backend::clear_pool();
                }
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
            let v = (m.eval_response_bpb(en_val, 256, 96, eval_win)
                + m.eval_response_bpb(ja_va, 256, 96, eval_win)
                + m.eval_response_bpb(cd_va, 256, 96, eval_win))
                / 3.0;
            s10_direct[ci].push(v);
        }

        for (ai, &(_, target_toks, static_mult, dyn_sqrt)) in accum_sft.iter().enumerate() {
            backend::clear_pool();
            let mut m = base_m.clone_weights();
            let mut acc_bufs: Vec<Buf> = Vec::new();
            m.for_each_param_mut(|p| acc_bufs.push(Buf::zeros(p.len())));
            let mut acc_toks = 0usize;
            let mut seen_start_of_acc = 0usize;
            let mut seen = 0usize;

            for (bi, sb) in stream.iter().enumerate() {
                if bi % 32 == 0 {
                    backend::clear_pool();
                }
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
                    let mult = if dyn_sqrt {
                        ((acc_toks as f32) / m_ref_exact).sqrt()
                    } else {
                        static_mult
                    };
                    let _ = m.apply_optimizer(cos_lr * mult, 0.05, OptKind::NorMuon, 1.0, false);
                    acc_toks = 0;
                }
            }
            drop(acc_bufs);
            let v = (m.eval_response_bpb(en_val, 256, 96, eval_win)
                + m.eval_response_bpb(ja_va, 256, 96, eval_win)
                + m.eval_response_bpb(cd_va, 256, 96, eval_win))
                / 3.0;
            s10_accum[ai].push(v);
        }
        println!(
            "  [Seed {:2}/10 ({})] 1x={:.4} | Accum2x={:.4} | AccumSqrt={:.4} | DC={:.4} | RC-Muon={:.4}",
            s_idx + 1, sd, s10_direct[0][s_idx], s10_accum[1][s_idx], s10_accum[2][s_idx], s10_direct[2][s_idx], s10_direct[3][s_idx]
        );
        let _ = io::stdout().flush();
    }

    // Also run SFT on the XOR stream (base pretrained on 20261214 ^ 0xA5A5_5A5A)!
    {
        backend::clear_pool();
        let mut base_x = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        let mut rng_wx = Rng::new(20261214 ^ 0xA5A5_5A5A);
        for st in 0..400 {
            if st % 64 == 0 {
                backend::clear_pool();
            }
            let frac = st as f32 / 400.0;
            let lr = if frac < 0.08 {
                4.5e-4 * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                4.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (x, y) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_wx);
            let _ = base_x.train_step_full(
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
        struct SftBX {
            x: Vec<usize>,
            y: Vec<usize>,
            act: Vec<usize>,
            batch: usize,
        }
        let mut stream_x = Vec::with_capacity(160);
        let mut rng_sx = Rng::new(20261214 ^ 0xA5A5_5A5A ^ 0x7772026);
        let mut tot_act_x = 0usize;
        for st in 0..160 {
            let (nt, ptoks) = specs[st % 4];
            let b_sz = nt * tile_b;
            let mut x = Vec::with_capacity(b_sz * seq_len);
            let mut y = Vec::with_capacity(b_sz * seq_len);
            let mut act = Vec::new();
            for b in 0..b_sz {
                let pick = (rng_sx.next_u64() % 100) as usize;
                let dom = if pick < 34 {
                    0
                } else if pick < 67 {
                    1
                } else {
                    2
                };
                let data = corpora[dom];
                let start = (rng_sx.next_u64() as usize) % (data.len() - seq_len - 2);
                for i in 0..seq_len {
                    x.push(data[start + i] as usize);
                    y.push(data[start + i + 1] as usize);
                    if i >= ptoks {
                        act.push(b * seq_len + i);
                    }
                }
            }
            tot_act_x += act.len();
            stream_x.push(SftBX {
                x,
                y,
                act,
                batch: b_sz,
            });
        }
        println!("\n  --- SFT Ranking Invariance on XOR Stream (20261214 ^ 0xA5A5_5A5A) ---");
        for &(lbl, opt, rule) in &[
            (
                "NorMuon Static 1.0x       ",
                OptKind::NorMuon,
                DynRule::Static(1.0),
            ),
            (
                "DC-Muon Only (Abl: mu=1)  ",
                OptKind::RcMuon(7),
                DynRule::Static(1.0),
            ),
            (
                "Canonical RC-Muon         ",
                OptKind::RcMuon(8),
                DynRule::Static(1.0),
            ),
        ] {
            backend::clear_pool();
            let mut m = base_x.clone_weights();
            let mut seen = 0usize;
            for (bi, sb) in stream_x.iter().enumerate() {
                if bi % 32 == 0 {
                    backend::clear_pool();
                }
                let frac = seen as f32 / tot_act_x as f32;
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
            let v = (m.eval_response_bpb(en_val, 256, 96, eval_win)
                + m.eval_response_bpb(ja_va, 256, 96, eval_win)
                + m.eval_response_bpb(cd_va, 256, 96, eval_win))
                / 3.0;
            println!("  XOR-SFT {} | {:.4}", lbl, v);
        }
        for &(lbl, static_mult, dyn_sqrt) in &[
            ("Token-Accum (>=5052B, 2.0x Oracle) ", 2.0f32, false),
            ("Token-Accum (>=5052B, Sqrt(M_acc)) ", 1.0f32, true),
        ] {
            backend::clear_pool();
            let mut m = base_x.clone_weights();
            let mut acc_bufs: Vec<Buf> = Vec::new();
            m.for_each_param_mut(|p| acc_bufs.push(Buf::zeros(p.len())));
            let mut acc_toks = 0usize;
            let mut seen_start = 0usize;
            let mut seen = 0usize;
            for (bi, sb) in stream_x.iter().enumerate() {
                if bi % 32 == 0 {
                    backend::clear_pool();
                }
                if acc_toks == 0 {
                    seen_start = seen;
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
                if acc_toks >= 5052 || bi + 1 == stream_x.len() {
                    let inv = 1.0f32 / (acc_toks as f32);
                    let mut idx2 = 0usize;
                    m.for_each_param_mut(|p| {
                        p.g.zero_fill();
                        p.g = backend::axpy(&p.g, &acc_bufs[idx2], inv);
                        acc_bufs[idx2].zero_fill();
                        idx2 += 1;
                    });
                    let frac = seen_start as f32 / tot_act_x as f32;
                    let cos_lr = if frac < 0.06 {
                        2.5e-4 * (frac / 0.06).max(0.15)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let mult = if dyn_sqrt {
                        ((acc_toks as f32) / m_ref_exact).sqrt()
                    } else {
                        static_mult
                    };
                    let _ = m.apply_optimizer(cos_lr * mult, 0.05, OptKind::NorMuon, 1.0, false);
                    acc_toks = 0;
                }
            }
            drop(acc_bufs);
            let v = (m.eval_response_bpb(en_val, 256, 96, eval_win)
                + m.eval_response_bpb(ja_va, 256, 96, eval_win)
                + m.eval_response_bpb(cd_va, 256, 96, eval_win))
                / 3.0;
            println!("  XOR-SFT {} | {:.4}", lbl, v);
        }
        let _ = io::stdout().flush();
    }

    println!("\n  --- 10-Seed SFT Summary (Seeds 20261214..20261223) ---");
    for (ci, &(lbl, _, _)) in direct_sft.iter().enumerate() {
        let (mu, sd) = mean_std(&s10_direct[ci]);
        println!(
            "  {} | {:.4} +/- {:.4}  (seeds: {:?})",
            lbl, mu, sd, s10_direct[ci]
        );
    }
    for (ai, &(lbl, _, _, _)) in accum_sft.iter().enumerate() {
        let (mu, sd) = mean_std(&s10_accum[ai]);
        println!(
            "  {} | {:.4} +/- {:.4}  (seeds: {:?})",
            lbl, mu, sd, s10_accum[ai]
        );
    }
    let rc_sc = &s10_direct[3];
    let t_crit_9 = 2.262157f32;
    for &(name, other) in &[
        ("RC-Muon vs NorMuon Static 1.0x         ", &s10_direct[0]),
        ("RC-Muon vs NorMuon Dynamic Sqrt        ", &s10_direct[1]),
        ("RC-Muon vs Token-Accum 2.0x Oracle     ", &s10_accum[1]),
        ("RC-Muon vs Token-Accum + Sqrt(M_acc)   ", &s10_accum[2]),
        ("RC-Muon vs Data-Clock Only (Abl: mu=1) ", &s10_direct[2]),
    ] {
        let (d_mu, d_sd, d_se, t_val) = paired_stats(rc_sc, other);
        let wins = rc_sc
            .iter()
            .zip(other.iter())
            .filter(|(&a, &b)| a < b)
            .count();
        println!(
            "  [10-Seed Paired] {} | d={:+.4} +/- {:.4} (SE={:.4}) | t(9)={:+.3} | 95% CI=[{:+.4}, {:+.4}] | wins={}/10",
            name, d_mu, d_sd, d_se, t_val, d_mu - t_crit_9 * d_se, d_mu + t_crit_9 * d_se, wins
        );
    }
    println!("\n[REV6 AUDIT COMPLETE]");
    let _ = io::stdout().flush();
}
