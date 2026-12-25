#[allow(unused_imports)]
use super::*;

pub(crate) fn run_rev7_audit(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win_pr = 128usize; // 32 KiB EN + 32 KiB JA = 64 KiB duplicate-free prose
    let eval_win_cd = 512usize; // 128 KiB Code strided across 4.01 MiB (165 disjoint held-out crates)
    let eta_star = 2.00e-3f32;
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;

    println!(
        "\n[REV7 CORPUS TELEMETRY] train=({:.2}M, {:.2}M, {:.2}M) | val=(EN={} KiB [{}w], JA={} KiB [{}w], Code={} KiB -> eval {} KiB [{}w])",
        corpora[0].len() as f64 / 1048576.0,
        corpora[1].len() as f64 / 1048576.0,
        corpora[2].len() as f64 / 1048576.0,
        en_val.len() / 1024, eval_win_pr,
        ja_va.len() / 1024, eval_win_pr,
        cd_va.len() / 1024, (eval_win_cd * seq_len) / 1024, eval_win_cd,
    );
    let _ = io::stdout().flush();

    // =========================================================================
    // REV7-A: 10-STREAM-SEED FORENSICS ON CRATE-DEDUPED DISJOINT CODE CORPUS
    // =========================================================================
    println!("\n==========================================================================================");
    println!(
        "  REV7 PART A: STREAM-SEED DISPERSION ON CRATE-DISJOINT CORPUS (FIXED INIT 20261214)"
    );
    println!("==========================================================================================");
    let mut stream_cases: Vec<(String, u64)> = vec![
        ("orig_20261214".into(), 20261214),
        ("orig_20261215".into(), 20261215),
        ("orig_20261216".into(), 20261216),
        ("xor_A5A55A5A ".into(), 20261214 ^ 0xA5A5_5A5A),
    ];
    for k in 0..6u64 {
        stream_cases.push((format!("indep_sm64_{:02}", k), splitmix64(2026_5000 + k)));
    }
    let (mut st_all, mut st_pr, mut st_en, mut st_ja, mut st_cd) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (lbl, ssd) in &stream_cases {
        let mut rng_st = Rng::new(*ssd);
        let mut sx = Vec::with_capacity(total_bytes);
        let mut sy = Vec::with_capacity(total_bytes);
        for _ in 0..total_tiles {
            let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_st);
            sx.extend_from_slice(&tx);
            sy.extend_from_slice(&ty);
        }
        backend::clear_pool();
        let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        for st in 0..total_tiles {
            if st % 64 == 0 {
                backend::clear_pool();
            }
            let bo = st * tile_bytes;
            let frac = bo as f32 / total_bytes as f32;
            let cos_lr = if frac < 0.08 {
                eta_star * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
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
        let en = m.eval_bpb(en_val, 256, eval_win_pr);
        let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
        let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
        let pr = 0.5 * (en + ja);
        let all = (en + ja + cd) / 3.0;
        println!(
            "  {} | All={:.4} | Prose={:.4} (EN={:.4} JA={:.4}) | Code={:.4}",
            lbl, all, pr, en, ja, cd
        );
        let _ = io::stdout().flush();
        st_all.push(all);
        st_pr.push(pr);
        st_en.push(en);
        st_ja.push(ja);
        st_cd.push(cd);
    }
    let (ma, sa) = mean_std(&st_all);
    let (mp, sp) = mean_std(&st_pr);
    let (me, se) = mean_std(&st_en);
    let (mj, sj) = mean_std(&st_ja);
    let (mc, sc) = mean_std(&st_cd);
    println!(
        "  [10-Stream Disjoint Summary] All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} (EN={:.4}+/-{:.4}, JA={:.4}+/-{:.4}) | Code={:.4}+/-{:.4}",
        ma, sa, mp, sp, me, se, mj, sj, mc, sc
    );
    let _ = io::stdout().flush();

    // =========================================================================
    // REV7-B: 4-TILE HIGH-LR SINGLE-RUN DISPERSION (5x Static 2.00x vs 5x Dynamic Sqrt)
    // =========================================================================
    println!("\n==========================================================================================");
    println!(
        "  REV7 PART B: 4-TILE HIGH-LR REPEAT DISPERSION & STATIC 2.00x vs DYNAMIC SQRT CHECK"
    );
    println!("==========================================================================================");
    {
        let mut rng_s1 = Rng::new(20261214);
        let mut sx1 = Vec::with_capacity(total_bytes);
        let mut sy1 = Vec::with_capacity(total_bytes);
        for _ in 0..total_tiles {
            let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_s1);
            sx1.extend_from_slice(&tx);
            sy1.extend_from_slice(&ty);
        }
        let (mut rep_2x_all, mut rep_2x_pr, mut rep_sq_all, mut rep_sq_pr) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &(tag, rule, is_sq) in &[
            ("Static 2.00x", DynRule::Static(2.00), false),
            ("Dynamic Sqrt", DynRule::SqrtDtau, true),
        ] {
            for r in 0..5 {
                backend::clear_pool();
                let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
                let step_b = 4 * tile_bytes;
                for st in 0..100 {
                    if st % 25 == 0 {
                        backend::clear_pool();
                    }
                    let bo = st * step_b;
                    let frac = bo as f32 / total_bytes as f32;
                    let cos_lr = if frac < 0.08 {
                        eta_star * (frac / 0.08).max(0.1)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let eff_lr = eval_rule_lr(cos_lr, 4.0, rule);
                    let _ = m.train_step_full(
                        &sx1[bo..bo + step_b],
                        &sy1[bo..bo + step_b],
                        4 * tile_b,
                        seq_len,
                        eff_lr,
                        0.05,
                        OptKind::NorMuon,
                        4.0,
                        false,
                    );
                }
                let en = m.eval_bpb(en_val, 256, eval_win_pr);
                let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
                let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
                let pr = 0.5 * (en + ja);
                let all = (en + ja + cd) / 3.0;
                println!(
                    "  4T {} Repeat #{} | All={:.4} | Prose={:.4} (EN={:.4} JA={:.4}) | Code={:.4}",
                    tag,
                    r + 1,
                    all,
                    pr,
                    en,
                    ja,
                    cd
                );
                let _ = io::stdout().flush();
                if is_sq {
                    rep_sq_all.push(all);
                    rep_sq_pr.push(pr);
                } else {
                    rep_2x_all.push(all);
                    rep_2x_pr.push(pr);
                }
            }
        }
        let mut pooled_all = rep_2x_all.clone();
        pooled_all.extend_from_slice(&rep_sq_all);
        let mut pooled_pr = rep_2x_pr.clone();
        pooled_pr.extend_from_slice(&rep_sq_pr);
        let (m2, s2) = mean_std(&rep_2x_all);
        let (ms, ss) = mean_std(&rep_sq_all);
        let (mp_a, sp_a) = mean_std(&pooled_all);
        let (mp_p, sp_p) = mean_std(&pooled_pr);
        println!(
            "  [4-Tile Repeat Summary] Static2x={:.4}+/-{:.4} | DynSqrt={:.4}+/-{:.4} | Pooled(N=10) All={:.4}+/-{:.4} (sqrt2*sd={:.4}) | Prose={:.4}+/-{:.4} (sqrt2*sd={:.4})",
            m2,
            s2,
            ms,
            ss,
            mp_a,
            sp_a,
            std::f32::consts::SQRT_2 * sp_a,
            mp_p,
            sp_p,
            std::f32::consts::SQRT_2 * sp_p
        );
        let _ = io::stdout().flush();
    }

    // =========================================================================
    // REV7-C: SUITE 1 (3 SEEDS + XOR STREAM, ALL ROWS INDEPENDENT, FIXED-ORDER KERNEL)
    // =========================================================================
    println!("\n==========================================================================================");
    println!("  REV7 PART C: SUITE 1 (3 PAIRED SEEDS + XOR STREAM, ALL ROWS INDEPENDENT)");
    println!("==========================================================================================");
    {
        let seeds3 = [20261214u64, 20261215, 20261216];
        let mut streams3: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(4);
        for &sd in &[20261214u64, 20261215, 20261216, 20261214 ^ 0xA5A5_5A5A] {
            let mut r = Rng::new(sd);
            let mut sx = Vec::with_capacity(total_bytes);
            let mut sy = Vec::with_capacity(total_bytes);
            for _ in 0..total_tiles {
                let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut r);
                sx.extend_from_slice(&tx);
                sy.extend_from_slice(&ty);
            }
            streams3.push((sx, sy));
        }

        println!("\n  --- [Suite 1A] 1-Tile (400 steps, dtau=1.0, 3 Seeds + XOR) ---");
        for &(lbl, opt) in &[
            ("NorMuon Static 1.00x eta*(1)       ", OptKind::NorMuon),
            ("DC-Muon Only (Abl: mu=1, rc=7)     ", OptKind::RcMuon(7)),
            ("Canonical RC-Muon (alpha=1/2, rc=8)", OptKind::RcMuon(8)),
            ("RC-Muon + Opt Persistence (rc=5)   ", OptKind::RcMuon(5)),
        ] {
            let (mut va, mut vp, mut vc) = (Vec::new(), Vec::new(), Vec::new());
            let mut xor_res = (0.0f32, 0.0f32, 0.0f32);
            for si in 0..4 {
                let sd_init = if si < 3 { seeds3[si] } else { 20261214 };
                backend::clear_pool();
                let mut m = DenseTransformer::new(384, 6, 6, 1024, sd_init);
                let (sx, sy) = &streams3[si];
                for st in 0..total_tiles {
                    if st % 64 == 0 {
                        backend::clear_pool();
                    }
                    let bo = st * tile_bytes;
                    let frac = bo as f32 / total_bytes as f32;
                    let cos_lr = if frac < 0.08 {
                        eta_star * (frac / 0.08).max(0.1)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let _ = m.train_step_full(
                        &sx[bo..bo + tile_bytes],
                        &sy[bo..bo + tile_bytes],
                        tile_b,
                        seq_len,
                        cos_lr,
                        0.05,
                        opt,
                        1.0,
                        false,
                    );
                }
                let en = m.eval_bpb(en_val, 256, eval_win_pr);
                let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
                let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
                let pr = 0.5 * (en + ja);
                let all = (en + ja + cd) / 3.0;
                if si < 3 {
                    va.push(all);
                    vp.push(pr);
                    vc.push(cd);
                } else {
                    xor_res = (all, pr, cd);
                }
            }
            let (ma, sa) = mean_std(&va);
            let (mp, sp) = mean_std(&vp);
            println!(
                "  {} | All={:.4}+/-{:.4} {:?} | Prose={:.4}+/-{:.4} {:?} | Code={:?} | XOR=(All={:.4}, Pr={:.4}, Cd={:.4})",
                lbl, ma, sa, va, mp, sp, vp, vc, xor_res.0, xor_res.1, xor_res.2
            );
            let _ = io::stdout().flush();
        }

        let r1_cells: &[(&str, OptKind, DynRule)] = &[
            (
                "NorMuon Static 1.00x eta*(1)       ",
                OptKind::NorMuon,
                DynRule::Static(1.00),
            ),
            (
                "NorMuon Static 1.50x               ",
                OptKind::NorMuon,
                DynRule::Static(1.50),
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
                "NorMuon Dynamic Lin(dtau)*eta*(1)  ",
                OptKind::NorMuon,
                DynRule::LinearDtau,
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
            (
                "RC-Muon + Opt Persistence (rc=5)   ",
                OptKind::RcMuon(5),
                DynRule::Static(1.00),
            ),
        ];
        for &(reg_lbl, sched) in &[
            (
                "[Suite 1B] 4-Tile Packed (100 steps, dtau=4.0, 3 Seeds + XOR)",
                &[4usize][..],
            ),
            (
                "[Suite 1C] Multi-Rate [1t,4t,2t,3t] (160 steps, 3 Seeds + XOR)",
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
                let (mut va, mut vp, mut vc) = (Vec::new(), Vec::new(), Vec::new());
                let mut xor_res = (0.0f32, 0.0f32, 0.0f32);
                let (mut sm_m, mut sm_s, mut cnt_t) = (0.0f32, 0.0f32, 0usize);
                for si in 0..4 {
                    let sd_init = if si < 3 { seeds3[si] } else { 20261214 };
                    backend::clear_pool();
                    let mut m = DenseTransformer::new(384, 6, 6, 1024, sd_init);
                    let (sx, sy) = &streams3[si];
                    let mut bo = 0usize;
                    for (sti, &nt) in step_tiles.iter().enumerate() {
                        if sti % 32 == 0 {
                            backend::clear_pool();
                        }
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
                        let rd = si < 3 && matches!(opt, OptKind::RcMuon(_)) && nt == 4;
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
                            sm_m += tm.0;
                            sm_s += tm.1;
                            cnt_t += 1;
                        }
                        bo += sb;
                    }
                    let en = m.eval_bpb(en_val, 256, eval_win_pr);
                    let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
                    let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
                    let pr = 0.5 * (en + ja);
                    let all = (en + ja + cd) / 3.0;
                    if si < 3 {
                        va.push(all);
                        vp.push(pr);
                        vc.push(cd);
                    } else {
                        xor_res = (all, pr, cd);
                    }
                }
                let (ma, sa) = mean_std(&va);
                let (mp, sp) = mean_std(&vp);
                let tnote = if cnt_t > 0 {
                    format!(
                        " [4T_mu=x{:.3}, snr={:.3}]",
                        sm_m / cnt_t as f32,
                        sm_s / cnt_t as f32
                    )
                } else {
                    String::new()
                };
                println!(
                    "  {} | All={:.4}+/-{:.4} {:?} | Prose={:.4}+/-{:.4} {:?} | Code={:?} | XOR=(All={:.4}, Pr={:.4}, Cd={:.4}){}",
                    lbl, ma, sa, va, mp, sp, vp, vc, xor_res.0, xor_res.1, xor_res.2, tnote
                );
                let _ = io::stdout().flush();
            }
        }
    }

    // =========================================================================
    // REV7-D: SUITE 3 SPARSE MoE (5 PAIRED SEEDS, CLEAN CRATE-DISJOINT CODE FORGETTING)
    // =========================================================================
    println!("\n==========================================================================================");
    println!("  REV7 PART D: SUITE 3 SPARSE MoE (5 PAIRED SEEDS 20261214..20261218, CRATE-DISJOINT CODE)");
    println!("==========================================================================================");
    {
        let seeds5 = [20261214u64, 20261215, 20261216, 20261217, 20261218];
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
                "Canonical RC-Muon (rc=8, 1024 B)   ",
                OptKind::RcMuon(8),
                DynRule::Static(1.0),
                1024.0,
            ),
            (
                "RC-Muon + Opt Persistence (rc=5)   ",
                OptKind::RcMuon(5),
                DynRule::Static(1.0),
                1024.0,
            ),
        ];
        let mut moe_all: Vec<Vec<f32>> = vec![Vec::new(); moe_cells.len()];
        let mut moe_pr: Vec<Vec<f32>> = vec![Vec::new(); moe_cells.len()];
        let mut moe_cd: Vec<Vec<f32>> = vec![Vec::new(); moe_cells.len()];
        let mut moe_fg: Vec<Vec<f32>> = vec![Vec::new(); moe_cells.len()];
        let mut moe_sec: Vec<f64> = vec![0.0; moe_cells.len()];
        let (mut b_all_v, mut b_pr_v, mut b_cd_v) = (Vec::new(), Vec::new(), Vec::new());

        for &sd in &seeds5 {
            backend::clear_pool();
            let mut moe_base = SparseMoeTransformer::new(256, 4, 4, 384, sd);
            let mut rng_mb = Rng::new(sd ^ 0x5552026);
            for st in 0..300 {
                if st % 50 == 0 {
                    backend::clear_pool();
                }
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
            let b_en = moe_base.eval_bpb(en_val, 256, eval_win_pr);
            let b_ja = moe_base.eval_bpb(ja_va, 256, eval_win_pr);
            let b_cd = moe_base.eval_bpb(cd_va, 256, eval_win_cd);
            b_all_v.push((b_en + b_ja + b_cd) / 3.0);
            b_pr_v.push(0.5 * (b_en + b_ja));
            b_cd_v.push(b_cd);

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
                backend::sync();
                let t0 = Instant::now();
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
                backend::sync();
                // Scale single-seed 120-tile time to 300-tile equivalent (x2.5) to match Table 4's 300-tile timing column
                moe_sec[ci] += t0.elapsed().as_secs_f64() * 2.5 / (seeds5.len() as f64);
                let en = m.eval_bpb(en_val, 256, eval_win_pr);
                let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
                let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
                moe_all[ci].push((en + ja + cd) / 3.0);
                moe_pr[ci].push(0.5 * (en + ja));
                moe_cd[ci].push(cd);
                moe_fg[ci].push(cd - b_cd);
            }
        }
        let (ba, bas) = mean_std(&b_all_v);
        let (bp, bps) = mean_std(&b_pr_v);
        let (bc, bcs) = mean_std(&b_cd_v);
        println!("  [300-Step Pretrained MoE Base (5s)] | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Code={:.4}+/-{:.4}", ba, bas, bp, bps, bc, bcs);
        for (ci, &(lbl, _, _, _)) in moe_cells.iter().enumerate() {
            let (ma, sa) = mean_std(&moe_all[ci]);
            let (mp, sp) = mean_std(&moe_pr[ci]);
            let (mc, sc) = mean_std(&moe_cd[ci]);
            let (mf, sf) = mean_std(&moe_fg[ci]);
            println!(
                "  {} | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Code={:.4}+/-{:.4} | Forget={:+.4}+/-{:.4} ({:.1}s) | fg_seeds={:?} | pr_seeds={:?} | all_seeds={:?}",
                lbl, ma, sa, mp, sp, mc, sc, mf, sf, moe_sec[ci], moe_fg[ci], moe_pr[ci], moe_all[ci]
            );
            let _ = io::stdout().flush();
        }
    }

    // =========================================================================
    // REV7-E: SUITE 2 10-SEED PAIRED SFT (ALL 11 ROWS + EN/JA PROSE & CODE BREAKDOWN + XOR)
    // =========================================================================
    println!("\n==========================================================================================");
    println!("  REV7 PART E: 10-SEED PAIRED SFT ON CRATE-DISJOINT CORPUS (ALL & EN+JA PROSE)");
    println!("==========================================================================================");
    {
        let specs: [(usize, usize); 4] = [(1, 230), (4, 38), (1, 225), (2, 89)];
        let m_ref_exact = 5052.0f32;
        let seeds10: [u64; 10] = [
            20261214, 20261215, 20261216, 20261217, 20261218, 20261219, 20261220, 20261221,
            20261222, 20261223,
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
                "NorMuon Dynamic Linear(M_act/5052) (160 st)      ",
                OptKind::NorMuon,
                DynRule::LinearDtau,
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
            (
                "Token-Accum (>=40416 B, 40 st, 3.0x Oracle LR)   ",
                40416,
                3.0,
                false,
            ),
        ];
        let mut s10_dir_all: Vec<Vec<f32>> = vec![Vec::new(); direct_sft.len()];
        let mut s10_dir_pr: Vec<Vec<f32>> = vec![Vec::new(); direct_sft.len()];
        let mut s10_acc_all: Vec<Vec<f32>> = vec![Vec::new(); accum_sft.len()];
        let mut s10_acc_pr: Vec<Vec<f32>> = vec![Vec::new(); accum_sft.len()];
        let mut base10_all = Vec::new();
        let mut base10_pr = Vec::new();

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
            {
                let be = base_m.eval_response_bpb(en_val, 256, 96, eval_win_pr);
                let bj = base_m.eval_response_bpb(ja_va, 256, 96, eval_win_pr);
                let bc = base_m.eval_response_bpb(cd_va, 256, 96, eval_win_cd);
                base10_all.push((be + bj + bc) / 3.0);
                base10_pr.push(0.5 * (be + bj));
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
                let en = m.eval_response_bpb(en_val, 256, 96, eval_win_pr);
                let ja = m.eval_response_bpb(ja_va, 256, 96, eval_win_pr);
                let cd = m.eval_response_bpb(cd_va, 256, 96, eval_win_cd);
                s10_dir_all[ci].push((en + ja + cd) / 3.0);
                s10_dir_pr[ci].push(0.5 * (en + ja));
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
                        let _ =
                            m.apply_optimizer(cos_lr * mult, 0.05, OptKind::NorMuon, 1.0, false);
                        acc_toks = 0;
                    }
                }
                drop(acc_bufs);
                let en = m.eval_response_bpb(en_val, 256, 96, eval_win_pr);
                let ja = m.eval_response_bpb(ja_va, 256, 96, eval_win_pr);
                let cd = m.eval_response_bpb(cd_va, 256, 96, eval_win_cd);
                s10_acc_all[ai].push((en + ja + cd) / 3.0);
                s10_acc_pr[ai].push(0.5 * (en + ja));
            }
            println!(
                "  [Seed {:2}/10 ({})] All: 1x={:.4} Accum2x={:.4} AccumSqrt={:.4} DC={:.4} RC={:.4} | Prose: 1x={:.4} AccumSqrt={:.4} RC={:.4}",
                s_idx + 1, sd,
                s10_dir_all[0][s_idx], s10_acc_all[1][s_idx], s10_acc_all[2][s_idx], s10_dir_all[3][s_idx], s10_dir_all[4][s_idx],
                s10_dir_pr[0][s_idx], s10_acc_pr[2][s_idx], s10_dir_pr[4][s_idx]
            );
            let _ = io::stdout().flush();
        }

        let (ba, bas) = mean_std(&base10_all);
        let (bp, bps) = mean_std(&base10_pr);
        println!(
            "\n  [10-Seed 400st Base Pre-SFT] All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4}",
            ba, bas, bp, bps
        );
        println!("\n  --- 10-Seed SFT Summary (All & EN+JA Prose) ---");
        for (ci, &(lbl, _, _)) in direct_sft.iter().enumerate() {
            let (ma, sa) = mean_std(&s10_dir_all[ci]);
            let (mp, sp) = mean_std(&s10_dir_pr[ci]);
            println!(
                "  {} | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | all_seeds={:?} | pr_seeds={:?}",
                lbl, ma, sa, mp, sp, s10_dir_all[ci], s10_dir_pr[ci]
            );
        }
        for (ai, &(lbl, _, _, _)) in accum_sft.iter().enumerate() {
            let (ma, sa) = mean_std(&s10_acc_all[ai]);
            let (mp, sp) = mean_std(&s10_acc_pr[ai]);
            println!(
                "  {} | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | all_seeds={:?} | pr_seeds={:?}",
                lbl, ma, sa, mp, sp, s10_acc_all[ai], s10_acc_pr[ai]
            );
        }
    }

    println!("\n[REV7 AUDIT COMPLETE]");
    let _ = io::stdout().flush();
}

pub(crate) fn parse_json_str_at(bytes: &[u8], mut i: usize) -> Option<(String, usize)> {
    if i >= bytes.len() || bytes[i] != b'"' {
        return None;
    }
    i += 1;
    let mut out = Vec::with_capacity(128);
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'"' {
            return Some((String::from_utf8_lossy(&out).into_owned(), i + 1));
        }
        if c == b'\\' {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                b'"' => {
                    out.push(b'"');
                    i += 1;
                }
                b'\\' => {
                    out.push(b'\\');
                    i += 1;
                }
                b'/' => {
                    out.push(b'/');
                    i += 1;
                }
                b'b' => {
                    out.push(8);
                    i += 1;
                }
                b'f' => {
                    out.push(12);
                    i += 1;
                }
                b'n' => {
                    out.push(b'\n');
                    i += 1;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 1;
                }
                b't' => {
                    out.push(b'\t');
                    i += 1;
                }
                b'u' => {
                    if i + 4 < bytes.len() {
                        if let Ok(hex_s) = std::str::from_utf8(&bytes[i + 1..i + 5]) {
                            if let Ok(cp) = u16::from_str_radix(hex_s, 16) {
                                i += 5;
                                let mut ch_u32 = cp as u32;
                                if (0xD800..=0xDBFF).contains(&cp)
                                    && i + 5 < bytes.len()
                                    && bytes[i] == b'\\'
                                    && bytes[i + 1] == b'u'
                                {
                                    if let Ok(h2) = std::str::from_utf8(&bytes[i + 2..i + 6]) {
                                        if let Ok(cp2) = u16::from_str_radix(h2, 16) {
                                            if (0xDC00..=0xDFFF).contains(&cp2) {
                                                ch_u32 = 0x10000
                                                    + (((cp - 0xD800) as u32) << 10)
                                                    + ((cp2 - 0xDC00) as u32);
                                                i += 6;
                                            }
                                        }
                                    }
                                }
                                if let Some(ch) = char::from_u32(ch_u32) {
                                    let mut u8b = [0u8; 4];
                                    out.extend_from_slice(ch.encode_utf8(&mut u8b).as_bytes());
                                    continue;
                                }
                            }
                        }
                    }
                    i += 1;
                }
                other => {
                    out.push(other);
                    i += 1;
                }
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    None
}

pub(crate) fn trunc_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut e = max_bytes;
    while e > 0 && !s.is_char_boundary(e) {
        e -= 1;
    }
    &s[..e]
}

pub(crate) fn load_dolly_sft_splits(
    path: &str,
    seq_len: usize,
) -> (
    Vec<(Vec<usize>, Vec<usize>, Vec<usize>)>, // short train
    Vec<(Vec<usize>, Vec<usize>, Vec<usize>)>, // med train
    Vec<(Vec<usize>, Vec<usize>, Vec<usize>)>, // long train
    Vec<(Vec<usize>, Vec<usize>, Vec<usize>)>, // disjoint held-out val (512 windows)
) {
    let raw = std::fs::read(path).expect("failed to read data/raw_01m/dolly_15k_ja.json");
    let mut seen_hashes = std::collections::HashSet::new();
    let mut all_recs: Vec<(Vec<usize>, Vec<usize>, Vec<usize>)> = Vec::with_capacity(15000);
    let mut i = 0usize;
    while i < raw.len() {
        if raw[i] != b'{' {
            i += 1;
            continue;
        }
        i += 1;
        let (mut inst, mut inp, mut out_s) = (String::new(), String::new(), String::new());
        while i < raw.len() {
            while i < raw.len() && matches!(raw[i], b' ' | b'\n' | b'\r' | b'\t' | b',') {
                i += 1;
            }
            if i >= raw.len() || raw[i] == b'}' {
                i += 1;
                break;
            }
            if raw[i] == b'"' {
                if let Some((key, next_i)) = parse_json_str_at(&raw, i) {
                    i = next_i;
                    while i < raw.len() && matches!(raw[i], b' ' | b'\n' | b'\r' | b'\t' | b':') {
                        i += 1;
                    }
                    if i < raw.len() && raw[i] == b'"' {
                        if let Some((val, after_v)) = parse_json_str_at(&raw, i) {
                            i = after_v;
                            match key.as_str() {
                                "instruction" => inst = val,
                                "input" => inp = val,
                                "output" => out_s = val,
                                _ => {}
                            }
                            continue;
                        }
                    }
                }
            }
            i += 1;
        }
        let inst_t = inst.trim();
        let inp_t = inp.trim();
        let out_t = out_s.trim();
        if inst_t.len() < 4 || out_t.len() < 2 {
            continue;
        }
        // FNV-1a 64-bit deduplication across prompt + response
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in inst_t
            .as_bytes()
            .iter()
            .chain(b"\0")
            .chain(out_t.as_bytes())
        {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        if !seen_hashes.insert(h) {
            continue;
        }
        let user_hdr = "<|user|>\n";
        let asst_tag = "\n<|assistant|>\n";
        let end_tag = "\n<|end|>";
        let resp_body = trunc_utf8_prefix(out_t, seq_len - 44);
        let resp_full = format!("{}{}", resp_body, end_tag);
        let resp_len = resp_full.len();
        if resp_len < 10 || resp_len > seq_len - 24 {
            continue;
        }
        let max_p_total = (seq_len + 1 - resp_len).min(seq_len - 10);
        let ovh = user_hdr.len() + asst_tag.len();
        if max_p_total <= ovh + 4 {
            continue;
        }
        let p_body_raw = if inp_t.is_empty() {
            inst_t.to_string()
        } else {
            format!("{}\n{}", inst_t, inp_t)
        };
        let p_body = trunc_utf8_prefix(&p_body_raw, max_p_total - ovh);
        let prompt_full = format!("{}{}{}", user_hdr, p_body, asst_tag);
        let p_len = prompt_full.len();
        assert!(p_len >= ovh && p_len + resp_len <= seq_len + 1);
        let mut buf = vec![0u8; seq_len + 1];
        buf[..p_len].copy_from_slice(prompt_full.as_bytes());
        buf[p_len..p_len + resp_len].copy_from_slice(resp_full.as_bytes());
        let mut wx = Vec::with_capacity(seq_len);
        let mut wy = Vec::with_capacity(seq_len);
        for k in 0..seq_len {
            wx.push(buf[k] as usize);
            wy.push(buf[k + 1] as usize);
        }
        // Positions predicting exclusively `<|assistant|>` response + `<|end|>` (prompt & right-pad masked w_i = 0)
        let act_start = p_len - 1;
        let act_end = (p_len - 1 + resp_len).min(seq_len);
        let wact: Vec<usize> = (act_start..act_end).collect();
        if wact.len() >= 10 {
            all_recs.push((wx, wy, wact));
        }
    }
    let (mut sh_tr, mut md_tr, mut lg_tr, mut va_out) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (idx, rec) in all_recs.into_iter().enumerate() {
        if idx % 10 == 0 && va_out.len() < 512 {
            va_out.push(rec);
        } else {
            let al = rec.2.len();
            if al <= 56 {
                sh_tr.push(rec);
            } else if al <= 148 {
                md_tr.push(rec);
            } else {
                lg_tr.push(rec);
            }
        }
    }
    (sh_tr, md_tr, lg_tr, va_out)
}

pub(crate) fn paired_t_ci(ref_v: &[f32], row_v: &[f32]) -> (f64, f64, f64, f64, f64, usize) {
    let n = ref_v.len().min(row_v.len());
    assert!(n >= 2);
    let diffs: Vec<f64> = (0..n)
        .map(|i| (ref_v[i] as f64) - (row_v[i] as f64))
        .collect();
    let mean = diffs.iter().sum::<f64>() / (n as f64);
    let var = diffs.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / ((n - 1) as f64);
    let sd = var.sqrt();
    let se = sd / (n as f64).sqrt();
    let t = if se > 1e-15 { mean / se } else { 0.0 };
    let t_crit = match n - 1 {
        2 => 4.3026527,
        4 => 2.7764451,
        9 => 2.2621572,
        _ => 2.0,
    };
    let wins = diffs.iter().filter(|&&d| d < 0.0).count();
    (mean, sd, t, mean - t_crit * se, mean + t_crit * se, wins)
}
