#[allow(unused_imports)]
use super::*;

pub(crate) fn run_rev9_audit(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win_pr = 128usize;
    let eval_win_cd = 512usize;
    let eta_star = 2.00e-3f32;
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;

    // =========================================================================
    // REV9 PART 1A: SUITE 1C MULTI-RATE [1t,4t,2t,3t] (mean dtau=2.5, 3 Paired Seeds)
    //   Comparing against verified Rev 8 Canonical RC-Muon:
    //   All=[2.286374, 2.2751489, 2.2905052], Prose=[2.396305, 2.3882506, 2.3986568]
    // =========================================================================
    println!("\n==========================================================================================");
    println!("  REV9 PART 1A: SUITE 1C MULTI-RATE [1t,4t,2t,3t] (mean dtau=2.5) STATIC MEAN-CLOCK VS DYNAMIC");
    println!("==========================================================================================");
    {
        let rc_ref_all: [f32; 3] = [2.286374, 2.2751489, 2.2905052];
        let rc_ref_pr: [f32; 3] = [2.396305, 2.3882506, 2.3986568];
        let seeds3 = [20261214u64, 20261215, 20261216];
        let mut streams3: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(3);
        for &sd in &seeds3 {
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

        let sched = [1usize, 4, 2, 3];
        let mut step_tiles = Vec::new();
        let (mut acc, mut idx) = (0usize, 0usize);
        while acc < total_tiles {
            let nt = sched[idx % sched.len()].min(total_tiles - acc);
            step_tiles.push(nt);
            acc += nt;
            idx += 1;
        }

        let cells: &[(&str, OptKind, f32, Option<f32>)] = &[
            (
                "Malladi Static Mean-dtau=2.5 (beta^2.5,Sqrt) ",
                OptKind::RcMuon(8),
                1.00,
                Some(2.5),
            ),
            (
                "Static Mean-dtau=2.5 Clock-Only (beta^2.5,1x)",
                OptKind::RcMuon(7),
                1.00,
                Some(2.5),
            ),
            (
                "2D-Only Dynamic Clock + Sqrt (live, rc=19)   ",
                OptKind::RcMuon(19),
                1.00,
                None,
            ),
        ];

        for &(lbl, opt, lr_mult, fixed_dt) in cells {
            let (mut va, mut vp) = (Vec::new(), Vec::new());
            for si in 0..3 {
                backend::clear_pool();
                let mut m = DenseTransformer::new(384, 6, 6, 1024, seeds3[si]);
                let (sx, sy) = &streams3[si];
                let mut bo = 0usize;
                for &nt in step_tiles.iter() {
                    let sb = nt * tile_bytes;
                    let frac = bo as f32 / total_bytes as f32;
                    let cos_lr = if frac < 0.08 {
                        eta_star * (frac / 0.08).max(0.1)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let dtau_pass = fixed_dt.unwrap_or(nt as f32);
                    let _ = m.train_step_full(
                        &sx[bo..bo + sb],
                        &sy[bo..bo + sb],
                        nt * tile_b,
                        seq_len,
                        cos_lr * lr_mult,
                        0.05,
                        opt,
                        dtau_pass,
                        false,
                    );
                    bo += sb;
                }
                let en = m.eval_bpb(en_val, 256, eval_win_pr);
                let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
                let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
                va.push((en + ja + cd) / 3.0);
                vp.push(0.5 * (en + ja));
            }
            let (ma, sa) = mean_std(&va);
            let (mp, sp) = mean_std(&vp);
            let (da, sda, ta, cia_l, cia_h, wa) = paired_t_ci(&rc_ref_all, &va);
            let (dp, _, tp, cip_l, cip_h, wp) = paired_t_ci(&rc_ref_pr, &vp);
            println!(
                "  {} | All={:.4}+/-{:.4} {:?} | Prose={:.4}+/-{:.4} | RC-Row All d={:+.4}+/-{:.4} t(2)={:+.2} [{:+.4},{:+.4}]({}/3) | Pr d={:+.4} t={:+.2} [{:+.4},{:+.4}]({}/3)",
                lbl, ma, sa, va, mp, sp, da, sda, ta, cia_l, cia_h, wa, dp, tp, cip_l, cip_h, wp
            );
            let _ = io::stdout().flush();
        }
    }

    // =========================================================================
    // REV9 PART 1B: SUITE 2A & SUITE 2B DOLLY-15K JA (5 Paired Seeds 20261214..18)
    //   Static Mean-dtau Matched (Pretrain-cal) + Token-Sum+Sqrt Gen192K Retention
    // =========================================================================
    println!("\n==========================================================================================");
    println!(
        "  REV9 PART 1B: SUITE 2A & 2B DOLLY-15K JA (5 PAIRED SEEDS) STATIC MEAN-CLOCK & Gen192K"
    );
    println!("==========================================================================================");
    {
        let rc_2a_ref: [f32; 5] = [2.1232786, 2.1102588, 2.1184132, 2.140685, 2.1200163];
        let rc_2b_id_ref: [f32; 5] = [1.8009348, 1.7622895, 1.7854326, 1.773833, 1.7545882];
        let (dolly_sh, dolly_md, dolly_lg, dolly_val) =
            load_dolly_sft_splits("data/raw_01m/dolly_15k_ja.json", seq_len);
        let specs_2a: [(usize, usize); 4] = [(1, 230), (4, 38), (1, 225), (2, 89)];
        let kappa_pre_2a = 5052.0f32 / (tile_bytes as f32);
        let seeds5: [u64; 5] = [20261214, 20261215, 20261216, 20261217, 20261218];

        let mut s2a_malladi = Vec::with_capacity(5);
        let cells_2b: &[(&str, OptKind, Option<f32>)] = &[
            (
                "Dolly Malladi Static Mean-dtau=0.543 (Precal)",
                OptKind::RcMuon(8),
                Some(-1.0),
            ),
            (
                "Dolly Token-Sum + Sqrt(dtau) (Step, rc=10)   ",
                OptKind::RcMuon(10),
                None,
            ),
            (
                "Dolly Canonical RC-Muon (Clock+Sqrt, rc=8)   ",
                OptKind::RcMuon(8),
                None,
            ),
        ];
        let mut s2b_id = vec![Vec::new(); cells_2b.len()];
        let mut s2b_gen = vec![Vec::new(); cells_2b.len()];

        struct SftB {
            x: Vec<usize>,
            y: Vec<usize>,
            act: Vec<usize>,
            batch: usize,
        }

        for (s_idx, &sd) in seeds5.iter().enumerate() {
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

            // 2A: Malladi Static Mean-dtau_pre=0.617
            let mut stream_2a = Vec::with_capacity(160);
            let mut rng_s = Rng::new(sd ^ 0x7772026);
            let mut tot_act_2a = 0usize;
            for st in 0..160 {
                let (nt, ptoks) = specs_2a[st % 4];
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
                tot_act_2a += act.len();
                stream_2a.push(SftB {
                    x,
                    y,
                    act,
                    batch: b_sz,
                });
            }
            {
                backend::clear_pool();
                let mut m = base_m.clone_weights();
                let mut seen = 0usize;
                for sb in stream_2a.iter() {
                    let frac = seen as f32 / tot_act_2a as f32;
                    let cos_lr = if frac < 0.06 {
                        2.5e-4 * (frac / 0.06).max(0.15)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let _ = m.train_step_masked(
                        &sb.x,
                        &sb.y,
                        &sb.act,
                        sb.batch,
                        seq_len,
                        cos_lr,
                        0.05,
                        OptKind::RcMuon(8),
                        kappa_pre_2a,
                        false,
                    );
                    seen += sb.act.len();
                }
                let en = m.eval_response_bpb(en_val, 256, 96, eval_win_pr);
                let ja = m.eval_response_bpb(ja_va, 256, 96, eval_win_pr);
                let cd = m.eval_response_bpb(cd_va, 256, 96, eval_win_cd);
                s2a_malladi.push((en + ja + cd) / 3.0);
            }

            // 2B: Dolly-15k JA
            let mut stream_2b = Vec::with_capacity(160);
            let mut rng_d = Rng::new(sd ^ 0xD011_2026);
            let (mut tot_act_2b, mut tot_tiles_2b) = (0usize, 0usize);
            for st in 0..160 {
                let (nt, bucket) = match st % 4 {
                    0 => (1usize, &dolly_sh),
                    1 => (4usize, &dolly_lg),
                    2 => (1usize, &dolly_sh),
                    _ => (2usize, &dolly_md),
                };
                let b_sz = nt * tile_b;
                let mut x = Vec::with_capacity(b_sz * seq_len);
                let mut y = Vec::with_capacity(b_sz * seq_len);
                let mut act = Vec::new();
                for b in 0..b_sz {
                    let r_i = (rng_d.next_u64() as usize) % bucket.len();
                    let (wx, wy, wact) = &bucket[r_i];
                    x.extend_from_slice(wx);
                    y.extend_from_slice(wy);
                    for &pos in wact {
                        act.push(b * seq_len + pos);
                    }
                }
                tot_act_2b += act.len();
                tot_tiles_2b += nt;
                stream_2b.push(SftB {
                    x,
                    y,
                    act,
                    batch: b_sz,
                });
            }
            let m_ref_2b = (tot_act_2b as f32) / (tot_tiles_2b as f32);
            let kappa_pre_2b = m_ref_2b / (tile_bytes as f32);

            for (ci, &(_, opt, fixed_dt)) in cells_2b.iter().enumerate() {
                backend::clear_pool();
                let mut m = base_m.clone_weights();
                let mut seen = 0usize;
                for sb in stream_2b.iter() {
                    let frac = seen as f32 / tot_act_2b as f32;
                    let cos_lr = if frac < 0.06 {
                        2.5e-4 * (frac / 0.06).max(0.15)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let dtau_pass = match fixed_dt {
                        Some(k) if k < 0.0 => kappa_pre_2b,
                        Some(k) => k,
                        None => sb.act.len() as f32 / m_ref_2b,
                    };
                    let _ = m.train_step_masked(
                        &sb.x, &sb.y, &sb.act, sb.batch, seq_len, cos_lr, 0.05, opt, dtau_pass,
                        false,
                    );
                    seen += sb.act.len();
                }
                let id_bpb = m.eval_sft_windows_bpb(&dolly_val, seq_len);
                let gen_bpb = (m.eval_bpb(en_val, 256, eval_win_pr)
                    + m.eval_bpb(ja_va, 256, eval_win_pr)
                    + m.eval_bpb(cd_va, 256, eval_win_cd))
                    / 3.0;
                s2b_id[ci].push(id_bpb);
                s2b_gen[ci].push(gen_bpb);
            }
            println!(
                "  [Seed {}/5] 2A_MalladiPre={:.4} (RC={:.4}) | 2B(Malladi={:.4}/Gen={:.4}, TSumSq={:.4}/Gen={:.4}, RC={:.4}/Gen={:.4})",
                s_idx + 1, s2a_malladi[s_idx], rc_2a_ref[s_idx],
                s2b_id[0][s_idx], s2b_gen[0][s_idx],
                s2b_id[1][s_idx], s2b_gen[1][s_idx],
                s2b_id[2][s_idx], s2b_gen[2][s_idx],
            );
            let _ = io::stdout().flush();
        }

        let (m2a, s2a) = mean_std(&s2a_malladi);
        let (d2a, sd2a, t2a, cl2a, ch2a, w2a) = paired_t_ci(&rc_2a_ref, &s2a_malladi);
        println!(
            "\n  [2A 5s] Malladi Static Mean-dtau=0.617 (Pretrain-cal) | All={:.4}+/-{:.4} | RC-Row d={:+.4}+/-{:.4} t(4)={:+.2} [{:+.4},{:+.4}]({}/5)",
            m2a, s2a, d2a, sd2a, t2a, cl2a, ch2a, w2a
        );
        for (ci, &(lbl, _, _)) in cells_2b.iter().enumerate() {
            let (mi, si) = mean_std(&s2b_id[ci]);
            let (mg, sg) = mean_std(&s2b_gen[ci]);
            if ci == 2 {
                println!("  [2B 5s] {} | DollyResp={:.4}+/-{:.4} (rev8_ref={:.4}) | Gen192K={:.4}+/-{:.4} [REF]", lbl, mi, si, mean_std(&rc_2b_id_ref).0, mg, sg);
            } else {
                let (di, sdi, ti, cl, ch, w) = paired_t_ci(&s2b_id[2], &s2b_id[ci]);
                let (dg, sdg, tg, cgl, cgh, wg) = paired_t_ci(&s2b_gen[2], &s2b_gen[ci]);
                println!(
                    "  [2B 5s] {} | DollyResp={:.4}+/-{:.4} | Gen192K={:.4}+/-{:.4} | ID d={:+.4}+/-{:.4} t(4)={:+.2} [{:+.4},{:+.4}]({}/5) | Gen d={:+.4}+/-{:.4} t(4)={:+.2} [{:+.4},{:+.4}]({}/5)",
                    lbl, mi, si, mg, sg, di, sdi, ti, cl, ch, w, dg, sdg, tg, cgl, cgh, wg
                );
            }
        }
        let _ = io::stdout().flush();
    }

    // =========================================================================
    // REV9 PART 1C: SUITE 3 SPARSE MoE (5 Paired Seeds) — MALLADI MEAN-CLOCK & HUNYUAN EXPERT-LR
    // =========================================================================
    println!("\n==========================================================================================");
    println!(
        "  REV9 PART 1C: SUITE 3 SPARSE MoE (5 SEEDS) — MALLADI MEAN-CLOCK & HUNYUAN EXPERT-LR"
    );
    println!("==========================================================================================");
    {
        #[derive(Clone, Copy)]
        enum MoeCell {
            StaticMalladi {
                kappa_sh: f32,
                kappa_exp: f32,
                freeze: bool,
            },
            HunyuanLr {
                sh_mult: f32,
                exp_mult: f32,
                freeze: bool,
            },
            DynamicRc(i32),
        }

        let seeds5 = [20261214u64, 20261215, 20261216, 20261217, 20261218];
        let inv_sqrt8 = 1.0f32 / 8.0f32.sqrt();
        let moe_cells: &[(&str, MoeCell)] = &[
            (
                "Malladi Static Mean-dtau=2.0 (Uniform,+Frz) ",
                MoeCell::StaticMalladi {
                    kappa_sh: 2.0,
                    kappa_exp: 2.0,
                    freeze: true,
                },
            ),
            (
                "Hunyuan+Malladi Static (sh=2.0,exp=0.25+Frz)",
                MoeCell::StaticMalladi {
                    kappa_sh: 2.0,
                    kappa_exp: 0.25,
                    freeze: true,
                },
            ),
            (
                "Hunyuan Static Expert-LR (1.0x/0.354x,+Frz) ",
                MoeCell::HunyuanLr {
                    sh_mult: 1.0,
                    exp_mult: inv_sqrt8,
                    freeze: true,
                },
            ),
            (
                "Hunyuan Static Expert-LR (1.0x/0.500x,+Frz) ",
                MoeCell::HunyuanLr {
                    sh_mult: 1.0,
                    exp_mult: 0.50,
                    freeze: true,
                },
            ),
            (
                "Canonical RC-Muon (Dynamic Clock+Sqrt, rc=8)",
                MoeCell::DynamicRc(8),
            ),
        ];

        let mut moe_all = vec![Vec::new(); moe_cells.len()];
        let mut moe_pr = vec![Vec::new(); moe_cells.len()];
        let mut moe_fg = vec![Vec::new(); moe_cells.len()];

        struct ContB {
            x: Vec<usize>,
            y: Vec<usize>,
            batch: usize,
        }

        for &sd in &seeds5 {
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
            let b_cd = moe_base.eval_bpb(cd_va, 256, eval_win_cd);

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
                cstream.push(ContB { x, y, batch: b_sz });
            }

            let cont_lr = 1.2e-3f32;
            for (ci, &(_, cell)) in moe_cells.iter().enumerate() {
                backend::clear_pool();
                let mut m = moe_base.clone_weights();
                for (si, cb) in cstream.iter().enumerate() {
                    let frac = si as f32 / 60.0;
                    let cos_lr =
                        cont_lr * (0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
                    match cell {
                        MoeCell::StaticMalladi {
                            kappa_sh,
                            kappa_exp,
                            freeze,
                        } => {
                            let _ = m.train_step_rev9_static(
                                &cb.x, &cb.y, cb.batch, seq_len, cos_lr, 0.05, true, kappa_sh,
                                kappa_exp, freeze,
                            );
                        }
                        MoeCell::HunyuanLr {
                            sh_mult,
                            exp_mult,
                            freeze,
                        } => {
                            let _ = m.train_step_rev9_static(
                                &cb.x, &cb.y, cb.batch, seq_len, cos_lr, 0.05, false, sh_mult,
                                exp_mult, freeze,
                            );
                        }
                        MoeCell::DynamicRc(rm) => {
                            let _ = m.train_step(
                                &cb.x,
                                &cb.y,
                                cb.batch,
                                seq_len,
                                cos_lr,
                                0.05,
                                OptKind::RcMuon(rm),
                                tile_bytes as f32,
                                1024.0,
                            );
                        }
                    }
                }
                let en = m.eval_bpb(en_val, 256, eval_win_pr);
                let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
                let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
                moe_all[ci].push((en + ja + cd) / 3.0);
                moe_pr[ci].push(0.5 * (en + ja));
                moe_fg[ci].push(cd - b_cd);
            }
        }

        let rc_mi = moe_cells.len() - 1;
        for (ci, &(lbl, _)) in moe_cells.iter().enumerate() {
            let (ma, sa) = mean_std(&moe_all[ci]);
            let (mp, sp) = mean_std(&moe_pr[ci]);
            let (mf, sf) = mean_std(&moe_fg[ci]);
            if ci == rc_mi {
                println!(
                    "  {} | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Forget={:+.4}+/-{:.4} [REF]",
                    lbl, ma, sa, mp, sp, mf, sf
                );
            } else {
                let (da, _, ta, _, _, wa) = paired_t_ci(&moe_all[rc_mi], &moe_all[ci]);
                let (dp, _, tp, cpl, cph, wp) = paired_t_ci(&moe_pr[rc_mi], &moe_pr[ci]);
                let (df, _, tf, cfl, cfh, wf) = paired_t_ci(&moe_fg[rc_mi], &moe_fg[ci]);
                println!(
                    "  {} | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Forget={:+.4}+/-{:.4} | RC-Row All d={:+.4} t={:+.2}({}/5) | Pr d={:+.4} t={:+.2} [{:+.4},{:+.4}]({}/5) | Fg d={:+.4} t={:+.2} [{:+.4},{:+.4}]({}/5)",
                    lbl, ma, sa, mp, sp, mf, sf, da, ta, wa, dp, tp, cpl, cph, wp, df, tf, cfl, cfh, wf
                );
            }
        }
        let _ = io::stdout().flush();
    }

    println!("\n[REV9 SUITES 1-3 AUDIT COMPLETE]");
    let _ = io::stdout().flush();
}
