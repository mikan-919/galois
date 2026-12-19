#[allow(unused_imports)]
use super::*;

fn p_two_sided_t(t_abs: f64, df: usize) -> f64 {
    if t_abs <= 0.0 {
        return 1.0;
    }
    let d = df as f64;
    let x = d / (d + t_abs * t_abs); // x in (0, 1]
    let a = 0.5 * d;
    // B(a, 1/2) via exact recurrence from B(1/2, 1/2)=pi or B(1, 1/2)=2
    let beta_a_half = if df % 2 == 0 {
        let mut b = 2.0f64; // B(1, 1/2)
        let mut k = 1usize;
        while k < df / 2 {
            let kf = k as f64;
            b *= kf / (kf + 0.5);
            k += 1;
        }
        b
    } else {
        let mut b = std::f64::consts::PI; // B(1/2, 1/2)
        let mut k = 0usize;
        while 2 * k + 1 < df {
            let af = (k as f64) + 0.5;
            b *= af / (af + 0.5);
            k += 1;
        }
        b
    };
    // Strictly positive series: B_x(a, 1/2) = x^a * sum_{n>=0} [(1/2)_n / n!] * x^n / (a + n)
    let mut sum = 0.0f64;
    let mut coeff = 1.0f64; // (1/2)_n / n! * x^n
    for n in 0..200 {
        let term = coeff / (a + (n as f64));
        sum += term;
        if term <= sum * 1e-15 {
            break;
        }
        let nf = n as f64;
        coeff *= ((0.5 + nf) / (1.0 + nf)) * x;
    }
    ((x.powf(a) * sum) / beta_a_half).clamp(0.0, 1.0)
}

pub(crate) fn run_rev10_pilot(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win_pr = 128usize;
    let eval_win_cd = 512usize;
    let eta_star = 2.00e-3f32;
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;

    println!("\n==========================================================================================");
    println!("  REV10 PART 0: BIT-EXACT IEEE-754 dtau=1.0 INVARIANCE ACROSS MODES 7..22");
    println!("==========================================================================================");
    {
        set_rc_static_1d_kappa(1.0);
        let mut rng_g = Rng::new(20261218);
        let (gx, gy) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_g);
        backend::clear_pool();
        let mut m_ref = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        let mut grad_snaps: Vec<Vec<Vec<f32>>> = Vec::with_capacity(10);
        for _ in 0..10 {
            let _ = m_ref.forward_backward_masked(
                &gx,
                &gy,
                &(0..tile_bytes).collect::<Vec<_>>(),
                tile_b,
                seq_len,
            );
            let mut snap = Vec::new();
            m_ref.for_each_param_mut(|p| snap.push(p.g.to_vec()));
            grad_snaps.push(snap);
            let _ = m_ref.apply_optimizer(eta_star, 0.05, OptKind::NorMuon, 1.0, false);
        }
        let mut ref_w = Vec::new();
        m_ref.for_each_param_mut(|p| ref_w.extend_from_slice(&p.w.to_vec()));
        for &rm in &[7i32, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22] {
            backend::clear_pool();
            let mut m_t = DenseTransformer::new(384, 6, 6, 1024, 20261214);
            for st in 0..10 {
                let mut idx = 0usize;
                m_t.for_each_param_mut(|p| {
                    p.g = Buf::from_slice(&grad_snaps[st][idx]);
                    idx += 1;
                });
                let _ = m_t.apply_optimizer(eta_star, 0.05, OptKind::RcMuon(rm), 1.0, false);
            }
            let mut tw = Vec::new();
            m_t.for_each_param_mut(|p| tw.extend_from_slice(&p.w.to_vec()));
            let diff_bits = ref_w
                .iter()
                .zip(&tw)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "  rc_mode={:2} vs NorMuon at dtau=1.0 (10 steps) | differing_f32_bits = {} / {}",
                rm,
                diff_bits,
                ref_w.len()
            );
            assert_eq!(diff_bits, 0, "rc_mode={} broke dtau=1.0 bit-exactness!", rm);
        }
        let _ = io::stdout().flush();
    }

    println!("\n==========================================================================================");
    println!("  REV10 PILOT A: SUITE 1C [1,4,2,3]t (mean dtau=2.5, 3 Seeds) 2D-DYNAMIC + 1D-MALLADI CHECK");
    println!("==========================================================================================");
    {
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

        // (label, opt, fixed_dt, k1d)
        let pilot_cells: &[(&str, OptKind, Option<f32>, f32)] = &[
            (
                "Malladi Static Mean-dtau=2.5 (1D+2D Static)  ",
                OptKind::RcMuon(8),
                Some(2.5),
                2.5,
            ),
            (
                "1D+2D Dynamic RC-Muon (rc=8)                 ",
                OptKind::RcMuon(8),
                None,
                1.0,
            ),
            (
                "2D-Only Dynamic + 1D Step AdamW (rc=19, k=1) ",
                OptKind::RcMuon(19),
                None,
                1.0,
            ),
            (
                "UNIFIED: 2D-Dynamic + 1D-Malladi-Static(2.5) ",
                OptKind::RcMuon(20),
                None,
                2.5,
            ),
            (
                "ONLINE:  2D-Dynamic + 1D-CausalMean(tau/t,21)",
                OptKind::RcMuon(21),
                None,
                1.0,
            ),
        ];

        let mut all_v = Vec::new();
        let mut pr_v = Vec::new();
        for &(lbl, opt, fixed_dt, k1d) in pilot_cells {
            set_rc_static_1d_kappa(k1d);
            let (mut va, mut vp) = (Vec::new(), Vec::new());
            for si in 0..3 {
                backend::clear_pool();
                let mut m = DenseTransformer::new(384, 6, 6, 1024, seeds3[si]);
                let (sx, sy) = &streams3[si];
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
                    let dt = fixed_dt.unwrap_or(nt as f32);
                    let _ = m.train_step_full(
                        &sx[bo..bo + sb],
                        &sy[bo..bo + sb],
                        nt * tile_b,
                        seq_len,
                        cos_lr,
                        0.05,
                        opt,
                        dt,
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
            println!(
                "  {} | All={:.4}+/-{:.4} {:?} | Prose={:.4}+/-{:.4}",
                lbl, ma, sa, va, mp, sp
            );
            let _ = io::stdout().flush();
            all_v.push(va);
            pr_v.push(vp);
        }
        // Print paired contrasts vs UNIFIED (index 3)
        for ci in 0..pilot_cells.len() {
            if ci == 3 {
                continue;
            }
            let (da, sda, ta, cl, ch, w) = paired_t_ci(&all_v[3], &all_v[ci]);
            let (dp, _, tp, _, _, wp) = paired_t_ci(&pr_v[3], &pr_v[ci]);
            println!(
                "    UNIFIED(20) - {} | All d={:+.4}+/-{:.4} t(2)={:+.2} CI=[{:+.4},{:+.4}]({}/3) | Pr d={:+.4} t={:+.2}({}/3)",
                pilot_cells[ci].0, da, sda, ta, cl, ch, w, dp, tp, wp
            );
        }
        let _ = io::stdout().flush();
    }

    println!("\n==========================================================================================");
    println!(
        "  REV10 PILOT B: SUITE 3 SPARSE MoE (5 Seeds, [1,3,2]t mean_dtau=2.0) 2D-DYN + 1D-MALLADI"
    );
    println!("==========================================================================================");
    {
        let seeds5 = [20261214u64, 20261215, 20261216, 20261217, 20261218];
        let p_moe: &[(&str, i32, f32)] = &[
            ("1D+2D Dynamic RC-Muon (rc=8)                 ", 8, 1.0),
            ("2D-Only Dynamic + 1D Step AdamW (rc=19, k=1) ", 19, 1.0),
            ("UNIFIED: 2D-Dynamic + 1D-Malladi-Static(2.0) ", 20, 2.0),
            ("ONLINE:  2D-Dynamic + 1D-CausalMean(tau/t,21)", 21, 1.0),
        ];
        let mut moe_all = vec![Vec::new(); p_moe.len()];
        let mut moe_pr = vec![Vec::new(); p_moe.len()];
        let mut moe_fg = vec![Vec::new(); p_moe.len()];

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
            for (ci, &(_, rm, k1d)) in p_moe.iter().enumerate() {
                set_rc_static_1d_kappa(k1d);
                backend::clear_pool();
                let mut m = moe_base.clone_weights();
                for (si, cb) in cstream.iter().enumerate() {
                    let frac = si as f32 / 60.0;
                    let cos_lr =
                        cont_lr * (0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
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
                let en = m.eval_bpb(en_val, 256, eval_win_pr);
                let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
                let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
                moe_all[ci].push((en + ja + cd) / 3.0);
                moe_pr[ci].push(0.5 * (en + ja));
                moe_fg[ci].push(cd - b_cd);
            }
        }
        for (ci, &(lbl, _, _)) in p_moe.iter().enumerate() {
            let (ma, sa) = mean_std(&moe_all[ci]);
            let (mp, sp) = mean_std(&moe_pr[ci]);
            let (mf, sf) = mean_std(&moe_fg[ci]);
            println!(
                "  {} | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Forget={:+.4}+/-{:.4}",
                lbl, ma, sa, mp, sp, mf, sf
            );
        }
        let _ = io::stdout().flush();
    }
    set_rc_static_1d_kappa(1.0);
}

// =============================================================================
// SINGLE-EXECUTION UNIFIED SWEEPS FOR REV 10 (EXACT mean(A)-mean(B) == mean(A-B))
// =============================================================================

pub(crate) fn run_rev10_suite1(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win_pr = 128usize;
    let eval_win_cd = 512usize;
    let eta_star = 2.00e-3f32;
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;

    println!("\n==========================================================================================");
    println!("  REV10 UNIFIED SUITE 1: SINGLE-EXECUTION 3-SEED + XOR DENSE PACKING (4-TILE & MULTI-RATE)");
    println!("==========================================================================================");

    let seeds3 = [20261214u64, 20261215, 20261216];
    let mut streams4: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(4);
    for &sd in &[20261214u64, 20261215, 20261216, 20261214 ^ 0xA5A5_5A5A] {
        let mut r = Rng::new(sd);
        let mut sx = Vec::with_capacity(total_bytes);
        let mut sy = Vec::with_capacity(total_bytes);
        for _ in 0..total_tiles {
            let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut r);
            sx.extend_from_slice(&tx);
            sy.extend_from_slice(&ty);
        }
        streams4.push((sx, sy));
    }

    // First report 1-Tile reference (3 seeds) at dtau=1.0
    {
        set_rc_static_1d_kappa(1.0);
        let mut v1t = Vec::new();
        for si in 0..3 {
            backend::clear_pool();
            let mut m = DenseTransformer::new(384, 6, 6, 1024, seeds3[si]);
            let (sx, sy) = &streams4[si];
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
                    &sx[bo..bo + tile_bytes],
                    &sy[bo..bo + tile_bytes],
                    tile_b,
                    seq_len,
                    cos_lr,
                    0.05,
                    OptKind::RcMuon(20),
                    1.0,
                    false,
                );
            }
            let en = m.eval_bpb(en_val, 256, eval_win_pr);
            let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
            let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
            v1t.push((en + ja + cd) / 3.0);
        }
        let (m1, s1) = mean_std(&v1t);
        println!(
            "  [1-Tile Reference (400 steps, dtau=1.0, 3 seeds)] All = {:.4} +/- {:.4} {:?}",
            m1, s1, v1t
        );
        let _ = io::stdout().flush();
    }

    #[derive(Clone, Copy)]
    struct S1Cell {
        lbl: &'static str,
        opt: OptKind,
        rule: DynRule,
        fixed_dt: Option<f32>,
        k1d_4t: f32,
        k1d_mr: f32,
        run_4t: bool,
    }

    let cells: &[S1Cell] = &[
        S1Cell {
            lbl: "NorMuon Static 1.00x eta*(1)                 ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "NorMuon Static 1.50x                         ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(1.50),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "NorMuon Static 2.00x (Interior LR-Only Best) ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(2.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "NorMuon Static 2.50x                         ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(2.50),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "NorMuon Static 3.00x                         ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(3.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "NorMuon Static 3.50x                         ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(3.50),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "NorMuon Dynamic Sqrt(dtau)*eta*(1)           ",
            opt: OptKind::NorMuon,
            rule: DynRule::SqrtDtau,
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "NorMuon Dynamic Lin(dtau)*eta*(1)            ",
            opt: OptKind::NorMuon,
            rule: DynRule::LinearDtau,
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "NorMuon Token-Sum 1.00x (Step Clock, rc=9)   ",
            opt: OptKind::RcMuon(9),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "NorMuon Token-Sum + Sqrt(dtau) (rc=10)       ",
            opt: OptKind::RcMuon(10),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "Malladi Static Mean-dtau=2.5 Clock-Only (mu=1)",
            opt: OptKind::RcMuon(7),
            rule: DynRule::Static(1.00),
            fixed_dt: Some(2.5),
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: false,
        },
        S1Cell {
            lbl: "Malladi Static Mean-dtau=2.5 Matched (+Sqrt) ",
            opt: OptKind::RcMuon(8),
            rule: DynRule::Static(1.00),
            fixed_dt: Some(2.5),
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: false,
        },
        S1Cell {
            lbl: "Decomp: Clock-beta2 Only [Marek et al.](rc=12)",
            opt: OptKind::RcMuon(12),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: false,
        },
        S1Cell {
            lbl: "Decomp: Clock-WD Only (rc=13)                ",
            opt: OptKind::RcMuon(13),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: false,
        },
        S1Cell {
            lbl: "Decomp: Token-Sum+b2+WD (Step b1, rc=14)     ",
            opt: OptKind::RcMuon(14),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: false,
        },
        S1Cell {
            lbl: "Decomp: Clock-beta1 Only (mu=1, rc=11)       ",
            opt: OptKind::RcMuon(11),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: false,
        },
        S1Cell {
            lbl: "Decomp: 2D-Only Dynamic Data-Clock (mu=1, 16)",
            opt: OptKind::RcMuon(16),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: false,
        },
        S1Cell {
            lbl: "Decomp: 2D-Only Dynamic + Sqrt (Step 1D, 19) ",
            opt: OptKind::RcMuon(19),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "Abl: 1D+2D Dynamic Data-Clock Only (mu=1, 7) ",
            opt: OptKind::RcMuon(7),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
        },
        S1Cell {
            lbl: "Abl: 1D+2D Dynamic RC-Muon (+Sqrt, rc=8)     ",
            opt: OptKind::RcMuon(8),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: false,
        },
        S1Cell {
            lbl: "CANONICAL RC-Muon (2D-Dyn + 1D-Malladi, rc=20)",
            opt: OptKind::RcMuon(20),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
        },
        S1Cell {
            lbl: "Online RC-Muon (2D-Dyn + 1D-CausalMean, rc=21)",
            opt: OptKind::RcMuon(21),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: false,
        },
        S1Cell {
            lbl: "RC-Muon + Opt Persistence (2D-Pers+1D-Mal,22)",
            opt: OptKind::RcMuon(22),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
        },
    ];

    let can_idx = 20usize; // CANONICAL RC-Muon (rc=20)
    assert!(matches!(cells[can_idx].opt, OptKind::RcMuon(20)));

    for &(reg_lbl, is_4t, sched) in &[
        ("4-TILE PACKED (100 steps, dtau=4.0)", true, &[4usize][..]),
        (
            "MULTI-RATE [1t,4t,2t,3t] (160 steps, mean_dtau=2.5)",
            false,
            &[1usize, 4, 2, 3][..],
        ),
    ] {
        println!("\n  --- [SUITE 1 REGIME: {}] ---", reg_lbl);
        let mut step_tiles = Vec::new();
        let (mut acc, mut idx) = (0usize, 0usize);
        while acc < total_tiles {
            let nt = sched[idx % sched.len()].min(total_tiles - acc);
            step_tiles.push(nt);
            acc += nt;
            idx += 1;
        }
        let mut all_store: Vec<Option<Vec<f32>>> = Vec::with_capacity(cells.len());
        let mut pr_store: Vec<Option<Vec<f32>>> = Vec::with_capacity(cells.len());

        for c in cells {
            if is_4t && !c.run_4t {
                all_store.push(None);
                pr_store.push(None);
                continue;
            }
            set_rc_static_1d_kappa(if is_4t { c.k1d_4t } else { c.k1d_mr });
            let (mut va, mut vp) = (Vec::new(), Vec::new());
            for si in 0..3 {
                let sd_init = seeds3[si];
                backend::clear_pool();
                let mut m = DenseTransformer::new(384, 6, 6, 1024, sd_init);
                let (sx, sy) = &streams4[si];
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
                    let dtau = c.fixed_dt.unwrap_or(nt as f32);
                    let eff_lr = eval_rule_lr(cos_lr, dtau, c.rule);
                    let _ = m.train_step_full(
                        &sx[bo..bo + sb],
                        &sy[bo..bo + sb],
                        nt * tile_b,
                        seq_len,
                        eff_lr,
                        0.05,
                        c.opt,
                        dtau,
                        false,
                    );
                    bo += sb;
                }
                let en = m.eval_bpb(en_val, 256, eval_win_pr);
                let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
                let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
                let pr = 0.5 * (en + ja);
                let all = (en + ja + cd) / 3.0;
                va.push(all);
                vp.push(pr);
            }
            let (ma, sa) = mean_std(&va);
            let (mp, sp) = mean_std(&vp);
            println!(
                "  {} | All={:.4}+/-{:.4} {:?} | Prose={:.4}+/-{:.4}",
                c.lbl, ma, sa, va, mp, sp
            );
            let _ = io::stdout().flush();
            all_store.push(Some(va));
            pr_store.push(Some(vp));
        }

        let ref_all = all_store[can_idx].as_ref().unwrap();
        let ref_pr = pr_store[can_idx].as_ref().unwrap();
        println!(
            "  --- Paired Contrasts: CANONICAL(rc=20) - Row ({}) ---",
            reg_lbl
        );
        for (ci, c) in cells.iter().enumerate() {
            if ci == can_idx {
                continue;
            }
            if let (Some(va), Some(vp)) = (&all_store[ci], &pr_store[ci]) {
                let (da, sda, ta, cl, ch, w) = paired_t_ci(ref_all, va);
                let (dp, _, tp, _, _, wp) = paired_t_ci(ref_pr, vp);
                let p_val = p_two_sided_t(ta.abs() as f64, 2);
                println!(
                    "    RC20 - {} | All d={:+.4}+/-{:.4} t(2)={:+.2} p={:.3e} CI=[{:+.4},{:+.4}]({}/3) | Pr d={:+.4} t={:+.2}({}/3)",
                    c.lbl, da, sda, ta, p_val, cl, ch, w, dp, tp, wp
                );
            }
        }
        let _ = io::stdout().flush();
    }
    set_rc_static_1d_kappa(1.0);
}

#[derive(Clone, Copy)]
enum S2DtMode {
    Live,
    TileDensityPre, // m_ref_sft / 8192.0 (0.617 / 0.543)
    StepMeanPre,    // (tot_act / 160.0) / 8192.0 (1.233 / 1.087)
    StepMeanSft,    // 2.0 (exact SFT 1-tile calibrated step mean dtau)
}

#[derive(Clone, Copy)]
struct S2Cell {
    lbl: &'static str,
    opt: OptKind,
    rule: DynRule,
    dt_mode: S2DtMode,
    k1d: f32,
    max_s_2a: usize,
    run_2b: bool,
    eval_gen_2b: bool,
}

const S2_SEEDS10: [u64; 10] = [
    20261214, 20261215, 20261216, 20261217, 20261218, 20261219, 20261220, 20261221, 20261222,
    20261223,
];

fn s2_dir_cells() -> &'static [S2Cell] {
    &[
        S2Cell {
            lbl: "NorMuon Static 0.50x [5s]                     ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(0.50),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 5,
            run_2b: true,
            eval_gen_2b: false,
        },
        S2Cell {
            lbl: "NorMuon Static 0.75x [5s]                     ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(0.75),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 5,
            run_2b: true,
            eval_gen_2b: false,
        },
        S2Cell {
            lbl: "NorMuon Static 1.00x (Unadjusted Step Clock)  ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 10,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "NorMuon Static 1.50x [5s]                     ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(1.50),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 5,
            run_2b: true,
            eval_gen_2b: false,
        },
        S2Cell {
            lbl: "NorMuon Static 2.00x [5s]                     ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(2.00),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 5,
            run_2b: true,
            eval_gen_2b: false,
        },
        S2Cell {
            lbl: "Malladi Static Tile-Density (0.617/0.543) [5s]",
            opt: OptKind::RcMuon(8),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::TileDensityPre,
            k1d: 1.0,
            max_s_2a: 5,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "Malladi Static Pre-Cal Mean (1.233/1.087) [5s]",
            opt: OptKind::RcMuon(8),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::StepMeanPre,
            k1d: 1.0,
            max_s_2a: 5,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "Malladi Static SFT-Cal Mean (dtau=2.00)   [5s]",
            opt: OptKind::RcMuon(8),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::StepMeanSft,
            k1d: 2.0,
            max_s_2a: 5,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "NorMuon Dynamic Sqrt(M_act/M_ref) (Step Clk)  ",
            opt: OptKind::NorMuon,
            rule: DynRule::SqrtDtau,
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 10,
            run_2b: true,
            eval_gen_2b: false,
        },
        S2Cell {
            lbl: "NorMuon Token-Sum 1.00x (Step Clock, rc=9)    ",
            opt: OptKind::RcMuon(9),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 10,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "NorMuon Token-Sum + Sqrt(dtau) (rc=10)        ",
            opt: OptKind::RcMuon(10),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 10,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "Decomp: Clock-beta2 Only [Marek](rc=12) [5s]  ",
            opt: OptKind::RcMuon(12),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 5,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "Decomp: Clock-WD Only (rc=13) [5s]            ",
            opt: OptKind::RcMuon(13),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 5,
            run_2b: false,
            eval_gen_2b: false,
        },
        S2Cell {
            lbl: "Decomp: Clock-beta1 Only (mu=1, rc=11)        ",
            opt: OptKind::RcMuon(11),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 10,
            run_2b: true,
            eval_gen_2b: false,
        },
        S2Cell {
            lbl: "Abl: 2D-Only Data-Clock Only (mu=1, 16) [5s]  ",
            opt: OptKind::RcMuon(16),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 5,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "Abl: 1D+2D Full Data-Clock Only (mu=1, rc=7)  ",
            opt: OptKind::RcMuon(7),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 10,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "Abl: 2D-Only Dynamic RC-Muon (Step 1D, rc=19) ",
            opt: OptKind::RcMuon(19),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 10,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "Abl: 1D+2D Dynamic RC-Muon (+Sqrt, rc=8)      ",
            opt: OptKind::RcMuon(8),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 1.0,
            max_s_2a: 10,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "Online RC-Muon (2D-Dyn + 1D-CausalMean, rc=21)",
            opt: OptKind::RcMuon(21),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 2.0,
            max_s_2a: 10,
            run_2b: true,
            eval_gen_2b: true,
        },
        S2Cell {
            lbl: "CANONICAL RC-Muon (2D-Dyn + 1D-Malladi, rc=20)",
            opt: OptKind::RcMuon(20),
            rule: DynRule::Static(1.00),
            dt_mode: S2DtMode::Live,
            k1d: 2.0,
            max_s_2a: 10,
            run_2b: true,
            eval_gen_2b: true,
        },
    ]
}

fn s2_acc_cells() -> &'static [(&'static str, f32, bool, usize, bool)] {
    &[
        (
            "Token-Accum (>=M_ref, 1.00x Unadjusted) [5s]  ",
            1.00,
            false,
            5,
            false,
        ),
        (
            "Token-Accum (>=M_ref, 2.00x Static Int.) [5s] ",
            2.00,
            false,
            5,
            false,
        ),
        (
            "Token-Accum (>=M_ref, +Sqrt Primary)          ",
            1.00,
            true,
            10,
            true,
        ),
    ]
}

fn atomic_write_str(path: &str, content: &str) {
    let tmp = format!("{}.tmp.{}", path, std::process::id());
    std::fs::write(&tmp, content.as_bytes()).expect("failed to write tmp ckpt");
    std::fs::rename(&tmp, path).expect("failed to rename tmp ckpt");
}

fn save_dense_weights(path: &str, m: &mut DenseTransformer) {
    let mut bytes = Vec::with_capacity(m.param_count() * 4);
    m.for_each_param_mut(|p| {
        for v in p.w.to_vec() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    });
    let tmp = format!("{}.tmp.{}", path, std::process::id());
    std::fs::write(&tmp, &bytes).expect("failed to write base weights");
    std::fs::rename(&tmp, path).expect("failed to rename base weights");
}

fn load_dense_weights(path: &str, sd: u64) -> Option<DenseTransformer> {
    let bytes = std::fs::read(path).ok()?;
    let mut m = DenseTransformer::new(384, 6, 6, 1024, sd);
    if bytes.len() != m.param_count() * 4 {
        return None;
    }
    let mut off = 0usize;
    m.for_each_param_mut(|p| {
        let n = p.len();
        let mut slice = Vec::with_capacity(n);
        for _ in 0..n {
            let b: [u8; 4] = bytes[off..off + 4].try_into().unwrap();
            slice.push(f32::from_le_bytes(b));
            off += 4;
        }
        p.w = Buf::from_slice(&slice);
    });
    Some(m)
}
fn load_done_keys(path: &str) -> (String, std::collections::HashSet<String>) {
    let mut set = std::collections::HashSet::new();
    let mut clean = String::new();
    if let Ok(raw) = std::fs::read_to_string(path) {
        for line in raw.lines() {
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() >= 3 && (toks[0] == "D" || toks[0] == "A") {
                let key = format!("{} {}", toks[0], toks[1]);
                if set.insert(key) {
                    clean.push_str(line);
                    clean.push('\n');
                }
            }
        }
    }
    (clean, set)
}

fn count_s2_total_and_done(ckpt_dir: &str) -> (usize, usize) {
    let dir_cells = s2_dir_cells();
    let acc_cells = s2_acc_cells();
    let mut total = 0usize;
    let mut done = 0usize;
    for s_idx in 0..10 {
        let (_, d2a) = load_done_keys(&format!("{}/s2a_{}.txt", ckpt_dir, s_idx));
        for (ci, c) in dir_cells.iter().enumerate() {
            if s_idx < c.max_s_2a {
                total += 1;
                if d2a.contains(&format!("D {}", ci)) {
                    done += 1;
                }
            }
        }
        for (ai, &(_, _, _, max_s, _)) in acc_cells.iter().enumerate() {
            if s_idx < max_s {
                total += 1;
                if d2a.contains(&format!("A {}", ai)) {
                    done += 1;
                }
            }
        }
        if s_idx < 5 {
            let (_, d2b) = load_done_keys(&format!("{}/s2b_{}.txt", ckpt_dir, s_idx));
            for (ci, c) in dir_cells.iter().enumerate() {
                if !c.run_2b {
                    continue;
                }
                total += 1;
                if d2b.contains(&format!("D {}", ci)) {
                    done += 1;
                }
            }
            for ai in 0..acc_cells.len() {
                total += 1;
                if d2b.contains(&format!("A {}", ai)) {
                    done += 1;
                }
            }
        }
    }
    (done, total)
}

pub(crate) fn run_rev10_suite2_job_budgeted(
    corpora: &[&[u8]; 3],
    en_val: &[u8],
    ja_va: &[u8],
    cd_va: &[u8],
    s_idx: usize,
    part: &str,
    t_global: &std::time::Instant,
    soft_budget_secs: Option<f64>,
    cells_ran_global: &mut usize,
    last_cell_secs: &mut f64,
) -> bool {
    assert!(s_idx < 10, "s_idx must be in 0..10");
    let run_2a = part == "2a" || part == "all";
    let run_2b = (part == "2b" || part == "all") && s_idx < 5;
    let ckpt_dir = "/tmp/rev10_s2_ckpt";
    let _ = std::fs::create_dir_all(ckpt_dir);

    let dir_cells = s2_dir_cells();
    let acc_cells = s2_acc_cells();

    let p2a = format!("{}/s2a_{}.txt", ckpt_dir, s_idx);
    let p2b = format!("{}/s2b_{}.txt", ckpt_dir, s_idx);
    let (mut buf_2a, mut done_2a) = load_done_keys(&p2a);
    let (mut buf_2b, mut done_2b) = load_done_keys(&p2b);

    // Ensure non-2b cells (e.g. rc=13) are marked in 2b file if s_idx < 5
    if s_idx < 5 {
        let mut changed = false;
        for (ci, c) in dir_cells.iter().enumerate() {
            if !c.run_2b {
                let k = format!("D {}", ci);
                if done_2b.insert(k) {
                    buf_2b.push_str(&format!("D {} 0.0 0.0\n", ci));
                    changed = true;
                }
            }
        }
        if changed {
            atomic_write_str(&p2b, &buf_2b);
        }
    }

    let need_2a = run_2a
        && ((0..dir_cells.len())
            .any(|ci| s_idx < dir_cells[ci].max_s_2a && !done_2a.contains(&format!("D {}", ci)))
            || (0..acc_cells.len())
                .any(|ai| s_idx < acc_cells[ai].3 && !done_2a.contains(&format!("A {}", ai))));
    let need_2b = run_2b
        && ((0..dir_cells.len())
            .any(|ci| dir_cells[ci].run_2b && !done_2b.contains(&format!("D {}", ci)))
            || (0..acc_cells.len()).any(|ai| !done_2b.contains(&format!("A {}", ai))));

    if !need_2a && !need_2b {
        return true;
    }

    if let Some(sb) = soft_budget_secs {
        let est = (*last_cell_secs * 1.25).max(16.0);
        if *cells_ran_global > 0 && t_global.elapsed().as_secs_f64() + est > sb {
            return false;
        }
    }

    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win_pr = 128usize;
    let eval_win_cd = 512usize;
    let sd = S2_SEEDS10[s_idx];

    let (dolly_sh, dolly_md, dolly_lg, dolly_val) =
        load_dolly_sft_splits("data/raw_01m/dolly_15k_ja.json", seq_len);
    let specs_2a: [(usize, usize); 4] = [(1, 230), (4, 38), (1, 225), (2, 89)];
    let m_ref_2a = 5052.0f32;

    let base_w_path = format!("{}/base_{}.f32", ckpt_dir, s_idx);
    let base_ev_path = format!("{}/base_eval_{}.txt", ckpt_dir, s_idx);

    let t_pre = std::time::Instant::now();
    set_rc_static_1d_kappa(1.0);
    backend::clear_pool();
    let (base_m, pre_mode) = if let Some(m_loaded) = load_dense_weights(&base_w_path, sd) {
        if s_idx < 5 && !std::path::Path::new(&base_ev_path).exists() {
            let bd = m_loaded.eval_sft_windows_bpb(&dolly_val, seq_len);
            let bg = (m_loaded.eval_bpb(en_val, 256, eval_win_pr)
                + m_loaded.eval_bpb(ja_va, 256, eval_win_pr)
                + m_loaded.eval_bpb(cd_va, 256, eval_win_cd))
                / 3.0;
            atomic_write_str(&base_ev_path, &format!("{:.8} {:.8}\n", bd, bg));
        }
        (m_loaded, "loaded_ckpt")
    } else {
        if let Some(sb) = soft_budget_secs {
            if *cells_ran_global > 0 && t_global.elapsed().as_secs_f64() + 28.0 > sb {
                return false;
            }
        }
        let mut bm = DenseTransformer::new(384, 6, 6, 1024, sd);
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
            let _ = bm.train_step_full(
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
        save_dense_weights(&base_w_path, &mut bm);
        if s_idx < 5 {
            let bd = bm.eval_sft_windows_bpb(&dolly_val, seq_len);
            let bg = (bm.eval_bpb(en_val, 256, eval_win_pr)
                + bm.eval_bpb(ja_va, 256, eval_win_pr)
                + bm.eval_bpb(cd_va, 256, eval_win_cd))
                / 3.0;
            atomic_write_str(&base_ev_path, &format!("{:.8} {:.8}\n", bd, bg));
        }
        (bm, "pretrained_400st")
    };
    let pre_secs = t_pre.elapsed().as_secs_f64();
    println!(
        "  [S2 Seed {}/10 ({}) | base {} in {:.2}s | elapsed={:.1}s]",
        s_idx + 1,
        sd,
        pre_mode,
        pre_secs,
        t_global.elapsed().as_secs_f64()
    );
    let _ = io::stdout().flush();

    struct SftB {
        x: Vec<usize>,
        y: Vec<usize>,
        act: Vec<usize>,
        batch: usize,
    }

    if need_2a {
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
        let tile_dens_2a = m_ref_2a / (tile_bytes as f32);
        let step_pre_2a = (tot_act_2a as f32 / 160.0) / (tile_bytes as f32);

        for (ci, c) in dir_cells.iter().enumerate() {
            if s_idx >= c.max_s_2a {
                continue;
            }
            let key = format!("D {}", ci);
            if done_2a.contains(&key) {
                continue;
            }
            if let Some(sb) = soft_budget_secs {
                let est = (*last_cell_secs * 1.25).max(16.0);
                if *cells_ran_global > 0 && t_global.elapsed().as_secs_f64() + est > sb {
                    return false;
                }
            }
            let t_c = std::time::Instant::now();
            set_rc_static_1d_kappa(c.k1d);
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
                let dtau = match c.dt_mode {
                    S2DtMode::Live => sb.act.len() as f32 / m_ref_2a,
                    S2DtMode::TileDensityPre => tile_dens_2a,
                    S2DtMode::StepMeanPre => step_pre_2a,
                    S2DtMode::StepMeanSft => 2.0,
                };
                let eff_lr = eval_rule_lr(cos_lr, dtau, c.rule);
                let _ = m.train_step_masked(
                    &sb.x, &sb.y, &sb.act, sb.batch, seq_len, eff_lr, 0.05, c.opt, dtau, false,
                );
                seen += sb.act.len();
            }
            let en = m.eval_response_bpb(en_val, 256, 96, eval_win_pr);
            let ja = m.eval_response_bpb(ja_va, 256, 96, eval_win_pr);
            let cd = m.eval_response_bpb(cd_va, 256, 96, eval_win_cd);
            let all = (en + ja + cd) / 3.0;
            let pr = 0.5 * (en + ja);
            let dt_s = t_c.elapsed().as_secs_f64();
            done_2a.insert(key);
            buf_2a.push_str(&format!("D {} {:.8} {:.8}\n", ci, all, pr));
            atomic_write_str(&p2a, &buf_2a);
            *cells_ran_global += 1;
            *last_cell_secs = 0.5 * (*last_cell_secs) + 0.5 * dt_s;
            println!(
                "    [2A s={} dir {:2}] {} | All={:.4} Pr={:.4} ({:.2}s | tot={:.1}s)",
                s_idx,
                ci,
                c.lbl,
                all,
                pr,
                dt_s,
                t_global.elapsed().as_secs_f64()
            );
            let _ = io::stdout().flush();
        }

        for (ai, &(lbl, static_mult, dyn_sqrt, max_s, _)) in acc_cells.iter().enumerate() {
            if s_idx >= max_s {
                continue;
            }
            let key = format!("A {}", ai);
            if done_2a.contains(&key) {
                continue;
            }
            if let Some(sb) = soft_budget_secs {
                let est = (*last_cell_secs * 1.25).max(16.0);
                if *cells_ran_global > 0 && t_global.elapsed().as_secs_f64() + est > sb {
                    return false;
                }
            }
            let t_c = std::time::Instant::now();
            set_rc_static_1d_kappa(1.0);
            let mut m = base_m.clone_weights();
            let mut acc_bufs: Vec<Buf> = Vec::new();
            m.for_each_param_mut(|p| acc_bufs.push(Buf::zeros(p.len())));
            let (mut acc_toks, mut seen_start, mut seen) = (0usize, 0usize, 0usize);
            for (bi, sb) in stream_2a.iter().enumerate() {
                if acc_toks == 0 {
                    seen_start = seen;
                }
                let m_act = sb.act.len();
                let _ = m.forward_backward_masked(&sb.x, &sb.y, &sb.act, sb.batch, seq_len);
                let mut idx = 0usize;
                m.for_each_param_mut(|p| {
                    #[cfg(feature = "cuda")]
                    fast_axpy_inplace(&mut acc_bufs[idx], &p.g, m_act as f32);
                    #[cfg(not(feature = "cuda"))]
                    {
                        acc_bufs[idx] = backend::axpy(&acc_bufs[idx], &p.g, m_act as f32);
                    }
                    idx += 1;
                });
                acc_toks += m_act;
                seen += m_act;
                if acc_toks >= 5052 || bi + 1 == stream_2a.len() {
                    let inv = 1.0f32 / (acc_toks as f32);
                    let mut idx2 = 0usize;
                    m.for_each_param_mut(|p| {
                        p.g.zero_fill();
                        #[cfg(feature = "cuda")]
                        fast_axpy_inplace(&mut p.g, &acc_bufs[idx2], inv);
                        #[cfg(not(feature = "cuda"))]
                        {
                            p.g = backend::axpy(&p.g, &acc_bufs[idx2], inv);
                        }
                        acc_bufs[idx2].zero_fill();
                        idx2 += 1;
                    });
                    let frac = seen_start as f32 / tot_act_2a as f32;
                    let cos_lr = if frac < 0.06 {
                        2.5e-4 * (frac / 0.06).max(0.15)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let mult = if dyn_sqrt {
                        ((acc_toks as f32) / m_ref_2a).sqrt()
                    } else {
                        static_mult
                    };
                    let _ = m.apply_optimizer(cos_lr * mult, 0.05, OptKind::NorMuon, 1.0, false);
                    acc_toks = 0;
                }
            }
            let en = m.eval_response_bpb(en_val, 256, 96, eval_win_pr);
            let ja = m.eval_response_bpb(ja_va, 256, 96, eval_win_pr);
            let cd = m.eval_response_bpb(cd_va, 256, 96, eval_win_cd);
            let all = (en + ja + cd) / 3.0;
            let dt_s = t_c.elapsed().as_secs_f64();
            done_2a.insert(key);
            buf_2a.push_str(&format!("A {} {:.8}\n", ai, all));
            atomic_write_str(&p2a, &buf_2a);
            *cells_ran_global += 1;
            *last_cell_secs = 0.5 * (*last_cell_secs) + 0.5 * dt_s;
            println!(
                "    [2A s={} acc {:2}] {} | All={:.4} ({:.2}s | tot={:.1}s)",
                s_idx,
                ai,
                lbl,
                all,
                dt_s,
                t_global.elapsed().as_secs_f64()
            );
            let _ = io::stdout().flush();
        }
    }

    if need_2b {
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
        let tile_dens_2b = m_ref_2b / (tile_bytes as f32);
        let step_pre_2b = (tot_act_2b as f32 / 160.0) / (tile_bytes as f32);
        let target_toks_2b = m_ref_2b.round() as usize;

        for (ci, c) in dir_cells.iter().enumerate() {
            if !c.run_2b {
                continue;
            }
            let key = format!("D {}", ci);
            if done_2b.contains(&key) {
                continue;
            }
            if let Some(sb) = soft_budget_secs {
                let est = (*last_cell_secs * 1.25).max(16.0);
                if *cells_ran_global > 0 && t_global.elapsed().as_secs_f64() + est > sb {
                    return false;
                }
            }
            let t_c = std::time::Instant::now();
            set_rc_static_1d_kappa(c.k1d);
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
                let dtau = match c.dt_mode {
                    S2DtMode::Live => sb.act.len() as f32 / m_ref_2b,
                    S2DtMode::TileDensityPre => tile_dens_2b,
                    S2DtMode::StepMeanPre => step_pre_2b,
                    S2DtMode::StepMeanSft => 2.0,
                };
                let eff_lr = eval_rule_lr(cos_lr, dtau, c.rule);
                let _ = m.train_step_masked(
                    &sb.x, &sb.y, &sb.act, sb.batch, seq_len, eff_lr, 0.05, c.opt, dtau, false,
                );
                seen += sb.act.len();
            }
            let id_bpb = m.eval_sft_windows_bpb(&dolly_val, seq_len);
            let gen_bpb = if c.eval_gen_2b {
                (m.eval_bpb(en_val, 256, eval_win_pr)
                    + m.eval_bpb(ja_va, 256, eval_win_pr)
                    + m.eval_bpb(cd_va, 256, eval_win_cd))
                    / 3.0
            } else {
                0.0
            };
            let dt_s = t_c.elapsed().as_secs_f64();
            done_2b.insert(key);
            buf_2b.push_str(&format!("D {} {:.8} {:.8}\n", ci, id_bpb, gen_bpb));
            atomic_write_str(&p2b, &buf_2b);
            *cells_ran_global += 1;
            *last_cell_secs = 0.5 * (*last_cell_secs) + 0.5 * dt_s;
            println!(
                "    [2B s={} dir {:2}] {} | Dolly={:.4} Gen={:.4} ({:.2}s | tot={:.1}s)",
                s_idx,
                ci,
                c.lbl,
                id_bpb,
                gen_bpb,
                dt_s,
                t_global.elapsed().as_secs_f64()
            );
            let _ = io::stdout().flush();
        }

        for (ai, &(lbl, static_mult, dyn_sqrt, _, eval_gen)) in acc_cells.iter().enumerate() {
            let key = format!("A {}", ai);
            if done_2b.contains(&key) {
                continue;
            }
            if let Some(sb) = soft_budget_secs {
                let est = (*last_cell_secs * 1.25).max(16.0);
                if *cells_ran_global > 0 && t_global.elapsed().as_secs_f64() + est > sb {
                    return false;
                }
            }
            let t_c = std::time::Instant::now();
            set_rc_static_1d_kappa(1.0);
            let mut m = base_m.clone_weights();
            let mut acc_bufs: Vec<Buf> = Vec::new();
            m.for_each_param_mut(|p| acc_bufs.push(Buf::zeros(p.len())));
            let (mut acc_toks, mut seen_start, mut seen) = (0usize, 0usize, 0usize);
            for (bi, sb) in stream_2b.iter().enumerate() {
                if acc_toks == 0 {
                    seen_start = seen;
                }
                let m_act = sb.act.len();
                let _ = m.forward_backward_masked(&sb.x, &sb.y, &sb.act, sb.batch, seq_len);
                let mut idx = 0usize;
                m.for_each_param_mut(|p| {
                    #[cfg(feature = "cuda")]
                    fast_axpy_inplace(&mut acc_bufs[idx], &p.g, m_act as f32);
                    #[cfg(not(feature = "cuda"))]
                    {
                        acc_bufs[idx] = backend::axpy(&acc_bufs[idx], &p.g, m_act as f32);
                    }
                    idx += 1;
                });
                acc_toks += m_act;
                seen += m_act;
                if acc_toks >= target_toks_2b || bi + 1 == stream_2b.len() {
                    let inv = 1.0f32 / (acc_toks as f32);
                    let mut idx2 = 0usize;
                    m.for_each_param_mut(|p| {
                        p.g.zero_fill();
                        #[cfg(feature = "cuda")]
                        fast_axpy_inplace(&mut p.g, &acc_bufs[idx2], inv);
                        #[cfg(not(feature = "cuda"))]
                        {
                            p.g = backend::axpy(&p.g, &acc_bufs[idx2], inv);
                        }
                        acc_bufs[idx2].zero_fill();
                        idx2 += 1;
                    });
                    let frac = seen_start as f32 / tot_act_2b as f32;
                    let cos_lr = if frac < 0.06 {
                        2.5e-4 * (frac / 0.06).max(0.15)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let mult = if dyn_sqrt {
                        ((acc_toks as f32) / m_ref_2b).sqrt()
                    } else {
                        static_mult
                    };
                    let _ = m.apply_optimizer(cos_lr * mult, 0.05, OptKind::NorMuon, 1.0, false);
                    acc_toks = 0;
                }
            }
            let id_bpb = m.eval_sft_windows_bpb(&dolly_val, seq_len);
            let gen_bpb = if eval_gen {
                (m.eval_bpb(en_val, 256, eval_win_pr)
                    + m.eval_bpb(ja_va, 256, eval_win_pr)
                    + m.eval_bpb(cd_va, 256, eval_win_cd))
                    / 3.0
            } else {
                0.0
            };
            let dt_s = t_c.elapsed().as_secs_f64();
            done_2b.insert(key);
            buf_2b.push_str(&format!("A {} {:.8} {:.8}\n", ai, id_bpb, gen_bpb));
            atomic_write_str(&p2b, &buf_2b);
            *cells_ran_global += 1;
            *last_cell_secs = 0.5 * (*last_cell_secs) + 0.5 * dt_s;
            println!(
                "    [2B s={} acc {:2}] {} | Dolly={:.4} Gen={:.4} ({:.2}s | tot={:.1}s)",
                s_idx,
                ai,
                lbl,
                id_bpb,
                gen_bpb,
                dt_s,
                t_global.elapsed().as_secs_f64()
            );
            let _ = io::stdout().flush();
        }
    }

    set_rc_static_1d_kappa(1.0);
    true
}

pub(crate) fn run_rev10_suite2_job(
    corpora: &[&[u8]; 3],
    en_val: &[u8],
    ja_va: &[u8],
    cd_va: &[u8],
    s_idx: usize,
    part: &str,
) {
    let t0 = std::time::Instant::now();
    let mut ran = 0usize;
    let mut est = 14.0f64;
    let _ = run_rev10_suite2_job_budgeted(
        corpora, en_val, ja_va, cd_va, s_idx, part, &t0, None, &mut ran, &mut est,
    );
}

pub(crate) fn run_rev10_suite2_range(
    corpora: &[&[u8]; 3],
    en_val: &[u8],
    ja_va: &[u8],
    cd_va: &[u8],
    start_idx: usize,
    end_idx: usize,
    part: &str,
) {
    let t0 = std::time::Instant::now();
    let mut ran = 0usize;
    let mut est = 14.0f64;
    for s_idx in start_idx..=end_idx {
        let _ = run_rev10_suite2_job_budgeted(
            corpora, en_val, ja_va, cd_va, s_idx, part, &t0, None, &mut ran, &mut est,
        );
    }
    println!(
        "  [RANGE TIMING] seeds={}..={} part={} cells_ran={} elapsed={:.2}s",
        start_idx,
        end_idx,
        part,
        ran,
        t0.elapsed().as_secs_f64()
    );
    let _ = io::stdout().flush();
}

pub(crate) fn run_rev10_suite2_auto(
    corpora: &[&[u8]; 3],
    en_val: &[u8],
    ja_va: &[u8],
    cd_va: &[u8],
    soft_budget_secs: f64,
) {
    let ckpt_dir = "/tmp/rev10_s2_ckpt";
    let t0 = std::time::Instant::now();
    let (done0, total) = count_s2_total_and_done(ckpt_dir);
    println!(
        "  [S2-AUTO START] progress={}/{} ({:.1}%) | soft_budget={:.0}s",
        done0,
        total,
        100.0 * (done0 as f64) / (total.max(1) as f64),
        soft_budget_secs
    );
    let _ = io::stdout().flush();
    let mut ran = 0usize;
    let mut est = 14.0f64;
    let mut finished_all = true;
    for s_idx in 0..10 {
        let ok = run_rev10_suite2_job_budgeted(
            corpora,
            en_val,
            ja_va,
            cd_va,
            s_idx,
            "all",
            &t0,
            Some(soft_budget_secs),
            &mut ran,
            &mut est,
        );
        if !ok {
            finished_all = false;
            break;
        }
    }
    let (done1, _) = count_s2_total_and_done(ckpt_dir);
    println!(
        "  [S2-AUTO CHUNK DONE] progress={}/{} ({:.1}%) | cells_ran={} | ema_cell={:.2}s | elapsed={:.2}s",
        done1,
        total,
        100.0 * (done1 as f64) / (total.max(1) as f64),
        ran,
        est,
        t0.elapsed().as_secs_f64()
    );
    if finished_all && done1 == total {
        println!("  [ALL_S2_COMPLETE] Running unified Suite 2A/2B summary...");
        run_rev10_suite2_summary();
    }
    let _ = io::stdout().flush();
}
pub(crate) fn run_rev10_suite2_summary() {
    let ckpt_dir = "/tmp/rev10_s2_ckpt";
    let dir_cells = s2_dir_cells();
    let acc_cells = s2_acc_cells();
    let can_2 = dir_cells.len() - 1;
    assert!(matches!(dir_cells[can_2].opt, OptKind::RcMuon(20)));

    let mut s2a_dir_all = vec![Vec::new(); dir_cells.len()];
    let mut s2a_dir_pr = vec![Vec::new(); dir_cells.len()];
    let mut s2a_acc_all = vec![Vec::new(); acc_cells.len()];

    let mut s2b_dir_id = vec![Vec::new(); dir_cells.len()];
    let mut s2b_dir_gen = vec![Vec::new(); dir_cells.len()];
    let mut s2b_acc_id = vec![Vec::new(); acc_cells.len()];
    let mut s2b_acc_gen = vec![Vec::new(); acc_cells.len()];
    let mut base_dolly_id = Vec::new();
    let mut base_gen192k = Vec::new();

    for s_idx in 0..10 {
        let p2a = format!("{}/s2a_{}.txt", ckpt_dir, s_idx);
        let raw =
            std::fs::read_to_string(&p2a).unwrap_or_else(|e| panic!("missing {}: {}", p2a, e));
        for line in raw.lines() {
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.is_empty() {
                continue;
            }
            match toks[0] {
                "D" => {
                    let ci: usize = toks[1].parse().unwrap();
                    let all: f32 = toks[2].parse().unwrap();
                    let pr: f32 = toks[3].parse().unwrap();
                    s2a_dir_all[ci].push(all);
                    s2a_dir_pr[ci].push(pr);
                }
                "A" => {
                    let ai: usize = toks[1].parse().unwrap();
                    let all: f32 = toks[2].parse().unwrap();
                    s2a_acc_all[ai].push(all);
                }
                _ => {}
            }
        }
        if s_idx < 5 {
            let pev = format!("{}/base_eval_{}.txt", ckpt_dir, s_idx);
            let rev =
                std::fs::read_to_string(&pev).unwrap_or_else(|e| panic!("missing {}: {}", pev, e));
            let etoks: Vec<&str> = rev.split_whitespace().collect();
            base_dolly_id.push(etoks[0].parse::<f32>().unwrap());
            base_gen192k.push(etoks[1].parse::<f32>().unwrap());

            let p2b = format!("{}/s2b_{}.txt", ckpt_dir, s_idx);
            let rawb =
                std::fs::read_to_string(&p2b).unwrap_or_else(|e| panic!("missing {}: {}", p2b, e));
            for line in rawb.lines() {
                let toks: Vec<&str> = line.split_whitespace().collect();
                if toks.is_empty() {
                    continue;
                }
                match toks[0] {
                    "D" => {
                        let ci: usize = toks[1].parse().unwrap();
                        let id_v: f32 = toks[2].parse().unwrap();
                        let gn_v: f32 = toks[3].parse().unwrap();
                        s2b_dir_id[ci].push(id_v);
                        s2b_dir_gen[ci].push(gn_v);
                    }
                    "A" => {
                        let ai: usize = toks[1].parse().unwrap();
                        let id_v: f32 = toks[2].parse().unwrap();
                        let gn_v: f32 = toks[3].parse().unwrap();
                        s2b_acc_id[ai].push(id_v);
                        s2b_acc_gen[ai].push(gn_v);
                    }
                    _ => {}
                }
            }
        }
    }

    let rc_2a = &s2a_dir_all[can_2];
    assert_eq!(rc_2a.len(), 10);
    let (rc2a_m, _) = mean_std(rc_2a);
    let (rc2a_5m, _) = mean_std(&rc_2a[..5]);
    let (rc2a_pr_m, rc2a_pr_s) = mean_std(&s2a_dir_pr[can_2]);
    println!(
        "\n  === [UNIFIED SUITE 2A SUMMARY (vs CANONICAL RC-Muon rc=20: 10s={:.4}, first-5s={:.4}, Prose={:.4}+/-{:.4})] ===",
        rc2a_m, rc2a_5m, rc2a_pr_m, rc2a_pr_s
    );
    for (ci, c) in dir_cells.iter().enumerate() {
        let n = c.max_s_2a;
        assert_eq!(s2a_dir_all[ci].len(), n);
        let (ma, sa) = mean_std(&s2a_dir_all[ci]);
        if ci == can_2 {
            println!("  {} | n={:2} | All={:.4}+/-{:.4} [REF]", c.lbl, n, ma, sa);
        } else {
            let (da, sda, ta, cl, ch, w) = paired_t_ci(&rc_2a[..n], &s2a_dir_all[ci]);
            let ref_m = if n == 10 { rc2a_m } else { rc2a_5m };
            assert!(
                (((ref_m - ma) as f64) - da).abs() < 1e-4,
                "2A pairing mismatch on {}",
                c.lbl
            );
            let p_v = p_two_sided_t(ta.abs() as f64, n - 1);
            println!(
                "  {} | n={:2} | All={:.4}+/-{:.4} | RC20-Row d={:+.4}+/-{:.4} t({})={:+.2} p={:.3e} CI=[{:+.4},{:+.4}]({}/{})",
                c.lbl, n, ma, sa, da, sda, n - 1, ta, p_v, cl, ch, w, n
            );
        }
    }
    for (ai, &(lbl, _, _, n, _)) in acc_cells.iter().enumerate() {
        assert_eq!(s2a_acc_all[ai].len(), n);
        let (ma, sa) = mean_std(&s2a_acc_all[ai]);
        let (da, sda, ta, cl, ch, w) = paired_t_ci(&rc_2a[..n], &s2a_acc_all[ai]);
        let ref_m = if n == 10 { rc2a_m } else { rc2a_5m };
        assert!(
            (((ref_m - ma) as f64) - da).abs() < 1e-4,
            "2A acc pairing mismatch on {}",
            lbl
        );
        let p_v = p_two_sided_t(ta.abs() as f64, n - 1);
        println!(
            "  {} | n={:2} | All={:.4}+/-{:.4} | RC20-Row d={:+.4}+/-{:.4} t({})={:+.2} p={:.3e} CI=[{:+.4},{:+.4}]({}/{})",
            lbl, n, ma, sa, da, sda, n - 1, ta, p_v, cl, ch, w, n
        );
    }

    let (bd_m, bd_s) = mean_std(&base_dolly_id);
    let (bg_m, bg_s) = mean_std(&base_gen192k);
    let rc_2b_id = &s2b_dir_id[can_2];
    let rc_2b_gen = &s2b_dir_gen[can_2];
    let (rc2b_id_m, _) = mean_std(rc_2b_id);
    let (rc2b_gn_m, _) = mean_std(rc_2b_gen);
    println!(
        "\n  === [UNIFIED SUITE 2B SUMMARY: 5-SEED DOLLY-15K JA (Base DollyResp={:.4}+/-{:.4}, Base Gen192K={:.4}+/-{:.4})] ===",
        bd_m, bd_s, bg_m, bg_s
    );
    for (ci, c) in dir_cells.iter().enumerate() {
        if !c.run_2b {
            println!("  {} | [2A-only]", c.lbl);
            continue;
        }
        let (mi, si) = mean_std(&s2b_dir_id[ci]);
        let (mg, sg) = mean_std(&s2b_dir_gen[ci]);
        if ci == can_2 {
            println!(
                "  {} | DollyResp={:.4}+/-{:.4} | Gen192K={:.4}+/-{:.4} [REF]",
                c.lbl, mi, si, mg, sg
            );
        } else {
            let (di, sdi, ti, cl, ch, w) = paired_t_ci(rc_2b_id, &s2b_dir_id[ci]);
            assert!(
                (((rc2b_id_m - mi) as f64) - di).abs() < 1e-4,
                "2B ID pairing mismatch on {}",
                c.lbl
            );
            let pi = p_two_sided_t(ti.abs() as f64, 4);
            if c.eval_gen_2b {
                let (dg, sdg, tg, _, _, wg) = paired_t_ci(rc_2b_gen, &s2b_dir_gen[ci]);
                assert!(
                    (((rc2b_gn_m - mg) as f64) - dg).abs() < 1e-4,
                    "2B Gen pairing mismatch on {}",
                    c.lbl
                );
                let pg = p_two_sided_t(tg.abs() as f64, 4);
                println!(
                    "  {} | DollyResp={:.4}+/-{:.4} | RC20-Row ID d={:+.4}+/-{:.4} t(4)={:+.2} p={:.3e} [{:+.4},{:+.4}]({}/5) | Gen192K={:.4}+/-{:.4} (Gen d={:+.4}+/-{:.4} t={:+.2} p={:.3e} {}/5)",
                    c.lbl, mi, si, di, sdi, ti, pi, cl, ch, w, mg, sg, dg, sdg, tg, pg, wg
                );
            } else {
                println!(
                    "  {} | DollyResp={:.4}+/-{:.4} | RC20-Row ID d={:+.4}+/-{:.4} t(4)={:+.2} p={:.3e} [{:+.4},{:+.4}]({}/5)",
                    c.lbl, mi, si, di, sdi, ti, pi, cl, ch, w
                );
            }
        }
    }
    for (ai, &(lbl, _, _, _, eval_gen)) in acc_cells.iter().enumerate() {
        let (mi, si) = mean_std(&s2b_acc_id[ai]);
        let (mg, sg) = mean_std(&s2b_acc_gen[ai]);
        let (di, sdi, ti, cl, ch, w) = paired_t_ci(rc_2b_id, &s2b_acc_id[ai]);
        assert!(
            (((rc2b_id_m - mi) as f64) - di).abs() < 1e-4,
            "2B acc ID pairing mismatch on {}",
            lbl
        );
        let pi = p_two_sided_t(ti.abs() as f64, 4);
        if eval_gen {
            let (dg, sdg, tg, _, _, wg) = paired_t_ci(rc_2b_gen, &s2b_acc_gen[ai]);
            assert!(
                (((rc2b_gn_m - mg) as f64) - dg).abs() < 1e-4,
                "2B acc Gen pairing mismatch on {}",
                lbl
            );
            let pg = p_two_sided_t(tg.abs() as f64, 4);
            println!(
                "  {} | DollyResp={:.4}+/-{:.4} | RC20-Row ID d={:+.4}+/-{:.4} t(4)={:+.2} p={:.3e} [{:+.4},{:+.4}]({}/5) | Gen192K={:.4}+/-{:.4} (Gen d={:+.4}+/-{:.4} t={:+.2} p={:.3e} {}/5)",
                lbl, mi, si, di, sdi, ti, pi, cl, ch, w, mg, sg, dg, sdg, tg, pg, wg
            );
        } else {
            println!(
                "  {} | DollyResp={:.4}+/-{:.4} | RC20-Row ID d={:+.4}+/-{:.4} t(4)={:+.2} p={:.3e} [{:+.4},{:+.4}]({}/5)",
                lbl, mi, si, di, sdi, ti, pi, cl, ch, w
            );
        }
    }
    println!("  [ASSERTIONS PASSED] All 2A (10s & 5s) and 2B (ID & Gen192K) paired contrasts satisfy |mean(Ref)-mean(Row)-mean(Ref-Row)| < 1e-4.");
    let _ = io::stdout().flush();
}

pub(crate) fn run_rev10_suite2(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    run_rev10_suite2_range(corpora, en_val, ja_va, cd_va, 0, 9, "all");
    run_rev10_suite2_summary();
}

pub(crate) fn run_rev10_suite3(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win_pr = 128usize;
    let eval_win_cd = 512usize;

    println!("\n==========================================================================================");
    println!("  REV10 UNIFIED SUITE 3: 5-SEED SPARSE MoE PARETO FRONTIER — SINGLE EXECUTION");
    println!("==========================================================================================");

    #[derive(Clone, Copy)]
    enum MoeKind {
        NorMuonRule(DynRule),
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
        DynamicRc {
            rm: i32,
            k1d: f32,
        },
    }

    let inv_sqrt8 = 1.0f32 / 8.0f32.sqrt();
    let moe_cells: &[(&str, MoeKind)] = &[
        (
            "NorMuon Static 0.25x                          ",
            MoeKind::NorMuonRule(DynRule::Static(0.25)),
        ),
        (
            "NorMuon Static 0.50x                          ",
            MoeKind::NorMuonRule(DynRule::Static(0.50)),
        ),
        (
            "NorMuon Static 0.75x                          ",
            MoeKind::NorMuonRule(DynRule::Static(0.75)),
        ),
        (
            "NorMuon Static 1.00x                          ",
            MoeKind::NorMuonRule(DynRule::Static(1.00)),
        ),
        (
            "NorMuon Static 1.50x                          ",
            MoeKind::NorMuonRule(DynRule::Static(1.50)),
        ),
        (
            "NorMuon Static 2.00x                          ",
            MoeKind::NorMuonRule(DynRule::Static(2.00)),
        ),
        (
            "NorMuon Batch Sqrt(dtau_batch)                ",
            MoeKind::NorMuonRule(DynRule::SqrtDtau),
        ),
        (
            "Hunyuan Static Expert-LR (1.0x/0.354x + Frz)  ",
            MoeKind::HunyuanLr {
                sh_mult: 1.0,
                exp_mult: inv_sqrt8,
                freeze: true,
            },
        ),
        (
            "Hunyuan Static Expert-LR (1.0x/0.500x + Frz)  ",
            MoeKind::HunyuanLr {
                sh_mult: 1.0,
                exp_mult: 0.50,
                freeze: true,
            },
        ),
        (
            "Malladi Static Mean-dtau=2.0 (Uniform + Frz)  ",
            MoeKind::StaticMalladi {
                kappa_sh: 2.0,
                kappa_exp: 2.0,
                freeze: true,
            },
        ),
        (
            "Hunyuan+Malladi Static (sh=2.0,exp=0.25 + Frz)",
            MoeKind::StaticMalladi {
                kappa_sh: 2.0,
                kappa_exp: 0.25,
                freeze: true,
            },
        ),
        (
            "Decomp: 1.0x + 0-FLOP Idle Freeze Only (rc=17)",
            MoeKind::DynamicRc { rm: 17, k1d: 1.0 },
        ),
        (
            "Decomp: Clock-beta2 Only + Frz [Marek] (rc=12)",
            MoeKind::DynamicRc { rm: 12, k1d: 1.0 },
        ),
        (
            "Decomp: Clock-WD Only + Frz (rc=13)           ",
            MoeKind::DynamicRc { rm: 13, k1d: 1.0 },
        ),
        (
            "Decomp: Token-Sum + Idle Freeze (rc=9)        ",
            MoeKind::DynamicRc { rm: 9, k1d: 1.0 },
        ),
        (
            "Decomp: Token-Sum + Sqrt + Idle Freeze (rc=10)",
            MoeKind::DynamicRc { rm: 10, k1d: 1.0 },
        ),
        (
            "Decomp: Dynamic beta1-Clock Only + Frz (rc=11)",
            MoeKind::DynamicRc { rm: 11, k1d: 1.0 },
        ),
        (
            "Abl: 2D-Only Dynamic Data-Clock (mu=1, rc=16) ",
            MoeKind::DynamicRc { rm: 16, k1d: 1.0 },
        ),
        (
            "Abl: 1D+2D Dynamic Data-Clock Only (mu=1,rc=7)",
            MoeKind::DynamicRc { rm: 7, k1d: 1.0 },
        ),
        (
            "Abl: 2D-Only Dynamic RC-Muon (Step 1D, rc=19) ",
            MoeKind::DynamicRc { rm: 19, k1d: 1.0 },
        ),
        (
            "Abl: 1D+2D Dynamic RC-Muon (+Sqrt, rc=8)      ",
            MoeKind::DynamicRc { rm: 8, k1d: 1.0 },
        ),
        (
            "Online RC-Muon (2D-Dyn + 1D-CausalMean, rc=21)",
            MoeKind::DynamicRc { rm: 21, k1d: 1.0 },
        ),
        (
            "CANONICAL RC-Muon (2D-Dyn + 1D-Malladi, rc=20)",
            MoeKind::DynamicRc { rm: 20, k1d: 2.0 },
        ),
    ];
    let can_3 = moe_cells.len() - 1;
    assert!(matches!(
        moe_cells[can_3].1,
        MoeKind::DynamicRc { rm: 20, .. }
    ));

    let seeds5 = [20261214u64, 20261215, 20261216, 20261217, 20261218];
    let mut moe_all = vec![Vec::new(); moe_cells.len()];
    let mut moe_pr = vec![Vec::new(); moe_cells.len()];
    let mut moe_cd = vec![Vec::new(); moe_cells.len()];
    let mut moe_fg = vec![Vec::new(); moe_cells.len()];
    let (mut b_all_v, mut b_pr_v, mut b_cd_v) = (Vec::new(), Vec::new(), Vec::new());

    struct ContB {
        x: Vec<usize>,
        y: Vec<usize>,
        batch: usize,
        nt: usize,
    }

    for &sd in &seeds5 {
        set_rc_static_1d_kappa(1.0);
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
        let b_en = moe_base.eval_bpb(en_val, 256, eval_win_pr);
        let b_ja = moe_base.eval_bpb(ja_va, 256, eval_win_pr);
        let b_cd = moe_base.eval_bpb(cd_va, 256, eval_win_cd);
        b_all_v.push((b_en + b_ja + b_cd) / 3.0);
        b_pr_v.push(0.5 * (b_en + b_ja));
        b_cd_v.push(b_cd);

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
        for (ci, &(_, kind)) in moe_cells.iter().enumerate() {
            backend::clear_pool();
            let mut m = moe_base.clone_weights();
            for (si, cb) in cstream.iter().enumerate() {
                let frac = si as f32 / 60.0;
                let cos_lr =
                    cont_lr * (0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
                match kind {
                    MoeKind::NorMuonRule(rule) => {
                        let eff_lr = eval_rule_lr(cos_lr, cb.nt as f32, rule);
                        let _ = m.train_step(
                            &cb.x,
                            &cb.y,
                            cb.batch,
                            seq_len,
                            eff_lr,
                            0.05,
                            OptKind::NorMuon,
                            tile_bytes as f32,
                            1024.0,
                        );
                    }
                    MoeKind::StaticMalladi {
                        kappa_sh,
                        kappa_exp,
                        freeze,
                    } => {
                        let _ = m.train_step_rev9_static(
                            &cb.x, &cb.y, cb.batch, seq_len, cos_lr, 0.05, true, kappa_sh,
                            kappa_exp, freeze,
                        );
                    }
                    MoeKind::HunyuanLr {
                        sh_mult,
                        exp_mult,
                        freeze,
                    } => {
                        let _ = m.train_step_rev9_static(
                            &cb.x, &cb.y, cb.batch, seq_len, cos_lr, 0.05, false, sh_mult,
                            exp_mult, freeze,
                        );
                    }
                    MoeKind::DynamicRc { rm, k1d } => {
                        set_rc_static_1d_kappa(k1d);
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
            moe_cd[ci].push(cd);
            moe_fg[ci].push(cd - b_cd);
        }
    }

    let (ba, bas) = mean_std(&b_all_v);
    let (bp, bps) = mean_std(&b_pr_v);
    let (bc, bcs) = mean_std(&b_cd_v);
    println!(
        "  [300-Step Pretrained MoE Base (5s)] | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Code={:.4}+/-{:.4}",
        ba, bas, bp, bps, bc, bcs
    );
    for (ci, &(lbl, _)) in moe_cells.iter().enumerate() {
        let (ma, sa) = mean_std(&moe_all[ci]);
        let (mp, sp) = mean_std(&moe_pr[ci]);
        let (mf, sf) = mean_std(&moe_fg[ci]);
        if ci == can_3 {
            println!(
                "  {} | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Forget={:+.4}+/-{:.4} [REF]",
                lbl, ma, sa, mp, sp, mf, sf
            );
        } else {
            let (da, _, ta, _, _, wa) = paired_t_ci(&moe_all[can_3], &moe_all[ci]);
            let (dp, _, tp, cpl, cph, wp) = paired_t_ci(&moe_pr[can_3], &moe_pr[ci]);
            let (df, _, tf, cfl, cfh, wf) = paired_t_ci(&moe_fg[can_3], &moe_fg[ci]);
            let pp = p_two_sided_t(tp.abs() as f64, 4);
            let pf = p_two_sided_t(tf.abs() as f64, 4);
            println!(
                "  {} | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Forget={:+.4}+/-{:.4} | RC20-Row All d={:+.4} t={:+.2}({}/5) | Pr d={:+.4} t={:+.2} p={:.2e} [{:+.4},{:+.4}]({}/5) | Fg d={:+.4} t={:+.2} p={:.2e} [{:+.4},{:+.4}]({}/5)",
                lbl, ma, sa, mp, sp, mf, sf, da, ta, wa, dp, tp, pp, cpl, cph, wp, df, tf, pf, cfl, cfh, wf
            );
        }
    }
    let _ = io::stdout().flush();
    set_rc_static_1d_kappa(1.0);
}
