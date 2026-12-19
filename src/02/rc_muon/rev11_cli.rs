#[allow(unused_imports)]
use super::*;

const S1_SEEDS10: [u64; 10] = [
    20261214, 20261215, 20261216, 20261217, 20261218, 20261219, 20261220, 20261221, 20261222,
    20261223,
];

fn p_two_sided_t_s1(t_abs: f64, df: usize) -> f64 {
    if t_abs <= 0.0 {
        return 1.0;
    }
    let d = df as f64;
    let x = d / (d + t_abs * t_abs);
    let a = 0.5 * d;
    let beta_a_half = if df % 2 == 0 {
        let mut b = 2.0f64;
        let mut k = 1usize;
        while k < df / 2 {
            let kf = k as f64;
            b *= kf / (kf + 0.5);
            k += 1;
        }
        b
    } else {
        let mut b = std::f64::consts::PI;
        let mut k = 0usize;
        while 2 * k + 1 < df {
            let af = (k as f64) + 0.5;
            b *= af / (af + 0.5);
            k += 1;
        }
        b
    };
    let mut sum = 0.0f64;
    let mut coeff = 1.0f64;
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

fn t_crit_95(df: usize) -> f64 {
    match df {
        2 => 4.3026527,
        4 => 2.7764451,
        7 => 2.3646243,
        9 => 2.2621572,
        _ => 2.0,
    }
}

fn mean_sd_f64_s1(v: &[f64]) -> (f64, f64) {
    let n = v.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let m = v.iter().sum::<f64>() / (n as f64);
    if n < 2 {
        return (m, 0.0);
    }
    let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / ((n - 1) as f64);
    (m, var.sqrt())
}

fn paired_stats_f64(ref_v: &[f64], row_v: &[f64]) -> (f64, f64, f64, f64, f64, f64, usize) {
    let n = ref_v.len().min(row_v.len());
    assert!(n >= 2);
    let diffs: Vec<f64> = (0..n).map(|i| ref_v[i] - row_v[i]).collect();
    let (m, sd) = mean_sd_f64_s1(&diffs);
    let se = sd / (n as f64).sqrt();
    let t = if se > 1e-15 { m / se } else { 0.0 };
    let df = n - 1;
    let tc = t_crit_95(df);
    let p = p_two_sided_t_s1(t.abs(), df);
    let wins = diffs.iter().filter(|&&d| d < 0.0).count();
    (m, sd, t, p, m - tc * se, m + tc * se, wins)
}

#[derive(Clone, Copy)]
struct S1Rev11Cell {
    lbl: &'static str,
    opt: OptKind,
    rule: DynRule,
    fixed_dt: Option<f32>,
    k1d_4t: f32,
    k1d_mr: f32,
    max_s_4t: usize,
    max_s_mr: usize,
}

fn s1_rev11_cells() -> &'static [S1Rev11Cell] {
    &[
        S1Rev11Cell {
            lbl: "NorMuon Static 1.00x eta*(1)                  ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 10,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "NorMuon Static 1.50x [5s]                     ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(1.50),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 5,
            max_s_mr: 5,
        },
        S1Rev11Cell {
            lbl: "NorMuon Static 2.00x (Interior LR-Only Best)  ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(2.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 10,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "NorMuon Static 2.50x [5s]                     ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(2.50),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 5,
            max_s_mr: 5,
        },
        S1Rev11Cell {
            lbl: "NorMuon Static 3.00x [5s]                     ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(3.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 5,
            max_s_mr: 5,
        },
        S1Rev11Cell {
            lbl: "NorMuon Static 3.50x [5s]                     ",
            opt: OptKind::NorMuon,
            rule: DynRule::Static(3.50),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 5,
            max_s_mr: 5,
        },
        S1Rev11Cell {
            lbl: "NorMuon Dynamic Sqrt(dtau)*eta*(1)            ",
            opt: OptKind::NorMuon,
            rule: DynRule::SqrtDtau,
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 5,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "NorMuon Dynamic Lin(dtau)*eta*(1) [5s]        ",
            opt: OptKind::NorMuon,
            rule: DynRule::LinearDtau,
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 5,
            max_s_mr: 5,
        },
        S1Rev11Cell {
            lbl: "NorMuon Token-Sum 1.00x (Step Clock, rc=9)    ",
            opt: OptKind::RcMuon(9),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 5,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "NorMuon Token-Sum + Sqrt(dtau) (rc=10)        ",
            opt: OptKind::RcMuon(10),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 10,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "Malladi Static Mean-dtau=2.5 Clock-Only (mu=1)",
            opt: OptKind::RcMuon(7),
            rule: DynRule::Static(1.00),
            fixed_dt: Some(2.5),
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            max_s_4t: 0,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "Malladi Static Mean-dtau=2.5 Matched (+Sqrt)  ",
            opt: OptKind::RcMuon(8),
            rule: DynRule::Static(1.00),
            fixed_dt: Some(2.5),
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            max_s_4t: 0,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "Decomp: Clock-beta2 Only [Marek et al.](rc=12)",
            opt: OptKind::RcMuon(12),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 0,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "Decomp: Clock-WD Only (rc=13) [5s]            ",
            opt: OptKind::RcMuon(13),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 0,
            max_s_mr: 5,
        },
        S1Rev11Cell {
            lbl: "Decomp: Token-Sum+b2+WD (Step b1, rc=14) [5s] ",
            opt: OptKind::RcMuon(14),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 0,
            max_s_mr: 5,
        },
        S1Rev11Cell {
            lbl: "Decomp: Clock-beta1 Only (mu=1, rc=11)        ",
            opt: OptKind::RcMuon(11),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 0,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "Decomp: 2D-Only Dynamic Data-Clock (mu=1, 16) ",
            opt: OptKind::RcMuon(16),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 5,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "Abl: 1D+2D Dynamic Data-Clock Only (mu=1, 7)  ",
            opt: OptKind::RcMuon(7),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 10,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "1D-Comp(i):  2D-Dyn + 1D Unscaled (1.0x,rc=19)",
            opt: OptKind::RcMuon(19),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 10,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "1D-Comp(ii): 2D-Dyn + 1D LR-Only Sqrt(k)(rc23)",
            opt: OptKind::RcMuon(23),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            max_s_4t: 10,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "1D-Comp(iii) CANONICAL: 2D-Dyn+1D-Malladi(20) ",
            opt: OptKind::RcMuon(20),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            max_s_4t: 10,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "Online RC-Muon: 2D-Dyn + 1D Causal(tau/t,rc21)",
            opt: OptKind::RcMuon(21),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            max_s_4t: 0,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "1D-Comp(iv): 1D+2D Dynamic RC-Muon (dtau,rc=8)",
            opt: OptKind::RcMuon(8),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            max_s_4t: 0,
            max_s_mr: 10,
        },
        S1Rev11Cell {
            lbl: "RC-Muon + Opt Persistence (2D-Pers+1D-Mal,22) ",
            opt: OptKind::RcMuon(22),
            rule: DynRule::Static(1.00),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            max_s_4t: 10,
            max_s_mr: 10,
        },
    ]
}

fn atomic_write_s1(path: &str, content: &str) {
    let tmp = format!("{}.tmp.{}", path, std::process::id());
    std::fs::write(&tmp, content.as_bytes()).expect("failed to write tmp s1 ckpt");
    std::fs::rename(&tmp, path).expect("failed to rename tmp s1 ckpt");
}

fn load_s1_seed_ckpt(path: &str) -> (String, std::collections::HashMap<String, [f64; 5]>) {
    let mut map = std::collections::HashMap::new();
    let mut clean = String::new();
    if let Ok(raw) = std::fs::read_to_string(path) {
        for line in raw.lines() {
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.len() == 6 && t[0] == "T1" {
                if let (Ok(en), Ok(ja), Ok(cd), Ok(al), Ok(pr)) = (
                    t[1].parse(),
                    t[2].parse(),
                    t[3].parse(),
                    t[4].parse(),
                    t[5].parse(),
                ) {
                    if map.insert("T1".to_string(), [en, ja, cd, al, pr]).is_none() {
                        clean.push_str(line);
                        clean.push('\n');
                    }
                }
            } else if t.len() == 7 && (t[0] == "T4" || t[0] == "MR") {
                let key = format!("{} {}", t[0], t[1]);
                if let (Ok(en), Ok(ja), Ok(cd), Ok(al), Ok(pr)) = (
                    t[2].parse(),
                    t[3].parse(),
                    t[4].parse(),
                    t[5].parse(),
                    t[6].parse(),
                ) {
                    if map.insert(key, [en, ja, cd, al, pr]).is_none() {
                        clean.push_str(line);
                        clean.push('\n');
                    }
                }
            }
        }
    }
    (clean, map)
}

fn count_s1_done(ckpt_dir: &str) -> (usize, usize) {
    let cells = s1_rev11_cells();
    let mut total = 0usize;
    let mut done = 0usize;
    for s_idx in 0..10 {
        let (_, map) = load_s1_seed_ckpt(&format!("{}/seed_{}.txt", ckpt_dir, s_idx));
        total += 1;
        if map.contains_key("T1") {
            done += 1;
        }
        for (ci, c) in cells.iter().enumerate() {
            if s_idx < c.max_s_4t {
                total += 1;
                if map.contains_key(&format!("T4 {}", ci)) {
                    done += 1;
                }
            }
            if s_idx < c.max_s_mr {
                total += 1;
                if map.contains_key(&format!("MR {}", ci)) {
                    done += 1;
                }
            }
        }
    }
    (done, total)
}

pub(crate) fn run_rev11_suite1_auto(
    corpora: &[&[u8]; 3],
    en_val: &[u8],
    ja_va: &[u8],
    cd_va: &[u8],
    soft_budget_secs: f64,
) {
    let t_global = Instant::now();
    let ckpt_dir = "/tmp/rev11_s1_ckpt";
    let _ = std::fs::create_dir_all(ckpt_dir);

    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win_pr = 128usize;
    let eval_win_cd = 512usize;
    let eta_star = 2.00e-3f32;
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;

    let bit_path = format!("{}/bit_check_23.txt", ckpt_dir);
    if !std::path::Path::new(&bit_path).exists() {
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

        backend::clear_pool();
        let mut m_t = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        for st in 0..10 {
            let mut idx = 0usize;
            m_t.for_each_param_mut(|p| {
                p.g = Buf::from_slice(&grad_snaps[st][idx]);
                idx += 1;
            });
            let _ = m_t.apply_optimizer(eta_star, 0.05, OptKind::RcMuon(23), 1.0, false);
        }
        let mut tw = Vec::new();
        m_t.for_each_param_mut(|p| tw.extend_from_slice(&p.w.to_vec()));
        let diff_bits = ref_w
            .iter()
            .zip(&tw)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "  [BIT-CHECK] rc_mode=23 vs NorMuon at dtau=1.0, k1d=1.0 (10 steps): differing_f32_bits = {} / {}",
            diff_bits,
            ref_w.len()
        );
        assert_eq!(diff_bits, 0, "rc_mode=23 broke dtau=1.0 bit-exactness!");
        atomic_write_s1(&bit_path, &format!("0 / {}\n", ref_w.len()));
    }

    let cells = s1_rev11_cells();
    let mut step_tiles_mr = Vec::new();
    {
        let sched = [1usize, 4, 2, 3];
        let (mut acc, mut idx) = (0usize, 0usize);
        while acc < total_tiles {
            let nt = sched[idx % sched.len()].min(total_tiles - acc);
            step_tiles_mr.push(nt);
            acc += nt;
            idx += 1;
        }
    }
    let step_tiles_4t = vec![4usize; total_tiles / 4];

    let mut cells_ran = 0usize;
    let mut last_cell_secs = 11.2f64;

    for s_idx in 0..10 {
        let p_seed = format!("{}/seed_{}.txt", ckpt_dir, s_idx);
        let (mut buf, mut done_map) = load_s1_seed_ckpt(&p_seed);

        let need_t1 = !done_map.contains_key("T1");
        let need_t4 = cells
            .iter()
            .enumerate()
            .any(|(ci, c)| s_idx < c.max_s_4t && !done_map.contains_key(&format!("T4 {}", ci)));
        let need_mr = cells
            .iter()
            .enumerate()
            .any(|(ci, c)| s_idx < c.max_s_mr && !done_map.contains_key(&format!("MR {}", ci)));
        if !need_t1 && !need_t4 && !need_mr {
            continue;
        }

        let sd = S1_SEEDS10[s_idx];
        let mut r = Rng::new(sd);
        let mut sx = Vec::with_capacity(total_bytes);
        let mut sy = Vec::with_capacity(total_bytes);
        for _ in 0..total_tiles {
            let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut r);
            sx.extend_from_slice(&tx);
            sy.extend_from_slice(&ty);
        }

        if need_t1 {
            let est = (last_cell_secs * 1.25).max(13.5);
            if cells_ran > 0 && t_global.elapsed().as_secs_f64() + est > soft_budget_secs {
                let (d, tot) = count_s1_done(ckpt_dir);
                println!(
                    "[REV11_S1_CHUNK_STOP] done={}/{} cells_ran={} elapsed={:.1}s/{:.1}s",
                    d,
                    tot,
                    cells_ran,
                    t_global.elapsed().as_secs_f64(),
                    soft_budget_secs
                );
                let _ = io::stdout().flush();
                set_rc_static_1d_kappa(1.0);
                return;
            }
            let tc0 = Instant::now();
            set_rc_static_1d_kappa(1.0);
            backend::clear_pool();
            let mut m = DenseTransformer::new(384, 6, 6, 1024, sd);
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
            let en = m.eval_bpb(en_val, 256, eval_win_pr) as f64;
            let ja = m.eval_bpb(ja_va, 256, eval_win_pr) as f64;
            let cd = m.eval_bpb(cd_va, 256, eval_win_cd) as f64;
            let al = (en + ja + cd) / 3.0;
            let pr = 0.5 * (en + ja);
            last_cell_secs = tc0.elapsed().as_secs_f64();
            cells_ran += 1;
            let line = format!("T1 {:.8} {:.8} {:.8} {:.8} {:.8}\n", en, ja, cd, al, pr);
            buf.push_str(&line);
            done_map.insert("T1".to_string(), [en, ja, cd, al, pr]);
            atomic_write_s1(&p_seed, &buf);
            println!(
                "  [S1 Seed {:>2}/10 ({})] T1 1-Tile Ref | All={:.4} Pr={:.4} ({:.2}s, el={:.1}s)",
                s_idx + 1,
                sd,
                al,
                pr,
                last_cell_secs,
                t_global.elapsed().as_secs_f64()
            );
            let _ = io::stdout().flush();
        }

        for &(tag, is_4t, step_tiles) in &[
            ("T4", true, &step_tiles_4t[..]),
            ("MR", false, &step_tiles_mr[..]),
        ] {
            for (ci, c) in cells.iter().enumerate() {
                let max_s = if is_4t { c.max_s_4t } else { c.max_s_mr };
                if s_idx >= max_s {
                    continue;
                }
                let key = format!("{} {}", tag, ci);
                if done_map.contains_key(&key) {
                    continue;
                }
                let est = (last_cell_secs * 1.25).max(13.5);
                if cells_ran > 0 && t_global.elapsed().as_secs_f64() + est > soft_budget_secs {
                    let (d, tot) = count_s1_done(ckpt_dir);
                    println!(
                        "[REV11_S1_CHUNK_STOP] done={}/{} cells_ran={} elapsed={:.1}s/{:.1}s",
                        d,
                        tot,
                        cells_ran,
                        t_global.elapsed().as_secs_f64(),
                        soft_budget_secs
                    );
                    let _ = io::stdout().flush();
                    set_rc_static_1d_kappa(1.0);
                    return;
                }
                let tc0 = Instant::now();
                set_rc_static_1d_kappa(if is_4t { c.k1d_4t } else { c.k1d_mr });
                backend::clear_pool();
                let mut m = DenseTransformer::new(384, 6, 6, 1024, sd);
                let mut bo = 0usize;
                for &nt in step_tiles {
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
                let en = m.eval_bpb(en_val, 256, eval_win_pr) as f64;
                let ja = m.eval_bpb(ja_va, 256, eval_win_pr) as f64;
                let cd = m.eval_bpb(cd_va, 256, eval_win_cd) as f64;
                let al = (en + ja + cd) / 3.0;
                let pr = 0.5 * (en + ja);
                last_cell_secs = tc0.elapsed().as_secs_f64();
                cells_ran += 1;
                let line = format!(
                    "{} {} {:.8} {:.8} {:.8} {:.8} {:.8}\n",
                    tag, ci, en, ja, cd, al, pr
                );
                buf.push_str(&line);
                done_map.insert(key, [en, ja, cd, al, pr]);
                atomic_write_s1(&p_seed, &buf);
                println!(
                    "  [S1 S{:>2}/10] {}[{:>2}] {} | All={:.4} Pr={:.4} ({:.2}s, el={:.1}s)",
                    s_idx + 1,
                    tag,
                    ci,
                    c.lbl,
                    al,
                    pr,
                    last_cell_secs,
                    t_global.elapsed().as_secs_f64()
                );
                let _ = io::stdout().flush();
            }
        }
    }

    set_rc_static_1d_kappa(1.0);
    let (d, tot) = count_s1_done(ckpt_dir);
    println!(
        "[REV11_S1_COMPLETE] done={}/{} cells_ran={} elapsed={:.1}s",
        d,
        tot,
        cells_ran,
        t_global.elapsed().as_secs_f64()
    );
    let _ = io::stdout().flush();
    if d == tot {
        run_rev11_suite1_summary();
    }
}

pub(crate) fn run_rev11_suite1_summary() {
    let ckpt_dir = "/tmp/rev11_s1_ckpt";
    let (done, total) = count_s1_done(ckpt_dir);
    println!(
        "\n=========================================================================================="
    );
    println!(
        "  REV11 UNIFIED 10-SEED SUITE 1 SUMMARY (progress: {}/{} cells across 10 paired seeds)",
        done, total
    );
    println!(
        "=========================================================================================="
    );
    if done < total {
        println!(
            "  [WARNING] Incomplete checkpoint set ({}/{}).",
            done, total
        );
        return;
    }

    let cells = s1_rev11_cells();
    let can_idx = 20usize;
    assert!(matches!(cells[can_idx].opt, OptKind::RcMuon(20)));

    let mut t1_all = Vec::with_capacity(10);
    let mut t1_pr = Vec::with_capacity(10);
    let mut t4_all = vec![Vec::new(); cells.len()];
    let mut t4_pr = vec![Vec::new(); cells.len()];
    let mut mr_all = vec![Vec::new(); cells.len()];
    let mut mr_pr = vec![Vec::new(); cells.len()];
    let mut mr_cd = vec![Vec::new(); cells.len()];

    for s_idx in 0..10 {
        let (_, map) = load_s1_seed_ckpt(&format!("{}/seed_{}.txt", ckpt_dir, s_idx));
        let v1 = map["T1"];
        t1_all.push(v1[3]);
        t1_pr.push(v1[4]);
        for (ci, c) in cells.iter().enumerate() {
            if s_idx < c.max_s_4t {
                let v4 = map[&format!("T4 {}", ci)];
                t4_all[ci].push(v4[3]);
                t4_pr[ci].push(v4[4]);
            }
            if s_idx < c.max_s_mr {
                let vm = map[&format!("MR {}", ci)];
                mr_cd[ci].push(vm[2]);
                mr_all[ci].push(vm[3]);
                mr_pr[ci].push(vm[4]);
            }
        }
    }

    let (m1a, s1a) = mean_sd_f64_s1(&t1_all);
    let (m1p, s1p) = mean_sd_f64_s1(&t1_pr);
    let (can_4t_5s, _) = mean_sd_f64_s1(&t4_all[can_idx][..5]);
    let (can_mr_5s, _) = mean_sd_f64_s1(&mr_all[can_idx][..5]);
    println!(
        "  [1-Tile Reference (400 steps, dtau=1.0, 10 seeds)] All = {:.4} +/- {:.4} | Prose = {:.4} +/- {:.4}",
        m1a, s1a, m1p, s1p
    );
    println!(
        "  [Canonical first-5-seed sub-means for [5s] pairing] 4T_5s = {:.4} | MR_5s = {:.4}",
        can_4t_5s, can_mr_5s
    );

    println!("\n  === [A] 4-TILE PACKED (100 steps, dtau=4.0, vs CANONICAL rc=20) ===");
    let ref_4t = &t4_all[can_idx];
    for (ci, c) in cells.iter().enumerate() {
        if c.max_s_4t == 0 {
            continue;
        }
        let n = t4_all[ci].len();
        let (ma, sa) = mean_sd_f64_s1(&t4_all[ci]);
        let (mp, sp) = mean_sd_f64_s1(&t4_pr[ci]);
        if ci == can_idx {
            println!(
                "  [{:>2}] {} | n={:>2} | 4T All={:.4}+/-{:.4} | 4T Pr={:.4}+/-{:.4} [REF]",
                ci, c.lbl, n, ma, sa, mp, sp
            );
        } else {
            let (d, sd_d, t, p, cl, ch, w) = paired_stats_f64(&ref_4t[..n], &t4_all[ci]);
            println!(
                "  [{:>2}] {} | n={:>2} | 4T All={:.4}+/-{:.4} | 4T Pr={:.4}+/-{:.4} | RC20-Row d={:+.4}+/-{:.4} t({})={:+.2} p={:.3e} CI=[{:+.4},{:+.4}]({}/{})",
                ci, c.lbl, n, ma, sa, mp, sp, d, sd_d, n - 1, t, p, cl, ch, w, n
            );
        }
    }

    println!(
        "\n  === [B] MULTI-RATE [1t,4t,2t,3t] (160 steps, mean_dtau=2.5, vs CANONICAL rc=20) ==="
    );
    let ref_mr = &mr_all[can_idx];
    let ref_mr_pr = &mr_pr[can_idx];
    for (ci, c) in cells.iter().enumerate() {
        let n = mr_all[ci].len();
        let (ma, sa) = mean_sd_f64_s1(&mr_all[ci]);
        let (mp, sp) = mean_sd_f64_s1(&mr_pr[ci]);
        let (mc, sc) = mean_sd_f64_s1(&mr_cd[ci]);
        if ci == can_idx {
            println!(
                "  [{:>2}] {} | n={:>2} | MR All={:.4}+/-{:.4} | Pr={:.4}+/-{:.4} | Cd={:.4}+/-{:.4} [REF]",
                ci, c.lbl, n, ma, sa, mp, sp, mc, sc
            );
        } else {
            let (d, sd_d, t, p, cl, ch, w) = paired_stats_f64(&ref_mr[..n], &mr_all[ci]);
            let (dp, _, tp, pp, _, _, wp) = paired_stats_f64(&ref_mr_pr[..n], &mr_pr[ci]);
            println!(
                "  [{:>2}] {} | n={:>2} | MR All={:.4}+/-{:.4} | Pr={:.4}+/-{:.4} | Cd={:.4}+/-{:.4} | RC20-Row d={:+.4}+/-{:.4} t({})={:+.2} p={:.3e} CI=[{:+.4},{:+.4}]({}/{}) | Pr d={:+.4} t={:+.2} p={:.2e}({}/{})",
                ci, c.lbl, n, ma, sa, mp, sp, mc, sc, d, sd_d, n - 1, t, p, cl, ch, w, n, dp, tp, pp, wp, n
            );
        }
    }

    println!("\n  === [C] ALIGNED 1D COMPANION HEAD-TO-HEAD AUDIT (10 PAIRED SEEDS, df=9, 2D FIXED AT DYNAMIC CLOCK+SQRT) ===");
    let comp_4t = [18usize, 19, 20];
    for i in 0..comp_4t.len() {
        for j in (i + 1)..comp_4t.len() {
            let a = comp_4t[i];
            let b = comp_4t[j];
            let (d, sd_d, t, p, cl, ch, w) = paired_stats_f64(&t4_all[a], &t4_all[b]);
            println!(
                "  [4-Tile k=4.0] [{}] - [{}] | d={:+.4}+/-{:.4} t(9)={:+.2} p={:.3e} CI=[{:+.4},{:+.4}] ({}/10)",
                a, b, d, sd_d, t, p, cl, ch, w
            );
        }
    }
    let comp_mr = [18usize, 19, 20, 21, 22, 11];
    for i in 0..comp_mr.len() {
        for j in (i + 1)..comp_mr.len() {
            let a = comp_mr[i];
            let b = comp_mr[j];
            let (d, sd_d, t, p, cl, ch, w) = paired_stats_f64(&mr_all[a], &mr_all[b]);
            println!(
                "  [MR   k=2.5] [{}] - [{}] | d={:+.4}+/-{:.4} t(9)={:+.2} p={:.3e} CI=[{:+.4},{:+.4}] ({}/10)",
                a, b, d, sd_d, t, p, cl, ch, w
            );
        }
    }
    let _ = io::stdout().flush();
}
