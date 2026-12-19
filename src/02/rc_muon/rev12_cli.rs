#[allow(unused_imports)]
use super::*;

const S1_SEEDS8: [u64; 8] = [
    20261214, 20261215, 20261216, 20261217, 20261218, 20261219, 20261220, 20261221,
];

fn p_two_sided_t_r12(t_abs: f64, df: usize) -> f64 {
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

fn mean_sd_r12(v: &[f64]) -> (f64, f64) {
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

fn paired_t7_r12(ref_v: &[f64], row_v: &[f64]) -> (f64, f64, f64, f64, f64, f64, usize) {
    let n = ref_v.len().min(row_v.len());
    assert_eq!(n, 8);
    let diffs: Vec<f64> = (0..n).map(|i| ref_v[i] - row_v[i]).collect();
    let (m, sd) = mean_sd_r12(&diffs);
    let se = sd / (n as f64).sqrt();
    let t = if se > 1e-15 { m / se } else { 0.0 };
    let tc = 2.3646243; // df=7 95% two-sided
    let p = p_two_sided_t_r12(t.abs(), 7);
    let wins = diffs.iter().filter(|&&d| d < 0.0).count();
    (m, sd, t, p, m - tc * se, m + tc * se, wins)
}

#[derive(Clone, Copy)]
struct S1Rev12Cell {
    key: &'static str,
    lbl: &'static str,
    emb_mult: f32,
    opt: OptKind,
    rule: DynRule,
    fixed_dt: Option<f32>,
    k1d_4t: f32,
    k1d_mr: f32,
    run_4t: bool,
    run_mr: bool,
    rev11_reuse_idx: Option<usize>,
}

fn s1_rev12_cells() -> &'static [S1Rev12Cell] {
    &[
        // === Block A: Default 2.0x Base 1D LR on Emb & Head (4.0e-3 base) ===
        S1Rev12Cell {
            key: "2x_unsc",
            lbl: "[2x-Emb/Head] (i) 1D Unscaled (1x LR, Step b, 1x WD, rc=19)        ",
            emb_mult: 2.0,
            opt: OptKind::RcMuon(19),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: Some(18),
        },
        S1Rev12Cell {
            key: "2x_lr_1xwd",
            lbl: "[2x-Emb/Head] (ii-0) Pure LR-Only Sqrt(k) (Step b, 1x WD, rc=27)   ",
            emb_mult: 2.0,
            opt: OptKind::RcMuon(27),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: None,
        },
        S1Rev12Cell {
            key: "2x_lr_sqwd",
            lbl: "[2x-Emb/Head] (ii) Coupled LR-Only Sqrt(k) (Step b, Sqrt-WD, rc=23)",
            emb_mult: 2.0,
            opt: OptKind::RcMuon(23),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: Some(19),
        },
        S1Rev12Cell {
            key: "2x_lr_kwd",
            lbl: "[2x-Emb/Head] (ii-wd) LR Sqrt(k) + k*WD Only (Step b, k*WD, rc=24) ",
            emb_mult: 2.0,
            opt: OptKind::RcMuon(24),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: None,
        },
        S1Rev12Cell {
            key: "2x_lr_bk_1xwd",
            lbl: "[2x-Emb/Head] (ii-b1) LR Sqrt(k) + Beta^k Only (b^k, 1x WD, rc=25) ",
            emb_mult: 2.0,
            opt: OptKind::RcMuon(25),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: None,
        },
        S1Rev12Cell {
            key: "2x_lr_bk_sqwd",
            lbl: "[2x-Emb/Head] (ii-b2) LR Sqrt(k) + Beta^k + Sqrt-WD (b^k, rc=26)   ",
            emb_mult: 2.0,
            opt: OptKind::RcMuon(26),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: None,
        },
        S1Rev12Cell {
            key: "2x_can",
            lbl: "[2x-Emb/Head] (iii) CANONICAL Full Malladi (b^k, k*WD, rc=20)      ",
            emb_mult: 2.0,
            opt: OptKind::RcMuon(20),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: Some(20),
        },
        // === Block B: Reset 1.0x Base 1D LR on Emb & Head (2.0e-3 base) ===
        S1Rev12Cell {
            key: "1x_st20",
            lbl: "[1x-Emb/Head] NorMuon Static 2.00x eta*(1) (Step Clock)            ",
            emb_mult: 1.0,
            opt: OptKind::NorMuon,
            rule: DynRule::Static(2.0),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: false,
            run_mr: true,
            rev11_reuse_idx: None,
        },
        S1Rev12Cell {
            key: "1x_mal25",
            lbl: "[1x-Emb/Head] Malladi Static Mean-dtau=2.5 Matched (rc=8, fix=2.5) ",
            emb_mult: 1.0,
            opt: OptKind::RcMuon(8),
            rule: DynRule::Static(1.0),
            fixed_dt: Some(2.5),
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: false,
            run_mr: true,
            rev11_reuse_idx: None,
        },
        S1Rev12Cell {
            key: "1x_unsc",
            lbl: "[1x-Emb/Head] (i) 1D Unscaled (1x LR, Step b, 1x WD, rc=19)        ",
            emb_mult: 1.0,
            opt: OptKind::RcMuon(19),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 1.0,
            k1d_mr: 1.0,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: None,
        },
        S1Rev12Cell {
            key: "1x_lr_1xwd",
            lbl: "[1x-Emb/Head] (ii-0) Pure LR-Only Sqrt(k) (Step b, 1x WD, rc=27)   ",
            emb_mult: 1.0,
            opt: OptKind::RcMuon(27),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: None,
        },
        S1Rev12Cell {
            key: "1x_lr_sqwd",
            lbl: "[1x-Emb/Head] (ii) Coupled LR-Only Sqrt(k) (Step b, Sqrt-WD, rc=23)",
            emb_mult: 1.0,
            opt: OptKind::RcMuon(23),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: None,
        },
        S1Rev12Cell {
            key: "1x_lr_kwd",
            lbl: "[1x-Emb/Head] (ii-wd) LR Sqrt(k) + k*WD Only (Step b, k*WD, rc=24) ",
            emb_mult: 1.0,
            opt: OptKind::RcMuon(24),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: None,
        },
        S1Rev12Cell {
            key: "1x_lr_bk_1xwd",
            lbl: "[1x-Emb/Head] (ii-b1) LR Sqrt(k) + Beta^k Only (b^k, 1x WD, rc=25) ",
            emb_mult: 1.0,
            opt: OptKind::RcMuon(25),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: None,
        },
        S1Rev12Cell {
            key: "1x_can",
            lbl: "[1x-Emb/Head] (iii) CANONICAL Full Malladi (b^k, k*WD, rc=20)      ",
            emb_mult: 1.0,
            opt: OptKind::RcMuon(20),
            rule: DynRule::Static(1.0),
            fixed_dt: None,
            k1d_4t: 4.0,
            k1d_mr: 2.5,
            run_4t: true,
            run_mr: true,
            rev11_reuse_idx: None,
        },
    ]
}

fn atomic_write_r12(path: &str, content: &str) {
    let tmp = format!("{}.tmp.{}", path, std::process::id());
    std::fs::write(&tmp, content.as_bytes()).expect("write tmp r12 ckpt");
    std::fs::rename(&tmp, path).expect("rename tmp r12 ckpt");
}

fn load_r12_ckpt(path: &str) -> (String, std::collections::HashMap<String, [f64; 5]>) {
    let mut map = std::collections::HashMap::new();
    let mut clean = String::new();
    if let Ok(raw) = std::fs::read_to_string(path) {
        for line in raw.lines() {
            let t: Vec<&str> = line.split_whitespace().collect();
            if t.len() == 7 {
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

fn load_r11_seed_map(s_idx: usize) -> std::collections::HashMap<String, [f64; 5]> {
    let path = format!("/tmp/rev11_s1_ckpt/seed_{}.txt", s_idx);
    let mut map = std::collections::HashMap::new();
    if let Ok(raw) = std::fs::read_to_string(&path) {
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
                    map.insert("T1".to_string(), [en, ja, cd, al, pr]);
                }
            } else if t.len() == 7 && (t[0] == "T4" || t[0] == "MR") {
                if let (Ok(en), Ok(ja), Ok(cd), Ok(al), Ok(pr)) = (
                    t[2].parse(),
                    t[3].parse(),
                    t[4].parse(),
                    t[5].parse(),
                    t[6].parse(),
                ) {
                    map.insert(format!("{} {}", t[0], t[1]), [en, ja, cd, al, pr]);
                }
            }
        }
    }
    map
}

fn count_r12_done(ckpt_dir: &str) -> (usize, usize) {
    let cells = s1_rev12_cells();
    let mut total = 0usize;
    let mut done = 0usize;
    for s_idx in 0..8 {
        let (_, map) = load_r12_ckpt(&format!("{}/seed_{}.txt", ckpt_dir, s_idx));
        let r11 = load_r11_seed_map(s_idx);
        total += 1;
        if map.contains_key("T1 1x_t1") {
            done += 1;
        }
        for c in cells {
            if c.run_4t {
                total += 1;
                let reused = c
                    .rev11_reuse_idx
                    .map(|ri| r11.contains_key(&format!("T4 {}", ri)))
                    .unwrap_or(false);
                if reused || map.contains_key(&format!("T4 {}", c.key)) {
                    done += 1;
                }
            }
            if c.run_mr {
                total += 1;
                let reused = c
                    .rev11_reuse_idx
                    .map(|ri| r11.contains_key(&format!("MR {}", ri)))
                    .unwrap_or(false);
                if reused || map.contains_key(&format!("MR {}", c.key)) {
                    done += 1;
                }
            }
        }
    }
    (done, total)
}

pub(crate) fn run_rev12_suite1_auto(
    corpora: &[&[u8]; 3],
    en_val: &[u8],
    ja_va: &[u8],
    cd_va: &[u8],
    soft_budget_secs: f64,
) {
    let t_global = Instant::now();
    let ckpt_dir = "/tmp/rev12_s1_ckpt";
    let _ = std::fs::create_dir_all(ckpt_dir);

    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win_pr = 128usize;
    let eval_win_cd = 512usize;
    let eta_star = 2.00e-3f32;
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;

    // Bit-exactness gate at dtau=1.0, k1d=1.0 for new modes 24..=27
    let bit_path = format!("{}/bit_check_24_27.txt", ckpt_dir);
    if !std::path::Path::new(&bit_path).exists() {
        set_rc_static_1d_kappa(1.0);
        set_rc_1d_emb_lr_mult(2.0);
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

        for &rm in &[24i32, 25, 26, 27] {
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
                "  [BIT-CHECK] rc_mode={} vs NorMuon at dtau=1.0, k1d=1.0 (10 steps): differing_f32_bits = {} / {}",
                rm, diff_bits, ref_w.len()
            );
            assert_eq!(diff_bits, 0, "rc_mode={} broke dtau=1.0 bit-exactness!", rm);
        }
        atomic_write_r12(&bit_path, &format!("0 / {}\n", ref_w.len()));
    }

    let cells = s1_rev12_cells();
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
    let mut last_cell_secs = 10.8f64;

    for s_idx in 0..8 {
        let p_seed = format!("{}/seed_{}.txt", ckpt_dir, s_idx);
        let (mut buf, mut done_map) = load_r12_ckpt(&p_seed);
        let r11 = load_r11_seed_map(s_idx);

        let need_1x_t1 = !done_map.contains_key("T1 1x_t1");
        let need_any = need_1x_t1
            || cells.iter().any(|c| {
                let miss_4t = c.run_4t
                    && !c
                        .rev11_reuse_idx
                        .map(|ri| r11.contains_key(&format!("T4 {}", ri)))
                        .unwrap_or(false)
                    && !done_map.contains_key(&format!("T4 {}", c.key));
                let miss_mr = c.run_mr
                    && !c
                        .rev11_reuse_idx
                        .map(|ri| r11.contains_key(&format!("MR {}", ri)))
                        .unwrap_or(false)
                    && !done_map.contains_key(&format!("MR {}", c.key));
                miss_4t || miss_mr
            });
        if !need_any {
            continue;
        }

        let sd = S1_SEEDS8[s_idx];
        let mut r = Rng::new(sd);
        let mut sx = Vec::with_capacity(total_bytes);
        let mut sy = Vec::with_capacity(total_bytes);
        for _ in 0..total_tiles {
            let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut r);
            sx.extend_from_slice(&tx);
            sy.extend_from_slice(&ty);
        }

        if need_1x_t1 {
            let est = (last_cell_secs * 1.25).max(13.5);
            if cells_ran > 0 && t_global.elapsed().as_secs_f64() + est > soft_budget_secs {
                set_rc_static_1d_kappa(1.0);
                set_rc_1d_emb_lr_mult(2.0);
                let (d, tot) = count_r12_done(ckpt_dir);
                println!(
                    "[REV12_S1_CHUNK_STOP] done={}/{} cells_ran={} elapsed={:.1}s/{:.1}s",
                    d,
                    tot,
                    cells_ran,
                    t_global.elapsed().as_secs_f64(),
                    soft_budget_secs
                );
                return;
            }
            let tc0 = Instant::now();
            set_rc_static_1d_kappa(1.0);
            set_rc_1d_emb_lr_mult(1.0);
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
            let line = format!(
                "T1 1x_t1 {:.8} {:.8} {:.8} {:.8} {:.8}\n",
                en, ja, cd, al, pr
            );
            buf.push_str(&line);
            done_map.insert("T1 1x_t1".to_string(), [en, ja, cd, al, pr]);
            atomic_write_r12(&p_seed, &buf);
            println!(
                "  [R12 S{}/8] [1x-Emb/Head] T1 1-Tile Ref | All={:.4} Pr={:.4} ({:.2}s, el={:.1}s)",
                s_idx + 1, al, pr, last_cell_secs, t_global.elapsed().as_secs_f64()
            );
            let _ = io::stdout().flush();
        }

        for &(tag, is_4t, step_tiles) in &[
            ("T4", true, &step_tiles_4t[..]),
            ("MR", false, &step_tiles_mr[..]),
        ] {
            for c in cells {
                let should_run = if is_4t { c.run_4t } else { c.run_mr };
                if !should_run {
                    continue;
                }
                if let Some(ri) = c.rev11_reuse_idx {
                    if r11.contains_key(&format!("{} {}", tag, ri)) {
                        continue;
                    }
                }
                let mkey = format!("{} {}", tag, c.key);
                if done_map.contains_key(&mkey) {
                    continue;
                }
                let est = (last_cell_secs * 1.25).max(13.5);
                if cells_ran > 0 && t_global.elapsed().as_secs_f64() + est > soft_budget_secs {
                    set_rc_static_1d_kappa(1.0);
                    set_rc_1d_emb_lr_mult(2.0);
                    let (d, tot) = count_r12_done(ckpt_dir);
                    println!(
                        "[REV12_S1_CHUNK_STOP] done={}/{} cells_ran={} elapsed={:.1}s/{:.1}s",
                        d,
                        tot,
                        cells_ran,
                        t_global.elapsed().as_secs_f64(),
                        soft_budget_secs
                    );
                    return;
                }
                let tc0 = Instant::now();
                set_rc_static_1d_kappa(if is_4t { c.k1d_4t } else { c.k1d_mr });
                set_rc_1d_emb_lr_mult(c.emb_mult);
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
                    tag, c.key, en, ja, cd, al, pr
                );
                buf.push_str(&line);
                done_map.insert(mkey, [en, ja, cd, al, pr]);
                atomic_write_r12(&p_seed, &buf);
                println!(
                    "  [R12 S{}/8] {} {} | All={:.4} Pr={:.4} ({:.2}s, el={:.1}s)",
                    s_idx + 1,
                    tag,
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
    set_rc_1d_emb_lr_mult(2.0);
    let (d, tot) = count_r12_done(ckpt_dir);
    println!(
        "[REV12_S1_COMPLETE] done={}/{} cells_ran={} elapsed={:.1}s",
        d,
        tot,
        cells_ran,
        t_global.elapsed().as_secs_f64()
    );
    if d == tot {
        run_rev12_suite1_summary();
    }
}

pub(crate) fn run_rev12_suite1_summary() {
    let ckpt_dir = "/tmp/rev12_s1_ckpt";
    let (done, total) = count_r12_done(ckpt_dir);
    println!("\n==========================================================================================");
    println!(
        "  REV12 SUITE 1: 8-SEED 1D FACTORIAL (BETA vs WD) & BASE-LR (2.0x vs 1.0x) AUDIT ({}/{})",
        done, total
    );
    println!("==========================================================================================");
    if done < total {
        println!(
            "  [WARNING] Incomplete checkpoint set ({}/{}).",
            done, total
        );
        return;
    }

    let cells = s1_rev12_cells();
    let mut t1_2x = Vec::with_capacity(8);
    let mut t1_1x = Vec::with_capacity(8);
    let mut t4_all = vec![Vec::new(); cells.len()];
    let mut t4_pr = vec![Vec::new(); cells.len()];
    let mut mr_all = vec![Vec::new(); cells.len()];
    let mut mr_pr = vec![Vec::new(); cells.len()];

    for s_idx in 0..8 {
        let (_, map) = load_r12_ckpt(&format!("{}/seed_{}.txt", ckpt_dir, s_idx));
        let r11 = load_r11_seed_map(s_idx);
        t1_2x.push(r11["T1"][3]);
        t1_1x.push(map["T1 1x_t1"][3]);
        for (ci, c) in cells.iter().enumerate() {
            if c.run_4t {
                let v = if let Some(ri) = c.rev11_reuse_idx {
                    r11.get(&format!("T4 {}", ri))
                        .copied()
                        .unwrap_or_else(|| map[&format!("T4 {}", c.key)])
                } else {
                    map[&format!("T4 {}", c.key)]
                };
                t4_all[ci].push(v[3]);
                t4_pr[ci].push(v[4]);
            }
            if c.run_mr {
                let v = if let Some(ri) = c.rev11_reuse_idx {
                    r11.get(&format!("MR {}", ri))
                        .copied()
                        .unwrap_or_else(|| map[&format!("MR {}", c.key)])
                } else {
                    map[&format!("MR {}", c.key)]
                };
                mr_all[ci].push(v[3]);
                mr_pr[ci].push(v[4]);
            }
        }
    }

    let (m2, s2) = mean_sd_r12(&t1_2x);
    let (m1, s1) = mean_sd_r12(&t1_1x);
    println!(
        "  1-Tile Ref [2x-Emb/Head]: {:.4} +/- {:.4}  |  [1x-Emb/Head]: {:.4} +/- {:.4}",
        m2, s2, m1, s1
    );

    for &(blk_title, emb_m, ref_key) in &[
        (
            "BLOCK A: DEFAULT 2.0x BASE 1D LR ON EMB & HEAD (vs 2x CANONICAL Full Malladi)",
            2.0f32,
            "2x_can",
        ),
        (
            "BLOCK B: RESET 1.0x BASE 1D LR ON EMB & HEAD (vs 1x CANONICAL Full Malladi)",
            1.0f32,
            "1x_can",
        ),
    ] {
        println!("\n  --- {} ---", blk_title);
        let ref_ci = cells.iter().position(|c| c.key == ref_key).unwrap();
        for (ci, c) in cells.iter().enumerate() {
            if (c.emb_mult - emb_m).abs() > 1e-6 {
                continue;
            }
            let t4_str = if c.run_4t {
                let (ma, sa) = mean_sd_r12(&t4_all[ci]);
                let (d4, _, t4v, p4v, _, _, w4) = paired_t7_r12(&t4_all[ref_ci], &t4_all[ci]);
                format!(
                    "{:.4}+/-{:.4} (d={:+.4} t={:+.2} p={:.2e} {}/8)",
                    ma, sa, d4, t4v, p4v, w4
                )
            } else {
                String::from("---")
            };
            let (mma, msa) = mean_sd_r12(&mr_all[ci]);
            let (mmp, msp) = mean_sd_r12(&mr_pr[ci]);
            let (dm, _, tmv, pmv, cl, ch, wm) = paired_t7_r12(&mr_all[ref_ci], &mr_all[ci]);
            println!(
                "  {} | 4T: {:46} | MR: {:.4}+/-{:.4} (Pr {:.4}+/-{:.4}) | Can-Row MR d={:+.4} [{:+.4},{:+.4}] t(7)={:+.2} p={:.3e} ({}/8)",
                c.lbl, t4_str, mma, msa, mmp, msp, dm, cl, ch, tmv, pmv, wm
            );
        }
    }
}
