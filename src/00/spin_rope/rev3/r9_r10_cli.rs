#[allow(unused_imports)]
use super::*;

pub fn run_r9_audit() {
    println!("==========================================================================================");
    println!(
        "  SUITE R9-1: A_5 DETERMINISM, FIXED conv_at (>=95.0), IN-STALLED GRAD RATIO & LR-DROP"
    );
    println!("  Model: 1L Spin-VO-RoPE + BosSink(init=16.0), T=64, 2400 steps");
    println!("==========================================================================================");
    {
        let a5 = FinitePermGroup::a5();
        let (dim, heads, layers, base_ffn) = (128usize, 2usize, 1usize, 384usize);
        let (batch, seq_len, total_steps) = (32usize, 64usize, 2400usize);

        // 1a. Determinism check: run seeds 1 and 4 twice identically
        for &sd in &[1u64, 4u64] {
            for run_i in 0..2 {
                backend::clear_pool();
                let mut rng = Rng::new(900_000 + sd * 1009 + 17);
                let mut model = Rev2Model::new_iso(
                    Rev2Mode::SpinVoRopeCoupled,
                    10,
                    a5.order,
                    dim,
                    heads,
                    layers,
                    base_ffn,
                    1000.0,
                    800_000 + sd * 137,
                );
                model.enable_bos_sink(16.0);
                for st in 1..=total_steps {
                    let frac = (st - 1) as f32 / total_steps as f32;
                    let lr = if frac < 0.06 {
                        3.2e-3 * (frac / 0.06).max(0.1)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let (x, y) = a5.sample_batch(batch, seq_len, 0.50, &mut rng);
                    let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
                }
                let acc = a5.eval_acc(&model, seq_len, 0.50, 91_000 + sd);
                let b4 = a5.eval_acc(&model, 256, 0.50, 99_000 + sd);
                println!(
                    "  [Determinism] Seed {} Run {}: ID={:.2}% | 4x-Boil={:.2}%",
                    sd, run_i, acc, b4
                );
            }
        }

        // 1b. 20 seeds x 2400 steps with fixed acc >= 95.0 checkpoint curve + stalled grad ratio + LR drop
        let checkpoints = [400usize, 800, 1200, 1600, 2000, 2400];
        let mut conv_at = [0usize; 6];
        let mut first_conv: Vec<Option<usize>> = Vec::with_capacity(20);
        let mut lr_drop_tested = 0usize;

        for sd in 0..20u64 {
            backend::clear_pool();
            let mut rng = Rng::new(900_000 + sd * 1009 + 17);
            let mut model = Rev2Model::new_iso(
                Rev2Mode::SpinVoRopeCoupled,
                10,
                a5.order,
                dim,
                heads,
                layers,
                base_ffn,
                1000.0,
                800_000 + sd * 137,
            );
            model.enable_bos_sink(16.0);
            let mut fc: Option<usize> = None;
            let mut last_acc = 0.0f32;
            for st in 1..=total_steps {
                let frac = (st - 1) as f32 / total_steps as f32;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = a5.sample_batch(batch, seq_len, 0.50, &mut rng);
                let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
                if let Some(ci) = checkpoints.iter().position(|&c| c == st) {
                    let acc = a5.eval_acc(&model, seq_len, 0.50, 91_000 + sd);
                    if acc >= 95.0 {
                        conv_at[ci] += 1;
                        if fc.is_none() {
                            fc = Some(st);
                        }
                    }
                    last_acc = acc;
                }
            }
            first_conv.push(fc);
            if last_acc < 95.0 {
                // Inside stalled seed: compare mean 1-batch ||g||_F vs ||avg16 g||_F
                let n_mb = 16usize;
                let mut sum_single_norm = 0.0f64;
                let mut avg_g: Option<Vec<Vec<f32>>> = None;
                for bi in 0..n_mb {
                    let (gx, gy) = a5.sample_batch(
                        batch,
                        seq_len,
                        0.50,
                        &mut Rng::new(50_000 + sd * 97 + bi as u64),
                    );
                    let _ = model.train_step_adamw(&gx, &gy, batch, seq_len, 0.0, 0.0);
                    let gg = model.export_w_omega_grad();
                    let mut sq_s = 0.0f64;
                    for la in &gg {
                        let s: f64 = la.iter().map(|&v| (v as f64) * (v as f64)).sum();
                        sq_s += s.sqrt();
                    }
                    sum_single_norm += sq_s / gg.len().max(1) as f64;
                    if let Some(ref mut ag) = avg_g {
                        for (la, lg) in ag.iter_mut().zip(gg.iter()) {
                            for (a, g) in la.iter_mut().zip(lg.iter()) {
                                *a += *g;
                            }
                        }
                    } else {
                        avg_g = Some(gg);
                    }
                }
                let mean1 = sum_single_norm / n_mb as f64;
                let mut avg16 = 0.0f64;
                if let Some(ag) = avg_g {
                    for la in &ag {
                        let s: f64 = la
                            .iter()
                            .map(|&v| {
                                let d = (v as f64) / (n_mb as f64);
                                d * d
                            })
                            .sum();
                        avg16 += s.sqrt();
                    }
                    avg16 /= ag.len().max(1) as f64;
                }
                let ratio = if mean1 > 1e-12 { avg16 / mean1 } else { 0.0 };
                let mut drop_str = String::new();
                if lr_drop_tested < 4 {
                    lr_drop_tested += 1;
                    let extra_steps = 2400usize;
                    for est in 1..=extra_steps {
                        let p = (est - 1) as f32 / extra_steps as f32;
                        let lr =
                            3.2e-4 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()));
                        let (x, y) = a5.sample_batch(batch, seq_len, 0.50, &mut rng);
                        let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
                    }
                    let after_id = a5.eval_acc(&model, seq_len, 0.50, 91_000 + sd);
                    let after_b4 = a5.eval_acc(&model, 256, 0.50, 99_000 + sd);
                    drop_str = format!(
                        " | after 10x LR-drop (+2400st): ID={:.2}% 4x={:.2}%",
                        after_id, after_b4
                    );
                }
                println!(
                    "  Seed {:2} STALLED: ID={:5.2}% | mean1={:.4e} | avg16={:.4e} | ratio={:.3}{}",
                    sd, last_acc, mean1, avg16, ratio, drop_str
                );
            } else {
                println!(
                    "  Seed {:2} CONVERGED: ID={:5.2}% | first>=95%={:?}",
                    sd, last_acc, fc
                );
            }
        }
        print!("  [Fixed conv_at >=95.0%]");
        for (c, cnt) in checkpoints.iter().zip(conv_at.iter()) {
            print!(" s{}={}/20", c, cnt);
        }
        println!();
    }

    let cdir = spin_corpus_dir();
    let en_tr = load_slice(&format!("{}/en_train.utf8", cdir), 24 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/en_val.utf8", cdir), 512 * 1024);
    let ja_tr = load_slice(&format!("{}/ja_train.utf8", cdir), 24 * 1024 * 1024);
    let ja_va = load_slice(&format!("{}/ja_val.utf8", cdir), 512 * 1024);
    let cd_tr = load_slice(&format!("{}/code_train.utf8", cdir), 24 * 1024 * 1024);
    let cd_va = load_slice(
        &format!("{}/code_val.utf8", cdir),
        3 * 1024 * 1024 + 512 * 1024,
    );
    let train_corpora: [&[u8]; 3] = [&en_tr, &ja_tr, &cd_tr];
    let eval_all3 = |model: &Rev2Model, sl: usize, nw: usize| -> f32 {
        (eval_rev2_bpb(model, &en_va, sl, nw)
            + eval_rev2_bpb(model, &ja_va, sl, nw)
            + eval_rev2_bpb(model, &cd_va, sl, nw))
            / 3.0
    };
    let seeds = [42u64, 43, 44, 45, 46];

    println!("\n==========================================================================================");
    println!(
        "  SUITE R9-2a: SNAPSHOT B 10.82M NorMuon Signed-U(1) vs Spin-VO (ALL LENGTHS PAIRED)"
    );
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let (base_lr, wd) = (4.5e-4f32, 0.05f32);
        let mut store: std::collections::BTreeMap<&str, [Vec<f32>; 5]> =
            std::collections::BTreeMap::new();
        for &(key, label, ab_i) in &[
            ("sign_u1", "10.82M Signed-U(1) + NM", true),
            ("spin_vo", "10.82M Spin-VO     + NM", false),
        ] {
            let mut cols: [Vec<f32>; 5] = Default::default();
            for &sd in &seeds {
                let mut rng_s = Rng::new(20261214 + sd * 313);
                backend::clear_pool();
                let mut model = Rev2Model::new_iso(
                    Rev2Mode::SpinVoRopeCoupled,
                    256,
                    256,
                    dim,
                    heads,
                    layers,
                    base_ffn,
                    2000.0,
                    20260000 + sd,
                );
                if ab_i {
                    model.mask_w_omega_abelian_i();
                }
                for st in 1..=800usize {
                    let frac = (st - 1) as f32 / 800.0;
                    let cur_lr = if frac < 0.08 {
                        base_lr * (frac / 0.08).max(0.1)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let (tx, ty) =
                        sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_s);
                    let _ = model.train_step_spectral_ex(
                        &tx, &ty, tile_batch, seq_len, cur_lr, wd, false, true, 1.0, false,
                    );
                    if ab_i {
                        model.mask_w_omega_abelian_i();
                    }
                }
                backend::sync();
                cols[0].push(eval_all3(&model, 256, 16));
                cols[1].push(eval_all3(&model, 512, 8));
                cols[2].push(eval_all3(&model, 1024, 6));
                cols[3].push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(Some((8.0, 256)));
                cols[4].push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(None);
            }
            let cnames = ["@256", "@512", "@1024", "@2048", "+YaRN"];
            print!("  {}", label);
            for (ci, cn) in cnames.iter().enumerate() {
                let (m, s) = mean_std(&cols[ci]);
                print!(" | {}={:.4}+-{:.4}", cn, m, s);
            }
            println!();
            store.insert(key, cols);
        }
        let cnames = ["@256", "@512", "@1024", "@2048", "+YaRN"];
        for (ci, cn) in cnames.iter().enumerate() {
            let (md, sd, t) = paired_stats(&store["spin_vo"][ci], &store["sign_u1"][ci]);
            println!("  [Paired NM df=4] Spin-VO - Signed-U(1) {:5}: d={:+.4}+-{:.4} t={:+.3} [{}] vs [{}]",
                cn, md, sd, t, fmt_vec(&store["spin_vo"][ci]), fmt_vec(&store["sign_u1"][ci]));
        }
    }

    println!("\n==========================================================================================");
    println!("  SUITE R9-2b: SNAPSHOT B 10.82M AdamW Signed-U(1) vs Spin-VO (ALL LENGTHS PAIRED)");
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let mut store: std::collections::BTreeMap<&str, [Vec<f32>; 5]> =
            std::collections::BTreeMap::new();
        for &(key, label, ab_i) in &[
            ("sign_u1", "10.82M Signed-U(1) + AW", true),
            ("spin_vo", "10.82M Spin-VO     + AW", false),
        ] {
            let mut cols: [Vec<f32>; 5] = Default::default();
            for &sd in &seeds {
                let mut rng_s = Rng::new(20261214 + sd * 313);
                backend::clear_pool();
                let mut model = Rev2Model::new_iso(
                    Rev2Mode::SpinVoRopeCoupled,
                    256,
                    256,
                    dim,
                    heads,
                    layers,
                    base_ffn,
                    2000.0,
                    20260000 + sd,
                );
                if ab_i {
                    model.mask_w_omega_abelian_i();
                }
                for st in 1..=800usize {
                    let frac = (st - 1) as f32 / 800.0;
                    let lr = if frac < 0.08 {
                        1.2e-3 * (frac / 0.08).max(0.05)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        1.2e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let (tx, ty) =
                        sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_s);
                    let _ = model.train_step_adamw(&tx, &ty, tile_batch, seq_len, lr, 0.01);
                    if ab_i {
                        model.mask_w_omega_abelian_i();
                    }
                }
                backend::sync();
                cols[0].push(eval_all3(&model, 256, 16));
                cols[1].push(eval_all3(&model, 512, 8));
                cols[2].push(eval_all3(&model, 1024, 6));
                cols[3].push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(Some((8.0, 256)));
                cols[4].push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(None);
            }
            let cnames = ["@256", "@512", "@1024", "@2048", "+YaRN"];
            print!("  {}", label);
            for (ci, cn) in cnames.iter().enumerate() {
                let (m, s) = mean_std(&cols[ci]);
                print!(" | {}={:.4}+-{:.4}", cn, m, s);
            }
            println!();
            store.insert(key, cols);
        }
        let cnames = ["@256", "@512", "@1024", "@2048", "+YaRN"];
        for (ci, cn) in cnames.iter().enumerate() {
            let (md, sd, t) = paired_stats(&store["spin_vo"][ci], &store["sign_u1"][ci]);
            println!("  [Paired AW df=4] Spin-VO - Signed-U(1) {:5}: d={:+.4}+-{:.4} t={:+.3} [{}] vs [{}]",
                cn, md, sd, t, fmt_vec(&store["spin_vo"][ci]), fmt_vec(&store["sign_u1"][ci]));
        }
    }

    println!("\n==========================================================================================");
    println!("  SUITE R9-3: SNAPSHOT B 3.54M AdamW Signed-U(1) vs Spin-VO (ALL LENGTHS PAIRED)");
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (256usize, 4usize, 4usize, 768usize);
        let (batch, seq_len, steps) = (16usize, 256usize, 1000usize);
        let mut store: std::collections::BTreeMap<&str, [Vec<f32>; 5]> =
            std::collections::BTreeMap::new();
        for &(key, label, ab_i) in &[
            ("sign_u1", "3.54M Signed-U(1) + AW", true),
            ("spin_vo", "3.54M Spin-VO     + AW", false),
        ] {
            let mut cols: [Vec<f32>; 5] = Default::default();
            for &sd in &seeds {
                backend::clear_pool();
                let mut model = Rev2Model::new_iso(
                    Rev2Mode::SpinVoRopeCoupled,
                    256,
                    256,
                    dim,
                    heads,
                    layers,
                    base_ffn,
                    2000.0,
                    20260000 + sd,
                );
                if ab_i {
                    model.mask_w_omega_abelian_i();
                }
                let mut rng = Rng::new(420000 + sd * 97);
                for st in 1..=steps {
                    let frac = (st - 1) as f32 / steps as f32;
                    let lr = if frac < 0.06 {
                        2.0e-3 * (frac / 0.06).max(0.05)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let (x, y) = sample_utf8_batch(&train_corpora, batch, seq_len, &mut rng);
                    let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
                    if ab_i {
                        model.mask_w_omega_abelian_i();
                    }
                }
                backend::sync();
                cols[0].push(eval_all3(&model, 256, 16));
                cols[1].push(eval_all3(&model, 512, 8));
                cols[2].push(eval_all3(&model, 1024, 6));
                cols[3].push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(Some((8.0, 256)));
                cols[4].push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(None);
            }
            let cnames = ["@256", "@512", "@1024", "@2048", "+YaRN"];
            print!("  {}", label);
            for (ci, cn) in cnames.iter().enumerate() {
                let (m, s) = mean_std(&cols[ci]);
                print!(" | {}={:.4}+-{:.4}", cn, m, s);
            }
            println!();
            store.insert(key, cols);
        }
        let cnames = ["@256", "@512", "@1024", "@2048", "+YaRN"];
        for (ci, cn) in cnames.iter().enumerate() {
            let (md, sd, t) = paired_stats(&store["spin_vo"][ci], &store["sign_u1"][ci]);
            println!("  [Paired 3.54M df=4] Spin-VO - Signed-U(1) {:5}: d={:+.4}+-{:.4} t={:+.3} [{}] vs [{}]",
                cn, md, sd, t, fmt_vec(&store["spin_vo"][ci]), fmt_vec(&store["sign_u1"][ci]));
        }
    }
    println!("[REV9_COMPLETE]");
}

pub fn run_r10_a5_20seed_controls() {
    println!("==========================================================================================");
    println!("  SUITE R10-1: A_5 20-SEED AUDIT FOR 2L Spin-RoPE (QK-Only) & 2L PaTH Attention");
    println!(
        "  Exact match to Table 1: dim=128, heads=2, layers=2, ffn=384, T=64, 2200 steps, 20 seeds"
    );
    println!("==========================================================================================");
    let a5 = FinitePermGroup::a5();
    let (dim, heads, layers, base_ffn) = (128usize, 2usize, 2usize, 384usize);
    let (batch, seq_len, total_steps) = (32usize, 64usize, 2200usize);

    for &(label, mode) in &[
        ("2L Spin-RoPE (QK-Only, 2200 st)", Rev2Mode::SpinRopeQkOnly),
        (
            "2L PaTH Attention      (2200 st)",
            Rev2Mode::PathHouseholder,
        ),
    ] {
        println!("\n--- {} ---", label);
        let mut id_v = Vec::with_capacity(20);
        let mut d2_v = Vec::with_capacity(20);
        let mut b4_v = Vec::with_capacity(20);
        let mut succ95 = 0usize;
        let mut succ80 = 0usize;
        for sd in 0..20u64 {
            backend::clear_pool();
            let mut rng = Rng::new(900_000 + sd * 1009 + 17);
            let mut model = Rev2Model::new_iso(
                mode,
                10,
                a5.order,
                dim,
                heads,
                layers,
                base_ffn,
                1000.0,
                800_000 + sd * 137,
            );
            for st in 1..=total_steps {
                let frac = (st - 1) as f32 / total_steps as f32;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = a5.sample_batch(batch, seq_len, 0.50, &mut rng);
                let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
            }
            let id_acc = a5.eval_acc(&model, 64, 0.50, 91_000 + sd);
            let d2_acc = a5.eval_acc(&model, 128, 0.50, 93_000 + sd);
            let b4_acc = a5.eval_acc(&model, 256, 0.85, 92_000 + sd);
            if id_acc >= 95.0 {
                succ95 += 1;
            }
            if id_acc >= 80.0 {
                succ80 += 1;
            }
            id_v.push(id_acc);
            d2_v.push(d2_acc);
            b4_v.push(b4_acc);
            println!(
                "  Seed {:2}: ID={:6.2}% | 2x-Deep={:6.2}% | 4x-Boil={:6.2}%",
                sd, id_acc, d2_acc, b4_acc
            );
        }
        let mut s_id = id_v.clone();
        s_id.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut s_d2 = d2_v.clone();
        s_d2.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut s_b4 = b4_v.clone();
        s_b4.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_iqr = |s: &[f32]| -> (f32, f32, f32) {
            let n = s.len();
            let med = 0.5 * (s[n / 2 - 1] + s[n / 2]);
            let q1 = s[n / 4];
            let q3 = s[3 * n / 4];
            (med, q1, q3)
        };
        let (im, iq1, iq3) = med_iqr(&s_id);
        let (dm, dq1, dq3) = med_iqr(&s_d2);
        let (bm, bq1, bq3) = med_iqr(&s_b4);
        let (mean_id, sd_id) = mean_std(&id_v);
        println!("  [SUMMARY] {} | >=95%: {}/20 | >=80%: {}/20 | ID mean={:.2}%+-{:.2}% med={:.1}% [{:.1}-{:.1}%] | 2x med={:.1}% [{:.1}-{:.1}%] | 4x med={:.1}% [{:.1}-{:.1}%]",
            label, succ95, succ80, mean_id, sd_id, im, iq1, iq3, dm, dq1, dq3, bm, bq1, bq3);
    }
    println!("[REV10_A5_COMPLETE]");
}

pub fn run_rev3_cli(args: &[String]) {
    let target = args.first().map(|s| s.as_str()).unwrap_or("all");
    if target == "rev11" {
        run_r11_audit();
        return;
    }
    if target == "rev11_tail" {
        run_r11_tail_audit();
        return;
    }
    if target == "rev10_a5" {
        run_r10_a5_20seed_controls();
        return;
    }
    if target == "rev9" {
        run_r9_audit();
        return;
    }
    if target == "rev8" {
        run_r8_audit();
        return;
    }
    if target == "rev7" {
        run_r7_audit();
        return;
    }
    if target == "rev6_p1" {
        verify_r6_gate9_and_a5_ci();
        run_r6_3_operator_latency_breakdown();
        run_r6_1_s5_20seed_audit();
        run_r6_2_bossink_intervention_20seed();
        println!("[REV6_PART1_COMPLETE]");
        return;
    }
    if target == "rev6_lm_only" {
        run_r6_4_and_5_unified_bytelm_and_spectrum();
        return;
    }
    if target == "rev6_p2" {
        verify_r6_gate9_and_a5_ci();
        run_r6_3_operator_latency_breakdown();
        run_r6_1c_path_s5_20seed();
        run_r6_2b_bossink_strong_prior();
        run_r6_4_and_5_unified_bytelm_and_spectrum();
        return;
    }
    if target == "rev6" {
        verify_r6_gate9_and_a5_ci();
        run_r6_3_operator_latency_breakdown();
        run_r6_1_s5_20seed_audit();
        run_r6_2_bossink_intervention_20seed();
        run_r6_4_and_5_unified_bytelm_and_spectrum();
        return;
    }
    if target == "rev5_sync" {
        run_r5_1_meskv_spinvo_value_readout();
        run_r5_sync_corpus_tables();
        return;
    }
    if target == "rev5" {
        verify_r5_gate8_voyarn_unitarity();
        run_r5_1_meskv_spinvo_value_readout();
        run_r5_2_a5_20seed_fisher_audit();
        run_r5_3_yarn_and_isotime_audit();
        run_r5_4_vorope_scale_optimizer_diagnosis();
        return;
    }
    if target == "rev4" {
        run_r4_a5_attn_and_opt_audit();
        run_r4_10m_vorope_and_wallclock();
        return;
    }
    if target == "r4_10m" {
        run_r4_10m_vorope_and_wallclock();
        return;
    }
    verify_rev3_gates();
    match target {
        "gates" => {}
        "a5" => run_r3_suite1_a5_vo_attribution(),
        "lm" => run_r3_suite2_lm_vo_and_wallclock(),
        "meskv" => run_r3_suite3_meskv_controls(),
        "synergy" => run_r3_suite4_coupled_synergy(),
        _ => {
            run_r3_suite1_a5_vo_attribution();
            run_r3_suite2_lm_vo_and_wallclock();
            run_r3_suite3_meskv_controls();
            run_r3_suite4_coupled_synergy();
        }
    }
}
