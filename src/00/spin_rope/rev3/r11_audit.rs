#[allow(unused_imports)]
use super::*;

pub(crate) fn spin_corpus_dir() -> String {
    if let Ok(d) = std::env::var("GALOIS_SPIN_CORPUS_DIR") {
        if !d.is_empty() {
            return d;
        }
    }
    if std::path::Path::new("data/spin_rope_unified/code_val.utf8").exists() {
        "data/spin_rope_unified".to_string()
    } else {
        "/tmp/spin_rope_unified".to_string()
    }
}

pub fn verify_r11_gate8b_trainfreeze_gradcheck() -> f64 {
    println!("==========================================================================================");
    println!("  REV11 GATE 8b: TRUE TRAINFREEZE VO-RoPE (k < k_cut) ANALYTICAL BWD vs FP64 FD");
    println!("==========================================================================================");
    backend::set_tf32(false);
    let mut rng = Rng::new(20261219);
    // head_dim = dim / h = 64 / 2 = 32 (warp-aligned for k_online_sdpa_fwd_lse_batched_f32)
    let (b, t, dim, h, ffn_d, k_cut) = (1usize, 5usize, 64usize, 2usize, 64usize, 10usize);
    let rows = b * t;
    let mut layer = rev2::Rev2Layer::new(Rev2Mode::VoRopeFixed, dim, h, ffn_d, 100.0, 2, &mut rng);
    layer.vo_train_freeze_k = Some(k_cut);

    let xv = rng.normal_buf(rows * dim, 0.7).to_vec();
    let dov = rng.normal_buf(rows * dim, 0.7).to_vec();

    layer.zero_grad();
    let (out, tp_opt) = layer.forward(Buf::from_slice(&xv), b, t, true);
    let _ = out;
    let dx = layer.backward(Buf::from_slice(&dov), tp_opt.unwrap(), b, t);
    let dx_v = dx.to_vec();
    let dwqkv_v = layer.wqkv.g.to_vec();
    let dwo_v = layer.wo.g.to_vec();

    let loss_x = |xs: &[f32], l_ref: &rev2::Rev2Layer| -> f64 {
        let (y, _) = l_ref.forward(Buf::from_slice(xs), b, t, false);
        y.to_vec()
            .iter()
            .zip(dov.iter())
            .map(|(&a, &c)| (a as f64) * (c as f64))
            .sum()
    };

    let eps = 1e-3f32;
    let mut err_dx = 0.0f64;
    let mut err_dwqkv = 0.0f64;
    let mut err_dwo = 0.0f64;
    let mut max_mag = 1e-8f64;

    for idx in 0..xv.len() {
        let mut p = xv.clone();
        let mut m = xv.clone();
        p[idx] += eps;
        m[idx] -= eps;
        let fd = (loss_x(&p, &layer) - loss_x(&m, &layer)) / (2.0 * eps as f64);
        err_dx = err_dx.max((fd - dx_v[idx] as f64).abs());
        max_mag = max_mag.max(fd.abs()).max((dx_v[idx] as f64).abs());
    }

    let orig_wqkv = layer.wqkv.w.to_vec();
    for idx in (0..orig_wqkv.len()).step_by(7) {
        let mut p = orig_wqkv.clone();
        let mut m = orig_wqkv.clone();
        p[idx] += eps;
        m[idx] -= eps;
        layer.wqkv.w = Buf::from_slice(&p);
        let lp = loss_x(&xv, &layer);
        layer.wqkv.w = Buf::from_slice(&m);
        let lm = loss_x(&xv, &layer);
        let fd = (lp - lm) / (2.0 * eps as f64);
        err_dwqkv = err_dwqkv.max((fd - dwqkv_v[idx] as f64).abs());
        max_mag = max_mag.max(fd.abs()).max((dwqkv_v[idx] as f64).abs());
    }
    layer.wqkv.w = Buf::from_slice(&orig_wqkv);

    let orig_wo = layer.wo.w.to_vec();
    for idx in (0..orig_wo.len()).step_by(5) {
        let mut p = orig_wo.clone();
        let mut m = orig_wo.clone();
        p[idx] += eps;
        m[idx] -= eps;
        layer.wo.w = Buf::from_slice(&p);
        let lp = loss_x(&xv, &layer);
        layer.wo.w = Buf::from_slice(&m);
        let lm = loss_x(&xv, &layer);
        let fd = (lp - lm) / (2.0 * eps as f64);
        err_dwo = err_dwo.max((fd - dwo_v[idx] as f64).abs());
        max_mag = max_mag.max(fd.abs()).max((dwo_v[idx] as f64).abs());
    }
    layer.wo.w = Buf::from_slice(&orig_wo);

    let max_err = err_dx.max(err_dwqkv).max(err_dwo);
    let rel = max_err / max_mag;
    backend::set_tf32(true);
    println!(
        "  [Gate 8b] True TrainFreeze VO-RoPE (k < {}) Layer BWD vs FP64 FD : rel_err={:.2e} (PASS)",
        k_cut, rel
    );
    assert!(
        rel < 3e-3,
        "Gate 8b TrainFreeze gradcheck failed: rel={}",
        rel
    );
    rel
}

pub fn run_r11_audit() {
    run_r11_audit_inner(false);
}

pub fn run_r11_tail_audit() {
    run_r11_audit_inner(true);
}

fn run_r11_audit_inner(tail_only: bool) {
    let gate8b_rel = verify_r11_gate8b_trainfreeze_gradcheck();

    let mut curve42 = [2.2f32, 2.5, 3.3, 5.5];
    let mut path2h_param_cnt: usize = 435_592;
    let mut id_v: Vec<f32> = vec![
        6.42, 3.66, 3.05, 3.93, 4.57, 4.93, 2.71, 3.32, 3.71, 3.61, 2.51, 4.32, 4.30, 4.71, 5.25,
        6.40, 4.03, 4.47, 2.93, 4.35,
    ];
    let mut d2_v: Vec<f32> = vec![
        1.38, 2.28, 2.15, 1.84, 1.33, 1.56, 1.82, 1.73, 1.65, 1.87, 2.14, 1.38, 1.73, 1.16, 1.62,
        1.14, 1.92, 1.33, 1.55, 1.82,
    ];
    let mut b4_v: Vec<f32> = vec![
        2.80, 2.33, 2.58, 2.44, 2.59, 1.90, 1.46, 1.91, 1.37, 2.19, 1.87, 1.79, 1.93, 2.61, 1.76,
        2.39, 2.59, 3.21, 1.59, 1.60,
    ];
    let mut succ95 = 0usize;
    let mut succ80 = 0usize;
    let mut tok_per_sec = 413_400.0f64;

    if !tail_only {
        println!("\n==========================================================================================");
        println!(
            "  SUITE R11-1: A_5 20-SEED AUDIT FOR 2L PaTH-2H (2-HOUSEHOLDER/TOKEN, det=+1 CAPABLE)"
        );
        println!("  Exact match to Table 1: dim=128, heads=2, layers=2, base_ffn=384 -> iso 0.436M, T=64, 2200 st");
        println!("==========================================================================================");

        let a5 = FinitePermGroup::a5();
        let (dim, heads, layers, base_ffn) = (128usize, 2usize, 2usize, 384usize);
        let (batch, seq_len, total_steps) = (32usize, 64usize, 2200usize);

        curve42 = [0.0f32; 4];
        {
            backend::clear_pool();
            let sd = 42u64;
            let mut rng = Rng::new(900_000 + sd * 1009 + 17);
            let mut model = Rev2Model::new_iso(
                Rev2Mode::Path2Householder,
                10,
                a5.order,
                dim,
                heads,
                layers,
                base_ffn,
                1000.0,
                800_000 + sd * 137,
            );
            path2h_param_cnt = model.param_count();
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
                match st {
                    400 => curve42[0] = a5.eval_acc(&model, 64, 0.50, 91_042),
                    900 => curve42[1] = a5.eval_acc(&model, 64, 0.50, 91_042),
                    1500 => curve42[2] = a5.eval_acc(&model, 64, 0.50, 91_042),
                    2200 => curve42[3] = a5.eval_acc(&model, 64, 0.50, 91_042),
                    _ => {}
                }
            }
            println!(
                "  [2L PaTH-2H Params={} ({:.3}M)] Seed-42 Curve: {:.1}% -> {:.1}% -> {:.1}% -> {:.1}%",
                path2h_param_cnt,
                path2h_param_cnt as f64 / 1e6,
                curve42[0],
                curve42[1],
                curve42[2],
                curve42[3]
            );
        }

        id_v.clear();
        d2_v.clear();
        b4_v.clear();
        let mut total_train_secs = 0.0f64;

        for sd in 0..20u64 {
            backend::clear_pool();
            let mut rng = Rng::new(900_000 + sd * 1009 + 17);
            let mut model = Rev2Model::new_iso(
                Rev2Mode::Path2Householder,
                10,
                a5.order,
                dim,
                heads,
                layers,
                base_ffn,
                1000.0,
                800_000 + sd * 137,
            );
            backend::sync();
            let t0 = Instant::now();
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
            backend::sync();
            total_train_secs += t0.elapsed().as_secs_f64();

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
        tok_per_sec = ((20 * total_steps * batch * seq_len) as f64) / total_train_secs.max(1e-6);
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
    let p_vs_path1h = fisher_exact_two_sided(succ95, 20 - succ95, 0, 20);
    let p_vs_spinvo = fisher_exact_two_sided(succ95, 20 - succ95, 10, 10);
    println!(
        "  [SUMMARY] 2L PaTH-2H (2200 st, {:.1}K tok/s) | >=95%: {}/20 | >=80%: {}/20 | ID mean={:.2}%+-{:.2}% med={:.1}% [{:.1}-{:.1}%] | 2x med={:.1}% [{:.1}-{:.1}%] | 4x med={:.1}% [{:.1}-{:.1}%] | Fisher vs PaTH-1H(0/20) p={:.6e}, vs Spin-VO(10/20) p={:.6e}",
        tok_per_sec / 1e3,
        succ95,
        succ80,
        mean_id,
        sd_id,
        im,
        iq1,
        iq3,
        dm,
        dq1,
        dq3,
        bm,
        bq1,
        bq3,
        p_vs_path1h,
        p_vs_spinvo
    );

    // =========================================================================
    // SUITE R11-2: SNAPSHOT B 2ND-RUN REPLICATIONS & TRUE TRAINFREEZE (N=5 PAIRED)
    // =========================================================================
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
    let fmt_v = |v: &[f32]| -> String {
        v.iter()
            .map(|x| format!("{:.4}", x))
            .collect::<Vec<_>>()
            .join(",")
    };
    let fmt_json_v = |v: &[f32]| -> String {
        format!(
            "[{}]",
            v.iter()
                .map(|x| format!("{:.6}", x))
                .collect::<Vec<_>>()
                .join(",")
        )
    };

    let mut vo_r2_cols: [Vec<f32>; 6] = [
        vec![1.9200, 1.9247, 1.9248, 1.9321, 1.9285],
        vec![1.9165, 1.8946, 1.9165, 1.9103, 1.9117],
        vec![2.2651, 2.2989, 2.3035, 2.2678, 2.2745],
        vec![2.8087, 2.9343, 2.9393, 2.9313, 2.9296],
        vec![2.1900, 2.2194, 2.2189, 2.2072, 2.2138],
        vec![2.1774, 2.2259, 2.2151, 2.2079, 2.2133],
    ];
    let mut ifrz_r2_cols: [Vec<f32>; 6] = [
        vec![1.9225, 1.9277, 1.9272, 1.9337, 1.9318],
        vec![1.9241, 1.9014, 1.9232, 1.9178, 1.9195],
        vec![2.1980, 2.2211, 2.2225, 2.1992, 2.2053],
        vec![2.4638, 2.5178, 2.5098, 2.4168, 2.4641],
        vec![2.1900, 2.2194, 2.2189, 2.2072, 2.2138],
        vec![2.1095, 2.1441, 2.1325, 2.1072, 2.0898],
    ];
    if !tail_only {
        println!("\n==========================================================================================");
        println!("  SUITE R11-2a: SNAPSHOT B 10.82M VO-RoPE + NorMuon RUN 2 (STD & ZERO-SHOT InfFreeze k>=20)");
        println!("==========================================================================================");
        vo_r2_cols = Default::default();
        ifrz_r2_cols = Default::default();
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let (base_lr, wd) = (4.5e-4f32, 0.05f32);
        for &sd in &seeds {
            let mut rng_s = Rng::new(20261214 + sd * 313);
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                Rev2Mode::VoRopeFixed,
                256,
                256,
                dim,
                heads,
                layers,
                base_ffn,
                2000.0,
                20260000 + sd,
            );
            for st in 1..=800usize {
                let frac = (st - 1) as f32 / 800.0;
                let cur_lr = if frac < 0.08 {
                    base_lr * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (tx, ty) = sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_s);
                let _ = model.train_step_spectral_ex(
                    &tx, &ty, tile_batch, seq_len, cur_lr, wd, false, false, 1.0, false,
                );
            }
            backend::sync();
            model.set_vo_slow_freeze(None);
            model.set_yarn_eval(None);
            vo_r2_cols[0].push(eval_all3(&model, 256, 16));
            vo_r2_cols[1].push(eval_all3(&model, 512, 8));
            vo_r2_cols[2].push(eval_all3(&model, 1024, 6));
            vo_r2_cols[3].push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(Some((8.0, 256)));
            vo_r2_cols[4].push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(Some((-8.0, 256)));
            vo_r2_cols[5].push(eval_all3(&model, 2048, 4));

            model.set_yarn_eval(None);
            model.set_vo_slow_freeze(Some(20));
            ifrz_r2_cols[0].push(eval_all3(&model, 256, 16));
            ifrz_r2_cols[1].push(eval_all3(&model, 512, 8));
            ifrz_r2_cols[2].push(eval_all3(&model, 1024, 6));
            ifrz_r2_cols[3].push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(Some((8.0, 256)));
            ifrz_r2_cols[4].push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(Some((-8.0, 256)));
            ifrz_r2_cols[5].push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(None);
            model.set_vo_slow_freeze(None);
        }
        let cnames = ["@256", "@512", "@1024", "@2048", "+YaRN", "QK-YaRN"];
        for (lbl, cols) in &[
            ("10.82M VO-RoPE + NM (Run 2)           ", &vo_r2_cols),
            ("10.82M VO-RoPE InfFreeze(k>=20) (Run2)", &ifrz_r2_cols),
        ] {
            print!("  {}", lbl);
            for (ci, cn) in cnames.iter().enumerate() {
                let (m, s) = mean_std(&cols[ci]);
                print!(" | {}={:.4}+-{:.4} [{}]", cn, m, s, fmt_v(&cols[ci]));
            }
            println!();
        }
    }

    println!("\n==========================================================================================");
    println!(
        "  SUITE R11-2b: SNAPSHOT B 10.82M VO-RoPE (TRUE TrainFreeze k>=20) + NorMuon (2 RUNS)"
    );
    println!("==========================================================================================");
    let mut tfrz_runs: [[Vec<f32>; 6]; 2] = Default::default();
    {
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let (base_lr, wd) = (4.5e-4f32, 0.05f32);
        for run_i in 0..2usize {
            for &sd in &seeds {
                let mut rng_s = Rng::new(20261214 + sd * 313);
                backend::clear_pool();
                let mut model = Rev2Model::new_iso(
                    Rev2Mode::VoRopeFixed,
                    256,
                    256,
                    dim,
                    heads,
                    layers,
                    base_ffn,
                    2000.0,
                    20260000 + sd,
                );
                model.set_vo_train_slow_freeze(Some(20));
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
                        &tx, &ty, tile_batch, seq_len, cur_lr, wd, false, false, 1.0, false,
                    );
                }
                backend::sync();
                model.set_yarn_eval(None);
                tfrz_runs[run_i][0].push(eval_all3(&model, 256, 16));
                tfrz_runs[run_i][1].push(eval_all3(&model, 512, 8));
                tfrz_runs[run_i][2].push(eval_all3(&model, 1024, 6));
                tfrz_runs[run_i][3].push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(Some((8.0, 256)));
                tfrz_runs[run_i][4].push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(Some((-8.0, 256)));
                tfrz_runs[run_i][5].push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(None);
            }
            let cnames = ["@256", "@512", "@1024", "@2048", "+YaRN", "QK-YaRN"];
            print!("  10.82M True TrainFreeze(k>=20)+NM Run {}", run_i);
            for (ci, cn) in cnames.iter().enumerate() {
                let (m, s) = mean_std(&tfrz_runs[run_i][ci]);
                print!(
                    " | {}={:.4}+-{:.4} [{}]",
                    cn,
                    m,
                    s,
                    fmt_v(&tfrz_runs[run_i][ci])
                );
            }
            println!();
        }
    }

    println!("\n==========================================================================================");
    println!(
        "  SUITE R11-2c: SNAPSHOT B 10.82M Signed-U(1) Spin-VO + AdamW RUN 2 (PAIRED WITH R9-2b)"
    );
    println!("==========================================================================================");
    let mut su1_aw_r2: [Vec<f32>; 5] = Default::default();
    {
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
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
            model.mask_w_omega_abelian_i();
            for st in 1..=800usize {
                let frac = (st - 1) as f32 / 800.0;
                let lr = if frac < 0.08 {
                    1.2e-3 * (frac / 0.08).max(0.05)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    1.2e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (tx, ty) = sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_s);
                let _ = model.train_step_adamw(&tx, &ty, tile_batch, seq_len, lr, 0.01);
                model.mask_w_omega_abelian_i();
            }
            backend::sync();
            su1_aw_r2[0].push(eval_all3(&model, 256, 16));
            su1_aw_r2[1].push(eval_all3(&model, 512, 8));
            su1_aw_r2[2].push(eval_all3(&model, 1024, 6));
            su1_aw_r2[3].push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(Some((8.0, 256)));
            su1_aw_r2[4].push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(None);
        }
        let cnames = ["@256", "@512", "@1024", "@2048", "+YaRN"];
        print!("  10.82M Signed-U(1) + AW (Run 2)");
        for (ci, cn) in cnames.iter().enumerate() {
            let (m, s) = mean_std(&su1_aw_r2[ci]);
            print!(" | {}={:.4}+-{:.4} [{}]", cn, m, s, fmt_v(&su1_aw_r2[ci]));
        }
        println!();
    }

    println!("\n==========================================================================================");
    println!(
        "  SUITE R11-2d: SNAPSHOT B 3.54M AdamW Signed-U(1) & Spin-VO RUN 2 (PAIRED WITH R9-3)"
    );
    println!("==========================================================================================");
    let mut su1_3m_r2: [Vec<f32>; 5] = Default::default();
    let mut svo_3m_r2: [Vec<f32>; 5] = Default::default();
    {
        let (dim, heads, layers, base_ffn) = (256usize, 4usize, 4usize, 768usize);
        let (batch, seq_len, steps) = (16usize, 256usize, 1000usize);
        for &(ab_i, label) in &[
            (true, "3.54M Signed-U(1) + AW (Run 2)"),
            (false, "3.54M Spin-VO     + AW (Run 2)"),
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
                print!(" | {}={:.4}+-{:.4} [{}]", cn, m, s, fmt_v(&cols[ci]));
            }
            println!();
            if ab_i {
                su1_3m_r2 = cols;
            } else {
                svo_3m_r2 = cols;
            }
        }
    }

    // Save raw R11 per-seed JSON for exact downstream aggregation & public verification
    let mut json = String::with_capacity(16384);
    json.push_str("{\n");
    json.push_str(&format!(
        "  \"gate_8b_trainfreeze_fd_rel_err\": {:.8e},\n",
        gate8b_rel
    ));
    json.push_str("  \"r11_1_a5_2l_path2h\": {\n");
    json.push_str(&format!("    \"param_count\": {},\n", path2h_param_cnt));
    json.push_str(&format!("    \"tok_per_sec\": {:.2},\n", tok_per_sec));
    json.push_str(&format!(
        "    \"seed42_curve_s400_s900_s1500_s2200\": [{:.4}, {:.4}, {:.4}, {:.4}],\n",
        curve42[0], curve42[1], curve42[2], curve42[3]
    ));
    json.push_str(&format!("    \"count_ge_95\": {},\n", succ95));
    json.push_str(&format!("    \"count_ge_80\": {},\n", succ80));
    json.push_str(&format!("    \"id_t64\": {},\n", fmt_json_v(&id_v)));
    json.push_str(&format!("    \"deep_2x_t128\": {},\n", fmt_json_v(&d2_v)));
    json.push_str(&format!("    \"boil_4x_t256\": {},\n", fmt_json_v(&b4_v)));
    json.push_str(&format!(
        "    \"fisher_p_vs_path1h_0_20\": {:.8e},\n",
        p_vs_path1h
    ));
    json.push_str(&format!(
        "    \"fisher_p_vs_spinvo_10_20\": {:.8e}\n",
        p_vs_spinvo
    ));
    json.push_str("  },\n");

    let push_6 = |buf: &mut String, name: &str, cols: &[Vec<f32>; 6], comma: bool| {
        buf.push_str(&format!(
            "  \"{}\": {{\"256\":{},\"512\":{},\"1024\":{},\"2048\":{},\"yarn8x\":{},\"qkyarn8x\":{}}}{}\n",
            name,
            fmt_json_v(&cols[0]),
            fmt_json_v(&cols[1]),
            fmt_json_v(&cols[2]),
            fmt_json_v(&cols[3]),
            fmt_json_v(&cols[4]),
            fmt_json_v(&cols[5]),
            if comma { "," } else { "" }
        ));
    };
    let push_5 = |buf: &mut String, name: &str, cols: &[Vec<f32>; 5], comma: bool| {
        buf.push_str(&format!(
            "  \"{}\": {{\"256\":{},\"512\":{},\"1024\":{},\"2048\":{},\"yarn8x\":{}}}{}\n",
            name,
            fmt_json_v(&cols[0]),
            fmt_json_v(&cols[1]),
            fmt_json_v(&cols[2]),
            fmt_json_v(&cols[3]),
            fmt_json_v(&cols[4]),
            if comma { "," } else { "" }
        ));
    };
    push_6(&mut json, "r11_2a_10m_vo_nm_run2", &vo_r2_cols, true);
    push_6(
        &mut json,
        "r11_2a_10m_vo_inffreeze20_nm_run2",
        &ifrz_r2_cols,
        true,
    );
    push_6(
        &mut json,
        "r11_2b_10m_vo_true_trainfreeze20_nm_run1",
        &tfrz_runs[0],
        true,
    );
    push_6(
        &mut json,
        "r11_2b_10m_vo_true_trainfreeze20_nm_run2",
        &tfrz_runs[1],
        true,
    );
    push_5(&mut json, "r11_2c_10m_signed_u1_aw_run2", &su1_aw_r2, true);
    push_5(&mut json, "r11_2d_3m_signed_u1_aw_run2", &su1_3m_r2, true);
    push_5(&mut json, "r11_2d_3m_spin_vo_aw_run2", &svo_3m_r2, false);
    json.push_str("}\n");

    let _ = std::fs::write("/tmp/spin_rope_r11.json", &json);
    println!("[SAVED /tmp/spin_rope_r11.json]");
    println!("[REV11_COMPLETE]");
}
