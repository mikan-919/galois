#[allow(unused_imports)]
use super::*;

pub fn run_r6_4_and_5_unified_bytelm_and_spectrum() {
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
    assert!(
        en_tr.len() >= 16 * 1024 * 1024
            && ja_tr.len() >= 16 * 1024 * 1024
            && cd_tr.len() >= 16 * 1024 * 1024
            && en_va.len() >= 256 * 1024
            && ja_va.len() >= 256 * 1024
            && cd_va.len() >= 256 * 1024,
        "Unified benchmark corpus data/spin_rope_unified/*.utf8 missing or incomplete!"
    );
    let train_corpora: [&[u8]; 3] = [&en_tr, &ja_tr, &cd_tr];
    let seeds = [42u64, 43, 44];

    let eval_all3 = |m: &Rev2Model, len: usize, n_win: usize| -> f32 {
        (eval_rev2_bpb(m, &en_va, len, n_win)
            + eval_rev2_bpb(m, &ja_va, len, n_win)
            + eval_rev2_bpb(m, &cd_va, len, n_win))
            / 3.0
    };

    println!("\n==========================================================================================");
    println!(
        "  SUITE R6-4A: SINGLE-CORPUS UNIFIED 3.54M BYTE-LM TABLE 3 (d=256, H=4, d_h=64, L=4)"
    );
    println!("  Corpus: data/spin_rope_unified/ (EN + FineWeb2-JA + Disjoint Source Code), Seeds [42,43,44]");
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (256usize, 4usize, 4usize, 768usize);
        let (batch, seq_len) = (16usize, 256usize);
        let mut rope_bps = 0.0f32;
        let mut vorope_bps = 0.0f32;
        let mut spinvo_bps = 0.0f32;
        let mut spinvo_sec = 0.0f32;

        // (tag, mode, steps, do_yarn, with_bos_sink)
        let rows_3m: [(&str, Rev2Mode, usize, bool, bool); 11] = [
            (
                "Standard RoPE (1000st)          ",
                Rev2Mode::StandardRope,
                1000,
                true,
                false,
            ),
            (
                "VO-RoPE / RoVE (1000st)         ",
                Rev2Mode::VoRopeFixed,
                1000,
                true,
                false,
            ),
            (
                "ALiBi (1000st)                  ",
                Rev2Mode::Alibi,
                1000,
                false,
                false,
            ),
            (
                "NoPE (1000st)                   ",
                Rev2Mode::NoPe,
                1000,
                false,
                false,
            ),
            (
                "Proper-Time U(1) QK (1000st)    ",
                Rev2Mode::ProperTimeAbelianU1,
                1000,
                false,
                false,
            ),
            (
                "Proper-Time VO-RoPE (1000st)    ",
                Rev2Mode::ProperTimeVoRope,
                1000,
                false,
                false,
            ),
            (
                "Spin-NoPE SO(4) Only (1000st)   ",
                Rev2Mode::SpinNopeSo4,
                1000,
                false,
                false,
            ),
            (
                "Spin-RoPE QK-Only (1000st)      ",
                Rev2Mode::SpinRopeQkOnly,
                1000,
                false,
                false,
            ),
            (
                "Spin-VO-RoPE Coupled (1000st)   ",
                Rev2Mode::SpinVoRopeCoupled,
                1000,
                true,
                false,
            ),
            (
                "Spin-VO-RoPE + BosSink (1000st) ",
                Rev2Mode::SpinVoRopeCoupled,
                1000,
                true,
                true,
            ),
            (
                "Spin-Gauge Coupled (1000st)     ",
                Rev2Mode::SpinGaugeCoupled,
                1000,
                false,
                false,
            ),
        ];

        for &(tag, mode, steps, do_yarn, with_sink) in &rows_3m {
            let (mut s500_v, mut id_v, mut u2_v, mut u4_v, mut u8_v) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut y2_v, mut y4_v, mut y8_v) = (Vec::new(), Vec::new(), Vec::new());
            let (mut y2_qk_v, mut y4_qk_v, mut y8_qk_v) = (Vec::new(), Vec::new(), Vec::new());
            let (mut bps_v, mut sec_v) = (Vec::new(), Vec::new());
            let mut pcount = 0usize;

            for &sd in &seeds {
                backend::clear_pool();
                let mut model = Rev2Model::new_iso(
                    mode,
                    256,
                    256,
                    dim,
                    heads,
                    layers,
                    base_ffn,
                    2000.0,
                    20260000 + sd,
                );
                if with_sink {
                    model.enable_bos_sink(4.0);
                }
                pcount = model.param_count();
                let mut rng = Rng::new(420000 + sd * 97);
                backend::sync();
                let t0 = Instant::now();
                let mut pause = 0.0f64;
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
                    if st == 500 {
                        backend::sync();
                        let tp = Instant::now();
                        s500_v.push(eval_all3(&model, 256, 12));
                        backend::sync();
                        pause += tp.elapsed().as_secs_f64();
                    }
                }
                backend::sync();
                let secs = (t0.elapsed().as_secs_f64() - pause).max(1e-6);
                sec_v.push(secs as f32);
                bps_v.push(((steps * batch * seq_len) as f64 / secs) as f32);
                id_v.push(eval_all3(&model, 256, 16));
                u2_v.push(eval_all3(&model, 512, 8));
                u4_v.push(eval_all3(&model, 1024, 6));
                u8_v.push(eval_all3(&model, 2048, 4));

                if do_yarn {
                    model.set_yarn_eval(Some((2.0, 256)));
                    y2_v.push(eval_all3(&model, 512, 8));
                    model.set_yarn_eval(Some((4.0, 256)));
                    y4_v.push(eval_all3(&model, 1024, 6));
                    model.set_yarn_eval(Some((8.0, 256)));
                    y8_v.push(eval_all3(&model, 2048, 4));
                    if mode == Rev2Mode::VoRopeFixed {
                        model.set_yarn_eval(Some((-2.0, 256)));
                        y2_qk_v.push(eval_all3(&model, 512, 8));
                        model.set_yarn_eval(Some((-4.0, 256)));
                        y4_qk_v.push(eval_all3(&model, 1024, 6));
                        model.set_yarn_eval(Some((-8.0, 256)));
                        y8_qk_v.push(eval_all3(&model, 2048, 4));
                    }
                    model.set_yarn_eval(None);
                }
            }

            let (m500, s500) = mean_std(&s500_v);
            let (mid, sid) = mean_std(&id_v);
            let (mu2, su2) = mean_std(&u2_v);
            let (mu4, su4) = mean_std(&u4_v);
            let (mu8, su8) = mean_std(&u8_v);
            let (bps, _) = mean_std(&bps_v);
            let (sec, _) = mean_std(&sec_v);
            if mode == Rev2Mode::StandardRope {
                rope_bps = bps;
            }
            if mode == Rev2Mode::VoRopeFixed {
                vorope_bps = bps;
            }
            if mode == Rev2Mode::SpinVoRopeCoupled && !with_sink {
                spinvo_bps = bps;
                spinvo_sec = sec;
            }
            println!(
                "  {} | {:.3}M | {:6.0} B/s ({:4.2}s) | s500={:.4}+-{:.4} | @256={:.4}+-{:.4} | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4}",
                tag, pcount as f64 / 1e6, bps, sec, m500, s500, mid, sid, mu2, su2, mu4, su4, mu8, su8
            );
            if do_yarn {
                let (my2, sy2) = mean_std(&y2_v);
                let (my4, sy4) = mean_std(&y4_v);
                let (my8, sy8) = mean_std(&y8_v);
                println!(
                    "    +Zero-Shot YaRN (Full)       | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4}",
                    my2, sy2, my4, sy4, my8, sy8
                );
                if mode == Rev2Mode::VoRopeFixed {
                    let (mq2, sq2) = mean_std(&y2_qk_v);
                    let (mq4, sq4) = mean_std(&y4_qk_v);
                    let (mq8, sq8) = mean_std(&y8_qk_v);
                    println!(
                        "    +Zero-Shot YaRN (QK-Only)    | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4}",
                        mq2, sq2, mq4, sq4, mq8, sq8
                    );
                }
            }
        }

        let rope_iso_st = ((1000.0 * (rope_bps / spinvo_bps.max(1.0))).round() as usize).max(1000);
        let vorope_iso_st =
            ((1000.0 * (vorope_bps / spinvo_bps.max(1.0))).round() as usize).max(1000);
        println!(
            "  --- [3.54M Idle Equal Wall-Clock Target = {:.2}s of 1000st Spin-VO: RoPE -> {}st, VO-RoPE -> {}st] ---",
            spinvo_sec, rope_iso_st, vorope_iso_st
        );
        for &(tag, mode, n_st) in &[
            (
                "Iso-Time Standard RoPE          ",
                Rev2Mode::StandardRope,
                rope_iso_st,
            ),
            (
                "Iso-Time VO-RoPE / RoVE         ",
                Rev2Mode::VoRopeFixed,
                vorope_iso_st,
            ),
        ] {
            let (mut id_v, mut u2_v, mut u4_v, mut u8_v) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut y2_v, mut y4_v, mut y8_v, mut y8_qk_v) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut sec_v = Vec::new();
            for &sd in &seeds {
                backend::clear_pool();
                let mut model = Rev2Model::new_iso(
                    mode,
                    256,
                    256,
                    dim,
                    heads,
                    layers,
                    base_ffn,
                    2000.0,
                    20260000 + sd,
                );
                let mut rng = Rng::new(420000 + sd * 97);
                backend::sync();
                let t0 = Instant::now();
                for st in 1..=n_st {
                    let frac = (st - 1) as f32 / n_st as f32;
                    let lr = if frac < 0.06 {
                        2.0e-3 * (frac / 0.06).max(0.05)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let (x, y) = sample_utf8_batch(&train_corpora, batch, seq_len, &mut rng);
                    let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
                }
                backend::sync();
                sec_v.push(t0.elapsed().as_secs_f32());
                id_v.push(eval_all3(&model, 256, 16));
                u2_v.push(eval_all3(&model, 512, 8));
                u4_v.push(eval_all3(&model, 1024, 6));
                u8_v.push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(Some((2.0, 256)));
                y2_v.push(eval_all3(&model, 512, 8));
                model.set_yarn_eval(Some((4.0, 256)));
                y4_v.push(eval_all3(&model, 1024, 6));
                model.set_yarn_eval(Some((8.0, 256)));
                y8_v.push(eval_all3(&model, 2048, 4));
                if mode == Rev2Mode::VoRopeFixed {
                    model.set_yarn_eval(Some((-8.0, 256)));
                    y8_qk_v.push(eval_all3(&model, 2048, 4));
                }
                model.set_yarn_eval(None);
            }
            let (mid, sid) = mean_std(&id_v);
            let (mu2, su2) = mean_std(&u2_v);
            let (mu4, su4) = mean_std(&u4_v);
            let (mu8, su8) = mean_std(&u8_v);
            let (my2, sy2) = mean_std(&y2_v);
            let (my4, sy4) = mean_std(&y4_v);
            let (my8, sy8) = mean_std(&y8_v);
            let (sec, _) = mean_std(&sec_v);
            let qk_str = if mode == Rev2Mode::VoRopeFixed {
                let (mq8, sq8) = mean_std(&y8_qk_v);
                format!(" (QK-YaRN@2048={:.4}+-{:.4})", mq8, sq8)
            } else {
                String::new()
            };
            println!(
                "  {} ({}st, {:.2}s) | @256={:.4}+-{:.4} | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4} | +YaRN @512={:.4}+-{:.4}, @1024={:.4}+-{:.4}, @2048={:.4}+-{:.4}{}",
                tag, n_st, sec, mid, sid, mu2, su2, mu4, su4, mu8, su8, my2, sy2, my4, sy4, my8, sy8, qk_str
            );
        }
    }

    println!("\n==========================================================================================");
    println!("  SUITE R6-4B & R6-5A: SINGLE-CORPUS UNIFIED 10.82M BYTE-LM TABLE 5 (d=384, H=6, d_h=64, L=6)");
    println!("  Includes ALiBi, QK-Only VO-YaRN, Spin-VO+YaRN, Spin-Gauge, Idle Iso-Time & W_V/W_O Spectrum");
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let tile_bytes = tile_batch * seq_len;
        let base_lr = 4.5e-4f32;
        let wd = 0.05f32;

        let iso_10m: [(&str, Rev2Mode, bool, bool); 5] = [
            (
                "10.82M Iso-Step (800st) Standard RoPE + NorMuon",
                Rev2Mode::StandardRope,
                false,
                true,
            ),
            (
                "10.82M Iso-Step (800st) VO-RoPE / RoVE + NorMuon",
                Rev2Mode::VoRopeFixed,
                false,
                true,
            ),
            (
                "10.82M Iso-Step (800st) ALiBi + NorMuon         ",
                Rev2Mode::Alibi,
                false,
                false,
            ),
            (
                "10.82M Iso-Step (800st) Spin-VO-RoPE + NorMuon  ",
                Rev2Mode::SpinVoRopeCoupled,
                true,
                true,
            ),
            (
                "10.82M Iso-Step (800st) Spin-Gauge + NorMuon    ",
                Rev2Mode::SpinGaugeCoupled,
                true,
                false,
            ),
        ];

        let mut rope_kbs = 0.0f32;
        let mut vo_kbs = 0.0f32;
        let mut spinvo_kbs = 0.0f32;
        let mut spinvo_sec = 0.0f32;

        for &(label, mode, spec_conn, do_yarn) in &iso_10m {
            let (mut s_id, mut s_u2, mut s_u4, mut s_u8) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut s_y2, mut s_y4, mut s_y8) = (Vec::new(), Vec::new(), Vec::new());
            let (mut s_qk2, mut s_qk4, mut s_qk8) = (Vec::new(), Vec::new(), Vec::new());
            let (mut frz20_1x, mut frz20_8x, mut frz16_8x) = (Vec::new(), Vec::new(), Vec::new());
            let (mut spec_acc, mut spec_cnt) = ([0.0f64; 17], 0usize);
            let (mut kbs_v, mut secs_v, mut norm_v) = (Vec::new(), Vec::new(), Vec::new());
            let n_st = 800usize;

            for &sd in &seeds {
                let mut rng_s = Rng::new(20261214 + sd * 313);
                backend::clear_pool();
                let mut model = Rev2Model::new_iso(
                    mode,
                    256,
                    256,
                    dim,
                    heads,
                    layers,
                    base_ffn,
                    2000.0,
                    20260000 + sd,
                );
                backend::sync();
                let t0 = Instant::now();
                for st in 1..=n_st {
                    let frac = (st - 1) as f32 / n_st as f32;
                    let cur_lr = if frac < 0.08 {
                        base_lr * (frac / 0.08).max(0.1)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let (tx, ty) =
                        sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_s);
                    let _ = model.train_step_spectral(
                        &tx, &ty, tile_batch, seq_len, cur_lr, wd, false, spec_conn, 1.0,
                    );
                }
                backend::sync();
                let secs = t0.elapsed().as_secs_f64().max(1e-6);
                secs_v.push(secs as f32);
                kbs_v.push(((n_st * tile_bytes) as f64 / 1024.0 / secs) as f32);

                s_id.push(eval_all3(&model, 256, 16));
                s_u2.push(eval_all3(&model, 512, 8));
                s_u4.push(eval_all3(&model, 1024, 6));
                s_u8.push(eval_all3(&model, 2048, 4));
                if do_yarn {
                    model.set_yarn_eval(Some((2.0, 256)));
                    s_y2.push(eval_all3(&model, 512, 8));
                    model.set_yarn_eval(Some((4.0, 256)));
                    s_y4.push(eval_all3(&model, 1024, 6));
                    model.set_yarn_eval(Some((8.0, 256)));
                    s_y8.push(eval_all3(&model, 2048, 4));
                    if mode == Rev2Mode::VoRopeFixed {
                        model.set_yarn_eval(Some((-2.0, 256)));
                        s_qk2.push(eval_all3(&model, 512, 8));
                        model.set_yarn_eval(Some((-4.0, 256)));
                        s_qk4.push(eval_all3(&model, 1024, 6));
                        model.set_yarn_eval(Some((-8.0, 256)));
                        s_qk8.push(eval_all3(&model, 2048, 4));
                    }
                    model.set_yarn_eval(None);
                }
                if matches!(mode, Rev2Mode::StandardRope | Rev2Mode::VoRopeFixed) {
                    let (vf, vs, vsr, vpr, of, os, osr, opr, bv, bo, bov, _) =
                        model.inspect_wv_wo_spectrum();
                    let vals = [
                        vf, vs, vsr, vpr, of, os, osr, opr, bv[0], bv[1], bv[2], bo[0], bo[1],
                        bo[2], bov[0], bov[1], bov[2],
                    ];
                    for k in 0..17 {
                        spec_acc[k] += vals[k];
                    }
                    spec_cnt += 1;
                }
                if mode == Rev2Mode::VoRopeFixed {
                    model.set_vo_slow_freeze(Some(20));
                    frz20_1x.push(eval_all3(&model, 256, 16));
                    frz20_8x.push(eval_all3(&model, 2048, 4));
                    model.set_vo_slow_freeze(Some(16));
                    frz16_8x.push(eval_all3(&model, 2048, 4));
                    model.set_vo_slow_freeze(None);
                }
                norm_v.push(model.avg_w_omega_frob());
            }

            let (mid, sid) = mean_std(&s_id);
            let (mu2, su2) = mean_std(&s_u2);
            let (mu4, su4) = mean_std(&s_u4);
            let (mu8, su8) = mean_std(&s_u8);
            let (kbs, _) = mean_std(&kbs_v);
            let (sec, _) = mean_std(&secs_v);
            let (nf, _) = mean_std(&norm_v);
            if mode == Rev2Mode::StandardRope {
                rope_kbs = kbs;
            }
            if mode == Rev2Mode::VoRopeFixed {
                vo_kbs = kbs;
            }
            if mode == Rev2Mode::SpinVoRopeCoupled {
                spinvo_kbs = kbs;
                spinvo_sec = sec;
            }

            println!(
                "  {} | {:5.1} KB/s ({:4.1}s) | @256={:.4}+-{:.4} | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4} | ||W_om||={:.3}",
                label, kbs, sec, mid, sid, mu2, su2, mu4, su4, mu8, su8, nf
            );
            if do_yarn {
                let (my2, sy2) = mean_std(&s_y2);
                let (my4, sy4) = mean_std(&s_y4);
                let (my8, sy8) = mean_std(&s_y8);
                println!(
                    "    +Zero-Shot YaRN (Full)       | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4}",
                    my2, sy2, my4, sy4, my8, sy8
                );
                if mode == Rev2Mode::VoRopeFixed {
                    let (mq2, sq2) = mean_std(&s_qk2);
                    let (mq4, sq4) = mean_std(&s_qk4);
                    let (mq8, sq8) = mean_std(&s_qk8);
                    println!(
                        "    +Zero-Shot YaRN (QK-Only)    | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4}",
                        mq2, sq2, mq4, sq4, mq8, sq8
                    );
                }
            }
            if spec_cnt > 0 {
                let c = spec_cnt as f64;
                println!(
                    "    [Suite R6-5 Spectrum] W_V: ||W||_F={:.2}, ||W||_2={:.3}, r_stable={:.1}/384, r_PR={:.1}/384, Bands(Fast/Mid/Slow)={:.1}%/{:.1}%/{:.1}% | W_O: ||W||_F={:.2}, ||W||_2={:.3}, r_stable={:.1}/384, r_PR={:.1}/384, Bands={:.1}%/{:.1}%/{:.1}% | W_O*W_V Coupling Bands={:.1}%/{:.1}%/{:.1}%",
                    spec_acc[0]/c, spec_acc[1]/c, spec_acc[2]/c, spec_acc[3]/c,
                    spec_acc[8]/c, spec_acc[9]/c, spec_acc[10]/c,
                    spec_acc[4]/c, spec_acc[5]/c, spec_acc[6]/c, spec_acc[7]/c,
                    spec_acc[11]/c, spec_acc[12]/c, spec_acc[13]/c,
                    spec_acc[14]/c, spec_acc[15]/c, spec_acc[16]/c,
                );
            }
            if mode == Rev2Mode::VoRopeFixed {
                let (f1m, f1s) = mean_std(&frz20_1x);
                let (f8m, f8s) = mean_std(&frz20_8x);
                let (f16m, f16s) = mean_std(&frz16_8x);
                println!(
                    "    [Suite R6-5 Slow-Plane V->O Freeze (NorMuon)] Freeze k>=20: @256={:.4}+-{:.4} (vs {:.4}), @2048={:.4}+-{:.4} (vs unscaled {:.4}) | Freeze k>=16: @2048={:.4}+-{:.4}",
                    f1m, f1s, mid, f8m, f8s, mu8, f16m, f16s
                );
            }
        }

        let rope_iso_st = ((800.0 * (rope_kbs / spinvo_kbs.max(1.0))).round() as usize).max(800);
        let vo_iso_st = ((800.0 * (vo_kbs / spinvo_kbs.max(1.0))).round() as usize).max(800);
        println!(
            "  --- [10.82M Idle Equal Wall-Clock Target = {:.1}s of 800st Spin-VO: RoPE -> {}st, VO-RoPE -> {}st] ---",
            spinvo_sec, rope_iso_st, vo_iso_st
        );
        for &(label, mode, n_st) in &[
            (
                "10.82M Iso-Time Standard RoPE + NorMuon         ",
                Rev2Mode::StandardRope,
                rope_iso_st,
            ),
            (
                "10.82M Iso-Time VO-RoPE / RoVE + NorMuon        ",
                Rev2Mode::VoRopeFixed,
                vo_iso_st,
            ),
        ] {
            let (mut s_id, mut s_u8, mut s_y8, mut s_qk8, mut secs_v) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for &sd in &seeds {
                let mut rng_s = Rng::new(20261214 + sd * 313);
                backend::clear_pool();
                let mut model = Rev2Model::new_iso(
                    mode,
                    256,
                    256,
                    dim,
                    heads,
                    layers,
                    base_ffn,
                    2000.0,
                    20260000 + sd,
                );
                backend::sync();
                let t0 = Instant::now();
                for st in 1..=n_st {
                    let frac = (st - 1) as f32 / n_st as f32;
                    let cur_lr = if frac < 0.08 {
                        base_lr * (frac / 0.08).max(0.1)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let (tx, ty) =
                        sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_s);
                    let _ = model.train_step_spectral(
                        &tx, &ty, tile_batch, seq_len, cur_lr, wd, false, false, 1.0,
                    );
                }
                backend::sync();
                secs_v.push(t0.elapsed().as_secs_f32());
                s_id.push(eval_all3(&model, 256, 16));
                s_u8.push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(Some((8.0, 256)));
                s_y8.push(eval_all3(&model, 2048, 4));
                if mode == Rev2Mode::VoRopeFixed {
                    model.set_yarn_eval(Some((-8.0, 256)));
                    s_qk8.push(eval_all3(&model, 2048, 4));
                }
                model.set_yarn_eval(None);
            }
            let (mid, sid) = mean_std(&s_id);
            let (mu8, su8) = mean_std(&s_u8);
            let (my8, sy8) = mean_std(&s_y8);
            let (sec, _) = mean_std(&secs_v);
            let qk_str = if mode == Rev2Mode::VoRopeFixed {
                let (mq8, sq8) = mean_std(&s_qk8);
                format!(" | QK-YaRN@2048: {:.4}+-{:.4}", mq8, sq8)
            } else {
                String::new()
            };
            println!(
                "  {} | {:4} st ({:4.1}s) | @256: {:.4}+-{:.4} | Unscaled@2048: {:.4}+-{:.4} | +YaRN@2048: {:.4}+-{:.4}{}",
                label, n_st, sec, mid, sid, mu8, su8, my8, sy8, qk_str
            );
        }
    }

    println!("\n==========================================================================================");
    println!(
        "  SUITE R6-4C & R6-5B: UNIFIED 2x2 OPTIMIZER x HEAD-DIM DIAGNOSIS, ADAMW W_V/W_O SPECTRUM"
    );
    println!(
        "                       AND PACKED / DYNAMIC RC-MUON HORIZONS ON IDENTICAL UNIFIED CORPUS"
    );
    println!("==========================================================================================");
    {
        let diag_cells: [(&str, usize, usize, usize, usize, bool); 5] = [
            ("3.54M (d_h=32, H=8, L=4) + AdamW  ", 256, 8, 4, 704, false),
            ("3.54M (d_h=32, H=8, L=4) + NorMuon", 256, 8, 4, 704, true),
            ("3.54M (d_h=64, H=4, L=4) + AdamW  ", 256, 4, 4, 768, false),
            ("3.54M (d_h=64, H=4, L=4) + NorMuon", 256, 4, 4, 768, true),
            ("10.82M(d_h=64, H=6, L=6) + AdamW  ", 384, 6, 6, 1024, false),
        ];

        for &(clabel, dim, heads, layers, base_ffn, use_normuon) in &diag_cells {
            let (mut r1, mut r8, mut v1, mut v8) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut frz20_1x, mut frz20_8x, mut frz16_8x) = (Vec::new(), Vec::new(), Vec::new());
            let (mut spec_acc, mut spec_cnt) = ([0.0f64; 17], 0usize);
            let n_st = 800usize;

            for &mode in &[Rev2Mode::StandardRope, Rev2Mode::VoRopeFixed] {
                for &sd in &seeds {
                    let mut rng_s = Rng::new(20261214 + sd * 313);
                    backend::clear_pool();
                    let mut model = Rev2Model::new_iso(
                        mode,
                        256,
                        256,
                        dim,
                        heads,
                        layers,
                        base_ffn,
                        2000.0,
                        20260000 + sd,
                    );
                    for st in 1..=n_st {
                        let frac = (st - 1) as f32 / n_st as f32;
                        let (tx, ty) = sample_utf8_batch(&train_corpora, 32, 256, &mut rng_s);
                        if use_normuon {
                            let cur_lr = if frac < 0.08 {
                                4.5e-4 * (frac / 0.08).max(0.1)
                            } else {
                                let p = (frac - 0.08) / 0.92;
                                4.5e-4
                                    * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                            };
                            let _ = model.train_step_spectral(
                                &tx, &ty, 32, 256, cur_lr, 0.05, false, false, 1.0,
                            );
                        } else {
                            let base_adam = if layers == 6 { 1.2e-3 } else { 2.0e-3 };
                            let cur_lr = if frac < 0.08 {
                                base_adam * (frac / 0.08).max(0.05)
                            } else {
                                let p = (frac - 0.08) / 0.92;
                                base_adam
                                    * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                            };
                            let _ = model.train_step_adamw(&tx, &ty, 32, 256, cur_lr, 0.01);
                        }
                    }
                    backend::sync();
                    let b1 = eval_all3(&model, 256, 16);
                    let b8 = eval_all3(&model, 2048, 4);
                    if mode == Rev2Mode::StandardRope {
                        r1.push(b1);
                        r8.push(b8);
                    } else {
                        v1.push(b1);
                        v8.push(b8);
                        if layers == 6 && !use_normuon {
                            let (vf, vs, vsr, vpr, of, os, osr, opr, bv, bo, bov, _) =
                                model.inspect_wv_wo_spectrum();
                            let vals = [
                                vf, vs, vsr, vpr, of, os, osr, opr, bv[0], bv[1], bv[2], bo[0],
                                bo[1], bo[2], bov[0], bov[1], bov[2],
                            ];
                            for k in 0..17 {
                                spec_acc[k] += vals[k];
                            }
                            spec_cnt += 1;
                            model.set_vo_slow_freeze(Some(20));
                            frz20_1x.push(eval_all3(&model, 256, 16));
                            frz20_8x.push(eval_all3(&model, 2048, 4));
                            model.set_vo_slow_freeze(Some(16));
                            frz16_8x.push(eval_all3(&model, 2048, 4));
                            model.set_vo_slow_freeze(None);
                        }
                    }
                }
            }
            let (r1m, _) = mean_std(&r1);
            let (r8m, r8s) = mean_std(&r8);
            let (v1m, _) = mean_std(&v1);
            let (v8m, v8s) = mean_std(&v8);
            println!(
                "  {} | RoPE 1x={:.4}, 8x={:.4}+-{:.4} | VO-RoPE 1x={:.4}, 8x={:.4}+-{:.4} | Delta(VO - RoPE)@8x = {:+.4} BPB",
                clabel, r1m, r8m, r8s, v1m, v8m, v8s, v8m - r8m
            );
            if spec_cnt > 0 {
                let c = spec_cnt as f64;
                let (f1m, f1s) = mean_std(&frz20_1x);
                let (f8m, f8s) = mean_std(&frz20_8x);
                let (f16m, f16s) = mean_std(&frz16_8x);
                println!(
                    "    [Suite R6-5 AdamW 10.82M Spectrum] W_V: ||W||_F={:.2}, ||W||_2={:.3}, r_stable={:.1}/384, r_PR={:.1}/384, Bands(Fast/Mid/Slow)={:.1}%/{:.1}%/{:.1}% | W_O: ||W||_F={:.2}, ||W||_2={:.3}, r_stable={:.1}/384, r_PR={:.1}/384, Bands={:.1}%/{:.1}%/{:.1}% | W_O*W_V Coupling Bands={:.1}%/{:.1}%/{:.1}%",
                    spec_acc[0]/c, spec_acc[1]/c, spec_acc[2]/c, spec_acc[3]/c,
                    spec_acc[8]/c, spec_acc[9]/c, spec_acc[10]/c,
                    spec_acc[4]/c, spec_acc[5]/c, spec_acc[6]/c, spec_acc[7]/c,
                    spec_acc[11]/c, spec_acc[12]/c, spec_acc[13]/c,
                    spec_acc[14]/c, spec_acc[15]/c, spec_acc[16]/c,
                );
                println!(
                    "    [Suite R6-5 Slow-Plane V->O Freeze (AdamW)]   Freeze k>=20: @256={:.4}+-{:.4} (vs {:.4}), @2048={:.4}+-{:.4} (vs unscaled {:.4}) | Freeze k>=16: @2048={:.4}+-{:.4}",
                    f1m, f1s, v1m, f8m, f8s, v8m, f16m, f16s
                );
            }
        }

        // Unified-Corpus 10.82M RC-Muon Packed (100 updates, 400 tiles) & Dynamic Multi-Rate (300 updates, 700 tiles)
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let base_lr = 4.5e-4f32;
        let wd = 0.05f32;
        for &(reg_tag, total_tiles, sched) in &[
            (
                "10.82M 4-Tile Packed (100 upd, 3.28 MB)",
                400usize,
                &[4usize][..],
            ),
            (
                "10.82M Dynamic [1,2,1,2,4] (300 upd, 4.92 MB)",
                600usize,
                &[1usize, 2, 1, 2, 4][..],
            ),
        ] {
            let mut groups = Vec::new();
            let mut cur = 0usize;
            let mut gi = 0usize;
            while cur < total_tiles {
                let k = sched[gi % sched.len()].min(total_tiles - cur);
                groups.push((cur, k));
                cur += k;
                gi += 1;
            }
            let n_upd = groups.len();
            println!("  --- {} (actual updates = {}) ---", reg_tag, n_upd);
            for &(clabel, mode, do_yarn) in &[
                ("Standard RoPE   + RC-Muon", Rev2Mode::StandardRope, true),
                (
                    "Spin-VO-RoPE    + RC-Muon",
                    Rev2Mode::SpinVoRopeCoupled,
                    true,
                ),
                (
                    "Spin-Gauge RoPE + RC-Muon",
                    Rev2Mode::SpinGaugeCoupled,
                    false,
                ),
            ] {
                let (mut b1_v, mut b8_v, mut y8_v, mut wm_v) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for &sd in &seeds {
                    let mut rng_st = Rng::new(20261214 + sd * 997);
                    let mut stream = Vec::with_capacity(total_tiles);
                    for _ in 0..total_tiles {
                        stream.push(sample_utf8_batch(
                            &train_corpora,
                            tile_batch,
                            seq_len,
                            &mut rng_st,
                        ));
                    }
                    backend::clear_pool();
                    let mut model = Rev2Model::new_iso(
                        mode,
                        256,
                        256,
                        dim,
                        heads,
                        layers,
                        base_ffn,
                        2000.0,
                        20260000 + sd,
                    );
                    for (si, &(start, k)) in groups.iter().enumerate() {
                        let frac = si as f32 / n_upd as f32;
                        let cur_lr = if frac < 0.08 {
                            base_lr * (frac / 0.08).max(0.1)
                        } else {
                            let p = (frac - 0.08) / 0.92;
                            base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                        };
                        let mut bx = Vec::with_capacity(k * tile_batch * seq_len);
                        let mut by = Vec::with_capacity(k * tile_batch * seq_len);
                        for ti in start..(start + k) {
                            bx.extend_from_slice(&stream[ti].0);
                            by.extend_from_slice(&stream[ti].1);
                        }
                        let _ = model.train_step_spectral(
                            &bx,
                            &by,
                            k * tile_batch,
                            seq_len,
                            cur_lr,
                            wd,
                            true,
                            mode.is_spin_family(),
                            k as f32,
                        );
                    }
                    backend::sync();
                    b1_v.push(eval_all3(&model, 256, 16));
                    b8_v.push(eval_all3(&model, 2048, 4));
                    if do_yarn {
                        model.set_yarn_eval(Some((8.0, 256)));
                        y8_v.push(eval_all3(&model, 2048, 4));
                        model.set_yarn_eval(None);
                    }
                    wm_v.push(model.avg_w_omega_frob());
                }
                let (m1, s1) = mean_std(&b1_v);
                let (m8, s8) = mean_std(&b8_v);
                let (mw, _) = mean_std(&wm_v);
                let y_str = if do_yarn {
                    let (my, sy) = mean_std(&y8_v);
                    format!(" | +YaRN@2048={:.4}+-{:.4}", my, sy)
                } else {
                    String::new()
                };
                println!(
                    "  {} ({} upd) | @256={:.4}+-{:.4} | @2048={:.4}+-{:.4}{} | ||W_om||={:.3}",
                    clabel, n_upd, m1, s1, m8, s8, y_str, mw
                );
            }
        }
    }
    println!("[REV6_PART2_COMPLETE]");
}

pub fn run_r6_1c_path_s5_20seed() {
    let s5 = FinitePermGroup::s5();
    let (dim, heads, base_ffn) = (128usize, 2usize, 384usize);
    let (batch, seq_len) = (32usize, 64usize);
    let n_seeds = 20usize;
    let steps = 2400usize;

    println!("\n==========================================================================================");
    println!(
        "  SUITE R6-1C: 20-SEED INDEPENDENT 1L & 2L PaTH ATTENTION BASELINE ON S_5 (|S_5|=120)"
    );
    println!("  Matches exact 20 seeds [0..19] & 2,400 steps of Spin-VO / Spin-Gauge S_5 audit");
    println!("==========================================================================================");

    for &n_lay in &[1usize, 2usize] {
        let (mut id_v, mut d2_v, mut b4_v) = (
            Vec::with_capacity(n_seeds),
            Vec::with_capacity(n_seeds),
            Vec::with_capacity(n_seeds),
        );
        let mut pcount = 0usize;
        for si in 0..n_seeds {
            let sd = si as u64;
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                Rev2Mode::PathHouseholder,
                10,
                s5.order,
                dim,
                heads,
                n_lay,
                base_ffn,
                1000.0,
                800_000 + sd * 137,
            );
            pcount = model.param_count();
            let mut rng = Rng::new(950_000 + sd * 1009 + 17);
            for st in 1..=steps {
                let frac = (st - 1) as f32 / steps as f32;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = s5.sample_batch(batch, seq_len, 0.50, &mut rng);
                let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
            }
            backend::sync();
            id_v.push(s5.eval_acc(&model, 64, 0.50, 96_000 + sd));
            d2_v.push(s5.eval_acc(&model, 128, 0.50, 97_000 + sd));
            b4_v.push(s5.eval_acc(&model, 256, 0.85, 98_000 + sd));
        }
        let k95 = id_v.iter().filter(|&&v| v >= 95.0).count();
        let k80 = id_v.iter().filter(|&&v| v >= 80.0).count();
        let k95_d2 = d2_v.iter().filter(|&&v| v >= 95.0).count();
        let k80_d2 = d2_v.iter().filter(|&&v| v >= 80.0).count();
        let (id_min, id_q25, id_med, id_q75, id_max) = quantiles_sorted(&id_v);
        let (d2_min, d2_q25, d2_med, d2_q75, d2_max) = quantiles_sorted(&d2_v);
        let (_, b4_q25, b4_med, b4_q75, _) = quantiles_sorted(&b4_v);
        let (idm, ids) = mean_std(&id_v);
        let (d2m, d2s) = mean_std(&d2_v);
        let mut sorted_id = id_v.clone();
        sorted_id.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut sorted_d2 = d2_v.clone();
        sorted_d2.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let s_id: Vec<String> = sorted_id.iter().map(|v| format!("{:.1}", v)).collect();
        let s_d2: Vec<String> = sorted_d2.iter().map(|v| format!("{:.1}", v)).collect();
        println!(
            "  {}L PaTH Attention ({:.3}M, 2400st) | ID >=95%:{:2}/20 (>=80%:{:2}/20) | ID Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] (Mean {:5.1}+-{:4.1}%, min-max {:4.1}-{:5.1}%) | 2x-Deep >=95%:{:2}/20 (>=80%:{:2}/20) Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] (Mean {:5.1}+-{:4.1}%, min-max {:4.1}-{:5.1}%) | 4x-Boil Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%]",
            n_lay, pcount as f64 / 1e6, k95, k80, id_med, id_q25, id_q75, idm, ids, id_min, id_max,
            k95_d2, k80_d2, d2_med, d2_q25, d2_q75, d2m, d2s, d2_min, d2_max, b4_med, b4_q25, b4_q75
        );
        println!(
            "    -> Sorted 20-Seed PaTH S_5 ID Acc (%):      [{}]",
            s_id.join(", ")
        );
        println!(
            "    -> Sorted 20-Seed PaTH S_5 2x-Deep Acc (%): [{}]",
            s_d2.join(", ")
        );
    }
}

pub fn run_r6_2b_bossink_strong_prior() {
    let a5 = FinitePermGroup::a5();
    let (dim, heads, base_ffn) = (128usize, 2usize, 384usize);
    let (batch, seq_len) = (32usize, 64usize);
    let n_seeds = 20usize;
    println!("\n==========================================================================================");
    println!(
        "  SUITE R6-2B: STRONG BOS-SINK PRIOR (init_logit=16.0 > sqrt(d_h)=8.0, 20 SEEDS ON A_5)"
    );
    println!("==========================================================================================");
    for &(label, n_lay, mode, steps) in &[
        (
            "A_5 1L Spin-VO-RoPE + BosSink(init=16.0, 2400st)",
            1usize,
            Rev2Mode::SpinVoRopeCoupled,
            2400usize,
        ),
        (
            "A_5 2L Spin-VO-RoPE + BosSink(init=16.0, 2200st)",
            2usize,
            Rev2Mode::SpinVoRopeCoupled,
            2200usize,
        ),
    ] {
        let (mut id_v, mut d2_v, mut b4_v, mut bos_v) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for si in 0..n_seeds {
            let sd = si as u64;
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                mode,
                10,
                a5.order,
                dim,
                heads,
                n_lay,
                base_ffn,
                1000.0,
                800_000 + sd * 137,
            );
            model.enable_bos_sink(16.0);
            let mut rng = Rng::new(900_000 + sd * 1009 + 17);
            for st in 1..=steps {
                let frac = (st - 1) as f32 / steps as f32;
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
            id_v.push(a5.eval_acc(&model, 64, 0.50, 91_000 + sd));
            d2_v.push(a5.eval_acc(&model, 128, 0.50, 92_000 + sd));
            b4_v.push(a5.eval_acc(&model, 256, 0.85, 93_000 + sd));
            let mut rng_p = Rng::new(99_000 + sd);
            let (xp, _) = a5.sample_batch(16, 128, 0.50, &mut rng_p);
            let st0 = model.layer0_attn_telemetry(&xp, 16, 128);
            bos_v.push(st0[0].0.max(st0[1].0) * 100.0);
        }
        let k95 = id_v.iter().filter(|&&v| v >= 95.0).count();
        let (id_min, id_q25, id_med, id_q75, id_max) = quantiles_sorted(&id_v);
        let (_, d2_q25, d2_med, d2_q75, _) = quantiles_sorted(&d2_v);
        let (_, b4_q25, b4_med, b4_q75, _) = quantiles_sorted(&b4_v);
        let (bm, bs) = mean_std(&bos_v);
        let mut sorted = id_v.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let s_str: Vec<String> = sorted.iter().map(|v| format!("{:.1}", v)).collect();
        println!(
            "  {} | >=95%:{:2}/20 | ID Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] (min-max {:4.1}-{:5.1}%) | 2x-Deep Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] | 4x-Boil Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] | L0-BOS: {:5.1}+-{:4.1}%",
            label, k95, id_med, id_q25, id_q75, id_min, id_max, d2_med, d2_q25, d2_q75, b4_med, b4_q25, b4_q75, bm, bs
        );
        println!("    -> Sorted 20-Seed ID Acc (%): [{}]", s_str.join(", "));
    }
}
