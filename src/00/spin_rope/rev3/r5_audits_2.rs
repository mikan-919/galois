#[allow(unused_imports)]
use super::*;

pub fn run_r5_3_yarn_and_isotime_audit() {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 24 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 24 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 24 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
        println!("  [SKIP] Suite R5-3 requires EN/JA/Code corpora.");
        return;
    }
    let (ja_tr, ja_va) = ja_all.split_at(ja_all.len() - 256 * 1024);
    let (cd_tr, cd_va) = cd_all.split_at(cd_all.len() - 256 * 1024);
    let en_val_ref: &[u8] = if en_va.len() >= 128 * 1024 {
        &en_va
    } else {
        &en_tr[..256 * 1024]
    };
    let train_corpora: [&[u8]; 3] = [&en_tr, ja_tr, cd_tr];
    let seeds = [42u64, 43, 44];

    let eval_all3 = |m: &Rev2Model, len: usize, n_win: usize| -> f32 {
        (eval_rev2_bpb(m, en_val_ref, len, n_win)
            + eval_rev2_bpb(m, ja_va, len, n_win)
            + eval_rev2_bpb(m, cd_va, len, n_win))
            / 3.0
    };

    // Part A: 3.54M (1,000 st Iso-Step & 1,375 st Iso-Time) VO-RoPE + YaRN and Spin-VO-RoPE + YaRN
    println!("\n==========================================================================================");
    println!(
        "  SUITE R5-3A: 3.54M VO-RoPE + YaRN & SPIN-VO-RoPE + YaRN (3 SEEDS, UNIFIED EN+JA+Code)"
    );
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (256usize, 8usize, 4usize, 704usize);
        let (batch, seq_len) = (16usize, 256usize);
        for &(tag, mode, steps) in &[
            (
                "3.54M Iso-Step (1000st) VO-RoPE / RoVE ",
                Rev2Mode::VoRopeFixed,
                1000usize,
            ),
            (
                "3.54M Iso-Step (1000st) Spin-VO-RoPE   ",
                Rev2Mode::SpinVoRopeCoupled,
                1000usize,
            ),
            (
                "3.54M Iso-Time (1375st) VO-RoPE / RoVE ",
                Rev2Mode::VoRopeFixed,
                1375usize,
            ),
        ] {
            let mut id_v = Vec::new();
            let mut u2_v = Vec::new();
            let mut u4_v = Vec::new();
            let mut u8_v = Vec::new();
            let mut y2_v = Vec::new();
            let mut y4_v = Vec::new();
            let mut y8_v = Vec::new();
            let mut y8_qk_v = Vec::new();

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
                }
                backend::sync();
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
            let (mu8, su8) = mean_std(&u8_v);
            let (my2, sy2) = mean_std(&y2_v);
            let (my4, sy4) = mean_std(&y4_v);
            let (my8, sy8) = mean_std(&y8_v);
            let qk_note = if mode == Rev2Mode::VoRopeFixed {
                let (mq, sq) = mean_std(&y8_qk_v);
                format!(" (QK-only YaRN@2048: {:.4}+-{:.4})", mq, sq)
            } else {
                String::new()
            };
            println!(
                "  {} | @256: {:.4}+-{:.4} | Unscaled@2048: {:.4}+-{:.4} | +YaRN @512: {:.4}+-{:.4} | @1024: {:.4}+-{:.4} | @2048: {:.4}+-{:.4}{}",
                tag, mid, sid, mu8, su8, my2, sy2, my4, sy4, my8, sy8, qk_note
            );
        }
    }

    // Part B: 10.82M Idle-GPU Iso-Step (800 st) + YaRN + True Idle-GPU Equal Wall-Clock Arena
    println!("\n==========================================================================================");
    println!(
        "  SUITE R5-3B: 10.82M IDLE-GPU VO-RoPE+YaRN, SPIN-VO+YaRN & EQUAL WALL-CLOCK (3 SEEDS)"
    );
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let tile_bytes = tile_batch * seq_len;
        let base_lr = 4.5e-4f32;
        let wd = 0.05f32;

        let iso_cfgs: [(&str, Rev2Mode, bool); 3] = [
            (
                "10.82M Iso-Step (800st) Standard RoPE + NorMuon",
                Rev2Mode::StandardRope,
                false,
            ),
            (
                "10.82M Iso-Step (800st) VO-RoPE / RoVE + NorMuon",
                Rev2Mode::VoRopeFixed,
                false,
            ),
            (
                "10.82M Iso-Step (800st) Spin-VO-RoPE + NorMuon ",
                Rev2Mode::SpinVoRopeCoupled,
                true,
            ),
        ];

        let mut kbs_arr = [0.0f32; 3];
        let mut sec_arr = [0.0f32; 3];

        for (ci, &(label, mode, spec_conn)) in iso_cfgs.iter().enumerate() {
            let mut s_id = Vec::new();
            let mut s_u8 = Vec::new();
            let mut s_y8 = Vec::new();
            let mut s_y8_qk = Vec::new();
            let mut kbs_v = Vec::new();
            let mut secs_v = Vec::new();
            let mut norm_v = Vec::new();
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
                s_u8.push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(Some((8.0, 256)));
                s_y8.push(eval_all3(&model, 2048, 4));
                if mode == Rev2Mode::VoRopeFixed {
                    model.set_yarn_eval(Some((-8.0, 256)));
                    s_y8_qk.push(eval_all3(&model, 2048, 4));
                }
                model.set_yarn_eval(None);
                norm_v.push(model.avg_w_omega_frob());
            }
            let (mid, sid) = mean_std(&s_id);
            let (mu8, su8) = mean_std(&s_u8);
            let (my8, sy8) = mean_std(&s_y8);
            let (kbs, _) = mean_std(&kbs_v);
            let (sec, _) = mean_std(&secs_v);
            let (nf, _) = mean_std(&norm_v);
            kbs_arr[ci] = kbs;
            sec_arr[ci] = sec;
            let extra = if mode == Rev2Mode::VoRopeFixed {
                let (mq, sq) = mean_std(&s_y8_qk);
                format!(" | QK-YaRN@2048: {:.4}+-{:.4}", mq, sq)
            } else {
                format!(" | ||W_om||={:.3}", nf)
            };
            println!(
                "  {} | {:5.1} KB/s ({:4.1}s) | @256: {:.4}+-{:.4} | Unscaled@2048: {:.4}+-{:.4} | +YaRN@2048: {:.4}+-{:.4}{}",
                label, kbs, sec, mid, sid, mu8, su8, my8, sy8, extra
            );
        }

        let rope_iso_st = ((800.0 * (kbs_arr[0] / kbs_arr[2].max(1.0))).round() as usize).max(800);
        let vorope_iso_st =
            ((800.0 * (kbs_arr[1] / kbs_arr[2].max(1.0))).round() as usize).max(800);
        println!(
            "  --- [10.82M Idle Equal Wall-Clock Target = {:.1}s of 800st Spin-VO: RoPE -> {}st, VO-RoPE -> {}st] ---",
            sec_arr[2], rope_iso_st, vorope_iso_st
        );

        for &(label, mode, n_st) in &[
            (
                "10.82M Iso-Time Standard RoPE + NorMuon        ",
                Rev2Mode::StandardRope,
                rope_iso_st,
            ),
            (
                "10.82M Iso-Time VO-RoPE / RoVE + NorMuon       ",
                Rev2Mode::VoRopeFixed,
                vorope_iso_st,
            ),
        ] {
            let mut s_id = Vec::new();
            let mut s_u8 = Vec::new();
            let mut s_y8 = Vec::new();
            let mut secs_v = Vec::new();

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
                model.set_yarn_eval(None);
            }
            let (mid, sid) = mean_std(&s_id);
            let (mu8, su8) = mean_std(&s_u8);
            let (my8, sy8) = mean_std(&s_y8);
            let (sec, _) = mean_std(&secs_v);
            println!(
                "  {} | {:4} st ({:4.1}s) | @256: {:.4}+-{:.4} | Unscaled@2048: {:.4}+-{:.4} | +YaRN@2048: {:.4}+-{:.4}",
                label, n_st, sec, mid, sid, mu8, su8, my8, sy8
            );
        }
    }
}

pub fn run_r5_4_vorope_scale_optimizer_diagnosis() {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 24 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 24 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 24 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
        return;
    }
    let (ja_tr, ja_va) = ja_all.split_at(ja_all.len() - 256 * 1024);
    let (cd_tr, cd_va) = cd_all.split_at(cd_all.len() - 256 * 1024);
    let en_val_ref: &[u8] = if en_va.len() >= 128 * 1024 {
        &en_va
    } else {
        &en_tr[..256 * 1024]
    };
    let train_corpora: [&[u8]; 3] = [&en_tr, ja_tr, cd_tr];
    let seeds = [42u64, 43, 44];

    let eval_all3 = |m: &Rev2Model, len: usize, n_win: usize| -> f32 {
        (eval_rev2_bpb(m, en_val_ref, len, n_win)
            + eval_rev2_bpb(m, ja_va, len, n_win)
            + eval_rev2_bpb(m, cd_va, len, n_win))
            / 3.0
    };

    println!("\n==========================================================================================");
    println!(
        "  SUITE R5-4: 2x2 DIAGNOSIS OF UNSCALED VO-RoPE 8x REVERSAL (OPTIMIZER vs HEAD-DIM/SCALE)"
    );
    println!(
        "  Tests Reviewer Point 4 across 3 Seeds [42, 43, 44] (800 steps, batch=32, T_train=256)"
    );
    println!("==========================================================================================");

    // Cross-over cells:
    //  (A) 3.54M (d=256, H=8, d_h=32, L=4) + NorMuon (800 st)
    //  (B) 3.54M-d64 (d=256, H=4, d_h=64, L=4) + AdamW vs NorMuon (800 st) -> isolates d_h=32 vs d_h=64!
    //  (C) 10.82M (d=384, H=6, d_h=64, L=6) + AdamW (800 st) -> isolates AdamW vs NorMuon at 10.82M!
    let diag_cells: [(&str, usize, usize, usize, usize, bool); 4] = [
        ("3.54M (d_h=32, L=4) + NorMuon", 256, 8, 4, 704, true),
        ("3.54M (d_h=64, L=4) + AdamW  ", 256, 4, 4, 704, false),
        ("3.54M (d_h=64, L=4) + NorMuon", 256, 4, 4, 704, true),
        ("10.82M(d_h=64, L=6) + AdamW  ", 384, 6, 6, 1024, false),
    ];

    for &(clabel, dim, heads, layers, base_ffn, use_normuon) in &diag_cells {
        let mut rope_1x = Vec::new();
        let mut rope_8x = Vec::new();
        let mut vo_1x = Vec::new();
        let mut vo_8x = Vec::new();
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
                            4.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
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
                            base_adam * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                        };
                        let _ = model.train_step_adamw(&tx, &ty, 32, 256, cur_lr, 0.01);
                    }
                }
                backend::sync();
                let b1 = eval_all3(&model, 256, 16);
                let b8 = eval_all3(&model, 2048, 4);
                if mode == Rev2Mode::StandardRope {
                    rope_1x.push(b1);
                    rope_8x.push(b8);
                } else {
                    vo_1x.push(b1);
                    vo_8x.push(b8);
                }
            }
        }
        let (r1m, _) = mean_std(&rope_1x);
        let (r8m, r8s) = mean_std(&rope_8x);
        let (v1m, _) = mean_std(&vo_1x);
        let (v8m, v8s) = mean_std(&vo_8x);
        println!(
            "  {} | RoPE 1x={:.4}, 8x={:.4}+-{:.4} | VO-RoPE 1x={:.4}, 8x={:.4}+-{:.4} | Delta(VO - RoPE)@8x = {:+.4} BPB",
            clabel, r1m, r8m, r8s, v1m, v8m, v8s, v8m - r8m
        );
    }
}

pub fn run_r5_sync_corpus_tables() {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 24 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 24 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 24 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
        return;
    }
    let (ja_tr, ja_va) = ja_all.split_at(ja_all.len() - 256 * 1024);
    let (cd_tr, cd_va) = cd_all.split_at(cd_all.len() - 256 * 1024);
    let en_val_ref: &[u8] = if en_va.len() >= 128 * 1024 {
        &en_va
    } else {
        &en_tr[..256 * 1024]
    };
    let train_corpora: [&[u8]; 3] = [&en_tr, ja_tr, cd_tr];
    let seeds = [42u64, 43, 44];
    let eval_all3 = |m: &Rev2Model, len: usize, n_win: usize| -> f32 {
        (eval_rev2_bpb(m, en_val_ref, len, n_win)
            + eval_rev2_bpb(m, ja_va, len, n_win)
            + eval_rev2_bpb(m, cd_va, len, n_win))
            / 3.0
    };

    println!("\n==========================================================================================");
    println!("  SUITE R5-SYNC-3.54M: COMPLETE UNIFIED-CORPUS 3.54M TABLE 3 (3 SEEDS [42, 43, 44])");
    println!("==========================================================================================");
    let (dim, heads, layers, base_ffn) = (256usize, 8usize, 4usize, 704usize);
    let (batch, seq_len) = (16usize, 256usize);
    let mut rope_bps = 0.0f32;
    let mut spinvo_bps = 0.0f32;

    for &(tag, mode, steps, do_yarn) in &[
        (
            "Standard RoPE (1000st)          ",
            Rev2Mode::StandardRope,
            1000usize,
            true,
        ),
        (
            "VO-RoPE / RoVE (1000st)         ",
            Rev2Mode::VoRopeFixed,
            1000usize,
            true,
        ),
        (
            "ALiBi (1000st)                  ",
            Rev2Mode::Alibi,
            1000usize,
            false,
        ),
        (
            "NoPE (1000st)                   ",
            Rev2Mode::NoPe,
            1000usize,
            false,
        ),
        (
            "Proper-Time U(1) QK (1000st)    ",
            Rev2Mode::ProperTimeAbelianU1,
            1000usize,
            false,
        ),
        (
            "Proper-Time VO-RoPE (1000st)    ",
            Rev2Mode::ProperTimeVoRope,
            1000usize,
            false,
        ),
        (
            "Spin-NoPE SO(4) Only (1000st)   ",
            Rev2Mode::SpinNopeSo4,
            1000usize,
            false,
        ),
        (
            "Spin-RoPE QK-Only (1000st)      ",
            Rev2Mode::SpinRopeQkOnly,
            1000usize,
            false,
        ),
        (
            "Spin-VO-RoPE Coupled (1000st)   ",
            Rev2Mode::SpinVoRopeCoupled,
            1000usize,
            true,
        ),
        (
            "Spin-Gauge Coupled (1000st)     ",
            Rev2Mode::SpinGaugeCoupled,
            1000usize,
            false,
        ),
    ] {
        let mut s500_v = Vec::new();
        let mut id_v = Vec::new();
        let mut u2_v = Vec::new();
        let mut u4_v = Vec::new();
        let mut u8_v = Vec::new();
        let mut y2_v = Vec::new();
        let mut y4_v = Vec::new();
        let mut y8_v = Vec::new();
        let mut bps_v = Vec::new();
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
        if mode == Rev2Mode::SpinVoRopeCoupled {
            spinvo_bps = bps;
        }
        println!(
            "  {} | {:6.0} B/s ({:4.2}s) | s500={:.4}+-{:.4} | @256={:.4}+-{:.4} | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4}",
            tag, bps, sec, m500, s500, mid, sid, mu2, su2, mu4, su4, mu8, su8
        );
        if do_yarn {
            let (my2, sy2) = mean_std(&y2_v);
            let (my4, sy4) = mean_std(&y4_v);
            let (my8, sy8) = mean_std(&y8_v);
            println!(
                "    +Zero-Shot YaRN              | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4}",
                my2, sy2, my4, sy4, my8, sy8
            );
        }
    }

    let rope_iso_st = ((1000.0 * (rope_bps / spinvo_bps.max(1.0))).round() as usize).max(1000);
    {
        let mut id_v = Vec::new();
        let mut u2_v = Vec::new();
        let mut u4_v = Vec::new();
        let mut u8_v = Vec::new();
        let mut y2_v = Vec::new();
        let mut y4_v = Vec::new();
        let mut y8_v = Vec::new();
        let mut sec_v = Vec::new();
        for &sd in &seeds {
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                Rev2Mode::StandardRope,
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
            for st in 1..=rope_iso_st {
                let frac = (st - 1) as f32 / rope_iso_st as f32;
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
        println!(
            "  Iso-Time Standard RoPE ({}st, {:.2}s) | @256={:.4}+-{:.4} | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4} | +YaRN @512={:.4}+-{:.4}, @1024={:.4}+-{:.4}, @2048={:.4}+-{:.4}",
            rope_iso_st, sec, mid, sid, mu2, su2, mu4, su4, mu8, su8, my2, sy2, my4, sy4, my8, sy8
        );
    }

    println!("\n==========================================================================================");
    println!("  SUITE R5-SYNC-10.82M: SPIN-GAUGE COUPLED (800 ST) ON IDENTICAL CORPUS (3 SEEDS)");
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let tile_bytes = tile_batch * seq_len;
        let base_lr = 4.5e-4f32;
        let wd = 0.05f32;
        let n_st = 800usize;
        let mut s_id = Vec::new();
        let mut s_u8 = Vec::new();
        let mut kbs_v = Vec::new();
        let mut sec_v = Vec::new();
        let mut norm_v = Vec::new();
        for &sd in &seeds {
            let mut rng_s = Rng::new(20261214 + sd * 313);
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                Rev2Mode::SpinGaugeCoupled,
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
                let (tx, ty) = sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_s);
                let _ = model.train_step_spectral(
                    &tx, &ty, tile_batch, seq_len, cur_lr, wd, false, true, 1.0,
                );
            }
            backend::sync();
            let secs = t0.elapsed().as_secs_f64().max(1e-6);
            sec_v.push(secs as f32);
            kbs_v.push(((n_st * tile_bytes) as f64 / 1024.0 / secs) as f32);
            s_id.push(eval_all3(&model, 256, 16));
            s_u8.push(eval_all3(&model, 2048, 4));
            norm_v.push(model.avg_w_omega_frob());
        }
        let (mid, sid) = mean_std(&s_id);
        let (mu8, su8) = mean_std(&s_u8);
        let (kbs, _) = mean_std(&kbs_v);
        let (sec, _) = mean_std(&sec_v);
        let (nf, _) = mean_std(&norm_v);
        println!(
            "  10.82M Iso-Step (800st) Spin-Gauge Coupled + NorMuon | {:5.1} KB/s ({:4.1}s) | @256: {:.4}+-{:.4} | Unscaled@2048: {:.4}+-{:.4} | ||W_om||={:.3}",
            kbs, sec, mid, sid, mu8, su8, nf
        );
    }
}
