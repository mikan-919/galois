#[allow(unused_imports)]
use super::*;

pub fn run_r7_audit() {
    println!("\n==========================================================================================");
    println!("  SUITE R7-1: A_5 SADDLE-POINT CAUSAL AUDIT (grad ||dW_om||_F, PERTURBATION, W_omega TRANSPLANT)");
    println!(
        "  Model: 1L Spin-VO-RoPE + BosSink(init=16.0 > sqrt(d_h)=8.0), T=64, 2400st + 1200st"
    );
    println!("==========================================================================================");
    {
        let a5 = FinitePermGroup::a5();
        let (dim, heads, base_ffn) = (128usize, 2usize, 384usize);
        let (batch, seq_len) = (32usize, 64usize);
        let steps_p1 = 2400usize;
        let steps_p2 = 1200usize;

        let train_1l_a5 = |sd: u64,
                           n_steps: usize,
                           log_grads: bool|
         -> (Rev2Model, f32, Vec<(usize, f32, f32)>) {
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                Rev2Mode::SpinVoRopeCoupled,
                10,
                a5.order,
                dim,
                heads,
                1,
                base_ffn,
                1000.0,
                800_000 + sd * 137,
            );
            model.enable_bos_sink(16.0);
            let mut rng = Rng::new(900_000 + sd * 1009 + 17);
            let mut logs = Vec::new();
            for st in 1..=n_steps {
                let frac = (st - 1) as f32 / n_steps as f32;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = a5.sample_batch(batch, seq_len, 0.50, &mut rng);
                let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
                if log_grads && (st == 800 || st == 1600 || st == 2400) {
                    logs.push((st, model.avg_w_omega_frob(), model.avg_w_omega_grad_frob()));
                }
            }
            backend::sync();
            let acc = a5.eval_acc(&model, 64, 0.50, 91_000 + sd);
            (model, acc, logs)
        };

        let mut donor_w_omega: Option<Vec<Vec<f32>>> = None;
        let mut donor_sd = 0u64;
        let mut stalled_seeds: Vec<u64> = Vec::new();
        let mut converged_grads: Vec<(u64, f32, f32)> = Vec::new();

        for si in 0..12u64 {
            let (m, acc, logs) = train_1l_a5(si, steps_p1, true);
            let (_, wf, gf) = logs.last().copied().unwrap_or((2400, 0.0, 0.0));
            if acc >= 95.0 {
                converged_grads.push((si, wf, gf));
                if donor_w_omega.is_none() {
                    donor_w_omega = Some(m.export_w_omega());
                    donor_sd = si;
                }
            } else if acc < 50.0 && stalled_seeds.len() < 3 {
                stalled_seeds.push(si);
                println!(
                    "  [Stalled Seed {:2}] ID={:5.1}% | Trajectory (step, ||W_om||_F, ||dW_om||_F): {:?}",
                    si, acc, logs
                );
            }
            if donor_w_omega.is_some() && stalled_seeds.len() >= 3 {
                break;
            }
        }
        println!("  [Converged Seeds Sample] {:?}", converged_grads);

        if let Some(ref donor_w) = donor_w_omega {
            println!("  Donor W_omega from converged seed {} | Testing 3 interventions on stalled seeds {:?}:", donor_sd, stalled_seeds);
            for &sd in &stalled_seeds {
                let mut res_acc = Vec::new();
                for &(tag, mode_iv) in &[
                    ("Control (cont.)", 0usize),
                    ("Perturb N(0,0.1)", 1usize),
                    ("Transplant W_om", 2usize),
                ] {
                    let (mut model, acc0, _) = train_1l_a5(sd, steps_p1, false);
                    if mode_iv == 1 {
                        model.perturb_w_omega(0.10, 777_000 + sd);
                    } else if mode_iv == 2 {
                        model.import_w_omega(donor_w);
                    }
                    let mut rng2 = Rng::new(999_000 + sd * 1009 + 17);
                    for st in 1..=steps_p2 {
                        let frac = (st - 1) as f32 / steps_p2 as f32;
                        let lr = 2.0e-3
                            * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
                        let (x, y) = a5.sample_batch(batch, seq_len, 0.50, &mut rng2);
                        let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
                    }
                    backend::sync();
                    let acc1 = a5.eval_acc(&model, 64, 0.50, 91_000 + sd);
                    res_acc.push(format!("{}: {:.1}%->{:.1}%", tag, acc0, acc1));
                }
                println!("    Seed {:2}: {}", sd, res_acc.join(" | "));
            }
        }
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
        let e = eval_rev2_bpb(model, &en_va, sl, nw);
        let j = eval_rev2_bpb(model, &ja_va, sl, nw);
        let c = eval_rev2_bpb(model, &cd_va, sl, nw);
        (e + j + c) / 3.0
    };
    let seeds = [42u64, 43, 44];

    println!("\n==========================================================================================");
    println!("  SUITE R7-2: 10.82M NorMuon CONTROLS (Proper-Time VO, Train-Freeze k>=20, Spin-Gauge+YaRN, Exact 42.4s Iso-Time)");
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let tile_bytes = tile_batch * seq_len;
        let base_lr = 4.5e-4f32;
        let wd = 0.05f32;

        // (label, mode, spec_conn, train_freeze_k, do_yarn, n_steps)
        let r7_2_cfgs: [(&str, Rev2Mode, bool, Option<usize>, bool, usize); 5] = [
            (
                "10.82M Proper-Time VO (w=0) + NorMuon    ",
                Rev2Mode::ProperTimeVoRope,
                false,
                None,
                true,
                800,
            ),
            (
                "10.82M VO-RoPE (TrainFreeze k>=20) + NM  ",
                Rev2Mode::VoRopeFixed,
                false,
                Some(20),
                true,
                800,
            ),
            (
                "10.82M Spin-Gauge Coupled + NorMuon      ",
                Rev2Mode::SpinGaugeCoupled,
                true,
                None,
                true,
                800,
            ),
            (
                "10.82M Iso-Time (42.4s) RoPE + NorMuon   ",
                Rev2Mode::StandardRope,
                false,
                None,
                true,
                1037,
            ),
            (
                "10.82M Iso-Time (42.4s) VO-RoPE + NorMuon",
                Rev2Mode::VoRopeFixed,
                false,
                None,
                true,
                902,
            ),
        ];

        for &(label, mode, spec_conn, tr_frz, do_yarn, n_st) in &r7_2_cfgs {
            let (mut s_id, mut s_u2, mut s_u4, mut s_u8) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut s_y8, mut s_qk8, mut kbs_v, mut secs_v) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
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
                if tr_frz.is_some() {
                    model.set_vo_slow_freeze(tr_frz);
                }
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
                    model.set_yarn_eval(Some((8.0, 256)));
                    s_y8.push(eval_all3(&model, 2048, 4));
                    if mode == Rev2Mode::VoRopeFixed {
                        model.set_yarn_eval(Some((-8.0, 256)));
                        s_qk8.push(eval_all3(&model, 2048, 4));
                    }
                    model.set_yarn_eval(None);
                }
            }
            let (mid, sid) = mean_std(&s_id);
            let (mu2, su2) = mean_std(&s_u2);
            let (mu4, su4) = mean_std(&s_u4);
            let (mu8, su8) = mean_std(&s_u8);
            let (my8, sy8) = mean_std(&s_y8);
            let (kbs, _) = mean_std(&kbs_v);
            let (sec, _) = mean_std(&secs_v);
            let qk_str = if mode == Rev2Mode::VoRopeFixed {
                let (mq8, sq8) = mean_std(&s_qk8);
                format!(" | QK-YaRN@2048={:.4}+-{:.4}", mq8, sq8)
            } else {
                String::new()
            };
            println!(
                "  {} ({}st, {:.1}s, {:.1} KB/s) | @256={:.4}+-{:.4} | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4} | +YaRN@2048={:.4}+-{:.4}{}",
                label, n_st, sec, kbs, mid, sid, mu2, su2, mu4, su4, mu8, su8, my8, sy8, qk_str
            );
        }
    }

    println!("\n==========================================================================================");
    println!("  SUITE R7-3: 10.82M AdamW (RoPE, VO-RoPE, Spin-VO-RoPE) + MIXED (W_O=AdamW, Rest=NorMuon)");
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let n_st = 800usize;

        for &(label, mode) in &[
            (
                "10.82M Standard RoPE + AdamW  (800st)",
                Rev2Mode::StandardRope,
            ),
            (
                "10.82M VO-RoPE / RoVE + AdamW (800st)",
                Rev2Mode::VoRopeFixed,
            ),
            (
                "10.82M Spin-VO-RoPE + AdamW   (800st)",
                Rev2Mode::SpinVoRopeCoupled,
            ),
        ] {
            let (mut s_id, mut s_u8, mut s_y8, mut s_qk8) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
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
                    let lr = if frac < 0.08 {
                        1.2e-3 * (frac / 0.08).max(0.05)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        1.2e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let (tx, ty) =
                        sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_s);
                    let _ = model.train_step_adamw(&tx, &ty, tile_batch, seq_len, lr, 0.01);
                }
                backend::sync();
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
            let (m1, s1) = mean_std(&s_id);
            let (m8, s8) = mean_std(&s_u8);
            let (my, sy) = mean_std(&s_y8);
            let qk_str = if mode == Rev2Mode::VoRopeFixed {
                let (mq, sq) = mean_std(&s_qk8);
                format!(" | QK-YaRN@2048={:.4}+-{:.4}", mq, sq)
            } else {
                String::new()
            };
            println!(
                "  {} | @256={:.4}+-{:.4} | @2048={:.4}+-{:.4} | +YaRN@2048={:.4}+-{:.4}{}",
                label, m1, s1, m8, s8, my, sy, qk_str
            );
        }

        // Mixed Optimizer: W_O updated via AdamW, all other 2D matrices via NorMuon
        let (mut m_id, mut m_u8, mut m_y8, mut m_qk8, mut frz_8x) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut spec_acc, mut spec_cnt) = ([0.0f64; 17], 0usize);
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
            for st in 1..=n_st {
                let frac = (st - 1) as f32 / n_st as f32;
                let lr = if frac < 0.08 {
                    4.5e-4 * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    4.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (tx, ty) = sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_s);
                let _ = model.train_step_spectral_ex(
                    &tx, &ty, tile_batch, seq_len, lr, 0.05, false, false, 1.0, true,
                );
            }
            backend::sync();
            m_id.push(eval_all3(&model, 256, 16));
            m_u8.push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(Some((8.0, 256)));
            m_y8.push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(Some((-8.0, 256)));
            m_qk8.push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(None);
            let (vf, vs, vsr, vpr, of, os, osr, opr, bv, bo, bov, _) =
                model.inspect_wv_wo_spectrum();
            let vals = [
                vf, vs, vsr, vpr, of, os, osr, opr, bv[0], bv[1], bv[2], bo[0], bo[1], bo[2],
                bov[0], bov[1], bov[2],
            ];
            for k in 0..17 {
                spec_acc[k] += vals[k];
            }
            spec_cnt += 1;
            model.set_vo_slow_freeze(Some(20));
            frz_8x.push(eval_all3(&model, 2048, 4));
            model.set_vo_slow_freeze(None);
        }
        let (m1, s1) = mean_std(&m_id);
        let (m8, s8) = mean_std(&m_u8);
        let (my, sy) = mean_std(&m_y8);
        let (mq, sq) = mean_std(&m_qk8);
        let (f8, sf8) = mean_std(&frz_8x);
        let c = spec_cnt as f64;
        println!(
            "  10.82M VO-RoPE (W_O=AdamW, Rest=NorMuon, 800st) | @256={:.4}+-{:.4} | @2048={:.4}+-{:.4} | +YaRN={:.4}+-{:.4} | QK-YaRN={:.4}+-{:.4} | Freeze(k>=20)@2048={:.4}+-{:.4}",
            m1, s1, m8, s8, my, sy, mq, sq, f8, sf8
        );
        println!(
            "    [Mixed Spectrum] W_V: r_stable={:.1}/384, r_PR={:.1}/384, Bands={:.1}%/{:.1}%/{:.1}% | W_O: r_stable={:.1}/384, r_PR={:.1}/384, Bands={:.1}%/{:.1}%/{:.1}%",
            spec_acc[2]/c, spec_acc[3]/c, spec_acc[8]/c, spec_acc[9]/c, spec_acc[10]/c,
            spec_acc[6]/c, spec_acc[7]/c, spec_acc[11]/c, spec_acc[12]/c, spec_acc[13]/c
        );
    }

    println!("\n==========================================================================================");
    println!("  SUITE R7-4: 3.54M Spin-Gauge + YaRN & 10.82M Dynamic RC-Muon 600-Update Check");
    println!("==========================================================================================");
    {
        // 3.54M Spin-Gauge + YaRN
        let (dim, heads, layers, base_ffn) = (256usize, 4usize, 4usize, 768usize);
        let (batch, seq_len, steps) = (16usize, 256usize, 1000usize);
        let (mut s_id, mut s_u8, mut s_y8) = (Vec::new(), Vec::new(), Vec::new());
        for &sd in &seeds {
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
            s_id.push(eval_all3(&model, 256, 16));
            s_u8.push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(Some((8.0, 256)));
            s_y8.push(eval_all3(&model, 2048, 4));
            model.set_yarn_eval(None);
        }
        let (m1, s1) = mean_std(&s_id);
        let (m8, s8) = mean_std(&s_u8);
        let (my, sy) = mean_std(&s_y8);
        println!("  3.54M Spin-Gauge + AdamW (1000st) | @256={:.4}+-{:.4} | @2048={:.4}+-{:.4} | +YaRN@2048={:.4}+-{:.4}", m1, s1, m8, s8, my, sy);

        // 10.82M Dynamic RC-Muon 600 updates (1200 tiles)
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let base_lr = 4.5e-4f32;
        let wd = 0.05f32;
        let sched = [1usize, 2, 1, 2, 4];
        let total_tiles = 1200usize;
        let mut groups = Vec::new();
        let (mut cur, mut gi) = (0usize, 0usize);
        while cur < total_tiles {
            let k = sched[gi % sched.len()].min(total_tiles - cur);
            groups.push((cur, k));
            cur += k;
            gi += 1;
        }
        let n_upd = groups.len();
        for &(clabel, mode) in &[
            (
                "10.82M Standard RoPE + Dynamic RC-Muon",
                Rev2Mode::StandardRope,
            ),
            (
                "10.82M Spin-VO-RoPE  + Dynamic RC-Muon",
                Rev2Mode::SpinVoRopeCoupled,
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
                model.set_yarn_eval(Some((8.0, 256)));
                y8_v.push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(None);
                wm_v.push(model.avg_w_omega_frob());
            }
            let (m1, s1) = mean_std(&b1_v);
            let (m8, s8) = mean_std(&b8_v);
            let (my, sy) = mean_std(&y8_v);
            let (mw, _) = mean_std(&wm_v);
            println!(
                "  {} ({} upd) | @256={:.4}+-{:.4} | @2048={:.4}+-{:.4} | +YaRN@2048={:.4}+-{:.4} | ||W_om||={:.3}",
                clabel, n_upd, m1, s1, m8, s8, my, sy, mw
            );
        }
    }
    println!("[REV7_COMPLETE]");
}

pub(crate) fn paired_stats(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let n = a.len().min(b.len());
    if n < 2 {
        return (0.0, 0.0, 0.0);
    }
    let diffs: Vec<f64> = (0..n).map(|i| (a[i] - b[i]) as f64).collect();
    let mean = diffs.iter().sum::<f64>() / n as f64;
    let var = diffs.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / (n - 1) as f64;
    let sd = var.sqrt();
    let t = if sd > 1e-12 {
        mean / (sd / (n as f64).sqrt())
    } else {
        0.0
    };
    (mean, sd, t)
}

pub(crate) fn fmt_vec(v: &[f32]) -> String {
    v.iter()
        .map(|x| format!("{:.4}", x))
        .collect::<Vec<_>>()
        .join(",")
}

pub fn run_r8_audit() {
    println!("==========================================================================================");
    println!("  SUITE R8-1: A_5 EXTENDED 7200-STEP CONVERGENCE CURVE, MULTI-BATCH GRAD NORM & 4x-BOIL (CONVERGED)");
    println!("  Model: 1L Spin-VO-RoPE + BosSink(init=16.0), T=64, 20 seeds [0..19], 7200 steps");
    println!("==========================================================================================");
    {
        let a5 = FinitePermGroup::a5();
        let (dim, heads, layers, base_ffn) = (128usize, 2usize, 1usize, 384usize);
        let (batch, seq_len, total_steps) = (32usize, 64usize, 7200usize);
        let checkpoints = [800usize, 1600, 2400, 3200, 4000, 4800, 5600, 6400, 7200];
        let mut conv_at = [0usize; 9];
        let mut final_id = Vec::with_capacity(20);
        let mut final_b4 = Vec::with_capacity(20);
        let mut stalled_g = Vec::new();
        let mut conv_g = Vec::new();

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
                    }
                    if st == total_steps {
                        let b4 = a5.eval_acc(&model, 256, 0.50, 99_000 + sd);
                        final_id.push(acc);
                        final_b4.push(b4);
                        // Compute 16-batch averaged gradient norm of w_omega (without stepping)
                        let n_mb = 16usize;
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
                        let mut mean_frob = 0.0f64;
                        if let Some(ag) = avg_g {
                            for la in &ag {
                                let sq: f64 = la
                                    .iter()
                                    .map(|&v| {
                                        let d = (v as f64) / (n_mb as f64);
                                        d * d
                                    })
                                    .sum();
                                mean_frob += sq.sqrt();
                            }
                            mean_frob /= ag.len().max(1) as f64;
                        }
                        if acc >= 95.0 {
                            conv_g.push(mean_frob);
                        } else {
                            stalled_g.push(mean_frob);
                        }
                        println!(
                            "  Seed {:2}: ID={:5.1}% | 4x-Boil={:5.1}% | avg16 ||dW_om||_F={:.4e}",
                            sd, acc, b4, mean_frob
                        );
                    }
                }
            }
        }
        print!("  [Convergence >=95% by step]");
        for (c, cnt) in checkpoints.iter().zip(conv_at.iter()) {
            print!(" s{}={}/20", c, cnt);
        }
        println!();
        let conv_b4: Vec<f32> = final_id
            .iter()
            .zip(final_b4.iter())
            .filter(|&(&id, _)| id >= 95.0)
            .map(|(_, &b)| b)
            .collect();
        let (cb4_m, cb4_s) = if !conv_b4.is_empty() {
            mean_std(&conv_b4)
        } else {
            (0.0, 0.0)
        };
        let st_avg = if !stalled_g.is_empty() {
            stalled_g.iter().sum::<f64>() / stalled_g.len() as f64
        } else {
            0.0
        };
        let cv_avg = if !conv_g.is_empty() {
            conv_g.iter().sum::<f64>() / conv_g.len() as f64
        } else {
            0.0
        };
        println!(
            "  [4x-Boil Converged Only (n={})] mean={:.2}% +- {:.2}%",
            conv_b4.len(),
            cb4_m,
            cb4_s
        );
        println!(
            "  [16-Batch Avg ||dW_om||_F] stalled(n={})={:.4e} | converged(n={})={:.4e}",
            stalled_g.len(),
            st_avg,
            conv_g.len(),
            cv_avg
        );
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
        "  SUITE R8-2: SNAPSHOT B COMPLETE 10.82M NorMuon TABLE (N=5 PAIRED SEEDS [42..46], 800st)"
    );
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let base_lr = 4.5e-4f32;
        let wd = 0.05f32;

        // (key, label, mode, spec_conn, tr_frz, abelian_i, wo_adamw, do_yarn)
        let cfgs: [(&str, &str, Rev2Mode, bool, Option<usize>, bool, bool, bool); 9] = [
            (
                "rope",
                "10.82M Std RoPE + NorMuon              ",
                Rev2Mode::StandardRope,
                false,
                None,
                false,
                false,
                true,
            ),
            (
                "vo",
                "10.82M VO-RoPE + NorMuon               ",
                Rev2Mode::VoRopeFixed,
                false,
                None,
                false,
                false,
                true,
            ),
            (
                "vo_tfrz",
                "10.82M VO-RoPE (TrainFreeze k>=20)+NM ",
                Rev2Mode::VoRopeFixed,
                false,
                Some(20),
                false,
                false,
                true,
            ),
            (
                "alibi",
                "10.82M ALiBi + NorMuon                 ",
                Rev2Mode::Alibi,
                false,
                None,
                false,
                false,
                false,
            ),
            (
                "pt_vo",
                "10.82M Proper-Time VO (w=0) + NorMuon  ",
                Rev2Mode::ProperTimeVoRope,
                false,
                None,
                false,
                false,
                false,
            ),
            (
                "sign_u1",
                "10.82M Signed-U(1) Spin-VO (i-only)+NM ",
                Rev2Mode::SpinVoRopeCoupled,
                true,
                None,
                true,
                false,
                true,
            ),
            (
                "spin_vo",
                "10.82M Spin-VO-RoPE + NorMuon          ",
                Rev2Mode::SpinVoRopeCoupled,
                true,
                None,
                false,
                false,
                true,
            ),
            (
                "spin_gg",
                "10.82M Spin-Gauge Coupled + NorMuon    ",
                Rev2Mode::SpinGaugeCoupled,
                true,
                None,
                false,
                false,
                false,
            ),
            (
                "vo_mix",
                "10.82M VO-RoPE (W_O=AdamW,Rest=NM)     ",
                Rev2Mode::VoRopeFixed,
                false,
                None,
                false,
                true,
                true,
            ),
        ];

        let mut store_y8: std::collections::BTreeMap<&str, Vec<f32>> =
            std::collections::BTreeMap::new();
        let mut store_qk8: std::collections::BTreeMap<&str, Vec<f32>> =
            std::collections::BTreeMap::new();
        let mut store_u8: std::collections::BTreeMap<&str, Vec<f32>> =
            std::collections::BTreeMap::new();

        for &(key, label, mode, spec_conn, tr_frz, ab_i, wo_aw, do_yarn) in &cfgs {
            let (mut s_id, mut s_u2, mut s_u4, mut s_u8) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut s_y8, mut s_qk8, mut s_f8, mut s_f1) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut spec_acc, mut spec_cnt) = ([0.0f64; 17], 0usize);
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
                if tr_frz.is_some() {
                    model.set_vo_slow_freeze(tr_frz);
                }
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
                        &tx, &ty, tile_batch, seq_len, cur_lr, wd, false, spec_conn, 1.0, wo_aw,
                    );
                    if ab_i {
                        model.mask_w_omega_abelian_i();
                    }
                }
                backend::sync();
                s_id.push(eval_all3(&model, 256, 16));
                s_u2.push(eval_all3(&model, 512, 8));
                s_u4.push(eval_all3(&model, 1024, 6));
                s_u8.push(eval_all3(&model, 2048, 4));
                if do_yarn {
                    model.set_yarn_eval(Some((8.0, 256)));
                    s_y8.push(eval_all3(&model, 2048, 4));
                    if mode == Rev2Mode::VoRopeFixed {
                        model.set_yarn_eval(Some((-8.0, 256)));
                        s_qk8.push(eval_all3(&model, 2048, 4));
                    }
                    model.set_yarn_eval(None);
                }
                if key == "vo" || key == "vo_mix" {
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
                    model.set_vo_slow_freeze(Some(20));
                    s_f1.push(eval_all3(&model, 256, 16));
                    s_f8.push(eval_all3(&model, 2048, 4));
                    model.set_vo_slow_freeze(None);
                }
            }
            let (m1, sd1) = mean_std(&s_id);
            let (m2, sd2) = mean_std(&s_u2);
            let (m4, sd4) = mean_std(&s_u4);
            let (m8, sd8) = mean_std(&s_u8);
            let extra = if do_yarn {
                let (my, sy) = mean_std(&s_y8);
                let qk = if mode == Rev2Mode::VoRopeFixed {
                    let (mq, sq) = mean_std(&s_qk8);
                    store_qk8.insert(key, s_qk8.clone());
                    format!(" | QK-YaRN={:.4}+-{:.4} [{}]", mq, sq, fmt_vec(&s_qk8))
                } else {
                    String::new()
                };
                store_y8.insert(key, s_y8.clone());
                format!(" | +YaRN={:.4}+-{:.4} [{}]{}", my, sy, fmt_vec(&s_y8), qk)
            } else {
                String::new()
            };
            store_u8.insert(key, s_u8.clone());
            println!("  {} | @256={:.4}+-{:.4} | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4} [{}]{}",
                label, m1, sd1, m2, sd2, m4, sd4, m8, sd8, fmt_vec(&s_u8), extra);
            if spec_cnt > 0 {
                let c = spec_cnt as f64;
                let (mf1, _) = mean_std(&s_f1);
                let (mf8, sf8) = mean_std(&s_f8);
                println!("    [Spectrum+InfFrz20] W_V r_st={:.1} ({:.1}%/{:.1}%/{:.1}%) | W_O r_st={:.1} ({:.1}%/{:.1}%/{:.1}%) | Frz20@256={:.4} @2048={:.4}+-{:.4}",
                    spec_acc[2]/c, spec_acc[8]/c, spec_acc[9]/c, spec_acc[10]/c,
                    spec_acc[6]/c, spec_acc[11]/c, spec_acc[12]/c, spec_acc[13]/c, mf1, mf8, sf8);
            }
        }
        // Paired t-stats (df=4)
        let svo = &store_y8["spin_vo"];
        for (lbl, other) in [
            ("Spin-VO+YaRN vs RoPE+YaRN", &store_y8["rope"]),
            ("Spin-VO+YaRN vs VO-RoPE QK-YaRN", &store_qk8["vo"]),
            ("Spin-VO+YaRN vs TrainFreeze QK-YaRN", &store_qk8["vo_tfrz"]),
            ("Spin-VO+YaRN vs Signed-U(1)+YaRN", &store_y8["sign_u1"]),
            ("Spin-VO@2048 vs Spin-Gauge@2048", &store_u8["spin_gg"]),
        ] {
            let (md, sd, t) = paired_stats(
                if lbl.contains("@2048") {
                    &store_u8["spin_vo"]
                } else {
                    svo
                },
                other,
            );
            println!(
                "  [Paired df=4] {}: mean_d={:+.4}, sd_d={:.4}, t={:+.3}",
                lbl, md, sd, t
            );
        }
    }

    println!("\n==========================================================================================");
    println!(
        "  SUITE R8-3: SNAPSHOT B 10.82M AdamW (N=5 PAIRED) + Dynamic RC-Muon 600-upd (N=5 PAIRED)"
    );
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
        let (tile_batch, seq_len) = (32usize, 256usize);
        let mut aw_u8: std::collections::BTreeMap<&str, Vec<f32>> =
            std::collections::BTreeMap::new();
        let mut aw_y8: std::collections::BTreeMap<&str, Vec<f32>> =
            std::collections::BTreeMap::new();
        let mut aw_qk8: std::collections::BTreeMap<&str, Vec<f32>> =
            std::collections::BTreeMap::new();
        for &(key, label, mode) in &[
            (
                "rope",
                "10.82M Std RoPE + AdamW (800st) ",
                Rev2Mode::StandardRope,
            ),
            (
                "vo",
                "10.82M VO-RoPE  + AdamW (800st) ",
                Rev2Mode::VoRopeFixed,
            ),
            (
                "spin_vo",
                "10.82M Spin-VO  + AdamW (800st) ",
                Rev2Mode::SpinVoRopeCoupled,
            ),
        ] {
            let (mut s_id, mut s_u8, mut s_y8, mut s_qk8) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut spec_acc, mut spec_cnt) = ([0.0f64; 17], 0usize);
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
                }
                backend::sync();
                s_id.push(eval_all3(&model, 256, 16));
                s_u8.push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(Some((8.0, 256)));
                s_y8.push(eval_all3(&model, 2048, 4));
                if mode == Rev2Mode::VoRopeFixed {
                    model.set_yarn_eval(Some((-8.0, 256)));
                    s_qk8.push(eval_all3(&model, 2048, 4));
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
                model.set_yarn_eval(None);
            }
            let (m1, s1) = mean_std(&s_id);
            let (m8, s8) = mean_std(&s_u8);
            let (my, sy) = mean_std(&s_y8);
            aw_u8.insert(key, s_u8.clone());
            aw_y8.insert(key, s_y8.clone());
            let qk = if mode == Rev2Mode::VoRopeFixed {
                let (mq, sq) = mean_std(&s_qk8);
                aw_qk8.insert(key, s_qk8.clone());
                format!(" | QK-YaRN={:.4}+-{:.4} [{}]", mq, sq, fmt_vec(&s_qk8))
            } else {
                String::new()
            };
            println!(
                "  {} | @256={:.4}+-{:.4} | @2048={:.4}+-{:.4} [{}] | +YaRN={:.4}+-{:.4} [{}]{}",
                label,
                m1,
                s1,
                m8,
                s8,
                fmt_vec(&s_u8),
                my,
                sy,
                fmt_vec(&s_y8),
                qk
            );
            if spec_cnt > 0 {
                let c = spec_cnt as f64;
                println!("    [AdamW Spectrum] W_V r_st={:.1} ({:.1}%/{:.1}%/{:.1}%) | W_O r_st={:.1} ({:.1}%/{:.1}%/{:.1}%)",
                    spec_acc[2]/c, spec_acc[8]/c, spec_acc[9]/c, spec_acc[10]/c,
                    spec_acc[6]/c, spec_acc[11]/c, spec_acc[12]/c, spec_acc[13]/c);
            }
        }
        let (md1, sd1, t1) = paired_stats(&aw_y8["spin_vo"], &aw_y8["rope"]);
        let (md2, sd2, t2) = paired_stats(&aw_y8["spin_vo"], &aw_qk8["vo"]);
        let (md3, sd3, t3) = paired_stats(&aw_u8["spin_vo"], &aw_u8["vo"]);
        println!(
            "  [Paired df=4 AdamW] Spin-VO+YaRN vs RoPE+YaRN: d={:+.4}+-{:.4} t={:+.3}",
            md1, sd1, t1
        );
        println!(
            "  [Paired df=4 AdamW] Spin-VO+YaRN vs VO QK-YaRN: d={:+.4}+-{:.4} t={:+.3}",
            md2, sd2, t2
        );
        println!(
            "  [Paired df=4 AdamW] Spin-VO@2048 vs VO@2048:    d={:+.4}+-{:.4} t={:+.3}",
            md3, sd3, t3
        );

        // Dynamic RC-Muon 600 upd (1200 tiles) N=5 paired
        let sched = [1usize, 2, 1, 2, 4];
        let total_tiles = 1200usize;
        let mut groups = Vec::new();
        let (mut cur, mut gi) = (0usize, 0usize);
        while cur < total_tiles {
            let k = sched[gi % sched.len()].min(total_tiles - cur);
            groups.push((cur, k));
            cur += k;
            gi += 1;
        }
        let n_upd = groups.len();
        let mut rc_y8: std::collections::BTreeMap<&str, Vec<f32>> =
            std::collections::BTreeMap::new();
        for &(key, clabel, mode) in &[
            (
                "rope",
                "10.82M Std RoPE + Dyn RC-Muon (600u)",
                Rev2Mode::StandardRope,
            ),
            (
                "spin_vo",
                "10.82M Spin-VO  + Dyn RC-Muon (600u)",
                Rev2Mode::SpinVoRopeCoupled,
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
                        4.5e-4 * (frac / 0.08).max(0.1)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        4.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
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
                        0.05,
                        true,
                        mode.is_spin_family(),
                        k as f32,
                    );
                }
                backend::sync();
                b1_v.push(eval_all3(&model, 256, 16));
                b8_v.push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(Some((8.0, 256)));
                y8_v.push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(None);
                wm_v.push(model.avg_w_omega_frob());
            }
            let (m1, s1) = mean_std(&b1_v);
            let (m8, s8) = mean_std(&b8_v);
            let (my, sy) = mean_std(&y8_v);
            let (mw, _) = mean_std(&wm_v);
            rc_y8.insert(key, y8_v.clone());
            println!("  {} | @256={:.4}+-{:.4} | @2048={:.4}+-{:.4} | +YaRN={:.4}+-{:.4} [{}] | ||W_om||={:.3}",
                clabel, m1, s1, m8, s8, my, sy, fmt_vec(&y8_v), mw);
        }
        let (md, sd, t) = paired_stats(&rc_y8["spin_vo"], &rc_y8["rope"]);
        println!(
            "  [Paired df=4 RC-Muon] Spin-VO+YaRN vs RoPE+YaRN: d={:+.4}+-{:.4} t={:+.3}",
            md, sd, t
        );
    }

    println!("\n==========================================================================================");
    println!(
        "  SUITE R8-4: SNAPSHOT B COMPLETE 3.54M AdamW TABLE (N=5 PAIRED SEEDS [42..46], 1000st)"
    );
    println!("==========================================================================================");
    {
        let (dim, heads, layers, base_ffn) = (256usize, 4usize, 4usize, 768usize);
        let (batch, seq_len, steps) = (16usize, 256usize, 1000usize);
        for &(label, mode, ab_i, do_yarn) in &[
            (
                "3.54M Std RoPE + AdamW             ",
                Rev2Mode::StandardRope,
                false,
                true,
            ),
            (
                "3.54M VO-RoPE + AdamW              ",
                Rev2Mode::VoRopeFixed,
                false,
                true,
            ),
            (
                "3.54M ALiBi + AdamW                ",
                Rev2Mode::Alibi,
                false,
                false,
            ),
            (
                "3.54M Proper-Time VO (w=0) + AdamW ",
                Rev2Mode::ProperTimeVoRope,
                false,
                false,
            ),
            (
                "3.54M Signed-U(1) Spin-VO + AdamW  ",
                Rev2Mode::SpinVoRopeCoupled,
                true,
                true,
            ),
            (
                "3.54M Spin-VO-RoPE + AdamW         ",
                Rev2Mode::SpinVoRopeCoupled,
                false,
                true,
            ),
            (
                "3.54M Spin-Gauge Coupled + AdamW   ",
                Rev2Mode::SpinGaugeCoupled,
                false,
                false,
            ),
        ] {
            let (mut s_id, mut s_u2, mut s_u4, mut s_u8, mut s_y8, mut s_qk8) = (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            );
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
                s_id.push(eval_all3(&model, 256, 16));
                s_u2.push(eval_all3(&model, 512, 8));
                s_u4.push(eval_all3(&model, 1024, 6));
                s_u8.push(eval_all3(&model, 2048, 4));
                if do_yarn {
                    model.set_yarn_eval(Some((8.0, 256)));
                    s_y8.push(eval_all3(&model, 2048, 4));
                    if mode == Rev2Mode::VoRopeFixed {
                        model.set_yarn_eval(Some((-8.0, 256)));
                        s_qk8.push(eval_all3(&model, 2048, 4));
                    }
                    model.set_yarn_eval(None);
                }
            }
            let (m1, s1) = mean_std(&s_id);
            let (m2, s2) = mean_std(&s_u2);
            let (m4, s4) = mean_std(&s_u4);
            let (m8, s8) = mean_std(&s_u8);
            let extra = if do_yarn {
                let (my, sy) = mean_std(&s_y8);
                let qk = if mode == Rev2Mode::VoRopeFixed {
                    let (mq, sq) = mean_std(&s_qk8);
                    format!(" | QK-YaRN={:.4}+-{:.4}", mq, sq)
                } else {
                    String::new()
                };
                format!(" | +YaRN={:.4}+-{:.4}{}", my, sy, qk)
            } else {
                String::new()
            };
            println!("  {} | @256={:.4}+-{:.4} | @512={:.4}+-{:.4} | @1024={:.4}+-{:.4} | @2048={:.4}+-{:.4}{}",
                label, m1, s1, m2, s2, m4, s4, m8, s8, extra);
        }
    }
    println!("[REV8_COMPLETE]");
}
