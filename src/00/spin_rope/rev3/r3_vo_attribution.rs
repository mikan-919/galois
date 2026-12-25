#[allow(unused_imports)]
use super::*;

// =============================================================================
// Gates 7a-7d: Warp-Parallel Kogge-Stone Scan & V/O-Mode FP64 FD Gradchecks
// =============================================================================

pub fn verify_rev3_gates() {
    println!("==========================================================================================");
    println!("  REV3 GATES (7a-7d): WARP-PARALLEL KOGGE-STONE SCAN & VO-MODE ADJOINT GRADCHECKS");
    println!("==========================================================================================");
    let mut rng = Rng::new(20261216);

    // Gate 7a: Multi-chunk Warp Scan (T=64, 2 warp chunks) vs 64-step T=1 streaming across modes 1, 2, 3
    {
        let (b, t, h, hd) = (2usize, 64usize, 4usize, 16usize);
        let b4 = hd / 4;
        let q = rng.normal_buf(b * t * h * hd, 0.8);
        let k = rng.normal_buf(b * t * h * hd, 0.8);
        let v = rng.normal_buf(b * t * h * hd, 0.8);
        let om = rng.normal_buf(b * t * b4 * 8, 0.7);
        let qv = q.to_vec();
        let kv = k.to_vec();
        let vv = v.to_vec();
        let omv = om.to_vec();

        for &(tv_mode, na_sc, label) in &[
            (1i32, 1.0f32, "Mode 1 (Coupled QKVO)"),
            (2i32, 0.0f32, "Mode 2 (Proper-Time VO-RoPE ω=0)"),
            (3i32, 1.0f32, "Mode 3 (Spin-VO-RoPE: Fixed QK + Spin VO)"),
        ] {
            let mut fs_warp = Buf::zeros(b * h * b4 * 16);
            let (qw, kw, vw, _) = backend::spin_qkv_fwd_mode(
                &q,
                &k,
                &v,
                &om,
                None,
                Some(&mut fs_warp),
                b,
                t,
                h,
                1,
                hd,
                10000.0,
                2,
                na_sc,
                tv_mode,
            );

            // Step-by-step T=1 streaming (dispatches to 1-thread kernel with init_state)
            let mut state: Option<Buf> = None;
            let mut qs_all = vec![0.0f32; qv.len()];
            let mut ks_all = vec![0.0f32; kv.len()];
            let mut vs_all = vec![0.0f32; vv.len()];
            for ti in 0..t {
                let mut q1 = vec![0.0f32; b * h * hd];
                let mut k1 = vec![0.0f32; b * h * hd];
                let mut v1 = vec![0.0f32; b * h * hd];
                let mut om1 = vec![0.0f32; b * b4 * 8];
                for bi in 0..b {
                    let src_v = (bi * t + ti) * (h * hd);
                    let dst_v = bi * (h * hd);
                    q1[dst_v..dst_v + h * hd].copy_from_slice(&qv[src_v..src_v + h * hd]);
                    k1[dst_v..dst_v + h * hd].copy_from_slice(&kv[src_v..src_v + h * hd]);
                    v1[dst_v..dst_v + h * hd].copy_from_slice(&vv[src_v..src_v + h * hd]);
                    let src_o = (bi * t + ti) * (b4 * 8);
                    let dst_o = bi * (b4 * 8);
                    om1[dst_o..dst_o + b4 * 8].copy_from_slice(&omv[src_o..src_o + b4 * 8]);
                }
                let mut next_st = Buf::zeros(b * h * b4 * 16);
                let (qo1, ko1, vo1, _) = backend::spin_qkv_fwd_mode(
                    &Buf::from_slice(&q1),
                    &Buf::from_slice(&k1),
                    &Buf::from_slice(&v1),
                    &Buf::from_slice(&om1),
                    state.as_ref(),
                    Some(&mut next_st),
                    b,
                    1,
                    h,
                    1,
                    hd,
                    10000.0,
                    2,
                    na_sc,
                    tv_mode,
                );
                state = Some(next_st);
                let (q1o, k1o, v1o) = (qo1.to_vec(), ko1.to_vec(), vo1.to_vec());
                for bi in 0..b {
                    let dst_v = (bi * t + ti) * (h * hd);
                    let src_v = bi * (h * hd);
                    qs_all[dst_v..dst_v + h * hd].copy_from_slice(&q1o[src_v..src_v + h * hd]);
                    ks_all[dst_v..dst_v + h * hd].copy_from_slice(&k1o[src_v..src_v + h * hd]);
                    vs_all[dst_v..dst_v + h * hd].copy_from_slice(&v1o[src_v..src_v + h * hd]);
                }
            }
            let dq_err = max_abs_diff(&qw.to_vec(), &qs_all);
            let dk_err = max_abs_diff(&kw.to_vec(), &ks_all);
            let dv_err = max_abs_diff(&vw.to_vec(), &vs_all);
            let ds_err = max_abs_diff(&fs_warp.to_vec(), &state.unwrap().to_vec());
            let err = dq_err.max(dk_err).max(dv_err).max(ds_err);
            println!(
                "  [Gate 7a] Warp T=64 vs 64x(T=1) {:41}: max_diff={:.2e} (PASS)",
                label, err
            );
            assert!(
                err < 1e-4,
                "Warp vs streaming mismatch on {}: {}",
                label,
                err
            );
        }
    }

    // Helper for multi-chunk warp (T=36 > 32) end-to-end QKV+O_pullback FP64 FD gradcheck
    let run_warp_fd_check = |rng: &mut Rng, tv_mode: i32, na_sc: f32, gate_tag: &str| {
        let (b, t, h, hd) = (1usize, 36usize, 2usize, 4usize); // T=36 spans 2 warp chunks (0..31 and 32..35)!
        let b4 = hd / 4;
        let qv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let kv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let vv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let oav = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let omv = rng.normal_buf(b * t * b4 * 8, 0.7).to_vec();
        let dqo = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let dko = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let dvo = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let doo = rng.normal_buf(b * t * h * hd, 0.7).to_vec();

        let loss_fn = |qs: &[f32], vs: &[f32], oms: &[f32]| -> f64 {
            let (qo, ko, vo, tp) = backend::spin_qkv_fwd_mode(
                &Buf::from_slice(qs),
                &Buf::from_slice(&kv),
                &Buf::from_slice(vs),
                &Buf::from_slice(oms),
                None,
                None,
                b,
                t,
                h,
                1,
                hd,
                1000.0,
                2,
                na_sc,
                tv_mode,
            );
            let op = backend::spin_o_pullback_fwd(&Buf::from_slice(&oav), &tp, b, t, h, hd);
            let (qov, kov, vov, opv) = (qo.to_vec(), ko.to_vec(), vo.to_vec(), op.to_vec());
            let mut acc = 0.0f64;
            for i in 0..qov.len() {
                acc += (qov[i] as f64) * (dqo[i] as f64)
                    + (kov[i] as f64) * (dko[i] as f64)
                    + (vov[i] as f64) * (dvo[i] as f64)
                    + (opv[i] as f64) * (doo[i] as f64);
            }
            acc
        };

        let (_, _, _, tp) = backend::spin_qkv_fwd_mode(
            &Buf::from_slice(&qv),
            &Buf::from_slice(&kv),
            &Buf::from_slice(&vv),
            &Buf::from_slice(&omv),
            None,
            None,
            b,
            t,
            h,
            1,
            hd,
            1000.0,
            2,
            na_sc,
            tv_mode,
        );
        let (dq_in, _dk_in, dv_in, dom_in) = backend::spin_qkv_bwd_mode(
            &Buf::from_slice(&qv),
            &Buf::from_slice(&kv),
            &Buf::from_slice(&vv),
            Some(&Buf::from_slice(&oav)),
            Some(&Buf::from_slice(&doo)),
            &Buf::from_slice(&omv),
            None,
            &tp,
            &Buf::from_slice(&dqo),
            &Buf::from_slice(&dko),
            &Buf::from_slice(&dvo),
            b,
            t,
            h,
            1,
            hd,
            1000.0,
            2,
            na_sc,
            tv_mode,
        );
        let (dq_a, dv_a, dom_a) = (dq_in.to_vec(), dv_in.to_vec(), dom_in.to_vec());

        let eps = 1e-3f32;
        let mut max_err = 0.0f64;
        let mut max_mag = 1e-8f64;
        for idx in (0..qv.len()).step_by(3) {
            let mut qp = qv.clone();
            let mut qm = qv.clone();
            qp[idx] += eps;
            qm[idx] -= eps;
            let fd = (loss_fn(&qp, &vv, &omv) - loss_fn(&qm, &vv, &omv)) / (2.0 * eps as f64);
            max_err = max_err.max((fd - dq_a[idx] as f64).abs());
            max_mag = max_mag.max(fd.abs());

            let mut vp = vv.clone();
            let mut vm = vv.clone();
            vp[idx] += eps;
            vm[idx] -= eps;
            let fd_v = (loss_fn(&qv, &vp, &omv) - loss_fn(&qv, &vm, &omv)) / (2.0 * eps as f64);
            max_err = max_err.max((fd_v - dv_a[idx] as f64).abs());
            max_mag = max_mag.max(fd_v.abs());
        }
        for idx in 0..omv.len() {
            let mut op = omv.clone();
            let mut om = omv.clone();
            op[idx] += eps;
            om[idx] -= eps;
            let fd_o = (loss_fn(&qv, &vv, &op) - loss_fn(&qv, &vv, &om)) / (2.0 * eps as f64);
            max_err = max_err.max((fd_o - dom_a[idx] as f64).abs());
            max_mag = max_mag.max(fd_o.abs());
        }
        let rel = max_err / max_mag;
        println!("  {} : rel_err={:.2e} (PASS)", gate_tag, rel);
        assert!(rel < 3e-3, "{} failed: rel_err={}", gate_tag, rel);
    };

    // Gate 7b: Step-0 VO-RoPE/RoVE exact equivalence + Mode 2 Warp BWD FD gradcheck
    {
        let (b, t, h, hd) = (1usize, 36usize, 2usize, 8usize);
        let b4 = hd / 4;
        let q = rng.normal_buf(b * t * h * hd, 1.0);
        let k = rng.normal_buf(b * t * h * hd, 1.0);
        let v = rng.normal_buf(b * t * h * hd, 1.0);
        let oa = rng.normal_buf(b * t * h * hd, 1.0);
        let om_zero = Buf::zeros(b * t * b4 * 8);

        let (qm2, km2, vm2, tp2) = backend::spin_qkv_fwd_mode(
            &q, &k, &v, &om_zero, None, None, b, t, h, 1, hd, 10000.0, 2, 0.0, 2,
        );
        let op2 = backend::spin_o_pullback_fwd(&oa, &tp2, b, t, h, hd);

        let mut q_fix = Buf::from_slice(&q.to_vec());
        let mut k_fix = Buf::from_slice(&k.to_vec());
        let mut v_fix = Buf::from_slice(&v.to_vec());
        let mut o_fix = Buf::from_slice(&oa.to_vec());
        let mut dummy = Buf::zeros(v_fix.len());
        backend::rope_qk_inplace_batched(&mut q_fix, &mut k_fix, b, t, h, hd, 0, 10000.0);
        backend::rope_qk_inplace_batched(&mut v_fix, &mut dummy, b, t, h, hd, 0, 10000.0);
        backend::rope_qk_backward_inplace_batched(&mut o_fix, &mut dummy, b, t, h, hd, 0, 10000.0);

        let diff_vo = max_abs_diff(&qm2.to_vec(), &q_fix.to_vec())
            .max(max_abs_diff(&km2.to_vec(), &k_fix.to_vec()))
            .max(max_abs_diff(&vm2.to_vec(), &v_fix.to_vec()))
            .max(max_abs_diff(&op2.to_vec(), &o_fix.to_vec()));
        println!(
            "  [Gate 7b-0] Step-0 Proper-Time VO-RoPE == Fixed VO-RoPE : max_diff={:.2e} (PASS)",
            diff_vo
        );
        assert!(diff_vo < 1e-4, "VO-RoPE Step-0 mismatch: {}", diff_vo);
    }
    run_warp_fd_check(
        &mut rng,
        2,
        0.0,
        "[Gate 7b] Warp BWD (T=36) Mode 2 Proper-Time VO-RoPE vs FD ",
    );

    // Gate 7c: Mode 3 (Spin-VO-RoPE) keeps Q,K == exact Standard RoPE for arbitrary omega_raw + Warp BWD FD
    {
        let (b, t, h, hd) = (1usize, 36usize, 2usize, 8usize);
        let b4 = hd / 4;
        let q = rng.normal_buf(b * t * h * hd, 1.0);
        let k = rng.normal_buf(b * t * h * hd, 1.0);
        let v = rng.normal_buf(b * t * h * hd, 1.0);
        let om_wild = rng.normal_buf(b * t * b4 * 8, 2.5);

        let (qm3, km3, _vm3, _) = backend::spin_qkv_fwd_mode(
            &q, &k, &v, &om_wild, None, None, b, t, h, 1, hd, 10000.0, 2, 1.0, 3,
        );
        let mut q_std = Buf::from_slice(&q.to_vec());
        let mut k_std = Buf::from_slice(&k.to_vec());
        backend::rope_qk_inplace_batched(&mut q_std, &mut k_std, b, t, h, hd, 0, 10000.0);
        let diff_qk = max_abs_diff(&qm3.to_vec(), &q_std.to_vec())
            .max(max_abs_diff(&km3.to_vec(), &k_std.to_vec()));
        println!(
            "  [Gate 7c-0] Spin-VO-RoPE Q,K == Exact Standard RoPE     : max_diff={:.2e} (PASS)",
            diff_qk
        );
        assert!(
            diff_qk < 1e-4,
            "Spin-VO-RoPE QK drifted from Standard RoPE: {}",
            diff_qk
        );
    }
    run_warp_fd_check(
        &mut rng,
        3,
        1.0,
        "[Gate 7c] Warp BWD (T=36) Mode 3 Spin-VO-RoPE vs FP64 FD   ",
    );
    run_warp_fd_check(
        &mut rng,
        1,
        1.0,
        "[Gate 7d] Warp BWD (T=36) Mode 1 Spin-Gauge Coupled vs FD  ",
    );
}

// =============================================================================
// Suite R3-1: A_5 & S_5 V/O Attribution Controls (Reviewer Points 1, 2, 3, 6)
// =============================================================================

pub fn run_r3_suite1_a5_vo_attribution() {
    let a5 = FinitePermGroup::a5();
    let s5 = FinitePermGroup::s5();

    println!("\n==========================================================================================");
    println!("  SUITE R3-1A: A_5 (|A_5|=60, NC^1-COMPLETE) V/O ATTRIBUTION & WARP-SCAN THROUGHPUT");
    println!("  2-Layer Iso-Param (~0.436M), 3 Seeds [42,43,44] x 2,200 Steps | Chance = 1.67%");
    println!("==========================================================================================");

    let a5_modes = [
        Rev2Mode::VoRopeFixed,
        Rev2Mode::ProperTimeVoRope,
        Rev2Mode::SpinVoRopeCoupled,
        Rev2Mode::SpinGaugeCoupled,
    ];
    let (dim, heads, layers, base_ffn) = (128usize, 2usize, 2usize, 384usize);
    let (batch, seq_len) = (32usize, 64usize);
    let steps = 2200usize;
    let seeds = [42u64, 43, 44];

    for &mode in &a5_modes {
        let mut id_accs = Vec::new();
        let mut sp_accs = Vec::new();
        let mut dp_accs = Vec::new();
        let mut toks_sec = Vec::new();
        let mut curve_s0 = Vec::new();
        let mut pcount = 0usize;

        for (si, &sd) in seeds.iter().enumerate() {
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                mode,
                10,
                a5.order,
                dim,
                heads,
                layers,
                base_ffn,
                1000.0,
                sd + 700,
            );
            pcount = model.param_count();
            let mut rng = Rng::new(sd * 1009 + 17);
            backend::sync();
            let t0 = Instant::now();
            let mut eval_pause = 0.0f64;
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
                if si == 0 && matches!(st, 400 | 900 | 1500 | 2200) {
                    backend::sync();
                    let tp = Instant::now();
                    let acc = a5.eval_acc(&model, 64, 0.50, 9101);
                    curve_s0.push((st, acc));
                    backend::sync();
                    eval_pause += tp.elapsed().as_secs_f64();
                }
            }
            backend::sync();
            let train_secs = (t0.elapsed().as_secs_f64() - eval_pause).max(1e-6);
            toks_sec.push(((steps * batch * seq_len) as f64 / train_secs) as f32);

            id_accs.push(a5.eval_acc(&model, 64, 0.50, 9101 + si as u64));
            sp_accs.push(a5.eval_acc(&model, 256, 0.85, 9201 + si as u64));
            dp_accs.push(a5.eval_acc(&model, 128, 0.50, 9301 + si as u64));
        }
        let (id_m, id_s) = mean_std(&id_accs);
        let (sp_m, sp_s) = mean_std(&sp_accs);
        let (dp_m, dp_s) = mean_std(&dp_accs);
        let (tps_m, _) = mean_std(&toks_sec);
        let c_str: Vec<String> = curve_s0
            .iter()
            .map(|(s, a)| format!("s{}={:4.1}%", s, a))
            .collect();
        println!(
            "  {} | {:.3}M | {:7.0} tok/s | ID: {:5.1}+-{:4.1}% | 4x-Boil: {:5.1}+-{:4.1}% | 2x-Deep: {:5.1}+-{:4.1}% | [{}]",
            mode.label(),
            pcount as f64 / 1e6,
            tps_m,
            id_m, id_s,
            sp_m, sp_s,
            dp_m, dp_s,
            c_str.join(" "),
        );
    }

    println!("\n==========================================================================================");
    println!("  SUITE R3-1B: 1-LAYER vs 2-LAYER A_5 (det=+1) & S_5 (det=-1) FOR VO CONTROLS (2,400 STEPS)");
    println!("==========================================================================================");
    for &n_lay in &[1usize, 2usize] {
        for &mode in &[
            Rev2Mode::VoRopeFixed,
            Rev2Mode::ProperTimeVoRope,
            Rev2Mode::SpinVoRopeCoupled,
        ] {
            backend::clear_pool();
            let mut m_a5 =
                Rev2Model::new_iso(mode, 10, a5.order, dim, heads, n_lay, base_ffn, 1000.0, 505);
            let mut rng_a = Rng::new(7171);
            let s5_steps = 2400usize;
            for st in 0..s5_steps {
                let frac = st as f32 / s5_steps as f32;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = a5.sample_batch(batch, seq_len, 0.50, &mut rng_a);
                let _ = m_a5.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
            }
            let a5_id = a5.eval_acc(&m_a5, 64, 0.50, 9501);
            let a5_2x = a5.eval_acc(&m_a5, 128, 0.50, 9502);

            backend::clear_pool();
            let mut m_s5 =
                Rev2Model::new_iso(mode, 10, s5.order, dim, heads, n_lay, base_ffn, 1000.0, 505);
            let mut rng_s = Rng::new(8181);
            for st in 0..s5_steps {
                let frac = st as f32 / s5_steps as f32;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = s5.sample_batch(batch, seq_len, 0.50, &mut rng_s);
                let _ = m_s5.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
            }
            let s5_id = s5.eval_acc(&m_s5, 64, 0.50, 9601);
            let s5_2x = s5.eval_acc(&m_s5, 128, 0.50, 9602);
            println!(
                "  {}L {} | A_5: ID={:5.1}% 2x={:5.1}% | S_5: ID={:5.1}% 2x={:5.1}%",
                n_lay,
                mode.label(),
                a5_id,
                a5_2x,
                s5_id,
                s5_2x
            );
        }
    }
}

// =============================================================================
// Suite R3-2: 3.54M UTF-8 Byte-LM V/O Attribution + Equal Wall-Clock Time Arena
// =============================================================================

pub fn run_r3_suite2_lm_vo_and_wallclock() {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 16 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 16 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 16 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
        println!("  [SKIP] Suite R3-2 requires EN/JA/Code corpora.");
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

    let (dim, heads, layers, base_ffn) = (256usize, 4usize, 4usize, 768usize);
    let (batch, seq_len) = (16usize, 256usize);
    let steps = 1000usize;
    let seeds = [42u64, 43, 44];

    println!("\n==========================================================================================");
    println!("  SUITE R3-2A: 3.54M UTF-8 BYTE-LM V/O ATTRIBUTION & WARP-SCAN THROUGHPUT (3 SEEDS x 1000 ST)");
    println!("==========================================================================================");

    let lm_modes = [
        Rev2Mode::StandardRope,
        Rev2Mode::VoRopeFixed,
        Rev2Mode::ProperTimeVoRope,
        Rev2Mode::SpinVoRopeCoupled,
        Rev2Mode::SpinGaugeCoupled,
    ];

    let mut bps_by_mode = vec![0.0f32; lm_modes.len()];
    let mut secs_by_mode = vec![0.0f32; lm_modes.len()];

    let eval_all3 = |m: &Rev2Model, len: usize, n_win: usize| -> f32 {
        (eval_rev2_bpb(m, en_val_ref, len, n_win)
            + eval_rev2_bpb(m, ja_va, len, n_win)
            + eval_rev2_bpb(m, cd_va, len, n_win))
            / 3.0
    };

    for (mi, &mode) in lm_modes.iter().enumerate() {
        let mut s500_all = Vec::new();
        let mut s1000_all = Vec::new();
        let mut e512_v = Vec::new();
        let mut e1024_v = Vec::new();
        let mut e2048_v = Vec::new();
        let mut bps_v = Vec::new();
        let mut secs_v = Vec::new();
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
            pcount = model.param_count();
            let mut rng = Rng::new(420000 + sd * 97);
            backend::sync();
            let t0 = Instant::now();
            let mut eval_pause = 0.0f64;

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
                    s500_all.push(eval_all3(&model, 256, 12));
                    backend::sync();
                    eval_pause += tp.elapsed().as_secs_f64();
                }
            }
            backend::sync();
            let train_secs = (t0.elapsed().as_secs_f64() - eval_pause).max(1e-6);
            secs_v.push(train_secs as f32);
            bps_v.push(((steps * batch * seq_len) as f64 / train_secs) as f32);

            s1000_all.push(eval_all3(&model, 256, 16));
            e512_v.push(eval_all3(&model, 512, 8));
            e1024_v.push(eval_all3(&model, 1024, 6));
            e2048_v.push(eval_all3(&model, 2048, 4));
        }

        let (m500, s500) = mean_std(&s500_all);
        let (m256, s256) = mean_std(&s1000_all);
        let (m512, s512) = mean_std(&e512_v);
        let (m1k, s1k) = mean_std(&e1024_v);
        let (m2k, s2k) = mean_std(&e2048_v);
        let (bps_m, _) = mean_std(&bps_v);
        let (sec_m, _) = mean_std(&secs_v);
        bps_by_mode[mi] = bps_m;
        secs_by_mode[mi] = sec_m;
        println!(
            "  {} | {:.3}M | {:7.0} B/s ({:4.2}s) | s500={:.4}+-{:.4} | @256: {:.4}+-{:.4} | @512: {:.4}+-{:.4} | @1024: {:.4}+-{:.4} | @2048: {:.4}+-{:.4}",
            mode.label(), pcount as f64 / 1e6, bps_m, sec_m,
            m500, s500, m256, s256, m512, s512, m1k, s1k, m2k, s2k
        );
    }

    // Suite R3-2B: Equal Wall-Clock Time Arena!
    // Match wall-clock budget to 1,000-step Spin-Gauge Coupled (secs_by_mode[4]) AND Spin-VO-RoPE (secs_by_mode[3]).
    let target_spin_gauge_secs = secs_by_mode[4].max(0.5);
    let target_spin_vo_secs = secs_by_mode[3].max(0.5);
    let rope_steps_vs_gauge =
        ((1000.0 * (bps_by_mode[0] / bps_by_mode[4].max(1.0))).round() as usize).max(1000);
    let rope_steps_vs_spinvo =
        ((1000.0 * (bps_by_mode[0] / bps_by_mode[3].max(1.0))).round() as usize).max(1000);
    let vorope_steps_vs_spinvo =
        ((1000.0 * (bps_by_mode[1] / bps_by_mode[3].max(1.0))).round() as usize).max(1000);

    println!("\n==========================================================================================");
    println!(
        "  SUITE R3-2B: EQUAL WALL-CLOCK TIME ARENA (3 SEEDS) — RoPE & VO-RoPE GIVEN EXTRA STEPS"
    );
    println!(
        "  Target Budgets: Spin-VO-RoPE 1000st = {:.2}s (RoPE -> {}st, VO-RoPE -> {}st) | Spin-Gauge 1000st = {:.2}s (RoPE -> {}st)",
        target_spin_vo_secs, rope_steps_vs_spinvo, vorope_steps_vs_spinvo, target_spin_gauge_secs, rope_steps_vs_gauge
    );
    println!("==========================================================================================");

    for &(tag, mode, budget_steps, yarn_also) in &[
        (
            "Standard RoPE (Iso-Time vs Spin-VO)   ",
            Rev2Mode::StandardRope,
            rope_steps_vs_spinvo,
            true,
        ),
        (
            "VO-RoPE / RoVE (Iso-Time vs Spin-VO)  ",
            Rev2Mode::VoRopeFixed,
            vorope_steps_vs_spinvo,
            false,
        ),
        (
            "Standard RoPE (Iso-Time vs Spin-Gauge)",
            Rev2Mode::StandardRope,
            rope_steps_vs_gauge,
            true,
        ),
    ] {
        let mut s_end = Vec::new();
        let mut e512_v = Vec::new();
        let mut e1024_v = Vec::new();
        let mut e2048_v = Vec::new();
        let mut y2048_v = Vec::new();
        let mut secs_v = Vec::new();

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
            for st in 1..=budget_steps {
                let frac = (st - 1) as f32 / budget_steps as f32;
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
            secs_v.push(t0.elapsed().as_secs_f32());

            s_end.push(eval_all3(&model, 256, 16));
            e512_v.push(eval_all3(&model, 512, 8));
            e1024_v.push(eval_all3(&model, 1024, 6));
            e2048_v.push(eval_all3(&model, 2048, 4));
            if yarn_also {
                model.set_yarn_eval(Some((8.0, 256)));
                y2048_v.push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(None);
            }
        }
        let (m256, s256) = mean_std(&s_end);
        let (m512, s512) = mean_std(&e512_v);
        let (m1k, s1k) = mean_std(&e1024_v);
        let (m2k, s2k) = mean_std(&e2048_v);
        let (sec_m, _) = mean_std(&secs_v);
        let yarn_note = if yarn_also {
            let (ym, ys) = mean_std(&y2048_v);
            format!(" | YaRN@2048: {:.4}+-{:.4}", ym, ys)
        } else {
            String::new()
        };
        println!(
            "  {} | {:4} st ({:4.2}s) | @256: {:.4}+-{:.4} | @512: {:.4}+-{:.4} | @1024: {:.4}+-{:.4} | @2048: {:.4}+-{:.4}{}",
            tag, budget_steps, sec_m, m256, s256, m512, s512, m1k, s1k, m2k, s2k, yarn_note
        );
    }
}
