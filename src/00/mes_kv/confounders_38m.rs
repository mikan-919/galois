#[allow(unused_imports)]
use super::*;

// =============================================================================
// Confounder Check: Key-Shift Isolation Across FullCausal / SWA / GDN / MES-KV
// =============================================================================

pub(crate) fn run_lm_trial_with_ks(
    name: &'static str,
    attn: AttnKind,
    swa_prefix: usize,
    use_ks: bool,
    tau: f32,
    steps: usize,
    train_shard: &mut TokenShard,
    val_wins: &[(Vec<usize>, Vec<usize>)],
) -> LmResult {
    let dim = 256;
    let n_heads = 4;
    let n_layers = 6;
    let seq_len = 512;
    let swa_window = 64;
    let batch = 8;
    let lr = 3e-3;
    let cfg = make_cfg(256, dim, n_heads, n_layers, swa_window);
    let lut: Vec<usize> = (0..256).collect();
    let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
    tr.set_swa_prefix(swa_prefix);
    if attn == AttnKind::MesKv && swa_prefix < n_layers {
        tr.set_mes_ablation(256, tau, use_ks, None);
    } else if use_ks {
        tr.set_global_key_shift(true, 99);
    }
    let params_m = tr.num_params() as f64 / 1e6;

    let mut rng = Rng::new(2026);
    let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
    let t0 = Instant::now();
    let mut train_secs = 0.0f64;
    let mut val_mid = 0.0f32;
    let mid_step = steps / 2;

    for step in 0..steps {
        let mut b_x = Vec::with_capacity(batch * seq_len);
        let mut b_y = Vec::with_capacity(batch * seq_len);
        for _ in 0..batch {
            let off = rng.next_u64() % max_off.max(1);
            let (x, y) = train_shard.read_window(off, seq_len).expect("ks read");
            b_x.extend_from_slice(&x);
            b_y.extend_from_slice(&y);
        }
        let ts = Instant::now();
        tr.zero_grad();
        let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
        let cur_lr = cosine_lr(step, steps, lr, 50);
        tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
        backend::sync();
        train_secs += ts.elapsed().as_secs_f64();
        if step + 1 == mid_step {
            val_mid = eval_windows(&mut tr, val_wins);
        }
    }

    let val_final = eval_windows(&mut tr, val_wins);
    let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
    println!(
        "  {:<24} | {:5.2}M | {:7.0} tok/s | mid={:.4} | final={:.4} ({:.1}s)",
        name,
        params_m,
        tok_s,
        val_mid,
        val_final,
        t0.elapsed().as_secs_f64()
    );
    LmResult {
        name,
        params_m,
        tok_s,
        val_mid,
        val_final,
        val_wc: None,
    }
}

pub(crate) fn train_synth_with_ks(
    attn: AttnKind,
    use_ks: bool,
    n_kv: usize,
    seq_len: usize,
    steps: usize,
    batch: usize,
) -> FfnGridTrainer {
    let cfg = make_cfg(MQ_VOCAB, 256, 4, 4, 64);
    let lut: Vec<usize> = (0..MQ_VOCAB).collect();
    let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
    tr.set_swa_prefix(1);
    if attn == AttnKind::MesKv {
        tr.set_mes_ablation(256, 0.85, use_ks, None);
    } else if use_ks {
        tr.set_global_key_shift(true, 99);
    }
    let mut rng = BenchRng::new(1337 + n_kv as u64);
    let n_queries = 12usize.min(n_kv);
    for step in 0..steps {
        let mut b_toks = Vec::with_capacity(batch * seq_len);
        let mut b_tgts = Vec::with_capacity(batch * seq_len);
        let mut b_qpos = Vec::with_capacity(batch * n_queries);
        for b in 0..batch {
            let (toks, tgts, qpos) = gen_mqar_seq(seq_len, n_kv, n_queries, &mut rng);
            let base = b * seq_len;
            b_toks.extend_from_slice(&toks);
            b_tgts.extend_from_slice(&tgts);
            for p in qpos {
                b_qpos.push(base + p);
            }
        }
        tr.zero_grad();
        let _ = tr.forward_backward_masked(&b_toks, &b_tgts, &b_qpos, batch, seq_len);
        let lr = cosine_lr(step, steps, 4e-3, 50);
        tr.step_opt(lr, 0.01, 1.0, 1.0);
    }
    tr
}

pub fn run_keyshift_confounder_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!("KEY-SHIFT CONFOUNDER CHECK: Separating Key-Shift Gain vs MES-KV Slot Bank Gain");
    println!("  Part A: 2.15B English LM (d=256, H=4 [hd=64], 6L, seq=512, W=64, B=8, 1500 steps)");
    println!("  Part B: MQAR-64 (seq=512, 800 steps) + Zero-Shot Extrap (L=512, 2048, 4096)");
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 32, 512);

    println!("\n[Part A] 2.15B English LM (1500 steps, equal seeds):");
    let lm_specs: [(&str, AttnKind, usize, bool, f32); 8] = [
        ("FullCausal (no KS)", AttnKind::FullCausal, 0, false, 0.85),
        ("FullCausal (+ KS)", AttnKind::FullCausal, 0, true, 0.85),
        ("SWA-Only (no KS)", AttnKind::MesKv, 6, false, 0.85),
        ("SWA-Only (+ KS)", AttnKind::MesKv, 6, true, 0.85),
        ("Hybrid-GDN (no KS)", AttnKind::Gdn, 2, false, 0.85),
        ("Hybrid-GDN (+ KS)", AttnKind::Gdn, 2, true, 0.85),
        ("Hybrid-MES-KV (no KS)", AttnKind::MesKv, 2, false, 0.85),
        ("Hybrid-MES-KV (+ KS)", AttnKind::MesKv, 2, true, 0.85),
    ];
    let mut lm_res = Vec::new();
    for &(name, attn, swa_p, use_ks, tau) in &lm_specs {
        lm_res.push(run_lm_trial_with_ks(
            name,
            attn,
            swa_p,
            use_ks,
            tau,
            1500,
            &mut train_shard,
            &val_wins,
        ));
    }

    println!("\n--- Part A Summary (LM Val & Delta from Key-Shift) ---");
    for pair in 0..4 {
        let base = &lm_res[pair * 2];
        let ks = &lm_res[pair * 2 + 1];
        println!(
            "  {:<24} {:.4}  ->  {:<24} {:.4}  (KS delta: {:+.4})",
            base.name,
            base.val_final,
            ks.name,
            ks.val_final,
            ks.val_final - base.val_final
        );
    }

    println!("\n[Part B] MQAR-64 (train @ 512, 800 steps) + Zero-Shot Extrapolation (L=512, 2048, 4096):");
    let mq_specs: [(&str, AttnKind, bool); 6] = [
        ("FullCausal (no KS)", AttnKind::FullCausal, false),
        ("FullCausal (+ KS)", AttnKind::FullCausal, true),
        ("GDN (no KS)", AttnKind::Gdn, false),
        ("GDN (+ KS)", AttnKind::Gdn, true),
        ("MES-KV (no KS)", AttnKind::MesKv, false),
        ("MES-KV (+ KS)", AttnKind::MesKv, true),
    ];
    for &(name, attn, use_ks) in &mq_specs {
        let mut tr = train_synth_with_ks(attn, use_ks, 64, 512, 800, 16);
        let a512 = eval_mqar(&mut tr, 512, 64, 12, 32, 8801);
        let a2048 = eval_mqar(&mut tr, 2048, 64, 12, 16, 8802);
        let a4096 = eval_mqar(&mut tr, 4096, 64, 12, 8, 8803);
        println!(
            "  {:<22} | L=512: {:5.1}% | L=2048: {:5.1}% | L=4096: {:5.1}%",
            name, a512, a2048, a4096
        );
    }
}

// =============================================================================
// v29 Verification: Multi-Scale Recency Heads + Zero-Shot Cap Scaling + SMEM64
// =============================================================================

pub fn run_v29_check_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!(
        "MES-KV v29 VERIFICATION: Multi-Scale Recency + Zero-Shot Cap Scaling + SMEM64 Kernel"
    );
    println!("==========================================================================================");

    println!("\n[1] Multi-Overwrite State Tracking (16 keys x 6 overwrites, tau=0.85):");
    {
        let mut tr = train_synth_model(
            AttnKind::MesKv,
            256,
            0.85,
            true,
            None,
            true,
            16,
            512,
            800,
            16,
        );
        let a512 = eval_overwrite(&mut tr, 512, 16, 6, 12, 32, 9101);
        let a2048 = eval_overwrite(&mut tr, 2048, 16, 6, 12, 16, 9102);
        println!(
            "  MES-KV v29 (C=256) | Overwrite@512={:5.1}% | Zero-Shot Overwrite@2048={:5.1}%",
            a512, a2048
        );
    }

    println!("\n[2] MQAR-64 + 16x Zero-Shot Extrap + Zero-Shot Capacity Scaling (train C=256 -> eval C=512/1024 on N_kv=128):");
    {
        let mut tr = train_synth_model(
            AttnKind::MesKv,
            256,
            0.85,
            true,
            None,
            false,
            64,
            512,
            800,
            16,
        );
        let a512 = eval_mqar(&mut tr, 512, 64, 12, 32, 9201);
        let a2048 = eval_mqar(&mut tr, 2048, 64, 12, 16, 9202);
        let a8192 = eval_mqar(&mut tr, 8192, 64, 12, 8, 9203);
        println!(
            "  MQAR-64 Extrap (C=256) | L=512: {:5.1}% | L=2048: {:5.1}% | L=8192: {:5.1}%",
            a512, a2048, a8192
        );

        let c256_128 = eval_mqar(&mut tr, 1024, 128, 12, 24, 9204);
        tr.set_mes_ablation(512, 0.85, true, None);
        let c512_128 = eval_mqar(&mut tr, 1024, 128, 12, 24, 9204);
        tr.set_mes_ablation(1024, 0.85, true, None);
        let c1024_128 = eval_mqar(&mut tr, 1024, 128, 12, 24, 9204);
        println!(
            "  Zero-Shot MQAR-128 @ L=1024 | C=256: {:5.1}% | C=512: {:5.1}% | C=1024: {:5.1}%",
            c256_128, c512_128, c1024_128
        );
    }

    println!("\n[3] SMEM64 Kernel Prefill Speedup (38M, d=512, H=8 [hd=64], 12L, W=128, B=1):");
    {
        let cfg = make_cfg(256, 512, 8, 12, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, AttnKind::MesKv, FfnKind::Relu2);
        tr.set_swa_prefix(2);
        let mut line = String::from("  Hybrid-MES-KV-38M (SMEM64)");
        for &l in &[1024usize, 2048, 4096, 8192] {
            let x: Vec<usize> = (0..l).map(|i| (i * 31 + 7) % 256).collect();
            let y: Vec<usize> = (0..l).map(|i| (i * 31 + 8) % 256).collect();
            let _ = tr.eval_loss(&x, &y);
            backend::sync();
            let iters = if l >= 4096 { 3 } else { 5 };
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = tr.eval_loss(&x, &y);
            }
            backend::sync();
            let ms = (t0.elapsed().as_secs_f64() * 1000.0) / iters as f64;
            let tps = (l as f64) / (ms / 1000.0);
            line.push_str(&format!(" | L={:<4}: {:6.1}ms ({:7.0} t/s)", l, ms, tps));
        }
        println!("{}", line);
    }

    println!(
        "\n[4] 2.15B English LM Check (d=256, H=4 [hd=64], 6L, seq=512, W=64, B=8, 1500 steps):"
    );
    {
        let mut train_shard =
            TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
        let mut val_shard =
            TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
        let val_wins = load_fixed_windows(&mut val_shard, 32, 512);
        let _ = run_lm_trial_with_ks(
            "Hybrid-MES-KV v29",
            AttnKind::MesKv,
            2,
            true,
            0.85,
            1500,
            &mut train_shard,
            &val_wins,
        );
    }
}

// =============================================================================
// Delta-Overwrite + Split-Tau Verification (Multi-Overwrite + MQAR + LM)
// =============================================================================

pub fn run_delta_overwrite_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!("DELTA-OVERWRITE + SPLIT-TAU BENCHMARK (alpha_v = 1 - exp(-4*alpha))");
    println!(
        "  Testing Multi-Overwrite (16x6 @512/2048), MQAR-64 (@512/4096), and 2.15B English LM"
    );
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 32, 512);

    let variants: [(&str, f32); 4] = [
        ("Delta (tau=0.50)", 0.50),
        ("Delta (tau=0.65)", 0.65),
        ("Delta Split (0.85/0.50)", -0.50),
        ("Delta Split (0.85/0.55)", -0.55),
    ];

    let mut summary = Vec::new();
    for &(name, tau) in &variants {
        let mut tr_ov = train_synth_model(
            AttnKind::MesKv,
            256,
            tau,
            true,
            None,
            true,
            16,
            512,
            800,
            16,
        );
        let ov512 = eval_overwrite(&mut tr_ov, 512, 16, 6, 12, 32, 9301);
        let ov2048 = eval_overwrite(&mut tr_ov, 2048, 16, 6, 12, 16, 9302);

        let mut tr_mq = train_synth_model(
            AttnKind::MesKv,
            256,
            tau,
            true,
            None,
            false,
            64,
            512,
            800,
            16,
        );
        let mq512 = eval_mqar(&mut tr_mq, 512, 64, 12, 32, 9303);
        let mq4096 = eval_mqar(&mut tr_mq, 4096, 64, 12, 8, 9304);

        let lm = run_lm_trial_with_ks(
            name,
            AttnKind::MesKv,
            2,
            true,
            tau,
            1500,
            &mut train_shard,
            &val_wins,
        );
        println!(
            "    -> [{}] Overwrite@512={:5.1}% (@2048={:5.1}%) | MQAR-64@512={:5.1}% (@4096={:5.1}%) | LM={:.4}",
            name, ov512, ov2048, mq512, mq4096, lm.val_final
        );
        summary.push((name, ov512, ov2048, mq512, mq4096, lm.val_final, lm.tok_s));
    }

    println!("\n--- Delta-Overwrite Summary ---");
    println!("  Variant                 | Ov@512 | Ov@2K  | MQ@512 | MQ@4K  | LM Val | tok/s");
    for (name, o5, o2, m5, m4, lmv, tps) in &summary {
        println!(
            "  {:<23} | {:5.1}% | {:5.1}% | {:5.1}% | {:5.1}% | {:.4} | {:7.0}",
            name, o5, o2, m5, m4, lmv, tps
        );
    }
}

// =============================================================================
// Flagship 38M Showdown: FullCausal(+KS) vs SWA(+KS) vs GDN(+KS) vs MES-KV(+KS, SMEM64)
// =============================================================================

pub fn run_flagship_38m_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!("FLAGSHIP 38M SHOWDOWN (d=512, H=8 [hd=64], 12L, seq=1024, W=128, B=4, 1000 steps)");
    println!(
        "  Corpus: /home/nixos/.hyph/data/train.bin (2.15B bytes) | Equal Tokens + WC@45s & WC@90s"
    );
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 16, 1024);

    let specs: [(&str, AttnKind, usize, Option<usize>, bool, f32); 6] = [
        (
            "FullCausal-38M (no KS)",
            AttnKind::FullCausal,
            0,
            None,
            false,
            0.85,
        ),
        (
            "FullCausal-38M (+ KS)",
            AttnKind::FullCausal,
            0,
            None,
            true,
            0.85,
        ),
        ("SWA-Only-38M (+ KS)", AttnKind::MesKv, 12, None, true, 0.85),
        ("Hybrid-GDN-38M (+ KS)", AttnKind::Gdn, 2, None, true, 0.85),
        (
            "Hybrid-MES-KV-38M (10/12,+KS)",
            AttnKind::MesKv,
            2,
            None,
            true,
            0.85,
        ),
        (
            "Hybrid-MES-KV-38M (4/12,+KS)",
            AttnKind::MesKv,
            0,
            Some(3),
            true,
            0.85,
        ),
    ];

    let mut summary = Vec::new();
    let n_specs = specs.len();
    for (spec_i, &(name, attn, swa_p, stride_opt, use_ks, tau)) in specs.iter().enumerate() {
        let cfg = make_cfg(256, 512, 8, 12, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        if attn == AttnKind::MesKv && (swa_p < 12 || stride_opt.is_some()) {
            tr.set_mes_ablation(256, tau, use_ks, None);
        }
        if use_ks {
            tr.set_global_key_shift(true, 99);
        }
        let params_m = tr.num_params() as f64 / 1e6;

        let seq_len = 1024usize;
        let batch = 4usize;
        let steps = 1000usize;
        let lr = 2e-3f32;
        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut val_mid = 0.0f32;
        let mut wc45: Option<(usize, f32)> = None;
        let mut wc90: Option<(usize, f32)> = None;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("38m read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * seq_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);

            if step + 1 == 500 {
                pb.status("eval @mid (step 500)...");
                val_mid = eval_windows(&mut tr, &val_wins);
            }
            if wc45.is_none() && train_secs >= 45.0 {
                pb.status("eval @WC45s...");
                wc45 = Some((step + 1, eval_windows(&mut tr, &val_wins)));
            }
            if wc90.is_none() && train_secs >= 90.0 {
                pb.status("eval @WC90s...");
                wc90 = Some((step + 1, eval_windows(&mut tr, &val_wins)));
            }
        }
        pb.status("eval @final...");
        let val_final = eval_windows(&mut tr, &val_wins);
        pb.finish();
        let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        let s45 = wc45
            .map(|(st, v)| format!("s={:3}/{:.4}", st, v))
            .unwrap_or_else(|| format!("fin/{:.4}", val_final));
        let s90 = wc90
            .map(|(st, v)| format!("s={:3}/{:.4}", st, v))
            .unwrap_or_else(|| format!("fin/{:.4}", val_final));
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | mid={:.4} | 1k={:.4} | WC45: {} | WC90: {} ({:.1}s)",
            name,
            params_m,
            tok_s,
            val_mid,
            val_final,
            s45,
            s90,
            t0.elapsed().as_secs_f64()
        );
        summary.push((name, params_m, tok_s, val_final, s45, s90));
    }

    let full_ks_v = summary[1].3;
    let swa_ks_v = summary[2].3;
    println!(
        "\n--- Flagship 38M Summary (vs FullCausal+KS={:.4}, vs SWA+KS={:.4}) ---",
        full_ks_v, swa_ks_v
    );
    for (name, pm, tps, v, s45, s90) in &summary {
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | 1k={:.4} (vs Full+KS {:+.4}) | WC45: {} | WC90: {}",
            name,
            pm,
            tps,
            v,
            v - full_ks_v,
            s45,
            s90
        );
    }
}

pub fn run_prof_cli(_args: &[String]) {
    println!("==========================================================================================");
    println!("MES-KV 38M SPEED PROFILE (d=512, H=8 [hd=64], 12L, seq=1024, W=128, B=4, 20 steps)");
    println!("==========================================================================================");

    let batch = 4usize;
    let seq_len = 1024usize;
    let steps = 20usize;
    let b_x: Vec<usize> = (0..(batch * seq_len)).map(|i| (i * 31 + 7) % 256).collect();
    let b_y: Vec<usize> = (0..(batch * seq_len)).map(|i| (i * 31 + 8) % 256).collect();

    for &(name, attn, swa_p) in &[
        ("FullCausal-38M (+KS)", AttnKind::FullCausal, 0usize),
        ("Hybrid-MES-KV-38M (+KS)", AttnKind::MesKv, 2usize),
    ] {
        let cfg = make_cfg(256, 512, 8, 12, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        tr.set_swa_prefix(swa_p);
        if attn == AttnKind::MesKv {
            tr.set_mes_ablation(256, 0.85, true, None);
        } else {
            tr.set_global_key_shift(true, 99);
        }
        // Warmup 2 steps
        for _ in 0..2 {
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            tr.step_opt(1e-3, 0.01, 1.0, 1.0);
        }
        backend::sync();
        let t0 = Instant::now();
        for _ in 0..steps {
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            tr.step_opt(1e-3, 0.01, 1.0, 1.0);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let ms_step = (secs * 1000.0) / steps as f64;
        let tps = (steps * batch * seq_len) as f64 / secs;
        println!("  {:<26} | {:6.2} ms/step | {:7.0} t/s", name, ms_step, tps);
    }

    // Isolated 10-layer MES-KV fwd vs bwd kernel timing at B=4, seq=1024, H=8, hd=64, W=128, C=256
    let n_heads = 8usize;
    let head_dim = 64usize;
    let chunk_sz = 128usize;
    let bank_cap = 256usize;
    let n_qkv = batch * seq_len * n_heads * head_dim;
    let n_b = batch * seq_len * n_heads;
    let q = backend::Buf::from_slice(&vec![0.1f32; n_qkv]);
    let k = backend::Buf::from_slice(&vec![0.1f32; n_qkv]);
    let v = backend::Buf::from_slice(&vec![0.1f32; n_qkv]);
    let beta = backend::Buf::from_slice(&vec![0.0f32; n_b]);
    let dout = backend::Buf::from_slice(&vec![0.1f32; n_qkv]);
    let mut dk = backend::Buf::zeros(n_qkv);
    let mut dv = backend::Buf::zeros(n_qkv);

    // Warmup
    let (tape, out, lse) = backend::mes_kv_fwd(
        &q, &k, &v, &beta, batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, 0.85,
    );
    let _ = backend::mes_kv_bwd(
        &q, &k, &v, &beta, &tape, &out, &dout, &lse, &mut dk, &mut dv, batch, seq_len, n_heads,
        head_dim,
    );
    backend::sync();

    let mut fwd_ms = 0.0f64;
    let mut bwd_ms = 0.0f64;
    let iters = 20usize;
    for _ in 0..iters {
        backend::sync();
        let tf = Instant::now();
        let (t, o, l) = backend::mes_kv_fwd(
            &q, &k, &v, &beta, batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, 0.85,
        );
        backend::sync();
        fwd_ms += tf.elapsed().as_secs_f64() * 1000.0;

        let tb = Instant::now();
        let _ = backend::mes_kv_bwd(
            &q, &k, &v, &beta, &t, &o, &dout, &l, &mut dk, &mut dv, batch, seq_len, n_heads,
            head_dim,
        );
        backend::sync();
        bwd_ms += tb.elapsed().as_secs_f64() * 1000.0;
    }
    let f1 = fwd_ms / iters as f64;
    let b1 = bwd_ms / iters as f64;
    println!(
        "\n  Isolated MES-KV (1 layer) : fwd={:.2}ms | bwd={:.2}ms | total={:.2}ms",
        f1,
        b1,
        f1 + b1
    );
    println!(
        "  10-layer MES-KV overhead  : fwd={:.2}ms | bwd={:.2}ms | total={:.2}ms",
        f1 * 10.0,
        b1 * 10.0,
        (f1 + b1) * 10.0
    );
}
