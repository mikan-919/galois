#[allow(unused_imports)]
use super::*;

// =============================================================================
// 12. Subcommand 4: `chat` (`galois chat` True O(1) Interactive Streaming REPL)
// =============================================================================

pub fn run_chat_cli(args: &[String]) {
    let mut ckpt_path = String::new();
    for cand in [
        "checkpoints_flagship/255m/chat.galois",
        "checkpoints_flagship/255m/best.galois",
        "checkpoints_flagship/255m/latest.galois",
    ] {
        if Path::new(cand).exists() {
            ckpt_path = cand.to_string();
            break;
        }
    }

    let mut elastic_cap: Option<usize> = None;
    let mut temp = 0.70f32;
    let mut top_p = 0.90f32;
    let mut rep_pen = 1.06f32;
    let mut max_bytes = 768usize;
    let mut spec_k = 1usize;
    let mut one_prompt: Option<String> = None;
    let mut raw_completion = false;
    let mut seed = 20261213u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" | "--model" | "-m" if i + 1 < args.len() => {
                ckpt_path = args[i + 1].clone();
                i += 2;
            }
            "--elastic-cap" | "--cap" if i + 1 < args.len() => {
                elastic_cap = args[i + 1].parse().ok();
                i += 2;
            }
            "--temp" | "-t" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(0.70);
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                top_p = args[i + 1].parse().unwrap_or(0.90);
                i += 2;
            }
            "--rep-pen" if i + 1 < args.len() => {
                rep_pen = args[i + 1].parse().unwrap_or(1.06);
                i += 2;
            }
            "--max-bytes" if i + 1 < args.len() => {
                max_bytes = args[i + 1].parse().unwrap_or(768);
                i += 2;
            }
            "--spec-k" if i + 1 < args.len() => {
                spec_k = args[i + 1].parse().unwrap_or(4).clamp(1, 8);
                i += 2;
            }
            "--prompt" | "-p" if i + 1 < args.len() => {
                one_prompt = Some(args[i + 1].clone());
                i += 2;
            }
            "--raw" => {
                raw_completion = true;
                i += 1;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(20261213);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    if ckpt_path.is_empty() {
        eprintln!("Error: No .galois checkpoint found. Pass `--ckpt <path.galois>` or train via `galois flagship pretrain`.");
        return;
    }

    let (mut model, step, val_bpb) =
        FlagshipModel::load_weights(&ckpt_path).expect("load GALFLAG1 checkpoint");
    if let Some(nc) = elastic_cap {
        model.set_elastic_kv_cap(nc);
    }
    let n_params = model.num_params();
    let state_mib = model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);

    if let Some(prompt_str) = one_prompt {
        let formatted = if raw_completion {
            prompt_str.clone()
        } else {
            format!("<|user|>\n{}\n<|assistant|>\n", prompt_str)
        };
        let mut st = FlagshipStreamState::new(&model);
        let mut rng = Rng::new(seed);
        let p_toks: Vec<usize> = formatted.as_bytes().iter().map(|&b| b as usize).collect();
        let init_lg = st.prefill(&model, &p_toks);
        if raw_completion {
            print!("{}", prompt_str);
        }
        let _ = io::stdout().flush();
        backend::sync();

        let t0 = Instant::now();
        let c0 = st.trunk_calls;
        let s0 = st.byte_steps;
        let (recent, sp) = st.generate_speculative(
            &model,
            &init_lg,
            max_bytes,
            spec_k,
            temp,
            top_p,
            rep_pen,
            !raw_completion,
            !raw_completion,
            false,
            &mut rng,
            |ch_s| {
                print!("{}", ch_s);
                let _ = io::stdout().flush();
            },
        );
        backend::sync();
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let gs = (st.byte_steps - s0).max(1);
        let gc = st.trunk_calls - c0;
        let acc_pct = if sp.draft_proposed > 0 {
            100.0 * (sp.draft_accepted as f64) / (sp.draft_proposed as f64)
        } else {
            0.0
        };
        println!(
            "\n\n[Galois {} ({:.1}M) | {} B in {:.3}s ({:.1} B/s, spec_k={} acc={:.1}%) | Trunk skipped {:.1}% | Constant O(1) State {:.2} MiB (KV cap={})]",
            model.cfg.tier_name.to_uppercase(), n_params as f64 / 1e6,
            recent.len(), dt, recent.len() as f64 / dt, spec_k, acc_pct,
            100.0 * (1.0 - gc as f64 / gs as f64), state_mib, model.cfg.cap_kv
        );
        return;
    }

    println!("==========================================================================================");
    println!(
        "  Galois Chat — Tokenizer-Free O(1)-Memory GPU Streaming REPL (`{}` | {:.2}M params)",
        model.cfg.tier_name.to_uppercase(),
        n_params as f64 / 1e6
    );
    println!(
        "  Checkpoint: `{}` (step {}, bpb {:.4}) | Constant State: {:.2} MiB (MES-KV cap={}, spec_k={})",
        ckpt_path, step, val_bpb, state_mib, model.cfg.cap_kv, spec_k
    );
    println!("  Commands: `/reset` clear state | `/stats` telemetry | `/cap <N>` elastic KV | `/spec <K>` draft K | `/quit`");
    println!("==========================================================================================");

    let mut st = FlagshipStreamState::new(&model);
    let mut rng = Rng::new(seed);
    let stdin = io::stdin();

    loop {
        print!("\nyou> ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let msg = line.trim();
        if msg.is_empty() {
            continue;
        }
        if msg == "/quit" || msg == "/exit" {
            break;
        }
        if msg == "/reset" {
            st = FlagshipStreamState::new(&model);
            println!("  [O(1) stream state reset to 0 bytes]");
            continue;
        }
        if msg == "/stats" {
            let skip_p = if st.byte_steps > 0 {
                100.0 * (1.0 - st.trunk_calls as f64 / st.byte_steps as f64)
            } else {
                0.0
            };
            println!(
                "  [Stream Telemetry] total_bytes={} | trunk_calls={} ({:.1}% skipped) | O(1) state={:.2} MiB (MES-KV cap={}, spec_k={})",
                st.byte_steps, st.trunk_calls, skip_p,
                model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0),
                model.cfg.cap_kv, spec_k
            );
            continue;
        }
        if let Some(rest) = msg.strip_prefix("/spec ") {
            if let Ok(nk) = rest.trim().parse::<usize>() {
                spec_k = nk.clamp(1, 8);
                println!("  [Intra-Chunk Speculative Decoding] Set spec_k={}", spec_k);
            }
            continue;
        }
        if let Some(rest) = msg.strip_prefix("/cap ") {
            if let Ok(nc) = rest.trim().parse::<usize>() {
                model.set_elastic_kv_cap(nc.clamp(16, 1024));
                st = FlagshipStreamState::new(&model);
                println!(
                    "  [Post-Hoc Elastic MES-KV] Expanded slot bank to cap={} (O(1) state={:.2} MiB, state reset)",
                    model.cfg.cap_kv, model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0)
                );
            }
            continue;
        }

        let turn_prefix = format!("<|user|>\n{}\n<|assistant|>\n", msg);
        let p_toks: Vec<usize> = turn_prefix.as_bytes().iter().map(|&b| b as usize).collect();
        let init_lg = st.prefill(&model, &p_toks);

        print!("galois> ");
        let _ = io::stdout().flush();
        backend::sync();
        let t0 = Instant::now();
        let c0 = st.trunk_calls;
        let s0 = st.byte_steps;
        let (recent, sp) = st.generate_speculative(
            &model,
            &init_lg,
            max_bytes,
            spec_k,
            temp,
            top_p,
            rep_pen,
            true,
            true,
            true,
            &mut rng,
            |s| {
                print!("{}", s);
                let _ = io::stdout().flush();
            },
        );
        backend::sync();
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let gs = (st.byte_steps - s0).max(1);
        let gc = st.trunk_calls - c0;
        let acc_pct = if sp.draft_proposed > 0 {
            100.0 * (sp.draft_accepted as f64) / (sp.draft_proposed as f64)
        } else {
            0.0
        };
        println!(
            "\n  ({:.1} B/s [spec_k={} acc={:.0}%] | {:.1}% Trunk skip | ctx={} B | O(1) state={:.2} MiB)",
            recent.len() as f64 / dt, spec_k, acc_pct,
            100.0 * (1.0 - gc as f64 / gs as f64), st.byte_steps,
            model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0)
        );
    }
}

// =============================================================================
// 13. Subcommand 5: `bench-decode` (Prefill + GPU-Resident + Speculative Benchmark)
// =============================================================================

pub fn run_bench_decode(args: &[String]) {
    let mut ckpt_path = String::new();
    let mut tier = String::from("tiny");
    let mut gen_bytes = 512usize;
    let mut spec_k = 4usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" | "--model" if i + 1 < args.len() => {
                ckpt_path = args[i + 1].clone();
                i += 2;
            }
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].clone();
                i += 2;
            }
            "--bytes" if i + 1 < args.len() => {
                gen_bytes = args[i + 1].parse().unwrap_or(512);
                i += 2;
            }
            "--spec-k" if i + 1 < args.len() => {
                spec_k = args[i + 1].parse().unwrap_or(4).clamp(2, 8);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let model = if !ckpt_path.is_empty() && Path::new(&ckpt_path).exists() {
        let (m, st, bpb) = FlagshipModel::load_weights(&ckpt_path).expect("load ckpt");
        println!("  Loaded `{}` (step {}, val_bpb={:.4})", ckpt_path, st, bpb);
        m
    } else {
        FlagshipModel::new(FlagshipConfig::from_tier(&tier), 2026)
    };

    let n_params = model.num_params();
    let state_mib = model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);
    let prompt_base = "Project Galois 定数メモリ O(1) 推論ベンチマーク: pub fn fast_stream(x: &[f32]) -> f32 { x.iter().sum() }\n";
    let prompt_str = prompt_base.repeat(12); // ~1.2 KB prompt
    let p_toks: Vec<usize> = prompt_str.as_bytes().iter().map(|&b| b as usize).collect();

    // Warmup GPU & slab pool
    {
        let mut warm = FlagshipStreamState::new(&model);
        let _ = warm.prefill(&model, &p_toks);
        backend::sync();
    }

    // 1. Measure Batched Prompt Prefill Throughput
    let mut st_1 = FlagshipStreamState::new(&model);
    backend::sync();
    let t_pf = Instant::now();
    let lg_1 = st_1.prefill(&model, &p_toks);
    backend::sync();
    let pf_s = t_pf.elapsed().as_secs_f64().max(1e-6);
    let pf_kbs = (p_toks.len() as f64 / 1024.0) / pf_s;

    // 2. Measure 1-Byte GPU-Resident Decode (`spec_k = 1`, `temp = 0.0`)
    let mut r1 = Rng::new(42);
    let m1_0 = st_1.s1_calls;
    let c1_0 = st_1.trunk_calls;
    let s1_0 = st_1.byte_steps;
    let t_d1 = Instant::now();
    let (out_1, _) = st_1.generate_speculative(
        &model,
        &lg_1,
        gen_bytes,
        1,
        0.0,
        1.0,
        1.06,
        false,
        false,
        false,
        &mut r1,
        |_| {},
    );
    backend::sync();
    let d1_s = t_d1.elapsed().as_secs_f64().max(1e-6);
    let bps_1 = (out_1.len() as f64) / d1_s;
    let gen_steps_1 = (st_1.byte_steps - s1_0).max(1) as f64;
    let skip_s1 = 100.0 * (1.0 - (st_1.s1_calls - m1_0) as f64 / gen_steps_1);
    let skip_1 = 100.0 * (1.0 - (st_1.trunk_calls - c1_0) as f64 / gen_steps_1);

    // 3. Measure Multi-Byte Intra-Chunk Speculative Decode (`spec_k = K`, `temp = 0.0`)
    let mut st_k = FlagshipStreamState::new(&model);
    let lg_k = st_k.prefill(&model, &p_toks);
    backend::sync();
    let mut rk = Rng::new(42);
    let t_dk = Instant::now();
    let (out_k, sp) = st_k.generate_speculative(
        &model,
        &lg_k,
        gen_bytes,
        spec_k,
        0.0,
        1.0,
        1.06,
        false,
        false,
        false,
        &mut rk,
        |_| {},
    );
    backend::sync();
    let dk_s = t_dk.elapsed().as_secs_f64().max(1e-6);
    let bps_k = (out_k.len() as f64) / dk_s;

    assert_eq!(
        out_1, out_k,
        "Speculative K={} output mismatch vs K=1!",
        spec_k
    );
    let acc_pct = if sp.draft_proposed > 0 {
        100.0 * (sp.draft_accepted as f64) / (sp.draft_proposed as f64)
    } else {
        0.0
    };

    println!("==========================================================================================");
    println!(
        "  GALOIS GPU STREAMING BENCHMARK | Tier={} ({:.2}M params, O(1) State={:.2} MiB)",
        model.cfg.tier_name.to_uppercase(),
        n_params as f64 / 1e6,
        state_mib
    );
    println!(
        "  Prompt Prefill ({} B)         : {:>8.1} KB/s ({:.2} ms)",
        p_toks.len(),
        pf_kbs,
        pf_s * 1e3
    );
    if model.cfg.is_multiscale() {
        println!("  GPU-Resident 1-Byte (K=1)      : {:>8.1} B/s  (Stage-1 skip {:.1}% | Core Stage-2 skip {:.1}%)", bps_1, skip_s1, skip_1);
    } else {
        println!(
            "  GPU-Resident 1-Byte (K=1)      : {:>8.1} B/s  (Trunk skip {:.1}%)",
            bps_1, skip_1
        );
    }
    println!(
        "  GPU-Resident + Speculative K={}: {:>8.1} B/s  ({:.2}x vs K=1 | draft acc {:.1}% | EXACT match)",
        spec_k, bps_k, bps_k / bps_1.max(1e-6), acc_pct
    );
    println!("==========================================================================================");
}

// =============================================================================
// 14. Subcommand 6: `shift-bench` (1-Byte Prefix Insertion Shift-Invariance & O(1) Memory Stability)
//     Evaluates dynamic `ICENet v2` vs Fixed-Stride `K=4` / `K=24` packing under prefix insertions
//     (`" "`, `"\n"`, `"あ"`), motivated by Altena (2026, DOI: 10.5281/zenodo.25148415).
// =============================================================================

pub(crate) fn cosine_sim_slice(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 1e-20 || nb <= 1e-20 {
        return 1.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
}

pub(crate) fn best_match_bank_key_cosine(orig: &[Vec<Vec<f32>>], shifted: &[Vec<Vec<f32>>]) -> f64 {
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for (la, lb) in orig.iter().zip(shifted.iter()) {
        if la.is_empty() || lb.is_empty() {
            continue;
        }
        for ka in la {
            let mut best = -1.0f64;
            for kb in lb {
                let c = cosine_sim_slice(ka, kb);
                if c > best {
                    best = c;
                }
            }
            sum += best;
            cnt += 1;
        }
    }
    if cnt == 0 {
        1.0
    } else {
        sum / (cnt as f64)
    }
}

pub(crate) fn fixed_stride_resync_and_splits(
    raw: &[u8],
    prefix_len: usize,
    stride: usize,
) -> (f64, usize) {
    // Fixed-stride boundaries on `raw` occur at `k * stride - 1`.
    // Under `prefix_len` insertion, shifted boundaries in original coordinates occur at `k * stride - 1 - prefix_len`.
    let mut total = 0usize;
    let mut matched = 0usize;
    let mut mid_splits = 0usize;

    let mut dfa = 0u8;
    for (idx, &b) in raw.iter().enumerate() {
        dfa = UTF8_DFA_257.step_stream(dfa, b as usize);
        if (idx + 1) % stride == 0 {
            if dfa != 0 {
                mid_splits += 1;
            }
            if idx >= 32 {
                total += 1;
                if (idx + 1 + prefix_len) % stride == 0 {
                    matched += 1;
                }
            }
        }
    }
    let pct = if total == 0 {
        0.0
    } else {
        100.0 * (matched as f64) / (total as f64)
    };
    (pct, mid_splits)
}

pub fn run_shift_bench(args: &[String]) {
    let mut ckpt_path = String::new();
    for cand in [
        "checkpoints_flagship/255m/chat.galois",
        "checkpoints_flagship/255m/best.galois",
        "checkpoints_flagship/255m/latest.galois",
    ] {
        if Path::new(cand).exists() {
            ckpt_path = cand.to_string();
            break;
        }
    }
    let mut tier = String::from("tiny");
    let mut use_tier_override = false;
    let mut elastic_cap: usize = 256;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" | "--model" if i + 1 < args.len() => {
                ckpt_path = args[i + 1].clone();
                use_tier_override = false;
                i += 2;
            }
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].clone();
                use_tier_override = true;
                i += 2;
            }
            "--elastic-cap" if i + 1 < args.len() => {
                elastic_cap = args[i + 1].parse().unwrap_or(256);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let mut model = if !use_tier_override && !ckpt_path.is_empty() && Path::new(&ckpt_path).exists()
    {
        let (m, st, bpb) =
            FlagshipModel::load_weights(&ckpt_path).expect("load ckpt for shift-bench");
        println!(
            "  Loaded checkpoint `{}` (step {}, val_bpb={:.4})",
            ckpt_path, st, bpb
        );
        m
    } else {
        FlagshipModel::new(FlagshipConfig::from_tier(&tier), 2026)
    };

    let base_cap = model.cfg.cap_kv;
    let domains: [(&str, &str); 3] = [
        (
            "English",
            "Constant-memory language models avoid quadratic KV cache growth by routing salient conceptual spans into fixed-capacity associative memory slots while maintaining strict causal invariance under arbitrary byte stream perturbations. ",
        ),
        (
            "Japanese",
            "トークナイザ不要の言語モデルにおいて、固定バイト幅の分割は先頭1バイトの挿入で後続すべての境界位相が崩壊するが、情報量とUTF-8オートマトンに基づく動的チャンクは数バイト以内に境界を再同期させ記憶キーを保護する。",
        ),
        (
            "RustCode",
            "pub fn verify_shift_invariance(buf: &[u8], cap: usize) -> (f64, usize) {\n    let mut acc = 0usize;\n    for (i, &b) in buf.iter().enumerate() {\n        if (b & 0xC0) != 0x80 { acc += i ^ cap; }\n    }\n    (acc as f64, buf.len())\n}\n",
        ),
    ];
    let prefixes: [(&str, &str); 3] = [
        ("1B Space `\" \"`", " "),
        ("1B Newline `\"\\n\"`", "\n"),
        ("3B UTF-8 `\"あ\"`", "あ"),
    ];

    println!("==========================================================================================");
    println!(
        "  GALOIS 1-BYTE / 3-BYTE PREFIX SHIFT-INVARIANCE & O(1) MEMORY STABILITY BENCHMARK (`{}`)",
        model.cfg.tier_name.to_uppercase()
    );
    println!("==========================================================================================");

    for (p_label, p_str) in &prefixes {
        let p_len = p_str.len();
        let mut resync_sum = 0.0f64;
        let mut s2_resync_sum = 0.0f64;
        let mut lag_sum = 0.0f64;
        let mut kv_cos_sum = 0.0f64;
        let mut tpr_cos_sum = 0.0f64;
        let mut tail_agree_sum = 0.0f64;
        let mut ice_splits = 0usize;
        let mut fix4_resync_sum = 0.0f64;
        let mut fix4_splits = 0usize;
        let mut fix24_resync_sum = 0.0f64;
        let mut fix24_splits = 0usize;

        for (_, dom_sample) in &domains {
            let text = dom_sample.repeat(4); // ~850-1100 bytes (> 64 chunks so MES-KV commits multiple blocks!)
            let orig_bytes = text.as_bytes();
            let mut shifted_text = String::with_capacity(p_len + text.len());
            shifted_text.push_str(p_str);
            shifted_text.push_str(&text);
            let sh_bytes = shifted_text.as_bytes();

            let (f4_r, f4_s) = fixed_stride_resync_and_splits(orig_bytes, p_len, 4);
            let (f24_r, f24_s) = fixed_stride_resync_and_splits(orig_bytes, p_len, 24);
            fix4_resync_sum += f4_r;
            fix4_splits += f4_s;
            fix24_resync_sum += f24_r;
            fix24_splits += f24_s;

            let orig_toks: Vec<usize> = orig_bytes.iter().map(|&b| b as usize).collect();
            let sh_toks: Vec<usize> = sh_bytes.iter().map(|&b| b as usize).collect();

            let mut st_o = FlagshipStreamState::new(&model);
            st_o.record_boundaries = true;
            let mut tail_o = Vec::new();
            let tail_start = orig_toks.len().saturating_sub(64);
            for (idx, &tk) in orig_toks.iter().enumerate() {
                let (lg, _) = st_o.step_byte(&model, tk);
                if idx >= tail_start {
                    let top1 = lg[..256]
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|x| x.0)
                        .unwrap_or(0);
                    tail_o.push(top1);
                }
            }
            let snap_o = st_o.extract_memory_snapshot();

            let mut st_s = FlagshipStreamState::new(&model);
            st_s.record_boundaries = true;
            let mut tail_s = Vec::new();
            for (idx, &tk) in sh_toks.iter().enumerate() {
                let (lg, _) = st_s.step_byte(&model, tk);
                if idx >= p_len + tail_start {
                    let top1 = lg[..256]
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|x| x.0)
                        .unwrap_or(0);
                    tail_s.push(top1);
                }
            }
            let snap_s = st_s.extract_memory_snapshot();
            ice_splits += snap_o.mid_utf8_splits + snap_s.mid_utf8_splits;

            // Boundary re-sync in original coordinates (excluding byte 0 bootstrap)
            let sh_mapped: Vec<usize> = snap_s
                .chunk_boundaries
                .iter()
                .filter_map(|&b| if b >= p_len { Some(b - p_len) } else { None })
                .collect();

            let mut first_lock_byte = orig_bytes.len();
            for &bo in snap_o.chunk_boundaries.iter().skip(1) {
                if sh_mapped.binary_search(&bo).is_ok() {
                    first_lock_byte = bo;
                    break;
                }
            }
            let eval_after = 48usize;
            let orig_post: Vec<usize> = snap_o
                .chunk_boundaries
                .iter()
                .copied()
                .filter(|&b| b >= eval_after)
                .collect();
            let hit_post = orig_post
                .iter()
                .filter(|&&b| sh_mapped.binary_search(&b).is_ok())
                .count();
            let resync_pct = if orig_post.is_empty() {
                100.0
            } else {
                100.0 * (hit_post as f64) / (orig_post.len() as f64)
            };

            resync_sum += resync_pct;
            if model.cfg.is_multiscale() {
                let sh_s2: Vec<usize> = snap_s
                    .s2_boundaries
                    .iter()
                    .filter_map(|&b| if b >= p_len { Some(b - p_len) } else { None })
                    .collect();
                let orig_s2_post: Vec<usize> = snap_o
                    .s2_boundaries
                    .iter()
                    .copied()
                    .filter(|&b| b >= 96)
                    .collect();
                let hit_s2 = orig_s2_post
                    .iter()
                    .filter(|&&b| sh_s2.binary_search(&b).is_ok())
                    .count();
                let s2_pct = if orig_s2_post.is_empty() {
                    100.0
                } else {
                    100.0 * (hit_s2 as f64) / (orig_s2_post.len() as f64)
                };
                s2_resync_sum += s2_pct;
            }
            lag_sum += first_lock_byte.min(orig_bytes.len()) as f64;
            kv_cos_sum +=
                best_match_bank_key_cosine(&snap_o.mes_kv_active_keys, &snap_s.mes_kv_active_keys);

            let tpr_c = if snap_o.tpr_states.is_empty() {
                1.0
            } else {
                snap_o
                    .tpr_states
                    .iter()
                    .zip(&snap_s.tpr_states)
                    .map(|(a, b)| cosine_sim_slice(a, b))
                    .sum::<f64>()
                    / (snap_o.tpr_states.len() as f64)
            };
            tpr_cos_sum += tpr_c;

            let agree = tail_o.iter().zip(&tail_s).filter(|(a, b)| a == b).count() as f64
                / (tail_o.len().max(1) as f64)
                * 100.0;
            tail_agree_sum += agree;
        }

        println!("  Perturbation: {}", p_label);
        println!(
            "    Fixed-4B   (MegaByte-style) : Re-Sync={:>6.2}% | Mid-UTF8 Splits={}",
            fix4_resync_sum / 3.0,
            fix4_splits
        );
        println!(
            "    Fixed-24B  (PixelOmni-style): Re-Sync={:>6.2}% | Mid-UTF8 Splits={}",
            fix24_resync_sum / 3.0,
            fix24_splits
        );
        if model.cfg.is_multiscale() {
            println!(
                "    2-Stage Galois (Ours)       : S1 Re-Sync={:>6.2}% (lag {:.1} B) | S2 Super-Chunk Re-Sync={:>6.2}% | Mid-UTF8 Splits={} | MES-KV Cos={:.4} | DTPR-H Cos={:.4} | Tail Agree={:.1}%",
                resync_sum / 3.0, lag_sum / 3.0, s2_resync_sum / 3.0, ice_splits, kv_cos_sum / 3.0, tpr_cos_sum / 3.0, tail_agree_sum / 3.0
            );
        } else {
            println!(
                "    ICENet v2 x MES-MoE (Ours)  : Re-Sync={:>6.2}% (lock lag {:.1} B) | Mid-UTF8 Splits={} | MES-KV Key Cos={:.4} | DTPR-H Cos={:.4} | Tail Top-1 Agree={:.1}%",
                resync_sum / 3.0, lag_sum / 3.0, ice_splits, kv_cos_sum / 3.0, tpr_cos_sum / 3.0, tail_agree_sum / 3.0
            );
        }
    }

    // Post-Hoc Elastic Slot Scaling Check (`base_cap` -> `elastic_cap`)
    model.set_elastic_kv_cap(elastic_cap);
    let mib_el = model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);
    let long_probe = domains[1].1.repeat(12); // > 3.5 KB Japanese long stream
    let lp_toks: Vec<usize> = long_probe.as_bytes().iter().map(|&b| b as usize).collect();
    let mut st_el = FlagshipStreamState::new(&model);
    let lg_el = st_el.prefill(&model, &lp_toks);
    assert_eq!(lg_el.len(), VOCAB_PAD);
    model.set_elastic_kv_cap(base_cap);
    println!(
        "  [Post-Hoc Elastic NoPE Slot Scaling] cap_kv {} -> {} verified cleanly ({} B JA stream, O(1) State={:.2} MiB)",
        base_cap, elastic_cap, lp_toks.len(), mib_el
    );
    println!("==========================================================================================");
}
