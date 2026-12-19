#[allow(unused_imports)]
use super::*;

pub fn run_infer_cli(args: &[String]) {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = args;
        panic!("`galois infer` requires building with `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let mut ckpt_path = "checkpoints_ja/kvmerge_unb_05b_ja.ckpt".to_string();
        let mut tok_path = "data/tokenizer_ja.json".to_string();
        let mut vocab_size = 32768usize;
        let mut dim = 1280usize;
        let mut n_heads = 20usize;
        let mut n_layers = 24usize;
        let mut swa_prefix = 16usize;
        let mut swa_win = 256usize;
        let mut bank_cap = 512usize;
        let mut quant = QuantMode::Int8;
        let mut use_cuda_graph = true;
        let mut prompt_ids_str = String::new();
        let mut prompt_text = String::new();
        let mut chat_mode = false;
        let mut max_tokens = 128usize;
        let mut temp = 0.7f32;
        let mut top_k = 40usize;
        let mut rep_penalty = 1.1f32;
        let mut seed = 42u64;
        let mut bench_decode = 0usize;
        let mut bench_prefill = 0usize;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--ckpt" if i + 1 < args.len() => {
                    ckpt_path = args[i + 1].clone();
                    i += 2;
                }
                "--tokenizer" if i + 1 < args.len() => {
                    tok_path = args[i + 1].clone();
                    i += 2;
                }
                "--vocab" if i + 1 < args.len() => {
                    vocab_size = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--dim" if i + 1 < args.len() => {
                    dim = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--heads" if i + 1 < args.len() => {
                    n_heads = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--layers" if i + 1 < args.len() => {
                    n_layers = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--swa-prefix" if i + 1 < args.len() => {
                    swa_prefix = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--swa-win" if i + 1 < args.len() => {
                    swa_win = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--bank-cap" if i + 1 < args.len() => {
                    bank_cap = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--quant" if i + 1 < args.len() => {
                    quant = match args[i + 1].as_str() {
                        "bf16" => QuantMode::Bf16,
                        "int8" | "w8a16" => QuantMode::Int8,
                        "int4" | "w4a16" => QuantMode::Int4,
                        other => panic!("Unknown --quant: {} (use int4, int8, or bf16)", other),
                    };
                    i += 2;
                }
                "--no-graph" => {
                    use_cuda_graph = false;
                    i += 1;
                }
                "--prompt-ids" if i + 1 < args.len() => {
                    prompt_ids_str = args[i + 1].clone();
                    i += 2;
                }
                "--prompt" if i + 1 < args.len() => {
                    prompt_text = args[i + 1].clone();
                    i += 2;
                }
                "--chat" => {
                    chat_mode = true;
                    i += 1;
                }
                "--max-tokens" if i + 1 < args.len() => {
                    max_tokens = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--temp" if i + 1 < args.len() => {
                    temp = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--top-k" if i + 1 < args.len() => {
                    top_k = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--rep-penalty" if i + 1 < args.len() => {
                    rep_penalty = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--seed" if i + 1 < args.len() => {
                    seed = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--bench-decode" if i + 1 < args.len() => {
                    bench_decode = args[i + 1].parse().unwrap();
                    i += 2;
                }
                "--bench-prefill" if i + 1 < args.len() => {
                    bench_prefill = args[i + 1].parse().unwrap();
                    i += 2;
                }
                _ => {
                    i += 1;
                }
            }
        }

        let mut eng = KvMergeInferEngine::load_from_ckpt(
            &ckpt_path,
            vocab_size,
            dim,
            n_heads,
            n_layers,
            swa_prefix,
            swa_win,
            bank_cap,
            quant,
            use_cuda_graph,
        )
        .expect("Failed to load checkpoint for inference");

        if bench_prefill > 0 {
            let prompt: Vec<usize> = (0..bench_prefill)
                .map(|k| (k * 37 + 1) % vocab_size)
                .collect();
            eng.forward_prefill(&prompt[..bench_prefill.min(64)]);
            eng.sync();
            eng.reset_cache();

            let t0 = Instant::now();
            eng.forward_prefill(&prompt);
            eng.sync();
            let secs = t0.elapsed().as_secs_f64();
            println!(
                "PREFILL_BENCH: {} tokens in {:.3}s | {:.1} tok/s ({:.1} ms TTFT) | quant={:?}",
                bench_prefill,
                secs,
                bench_prefill as f64 / secs,
                secs * 1000.0,
                quant
            );
            if bench_decode == 0 {
                return;
            }
            eng.reset_cache();
        }

        if bench_decode > 0 {
            let mut tok = 1usize;
            let mut rng = Rng::new(seed);
            for _ in 0..16 {
                eng.forward_token(tok);
                tok = eng.sample_from_logits(0.0, 1, 1.0, &[], &mut rng);
            }
            eng.sync();
            let t0 = Instant::now();
            for _ in 0..bench_decode {
                eng.forward_token(tok);
                tok = eng.sample_from_logits(0.0, 1, 1.0, &[], &mut rng);
            }
            eng.sync();
            let secs = t0.elapsed().as_secs_f64();
            let tps = bench_decode as f64 / secs;
            let ms_tok = 1000.0 * secs / bench_decode as f64;
            let bw_gb_s = (eng.total_weight_bytes() as f64 / 1e9) * tps;
            println!(
                "DECODE_BENCH: {} tokens in {:.3}s | {:.1} tok/s ({:.2} ms/tok) | eff_bw = {:.1} GB/s | quant={:?} | graph={}",
                bench_decode, secs, tps, ms_tok, bw_gb_s, quant, eng.use_cuda_graph
            );
            return;
        }

        if chat_mode {
            let tokenizer =
                BpeTokenizer::load_from_json(&tok_path).expect("Failed to load --tokenizer");
            let eot = tokenizer.eot_id.map(|v| v as usize);
            eprintln!("[galois-infer] Interactive pure-Rust REPL ready (empty line or Ctrl+D to exit, `/reset` to clear KV cache).");
            let stdin = io::stdin();
            let mut stdout = io::stdout();
            let mut rng = Rng::new(seed);
            let mut history_toks: Vec<usize> = Vec::new();
            loop {
                print!("\n> ");
                let _ = stdout.flush();
                let mut line = String::new();
                if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed == "/reset" {
                    eng.reset_cache();
                    history_toks.clear();
                    println!("[cache reset]");
                    continue;
                }
                let prompt_toks = tokenizer.encode(trimmed);
                if prompt_toks.is_empty() {
                    continue;
                }
                let t_pf = Instant::now();
                eng.forward_prefill(&prompt_toks);
                eng.sync();
                let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
                history_toks.extend_from_slice(&prompt_toks);

                let mut decoder = StreamUtf8Decoder::new();
                let t_dec = Instant::now();
                let mut gen = 0usize;
                for _ in 0..max_tokens {
                    let next =
                        eng.sample_from_logits(temp, top_k, rep_penalty, &history_toks, &mut rng);
                    if Some(next) == eot {
                        break;
                    }
                    history_toks.push(next);
                    let piece = decoder.push_bytes(tokenizer.token_bytes(next));
                    print!("{}", piece);
                    let _ = stdout.flush();
                    gen += 1;
                    if gen < max_tokens {
                        eng.forward_token(next);
                    }
                }
                eng.sync();
                let dec_s = t_dec.elapsed().as_secs_f64();
                eprintln!(
                    "\n[prefill {} tok: {:.1} ms | decode {} tok: {:.1} tok/s | pos={}]",
                    prompt_toks.len(),
                    pf_ms,
                    gen,
                    gen as f64 / dec_s.max(1e-6),
                    eng.pos
                );
            }
            return;
        }

        if !prompt_text.is_empty() {
            let tokenizer =
                BpeTokenizer::load_from_json(&tok_path).expect("Failed to load --tokenizer");
            let eot = tokenizer.eot_id.map(|v| v as usize);
            let mut toks = tokenizer.encode(&prompt_text);
            if toks.is_empty() {
                toks.push(1);
            }
            let n_prompt = toks.len();
            let t_pf = Instant::now();
            eng.forward_prefill(&toks);
            eng.sync();
            let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

            print!("{}", prompt_text);
            let mut stdout = io::stdout();
            let _ = stdout.flush();
            let mut decoder = StreamUtf8Decoder::new();
            let mut rng = Rng::new(seed);
            let t_dec = Instant::now();
            let mut generated = 0usize;
            for _ in 0..max_tokens {
                let next = eng.sample_from_logits(temp, top_k, rep_penalty, &toks, &mut rng);
                if Some(next) == eot {
                    break;
                }
                toks.push(next);
                let piece = decoder.push_bytes(tokenizer.token_bytes(next));
                print!("{}", piece);
                let _ = stdout.flush();
                generated += 1;
                if generated < max_tokens {
                    eng.forward_token(next);
                }
            }
            eng.sync();
            println!();
            let dec_s = t_dec.elapsed().as_secs_f64();
            eprintln!(
                "[galois-infer] Prefill {} tok ({:.1} ms, {:.0} tok/s) | Decode {} tok in {:.3}s ({:.1} tok/s, {:.2} ms/tok)",
                n_prompt, pf_ms, n_prompt as f64 / (pf_ms / 1000.0).max(1e-6),
                generated, dec_s, generated as f64 / dec_s.max(1e-6), 1000.0 * dec_s / (generated.max(1) as f64)
            );
            return;
        }

        let mut toks: Vec<usize> = if prompt_ids_str.is_empty() {
            vec![1]
        } else {
            prompt_ids_str
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse().unwrap())
                .collect()
        };
        let n_prompt = toks.len();
        let t_prefill = Instant::now();
        eng.forward_prefill(&toks);
        eng.sync();
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut rng = Rng::new(seed);
        let t_dec = Instant::now();
        let mut generated = 0usize;
        for _ in 0..max_tokens {
            let next = eng.sample_from_logits(temp, top_k, rep_penalty, &toks, &mut rng);
            toks.push(next);
            generated += 1;
            if generated < max_tokens {
                eng.forward_token(next);
            }
        }
        eng.sync();
        let dec_secs = t_dec.elapsed().as_secs_f64();
        eprintln!(
            "[galois-infer] Prefill {} tok ({:.1} ms) | Decode {} tok in {:.3}s ({:.1} tok/s, {:.2} ms/tok)",
            n_prompt, prefill_ms, generated, dec_secs,
            generated as f64 / dec_secs.max(1e-6), 1000.0 * dec_secs / (generated.max(1) as f64)
        );
        let out_str: Vec<String> = toks.iter().map(|t| t.to_string()).collect();
        println!("TOKENS:{}", out_str.join(","));
    }
}
