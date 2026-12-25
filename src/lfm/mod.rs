//! Public Constant-Memory `LFM3` ($O(1)$ `MES-KV`) Runtime, CLI, OpenAI-Compatible Server,
//! and 5-Axis Non-Degradation Benchmark Suite (`galois lfm`).
//!
//! Subcommands:
//! - `galois lfm run`   : Single-prompt streaming generation with $O(1)$ state telemetry
//! - `galois lfm chat`  : Multi-turn interactive CLI preserving persistent $O(1)$ `Lfm3ConstState`
//! - `galois lfm serve` : OpenAI-compatible HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/completions`)
//! - `galois lfm bench` : Paired 5-axis non-degradation & $O(1)$ memory scaling benchmark suite
//! - `galois lfm info`  : Inspects Hugging Face Safetensors checkpoint & $O(1)$ state memory budget

pub mod bench_suite;
pub mod model;
pub mod openai_server;
pub mod safetensors;
pub mod tokenizer;

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use bench_suite::{
    aggregate_ifeval_metrics, build_niah_case, builtin_tool_call_benchmark, evaluate_ifeval_row,
    extract_gsm8k_gold, extract_gsm8k_pred, gsm8k_numeric_eq, parse_gsm8k_jsonl,
    parse_ifeval_jsonl, render_tool_spec_json, validate_tool_call_with_think,
    verify_niah_response_with_think,
};
use model::{query_vram_mib, Lfm3Engine};
use openai_server::{OpenAiServer, SamplingParams};
use safetensors::{resolve_safetensors_path, Lfm3ModelConfig, SafeTensorsFile};
use tokenizer::{ChatMessage, ChatTemplateOptions, Lfm3ChatTemplate};

pub fn print_lfm_help() {
    println!(
        "\
Galois LFM — Constant-Memory O(1) LFM3-1.7B-MES-KV Runtime & OpenAI Server

USAGE:
  galois lfm <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
  run     Single-prompt streaming generation in strictly O(1) state memory
  chat    Interactive multi-turn chat maintaining persistent O(1) Lfm3ConstState
  serve   Start OpenAI-compatible HTTP/1.1 + SSE server (/v1/chat/completions)
  bench   Run paired 5-axis non-degradation & O(1) memory scaling benchmarks
  info    Inspect Hugging Face model.safetensors & O(1) state memory budget

COMMON OPTIONS:
  --model <DIR_OR_FILE>     Path to Hugging Face directory or model.safetensors
  --prompt <TEXT>           User prompt for `galois lfm run`
  --system <TEXT>           Optional system prompt
  --max-tokens <N>          Maximum completion tokens (default: 512)
  --temp <FLOAT>            Sampling temperature (default: 0.0 for run/bench, 0.1 for chat/serve)
  --no-think                Disable `<think>...</think>` reasoning trace
  --bank-cap <N>            Elastic test-time MES-KV bank capacity override (default: config.json / 256)
  --tau <FLOAT>             Elastic test-time MES-KV cosine merge threshold override (default: 0.85)

SERVE OPTIONS:
  --host <ADDR>             Bind host (default: 127.0.0.1)
  --port <PORT>             Bind port (default: 8080)
  --max-sessions <N>        LRU O(1) SessionPrefixCache capacity (default: 8)
  --teacher-max-ctx <N>     Full-KV window capacity when serving vanilla BF16 teacher (default: 16384)

BENCH OPTIONS:
  --teacher <DIR>           Optional official BF16 LiquidAI/LFM3-1.7B directory for paired delta
  --val-u32 <PATH>          Pre-tokenized u32 held-out corpus (default: /tmp/lfm3_eval_data/val_64k.u32)
  --gsm8k <PATH>            GSM8K test JSONL (default: /tmp/lfm3_eval_data/gsm8k_test.jsonl)
  --ifeval <PATH>           IFEval input JSONL (default: /tmp/lfm3_eval_data/ifeval_input_data.jsonl)
  --gsm8k-n <N>             Number of GSM8K problems to evaluate (default: 50)
  --ifeval-n <N>            Number of IFEval prompts to evaluate (default: 60)
  --niah-lengths <CSV>      Context lengths for NIAH & VRAM scaling (default: 1024,2048,4096,8192,16384)
  --niah-only               Skip PPL, GSM8K, IFEval, and Tool-Calling to run fast NIAH capacity sweeps
  --bank-cap <N>            Elastic test-time MES-KV bank capacity override (default: config.json / 256)
  --tau <FLOAT>             Elastic test-time MES-KV cosine merge threshold override (default: 0.85)
  --out-json <PATH>         Write structured JSON benchmark report to disk"
    );
}

pub fn run_cli(args: &[String]) {
    if args.is_empty() {
        print_lfm_help();
        return;
    }
    match args[0].as_str() {
        "help" | "--help" | "-h" => print_lfm_help(),
        "info" => cmd_info(&args[1..]),
        "run" => cmd_run(&args[1..]),
        "chat" => cmd_chat(&args[1..]),
        "serve" | "server" => cmd_serve(&args[1..]),
        "bench" | "benchmark" => cmd_bench(&args[1..]),
        other => {
            eprintln!("[galois lfm] Unknown subcommand '{}'\n", other);
            print_lfm_help();
            std::process::exit(1);
        }
    }
}

fn cmd_info(args: &[String]) {
    let mut model_path = "/tmp/lfm3_meskv_hf".to_string();
    let mut bank_cap_opt: Option<usize> = None;
    let mut tau_opt: Option<f32> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = args[i + 1].clone();
                i += 2;
            }
            "--bank-cap" | "--mes-cap" if i + 1 < args.len() => {
                bank_cap_opt = args[i + 1].parse().ok();
                i += 2;
            }
            "--tau" | "--mes-tau" if i + 1 < args.len() => {
                tau_opt = args[i + 1].parse().ok();
                i += 2;
            }
            "--help" | "-h" => {
                print_lfm_help();
                return;
            }
            p if !p.starts_with('-') => {
                model_path = p.to_string();
                i += 1;
            }
            _ => i += 1,
        }
    }

    let (dir, st_path) = match resolve_safetensors_path(Path::new(&model_path)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[galois lfm info] Failed to locate model: {}", e);
            std::process::exit(1);
        }
    };
    let st = match SafeTensorsFile::open(&st_path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[galois lfm info] Failed to open safetensors: {}", e);
            std::process::exit(1);
        }
    };
    let has_mes = st.has_tensor("model.layers.2.self_attn.mes_beta_proj.weight");
    let mut cfg = match Lfm3ModelConfig::from_model_dir(&dir, has_mes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[galois lfm info] Failed to parse config.json: {}", e);
            std::process::exit(1);
        }
    };
    if let Some(c) = bank_cap_opt {
        cfg.mes_bank_cap = c.clamp(16, 65_536);
    }
    if let Some(t) = tau_opt {
        cfg.mes_tau = t.clamp(0.05, 2.0);
    }
    let budget = cfg.const_state_budget();
    let mib = |b: usize| (b as f64) / (1024.0 * 1024.0);

    println!("=== Galois LFM3 Checkpoint & O(1) State Budget ===");
    println!("  Directory        : {}", dir.display());
    println!(
        "  Safetensors      : {} ({} tensors, {:.2} GiB)",
        st_path.display(),
        st.tensors.len(),
        (st.total_tensor_bytes() as f64) / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "  Total Parameters : {:.3}M ({} elems)",
        (st.total_param_count() as f64) / 1e6,
        st.total_param_count()
    );
    println!(
        "  Architecture     : {} layers ({} ShortConv, {} SWA-{}, {} {})",
        cfg.num_hidden_layers,
        budget.conv_layers,
        budget.swa_layers,
        cfg.sliding_window,
        budget.full_layers,
        if cfg.use_mes_kv {
            format!(
                "MES-KV [W_loc={}, C={}, M={}, tau={:.2}]",
                cfg.mes_loc_window, cfg.mes_chunk_sz, cfg.mes_bank_cap, cfg.mes_tau
            )
        } else {
            "Full-Attention (O(T) KV)".to_string()
        }
    );
    println!(
        "  Dimensions       : hidden={}, ffn={}, heads={}Q/{}KV (hd={}), vocab={}",
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.vocab_size
    );
    println!(
        "  O(1) Const State : {:.2} MiB total (ShortConv {:.2} MiB + SWA {:.2} MiB + MES-KV {:.2} MiB)",
        mib(budget.total_const_bytes),
        mib(budget.conv_bytes),
        mib(budget.swa_bytes),
        mib(budget.mes_bytes)
    );
    println!("\n  Context Scaling Comparison (State / KV Cache Memory):");
    println!(
        "    {:>8} | {:>18} | {:>18} | {:>10}",
        "Tokens", "Vanilla LFM3 (BF16)", "LFM3-MES-KV O(1)", "Reduction"
    );
    for &ctx in &[1024usize, 4096, 16384, 32768, 65536, 131072, 262144] {
        let t_b = cfg.teacher_kv_bytes_at(ctx);
        let s_b = budget.total_const_bytes;
        let ratio = (t_b as f64) / (s_b.max(1) as f64);
        println!(
            "    {:>8} | {:>14.2} MiB | {:>14.2} MiB | {:>9.2}x",
            ctx,
            mib(t_b),
            mib(s_b),
            ratio
        );
    }
}

fn cmd_run(args: &[String]) {
    let mut model_path = "/tmp/lfm3_meskv_hf".to_string();
    let mut prompt = "Explain why constant-memory O(1) KV-cache inference matters for long-running local agents.".to_string();
    let mut system_opt: Option<String> = None;
    let mut max_tokens = 512usize;
    let mut temp = 0.0f32;
    let mut enable_thinking = true;
    let mut bank_cap_opt: Option<usize> = None;
    let mut tau_opt: Option<f32> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = args[i + 1].clone();
                i += 2;
            }
            "--prompt" | "-p" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--system" | "-s" if i + 1 < args.len() => {
                system_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--max-tokens" | "-n" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(512);
                i += 2;
            }
            "--temp" | "--temperature" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--bank-cap" | "--mes-cap" if i + 1 < args.len() => {
                bank_cap_opt = args[i + 1].parse().ok();
                i += 2;
            }
            "--tau" | "--mes-tau" if i + 1 < args.len() => {
                tau_opt = args[i + 1].parse().ok();
                i += 2;
            }
            "--no-think" => {
                enable_thinking = false;
                i += 1;
            }
            "--help" | "-h" => {
                print_lfm_help();
                return;
            }
            _ => i += 1,
        }
    }

    let t_load = Instant::now();
    let engine = match Lfm3Engine::load_with_mes_opts(
        Path::new(&model_path),
        2,
        16384,
        bank_cap_opt,
        tau_opt,
    ) {
        Ok(e) => e,
        Err(err) => {
            eprintln!(
                "[galois lfm run] Failed to load model '{}': {}",
                model_path, err
            );
            std::process::exit(1);
        }
    };
    let load_s = t_load.elapsed().as_secs_f64();

    let mut msgs = Vec::new();
    if let Some(sys) = system_opt {
        msgs.push(ChatMessage::new("system", sys));
    }
    msgs.push(ChatMessage::new("user", prompt));
    let rendered = Lfm3ChatTemplate::render(
        &msgs,
        &[],
        &ChatTemplateOptions {
            add_generation_prompt: true,
            enable_thinking,
            preserve_thinking: false,
        },
    );
    let prompt_ids = engine.tokenizer.encode(&rendered, false);

    let mut state = engine.new_state();
    let state_mib = (state.allocated_bytes() as f64) / (1024.0 * 1024.0);
    eprintln!(
        "[galois lfm run] Loaded {} ({:.2} GiB weights in {:.2}s) | O(1) State: {:.2} MiB | Prompt: {} tok",
        engine.cfg.model_name,
        (engine.weight_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        load_s,
        state_mib,
        prompt_ids.len()
    );

    if enable_thinking {
        print!("<think>");
        let _ = io::stdout().flush();
    }

    let params = SamplingParams {
        max_tokens,
        temperature: temp,
        enable_thinking,
        ..Default::default()
    };
    let t_gen = Instant::now();
    let (gen_ids, _raw, finish) =
        engine.generate_on_state(&mut state, &prompt_ids, &params, &mut |_, piece| {
            print!("{}", piece);
            let _ = io::stdout().flush();
            true
        });
    println!();
    let elapsed = t_gen.elapsed().as_secs_f64().max(1e-6);
    let vram_str = query_vram_mib()
        .map(|(u, t)| format!("{:.1} / {:.0} MiB", u, t))
        .unwrap_or_else(|| "CPU".to_string());
    let slots = state.active_mes_slots_per_layer();
    let slots_summary = if slots.is_empty() {
        "Teacher O(T)".to_string()
    } else {
        slots
            .iter()
            .map(|(l, m)| format!("L{}:{:.0}", l, m))
            .collect::<Vec<_>>()
            .join(" ")
    };
    eprintln!(
        "[galois lfm run] {} completion tok in {:.2}s ({:.1} tok/s) | finish={} | State={:.2} MiB (seen={} tok, slots=[{}]) | VRAM={}",
        gen_ids.len(),
        elapsed,
        (gen_ids.len() as f64) / elapsed,
        finish,
        (state.allocated_bytes() as f64) / (1024.0 * 1024.0),
        state.seen_tokens,
        slots_summary,
        vram_str
    );
}

fn cmd_chat(args: &[String]) {
    let mut model_path = "/tmp/lfm3_meskv_hf".to_string();
    let mut system_opt: Option<String> = None;
    let mut max_tokens = 512usize;
    let mut temp = 0.1f32;
    let mut enable_thinking = true;
    let mut bank_cap_opt: Option<usize> = None;
    let mut tau_opt: Option<f32> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = args[i + 1].clone();
                i += 2;
            }
            "--system" | "-s" if i + 1 < args.len() => {
                system_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--max-tokens" | "-n" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(512);
                i += 2;
            }
            "--temp" | "--temperature" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(0.1);
                i += 2;
            }
            "--bank-cap" | "--mes-cap" if i + 1 < args.len() => {
                bank_cap_opt = args[i + 1].parse().ok();
                i += 2;
            }
            "--tau" | "--mes-tau" if i + 1 < args.len() => {
                tau_opt = args[i + 1].parse().ok();
                i += 2;
            }
            "--no-think" => {
                enable_thinking = false;
                i += 1;
            }
            "--help" | "-h" => {
                print_lfm_help();
                return;
            }
            _ => i += 1,
        }
    }

    let engine = match Lfm3Engine::load_with_mes_opts(
        Path::new(&model_path),
        2,
        32768,
        bank_cap_opt,
        tau_opt,
    ) {
        Ok(e) => e,
        Err(err) => {
            eprintln!(
                "[galois lfm chat] Failed to load model '{}': {}",
                model_path, err
            );
            std::process::exit(1);
        }
    };
    let mut state = engine.new_state();
    let mut turn_idx = 0usize;

    println!(
        "=== Galois LFM3 Constant-Memory O(1) Interactive Chat ({}) ===",
        engine.cfg.model_name
    );
    println!(
        "Fixed State Memory: {:.2} MiB | Commands: /state, /reset, /think on|off, /exit\n",
        (state.allocated_bytes() as f64) / (1024.0 * 1024.0)
    );

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        print!("user> ");
        let _ = io::stdout().flush();
        line.clear();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            println!();
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "/exit" | "/quit" => break,
            "/reset" => {
                state.reset();
                turn_idx = 0;
                println!("[reset] O(1) Lfm3ConstState cleared (seen_tokens = 0).");
                continue;
            }
            "/state" => {
                let slots = state
                    .active_mes_slots_per_layer()
                    .iter()
                    .map(|(l, m)| format!("L{}:{:.1}/{}", l, m, engine.cfg.mes_bank_cap))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!(
                    "[state] seen_tokens={} | allocated={:.2} MiB (strictly constant) | MES-KV slots=[{}]",
                    state.seen_tokens,
                    (state.allocated_bytes() as f64) / (1024.0 * 1024.0),
                    slots
                );
                continue;
            }
            "/think on" => {
                enable_thinking = true;
                println!("[think] Thinking trace enabled.");
                continue;
            }
            "/think off" => {
                enable_thinking = false;
                println!("[think] Thinking trace disabled.");
                continue;
            }
            _ => {}
        }

        let delta_text = if turn_idx == 0 {
            let mut s = String::from("<|startoftext|>");
            if let Some(ref sys) = system_opt {
                s.push_str("<|im_start|>system\n");
                s.push_str(sys);
                s.push_str("<|im_end|>\n");
            }
            s.push_str("<|im_start|>user\n");
            s.push_str(trimmed);
            s.push_str("<|im_end|>\n<|im_start|>assistant\n");
            if enable_thinking {
                s.push_str("<think>");
            } else {
                s.push_str("<think></think>");
            }
            s
        } else {
            let mut s = String::from("<|im_end|>\n<|im_start|>user\n");
            s.push_str(trimmed);
            s.push_str("<|im_end|>\n<|im_start|>assistant\n");
            if enable_thinking {
                s.push_str("<think>");
            } else {
                s.push_str("<think></think>");
            }
            s
        };

        let delta_ids = engine.tokenizer.encode(&delta_text, false);
        let params = SamplingParams {
            max_tokens,
            temperature: temp,
            enable_thinking,
            ..Default::default()
        };

        print!("assistant> ");
        if enable_thinking {
            print!("<think>");
        }
        let _ = io::stdout().flush();

        let (gen_ids, _raw, finish) =
            engine.generate_on_state(&mut state, &delta_ids, &params, &mut |_, piece| {
                print!("{}", piece);
                let _ = io::stdout().flush();
                true
            });
        // If generation stopped on max_tokens (rather than EOS), feed the trailing sampled token so state matches full turn
        if finish == "length" {
            if let Some(&last_tok) = gen_ids.last() {
                let _ = engine.forward_hidden_block(&[last_tok], &mut state);
            }
        }
        println!("\n");
        turn_idx += 1;
    }
}

fn cmd_serve(args: &[String]) {
    let mut model_path = "/tmp/lfm3_meskv_hf".to_string();
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut max_sessions = 8usize;
    let mut teacher_max_ctx = 16384usize;
    let mut bank_cap_opt: Option<usize> = None;
    let mut tau_opt: Option<f32> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = args[i + 1].clone();
                i += 2;
            }
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--port" | "-p" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8080);
                i += 2;
            }
            "--max-sessions" if i + 1 < args.len() => {
                max_sessions = args[i + 1].parse().unwrap_or(8);
                i += 2;
            }
            "--teacher-max-ctx" if i + 1 < args.len() => {
                teacher_max_ctx = args[i + 1].parse().unwrap_or(16384);
                i += 2;
            }
            "--bank-cap" | "--mes-cap" if i + 1 < args.len() => {
                bank_cap_opt = args[i + 1].parse().ok();
                i += 2;
            }
            "--tau" | "--mes-tau" if i + 1 < args.len() => {
                tau_opt = args[i + 1].parse().ok();
                i += 2;
            }
            "--help" | "-h" => {
                print_lfm_help();
                return;
            }
            _ => i += 1,
        }
    }

    let t0 = Instant::now();
    let engine = match Lfm3Engine::load_with_mes_opts(
        Path::new(&model_path),
        max_sessions,
        teacher_max_ctx,
        bank_cap_opt,
        tau_opt,
    ) {
        Ok(e) => e,
        Err(err) => {
            eprintln!(
                "[galois lfm serve] Failed to load model '{}': {}",
                model_path, err
            );
            std::process::exit(1);
        }
    };
    let state_mib = (engine.cfg.const_state_budget().total_const_bytes as f64) / (1024.0 * 1024.0);
    let addr = format!("{}:{}", host, port);
    let server = match OpenAiServer::bind(&addr, Arc::new(engine)) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("[galois lfm serve] Failed to bind {}: {}", addr, err);
            std::process::exit(1);
        }
    };
    let bound = server
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or(addr.clone());
    println!(
        "[galois lfm serve] Ready on http://{} (loaded in {:.2}s | O(1) State/Session: {:.2} MiB | LRU Sessions: {})",
        bound,
        t0.elapsed().as_secs_f64(),
        state_mib,
        max_sessions
    );
    println!("  Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/completions");
    let _ = io::stdout().flush();

    if let Err(err) = server.serve_forever() {
        eprintln!("[galois lfm serve] Server terminated with error: {}", err);
        std::process::exit(1);
    }
}

#[derive(Clone, Debug, Default)]
struct ModelBenchSummary {
    name: String,
    use_mes_kv: bool,
    nll_2k: f64,
    ppl_2k: f64,
    nll_8k: f64,
    ppl_8k: f64,
    gsm8k_acc: f64,
    gsm8k_think_closed_rate: f64,
    gsm8k_n: usize,
    ifeval_strict_prompt: f64,
    ifeval_loose_prompt: f64,
    ifeval_strict_inst: f64,
    ifeval_loose_inst: f64,
    ifeval_n: usize,
    tool_overall_acc: f64,
    tool_call_acc: f64,
    tool_abstain_acc: f64,
    tool_n: usize,
    niah_by_len: Vec<(usize, usize, usize, f64, f64)>, // (ctx_tok, passed, total, state_mib, vram_mib)
}

fn read_u32_tokens(path: &Path, max_tokens: usize) -> io::Result<Vec<u32>> {
    let raw = fs::read(path)?;
    let n = (raw.len() / 4).min(max_tokens);
    let mut out = Vec::with_capacity(n);
    for c in raw[..n * 4].chunks_exact(4) {
        out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_single_model_5axis(
    model_path: &Path,
    val_tokens_opt: Option<&[u32]>,
    gsm_rows: &[bench_suite::Gsm8kRow],
    ifeval_rows: &[bench_suite::IfevalRow],
    niah_lengths: &[usize],
    max_teacher_ctx: usize,
    bank_cap_opt: Option<usize>,
    tau_opt: Option<f32>,
    run_tool_bench: bool,
) -> io::Result<ModelBenchSummary> {
    let engine =
        Lfm3Engine::load_with_mes_opts(model_path, 2, max_teacher_ctx, bank_cap_opt, tau_opt)?;
    let mut summary = ModelBenchSummary {
        name: engine.cfg.model_name.clone(),
        use_mes_kv: engine.cfg.use_mes_kv,
        ..Default::default()
    };

    println!(
        "\n>>> Evaluating Model: {} (MES-KV O(1) = {}, bank_cap = {}, tau = {:.3}, weights = {:.2} GiB)",
        summary.name,
        summary.use_mes_kv,
        engine.cfg.mes_bank_cap,
        engine.cfg.mes_tau,
        (engine.weight_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
    );

    // Axis 1: Held-out NLL / Perplexity at T = 2048 and T = 8192
    if let Some(val_toks) = val_tokens_opt {
        let mut st = engine.new_state();
        let n_2k_seqs = (val_toks.len() / 2049).min(16);
        let mut nll_sum = 0.0f64;
        let mut tok_cnt = 0usize;
        for s in 0..n_2k_seqs {
            st.reset();
            let slice = &val_toks[s * 2048..s * 2048 + 2049];
            let (nll, cnt) = engine.eval_nll_sequence(slice, &mut st);
            nll_sum += nll;
            tok_cnt += cnt;
        }
        if tok_cnt > 0 {
            summary.nll_2k = nll_sum / (tok_cnt as f64);
            summary.ppl_2k = summary.nll_2k.exp();
        }

        if val_toks.len() >= 8193 && max_teacher_ctx >= 8193 {
            let n_8k_seqs = (val_toks.len() / 8193).min(2);
            let mut nll8 = 0.0f64;
            let mut cnt8 = 0usize;
            for s in 0..n_8k_seqs {
                st.reset();
                let slice = &val_toks[s * 8192..s * 8192 + 8193];
                let (nll, cnt) = engine.eval_nll_sequence(slice, &mut st);
                nll8 += nll;
                cnt8 += cnt;
            }
            if cnt8 > 0 {
                summary.nll_8k = nll8 / (cnt8 as f64);
                summary.ppl_8k = summary.nll_8k.exp();
            }
        }
        println!(
            "  [Axis 1: Perplexity] 2K NLL={:.5} (PPL={:.4}) | 8K NLL={:.5} (PPL={:.4})",
            summary.nll_2k, summary.ppl_2k, summary.nll_8k, summary.ppl_8k
        );
    }

    // Axis 2: GSM8K Math Reasoning & <think> Closure Stability
    if !gsm_rows.is_empty() {
        let mut st = engine.new_state();
        let mut ok = 0usize;
        let mut closed_cnt = 0usize;
        let params = SamplingParams {
            max_tokens: 512,
            temperature: 0.0,
            repetition_penalty: 1.0,
            enable_thinking: true,
            ..Default::default()
        };
        for row in gsm_rows {
            st.reset();
            let prompt_msg = format!(
                "{}\nEnd your final answer with `#### <number>`.",
                row.question
            );
            let rendered = Lfm3ChatTemplate::render(
                &[ChatMessage::new("user", prompt_msg)],
                &[],
                &ChatTemplateOptions {
                    add_generation_prompt: true,
                    enable_thinking: true,
                    preserve_thinking: false,
                },
            );
            let pids = engine.tokenizer.encode(&rendered, false);
            let (_gids, raw, _fin) =
                engine.generate_on_state(&mut st, &pids, &params, &mut |_, _| true);
            let (pred_opt, closed) = extract_gsm8k_pred(&raw, true);
            if closed {
                closed_cnt += 1;
            }
            if let (Some(pred), Some(gold)) = (pred_opt, extract_gsm8k_gold(&row.answer)) {
                if gsm8k_numeric_eq(&pred, &gold) {
                    ok += 1;
                }
            }
        }
        summary.gsm8k_n = gsm_rows.len();
        summary.gsm8k_acc = (ok as f64) / (gsm_rows.len() as f64);
        summary.gsm8k_think_closed_rate = (closed_cnt as f64) / (gsm_rows.len() as f64);
        println!(
            "  [Axis 2: GSM8K]      Acc={:.2}% ({}/{}) | <think> Closed={:.2}% ({}/{})",
            summary.gsm8k_acc * 100.0,
            ok,
            gsm_rows.len(),
            summary.gsm8k_think_closed_rate * 100.0,
            closed_cnt,
            gsm_rows.len()
        );
    }

    // Axis 3: google/IFEval Deterministic Instruction Following
    if !ifeval_rows.is_empty() {
        let mut st = engine.new_state();
        let mut results = Vec::with_capacity(ifeval_rows.len());
        let params = SamplingParams {
            max_tokens: 640,
            temperature: 0.0,
            repetition_penalty: 1.0,
            enable_thinking: false,
            ..Default::default()
        };
        for row in ifeval_rows {
            st.reset();
            let rendered = Lfm3ChatTemplate::render(
                &[ChatMessage::new("user", row.prompt.clone())],
                &[],
                &ChatTemplateOptions {
                    add_generation_prompt: true,
                    enable_thinking: false,
                    preserve_thinking: false,
                },
            );
            let pids = engine.tokenizer.encode(&rendered, false);
            let (_gids, raw, _fin) =
                engine.generate_on_state(&mut st, &pids, &params, &mut |_, _| true);
            results.push(evaluate_ifeval_row(row, &raw, false));
        }
        let m = aggregate_ifeval_metrics(&results);
        summary.ifeval_n = m.prompt_count;
        summary.ifeval_strict_prompt = m.strict_prompt_acc;
        summary.ifeval_loose_prompt = m.loose_prompt_acc;
        summary.ifeval_strict_inst = m.strict_instruction_acc;
        summary.ifeval_loose_inst = m.loose_instruction_acc;
        println!(
            "  [Axis 3: IFEval]     Prompt Strict={:.2}% Loose={:.2}% | Inst Strict={:.2}% Loose={:.2}% (n={})",
            m.strict_prompt_acc * 100.0,
            m.loose_prompt_acc * 100.0,
            m.strict_instruction_acc * 100.0,
            m.loose_instruction_acc * 100.0,
            m.prompt_count
        );
    }

    // Axis 4: LFM3 Agentic Tool-Calling & Structured Output (20 built-in EN/JA cases)
    if run_tool_bench {
        let cases = builtin_tool_call_benchmark();
        let mut st = engine.new_state();
        let mut total_ok = 0usize;
        let mut call_ok = 0usize;
        let mut call_tot = 0usize;
        let mut abs_ok = 0usize;
        let mut abs_tot = 0usize;

        let params = SamplingParams {
            max_tokens: 384,
            temperature: 0.0,
            repetition_penalty: 1.0,
            enable_thinking: true,
            ..Default::default()
        };
        for tc in &cases {
            st.reset();
            let tools_json: Vec<String> = tc
                .available_tools
                .iter()
                .map(render_tool_spec_json)
                .collect();
            let sys = "You are a helpful assistant with access to tools. Call a tool inside <tool_call>...</tool_call> only when a tool is required to fulfill the user's request; otherwise answer directly without calling any tool.";
            let rendered = Lfm3ChatTemplate::render(
                &[
                    ChatMessage::new("system", sys),
                    ChatMessage::new("user", tc.user_prompt.clone()),
                ],
                &tools_json,
                &ChatTemplateOptions {
                    add_generation_prompt: true,
                    enable_thinking: true,
                    preserve_thinking: false,
                },
            );
            let pids = engine.tokenizer.encode(&rendered, false);
            let (_gids, raw, _fin) =
                engine.generate_on_state(&mut st, &pids, &params, &mut |_, _| true);
            let ev = validate_tool_call_with_think(tc, &raw, true);
            if ev.passed {
                total_ok += 1;
            }
            if tc.expected_tool.is_some() {
                call_tot += 1;
                if ev.passed {
                    call_ok += 1;
                }
            } else {
                abs_tot += 1;
                if ev.passed {
                    abs_ok += 1;
                }
            }
        }
        summary.tool_n = cases.len();
        summary.tool_overall_acc = (total_ok as f64) / (cases.len() as f64);
        summary.tool_call_acc = (call_ok as f64) / (call_tot.max(1) as f64);
        summary.tool_abstain_acc = (abs_ok as f64) / (abs_tot.max(1) as f64);
        println!(
            "  [Axis 4: Tool-Call]  Overall={:.2}% ({}/{}) | Invocation={:.2}% ({}/{}) | Abstention={:.2}% ({}/{})",
            summary.tool_overall_acc * 100.0,
            total_ok,
            cases.len(),
            summary.tool_call_acc * 100.0,
            call_ok,
            call_tot,
            summary.tool_abstain_acc * 100.0,
            abs_ok,
            abs_tot
        );
    }

    // Axis 5: Multi-Depth NIAH (0%, 25%, 50%, 75%, 95%) + Live State & GPU VRAM Telemetry
    {
        let depths = [0usize, 25, 50, 75, 95];
        let mut st = engine.new_state();
        let params = SamplingParams {
            max_tokens: 64,
            temperature: 0.0,
            repetition_penalty: 1.0,
            enable_thinking: false,
            ..Default::default()
        };
        for &target_toks in niah_lengths {
            if !engine.cfg.use_mes_kv && target_toks + 512 > max_teacher_ctx {
                continue;
            }
            let mut passed = 0usize;
            let mut actual_tok_sum = 0usize;
            for (di, &depth) in depths.iter().enumerate() {
                st.reset();
                // ~4.7 chars per English token in LFM3 BPE
                let target_chars = target_toks.saturating_sub(64) * 47 / 10;
                let case = build_niah_case(target_chars, depth, di);
                let user_msg = format!(
                    "Read the following notes carefully and answer with the exact 6-digit reference code.\n\n{}\n\nQuestion: {}",
                    case.haystack, case.question
                );
                let rendered = Lfm3ChatTemplate::render(
                    &[ChatMessage::new("user", user_msg)],
                    &[],
                    &ChatTemplateOptions {
                        add_generation_prompt: true,
                        enable_thinking: false,
                        preserve_thinking: false,
                    },
                );
                let pids = engine.tokenizer.encode(&rendered, false);
                actual_tok_sum += pids.len();
                let (_gids, raw, _fin) =
                    engine.generate_on_state(&mut st, &pids, &params, &mut |_, _| true);
                if verify_niah_response_with_think(&case, &raw, false) {
                    passed += 1;
                }
            }
            let mean_toks = actual_tok_sum / depths.len();
            let state_mib = if engine.cfg.use_mes_kv {
                (st.allocated_bytes() as f64) / (1024.0 * 1024.0)
            } else {
                (engine.cfg.teacher_kv_bytes_at(mean_toks) as f64) / (1024.0 * 1024.0)
            };
            let vram_mib = query_vram_mib().map(|(u, _)| u).unwrap_or(0.0);
            println!(
                "  [Axis 5: NIAH {:>5}] {:>3}/{:<3} ({:>5.1}%) | mean_prompt={} tok | State/KV={:.2} MiB | Live VRAM={:.1} MiB",
                target_toks,
                passed,
                depths.len(),
                (passed as f64) * 100.0 / (depths.len() as f64),
                mean_toks,
                state_mib,
                vram_mib
            );
            summary
                .niah_by_len
                .push((target_toks, passed, depths.len(), state_mib, vram_mib));
        }
    }

    Ok(summary)
}

fn cmd_bench(args: &[String]) {
    let mut model_path = "/tmp/lfm3_meskv_hf".to_string();
    let mut teacher_opt: Option<String> = None;
    let mut val_u32_path = "/tmp/lfm3_eval_data/val_64k.u32".to_string();
    let mut gsm8k_path = "/tmp/lfm3_eval_data/gsm8k_test.jsonl".to_string();
    let mut ifeval_path = "/tmp/lfm3_eval_data/ifeval_input_data.jsonl".to_string();
    let mut gsm8k_n = 50usize;
    let mut ifeval_n = 60usize;
    let mut niah_csv = "1024,2048,4096,8192,16384".to_string();
    let mut out_json_opt: Option<String> = None;
    let mut niah_only = false;
    let mut bank_cap_opt: Option<usize> = None;
    let mut tau_opt: Option<f32> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = args[i + 1].clone();
                i += 2;
            }
            "--teacher" | "-t" if i + 1 < args.len() => {
                teacher_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--val-u32" if i + 1 < args.len() => {
                val_u32_path = args[i + 1].clone();
                i += 2;
            }
            "--gsm8k" if i + 1 < args.len() => {
                gsm8k_path = args[i + 1].clone();
                i += 2;
            }
            "--ifeval" if i + 1 < args.len() => {
                ifeval_path = args[i + 1].clone();
                i += 2;
            }
            "--gsm8k-n" if i + 1 < args.len() => {
                gsm8k_n = args[i + 1].parse().unwrap_or(50);
                i += 2;
            }
            "--ifeval-n" if i + 1 < args.len() => {
                ifeval_n = args[i + 1].parse().unwrap_or(60);
                i += 2;
            }
            "--niah-lengths" if i + 1 < args.len() => {
                niah_csv = args[i + 1].clone();
                i += 2;
            }
            "--niah-only" => {
                niah_only = true;
                i += 1;
            }
            "--bank-cap" if i + 1 < args.len() => {
                bank_cap_opt = args[i + 1].parse::<usize>().ok();
                i += 2;
            }
            "--tau" if i + 1 < args.len() => {
                tau_opt = args[i + 1].parse::<f32>().ok();
                i += 2;
            }
            "--out-json" if i + 1 < args.len() => {
                out_json_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--help" | "-h" => {
                print_lfm_help();
                return;
            }
            _ => i += 1,
        }
    }

    let niah_lengths: Vec<usize> = niah_csv
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n >= 256)
        .collect();
    let max_niah = niah_lengths.iter().copied().max().unwrap_or(8192);
    // Cap exact Teacher FP32 KV allocation at 18,432 tokens (~540 MiB across 6 layers) so 16 GB GPUs never OOM
    let max_teacher_ctx = (max_niah + 1024).clamp(8196, 18432);

    let val_tokens = if !niah_only && Path::new(&val_u32_path).exists() {
        read_u32_tokens(Path::new(&val_u32_path), 65536).ok()
    } else {
        None
    };

    let gsm_rows = if !niah_only && gsm8k_n > 0 && Path::new(&gsm8k_path).exists() {
        fs::read_to_string(&gsm8k_path)
            .ok()
            .and_then(|s| parse_gsm8k_jsonl(&s).ok())
            .map(|mut v| {
                v.truncate(gsm8k_n);
                v
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let ifeval_rows = if !niah_only && ifeval_n > 0 && Path::new(&ifeval_path).exists() {
        fs::read_to_string(&ifeval_path)
            .ok()
            .and_then(|s| parse_ifeval_jsonl(&s).ok())
            .map(|mut v| {
                v.truncate(ifeval_n);
                v
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let t_start = Instant::now();
    let student_sum = match evaluate_single_model_5axis(
        Path::new(&model_path),
        val_tokens.as_deref(),
        &gsm_rows,
        &ifeval_rows,
        &niah_lengths,
        max_teacher_ctx,
        bank_cap_opt,
        tau_opt,
        !niah_only,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[galois lfm bench] Student evaluation failed: {}", e);
            std::process::exit(1);
        }
    };

    let teacher_sum_opt = if let Some(ref t_dir) = teacher_opt {
        match evaluate_single_model_5axis(
            Path::new(t_dir),
            val_tokens.as_deref(),
            &gsm_rows,
            &ifeval_rows,
            &niah_lengths,
            max_teacher_ctx,
            None,
            None,
            !niah_only,
        ) {
            Ok(ts) => Some(ts),
            Err(e) => {
                eprintln!("[galois lfm bench] Teacher evaluation failed: {}", e);
                std::process::exit(1);
            }
        }
    } else {
        None
    };

    println!("\n================================================================================");
    println!(
        "  Galois LFM3 5-Axis Non-Degradation & O(1) Memory Report ({:.1}s)",
        t_start.elapsed().as_secs_f64()
    );
    println!("================================================================================");
    if let Some(ref ts) = teacher_sum_opt {
        println!(
            "  {:30} | {:>16} | {:>16} | {:>12}",
            "Metric", "Teacher (BF16)", "MES-KV O(1)", "Delta"
        );
        println!(
            "  {:30} | {:>16.5} | {:>16.5} | {:>+12.5}",
            "Held-out 2K NLL (nats/tok)",
            ts.nll_2k,
            student_sum.nll_2k,
            student_sum.nll_2k - ts.nll_2k
        );
        println!(
            "  {:30} | {:>16.4} | {:>16.4} | {:>+12.4}",
            "Held-out 2K Perplexity",
            ts.ppl_2k,
            student_sum.ppl_2k,
            student_sum.ppl_2k - ts.ppl_2k
        );
        if ts.nll_8k > 0.0 && student_sum.nll_8k > 0.0 {
            println!(
                "  {:30} | {:>16.5} | {:>16.5} | {:>+12.5}",
                "Held-out 8K NLL (nats/tok)",
                ts.nll_8k,
                student_sum.nll_8k,
                student_sum.nll_8k - ts.nll_8k
            );
        }
        if ts.gsm8k_n > 0 {
            println!(
                "  {:30} | {:>15.2}% | {:>15.2}% | {:>+11.2}pt",
                format!("GSM8K Exact Match (n={})", ts.gsm8k_n),
                ts.gsm8k_acc * 100.0,
                student_sum.gsm8k_acc * 100.0,
                (student_sum.gsm8k_acc - ts.gsm8k_acc) * 100.0
            );
            println!(
                "  {:30} | {:>15.2}% | {:>15.2}% | {:>+11.2}pt",
                "GSM8K <think> Closure Rate",
                ts.gsm8k_think_closed_rate * 100.0,
                student_sum.gsm8k_think_closed_rate * 100.0,
                (student_sum.gsm8k_think_closed_rate - ts.gsm8k_think_closed_rate) * 100.0
            );
        }
        if ts.ifeval_n > 0 {
            println!(
                "  {:30} | {:>15.2}% | {:>15.2}% | {:>+11.2}pt",
                format!("IFEval Prompt Strict (n={})", ts.ifeval_n),
                ts.ifeval_strict_prompt * 100.0,
                student_sum.ifeval_strict_prompt * 100.0,
                (student_sum.ifeval_strict_prompt - ts.ifeval_strict_prompt) * 100.0
            );
            println!(
                "  {:30} | {:>15.2}% | {:>15.2}% | {:>+11.2}pt",
                "IFEval Prompt Loose",
                ts.ifeval_loose_prompt * 100.0,
                student_sum.ifeval_loose_prompt * 100.0,
                (student_sum.ifeval_loose_prompt - ts.ifeval_loose_prompt) * 100.0
            );
            println!(
                "  {:30} | {:>15.2}% | {:>15.2}% | {:>+11.2}pt",
                "IFEval Inst Loose",
                ts.ifeval_loose_inst * 100.0,
                student_sum.ifeval_loose_inst * 100.0,
                (student_sum.ifeval_loose_inst - ts.ifeval_loose_inst) * 100.0
            );
        }
        println!(
            "  {:30} | {:>15.2}% | {:>15.2}% | {:>+11.2}pt",
            "LFM3 Tool-Call Accuracy (n=20)",
            ts.tool_overall_acc * 100.0,
            student_sum.tool_overall_acc * 100.0,
            (student_sum.tool_overall_acc - ts.tool_overall_acc) * 100.0
        );
    }

    if let Some(out_path) = out_json_opt {
        let niah_json: Vec<String> = student_sum
            .niah_by_len
            .iter()
            .map(|(l, p, tot, sm, vm)| {
                format!(
                    "{{\"context_tokens\":{},\"passed\":{},\"total\":{},\"acc\":{:.4},\"state_mib\":{:.3},\"live_vram_mib\":{:.2}}}",
                    l,
                    p,
                    tot,
                    (*p as f64) / ((*tot).max(1) as f64),
                    sm,
                    vm
                )
            })
            .collect();
        let teacher_json = if let Some(ref ts) = teacher_sum_opt {
            let t_niah: Vec<String> = ts
                .niah_by_len
                .iter()
                .map(|(l, p, tot, sm, vm)| {
                    format!(
                        "{{\"context_tokens\":{},\"passed\":{},\"total\":{},\"acc\":{:.4},\"kv_bf16_mib\":{:.3},\"live_vram_mib\":{:.2}}}",
                        l,
                        p,
                        tot,
                        (*p as f64) / ((*tot).max(1) as f64),
                        sm,
                        vm
                    )
                })
                .collect();
            format!(
                "{{\"name\":\"{}\",\"nll_2k\":{:.6},\"ppl_2k\":{:.5},\"nll_8k\":{:.6},\"ppl_8k\":{:.5},\"gsm8k_acc\":{:.4},\"gsm8k_think_closed\":{:.4},\"ifeval_strict_prompt\":{:.4},\"ifeval_loose_prompt\":{:.4},\"ifeval_strict_inst\":{:.4},\"ifeval_loose_inst\":{:.4},\"tool_overall_acc\":{:.4},\"tool_call_acc\":{:.4},\"tool_abstain_acc\":{:.4},\"niah\":[{}]}}",
                ts.name,
                ts.nll_2k,
                ts.ppl_2k,
                ts.nll_8k,
                ts.ppl_8k,
                ts.gsm8k_acc,
                ts.gsm8k_think_closed_rate,
                ts.ifeval_strict_prompt,
                ts.ifeval_loose_prompt,
                ts.ifeval_strict_inst,
                ts.ifeval_loose_inst,
                ts.tool_overall_acc,
                ts.tool_call_acc,
                ts.tool_abstain_acc,
                t_niah.join(",")
            )
        } else {
            "null".to_string()
        };

        let full_json = format!(
            "{{\n  \"student\": {{\"name\":\"{}\",\"nll_2k\":{:.6},\"ppl_2k\":{:.5},\"nll_8k\":{:.6},\"ppl_8k\":{:.5},\"gsm8k_acc\":{:.4},\"gsm8k_think_closed\":{:.4},\"ifeval_strict_prompt\":{:.4},\"ifeval_loose_prompt\":{:.4},\"ifeval_strict_inst\":{:.4},\"ifeval_loose_inst\":{:.4},\"tool_overall_acc\":{:.4},\"tool_call_acc\":{:.4},\"tool_abstain_acc\":{:.4},\"niah\":[{}]}},\n  \"teacher\": {}\n}}\n",
            student_sum.name,
            student_sum.nll_2k,
            student_sum.ppl_2k,
            student_sum.nll_8k,
            student_sum.ppl_8k,
            student_sum.gsm8k_acc,
            student_sum.gsm8k_think_closed_rate,
            student_sum.ifeval_strict_prompt,
            student_sum.ifeval_loose_prompt,
            student_sum.ifeval_strict_inst,
            student_sum.ifeval_loose_inst,
            student_sum.tool_overall_acc,
            student_sum.tool_call_acc,
            student_sum.tool_abstain_acc,
            niah_json.join(","),
            teacher_json
        );
        if let Err(e) = fs::write(&out_path, full_json) {
            eprintln!(
                "[galois lfm bench] Warning: failed to write {}: {}",
                out_path, e
            );
        } else {
            println!("  Saved JSON report -> {}", out_path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    struct MockLfm3Backend;

    impl openai_server::Lfm3Backend for MockLfm3Backend {
        fn model_id(&self) -> &str {
            "LFM3-1.7B-MES-KV-mock"
        }
        fn state_memory_mib(&self) -> f64 {
            90.13
        }
        fn bank_cap(&self) -> usize {
            256
        }
        fn loc_window(&self) -> usize {
            256
        }
        fn tokenize(&self, text: &str, _add_bos: bool) -> Vec<u32> {
            text.bytes().map(|b| b as u32).collect()
        }
        fn decode_tokens(&self, ids: &[u32], _skip_special: bool) -> String {
            ids.iter().map(|&x| (x as u8) as char).collect()
        }
        fn eos_token_id(&self) -> u32 {
            124_900
        }
        fn generate_with_session(
            &self,
            _session_key: Option<&str>,
            prompt_ids: &[u32],
            _params: &SamplingParams,
            on_token: &mut dyn FnMut(u32, &str) -> bool,
        ) -> openai_server::GenerationStats {
            let reply = "step 1</think>Hello from MES-KV!";
            let _ = on_token(1, reply);
            openai_server::GenerationStats {
                prompt_tokens: prompt_ids.len(),
                completion_tokens: 6,
                reused_prefix_tokens: 0,
                finish_reason: "stop".to_string(),
                raw_output: reply.to_string(),
            }
        }
    }

    #[test]
    fn test_lfm_chat_template_and_output_parser() {
        let msgs = vec![
            ChatMessage::new("system", "Be concise."),
            ChatMessage::new("user", "Hi"),
        ];
        let rendered = Lfm3ChatTemplate::render(
            &msgs,
            &[r#"{"name":"ping","parameters":{"type":"object"}}"#.to_string()],
            &ChatTemplateOptions::default(),
        );
        assert!(rendered.starts_with("<|startoftext|><|im_start|>system\nBe concise.\n\n<tools>\n"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));

        let parsed = tokenizer::parse_lfm3_assistant_output(
            "checking weather</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call>",
            true,
        );
        assert_eq!(
            parsed.reasoning_content.as_deref(),
            Some("checking weather")
        );
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert!(parsed.tool_calls[0]
            .arguments
            .contains("\"city\":\"Tokyo\""));
        assert!(parsed.tool_calls[0].arguments.contains("\"limit\":3"));
    }

    #[test]
    fn test_lfm_bench_verifiers_and_const_budget() {
        let cfg = Lfm3ModelConfig {
            use_mes_kv: true,
            ..Default::default()
        };
        let b = cfg.const_state_budget();
        assert_eq!(b.conv_layers, 13);
        assert_eq!(b.swa_layers, 5);
        assert_eq!(b.full_layers, 6);
        // At 256K context, O(1) state must save > 30x memory vs vanilla BF16 KV cache
        assert!(cfg.teacher_kv_bytes_at(262_144) > 30 * b.total_const_bytes);

        let (pred, closed) = extract_gsm8k_pred("60 * 2.5 = 150</think>\n#### 150", true);
        assert!(closed);
        assert!(gsm8k_numeric_eq(pred.as_deref().unwrap(), "150.0"));

        let mut kw = BTreeMap::new();
        kw.insert(
            "relation".to_string(),
            bench_suite::JsonValue::String("at least".to_string()),
        );
        kw.insert("num_words".to_string(), bench_suite::JsonValue::Number(3.0));
        assert!(bench_suite::verify_ifeval_instruction(
            "length_constraints:number_words",
            &kw,
            "",
            "constant memory works"
        ));

        let cases = builtin_tool_call_benchmark();
        assert_eq!(cases.len(), 20);
        let xml_raw = "ok</think><tool_call><function=get_weather><parameter=city>Tokyo</parameter><parameter=unit>celsius</parameter></function></tool_call>";
        assert!(validate_tool_call_with_think(&cases[0], xml_raw, true).passed);

        let niah = build_niah_case(1200, 50, 2);
        assert!(verify_niah_response_with_think(
            &niah,
            &format!("Code is {}.", niah.secret_code),
            false
        ));
    }

    #[test]
    fn test_lfm_openai_server_loopback_and_session_cache() {
        let mut cache = openai_server::SessionPrefixCache::new(2);
        cache.insert("s1", vec![10, 20, 30, 40], 99usize);
        let hit = cache.lookup_prefix(Some("s1"), &[10, 20, 30, 55]);
        assert_eq!(hit, Some((3, 99)));

        let srv = OpenAiServer::bind("127.0.0.1:0", Arc::new(MockLfm3Backend)).unwrap();
        let addr = srv.local_addr().unwrap();
        let _bg = srv.spawn_background();

        let mut sock = TcpStream::connect(addr).unwrap();
        let body = r#"{"model":"mock","messages":[{"role":"user","content":"hi"}]}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        sock.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        sock.read_to_string(&mut resp).unwrap();
        assert!(resp.contains("200 OK"));
        assert!(resp.contains("Hello from MES-KV!"));
        assert!(resp.contains("\"reasoning_content\":\"step 1\""));

        // Verify oversized Content-Length is rejected with 413 without OOM and server stays alive
        let mut sock2 = TcpStream::connect(addr).unwrap();
        let bad_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999999999\r\nConnection: close\r\n\r\n";
        sock2.write_all(bad_req.as_bytes()).unwrap();
        let mut resp2 = String::new();
        sock2.read_to_string(&mut resp2).unwrap();
        assert!(resp2.contains("413 Payload Too Large"));

        let mut sock3 = TcpStream::connect(addr).unwrap();
        sock3
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut resp3 = String::new();
        sock3.read_to_string(&mut resp3).unwrap();
        assert!(resp3.contains("200 OK"));
    }
}
