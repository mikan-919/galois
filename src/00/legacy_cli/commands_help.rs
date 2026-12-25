#[allow(unused_imports)]
use super::*;

pub fn run_generate_cli(args: &[String]) {
    let mut arch = "gated_dsca".to_string();
    let mut ffn = "engram_v2".to_string();
    let mut ckpt_path = String::new();
    let mut val_path: Option<String> = None;
    let mut prompt_ids_str = String::new();
    let mut dim = 768usize;
    let mut n_heads = 12usize;
    let mut n_layers = 12usize;
    let vocab_size = 50257usize;
    let mut seq_len = 2048usize;
    let mut adaptive_head = 8192usize;
    let mut tail_rank = 256usize;
    let mut max_tokens = 96usize;
    let mut temp = 0.8f32;
    let mut top_k = 40usize;
    let mut seed = 1234u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--arch" if i + 1 < args.len() => {
                arch = args[i + 1].clone();
                i += 2;
            }
            "--ffn" if i + 1 < args.len() => {
                ffn = args[i + 1].clone();
                i += 2;
            }
            "--ckpt" if i + 1 < args.len() => {
                ckpt_path = args[i + 1].clone();
                i += 2;
            }
            "--val" if i + 1 < args.len() => {
                val_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--prompt-ids" if i + 1 < args.len() => {
                prompt_ids_str = args[i + 1].clone();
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
            "--seq" if i + 1 < args.len() => {
                seq_len = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--adaptive-head" if i + 1 < args.len() => {
                adaptive_head = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--tail-rank" if i + 1 < args.len() => {
                tail_rank = args[i + 1].parse().unwrap();
                i += 2;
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
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap();
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    let cfg = ModelConfig {
        vocab_size,
        dim,
        n_heads,
        n_layers,
        n_entry: 1,
        n_exit: 1,
        coarse_layers: vec![2, 2, 6],
        coarse_loops: vec![1, 1, 1],
        lifting_phases: vec![0],
        outer_passes: 1,
        recycle_detail_ffn: false,
        mtp_weight: 0.0,
        use_attn_gate: false,
        use_v_res: true,
        use_detail_mlp: false,
        use_relu2: false,
        use_canon: false,
        use_normuon: true,
        adaptive_head,
        tail_rank,
        coarse_scale_init: 0.8,
        even_gate_init: 0.5,
        swa_window: Some(256),
        rope_base: 10000.0,
    };
    let lut = if adaptive_head > 0 {
        build_or_load_freq_lut(&None, vocab_size)
    } else {
        (0..vocab_size).collect()
    };
    macro_rules! run_gen_with {
        ($tr:expr) => {{
            let mut tr = $tr;
            {
                let mut muts = tr.state_mut();
                let (step, _) = checkpoint::load_checkpoint(&ckpt_path, &mut muts)
                    .expect("Failed to load --ckpt");
                eprintln!(
                    "Loaded {} (step {}, {:.2}M params)",
                    ckpt_path,
                    step,
                    tr.num_params() as f64 / 1e6
                );
                if let Some(ref vp) = val_path {
                    let mut vs = TokenShard::open(vp).expect("Failed to open --val");
                    let mut vrng = Rng::new(99999);
                    let mut vloss = 0.0f32;
                    for _ in 0..16 {
                        let max_start = vs.num_tokens - (seq_len as u64) - 1;
                        let pos = vrng.next_u64() % max_start.max(1);
                        let (vx, vy) = vs.read_window(pos, seq_len).expect("val read");
                        vloss += tr.eval_loss(&vx, &vy) / 16.0;
                    }
                    eprintln!("EXACT_VAL_AT_STEP_{} = {:.4}", step, vloss);
                }
            }
            if !prompt_ids_str.is_empty() {
                let mut toks: Vec<usize> = prompt_ids_str
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse().unwrap())
                    .collect();
                let mut rng = Rng::new(seed);
                for _ in 0..max_tokens {
                    let next = tr.sample_next_token(&toks, temp, top_k, &mut rng);
                    toks.push(next);
                }
                let out_str: Vec<String> = toks.iter().map(|t| t.to_string()).collect();
                println!("TOKENS:{}", out_str.join(","));
            }
        }};
    }
    let attn_kind = match arch.as_str() {
        "llama" => ffn_grid::AttnKind::FullCausal,
        "lifting_dsca" => ffn_grid::AttnKind::LiftingDsca,
        "kvmerge_dsca" => ffn_grid::AttnKind::KvMergeDsca,
        "kvmerge_unb" => ffn_grid::AttnKind::KvMergeUnb,
        "mes_kv" => ffn_grid::AttnKind::MesKv,
        _ => ffn_grid::AttnKind::GatedDsca,
    };
    let ffn_kind = ffn_grid::FfnKind::from_str(&ffn).expect("Unknown --ffn");
    run_gen_with!(ffn_grid::FfnGridTrainer::new(
        cfg, 42, lut, attn_kind, ffn_kind
    ));
}

pub fn print_galois_help() {
    println!(
        r#"Project Galois (galois) — Unified Zero-Dependency R&D Engine (00 / 01 / 02 / 03 / 04 / lfm)

Galois-00 (Foundation & Papers I–III, V):
  00 | galois-00       Galois-00 Unified Engine (ICENet v2 x MES-MoE: verify, pretrain, sft, chat, bench)
  icenet               Paper III: ICENet self-synchronizing UTF-8 hierarchical engine
  mes-moe              Paper II: 4-Expert Heterogeneous Memory MoE (MES-KV x MES-TPR)
  ds11                 Paper II: DeltaStream v1.1 comparison suite
  meskv <SUB>          Paper I: MES-KV verification & 1M saturation probes (s1..s4, rev2, probe-1m, ...)
  spin-rope            Paper V: Spin-VO-RoPE & Spin-MES-KV SO(4) holonomy suite
  train / generate     Legacy lifting / FFN grid training & generation CLI
  infer / serve        W4A16/W8A16/BF16 CUDA Graph inference & HTTP telemetry server

Galois-01 (Waterfall Council Swarm & MES-MoE Ladder):
  01 | galois-01       Galois-01 Waterfall x 4-Expert MES-MoE Ladder (981K -> 33K)
  waterfall-1m         Waterfall-1M Swarm Council & Web Chat (--chat-web)
  waterfall-swarm      Epistemic (v2) & Orthogonal RGB (v3) Council Swarms
  waterfall-sft / dpo  Waterfall SFT & DPO post-training pipelines

Galois-02 & LFM3 (Public Modules — Paper IV RC-Muon & Constant-Memory Inference):
  02 | galois-02       Galois-02 Engine (ByteWing x Looped Coarse-MoE + JointSparseEngram + studio)
  studio               Shortcut for `galois 02 studio` (Process-Decoupled Web Studio GUI)
  rc-muon              Paper IV: Submodule Data-Clocked Spectral Orthogonal Optimization (Dense, SFT, MoE)
  lfm | lfm3           Constant-Memory LFM3-MES-KV GGUF inference & OpenAI-compatible API server

Galois-03 (4-Axis Unified Engine & Causal IME):
  03 | galois-03       Galois-03 Engine (GOPA x Bi-UICE x ZBT x ARL + Web Studio)
  03a | galois-03a     Galois-03a Causal O(1)-Memory Japanese IME Trainer & .hcpt Exporter
  arl                  Adaptive Reasoning Loop (Write-on-Ready Dual-State z/y)
  gopa                 Geometric Orthogonal Predictive Architecture (Spin(4))
  bi-uice              Bidirectional Macro-Latent Block Revision & Elastic UTF-8
  zbt                  Zero-Backprop Titans & Continuum Plasticity (3-Clock CMS)

Galois-04 (Frozen Milestone — 2-Stage ICENet x 3-Stage Loop Trunk x De-ICE):
  04 | galois-04       Galois-04 Engine (spec, verify, train, sft, distill, dpo, chat, dash)

Data, Export & Hub Tools (`export` & `data dedup-code` are 0-crate; HF Parquet/upload use `--features tools`):
  data <SUB>           Build corpora (`dedup-code`, `flagship`, `g02-mix`, `g02-sft-dpo`, `engram-bench`)
  export <SUB>         Export checkpoints to Hugging Face `.safetensors` (`hf-1m`, `hf-mes-moe`, `hf-04`, `inspect`)
  upload [FLAGS]       Upload release bundles to Hugging Face Hub (HTTPS + Git-LFS) or Google Drive"#
    );
    #[cfg(galois_has_next)]
    println!(
        r#"
Local-Only `next/` R&D Suites:
  05 | galois-05       Galois-05 Local R&D Engine
  04a | galois-04a     Galois-04a Speech Byte-Transducer Suite
  mes-retrofit         MES-KV Layer-wise Attention Retrofit Harness
  iso-cfl / hourglass  Zero-Opt Iso-Delta-CFL & 2-Stage Hourglass Suites"#
    );
}

pub fn run_meskv_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match sub {
        "s1" => mes_paper_bench::run_stage1_cli(rest),
        "s2" => mes_paper_bench::run_stage2_cli(rest),
        "s3" => mes_paper_bench::run_stage3_cli(rest),
        "s4" => mes_paper_bench::run_stage4_cli(rest),
        "ks" => mes_paper_bench::run_keyshift_confounder_cli(rest),
        "v29" => mes_paper_bench::run_v29_check_cli(rest),
        "delta" => mes_paper_bench::run_delta_overwrite_cli(rest),
        "38m" => mes_paper_bench::run_flagship_38m_cli(rest),
        "prof" => mes_paper_bench::run_prof_cli(rest),
        "ratio" => mes_paper_bench::run_ratio_cli(rest),
        "extrap" => mes_paper_bench::run_extrap_cli(rest),
        "merge" => mes_paper_bench::run_merge_stats_cli(rest),
        "plan-a" => mes_paper_bench::run_plan_a_cli(rest),
        "plan-b" => mes_paper_bench::run_plan_b_cli(rest),
        "plan-c" => mes_paper_bench::run_plan_c_cli(rest),
        "rev2" => mes_paper_bench::run_v2_revision_cli(rest),
        "probe-merge" => {
            let ckpt = &rest[0];
            let val_path = &rest[1];
            let cfg = ModelConfig {
                vocab_size: 50257,
                dim: 768,
                n_heads: 12,
                n_layers: 12,
                n_entry: 1,
                n_exit: 1,
                coarse_layers: vec![2, 2, 6],
                coarse_loops: vec![1, 1, 1],
                lifting_phases: vec![0],
                outer_passes: 1,
                recycle_detail_ffn: false,
                mtp_weight: 0.0,
                use_attn_gate: false,
                use_v_res: true,
                use_detail_mlp: false,
                use_relu2: true,
                use_canon: false,
                use_normuon: true,
                adaptive_head: 8192,
                tail_rank: 192,
                coarse_scale_init: 0.8,
                even_gate_init: 0.5,
                swa_window: Some(256),
                rope_base: 10000.0,
            };
            let lut = build_or_load_freq_lut(&Some("data/train.bin".to_string()), cfg.vocab_size);
            let mut tr = ffn_grid::FfnGridTrainer::new(
                cfg.clone(),
                42,
                lut,
                ffn_grid::AttnKind::FullCausal,
                ffn_grid::FfnKind::Relu2,
            );
            {
                let mut muts = tr.state_mut();
                let (step, _) =
                    checkpoint::load_checkpoint(ckpt, &mut muts).expect("Failed to load ckpt");
                println!(
                    "Loaded {} at step {} ({:.2}M params)",
                    ckpt,
                    step,
                    tr.num_params() as f64 / 1e6
                );
            }
            let mut vs = TokenShard::open(val_path).expect("Failed to open val.bin");
            let (seq, tgt) = vs.read_window(0, 2048).expect("Failed to read window");
            if rest.len() > 2 && rest[2] == "loss" {
                let (base_loss, base_n) = tr.eval_unbounded_kvmerge_loss(&seq, &tgt, 0, 2048, 1.0);
                let (swa_loss, swa_n) = tr.eval_unbounded_kvmerge_loss(&seq, &tgt, 1, 128, 1.0);
                println!(
                    "=== Zero-Shot Unbounded KV-Merge Eval on llama_v2_4h.ckpt (seq=2048) ==="
                );
                println!(
                    "{:<32} | {:>9} | {:>8} | {:>10} | {:>8}",
                    "Method", "Val Loss", "Delta", "Avg KV/2048", "KV Save%"
                );
                println!(
                    "{:<32} | {:9.4} | {:+8.4} | {:10.1} | {:7.1}%",
                    "Exact Full Causal (Baseline)", base_loss, 0.0, base_n, 0.0
                );
                println!(
                    "{:<32} | {:9.4} | {:+8.4} | {:10.1} | {:7.1}%",
                    "SWA-128 Only (Drop >128)",
                    swa_loss,
                    swa_loss - base_loss,
                    swa_n,
                    100.0 * (1.0 - swa_n / 2048.0)
                );
                for &(mode, label) in &[(2usize, "SWA128+PostRoPE"), (3usize, "SWA128+PreRoPE-sim")]
                {
                    for &tau in &[0.70f32, 0.80, 0.85, 0.90] {
                        let (ml, mn) = tr.eval_unbounded_kvmerge_loss(&seq, &tgt, mode, 128, tau);
                        let name = format!("{} tau={:.2}", label, tau);
                        println!(
                            "{:<32} | {:9.4} | {:+8.4} | {:10.1} | {:7.1}%",
                            name,
                            ml,
                            ml - base_loss,
                            mn,
                            100.0 * (1.0 - mn / 2048.0)
                        );
                    }
                }
            } else {
                tr.probe_unbounded_kvmerge(&seq);
            }
        }
        "probe-1m" => {
            let ckpt = &rest[0];
            let val_path = &rest[1];
            let tau: f32 = if rest.len() > 2 {
                rest[2].parse().unwrap()
            } else {
                0.80
            };
            let cfg = ModelConfig {
                vocab_size: 50257,
                dim: 768,
                n_heads: 12,
                n_layers: 12,
                n_entry: 1,
                n_exit: 1,
                coarse_layers: vec![2, 2, 6],
                coarse_loops: vec![1, 1, 1],
                lifting_phases: vec![0],
                outer_passes: 1,
                recycle_detail_ffn: false,
                mtp_weight: 0.0,
                use_attn_gate: false,
                use_v_res: true,
                use_detail_mlp: false,
                use_relu2: true,
                use_canon: false,
                use_normuon: true,
                adaptive_head: 8192,
                tail_rank: 192,
                coarse_scale_init: 0.8,
                even_gate_init: 0.5,
                swa_window: Some(256),
                rope_base: 10000.0,
            };
            let lut = build_or_load_freq_lut(&Some("data/train.bin".to_string()), cfg.vocab_size);
            let mut tr = ffn_grid::FfnGridTrainer::new(
                cfg.clone(),
                42,
                lut,
                ffn_grid::AttnKind::KvMergeUnb,
                ffn_grid::FfnKind::Relu2,
            );
            {
                let mut muts = tr.state_mut();
                let (step, _) =
                    checkpoint::load_checkpoint(ckpt, &mut muts).expect("Failed to load ckpt");
                println!(
                    "Loaded {} at step {} ({:.2}M params)",
                    ckpt,
                    step,
                    tr.num_params() as f64 / 1e6
                );
            }
            let mut vs = TokenShard::open(val_path).expect("Failed to open val.bin");
            let (all_toks, _) = vs
                .read_window(0, 1048576)
                .expect("Failed to read 1M window");
            tr.probe_1m_saturation(&all_toks, 2048, 131072, tau);
        }
        "eval-stateful" => {
            let ckpt = &rest[0];
            let val_path = &rest[1];
            let tau: f32 = if rest.len() > 2 {
                rest[2].parse().unwrap()
            } else {
                0.80
            };
            let dim: usize = if rest.len() > 3 {
                rest[3].parse().unwrap()
            } else {
                768
            };
            let n_heads: usize = if rest.len() > 4 {
                rest[4].parse().unwrap()
            } else {
                12
            };
            let n_layers: usize = if rest.len() > 5 {
                rest[5].parse().unwrap()
            } else {
                12
            };
            let cfg = ModelConfig {
                vocab_size: 50257,
                dim,
                n_heads,
                n_layers,
                n_entry: 1,
                n_exit: 1,
                coarse_layers: vec![2, 2, 6],
                coarse_loops: vec![1, 1, 1],
                lifting_phases: vec![0],
                outer_passes: 1,
                recycle_detail_ffn: false,
                mtp_weight: 0.0,
                use_attn_gate: false,
                use_v_res: true,
                use_detail_mlp: false,
                use_relu2: true,
                use_canon: false,
                use_normuon: true,
                adaptive_head: 8192,
                tail_rank: 192,
                coarse_scale_init: 0.8,
                even_gate_init: 0.5,
                swa_window: Some(256),
                rope_base: 10000.0,
            };
            let lut = build_or_load_freq_lut(&Some("data/train.bin".to_string()), cfg.vocab_size);
            let mut tr = ffn_grid::FfnGridTrainer::new(
                cfg.clone(),
                42,
                lut,
                ffn_grid::AttnKind::KvMergeUnb,
                ffn_grid::FfnKind::Relu2,
            );
            {
                let mut muts = tr.state_mut();
                let (step, _) =
                    checkpoint::load_checkpoint(ckpt, &mut muts).expect("Failed to load ckpt");
                println!(
                    "Loaded {} at step {} ({:.2}M params)",
                    ckpt,
                    step,
                    tr.num_params() as f64 / 1e6
                );
            }
            let mut vs = TokenShard::open(val_path).expect("Failed to open val.bin");
            let (all_toks, all_tgts) = vs.read_window(0, 32768).expect("Failed to read 32K window");
            tr.eval_stateful_32k(&all_toks, &all_tgts, 2048, tau);
        }
        _ => {
            println!(
                r#"Usage: galois meskv <SUBCOMMAND> [ARGS...]

Subcommands:
  s1..s4      MES-KV paper evaluation stages 1–4
  rev2        MES-KV v2 revision benchmark
  ks          Key-shift confounder check
  v29         v29 verification check
  delta       Delta-overwrite check
  38m         38M flagship MES-KV run
  prof        MES-KV kernel profiler
  ratio       Compression ratio sweep
  extrap      Length extrapolation benchmark
  merge       Merge statistics check
  plan-a..c   MES-KV paper plan A / B / C experiments
  probe-merge <ckpt> <val.bin> [loss]
  probe-1m    <ckpt> <val.bin> [tau]
  eval-stateful <ckpt> <val.bin> [tau] [dim] [heads] [layers]"#
            );
        }
    }
}

pub fn run_default_lifting_bench(args: &[String]) {
    let quick = args.iter().any(|a| a == "--quick");
    let mut dim = if quick { 128 } else { 384 };
    let mut n_heads = if quick { 4 } else { 6 };
    let mut vocab_size = if quick { 256 } else { 50257 };
    let mut swa_window = if quick { 32 } else { 256 };
    let mut decode_tokens = if quick { 16 } else { 64 };
    let mut repeats = if quick { 1 } else { 3 };
    let mut lengths: Vec<usize> = if quick {
        vec![128, 256]
    } else {
        vec![1024, 4096, 8192, 16384]
    };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dim" if i + 1 < args.len() => {
                dim = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--heads" if i + 1 < args.len() => {
                n_heads = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--vocab" if i + 1 < args.len() => {
                vocab_size = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--swa" if i + 1 < args.len() => {
                swa_window = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--decode" if i + 1 < args.len() => {
                decode_tokens = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--repeats" if i + 1 < args.len() => {
                repeats = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--lengths" if i + 1 < args.len() => {
                lengths = args[i + 1].split(',').map(|s| s.parse().unwrap()).collect();
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let cfg = ModelConfig {
        vocab_size,
        dim,
        n_heads,
        n_layers: 12,
        n_entry: 1,
        n_exit: 1,
        coarse_layers: vec![2, 2, 6],
        coarse_loops: vec![1, 1, 1],
        lifting_phases: vec![0],
        outer_passes: 1,
        recycle_detail_ffn: false,
        mtp_weight: 0.0,
        use_attn_gate: false,
        use_v_res: false,
        use_detail_mlp: false,
        use_relu2: false,
        use_canon: false,
        use_normuon: false,
        adaptive_head: 0,
        tail_rank: 192,
        coarse_scale_init: 0.8,
        even_gate_init: 0.5,
        swa_window: Some(swa_window),
        rope_base: 10000.0,
    };

    let llama = LlamaModel::new(cfg.clone(), 42);
    let galois = GaloisModel::new(cfg.clone(), 42);
    let (inv_err, l_leak, g_leak, l_eq, g_eq) = verify_suite(&llama, &galois);

    println!("╭───────────────────────── Project Galois (galois) ─────────────────────────╮");
    println!("│ Backend : {:<63} │", backend::backend_name());
    println!(
        "│ Config  : d={}, H={}, 12L iso-param (Llama {:.2}M vs Galois {:.2}M)       │",
        dim,
        n_heads,
        llama.num_params() as f64 / 1e6,
        galois.num_params() as f64 / 1e6
    );
    println!(
        "│ Checks  : InvErr={:.1e} | Leak=({:.0e}, {:.0e}) | Prefill+Decode Eq=({:.1e}, {:.1e}) │",
        inv_err, l_leak, g_leak, l_eq, g_eq
    );
    println!("╰───────────────────────────────────────────────────────────────────────────╯");
    println!();
    println!("┌─────────┬───────────┬───────────┬─────────┬───────────┬───────────┬─────────┬────────────┬────────────┬─────────┐");
    println!("│ Context │  Llama KV │ Galois KV │ KV Save │ Llama PF  │ Galois PF │ PF Gain │  Llama DC  │  Galois DC │ DC Gain │");
    println!("├─────────┼───────────┼───────────┼─────────┼───────────┼───────────┼─────────┼────────────┼────────────┼─────────┤");

    for &ctx in &lengths {
        let (lp, ld, lkv) = bench_llama(&llama, ctx, decode_tokens, repeats);
        let (gp, gd, gkv) = bench_galois(&galois, ctx, decode_tokens, repeats);
        let kv_save = (1.0 - gkv / lkv.max(1e-9)) * 100.0;
        let pf_gain = lp / gp.max(1e-9);
        let dc_gain = gd / ld.max(1e-9);
        println!(
            "│ {:>7} │ {:>6.2} MB │ {:>6.2} MB │ {:>5.1}%  │ {:>6.2} ms │ {:>6.2} ms │ {:>5.2}x  │ {:>5.1} t/s  │ {:>5.1} t/s  │ {:>5.2}x  │",
            ctx, lkv, gkv, -kv_save, lp, gp, pf_gain, ld, gd, dc_gain
        );
    }
    println!("└─────────┴───────────┴───────────┴─────────┴───────────┴───────────┴─────────┴────────────┴────────────┴─────────┘");
}
