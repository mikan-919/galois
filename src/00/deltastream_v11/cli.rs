#[allow(unused_imports)]
use super::*;

pub fn run_ds11_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("help");
    if sub == "help" || sub == "--help" || sub == "-h" {
        print_ds11_help();
        return;
    }

    let mut seconds = 30.0f64;
    let mut steps_opt: Option<usize> = None;
    let mut dim_opt: Option<usize> = None;
    let mut heads_opt: Option<usize> = None;
    let mut layers_opt: Option<usize> = None;
    let mut seq_len = 512usize;
    let mut batch_opt: Option<usize> = None;
    let mut lr = 2.0e-3f32;
    let mut seed = 42u64;
    let mut eval_lens = vec![512usize, 2048, 8192, 16384, 32768];
    let mut train_path = "/home/nixos/.hyph/data/train.bin".to_string();
    let mut val_path = "/home/nixos/.hyph/data/val.bin".to_string();
    let mut json_out: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => {
                seconds = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps_opt = Some(args[i + 1].parse().unwrap());
                i += 2;
            }
            "--dim" if i + 1 < args.len() => {
                dim_opt = Some(args[i + 1].parse().unwrap());
                i += 2;
            }
            "--heads" if i + 1 < args.len() => {
                heads_opt = Some(args[i + 1].parse().unwrap());
                i += 2;
            }
            "--layers" if i + 1 < args.len() => {
                layers_opt = Some(args[i + 1].parse().unwrap());
                i += 2;
            }
            "--seq-len" if i + 1 < args.len() => {
                seq_len = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch_opt = Some(args[i + 1].parse().unwrap());
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                lr = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--eval-lens" if i + 1 < args.len() => {
                eval_lens = args[i + 1]
                    .split(',')
                    .filter_map(|s| s.trim().parse().ok())
                    .collect();
                i += 2;
            }
            "--train" if i + 1 < args.len() => {
                train_path = args[i + 1].clone();
                i += 2;
            }
            "--val" if i + 1 < args.len() => {
                val_path = args[i + 1].clone();
                i += 2;
            }
            "--json" if i + 1 < args.len() => {
                json_out = Some(args[i + 1].clone());
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    match sub {
        "verify" => run_verify_suite(),
        "lm" => {
            let d = dim_opt.unwrap_or(256);
            let h = heads_opt.unwrap_or(4);
            let l = layers_opt.unwrap_or(6);
            let b = batch_opt.unwrap_or((4096 / seq_len).max(1));
            let rows = run_lm_comparison(
                &train_path,
                &val_path,
                seconds,
                steps_opt,
                d,
                h,
                l,
                seq_len,
                b,
                lr,
                &eval_lens,
                seed,
            );
            if let Some(ref jp) = json_out {
                write_lm_json(jp, &rows, d, h, l, seq_len, b, seconds, steps_opt);
            }
        }
        "mqar" => {
            let s_2tok = steps_opt.map(|s| s.min(600)).unwrap_or(600);
            let s_hard = steps_opt.unwrap_or(1000);
            run_mqar_comparison(s_2tok, s_hard, seed);
        }
        "z-chase" => {
            let st = steps_opt.unwrap_or(700);
            run_z_chase_comparison(st, seed);
        }
        "s3" => {
            let st = steps_opt.unwrap_or(1500);
            run_s3_comparison(st, seed);
        }
        "profile" => {
            let d = dim_opt.unwrap_or(512);
            let h = heads_opt.unwrap_or(8);
            let l = layers_opt.unwrap_or(16);
            run_profile_comparison(d, h, l, &eval_lens, 3);
        }
        "all" => {
            run_verify_suite();
            let d = dim_opt.unwrap_or(256);
            let h = heads_opt.unwrap_or(4);
            let l = layers_opt.unwrap_or(6);
            let b = batch_opt.unwrap_or((4096 / seq_len).max(1));
            let rows = run_lm_comparison(
                &train_path,
                &val_path,
                seconds,
                steps_opt,
                d,
                h,
                l,
                seq_len,
                b,
                lr,
                &eval_lens,
                seed,
            );
            if let Some(ref jp) = json_out {
                write_lm_json(jp, &rows, d, h, l, seq_len, b, seconds, steps_opt);
            }
            run_mqar_comparison(900, 700, seed);
            run_z_chase_comparison(650, seed);
            run_s3_comparison(1500, seed);
            run_profile_comparison(512, 8, 16, &[512, 2048, 8192, 16384, 32768], 3);
        }
        _ => print_ds11_help(),
    }
}

pub(crate) fn write_lm_json(
    path: &str,
    rows: &[LmBenchRow],
    dim: usize,
    n_heads: usize,
    n_layers: usize,
    seq_len: usize,
    batch: usize,
    seconds: f64,
    steps_opt: Option<usize>,
) {
    if let Some(parent) = std::path::Path::new(path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!("  \"zenodo_doi\": \"10.5281/zenodo.25110505\",\n"));
    s.push_str(&format!(
        "  \"dim\": {}, \"n_heads\": {}, \"n_layers\": {}, \"seq_len\": {}, \"batch\": {},\n",
        dim, n_heads, n_layers, seq_len, batch
    ));
    s.push_str(&format!(
        "  \"seconds\": {:.2}, \"fixed_steps\": {},\n",
        seconds,
        steps_opt
            .map(|v| v.to_string())
            .unwrap_or_else(|| "null".to_string())
    ));
    s.push_str("  \"models\": [\n");
    for (i, r) in rows.iter().enumerate() {
        let ex: Vec<String> = r
            .extrap_bpb
            .iter()
            .map(|(l, v)| format!("\"{}\": {:.4}", l, v))
            .collect();
        s.push_str(&format!(
            "    {{\"name\": \"{}\", \"params_m\": {:.3}, \"state_kb_bf16\": {:.2}, \"steps\": {}, \"bytes_per_s\": {:.1}, \"val_bpb\": {:.4}, \"delta_vs_base\": {:.4}, \"extrap_bpb\": {{{}}}}}",
            r.name, r.params_m, r.state_kb_bf16, r.steps, r.bytes_per_s, r.val_bpb, r.delta_vs_base, ex.join(", ")
        ));
        if i + 1 < rows.len() {
            s.push(',');
        }
        s.push('\n');
    }
    s.push_str("  ]\n}\n");
    let _ = fs::write(path, s);
}
