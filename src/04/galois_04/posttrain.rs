//! Galois-04 Stage-2 Response-Masked Chat SFT, Stage-3 Step-0 Precomputed-Reference DPO,
//! and RFC-3629 UTF-8-DFA Conversational Decoder (`galois 04 sft | dpo | chat`).
//!
//! Strict Data Provenance: Trains exclusively on permissively licensed open datasets
//! (`llm-jp/magpie-sft-v1.0` Apache-2.0, `0.0%` closed-LLM synthetic text).

use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::backend::{self, Rng};
use crate::v02::galois_02::cutter::UTF8_DFA;
use crate::v02::galois_02::posttrain::extract_jsonl_field_pub;

use super::ckpt::{load_g04_checkpoint, save_g04_checkpoint, G04CkptMeta};
use super::engine::Galois04Engine;
use super::spec::Galois04Config;
use super::types::IceHierarchyTape;

#[derive(Clone, Debug)]
pub struct G04SftExample {
    pub seq: Vec<u8>,
    pub prompt_len: usize,
}

#[derive(Clone, Debug)]
pub struct G04DpoPair {
    pub chosen_seq: Vec<u8>,
    pub rejected_seq: Vec<u8>,
    pub prompt_len: usize,
}

pub fn load_sft_jsonl(path: &Path, max_seq_bytes: usize) -> Vec<G04SftExample> {
    let raw = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {}", path.display(), e));
    let mut out = Vec::new();
    for line in raw.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let (Some(p), Some(r)) = (
            extract_jsonl_field_pub(l, "prompt"),
            extract_jsonl_field_pub(l, "response"),
        ) {
            let pb = p.as_bytes();
            let rb = r.as_bytes();
            if !pb.is_empty() && rb.len() >= 8 && pb.len() + rb.len() <= max_seq_bytes {
                let mut seq = Vec::with_capacity(pb.len() + rb.len());
                seq.extend_from_slice(pb);
                seq.extend_from_slice(rb);
                out.push(G04SftExample {
                    seq,
                    prompt_len: pb.len(),
                });
            }
        }
    }
    assert!(
        !out.is_empty(),
        "No valid SFT examples in {}",
        path.display()
    );
    out
}

pub fn load_dpo_jsonl(path: &Path, max_seq_bytes: usize) -> Vec<G04DpoPair> {
    let raw = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {}", path.display(), e));
    let mut out = Vec::new();
    for line in raw.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let (Some(p), Some(ch), Some(rj)) = (
            extract_jsonl_field_pub(l, "prompt"),
            extract_jsonl_field_pub(l, "chosen"),
            extract_jsonl_field_pub(l, "rejected"),
        ) {
            let pb = p.as_bytes();
            let cb = ch.as_bytes();
            let rb = rj.as_bytes();
            if !pb.is_empty()
                && cb.len() >= 8
                && rb.len() >= 8
                && pb.len() + cb.len() <= max_seq_bytes
                && pb.len() + rb.len() <= max_seq_bytes
            {
                let mut c_seq = Vec::with_capacity(pb.len() + cb.len());
                c_seq.extend_from_slice(pb);
                c_seq.extend_from_slice(cb);
                let mut r_seq = Vec::with_capacity(pb.len() + rb.len());
                r_seq.extend_from_slice(pb);
                r_seq.extend_from_slice(rb);
                out.push(G04DpoPair {
                    chosen_seq: c_seq,
                    rejected_seq: r_seq,
                    prompt_len: pb.len(),
                });
            }
        }
    }
    assert!(!out.is_empty(), "No valid DPO pairs in {}", path.display());
    out
}

#[inline]
pub(crate) fn cosine_schedule(
    step: usize,
    total: usize,
    warmup: usize,
    max_lr: f32,
    min_lr: f32,
) -> f32 {
    if warmup > 0 && step <= warmup {
        return max_lr * ((step as f32) / (warmup as f32)).max(0.05);
    }
    let span = total.saturating_sub(warmup).max(1);
    let prog = ((step.saturating_sub(warmup)) as f32 / (span as f32)).clamp(0.0, 1.0);
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * prog).cos())
}

pub(crate) fn append_dash_metric(
    metrics_path: &Path,
    step: usize,
    bytes_seen: u64,
    train_bpb: f64,
    val_bpb: Option<f64>,
    lr_muon: f32,
    gnorm: f32,
    arl_depth: f32,
) {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Ok(mut mf) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(metrics_path)
    {
        let val_str = val_bpb
            .map(|v| format!("{v:.6}"))
            .unwrap_or_else(|| "null".to_string());
        let _ = writeln!(
            mf,
            "{{\"step\":{},\"ts\":{},\"bytes_seen\":{},\"train_bpb\":{:.6},\"val_bpb\":{},\"lr_muon\":{:.6e},\"grad_norm\":{:.4},\"arl_depth\":{:.3}}}",
            step, ts, bytes_seen, train_bpb, val_str, lr_muon, gnorm, arl_depth
        );
    }
}

/// Builds `(byte_mults, word_mults, phrase_mults)` masking out prompt spans (`0..prompt_len[b]`)
/// and weighting response bytes by `inv_total_resp` (multiplying by `nb` to cancel `De-ICE`'s `1/nb`).
pub(crate) fn build_sft_masked_multipliers(
    tape: &IceHierarchyTape,
    prompt_lens: &[usize],
    inv_total_resp: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let nb = tape.raw_bytes.len();
    let nw = tape.word_spans.len();
    let np = tape.phrase_spans.len();
    let scale = (nb as f32) * inv_total_resp;

    let mut byte_mults = vec![0.0f32; nb];
    let mut resp_starts = vec![0usize; tape.n_seqs];
    for b in 0..tape.n_seqs {
        let s0 = tape.seq_byte_offs[b] as usize;
        let s1 = tape.seq_byte_offs[b + 1] as usize;
        let r0 = (s0 + prompt_lens[b]).min(s1);
        resp_starts[b] = r0;
        for slot in &mut byte_mults[r0..s1] {
            *slot = scale;
        }
    }

    let mut word_mults = vec![0.0f32; nw];
    for (w, ws) in tape.word_spans.iter().enumerate() {
        let b = if tape.n_seqs > 1 {
            tape.word_seq_ids[w] as usize
        } else {
            0
        };
        if ws.byte_start + ws.byte_len > resp_starts[b] {
            word_mults[w] = scale;
        }
    }

    let mut phrase_mults = vec![0.0f32; np];
    for (p, ps) in tape.phrase_spans.iter().enumerate() {
        let b = if tape.n_seqs > 1 {
            tape.phrase_seq_ids[p] as usize
        } else {
            0
        };
        if ps.byte_start + ps.byte_len > resp_starts[b] {
            phrase_mults[p] = scale;
        }
    }

    (byte_mults, word_mults, phrase_mults)
}

pub fn eval_sft_masked_bpb(
    eng: &mut Galois04Engine,
    val: &[G04SftExample],
    max_loops: usize,
    tau_exit: f32,
) -> (f64, f32) {
    let chunk_sz = if eng.cfg.d3_phrase >= 768 { 8 } else { 16 };
    let mut tot_nll = 0.0f64;
    let mut tot_resp_b = 0usize;
    let mut depth_acc = 0.0f64;
    let mut n_chunks = 0usize;

    for chunk in val.chunks(chunk_sz) {
        let slices: Vec<&[u8]> = chunk.iter().map(|e| e.seq.as_slice()).collect();
        let (offs, nlls, depth) = eng.forward_custom_weighted_batch(
            &slices,
            max_loops,
            tau_exit,
            false,
            false,
            |_, _| None,
        );
        depth_acc += depth as f64;
        n_chunks += 1;
        for (i, ex) in chunk.iter().enumerate() {
            let s0 = offs[i] as usize;
            let s1 = offs[i + 1] as usize;
            let r0 = (s0 + ex.prompt_len).min(s1);
            for &v in &nlls[r0..s1] {
                tot_nll += v as f64;
                tot_resp_b += 1;
            }
        }
    }
    let bpb = tot_nll / ((tot_resp_b.max(1) as f64) * std::f64::consts::LN_2);
    let mean_d = (depth_acc / (n_chunks.max(1) as f64)) as f32;
    (bpb, mean_d)
}

pub fn compute_seq_resp_nlls(
    eng: &mut Galois04Engine,
    seqs: &[&[u8]],
    prompt_lens: &[usize],
    max_loops: usize,
    tau_exit: f32,
) -> Vec<(f64, usize)> {
    let chunk_sz = if eng.cfg.d3_phrase >= 768 { 8 } else { 16 };
    let mut out = Vec::with_capacity(seqs.len());
    for (c_idx, sub_seqs) in seqs.chunks(chunk_sz).enumerate() {
        let p_off = c_idx * chunk_sz;
        let sub_plens = &prompt_lens[p_off..p_off + sub_seqs.len()];
        let (offs, nlls, _) = eng.forward_custom_weighted_batch(
            sub_seqs,
            max_loops,
            tau_exit,
            false,
            false,
            |_, _| None,
        );
        for i in 0..sub_seqs.len() {
            let s0 = offs[i] as usize;
            let s1 = offs[i + 1] as usize;
            let r0 = (s0 + sub_plens[i]).min(s1);
            let sum: f64 = nlls[r0..s1].iter().map(|&v| v as f64).sum();
            out.push((sum, (s1 - r0).max(1)));
        }
    }
    out
}

pub fn run_sft_cli(args: &[String]) {
    let mut preset = "base-200m".to_string();
    let mut base_ckpt =
        PathBuf::from("checkpoints_galois_04/runs/base-200m/s1b_cooldown_from_63940/best.g04.ckpt");
    if !base_ckpt.exists() {
        base_ckpt = PathBuf::from(
            "checkpoints_galois_04/runs/base-200m/s1a_chinchilla_v3_swa_toll/best.g04.ckpt",
        );
    }
    let mut train_path =
        PathBuf::from("data/galois_03/s2_sft/galois04_magpie_clean_sft_train.jsonl");
    let mut val_path = PathBuf::from("data/galois_03/s2_sft/galois04_magpie_clean_sft_val.jsonl");
    let mut out_dir = PathBuf::from("checkpoints_galois_04/runs/base-200m/s2_sft_magpie_clean");
    let mut steps = 600usize;
    let mut batch_size = 16usize;
    let mut max_seq_bytes = 2048usize;
    let mut max_lr_muon = 3.0e-4f32;
    let mut max_lr_vec = 1.0e-4f32;
    let mut tau_exit = 0.50f32;
    let mut explicit_lr_vec = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--base-ckpt" | "--resume" if i + 1 < args.len() => {
                base_ckpt = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--train" if i + 1 < args.len() => {
                train_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--val" if i + 1 < args.len() => {
                val_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps = args[i + 1].parse().unwrap_or(steps);
                i += 2;
            }
            "--batch" | "--batch-size" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().unwrap_or(batch_size).max(1);
                i += 2;
            }
            "--max-bytes" if i + 1 < args.len() => {
                max_seq_bytes = args[i + 1].parse().unwrap_or(max_seq_bytes).max(128);
                i += 2;
            }
            "--lr" | "--lr-muon" if i + 1 < args.len() => {
                max_lr_muon = args[i + 1].parse().unwrap_or(max_lr_muon);
                i += 2;
            }
            "--lr-vec" if i + 1 < args.len() => {
                max_lr_vec = args[i + 1].parse().unwrap_or(max_lr_vec);
                explicit_lr_vec = true;
                i += 2;
            }
            "--tau" | "--tau-exit" if i + 1 < args.len() => {
                tau_exit = args[i + 1].parse().unwrap_or(tau_exit);
                i += 2;
            }
            _ => i += 1,
        }
    }
    if !explicit_lr_vec {
        max_lr_vec = max_lr_muon * 0.35;
    }

    fs::create_dir_all(&out_dir).expect("create sft out_dir");
    let train_data = load_sft_jsonl(&train_path, max_seq_bytes);
    let val_data = load_sft_jsonl(&val_path, max_seq_bytes);

    let cfg = Galois04Config::from_preset(&preset).expect("unknown Galois-04 preset");
    let mut eng = Galois04Engine::new(cfg.clone(), 0x2026_0402);
    let base_meta = load_g04_checkpoint(&base_ckpt, &mut eng)
        .unwrap_or_else(|e| panic!("load base checkpoint {}: {e}", base_ckpt.display()));
    eng.reset_optimizer_moments();

    let r_loops = cfg.max_arl_loops_train.max(cfg.min_arl_loops);
    let micro_bsz = if cfg.d3_phrase >= 768 {
        batch_size.min(8).max(1)
    } else {
        batch_size.max(1)
    };

    let (init_bpb, init_depth) = eval_sft_masked_bpb(&mut eng, &val_data, r_loops, tau_exit);
    println!(
        "[Galois-04 SFT] Loaded '{}' (preset={}, base_step={}, base_val_bpb={:.4}, R={}..{}, micro_bsz={}) | train={} val={} | Step-0 Resp Val BPB = {:.5} (ARL={:.2})",
        base_ckpt.display(),
        cfg.preset,
        base_meta.step,
        base_meta.best_val_bpb,
        cfg.min_arl_loops,
        r_loops,
        micro_bsz,
        train_data.len(),
        val_data.len(),
        init_bpb,
        init_depth
    );

    let mut best_val = init_bpb;
    let mut bytes_seen = base_meta.bytes_seen;
    let best_path = out_dir.join("best.g04.ckpt");
    let latest_path = out_dir.join("latest.g04.ckpt");
    let metrics_path = out_dir.join("metrics.jsonl");
    let init_meta = G04CkptMeta {
        preset: cfg.preset.to_string(),
        step: 0,
        bytes_seen,
        best_val_bpb: best_val as f32,
    };
    save_g04_checkpoint(&best_path, &mut eng, &init_meta).expect("save initial best SFT ckpt");

    let mut rng = Rng::new(20261224);
    let mut order: Vec<usize> = (0..train_data.len()).collect();
    let mut cursor = train_data.len();
    let t0 = Instant::now();
    let warmup = (steps / 12).max(20);
    let eval_every = (steps / 10).max(25);
    let log_every = 20usize;

    for step in 1..=steps {
        if cursor + batch_size > order.len() {
            for k in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (k + 1);
                order.swap(k, j);
            }
            cursor = 0;
        }
        let batch_ex: Vec<&G04SftExample> = order[cursor..cursor + batch_size]
            .iter()
            .map(|&idx| &train_data[idx])
            .collect();
        cursor += batch_size;

        let total_resp_bytes: usize = batch_ex
            .iter()
            .map(|e| e.seq.len().saturating_sub(e.prompt_len))
            .sum::<usize>()
            .max(1);
        let inv_total_resp = 1.0f32 / (total_resp_bytes as f32);

        eng.zero_grad();
        let mut step_resp_nll = 0.0f64;
        let mut step_resp_b = 0usize;
        let mut step_all_b = 0usize;
        let mut depth_sum = 0.0f32;
        let mut n_micro = 0usize;

        for sub_ex in batch_ex.chunks(micro_bsz) {
            let slices: Vec<&[u8]> = sub_ex.iter().map(|e| e.seq.as_slice()).collect();
            let prompt_lens: Vec<usize> = sub_ex.iter().map(|e| e.prompt_len).collect();
            step_all_b += slices.iter().map(|s| s.len()).sum::<usize>();

            let (_, _, d_micro) = eng.forward_custom_weighted_batch(
                &slices,
                r_loops,
                tau_exit,
                true,
                true,
                |tape, nlls| {
                    for (b, &plen) in prompt_lens.iter().enumerate() {
                        let s0 = tape.seq_byte_offs[b] as usize;
                        let s1 = tape.seq_byte_offs[b + 1] as usize;
                        let r0 = (s0 + plen).min(s1);
                        for &v in &nlls[r0..s1] {
                            step_resp_nll += v as f64;
                            step_resp_b += 1;
                        }
                    }
                    Some(build_sft_masked_multipliers(
                        tape,
                        &prompt_lens,
                        inv_total_resp,
                    ))
                },
            );
            depth_sum += d_micro;
            n_micro += 1;
        }

        let lr_muon = cosine_schedule(step, steps, warmup, max_lr_muon, max_lr_muon * 0.10);
        let lr_vec = cosine_schedule(step, steps, warmup, max_lr_vec, max_lr_vec * 0.10);
        let gnorm = eng.step_optimizers(lr_muon, lr_vec, 0.01, 1.0, 1.0);
        backend::sync();

        bytes_seen += step_all_b as u64;
        let tr_bpb = step_resp_nll / ((step_resp_b.max(1) as f64) * std::f64::consts::LN_2);
        let mean_arl = depth_sum / (n_micro.max(1) as f32);

        let should_eval = step == 1 || step % eval_every == 0 || step == steps;
        let should_log = should_eval || step % log_every == 0;
        let mut logged_val: Option<f64> = None;

        if should_eval {
            let (va_bpb, va_arl) = eval_sft_masked_bpb(&mut eng, &val_data, r_loops, tau_exit);
            logged_val = Some(va_bpb);
            let is_best = va_bpb <= best_val;
            if is_best {
                best_val = va_bpb;
                let meta = G04CkptMeta {
                    preset: cfg.preset.to_string(),
                    step,
                    bytes_seen,
                    best_val_bpb: best_val as f32,
                };
                save_g04_checkpoint(&best_path, &mut eng, &meta).expect("save best SFT ckpt");
            }
            println!(
                "  [SFT {:4}/{:4}] {:5.1}s | lr={:.2e} | train_resp_bpb={:.4} | val_resp_bpb={:.5} (best={:.5}{}) | ARL={:.2}/{:.2} | |g|={:.3} | VRAM={:.0} MiB",
                step,
                steps,
                t0.elapsed().as_secs_f64(),
                lr_muon,
                tr_bpb,
                va_bpb,
                best_val,
                if is_best { " *" } else { "" },
                mean_arl,
                va_arl,
                gnorm,
                backend::vram_used_mb()
            );
        } else if should_log {
            println!(
                "  [SFT {:4}/{:4}] {:5.1}s | lr={:.2e} | train_resp_bpb={:.4} | ARL={:.2} | |g|={:.3}",
                step,
                steps,
                t0.elapsed().as_secs_f64(),
                lr_muon,
                tr_bpb,
                mean_arl,
                gnorm
            );
        }

        if should_log {
            append_dash_metric(
                &metrics_path,
                step,
                bytes_seen,
                tr_bpb,
                logged_val,
                lr_muon,
                gnorm,
                mean_arl,
            );
        }
    }

    let final_meta = G04CkptMeta {
        preset: cfg.preset.to_string(),
        step: steps,
        bytes_seen,
        best_val_bpb: best_val as f32,
    };
    save_g04_checkpoint(&latest_path, &mut eng, &final_meta).expect("save latest SFT ckpt");
    println!(
        "[Galois-04 SFT DONE in {:.1}s] Best Val Resp BPB = {:.5} (Step-0 was {:.5}) -> {}",
        t0.elapsed().as_secs_f64(),
        best_val,
        init_bpb,
        best_path.display()
    );
}

pub fn run_dpo_cli(args: &[String]) {
    let mut preset = "base-200m".to_string();
    let mut sft_ckpt =
        PathBuf::from("checkpoints_galois_04/runs/base-200m/s2_sft_magpie_clean/best.g04.ckpt");
    let mut train_path =
        PathBuf::from("data/galois_03/s3_dpo_rlvr/galois04_magpie_clean_dpo_train.jsonl");
    let mut val_path =
        PathBuf::from("data/galois_03/s3_dpo_rlvr/galois04_magpie_clean_dpo_val.jsonl");
    let mut out_dir = PathBuf::from("checkpoints_galois_04/runs/base-200m/s3_dpo_magpie_clean");
    let mut steps = 150usize;
    let mut pairs_per_step = 8usize;
    let mut max_seq_bytes = 2048usize;
    let mut max_lr_muon = 2.5e-5f32;
    let mut max_lr_vec = 1.0e-5f32;
    let mut beta = 0.12f64;
    let mut sft_anchor = 0.35f64;
    let mut tau_exit = 0.50f32;
    let mut explicit_lr_vec = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--sft-ckpt" | "--base-ckpt" | "--resume" if i + 1 < args.len() => {
                sft_ckpt = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--train" if i + 1 < args.len() => {
                train_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--val" if i + 1 < args.len() => {
                val_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps = args[i + 1].parse().unwrap_or(steps);
                i += 2;
            }
            "--pairs-per-step" if i + 1 < args.len() => {
                pairs_per_step = args[i + 1].parse().unwrap_or(pairs_per_step).max(1);
                i += 2;
            }
            "--max-bytes" if i + 1 < args.len() => {
                max_seq_bytes = args[i + 1].parse().unwrap_or(max_seq_bytes).max(128);
                i += 2;
            }
            "--lr" | "--lr-muon" if i + 1 < args.len() => {
                max_lr_muon = args[i + 1].parse().unwrap_or(max_lr_muon);
                i += 2;
            }
            "--lr-vec" if i + 1 < args.len() => {
                max_lr_vec = args[i + 1].parse().unwrap_or(max_lr_vec);
                explicit_lr_vec = true;
                i += 2;
            }
            "--beta" if i + 1 < args.len() => {
                beta = args[i + 1].parse().unwrap_or(beta);
                i += 2;
            }
            "--sft-anchor" if i + 1 < args.len() => {
                sft_anchor = args[i + 1].parse().unwrap_or(sft_anchor);
                i += 2;
            }
            "--tau" | "--tau-exit" if i + 1 < args.len() => {
                tau_exit = args[i + 1].parse().unwrap_or(tau_exit);
                i += 2;
            }
            _ => i += 1,
        }
    }
    if !explicit_lr_vec {
        max_lr_vec = max_lr_muon * 0.40;
    }

    fs::create_dir_all(&out_dir).expect("create dpo out_dir");
    let train_pairs = load_dpo_jsonl(&train_path, max_seq_bytes);
    let val_pairs = load_dpo_jsonl(&val_path, max_seq_bytes);

    let cfg = Galois04Config::from_preset(&preset).expect("unknown Galois-04 preset");
    let mut eng = Galois04Engine::new(cfg.clone(), 0x2026_0403);
    let base_meta = load_g04_checkpoint(&sft_ckpt, &mut eng)
        .unwrap_or_else(|e| panic!("load SFT checkpoint {}: {e}", sft_ckpt.display()));
    // Disable unsigned ARL-Toll surprise ranking during signed DPO preference updates
    eng.stage3.arl_toll_scale = 0.0;

    let r_loops = cfg.max_arl_loops_train.max(cfg.min_arl_loops);
    let pair_chunk = if cfg.d3_phrase >= 768 {
        pairs_per_step.min(4).max(1)
    } else {
        pairs_per_step.min(8).max(1)
    };

    // Step-0 Reference NLL Precomputation (saves ~1.6 GiB duplicate reference model VRAM & 2x wall-clock!)
    let t_ref = Instant::now();
    let mut val_ref_nlls: Vec<(f64, f64)> = Vec::with_capacity(val_pairs.len());
    let mut ch_nll0 = 0.0f64;
    let mut ch_bytes0 = 0usize;
    for chunk in val_pairs.chunks(4) {
        let mut seqs = Vec::with_capacity(chunk.len() * 2);
        let mut plens = Vec::with_capacity(chunk.len() * 2);
        for p in chunk {
            seqs.push(p.chosen_seq.as_slice());
            plens.push(p.prompt_len);
            seqs.push(p.rejected_seq.as_slice());
            plens.push(p.prompt_len);
        }
        let res = compute_seq_resp_nlls(&mut eng, &seqs, &plens, r_loops, tau_exit);
        for k in 0..chunk.len() {
            let (nw, lw) = res[2 * k];
            let (nl, _) = res[2 * k + 1];
            val_ref_nlls.push((nw, nl));
            ch_nll0 += nw;
            ch_bytes0 += lw;
        }
    }

    let mut train_ref_nlls: Vec<(f64, f64)> = Vec::with_capacity(train_pairs.len());
    for chunk in train_pairs.chunks(4) {
        let mut seqs = Vec::with_capacity(chunk.len() * 2);
        let mut plens = Vec::with_capacity(chunk.len() * 2);
        for p in chunk {
            seqs.push(p.chosen_seq.as_slice());
            plens.push(p.prompt_len);
            seqs.push(p.rejected_seq.as_slice());
            plens.push(p.prompt_len);
        }
        let res = compute_seq_resp_nlls(&mut eng, &seqs, &plens, r_loops, tau_exit);
        for k in 0..chunk.len() {
            train_ref_nlls.push((res[2 * k].0, res[2 * k + 1].0));
        }
    }
    backend::clear_pool();
    eng.reset_optimizer_moments();

    let eval_dpo = |m: &mut Galois04Engine| -> (f64, f64, f64) {
        let mut wins = 0usize;
        let mut margin_sum = 0.0f64;
        let mut ch_nll = 0.0f64;
        let mut ch_bytes = 0usize;
        let mut base = 0usize;
        for chunk in val_pairs.chunks(4) {
            let mut seqs = Vec::with_capacity(chunk.len() * 2);
            let mut plens = Vec::with_capacity(chunk.len() * 2);
            for p in chunk {
                seqs.push(p.chosen_seq.as_slice());
                plens.push(p.prompt_len);
                seqs.push(p.rejected_seq.as_slice());
                plens.push(p.prompt_len);
            }
            let res = compute_seq_resp_nlls(m, &seqs, &plens, r_loops, tau_exit);
            for k in 0..chunk.len() {
                let (nll_w, len_w) = res[2 * k];
                let (nll_l, len_l) = res[2 * k + 1];
                let (ref_w, ref_l) = val_ref_nlls[base + k];
                let dw = (-nll_w - (-ref_w)) / (len_w.max(1) as f64);
                let dl = (-nll_l - (-ref_l)) / (len_l.max(1) as f64);
                let margin = beta * 12.0 * (dw - dl);
                if margin > 0.0 {
                    wins += 1;
                }
                margin_sum += margin;
                ch_nll += nll_w;
                ch_bytes += len_w;
            }
            base += chunk.len();
        }
        (
            100.0 * (wins as f64) / (val_pairs.len().max(1) as f64),
            margin_sum / (val_pairs.len().max(1) as f64),
            ch_nll / ((ch_bytes.max(1) as f64) * std::f64::consts::LN_2),
        )
    };

    let ch_bpb0 = ch_nll0 / ((ch_bytes0.max(1) as f64) * std::f64::consts::LN_2);
    println!(
        "[Galois-04 DPO] Loaded '{}' (preset={}, R={}..{}, pair_chunk={}) | Precomputed {}+{} ref pairs in {:.1}s | Step-0 ChosenBPB={:.5}",
        sft_ckpt.display(),
        cfg.preset,
        cfg.min_arl_loops,
        r_loops,
        pair_chunk,
        train_pairs.len(),
        val_pairs.len(),
        t_ref.elapsed().as_secs_f64(),
        ch_bpb0
    );

    let best_path = out_dir.join("best.g04.ckpt");
    let latest_path = out_dir.join("latest.g04.ckpt");
    let metrics_path = out_dir.join("metrics.jsonl");
    let mut bytes_seen = base_meta.bytes_seen;
    let init_meta = G04CkptMeta {
        preset: cfg.preset.to_string(),
        step: 0,
        bytes_seen,
        best_val_bpb: ch_bpb0 as f32,
    };
    save_g04_checkpoint(&best_path, &mut eng, &init_meta).expect("save initial best DPO ckpt");
    let mut best_score = 0.0f64;
    let mut best_ch_bpb = ch_bpb0;

    let mut rng = Rng::new(20261225);
    let mut order: Vec<usize> = (0..train_pairs.len()).collect();
    let mut cursor = train_pairs.len();
    let t0 = Instant::now();
    let warmup = (steps / 10).max(12);
    let eval_every = (steps / 5).max(20);

    for step in 1..=steps {
        if cursor + pairs_per_step > order.len() {
            for k in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (k + 1);
                order.swap(k, j);
            }
            cursor = 0;
        }
        let batch_indices: Vec<usize> = order[cursor..cursor + pairs_per_step].to_vec();
        cursor += pairs_per_step;

        eng.zero_grad();
        let mut step_dpo_loss = 0.0f64;
        let mut step_ch_nll = 0.0f64;
        let mut step_ch_b = 0usize;
        let mut step_all_b = 0usize;
        let mut depth_sum = 0.0f32;
        let mut n_micro = 0usize;
        let inv_p = 1.0f64 / (pairs_per_step as f64);

        for sub_indices in batch_indices.chunks(pair_chunk) {
            let mut seqs = Vec::with_capacity(sub_indices.len() * 2);
            let mut plens = Vec::with_capacity(sub_indices.len() * 2);
            let mut sub_refs = Vec::with_capacity(sub_indices.len());
            for &idx in sub_indices {
                let p = &train_pairs[idx];
                seqs.push(p.chosen_seq.as_slice());
                plens.push(p.prompt_len);
                seqs.push(p.rejected_seq.as_slice());
                plens.push(p.prompt_len);
                sub_refs.push(train_ref_nlls[idx]);
                step_all_b += p.chosen_seq.len() + p.rejected_seq.len();
            }

            let (_, _, d_micro) = eng.forward_custom_weighted_batch(
                &seqs,
                r_loops,
                tau_exit,
                false,
                true,
                |tape, nlls| {
                    let nb = tape.raw_bytes.len();
                    let nw = tape.word_spans.len();
                    let np = tape.phrase_spans.len();
                    let nb_f = nb as f32;
                    let mut byte_mults = vec![0.0f32; nb];
                    let mut chosen_resp_starts = vec![usize::MAX; tape.n_seqs];
                    let mut chosen_anchor_scales = vec![0.0f32; tape.n_seqs];

                    for k in 0..sub_indices.len() {
                        let cw0 = tape.seq_byte_offs[2 * k] as usize;
                        let cw1 = tape.seq_byte_offs[2 * k + 1] as usize;
                        let cl0 = tape.seq_byte_offs[2 * k + 1] as usize;
                        let cl1 = tape.seq_byte_offs[2 * k + 2] as usize;
                        let rw0 = (cw0 + plens[2 * k]).min(cw1);
                        let rl0 = (cl0 + plens[2 * k + 1]).min(cl1);

                        let nll_w: f64 = nlls[rw0..cw1].iter().map(|&v| v as f64).sum();
                        let nll_l: f64 = nlls[rl0..cl1].iter().map(|&v| v as f64).sum();
                        let len_w = (cw1 - rw0).max(1) as f64;
                        let len_l = (cl1 - rl0).max(1) as f64;
                        let (ref_w, ref_l) = sub_refs[k];

                        step_ch_nll += nll_w;
                        step_ch_b += cw1 - rw0;

                        // Length-normalized log-ratio DPO (~12 B/phrase scale) + Chosen-NLL anchor
                        let dw = (-nll_w - (-ref_w)) / len_w;
                        let dl = (-nll_l - (-ref_l)) / len_l;
                        let margin = beta * 12.0 * (dw - dl);
                        let sig_neg = 1.0 / (1.0 + margin.exp());
                        step_dpo_loss += (-margin).exp().ln_1p() * inv_p;

                        let w_pos = (inv_p * (beta * 12.0 * sig_neg + sft_anchor) / len_w) as f32;
                        let w_neg = (-inv_p * (beta * 12.0 * sig_neg) / len_l) as f32;
                        for slot in &mut byte_mults[rw0..cw1] {
                            *slot = nb_f * w_pos;
                        }
                        for slot in &mut byte_mults[rl0..cl1] {
                            *slot = nb_f * w_neg;
                        }

                        chosen_resp_starts[2 * k] = rw0;
                        chosen_anchor_scales[2 * k] = nb_f * ((inv_p * sft_anchor / len_w) as f32);
                    }

                    // Anchor De-ICE word/phrase length heads strictly on chosen response spans (`0.0` on rejected)
                    let mut word_mults = vec![0.0f32; nw];
                    for (w, ws) in tape.word_spans.iter().enumerate() {
                        let b = if tape.n_seqs > 1 {
                            tape.word_seq_ids[w] as usize
                        } else {
                            0
                        };
                        if ws.byte_start + ws.byte_len > chosen_resp_starts[b] {
                            word_mults[w] = chosen_anchor_scales[b];
                        }
                    }
                    let mut phrase_mults = vec![0.0f32; np];
                    for (p, ps) in tape.phrase_spans.iter().enumerate() {
                        let b = if tape.n_seqs > 1 {
                            tape.phrase_seq_ids[p] as usize
                        } else {
                            0
                        };
                        if ps.byte_start + ps.byte_len > chosen_resp_starts[b] {
                            phrase_mults[p] = chosen_anchor_scales[b];
                        }
                    }

                    Some((byte_mults, word_mults, phrase_mults))
                },
            );
            depth_sum += d_micro;
            n_micro += 1;
        }

        let lr_muon = cosine_schedule(step, steps, warmup, max_lr_muon, max_lr_muon * 0.15);
        let lr_vec = cosine_schedule(step, steps, warmup, max_lr_vec, max_lr_vec * 0.15);
        let gnorm = eng.step_optimizers(lr_muon, lr_vec, 0.005, 1.0, 1.0);
        backend::sync();

        bytes_seen += step_all_b as u64;
        let tr_ch_bpb = step_ch_nll / ((step_ch_b.max(1) as f64) * std::f64::consts::LN_2);
        let mean_arl = depth_sum / (n_micro.max(1) as f32);

        if step == 1 || step % eval_every == 0 || step == steps {
            let (acc, mar, ch_bpb) = eval_dpo(&mut eng);
            let score = acc - 40.0 * (ch_bpb - ch_bpb0).max(0.0);
            let is_best = score >= best_score;
            if is_best {
                best_score = score;
                best_ch_bpb = ch_bpb;
                let meta = G04CkptMeta {
                    preset: cfg.preset.to_string(),
                    step,
                    bytes_seen,
                    best_val_bpb: ch_bpb as f32,
                };
                save_g04_checkpoint(&best_path, &mut eng, &meta).expect("save best DPO ckpt");
            }
            println!(
                "  [DPO {:3}/{:3}] {:5.1}s | lr={:.2e} | dpo_loss={:.4} | Val PrefAcc={:5.1}% Margin={:+.4} ChosenBPB={:.5}{} | ARL={:.2} | |g|={:.3}",
                step,
                steps,
                t0.elapsed().as_secs_f64(),
                lr_muon,
                step_dpo_loss,
                acc,
                mar,
                ch_bpb,
                if is_best { " *" } else { "" },
                mean_arl,
                gnorm
            );
            append_dash_metric(
                &metrics_path,
                step,
                bytes_seen,
                tr_ch_bpb,
                Some(ch_bpb),
                lr_muon,
                gnorm,
                mean_arl,
            );
        }
    }

    let final_meta = G04CkptMeta {
        preset: cfg.preset.to_string(),
        step: steps,
        bytes_seen,
        best_val_bpb: best_ch_bpb as f32,
    };
    save_g04_checkpoint(&latest_path, &mut eng, &final_meta).expect("save latest DPO ckpt");
    println!(
        "[Galois-04 DPO DONE in {:.1}s] Best Chosen Val BPB = {:.5} (Step-0 was {:.5}) -> {}",
        t0.elapsed().as_secs_f64(),
        best_ch_bpb,
        ch_bpb0,
        best_path.display()
    );
}

fn count_subslice(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || haystack.len() < needle.len() {
        return 0;
    }
    haystack
        .windows(needle.len())
        .filter(|&w| w == needle)
        .count()
}

/// Generates a conversational reply via `n_rollouts` parallel RFC-3629 UTF-8-DFA rollouts
/// reranked by joint per-byte log-likelihood, `<|end|>` completion, and 0-loop cleanliness.
#[allow(clippy::too_many_arguments)]
pub fn generate_chat_reply(
    eng: &mut Galois04Engine,
    context: &[u8],
    max_new_bytes: usize,
    max_loops: usize,
    tau_exit: f32,
    temperature: f32,
    rep_penalty: f32,
    n_rollouts: usize,
    seed: u64,
) -> String {
    let k_roll = n_rollouts.clamp(1, 16);
    let max_ctx = 1024usize;
    let reply_start = context.len();

    let mut bufs: Vec<Vec<u8>> = (0..k_roll).map(|_| context.to_vec()).collect();
    let mut rngs: Vec<Rng> = (0..k_roll)
        .map(|k| Rng::new(seed.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))))
        .collect();
    let mut sum_logp = vec![0.0f64; k_roll];
    let mut gen_bytes = vec![0usize; k_roll];
    let mut finished_eos = vec![false; k_roll];
    let mut stopped_pos: Vec<Option<usize>> = vec![None; k_roll];

    for _step in 0..max_new_bytes {
        let mut active_k = Vec::new();
        let mut queries = Vec::new();
        let mut dfa_states = Vec::new();

        for k in 0..k_roll {
            if stopped_pos[k].is_some() {
                continue;
            }
            let b_ref = &bufs[k];
            let mut start = b_ref.len().saturating_sub(max_ctx);
            while start < b_ref.len() && (b_ref[start] & 0xC0) == 0x80 {
                start += 1;
            }
            let mut st = 0u8;
            for &b in &b_ref[start..] {
                st = UTF8_DFA.step(st, b);
            }
            let mut q = Vec::with_capacity(b_ref.len() - start + 1);
            q.extend_from_slice(&b_ref[start..]);
            q.push(b'a');
            active_k.push(k);
            queries.push(q);
            dfa_states.push(st);
        }
        if active_k.is_empty() {
            break;
        }

        let q_slices: Vec<&[u8]> = queries.iter().map(|v| v.as_slice()).collect();
        let lps = eng.forward_last_logprobs256_batch(&q_slices, max_loops, tau_exit);

        for (bi, &k) in active_k.iter().enumerate() {
            let st = dfa_states[bi];
            let raw_lp = &lps[bi];
            let reply_so_far = &bufs[k][reply_start..];
            let cur_str = String::from_utf8_lossy(reply_so_far);
            let trimmed = cur_str.trim_end();
            let incomplete_tail =
                trimmed.ends_with('：') || trimmed.ends_with(':') || trimmed.ends_with('、');
            let block_lt = st == 0 && (reply_so_far.len() < 18 || incomplete_tail);

            let mut cands: Vec<(u8, f32)> = (0u16..256)
                .filter_map(|b| {
                    let bu = b as u8;
                    if !UTF8_DFA.is_valid(st, bu) || (block_lt && bu == b'<') {
                        return None;
                    }
                    let mut sc = raw_lp[b as usize];
                    let tk = reply_so_far.len().min(8);
                    let mut probe = Vec::with_capacity(tk + 1);
                    probe.extend_from_slice(&reply_so_far[reply_so_far.len() - tk..]);
                    probe.push(bu);
                    if probe.len() >= 9 {
                        let n9 = count_subslice(reply_so_far, &probe[probe.len() - 9..]);
                        if n9 > 0 {
                            sc -= rep_penalty * 3.5 * (n9 as f32);
                        }
                    }
                    if probe.len() >= 6 {
                        let n6 = count_subslice(reply_so_far, &probe[probe.len() - 6..]);
                        if n6 > 0 {
                            sc -= rep_penalty * 1.6 * (n6 as f32);
                        }
                    }
                    Some((bu, sc))
                })
                .collect();

            if cands.is_empty() {
                stopped_pos[k] = Some(reply_so_far.len());
                continue;
            }

            let eff_t = if st != 0 {
                0.04
            } else if k == 0 && k_roll > 1 {
                temperature.min(0.22)
            } else {
                temperature.max(0.38)
            };
            let picked_b = if eff_t <= 0.05 {
                cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                cands[0].0
            } else {
                let inv_t = 1.0 / eff_t;
                let mx = cands
                    .iter()
                    .map(|c| c.1 * inv_t)
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for c in &mut cands {
                    c.1 = (c.1 * inv_t - mx).exp();
                    sum += c.1;
                }
                for c in &mut cands {
                    c.1 /= sum.max(1e-12);
                }
                cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let top_p = 0.86f32;
                let mut cum = 0.0f32;
                let mut keep = 0usize;
                for c in &cands {
                    cum += c.1;
                    keep += 1;
                    if cum >= top_p {
                        break;
                    }
                }
                let kept = &cands[..keep.max(1)];
                let u = rngs[k].uniform_f32() * cum.max(1e-12);
                let mut acc = 0.0f32;
                let mut ch = kept[0].0;
                for &(b, p) in kept {
                    acc += p;
                    if u <= acc {
                        ch = b;
                        break;
                    }
                }
                ch
            };

            bufs[k].push(picked_b);
            sum_logp[k] += raw_lp[picked_b as usize] as f64;
            gen_bytes[k] += 1;

            let gen = &bufs[k][reply_start..];
            if let Some(pos) = gen.windows(7).position(|w| w == b"<|end|>") {
                finished_eos[k] = true;
                stopped_pos[k] = Some(pos);
            } else if let Some(pos) = gen.windows(8).position(|w| w == b"<|user|>") {
                finished_eos[k] = false;
                stopped_pos[k] = Some(pos);
            }
        }
    }

    let mut best_reply = String::new();
    let mut best_rank = f64::NEG_INFINITY;
    for k in 0..k_roll {
        let gen = &bufs[k][reply_start..];
        let cut = stopped_pos[k].unwrap_or(gen.len());
        let mut valid_end = cut;
        while valid_end > 0 && std::str::from_utf8(&gen[..valid_end]).is_err() {
            valid_end -= 1;
        }
        let txt = String::from_utf8_lossy(&gen[..valid_end])
            .trim()
            .to_string();
        if txt.is_empty() {
            continue;
        }
        let mean_lp = sum_logp[k] / (gen_bytes[k].max(1) as f64);
        let eos_bonus = if finished_eos[k] { 0.35 } else { -0.45 };
        let b_txt = txt.as_bytes();
        let mut rep_hits = 0usize;
        if b_txt.len() >= 24 {
            for off in (0..b_txt.len() - 12).step_by(6) {
                let c = count_subslice(b_txt, &b_txt[off..off + 12]);
                if c > 1 {
                    rep_hits += c - 1;
                }
            }
        }
        let rank = mean_lp + eos_bonus - 0.30 * (rep_hits as f64);
        if rank > best_rank {
            best_rank = rank;
            best_reply = txt;
        }
    }
    best_reply
}

pub fn run_chat_cli(args: &[String]) {
    let mut preset = "base-200m".to_string();
    let mut ckpt =
        PathBuf::from("checkpoints_galois_04/runs/base-200m/s3_dpo_magpie_clean/best.g04.ckpt");
    if !ckpt.exists() {
        ckpt =
            PathBuf::from("checkpoints_galois_04/runs/base-200m/s2_sft_magpie_clean/best.g04.ckpt");
    }
    let mut temp = 0.40f32;
    let mut rep_pen = 1.20f32;
    let mut best_of = 4usize;
    let mut max_bytes = 320usize;
    let mut tau_exit = 0.50f32;
    let mut turns: Vec<String> = Vec::new();
    let mut reset_between = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--ckpt" if i + 1 < args.len() => {
                ckpt = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(temp);
                i += 2;
            }
            "--rep-penalty" if i + 1 < args.len() => {
                rep_pen = args[i + 1].parse().unwrap_or(rep_pen);
                i += 2;
            }
            "--best-of" | "--rollouts" if i + 1 < args.len() => {
                best_of = args[i + 1].parse().unwrap_or(best_of).max(1);
                i += 2;
            }
            "--bytes" | "--max-bytes" if i + 1 < args.len() => {
                max_bytes = args[i + 1].parse().unwrap_or(max_bytes).max(16);
                i += 2;
            }
            "--tau" | "--tau-exit" if i + 1 < args.len() => {
                tau_exit = args[i + 1].parse().unwrap_or(tau_exit);
                i += 2;
            }
            "--single" => {
                reset_between = true;
                i += 1;
            }
            "--turn" | "--prompt" if i + 1 < args.len() => {
                turns.push(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }

    let cfg = Galois04Config::from_preset(&preset).expect("unknown Galois-04 preset");
    let r_loops = cfg.max_arl_loops_eval.min(4).max(cfg.min_arl_loops);
    let mut eng = Galois04Engine::new(cfg.clone(), 0x2026_0404);
    let meta = load_g04_checkpoint(&ckpt, &mut eng)
        .unwrap_or_else(|e| panic!("load chat checkpoint {}: {e}", ckpt.display()));
    println!(
        "[Galois-04 Chat] Loaded '{}' (preset={}, step={}, best_val_bpb={:.4}, R={}..{})",
        ckpt.display(),
        cfg.preset,
        meta.step,
        meta.best_val_bpb,
        cfg.min_arl_loops,
        r_loops
    );

    let mut history: Vec<(String, String)> = Vec::new();
    let build_ctx = |hist: &[(String, String)], user_msg: &str| -> Vec<u8> {
        let mut s = String::new();
        let keep_from = hist.len().saturating_sub(2);
        for (u, a) in &hist[keep_from..] {
            s.push_str("<|user|>\n");
            s.push_str(u);
            s.push_str("\n<|assistant|>\n");
            s.push_str(a);
            s.push_str("<|end|>\n");
        }
        s.push_str("<|user|>\n");
        s.push_str(user_msg);
        s.push_str("\n<|assistant|>\n");
        s.into_bytes()
    };

    if !turns.is_empty() {
        for (ti, u_msg) in turns.iter().enumerate() {
            if reset_between {
                history.clear();
            }
            let ctx = build_ctx(&history, u_msg);
            let reply = generate_chat_reply(
                &mut eng,
                &ctx,
                max_bytes,
                r_loops,
                tau_exit,
                temp,
                rep_pen,
                best_of,
                20261224 + (ti as u64),
            );
            println!("User: {}\nAssistant: {}\n", u_msg, reply);
            history.push((u_msg.clone(), reply));
        }
        return;
    }

    println!("Interactive mode ready (`/reset` to clear context, `/quit` to exit):");
    let stdin = io::stdin();
    loop {
        print!("You> ");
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
            history.clear();
            println!("[context cleared]");
            continue;
        }
        let ctx = build_ctx(&history, msg);
        let reply = generate_chat_reply(
            &mut eng,
            &ctx,
            max_bytes,
            r_loops,
            tau_exit,
            temp,
            rep_pen,
            best_of,
            20261224 + (history.len() as u64),
        );
        println!("Galois-04> {}\n", reply);
        history.push((msg.to_string(), reply));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g04_sft_prompt_mask_and_dpo_step0_margin_and_improvement() {
        #[cfg(feature = "cuda")]
        let _guard = backend::cuda_test_lock();

        let mut cfg = Galois04Config::from_preset("mini").unwrap();
        cfg.d1_byte = 32;
        cfg.d2_word = 64;
        cfg.d3_phrase = 128;
        cfg.trunk_blocks = 1;
        cfg.n_heads = 4;
        cfg.head_dim = 32;
        cfg.moe_inter_dim = 192;
        cfg.zbt_slots = 32;
        cfg.zbt_protected_rank = 16;

        let mut eng = Galois04Engine::new(cfg.clone(), 0x5F70_2026);
        eng.stage3.arl_toll_scale = 0.0;
        let r_loops = cfg.max_arl_loops_train;

        let prompt = b"<|user|>\n\xE6\x97\xA5\xE6\x9C\xAC\n<|assistant|>\n";
        let chosen_resp = b"\xE6\x9D\xB1\xE4\xBA\xAC\xE3\x81\xA7\xE3\x81\x99\xE3\x80\x82<|end|>\n";
        let rejected_resp = b"zzzzzzzzzzzz<|end|>\n";

        let mut c_seq = prompt.to_vec();
        c_seq.extend_from_slice(chosen_resp);
        let mut r_seq = prompt.to_vec();
        r_seq.extend_from_slice(rejected_resp);

        let ex = G04SftExample {
            seq: c_seq.clone(),
            prompt_len: prompt.len(),
        };
        let (bpb_before, _) = eval_sft_masked_bpb(&mut eng, &[ex.clone()], r_loops, 0.50);
        for _ in 0..4 {
            eng.zero_grad();
            let inv_resp = 1.0f32 / (chosen_resp.len() as f32);
            let plens = [prompt.len()];
            eng.forward_custom_weighted_batch(
                &[c_seq.as_slice()],
                r_loops,
                0.50,
                true,
                true,
                |tape, _| Some(build_sft_masked_multipliers(tape, &plens, inv_resp)),
            );
            eng.step_optimizers(3e-3, 1e-3, 0.0, 1.0, 1.0);
        }
        let (bpb_after, _) = eval_sft_masked_bpb(&mut eng, &[ex], r_loops, 0.50);
        assert!(
            bpb_after < bpb_before,
            "SFT masked response BPB must decrease: {bpb_before:.4} -> {bpb_after:.4}"
        );

        // Verify exact Step-0 reference NLL match (`margin == 0.0`) and positive margin shift after DPO steps!
        eng.reset_optimizer_moments();
        let seqs = [c_seq.as_slice(), r_seq.as_slice()];
        let plens = [prompt.len(), prompt.len()];
        let ref_nlls = compute_seq_resp_nlls(&mut eng, &seqs, &plens, r_loops, 0.50);
        let (ref_w, len_w) = (ref_nlls[0].0, ref_nlls[0].1 as f64);
        let (ref_l, len_l) = (ref_nlls[1].0, ref_nlls[1].1 as f64);

        let cur0 = compute_seq_resp_nlls(&mut eng, &seqs, &plens, r_loops, 0.50);
        let margin0 = ((-cur0[0].0 + ref_w) / len_w) - ((-cur0[1].0 + ref_l) / len_l);
        assert!(
            margin0.abs() < 1e-6,
            "Step-0 DPO margin must be 0.0, got {margin0:.3e}"
        );

        let beta = 0.12f64;
        for _ in 0..3 {
            eng.zero_grad();
            eng.forward_custom_weighted_batch(&seqs, r_loops, 0.50, false, true, |tape, nlls| {
                let nb = tape.raw_bytes.len();
                let nb_f = nb as f32;
                let mut b_mult = vec![0.0f32; nb];
                let cw0 = tape.seq_byte_offs[0] as usize;
                let cw1 = tape.seq_byte_offs[1] as usize;
                let cl0 = tape.seq_byte_offs[1] as usize;
                let cl1 = tape.seq_byte_offs[2] as usize;
                let rw0 = cw0 + prompt.len();
                let rl0 = cl0 + prompt.len();
                let nw_cur: f64 = nlls[rw0..cw1].iter().map(|&v| v as f64).sum();
                let nl_cur: f64 = nlls[rl0..cl1].iter().map(|&v| v as f64).sum();
                let m = beta * 12.0 * (((-nw_cur + ref_w) / len_w) - ((-nl_cur + ref_l) / len_l));
                let sig_neg = 1.0 / (1.0 + m.exp());
                let wp = ((beta * 12.0 * sig_neg + 0.35) / len_w) as f32;
                let wn = (-(beta * 12.0 * sig_neg) / len_l) as f32;
                for s in &mut b_mult[rw0..cw1] {
                    *s = nb_f * wp;
                }
                for s in &mut b_mult[rl0..cl1] {
                    *s = nb_f * wn;
                }
                Some((
                    b_mult,
                    vec![0.0; tape.word_spans.len()],
                    vec![0.0; tape.phrase_spans.len()],
                ))
            });
            eng.step_optimizers(1e-3, 5e-4, 0.0, 1.0, 1.0);
        }
        let cur1 = compute_seq_resp_nlls(&mut eng, &seqs, &plens, r_loops, 0.50);
        let margin1 = ((-cur1[0].0 + ref_w) / len_w) - ((-cur1[1].0 + ref_l) / len_l);
        assert!(
            margin1 > 0.05,
            "DPO margin must increase > 0.05 after preference steps, got {margin1:.4}"
        );
    }
}
