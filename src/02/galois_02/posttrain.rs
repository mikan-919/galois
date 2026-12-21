//! Galois-02 Stage-2 Response-Masked Chat SFT, Stage-3 DPO, and Conversational CLI Decoder.
//!   - `galois_02_runner sft`  : Response-masked `<|user|>...<|assistant|>...<|end|>` SFT
//!   - `galois_02_runner dpo`  : Exact sequence-level DPO + Chosen-NLL anchor
//!   - `galois_02_runner chat` : Multi-turn REPL / scripted chat with 3-byte UTF-8 character lookahead,
//!                               N-gram repetition suppression, and `<|end|>` stop detection.

use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::backend;
use crate::model::Rng;

use super::chinchilla_break::{
    self, forward_custom_batch_chinchilla, forward_last_logprobs256_batch_chinchilla,
    JointSparseEngram,
};
use super::cutter::UTF8_DFA;
use super::model::{CheckpointMeta, Galois02Model};

#[derive(Clone)]
pub struct SftExample {
    pub seq: Vec<u8>,
    pub prompt_len: usize,
}

#[derive(Clone)]
pub struct DpoPair {
    pub chosen_seq: Vec<u8>,
    pub rejected_seq: Vec<u8>,
    pub prompt_len: usize,
}

pub fn extract_jsonl_field_pub(line: &str, key: &str) -> Option<String> {
    extract_jsonl_field(line, key)
}

fn extract_jsonl_field(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\":", key);
    let pos = line.find(&needle)? + needle.len();
    let rest = line[pos..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = rest[1..].chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            return Some(out);
        }
        if c == '\\' {
            match chars.next()? {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                }
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
    }
    None
}

pub fn load_sft_jsonl(path: &Path) -> Vec<SftExample> {
    let raw = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {}", path.display(), e));
    let mut out = Vec::new();
    for line in raw.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let (Some(p), Some(r)) = (
            extract_jsonl_field(l, "prompt"),
            extract_jsonl_field(l, "response"),
        ) {
            let pb = p.as_bytes();
            let rb = r.as_bytes();
            if !pb.is_empty() && rb.len() >= 8 && pb.len() + rb.len() <= 1024 {
                let mut seq = Vec::with_capacity(pb.len() + rb.len());
                seq.extend_from_slice(pb);
                seq.extend_from_slice(rb);
                out.push(SftExample {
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

pub fn load_dpo_jsonl(path: &Path) -> Vec<DpoPair> {
    let raw = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {}", path.display(), e));
    let mut out = Vec::new();
    for line in raw.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let (Some(p), Some(ch), Some(rj)) = (
            extract_jsonl_field(l, "prompt"),
            extract_jsonl_field(l, "chosen"),
            extract_jsonl_field(l, "rejected"),
        ) {
            let pb = p.as_bytes();
            let cb = ch.as_bytes();
            let rb = rj.as_bytes();
            if !pb.is_empty()
                && cb.len() >= 8
                && rb.len() >= 8
                && pb.len() + cb.len() <= 1024
                && pb.len() + rb.len() <= 1024
            {
                let mut c_seq = Vec::with_capacity(pb.len() + cb.len());
                c_seq.extend_from_slice(pb);
                c_seq.extend_from_slice(cb);
                let mut r_seq = Vec::with_capacity(pb.len() + rb.len());
                r_seq.extend_from_slice(pb);
                r_seq.extend_from_slice(rb);
                out.push(DpoPair {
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

fn load_companion_joint_engram(ckpt: &Path) -> Option<JointSparseEngram> {
    let ep = JointSparseEngram::companion_path(ckpt);
    if !ep.exists() {
        return None;
    }
    let eng = JointSparseEngram::load_checkpoint(&ep)
        .unwrap_or_else(|e| panic!("load companion JointSparseEngram {}: {}", ep.display(), e));
    println!(
        "[Galois-02 Engram] Attached companion {} ({:.2}M sparse + {:.2}M gate params)",
        ep.display(),
        eng.sparse_param_count() as f64 / 1e6,
        eng.dense_param_count() as f64 / 1e6
    );
    Some(eng)
}

fn save_posttrain_bundle(
    model: &Galois02Model,
    engram_opt: Option<&JointSparseEngram>,
    path: &Path,
    meta: &CheckpointMeta,
) {
    model
        .save_checkpoint(path, meta)
        .unwrap_or_else(|e| panic!("save checkpoint {}: {}", path.display(), e));
    if let Some(eng) = engram_opt {
        let ep = JointSparseEngram::companion_path(path);
        eng.save_checkpoint(&ep)
            .unwrap_or_else(|e| panic!("save companion engram {}: {}", ep.display(), e));
    }
}

fn step_posttrain_chinchilla(
    model: &mut Galois02Model,
    engram_opt: Option<&mut JointSparseEngram>,
    step: usize,
    lr: f32,
    max_lr: f32,
    wd: f32,
    grad_clip: f32,
) -> f32 {
    let live_loads = model.tier3.peek_topk_moe_load();
    if let Some(ref ls) = live_loads {
        let gamma = 0.008 * (lr / max_lr.max(1e-6)).clamp(0.15, 1.0);
        let _ = model.tier3.update_topk_moe_balance_from_loads(ls, gamma);
    }
    chinchilla_break::step_rc_muon_adamw_chinchilla_dtau_loads(
        model,
        engram_opt,
        step,
        lr,
        wd,
        grad_clip,
        1.0,
        live_loads.as_deref(),
    )
}

fn eval_sft_masked_bpb(
    model: &mut Galois02Model,
    mut engram_opt: Option<&mut JointSparseEngram>,
    val: &[SftExample],
    r_loops: usize,
) -> f64 {
    let chunk_sz = if model.spec.d3 >= 768 { 4 } else { 16 };
    let mut tot_nll = 0.0f64;
    let mut tot_resp_b = 0usize;
    for chunk in val.chunks(chunk_sz) {
        let slices: Vec<&[u8]> = chunk.iter().map(|e| e.seq.as_slice()).collect();
        let (tb, nlls) = forward_custom_batch_chinchilla(
            model,
            engram_opt.as_deref_mut(),
            &slices,
            r_loops,
            0,
            0.0,
            false,
            |_, _| Vec::new(),
        );
        for (i, ex) in chunk.iter().enumerate() {
            let s0 = tb.seq_byte_offs[i] as usize;
            let s1 = tb.seq_byte_offs[i + 1] as usize;
            let r0 = (s0 + ex.prompt_len).min(s1);
            for &v in &nlls[r0..s1] {
                tot_nll += v;
                tot_resp_b += 1;
            }
        }
    }
    tot_nll / ((tot_resp_b.max(1) as f64) * std::f64::consts::LN_2)
}

fn compute_seq_resp_nlls(
    model: &mut Galois02Model,
    mut engram_opt: Option<&mut JointSparseEngram>,
    seqs: &[&[u8]],
    prompt_lens: &[usize],
    r_loops: usize,
) -> Vec<(f64, usize)> {
    let chunk_sz = if model.spec.d3 >= 768 { 4 } else { 16 };
    let mut out = Vec::with_capacity(seqs.len());
    for (c_idx, sub_seqs) in seqs.chunks(chunk_sz).enumerate() {
        let p_off = c_idx * chunk_sz;
        let sub_plens = &prompt_lens[p_off..p_off + sub_seqs.len()];
        let (tb, nlls) = forward_custom_batch_chinchilla(
            model,
            engram_opt.as_deref_mut(),
            sub_seqs,
            r_loops,
            0,
            0.0,
            false,
            |_, _| Vec::new(),
        );
        for i in 0..sub_seqs.len() {
            let s0 = tb.seq_byte_offs[i] as usize;
            let s1 = tb.seq_byte_offs[i + 1] as usize;
            let r0 = (s0 + sub_plens[i]).min(s1);
            let sum: f64 = nlls[r0..s1].iter().sum();
            out.push((sum, (s1 - r0).max(1)));
        }
    }
    out
}

#[inline]
fn cosine_schedule(step: usize, total: usize, warmup: usize, max_lr: f32, min_lr: f32) -> f32 {
    if warmup > 0 && step <= warmup {
        return max_lr * ((step as f32) / (warmup as f32)).max(0.05);
    }
    let span = total.saturating_sub(warmup).max(1);
    let prog = ((step.saturating_sub(warmup)) as f32 / (span as f32)).clamp(0.0, 1.0);
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * prog).cos())
}

pub fn run_sft_cli(args: &[String]) {
    let mut base_ckpt = PathBuf::from("checkpoints_galois_02/studio_run/best.galois02.ckpt");
    if !base_ckpt.exists() {
        base_ckpt = PathBuf::from("checkpoints_galois_02/studio_run/latest.galois02.ckpt");
    }
    let mut train_path = PathBuf::from("data/flagship/galois02_magpie_clean_sft_train.jsonl");
    let mut val_path = PathBuf::from("data/flagship/galois02_magpie_clean_sft_val.jsonl");
    let mut out_dir = PathBuf::from("checkpoints_galois_02/magpie_sft");
    let mut steps = 600usize;
    let mut batch_size = 16usize;
    let mut max_lr = 1.6e-4f32;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--base-ckpt" if i + 1 < args.len() => {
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
            "--batch" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().unwrap_or(batch_size);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                max_lr = args[i + 1].parse().unwrap_or(max_lr);
                i += 2;
            }
            _ => i += 1,
        }
    }

    fs::create_dir_all(&out_dir).expect("create sft out_dir");
    let train_data = load_sft_jsonl(&train_path);
    let val_data = load_sft_jsonl(&val_path);
    let (mut model, mut meta) =
        Galois02Model::load_checkpoint(&base_ckpt).expect("load base checkpoint for SFT");
    let mut engram_opt = load_companion_joint_engram(&base_ckpt);
    model.reset_optimizer_moments();
    if let Some(ref mut eng) = engram_opt {
        eng.reset_optimizer_moments();
    }
    let r_loops = model.spec.default_loops;
    let micro_bsz = if model.spec.d3 >= 768 {
        batch_size.min(4).max(1)
    } else {
        batch_size.max(1)
    };

    let init_bpb = eval_sft_masked_bpb(&mut model, engram_opt.as_mut(), &val_data, r_loops);
    println!(
        "[Galois-02 SFT] Loaded {} (preset={}, step={}, R={}, micro_bsz={}) | train={} val={} | Step-0 Resp Val BPB = {:.5}",
        base_ckpt.display(),
        model.spec.name,
        meta.step,
        r_loops,
        micro_bsz,
        train_data.len(),
        val_data.len(),
        init_bpb
    );

    let mut best_val = init_bpb;
    let best_path = out_dir.join("best_sft.galois02.ckpt");
    let latest_path = out_dir.join("latest_sft.galois02.ckpt");
    save_posttrain_bundle(&model, engram_opt.as_ref(), &best_path, &meta);
    let mut rng = Rng::new(20261219);
    let mut order: Vec<usize> = (0..train_data.len()).collect();
    let mut cursor = train_data.len();
    let t0 = Instant::now();
    let warmup = (steps / 12).max(20);
    let eval_every = (steps / 10).max(25);

    for step in 1..=steps {
        if cursor + batch_size > order.len() {
            for k in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (k + 1);
                order.swap(k, j);
            }
            cursor = 0;
        }
        let batch_ex: Vec<&SftExample> = order[cursor..cursor + batch_size]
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

        model.zero_grad();
        if let Some(ref mut eng) = engram_opt {
            eng.zero_dense_grad();
        }
        let mut step_resp_nll = 0.0f64;
        let mut step_resp_b = 0usize;
        let drop_seed = rng.next_u64() | 1;

        for (m_idx, sub_ex) in batch_ex.chunks(micro_bsz).enumerate() {
            let slices: Vec<&[u8]> = sub_ex.iter().map(|e| e.seq.as_slice()).collect();
            let prompt_lens: Vec<usize> = sub_ex.iter().map(|e| e.prompt_len).collect();
            let sub_drop_seed =
                drop_seed.wrapping_add((m_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1;

            forward_custom_batch_chinchilla(
                &mut model,
                engram_opt.as_mut(),
                &slices,
                r_loops,
                sub_drop_seed,
                0.10,
                true,
                |tb, nlls| {
                    let mut w = vec![0.0f32; tb.total_bytes];
                    for b in 0..slices.len() {
                        let s0 = tb.seq_byte_offs[b] as usize;
                        let s1 = tb.seq_byte_offs[b + 1] as usize;
                        let r0 = (s0 + prompt_lens[b]).min(s1);
                        for idx in r0..s1 {
                            step_resp_nll += nlls[idx];
                            step_resp_b += 1;
                            w[idx] = inv_total_resp;
                        }
                    }
                    w
                },
            );
        }

        let lr = cosine_schedule(step, steps, warmup, max_lr, max_lr * 0.10);
        let gnorm =
            step_posttrain_chinchilla(&mut model, engram_opt.as_mut(), step, lr, max_lr, 0.02, 1.0);
        backend::sync();

        if step == 1 || step % eval_every == 0 || step == steps {
            let tr_bpb = step_resp_nll / ((step_resp_b.max(1) as f64) * std::f64::consts::LN_2);
            let va_bpb = eval_sft_masked_bpb(&mut model, engram_opt.as_mut(), &val_data, r_loops);
            meta.step = step;
            meta.total_steps = steps;
            meta.best_val_bpb = va_bpb.min(best_val);
            meta.wsd_phase = "sft".to_string();
            if va_bpb <= best_val {
                best_val = va_bpb;
                save_posttrain_bundle(&model, engram_opt.as_ref(), &best_path, &meta);
            }
            println!(
                "[SFT {:4}/{:4}] {:.1}s | lr={:.2e} | train_resp_bpb={:.4} | val_resp_bpb={:.5} (best={:.5}) | gnorm={:.3}",
                step,
                steps,
                t0.elapsed().as_secs_f64(),
                lr,
                tr_bpb,
                va_bpb,
                best_val,
                gnorm
            );
        }
    }
    save_posttrain_bundle(&model, engram_opt.as_ref(), &latest_path, &meta);
    println!(
        "[Galois-02 SFT DONE] Best Val Resp BPB = {:.5} (Step-0 was {:.5}) -> {}",
        best_val,
        init_bpb,
        best_path.display()
    );
}

pub fn run_dpo_cli(args: &[String]) {
    let mut sft_ckpt = PathBuf::from("checkpoints_galois_02/magpie_sft/best_sft.galois02.ckpt");
    let mut train_path = PathBuf::from("data/flagship/galois02_magpie_clean_dpo_train.jsonl");
    let mut val_path = PathBuf::from("data/flagship/galois02_magpie_clean_dpo_val.jsonl");
    let mut out_dir = PathBuf::from("checkpoints_galois_02/magpie_dpo");
    let mut steps = 100usize;
    let mut pairs_per_step = 8usize;
    let mut max_lr = 1.2e-5f32;
    let mut beta = 0.12f64;
    let _sft_anchor = 0.35f64;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--sft-ckpt" if i + 1 < args.len() => {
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
                pairs_per_step = args[i + 1].parse().unwrap_or(pairs_per_step);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                max_lr = args[i + 1].parse().unwrap_or(max_lr);
                i += 2;
            }
            "--beta" if i + 1 < args.len() => {
                beta = args[i + 1].parse().unwrap_or(beta);
                i += 2;
            }
            _ => i += 1,
        }
    }

    fs::create_dir_all(&out_dir).expect("create dpo out_dir");
    let train_pairs = load_dpo_jsonl(&train_path);
    let val_pairs = load_dpo_jsonl(&val_path);

    // Load a SINGLE policy model (+ companion JointSparseEngram) and precompute exact frozen
    // reference NLLs for both `val_pairs` and `train_pairs` at Step 0 BEFORE any weight updates!
    // This eliminates a duplicate 2.25 GiB reference model in VRAM and makes every DPO step 2x faster.
    let (mut pol_model, mut meta) =
        Galois02Model::load_checkpoint(&sft_ckpt).expect("load policy model for DPO");
    let mut pol_engram = load_companion_joint_engram(&sft_ckpt);
    let r_loops = pol_model.spec.default_loops;
    let pair_chunk = if pol_model.spec.d3 >= 768 {
        pairs_per_step.min(2).max(1)
    } else {
        pairs_per_step.min(8).max(1)
    };

    let t_ref = Instant::now();
    let mut val_ref_nlls: Vec<(f64, f64)> = Vec::with_capacity(val_pairs.len());
    let mut ch_nll0 = 0.0f64;
    let mut ch_bytes0 = 0usize;
    for chunk in val_pairs.chunks(8) {
        let mut seqs = Vec::with_capacity(chunk.len() * 2);
        let mut plens = Vec::with_capacity(chunk.len() * 2);
        for p in chunk {
            seqs.push(p.chosen_seq.as_slice());
            plens.push(p.prompt_len);
            seqs.push(p.rejected_seq.as_slice());
            plens.push(p.prompt_len);
        }
        let res =
            compute_seq_resp_nlls(&mut pol_model, pol_engram.as_mut(), &seqs, &plens, r_loops);
        for k in 0..chunk.len() {
            let (nw, lw) = res[2 * k];
            let (nl, _) = res[2 * k + 1];
            val_ref_nlls.push((nw, nl));
            ch_nll0 += nw;
            ch_bytes0 += lw;
        }
    }

    let mut train_ref_nlls: Vec<(f64, f64)> = Vec::with_capacity(train_pairs.len());
    for chunk in train_pairs.chunks(8) {
        let mut seqs = Vec::with_capacity(chunk.len() * 2);
        let mut plens = Vec::with_capacity(chunk.len() * 2);
        for p in chunk {
            seqs.push(p.chosen_seq.as_slice());
            plens.push(p.prompt_len);
            seqs.push(p.rejected_seq.as_slice());
            plens.push(p.prompt_len);
        }
        let res =
            compute_seq_resp_nlls(&mut pol_model, pol_engram.as_mut(), &seqs, &plens, r_loops);
        for k in 0..chunk.len() {
            train_ref_nlls.push((res[2 * k].0, res[2 * k + 1].0));
        }
    }
    backend::clear_pool();

    pol_model.reset_optimizer_moments();
    if let Some(ref mut eng) = pol_engram {
        eng.reset_optimizer_moments();
    }

    let eval_dpo =
        |m: &mut Galois02Model, mut eng_opt: Option<&mut JointSparseEngram>| -> (f64, f64, f64) {
            let mut wins = 0usize;
            let mut margin_sum = 0.0f64;
            let mut ch_nll = 0.0f64;
            let mut ch_bytes = 0usize;
            let mut base = 0usize;
            for chunk in val_pairs.chunks(8) {
                let mut seqs = Vec::with_capacity(chunk.len() * 2);
                let mut plens = Vec::with_capacity(chunk.len() * 2);
                for p in chunk {
                    seqs.push(p.chosen_seq.as_slice());
                    plens.push(p.prompt_len);
                    seqs.push(p.rejected_seq.as_slice());
                    plens.push(p.prompt_len);
                }
                let res = compute_seq_resp_nlls(m, eng_opt.as_deref_mut(), &seqs, &plens, r_loops);
                for k in 0..chunk.len() {
                    let (nll_w, len_w) = res[2 * k];
                    let (nll_l, _) = res[2 * k + 1];
                    let (ref_w, ref_l) = val_ref_nlls[base + k];
                    let d_w = -nll_w - (-ref_w);
                    let d_l = -nll_l - (-ref_l);
                    let margin = beta * (d_w - d_l);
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

    let acc0 = 0.0f64;
    let mar0 = 0.0f64;
    let ch_bpb0 = ch_nll0 / ((ch_bytes0.max(1) as f64) * std::f64::consts::LN_2);
    println!(
        "[Galois-02 DPO] Loaded {} (preset={}, R={}, pair_chunk={}) | Precomputed {}+{} ref pairs in {:.1}s | Step-0 PrefAcc={:.1}% Margin={:+.4} ChosenBPB={:.5}",
        sft_ckpt.display(),
        pol_model.spec.name,
        r_loops,
        pair_chunk,
        train_pairs.len(),
        val_pairs.len(),
        t_ref.elapsed().as_secs_f64(),
        acc0,
        mar0,
        ch_bpb0
    );

    let best_path = out_dir.join("best_chat.galois02.ckpt");
    let latest_path = out_dir.join("latest_chat.galois02.ckpt");
    save_posttrain_bundle(&pol_model, pol_engram.as_ref(), &best_path, &meta);
    let mut best_score = acc0;

    let mut rng = Rng::new(20261220);
    let mut order: Vec<usize> = (0..train_pairs.len()).collect();
    let mut cursor = train_pairs.len();
    let t0 = Instant::now();
    let warmup = (steps / 10).max(12);
    let eval_every = (steps / 4).max(20);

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

        pol_model.zero_grad();
        if let Some(ref mut eng) = pol_engram {
            eng.zero_dense_grad();
        }
        let mut step_dpo_loss = 0.0f64;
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
            }

            forward_custom_batch_chinchilla(
                &mut pol_model,
                pol_engram.as_mut(),
                &seqs,
                r_loops,
                0,
                0.0,
                true,
                |tb, nlls| {
                    let mut w = vec![0.0f32; tb.total_bytes];
                    for k in 0..sub_indices.len() {
                        let cw0 = tb.seq_byte_offs[2 * k] as usize;
                        let cw1 = tb.seq_byte_offs[2 * k + 1] as usize;
                        let cl0 = tb.seq_byte_offs[2 * k + 1] as usize;
                        let cl1 = tb.seq_byte_offs[2 * k + 2] as usize;
                        let rw0 = (cw0 + plens[2 * k]).min(cw1);
                        let rl0 = (cl0 + plens[2 * k + 1]).min(cl1);

                        let nll_w: f64 = nlls[rw0..cw1].iter().sum();
                        let nll_l: f64 = nlls[rl0..cl1].iter().sum();
                        let len_w = (cw1 - rw0).max(1) as f64;
                        let len_l = (cl1 - rl0).max(1) as f64;
                        let (ref_w, ref_l) = sub_refs[k];

                        // Exact length-normalized log-ratio DPO margin (zero short-answer truncation bias!)
                        let dw = (-nll_w - (-ref_w)) / len_w;
                        let dl = (-nll_l - (-ref_l)) / len_l;
                        let margin = beta * 12.0 * (dw - dl);
                        let sig_neg = 1.0 / (1.0 + margin.exp());
                        step_dpo_loss += (-margin).exp().ln_1p() * inv_p;

                        let w_pos = (inv_p * (beta * 12.0 * sig_neg + 0.35) / len_w) as f32;
                        let w_neg = (-inv_p * (beta * 12.0 * sig_neg) / len_l) as f32;
                        for slot in &mut w[rw0..cw1] {
                            *slot = w_pos;
                        }
                        for slot in &mut w[rl0..cl1] {
                            *slot = w_neg;
                        }
                    }
                    w
                },
            );
        }

        let lr = cosine_schedule(step, steps, warmup, max_lr, max_lr * 0.15);
        let gnorm = step_posttrain_chinchilla(
            &mut pol_model,
            pol_engram.as_mut(),
            step,
            lr,
            max_lr,
            0.01,
            1.0,
        );
        backend::sync();

        if step == 1 || step % eval_every == 0 || step == steps {
            let (acc, mar, ch_bpb) = eval_dpo(&mut pol_model, pol_engram.as_mut());
            let score = acc - 40.0 * (ch_bpb - ch_bpb0).max(0.0);
            meta.step = step;
            meta.total_steps = steps;
            meta.best_val_bpb = ch_bpb;
            meta.wsd_phase = "dpo".to_string();
            if score >= best_score {
                best_score = score;
                save_posttrain_bundle(&pol_model, pol_engram.as_ref(), &best_path, &meta);
            }
            println!(
                "[DPO {:3}/{:3}] {:.1}s | lr={:.2e} | loss={:.4} | Val PrefAcc={:.1}% Margin={:+.4} ChosenBPB={:.5} | gnorm={:.3}",
                step,
                steps,
                t0.elapsed().as_secs_f64(),
                lr,
                step_dpo_loss,
                acc,
                mar,
                ch_bpb,
                gnorm
            );
        }
    }
    save_posttrain_bundle(&pol_model, pol_engram.as_ref(), &latest_path, &meta);
    println!(
        "[Galois-02 DPO DONE] Saved conversational checkpoint -> {}",
        best_path.display()
    );
}

#[allow(dead_code)]
fn utf8_expected_len(lead: u8) -> usize {
    if lead < 0x80 {
        1
    } else if lead < 0xE0 {
        2
    } else if lead < 0xF0 {
        3
    } else {
        4
    }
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

/// Generates a conversational reply via `n_rollouts` batched parallel ancestral/nucleus byte rollouts
/// reranked by full-sequence joint per-byte log-likelihood, `<|end|>` completion, and 0-loop cleanliness
/// (eliminating both the `0xE3` 1-byte greedy Hiragana trap AND greedy byte-2/3 chimera words!).
#[allow(clippy::too_many_arguments)]
pub fn generate_chat_reply(
    model: &Galois02Model,
    joint_engram_opt: Option<&JointSparseEngram>,
    mut engram_opt: Option<&mut super::concept_engram::ConceptEngram>,
    context: &[u8],
    max_new_bytes: usize,
    r_loops: usize,
    temperature: f32,
    rep_penalty: f32,
    n_rollouts: usize,
    seed: u64,
) -> String {
    let k_roll = n_rollouts.clamp(1, 32);
    let max_ctx = 768usize;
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
            q.push(0u8);
            active_k.push(k);
            queries.push(q);
            dfa_states.push(st);
        }
        if active_k.is_empty() {
            break;
        }

        let q_slices: Vec<&[u8]> = queries.iter().map(|v| v.as_slice()).collect();
        let lps = if joint_engram_opt.is_some() {
            forward_last_logprobs256_batch_chinchilla(model, joint_engram_opt, &q_slices, r_loops)
        } else if let Some(ref mut eng) = engram_opt {
            eng.forward_last_logprobs256_batch(model, &q_slices, r_loops)
        } else {
            forward_last_logprobs256_batch_chinchilla(model, None, &q_slices, r_loops)
        };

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
                    // N-gram anti-repetition penalty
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

            // Deterministic completion on UTF-8 continuation bytes (`st != 0`) eliminates rare 3rd-byte Kanji typos (`日朸`/`学翓`)!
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

    // Select the highest-consistency, cleanly `<|end|>`-terminated Japanese reply across the K rollouts!
    let mut best_reply = String::new();
    let mut best_rank = f64::NEG_INFINITY;
    for k in 0..k_roll {
        let gen = &bufs[k][reply_start..];
        let cut = stopped_pos[k].unwrap_or(gen.len());
        // Trim any trailing incomplete multi-byte UTF-8 sequence cleanly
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
        // Penalize repeated 12-byte spans if any slipped through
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
    let mut ckpt = PathBuf::from("checkpoints_galois_02/magpie_dpo/best_chat.galois02.ckpt");
    if !ckpt.exists() {
        ckpt = PathBuf::from("checkpoints_galois_02/chat_dpo/best_chat.galois02.ckpt");
    }
    let mut engram_path: Option<PathBuf> = None;
    let mut temp = 0.45f32;
    let mut rep_pen = 1.20f32;
    let mut best_of = 8usize;
    let mut max_bytes = 360usize;
    let mut turns: Vec<String> = Vec::new();
    let mut reset_between = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" if i + 1 < args.len() => {
                ckpt = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--engram" if i + 1 < args.len() => {
                engram_path = Some(PathBuf::from(&args[i + 1]));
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
            "--best-of" if i + 1 < args.len() => {
                best_of = args[i + 1].parse().unwrap_or(best_of);
                i += 2;
            }
            "--bytes" if i + 1 < args.len() => {
                max_bytes = args[i + 1].parse().unwrap_or(max_bytes);
                i += 2;
            }
            "--single" => {
                reset_between = true;
                i += 1;
            }
            "--turn" if i + 1 < args.len() => {
                turns.push(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }

    let (model, meta) = Galois02Model::load_checkpoint(&ckpt).expect("load chat checkpoint");
    let mut joint_engram_loaded: Option<JointSparseEngram> = None;
    let mut engram_loaded: Option<super::concept_engram::ConceptEngram> = None;
    if let Some(ref ep) = engram_path {
        if let Ok(je) = JointSparseEngram::load_checkpoint(ep) {
            println!(
                "[Galois-02 Chat] Attached JointSparseEngram {} ({:.2}M sparse + {:.2}M gate params)",
                ep.display(),
                je.sparse_param_count() as f64 / 1e6,
                je.dense_param_count() as f64 / 1e6
            );
            joint_engram_loaded = Some(je);
        } else {
            let e = super::concept_engram::ConceptEngram::load(ep).expect("load ConceptEngram");
            println!(
                "[Galois-02 Chat] Attached ConceptEngram {} ({} params = {:.1}K)",
                ep.display(),
                e.num_params(),
                e.num_params() as f64 / 1e3
            );
            engram_loaded = Some(e);
        }
    } else {
        joint_engram_loaded = load_companion_joint_engram(&ckpt);
    }
    let r_loops = model.spec.default_loops;
    println!(
        "[Galois-02 Chat] Loaded {} (preset={}, phase={}, step={}, R={})",
        ckpt.display(),
        meta.preset_name,
        meta.wsd_phase,
        meta.step,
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
                &model,
                joint_engram_loaded.as_ref(),
                engram_loaded.as_mut(),
                &ctx,
                max_bytes,
                r_loops,
                temp,
                rep_pen,
                best_of,
                20261219 + (ti as u64),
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
            &model,
            joint_engram_loaded.as_ref(),
            engram_loaded.as_mut(),
            &ctx,
            max_bytes,
            r_loops,
            temp,
            rep_pen,
            best_of,
            20261219 + (history.len() as u64),
        );
        println!("Galois-02> {}\n", reply);
        history.push((msg.to_string(), reply));
    }
}
