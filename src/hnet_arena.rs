//! Gate 0: Fair Apples-to-Apples BPE vs Byte vs H-Net Arena (`galois-rs hnet-arena`)
//!
//! Compares models on the EXACT SAME raw UTF-8 byte windows, strict total-parameter budget
//! (including BPE's embedding/LM-head table), and equal GPU wall-clock time.
//! Metric: exact Bits-per-Byte (BPB = total_NLL_nats / (utf8_bytes * ln(2))) and Train KB/s.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use crate::backend;
use crate::bpe::BpeTokenizer;
use crate::byte_hnet::ByteHnetTrainer;
use crate::ffn_grid::{AttnKind, FfnGridTrainer, FfnKind};
use crate::galois_hnet::GaloisHNetTrainer;
use crate::mes_paper_bench::{make_cfg, RichProgress};
use crate::model::Rng;

const LN2: f64 = std::f64::consts::LN_2;

fn read_bytes_slice(path: &str, offset: u64, len: usize) -> Vec<u8> {
    let mut f = File::open(path).unwrap_or_else(|e| panic!("failed to open {}: {}", path, e));
    let file_len = f.metadata().expect("metadata").len();
    let start = offset.min(file_len.saturating_sub(1));
    let avail = (file_len - start) as usize;
    let take = len.min(avail);
    f.seek(SeekFrom::Start(start)).expect("seek");
    let mut buf = vec![0u8; take];
    f.read_exact(&mut buf).expect("read_exact");
    buf
}

/// Trim raw bytes to a valid UTF-8 substring (drops incomplete leading/trailing multi-byte sequences).
fn to_valid_utf8(raw: &[u8]) -> String {
    let mut s = 0;
    while s < raw.len() && (raw[s] & 0b1100_0000) == 0b1000_0000 {
        s += 1;
    }
    let slice = &raw[s..];
    match std::str::from_utf8(slice) {
        Ok(valid) => valid.to_string(),
        Err(e) => {
            let valid_up_to = e.valid_up_to();
            if valid_up_to > 0 {
                String::from_utf8_lossy(&slice[..valid_up_to]).into_owned()
            } else {
                String::from_utf8_lossy(slice).into_owned()
            }
        }
    }
}

struct ValWindow {
    raw_bytes: Vec<usize>,
    bpe_tokens: Vec<usize>,
    utf8_len: usize,
}

fn build_val_windows(val_path: &str, tok: &BpeTokenizer, n_wins: usize, win_bytes: usize) -> Vec<ValWindow> {
    let file_len = std::fs::metadata(val_path).expect("val metadata").len();
    let max_off = file_len.saturating_sub((win_bytes + 64) as u64);
    let stride = (max_off / n_wins.max(1) as u64).max(1);
    let mut out = Vec::with_capacity(n_wins);
    for w in 0..n_wins {
        let off = (w as u64 * stride).min(max_off);
        let raw = read_bytes_slice(val_path, off, win_bytes + 16);
        let text = to_valid_utf8(&raw);
        // Truncate cleanly at a UTF-8 char boundary <= win_bytes
        let mut end = text.len().min(win_bytes);
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        let text = &text[..end];
        let bytes_u8 = text.as_bytes();
        let raw_bytes: Vec<usize> = bytes_u8.iter().map(|&b| b as usize).collect();
        let bpe_tokens = tok.encode(text);
        if raw_bytes.len() >= 128 && bpe_tokens.len() >= 32 {
            out.push(ValWindow {
                utf8_len: raw_bytes.len(),
                raw_bytes,
                bpe_tokens,
            });
        }
    }
    out
}

fn cosine_lr_time(frac: f64, max_lr: f32) -> f32 {
    let f = frac.clamp(0.0, 1.0);
    if f < 0.08 {
        max_lr * ((f / 0.08).max(0.05) as f32)
    } else {
        let p = (f - 0.08) / 0.92;
        let min_lr = max_lr * 0.1;
        min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * p).cos() as f32)
    }
}

fn eval_bpe_bpb(tr: &mut FfnGridTrainer, wins: &[ValWindow]) -> f64 {
    let mut total_nats = 0.0f64;
    let mut total_bytes = 0usize;
    for w in wins {
        let n = w.bpe_tokens.len() - 1;
        let x = &w.bpe_tokens[..n];
        let y = &w.bpe_tokens[1..];
        let loss_per_tok = tr.eval_loss(x, y) as f64;
        total_nats += loss_per_tok * (n as f64);
        // Predicts bytes after the first BPE token; divide by full UTF-8 byte count for strict BPB
        total_bytes += w.utf8_len;
    }
    total_nats / (total_bytes as f64 * LN2)
}

fn eval_byte_ffn_bpb(tr: &mut FfnGridTrainer, wins: &[ValWindow]) -> f64 {
    let mut total_nats = 0.0f64;
    let mut total_bytes = 0usize;
    for w in wins {
        let n = w.raw_bytes.len() - 1;
        let x = &w.raw_bytes[..n];
        let y = &w.raw_bytes[1..];
        let loss_per_byte = tr.eval_loss(x, y) as f64;
        total_nats += loss_per_byte * (n as f64);
        total_bytes += w.utf8_len;
    }
    total_nats / (total_bytes as f64 * LN2)
}

fn eval_hnet_bpb(tr: &mut ByteHnetTrainer, wins: &[ValWindow]) -> f64 {
    let mut total_nats = 0.0f64;
    let mut total_bytes = 0usize;
    for w in wins {
        // ByteHnet requires seq_len divisible by 4
        let n = ((w.raw_bytes.len() - 1) / 4) * 4;
        if n < 64 {
            continue;
        }
        let x = &w.raw_bytes[..n];
        let y = &w.raw_bytes[1..=n];
        let loss_per_byte = tr.eval_loss(x, y) as f64;
        total_nats += loss_per_byte * (n as f64);
        total_bytes += n + 1;
    }
    total_nats / (total_bytes as f64 * LN2)
}

fn eval_galois_hnet_bpb(tr: &mut GaloisHNetTrainer, wins: &[ValWindow]) -> f64 {
    let mut total_nats = 0.0f64;
    let mut total_bytes = 0usize;
    for w in wins {
        let n = ((w.raw_bytes.len() - 1) / 256) * 256;
        if n < 256 {
            continue;
        }
        let x = &w.raw_bytes[..n];
        let y = &w.raw_bytes[1..=n];
        let loss_per_byte = tr.eval_loss(x, y) as f64;
        total_nats += loss_per_byte * (n as f64);
        total_bytes += n + 1;
    }
    total_nats / (total_bytes as f64 * LN2)
}

struct ArenaRow {
    name: String,
    params: usize,
    steps: usize,
    kb_s: f64,
    bpb_mid: f64,
    bpb_final: f64,
    vram_mb: f32,
}

pub fn run_hnet_arena_cli(args: &[String]) {
    let mut seconds: f64 = 60.0;
    let mut dim: usize = 512;
    let mut n_heads: usize = 8;
    let mut train_path = "/home/nixos/.hyph/data/train.bin".to_string();
    let mut val_path = "/home/nixos/.hyph/data/val.bin".to_string();
    let mut tok_path = "data/tokenizer_ja.json".to_string();
    let mut models_csv = "bpe,byte,hnet".to_string();
    let mut lr: f32 = 6e-4;
    let mut batch: usize = 4;
    let mut byte_seq: usize = 1024;
    let mut pretok_mb: usize = 16;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" | "--secs" if i + 1 < args.len() => { seconds = args[i + 1].parse().unwrap_or(60.0); i += 2; }
            "--dim" if i + 1 < args.len() => { dim = args[i + 1].parse().unwrap_or(512); i += 2; }
            "--heads" if i + 1 < args.len() => { n_heads = args[i + 1].parse().unwrap_or(8); i += 2; }
            "--train" if i + 1 < args.len() => { train_path = args[i + 1].clone(); i += 2; }
            "--val" if i + 1 < args.len() => { val_path = args[i + 1].clone(); i += 2; }
            "--tokenizer" if i + 1 < args.len() => { tok_path = args[i + 1].clone(); i += 2; }
            "--models" if i + 1 < args.len() => { models_csv = args[i + 1].clone(); i += 2; }
            "--lr" if i + 1 < args.len() => { lr = args[i + 1].parse().unwrap_or(6e-4); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap_or(4); i += 2; }
            "--byte-seq" if i + 1 < args.len() => { byte_seq = args[i + 1].parse().unwrap_or(1024); i += 2; }
            "--pretok-mb" if i + 1 < args.len() => { pretok_mb = args[i + 1].parse().unwrap_or(16); i += 2; }
            "-h" | "--help" => {
                println!(
                    "Usage: galois-rs hnet-arena [--seconds 60] [--dim 512] [--heads 8] [--batch 4] [--byte-seq 1024]\n\
                     \x20 [--train /home/nixos/.hyph/data/train.bin] [--val /home/nixos/.hyph/data/val.bin]\n\
                     \x20 [--tokenizer data/tokenizer_ja.json] [--models bpe,byte,hnet] [--lr 6e-4] [--pretok-mb 16]"
                );
                return;
            }
            other => {
                eprintln!("Unknown flag for hnet-arena: {}", other);
                i += 1;
            }
        }
    }

    let models: Vec<String> = models_csv.split(',').map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()).collect();

    println!("==========================================================================================");
    println!("  Gate 0: Fair BPE vs Byte vs H-Net Arena (Strict BPB x Equal Wall-Clock x Iso-Param)");
    println!("  Backend: {} | Wall-Clock: {:.0}s/model | d={} H={} | B={} byte_seq={}",
             backend::backend_name(), seconds, dim, n_heads, batch, byte_seq);
    println!("  Train: {} | Val: {}", train_path, val_path);
    println!("==========================================================================================");

    let t_tok = Instant::now();
    let tok = BpeTokenizer::load_from_json(&tok_path).unwrap_or_else(|e| panic!("load tokenizer {}: {}", tok_path, e));
    let vocab_bpe = tok.vocab_size();
    let val_wins = build_val_windows(&val_path, &tok, 16, 2048);
    let val_bytes_tot: usize = val_wins.iter().map(|w| w.utf8_len).sum();
    let val_bpe_tot: usize = val_wins.iter().map(|w| w.bpe_tokens.len()).sum();
    let bytes_per_bpe = (val_bytes_tot as f64) / (val_bpe_tot.max(1) as f64);
    println!("  Tokenizer: {} (vocab={}) loaded in {:.2}s | Val: {} windows ({} UTF-8 B, {:.2} B/tok)",
             tok_path, vocab_bpe, t_tok.elapsed().as_secs_f64(), val_wins.len(), val_bytes_tot, bytes_per_bpe);

    // Pre-read raw training buffer (zero disk I/O jitter) and pre-tokenize for BPE (zero CPU tokenization penalty!)
    let pretok_bytes_len = pretok_mb * 1024 * 1024;
    let raw_train = read_bytes_slice(&train_path, 0, pretok_bytes_len);
    let raw_train_text = to_valid_utf8(&raw_train);
    let raw_train_u8 = raw_train_text.as_bytes();
    let mut bpe_train_ids: Vec<usize> = Vec::new();
    if models.iter().any(|m| m == "bpe") {
        let t_enc = Instant::now();
        bpe_train_ids = tok.encode(&raw_train_text);
        println!("  Pre-tokenized {:.1} MB -> {} BPE tokens ({:.2} B/tok) in {:.2}s (excluded from GPU wall-clock)",
                 raw_train_u8.len() as f64 / (1024.0 * 1024.0),
                 bpe_train_ids.len(),
                 raw_train_u8.len() as f64 / bpe_train_ids.len().max(1) as f64,
                 t_enc.elapsed().as_secs_f64());
    }

    // Match total parameters to BPE-baseline (vocab_bpe * dim tied embed + 8 trunk layers at d=dim)
    let bpe_layers = 8usize;
    let mut bpe_cfg = make_cfg(vocab_bpe, dim, n_heads, bpe_layers, 128);
    bpe_cfg.adaptive_head = 0; // exact tied softmax for fair apples-to-apples
    let bpe_target_params = {
        // Quick analytical estimate: tied embed (vocab*dim) + layers*(4*d^2 + 8*d^2)
        vocab_bpe * dim + bpe_layers * (12 * dim * dim)
    };
    let byte_layers = ((bpe_target_params.saturating_sub(256 * dim)) / (12 * dim * dim)).max(4);
    let bpe_seq = ((byte_seq as f64 / bytes_per_bpe).round() as usize).max(128);
    // Align bpe_seq to multiple of 64 for FA2
    let bpe_seq = ((bpe_seq + 31) / 64) * 64;
    println!("  Iso-Param target: ~{:.2}M | BPE: {}L (seq={}) | Byte: {}L (seq={})",
             bpe_target_params as f64 / 1e6, bpe_layers, bpe_seq, byte_layers, byte_seq);

    let mut rows: Vec<ArenaRow> = Vec::new();

    for m in &models {
        match m.as_str() {
            "bpe" => {
                let mut tr = FfnGridTrainer::new(bpe_cfg.clone(), 42, Vec::new(), AttnKind::FullCausal, FfnKind::Relu2);
                tr.set_global_key_shift(true, 42);
                let params = tr.num_params();
                let mut rng = Rng::new(2026);
                let mut pb = RichProgress::new("BPE-FullCausal+KS", seconds as usize);
                let t0 = Instant::now();
                let mut steps = 0usize;
                let mut mid_done = false;
                let mut bpb_mid = 0.0;
                let mut train_tokens_seen = 0usize;
                let max_start = bpe_train_ids.len().saturating_sub(bpe_seq + 2);
                let mut x_batch = vec![0usize; batch * bpe_seq];
                let mut y_batch = vec![0usize; batch * bpe_seq];

                while t0.elapsed().as_secs_f64() < seconds {
                    let el = t0.elapsed().as_secs_f64();
                    if !mid_done && el >= seconds * 0.5 {
                        mid_done = true;
                        bpb_mid = eval_bpe_bpb(&mut tr, &val_wins);
                        pb.status(&format!("mid@{:.0}s BPB={:.4}", el, bpb_mid));
                    }
                    for bi in 0..batch {
                        let off = (rng.next_u64() as usize) % max_start;
                        let dst = bi * bpe_seq;
                        x_batch[dst..dst + bpe_seq].copy_from_slice(&bpe_train_ids[off..off + bpe_seq]);
                        y_batch[dst..dst + bpe_seq].copy_from_slice(&bpe_train_ids[off + 1..off + 1 + bpe_seq]);
                    }
                    tr.zero_grad();
                    let loss = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, bpe_seq, 1.0);
                    let cur_lr = cosine_lr_time(el / seconds, lr);
                    tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
                    steps += 1;
                    train_tokens_seen += batch * bpe_seq;
                    if steps % 5 == 0 {
                        let kb_s = (train_tokens_seen as f64 * bytes_per_bpe) / (1024.0 * t0.elapsed().as_secs_f64().max(1e-6));
                        pb.update(el as usize, Some(loss), kb_s * 1024.0);
                    }
                }
                backend::sync();
                let elapsed = t0.elapsed().as_secs_f64();
                let kb_s = (train_tokens_seen as f64 * bytes_per_bpe) / (1024.0 * elapsed);
                let bpb_final = eval_bpe_bpb(&mut tr, &val_wins);
                let vram_mb = backend::vram_used_mb();
                pb.finish();
                println!("  [BPE-FullCausal+KS] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} final={:.4} | VRAM={:.0}MB",
                         params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_final, vram_mb);
                rows.push(ArenaRow { name: "BPE-FullCausal+KS".into(), params, steps, kb_s, bpb_mid, bpb_final, vram_mb });
            }
            "byte" => {
                let mut cfg = make_cfg(256, dim, n_heads, byte_layers, 128);
                cfg.adaptive_head = 0;
                let mut tr = FfnGridTrainer::new(cfg, 42, Vec::new(), AttnKind::FullCausal, FfnKind::Relu2);
                tr.set_global_key_shift(true, 42);
                let params = tr.num_params();
                let mut rng = Rng::new(2026);
                let mut pb = RichProgress::new("Byte-FullCausal+KS", seconds as usize);
                let t0 = Instant::now();
                let mut steps = 0usize;
                let mut mid_done = false;
                let mut bpb_mid = 0.0;
                let mut bytes_seen = 0usize;
                let max_start = raw_train_u8.len().saturating_sub(byte_seq + 2);
                let mut x_batch = vec![0usize; batch * byte_seq];
                let mut y_batch = vec![0usize; batch * byte_seq];

                while t0.elapsed().as_secs_f64() < seconds {
                    let el = t0.elapsed().as_secs_f64();
                    if !mid_done && el >= seconds * 0.5 {
                        mid_done = true;
                        bpb_mid = eval_byte_ffn_bpb(&mut tr, &val_wins);
                        pb.status(&format!("mid@{:.0}s BPB={:.4}", el, bpb_mid));
                    }
                    for bi in 0..batch {
                        let off = (rng.next_u64() as usize) % max_start;
                        let dst = bi * byte_seq;
                        for j in 0..byte_seq {
                            x_batch[dst + j] = raw_train_u8[off + j] as usize;
                            y_batch[dst + j] = raw_train_u8[off + j + 1] as usize;
                        }
                    }
                    tr.zero_grad();
                    let loss = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
                    let cur_lr = cosine_lr_time(el / seconds, lr);
                    tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
                    steps += 1;
                    bytes_seen += batch * byte_seq;
                    if steps % 5 == 0 {
                        let b_s = (bytes_seen as f64) / t0.elapsed().as_secs_f64().max(1e-6);
                        pb.update(el as usize, Some(loss), b_s);
                    }
                }
                backend::sync();
                let elapsed = t0.elapsed().as_secs_f64();
                let kb_s = (bytes_seen as f64) / (1024.0 * elapsed);
                let bpb_final = eval_byte_ffn_bpb(&mut tr, &val_wins);
                let vram_mb = backend::vram_used_mb();
                pb.finish();
                println!("  [Byte-FullCausal+KS] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} final={:.4} | VRAM={:.0}MB",
                         params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_final, vram_mb);
                rows.push(ArenaRow { name: "Byte-FullCausal+KS".into(), params, steps, kb_s, bpb_mid, bpb_final, vram_mb });
            }
            "hnet" => {
                // Match ByteHnet total params to bpe_target_params (Engram takes ~8.4M at d=512, enc/dec ~2M)
                let hnet_layers = ((bpe_target_params.saturating_sub(10_500_000)) / (12 * dim * dim)).max(4);
                let mut cfg = make_cfg(256, dim, n_heads, hnet_layers, 128);
                cfg.adaptive_head = 0;
                let mut tr = ByteHnetTrainer::new(cfg, 42);
                let params = tr.num_params();
                let mut rng = Rng::new(2026);
                let mut pb = RichProgress::new("ByteHnet-v0 (DSCA)", seconds as usize);
                let t0 = Instant::now();
                let mut steps = 0usize;
                let mut mid_done = false;
                let mut bpb_mid = 0.0;
                let mut bytes_seen = 0usize;
                let max_start = raw_train_u8.len().saturating_sub(byte_seq + 2);
                let mut x_batch = vec![0usize; batch * byte_seq];
                let mut y_batch = vec![0usize; batch * byte_seq];

                while t0.elapsed().as_secs_f64() < seconds {
                    let el = t0.elapsed().as_secs_f64();
                    if !mid_done && el >= seconds * 0.5 {
                        mid_done = true;
                        bpb_mid = eval_hnet_bpb(&mut tr, &val_wins);
                        pb.status(&format!("mid@{:.0}s BPB={:.4}", el, bpb_mid));
                    }
                    for bi in 0..batch {
                        let off = (rng.next_u64() as usize) % max_start;
                        let dst = bi * byte_seq;
                        for j in 0..byte_seq {
                            x_batch[dst + j] = raw_train_u8[off + j] as usize;
                            y_batch[dst + j] = raw_train_u8[off + j + 1] as usize;
                        }
                    }
                    tr.zero_grad();
                    let loss = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
                    let cur_lr = cosine_lr_time(el / seconds, lr);
                    tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
                    steps += 1;
                    bytes_seen += batch * byte_seq;
                    if steps % 5 == 0 {
                        let b_s = (bytes_seen as f64) / t0.elapsed().as_secs_f64().max(1e-6);
                        pb.update(el as usize, Some(loss), b_s);
                    }
                }
                backend::sync();
                let elapsed = t0.elapsed().as_secs_f64();
                let kb_s = (bytes_seen as f64) / (1024.0 * elapsed);
                let bpb_final = eval_hnet_bpb(&mut tr, &val_wins);
                let vram_mb = backend::vram_used_mb();
                pb.finish();
                println!("  [ByteHnet-v0 (DSCA)] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} final={:.4} | VRAM={:.0}MB",
                         params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_final, vram_mb);
                rows.push(ArenaRow { name: "ByteHnet-v0 (DSCA)".into(), params, steps, kb_s, bpb_mid, bpb_final, vram_mb });
            }
            "hnet_v1" | "hnet_v2" | "hnet_v3" | "hnet_v4" | "hnet_v5" | "galois_hnet" => {
                // Match GaloisHNet-v5 total params strictly <= bpe_target_params (~42M)
                // O(1) memory (~17.83M) + Conv-Enc/SWA-Dec (~1.32M) + proj/emb/lm_head (~0.53M) = ~19.68M;
                // 7L x 3d-FFN trunk (~18.35M) -> ~38.1M total, faster throughput!
                let v5_layers = ((bpe_target_params.saturating_sub(19_680_000)) / (12 * dim * dim)).max(4);
                // swa_window = 0 -> Full Causal FA2 + Shared Key-Shift + V-Res on compressed chunk trunk
                let mut cfg = make_cfg(256, dim, n_heads, v5_layers, 0);
                cfg.adaptive_head = 0;
                let mut tr = GaloisHNetTrainer::new(cfg, 42);
                let params = tr.num_params();
                let mut rng = Rng::new(2026);
                let mut pb = RichProgress::new("GaloisHNet-v5 (Pool+3d)", seconds as usize);
                let t0 = Instant::now();
                let mut steps = 0usize;
                let mut mid_done = false;
                let mut bpb_mid = 0.0;
                let mut bytes_seen = 0usize;
                let max_start = raw_train_u8.len().saturating_sub(byte_seq + 2);
                let mut x_batch = vec![0usize; batch * byte_seq];
                let mut y_batch = vec![0usize; batch * byte_seq];

                while t0.elapsed().as_secs_f64() < seconds {
                    let el = t0.elapsed().as_secs_f64();
                    if !mid_done && el >= seconds * 0.5 {
                        mid_done = true;
                        bpb_mid = eval_galois_hnet_bpb(&mut tr, &val_wins);
                        pb.status(&format!("mid@{:.0}s BPB={:.4} tau={:.2} len={:.2}B", el, bpb_mid, tr.tau_pi, tr.last_mean_chunk_len));
                    }
                    for bi in 0..batch {
                        let off = (rng.next_u64() as usize) % max_start;
                        let dst = bi * byte_seq;
                        for j in 0..byte_seq {
                            x_batch[dst + j] = raw_train_u8[off + j] as usize;
                            y_batch[dst + j] = raw_train_u8[off + j + 1] as usize;
                        }
                    }
                    tr.zero_grad();
                    let loss = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
                    let cur_lr = cosine_lr_time(el / seconds, lr);
                    tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
                    steps += 1;
                    bytes_seen += batch * byte_seq;
                    if steps % 5 == 0 {
                        let b_s = (bytes_seen as f64) / t0.elapsed().as_secs_f64().max(1e-6);
                        pb.update(el as usize, Some(loss), b_s);
                    }
                }
                backend::sync();
                let elapsed = t0.elapsed().as_secs_f64();
                let kb_s = (bytes_seen as f64) / (1024.0 * elapsed);
                let bpb_final = eval_galois_hnet_bpb(&mut tr, &val_wins);
                let vram_mb = backend::vram_used_mb();
                pb.finish();
                println!("  [GaloisHNet-v5 (Pool+3d)] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} final={:.4} | tau={:.2} chunk={:.2}B | VRAM={:.0}MB",
                         params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_final, tr.tau_pi, tr.last_mean_chunk_len, vram_mb);
                rows.push(ArenaRow { name: "GaloisHNet-v5 (Pool+3d)".into(), params, steps, kb_s, bpb_mid, bpb_final, vram_mb });
            }
            other => eprintln!("Unknown model in --models: {}", other),
        }
    }

    println!("\n==========================================================================================");
    println!("  SUMMARY ({:.0}s Equal Wall-Clock | Exact Bits-per-Byte on identical raw UTF-8)", seconds);
    println!("  {:<22} | {:>8} | {:>6} | {:>9} | {:>9} | {:>9} | {:>7}",
             "Model", "Params", "Steps", "KB/s", "BPB@mid", "BPB@end", "VRAM");
    println!("  {:-<22}-+-{:-<8}-+-{:-<6}-+-{:-<9}-+-{:-<9}-+-{:-<9}-+-{:-<7}", "", "", "", "", "", "", "");
    for r in &rows {
        println!("  {:<22} | {:>7.2}M | {:>6} | {:>7.1}KB | {:>9.4} | {:>9.4} | {:>5.0}MB",
                 r.name, r.params as f64 / 1e6, r.steps, r.kb_s, r.bpb_mid, r.bpb_final, r.vram_mb);
    }
    println!("==========================================================================================");
}
