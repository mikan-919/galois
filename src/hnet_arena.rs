//! Gate 0: Fair Apples-to-Apples BPE vs Byte vs H-Net Arena (`galois hnet-arena`)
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
use crate::galois_hnet::{GaloisHNetTrainer, HNetV10Cfg, PixelHNetTrainer};
use crate::looped_comm::LoopedCommTrainer;
use crate::req_board::ReqBoardTrainer;
use crate::block_rr::BlockRRTrainer;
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

fn eval_lcomm_bpb(tr: &LoopedCommTrainer, wins: &[ValWindow]) -> f64 {
    let mut total_nats = 0.0f64;
    let mut total_bytes = 0usize;
    for w in wins {
        let n = w.bpe_tokens.len() - 1;
        let x = &w.bpe_tokens[..n];
        let y = &w.bpe_tokens[1..];
        let loss_per_tok = tr.eval_loss(x, y) as f64;
        total_nats += loss_per_tok * (n as f64);
        total_bytes += w.utf8_len;
    }
    total_nats / (total_bytes as f64 * LN2)
}

fn eval_reqboard_bpb(tr: &ReqBoardTrainer, wins: &[ValWindow]) -> f64 {
    let mut total_nats = 0.0f64;
    let mut total_bytes = 0usize;
    for w in wins {
        let n = w.bpe_tokens.len() - 1;
        let x = &w.bpe_tokens[..n];
        let y = &w.bpe_tokens[1..];
        total_nats += tr.eval_loss_sum(x, y, 1, n);
        total_bytes += w.utf8_len;
    }
    total_nats / (total_bytes as f64 * LN2)
}

fn eval_block_rr_bpb(tr: &BlockRRTrainer, wins: &[ValWindow]) -> f64 {
    let mut total_nats = 0.0f64;
    let mut total_bytes = 0usize;
    for w in wins {
        let n = w.bpe_tokens.len() - 1;
        let x = &w.bpe_tokens[..n];
        let y = &w.bpe_tokens[1..];
        total_nats += tr.eval_loss_sum(x, y, 1, n);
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

fn eval_pixel_hnet_bpb(tr: &mut PixelHNetTrainer, wins: &[ValWindow]) -> f64 {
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
                    "Usage: galois hnet-arena [--seconds 60] [--dim 512] [--heads 8] [--batch 4] [--byte-seq 1024]\n\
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
    if models.iter().any(|m| m.starts_with("bpe")) {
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
            m_name @ ("bpe" | "bpe_swa" | "bpe_mes") => {
                let mut cfg_b = bpe_cfg.clone();
                let (mut tr, label) = match m_name {
                    "bpe_swa" => {
                        cfg_b.swa_window = Some(64);
                        let mut t = FfnGridTrainer::new(cfg_b, 42, Vec::new(), AttnKind::MesKv, FfnKind::Relu2);
                        t.set_swa_prefix(bpe_layers);
                        t.set_global_key_shift(true, 42);
                        (t, "BPE-SWA(64)+KS")
                    }
                    "bpe_mes" => {
                        cfg_b.swa_window = Some(64);
                        let mut t = FfnGridTrainer::new(cfg_b, 42, Vec::new(), AttnKind::MesKv, FfnKind::Relu2);
                        t.set_swa_prefix(2);
                        t.set_global_key_shift(true, 42);
                        (t, "BPE-SWA+MES-KV")
                    }
                    _ => {
                        let mut t = FfnGridTrainer::new(cfg_b, 42, Vec::new(), AttnKind::FullCausal, FfnKind::Relu2);
                        t.set_global_key_shift(true, 42);
                        (t, "BPE-FullCausal+KS")
                    }
                };
                let params = tr.num_params();
                let mut rng = Rng::new(2026);
                let mut pb = RichProgress::new(label, seconds as usize);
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
                println!("  [{}] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} final={:.4} | VRAM={:.0}MB",
                         label, params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_final, vram_mb);
                rows.push(ArenaRow { name: label.into(), params, steps, kb_s, bpb_mid, bpb_final, vram_mb });
            }
            "lcomm_check" => {
                LoopedCommTrainer::verify_kernels_and_causality();
            }
            "reqboard_check" => {
                ReqBoardTrainer::verify_kernels_and_causality();
            }
            "block_rr_check" => {
                BlockRRTrainer::verify_kernels_and_causality();
            }
            m_name @ ("bpe_block_rr" | "bpe_block_rr_all") => {
                let (rr_layers, label): (&[usize], &str) = match m_name {
                    "bpe_block_rr_all" => (&[2, 3, 4, 5, 6, 7], "BPE-SWA+BlockRR(6L)"),
                    _                  => (&[2, 4, 6, 7],       "BPE-SWA+BlockRR(4L)"),
                };
                let mut tr = BlockRRTrainer::new(bpe_cfg.clone(), 42, Some(64), rr_layers, 16, 128);
                let params = tr.num_params();
                let mut rng = Rng::new(2026);
                let mut pb = RichProgress::new(label, seconds as usize);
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
                        bpb_mid = eval_block_rr_bpb(&tr, &val_wins);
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
                let bpb_final = eval_block_rr_bpb(&tr, &val_wins);
                let vram_mb = backend::vram_used_mb();
                pb.finish();
                println!("  [{}] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} final={:.4} | VRAM={:.0}MB",
                         label, params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_final, vram_mb);
                rows.push(ArenaRow { name: label.into(), params, steps, kb_s, bpb_mid, bpb_final, vram_mb });
            }
            m_name @ ("bpe_reqboard" | "bpe_reqboard_2l") => {
                let (rb_layers, label): (&[usize], &str) = match m_name {
                    "bpe_reqboard_2l" => (&[4, 6],    "BPE-SWA+ReqBoard-v2(2L)"),
                    _                 => (&[3, 5, 7], "BPE-SWA+ReqBoard-v2(3L)"),
                };
                let mut tr = ReqBoardTrainer::new(bpe_cfg.clone(), 42, Some(64), rb_layers, 4);
                let params = tr.num_params();
                let mut rng = Rng::new(2026);
                let mut pb = RichProgress::new(label, seconds as usize);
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
                        bpb_mid = eval_reqboard_bpb(&tr, &val_wins);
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
                let bpb_final = eval_reqboard_bpb(&tr, &val_wins);
                let vram_mb = backend::vram_used_mb();
                pb.finish();
                println!("  [{}] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} final={:.4} | VRAM={:.0}MB",
                         label, params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_final, vram_mb);
                rows.push(ArenaRow { name: label.into(), params, steps, kb_s, bpb_mid, bpb_final, vram_mb });
            }
            m_name @ ("bpe_lcomm" | "bpe_lcomm_r1" | "bpe_lcomm_r2") => {
                let (rounds, label) = match m_name {
                    "bpe_lcomm_r1" => (1usize, "BPE-LoopedComm (R=1)"),
                    "bpe_lcomm_r2" => (2usize, "BPE-LoopedComm (R=2)"),
                    _              => (3usize, "BPE-LoopedComm (R=3)"),
                };
                let mut tr = LoopedCommTrainer::new(bpe_cfg.clone(), 42, 4, 256, rounds);
                let params = tr.num_params();
                let mut rng = Rng::new(2026);
                let mut pb = RichProgress::new(label, seconds as usize);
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
                        bpb_mid = eval_lcomm_bpb(&tr, &val_wins);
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
                let bpb_final = eval_lcomm_bpb(&tr, &val_wins);
                let vram_mb = backend::vram_used_mb();
                pb.finish();
                println!("  [{}] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} final={:.4} | VRAM={:.0}MB",
                         label, params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_final, vram_mb);
                rows.push(ArenaRow { name: label.into(), params, steps, kb_s, bpb_mid, bpb_final, vram_mb });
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
            "hnet_fast_check" => {
                GaloisHNetTrainer::verify_phase_and_mod_causality();
            }
            m_name @ ("hnet_v1" | "hnet_v2" | "hnet_v3" | "hnet_v4" | "hnet_v5" | "hnet_v6" | "hnet_v7" | "hnet_v8" | "galois_hnet"
            | "hnet_v10_monarch" | "hnet_v10_m8pp" | "hnet_v10_m8_eng" | "hnet_v10_m4_wide" | "hnet_v10_m8_deep"
            | "hnet_v10_hmoe" | "hnet_v10_hmoe4" | "hnet_v10_phasor" | "hnet_v10"
            | "hnet_unet_512" | "hnet_unet_640" | "hnet_unet_768" | "hnet_unet_1024_2l"
            | "hnet_unet_832" | "hnet_unet_256_768_4l"
            | "hnet_unet2_768" | "hnet_unet2_768_3l"
            | "hnet_phase_448" | "hnet_phase_320" | "hnet_phase_256"
            | "hnet_mod_3l" | "hnet_mod_4l"
            | "hnet_micro_enc" | "hnet_asym_outer" | "hnet_asym_swa" | "hnet_asym_swa_dtpr"
            | "hnet_micro_fcdtpr" | "hnet_asym_fcdtpr" | "hnet_asym_fcdtpr_dyn"
            | "hnet_micro1x_24b" | "hnet_microx2_12b" | "hnet_microx2_24b"
            | "hnet_microx2_swa24b" | "hnet_microx2_dtpr24b"
            | "hnet_1024_8l_1x" | "hnet_1024_8l_x2_24b" | "hnet_1024_8l_x2swa24b" | "hnet_1024_8l_x2dtpr24b"
            | "hnet_dtpr_static" | "hnet_dtpr_dyn"
            | "hnet_micro_dtpr" | "hnet_asym_dtpr") => {
                let (v10_cfg, label, override_layers, override_dim, override_heads, trunk_swa_win) = match m_name {
                    "hnet_v10_monarch" => (HNetV10Cfg::monarch(), "HNet-v10 (Monarch8)", 0usize, 0usize, 0usize, 0usize),
                    "hnet_v10_m8pp"    => (HNetV10Cfg::monarch_pp(), "HNet-v10.1 (Mon8++)", 0usize, 0usize, 0usize, 0usize),
                    "hnet_v10_m8_eng"  => (HNetV10Cfg::monarch8_iso_engram(), "HNet-v10 (Mon8-IsoEng)", 0usize, 0usize, 0usize, 0usize),
                    "hnet_v10_m4_wide" => (HNetV10Cfg::monarch4_iso_wide(), "HNet-v10 (Mon4-IsoWide)", 0usize, 0usize, 0usize, 0usize),
                    "hnet_v10_m8_deep" => (HNetV10Cfg::monarch(), "HNet-v10 (Mon8-Iso16L)", 16usize, 0usize, 0usize, 0usize),
                    "hnet_v10_hmoe"    => (HNetV10Cfg::hmon_moe_8x8(), "HNet-v10 (H-MonMoE8x8)", 0usize, 0usize, 0usize, 0usize),
                    "hnet_v10_hmoe4"   => (HNetV10Cfg::hmon_moe_8x4(), "HNet-v10 (H-MonMoE8x4)", 0usize, 0usize, 0usize, 0usize),
                    "hnet_v10_phasor"  => (HNetV10Cfg::phasor(5.3), "HNet-v10 (Phasor5.3)", 0usize, 0usize, 0usize, 0usize),
                    "hnet_v10"         => (HNetV10Cfg::combined(5.3), "HNet-v10 (Phasor+Mon)", 0usize, 0usize, 0usize, 0usize),
                    "hnet_unet_512"    => (HNetV10Cfg::v9_unet(384), "HNet-UNet (384->512 8L)", 8usize, 512usize, 8usize, 0usize),
                    "hnet_unet_640"    => (HNetV10Cfg::v9_unet(384), "HNet-UNet (384->640 5L)", 5usize, 640usize, 10usize, 0usize),
                    "hnet_unet_768"    => (HNetV10Cfg::v9_unet(384), "HNet-UNet (384->768 3L)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_unet_1024_2l"=> (HNetV10Cfg::v9_unet(384), "HNet-UNet (384->1024 2L)", 2usize, 1024usize, 16usize, 0usize),
                    "hnet_unet_832"    => (HNetV10Cfg::v9_unet(384), "HNet-UNet (384->832 3L)", 3usize, 832usize, 13usize, 0usize),
                    "hnet_unet_256_768_4l" => (HNetV10Cfg::v9_unet(256), "HNet-UNet (256->768 4L)", 4usize, 768usize, 12usize, 0usize),
                    "hnet_unet2_768"   => (HNetV10Cfg::v9_unet2(384, 768, 2, 12), "HNet-UNet2 (384->512->768 2L)", 1usize, 512usize, 8usize, 0usize),
                    "hnet_unet2_768_3l"=> (HNetV10Cfg::v9_unet2(256, 768, 3, 12), "HNet-UNet2 (256->512->768 3L)", 1usize, 512usize, 8usize, 0usize),
                    "hnet_phase_448"   => (HNetV10Cfg::v9_phase(384, 0.0, 2, 4), "HNet-Phase (3L m=448)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_phase_320"   => (HNetV10Cfg::v9_phase(384, 3.25, 2, 4), "HNet-Phase (3L m=320)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_phase_256"   => (HNetV10Cfg::v9_phase(384, 4.05, 2, 4), "HNet-Phase (3L m=256)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_mod_3l"      => (HNetV10Cfg::v9_phase_mod(384, 0.0, 2, 4, 3, 2), "HNet-MoD (3L 448/192)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_mod_4l"      => (HNetV10Cfg::v9_phase_mod(384, 2.70, 2, 4, 2, 2), "HNet-MoD (4L 384/192)", 4usize, 768usize, 12usize, 0usize),
                    "hnet_micro_enc"   => (HNetV10Cfg::v9_unet_asym(384, true, 1, 0), "HNet-MicroEnc (0:1 768 3L)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_asym_outer"  => (HNetV10Cfg::v9_unet_asym(384, true, 2, 0), "HNet-AsymOuter (0:2 768 3L)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_asym_swa"    => (HNetV10Cfg::v9_unet_asym_swa(384, true, 32, 0), "HNet-AsymSWA (0:SWA32 3L)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_asym_swa_dtpr"=> (HNetV10Cfg::v9_unet_asym_swa(384, true, 32, 1), "HNet-AsymSWA+DTPR (768 3L)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_micro_fcdtpr"=> (HNetV10Cfg::v9_unet_asym(384, true, 1, 1), "HNet-Micro+DTPR (0:1 FC+DTPR)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_asym_fcdtpr" => (HNetV10Cfg::v9_unet_asym(384, true, 2, 1), "HNet-Asym+DTPR (0:2 FC+DTPR)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_asym_fcdtpr_dyn"=> (HNetV10Cfg::v9_unet_asym(384, true, 2, 2), "HNet-Asym+DTPR-Dyn (0:2 3L)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_micro1x_24b" => (HNetV10Cfg::v9_micro_1x(384, 24.0, 1), "HNet-Micro1x-24B (1->24B)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_microx2_12b" => (HNetV10Cfg::v9_micro_x2(384, 3.5, 12.0, 1), "HNet-MicroX2-12B (1->3.5->12B)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_microx2_24b" => (HNetV10Cfg::v9_micro_x2(384, 4.3, 24.0, 1), "HNet-MicroX2-24B (1->4.3->24B)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_microx2_swa24b" => (HNetV10Cfg::v9_micro_x2_plus(384, 4.0, 24.0, 1, 1), "HNet-MicroX2+-SWA (1->4->24B)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_microx2_dtpr24b"=> (HNetV10Cfg::v9_micro_x2_plus(384, 4.0, 24.0, 1, 2), "HNet-MicroX2+-DTPR (1->4->24B)", 3usize, 768usize, 12usize, 0usize),
                    "hnet_1024_8l_1x"     => (HNetV10Cfg::v9_unet_asym(384, true, 1, 1), "HNet-1024-8L 1x (~2.5B)", 8usize, 1024usize, 16usize, 0usize),
                    "hnet_1024_8l_x2_24b" => (HNetV10Cfg::v9_micro_x2(384, 4.3, 24.0, 1), "HNet-1024-8L X2-24B (Canon)", 8usize, 1024usize, 16usize, 0usize),
                    "hnet_1024_8l_x2swa24b"=> (HNetV10Cfg::v9_micro_x2_plus(384, 4.0, 24.0, 1, 1), "HNet-1024-8L X2+-SWA (24B)", 8usize, 1024usize, 16usize, 0usize),
                    "hnet_1024_8l_x2dtpr24b"=> (HNetV10Cfg::v9_micro_x2_plus(384, 4.0, 24.0, 1, 2), "HNet-1024-8L X2+-DTPR (24B)", 8usize, 1024usize, 16usize, 0usize),
                    "hnet_dtpr_static" => (HNetV10Cfg::v9_unet_asym(384, false, 1, 1), "HNet-DTPR-H (Static 768 3L)", 3usize, 768usize, 12usize, 128usize),
                    "hnet_dtpr_dyn"    => (HNetV10Cfg::v9_unet_asym(384, false, 1, 2), "HNet-DTPR-H (Dyn 768 3L)", 3usize, 768usize, 12usize, 128usize),
                    "hnet_micro_dtpr"  => (HNetV10Cfg::v9_unet_asym(384, true, 1, 1), "HNet-MicroDTPR (0:1+DTPR 3L)", 3usize, 768usize, 12usize, 128usize),
                    "hnet_asym_dtpr"   => (HNetV10Cfg::v9_unet_asym(384, true, 2, 1), "HNet-AsymDTPR (0:2+DTPR 3L)", 3usize, 768usize, 12usize, 128usize),
                    _                  => (HNetV10Cfg::v9(), "GaloisHNet-v9 (Base)", 0usize, 0usize, 0usize, 0usize),
                };
                // Keep 7L Trunk by default; override_layers > 0 for Iso-Param depth/width scaling
                let v7_layers = if override_layers > 0 {
                    override_layers
                } else {
                    ((bpe_target_params.saturating_sub(19_680_000)) / (12 * dim * dim)).max(4)
                };
                let eff_dim = if override_dim > 0 { override_dim } else { dim };
                let eff_heads = if override_heads > 0 { override_heads } else { n_heads };
                let mut cfg = make_cfg(256, eff_dim, eff_heads, v7_layers, trunk_swa_win);
                cfg.adaptive_head = 0;
                let mut tr = GaloisHNetTrainer::new_v10(cfg, 42, v10_cfg);
                let params = tr.num_params();
                let mut rng = Rng::new(2026);
                let mut pb = RichProgress::new(label, seconds as usize);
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
                let s2_info = if let Some(ref m2) = tr.micro2 {
                    format!(" s2_tau={:.1} s2={:.2}B", m2.tau_pi2, m2.last_mean_s2_bytes)
                } else {
                    String::new()
                };
                println!("  [{}] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} final={:.4} | tau={:.2} chunk={:.2}B{} | VRAM={:.0}MB",
                         label, params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_final, tr.tau_pi, tr.last_mean_chunk_len, s2_info, vram_mb);
                rows.push(ArenaRow { name: label.into(), params, steps, kb_s, bpb_mid, bpb_final, vram_mb });
            }
            "pixel_check" => {
                PixelHNetTrainer::verify_kernels_and_causality();
            }
            m_name @ ("pixel_k4" | "pixel_k3" | "pixel_k4_m4") => {
                let (patch_k, n_layers, mon_g, mon_hg, label) = match m_name {
                    "pixel_k3"    => (3usize, 8usize, 0usize, 0usize, "PixelHNet-v11 (K=3 8L)"),
                    "pixel_k4_m4" => (4usize, 10usize, 4usize, 1024usize, "PixelHNet-v11 (K=4 M4)"),
                    _             => (4usize, 8usize, 0usize, 0usize, "PixelHNet-v11 (K=4 8L)"),
                };
                let mut cfg = make_cfg(256, dim, n_heads, n_layers, 0);
                cfg.adaptive_head = 0;
                let mut tr = PixelHNetTrainer::new(cfg, 42, patch_k, mon_g, mon_hg);
                let params = tr.num_params();
                let mut rng = Rng::new(2026);
                let mut pb = RichProgress::new(label, seconds as usize);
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
                        bpb_mid = eval_pixel_hnet_bpb(&mut tr, &val_wins);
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
                let bpb_final = eval_pixel_hnet_bpb(&mut tr, &val_wins);
                let vram_mb = backend::vram_used_mb();
                pb.finish();
                println!("  [{}] {:.2}M | {} steps | {:.1} KB/s | BPB mid={:.4} final={:.4} | VRAM={:.0}MB",
                         label, params as f64 / 1e6, steps, kb_s, bpb_mid, bpb_final, vram_mb);
                rows.push(ArenaRow { name: label.into(), params, steps, kb_s, bpb_mid, bpb_final, vram_mb });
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
