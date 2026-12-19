#[allow(unused_imports)]
use super::*;

pub(crate) fn argmax_last(logits: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

pub(crate) fn verify_suite(llama: &LlamaModel, galois: &GaloisModel) -> (f32, f32, f32, f32, f32) {
    backend::set_tf32(false);

    let mut rng = Rng::new(777);
    let xe = rng.normal_buf(16 * galois.cfg.dim, 1.0);
    let xo = rng.normal_buf(16 * galois.cfg.dim, 1.0);
    let (c, d) = galois.liftings[0].forward_lift(&xe, &xo, 16);
    let (xe_r, xo_r) = galois.liftings[0].inverse_lift(&c, &d, 16);
    let inv_err =
        max_abs_diff(&xe.to_vec(), &xe_r.to_vec()).max(max_abs_diff(&xo.to_vec(), &xo_r.to_vec()));
    assert!(
        inv_err < 1e-5,
        "Lifting invertibility failed: {:.3e}",
        inv_err
    );

    let v = galois.cfg.vocab_size;
    let x1: Vec<usize> = (0..65).map(|i| (i * 17 + 3) % v).collect();
    let mut x2 = x1.clone();
    for t in 32..65 {
        x2[t] = (x2[t] + 11) % v;
    }
    let l_o1 = llama.forward_full(&x1).to_vec();
    let l_o2 = llama.forward_full(&x2).to_vec();
    let llama_leak = max_abs_diff(&l_o1[..32 * v], &l_o2[..32 * v]);
    assert!(
        llama_leak < 1e-5,
        "Llama causality leak: {:.3e}",
        llama_leak
    );

    let g_o1 = galois.forward_full(&x1).to_vec();
    let g_o2 = galois.forward_full(&x2).to_vec();
    let galois_leak = max_abs_diff(&g_o1[..32 * v], &g_o2[..32 * v]);
    assert!(
        galois_leak < 1e-5,
        "Galois causality leak: {:.3e}",
        galois_leak
    );

    let w = galois.cfg.swa_window.unwrap_or(64);
    let l_pre = w + 19;
    let l_tot = l_pre + 25;
    let seq: Vec<usize> = (0..l_tot).map(|i| (i * 31 + 7) % v).collect();

    let l_full = llama.forward_full(&seq).to_vec();
    let mut l_cache = llama.alloc_cache(l_tot + 8);
    let l_pre_out = llama.forward_prefill(&seq[..l_pre], &mut l_cache).to_vec();
    let mut llama_eq = max_abs_diff(&l_pre_out, &l_full[(l_pre - 1) * v..l_pre * v]);
    for t in l_pre..l_tot {
        let st = llama.forward_step(seq[t], &mut l_cache).to_vec();
        llama_eq = llama_eq.max(max_abs_diff(&st, &l_full[t * v..(t + 1) * v]));
    }
    assert!(
        llama_eq < 1e-3,
        "Llama Prefill+Decode mismatch: {:.3e}",
        llama_eq
    );

    let g_full = galois.forward_full(&seq).to_vec();
    let mut g_cache = galois.alloc_cache(l_tot + 8);
    let g_pre_out = galois.forward_prefill(&seq[..l_pre], &mut g_cache).to_vec();
    let mut galois_eq = max_abs_diff(&g_pre_out, &g_full[(l_pre - 1) * v..l_pre * v]);
    for t in l_pre..l_tot {
        let st = galois.forward_step(seq[t], &mut g_cache).to_vec();
        galois_eq = galois_eq.max(max_abs_diff(&st, &g_full[t * v..(t + 1) * v]));
    }
    assert!(
        galois_eq < 1e-3,
        "Galois Prefill+Decode mismatch: {:.3e}",
        galois_eq
    );

    backend::set_tf32(true);
    (inv_err, llama_leak, galois_leak, llama_eq, galois_eq)
}

pub(crate) fn bench_llama(
    model: &LlamaModel,
    ctx_len: usize,
    decode_tokens: usize,
    repeats: usize,
) -> (f64, f64, f64) {
    let prompt: Vec<usize> = (0..ctx_len)
        .map(|i| (i * 13 + 5) % model.cfg.vocab_size)
        .collect();
    let max_len = ctx_len + decode_tokens + 8;

    let mut cache = model.alloc_cache(max_len);
    let mut tok = argmax_last(&model.forward_prefill(&prompt, &mut cache).to_vec());
    for _ in 0..2 {
        tok = argmax_last(&model.forward_step(tok, &mut cache).to_vec());
    }
    backend::sync();

    let mut pf_ms = Vec::with_capacity(repeats);
    let mut dc_ms = Vec::with_capacity(repeats);
    let mut kv_mb = 0.0;

    for _ in 0..repeats {
        let mut cache = model.alloc_cache(max_len);
        backend::sync();
        let t0 = Instant::now();
        let logits = model.forward_prefill(&prompt, &mut cache);
        backend::sync();
        pf_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let mut tok = argmax_last(&logits.to_vec());
        backend::sync();
        let t1 = Instant::now();
        for _ in 0..decode_tokens {
            let l = model.forward_step(tok, &mut cache);
            tok = argmax_last(&l.to_vec());
        }
        backend::sync();
        dc_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        kv_mb = (LlamaModel::cache_active_bytes(&cache) as f64) / (1024.0 * 1024.0);
    }

    pf_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dc_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (
        pf_ms[pf_ms.len() / 2],
        (decode_tokens as f64) / (dc_ms[dc_ms.len() / 2] / 1000.0),
        kv_mb,
    )
}

pub(crate) fn bench_galois(
    model: &GaloisModel,
    ctx_len: usize,
    decode_tokens: usize,
    repeats: usize,
) -> (f64, f64, f64) {
    let prompt: Vec<usize> = (0..ctx_len)
        .map(|i| (i * 13 + 5) % model.cfg.vocab_size)
        .collect();
    let max_len = ctx_len + decode_tokens + 8;

    let mut cache = model.alloc_cache(max_len);
    let mut tok = argmax_last(&model.forward_prefill(&prompt, &mut cache).to_vec());
    for _ in 0..2 {
        tok = argmax_last(&model.forward_step(tok, &mut cache).to_vec());
    }
    backend::sync();

    let mut pf_ms = Vec::with_capacity(repeats);
    let mut dc_ms = Vec::with_capacity(repeats);
    let mut kv_mb = 0.0;

    for _ in 0..repeats {
        let mut cache = model.alloc_cache(max_len);
        backend::sync();
        let t0 = Instant::now();
        let logits = model.forward_prefill(&prompt, &mut cache);
        backend::sync();
        pf_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

        let mut tok = argmax_last(&logits.to_vec());
        backend::sync();
        let t1 = Instant::now();
        for _ in 0..decode_tokens {
            let l = model.forward_step(tok, &mut cache);
            tok = argmax_last(&l.to_vec());
        }
        backend::sync();
        dc_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        kv_mb = (cache.active_bytes() as f64) / (1024.0 * 1024.0);
    }

    pf_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    dc_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (
        pf_ms[pf_ms.len() / 2],
        (decode_tokens as f64) / (dc_ms[dc_ms.len() / 2] / 1000.0),
        kv_mb,
    )
}

pub(crate) fn cosine_lr(step: usize, total_steps: usize, max_lr: f32) -> f32 {
    let warmup = (total_steps / 20).max(1);
    if step < warmup {
        max_lr * ((step + 1) as f32 / warmup as f32)
    } else {
        let p = ((step - warmup) as f32 / (total_steps - warmup).max(1) as f32).min(1.0);
        max_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
    }
}

pub(crate) fn wsd_lr(step: usize, total_steps: usize, max_lr: f32) -> f32 {
    let warmup = (total_steps / 10).clamp(1, 500);
    let decay_start = (total_steps * 85) / 100;
    if step < warmup {
        max_lr * ((step + 1) as f32 / warmup as f32)
    } else if step < decay_start {
        max_lr
    } else {
        let p = ((step - decay_start) as f32 / (total_steps - decay_start).max(1) as f32).min(1.0);
        max_lr * (1.0 - 0.98 * p)
    }
}

pub(crate) fn append_csv(
    path: &Option<String>,
    step: usize,
    tokens: usize,
    loss: f32,
    val_loss: Option<f32>,
    lr: f32,
    tok_s: f64,
    elapsed_s: f64,
) {
    if let Some(p) = path {
        let need_header = !Path::new(p).exists();
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p) {
            if need_header {
                let _ = writeln!(f, "step,tokens,loss,val_loss,lr,tok_s,elapsed_s");
            }
            let v_str = val_loss.map(|v| format!("{:.6}", v)).unwrap_or_default();
            let _ = writeln!(
                f,
                "{},{},{:.6},{},{:.6e},{:.1},{:.2}",
                step, tokens, loss, v_str, lr, tok_s, elapsed_s
            );
            let _ = f.flush();
        }
    }
}

pub(crate) fn build_or_load_freq_lut(train_path: &Option<String>, vocab_size: usize) -> Vec<usize> {
    let lut_path = format!("data/freq_lut_{}.bin", vocab_size);
    if let Ok(bytes) = std::fs::read(&lut_path) {
        if bytes.len() == vocab_size * 4 {
            let mut lut = Vec::with_capacity(vocab_size);
            for c in bytes.chunks_exact(4) {
                lut.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize);
            }
            return lut;
        }
    }
    let mut counts = vec![0u64; vocab_size];
    if let Some(p) = train_path {
        if let Ok(mut f) = std::fs::File::open(p) {
            use std::io::Read;
            let mut buf = vec![0u8; 4 * 1024 * 1024]; // 2M tokens per read
            let max_tokens = 20_000_000usize;
            let mut seen = 0usize;
            while seen < max_tokens {
                let n = f.read(&mut buf).unwrap_or(0);
                if n < 2 {
                    break;
                }
                for c in buf[..n & !1].chunks_exact(2) {
                    let id = u16::from_le_bytes([c[0], c[1]]) as usize;
                    if id < vocab_size {
                        counts[id] += 1;
                    }
                }
                seen += n / 2;
            }
        }
    }
    let mut order: Vec<usize> = (0..vocab_size).collect();
    order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));
    let mut tok_to_rank = vec![0usize; vocab_size];
    for (rank, &tok) in order.iter().enumerate() {
        tok_to_rank[tok] = rank;
    }
    if train_path.is_some() {
        let mut out = Vec::with_capacity(vocab_size * 4);
        for &r in &tok_to_rank {
            out.extend_from_slice(&(r as u32).to_le_bytes());
        }
        let _ = std::fs::write(lut_path, &out);
    }
    tok_to_rank
}
