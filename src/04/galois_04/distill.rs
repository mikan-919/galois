//! Prefix-Trie Byte-Marginalized Soft-Logit Knowledge Distillation (`galois 04 distill`):
//! Distills open-weight BPE Teacher distributions (`Qwen/Qwen4-35B-A3B`, Apache-2.0, `248,320` vocab)
//! directly into tokenizer-free `Galois-04` (`ICENet` + `De-ICE` 256-byte autoregressive pyramid).
//!
//! Mathematical properties:
//! 1. **Exact Prefix-Trie Marginalization**: Projects Top-K BPE candidate `(bytes, logprob)` sets at every
//!    token boundary onto per-byte conditional distributions `P_T(b | u)` along every byte prefix `u`.
//! 2. **Calibrated Dual-Temperature KL + Hard CE**:
//!    Combines `alpha_hard * CE(b_t)` + `alpha_kl1 * KL(q^(1) || p_S^(1))` + `alpha_klt * tau^2 * KL(P_T^(tau) || p_S^(tau))`,
//!    where `P_T^(tau) = softmax(ln(q^(1)) / tau)` and `p_S^(tau) = softmax(z_S / tau)` share the exact same
//!    calibrated `tau = 1` fixed point `z_S = ln(q^(1)) + C` while amplifying dark-knowledge gradients by `tau`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::backend::{self, Buf, Rng};

use super::ckpt::{load_g04_checkpoint, save_g04_checkpoint, G04CkptMeta};
use super::engine::Galois04Engine;
use super::posttrain::{
    append_dash_metric, build_sft_masked_multipliers, cosine_schedule, load_sft_jsonl,
    G04SftExample,
};
use super::spec::Galois04Config;

const G04KD_MAGIC: &[u8; 8] = b"G04KD001";
const KD_SMOOTH_EPS: f32 = 1.0e-5;

/// Compact CSR-packed sparse byte distributions across all response bytes of 1 training record.
#[derive(Clone, Debug)]
pub struct G04KdRecord {
    pub seq: Vec<u8>,
    pub prompt_len: usize,
    /// Length `resp_len + 1`, indexing into `entries`.
    pub dist_offs: Vec<u32>,
    /// Flat `(byte_id, prob_tau1)` entries (`sum == 1.0` per response byte).
    pub entries: Vec<(u8, f32)>,
}

impl G04KdRecord {
    #[inline]
    pub fn resp_len(&self) -> usize {
        self.seq.len().saturating_sub(self.prompt_len)
    }

    #[inline]
    pub fn dist_at(&self, resp_idx: usize) -> &[(u8, f32)] {
        let s = self.dist_offs[resp_idx] as usize;
        let e = self.dist_offs[resp_idx + 1] as usize;
        &self.entries[s..e]
    }

    pub fn from_hard_sft(ex: &G04SftExample) -> Self {
        let resp = &ex.seq[ex.prompt_len..];
        let mut dist_offs = Vec::with_capacity(resp.len() + 1);
        let mut entries = Vec::with_capacity(resp.len());
        dist_offs.push(0);
        for &b in resp {
            entries.push((b, 1.0f32));
            dist_offs.push(entries.len() as u32);
        }
        Self {
            seq: ex.seq.clone(),
            prompt_len: ex.prompt_len,
            dist_offs,
            entries,
        }
    }
}

/// Pure-Rust Prefix-Trie marginalization of a BPE token's Top-K `(token_bytes, logprob)` candidates
/// along every byte offset `r = 0..chosen_bytes.len()` of `chosen_bytes`.
pub fn marginalize_token_candidates_to_bytes(
    chosen_bytes: &[u8],
    chosen_logprob: f32,
    top_candidates: &[(&[u8], f32)],
) -> Vec<Vec<(u8, f32)>> {
    if chosen_bytes.is_empty() {
        return Vec::new();
    }
    let mut dedup: BTreeMap<Vec<u8>, f32> = BTreeMap::new();
    dedup.insert(chosen_bytes.to_vec(), chosen_logprob);
    for &(cb, lp) in top_candidates {
        if cb.is_empty() || !lp.is_finite() {
            continue;
        }
        dedup
            .entry(cb.to_vec())
            .and_modify(|prev| {
                if lp > *prev {
                    *prev = lp;
                }
            })
            .or_insert(lp);
    }
    let cands: Vec<(Vec<u8>, f32)> = dedup.into_iter().collect();

    let mut per_byte = Vec::with_capacity(chosen_bytes.len());
    for r in 0..chosen_bytes.len() {
        let pref = &chosen_bytes[..r];
        let mut mx = f32::NEG_INFINITY;
        for (cb, lp) in &cands {
            if cb.len() > r && &cb[..r] == pref && *lp > mx {
                mx = *lp;
            }
        }
        let mut mass = [0.0f64; 256];
        for (cb, lp) in &cands {
            if cb.len() > r && &cb[..r] == pref {
                mass[cb[r] as usize] += ((*lp - mx) as f64).exp();
            }
        }
        let z: f64 = mass.iter().sum();
        let mut items: Vec<(u8, f32)> = (0usize..256)
            .filter_map(|b| {
                let p = (mass[b] / z.max(1e-30)) as f32;
                if p >= 1.0e-6 {
                    Some((b as u8, p))
                } else {
                    None
                }
            })
            .collect();
        items.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        items.truncate(20);
        let ch_b = chosen_bytes[r];
        if items.iter().all(|&(b, _)| b != ch_b) {
            items.push((ch_b, 1.0e-6));
        }
        let s: f32 = items.iter().map(|&(_, p)| p).sum();
        for it in &mut items {
            it.1 /= s.max(1.0e-12);
        }
        per_byte.push(items);
    }
    per_byte
}

pub fn load_g04kd_file(path: &Path, max_seq_bytes: usize) -> Vec<G04KdRecord> {
    let buf = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(
        buf.len() >= 12 && &buf[..8] == G04KD_MAGIC,
        "invalid G04KD001 header in {}",
        path.display()
    );
    let mut cur = 8usize;
    let read_u32 = |b: &[u8], off: &mut usize| -> u32 {
        let v = u32::from_le_bytes([b[*off], b[*off + 1], b[*off + 2], b[*off + 3]]);
        *off += 4;
        v
    };
    let n_recs = read_u32(&buf, &mut cur) as usize;
    let mut out = Vec::with_capacity(n_recs);

    for _ in 0..n_recs {
        let plen = read_u32(&buf, &mut cur) as usize;
        let tlen = read_u32(&buf, &mut cur) as usize;
        assert!(
            plen < tlen && cur + tlen <= buf.len(),
            "corrupt G04KD record"
        );
        let seq = buf[cur..cur + tlen].to_vec();
        cur += tlen;
        let rlen = tlen - plen;

        let mut dist_offs = Vec::with_capacity(rlen + 1);
        let mut entries = Vec::with_capacity(rlen * 2);
        dist_offs.push(0);
        for _ in 0..rlen {
            let nnz = buf[cur] as usize;
            cur += 1;
            assert!((1..=20).contains(&nnz) && cur + nnz * 5 <= buf.len());
            let mut sum_p = 0.0f32;
            let start_e = entries.len();
            for _ in 0..nnz {
                let b_id = buf[cur];
                let p =
                    f32::from_le_bytes([buf[cur + 1], buf[cur + 2], buf[cur + 3], buf[cur + 4]])
                        .max(0.0);
                cur += 5;
                entries.push((b_id, p));
                sum_p += p;
            }
            if sum_p > 0.0 {
                for it in &mut entries[start_e..] {
                    it.1 /= sum_p;
                }
            }
            dist_offs.push(entries.len() as u32);
        }

        if tlen <= max_seq_bytes && rlen >= 8 {
            out.push(G04KdRecord {
                seq,
                prompt_len: plen,
                dist_offs,
                entries,
            });
        }
    }
    assert!(
        !out.is_empty(),
        "No valid KD records loaded from {}",
        path.display()
    );
    out
}

/// Computes calibrated Dual-Temperature Byte-Trie KD gradient `d_z[0..256]` and returns
/// `(hard_nll_nats, forward_kl1_nats)` for 1 response byte row.
pub fn compute_byte_kd_row_grad(
    z_s: &[f32],
    target_b: u8,
    dist: &[(u8, f32)],
    alpha_kl1: f32,
    alpha_klt: f32,
    kd_temp: f32,
    inv_total_resp: f32,
    out_grad: &mut [f32],
) -> (f64, f64) {
    debug_assert_eq!(z_s.len(), 256);
    debug_assert_eq!(out_grad.len(), 256);

    let mx1 = z_s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p_s1 = [0.0f32; 256];
    let mut sum1 = 0.0f32;
    for c in 0..256 {
        let e = (z_s[c] - mx1).exp();
        p_s1[c] = e;
        sum1 += e;
    }
    let lse1 = mx1 + sum1.max(1.0e-30).ln();
    let inv_sum1 = 1.0 / sum1.max(1.0e-30);
    for p in &mut p_s1 {
        *p *= inv_sum1;
    }
    let hard_nll = (lse1 - z_s[target_b as usize]) as f64;

    // Fast path for exact 1-hot positions (`<|end|>` or hard SFT replay)
    if dist.len() == 1 && dist[0].0 == target_b && dist[0].1 >= 0.9999 {
        for c in 0..256 {
            let ind = if c == target_b as usize { 1.0 } else { 0.0 };
            out_grad[c] = inv_total_resp * (p_s1[c] - ind);
        }
        return (hard_nll, hard_nll);
    }

    let alpha_hard = (1.0 - alpha_kl1 - alpha_klt).max(0.0);
    let base_q = KD_SMOOTH_EPS / 256.0;
    let keep_q = 1.0 - KD_SMOOTH_EPS;
    let mut q1 = [base_q; 256];
    for &(b_id, p) in dist {
        q1[b_id as usize] += keep_q * p;
    }

    let mut kl1 = 0.0f64;
    for c in 0..256 {
        let qc = q1[c] as f64;
        let ln_ps = (z_s[c] - lse1) as f64;
        kl1 += qc * (qc.ln() - ln_ps);
    }

    if alpha_klt > 0.0 && kd_temp > 1.0e-3 {
        let inv_tau = 1.0 / kd_temp;
        let mut t_logits = [0.0f32; 256];
        let mut mxt_t = f32::NEG_INFINITY;
        let mut mxt_s = f32::NEG_INFINITY;
        for c in 0..256 {
            let tl = q1[c].max(1.0e-30).ln() * inv_tau;
            t_logits[c] = tl;
            if tl > mxt_t {
                mxt_t = tl;
            }
            let sl = z_s[c] * inv_tau;
            if sl > mxt_s {
                mxt_s = sl;
            }
        }
        let mut p_tt = [0.0f32; 256];
        let mut p_st = [0.0f32; 256];
        let mut sum_tt = 0.0f32;
        let mut sum_st = 0.0f32;
        for c in 0..256 {
            let et = (t_logits[c] - mxt_t).exp();
            let es = (z_s[c] * inv_tau - mxt_s).exp();
            p_tt[c] = et;
            p_st[c] = es;
            sum_tt += et;
            sum_st += es;
        }
        let inv_tt = 1.0 / sum_tt.max(1.0e-30);
        let inv_st = 1.0 / sum_st.max(1.0e-30);
        for c in 0..256 {
            p_tt[c] *= inv_tt;
            p_st[c] *= inv_st;
            let ind = if c == target_b as usize { 1.0 } else { 0.0 };
            let g = alpha_hard * (p_s1[c] - ind)
                + alpha_kl1 * (p_s1[c] - q1[c])
                + alpha_klt * kd_temp * (p_st[c] - p_tt[c]);
            out_grad[c] = inv_total_resp * g;
        }
    } else {
        let w_kl = alpha_kl1 + alpha_klt;
        for c in 0..256 {
            let ind = if c == target_b as usize { 1.0 } else { 0.0 };
            let g = alpha_hard * (p_s1[c] - ind) + w_kl * (p_s1[c] - q1[c]);
            out_grad[c] = inv_total_resp * g;
        }
    }

    (hard_nll.max(0.0), kl1.max(0.0))
}

/// Evaluates both Hard Response BPB and Soft Forward-KL (`bits/byte`) against Teacher `P_T(b | u)`.
pub fn eval_kd_bpb_and_kl(
    eng: &mut Galois04Engine,
    val: &[G04KdRecord],
    max_loops: usize,
    tau_exit: f32,
) -> (f64, f64, f32) {
    let chunk_sz = if eng.cfg.d3_phrase >= 768 { 8 } else { 16 };
    let mut tot_nll = 0.0f64;
    let mut tot_kl = 0.0f64;
    let mut tot_resp_b = 0usize;
    let mut depth_acc = 0.0f64;
    let mut n_chunks = 0usize;
    let mut dummy_grad = [0.0f32; 256];

    for chunk in val.chunks(chunk_sz) {
        let slices: Vec<&[u8]> = chunk.iter().map(|r| r.seq.as_slice()).collect();
        let mut logits_host: Vec<f32> = Vec::new();
        let (offs, _, depth) = eng.forward_custom_logit_grad_batch(
            &slices,
            max_loops,
            tau_exit,
            false,
            true,
            false,
            |_, logits_opt, _| {
                logits_host = logits_opt.expect("save_logits=true").to_vec();
                None
            },
        );
        depth_acc += depth as f64;
        n_chunks += 1;
        for (i, rec) in chunk.iter().enumerate() {
            let s0 = offs[i] as usize;
            let s1 = offs[i + 1] as usize;
            let r0 = (s0 + rec.prompt_len).min(s1);
            for (r_idx, pos) in (r0..s1).enumerate() {
                let z_row = &logits_host[pos * 256..(pos + 1) * 256];
                let tb = rec.seq[rec.prompt_len + r_idx];
                let dist = rec.dist_at(r_idx);
                let (nll, kl1) =
                    compute_byte_kd_row_grad(z_row, tb, dist, 1.0, 0.0, 1.0, 0.0, &mut dummy_grad);
                tot_nll += nll;
                tot_kl += kl1;
                tot_resp_b += 1;
            }
        }
    }
    let denom = (tot_resp_b.max(1) as f64) * std::f64::consts::LN_2;
    (
        tot_nll / denom,
        tot_kl / denom,
        (depth_acc / (n_chunks.max(1) as f64)) as f32,
    )
}

pub fn run_distill_cli(args: &[String]) {
    let mut preset = "base-200m".to_string();
    let mut base_ckpt =
        PathBuf::from("checkpoints_galois_04/runs/base-200m/s2_sft_magpie_clean/best.g04.ckpt");
    if !base_ckpt.exists() {
        base_ckpt = PathBuf::from(
            "checkpoints_galois_04/runs/base-200m/s1b_cooldown_from_63940/best.g04.ckpt",
        );
    }
    let mut train_kd_path =
        PathBuf::from("data/galois_03/s2_kd/galois04_qwen4_35ba3b_kd_train.g04kd");
    let mut val_kd_path = PathBuf::from("data/galois_03/s2_kd/galois04_qwen4_35ba3b_kd_val.g04kd");
    let mut replay_sft_path: Option<PathBuf> = Some(PathBuf::from(
        "data/galois_03/s2_sft/galois04_magpie_clean_sft_train.jsonl",
    ));
    let mut replay_per_batch = 4usize;
    let mut out_dir =
        PathBuf::from("checkpoints_galois_04/runs/base-200m/s2_kd_qwen4_35ba3b_bytetrie");
    let mut steps = 400usize;
    let mut batch_size = 16usize;
    let mut max_seq_bytes = 2048usize;
    let mut max_lr_muon = 1.8e-4f32;
    let mut max_lr_vec = 6.0e-5f32;
    let mut alpha_kl1 = 0.45f32;
    let mut alpha_klt = 0.35f32;
    let mut kd_temp = 2.0f32;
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
                train_kd_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--val" if i + 1 < args.len() => {
                val_kd_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--replay-sft" if i + 1 < args.len() => {
                let v = &args[i + 1];
                replay_sft_path = if v == "none" || v.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(v))
                };
                i += 2;
            }
            "--replay-per-batch" if i + 1 < args.len() => {
                replay_per_batch = args[i + 1].parse().unwrap_or(replay_per_batch);
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps = args[i + 1].parse().unwrap_or(steps).max(1);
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
            "--alpha-kl1" if i + 1 < args.len() => {
                alpha_kl1 = args[i + 1].parse().unwrap_or(alpha_kl1);
                i += 2;
            }
            "--alpha-klt" if i + 1 < args.len() => {
                alpha_klt = args[i + 1].parse().unwrap_or(alpha_klt);
                i += 2;
            }
            "--kd-temp" if i + 1 < args.len() => {
                kd_temp = args[i + 1].parse().unwrap_or(kd_temp);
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
        max_lr_vec = max_lr_muon / 3.0;
    }

    let cfg = Galois04Config::from_preset(&preset).expect("unknown Galois-04 preset");
    cfg.validate_invariants()
        .expect("Galois-04 invariant check failed");
    fs::create_dir_all(&out_dir).expect("create KD out_dir");

    let train_kd = load_g04kd_file(&train_kd_path, max_seq_bytes);
    let val_kd = load_g04kd_file(&val_kd_path, max_seq_bytes);
    let replay_kd: Vec<G04KdRecord> = replay_sft_path
        .filter(|p| p.exists() && replay_per_batch > 0)
        .map(|p| {
            load_sft_jsonl(&p, max_seq_bytes)
                .iter()
                .map(G04KdRecord::from_hard_sft)
                .collect()
        })
        .unwrap_or_default();
    let eff_replay = if replay_kd.is_empty() {
        0
    } else {
        replay_per_batch.min(batch_size / 2)
    };

    let mut eng = Galois04Engine::new(cfg.clone(), 0x2026_0435);
    let base_meta = load_g04_checkpoint(&base_ckpt, &mut eng)
        .unwrap_or_else(|e| panic!("load base checkpoint {}: {e}", base_ckpt.display()));
    eng.reset_optimizer_moments();

    let r_loops = cfg.max_arl_loops_train.max(cfg.min_arl_loops);
    let micro_bsz = if cfg.d3_phrase >= 768 { 8 } else { 16 }.min(batch_size);
    let (init_bpb, init_kl, init_arl) = eval_kd_bpb_and_kl(&mut eng, &val_kd, r_loops, tau_exit);
    println!(
        "[Galois-04 Byte-Trie KD] Loaded '{}' (preset={}, base_step={}, base_val={:.4}, R={}..{}, micro_bsz={}) | kd_train={} kd_val={} replay={} ({}/batch) | alpha=(hard={:.2}, kl1={:.2}, klt={:.2}@T={:.1}) | Step-0 Val BPB={:.5} KL={:.5} bpb (ARL={:.2})",
        base_ckpt.display(),
        cfg.preset,
        base_meta.step,
        base_meta.best_val_bpb,
        cfg.min_arl_loops,
        r_loops,
        micro_bsz,
        train_kd.len(),
        val_kd.len(),
        replay_kd.len(),
        eff_replay,
        (1.0 - alpha_kl1 - alpha_klt).max(0.0),
        alpha_kl1,
        alpha_klt,
        kd_temp,
        init_bpb,
        init_kl,
        init_arl
    );

    let best_path = out_dir.join("best.g04.ckpt");
    let latest_path = out_dir.join("latest.g04.ckpt");
    let metrics_path = out_dir.join("metrics.jsonl");
    let _ = fs::remove_file(&metrics_path);

    let mut best_val = init_bpb;
    let mut best_kl = init_kl;
    let mut bytes_seen = 0u64;
    let mut rng = Rng::new(0x517E_3503_2026);
    let mut kd_order: Vec<usize> = (0..train_kd.len()).collect();
    let mut kd_cursor = kd_order.len();
    let mut rp_order: Vec<usize> = (0..replay_kd.len()).collect();
    let mut rp_cursor = rp_order.len();

    let warmup = (steps / 12).clamp(10, 40);
    let eval_every = (steps / 10).clamp(20, 50);
    let log_every = 20usize.min(eval_every);
    let t0 = Instant::now();

    for step in 1..=steps {
        let n_kd_take = batch_size - eff_replay;
        let mut batch_recs: Vec<&G04KdRecord> = Vec::with_capacity(batch_size);
        for _ in 0..n_kd_take {
            if kd_cursor >= kd_order.len() {
                for j in (1..kd_order.len()).rev() {
                    let k = (rng.next_u64() as usize) % (j + 1);
                    kd_order.swap(j, k);
                }
                kd_cursor = 0;
            }
            batch_recs.push(&train_kd[kd_order[kd_cursor]]);
            kd_cursor += 1;
        }
        for _ in 0..eff_replay {
            if rp_cursor >= rp_order.len() {
                for j in (1..rp_order.len()).rev() {
                    let k = (rng.next_u64() as usize) % (j + 1);
                    rp_order.swap(j, k);
                }
                rp_cursor = 0;
            }
            batch_recs.push(&replay_kd[rp_order[rp_cursor]]);
            rp_cursor += 1;
        }

        let total_resp_bytes: usize = batch_recs.iter().map(|r| r.resp_len().max(1)).sum();
        let inv_total_resp = 1.0f32 / (total_resp_bytes.max(1) as f32);

        eng.zero_grad();
        let mut step_resp_nll = 0.0f64;
        let mut step_resp_kl = 0.0f64;
        let mut step_resp_b = 0usize;
        let mut step_all_b = 0usize;
        let mut depth_sum = 0.0f32;
        let mut n_micro = 0usize;

        for sub in batch_recs.chunks(micro_bsz) {
            let slices: Vec<&[u8]> = sub.iter().map(|r| r.seq.as_slice()).collect();
            let prompt_lens: Vec<usize> = sub.iter().map(|r| r.prompt_len).collect();
            step_all_b += slices.iter().map(|s| s.len()).sum::<usize>();

            let (_, _, d_micro) = eng.forward_custom_logit_grad_batch(
                &slices,
                r_loops,
                tau_exit,
                true,
                true,
                true,
                |tape, logits_opt, _| {
                    let logits_host = logits_opt.expect("save_logits=true").to_vec();
                    let nb = tape.raw_bytes.len();
                    let mut d_logits = vec![0.0f32; nb * 256];

                    for (i, rec) in sub.iter().enumerate() {
                        let s0 = tape.seq_byte_offs[i] as usize;
                        let s1 = tape.seq_byte_offs[i + 1] as usize;
                        let r0 = (s0 + rec.prompt_len).min(s1);
                        for (r_idx, pos) in (r0..s1).enumerate() {
                            let z_row = &logits_host[pos * 256..(pos + 1) * 256];
                            let tb = rec.seq[rec.prompt_len + r_idx];
                            let dist = rec.dist_at(r_idx);
                            let out_row = &mut d_logits[pos * 256..(pos + 1) * 256];
                            let (nll, kl1) = compute_byte_kd_row_grad(
                                z_row,
                                tb,
                                dist,
                                alpha_kl1,
                                alpha_klt,
                                kd_temp,
                                inv_total_resp,
                                out_row,
                            );
                            step_resp_nll += nll;
                            step_resp_kl += kl1;
                            step_resp_b += 1;
                        }
                    }

                    let (_, word_mults, phrase_mults) =
                        build_sft_masked_multipliers(tape, &prompt_lens, inv_total_resp);
                    Some((Buf::from_slice(&d_logits), word_mults, phrase_mults))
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
        let denom = (step_resp_b.max(1) as f64) * std::f64::consts::LN_2;
        let tr_bpb = step_resp_nll / denom;
        let tr_kl = step_resp_kl / denom;
        let mean_arl = depth_sum / (n_micro.max(1) as f32);

        let should_eval = step == 1 || step % eval_every == 0 || step == steps;
        let should_log = should_eval || step % log_every == 0;
        let mut logged_val: Option<f64> = None;

        if should_eval {
            let (va_bpb, va_kl, va_arl) = eval_kd_bpb_and_kl(&mut eng, &val_kd, r_loops, tau_exit);
            logged_val = Some(va_bpb);
            let is_best = va_bpb <= best_val;
            if is_best {
                best_val = va_bpb;
                best_kl = va_kl;
                let meta = G04CkptMeta {
                    preset: cfg.preset.to_string(),
                    step,
                    bytes_seen,
                    best_val_bpb: best_val as f32,
                };
                save_g04_checkpoint(&best_path, &mut eng, &meta).expect("save best KD ckpt");
            }
            println!(
                "  [KD {:4}/{:4}] {:5.1}s | lr={:.2e} | tr_bpb={:.4} tr_kl={:.4} | val_bpb={:.5} val_kl={:.5} (best={:.5}{}) | ARL={:.2}/{:.2} | |g|={:.3} | VRAM={:.0} MiB",
                step,
                steps,
                t0.elapsed().as_secs_f64(),
                lr_muon,
                tr_bpb,
                tr_kl,
                va_bpb,
                va_kl,
                best_val,
                if is_best { " *" } else { "" },
                mean_arl,
                va_arl,
                gnorm,
                backend::vram_used_mb()
            );
        } else if should_log {
            println!(
                "  [KD {:4}/{:4}] {:5.1}s | lr={:.2e} | tr_bpb={:.4} tr_kl={:.4} | ARL={:.2} | |g|={:.3}",
                step,
                steps,
                t0.elapsed().as_secs_f64(),
                lr_muon,
                tr_bpb,
                tr_kl,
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
    save_g04_checkpoint(&latest_path, &mut eng, &final_meta).expect("save latest KD ckpt");
    println!(
        "[Galois-04 Byte-Trie KD DONE in {:.1}s] Best Val BPB = {:.5} (Step-0 {:.5}), Best Val KL = {:.5} bpb (Step-0 {:.5}) -> {}",
        t0.elapsed().as_secs_f64(),
        best_val,
        init_bpb,
        best_kl,
        init_kl,
        best_path.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_trie_marginalization_splits_multibyte_kanji_cleanly() {
        let tokyo = "東京".as_bytes(); // [E6, 9D, B1, E4, BA, AC]
        let tohoku = "東北".as_bytes(); // [E6, 9D, B1, E5, 8C, 97]
        let kyoto = "京都".as_bytes(); // [E4, BA, AC, E9, 83, BD]

        let per_byte = marginalize_token_candidates_to_bytes(
            tokyo,
            -0.15,
            &[(tokyo, -0.15), (tohoku, -2.10), (kyoto, -3.40)],
        );
        assert_eq!(per_byte.len(), 6);
        for dist in &per_byte {
            let s: f32 = dist.iter().map(|&(_, p)| p).sum();
            assert!((s - 1.0).abs() < 1.0e-5);
        }
        // Byte 0 branches between '東' (0xE6) and '京' (0xE4)
        assert_eq!(per_byte[0].len(), 2);
        // Bytes 1..=2 inside '東' share exact prefix [0xE6] -> single next byte (0x9D then 0xB1)
        assert_eq!(per_byte[1].len(), 1);
        assert_eq!(per_byte[2].len(), 1);
        // Byte 3 (after '東') branches inside the 6-byte BPE token between '京' (0xE4) and '北' (0xE5)!
        assert_eq!(per_byte[3].len(), 2);
        let p_kyo = per_byte[3]
            .iter()
            .find(|&&(b, _)| b == 0xE4)
            .map(|&(_, p)| p)
            .unwrap();
        let p_hoku = per_byte[3]
            .iter()
            .find(|&&(b, _)| b == 0xE5)
            .map(|&(_, p)| p)
            .unwrap();
        let expected_kyo = (-0.15f32).exp() / ((-0.15f32).exp() + (-2.10f32).exp());
        assert!((p_kyo - expected_kyo).abs() < 1.0e-5);
        assert!((p_kyo + p_hoku - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn dual_temp_kd_gradient_sums_to_zero_and_shares_calibrated_fixed_point() {
        let dist = [(b'A', 0.75f32), (b'B', 0.20f32), (b'C', 0.05f32)];
        let base_q = KD_SMOOTH_EPS / 256.0;
        let keep_q = 1.0 - KD_SMOOTH_EPS;
        let mut q1 = [base_q; 256];
        for &(b, p) in &dist {
            q1[b as usize] += keep_q * p;
        }
        // Set student logits z_s = ln(q1) + 3.7 (exact calibrated tau=1 fixed point)
        let mut z_s = [0.0f32; 256];
        for c in 0..256 {
            z_s[c] = q1[c].ln() + 3.7;
        }
        let mut grad = [0.0f32; 256];
        // Pure soft KD (`alpha_kl1 + alpha_klt == 1.0 -> alpha_hard == 0.0`)
        let (_, kl1) = compute_byte_kd_row_grad(&z_s, b'A', &dist, 0.50, 0.50, 2.5, 1.0, &mut grad);
        assert!(
            kl1 < 1.0e-6,
            "KL at calibrated fixed point must vanish: {kl1}"
        );
        let max_g = grad.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(
            max_g < 1.0e-5,
            "Dual-temp KD gradient must vanish at z_S = ln(q1) + C without temperature flattening: max_g={max_g}"
        );

        // With non-equilibrium logits and hard CE enabled, sum of gradients over 256 bytes is identically 0
        let z_rand: Vec<f32> = (0..256)
            .map(|i| ((i * 17) % 31) as f32 * 0.1 - 1.5)
            .collect();
        let _ = compute_byte_kd_row_grad(&z_rand, b'A', &dist, 0.45, 0.35, 2.0, 0.25, &mut grad);
        let sum_g: f32 = grad.iter().sum();
        assert!(
            sum_g.abs() < 1.0e-5,
            "shift-invariance violated: sum_g={sum_g}"
        );
    }
}
