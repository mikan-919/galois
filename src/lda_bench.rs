//! Large-Corpus Continual LM Benchmark for LDA-safe on Project Galois (MES-KV v28)
//!
//! Task 1: Large-scale English UTF-8 corpus (/home/nixos/.hyph/data/train.bin, 2.15B bytes)
//! Task 2: Domain-shift Rust source code UTF-8 (/tmp/code_utf8_train.bin, 3.6M bytes)
//!
//! Compares head-to-head at matched protection rank m in {16, 32, 64} (D = 256, vocab = 256):
//!   - Vanilla FT (m = 0)
//!   - GPM / PCA Projection (top-m eigenvectors of Task 1 raw hidden covariance E[h h^T])
//!   - LDA-safe Projection  (top-m eigenvectors of exact pairwise solved Fisher directions
//!                           d_yp = Sigma_w^{-1} (mu_y - mu_p), (y, p) in D_done)
//! across BOTH:
//!   (A) Full-Model Continual FT (unfrozen 6L MES-KV, Head + Residual Stream P_perp projection)
//!   (B) Head-Only Continual FT  (frozen backbone phi, exact Proposition 1 regime)

use std::time::Instant;

use crate::backend::{self, Buf};
use crate::checkpoint;
use crate::data::TokenShard;
use crate::ffn_grid::{AttnKind, FfnGridTrainer, FfnKind};
use crate::model::{ModelConfig, Rng};

const VOCAB_SIZE: usize = 256;
const DIM: usize = 256;
const N_HEADS: usize = 8;
const N_LAYERS: usize = 6;
const SEQ_LEN: usize = 512;

fn make_cfg() -> ModelConfig {
    ModelConfig {
        vocab_size: VOCAB_SIZE,
        dim: DIM,
        n_heads: N_HEADS,
        n_layers: N_LAYERS,
        n_entry: 1,
        n_exit: 1,
        coarse_layers: vec![1, 1, 2],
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
        adaptive_head: 0,
        tail_rank: 0,
        coarse_scale_init: 0.8,
        even_gate_init: 0.5,
        swa_window: Some(256),
        rope_base: 10000.0,
    }
}

fn build_trainer(seed: u64) -> FfnGridTrainer {
    let cfg = make_cfg();
    let lut: Vec<usize> = (0..VOCAB_SIZE).collect();
    let mut tr = FfnGridTrainer::new(cfg, seed, lut, AttnKind::MesKv, FfnKind::Relu2);
    tr.set_swa_prefix(2);
    tr
}

fn cosine_lr(step: usize, total: usize, max_lr: f32, warmup: usize) -> f32 {
    if step < warmup {
        return max_lr * ((step + 1) as f32 / warmup as f32);
    }
    let p = (step - warmup) as f32 / (total.saturating_sub(warmup).max(1)) as f32;
    let min_lr = max_lr * 0.1;
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * p).cos())
}

fn load_fixed_windows(shard: &mut TokenShard, n_wins: usize, seq_len: usize) -> Vec<(Vec<usize>, Vec<usize>)> {
    let max_off = shard.num_tokens.saturating_sub((seq_len + 1) as u64);
    let stride = (max_off / (n_wins.max(1) as u64)).max(1);
    let mut out = Vec::with_capacity(n_wins);
    for w in 0..n_wins {
        let off = (w as u64 * stride).min(max_off);
        let (x, y) = shard.read_window(off, seq_len).expect("read_window failed");
        out.push((x, y));
    }
    out
}

fn eval_windows(tr: &mut FfnGridTrainer, wins: &[(Vec<usize>, Vec<usize>)]) -> f32 {
    let mut sum = 0.0f64;
    for (x, y) in wins {
        sum += tr.eval_loss(x, y) as f64;
    }
    (sum / wins.len().max(1) as f64) as f32
}

/// Cholesky decomposition L L^T = A for SPD matrix A (d x d, row-major f64).
fn cholesky_spd(a: &[f64], d: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut s = a[i * d + j];
            for k in 0..j {
                s -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                l[i * d + j] = s.max(1e-12).sqrt();
            } else {
                l[i * d + j] = s / l[j * d + j];
            }
        }
    }
    l
}

/// Solve (L L^T) x = b given lower-triangular Cholesky factor L (d x d).
fn cholesky_solve(l: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; d];
    for i in 0..d {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * d + k] * y[k];
        }
        y[i] = s / l[i * d + i];
    }
    let mut x = vec![0.0f64; d];
    for i in (0..d).rev() {
        let mut s = y[i];
        for k in (i + 1)..d {
            s -= l[k * d + i] * x[k];
        }
        x[i] = s / l[i * d + i];
    }
    x
}

/// Extract top-m orthonormal eigenvectors of symmetric PSD matrix `s` (d x d)
/// via deflated power iteration with Modified Gram-Schmidt in f64.
/// Returns `q` as `m` vectors of length `d` and their eigenvalues.
fn top_m_eigenvectors(s: &[f64], d: usize, m: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut evals: Vec<f64> = Vec::with_capacity(m);
    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    let mut randf = || -> f64 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((seed >> 33) as f64) / (u32::MAX as f64)) * 2.0 - 1.0
    };

    for _ in 0..m {
        let mut v: Vec<f64> = (0..d).map(|_| randf()).collect();
        // Orthogonalize initial vector
        for q in &basis {
            let dot: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
            for j in 0..d { v[j] -= dot * q[j]; }
        }
        let n0 = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for x in &mut v { *x /= n0; }

        let mut w = vec![0.0f64; d];
        let mut lam = 0.0f64;
        for _iter in 0..80 {
            for i in 0..d {
                let row = &s[i * d..(i + 1) * d];
                let mut acc = 0.0f64;
                for j in 0..d { acc += row[j] * v[j]; }
                w[i] = acc;
            }
            // Deflate against previous eigenvectors
            for q in &basis {
                let dot: f64 = w.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                for j in 0..d { w[j] -= dot * q[j]; }
            }
            let nrm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nrm < 1e-12 {
                lam = 0.0;
                break;
            }
            lam = nrm;
            for j in 0..d { v[j] = w[j] / nrm; }
        }
        // Final re-orthogonalization
        for q in &basis {
            let dot: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
            for j in 0..d { v[j] -= dot * q[j]; }
        }
        let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for x in &mut v { *x /= nrm; }
        basis.push(v);
        evals.push(lam);
    }
    (basis, evals)
}

/// Build symmetric projector matrices `P = Q Q^T` and `P_perp = I - Q Q^T` (d x d, f32 Buf).
fn build_projectors(basis: &[Vec<f64>], d: usize) -> (Buf, Buf) {
    let mut p = vec![0.0f32; d * d];
    let mut pp = vec![0.0f32; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0.0f64;
            for q in basis {
                acc += q[i] * q[j];
            }
            p[i * d + j] = acc as f32;
            pp[i * d + j] = (if i == j { 1.0 - acc } else { -acc }) as f32;
        }
    }
    (Buf::from_slice(&p), Buf::from_slice(&pp))
}

fn subspace_overlap(q1: &[Vec<f64>], q2: &[Vec<f64>]) -> f64 {
    let m = q1.len().min(q2.len()).max(1);
    let mut sum_sq = 0.0f64;
    for a in q1 {
        for b in q2 {
            let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            sum_sq += dot * dot;
        }
    }
    sum_sq / (m as f64)
}

/// Collect Task 1 hidden states on `stat_wins`, compute:
///  - `s_pca`: E[h h^T] (GPM / PCA baseline)
///  - `s_lda`: Fisher LDA discriminant covariance sum_{c in C_done} d_hat_c d_hat_c^T
fn compute_task1_subspaces(
    tr: &mut FfnGridTrainer,
    stat_wins: &[(Vec<usize>, Vec<usize>)],
    d: usize,
) -> (Vec<f64>, Vec<f64>) {
    let t0 = Instant::now();
    let mut all_h: Vec<f32> = Vec::with_capacity(stat_wins.len() * SEQ_LEN * d);
    let mut all_y: Vec<usize> = Vec::with_capacity(stat_wins.len() * SEQ_LEN);
    let mut all_pred: Vec<usize> = Vec::with_capacity(stat_wins.len() * SEQ_LEN);

    for (x, y) in stat_wins {
        let (h, pred) = tr.collect_hidden_and_preds(x);
        all_h.extend_from_slice(&h);
        all_y.extend_from_slice(y);
        all_pred.extend_from_slice(&pred);
    }

    let n_tot = all_y.len();
    let mut total_correct = 0usize;
    let mut cls_total = vec![0usize; VOCAB_SIZE];
    let mut conf = vec![0usize; VOCAB_SIZE * VOCAB_SIZE]; // conf[y * V + pred]
    for i in 0..n_tot {
        let y = all_y[i];
        let p = all_pred[i];
        if p == y {
            total_correct += 1;
        }
        cls_total[y] += 1;
        conf[y * VOCAB_SIZE + p] += 1;
    }

    // 1. PCA / GPM raw feature covariance S_PCA = (1/N) sum h_i h_i^T
    let mut s_pca = vec![0.0f64; d * d];
    for i in 0..n_tot {
        let hi = &all_h[i * d..(i + 1) * d];
        for r in 0..d {
            let hr = hi[r] as f64;
            let row = &mut s_pca[r * d..(r + 1) * d];
            for c in r..d {
                row[c] += hr * (hi[c] as f64);
            }
        }
    }
    let inv_n = 1.0 / (n_tot as f64);
    for r in 0..d {
        for c in r..d {
            let v = s_pca[r * d + c] * inv_n;
            s_pca[r * d + c] = v;
            s_pca[c * d + r] = v;
        }
    }

    // 2. Exact Pairwise LDA-safe: active classes with n_c >= 10
    let active_toks: Vec<usize> = (0..VOCAB_SIZE).filter(|&t| cls_total[t] >= 10).collect();
    let n_cls = active_toks.len();
    let mut tok_to_cid = vec![usize::MAX; VOCAB_SIZE];
    for (cid, &tok) in active_toks.iter().enumerate() {
        tok_to_cid[tok] = cid;
    }

    let mut mu = vec![vec![0.0f64; d]; n_cls];
    let mut cls_cnt = vec![0usize; n_cls];
    let mut n_top = 0usize;

    for i in 0..n_tot {
        let cid = tok_to_cid[all_y[i]];
        if cid != usize::MAX {
            let hi = &all_h[i * d..(i + 1) * d];
            cls_cnt[cid] += 1;
            n_top += 1;
            for j in 0..d {
                mu[cid][j] += hi[j] as f64;
            }
        }
    }
    for cid in 0..n_cls {
        let inv = 1.0 / (cls_cnt[cid].max(1) as f64);
        for j in 0..d { mu[cid][j] *= inv; }
    }

    // Within-class covariance Sigma_w with shrinkage lambda = 0.10
    let mut sigma_w = vec![0.0f64; d * d];
    for i in 0..n_tot {
        let cid = tok_to_cid[all_y[i]];
        if cid != usize::MAX {
            let hi = &all_h[i * d..(i + 1) * d];
            let mc = &mu[cid];
            for r in 0..d {
                let dr = hi[r] as f64 - mc[r];
                let row = &mut sigma_w[r * d..(r + 1) * d];
                for c in r..d {
                    row[c] += dr * (hi[c] as f64 - mc[c]);
                }
            }
        }
    }
    let inv_nt = 1.0 / (n_top.max(1) as f64);
    let mut trace_w = 0.0f64;
    for r in 0..d {
        for c in r..d {
            let v = sigma_w[r * d + c] * inv_nt;
            sigma_w[r * d + c] = v;
            sigma_w[c * d + r] = v;
        }
        trace_w += sigma_w[r * d + r];
    }
    let lambda = 0.10f64;
    let diag_add = lambda * (trace_w / d as f64);
    for r in 0..d {
        for c in 0..d {
            sigma_w[r * d + c] *= 1.0 - lambda;
        }
        sigma_w[r * d + r] += diag_add;
    }

    let chol = cholesky_spd(&sigma_w, d);

    // Precompute z_c = Sigma_w^{-1} mu_c for every active class c
    let z_cls: Vec<Vec<f64>> = (0..n_cls)
        .map(|cid| cholesky_solve(&chol, &mu[cid], d))
        .collect();

    // Exact pairwise D_done = { (y, p) : y != p, r_yp = Pr[pred=p | y] < tau1 }
    // d_yp = Sigma_w^{-1} (mu_y - mu_p) = z_y - z_p
    let tau1 = 0.02f64;
    let mut n_done_pairs = 0usize;
    let mut n_total_pairs = 0usize;
    let mut s_lda = vec![0.0f64; d * d];
    let mut d_vec = vec![0.0f64; d];
    for cy in 0..n_cls {
        let ty = active_toks[cy];
        let ny = cls_total[ty] as f64;
        for cp in 0..n_cls {
            if cy == cp { continue; }
            n_total_pairs += 1;
            let tp = active_toks[cp];
            let r_yp = (conf[ty * VOCAB_SIZE + tp] as f64) / ny;
            if r_yp < tau1 {
                n_done_pairs += 1;
                let mut sq = 0.0f64;
                for j in 0..d {
                    let v = z_cls[cy][j] - z_cls[cp][j];
                    d_vec[j] = v;
                    sq += v * v;
                }
                let inv_nrm = 1.0 / sq.sqrt().max(1e-12);
                for j in 0..d { d_vec[j] *= inv_nrm; }
                for r in 0..d {
                    let vr = d_vec[r];
                    let row = &mut s_lda[r * d..(r + 1) * d];
                    for c in r..d {
                        row[c] += vr * d_vec[c];
                    }
                }
            }
        }
    }
    let inv_pairs = 1.0 / (n_done_pairs.max(1) as f64);
    for r in 0..d {
        for c in r..d {
            let v = s_lda[r * d + c] * inv_pairs;
            s_lda[r * d + c] = v;
            s_lda[c * d + r] = v;
        }
    }

    println!(
        "[Subspace Stats] N={} bytes (top-1 acc={:.2}%), active_cls={} (cov={:.1}%), D_done={}/{} pairs (tau1={:.2}, {:.2}s)",
        n_tot,
        100.0 * total_correct as f64 / n_tot as f64,
        n_cls,
        100.0 * n_top as f64 / n_tot as f64,
        n_done_pairs,
        n_total_pairs,
        tau1,
        t0.elapsed().as_secs_f64()
    );

    (s_pca, s_lda)
}

#[derive(Clone, Copy)]
struct RunRow {
    regime: &'static str,
    method: &'static str,
    rank_m: usize,
    t1_loss: f32,
    bwt_delta: f32, // t1_after - t1_before (smaller = less forgetting)
    t2_loss: f32,
    t2_gain: f32,   // t2_after - t2_before (more negative = better learning)
    mean_loss: f32,
}

fn run_task2_trial(
    ckpt_path: &str,
    regime: &'static str,
    method: &'static str,
    rank_m: usize,
    head_only: bool,
    proj: Option<(&Buf, &Buf)>, // (P, P_perp)
    t2_train: &mut TokenShard,
    t1_val_wins: &[(Vec<usize>, Vec<usize>)],
    t2_val_wins: &[(Vec<usize>, Vec<usize>)],
    t1_base: f32,
    t2_base: f32,
    t2_steps: usize,
    batch: usize,
    lr: f32,
) -> RunRow {
    let mut tr = build_trainer(42);
    {
        let mut muts = tr.state_mut();
        let (st, _) = checkpoint::load_checkpoint(ckpt_path, &mut muts).expect("load Task 1 ckpt");
        tr.step_count = st;
    }

    let snap = proj.map(|(p, _)| tr.snapshot_protected_parts(p));
    let mut rng = Rng::new(7777);
    let max_off = t2_train.num_tokens.saturating_sub((SEQ_LEN + 1) as u64);

    for step in 0..t2_steps {
        let mut b_x = Vec::with_capacity(batch * SEQ_LEN);
        let mut b_y = Vec::with_capacity(batch * SEQ_LEN);
        for _ in 0..batch {
            let off = rng.next_u64() % max_off.max(1);
            let (x, y) = t2_train.read_window(off, SEQ_LEN).expect("t2 read");
            b_x.extend_from_slice(&x);
            b_y.extend_from_slice(&y);
        }
        tr.zero_grad();
        let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, SEQ_LEN, 1.0);
        let cur_lr = cosine_lr(step, t2_steps, lr, 20);
        if head_only {
            tr.step_head_only(cur_lr, 0.0, 1.0);
        } else {
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
        }
        if let (Some((_, p_perp)), Some((ref w0_emb_p, ref w0_blk_p))) = (proj, &snap) {
            if head_only {
                tr.project_weights_toward(w0_emb_p, p_perp, None);
            } else {
                tr.project_weights_toward(w0_emb_p, p_perp, Some(w0_blk_p.as_slice()));
            }
        }
    }

    let t1_after = eval_windows(&mut tr, t1_val_wins);
    let t2_after = eval_windows(&mut tr, t2_val_wins);
    let bwt_delta = t1_after - t1_base;
    let t2_gain = t2_after - t2_base;
    let mean_loss = 0.5 * (t1_after + t2_after);
    println!(
        "  [{:<9}] {:<12} m={:<3} | T1={:.4} (BWT {:+.4}) | T2={:.4} (gain {:+.4}) | Mean={:.4}",
        regime, method, rank_m, t1_after, bwt_delta, t2_after, t2_gain, mean_loss
    );
    RunRow {
        regime,
        method,
        rank_m,
        t1_loss: t1_after,
        bwt_delta,
        t2_loss: t2_after,
        t2_gain,
        mean_loss,
    }
}

pub fn run_lda_bench_cli(args: &[String]) {
    let mut t1_steps = 2000usize;
    let mut t2_steps = 500usize;
    let mut batch = 4usize;
    let mut t1_train_path = String::from("/home/nixos/.hyph/data/train.bin");
    let mut t1_val_path = String::from("/home/nixos/.hyph/data/val.bin");
    let mut t2_train_path = String::from("/tmp/code_utf8_train.bin");
    let mut t2_val_path = String::from("/tmp/code_utf8_val.bin");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--t1-steps" if i + 1 < args.len() => { t1_steps = args[i + 1].parse().unwrap_or(t1_steps); i += 2; }
            "--t2-steps" if i + 1 < args.len() => { t2_steps = args[i + 1].parse().unwrap_or(t2_steps); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap_or(batch); i += 2; }
            "--t1-train" if i + 1 < args.len() => { t1_train_path = args[i + 1].clone(); i += 2; }
            "--t1-val" if i + 1 < args.len() => { t1_val_path = args[i + 1].clone(); i += 2; }
            "--t2-train" if i + 1 < args.len() => { t2_train_path = args[i + 1].clone(); i += 2; }
            "--t2-val" if i + 1 < args.len() => { t2_val_path = args[i + 1].clone(); i += 2; }
            _ => i += 1,
        }
    }

    println!("================================================================================");
    println!("LDA-safe Large-Corpus Continual LM Benchmark on Galois (6L MES-KV v28, d=256, UTF-8 byte)");
    println!("  Task 1: {} ({} steps, B={}, seq={})", t1_train_path, t1_steps, batch, SEQ_LEN);
    println!("  Task 2: {} ({} steps, B={}, seq={})", t2_train_path, t2_steps, batch, SEQ_LEN);
    println!("================================================================================");

    let mut t1_train = TokenShard::open_u8(&t1_train_path).expect("open t1_train");
    let mut t1_val = TokenShard::open_u8(&t1_val_path).expect("open t1_val");
    let mut t2_train = TokenShard::open_u8(&t2_train_path).expect("open t2_train");
    let mut t2_val = TokenShard::open_u8(&t2_val_path).expect("open t2_val");

    let t1_val_wins = load_fixed_windows(&mut t1_val, 32, SEQ_LEN);
    let t2_val_wins = load_fixed_windows(&mut t2_val, 32, SEQ_LEN);
    let t1_stat_wins = load_fixed_windows(&mut t1_val, 64, SEQ_LEN);

    // Stage 1: Train Task 1 on 2.15B-byte English corpus (100% fresh non-repeating windows!)
    let mut tr = build_trainer(42);
    println!(
        "\n[Stage 1] Training Task 1 ({:.2}M params, {:.2}B train bytes)...",
        tr.num_params() as f64 / 1e6,
        t1_train.num_tokens as f64 / 1e9
    );
    let t0 = Instant::now();
    let mut rng = Rng::new(2026);
    let max_off1 = t1_train.num_tokens.saturating_sub((SEQ_LEN + 1) as u64);
    for step in 0..t1_steps {
        let mut b_x = Vec::with_capacity(batch * SEQ_LEN);
        let mut b_y = Vec::with_capacity(batch * SEQ_LEN);
        for _ in 0..batch {
            let off = rng.next_u64() % max_off1.max(1);
            let (x, y) = t1_train.read_window(off, SEQ_LEN).expect("t1 read");
            b_x.extend_from_slice(&x);
            b_y.extend_from_slice(&y);
        }
        tr.zero_grad();
        let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, SEQ_LEN, 1.0);
        let lr = cosine_lr(step, t1_steps, 3e-3, 50);
        tr.step_opt(lr, 0.01, 1.0, 1.0);
        if (step + 1) % 500 == 0 {
            let v1 = eval_windows(&mut tr, &t1_val_wins);
            let tps = ((step + 1) * batch * SEQ_LEN) as f64 / t0.elapsed().as_secs_f64();
            println!("  T1 step {:4}/{} | T1 val_loss={:.4} | {:6.0} tok/s", step + 1, t1_steps, v1, tps);
        }
    }

    let t1_base = eval_windows(&mut tr, &t1_val_wins);
    let t2_base = eval_windows(&mut tr, &t2_val_wins);
    println!(
        "[Stage 1 Done] T1_base={:.4} | T2_base={:.4} | Mean_base={:.4} ({:.1}s)",
        t1_base, t2_base, 0.5 * (t1_base + t2_base), t0.elapsed().as_secs_f64()
    );

    let ckpt_path = "/tmp/galois_lda_task1.ckpt";
    backend::sync();
    {
        let refs = tr.state_refs();
        checkpoint::save_checkpoint(ckpt_path, tr.step_count, rng.state(), &refs).expect("save Task 1 ckpt");
    }

    // Stage 2: Compute PCA (GPM) and exact pairwise LDA-safe subspaces on Task 1 validation data
    let ranks = [16usize, 32, 64];
    let max_m = 64usize;
    let (s_pca, s_lda) = compute_task1_subspaces(&mut tr, &t1_stat_wins, DIM);
    let (q_pca, ev_pca) = top_m_eigenvectors(&s_pca, DIM, max_m);
    let (q_lda, ev_lda) = top_m_eigenvectors(&s_lda, DIM, max_m);
    let lda_nonzero = ev_lda.iter().filter(|&&e| e > 1e-6).count();
    println!(
        "  PCA top-5 evals: {:.4}, {:.4}, {:.4}, {:.4}, {:.4} (ev[63]={:.5})",
        ev_pca[0], ev_pca[1], ev_pca[2], ev_pca[3], ev_pca[4], ev_pca[63]
    );
    println!(
        "  LDA top-5 evals: {:.4}, {:.4}, {:.4}, {:.4}, {:.4} (ev[63]={:.5}, nonzero={}/64)",
        ev_lda[0], ev_lda[1], ev_lda[2], ev_lda[3], ev_lda[4], ev_lda[63], lda_nonzero
    );
    for &m in &ranks {
        println!(
            "  Subspace overlap(PCA, LDA) @ m={:<3}: {:.4}",
            m,
            subspace_overlap(&q_pca[..m], &q_lda[..m])
        );
    }

    // Prebuild projectors for m in {16, 32, 64}
    let mut pca_projs: Vec<(usize, Buf, Buf)> = Vec::new();
    let mut lda_projs: Vec<(usize, Buf, Buf)> = Vec::new();
    for &m in &ranks {
        let (p, pp) = build_projectors(&q_pca[..m], DIM);
        pca_projs.push((m, p, pp));
        let (p2, pp2) = build_projectors(&q_lda[..m], DIM);
        lda_projs.push((m, p2, pp2));
    }

    let mut rows: Vec<RunRow> = Vec::new();

    // Experiment A: Full-Model Continual FT (Unfrozen 6L MES-KV)
    println!("\n=== Experiment A: Full-Model Continual FT (Unfrozen 6L MES-KV, lr=2e-3) ===");
    rows.push(run_task2_trial(
        ckpt_path, "Full-FT", "Vanilla", 0, false, None,
        &mut t2_train, &t1_val_wins, &t2_val_wins, t1_base, t2_base, t2_steps, batch, 2e-3,
    ));
    for (idx, &m) in ranks.iter().enumerate() {
        let (_, ref p_pca, ref pp_pca) = pca_projs[idx];
        rows.push(run_task2_trial(
            ckpt_path, "Full-FT", "PCA/GPM", m, false, Some((p_pca, pp_pca)),
            &mut t2_train, &t1_val_wins, &t2_val_wins, t1_base, t2_base, t2_steps, batch, 2e-3,
        ));
        let (_, ref p_lda, ref pp_lda) = lda_projs[idx];
        rows.push(run_task2_trial(
            ckpt_path, "Full-FT", "LDA-safe", m, false, Some((p_lda, pp_lda)),
            &mut t2_train, &t1_val_wins, &t2_val_wins, t1_base, t2_base, t2_steps, batch, 2e-3,
        ));
    }

    // Experiment B: Head-Only Continual FT (Frozen Backbone phi — Exact Proposition 1)
    println!("\n=== Experiment B: Head-Only Continual FT (Frozen phi, Exact Prop. 1, lr=5e-3) ===");
    rows.push(run_task2_trial(
        ckpt_path, "Head-Only", "Vanilla", 0, true, None,
        &mut t2_train, &t1_val_wins, &t2_val_wins, t1_base, t2_base, t2_steps, batch, 5e-3,
    ));
    for (idx, &m) in ranks.iter().enumerate() {
        let (_, ref p_pca, ref pp_pca) = pca_projs[idx];
        rows.push(run_task2_trial(
            ckpt_path, "Head-Only", "PCA/GPM", m, true, Some((p_pca, pp_pca)),
            &mut t2_train, &t1_val_wins, &t2_val_wins, t1_base, t2_base, t2_steps, batch, 5e-3,
        ));
        let (_, ref p_lda, ref pp_lda) = lda_projs[idx];
        rows.push(run_task2_trial(
            ckpt_path, "Head-Only", "LDA-safe", m, true, Some((p_lda, pp_lda)),
            &mut t2_train, &t1_val_wins, &t2_val_wins, t1_base, t2_base, t2_steps, batch, 5e-3,
        ));
    }

    println!("\n================================================================================");
    println!("SUMMARY (Base: T1={:.4}, T2={:.4}, Mean={:.4})", t1_base, t2_base, 0.5 * (t1_base + t2_base));
    println!("================================================================================");
    println!("  Regime    | Method     |   m | T1_val (BWT)      | T2_val (Gain)     | Mean_val");
    for r in &rows {
        println!(
            "  {:<9} | {:<10} | {:>3} | {:.4} ({:+.4}) | {:.4} ({:+.4}) | {:.4}",
            r.regime, r.method, r.rank_m, r.t1_loss, r.bwt_delta, r.t2_loss, r.t2_gain, r.mean_loss
        );
    }
}
