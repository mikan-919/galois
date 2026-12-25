#[allow(unused_imports)]
use super::*;

// =============================================================================
// Suite 3: Associative Recall — Zoology 2-Token MQAR (Table 8) & Hard-MQAR
// =============================================================================

/// Zoology 2-token Induction MQAR (Arora et al., 2024; DeltaStream v1.1 Table 8):
/// Vocab: keys in `0..64`, values in `64..128`, distractors in `128..162` (total V = 162).
/// Sequence presents `n_kv` adjacent `(key_i, val_i)` pairs, distractors, and `n_q` query keys `key_q`
/// where target at the `key_q` position is `val_q - 64` (0..64, random chance = 1.5625%).
pub(crate) fn gen_zoology_2tok_mqar(
    rng: &mut Rng,
    batch: usize,
    seq_len: usize,
    n_kv: usize,
    n_q: usize,
) -> (Vec<usize>, Vec<Option<usize>>) {
    const N_KEYS: usize = 64;
    const N_VALS: usize = 64;
    assert!(seq_len >= 2 * n_kv + n_q + 2);
    let mut toks = vec![128usize; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            toks[base + t] = 128 + ((rng.next_u64() as usize) % 34);
        }
        let mut keys: Vec<usize> = (0..N_KEYS).collect();
        for i in 0..n_kv {
            let j = i + (rng.next_u64() as usize % (N_KEYS - i));
            keys.swap(i, j);
        }
        let mut vals = Vec::with_capacity(n_kv);
        for i in 0..n_kv {
            let v = (rng.next_u64() as usize) % N_VALS;
            vals.push(v);
            toks[base + 2 * i] = keys[i];
            toks[base + 2 * i + 1] = 64 + v;
        }
        let mut q_ord: Vec<usize> = (0..n_kv).collect();
        for i in 0..n_q {
            let j = i + (rng.next_u64() as usize % (n_kv - i));
            q_ord.swap(i, j);
        }
        // Scatter queries after KV prefix with >=1 spacing
        let q_region = seq_len - 2 * n_kv;
        for j in 0..n_q {
            let pos = 2 * n_kv + (j * q_region) / n_q.max(1);
            let idx = q_ord[j];
            toks[base + pos] = keys[idx];
            tgts[base + pos] = Some(vals[idx]);
        }
    }
    (toks, tgts)
}

pub fn run_mqar_comparison(steps_2tok: usize, steps_hard: usize, seed: u64) {
    let dim = 128usize;
    let n_heads = 4usize; // hd = 32
    let n_layers = 4usize;

    let swa32 = LayerKind::Swa { window: 32 };
    let swa64 = LayerKind::Swa { window: 64 };
    let dtpr_dyn = LayerKind::MesTpr {
        topk: 0,
        tau: -20.0,
        cap: 0,
        attn_mode: 512 | 256 | 64 | 32 | 2,
        merge_tau: -20.0,
    };
    let mes_tpr = LayerKind::MesTpr {
        topk: 4,
        tau: -20.0,
        cap: 64,
        attn_mode: 64 | 32 | 2,
        merge_tau: -20.0,
    };
    let mes_kv_32 = LayerKind::MesKv {
        chunk: 32,
        cap: 64,
        tau: 0.75,
    };

    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
    let fd_swa = iso_ffn_d(swa64, dim, n_heads, 4);
    let fd_dtpr = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);
    let fd_mes = iso_ffn_d(mes_tpr, dim, n_heads, 4);
    let fd_mkv32 = iso_ffn_d(mes_kv_32, dim, n_heads, 4);

    let cfg_base: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|_| (LayerKind::Baseline, true, fd_base))
        .collect();
    let cfg_dtpr: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| {
            if l == 1 || l == 3 {
                (dtpr_dyn, false, fd_dtpr)
            } else {
                (swa64, true, fd_swa)
            }
        })
        .collect();
    let cfg_mes: Vec<(LayerKind, bool, usize)> =
        (0..n_layers).map(|_| (mes_tpr, false, fd_mes)).collect();
    let cfg_mkv_full: Vec<(LayerKind, bool, usize)> =
        (0..n_layers).map(|_| (mes_kv_32, true, fd_mkv32)).collect();
    let cfg_mkv_hyb: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| {
            if l == 1 || l == 3 {
                (mes_kv_32, false, fd_mkv32)
            } else {
                (swa32, true, fd_swa)
            }
        })
        .collect();

    // Part A: DeltaStream Table 8 — Fair Converged 2-Token Induction MQAR & Zero-Shot Capacity Scaling
    println!("==================================================================================================================");
    println!(
        "  MQAR PART A: ZOOLOGY 2-TOKEN INDUCTION MQAR & ZERO-SHOT KV SCALING (d={}, H={}, L={}, T=96, KV=16, {} steps)",
        dim, n_heads, n_layers, steps_2tok
    );
    println!("  Evaluates zero-shot KV capacity scaling at kv = 8 (T=96), kv = 16 (T=96), kv = 32 (T=160), kv = 48* (T=224, >hd=32)");
    println!("==================================================================================================================");
    println!(
        "{:<28} | {:>6} | {:>6} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Architecture", "Params", "Time", "KV=8", "KV=16(ID)", "KV=32(2x)", "KV=48*(3x)"
    );
    println!("{}", "-".repeat(92));

    // elastic_kind: 0 = none, 1 = MES-KV (c=64 -> 256), 2 = MES-TPR (c=64 -> 256)
    type MqarBuilderA = Box<dyn Fn() -> (ContenderModel, f32, u8)>;
    let builders_a: Vec<(&str, MqarBuilderA)> = vec![
        (
            "Baseline (RoPE + FA2)",
            Box::new({
                let c = cfg_base.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)),
                        1.5e-3,
                        0,
                    )
                }
            }),
        ),
        (
            "DeltaFlow v1.1 (QAKS-83d)",
            Box::new(move || {
                (
                    ContenderModel::Ds11(DeltaStreamV11Model::new(
                        162,
                        64,
                        dim,
                        n_heads,
                        &make_deltaflow_schedule(n_layers, dim, n_heads, 1),
                        false,
                        None,
                        seed,
                    )),
                    2.5e-3,
                    0,
                )
            }),
        ),
        (
            "DeltaStream v1.1 (3-Tier)",
            Box::new(move || {
                (
                    ContenderModel::Ds11(DeltaStreamV11Model::new(
                        162,
                        64,
                        dim,
                        n_heads,
                        &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1),
                        false,
                        None,
                        seed,
                    )),
                    2.5e-3,
                    0,
                )
            }),
        ),
        (
            "Galois MES-KV (RoPE, c=64)",
            Box::new({
                let c = cfg_mkv_full.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)),
                        2.0e-3,
                        1,
                    )
                }
            }),
        ),
        (
            "Galois SWA32+MES-KV (2:2)",
            Box::new({
                let c = cfg_mkv_hyb.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)),
                        2.0e-3,
                        1,
                    )
                }
            }),
        ),
        (
            "Galois MES-TPR (Dyn, c=64)",
            Box::new({
                let c = cfg_mes.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)),
                        2.5e-3,
                        2,
                    )
                }
            }),
        ),
        (
            "Galois SWA64+DTPR-H (Dyn)",
            Box::new({
                let c = cfg_dtpr.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)),
                        2.5e-3,
                        0,
                    )
                }
            }),
        ),
    ];

    for (label, build) in builders_a {
        backend::clear_pool();
        let (mut m, peak_lr, ekind) = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20262511 ^ seed);
        let warmup = (steps_2tok / 10).clamp(20, 100);
        let t0 = Instant::now();
        for step in 1..=steps_2tok {
            let (toks, tgts) = gen_zoology_2tok_mqar(&mut rng, 32, 96, 16, 16);
            let lr = if step <= warmup {
                peak_lr * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps_2tok - warmup).max(1) as f32;
                peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_masked_step(&toks, &tgts, 32, 96, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();

        let eval_kv = |mdl: &ContenderModel, nkv: usize, sl: usize| -> f32 {
            let mut erng = Rng::new(91000 + nkv as u64);
            let mut sum = 0.0f32;
            for _ in 0..4 {
                let (et, eg) = gen_zoology_2tok_mqar(&mut erng, 32, sl, nkv, nkv.min(16));
                sum += mdl.eval_masked(&et, &eg, 32, sl);
            }
            sum * 25.0
        };
        let a8 = eval_kv(&m, 8, 96);
        let a16 = eval_kv(&m, 16, 96);
        let a32 = eval_kv(&m, 32, 160);
        let a48 = eval_kv(&m, 48, 224);
        println!(
            "{:<28} | {:>5.2}M | {:>5.1}s | {:>8.2}% | {:>8.2}% | {:>8.2}% | {:>8.2}%",
            label, pm, secs, a8, a16, a32, a48
        );
        if ekind > 0 {
            if let ContenderModel::Arena(ref mut am) = m {
                if ekind == 1 {
                    am.set_mes_kv_knobs(256, 0.75);
                } else {
                    am.set_mes_tpr_knobs(-20.0, 256);
                }
            }
            let e8 = eval_kv(&m, 8, 96);
            let e16 = eval_kv(&m, 16, 96);
            let e32 = eval_kv(&m, 32, 160);
            let e48 = eval_kv(&m, 48, 224);
            println!(
                "{:<28} | {:>5.2}M | {:>5}  | {:>8.2}% | {:>8.2}% | {:>8.2}% | {:>8.2}%",
                "  -> Post-Hoc Elastic c=256", pm, "0.0s", e8, e16, e32, e48
            );
        }
        drop(m);
        backend::clear_pool();
    }

    // Part B: Galois Hard-MQAR (1-Token Atomic Writes, 256 Keys x 8 Values, ID 512/64 -> OOD 4K/192)
    println!("\n==================================================================================================================");
    println!(
        "  MQAR PART B: GALOIS HARD-MQAR ATOMIC LONG-RANGE RECALL (d={}, H={}, L=6, train L=512 KV=64, {} steps)",
        dim, n_heads, steps_hard
    );
    println!("  Tests Non-Induction atomic KV writes + OOD length/capacity extrapolation (Random = 12.50%)");
    println!("  Compares fixed N_s=64 slots (DeltaStream M_persist vs MES-KV/MES-TPR c=64) & Zero-Retrain Elastic c=64->256");
    println!("==================================================================================================================");
    println!(
        "{:<28} | {:>6} | {:>6} | {:>11} | {:>11} | {:>11}",
        "Architecture", "Params", "Time", "ID 512/64", "OOD 2K/128", "OOD 4K/192"
    );
    println!("{}", "-".repeat(86));

    let l6 = 6usize;
    let swa256 = LayerKind::Swa { window: 256 };
    let mes_kv_64 = LayerKind::MesKv {
        chunk: 64,
        cap: 64,
        tau: 0.85,
    };
    let fd_swa256 = iso_ffn_d(swa256, dim, n_heads, 4);
    let fd_mkv64 = iso_ffn_d(mes_kv_64, dim, n_heads, 4);
    let cfg_base6: Vec<(LayerKind, bool, usize)> = (0..l6)
        .map(|_| (LayerKind::Baseline, true, fd_base))
        .collect();
    let cfg_mes6: Vec<(LayerKind, bool, usize)> =
        (0..l6).map(|_| (mes_tpr, false, fd_mes)).collect();
    let cfg_mkv6_nope: Vec<(LayerKind, bool, usize)> =
        (0..l6).map(|_| (mes_kv_64, false, fd_mkv64)).collect();
    let cfg_mkv6_hyb: Vec<(LayerKind, bool, usize)> = (0..l6)
        .map(|l| {
            if l == 2 || l == 5 {
                (mes_kv_64, false, fd_mkv64)
            } else {
                (swa256, true, fd_swa256)
            }
        })
        .collect();
    let cfg_dtpr6: Vec<(LayerKind, bool, usize)> = (0..l6)
        .map(|l| {
            if l == 2 || l == 5 {
                (dtpr_dyn, false, fd_dtpr)
            } else {
                (swa256, true, fd_swa256)
            }
        })
        .collect();

    type MqarBuilderB = Box<dyn Fn() -> (ContenderModel, u8)>;
    let builders_b: Vec<(&str, MqarBuilderB)> = vec![
        (
            "Baseline (RoPE + FA2)",
            Box::new({
                let c = cfg_base6.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)),
                        0,
                    )
                }
            }),
        ),
        (
            "DeltaFlow v1.1 (Dyn-SwiGLU)",
            Box::new(move || {
                (
                    ContenderModel::Ds11(DeltaStreamV11Model::new(
                        2320,
                        8,
                        dim,
                        n_heads,
                        &make_deltaflow_schedule(l6, dim, n_heads, 2),
                        false,
                        None,
                        seed,
                    )),
                    0,
                )
            }),
        ),
        (
            "DeltaStream v1.1 (3-Tier)",
            Box::new(move || {
                (
                    ContenderModel::Ds11(DeltaStreamV11Model::new(
                        2320,
                        8,
                        dim,
                        n_heads,
                        &make_ds11_3tier_schedule(l6, dim, n_heads, 2),
                        false,
                        None,
                        seed,
                    )),
                    0,
                )
            }),
        ),
        (
            "Galois SWA256+DTPR-H (4:2)",
            Box::new({
                let c = cfg_dtpr6.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)),
                        0,
                    )
                }
            }),
        ),
        (
            "Galois MES-KV (NoPE, c=64)",
            Box::new({
                let c = cfg_mkv6_nope.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)),
                        1,
                    )
                }
            }),
        ),
        (
            "Galois SWA256+MES-KV (4:2)",
            Box::new({
                let c = cfg_mkv6_hyb.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)),
                        1,
                    )
                }
            }),
        ),
        (
            "Galois MES-TPR (Dyn, c=64)",
            Box::new({
                let c = cfg_mes6.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)),
                        2,
                    )
                }
            }),
        ),
    ];

    for (label, build) in builders_b {
        backend::clear_pool();
        let (mut m, ekind) = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20261211 ^ seed);
        let warmup = (steps_hard / 20).clamp(20, 60);
        let t0 = Instant::now();
        for step in 1..=steps_hard {
            let (toks, tgts) = gen_hard_mqar_batch(&mut rng, 16, 512, 64, 32, true);
            let lr = if step <= warmup {
                2.0e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps_hard - warmup).max(1) as f32;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_masked_step(&toks, &tgts, 16, 512, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();

        let eval_hm = |mdl: &ContenderModel,
                       elen: usize,
                       nkv: usize,
                       eb: usize,
                       nb: usize,
                       scatter: bool|
         -> f32 {
            backend::clear_pool();
            let mut erng = Rng::new(77700 + elen as u64 + nkv as u64);
            let mut acc_sum = 0.0f32;
            for _ in 0..nb {
                let (et, eg) = gen_hard_mqar_batch(&mut erng, eb, elen, nkv, 32, scatter);
                acc_sum += mdl.eval_masked(&et, &eg, eb, elen);
            }
            (acc_sum / nb as f32) * 100.0
        };
        let r512 = eval_hm(&m, 512, 64, 16, 2, true);
        let r2k = eval_hm(&m, 2048, 128, 4, 4, false);
        let r4k = eval_hm(&m, 4096, 192, 2, 4, false);
        println!(
            "{:<28} | {:>5.2}M | {:>5.1}s | {:>10.2}% | {:>10.2}% | {:>10.2}%",
            label, pm, secs, r512, r2k, r4k
        );

        // Zero-retraining Post-Hoc Elastic capacity expansion sweep on the exact same trained checkpoint!
        if ekind == 1 {
            if let ContenderModel::Arena(ref mut am) = m {
                am.set_mes_kv_knobs(256, 0.85);
            }
            let e512 = eval_hm(&m, 512, 64, 16, 2, true);
            let e2k = eval_hm(&m, 2048, 128, 4, 4, false);
            let e4k = eval_hm(&m, 4096, 192, 2, 4, false);
            println!(
                "{:<28} | {:>5.2}M | {:>5}  | {:>10.2}% | {:>10.2}% | {:>10.2}%",
                "  -> Post-Hoc Elastic c=256", pm, "0.0s", e512, e2k, e4k
            );
        } else if ekind == 2 {
            if let ContenderModel::Arena(ref mut am) = m {
                am.set_mes_tpr_knobs(-20.0, 256);
            }
            let e512 = eval_hm(&m, 512, 64, 16, 2, true);
            let e2k = eval_hm(&m, 2048, 128, 4, 4, false);
            let e4k = eval_hm(&m, 4096, 192, 2, 4, false);
            println!(
                "{:<28} | {:>5.2}M | {:>5}  | {:>10.2}% | {:>10.2}% | {:>10.2}%",
                "  -> Post-Hoc Elastic c=256", pm, "0.0s", e512, e2k, e4k
            );
            if let ContenderModel::Arena(ref mut am) = m {
                am.set_mes_tpr_knobs(-20.0, 0);
            }
            let a512 = eval_hm(&m, 512, 64, 16, 2, true);
            let a2k = eval_hm(&m, 2048, 128, 4, 4, false);
            let a4k = eval_hm(&m, 4096, 192, 2, 4, false);
            println!(
                "{:<28} | {:>5.2}M | {:>5}  | {:>10.2}% | {:>10.2}% | {:>10.2}%",
                "  -> Post-Hoc Adaptive O(L)", pm, "0.0s", a512, a2k, a4k
            );
        }
        drop(m);
        backend::clear_pool();
    }
    println!();
}

// =============================================================================
// Suite 4: Z-Axis Cycle Pointer Chasing & RTC Z*->Z=1 Memoization (`z-chase`)
// =============================================================================

/// Random N-cycle pointer chasing (DeltaStream v1.1 Table 9):
/// Entities `0..n_nodes`, delimiter `n_nodes`, pad `n_nodes + 1` (vocab = `n_nodes + 2`).
/// Sequence presents all `n_nodes` directed edges `(u, f(u), delim)` in random order,
/// followed by start query `x_0` at the final token (`seq_len = 3 * n_nodes + 1`).
/// Ground-truth target at the final token for hop count `z_hops` is `f^[z_hops](x_0)`
/// (single N-cycle so 0% identity shortcut for 1 <= z_hops < n_nodes, wrap-around at z_hops = n_nodes).
pub(crate) fn gen_cycle_pointer_batch(
    rng: &mut Rng,
    batch: usize,
    n_nodes: usize,
    z_hops: usize,
) -> (Vec<usize>, Vec<Option<usize>>, usize) {
    let delim = n_nodes;
    let seq_len = 3 * n_nodes + 1;
    let mut toks = vec![delim; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];

    for b in 0..batch {
        let base = b * seq_len;
        // Generate a single random N-cycle permutation
        let mut cycle: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            cycle.swap(i, j);
        }
        let mut next_of = vec![0usize; n_nodes];
        for i in 0..n_nodes {
            next_of[cycle[i]] = cycle[(i + 1) % n_nodes];
        }
        // Shuffle edge presentation order so positional index leaks nothing
        let mut edge_order: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            edge_order.swap(i, j);
        }
        for (slot, &u) in edge_order.iter().enumerate() {
            toks[base + 3 * slot] = u;
            toks[base + 3 * slot + 1] = next_of[u];
            toks[base + 3 * slot + 2] = delim;
        }
        let x0 = (rng.next_u64() as usize) % n_nodes;
        toks[base + 3 * n_nodes] = x0;
        let mut cur = x0;
        for _ in 0..z_hops {
            cur = next_of[cur];
        }
        tgts[base + 3 * n_nodes] = Some(cur);
    }
    (toks, tgts, seq_len)
}

/// Two-chunk RTC Chained Memoization Episode (`commit_chunk = 3 * n_nodes + 1`, total `T = 2 * commit_chunk`):
/// - Chunk 0 presents the N-cycle edges + query `x_0` at `t = commit_chunk - 1` (target = `f^[z_star](x_0)`),
///   executed with `Z* = z_star` hops and consolidated at the chunk boundary via Single-Commit.
/// - Chunk 1 presents distractors + the SAME start query `x_0` at `t = 2 * commit_chunk - 1`
///   (target = `f^[z_star](x_0)`), executed with ONLY **`Z = 1` hop**!
pub(crate) fn gen_rtc_two_chunk_memo_batch(
    rng: &mut Rng,
    batch: usize,
    n_nodes: usize,
    z_star: usize,
) -> (Vec<usize>, Vec<Option<usize>>, usize, usize) {
    let delim = n_nodes;
    let pad = n_nodes + 1;
    let cc_len = 3 * n_nodes + 1;
    let seq_len = 2 * cc_len;
    let mut toks = vec![pad; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];

    for b in 0..batch {
        let base = b * seq_len;
        let mut cycle: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            cycle.swap(i, j);
        }
        let mut next_of = vec![0usize; n_nodes];
        for i in 0..n_nodes {
            next_of[cycle[i]] = cycle[(i + 1) % n_nodes];
        }
        let mut edge_order: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            edge_order.swap(i, j);
        }
        for (slot, &u) in edge_order.iter().enumerate() {
            toks[base + 3 * slot] = u;
            toks[base + 3 * slot + 1] = next_of[u];
            toks[base + 3 * slot + 2] = delim;
        }
        let x0 = (rng.next_u64() as usize) % n_nodes;
        let mut ans = x0;
        for _ in 0..z_star {
            ans = next_of[ans];
        }
        // Chunk 0 end query (solved in Z* hops -> Single-Commit!)
        toks[base + cc_len - 1] = x0;
        tgts[base + cc_len - 1] = Some(ans);

        // Chunk 1 filler + repeated query x0 at end of Chunk 1 (must be solved in Z = 1 hop via RTC memoization!)
        for t in cc_len..(seq_len - 1) {
            toks[base + t] = if t % 2 == 0 { pad } else { delim };
        }
        toks[base + seq_len - 1] = x0;
        tgts[base + seq_len - 1] = Some(ans);
    }
    (toks, tgts, seq_len, cc_len)
}

pub fn run_z_chase_comparison(steps: usize, seed: u64) {
    let n_nodes = 8usize;
    let vocab = n_nodes + 2;
    let dim = 128usize;
    let n_heads = 4usize; // hd = 32

    println!("==================================================================================================================");
    println!(
        "  Z-AXIS PART A: 8-CYCLE MULTI-HOP POINTER CHASING EXTRAPOLATION (Train Z=1..4 -> Zero-Shot Z=5..8, {} steps)",
        steps
    );
    println!("  1,024 held-out 8-cycles, 0% identity shortcut on Z=1..7, full-cycle wrap at Z=8 (Chance = 12.50%)");
    println!("==================================================================================================================");
    println!(
        "{:<34} | {:>6} | {:>6} | {:>8} | {:>8} | {:>8} | {:>8}",
        "Architecture", "Params", "Time", "Z=4(ID)", "Z=5(OOD)", "Z=7(OOD)", "Z=8(Wrap)"
    );
    println!("{}", "-".repeat(94));

    // Fixed-depth baselines (4L RoPE+FA2 and 4L Galois DTPR-H trained directly on Z=1..4)
    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 2);
    let dtpr_st = LayerKind::MesTpr {
        topk: 0,
        tau: -20.0,
        cap: 0,
        attn_mode: 512 | 256 | 32 | 8 | 2,
        merge_tau: -20.0,
    };
    let fd_dtpr = iso_ffn_d(dtpr_st, dim, n_heads, 2);
    let fixed_baselines: Vec<(&str, Vec<(LayerKind, bool, usize)>)> = vec![
        (
            "Fixed-4L RoPE + FA2",
            (0..4)
                .map(|_| (LayerKind::Baseline, true, fd_base))
                .collect(),
        ),
        (
            "Fixed-4L Galois DTPR-H",
            (0..4).map(|_| (dtpr_st, false, fd_dtpr)).collect(),
        ),
    ];

    for (label, lcfg) in fixed_baselines {
        let mut m = ArenaLM::new(vocab, n_nodes, dim, n_heads, &lcfg, seed);
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(50505 ^ seed);
        let warmup = (steps / 10).clamp(20, 80);
        let t0 = Instant::now();
        for step in 1..=steps {
            let max_z = if step <= steps / 3 { 2 } else { 4 };
            let z_cur = 1 + (step % max_z);
            let (toks, tgts, sl) = gen_cycle_pointer_batch(&mut rng, 32, n_nodes, z_cur);
            let lr = if step <= warmup {
                2.0e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let eval_z = |zh: usize| -> f32 {
            let mut erng = Rng::new(88000 + zh as u64);
            let mut sum = 0.0f32;
            for _ in 0..8 {
                let (et, eg, sl) = gen_cycle_pointer_batch(&mut erng, 128, n_nodes, zh);
                sum += m.eval_masked(&et, &eg, 128, sl).0;
            }
            (sum / 8.0) * 100.0
        };
        println!(
            "{:<34} | {:>5.2}M | {:>5.1}s | {:>7.2}% | {:>7.2}% | {:>7.2}% | {:>7.2}%",
            label,
            pm,
            secs,
            eval_z(4),
            eval_z(5),
            eval_z(7),
            eval_z(8)
        );
        drop(m);
        backend::clear_pool();
    }

    // DeltaStream Table 9 2x2 Z-Core cells + v1.1 Dual-Tier RTC Z-Core (1-layer backbone + Z-Core)
    let backbone_1l = vec![(
        DsTier::DeltaFlow {
            qaks_mode: 1,
            use_stateflow: false,
        },
        256usize,
    )];
    let z_cells: Vec<(&str, RtcConfig)> = vec![
        (
            "DS Z-Core (Untied + Mutable S)",
            RtcConfig {
                z_steps: 4,
                tied_wq: false,
                immutable_mem: false,
                dual_tier: false,
                rtc_commit: false,
                commit_chunk: 32,
                commit_bias_init: -3.0,
            },
        ),
        (
            "DS Z-Core (Untied + Immutable S)",
            RtcConfig {
                z_steps: 4,
                tied_wq: false,
                immutable_mem: true,
                dual_tier: false,
                rtc_commit: false,
                commit_chunk: 32,
                commit_bias_init: -3.0,
            },
        ),
        (
            "DS Z-Core (Tied W_q + Immutable S)",
            RtcConfig {
                z_steps: 4,
                tied_wq: true,
                immutable_mem: true,
                dual_tier: false,
                rtc_commit: false,
                commit_chunk: 32,
                commit_bias_init: -3.0,
            },
        ),
        (
            "DS v1.1 Dual-Tier RTC Z-Core",
            RtcConfig {
                z_steps: 4,
                tied_wq: true,
                immutable_mem: true,
                dual_tier: true,
                rtc_commit: false,
                commit_chunk: 32,
                commit_bias_init: -3.0,
            },
        ),
    ];

    for (label, rcfg) in z_cells {
        let mut m = DeltaStreamV11Model::new(
            vocab,
            n_nodes,
            dim,
            n_heads,
            &backbone_1l,
            false,
            Some(rcfg),
            seed,
        );
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(50505 ^ seed);
        let warmup = (steps / 10).clamp(20, 80);
        let t0 = Instant::now();
        for step in 1..=steps {
            let max_z = if step <= steps / 3 { 2 } else { 4 };
            let z_cur = 1 + (step % max_z);
            let (toks, tgts, sl) = gen_cycle_pointer_batch(&mut rng, 32, n_nodes, z_cur);
            let lr = if step <= warmup {
                2.5e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
                2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step, Some(z_cur), None);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let eval_z = |zh: usize| -> f32 {
            let mut erng = Rng::new(88000 + zh as u64);
            let mut sum = 0.0f32;
            for _ in 0..8 {
                let (et, eg, sl) = gen_cycle_pointer_batch(&mut erng, 128, n_nodes, zh);
                sum += m.eval_masked_z(&et, &eg, 128, sl, Some(zh), None);
            }
            (sum / 8.0) * 100.0
        };
        println!(
            "{:<34} | {:>5.2}M | {:>5.1}s | {:>7.2}% | {:>7.2}% | {:>7.2}% | {:>7.2}%",
            label,
            pm,
            secs,
            eval_z(4),
            eval_z(5),
            eval_z(7),
            eval_z(8)
        );
        drop(m);
        backend::clear_pool();
    }

    // Part B: v1.1 RTC Cross-Chunk Single-Commit Memoization Test (Chunk 0 Z*=4 -> Chunk 1 Z=1!)
    let cc_len = 3 * n_nodes + 1;
    let z_star = 4usize;
    let sch_memo = [z_star, 1usize]; // Chunk 0 thinks for Z*=4 hops; Chunk 1 thinks for ONLY Z=1 hop!
    println!("\n==================================================================================================================");
    println!(
        "  Z-AXIS PART B: v1.1 READ-THINK-CONSOLIDATE (RTC) CROSS-CHUNK Z*={} -> Z=1 MEMOIZATION TEST ({} steps)",
        z_star, steps
    );
    println!("  Chunk 0 solves 4-hop chain at Z*=4; Chunk 1 re-queries x_0 with ONLY Z=1 hop (Chance = 12.50%)");
    println!("==================================================================================================================");
    println!(
        "{:<38} | {:>6} | {:>16} | {:>20}",
        "Architecture", "Params", "Chunk 0 (Z*=4)", "Chunk 1 (Z=1 Memo!)"
    );
    println!("{}", "-".repeat(90));

    let rtc_cases: Vec<(&str, bool, f32)> = vec![
        ("Dual-Tier Z-Core (No Single-Commit)", false, -3.0),
        ("v1.1 RTC Z-Core (+ 3-Signal Commit)", true, -0.5),
    ];
    for (label, do_commit, b0_init) in rtc_cases {
        backend::clear_pool();
        let rcfg = RtcConfig {
            z_steps: z_star,
            tied_wq: true,
            immutable_mem: true,
            dual_tier: true,
            rtc_commit: do_commit,
            commit_chunk: cc_len,
            commit_bias_init: b0_init,
        };
        let mut m = DeltaStreamV11Model::new(
            vocab,
            n_nodes,
            dim,
            n_heads,
            &backbone_1l,
            false,
            Some(rcfg),
            seed,
        );
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(60606 ^ seed);
        let warmup = (steps / 10).clamp(20, 60);
        let phase1_end = (steps * 55) / 100;
        for step in 1..=steps {
            let lr = if step <= warmup {
                2.5e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps - warmup).max(1) as f32;
                2.5e-3 * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            if step <= phase1_end {
                // Phase 1: Curriculum on single-chunk Z=1..4 so stationary W_q masters 4-hop reasoning on Chunk 0
                let max_z = if step <= phase1_end / 2 { 2 } else { 4 };
                let z_cur = 1 + (step % max_z);
                let (toks, tgts, sl) = gen_cycle_pointer_batch(&mut rng, 32, n_nodes, z_cur);
                m.train_step_masked(&toks, &tgts, 32, sl, lr, step, Some(z_cur), None);
            } else {
                // Phase 2: Two-chunk [Z*=4, Z=1] episode — Chunk 0 thinks Z*=4 & consolidates; Chunk 1 recalls in Z=1!
                let (toks, tgts, sl, _) =
                    gen_rtc_two_chunk_memo_batch(&mut rng, 32, n_nodes, z_star);
                m.train_step_masked(
                    &toks,
                    &tgts,
                    32,
                    sl,
                    lr,
                    step,
                    Some(z_star),
                    Some(&sch_memo),
                );
            }
        }

        // Evaluate Chunk 0 (Z*=4) and Chunk 1 (Z=1) accuracy separately
        let mut erng = Rng::new(97531);
        let (et, _eg, sl, _) = gen_rtc_two_chunk_memo_batch(&mut erng, 256, n_nodes, z_star);
        let mut tgts_c0 = vec![None; 256 * sl];
        let mut tgts_c1 = vec![None; 256 * sl];
        for b in 0..256 {
            tgts_c0[b * sl + cc_len - 1] = _eg[b * sl + cc_len - 1];
            tgts_c1[b * sl + sl - 1] = _eg[b * sl + sl - 1];
        }
        let acc_c0 = m.eval_masked_z(&et, &tgts_c0, 256, sl, Some(z_star), Some(&sch_memo)) * 100.0;
        let acc_c1 = m.eval_masked_z(&et, &tgts_c1, 256, sl, Some(z_star), Some(&sch_memo)) * 100.0;
        println!(
            "{:<38} | {:>5.2}M | {:>15.2}% | {:>19.2}%",
            label, pm, acc_c0, acc_c1
        );
        drop(m);
        backend::clear_pool();
    }
    println!();
}

// =============================================================================
// Suite 5: Non-Abelian S_3 Group Composition (`galois ds11 s3`)
// =============================================================================

pub fn run_s3_comparison(steps: usize, seed: u64) {
    let dim = 128usize;
    let n_heads = 4usize; // hd = 32 across all models
    let n_layers = 3usize;

    let dtpr_st = LayerKind::MesTpr {
        topk: 0,
        tau: -20.0,
        cap: 0,
        attn_mode: 512 | 256 | 32 | 8 | 2,
        merge_tau: -20.0,
    };
    let dtpr_dyn = LayerKind::MesTpr {
        topk: 0,
        tau: -20.0,
        cap: 0,
        attn_mode: 512 | 256 | 64 | 32 | 2,
        merge_tau: -20.0,
    };
    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
    let fd_dtpr_st = iso_ffn_d(dtpr_st, dim, n_heads, 4);
    let fd_dtpr_dyn = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);

    let cfg_base: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|_| (LayerKind::Baseline, true, fd_base))
        .collect();
    let cfg_dtpr_st: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|_| (dtpr_st, false, fd_dtpr_st))
        .collect();
    let cfg_dtpr_dyn: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|_| (dtpr_dyn, false, fd_dtpr_dyn))
        .collect();
    let plain_gdn_tiers: Vec<(DsTier, usize)> = (0..n_layers)
        .map(|_| {
            let t = DsTier::DeltaFlow {
                qaks_mode: 0,
                use_stateflow: false,
            };
            (t, ds_iso_ffn_d(t, dim, n_heads, 4))
        })
        .collect();

    type S3Builder = Box<dyn Fn() -> ContenderModel>;
    let builders: Vec<(&str, S3Builder)> = vec![
        (
            "Baseline (RoPE + FA2)",
            Box::new({
                let c = cfg_base.clone();
                move || ContenderModel::Arena(ArenaLM::new(6, 6, dim, n_heads, &c, seed))
            }),
        ),
        (
            "GDN 1-Tier (No-QAKS, No-SF)",
            Box::new({
                let t = plain_gdn_tiers.clone();
                move || {
                    ContenderModel::Ds11(DeltaStreamV11Model::new(
                        6, 6, dim, n_heads, &t, false, None, seed,
                    ))
                }
            }),
        ),
        (
            "DeltaFlow v1.1 (QAKS + SF)",
            Box::new(move || {
                ContenderModel::Ds11(DeltaStreamV11Model::new(
                    6,
                    6,
                    dim,
                    n_heads,
                    &make_deltaflow_schedule(n_layers, dim, n_heads, 1),
                    false,
                    None,
                    seed,
                ))
            }),
        ),
        (
            "DeltaStream v1.1 (3-Tier+SC)",
            Box::new(move || {
                ContenderModel::Ds11(DeltaStreamV11Model::new(
                    6,
                    6,
                    dim,
                    n_heads,
                    &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1),
                    false,
                    None,
                    seed,
                ))
            }),
        ),
        (
            "Galois DTPR-H (Static QAKS)",
            Box::new({
                let c = cfg_dtpr_st.clone();
                move || ContenderModel::Arena(ArenaLM::new(6, 6, dim, n_heads, &c, seed))
            }),
        ),
        (
            "Galois DTPR-H (Dyn-SwiGLU)",
            Box::new({
                let c = cfg_dtpr_dyn.clone();
                move || ContenderModel::Arena(ArenaLM::new(6, 6, dim, n_heads, &c, seed))
            }),
        ),
    ];

    println!("==================================================================================================================");
    println!(
        "  S_3 NON-ABELIAN GROUP STATE TRACKING ({} steps, d={}, L={}, train L=32 -> OOD L=128, 256 | Chance = 16.67%)",
        steps, dim, n_layers
    );
    println!("==================================================================================================================");
    println!(
        "{:<30} | {:>6} | {:>6} | {:>10} | {:>11} | {:>11}",
        "Architecture", "Params", "Time", "ID L=32", "OOD L=128", "OOD L=256"
    );
    println!("{}", "-".repeat(88));

    for (label, build) in builders {
        backend::clear_pool();
        let mut m = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20002 ^ seed);
        let t0 = Instant::now();
        for step in 1..=steps {
            let (toks, tgts, sl) = gen_s3_batch(&mut rng, 32, 32);
            let lr = 3.0e-3
                * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / steps as f32).cos()))
                    .max(0.1);
            m.train_masked_step(&toks, &tgts, 32, sl, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();

        let mut erng = Rng::new(90002);
        let (t32, g32, _) = gen_s3_batch(&mut erng, 128, 32);
        let a32 = m.eval_masked(&t32, &g32, 128, 32) * 100.0;
        let (t128, g128, _) = gen_s3_batch(&mut erng, 128, 128);
        let a128 = m.eval_masked(&t128, &g128, 128, 128) * 100.0;
        let (t256, g256, _) = gen_s3_batch(&mut erng, 64, 256);
        let a256 = m.eval_masked(&t256, &g256, 64, 256) * 100.0;
        println!(
            "{:<30} | {:>5.2}M | {:>5.1}s | {:>9.2}% | {:>10.2}% | {:>10.2}%",
            label, pm, secs, a32, a128, a256
        );
        drop(m);
        backend::clear_pool();
    }
    println!();
}

// =============================================================================
// Suite 6: O(1) State Memory & Long-Context Prefill Latency (`galois ds11 profile`)
// =============================================================================

pub fn run_profile_comparison(
    dim: usize,
    n_heads: usize,
    n_layers: usize,
    lens: &[usize],
    iters: usize,
) {
    let swa256 = LayerKind::Swa { window: 256 };
    let dtpr_dyn = LayerKind::MesTpr {
        topk: 0,
        tau: -20.0,
        cap: 0,
        attn_mode: 512 | 256 | 64 | 32 | 2,
        merge_tau: -20.0,
    };
    let mes_tpr = LayerKind::MesTpr {
        topk: 4,
        tau: -20.0,
        cap: 64,
        attn_mode: 64 | 32 | 2,
        merge_tau: -20.0,
    };
    let mes_kv = LayerKind::MesKv {
        chunk: 64,
        cap: 64,
        tau: 0.70,
    };
    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
    let fd_swa = iso_ffn_d(swa256, dim, n_heads, 4);
    let fd_dtpr = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);
    let fd_mes = iso_ffn_d(mes_tpr, dim, n_heads, 4);
    let fd_mkv = iso_ffn_d(mes_kv, dim, n_heads, 4);

    let cfg_base: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|_| (LayerKind::Baseline, true, fd_base))
        .collect();
    let cfg_dtpr: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| {
            if l % 6 == 2 {
                (dtpr_dyn, false, fd_dtpr)
            } else {
                (swa256, true, fd_swa)
            }
        })
        .collect();
    let cfg_mes: Vec<(LayerKind, bool, usize)> =
        (0..n_layers).map(|_| (mes_tpr, false, fd_mes)).collect();
    let cfg_mes_hyb: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| {
            if l % 6 == 2 {
                (mes_tpr, false, fd_mes)
            } else {
                (swa256, true, fd_swa)
            }
        })
        .collect();
    let cfg_mkv_full: Vec<(LayerKind, bool, usize)> =
        (0..n_layers).map(|_| (mes_kv, true, fd_mkv)).collect();
    let cfg_mkv_hyb: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| {
            if l % 6 == 2 {
                (mes_kv, false, fd_mkv)
            } else {
                (swa256, true, fd_swa)
            }
        })
        .collect();

    let n_global = cfg_dtpr
        .iter()
        .filter(|&&(k, _, _)| !matches!(k, LayerKind::Swa { .. }))
        .count();
    let n_swa = n_layers - n_global;
    let per_mkv_bytes = (2 * 64 * dim + 2 * 64 * dim) * 2 + 2 * n_heads * 64 * 4;
    let per_mes_bytes = ((dim / 16) * 4096 + (dim / 16) * 64 * 48) * 2;
    let state_mb_mkv_full = (n_layers * per_mkv_bytes) as f64 / (1024.0 * 1024.0);
    let state_mb_mkv_hyb =
        (n_swa * 2 * 256 * dim * 2 + n_global * per_mkv_bytes) as f64 / (1024.0 * 1024.0);
    let state_mb_mes = (n_layers * per_mes_bytes) as f64 / (1024.0 * 1024.0);
    let state_mb_mes_hyb =
        (n_swa * 2 * 256 * dim * 2 + n_global * per_mes_bytes) as f64 / (1024.0 * 1024.0);
    let state_mb_dtpr =
        ((n_swa * 2 * 256 * dim + n_global * (dim / 2 / 16) * 4096) * 2) as f64 / (1024.0 * 1024.0);

    type ProfBuilder = Box<dyn Fn() -> (ContenderModel, Option<f64>)>;
    let builders: Vec<(&str, ProfBuilder)> = vec![
        (
            "Baseline (RoPE + FA2)",
            Box::new({
                let c = cfg_base.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)),
                        None,
                    )
                }
            }),
        ),
        (
            "DeltaFlow v1.1 (1-Tier+SF)",
            Box::new(move || {
                let m = DeltaStreamV11Model::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_deltaflow_schedule(n_layers, dim, n_heads, 1),
                    false,
                    None,
                    42,
                );
                let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                (ContenderModel::Ds11(m), Some(mb))
            }),
        ),
        (
            "DeltaStream v1.1 (3-Tier)",
            Box::new(move || {
                let m = DeltaStreamV11Model::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1),
                    false,
                    None,
                    42,
                );
                let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                (ContenderModel::Ds11(m), Some(mb))
            }),
        ),
        (
            "DeltaStream v1.1 (HG S=4 3T)",
            Box::new(move || {
                let m = DeltaStreamV11Model::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1),
                    true,
                    None,
                    42,
                );
                let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                (ContenderModel::Ds11(m), Some(mb))
            }),
        ),
        (
            "Galois MES-KV (Full, c=64)",
            Box::new({
                let c = cfg_mkv_full.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)),
                        Some(state_mb_mkv_full),
                    )
                }
            }),
        ),
        (
            "Galois SWA256+MES-KV (5:1)",
            Box::new({
                let c = cfg_mkv_hyb.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)),
                        Some(state_mb_mkv_hyb),
                    )
                }
            }),
        ),
        (
            "Galois MES-TPR (Full, c=64)",
            Box::new({
                let c = cfg_mes.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)),
                        Some(state_mb_mes),
                    )
                }
            }),
        ),
        (
            "Galois SWA256+MES-TPR (5:1)",
            Box::new({
                let c = cfg_mes_hyb.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)),
                        Some(state_mb_mes_hyb),
                    )
                }
            }),
        ),
        (
            "Galois SWA256+DTPR-H (5:1)",
            Box::new({
                let c = cfg_dtpr.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, 42)),
                        Some(state_mb_dtpr),
                    )
                }
            }),
        ),
    ];

    println!("==================================================================================================================");
    println!(
        "  O(1) STATE FOOTPRINT & NO-GRAD PREFILL THROUGHPUT SCALING (d={}, H={}, L={}, B=1)",
        dim, n_heads, n_layers
    );
    println!("==================================================================================================================");
    let mut hdr = format!(
        "{:<28} | {:>6} | {:>10} | {:>10}",
        "Architecture", "Params", "State@32K", "State@128K"
    );
    for &l in lens {
        hdr.push_str(&format!(" | {:>9}", format!("T={}", l)));
    }
    hdr.push_str(" |   32K tok/s");
    println!("{}", hdr);
    println!("{}", "-".repeat(hdr.len()));

    let max_l = *lens.iter().max().unwrap_or(&32768);
    let toks_all: Vec<usize> = (0..max_l).map(|i| (i * 31 + 7) % 256).collect();

    for (label, build) in builders {
        backend::clear_pool();
        let (m, o1_mb_opt) = build();
        let pm = m.param_count() as f64 / 1e6;
        let (s32, s128) = if let Some(mb) = o1_mb_opt {
            (format!("{:.2} MB", mb), format!("{:.2} MB", mb))
        } else {
            let mb32 = (n_layers * 2 * 32768 * dim * 2) as f64 / (1024.0 * 1024.0);
            let mb128 = mb32 * 4.0;
            (format!("{:.1} MB", mb32), format!("{:.1} MB", mb128))
        };
        let mut line = format!("{:<28} | {:>5.1}M | {:>10} | {:>10}", label, pm, s32, s128);
        let mut last_tok_s = 0.0f64;
        for &l in lens {
            let slice = &toks_all[..l];
            let _ = m.forward_eval(slice, 1, l);
            backend::sync();
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                let _ = m.forward_eval(slice, 1, l);
                backend::sync();
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_ms = times[times.len() / 2];
            last_tok_s = (l as f64) / (med_ms / 1000.0);
            line.push_str(&format!(" | {:>7.1}ms", med_ms));
        }
        line.push_str(&format!(" | {:>11.0}", last_tok_s));
        println!("{}", line);
        drop(m);
        backend::clear_pool();
    }
    println!();
}

// =============================================================================
// CLI Dispatcher (`galois ds11 <SUBCOMMAND>`)
// =============================================================================

pub(crate) fn print_ds11_help() {
    println!(
        r#"Usage: galois ds11 <SUBCOMMAND> [OPTIONS]

Head-to-Head Comparison of Project Galois (DTPR-H / MES-TPR) vs. DeltaStream v1.1
(DOI: 10.5281/zenodo.25110505 — DeltaFlow + SynapseCore + Zero-Spill M_persist + RTC Z-Core).

Subcommands:
  verify      Run strict causality (`future_leak == 0.00e0`), Theorem 10 QAKS, & E2E RTC gradcheck
  lm          Iso-Param LM & 64x Zero-Shot Length Extrapolation (`T=512 -> 32K`)
  mqar        Zoology 2-Token Induction MQAR (Table 8 KV scaling) + Galois Hard-MQAR (512..4K)
  z-chase     8-Cycle Multi-Hop Pointer Chasing (Z=1..4 -> Z=5..8) + RTC Z*=4 -> Z=1 Memoization
  s3          Non-Abelian S_3 Group State Tracking (`ID L=32 -> OOD L=128, 256`)
  profile     O(1) BF16 State Memory Footprint & No-Grad Prefill Latency (`T=512..32K`)
  all         Run the complete verification + multi-axis benchmark suite

Options:
  --seconds <F>       Wall-clock training budget per LM model (default: 30)
  --steps <N>         Fixed training steps override (for `lm`, `mqar`, `z-chase`, `s3`)
  --dim <N>           LM / profile hidden dimension (default: 256 for lm, 512 for profile)
  --heads <N>         Number of heads (default: 4 for lm, 8 for profile; dim/heads in {{32, 64}})
  --layers <N>        Number of layers (default: 6 for lm, 16 for profile)
  --seq-len <N>       Training sequence length for LM (default: 512)
  --batch <N>         Batch size for LM (default: 8)
  --lr <F>            Peak learning rate for LM (default: 2e-3)
  --eval-lens <CSV>   Zero-shot evaluation lengths (default: 512,2048,8192,16384,32768)
  --seed <N>          Random seed (default: 42)
  --train <PATH>      UTF-8 byte train shard (default: /home/nixos/.hyph/data/train.bin)
  --val <PATH>        UTF-8 byte val shard (default: /home/nixos/.hyph/data/val.bin)
  --json <PATH>       Save LM summary JSON to file"#
    );
}
