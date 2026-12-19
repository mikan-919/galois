#[allow(unused_imports)]
use super::*;

// =============================================================================
// MES-KV v2 Peer-Review Revision Suite (`galois meskv rev2 <subcmd>`)
//   - `gradcheck` : Finite-difference gradient verification for k_{t-1} Smeared-KS,
//                   GDN + ShortConv4 + SiLU + decoupled KS, NoPE, and YaRN.
//   - `exp-a`     : Reviewer Points 1 & 2 — q_{t-1} QAKS vs k_{t-1} Smeared-KS &
//                   Upgraded GDN (+ShortConv4 + Fair SWA-KS + LR sweep) on 6L LM & MQAR.
//   - `exp-b`     : Reviewer Point 3 — 38M 3-Seed (42, 43, 44) Statistical Table (256KB eval)
//                   + Upgraded GDN (+ShortConv4) 38M Prefill Latency (1K..32K).
//   - `exp-long`  : Reviewer Point 3 — 38M 5,000-step (20.48M bytes) Late-Convergence Check.
//   - `exp-c`     : Reviewer Point 4 — 38M Zero-Shot Extrapolation (1x..8x, 128KB/len x 3 seeds)
//                   vs FullCausal (RoPE), FullCausal (RoPE+YaRN), and FullCausal (NoPE).
// =============================================================================

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum KsVariant {
    None,
    SmearedK, // k_{t-1} (Olsson et al. 2022 smeared keys)
    QaksQ,    // q_{t-1} (Query-Aligned Key-Shift)
}

#[derive(Clone, Copy)]
pub(crate) struct Rev2Spec {
    pub(crate) name: &'static str,
    pub(crate) attn: AttnKind,
    pub(crate) swa_prefix: usize,
    pub(crate) stride_opt: Option<usize>,
    pub(crate) pure_global: bool,
    pub(crate) ks: KsVariant,
    pub(crate) gdn_conv4: bool,
    pub(crate) gdn_branch_ks: bool,
    pub(crate) pos_mode: PosMode,
    pub(crate) lr_override: Option<f32>,
}

pub(crate) fn build_rev2_trainer(
    spec: &Rev2Spec,
    vocab: usize,
    dim: usize,
    heads: usize,
    layers: usize,
    swa_w: usize,
    seed: u64,
) -> FfnGridTrainer {
    let cfg = make_cfg(vocab, dim, heads, layers, swa_w);
    // NOTE: wy_bf16 uses chunk_sz=64, so for gradcheck at small seq we only test GDN at seq >= 64
    let lut: Vec<usize> = (0..vocab).collect();
    let mut tr = FfnGridTrainer::new(cfg, seed, lut, spec.attn, FfnKind::Relu2);
    if let Some(st) = spec.stride_opt {
        tr.set_global_stride(st);
    } else {
        tr.set_swa_prefix(spec.swa_prefix);
    }
    if spec.pure_global {
        tr.set_pure_global(true);
    }
    tr.set_pos_mode(spec.pos_mode);

    let has_ks = spec.ks != KsVariant::None;
    let use_k_prev = spec.ks == KsVariant::SmearedK;

    match spec.attn {
        AttnKind::MesKv => {
            let is_mes = spec.swa_prefix < layers || spec.stride_opt.is_some();
            if is_mes {
                tr.set_mes_ablation(256, 0.85, has_ks, None);
            }
            if has_ks {
                tr.set_global_key_shift(true, 99 + seed);
            }
        }
        AttnKind::Gdn => {
            if spec.gdn_conv4 {
                tr.set_gdn_short_conv(true, 300 + seed);
            }
            let swa_ks = has_ks && !spec.pure_global;
            let br_ks = has_ks && spec.gdn_branch_ks;
            tr.set_gdn_ks_decoupled(swa_ks, br_ks, 99 + seed);
        }
        AttnKind::FullCausal => {
            if has_ks {
                tr.set_global_key_shift(true, 99 + seed);
            }
        }
        _ => {}
    }
    if use_k_prev {
        tr.set_key_shift_k_prev(true);
    }
    tr
}

pub(crate) fn mean_std(vals: &[f32]) -> (f32, f32) {
    if vals.is_empty() {
        return (0.0, 0.0);
    }
    let n = vals.len() as f64;
    let m = vals.iter().map(|&v| v as f64).sum::<f64>() / n;
    if vals.len() <= 1 {
        return (m as f32, 0.0);
    }
    let var = vals
        .iter()
        .map(|&v| {
            let d = v as f64 - m;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    (m as f32, var.sqrt() as f32)
}

pub(crate) fn run_rev2_gradcheck() {
    println!("==========================================================================================");
    println!("REV2 FINITE-DIFFERENCE GRADCHECK (eps=1e-3, d=128, H=2 [hd=64], 2L, B=2, seq=64)");
    println!("==========================================================================================");
    let batch = 2usize;
    let seq_len = 64usize; // WY_C = 64 for GDN
    let b_x: Vec<usize> = (0..(batch * seq_len)).map(|i| (i * 37 + 11) % 64).collect();
    let b_y: Vec<usize> = (0..(batch * seq_len)).map(|i| (i * 41 + 19) % 64).collect();

    let cases: [Rev2Spec; 6] = [
        Rev2Spec {
            name: "FullCausal + Smeared-KS (k_{t-1})",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::SmearedK,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal + YaRN(4x) + QAKS",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::YaRN {
                scale: 4.0,
                orig_max_pos: 64,
            },
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal + NoPE + QAKS",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::NoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-MES-KV + Smeared-KS (k_{t-1})",
            attn: AttnKind::MesKv,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::SmearedK,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Pure-GDN + ShortConv4 + GDN-QAKS",
            attn: AttnKind::Gdn,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: true,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: true,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-GDN + ShortConv4 + SWA-KS + GDN-SmearedK",
            attn: AttnKind::Gdn,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::SmearedK,
            gdn_conv4: true,
            gdn_branch_ks: true,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
    ];

    backend::set_tf32(false);
    for c in &cases {
        let mut tr = build_rev2_trainer(c, 64, 128, 2, 2, 32, 42);
        let eps = if c.attn == AttnKind::Gdn { 2e-2 } else { 1e-3 };
        let probes = tr.finite_diff_check_layer(1, &b_x, &b_y, batch, seq_len, eps);
        print!("  {:<48} =>", c.name);
        for (p, mabs, mrel) in &probes {
            print!(" {}[rel={:.2e},abs={:.2e}]", p, mrel, mabs);
        }
        println!();
    }
    backend::set_tf32(true);
}

pub(crate) fn run_rev2_exp_a() {
    println!("==========================================================================================");
    println!("REV2 EXP-A (Points 1 & 2): q_{{t-1}} QAKS vs k_{{t-1}} Smeared-KS & Upgraded GDN (+ShortConv4)");
    println!(
        "  Part A1: 6L LM (d=256, H=4 [hd=64], 6L, seq=512, W=64, B=8, 1500 steps, 256KB eval)"
    );
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 512, 512); // 262,144 bytes (256 KiB)

    let specs: [Rev2Spec; 15] = [
        // 1. FullCausal: No-KS vs Smeared-K vs QAKS-Q
        Rev2Spec {
            name: "FullCausal (no KS)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::None,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal (+Smeared k_t-1)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::SmearedK,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal (+QAKS q_t-1)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        // 2. SWA-Only (W=64): No-KS vs Smeared-K vs QAKS-Q
        Rev2Spec {
            name: "SWA-Only (no KS)",
            attn: AttnKind::MesKv,
            swa_prefix: 6,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::None,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "SWA-Only (+Smeared k_t-1)",
            attn: AttnKind::MesKv,
            swa_prefix: 6,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::SmearedK,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "SWA-Only (+QAKS q_t-1)",
            attn: AttnKind::MesKv,
            swa_prefix: 6,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        // 3. Pure-GDN (6/6 GDN, no SWA confounder): Conv4 ablation x KS ablation
        Rev2Spec {
            name: "Pure-GDN (no Conv4, no KS)",
            attn: AttnKind::Gdn,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: true,
            ks: KsVariant::None,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Pure-GDN (+Conv4, no KS)",
            attn: AttnKind::Gdn,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: true,
            ks: KsVariant::None,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Pure-GDN (+Conv4, +Smeared)",
            attn: AttnKind::Gdn,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: true,
            ks: KsVariant::SmearedK,
            gdn_conv4: true,
            gdn_branch_ks: true,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Pure-GDN (+Conv4, +QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: true,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: true,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        // 4. Fair Hybrid-GDN (2+4, +ShortConv4, SWA-KS fixed): No-KS vs SWA-QAKS vs SWA+GDN-QAKS
        Rev2Spec {
            name: "Hybrid-GDN (+Conv4, no KS)",
            attn: AttnKind::Gdn,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::None,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-GDN (+Conv4, +SWA-QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-GDN (+Conv4, +SWA&GDN-QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: true,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        // 5. Hybrid-MES-KV (2+4, norm. util): No-KS vs Smeared-K vs QAKS-Q
        Rev2Spec {
            name: "Hybrid-MES-KV (no KS)",
            attn: AttnKind::MesKv,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::None,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-MES-KV (+Smeared k_t-1)",
            attn: AttnKind::MesKv,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::SmearedK,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
    ];
    let mes_qaks = Rev2Spec {
        name: "Hybrid-MES-KV (+QAKS q_t-1)",
        attn: AttnKind::MesKv,
        swa_prefix: 2,
        stride_opt: None,
        pure_global: false,
        ks: KsVariant::QaksQ,
        gdn_conv4: false,
        gdn_branch_ks: false,
        pos_mode: PosMode::StandardRoPE,
        lr_override: None,
    };
    let mut all_specs: Vec<Rev2Spec> = specs.to_vec();
    all_specs.push(mes_qaks);

    // Also append 3-LR sweep for Hybrid-GDN (+Conv4, +SWA-QAKS): 1e-3, 2e-3, 4e-3 (3e-3 is default above)
    for &(lr_lbl, lr_v) in &[
        ("Hybrid-GDN (+Conv4,+QAKS,lr=1e-3)", 1e-3f32),
        ("Hybrid-GDN (+Conv4,+QAKS,lr=2e-3)", 2e-3f32),
        ("Hybrid-GDN (+Conv4,+QAKS,lr=4e-3)", 4e-3f32),
    ] {
        all_specs.push(Rev2Spec {
            name: lr_lbl,
            attn: AttnKind::Gdn,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: Some(lr_v),
        });
    }

    let seq_len = 512usize;
    let batch = 8usize;
    let steps = 1500usize;
    let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);

    for sp in &all_specs {
        let mut tr = build_rev2_trainer(sp, 256, 256, 4, 6, 64, 42);
        let params_m = tr.num_params() as f64 / 1e6;
        let lr = sp.lr_override.unwrap_or(3e-3f32);
        let mut rng = Rng::new(2026);
        let mut train_secs = 0.0f64;
        let mut v200 = 0.0f32;
        let mut v500 = 0.0f32;
        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("exp_a read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            if step + 1 == 200 {
                v200 = eval_windows(&mut tr, &val_wins[..128]);
            }
            if step + 1 == 500 {
                v500 = eval_windows(&mut tr, &val_wins[..128]);
            }
        }
        let vfin = eval_windows(&mut tr, &val_wins);
        let tps = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        println!(
            "  {:<34} | {:5.2}M | {:7.0} t/s | s200={:.4} | s500={:.4} | s1500={:.4}",
            sp.name, params_m, tps, v200, v500, vfin
        );
    }

    println!("\n[Part A2] MQAR-64 & MQAR-32 Exact Recall & 16x Extrapolation (d=256, H=4, 4L, W=64, train L=512, 800 steps):");
    let mq_specs: [Rev2Spec; 12] = [
        Rev2Spec {
            name: "FullCausal-RoPE (no KS)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::None,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal-RoPE (+Smeared k_t-1)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::SmearedK,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal-RoPE (+QAKS q_t-1)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal-NoPE (+QAKS q_t-1)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::NoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Pure-GDN (+Conv4, no KS)",
            attn: AttnKind::Gdn,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: true,
            ks: KsVariant::None,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Pure-GDN (+Conv4, +QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: true,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: true,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-GDN (+Conv4, no KS)",
            attn: AttnKind::Gdn,
            swa_prefix: 1,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::None,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-GDN (+Conv4, +SWA-QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 1,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-GDN (+Conv4, +Both-QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 1,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: true,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "MES-KV (no KS)",
            attn: AttnKind::MesKv,
            swa_prefix: 1,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::None,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "MES-KV (+Smeared k_t-1)",
            attn: AttnKind::MesKv,
            swa_prefix: 1,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::SmearedK,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "MES-KV (+QAKS q_t-1)",
            attn: AttnKind::MesKv,
            swa_prefix: 1,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
    ];

    for &(n_kv, tag) in &[(64usize, "MQAR-64"), (32usize, "MQAR-32")] {
        println!(
            "\n  --- {} (train L=512, 800 steps, B=16; early acc @ step 200) ---",
            tag
        );
        for sp in &mq_specs {
            let mut tr = build_rev2_trainer(sp, MQ_VOCAB, 256, 4, 4, 64, 42);
            let mut rng = BenchRng::new(1337 + n_kv as u64);
            let n_queries = 12usize.min(n_kv);
            let mq_batch = 16usize;
            let mq_steps = 800usize;
            let mut a_s200 = 0.0f32;
            for step in 0..mq_steps {
                let mut b_toks = Vec::with_capacity(mq_batch * 512);
                let mut b_tgts = Vec::with_capacity(mq_batch * 512);
                let mut b_qpos = Vec::with_capacity(mq_batch * n_queries);
                for b in 0..mq_batch {
                    let (toks, tgts, qpos) = gen_mqar_seq(512, n_kv, n_queries, &mut rng);
                    let base = b * 512;
                    b_toks.extend_from_slice(&toks);
                    b_tgts.extend_from_slice(&tgts);
                    for p in qpos {
                        b_qpos.push(base + p);
                    }
                }
                tr.zero_grad();
                let _ = tr.forward_backward_masked(&b_toks, &b_tgts, &b_qpos, mq_batch, 512);
                let lr = cosine_lr(step, mq_steps, 4e-3, 50);
                tr.step_opt(lr, 0.01, 1.0, 1.0);
                if step + 1 == 200 {
                    a_s200 = eval_mqar(&mut tr, 512, n_kv, n_queries, 16, 8800);
                }
            }
            let a512 = eval_mqar(&mut tr, 512, n_kv, n_queries, 32, 8801);
            let a2048 = eval_mqar(&mut tr, 2048, n_kv, n_queries, 16, 8802);
            let a4096 = eval_mqar(&mut tr, 4096, n_kv, n_queries, 8, 8803);
            let a8192 = eval_mqar(&mut tr, 8192, n_kv, n_queries, 4, 8804);
            println!(
                "  {:<32} | s200={:5.1}% | @512={:5.1}% | @2K={:5.1}% | @4K={:5.1}% | @8K(16x)={:5.1}%",
                sp.name, a_s200, a512, a2048, a4096, a8192
            );
            // If FullCausal-RoPE (+QAKS), also evaluate zero-shot YaRN at 2K, 4K, 8K!
            if sp.attn == AttnKind::FullCausal
                && sp.pos_mode == PosMode::StandardRoPE
                && sp.ks == KsVariant::QaksQ
            {
                tr.set_pos_mode(PosMode::YaRN {
                    scale: 4.0,
                    orig_max_pos: 512,
                });
                let y2048 = eval_mqar(&mut tr, 2048, n_kv, n_queries, 16, 8802);
                tr.set_pos_mode(PosMode::YaRN {
                    scale: 8.0,
                    orig_max_pos: 512,
                });
                let y4096 = eval_mqar(&mut tr, 4096, n_kv, n_queries, 8, 8803);
                tr.set_pos_mode(PosMode::YaRN {
                    scale: 16.0,
                    orig_max_pos: 512,
                });
                let y8192 = eval_mqar(&mut tr, 8192, n_kv, n_queries, 4, 8804);
                println!(
                    "  {:<32} | s200={:5.1}% | @512={:5.1}% | @2K={:5.1}% | @4K={:5.1}% | @8K(16x)={:5.1}%",
                    "  -> zero-shot RoPE+YaRN (+QAKS)", a_s200, a512, y2048, y4096, y8192
                );
            }
            // If MES-KV (+QAKS), also evaluate zero-shot C=512 / C=1024 at 4K and 8K!
            if sp.attn == AttnKind::MesKv && sp.ks == KsVariant::QaksQ {
                tr.set_mes_ablation(1024, 0.85, true, None);
                let c4096 = eval_mqar(&mut tr, 4096, n_kv, n_queries, 8, 8803);
                let c8192 = eval_mqar(&mut tr, 8192, n_kv, n_queries, 4, 8804);
                println!(
                    "  {:<32} | s200={:5.1}% | @512={:5.1}% | @2K={:5.1}% | @4K={:5.1}% | @8K(16x)={:5.1}%",
                    "  -> zero-shot C=1024 (+QAKS)", a_s200, a512, a2048, c4096, c8192
                );
            }
        }
    }
}

pub(crate) fn run_rev2_exp_b() {
    println!("==========================================================================================");
    println!("REV2 EXP-B (Point 3): 38M 3-Seed Statistical Verification (262,144 eval bytes = 16x larger)");
    println!("  d=512, H=8 [hd=64], 12L, seq=1024, W=128, B=4, 1000 steps | Seeds = [42, 43, 44]");
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 256, 1024); // 262,144 bytes

    let eval_4k = load_fixed_windows(&mut val_shard, 32, 4096); // 131,072 bytes
    let eval_8k = load_fixed_windows(&mut val_shard, 16, 8192); // 131,072 bytes

    // First quick 38M LR check for Hybrid-GDN (+ShortConv4, +SWA-QAKS) across lr in {1e-3, 2e-3, 3e-3} on seed 42
    println!("\n[B0] 38M LR Sweep for Hybrid-GDN (+ShortConv4, +SWA-QAKS) on seed 42:");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let mut best_gdn_lr = 2e-3f32;
    let mut best_gdn_val = f32::MAX;
    let mut cached_gdn_s42: Option<(f32, f32, f32, f32, f32)> = None; // (vf, wc45, tps, v4, v8)
    for &gdn_lr in &[1e-3f32, 2e-3f32, 3e-3f32] {
        let sp = Rev2Spec {
            name: "Hybrid-GDN-38M (+Conv4,+SWA-QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: Some(gdn_lr),
        };
        let mut tr = build_rev2_trainer(&sp, 256, 512, 8, 12, 128, 42);
        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub(1025);
        let mut train_secs = 0.0f64;
        let mut wc45_v: Option<f32> = None;
        for step in 0..1000 {
            let mut b_x = Vec::with_capacity(4096);
            let mut b_y = Vec::with_capacity(4096);
            for _ in 0..4 {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, 1024).expect("read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&b_x, &b_y, 4, 1024, 1.0);
            tr.step_opt(cosine_lr(step, 1000, gdn_lr, 50), 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            if wc45_v.is_none() && train_secs >= 45.0 {
                wc45_v = Some(eval_windows(&mut tr, &val_wins[..64]));
            }
        }
        let v = eval_windows(&mut tr, &val_wins);
        let tps = (1000.0 * 4096.0 / train_secs.max(1e-6)) as f32;
        println!(
            "  Hybrid-GDN-38M (+Conv4, +SWA-QAKS) lr={:.0e} => 1k Val = {:.4} ({:.0} t/s)",
            gdn_lr, v, tps
        );
        let _ = std::io::Write::flush(&mut std::io::stdout());
        if v < best_gdn_val {
            best_gdn_val = v;
            best_gdn_lr = gdn_lr;
            let v4 = eval_windows(&mut tr, &eval_4k);
            let v8 = eval_windows(&mut tr, &eval_8k);
            cached_gdn_s42 = Some((v, wc45_v.unwrap_or(v), tps, v4, v8));
        }
    }
    let _ = std::fs::write("/tmp/meskv_best_gdn_lr.txt", format!("{}", best_gdn_lr));
    println!(
        "  => Selected optimal GDN 38M LR = {:.0e} (val={:.4})\n",
        best_gdn_lr, best_gdn_val
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());

    let specs: [Rev2Spec; 9] = [
        Rev2Spec {
            name: "FullCausal-38M (no KS)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::None,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal-38M (+Smeared k_t-1)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::SmearedK,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal-38M (RoPE, +QAKS)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal-38M (NoPE, +QAKS)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::NoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "SWA-Only-38M (+QAKS)",
            attn: AttnKind::MesKv,
            swa_prefix: 12,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-GDN-38M (+Conv4, +SWA-QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: Some(best_gdn_lr),
        },
        Rev2Spec {
            name: "Hybrid-GDN-38M (+Conv4, +Both-QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: true,
            pos_mode: PosMode::StandardRoPE,
            lr_override: Some(best_gdn_lr),
        },
        Rev2Spec {
            name: "Hybrid-MES-KV-38M (10/12, +QAKS)",
            attn: AttnKind::MesKv,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-MES-KV-38M (4/12, 3:1, +QAKS)",
            attn: AttnKind::MesKv,
            swa_prefix: 0,
            stride_opt: Some(3),
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
    ];

    let seeds = [42u64, 43, 44];
    let seq_len = 1024usize;
    let batch = 4usize;
    let steps = 1000usize;
    let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);

    println!("[B1] 38M Unified 3-Seed Flagship (256KB @ 1K) & Zero-Shot Extrapolation (128KB @ 4K & 8K):");
    for sp in &specs {
        let is_rope_qaks_fc = sp.attn == AttnKind::FullCausal
            && sp.pos_mode == PosMode::StandardRoPE
            && sp.ks == KsVariant::QaksQ;
        let is_mes = sp.attn == AttnKind::MesKv && (sp.swa_prefix < 12 || sp.stride_opt.is_some());
        let need_extrap =
            sp.ks == KsVariant::QaksQ && !(sp.attn == AttnKind::Gdn && sp.gdn_branch_ks);

        let mut vals = Vec::new();
        let mut wcs = Vec::new();
        let mut tpss = Vec::new();
        let mut v4s = Vec::new();
        let mut v8s = Vec::new();
        let mut y4s = Vec::new();
        let mut y8s = Vec::new();
        let mut c1s = Vec::new();
        let mut c4s = Vec::new();
        let mut c8s = Vec::new();
        let mut ev8_c256 = (0usize, 0usize, 0usize);
        let mut ev8_c1024 = (0usize, 0usize, 0usize);
        let mut pm = 0.0f64;

        let single_seed_ablation = (sp.attn == AttnKind::Gdn && sp.gdn_branch_ks)
            || (sp.attn == AttnKind::FullCausal && sp.ks != KsVariant::QaksQ);
        let run_seeds: &[u64] = if single_seed_ablation {
            &seeds[..1] // Matched seed=42 256KiB check on large-delta KS ablations (full factorial in Exp A)
        } else {
            &seeds[..] // Full 3 seeds [42, 43, 44] across all 6 primary 38M architectural contenders
        };
        for &sd in run_seeds {
            if sd == 42 && sp.attn == AttnKind::Gdn && !sp.gdn_branch_ks {
                if let Some((vf, wc, tps, v4, v8)) = cached_gdn_s42 {
                    let tr_tmp = build_rev2_trainer(sp, 256, 512, 8, 12, 128, sd);
                    pm = tr_tmp.num_params() as f64 / 1e6;
                    vals.push(vf);
                    wcs.push(wc);
                    tpss.push(tps);
                    v4s.push(v4);
                    v8s.push(v8);
                    continue;
                }
            }
            let mut tr = build_rev2_trainer(sp, 256, 512, 8, 12, 128, sd);
            pm = tr.num_params() as f64 / 1e6;
            let lr = sp.lr_override.unwrap_or(2e-3f32);
            let mut rng = Rng::new(2026 + (sd - 42) * 997);
            let mut train_secs = 0.0f64;
            let mut wc45_v: Option<f32> = None;
            for step in 0..steps {
                let mut b_x = Vec::with_capacity(batch * seq_len);
                let mut b_y = Vec::with_capacity(batch * seq_len);
                for _ in 0..batch {
                    let off = rng.next_u64() % max_off.max(1);
                    let (x, y) = train_shard.read_window(off, seq_len).expect("exp_b read");
                    b_x.extend_from_slice(&x);
                    b_y.extend_from_slice(&y);
                }
                let ts = Instant::now();
                tr.zero_grad();
                let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
                tr.step_opt(cosine_lr(step, steps, lr, 50), 0.01, 1.0, 1.0);
                backend::sync();
                train_secs += ts.elapsed().as_secs_f64();
                if wc45_v.is_none() && train_secs >= 45.0 {
                    wc45_v = Some(eval_windows(&mut tr, &val_wins[..64]));
                }
            }
            if is_mes {
                tr.set_mes_ablation(256, 0.85, true, None);
            }
            let vf = eval_windows(&mut tr, &val_wins);
            let tps = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
            vals.push(vf);
            wcs.push(wc45_v.unwrap_or(vf));
            tpss.push(tps as f32);

            if need_extrap {
                v4s.push(eval_windows(&mut tr, &eval_4k));
                if is_mes {
                    let mut s8 = 0.0f64;
                    for (wx, wy) in &eval_8k {
                        let (lv, st) = tr.eval_loss_with_mes_stats(wx, wy);
                        s8 += lv as f64;
                        for ls in st {
                            ev8_c256.0 += ls.updated_tokens;
                            ev8_c256.1 += ls.evicts;
                            ev8_c256.2 += ls.drops;
                        }
                    }
                    v8s.push((s8 / eval_8k.len() as f64) as f32);
                } else {
                    v8s.push(eval_windows(&mut tr, &eval_8k));
                }

                if is_rope_qaks_fc {
                    tr.set_pos_mode(PosMode::YaRN {
                        scale: 4.0,
                        orig_max_pos: 1024,
                    });
                    y4s.push(eval_windows(&mut tr, &eval_4k));
                    tr.set_pos_mode(PosMode::YaRN {
                        scale: 8.0,
                        orig_max_pos: 1024,
                    });
                    y8s.push(eval_windows(&mut tr, &eval_8k));
                    tr.set_pos_mode(PosMode::StandardRoPE);
                }
                if is_mes {
                    tr.set_mes_ablation(1024, 0.85, true, None);
                    c1s.push(eval_windows(&mut tr, &val_wins));
                    c4s.push(eval_windows(&mut tr, &eval_4k));
                    let mut s8c = 0.0f64;
                    for (wx, wy) in &eval_8k {
                        let (lv, st) = tr.eval_loss_with_mes_stats(wx, wy);
                        s8c += lv as f64;
                        for ls in st {
                            ev8_c1024.0 += ls.updated_tokens;
                            ev8_c1024.1 += ls.evicts;
                            ev8_c1024.2 += ls.drops;
                        }
                    }
                    c8s.push((s8c / eval_8k.len() as f64) as f32);
                }
            }
        }
        let (vm, vs) = mean_std(&vals);
        let (wm, ws) = mean_std(&wcs);
        let (tm, _) = mean_std(&tpss);
        println!(
            "  {:<36} | {:5.2}M | {:6.0} t/s | 1x(256K)={:.4}±{:.4} | WC45={:.4}±{:.4} | seeds={:?}",
            sp.name, pm, tm, vm, vs, wm, ws, vals
        );
        if need_extrap {
            let (m4, s4) = mean_std(&v4s);
            let (m8, s8) = mean_std(&v8s);
            let ev_str = if is_mes && ev8_c256.0 > 0 {
                format!(
                    " | 8x Evict={:.1}% Drop={:.1}%",
                    100.0 * ev8_c256.1 as f64 / ev8_c256.0 as f64,
                    100.0 * ev8_c256.2 as f64 / ev8_c256.0 as f64
                )
            } else {
                String::new()
            };
            println!(
                "    [Extrap] 1x={:.4}±{:.4} | 4x={:.4}±{:.4} | 8x={:.4}±{:.4}{}",
                vm, vs, m4, s4, m8, s8, ev_str
            );
            if is_rope_qaks_fc {
                let (ym4, ys4) = mean_std(&y4s);
                let (ym8, ys8) = mean_std(&y8s);
                println!(
                    "    [Extrap RoPE+YaRN] 1x={:.4}±{:.4} | 4x={:.4}±{:.4} | 8x={:.4}±{:.4}",
                    vm, vs, ym4, ys4, ym8, ys8
                );
            }
            if is_mes {
                let (cm1, cs1) = mean_std(&c1s);
                let (cm4, cs4) = mean_std(&c4s);
                let (cm8, cs8) = mean_std(&c8s);
                println!(
                    "    [Extrap zero-shot C=1024] 1x={:.4}±{:.4} | 4x={:.4}±{:.4} | 8x={:.4}±{:.4} | 8x Evict={:.1}% Drop={:.1}%",
                    cm1, cs1, cm4, cs4, cm8, cs8,
                    100.0 * ev8_c1024.1 as f64 / ev8_c1024.0.max(1) as f64,
                    100.0 * ev8_c1024.2 as f64 / ev8_c1024.0.max(1) as f64
                );
            }
        }
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }

    // Also measure upgraded Hybrid-GDN (+ShortConv4) prefill latency at 1K..32K
    println!(
        "\n[B2] Upgraded Hybrid-GDN-38M (+ShortConv4, +SWA-QAKS) Prefill Latency (B=1, 1K..32K):"
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());
    {
        let sp = Rev2Spec {
            name: "Hybrid-GDN-38M (+Conv4,+SWA-QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        };
        let mut tr = build_rev2_trainer(&sp, 256, 512, 8, 12, 128, 42);
        for &slen in &[1024usize, 4096, 8192, 16384, 32768] {
            let toks: Vec<usize> = (0..slen).map(|i| (i * 17 + 3) % 256).collect();
            let tgts: Vec<usize> = (0..slen).map(|i| (i * 17 + 4) % 256).collect();
            let _ = tr.eval_loss(&toks, &tgts);
            backend::sync();
            let iters = if slen >= 16384 { 3 } else { 5 };
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = tr.eval_loss(&toks, &tgts);
            }
            backend::sync();
            let ms = (t0.elapsed().as_secs_f64() * 1000.0) / iters as f64;
            println!(
                "  L={:5} => {:.1} ms ({:.0} tok/s)",
                slen,
                ms,
                (slen as f64) / (ms / 1000.0)
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
    }
}

pub(crate) fn run_rev2_exp_long() {
    let saved_gdn_lr: f32 = std::fs::read_to_string("/tmp/meskv_best_gdn_lr.txt")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .unwrap_or(2e-3);
    println!("==========================================================================================");
    println!("REV2 EXP-LONG (Point 3): 38M 3,000-Step (12.29M Bytes, 3x Horizon) Convergence Persistence");
    println!(
        "  d=512, H=8 [hd=64], 12L, seq=1024, W=128, B=4, 3000 steps | 262,144-byte Eval @ 1k..3k"
    );
    println!("  (Using optimal GDN 38M LR = {:.0e})", saved_gdn_lr);
    println!("==========================================================================================");
    let _ = std::io::Write::flush(&mut std::io::stdout());

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 256, 1024);

    let specs: [Rev2Spec; 4] = [
        Rev2Spec {
            name: "FullCausal-38M (no KS)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::None,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal-38M (+QAKS q_t-1)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-GDN-38M (+Conv4, +SWA-QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: Some(saved_gdn_lr),
        },
        Rev2Spec {
            name: "Hybrid-MES-KV-38M (4/12, 3:1, +QAKS)",
            attn: AttnKind::MesKv,
            swa_prefix: 0,
            stride_opt: Some(3),
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
    ];

    let seq_len = 1024usize;
    let batch = 4usize;
    let steps = 3000usize;
    let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);

    for sp in &specs {
        let mut tr = build_rev2_trainer(sp, 256, 512, 8, 12, 128, 42);
        let pm = tr.num_params() as f64 / 1e6;
        let lr = sp.lr_override.unwrap_or(2e-3f32);
        let mut rng = Rng::new(2026);
        let mut train_secs = 0.0f64;
        let mut curve = [0.0f32; 3];
        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard
                    .read_window(off, seq_len)
                    .expect("exp_long read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            tr.step_opt(cosine_lr(step, steps, lr, 100), 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            if (step + 1) % 1000 == 0 {
                let idx = (step + 1) / 1000 - 1;
                curve[idx] = eval_windows(&mut tr, &val_wins);
            }
        }
        let tps = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        println!(
            "  {:<36} | {:5.2}M | {:6.0} t/s | 1k={:.4} | 2k={:.4} | 3k={:.4} ({:.1}s)",
            sp.name, pm, tps, curve[0], curve[1], curve[2], train_secs
        );
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }
}

pub(crate) fn run_rev2_exp_c() {
    println!("==========================================================================================");
    println!("REV2 EXP-C (Point 4): 38M Real-Corpus Zero-Shot Extrapolation vs NoPE & RoPE+YaRN");
    println!("  Train L=1024 (1000 steps x 3 seeds [42,43,44]) | Eval 1x(1K), 4x(4K), 8x(8K) @ 131KB/len");
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let eval_lens = [1024usize, 4096, 8192];
    let eval_bytes = 131_072usize; // 128 KiB per length (8x larger than original 16 KiB)
    let eval_sets: Vec<(usize, Vec<(Vec<usize>, Vec<usize>)>)> = eval_lens
        .iter()
        .map(|&el| {
            (
                el,
                load_fixed_windows(&mut val_shard, (eval_bytes / el).max(4), el),
            )
        })
        .collect();

    let train_specs: [Rev2Spec; 6] = [
        Rev2Spec {
            name: "FullCausal-38M (RoPE, +QAKS)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "FullCausal-38M (NoPE, +QAKS)",
            attn: AttnKind::FullCausal,
            swa_prefix: 0,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::NoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "SWA-Only-38M (+QAKS, W=128)",
            attn: AttnKind::MesKv,
            swa_prefix: 12,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-GDN-38M (+Conv4, +SWA-QAKS)",
            attn: AttnKind::Gdn,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: true,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-MES-KV-38M (10/12, +QAKS)",
            attn: AttnKind::MesKv,
            swa_prefix: 2,
            stride_opt: None,
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
        Rev2Spec {
            name: "Hybrid-MES-KV-38M (4/12, 3:1, +QAKS)",
            attn: AttnKind::MesKv,
            swa_prefix: 0,
            stride_opt: Some(3),
            pure_global: false,
            ks: KsVariant::QaksQ,
            gdn_conv4: false,
            gdn_branch_ks: false,
            pos_mode: PosMode::StandardRoPE,
            lr_override: None,
        },
    ];

    let seeds = [42u64, 43, 44];
    let max_off = train_shard.num_tokens.saturating_sub(1025);

    for sp in &train_specs {
        let is_rope_fc = sp.attn == AttnKind::FullCausal && sp.pos_mode == PosMode::StandardRoPE;
        let is_mes = sp.attn == AttnKind::MesKv && (sp.swa_prefix < 12 || sp.stride_opt.is_some());
        let mut base_res: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut yarn_res: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut c1024_res: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for &sd in &seeds {
            let mut tr = build_rev2_trainer(sp, 256, 512, 8, 12, 128, sd);
            let mut rng = Rng::new(2026 + (sd - 42) * 997);
            for step in 0..1000 {
                let mut b_x = Vec::with_capacity(4096);
                let mut b_y = Vec::with_capacity(4096);
                for _ in 0..4 {
                    let off = rng.next_u64() % max_off.max(1);
                    let (x, y) = train_shard.read_window(off, 1024).expect("exp_c read");
                    b_x.extend_from_slice(&x);
                    b_y.extend_from_slice(&y);
                }
                tr.zero_grad();
                let _ = tr.forward_backward_batched_accum(&b_x, &b_y, 4, 1024, 1.0);
                tr.step_opt(cosine_lr(step, 1000, 2e-3, 50), 0.01, 1.0, 1.0);
            }

            if is_mes {
                tr.set_mes_ablation(256, 0.85, true, None);
            }
            for (li, &(_el, ref wins)) in eval_sets.iter().enumerate() {
                base_res[li].push(eval_windows(&mut tr, wins));
            }
            if is_rope_fc {
                for (li, &(el, ref wins)) in eval_sets.iter().enumerate() {
                    let sc = (el as f32) / 1024.0;
                    tr.set_pos_mode(PosMode::YaRN {
                        scale: sc,
                        orig_max_pos: 1024,
                    });
                    yarn_res[li].push(eval_windows(&mut tr, wins));
                }
                tr.set_pos_mode(PosMode::StandardRoPE);
            }
            if is_mes {
                tr.set_mes_ablation(1024, 0.85, true, None);
                for (li, &(_el, ref wins)) in eval_sets.iter().enumerate() {
                    c1024_res[li].push(eval_windows(&mut tr, wins));
                }
            }
        }

        let (m1, s1) = mean_std(&base_res[0]);
        let (m4, s4) = mean_std(&base_res[1]);
        let (m8, s8) = mean_std(&base_res[2]);
        println!(
            "  {:<38} | 1x={:.4}±{:.4} | 4x={:.4}±{:.4} | 8x={:.4}±{:.4}",
            sp.name, m1, s1, m4, s4, m8, s8
        );
        if is_rope_fc {
            let (y1, ys1) = mean_std(&yarn_res[0]);
            let (y4, ys4) = mean_std(&yarn_res[1]);
            let (y8, ys8) = mean_std(&yarn_res[2]);
            println!(
                "  {:<38} | 1x={:.4}±{:.4} | 4x={:.4}±{:.4} | 8x={:.4}±{:.4}",
                "FullCausal-38M (RoPE+YaRN, +QAKS)", y1, ys1, y4, ys4, y8, ys8
            );
        }
        if is_mes {
            let (c1, cs1) = mean_std(&c1024_res[0]);
            let (c4, cs4) = mean_std(&c1024_res[1]);
            let (c8, cs8) = mean_std(&c1024_res[2]);
            println!(
                "  {:<38} | 1x={:.4}±{:.4} | 4x={:.4}±{:.4} | 8x={:.4}±{:.4}",
                "  -> zero-shot C=1024", c1, cs1, c4, cs4, c8, cs8
            );
        }
    }
}

pub fn run_v2_revision_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("gradcheck");
    match sub {
        "gradcheck" => run_rev2_gradcheck(),
        "exp-a" => run_rev2_exp_a(),
        "exp-b" => run_rev2_exp_b(),
        "exp-long" => run_rev2_exp_long(),
        "exp-c" => run_rev2_exp_c(),
        "all" => {
            run_rev2_gradcheck();
            run_rev2_exp_a();
            run_rev2_exp_b();
            run_rev2_exp_c();
            run_rev2_exp_long();
        }
        _ => eprintln!("Usage: galois meskv rev2 [gradcheck|exp-a|exp-b|exp-c|exp-long|all]"),
    }
}
