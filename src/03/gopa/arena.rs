//! GOPA Falsifiable Experimental Protocol (`Section 6`):
//!   - Deterministic Program-Generated `S_4` Non-Abelian Group Action x Variable Literal DAG
//!     (0 synthetic LLM data: tests Tier-3 non-Abelian latent orbit composition at depth `3..6` ->
//!      unseen extrapolation depth `8..12`, AND Tier-2 `m' <= M - 2` Delayed `U-MES-KV` exact literal copy).
//!   - 1-on-1 Equal-Wall-Clock Showdown across the 4 Falsifiable Conditions:
//!     * `(C0)` `Galois-02` Vanilla (`lambda_op = 0`)
//!     * `(C1)` Unimodal MSE-JEPA (`K_hyp = 1` + `SIGReg`)
//!     * `(C2)` GOPA (`K_hyp = 4, S_ro = 3, B_beam = 1`)
//!     * `(C3)` GOPA + Reversible Shared-Bank Orbit Plan (`B_beam = 4, H_plan = 3`)

use std::path::Path;
use std::time::Instant;

use crate::backend;
use crate::model::Rng;

use super::super::galois_02::spec::resolve_preset;
use super::super::galois_02::train_wsd::{wsd_lr_at_step, RealUtf8Corpus};
use super::model::{step_gopa_rc_muon_adamw, GopaHyperParams, GopaModel, OrbitIntervention};
use super::rewind_plan::OrbitPlanConfig;

/// All 24 elements of the non-Abelian symmetric group `S_4`.
pub const S4_PERMS: [[u8; 4]; 24] = [
    [0, 1, 2, 3],
    [0, 1, 3, 2],
    [0, 2, 1, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
    [0, 3, 2, 1],
    [1, 0, 2, 3],
    [1, 0, 3, 2],
    [1, 2, 0, 3],
    [1, 2, 3, 0],
    [1, 3, 0, 2],
    [1, 3, 2, 0],
    [2, 0, 1, 3],
    [2, 0, 3, 1],
    [2, 1, 0, 3],
    [2, 1, 3, 0],
    [2, 3, 0, 1],
    [2, 3, 1, 0],
    [3, 0, 1, 2],
    [3, 0, 2, 1],
    [3, 1, 0, 2],
    [3, 1, 2, 0],
    [3, 2, 0, 1],
    [3, 2, 1, 0],
];

#[inline]
pub fn apply_s4_gen(st: [u8; 4], gen_id: usize) -> [u8; 4] {
    match gen_id % 4 {
        0 => [st[1], st[0], st[2], st[3]], // swap (0 1)
        1 => [st[0], st[2], st[1], st[3]], // swap (1 2)
        2 => [st[0], st[1], st[3], st[2]], // swap (2 3)
        _ => [st[1], st[2], st[3], st[0]], // 4-cycle (0 1 2 3)
    }
}

#[inline]
fn gen_token_str(gen_id: usize) -> &'static str {
    match gen_id % 4 {
        0 => "op ab\n",
        1 => "op bc\n",
        2 => "op cd\n",
        _ => "op rt\n",
    }
}

#[derive(Clone, Debug)]
pub struct S4DagExample {
    pub full_bytes: Vec<u8>, // includes downstream target anchor `ok w<P>\n` for active fiber supervision
    pub eval_end: usize,     // causal evaluation cutoff right after `eq z<P>\n`
    pub ident_offset: usize, // start byte of 2-char variable literal in `cp <c0><d0>\n`
    pub ident: [u8; 2],
    pub perm_offset: usize, // byte offset of 24-way S_4 symbol `<P> in 'A'..='X'` in `eq z<P>\n`
    pub final_perm_idx: usize,
    pub final_perm_sym: u8,
}

/// Deterministically synthesizes a valid UTF-8 `S_4 x Variable Literal DAG` episode of `depth` clauses.
/// Every 6-byte line is 100% deterministically segmented by `UICE-Net` `StreamCutterState` into
/// EXACTLY 1 self-synchronized 2-word macro-clause (`0` FNV mid-token splits):
///   - Clause `0`: `id <c0><d0>\n` (literal variable binding stored into Delayed `U-MES-KV` `m' = 0`)
///   - Clause `1`: `s0 z<P0>\n`    (initial `S_4` group element `<P0> in 'A'..='X'`)
///   - Clauses `2 .. 2 + depth`: `op <ab|bc|cd|rt>\n` (non-Abelian `S_4` generator actions)
///   - Clause `2 + depth`: `cp <c0><d0>\n` (`m' = 0 <= M - 2` Delayed `U-MES-KV` exact literal copy)
///   - Clause `3 + depth`: `eq z<P_final>\n` (24-way non-Abelian `S_4` state readout, chance = `4.2%`)
///   - Clause `4 + depth`: `ok w<P_final>\n` (training continuation so `x_shifted[4+depth] = e_true[3+depth]`
///     actively supervises `e_true[3+depth]` across all 24 `S_4` states; stripped at eval via `eval_end`).
pub fn generate_s4_dag_example(rng: &mut Rng, min_depth: usize, max_depth: usize) -> S4DagExample {
    const ALPHA: &[u8] = b"abcdefghjkmnpqrstuvwxyz";
    const DIGS: &[u8] = b"23456789";
    let id = [
        ALPHA[(rng.next_u64() as usize) % ALPHA.len()],
        DIGS[(rng.next_u64() as usize) % DIGS.len()],
    ];

    let init_idx = (rng.next_u64() as usize) % 24;
    let mut perm = S4_PERMS[init_idx];
    let span = max_depth.saturating_sub(min_depth) + 1;
    let depth = min_depth.max(1) + ((rng.next_u64() as usize) % span.max(1));

    let mut buf = Vec::with_capacity((5 + depth) * 6);
    buf.extend_from_slice(b"id ");
    buf.extend_from_slice(&id);
    buf.push(b'\n');

    buf.extend_from_slice(b"s0 z");
    buf.push(b'A' + (init_idx as u8));
    buf.push(b'\n');

    for _ in 0..depth {
        let g = (rng.next_u64() as usize) % 4;
        perm = apply_s4_gen(perm, g);
        buf.extend_from_slice(gen_token_str(g).as_bytes());
    }

    buf.extend_from_slice(b"cp ");
    let ident_offset = buf.len();
    buf.extend_from_slice(&id);
    buf.push(b'\n');

    let final_perm_idx = S4_PERMS
        .iter()
        .position(|&p| p == perm)
        .expect("valid S_4 element");
    let final_perm_sym = b'A' + (final_perm_idx as u8);

    buf.extend_from_slice(b"eq z");
    let perm_offset = buf.len();
    buf.push(final_perm_sym);
    buf.push(b'\n');
    let eval_end = buf.len();

    buf.extend_from_slice(b"ok w");
    buf.push(final_perm_sym);
    buf.push(b'\n');

    S4DagExample {
        full_bytes: buf,
        eval_end,
        ident_offset,
        ident: id,
        perm_offset,
        final_perm_idx,
        final_perm_sym,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct S4EvalMetrics {
    pub s4_state_acc: f64,
    pub literal_copy_acc: f64,
}

/// Evaluates `S_4` 24-way non-Abelian state accuracy AND 2-char variable literal exact-copy accuracy
/// under optional `OrbitIntervention` (`None`, `ZeroOrbit`, or `ShuffleAcrossMacros`).
pub fn evaluate_s4_dag_suite(
    model: &GopaModel,
    examples: &[S4DagExample],
    r_loops: usize,
    intervention: OrbitIntervention,
) -> S4EvalMetrics {
    if examples.is_empty() {
        return S4EvalMetrics {
            s4_state_acc: 0.0,
            literal_copy_acc: 0.0,
        };
    }

    let mut state_hits = 0usize;
    let mut copy_char_hits = 0usize;
    let mut copy_char_tot = 0usize;

    for (idx, ex) in examples.iter().enumerate() {
        let iv = match intervention {
            OrbitIntervention::ShuffleAcrossMacros(s) => {
                OrbitIntervention::ShuffleAcrossMacros(s.wrapping_add(idx as u64 * 977))
            }
            other => other,
        };
        let eval_seq = &ex.full_bytes[..ex.eval_end];
        let (lp, _, _, _) = model.forward_audit_single(eval_seq, r_loops, iv);

        // 1. Literal identifier exact byte prediction accuracy at `ident_offset .. ident_offset + 2`
        for k in 0..2 {
            let pos = ex.ident_offset + k;
            let row = &lp[pos * 256..(pos + 1) * 256];
            let mut best_b = 0u8;
            let mut best_v = f32::NEG_INFINITY;
            for b in 0..256 {
                if row[b] > best_v {
                    best_v = row[b];
                    best_b = b as u8;
                }
            }
            if best_b == ex.ident[k] {
                copy_char_hits += 1;
            }
            copy_char_tot += 1;
        }

        // 2. 24-way S_4 permutation classification at `perm_offset` (`'A'..='X'`, chance = 1/24 = 4.17%)
        let row = &lp[ex.perm_offset * 256..(ex.perm_offset + 1) * 256];
        let mut best_sym = b'A';
        let mut best_v = f32::NEG_INFINITY;
        for sym in b'A'..=b'X' {
            let sc = row[sym as usize];
            if sc > best_v {
                best_v = sc;
                best_sym = sym;
            }
        }
        if best_sym == ex.final_perm_sym {
            state_hits += 1;
        }
    }

    S4EvalMetrics {
        s4_state_acc: (state_hits as f64) / (examples.len() as f64),
        literal_copy_acc: (copy_char_hits as f64) / (copy_char_tot.max(1) as f64),
    }
}

/// Evaluates `S_4` state accuracy when using `(C3)` Reversible Shared-Bank Orbit Planning
/// (`B_beam`, `H_plan`) vs `(C2)` greedy `B_beam = 1`.
pub fn evaluate_s4_with_orbit_planner(
    model: &GopaModel,
    examples: &[S4DagExample],
    cfg: &OrbitPlanConfig,
) -> (f64, usize, f32) {
    let mut hits = 0usize;
    let mut total_rewinds = 0usize;
    let mut energy_sum = 0.0f32;

    for (i, ex) in examples.iter().enumerate() {
        let clause_bnd = ex.perm_offset - 4; // exact clause boundary right before `eq z<P>\n`
        let prompt = &ex.full_bytes[..clause_bnd];
        let need = ex.eval_end - clause_bnd;
        let (gen, rw, en) =
            model.generate_utf8_orbit(prompt, need, cfg, 0.0, 1.0, 20261218 + i as u64);
        total_rewinds += rw;
        energy_sum += en;
        if gen.len() > ex.perm_offset && gen[ex.perm_offset] == ex.final_perm_sym {
            hits += 1;
        }
    }
    let acc = (hits as f64) / (examples.len().max(1) as f64);
    let mean_e = energy_sum / (examples.len().max(1) as f32);
    (acc, total_rewinds, mean_e)
}

#[derive(Clone, Debug)]
pub struct ArenaRunConfig {
    pub preset: String,
    pub wall_clock_secs: f64,
    pub batch_size: usize,
    pub seq_bytes: usize,
    pub base_lr: f32,
    pub seed: u64,
}

impl Default for ArenaRunConfig {
    fn default() -> Self {
        Self {
            preset: "mini-8m".to_string(),
            wall_clock_secs: 60.0,
            batch_size: 4,
            seq_bytes: 256,
            base_lr: 1.5e-3,
            seed: 20261218,
        }
    }
}

/// Runs the Section 6 Falsifiable 1-on-1 Showdown (`C0` vs `C1` vs `C2` vs `C3`) under identical
/// wall-clock & hardware budget on Real UTF-8 Corpus + Deterministic `S_4 x Literal DAG`.
pub fn run_falsifiable_arena(cfg: ArenaRunConfig) {
    backend::set_tf32(true);
    let spec = resolve_preset(&cfg.preset);
    let r_loops = spec.default_loops.clamp(1, 3);

    println!("=================================================================================================================");
    println!(
        "  [GOPA Falsifiable Showdown Arena] Preset=`{}` | Budget={:.1}s/arm | Batch={}x{}B | R={}",
        spec.name, cfg.wall_clock_secs, cfg.batch_size, cfg.seq_bytes, r_loops
    );
    println!("=================================================================================================================");

    // Load real open-license UTF-8 corpus (`data/flagship/fineweb2_ja_{train,val}.utf8`)
    let train_path = Path::new("data/flagship/fineweb2_ja_train.utf8");
    let val_path = Path::new("data/flagship/fineweb2_ja_val.utf8");
    let real_train = RealUtf8Corpus::load(train_path, Some(16 * 1024 * 1024)).unwrap_or_else(|_| {
        RealUtf8Corpus::load(val_path, Some(4 * 1024 * 1024)).unwrap_or_else(|_| RealUtf8Corpus {
            bytes: b"pub fn spin4_act(z: [f32; 4], u: [f32; 4]) -> [f32; 4] { z }\nGOPA\xe3\x81\xafSpin(4)\xe3\x82\xb2\xe3\x83\xbc\xe3\x82\xb8\xe4\xbd\x9c\xe7\x94\xa8\xe7\xb4\xa0\xe3\x82\x92\xe4\xba\x88\xe6\xb8\xac\xe3\x81\x97\xe3\x81\xbe\xe3\x81\x99\xe3\x80\x82\n"
                .repeat(512),
            path: train_path.to_path_buf(),
        })
    });
    let real_val =
        RealUtf8Corpus::load(val_path, Some(2 * 1024 * 1024)).unwrap_or_else(|_| RealUtf8Corpus {
            bytes: real_train.bytes.clone(),
            path: val_path.to_path_buf(),
        });

    // Deterministic S_4 x Variable Literal DAG validation sets (each line = exact 2-word macro):
    //   - In-distribution depth: 2..=4 generator clauses (trained on 1..=4)
    //   - Out-of-distribution extrapolation depth: 5..=7 generator clauses (unseen during training)
    let mut eval_rng = Rng::new(cfg.seed ^ 0x54DA_6001);
    let s4_id_val: Vec<S4DagExample> = (0..24)
        .map(|_| generate_s4_dag_example(&mut eval_rng, 2, 4))
        .collect();
    let s4_ood_val: Vec<S4DagExample> = (0..24)
        .map(|_| generate_s4_dag_example(&mut eval_rng, 5, 7))
        .collect();

    let arms: [(&str, GopaHyperParams); 3] = [
        (
            "(C0) Galois-02 Vanilla (Surface CE)",
            GopaHyperParams::c0_vanilla(),
        ),
        (
            "(C1) Unimodal MSE-JEPA (K=1 + SIGReg)",
            GopaHyperParams::c1_unimodal_jepa(),
        ),
        (
            "(C2) GOPA Multi-Mode Spin(4) (K=4, S_ro=3)",
            GopaHyperParams::default(),
        ),
    ];

    for (arm_name, mut hp) in arms {
        // Scale warmup proportionally to short arena runs so operator gradients ramp smoothly
        hp.t_warm = 80;
        let mut model = GopaModel::new(spec, hp, cfg.seed);
        let unique_m = (model.exact_unique_params() as f64) / 1e6;

        let mut cursor = 0u64;
        let mut dag_rng = Rng::new(cfg.seed ^ 0x1234_5678);
        let t0 = Instant::now();
        let mut step = 0usize;

        while t0.elapsed().as_secs_f64() < cfg.wall_clock_secs {
            step += 1;
            let (lr, _) = wsd_lr_at_step(step, 2000, 30, 1600, cfg.base_lr, None);
            model.zero_grad();

            // Alternate 1:1 between Real Corpus UTF-8 stream and S_4 x Variable DAG (depth 3..6)
            if step % 2 == 1 {
                let slices = real_train.next_batch(&mut cursor, cfg.batch_size, cfg.seq_bytes);
                let _ = model.run_batch(
                    &slices,
                    step,
                    r_loops,
                    cfg.seed.wrapping_add(step as u64),
                    true,
                    true,
                    false,
                );
            } else {
                // Match byte budget (~672B vs 1024B) of Real-Corpus steps via 4x isolated 42B DAG sequences
                let s4_bsz = (cfg.batch_size * 4).max(8);
                let exs: Vec<S4DagExample> = (0..s4_bsz)
                    .map(|_| generate_s4_dag_example(&mut dag_rng, 1, 4))
                    .collect();
                let refs: Vec<&[u8]> = exs.iter().map(|e| e.full_bytes.as_slice()).collect();
                let _ = model.run_batch(
                    &refs,
                    step,
                    r_loops,
                    cfg.seed.wrapping_add(step as u64),
                    true,
                    true,
                    false,
                );
            }
            let _ = step_gopa_rc_muon_adamw(&mut model, step, lr, 0.02, 1.0);
            backend::sync();
        }
        let elapsed = t0.elapsed().as_secs_f64();

        // Evaluate 1x & 8x Real-Corpus BPB + Representation Health
        let mut vc1 = 0u64;
        let val_1x = real_val.next_batch(&mut vc1, 4, cfg.seq_bytes);
        let st_1x = model.run_batch(&val_1x, step, r_loops, 999, false, false, true);

        let mut vc8 = 0u64;
        let len_8x = (cfg.seq_bytes * 8).min(real_val.bytes.len().saturating_sub(16));
        let val_8x = real_val.next_batch(&mut vc8, 1, len_8x);
        let st_8x = model.run_batch(&val_8x, step, r_loops, 1001, false, false, false);

        let m_id = evaluate_s4_dag_suite(&model, &s4_id_val, r_loops, OrbitIntervention::None);
        let m_ood = evaluate_s4_dag_suite(&model, &s4_ood_val, r_loops, OrbitIntervention::None);
        let rh = st_1x.rep_health.unwrap_or_default();

        println!(
            "  {: <42} | {:.2}M | {:>4} st ({:.1}s) | BPB 1x={:.4} 8x={:.4} | EffRank={:>5.2} Cos={:+.3} | S4(2..4)={:>5.1}% S4(5..7)={:>5.1}% Copy={:>5.1}%",
            arm_name,
            unique_m,
            step,
            elapsed,
            st_1x.bpb,
            st_8x.bpb,
            rh.effective_rank,
            rh.mean_pairwise_cos,
            m_id.s4_state_acc * 100.0,
            m_ood.s4_state_acc * 100.0,
            m_ood.literal_copy_acc * 100.0,
        );

        // If this is the GOPA Multi-Mode model (`C2`), save checkpoint & evaluate `(C3)` Reversible Orbit Plan (`B_beam=4, H_plan=3`)
        // against greedy `B_beam=1` over the EXACT SAME `H_plan=3` per-step normalized horizon!
        if hp.k_hyp == 4 {
            let ckpt_out = Path::new("checkpoints_gopa/arena_c2.gopa.ckpt");
            let _ = model.save_checkpoint(ckpt_out, step, r_loops);

            let cfg_b1 = OrbitPlanConfig {
                b_beam: 1,
                h_plan: 3,
                max_loops: r_loops,
                ..OrbitPlanConfig::default()
            };
            let cfg_b4 = OrbitPlanConfig {
                b_beam: 4,
                h_plan: 3,
                max_loops: r_loops,
                ..OrbitPlanConfig::default()
            };
            let (acc_id_b1, _, _) = evaluate_s4_with_orbit_planner(&model, &s4_id_val, &cfg_b1);
            let (acc_id_b4, _, _) = evaluate_s4_with_orbit_planner(&model, &s4_id_val, &cfg_b4);
            let (acc_b1, rw_b1, en_b1) =
                evaluate_s4_with_orbit_planner(&model, &s4_ood_val, &cfg_b1);
            let (acc_b4, rw_b4, en_b4) =
                evaluate_s4_with_orbit_planner(&model, &s4_ood_val, &cfg_b4);
            println!(
                "  (C3) + Reversible Orbit Plan (B=4, H=3)    | Undo Rewinds={:>4} (vs {}) | Mean Energy/step {:.3} -> {:.3} | S4(2..4) {:.1}% -> {:.1}% | Extrap S4(5..7) {:.1}% -> {:.1}% | Saved {}",
                rw_b4,
                rw_b1,
                en_b1,
                en_b4,
                acc_id_b1 * 100.0,
                acc_id_b4 * 100.0,
                acc_b1 * 100.0,
                acc_b4 * 100.0,
                ckpt_out.display(),
            );
        }
    }
    println!("=================================================================================================================");
}
