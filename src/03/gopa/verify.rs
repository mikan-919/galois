//! GOPA v0.2 6-Gate Mandatory Numerical & Causal Verification Suite (`galois gopa verify`):
//!   - **Gate G0**: Strict Causality & Future Byte Perturbation Zero Leak (`0.00000000e0` across
//!     `e_{<=M}`, `\hat{e}_{<=M}^{(k)}`, Shared-Bank state, and conditional byte `logp256`).
//!   - **Gate G1**: Step-0 Exact Identity (`\hat{e}_M^{(k)} = z_{M-1}`) & `Spin(4)` Isometry
//!     (`||U_L z \overline{U_R}||_2 = ||z||_2` within `< 1e-6` across Taylor & finite-angle regimes).
//!   - **Gate G2**: Reversible Branch Undo Rewind Bit-Exactness (`0x00000000` XOR diff / `0.0` error
//!     across `(B^K, B^V, mass, util, pos, act_count, B^TPR)` after 3-clause speculative branch rewind).
//!   - **Gate G3**: Analytical CUDA Backprop vs Central Finite-Difference Gradcheck (`rel_err < 1e-4`
//!     pure FP32 + `< 2e-2` Full 3-Tier BF16-SDPA across `Spin(4)`, `L_op`, `SIGReg`, `LatentRolloutPredictor`
//!     `S_ro = 2` Trunk-decoupled self-rollout, and `W_ver` InfoNCE Verifier).
//!   - **Gate G4**: Latent Orbit Shuffle & Zeroing Causal Audit (`>= 80%` accuracy drop on multi-clause
//!     operator state tracking under discrete ST 1-Hot commitment when `\hat{z}_{1:M}` is shuffled or zeroed).
//!   - **Gate G5**: GOPA v0.2 Discrete ST 1-Hot `(S^3_2)^B` Mode Commitment (`err == 0.0`, zero centroid blur)
//!     & Contrastive Verifier `W_ver` Pure-FP32 Gradcheck (`< 1e-4`) + Transition Energy Discrimination.

use std::time::Instant;

use crate::backend::{self, Buf};
use crate::model::Rng;

use super::super::galois_02::cutter::TreeBatch;
use super::super::galois_02::spec::{SPEC_GATE_48M, SPEC_MICRO, SPEC_MINI_8M, SPEC_PRO_385M};
use super::ffi;
use super::model::{step_gopa_rc_muon_adamw, GopaHyperParams, GopaModel, OrbitIntervention};
use super::rewind_plan::ReversibleSharedBank;
use super::sigreg::{sample_unit_directions, SIGREG_NUM_DIRS};

pub fn run_gopa_verification_suite() {
    println!("==============================================================================================================");
    println!("  [GOPA v0.2: Gauge-Operator Predictive Architecture — 6-Gate CUDA Numerical Verification Suite]");
    println!("==============================================================================================================");

    for sp in [SPEC_MICRO, SPEC_MINI_8M, SPEC_GATE_48M, SPEC_PRO_385M] {
        let g02_u = sp.breakdown(sp.default_loops).unique_total;
        // Count exact GOPA v0.2 unique param delta analytically without allocating 385M weights on GPU:
        let b_q = sp.d3 / 4;
        let g02_clause = (5 * sp.d2) * sp.d3 + sp.d3;
        let gopa_enc = sp.d2 + 5 + sp.d3 * sp.d2;
        let gopa_halt = sp.d3 + sp.d3 + 6;
        let gopa_op = 4 * (10 * b_q * sp.d3) + 4 * b_q + 4 * sp.d3;
        let gopa_v02 = 4 * sp.d3 * sp.d3 + 3 * sp.d3; // W_ver + LatentRolloutPredictor
        let gopa_u = g02_u - g02_clause + gopa_enc + gopa_halt + gopa_op + gopa_v02;
        let pct = 100.0 * ((gopa_u as f64) - (g02_u as f64)) / (g02_u as f64);
        println!(
            "  [Preset Audit] {: <16} | Galois-02 = {: >6.2}M | GOPA-v0.2(K=4) = {: >6.2}M ({:+.2}%)",
            sp.name,
            (g02_u as f64) / 1e6,
            (gopa_u as f64) / 1e6,
            pct
        );
    }

    verify_gate_g0_strict_causality();
    verify_gate_g1_step0_identity_and_isometry();
    verify_gate_g2_reversible_rewind_bit_exact();
    verify_gate_g3_analytical_gradcheck();
    verify_gate_g4_latent_orbit_shuffle_audit();
    verify_gate_g5_v02_st1hot_and_verifier_audit();

    println!("==============================================================================================================");
    println!("  [ALL 6 GOPA v0.2 NUMERICAL & CAUSAL GATES (G0, G1, G2, G3, G4, G5) PASSED!]");
    println!("==============================================================================================================");
}

/// Gate G0: Strict Causality — 0.00000000e0 future byte perturbation leak across `e_{<=M}`,
/// `\hat{e}_{<=M}^{(k)}`, Shared-Bank state, and conditional byte `logp256[0..=t_cut]`.
fn verify_gate_g0_strict_causality() {
    backend::set_tf32(false);
    let mut model = GopaModel::new(SPEC_MICRO, GopaHyperParams::default(), 20261218);
    // Activate non-zero Spin(4) bivectors & innovation gates so every operator path is exercised!
    let mut rng = Rng::new(7070);
    model.tier3.op_head.w_op.w = rng.normal_buf(model.tier3.op_head.w_op.w.len(), 0.25);
    model.tier3.op_head.gamma.w = rng.normal_buf(model.tier3.op_head.gamma.w.len(), 0.20);

    let seq_a: &[u8] = b"let state_0 = init(42);\nfn step_a(x: i32) { x + 1 }\nGOPA\xe3\x81\xae\xe5\x9b\xa0\xe6\x9e\x9c\xe6\xa4\x9c\xe8\xa8\xbc\xe3\x80\x82\nreturn state_0;\n";
    let t_cut = 54usize;
    let mut seq_b = seq_a.to_vec();
    let replacements = [b'Z', b'9', b'_', b';', b'\n', b'q'];
    for (i, b) in seq_b[t_cut..].iter_mut().enumerate() {
        *b = replacements[i % replacements.len()];
    }

    let tb_a = TreeBatch::from_sequences(&[seq_a]);
    // Find last macro-clause `m_done` whose entire byte span finishes strictly before `t_cut`
    // and macro-clause `m_open` containing `t_cut` (whose Tier-3 input strictly uses `<= m_open - 1`!).
    let c_at_cut = tb_a.byte_to_char[t_cut] as usize;
    let w_at_cut = tb_a.char_to_word[c_at_cut] as usize;
    let m_open = tb_a.word_to_macro[w_at_cut] as usize;
    assert!(m_open >= 2, "Expected >= 2 completed clauses before t_cut");
    let n_done_clauses = m_open; // clauses 0 .. m_open - 1 completed strictly before t_cut!

    let (lp_a, e_a, ehat_a, z_a) = model.forward_audit_single(seq_a, 3, OrbitIntervention::None);
    let (lp_b, e_b, ehat_b, z_b) = model.forward_audit_single(&seq_b, 3, OrbitIntervention::None);

    let d3 = SPEC_MICRO.d3;
    let k_hyp = model.hp.k_hyp;

    // 1. Completed clause fibers `e_0 .. e_{n_done_clauses - 1}`
    let mut max_e_leak = 0.0f32;
    for i in 0..(n_done_clauses * d3) {
        max_e_leak = max_e_leak.max((e_a[i] - e_b[i]).abs());
    }

    // 2. Operator predictions `\hat{e}_0^{(k)} .. \hat{e}_{m_open}^{(k)}` & committed `\hat{z}`
    let mut max_ehat_leak = 0.0f32;
    for i in 0..((m_open + 1) * k_hyp * d3) {
        max_ehat_leak = max_ehat_leak.max((ehat_a[i] - ehat_b[i]).abs());
    }
    let mut max_z_leak = 0.0f32;
    for i in 0..((m_open + 1) * d3) {
        max_z_leak = max_z_leak.max((z_a[i] - z_b[i]).abs());
    }

    // 3. Shared-Bank states up through clause `m_open`
    let z_bos = ffi::sphere2_norm_fwd(&model.tier3.z_bos_raw.w, model.tier3.n_blocks).to_vec();
    let mut bank_a = ReversibleSharedBank::new(SPEC_MICRO.h3_mem, 128);
    let mut bank_b = ReversibleSharedBank::new(SPEC_MICRO.h3_mem, 128);
    let mut pref_a = z_bos.clone();
    let mut pref_b = z_bos;
    pref_a.extend_from_slice(&e_a[..n_done_clauses * d3]);
    pref_b.extend_from_slice(&e_b[..n_done_clauses * d3]);
    for step_m in 1..=(n_done_clauses + 1) {
        let ba = Buf::from_slice(&pref_a[..step_m * d3]);
        let bb = Buf::from_slice(&pref_b[..step_m * d3]);
        let _ = model
            .tier3
            .forward_single_clause_revbank(&ba, step_m, &mut bank_a, 3, None, false);
        let _ = model
            .tier3
            .forward_single_clause_revbank(&bb, step_m, &mut bank_b, 3, None, false);
    }
    let (_, max_bank_leak, bank_int_diff) = bank_a.dump_host().bit_exact_diff(&bank_b.dump_host());

    // 4. Conditional byte log-probabilities `0..=t_cut`
    let mut max_lp_leak = 0.0f32;
    for i in 0..((t_cut + 1) * 256) {
        max_lp_leak = max_lp_leak.max((lp_a[i] - lp_b[i]).abs());
    }

    assert_eq!(
        max_e_leak, 0.0,
        "Gate G0: Clause fiber leak {:.8e}",
        max_e_leak
    );
    assert_eq!(
        max_ehat_leak, 0.0,
        "Gate G0: Operator prediction leak {:.8e}",
        max_ehat_leak
    );
    assert_eq!(max_z_leak, 0.0, "Gate G0: Orbit z leak {:.8e}", max_z_leak);
    assert_eq!(
        max_bank_leak, 0.0,
        "Gate G0: Shared-bank float leak {:.8e}",
        max_bank_leak
    );
    assert_eq!(bank_int_diff, 0, "Gate G0: Shared-bank int leak");
    assert_eq!(
        max_lp_leak, 0.0,
        "Gate G0: Byte logprob leak {:.8e}",
        max_lp_leak
    );

    println!(
        "  [GATE G0 PASS] Strict Causality @ t_cut={} | e_leak={:.8e} | ehat_leak={:.8e} | bank_leak={:.8e} | byte_leak={:.8e}",
        t_cut, max_e_leak, max_ehat_leak, max_bank_leak, max_lp_leak
    );
}

/// Gate G1: Step-0 Identity (`\hat{e}_M^{(k)} = z_{M-1}`) & `Spin(4)` Isometry (`||U_L z \overline{U_R}||_2 = ||z||_2`).
fn verify_gate_g1_step0_identity_and_isometry() {
    backend::set_tf32(false);
    let model = GopaModel::new(SPEC_MICRO, GopaHyperParams::default(), 20260101);
    let d3 = SPEC_MICRO.d3;
    let b_q = d3 / 4;
    let k_hyp = model.hp.k_hyp;
    let n_rows = 16usize;

    let mut rng = Rng::new(1111);
    let z_raw = rng.normal_buf(n_rows * d3, 1.0);
    let z_sphere = ffi::sphere2_norm_fwd(&z_raw, n_rows * b_q);
    let h_trk = rng.normal_buf(n_rows * d3, 1.5);

    // 1. Step-0 exact identity: initial weights have omega_L = omega_R = 0 and gamma = 0 -> e_hat == z_prev
    let (e_hat_init, _, _) = model
        .tier3
        .op_head
        .forward_operators(&z_sphere, &h_trk, n_rows, false);
    let zv = z_sphere.to_vec();
    let ehv = e_hat_init.to_vec();
    let mut max_ident_err = 0.0f32;
    for n in 0..n_rows {
        for k in 0..k_hyp {
            for d in 0..d3 {
                let err = (ehv[(n * k_hyp + k) * d3 + d] - zv[n * d3 + d]).abs();
                if err > max_ident_err {
                    max_ident_err = err;
                }
            }
        }
    }
    assert!(
        max_ident_err < 1e-6,
        "Gate G1 Step-0 identity violation: {:.8e}",
        max_ident_err
    );

    // 2. Spin(4) isometry across arbitrary pure imaginary (omega_L, omega_R) spanning [1e-7, 6.0] rad with gamma = 0
    //    Check both exact block norm preservation on GPU and unprojected quaternion sandwich ||U_L z conj(U_R)||_2 == ||z||_2!
    let mut op_raw = vec![0.0f32; n_rows * k_hyp * b_q * 10];
    let scales = [1e-6f32, 1e-4, 1e-2, 0.5, 1.7, 4.5];
    for idx in 0..(n_rows * k_hyp * b_q) {
        let sc = scales[idx % scales.len()];
        for c in 0..10 {
            op_raw[idx * 10 + c] = (rng.uniform_f32() * 2.0 - 1.0) * sc;
        }
    }
    let zero_gamma = Buf::zeros(k_hyp * b_q);
    let e_hat_rot = ffi::spin4_operator_fwd(
        &z_sphere,
        &Buf::from_slice(&op_raw),
        &zero_gamma,
        n_rows,
        k_hyp,
        b_q,
    )
    .to_vec();

    let mut max_iso_err = 0.0f32;
    let mut min_cos_change = 1.0f32;
    for n in 0..n_rows {
        for b in 0..b_q {
            let z_off = (n * b_q + b) * 4;
            let z_norm = (zv[z_off].powi(2)
                + zv[z_off + 1].powi(2)
                + zv[z_off + 2].powi(2)
                + zv[z_off + 3].powi(2))
            .sqrt();
            for k in 0..k_hyp {
                let r_off = ((n * k_hyp + k) * b_q + b) * 4;
                let r_norm = (e_hat_rot[r_off].powi(2)
                    + e_hat_rot[r_off + 1].powi(2)
                    + e_hat_rot[r_off + 2].powi(2)
                    + e_hat_rot[r_off + 3].powi(2))
                .sqrt();
                max_iso_err = max_iso_err.max((r_norm - z_norm).abs());

                // Also verify direct FP32 Spin(4) sandwich norm on arbitrary-radius quaternion z_arb
                let raw_off = ((n * k_hyp + k) * b_q + b) * 10;
                let z_arb = [
                    zv[z_off] * (0.4 + 0.3 * (k as f32)),
                    zv[z_off + 1] * (0.4 + 0.3 * (k as f32)),
                    zv[z_off + 2] * (0.4 + 0.3 * (k as f32)),
                    zv[z_off + 3] * (0.4 + 0.3 * (k as f32)),
                ];
                let arb_in_norm =
                    (z_arb[0].powi(2) + z_arb[1].powi(2) + z_arb[2].powi(2) + z_arb[3].powi(2))
                        .sqrt();
                let rot_arb = host_spin4_sandwich(
                    [op_raw[raw_off], op_raw[raw_off + 1], op_raw[raw_off + 2]],
                    [
                        op_raw[raw_off + 3],
                        op_raw[raw_off + 4],
                        op_raw[raw_off + 5],
                    ],
                    z_arb,
                );
                let arb_out_norm = (rot_arb[0].powi(2)
                    + rot_arb[1].powi(2)
                    + rot_arb[2].powi(2)
                    + rot_arb[3].powi(2))
                .sqrt();
                max_iso_err = max_iso_err.max((arb_out_norm - arb_in_norm).abs());

                let cos = (e_hat_rot[r_off] * zv[z_off]
                    + e_hat_rot[r_off + 1] * zv[z_off + 1]
                    + e_hat_rot[r_off + 2] * zv[z_off + 2]
                    + e_hat_rot[r_off + 3] * zv[z_off + 3])
                    / (r_norm * z_norm);
                min_cos_change = min_cos_change.min(cos);
            }
        }
    }
    assert!(
        max_iso_err < 1e-6 && min_cos_change < 0.2,
        "Gate G1 Spin(4) isometry error: {:.8e}",
        max_iso_err
    );

    println!(
        "  [GATE G1 PASS] Step-0 Exact Identity (err={:.3e}) & Spin(4) Isometry ||U_L z U_R*||-||z|| = {:.3e} (< 1e-6)",
        max_ident_err, max_iso_err
    );
}

fn host_spin4_sandwich(wl: [f32; 3], wr: [f32; 3], z: [f32; 4]) -> [f32; 4] {
    let exp_su2 = |w: [f32; 3]| -> [f32; 4] {
        let p2 = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) as f64;
        let (c, s) = if p2 < 1e-8 {
            (1.0 - 0.5 * p2, 1.0 - p2 / 6.0)
        } else {
            let p = p2.sqrt();
            (p.cos(), p.sin() / p)
        };
        [
            c as f32,
            (s * w[0] as f64) as f32,
            (s * w[1] as f64) as f32,
            (s * w[2] as f64) as f32,
        ]
    };
    let qmul = |a: [f32; 4], b: [f32; 4]| -> [f32; 4] {
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    };
    let ul = exp_su2(wl);
    let ur = exp_su2(wr);
    let ur_c = [ur[0], -ur[1], -ur[2], -ur[3]];
    qmul(qmul(ul, z), ur_c)
}

/// Gate G2: Reversible Branch Undo Rewind — bit-exact `0x00000000` XOR equality across
/// `(B^K, B^V, mass, util, pos, act_count, B^TPR)` after writing Hypothesis A (3 clauses) -> Rewind -> Hypothesis B.
fn verify_gate_g2_reversible_rewind_bit_exact() {
    backend::set_tf32(false);
    let n_heads = 8usize; // SPEC_MINI_8M head count
    let mut bank_rw = ReversibleSharedBank::new(n_heads, 256);
    let mut bank_ref = ReversibleSharedBank::new(n_heads, 256);

    let mut rng = Rng::new(20260202);
    let theta = Buf::from_slice(&vec![0.35f32; n_heads]);
    let bw = Buf::from_slice(&[0.4f32, 0.25, 0.5, 0.35]);

    // 1. Warm up both banks identically for 22 steps so all 16 MES-KV slots fill, merge, and evict!
    for s in 0..22 {
        let mut s_rng = Rng::new(5000 + s as u64);
        let q = s_rng.normal_buf(n_heads * 16, 1.0);
        let k = s_rng.normal_buf(n_heads * 16, 1.0);
        let v = s_rng.normal_buf(n_heads * 16, 1.0);
        let rl = s_rng.normal_buf(4, 1.0);
        let wr = s_rng.normal_buf(n_heads, 1.0);
        let _ = bank_rw.step_read_write(&q, &k, &v, &theta, &rl, &wr, &bw, false);
        let _ = bank_ref.step_read_write(&q, &k, &v, &theta, &rl, &wr, &bw, false);
    }

    // 2. O(1) 0-copy snapshot -> Write Hypothesis A across 3 clauses x 4 blocks x 3 loops (36 writes)
    let snap = bank_rw.snapshot();
    let dump_before_a = bank_rw.dump_host();

    for clause in 0..3 {
        for step_in_clause in 0..12 {
            let mut a_rng = Rng::new(0xAAAA_0000 + (clause * 12 + step_in_clause) as u64);
            let q = a_rng.normal_buf(n_heads * 16, 1.2);
            let k = a_rng.normal_buf(n_heads * 16, 1.2);
            let v = a_rng.normal_buf(n_heads * 16, 1.2);
            let rl = a_rng.normal_buf(4, 1.0);
            let wr = a_rng.normal_buf(n_heads, 1.0);
            let _ = bank_rw.step_read_write(&q, &k, &v, &theta, &rl, &wr, &bw, true);
        }
    }
    let (_, diff_after_a, _) = bank_rw.dump_host().bit_exact_diff(&dump_before_a);
    assert!(
        diff_after_a > 1e-2,
        "Hypothesis A must meaningfully mutate Shared Bank"
    );

    // 3. Sync-Free Undo Rewind & measure per-rewind GPU stream latency (after 4 warm launches)
    bank_rw.rewind_to(snap);
    for _ in 0..4 {
        ffi::revbank_rewind(
            &mut bank_rw.bk,
            &mut bank_rw.bv,
            &mut bank_rw.mass,
            &mut bank_rw.util,
            &mut bank_rw.pos,
            &mut bank_rw.act_count,
            &mut bank_rw.btpr,
            &bank_rw.undo_assign,
            &bank_rw.undo_k_old,
            &bank_rw.undo_v_old,
            &bank_rw.undo_mass_old,
            &bank_rw.undo_util_old,
            &bank_rw.undo_pos_old,
            &bank_rw.undo_btpr_old,
            36,
            0,
            n_heads,
        );
    }
    backend::sync();
    let t_rw = Instant::now();
    for _ in 0..32 {
        ffi::revbank_rewind(
            &mut bank_rw.bk,
            &mut bank_rw.bv,
            &mut bank_rw.mass,
            &mut bank_rw.util,
            &mut bank_rw.pos,
            &mut bank_rw.act_count,
            &mut bank_rw.btpr,
            &bank_rw.undo_assign,
            &bank_rw.undo_k_old,
            &bank_rw.undo_v_old,
            &bank_rw.undo_mass_old,
            &bank_rw.undo_util_old,
            &bank_rw.undo_pos_old,
            &bank_rw.undo_btpr_old,
            36,
            0,
            n_heads,
        );
    }
    backend::sync();
    let rewind_us = (t_rw.elapsed().as_secs_f64() * 1e6) / 32.0;

    // 4. Write Hypothesis B across 3 clauses (36 writes) into both rewound bank and clean reference bank
    for clause in 0..3 {
        for step_in_clause in 0..12 {
            let mut b_rng = Rng::new(0xBBBB_0000 + (clause * 12 + step_in_clause) as u64);
            let q = b_rng.normal_buf(n_heads * 16, 1.1);
            let k = b_rng.normal_buf(n_heads * 16, 1.1);
            let v = b_rng.normal_buf(n_heads * 16, 1.1);
            let rl = b_rng.normal_buf(4, 1.0);
            let wr = b_rng.normal_buf(n_heads, 1.0);
            let _ = bank_rw.step_read_write(&q, &k, &v, &theta, &rl, &wr, &bw, true);
            let _ = bank_ref.step_read_write(&q, &k, &v, &theta, &rl, &wr, &bw, false);
        }
    }

    let (max_xor, max_abs, int_mismatch) =
        bank_rw.dump_host().bit_exact_diff(&bank_ref.dump_host());
    let _ = &mut rng;
    assert_eq!(
        max_xor, 0,
        "Gate G2 bit-exact float mismatch: max_xor=0x{:08x}, max_abs={:.8e}",
        max_xor, max_abs
    );
    assert_eq!(int_mismatch, 0, "Gate G2 pos/act_count integer mismatch");

    println!(
        "  [GATE G2 PASS] 3-Clause Speculative Undo Rewind Bit-Exact | XOR=0x{:08x} (err={:.1e}) | Rewind={:.1} us",
        max_xor, max_abs, rewind_us
    );
}

/// Gate G3: Analytical CUDA Backpropagation vs Central Finite-Difference Gradcheck (`rel_err < 1e-4`)
/// on `SPEC_MICRO` for `Spin(4)` exponential map, `L_op + L_bal`, `SIGReg` Epps-Pulley 17-pt, and `S_ro = 2` Rollout.
fn verify_gate_g3_analytical_gradcheck() {
    backend::set_tf32(false);

    // --- Part A: Direct CUDA Kernel Central-Difference Gradcheck (`Spin(4)` + `Mixture L_op` + `SIGReg`) ---
    let n_rows = 8usize;
    let d3 = SPEC_MICRO.d3; // 64
    let b_q = d3 / 4; // 16
    let k_hyp = 4usize;
    let mut rng = Rng::new(20260303);

    let z_in = ffi::sphere2_norm_fwd(&rng.normal_buf(n_rows * d3, 1.0), n_rows * b_q);
    let e_tgt = ffi::sphere2_norm_fwd(&rng.normal_buf(n_rows * d3, 1.0), n_rows * b_q);
    let mut op_raw_v = rng.normal_buf(n_rows * k_hyp * b_q * 10, 0.45).to_vec();
    // Explicitly place block 0 in the C^inf Taylor regime (`||omega|| ~ 1e-5`) to gradcheck Taylor branch too!
    for c in 0..6 {
        op_raw_v[c] = 2e-5 * ((c as f32) - 2.5);
    }
    let op_raw = Buf::from_slice(&op_raw_v);
    let gamma = rng.normal_buf(k_hyp * b_q, 0.35);
    let mode_logits = rng.normal_buf(n_rows * k_hyp, 0.6);
    let u_sig = sample_unit_directions(SIGREG_NUM_DIRS, d3, 30303);

    // Analytical forward + backward on combined objective `J = L_op + 0.05 * L_bal + 0.5 * L_SIGReg(e_hat_0)`
    let e_hat = ffi::spin4_operator_fwd(&z_in, &op_raw, &gamma, n_rows, k_hyp, b_q);
    let (_lop, _lbal, pi_b, _resp_b, grads_opt) = ffi::mixture_loss_fwd_bwd(
        &e_hat,
        &e_tgt,
        &mode_logits,
        None,
        0.25,
        0.05,
        1.0,
        true,
        n_rows,
        k_hyp,
        d3,
    );
    let (de_hat_mix, dlogits_ana_buf) = grads_opt.unwrap();

    // Also include SIGReg gradient through prior-mixed fiber `z_mix`
    let head_tmp = super::operator_head::GaugeOperatorHead::new(d3, k_hyp, &mut rng);
    let (z_mix, sel_tp) = head_tmp.select_fiber_fwd(&e_hat, &pi_b, n_rows, false, 0.25, true);
    let mut dz_mix_sig = Buf::zeros(n_rows * d3);
    let _ = ffi::sigreg_ep17_fwd_bwd(
        &z_mix,
        &u_sig,
        None,
        0.5,
        Some(&mut dz_mix_sig),
        n_rows,
        d3,
        SIGREG_NUM_DIRS,
    );

    let mut de_hat_tot = de_hat_mix.to_vec();
    let mut dlogits_tot = dlogits_ana_buf.to_vec();
    head_tmp.select_fiber_bwd(
        &dz_mix_sig,
        &e_hat,
        None,
        &sel_tp.unwrap(),
        &mut de_hat_tot,
        &mut dlogits_tot,
        n_rows,
    );

    let mut dgamma_ana = Buf::zeros(k_hyp * b_q);
    let (dz_ana_buf, dop_ana_buf) = ffi::spin4_operator_bwd(
        &z_in,
        &op_raw,
        &gamma,
        &Buf::from_slice(&de_hat_tot),
        &mut dgamma_ana,
        n_rows,
        k_hyp,
        b_q,
    );

    let eval_sub_obj = |z_b: &Buf, op_b: &Buf, gam_b: &Buf, lg_b: &Buf| -> f64 {
        let eh = ffi::spin4_operator_fwd(z_b, op_b, gam_b, n_rows, k_hyp, b_q);
        let (lo, lb, pi, _, _) = ffi::mixture_loss_fwd_bwd(
            &eh, &e_tgt, lg_b, None, 0.25, 0.05, 1.0, false, n_rows, k_hyp, d3,
        );
        let (zm, _) = head_tmp.select_fiber_fwd(&eh, &pi, n_rows, false, 0.25, false);
        let ls =
            ffi::sigreg_ep17_fwd_bwd(&zm, &u_sig, None, 0.5, None, n_rows, d3, SIGREG_NUM_DIRS);
        lo + 0.05 * lb + 0.5 * ls
    };

    // Optimal 4th-order Richardson step for 24-bit FP32 activations: h ~ eps_mach^(1/5) ~ 2e-2
    let h = 2.0e-2f32;
    let richardson = |f_p1: f64, f_m1: f64, f_p2: f64, f_m2: f64| -> f64 {
        (8.0 * (f_p1 - f_m1) - (f_p2 - f_m2)) / (12.0 * (h as f64))
    };

    let mut max_rel_ker = 0.0f64;

    // Check op_raw (Taylor omega_L[0], finite-angle omega_L, omega_R, delta_v), gamma, z_in, mode_logits
    let op_ana = dop_ana_buf.to_vec();
    for &idx in &[0usize, 1, 13, 14, 17, 46, 128, 319] {
        let mut v = op_raw_v.clone();
        v[idx] = op_raw_v[idx] + h;
        let fp1 = eval_sub_obj(&z_in, &Buf::from_slice(&v), &gamma, &mode_logits);
        v[idx] = op_raw_v[idx] - h;
        let fm1 = eval_sub_obj(&z_in, &Buf::from_slice(&v), &gamma, &mode_logits);
        v[idx] = op_raw_v[idx] + 2.0 * h;
        let fp2 = eval_sub_obj(&z_in, &Buf::from_slice(&v), &gamma, &mode_logits);
        v[idx] = op_raw_v[idx] - 2.0 * h;
        let fm2 = eval_sub_obj(&z_in, &Buf::from_slice(&v), &gamma, &mode_logits);
        let num = richardson(fp1, fm1, fp2, fm2);
        let ana = op_ana[idx] as f64;
        let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-3);
        max_rel_ker = max_rel_ker.max(rel);
        assert!(
            rel < 1e-4,
            "Gate G3a op_raw[{}] gradcheck fail: num={:.7e} ana={:.7e} rel={:.3e}",
            idx,
            num,
            ana,
            rel
        );
    }

    let gam_orig = gamma.to_vec();
    let gam_ana = dgamma_ana.to_vec();
    for &idx in &[0usize, 5, 23, 61] {
        let mut v = gam_orig.clone();
        v[idx] = gam_orig[idx] + h;
        let fp1 = eval_sub_obj(&z_in, &op_raw, &Buf::from_slice(&v), &mode_logits);
        v[idx] = gam_orig[idx] - h;
        let fm1 = eval_sub_obj(&z_in, &op_raw, &Buf::from_slice(&v), &mode_logits);
        v[idx] = gam_orig[idx] + 2.0 * h;
        let fp2 = eval_sub_obj(&z_in, &op_raw, &Buf::from_slice(&v), &mode_logits);
        v[idx] = gam_orig[idx] - 2.0 * h;
        let fm2 = eval_sub_obj(&z_in, &op_raw, &Buf::from_slice(&v), &mode_logits);
        let num = richardson(fp1, fm1, fp2, fm2);
        let ana = gam_ana[idx] as f64;
        let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-3);
        max_rel_ker = max_rel_ker.max(rel);
        assert!(
            rel < 1e-4,
            "Gate G3a gamma[{}] gradcheck fail: num={:.7e} ana={:.7e} rel={:.3e}",
            idx,
            num,
            ana,
            rel
        );
    }

    let lg_orig = mode_logits.to_vec();
    for &idx in &[0usize, 3, 11, 29] {
        let mut v = lg_orig.clone();
        v[idx] = lg_orig[idx] + h;
        let fp1 = eval_sub_obj(&z_in, &op_raw, &gamma, &Buf::from_slice(&v));
        v[idx] = lg_orig[idx] - h;
        let fm1 = eval_sub_obj(&z_in, &op_raw, &gamma, &Buf::from_slice(&v));
        v[idx] = lg_orig[idx] + 2.0 * h;
        let fp2 = eval_sub_obj(&z_in, &op_raw, &gamma, &Buf::from_slice(&v));
        v[idx] = lg_orig[idx] - 2.0 * h;
        let fm2 = eval_sub_obj(&z_in, &op_raw, &gamma, &Buf::from_slice(&v));
        let num = richardson(fp1, fm1, fp2, fm2);
        let ana = dlogits_tot[idx] as f64;
        let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-3);
        max_rel_ker = max_rel_ker.max(rel);
        assert!(
            rel < 1e-4,
            "Gate G3a mode_logits[{}] gradcheck fail: num={:.7e} ana={:.7e} rel={:.3e}",
            idx,
            num,
            ana,
            rel
        );
    }

    let z_orig = z_in.to_vec();
    let z_ana = dz_ana_buf.to_vec();
    for &idx in &[0usize, 7, 33, 125] {
        let mut v = z_orig.clone();
        v[idx] = z_orig[idx] + h;
        let fp1 = eval_sub_obj(&Buf::from_slice(&v), &op_raw, &gamma, &mode_logits);
        v[idx] = z_orig[idx] - h;
        let fm1 = eval_sub_obj(&Buf::from_slice(&v), &op_raw, &gamma, &mode_logits);
        v[idx] = z_orig[idx] + 2.0 * h;
        let fp2 = eval_sub_obj(&Buf::from_slice(&v), &op_raw, &gamma, &mode_logits);
        v[idx] = z_orig[idx] - 2.0 * h;
        let fm2 = eval_sub_obj(&Buf::from_slice(&v), &op_raw, &gamma, &mode_logits);
        let num = richardson(fp1, fm1, fp2, fm2);
        let ana = z_ana[idx] as f64;
        let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-3);
        max_rel_ker = max_rel_ker.max(rel);
        assert!(
            rel < 1e-4,
            "Gate G3a z_in[{}] gradcheck fail: num={:.7e} ana={:.7e} rel={:.3e}",
            idx,
            num,
            ana,
            rel
        );
    }

    // Also verify pure-FP32 2-Step Closed-Loop Self-Rollout (`S_ro = 2`: Stage 0 -> Posterior Select -> Stage 1)
    // through `GaugeOperatorHead` + `L_op^(0) + L_op^(1) + 0.05 L_bal + SIGReg` at strict `< 1e-4` relative error!
    let mut ro_head = super::operator_head::GaugeOperatorHead::new(d3, k_hyp, &mut rng);
    ro_head.w_op.w = rng.normal_buf(ro_head.w_op.w.len(), 0.20);
    ro_head.gamma.w = rng.normal_buf(ro_head.gamma.w.len(), 0.25);
    let h_trk0 = rng.normal_buf(n_rows * d3, 0.8);
    let h_trk1 = rng.normal_buf(n_rows * d3, 0.8);
    let e_tgt1 = ffi::sphere2_norm_fwd(&rng.normal_buf(n_rows * d3, 1.0), n_rows * b_q);

    ro_head.w_op.g.zero_fill();
    ro_head.gamma.g.zero_fill();
    ro_head.w_pi.g.zero_fill();

    let (eh0, lg0, tp0) = ro_head.forward_operators(&z_in, &h_trk0, n_rows, true);
    let (_lo0, _lb0, _pi0, resp0, gr0) = ffi::mixture_loss_fwd_bwd(
        &eh0, &e_tgt, &lg0, None, 0.25, 0.05, 1.0, true, n_rows, k_hyp, d3,
    );
    let (z_feed1, post_tp0) = ro_head.select_fiber_fwd(&eh0, &resp0, n_rows, true, 0.25, true);
    let (eh1, lg1, tp1) = ro_head.forward_operators(&z_feed1, &h_trk1, n_rows, true);
    let (_lo1, _lb1, pi1, _resp1, gr1) = ffi::mixture_loss_fwd_bwd(
        &eh1, &e_tgt1, &lg1, None, 0.25, 0.0, 0.5, true, n_rows, k_hyp, d3,
    );
    let (z_pr1, pr_tp1) = ro_head.select_fiber_fwd(&eh1, &pi1, n_rows, false, 0.25, true);
    let mut dz_pr1 = Buf::zeros(n_rows * d3);
    let _ = ffi::sigreg_ep17_fwd_bwd(
        &z_pr1,
        &u_sig,
        None,
        0.2,
        Some(&mut dz_pr1),
        n_rows,
        d3,
        SIGREG_NUM_DIRS,
    );

    let (de1_l, dl1_l) = gr1.unwrap();
    let mut de1_v = de1_l.to_vec();
    let mut dl1_v = dl1_l.to_vec();
    ro_head.select_fiber_bwd(
        &dz_pr1,
        &eh1,
        None,
        &pr_tp1.unwrap(),
        &mut de1_v,
        &mut dl1_v,
        n_rows,
    );
    let (dz_feed1, _dh1) = ro_head.backward_operators(
        &Buf::from_slice(&de1_v),
        &Buf::from_slice(&dl1_v),
        &tp1.unwrap(),
    );

    let (de0_l, dl0_l) = gr0.unwrap();
    let mut de0_v = de0_l.to_vec();
    let mut dl0_v = dl0_l.to_vec();
    ro_head.select_fiber_bwd(
        &dz_feed1,
        &eh0,
        Some(&e_tgt),
        &post_tp0.unwrap(),
        &mut de0_v,
        &mut dl0_v,
        n_rows,
    );
    let (_dz0, _dh0) = ro_head.backward_operators(
        &Buf::from_slice(&de0_v),
        &Buf::from_slice(&dl0_v),
        &tp0.unwrap(),
    );

    let eval_ro2_fp32 = |hd: &super::operator_head::GaugeOperatorHead| -> f64 {
        let (e0, l0, _) = hd.forward_operators(&z_in, &h_trk0, n_rows, false);
        let (lo0, lb0, _, r0, _) = ffi::mixture_loss_fwd_bwd(
            &e0, &e_tgt, &l0, None, 0.25, 0.05, 1.0, false, n_rows, k_hyp, d3,
        );
        let (zf1, _) = hd.select_fiber_fwd(&e0, &r0, n_rows, true, 0.25, false);
        let (e1, l1, _) = hd.forward_operators(&zf1, &h_trk1, n_rows, false);
        let (lo1, _, p1, _, _) = ffi::mixture_loss_fwd_bwd(
            &e1, &e_tgt1, &l1, None, 0.25, 0.0, 0.5, false, n_rows, k_hyp, d3,
        );
        let (zp1, _) = hd.select_fiber_fwd(&e1, &p1, n_rows, false, 0.25, false);
        let ls =
            ffi::sigreg_ep17_fwd_bwd(&zp1, &u_sig, None, 0.2, None, n_rows, d3, SIGREG_NUM_DIRS);
        lo0 + 0.05 * lb0 + 0.5 * lo1 + 0.2 * ls
    };

    let w_op_orig = ro_head.w_op.w.to_vec();
    let w_op_ana = ro_head.w_op.g.to_vec();
    let ro_probes: Vec<usize> = (0..w_op_ana.len())
        .filter(|&i| w_op_ana[i].abs() >= 1.0e-2)
        .step_by(17)
        .take(6)
        .collect();
    assert!(
        !ro_probes.is_empty(),
        "Expected active S_ro=2 w_op gradients"
    );
    for &idx in &ro_probes {
        let mut v = w_op_orig.clone();
        v[idx] = w_op_orig[idx] + h;
        ro_head.w_op.w = Buf::from_slice(&v);
        let fp1 = eval_ro2_fp32(&ro_head);
        v[idx] = w_op_orig[idx] - h;
        ro_head.w_op.w = Buf::from_slice(&v);
        let fm1 = eval_ro2_fp32(&ro_head);
        v[idx] = w_op_orig[idx] + 2.0 * h;
        ro_head.w_op.w = Buf::from_slice(&v);
        let fp2 = eval_ro2_fp32(&ro_head);
        v[idx] = w_op_orig[idx] - 2.0 * h;
        ro_head.w_op.w = Buf::from_slice(&v);
        let fm2 = eval_ro2_fp32(&ro_head);
        ro_head.w_op.w = Buf::from_slice(&w_op_orig);
        let num = richardson(fp1, fm1, fp2, fm2);
        let ana = w_op_ana[idx] as f64;
        let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-3);
        max_rel_ker = max_rel_ker.max(rel);
        assert!(
            rel < 1e-4,
            "Gate G3a FP32 S_ro=2 Rollout w_op[{}] gradcheck fail: num={:.7e} ana={:.7e} rel={:.3e}",
            idx,
            num,
            ana,
            rel
        );
    }

    // --- Part B: End-to-End `SPEC_MICRO` 3-Tier GOPA v0.2 (including BF16 Flash-SDPA Trunk,
    //     Trunk-Decoupled `LatentRolloutPredictor` `S_ro = 2`, and `W_ver` Verifier) ---
    let mut hp = GopaHyperParams::default();
    hp.rollout_steps = 2; // Gate G3 spec: S_ro = 2 Trunk-decoupled self-rollout!
    hp.t_warm = 100;
    hp.lambda_max = 1.0;
    hp.lambda_sig = 0.20;
    hp.lambda_ver = 0.50;
    hp.p_drop_word = 0.0;
    hp.p_pred_max = 0.0;
    hp.st_1hot_commitment = false; // smooth mode_mix surrogate for finite-diff check; ST 1-Hot verified in Gate G5
    let mut model = GopaModel::new(SPEC_MICRO, hp, 20260333);
    model.tier3.op_head.w_op.w = rng.normal_buf(model.tier3.op_head.w_op.w.len(), 0.15);
    model.tier3.op_head.gamma.w = rng.normal_buf(model.tier3.op_head.gamma.w.len(), 0.25);

    let seq1: &[u8] = b"fn gopa_step(x: i32) -> i32 {\n    let y = x + 3;\n    return y;\n}\n";
    let seq2: &[u8] = b"GOPA\xe3\x81\xae2\xe6\xae\xb5\xe8\x87\xaa\xe5\xb7\xb1\xe3\x83\xad\xe3\x83\xbc\xe3\x83\xab\xe3\x82\xa2\xe3\x82\xa6\xe3\x83\x88\xe9\x80\x86\xe4\xbc\x9d\xe6\x92\xad\xe6\xa4\x9c\xe8\xa8\xbc\xe3\x80\x82\n";
    let batch = [seq1, seq2];
    let gc_step = 100usize; // lambda_op = 1.0 active!
    let gc_seed = 987654321u64;

    // Capture detached target sg(e_M) at the unperturbed parameter point so finite differences
    // respect the stop-gradient operator sg(e_M) in L_op!
    let e_sg_frozen = {
        let tb0 = TreeBatch::from_sequences(&batch);
        let tdev0 = super::super::galois_02::ffi::TreeBatchDev::upload(&tb0);
        let (c0, _) = model.tier1.forward_left(&tb0, &tdev0, false);
        let (w0, _) = model.tier2.forward_left(&c0, &tb0, &tdev0, false);
        let (e0, _) = model.tier3.encoder.forward(&w0, &tb0, &tdev0, false);
        e0
    };

    model.zero_grad();
    let base_st = model.run_batch_ex(
        &batch,
        gc_step,
        2,
        gc_seed,
        true,
        false,
        false,
        Some(&e_sg_frozen),
    );
    assert!(base_st.total_loss.is_finite());

    let ana_grads: Vec<Vec<f32>> = model
        .collect_params()
        .iter()
        .map(|p| p.g.to_vec())
        .collect();

    // Locate GOPA v0.2 Tier-3 parameter indices (`encoder`, `ro_pred.w_z`, `op_head.{w_op, gamma, w_pi, w_ver}`, `w_to_t2*`)
    let n_p = ana_grads.len();
    let t12_end = {
        let mut v = Vec::new();
        model.tier1.collect_params(&mut v);
        model.tier2.collect_params(&mut v);
        v.len()
    };
    let idx_w_cl = t12_end + 2;
    let idx_ro_wz = n_p - 11;
    let idx_w_op = n_p - 7;
    let idx_gamma = n_p - 6;
    let idx_w_pi = n_p - 5;
    let idx_w_ver = n_p - 4;
    let idx_w_to_t2 = n_p - 3;
    let idx_w_to_t2_slots = n_p - 2;
    let idx_w_to_t1_direct = n_p - 1;

    // Pick representative well-conditioned entries (0.015 <= |g| <= 0.80) and h_e2e = 1.0e-3 (matching Galois-02 Gate 3
    // so perturbations stay inside smooth local neighborhoods without crossing Top-1 MoE expert boundaries)
    let h_e2e = 1.0e-3f32;
    let central_e2e = |f_p1: f64, f_m1: f64| -> f64 { (f_p1 - f_m1) / (2.0 * (h_e2e as f64)) };

    let mut max_rel_e2e = 0.0f64;
    for (p_name, p_idx) in [
        ("Encoder.w_cl", idx_w_cl),
        ("RoPred.w_z", idx_ro_wz),
        ("OpHead.w_op", idx_w_op),
        ("OpHead.gamma", idx_gamma),
        ("OpHead.w_pi", idx_w_pi),
        ("OpHead.w_ver", idx_w_ver),
        ("Trunk.w_to_t2", idx_w_to_t2),
        ("Trunk.w_to_t2_slots", idx_w_to_t2_slots),
        ("Trunk.w_to_t1_direct", idx_w_to_t1_direct),
    ] {
        let orig_w = model.collect_params()[p_idx].w.to_vec();
        let g_vec = &ana_grads[p_idx];
        let mut order: Vec<usize> = (0..g_vec.len())
            .filter(|&i| g_vec[i].abs() >= 0.015 && g_vec[i].abs() <= 0.80)
            .collect();
        if order.is_empty() {
            order = (0..g_vec.len()).collect();
            order.sort_by(|&a, &b| {
                g_vec[b]
                    .abs()
                    .partial_cmp(&g_vec[a].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        for &ei in order.iter().take(2) {
            let mut wp = orig_w.clone();
            wp[ei] = orig_w[ei] + h_e2e;
            model.collect_params_mut()[p_idx].w = Buf::from_slice(&wp);
            let fp1 = model
                .run_batch_ex(
                    &batch,
                    gc_step,
                    2,
                    gc_seed,
                    false,
                    false,
                    false,
                    Some(&e_sg_frozen),
                )
                .total_loss;

            wp[ei] = orig_w[ei] - h_e2e;
            model.collect_params_mut()[p_idx].w = Buf::from_slice(&wp);
            let fm1 = model
                .run_batch_ex(
                    &batch,
                    gc_step,
                    2,
                    gc_seed,
                    false,
                    false,
                    false,
                    Some(&e_sg_frozen),
                )
                .total_loss;

            model.collect_params_mut()[p_idx].w = Buf::from_slice(&orig_w);

            let num = central_e2e(fp1, fm1);
            let ana = g_vec[ei] as f64;
            let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-3);
            max_rel_e2e = max_rel_e2e.max(rel);
            // Note: Full 3-tier Trunk traverses BF16 Flash-SDPA (`7-bit` mantissa, `1 ULP = 7.81e-3`),
            // so `< 2.0e-2` (matching Galois-02's BF16-SDPA threshold) verifies exact E2E wiring
            // while Gate G3a verifies pure-FP32 Spin(4) + L_op + SIGReg + S_ro=2 Rollout to `< 1e-4`!
            assert!(
                rel < 2.0e-2,
                "Gate G3b E2E S_ro=2 (BF16-SDPA) {}[{}] gradcheck fail: num={:.7e} ana={:.7e} rel={:.3e}",
                p_name,
                ei,
                num,
                ana,
                rel
            );
        }
    }

    println!(
        "  [GATE G3 PASS] Analytical CUDA Backprop vs Central Diff | FP32(Spin4+L_op+SIGReg+S_ro=2) max_rel={:.3e} (< 1e-4) | Full-3Tier(BF16-SDPA) max_rel={:.3e}",
        max_rel_ker, max_rel_e2e
    );
}

/// Gate G4: Latent Orbit Shuffle & Zeroing Causal Audit (`>= 80%` drop on multi-clause non-commutative
/// state mutation + cyclic operator transition where `m' <= M - 2` Delayed `U-MES-KV` holds only stale/distractor
/// clauses and Clause `M - 1 -> M` transition flows strictly through Tier-3 `Spin(4)` orbit `\hat{z}_M`).
fn verify_gate_g4_latent_orbit_shuffle_audit() {
    backend::set_tf32(true);
    let mut sp_g4 = SPEC_MICRO;
    sp_g4.d1 = 64;
    sp_g4.h1 = 2;
    sp_g4.ffn1 = 128;
    sp_g4.d2 = 64;
    sp_g4.h2 = 2;
    sp_g4.ffn2_left = 128;
    sp_g4.ffn2_right = 128;
    sp_g4.swa_t1 = 2; // Tier-1 Left/Right win=2 -> 0.0 bits char leak across `go\nto z`!
    sp_g4.swa_t2 = 1; // Tier-2 Right win=1 (`win_left=2` + `w_prev` -> 0.0 bits word leak at Word 7)!

    let mut hp = GopaHyperParams::default();
    hp.rollout_steps = 1;
    hp.t_warm = 60;
    hp.lambda_max = 0.25;
    hp.lambda_sig = 0.02;
    hp.p_drop_word = 0.0;
    hp.p_pred_max = 0.0;
    let mut model = GopaModel::new(sp_g4, hp, 20260404);

    // 5-Macro Zero-Leakage Cartesian State Overwrite + Operator Permutation (`3 x 12 = 36` episodes):
    //   - Macro 0 (`M = 0`, 2 words): `x0 <v0>\n`      (initial binding `x = v0`, visible to U-MES-KV `m' <= 1`)
    //   - Macro 1 (`M = 1`, 2 words): `y0 <v1>\n`      (distractor binding `y = v1`, visible to U-MES-KV `m' <= 1`)
    //   - Macro 2 (`M = 2`, 2 words): `<v2> go\n`      (operator `<v2> in 'a'..='l'` at Word 4 + 2-char separator
    //                                                   Word 5 `go\n`; UNCOMMITTED in U-MES-KV `m' <= 1` at Macro 3!)
    //   - Macro 3 (`M = 3`, 2 words): `to z<T(v2)>\n`  (evaluated at `<T(v2)>` on causal 4-macro prefix `[0..m3_end]`,
    //                                                   strictly outside Tier-1/2 local SWA + `w_prev` + `U-MES-KV`!)
    //   - Macro 4 (`M = 4`, 2 words): `ok w<T(v2)>\n`  (downstream continuation during training so `e_true[3]` is
    //                                                   actively supervised via `x_shifted[4] = e_true[3]`, aligning
    //                                                   `L_op` `||\hat{e}_3^{(k)} - sg(e_true[3])||^2` with `T(v2)`!)
    const N_ACT: usize = 12;
    let perm12: [usize; N_ACT] = [5, 9, 1, 11, 3, 8, 0, 10, 4, 7, 2, 6];
    let mut episodes: Vec<(Vec<u8>, usize, usize, u8)> = Vec::with_capacity(3 * N_ACT);
    for ctx in 0..3usize {
        let s_v0 = b'A' + (ctx as u8);
        let s_v1 = b'D' + (ctx as u8);
        for v2 in 0..N_ACT {
            let out_state = perm12[v2];
            let s_v2 = b'a' + (v2 as u8);
            let s_out = b'A' + (out_state as u8);

            let mut b = Vec::with_capacity(30);
            b.extend_from_slice(b"x0 ");
            b.push(s_v0);
            b.push(b'\n');
            b.extend_from_slice(b"y0 ");
            b.push(s_v1);
            b.push(b'\n');
            b.push(s_v2);
            b.extend_from_slice(b" go\n");
            b.extend_from_slice(b"to z");
            let ans_off = b.len();
            b.push(s_out);
            b.push(b'\n');
            let m3_end = b.len();
            b.extend_from_slice(b"ok w");
            b.push(s_out);
            b.push(b'\n');
            episodes.push((b, m3_end, ans_off, s_out));
        }
    }

    for (ep_i, (b_ep, m3_end, _, _)) in episodes.iter().enumerate() {
        let tb_full = TreeBatch::from_sequences(&[b_ep.as_slice()]);
        assert_eq!(
            tb_full.word_to_macro,
            vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
            "Gate G4 ep {} full sequence must segment into 5 exact 2-word macros",
            ep_i
        );
        let tb_eval = TreeBatch::from_sequences(&[&b_ep[..*m3_end]]);
        assert_eq!(
            tb_eval.word_to_macro,
            vec![0, 0, 1, 1, 2, 2, 3, 3],
            "Gate G4 ep {} eval prefix must segment into 4 exact 2-word macros",
            ep_i
        );
    }

    let eval_g4 =
        |m: &GopaModel, eps: &[(Vec<u8>, usize, usize, u8)], iv: OrbitIntervention| -> f64 {
            let mut hits = 0usize;
            for (idx, (bytes, m3_end, ans_off, ans_sym)) in eps.iter().enumerate() {
                let cur_iv = match iv {
                    OrbitIntervention::ShuffleAcrossMacros(s) => {
                        OrbitIntervention::ShuffleAcrossMacros(s.wrapping_add(idx as u64 * 313))
                    }
                    other => other,
                };
                let (lp, _, _, _) = m.forward_audit_single(&bytes[..*m3_end], 2, cur_iv);
                let row = &lp[(*ans_off) * 256..(*ans_off + 1) * 256];
                let mut best_sym = b'A';
                let mut best_v = f32::NEG_INFINITY;
                for sym in b'A'..=(b'A' + (N_ACT as u8) - 1) {
                    if row[sym as usize] > best_v {
                        best_v = row[sym as usize];
                        best_sym = sym;
                    }
                }
                if best_sym == *ans_sym {
                    hits += 1;
                }
            }
            (hits as f64) / (eps.len() as f64)
        };

    let all_refs: Vec<&[u8]> = episodes.iter().map(|e| e.0.as_slice()).collect();
    let mut intact = 0.0f64;

    for step in 1..=450 {
        model.zero_grad();
        let _ = model.run_batch(&all_refs, step, 2, 88800 + step as u64, true, false, false);
        let lr = if step <= 15 {
            4.0e-3 * ((step as f32) / 15.0)
        } else if step <= 320 {
            4.0e-3
        } else {
            2.0e-3
        };
        let _ = step_gopa_rc_muon_adamw(&mut model, step, lr, 0.01, 1.0);

        if step >= 80 && step % 20 == 0 {
            intact = eval_g4(&model, &episodes, OrbitIntervention::None);
            if intact >= 0.98 {
                break;
            }
        }
    }
    if intact < 0.98 {
        intact = eval_g4(&model, &episodes, OrbitIntervention::None);
    }

    let shuf = eval_g4(
        &model,
        &episodes,
        OrbitIntervention::ShuffleAcrossMacros(20261218),
    );
    let zeroed = eval_g4(&model, &episodes, OrbitIntervention::ZeroOrbit);

    assert!(
        intact >= 0.90,
        "Gate G4 expected multi-clause operator state accuracy >= 90% (chance=6.25%), got {:.1}%",
        intact * 100.0
    );
    let rel_drop_shuf = (intact - shuf) / intact.max(1e-6);
    let rel_drop_zero = (intact - zeroed) / intact.max(1e-6);
    assert!(
        rel_drop_shuf >= 0.80 && rel_drop_zero >= 0.80,
        "Gate G4 shortcut detected: intact={:.1}%, shuffled={:.1}% (drop={:.1}%), zeroed={:.1}% (drop={:.1}%)",
        intact * 100.0,
        shuf * 100.0,
        rel_drop_shuf * 100.0,
        zeroed * 100.0,
        rel_drop_zero * 100.0,
    );

    println!(
        "  [GATE G4 PASS] Latent Orbit Causal Audit (Multi-Clause State Overwrite + Operator) | Intact={:.1}% -> Shuffled={:.1}% (-{:.1}%) / Zero={:.1}% (-{:.1}%)",
        intact * 100.0,
        shuf * 100.0,
        rel_drop_shuf * 100.0,
        zeroed * 100.0,
        rel_drop_zero * 100.0
    );
}

/// Gate G5: GOPA v0.2 Discrete Straight-Through 1-Hot Mode Commitment (`err == 0.0` on `(S^3_2)^B`,
/// zero centroid shrinkage) & Contrastive Transition-Consistency Verifier `W_ver` Pure-FP32 Gradcheck
/// (`rel_err < 1e-4`) + Positive-vs-Negative Transition Energy Discrimination.
fn verify_gate_g5_v02_st1hot_and_verifier_audit() {
    backend::set_tf32(false);
    let d3 = SPEC_MICRO.d3; // 64
    let b_q = d3 / 4; // 16
    let k_hyp = 4usize;
    let n_rows = 8usize;
    let mut rng = Rng::new(20260505);

    // 1. Exact Multi-Mode (K=4) vs Vanilla/Unimodal (K=1) Unique Parameter Delta Check
    let m_k4 = GopaModel::new(SPEC_MICRO, GopaHyperParams::default(), 42);
    let m_k1 = GopaModel::new(SPEC_MICRO, GopaHyperParams::c0_vanilla(), 42);
    let expected_k4_over_k1 = 3 * (10 * b_q * d3) + 3 * b_q + 3 * d3;
    assert_eq!(
        m_k4.exact_unique_params() - m_k1.exact_unique_params(),
        expected_k4_over_k1,
        "Gate G5 K=4 vs K=1 parameter delta mismatch"
    );

    // 2. Discrete ST 1-Hot Mode Commitment on `(S^3_2)^B`: zero centroid blur vs soft `u_mix` shrinkage!
    let mut head = super::operator_head::GaugeOperatorHead::new(d3, k_hyp, &mut rng);
    let e0 = ffi::sphere2_norm_fwd(&rng.normal_buf(n_rows * d3, 1.0), n_rows * b_q).to_vec();
    let e2 = ffi::sphere2_norm_fwd(&rng.normal_buf(n_rows * d3, 1.0), n_rows * b_q).to_vec();
    let mut e_hat_v = vec![0.0f32; n_rows * k_hyp * d3];
    let mut pi_v = vec![0.0f32; n_rows * k_hyp];
    for n in 0..n_rows {
        // Place antipodal modes (e0, -0.95*e0, e2, -0.95*e2) normalized on (S^3_2)^B so soft mixing collapses norm!
        for d in 0..d3 {
            e_hat_v[(n * k_hyp) * d3 + d] = e0[n * d3 + d];
            e_hat_v[(n * k_hyp + 1) * d3 + d] = -e0[n * d3 + d];
            e_hat_v[(n * k_hyp + 2) * d3 + d] = e2[n * d3 + d];
            e_hat_v[(n * k_hyp + 3) * d3 + d] = -e2[n * d3 + d];
        }
        let win_k = n % k_hyp;
        for k in 0..k_hyp {
            pi_v[n * k_hyp + k] = if k == win_k { 0.34 } else { 0.22 };
        }
    }
    let e_hat_buf = Buf::from_slice(&e_hat_v);
    let pi_buf = Buf::from_slice(&pi_v);

    let soft_mix = ffi::mode_mix_fwd(&e_hat_buf, &pi_buf, n_rows, k_hyp, d3).to_vec();
    let (z_hard_buf, st_tp) =
        head.select_fiber_fwd_ex(&e_hat_buf, &pi_buf, n_rows, false, 0.25, true, true);
    let z_hard = z_hard_buf.to_vec();

    let mut max_st_err = 0.0f32;
    let mut max_blk_norm_err = 0.0f32;
    let mut mean_soft_blk_norm = 0.0f32;
    for n in 0..n_rows {
        let win_k = n % k_hyp;
        for d in 0..d3 {
            let err = (z_hard[n * d3 + d] - e_hat_v[(n * k_hyp + win_k) * d3 + d]).abs();
            max_st_err = max_st_err.max(err);
        }
        for b in 0..b_q {
            let off = (n * b_q + b) * 4;
            let hard_r = (z_hard[off].powi(2)
                + z_hard[off + 1].powi(2)
                + z_hard[off + 2].powi(2)
                + z_hard[off + 3].powi(2))
            .sqrt();
            let soft_r = (soft_mix[off].powi(2)
                + soft_mix[off + 1].powi(2)
                + soft_mix[off + 2].powi(2)
                + soft_mix[off + 3].powi(2))
            .sqrt();
            max_blk_norm_err = max_blk_norm_err.max((hard_r - 2.0).abs());
            mean_soft_blk_norm += soft_r / ((n_rows * b_q) as f32);
        }
    }
    assert_eq!(
        max_st_err, 0.0,
        "Gate G5 ST 1-Hot must select exact argmax mode fiber (got {:.3e})",
        max_st_err
    );
    assert!(
        max_blk_norm_err < 1e-6 && mean_soft_blk_norm < 0.50,
        "Gate G5 ST 1-Hot norm preservation failed: hard_err={:.3e}, soft_norm={:.3}",
        max_blk_norm_err,
        mean_soft_blk_norm
    );

    let dz_sel = rng.normal_buf(n_rows * d3, 0.5);
    let mut de_st = Buf::zeros(n_rows * k_hyp * d3);
    let mut dl_st = Buf::zeros(n_rows * k_hyp);
    head.select_fiber_bwd_gpu(
        &dz_sel,
        &e_hat_buf,
        None,
        &st_tp.unwrap(),
        &mut de_st,
        &mut dl_st,
        n_rows,
    );
    let dl_norm: f32 = dl_st.to_vec().iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(
        dl_norm > 1e-3 && dl_norm.is_finite(),
        "Gate G5 ST 1-Hot router gradient must be active & finite (got {:.3e})",
        dl_norm
    );

    // 3. Pure-FP32 4th-Order Richardson Gradcheck (`< 1e-4`) on `verifier_loss_fwd_bwd` (`dh_trk` & `w_ver.g`)
    let h_trk = rng.normal_buf(n_rows * d3, 0.9);
    let e_tgt = ffi::sphere2_norm_fwd(&rng.normal_buf(n_rows * d3, 1.0), n_rows * b_q);
    let vmask = Buf::from_slice(&[0.0f32, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    let tau_ver = 0.20f32;
    let ver_scale = 0.75f32;

    head.w_ver.g.zero_fill();
    let (_lv_base, dh_ver_opt) = head.verifier_loss_fwd_bwd(
        &h_trk,
        &e_tgt,
        Some(&vmask),
        tau_ver,
        ver_scale,
        true,
        true,
        n_rows,
    );
    let dh_ver_ana = dh_ver_opt.unwrap().to_vec();
    let dw_ver_ana = head.w_ver.g.to_vec();

    let h = 2.0e-2f32;
    let richardson = |f_p1: f64, f_m1: f64, f_p2: f64, f_m2: f64| -> f64 {
        (8.0 * (f_p1 - f_m1) - (f_p2 - f_m2)) / (12.0 * (h as f64))
    };
    let mut max_rel_ver = 0.0f64;

    let h_orig = h_trk.to_vec();
    let mut h_probes: Vec<usize> = vec![0usize]; // row 0 has vmask=0 -> verifies exact 0.0 masked grad
    h_probes.extend(
        (d3..dh_ver_ana.len())
            .filter(|&i| dh_ver_ana[i].abs() >= 6.0e-3)
            .step_by(13)
            .take(5),
    );
    if h_probes.len() < 3 {
        let mut by_mag: Vec<usize> = (d3..dh_ver_ana.len()).collect();
        by_mag.sort_by(|&a, &b| {
            dh_ver_ana[b]
                .abs()
                .partial_cmp(&dh_ver_ana[a].abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        h_probes.extend(by_mag.into_iter().take(4));
    }
    for &idx in &h_probes {
        let mut v = h_orig.clone();
        v[idx] = h_orig[idx] + h;
        let fp1 =
            head.verifier_loss_fwd_bwd(
                &Buf::from_slice(&v),
                &e_tgt,
                Some(&vmask),
                tau_ver,
                ver_scale,
                false,
                true,
                n_rows,
            )
            .0 * (ver_scale as f64);
        v[idx] = h_orig[idx] - h;
        let fm1 =
            head.verifier_loss_fwd_bwd(
                &Buf::from_slice(&v),
                &e_tgt,
                Some(&vmask),
                tau_ver,
                ver_scale,
                false,
                true,
                n_rows,
            )
            .0 * (ver_scale as f64);
        v[idx] = h_orig[idx] + 2.0 * h;
        let fp2 =
            head.verifier_loss_fwd_bwd(
                &Buf::from_slice(&v),
                &e_tgt,
                Some(&vmask),
                tau_ver,
                ver_scale,
                false,
                true,
                n_rows,
            )
            .0 * (ver_scale as f64);
        v[idx] = h_orig[idx] - 2.0 * h;
        let fm2 =
            head.verifier_loss_fwd_bwd(
                &Buf::from_slice(&v),
                &e_tgt,
                Some(&vmask),
                tau_ver,
                ver_scale,
                false,
                true,
                n_rows,
            )
            .0 * (ver_scale as f64);
        let num = richardson(fp1, fm1, fp2, fm2);
        let ana = dh_ver_ana[idx] as f64;
        let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-3);
        max_rel_ver = max_rel_ver.max(rel);
        assert!(
            rel < 1e-4,
            "Gate G5 dh_trk[{}] verifier gradcheck fail: num={:.7e} ana={:.7e} rel={:.3e}",
            idx,
            num,
            ana,
            rel
        );
    }

    let wv_orig = head.w_ver.w.to_vec();
    let wv_probes: Vec<usize> = (0..dw_ver_ana.len())
        .filter(|&i| dw_ver_ana[i].abs() >= 1.0e-2)
        .step_by(19)
        .take(6)
        .collect();
    assert!(!wv_probes.is_empty(), "Expected active w_ver gradients");
    for &idx in &wv_probes {
        let mut v = wv_orig.clone();
        v[idx] = wv_orig[idx] + h;
        head.w_ver.w = Buf::from_slice(&v);
        let fp1 =
            head.verifier_loss_fwd_bwd(
                &h_trk,
                &e_tgt,
                Some(&vmask),
                tau_ver,
                ver_scale,
                false,
                true,
                n_rows,
            )
            .0 * (ver_scale as f64);
        v[idx] = wv_orig[idx] - h;
        head.w_ver.w = Buf::from_slice(&v);
        let fm1 =
            head.verifier_loss_fwd_bwd(
                &h_trk,
                &e_tgt,
                Some(&vmask),
                tau_ver,
                ver_scale,
                false,
                true,
                n_rows,
            )
            .0 * (ver_scale as f64);
        v[idx] = wv_orig[idx] + 2.0 * h;
        head.w_ver.w = Buf::from_slice(&v);
        let fp2 =
            head.verifier_loss_fwd_bwd(
                &h_trk,
                &e_tgt,
                Some(&vmask),
                tau_ver,
                ver_scale,
                false,
                true,
                n_rows,
            )
            .0 * (ver_scale as f64);
        v[idx] = wv_orig[idx] - 2.0 * h;
        head.w_ver.w = Buf::from_slice(&v);
        let fm2 =
            head.verifier_loss_fwd_bwd(
                &h_trk,
                &e_tgt,
                Some(&vmask),
                tau_ver,
                ver_scale,
                false,
                true,
                n_rows,
            )
            .0 * (ver_scale as f64);
        head.w_ver.w = Buf::from_slice(&wv_orig);

        let num = richardson(fp1, fm1, fp2, fm2);
        let ana = dw_ver_ana[idx] as f64;
        let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-3);
        max_rel_ver = max_rel_ver.max(rel);
        assert!(
            rel < 1e-4,
            "Gate G5 w_ver[{}] gradcheck fail: num={:.7e} ana={:.7e} rel={:.3e}",
            idx,
            num,
            ana,
            rel
        );
    }

    // 4. Verifier Transition-Consistency Energy `E_cons` Discrimination Audit
    let n_disc = 16usize;
    let h_disc = rng.normal_buf(n_disc * d3, 1.0);
    let e_disc = ffi::sphere2_norm_fwd(&rng.normal_buf(n_disc * d3, 1.0), n_disc * b_q);
    for _st in 0..80 {
        head.w_ver.g.zero_fill();
        let _ = head.verifier_loss_fwd_bwd(&h_disc, &e_disc, None, 0.15, 1.0, true, false, n_disc);
        head.w_ver.w = backend::axpy(&head.w_ver.w, &head.w_ver.g, -1.50);
    }
    let hd_v = h_disc.to_vec();
    let ed_v = e_disc.to_vec();
    let mut pos_e_sum = 0.0f32;
    let mut neg_e_sum = 0.0f32;
    for m in 0..n_disc {
        let h_m = Buf::from_slice(&hd_v[m * d3..(m + 1) * d3]);
        let mut cands4 = Vec::with_capacity(4 * d3);
        cands4.extend_from_slice(&ed_v[m * d3..(m + 1) * d3]);
        for k in 1..4 {
            let neg_idx = (m + 3 * k) % n_disc;
            cands4.extend_from_slice(&ed_v[neg_idx * d3..(neg_idx + 1) * d3]);
        }
        let ec = head.verifier_branch_energies(&h_m, &cands4);
        pos_e_sum += ec[0] / (n_disc as f32);
        neg_e_sum += (ec[1] + ec[2] + ec[3]) / (3.0 * (n_disc as f32));
    }
    assert!(
        pos_e_sum < 0.30 && neg_e_sum > 0.80 && (neg_e_sum - pos_e_sum) > 0.55,
        "Gate G5 Verifier E_cons discrimination too weak: pos={:.3}, neg={:.3}",
        pos_e_sum,
        neg_e_sum
    );

    println!(
        "  [GATE G5 PASS] Discrete ST 1-Hot (err={:.1e}, ||z_b||=2.0 vs soft {:.2}) & Contrastive Verifier (FP32 max_rel={:.3e} < 1e-4 | E_cons pos={:.3} vs neg={:.3})",
        max_st_err, mean_soft_blk_norm, max_rel_ver, pos_e_sum, neg_e_sum
    );
}
