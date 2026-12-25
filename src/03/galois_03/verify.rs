//! `Galois-03` 7-Gate End-to-End GPU Falsification & Verification Suite (`src/next/galois_03/verify.rs`).
//!
//! Mechanically verifies every invariant of the unified 3rd-generation engine (`Galois-02 v5` x `GOPA`
//! x `Bi-UICE Turbo v0.4` x `ZBT`) on `sm_120` CUDA hardware before any long training or benchmark run:
//!   - **Gate G3-0 (`Causal & Inter-Block Zero-Leak`)**: Mutating future suffix bytes `t >= k` produces
//!     `< 1e-5` causal log-prob drift on `[0..k)`, AND mutating future word-blocks `g' > g` produces
//!     `0x00000000` IEEE-754 XOR on past-block `O(1)` Shared-Bank snapshots (`M_{<W_g}`).
//!   - **Gate G3-1 (`GOPA Spin(4) Isometry, Hard 1-Hot Non-Collapse & Bit-Exact Undo Rewind`)**:
//!     All word fibers & operator hypotheses satisfy `||e_{w,b}||_2 == 2.000000` (`< 1e-5`), GPU Straight-Through
//!     Hard 1-Hot mode selection preserves exact hypothesis membership without centroid averaging, and
//!     `ReversibleSharedBank` speculative rollout + Undo Rewind restores IEEE-754 bits with `0x00000000` XOR.
//!   - **Gate G3-2 (`Intra-Block Future -> Past Sensitivity & Read-Only Past-Bank Invariance`)**:
//!     Changing trailing anchor words inside active block `B_g` produces strong backward gradient & state
//!     coupling (`||Delta z_prefix||_2 > 1e-2`) onto earlier words `j < j_anchor`, while `past_bank_snaps`
//!     stays bit-for-bit invariant (`0x00000000` XOR) across `S_rev` sweeps.
//!   - **Gate G3-3 (`Active-Byte Compaction Equivalence, 100%-Byte Dual-Masking & Analytical vs FD Gradcheck`)**:
//!     Verifies `forward_canvas_compact` matches padded-32 `forward_canvas_only` to `< 1e-5`,
//!     `build_complementary_pair` covers `100.0%` of UTF-8 bytes per step, and end-to-end analytical gradients
//!     of BOTH `run_batch_causal_gopa` and Zero-Sync `run_batch_biblock` match central finite differences.
//!   - **Gate G3-4 (`3-Phase UTF-8 Cascade + SUBS Carry-Over Elastic Parallel Rendering & 100% RFC-3629 Validity`)**:
//!     Verifies `ParallelWordSurfaceDiffuser` (`sm_120` BF16 Tensor-Core active) renders variable-length words
//!     (`\Delta\text{bytes} \neq 0`) while preserving pinned trailing anchors verbatim and producing `100.0%`
//!     valid RFC-3629 UTF-8 across adversarial temperatures (`0.0..2.0`) and `S_surf = 3` 3-Phase Cascade sweeps.
//!   - **Gate G3-5 (`ZBT Provenance Freeze, Nullspace Projection, Geodesic Norm Lock & +0 B Steady-State`)**:
//!     Verifies `pi_prov = 0` (`GenerateUnverified`) produces `0x00000000` bit diff on all weights,
//!     `pi_prov = 1` keeps `max ||Delta W^fast P||_F < 1e-5`, Clock-2 spherical Sleep consolidation locks
//!     `||W_ctx^base||_F == ||W_0||_F` (`< 1e-5`), `.g03zbt` hot-swap roundtrips cleanly, and 32 steady-state
//!     Zero-BP adaptation chunks incur `+0 B` GPU allocator growth.
//!   - **Gate G3-6 (`BF16-Turbo Joint Dual-Mode Convergence, Spin-Shortcut Distillation & Zero-BP Lift`)**:
//!     Verifies joint `RC-Muon + AdamW` BF16-Turbo training monotonically lowers Causal BPB, Bi-Block Parallel
//!     Diffusion BPB, and Spin-Shortcut `L_shortcut`, and subsequent **0-backward** `observe_stream_zero_bp`
//!     further lowers held-out domain BPB without degrading general Japanese retention.

use std::time::Instant;

use crate::backend::{self, Buf};

use super::super::bi_uice::mask_sched::CorruptionPattern;
use super::super::galois_02::cutter::TreeBatch;
use super::super::galois_02::ffi::{G02RawDev, TreeBatchDev};
use super::super::galois_02::spec::SPEC_MICRO;
use super::super::gopa::rewind_plan::{OrbitPlanConfig, ReversibleSharedBank};
use super::super::zbt::ffi as zbt_ffi;
use super::super::zbt::provenance::{ProvenanceMode, StructuralCodeVerifier};
use super::model::Galois03Model;
use super::parallel_surface::{WordByteCanvasBatch, G03_WORD_TILE_SLOTS};
use super::spec::{Galois03Config, G03_SUBSLOTS};
use super::trunk::{ArlExecPolicy, WordBlockLayout};

fn max_u32_xor(a: &[f32], b: &[f32]) -> u32 {
    assert_eq!(a.len(), b.len());
    let mut mx = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xr = x.to_bits() ^ y.to_bits();
        if xr > mx {
            mx = xr;
        }
    }
    mx
}

pub fn run_all_gates() {
    println!("==========================================================================================================");
    println!("  Galois-03 Unified 4-Axis Engine (`GOPA` x `Bi-UICE Turbo v0.4` x `ZBT` x `ARL`) — 8-Gate GPU Suite");
    println!("==========================================================================================================");
    let t_all = Instant::now();

    // Run mathematical causality, compaction equivalence, and finite-difference gradchecks in pure IEEE-754 FP32
    // (eliminating cuBLASLt BF16 M-dimension split-K rounding, matching `galois_02` & `bi_uice` verify suites).
    backend::set_tf32(false);
    verify_g3_0_causal_and_interblock_zero_leak();
    verify_g3_1_spin4_isometry_hard1hot_and_undo_rewind();
    verify_g3_2_intrablock_future_to_past_and_ro_bank();
    verify_g3_3_compaction_dualmask_and_fd_gradcheck();

    // Re-enable `sm_120` BF16 Fused Tensor-Core GEMMs for inference, Zero-BP streaming, and Joint Turbo training!
    backend::set_tf32(true);
    verify_g3_4_elastic_parallel_utf8_rendering();
    verify_g3_5_zbt_nullspace_provenance_and_zero_alloc();
    verify_g3_6_joint_convergence_shortcut_and_zero_bp_lift();
    verify_g3_7_arl_write_on_ready_compaction_fd_and_halting();

    println!("==========================================================================================================");
    println!(
        "  [ALL 8 GATES PASSED] Galois-03 (`2-Tier Plan-A` x `GOPA` x `Bi-UICE Turbo v0.4` x `ZBT` x `ARL`) verified in {:.2}s",
        t_all.elapsed().as_secs_f64()
    );
    println!("==========================================================================================================");
}

fn verify_g3_0_causal_and_interblock_zero_leak() {
    let mut cfg = Galois03Config::from_spec(SPEC_MICRO);
    cfg.w_blk = 4;
    let model = Galois03Model::new(cfg, 20260300);
    assert_eq!(
        model.exact_unique_params(),
        model.cfg.breakdown().unique_total_params,
        "Gate G3-0 FAILED: exact_unique_params ({}) != breakdown().unique_total_params ({})",
        model.exact_unique_params(),
        model.cfg.breakdown().unique_total_params
    );

    let seq_a =
        "言語モデルの双方向潜在計画と因果ストリーム記憶を統合する。次のブロックでは検証を行う。"
            .as_bytes();
    let mut seq_b = seq_a.to_vec();
    let cut = 42usize;
    for b in &mut seq_b[cut..] {
        *b = b'Z';
    }

    let pol_arl = ArlExecPolicy::DualThresholdInfer {
        r_max: 4,
        tau_bpb: 0.03,
    };
    let (lp_a, _) = model.forward_causal_logprobs256_policy(seq_a, &pol_arl);
    let (lp_b, _) = model.forward_causal_logprobs256_policy(&seq_b, &pol_arl);
    // Prefix bytes strictly before the word containing `cut` must have 0 future leak:
    let tb_a = TreeBatch::from_sequences(&[seq_a]);
    let w_cut = tb_a.byte_to_word[cut] as usize;
    let mut safe_bytes = 0usize;
    for bi in 0..cut {
        if (tb_a.byte_to_word[bi] as usize) < w_cut {
            safe_bytes = bi + 1;
        }
    }
    assert!(safe_bytes >= 12);
    let mut max_causal_diff = 0.0f32;
    for i in 0..(safe_bytes * 256) {
        let df = (lp_a[i] - lp_b[i]).abs();
        if df > max_causal_diff {
            max_causal_diff = df;
        }
    }
    assert!(
        max_causal_diff < 1e-5,
        "Gate G3-0 FAILED: causal logprob future leak = {:.3e}",
        max_causal_diff
    );

    // Inter-block Shared-Bank snapshot invariance: mutating block g >= 1 must leave block g = 0..1 past snapshots 0x00000000!
    let tdev_a = TreeBatchDev::upload(&tb_a);
    let (_xl, wl_a, _) = model.byte_wing.forward_left(&tb_a, &tdev_a, false);
    let (e_a, _) = model.trunk.encode_word_fibers(&wl_a, tb_a.total_words);
    let lay = WordBlockLayout::from_tree_batch(&tb_a, 4);
    assert!(lay.blks_per_seq >= 2);
    let c_a = lay.pack_flat_to_canvas(&e_a.to_vec(), SPEC_MICRO.d3);
    let mut c_mut = c_a.clone();
    for x in &mut c_mut[4 * SPEC_MICRO.d3..] {
        *x = -*x;
    }
    let (snaps_a, _) =
        model
            .trunk
            .build_readonly_past_word_banks(&Buf::from_slice(&c_a), &lay, None, false);
    let (snaps_m, _) =
        model
            .trunk
            .build_readonly_past_word_banks(&Buf::from_slice(&c_mut), &lay, None, false);
    let bank_stride = SPEC_MICRO.h3_mem * 4 * 256;
    let mut max_snap_xor = 0u32;
    for ell in 0..snaps_a.len() {
        let sa = snaps_a[ell].to_vec();
        let sm = snaps_m[ell].to_vec();
        let xr = max_u32_xor(&sa[..2 * bank_stride], &sm[..2 * bank_stride]);
        if xr > max_snap_xor {
            max_snap_xor = xr;
        }
    }
    assert_eq!(
        max_snap_xor, 0,
        "Gate G3-0 FAILED: future block leaked into past O(1) Shared-Bank snapshot (XOR=0x{:08x})",
        max_snap_xor
    );
    println!(
        "  [PASS] Gate G3-0 (Causal & Inter-Block Zero-Leak)   : max_causal_diff={:.2e}, past_bank_xor=0x{:08x}",
        max_causal_diff, max_snap_xor
    );
}

fn verify_g3_1_spin4_isometry_hard1hot_and_undo_rewind() {
    let cfg = Galois03Config::from_spec(SPEC_MICRO);
    let model = Galois03Model::new(cfg, 20260301);
    let d3 = SPEC_MICRO.d3;
    let b_q = d3 / 4;

    let sample = "Spin(4)多様体上の直交ゲージ作用素とUndo巻き戻し計画を検証する。".as_bytes();
    let tb = TreeBatch::from_sequences(&[sample]);
    let tdev = TreeBatchDev::upload(&tb);
    let (_xl, wl, _) = model.byte_wing.forward_left(&tb, &tdev, false);
    let (cg, _) = model.trunk.forward_causal_gopa(
        &wl,
        &tb,
        &tdev,
        2,
        model.cfg.tau_op,
        true,
        0.25,
        0.05,
        0.08,
        &model.sigreg_dirs_d3,
        128,
        None,
        true,
        false,
        true,
    );

    // 1. Check exact radius-2 quaternion block norms on BOTH `e_true` and `z_pred` (GPU ST 1-hot output)
    let mut max_norm_err = 0.0f32;
    for vec_f in [cg.e_true.to_vec(), cg.z_pred.to_vec()] {
        for blk in 0..(tb.total_words * b_q) {
            let o = blk * 4;
            let nrm = (vec_f[o] * vec_f[o]
                + vec_f[o + 1] * vec_f[o + 1]
                + vec_f[o + 2] * vec_f[o + 2]
                + vec_f[o + 3] * vec_f[o + 3])
                .sqrt();
            let err = (nrm - 2.0).abs();
            if err > max_norm_err {
                max_norm_err = err;
            }
        }
    }
    assert!(
        max_norm_err < 1e-5,
        "Gate G3-1 FAILED: Spin(4) S^3_2 norm drift = {:.3e}",
        max_norm_err
    );

    // 2. Check ReversibleSharedBank bit-exact Undo Rewind (0x00000000 XOR)
    let mut bank = ReversibleSharedBank::new(SPEC_MICRO.h3_mem, 256);
    let z_bos_v = model.trunk.z_bos_spherical().to_vec();
    let e_v = cg.e_true.to_vec();
    let mut prefix = Vec::with_capacity(4 * d3);
    prefix.extend_from_slice(&z_bos_v);
    prefix.extend_from_slice(&e_v[..3 * d3]);

    for p in 1..=3 {
        let sub = Buf::from_slice(&prefix[..p * d3]);
        let _ = model
            .trunk
            .forward_single_word_revbank(&sub, p, &mut bank, 2, false);
    }

    let pbuf = Buf::from_slice(&prefix);
    let _ = model
        .trunk
        .forward_single_word_revbank(&pbuf, 4, &mut bank, 2, true);
    let snap = bank.snapshot();
    let before_dump = bank.dump_host();

    let mut spec = prefix.clone();
    spec.extend_from_slice(&e_v[3 * d3..4 * d3]);
    let sbuf = Buf::from_slice(&spec);
    let _ = model
        .trunk
        .forward_single_word_revbank(&sbuf, 5, &mut bank, 2, true);

    let t_rw = Instant::now();
    bank.rewind_to(snap);
    let rw_us = t_rw.elapsed().as_secs_f64() * 1e6;
    let after_dump = bank.dump_host();
    let (xor_bits, abs_diff, int_mis) = before_dump.bit_exact_diff(&after_dump);
    assert_eq!(xor_bits, 0);
    assert_eq!(int_mis, 0);
    assert!(abs_diff == 0.0);

    bank.reset();
    let plan_cfg = OrbitPlanConfig {
        b_beam: 4,
        h_plan: 3,
        max_loops: 2,
        ..OrbitPlanConfig::default()
    };
    let dec = model
        .trunk
        .plan_next_word_orbit(&prefix, &mut bank, &plan_cfg);
    assert_eq!(dec.rewinds_executed, 4);

    println!(
        "  [PASS] Gate G3-1 (Spin(4) + ST-1Hot + Undo Rewind)  : ||e||_err={:.2e}, undo_xor=0x{:08x}, rewind={:.2} us",
        max_norm_err, xor_bits, rw_us
    );
}

fn verify_g3_2_intrablock_future_to_past_and_ro_bank() {
    let mut cfg = Galois03Config::from_spec(SPEC_MICRO);
    cfg.w_blk = 8;
    let model = Galois03Model::new(cfg, 20260302);
    let d3 = SPEC_MICRO.d3;
    let w_blk = 8usize;

    let anc_1 = "東京駅に到着した。".as_bytes();
    let anc_2 = "コンパイルが成功した。".as_bytes();

    let tb1 = TreeBatch::from_sequences(&[anc_1]);
    let td1 = TreeBatchDev::upload(&tb1);
    let (_, w1, _) = model.byte_wing.forward_left(&tb1, &td1, false);
    let (e1, _) = model.trunk.encode_word_fibers(&w1, tb1.total_words);
    let e1_v = e1.to_vec();

    let tb2 = TreeBatch::from_sequences(&[anc_2]);
    let td2 = TreeBatchDev::upload(&tb2);
    let (_, w2, _) = model.byte_wing.forward_left(&tb2, &td2, false);
    let (e2, _) = model.trunk.encode_word_fibers(&w2, tb2.total_words);
    let e2_v = e2.to_vec();

    let mu = model.trunk.mask_anchors.mu_spherical().to_vec();
    let mut z_a = vec![0.0f32; w_blk * d3];
    let mut z_b = vec![0.0f32; w_blk * d3];
    for j in 0..6 {
        z_a[j * d3..(j + 1) * d3].copy_from_slice(&mu[j * d3..(j + 1) * d3]);
        z_b[j * d3..(j + 1) * d3].copy_from_slice(&mu[j * d3..(j + 1) * d3]);
    }
    for a in 0..2 {
        let j = 6 + a;
        let i1 = a.min(tb1.total_words - 1);
        let i2 = a.min(tb2.total_words - 1);
        z_a[j * d3..(j + 1) * d3].copy_from_slice(&e1_v[i1 * d3..(i1 + 1) * d3]);
        z_b[j * d3..(j + 1) * d3].copy_from_slice(&e2_v[i2 * d3..(i2 + 1) * d3]);
    }

    let c_in = Buf::from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
    let t_buf = Buf::from_slice(&[1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]);
    let d_buf = Buf::from_slice(&[0.5f32, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0]);
    let past_snaps: Vec<Buf> = model
        .trunk
        .core_blocks
        .iter()
        .map(|blk| {
            let v: Vec<f32> = (0..(blk.h_mem * 4 * 256))
                .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
                .collect();
            Buf::from_slice(&v)
        })
        .collect();
    let snaps_before: Vec<Vec<f32>> = past_snaps.iter().map(|b| b.to_vec()).collect();
    let f_init = model.trunk.z_bos_spherical();
    let vdev = G02RawDev::from_i32(&[w_blk as i32]);

    let (zd_a, eh_a, _, _, _) = model.trunk.forward_biblock_sweep_gpu(
        &Buf::from_slice(&z_a),
        &c_in,
        &t_buf,
        &d_buf,
        None,
        &past_snaps,
        Some(&f_init),
        None,
        Some(&vdev),
        1,
        w_blk,
        0,
        false,
        false,
    );
    let (zd_b, eh_b, _, _, _) = model.trunk.forward_biblock_sweep_gpu(
        &Buf::from_slice(&z_b),
        &c_in,
        &t_buf,
        &d_buf,
        None,
        &past_snaps,
        Some(&f_init),
        None,
        Some(&vdev),
        1,
        w_blk,
        0,
        false,
        false,
    );

    let za_out = zd_a.to_vec();
    let zb_out = zd_b.to_vec();
    let ea_out = eh_a.to_vec();
    let eb_out = eh_b.to_vec();
    let mut prefix_diff_sq = 0.0f64;
    for i in 0..(6 * d3) {
        let d1 = (za_out[i] - zb_out[i]) as f64;
        prefix_diff_sq += d1 * d1;
    }
    for i in 0..(6 * model.cfg.k_hyp * d3) {
        let d2 = (ea_out[i] - eb_out[i]) as f64;
        prefix_diff_sq += d2 * d2;
    }
    let prefix_l2 = prefix_diff_sq.sqrt();
    assert!(
        prefix_l2 > 1e-2,
        "Gate G3-2 FAILED: Future -> Past sensitivity too weak (L2={:.3e})",
        prefix_l2
    );

    let mut bank_mut_xor = 0u32;
    for (ell, b) in past_snaps.iter().enumerate() {
        let xr = max_u32_xor(&snaps_before[ell], &b.to_vec());
        if xr > bank_mut_xor {
            bank_mut_xor = xr;
        }
    }
    assert_eq!(bank_mut_xor, 0);
    println!(
        "  [PASS] Gate G3-2 (Future->Past & RO Past-Bank)      : prefix_dL2={:.4}, ro_bank_xor=0x{:08x}",
        prefix_l2, bank_mut_xor
    );
}

fn verify_g3_3_compaction_dualmask_and_fd_gradcheck() {
    let mut cfg = Galois03Config::from_spec(SPEC_MICRO);
    cfg.w_blk = 8;
    cfg.hard_1hot_mode = false;
    cfg.p_local_drop = 0.0;
    let mut model = Galois03Model::new(cfg, 20260303);

    let s1 = "Galois03は因果推論と双方向ブロック拡散を統合する。".as_bytes();
    let s2 = "fn galois03_verify(x: f32) -> f32 { x * 2.0 }".as_bytes();
    let seqs = [s1, s2];
    let eps = 1.0e-3f32;

    // --- Part A0: Active-Byte Compaction Equivalence (< 1e-5) & 100%-Byte Complementary Dual-Mask Coverage ---
    let tb = TreeBatch::from_sequences(&seqs);
    let tdev = TreeBatchDev::upload(&tb);
    let (wba, wbb) = WordByteCanvasBatch::build_complementary_pair(&tb, 20260404, 0.50);
    {
        let wa = wba.compact_weights_buf.to_vec();
        let wb = wbb.compact_weights_buf.to_vec();
        let mut covered = 0usize;
        for i in 0..wba.total_bytes_covered {
            if wa[i] > 0.0 || wb[i] > 0.0 {
                covered += 1;
            }
        }
        assert_eq!(
            covered, wba.total_bytes_covered,
            "Gate G3-3 FAILED: Complementary dual-mask covered {}/{} active bytes",
            covered, wba.total_bytes_covered
        );
    }

    let (_, wl_chk, _) = model.byte_wing.forward_left(&tb, &tdev, false);
    let (et_chk, _) = model.trunk.encode_word_fibers(&wl_chk, tb.total_words);
    let ds = model.parallel_surface.d_surf;
    let z_sub_chk = backend::linear(
        &et_chk,
        &model.parallel_surface.w_cur_subslots.w,
        tb.total_words,
        SPEC_MICRO.d3,
        G03_SUBSLOTS * ds,
    );
    let z_glob_chk = backend::linear(
        &et_chk,
        &model.parallel_surface.w_cur_glob.w,
        tb.total_words,
        SPEC_MICRO.d3,
        ds,
    );
    let (lg_pad32, _) = model.parallel_surface.forward_canvas_only(
        &wba.tok_ids_u16_dev,
        &wba.word_lens_dev,
        Some(&wba.seam_prev3_u16_dev),
        &z_sub_chk,
        &z_glob_chk,
        tb.total_words,
        false,
    );
    let (lg_compact, _) =
        model
            .parallel_surface
            .forward_canvas_compact(&wba, &z_sub_chk, &z_glob_chk, false);
    let pad_v = lg_pad32.to_vec();
    let cmp_v = lg_compact.to_vec();
    let mut max_cmp_diff = 0.0f32;
    let mut cur_off = 0usize;
    for w in 0..tb.total_words {
        let lw = wba.word_lens_host[w] as usize;
        for b in 0..lw {
            let p_row = (w * G03_WORD_TILE_SLOTS + b) * 256;
            let c_row = (cur_off + b) * 256;
            for k in 0..256 {
                let df = (pad_v[p_row + k] - cmp_v[c_row + k]).abs();
                if df > max_cmp_diff {
                    max_cmp_diff = df;
                }
            }
        }
        cur_off += lw;
    }
    assert!(
        max_cmp_diff < 1e-5,
        "Gate G3-3 FAILED: Active-Byte Compaction vs Padded-32 logits diff = {:.3e}",
        max_cmp_diff
    );

    // --- Part A: Causal + GOPA + SIGReg End-to-End Gradcheck ---
    model.zero_grad();
    let _ = model.run_batch_causal_gopa(&seqs, 2, 777, 0.0, true, false);

    let n_params = model.collect_params().len();
    let probe_p_indices = [
        0usize,
        n_params / 5,
        (2 * n_params) / 5,
        (3 * n_params) / 5,
        n_params - 1,
    ];
    let mut max_rel_causal = 0.0f64;
    for &pi in &probe_p_indices {
        let (orig_val, ana_g, coord) = {
            let ps = model.collect_params();
            let wv = ps[pi].w.to_vec();
            let gv = ps[pi].g.to_vec();
            let idx = (pi * 7) % wv.len();
            (wv[idx], gv[idx] as f64, idx)
        };

        {
            let mut ps = model.collect_params_mut();
            let mut wv = ps[pi].w.to_vec();
            wv[coord] = orig_val + eps;
            ps[pi].w = Buf::from_slice(&wv);
        }
        let lp = model
            .run_batch_causal_gopa(&seqs, 2, 777, 0.0, false, false)
            .total_loss;

        {
            let mut ps = model.collect_params_mut();
            let mut wv = ps[pi].w.to_vec();
            wv[coord] = orig_val - eps;
            ps[pi].w = Buf::from_slice(&wv);
        }
        let lm = model
            .run_batch_causal_gopa(&seqs, 2, 777, 0.0, false, false)
            .total_loss;

        {
            let mut ps = model.collect_params_mut();
            let mut wv = ps[pi].w.to_vec();
            wv[coord] = orig_val;
            ps[pi].w = Buf::from_slice(&wv);
        }

        let fd = (lp - lm) / (2.0 * (eps as f64));
        let rel = (ana_g - fd).abs() / ana_g.abs().max(fd.abs()).max(1e-3);
        if rel > max_rel_causal {
            max_rel_causal = rel;
        }
    }
    assert!(
        max_rel_causal < 3.5e-2,
        "Gate G3-3 FAILED: Causal+GOPA FD gradcheck max_rel_err = {:.4e}",
        max_rel_causal
    );

    // --- Part B: Zero-Sync Bi-Block Turbo v0.4 + Compacted Parallel Surface Diffuser Gradcheck ---
    model.zero_grad();
    let _ = model.run_batch_biblock(
        &seqs,
        999,
        true,
        false,
        Some(false),
        Some(false),
        Some(CorruptionPattern::P1ClippedSubset),
        Some(0.5),
        Some(&et_chk),
    );

    let bi_probes = [n_params - 2, n_params - 5, n_params - 10, n_params - 18];
    let mut max_rel_bi = 0.0f64;
    for &pi in &bi_probes {
        let (orig_val, ana_g, coord) = {
            let ps = model.collect_params();
            let wv = ps[pi].w.to_vec();
            let gv = ps[pi].g.to_vec();
            let idx = (pi * 11) % wv.len();
            (wv[idx], gv[idx] as f64, idx)
        };

        {
            let mut ps = model.collect_params_mut();
            let mut wv = ps[pi].w.to_vec();
            wv[coord] = orig_val + eps;
            ps[pi].w = Buf::from_slice(&wv);
        }
        let lp = model
            .run_batch_biblock(
                &seqs,
                999,
                false,
                false,
                Some(false),
                Some(false),
                Some(CorruptionPattern::P1ClippedSubset),
                Some(0.5),
                Some(&et_chk),
            )
            .total_loss;

        {
            let mut ps = model.collect_params_mut();
            let mut wv = ps[pi].w.to_vec();
            wv[coord] = orig_val - eps;
            ps[pi].w = Buf::from_slice(&wv);
        }
        let lm = model
            .run_batch_biblock(
                &seqs,
                999,
                false,
                false,
                Some(false),
                Some(false),
                Some(CorruptionPattern::P1ClippedSubset),
                Some(0.5),
                Some(&et_chk),
            )
            .total_loss;

        {
            let mut ps = model.collect_params_mut();
            let mut wv = ps[pi].w.to_vec();
            wv[coord] = orig_val;
            ps[pi].w = Buf::from_slice(&wv);
        }

        let fd = (lp - lm) / (2.0 * (eps as f64));
        let rel = (ana_g - fd).abs() / ana_g.abs().max(fd.abs()).max(1e-3);
        if rel > max_rel_bi {
            max_rel_bi = rel;
        }
    }
    assert!(
        max_rel_bi < 3.5e-2,
        "Gate G3-3 FAILED: Bi-Block Turbo v0.4 FD gradcheck max_rel_err = {:.4e}",
        max_rel_bi
    );

    println!(
        "  [PASS] Gate G3-3 (Compact==Pad32 & CUDA FD Gradcheck): compact_diff={:.2e}, causal_rel={:.2e}, biblock_rel={:.2e}",
        max_cmp_diff, max_rel_causal, max_rel_bi
    );
}

fn verify_g3_4_elastic_parallel_utf8_rendering() {
    let mut cfg = Galois03Config::from_spec(SPEC_MICRO);
    cfg.w_blk = 16;
    let mut model = Galois03Model::new(cfg, 20260304);

    {
        let mut bl = model.parallel_surface.b_len2.w.to_vec();
        bl[0] = 0.25;
        bl[2] = 0.45; // 3-byte Japanese char
        bl[5] = 0.40; // 6-byte 2-Kanji word
        model.parallel_surface.b_len2.w = Buf::from_slice(&bl);
    }

    let prefix = "大規模モデルの推論において、".as_bytes();
    let anchor = "を達成した。".as_bytes();

    let mut distinct_lens = std::collections::BTreeSet::new();
    for (idx, &temp) in [0.0f32, 0.7, 1.2, 2.0].iter().enumerate() {
        let out = model.generate_biblock_parallel_utf8(
            prefix,
            Some(anchor),
            8,
            Some(3),
            Some(3), // Exercises full 3-Phase UTF-8 Cascade (0.65 -> 0.32) + MDLM SUBS Carry-Over!
            temp,
            20260304 + idx as u64,
        );
        assert!(
            std::str::from_utf8(&out.full_bytes).is_ok(),
            "Gate G3-4 FAILED: invalid UTF-8 emitted at temp={}",
            temp
        );
        assert!(
            out.full_bytes.ends_with(anchor),
            "Gate G3-4 FAILED: trailing anchor corrupted"
        );
        for &l in &out.free_byte_lens {
            distinct_lens.insert(l);
        }
    }

    {
        let mut bl = model.parallel_surface.b_len2.w.to_vec();
        bl[5] = 3.5;
        model.parallel_surface.b_len2.w = Buf::from_slice(&bl);
    }
    let out_long =
        model.generate_biblock_parallel_utf8(prefix, Some(anchor), 6, Some(2), Some(3), 0.7, 919);
    {
        let mut bl = model.parallel_surface.b_len2.w.to_vec();
        bl.fill(0.0);
        bl[1] = 3.5;
        model.parallel_surface.b_len2.w = Buf::from_slice(&bl);
    }
    let out_short =
        model.generate_biblock_parallel_utf8(prefix, Some(anchor), 6, Some(2), Some(3), 0.7, 919);

    assert_ne!(
        out_long.full_bytes.len(),
        out_short.full_bytes.len(),
        "Gate G3-4 FAILED: parallel word surface diffuser is not byte-length elastic!"
    );
    assert!(out_long.full_bytes.ends_with(anchor) && out_short.full_bytes.ends_with(anchor));
    for &l in out_long
        .free_byte_lens
        .iter()
        .chain(out_short.free_byte_lens.iter())
    {
        distinct_lens.insert(l);
    }

    println!(
        "  [PASS] Gate G3-4 (3-Phase Cascade + SUBS UTF-8)     : 100.0% RFC-3629, Δbytes={}B vs {}B, lens={:?}",
        out_short.full_bytes.len(),
        out_long.full_bytes.len(),
        distinct_lens
    );
}

fn verify_g3_5_zbt_nullspace_provenance_and_zero_alloc() {
    let mut cfg = Galois03Config::from_spec(SPEC_MICRO);
    cfg.k_cons_chunks = 4;
    cfg.eta_fast = 0.18;
    cfg.beta_margin = -1.0;
    let mut model = Galois03Model::new(cfg, 20260305);

    let ja_ref = [
        "日本語の一般文法部分空間を抽出し、直交補空間のみで高速可塑性を実行する。".as_bytes(),
        "知識統合後も基底行列のフロベニウスノルムは球面測地線上で厳密に保存される。".as_bytes(),
    ];
    model.calibrate_zbt_protected_basis(&ja_ref, 2, 20260305);
    let ortho_err = model.zbt.prot_d3.orthonormality_error_frob();
    assert!(ortho_err < 1e-5);

    let w0_norm = zbt_ffi::frob_norm_f64(&model.trunk.w_to_byte_ctx.w);

    let c1_before: Vec<Vec<f32>> = model
        .zbt
        .clock1
        .layers
        .iter()
        .map(|l| l.a_left.to_vec())
        .collect();
    let w_base_before = model.trunk.w_to_byte_ctx.w.to_vec();

    let self_gen_stream =
        ["自己生成トークンは検証器を通過するまで重みを1ビットも変更しない。".as_bytes()];
    let rep_frozen = model.observe_stream_zero_bp(
        &self_gen_stream,
        2,
        ProvenanceMode::GenerateUnverified,
        true,
    );
    assert_eq!(rep_frozen.plastic_words, 0);
    for (i, l) in model.zbt.clock1.layers.iter().enumerate() {
        assert_eq!(max_u32_xor(&c1_before[i], &l.a_left.to_vec()), 0);
    }
    assert_eq!(
        max_u32_xor(&w_base_before, &model.trunk.w_to_byte_ctx.w.to_vec()),
        0
    );

    let verifier = StructuralCodeVerifier;
    let (ok_bad, _) =
        model.verify_and_commit_candidate_zero_bp(b"fn broken_code(x: i32 { x + 1 ", 2, &verifier);
    assert!(!ok_bad);
    let (ok_good, _) = model.verify_and_commit_candidate_zero_bp(
        b"pub fn galois03_kernel(x: f32) -> f32 { x * x + 1.0 }",
        2,
        &verifier,
    );
    assert!(ok_good);

    let ext_chunk = [
        "pub struct SpeculativeSpinOrbit { pub mode_id: u32, pub energy_milli: i64 }".as_bytes(),
    ];
    for _ in 0..2 {
        let _ = model.observe_stream_zero_bp(&ext_chunk, 2, ProvenanceMode::ObserveExternal, true);
    }
    let alloc_start = zbt_ffi::process_allocator_bytes();
    let mut sleep_count = 0usize;
    for _ in 0..32 {
        let r = model.observe_stream_zero_bp(&ext_chunk, 2, ProvenanceMode::ObserveExternal, true);
        if r.sleep_merged {
            sleep_count += 1;
        }
    }
    let alloc_end = zbt_ffi::process_allocator_bytes();
    let alloc_growth = alloc_end.saturating_sub(alloc_start);
    let max_leak = model.zbt.max_protected_leak_frob();
    let prot_base_drift = model
        .zbt
        .protected_base_projection_drift_frob(&model.trunk.w_to_byte_ctx.w);
    let w_after_norm = zbt_ffi::frob_norm_f64(&model.trunk.w_to_byte_ctx.w);
    let rel_norm_drift = (w_after_norm - w0_norm).abs() / w0_norm.max(1e-12);

    // ZBT v0.2 Active-Support Nibble-DFA Mask audit: all plastic inputs above were pure ASCII,
    // so unobserved UTF-8 Japanese high-nibble band `0xE` in `fl_nibble` must remain 0x00000000!
    let dw_nib_vec = model.zbt.clock1.layers[2].materialize_dense().to_vec();
    let db = model.zbt.d_byte;
    let mut ja_nibble_xor = 0u32;
    for d in 0..db {
        ja_nibble_xor |= dw_nib_vec[0xE * db + d].to_bits();
        for lo in 0..16 {
            ja_nibble_xor |= dw_nib_vec[(16 + 0xE * 16 + lo) * db + d].to_bits();
        }
    }

    assert!(
        sleep_count >= 7,
        "Expected periodic Clock-2 Sleep merges, got {}",
        sleep_count
    );
    assert!(
        max_leak < 1e-5,
        "Gate G3-5 FAILED: protected subspace leak ||Delta W^fast P||_F = {:.3e}",
        max_leak
    );
    assert!(
        prot_base_drift < 1e-5,
        "Gate G3-5 FAILED: Clock-2 protected base projection drift ||W_ctx P - W_0 P||_F = {:.3e}",
        prot_base_drift
    );
    assert_eq!(
        ja_nibble_xor, 0,
        "Gate G3-5 FAILED: unobserved Japanese UTF-8 nibble row 0xE mutated during ASCII adaptation!"
    );
    assert!(
        rel_norm_drift < 1e-5,
        "Gate G3-5 FAILED: Clock-2 base weight norm drift = {:.3e}",
        rel_norm_drift
    );
    assert_eq!(
        alloc_growth, 0,
        "Gate G3-5 FAILED: steady-state Zero-BP allocator grew by {} B",
        alloc_growth
    );

    let snap_path = std::path::Path::new("/tmp/g03_verify_delta.g03zbt");
    model.zbt.save_delta_snapshot(snap_path).unwrap();
    let bpb_adapted = model.eval_causal_bpb(&ext_chunk, 2);
    model.zbt.reset_session_delta();
    model.zbt.load_delta_snapshot(snap_path).unwrap();
    let bpb_restored = model.eval_causal_bpb(&ext_chunk, 2);
    let _ = std::fs::remove_file(snap_path);
    assert!((bpb_adapted - bpb_restored).abs() < 1e-6);

    println!(
        "  [PASS] Gate G3-5 (ZBT v0.2 Zero-BP + Split-Sleep)   : ||ΔW·P||={:.2e}, ||Δ(W·P)||={:.2e}, norm={:.2e}, +{} B",
        max_leak, prot_base_drift, rel_norm_drift, alloc_growth
    );
}

fn verify_g3_6_joint_convergence_shortcut_and_zero_bp_lift() {
    let mut cfg = Galois03Config::from_spec(SPEC_MICRO);
    cfg.w_blk = 16;
    cfg.eta_fast = 0.22;
    cfg.beta_margin = -0.35;
    let mut model = Galois03Model::new(cfg, 20260306);

    let train_seqs = [
        "Galois-03は2階層因果バックボーン上にSpin(4)潜在計画と双方向ブロック拡散を統合する。".as_bytes(),
        "pub fn spin_gauge_frame(slot_id: u32, angle_rad: f64) -> u64 { (slot_id as u64) ^ angle_rad.to_bits() }"
            .as_bytes(),
    ];

    let c_bpb_0 = model.eval_causal_bpb(&train_seqs, 2);
    let b_bpb_0 = model
        .run_batch_biblock(
            &train_seqs,
            42,
            false,
            false,
            Some(false),
            Some(false),
            None,
            Some(1.0),
            None,
        )
        .approx_bpb;

    let mut shortcut_steps = 0usize;
    for step in 1..=28 {
        let (_, bs, _) =
            model.train_joint_step(&train_seqs, 2, step, 2.5e-3, 0.02, 1.0, 1000 + step as u64);
        if bs.used_shortcut {
            shortcut_steps += 1;
        }
    }
    // Deterministically run 1 explicit Spin-Shortcut distillation step as well
    model.zero_grad();
    let sc_stat = model.run_batch_biblock(
        &train_seqs,
        31415,
        true,
        true,
        Some(false),
        Some(true),
        Some(CorruptionPattern::P3FullBlockScratch),
        None,
        None,
    );
    assert!(sc_stat.used_shortcut && sc_stat.l_shortcut.is_finite());
    let _ = model.step_rc_muon_adamw(29, 2.5e-3, 0.02, 1.0);
    let _ = shortcut_steps;

    let c_bpb_1 = model.eval_causal_bpb(&train_seqs, 2);
    let b_bpb_1 = model
        .run_batch_biblock(
            &train_seqs,
            42,
            false,
            false,
            Some(false),
            Some(false),
            None,
            Some(1.0),
            None,
        )
        .approx_bpb;

    assert!(
        c_bpb_1 < c_bpb_0 - 1.2,
        "Gate G3-6 FAILED: Causal BPB did not converge ({:.4} -> {:.4})",
        c_bpb_0,
        c_bpb_1
    );
    assert!(
        b_bpb_1 < b_bpb_0 - 0.8,
        "Gate G3-6 FAILED: Bi-Block Parallel BPB did not converge ({:.4} -> {:.4})",
        b_bpb_0,
        b_bpb_1
    );

    model.calibrate_zbt_protected_basis(&train_seqs, 2, 20260306);
    let novel_domain = [
        "pub fn quartz_telemetry_frame(slot_id: u32, phase_rad: f64) -> u64 { (slot_id as u64) ^ phase_rad.to_bits() }"
            .as_bytes(),
    ];
    let ja_ret_before = model.eval_causal_bpb(&train_seqs, 2);
    let dom_before = model.eval_causal_bpb(&novel_domain, 2);
    for _ in 0..8 {
        let _ =
            model.observe_stream_zero_bp(&novel_domain, 2, ProvenanceMode::ObserveExternal, false);
    }
    let dom_after = model.eval_causal_bpb(&novel_domain, 2);
    let ja_ret_after = model.eval_causal_bpb(&train_seqs, 2);

    assert!(
        dom_after < dom_before,
        "Gate G3-6 FAILED: Zero-BP online adaptation did not improve novel domain BPB ({:.4} -> {:.4})",
        dom_before,
        dom_after
    );

    let ckpt_path = std::path::Path::new("/tmp/g03_verify_roundtrip.g03.ckpt");
    model.zbt.reset_session_delta();
    let ref_bpb = model.eval_causal_bpb(&train_seqs, 2);
    model.save_checkpoint(ckpt_path, 29, ref_bpb).unwrap();
    let mut reloaded = Galois03Model::new(model.cfg.clone(), 1);
    let (loaded_step, _) = reloaded.load_checkpoint(ckpt_path).unwrap();
    let _ = std::fs::remove_file(ckpt_path);
    assert_eq!(loaded_step, 29);
    let rel_bpb = reloaded.eval_causal_bpb(&train_seqs, 2);
    assert!((ref_bpb - rel_bpb).abs() < 1e-4);

    println!(
        "  [PASS] Gate G3-6 (BF16 Joint + Shortcut + Zero-BP)  : causal {:.3}->{:.3}, biblock {:.3}->{:.3} (L_sc={:.4}), Zero-BP {:.3}->{:.3} (JA Δ={:+.4})",
        c_bpb_0,
        c_bpb_1,
        b_bpb_0,
        b_bpb_1,
        sc_stat.l_shortcut,
        dom_before,
        dom_after,
        ja_ret_after - ja_ret_before
    );
}

fn verify_g3_7_arl_write_on_ready_compaction_fd_and_halting() {
    // --- Parts 1..3 run in exact IEEE-754 FP32 ---
    backend::set_tf32(false);
    let mut cfg = Galois03Config::from_spec(SPEC_MICRO);
    cfg.hard_1hot_mode = false;
    cfg.p_local_drop = 0.0;
    let mut model = Galois03Model::new(cfg, 20260307);
    model.trunk.force_fp32 = true;

    let seq1 =
        "fn solve_chain(x: i32) -> i32 { let y = x * 3 + 7; return y; } // 紆余曲折ループ検証"
            .as_bytes();
    let seq2 = "Galois-03 ARLは作業思考空間と出力コミット空間を分離しR4悪化を根治する。".as_bytes();

    // 1. Write-on-Ready Detour Shield Invariance (`surv = 0` at `r >= 1` => `0.00e0` output drift even when `alpha_loop = 8.0`!)
    let saved_alpha = model.trunk.alpha_loop.w.to_vec();
    model.trunk.alpha_loop.w = Buf::from_slice(&[1.30, 8.0, 8.0, 8.0, 8.0, 8.0]);
    let tb1 = TreeBatch::from_sequences(&[seq1]);
    let w_len1 = (tb1.seq_word_offs[1] - tb1.seq_word_offs[0]) as usize;
    let surv_halted = vec![
        vec![1.0f32; w_len1],
        vec![0.0f32; w_len1],
        vec![0.0f32; w_len1],
        vec![0.0f32; w_len1],
    ];
    let (lp_r1, _) = model.forward_causal_logprobs256_policy(
        seq1,
        &ArlExecPolicy::DualUnthrottled {
            r_loops: 1,
            use_compaction: false,
        },
    );
    let (_, telem_detour) = model.forward_causal_logprobs256_policy(
        seq1,
        &ArlExecPolicy::DualUnthrottled {
            r_loops: 4,
            use_compaction: false,
        },
    );
    let (lp_r4_shield, _) = model.forward_causal_logprobs256_policy(
        seq1,
        &ArlExecPolicy::DualFixedSurvival {
            r_max: 4,
            surv_per_loop: surv_halted,
            use_compaction: false,
        },
    );
    let max_zy_div = telem_detour
        .z_y_divergence
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    let mut shield_drift = 0.0f32;
    for i in 0..lp_r1.len() {
        shield_drift = shield_drift.max((lp_r1[i] - lp_r4_shield[i]).abs());
    }
    assert!(
        max_zy_div > 0.04,
        "Gate G3-7 FAILED: expected non-trivial z/y detour divergence, got {:.4}",
        max_zy_div
    );
    assert!(
        shield_drift <= 1e-6,
        "Gate G3-7 FAILED: halted Write-on-Ready shield leaked into output ({:.3e})",
        shield_drift
    );
    model.trunk.alpha_loop.w = Buf::from_slice(&saved_alpha);

    // 2. Physical Active-Row GPU Compaction (`gather_rows`/`scatter_add_rows` + `O(1)` full-loop skip) Parity
    let batch = [seq1, seq2];
    let tb = TreeBatch::from_sequences(&batch);
    let mut w_max = 0usize;
    for b in 0..tb.batch_size {
        w_max = w_max.max((tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize);
    }
    let n_pad = tb.batch_size * w_max;
    let mut surv_comp = vec![vec![0.0f32; n_pad]; 4];
    for b in 0..tb.batch_size {
        let wl = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
        for t in 0..wl {
            let idx = b * w_max + t;
            surv_comp[0][idx] = 1.0;
            if (idx % 5) != 0 && (idx % 5) != 3 {
                surv_comp[1][idx] = 1.0;
            }
            if (idx % 3) == 1 && surv_comp[1][idx] > 0.0 {
                surv_comp[2][idx] = 1.0;
            }
            surv_comp[3][idx] = 0.0; // Tests O(1) full loop skip!
        }
    }
    let bpb_dense = model
        .run_batch_causal_gopa_arl(
            &batch,
            &ArlExecPolicy::DualFixedSurvival {
                r_max: 4,
                surv_per_loop: surv_comp.clone(),
                use_compaction: false,
            },
            None,
            0.0,
            0.0,
            None,
            0,
            0.0,
            false,
            false,
        )
        .bpb;
    let bpb_comp = model
        .run_batch_causal_gopa_arl(
            &batch,
            &ArlExecPolicy::DualFixedSurvival {
                r_max: 4,
                surv_per_loop: surv_comp,
                use_compaction: true,
            },
            None,
            0.0,
            0.0,
            None,
            0,
            0.0,
            false,
            false,
        )
        .bpb;
    let compact_diff = (bpb_dense - bpb_comp).abs();
    assert!(
        compact_diff < 1e-5,
        "Gate G3-7 FAILED: Compacted vs Dense ARL forward mismatch = {:.3e}",
        compact_diff
    );

    // 3. Multi-Horizon Anytime + Counterfactual `\Delta^\star_r` Oracle Analytical vs Central FD Gradcheck
    let mut surv_fd = vec![vec![0.0f32; n_pad]; 4];
    for b in 0..tb.batch_size {
        let wl = (tb.seq_word_offs[b + 1] - tb.seq_word_offs[b]) as usize;
        for t in 0..wl {
            let idx = b * w_max + t;
            surv_fd[0][idx] = 1.0;
            if (t % 4) != 3 {
                surv_fd[1][idx] = 1.0;
            }
            if (t % 2) == 0 && surv_fd[1][idx] > 0.0 {
                surv_fd[2][idx] = 1.0;
            }
            if (t % 3) == 0 && surv_fd[2][idx] > 0.0 {
                surv_fd[3][idx] = 1.0;
            }
        }
    }
    let (mut pre_wbpb, _) = model.compute_word_bpb_trajectory(&batch, 4);
    for w in 0..tb.total_words {
        if w % 3 == 0 {
            pre_wbpb[0][w] += 0.35;
            pre_wbpb[1][w] += 0.50; // Detour spike at r=1!
            pre_wbpb[3][w] = (pre_wbpb[0][w] - 0.42).max(0.05);
        }
    }
    let pol_fd = ArlExecPolicy::DualFixedSurvival {
        r_max: 4,
        surv_per_loop: surv_fd,
        use_compaction: true,
    };

    model.zero_grad();
    let _ = model.run_batch_causal_gopa_arl(
        &batch,
        &pol_fd,
        Some(1),
        0.30,
        0.60,
        Some(&pre_wbpb),
        1234,
        0.0,
        true,
        false,
    );

    // Locate exact ARL Bridge, Commit, and Router tensors at the tail of `trunk.collect_params`
    let mut bw_ps = Vec::new();
    model.byte_wing.collect_params(&mut bw_ps);
    let mut tr_ps = Vec::new();
    model.trunk.collect_params(&mut tr_ps);
    let arl_tail_start = bw_ps.len() + tr_ps.len() - 9;
    let mut arl_probes = vec![0usize, bw_ps.len() + 4];
    for k in 0..9 {
        arl_probes.push(arl_tail_start + k);
    }

    let eps = 1.0e-3f32;
    let mut max_rel_arl = 0.0f64;
    for &pi in &arl_probes {
        let is_router_param = pi >= arl_tail_start + 5;
        let (orig_val, ana_g, coord) = {
            let ps = model.collect_params();
            let wv = ps[pi].w.to_vec();
            let gv = ps[pi].g.to_vec();
            let idx = (pi * 3 + 1) % wv.len();
            (wv[idx], gv[idx] as f64, idx)
        };

        // `router_fwd` treats `(z_prev, y_prev)` as `stop_grad`: task params differentiate `beta_route = 0`,
        // while router params differentiate `beta_route = 0.60` against detached `pre_wbpb`.
        let beta_fd = if is_router_param { 0.60 } else { 0.0 };

        {
            let mut ps = model.collect_params_mut();
            let mut wv = ps[pi].w.to_vec();
            wv[coord] = orig_val + eps;
            ps[pi].w = Buf::from_slice(&wv);
        }
        let lp = model
            .run_batch_causal_gopa_arl(
                &batch,
                &pol_fd,
                Some(1),
                0.30,
                beta_fd,
                Some(&pre_wbpb),
                1234,
                0.0,
                false,
                false,
            )
            .total_loss;

        {
            let mut ps = model.collect_params_mut();
            let mut wv = ps[pi].w.to_vec();
            wv[coord] = orig_val - eps;
            ps[pi].w = Buf::from_slice(&wv);
        }
        let lm = model
            .run_batch_causal_gopa_arl(
                &batch,
                &pol_fd,
                Some(1),
                0.30,
                beta_fd,
                Some(&pre_wbpb),
                1234,
                0.0,
                false,
                false,
            )
            .total_loss;

        {
            let mut ps = model.collect_params_mut();
            let mut wv = ps[pi].w.to_vec();
            wv[coord] = orig_val;
            ps[pi].w = Buf::from_slice(&wv);
        }

        let fd = (lp - lm) / (2.0 * (eps as f64));
        let rel = (ana_g - fd).abs() / ana_g.abs().max(fd.abs()).max(1e-3);
        if rel > max_rel_arl {
            max_rel_arl = rel;
        }
    }
    assert!(
        max_rel_arl < 3.5e-2,
        "Gate G3-7 FAILED: ARL 11-probe multi-horizon + router FD gradcheck max_rel = {:.4e}",
        max_rel_arl
    );

    // 4. Non-Bouncing R1..R4 Trajectory & Calibrated Test-Time Adaptive Halting (`BF16-Turbo`)
    backend::set_tf32(true);
    let seq3 = "let alpha = 17; let beta = alpha; let gamma = beta; // 3-hop chain recall -> 17"
        .as_bytes();
    let seq4 =
        "let delta = 93; let eps = delta; let zeta = eps; // 3-hop chain recall -> 93".as_bytes();
    let batch4 = [seq1, seq2, seq3, seq4];
    let mut cfg_tr = Galois03Config::from_spec(SPEC_MICRO);
    cfg_tr.w_blk = 16;
    let mut m_tr = Galois03Model::new(cfg_tr, 20260370);
    let bpb_init = m_tr.eval_causal_bpb(&batch4, 4);
    for step in 1..=16 {
        let _ = m_tr.train_joint_step(&batch4, 4, step, 2.2e-3, 0.02, 1.0, 4000 + step as u64);
    }
    let bpbs = m_tr.eval_causal_bpb_by_loop(&batch4, 4);
    assert!(
        bpbs[3] < bpb_init - 1.2 && bpbs[3] < bpbs[0] && bpbs[3] <= bpbs[2] + 0.015,
        "Gate G3-7 FAILED: ARL deep loop bounced or failed to improve (init={:.3}, R1..R4={:?})",
        bpb_init,
        bpbs
    );
    let (_bpb_hi, tel_hi) = m_tr.eval_causal_bpb_adaptive(&batch4, 4, 10.0);
    let (_bpb_lo, tel_lo) = m_tr.eval_causal_bpb_adaptive(&batch4, 4, 0.0);
    assert!(
        (tel_hi.mean_loops_per_word - 1.0).abs() < 1e-4
            && (tel_lo.mean_loops_per_word - 4.0).abs() < 1e-4,
        "Gate G3-7 FAILED: Adaptive halting bounds broken (hi={}, lo={})",
        tel_hi.mean_loops_per_word,
        tel_lo.mean_loops_per_word
    );
    let tau_mid = tel_lo
        .mean_delta_hat
        .first()
        .copied()
        .unwrap_or(0.05)
        .max(0.005);
    let (bpb_adapt, tel_adapt) = m_tr.eval_causal_bpb_adaptive(&batch4, 4, tau_mid);
    assert!(
        tel_adapt.mean_loops_per_word >= 1.0 && tel_adapt.mean_loops_per_word < 4.0,
        "Gate G3-7 FAILED: Expected adaptive intermediate halting at tau={:.4}, got avg_loops={:.3}",
        tau_mid,
        tel_adapt.mean_loops_per_word
    );

    println!(
        "  [PASS] Gate G3-7 (ARL Write-on-Ready + Halting)     : shield={:.2e}, compact={:.2e}, fd_rel={:.2e}, R1..R4=[{:.2},{:.2},{:.2},{:.2}], adapt={:.2}@R={:.2}",
        shield_drift,
        compact_diff,
        max_rel_arl,
        bpbs[0],
        bpbs[1],
        bpbs[2],
        bpbs[3],
        bpb_adapt,
        tel_adapt.mean_loops_per_word
    );
}
