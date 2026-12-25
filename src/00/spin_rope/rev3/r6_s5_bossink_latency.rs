#[allow(unused_imports)]
use super::*;

// =============================================================================
// Round-5 Peer-Review Suite (Rev-6):
//   Gate 9: FP64 Central FD Gradcheck for Unmodified-FlashAttention BosSinkParam + Exact 95% Newcombe-Wilson CIs
//   R6-1: 20-Seed Independent 1L & 2L S_5 Transposition Audit (Spin-VO-RoPE vs Spin-Gauge Coupled + Controls)
//   R6-2: 20-Seed Independent 1L & 2L A_5 (& 2L S_5) BOS-Sink Bias Intervention (init=0.0 & init=+4.0)
//   R6-3: Synchronized Per-Operator CUDA Forward/Backward Latency Breakdown (3.54M & 10.82M)
//   R6-4: 100% Single-Corpus Unified Byte-LM (data/spin_rope_unified/: EN + FineWeb2-JA + Source-Code)
//         across ALL 3.54M Table 3 & 10.82M Table 5 rows (incl. ALiBi, QK-only VO-YaRN, Iso-Time, RC-Muon)
//   R6-5: Direct Measurement of Trained 10.82M VO-RoPE (AdamW vs NorMuon) W_V, W_O Stable/PR Rank,
//         Per-Rotary-Plane Energy (k=0..31), and Slow-Plane (k>=20 / k>=16) Unitary Freeze Ablation at T=2048
// =============================================================================

pub(crate) fn norm_cdf_approx(z: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 erfc approximation (error < 1.5e-7)
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erfc_x = poly * (-x * x).exp();
    if z >= 0.0 {
        1.0 - 0.5 * erfc_x
    } else {
        0.5 * erfc_x
    }
}

/// Exact Newcombe (1998) Method 10 hybrid Wilson 95% score CI for difference `(k1/n1 - k2/n2)` in percentage points.
pub(crate) fn newcombe_wilson_95ci_pct(
    k1: usize,
    n1: usize,
    k2: usize,
    n2: usize,
) -> (f64, f64, f64) {
    let z = 1.959963984540054f64;
    let wilson = |k: usize, n: usize| -> (f64, f64, f64) {
        let nf = n.max(1) as f64;
        let kf = k as f64;
        let p = kf / nf;
        let z2 = z * z;
        let rad = z * (z2 + 4.0 * kf * (1.0 - p)).max(0.0).sqrt();
        let den = 2.0 * (nf + z2);
        let lo = ((2.0 * kf + z2 - rad) / den).clamp(0.0, 1.0);
        let hi = ((2.0 * kf + z2 + rad) / den).clamp(0.0, 1.0);
        (p, lo, hi)
    };
    let (p1, l1, u1) = wilson(k1, n1);
    let (p2, l2, u2) = wilson(k2, n2);
    let diff = p1 - p2;
    let lo = diff - ((p1 - l1).powi(2) + (u2 - p2).powi(2)).sqrt();
    let hi = diff + ((u1 - p1).powi(2) + (p2 - l2).powi(2)).sqrt();
    (diff * 100.0, lo * 100.0, hi * 100.0)
}

/// Two-sided Mann-Whitney U test with tie correction (`xs` vs `ys`), returning `(U_x, z_score, two_sided_p)`.
pub(crate) fn mann_whitney_u_two_sided(xs: &[f32], ys: &[f32]) -> (f64, f64, f64) {
    let n1 = xs.len();
    let n2 = ys.len();
    if n1 == 0 || n2 == 0 {
        return (0.0, 0.0, 1.0);
    }
    let mut all: Vec<(f64, bool)> = Vec::with_capacity(n1 + n2);
    for &x in xs {
        all.push((x as f64, true));
    }
    for &y in ys {
        all.push((y as f64, false));
    }
    all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let n = all.len();
    let mut ranks = vec![0.0f64; n];
    let mut tie_term = 0.0f64;
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && (all[j].0 - all[i].0).abs() <= 1e-6 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for k in i..j {
            ranks[k] = avg_rank;
        }
        let t = (j - i) as f64;
        if t > 1.0 {
            tie_term += t * t * t - t;
        }
        i = j;
    }
    let r1: f64 = ranks
        .iter()
        .zip(all.iter())
        .filter(|&(_, &(_, is_x))| is_x)
        .map(|(&r, _)| r)
        .sum();
    let n1f = n1 as f64;
    let n2f = n2 as f64;
    let nf = (n1 + n2) as f64;
    let u1 = r1 - 0.5 * n1f * (n1f + 1.0);
    let mu = 0.5 * n1f * n2f;
    let var = (n1f * n2f / 12.0) * ((nf + 1.0) - tie_term / (nf * (nf - 1.0)).max(1.0));
    if var <= 1e-12 {
        return (u1, 0.0, 1.0);
    }
    let diff = u1 - mu;
    let corr = if diff.abs() > 0.5 {
        diff.abs() - 0.5
    } else {
        0.0
    };
    let z = diff.signum() * corr / var.sqrt();
    let p = (2.0 * (1.0 - norm_cdf_approx(z.abs()))).clamp(0.0, 1.0);
    (u1, z, p)
}

/// Welch 95% confidence interval for mean difference `mean(xs) - mean(ys)`.
pub(crate) fn welch_mean_diff_95ci(xs: &[f32], ys: &[f32]) -> (f64, f64, f64) {
    let (m1, s1) = mean_std(xs);
    let (m2, s2) = mean_std(ys);
    let n1 = xs.len().max(1) as f64;
    let n2 = ys.len().max(1) as f64;
    let diff = (m1 as f64) - (m2 as f64);
    let se = (((s1 as f64).powi(2) / n1) + ((s2 as f64).powi(2) / n2)).sqrt();
    // t_{0.975, df>=19} ~ 2.09..2.02; use conservative df-aware approximation 1.96 + 2.4 / df
    let v1 = (s1 as f64).powi(2) / n1;
    let v2 = (s2 as f64).powi(2) / n2;
    let df = if v1 + v2 > 1e-12 {
        (v1 + v2).powi(2) / (v1 * v1 / (n1 - 1.0).max(1.0) + v2 * v2 / (n2 - 1.0).max(1.0))
    } else {
        38.0
    };
    let t_crit = 1.959964 + 2.38 / df.max(2.0);
    (diff, diff - t_crit * se, diff + t_crit * se)
}

pub fn verify_r6_gate9_and_a5_ci() {
    println!("\n==========================================================================================");
    println!(
        "  REV6 GATE 9: BOS-SINK BIAS FP64 FD GRADCHECK & EXACT 95% NEWCOMBE-WILSON CIs FOR A_5"
    );
    println!("==========================================================================================");
    for &(label, mode) in &[
        (
            "2L Spin-VO-RoPE + BosSinkParam   ",
            Rev2Mode::SpinVoRopeCoupled,
        ),
        (
            "2L Spin-Gauge Coupled + BosSink  ",
            Rev2Mode::SpinGaugeCoupled,
        ),
    ] {
        let mut m = Rev2Model::new_iso(mode, 10, 12, 64, 2, 2, 96, 1000.0, 20261216);
        m.enable_bos_sink(3.5);
        let rel = m.verify_bos_sink_fd_gradcheck();
        println!(
            "  [Gate 9] {} (hd=32) analytical vs FP64 FD : rel_err = {:.3e} (PASS < 1e-3)",
            label, rel
        );
        assert!(
            rel > 0.0 && rel < 1e-3,
            "Gate 9 BosSink FD gradcheck failed: {}",
            rel
        );
    }

    // Programmatic verification of 95% Newcombe-Wilson CIs on Suite R5-2 A_5 20-seed results (Spin-VO minus Spin-Gauge)
    let (d1, l1, h1) = newcombe_wilson_95ci_pct(10, 20, 10, 20);
    let (d2, l2, h2) = newcombe_wilson_95ci_pct(10, 20, 11, 20);
    let (dp, lp, hp) = newcombe_wilson_95ci_pct(20, 40, 21, 40);
    println!(
        "  [A_5 95% Newcombe-Wilson CI (Spin-VO - Spin-Gauge)] 1L (10/20 vs 10/20): {:+.1}% [{:+.1}%, {:+.1}%] | 2L (10/20 vs 11/20): {:+.1}% [{:+.1}%, {:+.1}%] | Pooled (20/40 vs 21/40): {:+.1}% [{:+.1}%, {:+.1}%]",
        d1, l1, h1, d2, l2, h2, dp, lp, hp
    );
}

pub fn run_r6_1_s5_20seed_audit() {
    let s5 = FinitePermGroup::s5();
    let (dim, heads, base_ffn) = (128usize, 2usize, 384usize);
    let (batch, seq_len) = (32usize, 64usize);

    println!("\n==========================================================================================");
    println!("  SUITE R6-1A: 3-SEED 1L & 2L S_5 TRANSPOSITION CONTROLS (|S_5|=120, det=-1, Chance=0.83%)");
    println!("==========================================================================================");
    let ctrl_seeds = [42u64, 43, 44];
    for &n_lay in &[1usize, 2usize] {
        for &mode in &[
            Rev2Mode::StandardRope,
            Rev2Mode::VoRopeFixed,
            Rev2Mode::ProperTimeVoRope,
            Rev2Mode::PathHouseholder,
        ] {
            let mut id_v = Vec::new();
            let mut d2_v = Vec::new();
            let mut b4_v = Vec::new();
            let steps = 2400usize;
            for (si, &sd) in ctrl_seeds.iter().enumerate() {
                backend::clear_pool();
                let mut m = Rev2Model::new_iso(
                    mode,
                    10,
                    s5.order,
                    dim,
                    heads,
                    n_lay,
                    base_ffn,
                    1000.0,
                    500 + sd,
                );
                let mut rng = Rng::new(8100 + sd * 131);
                for st in 1..=steps {
                    let frac = (st - 1) as f32 / steps as f32;
                    let lr = if frac < 0.06 {
                        3.2e-3 * (frac / 0.06).max(0.1)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let (x, y) = s5.sample_batch(batch, seq_len, 0.50, &mut rng);
                    let _ = m.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
                }
                backend::sync();
                id_v.push(s5.eval_acc(&m, 64, 0.50, 9601 + si as u64));
                d2_v.push(s5.eval_acc(&m, 128, 0.50, 9701 + si as u64));
                b4_v.push(s5.eval_acc(&m, 256, 0.85, 9801 + si as u64));
            }
            let (idm, ids) = mean_std(&id_v);
            let (d2m, d2s) = mean_std(&d2_v);
            let (b4m, b4s) = mean_std(&b4_v);
            println!(
                "  {}L {} | S_5 ID(64): {:5.1}+-{:4.1}% | 2x-Deep(128): {:5.1}+-{:4.1}% | 4x-Boil(256): {:5.1}+-{:4.1}%",
                n_lay, mode.label(), idm, ids, d2m, d2s, b4m, b4s
            );
        }
    }

    println!("\n==========================================================================================");
    println!(
        "  SUITE R6-1B: 20-SEED INDEPENDENT 1L & 2L S_5 AUDIT (SPIN-VO-RoPE vs SPIN-GAUGE COUPLED)"
    );
    println!(
        "  N=20 independent seeds [0..19], 2,400 steps, |S_5|=120, odd swaps (k, k+1) with det=-1"
    );
    println!("==========================================================================================");

    let n_seeds = 20usize;
    let s5_cfgs: [(&str, usize, Rev2Mode, usize); 4] = [
        (
            "1L Spin-Gauge Coupled (2,400 st)",
            1,
            Rev2Mode::SpinGaugeCoupled,
            2400,
        ),
        (
            "1L Spin-VO-RoPE       (2,400 st)",
            1,
            Rev2Mode::SpinVoRopeCoupled,
            2400,
        ),
        (
            "2L Spin-Gauge Coupled (2,400 st)",
            2,
            Rev2Mode::SpinGaugeCoupled,
            2400,
        ),
        (
            "2L Spin-VO-RoPE       (2,400 st)",
            2,
            Rev2Mode::SpinVoRopeCoupled,
            2400,
        ),
    ];

    let mut all_id: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut all_d2: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut all_b4: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

    for (ci, &(label, n_lay, mode, steps)) in s5_cfgs.iter().enumerate() {
        let mut bos_v = Vec::with_capacity(n_seeds);
        for si in 0..n_seeds {
            let sd = si as u64;
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                mode,
                10,
                s5.order,
                dim,
                heads,
                n_lay,
                base_ffn,
                1000.0,
                800_000 + sd * 137,
            );
            let mut rng = Rng::new(950_000 + sd * 1009 + 17);
            for st in 1..=steps {
                let frac = (st - 1) as f32 / steps as f32;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = s5.sample_batch(batch, seq_len, 0.50, &mut rng);
                let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
            }
            backend::sync();
            all_id[ci].push(s5.eval_acc(&model, 64, 0.50, 96_000 + sd));
            all_d2[ci].push(s5.eval_acc(&model, 128, 0.50, 97_000 + sd));
            all_b4[ci].push(s5.eval_acc(&model, 256, 0.85, 98_000 + sd));

            let mut rng_p = Rng::new(99_500 + sd);
            let (xp, _) = s5.sample_batch(16, 128, 0.50, &mut rng_p);
            let st0 = model.layer0_attn_telemetry(&xp, 16, 128);
            bos_v.push(st0[0].0.max(st0[1].0) * 100.0);
        }

        let k80 = all_id[ci].iter().filter(|&&v| v >= 80.0).count();
        let k90 = all_id[ci].iter().filter(|&&v| v >= 90.0).count();
        let k50 = all_id[ci].iter().filter(|&&v| v >= 50.0).count();
        let (id_min, id_q25, id_med, id_q75, id_max) = quantiles_sorted(&all_id[ci]);
        let (d2_min, d2_q25, d2_med, d2_q75, d2_max) = quantiles_sorted(&all_d2[ci]);
        let (_, b4_q25, b4_med, b4_q75, _) = quantiles_sorted(&all_b4[ci]);
        let (idm, ids) = mean_std(&all_id[ci]);
        let (d2m, d2s) = mean_std(&all_d2[ci]);
        let (bm, bs) = mean_std(&bos_v);

        let mut sorted = all_id[ci].clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let s_str: Vec<String> = sorted.iter().map(|v| format!("{:.1}", v)).collect();

        println!(
            "  {} | >=80%:{:2}/20 (>=90%:{:2}, >=50%:{:2}) | ID Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] (Mean {:5.1}+-{:4.1}%, min-max {:4.1}-{:5.1}%) | 2x-Deep Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] (Mean {:5.1}+-{:4.1}%, min-max {:4.1}-{:5.1}%) | 4x-Boil Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] | L0-BOS: {:5.1}+-{:4.1}%",
            label, k80, k90, k50, id_med, id_q25, id_q75, idm, ids, id_min, id_max,
            d2_med, d2_q25, d2_q75, d2m, d2s, d2_min, d2_max, b4_med, b4_q25, b4_q75, bm, bs
        );
        println!(
            "    -> Sorted 20-Seed S_5 ID Acc (%): [{}]",
            s_str.join(", ")
        );
    }

    let (u_1l, z_1l, p_1l_mw) = mann_whitney_u_two_sided(&all_id[1], &all_id[0]);
    let (dm_1l, lo_1l, hi_1l) = welch_mean_diff_95ci(&all_id[1], &all_id[0]);
    let (u_2l, z_2l, p_2l_mw) = mann_whitney_u_two_sided(&all_id[3], &all_id[2]);
    let (dm_2l, lo_2l, hi_2l) = welch_mean_diff_95ci(&all_id[3], &all_id[2]);
    let (u_2l_d2, z_2l_d2, p_2l_d2) = mann_whitney_u_two_sided(&all_d2[3], &all_d2[2]);
    let (dm_2l_d2, lo_2l_d2, hi_2l_d2) = welch_mean_diff_95ci(&all_d2[3], &all_d2[2]);
    let k80_2l_g = all_id[2].iter().filter(|&&v| v >= 80.0).count();
    let k80_2l_v = all_id[3].iter().filter(|&&v| v >= 80.0).count();
    let p_2l_f80 = fisher_exact_two_sided(k80_2l_v, 20 - k80_2l_v, k80_2l_g, 20 - k80_2l_g);
    let (d80, l80, h80) = newcombe_wilson_95ci_pct(k80_2l_v, 20, k80_2l_g, 20);

    println!(
        "  [S_5 1L Stats (Spin-VO - Spin-Gauge)] ID MeanDiff = {:+.2}% [95% CI {:+.2}%, {:+.2}%] | Mann-Whitney U={:.1}, z={:+.3}, p={:.5}",
        dm_1l, lo_1l, hi_1l, u_1l, z_1l, p_1l_mw
    );
    println!(
        "  [S_5 2L Stats (Spin-VO - Spin-Gauge)] ID MeanDiff = {:+.2}% [95% CI {:+.2}%, {:+.2}%] | Mann-Whitney U={:.1}, z={:+.3}, p={:.5} | >=80% ({}/20 vs {}/20) Fisher p={:.5}, Diff={:+.1}% [95% CI {:+.1}%, {:+.1}%]",
        dm_2l, lo_2l, hi_2l, u_2l, z_2l, p_2l_mw, k80_2l_v, k80_2l_g, p_2l_f80, d80, l80, h80
    );
    println!(
        "  [S_5 2L 2x-Deep (Spin-VO - Spin-Gauge)] MeanDiff = {:+.2}% [95% CI {:+.2}%, {:+.2}%] | Mann-Whitney U={:.1}, z={:+.3}, p={:.5}",
        dm_2l_d2, lo_2l_d2, hi_2l_d2, u_2l_d2, z_2l_d2, p_2l_d2
    );
}

pub fn run_r6_2_bossink_intervention_20seed() {
    let a5 = FinitePermGroup::a5();
    let s5 = FinitePermGroup::s5();
    let (dim, heads, base_ffn) = (128usize, 2usize, 384usize);
    let (batch, seq_len) = (32usize, 64usize);
    let n_seeds = 20usize;

    println!("\n==========================================================================================");
    println!(
        "  SUITE R6-2: 20-SEED LEARNABLE BOS-SINK BIAS (+2H SCALARS/LAYER, UNMODIFIED FLASHATTN)"
    );
    println!(
        "  Tests constructive fix for ~50% A_5 convergence rate & probes 2L S_5 with BOS-Sink"
    );
    println!("==========================================================================================");

    // (label, is_s5, n_lay, mode, steps, init_logit)
    let cfgs: [(&str, bool, usize, Rev2Mode, usize, f32); 6] = [
        (
            "A_5 1L Spin-VO-RoPE + BosSink(init=0.0, 2400st)",
            false,
            1,
            Rev2Mode::SpinVoRopeCoupled,
            2400,
            0.0,
        ),
        (
            "A_5 1L Spin-VO-RoPE + BosSink(init=4.0, 2400st)",
            false,
            1,
            Rev2Mode::SpinVoRopeCoupled,
            2400,
            4.0,
        ),
        (
            "A_5 2L Spin-VO-RoPE + BosSink(init=4.0, 2200st)",
            false,
            2,
            Rev2Mode::SpinVoRopeCoupled,
            2200,
            4.0,
        ),
        (
            "A_5 2L Spin-Gauge   + BosSink(init=4.0, 2200st)",
            false,
            2,
            Rev2Mode::SpinGaugeCoupled,
            2200,
            4.0,
        ),
        (
            "S_5 2L Spin-Gauge   + BosSink(init=4.0, 2400st)",
            true,
            2,
            Rev2Mode::SpinGaugeCoupled,
            2400,
            4.0,
        ),
        (
            "S_5 2L Spin-VO-RoPE + BosSink(init=4.0, 2400st)",
            true,
            2,
            Rev2Mode::SpinVoRopeCoupled,
            2400,
            4.0,
        ),
    ];

    let mut s5_sink_id: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    let mut s5_sink_d2: [Vec<f32>; 2] = [Vec::new(), Vec::new()];

    for (ci, &(label, is_s5, n_lay, mode, steps, init_logit)) in cfgs.iter().enumerate() {
        let grp = if is_s5 { &s5 } else { &a5 };
        let mut id_v = Vec::with_capacity(n_seeds);
        let mut d2_v = Vec::with_capacity(n_seeds);
        let mut b4_v = Vec::with_capacity(n_seeds);
        let mut bos_v = Vec::with_capacity(n_seeds);
        let mut learned_logit = Vec::with_capacity(n_seeds);

        for si in 0..n_seeds {
            let sd = si as u64;
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                mode,
                10,
                grp.order,
                dim,
                heads,
                n_lay,
                base_ffn,
                1000.0,
                800_000 + sd * 137,
            );
            model.enable_bos_sink(init_logit);
            let base_rng_seed = if is_s5 { 950_000 } else { 900_000 };
            let mut rng = Rng::new(base_rng_seed + sd * 1009 + 17);
            for st in 1..=steps {
                let frac = (st - 1) as f32 / steps as f32;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = grp.sample_batch(batch, seq_len, 0.50, &mut rng);
                let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
            }
            backend::sync();
            let base_ev = if is_s5 { 96_000 } else { 91_000 };
            id_v.push(grp.eval_acc(&model, 64, 0.50, base_ev + sd));
            d2_v.push(grp.eval_acc(&model, 128, 0.50, base_ev + 1000 + sd));
            b4_v.push(grp.eval_acc(&model, 256, 0.85, base_ev + 2000 + sd));

            let mut rng_p = Rng::new(99_000 + sd);
            let (xp, _) = grp.sample_batch(16, 128, 0.50, &mut rng_p);
            let st0 = model.layer0_attn_telemetry(&xp, 16, 128);
            bos_v.push(st0[0].0.max(st0[1].0) * 100.0);
            if let Some((qb, kb)) = model.layer0_bos_sink_vals() {
                learned_logit.push(qb * kb);
            }
        }

        if ci == 4 {
            s5_sink_id[0] = id_v.clone();
            s5_sink_d2[0] = d2_v.clone();
        } else if ci == 5 {
            s5_sink_id[1] = id_v.clone();
            s5_sink_d2[1] = d2_v.clone();
        }

        let k95 = id_v.iter().filter(|&&v| v >= 95.0).count();
        let k80 = id_v.iter().filter(|&&v| v >= 80.0).count();
        let (id_min, id_q25, id_med, id_q75, id_max) = quantiles_sorted(&id_v);
        let (_, d2_q25, d2_med, d2_q75, _) = quantiles_sorted(&d2_v);
        let (_, b4_q25, b4_med, b4_q75, _) = quantiles_sorted(&b4_v);
        let (idm, ids) = mean_std(&id_v);
        let (bm, bs) = mean_std(&bos_v);
        let (lm, _) = mean_std(&learned_logit);

        let mut sorted = id_v.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let s_str: Vec<String> = sorted.iter().map(|v| format!("{:.1}", v)).collect();

        println!(
            "  {} | >=95%:{:2}/20 (>=80%:{:2}) | ID Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] (Mean {:5.1}+-{:4.1}%, min-max {:4.1}-{:5.1}%) | 2x-Deep Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] | 4x-Boil Med[IQR]: {:5.1}% [{:4.1}-{:5.1}%] | L0-BOS: {:5.1}+-{:4.1}% (q*k0={:+.2})",
            label, k95, k80, id_med, id_q25, id_q75, idm, ids, id_min, id_max,
            d2_med, d2_q25, d2_q75, b4_med, b4_q25, b4_q75, bm, bs, lm
        );
        println!("    -> Sorted 20-Seed ID Acc (%): [{}]", s_str.join(", "));
    }

    let (u_s5, z_s5, p_s5) = mann_whitney_u_two_sided(&s5_sink_id[1], &s5_sink_id[0]);
    let (dm_s5, lo_s5, hi_s5) = welch_mean_diff_95ci(&s5_sink_id[1], &s5_sink_id[0]);
    let (_, _, p_s5_d2) = mann_whitney_u_two_sided(&s5_sink_d2[1], &s5_sink_d2[0]);
    let (dm_s5_d2, lo_s5_d2, hi_s5_d2) = welch_mean_diff_95ci(&s5_sink_d2[1], &s5_sink_d2[0]);
    println!(
        "  [S_5 2L + BosSink(init=4.0) (Spin-VO - Spin-Gauge)] ID MeanDiff = {:+.2}% [95% CI {:+.2}%, {:+.2}%] (MW U={:.1}, z={:+.3}, p={:.5}) | 2x-Deep MeanDiff = {:+.2}% [{:+.2}%, {:+.2}%] (p={:.5})",
        dm_s5, lo_s5, hi_s5, u_s5, z_s5, p_s5, dm_s5_d2, lo_s5_d2, hi_s5_d2, p_s5_d2
    );
}

pub fn run_r6_3_operator_latency_breakdown() {
    println!("\n==========================================================================================");
    println!(
        "  SUITE R6-3: SYNCHRONIZED PER-OPERATOR CUDA LATENCY BREAKDOWN (MICROSECONDS / LAYER)"
    );
    println!("  Pinpoints exact forward+backward overhead of Spin-VO (mode=3) vs Spin-Gauge (mode=1) vs RoPE");
    println!("==========================================================================================");

    for &(scale_tag, batch, seq_len, dim, heads, layers, base_ffn) in &[
        (
            "3.54M  (B=16, T=256, d=256, H=4, d_h=64, L=4)",
            16usize,
            256usize,
            256usize,
            4usize,
            4usize,
            768usize,
        ),
        (
            "10.82M (B=32, T=256, d=384, H=6, d_h=64, L=6)",
            32usize,
            256usize,
            384usize,
            6usize,
            6usize,
            1024usize,
        ),
    ] {
        println!("  --- Scale: {} ---", scale_tag);
        for &mode in &[
            Rev2Mode::StandardRope,
            Rev2Mode::VoRopeFixed,
            Rev2Mode::Alibi,
            Rev2Mode::SpinVoRopeCoupled,
            Rev2Mode::SpinGaugeCoupled,
        ] {
            backend::clear_pool();
            let mut m = Rev2Model::new_iso(
                mode, 256, 256, dim, heads, layers, base_ffn, 2000.0, 20261216,
            );
            let t = m.profile_layer0_stages_us(batch, seq_len, 40, 160);
            let qkv_tot = t[0] + t[11];
            let conn_tot = t[1] + t[10];
            let rot_tot = t[2] + t[9];
            let sdpa_tot = t[3] + t[8];
            let pull_tot = t[4] + t[7];
            let ffn_tot = t[5] + t[6];
            let tot = qkv_tot + conn_tot + rot_tot + sdpa_tot + pull_tot + ffn_tot;
            println!(
                "  {} | Total={:6.1}us | QKV={:5.1} | Conv5+Wom={:5.1} (f{:4.1}/b{:4.1}) | Rot/Scan={:5.1} (f{:4.1}/b{:4.1}) | SDPA={:5.1} | OPull={:5.1} (f{:4.1}/b{:4.1}) | WO+FFN={:6.1}",
                mode.label(), tot, qkv_tot, conn_tot, t[1], t[10], rot_tot, t[2], t[9], sdpa_tot, pull_tot, t[4], t[7], ffn_tot
            );
        }
    }
}
