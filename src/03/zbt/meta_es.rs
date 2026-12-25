//! Section 3.4: 12-Locus Spherical Evolutionary Meta-Tuning (`src/next/zbt/meta_es.rs`).
//!
//! Replaces Google Titans / Hope's outer-loop BPTT (>15 GiB VRAM) with Zero-Backprop Spherical ES
//! over the per-layer plasticity schedule `psi = {eta_fast_l, eta_slow_l, lambda_dec_l, tau_s_l}`
//! (`4 * L` scalars; `44` scalars for 11-layer `ZBT-100M`, or `48` with top readout locus).
//!
//! Dual-Objective Pareto Fitness (Eq. 5):
//!   `J(psi) = BPB_Late(D_novel; psi) + kappa_forget * max(0, BPB(D_general^after; psi) - BPB(D_general^before) - epsilon_tol)`
//! with `epsilon_tol = 0.005 BPB`, `kappa_forget = 10.0`.

use crate::model::Rng;

#[derive(Clone, Copy, Debug)]
pub struct LayerPlasticityLocus {
    pub eta_fast: f32,
    pub eta_slow: f32,
    pub lambda_dec: f32,
    pub tau_s: f32,
}

#[derive(Clone, Debug)]
pub struct ZbtMetaSchedule {
    pub loci: Vec<LayerPlasticityLocus>,
    pub beta_margin: f32,
    pub gamma_min: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct MetaEvalOutcome {
    pub novel_early_bpb: f64,
    pub novel_late_bpb: f64,
    pub general_before_bpb: f64,
    pub general_after_bpb: f64,
    pub objective_j: f64,
}

impl ZbtMetaSchedule {
    /// Depth-tapered default schedule: lower layers protect syntactic features conservatively while
    /// deeper semantic layers carry higher fast & slow plasticity rates.
    pub fn default_depth_tapered(n_loci: usize, base_eta_fast: f32, base_eta_slow: f32) -> Self {
        let denom = (n_loci.saturating_sub(1)).max(1) as f32;
        let mut loci = Vec::with_capacity(n_loci);
        for l in 0..n_loci {
            let frac = (l as f32) / denom;
            let taper = 0.55 + 0.70 * frac;
            loci.push(LayerPlasticityLocus {
                eta_fast: base_eta_fast * taper,
                eta_slow: base_eta_slow * (0.50 + 0.75 * frac),
                lambda_dec: (0.045 * (1.15 - 0.30 * frac)).clamp(0.005, 0.25),
                tau_s: (0.95 - 0.20 * frac).clamp(0.25, 2.50),
            });
        }
        Self {
            loci,
            beta_margin: 0.12,
            gamma_min: 0.18,
        }
    }

    pub fn num_scalars(&self) -> usize {
        self.loci.len() * 4
    }

    /// Evaluates Eq. (5) meta-objective `J(psi)`.
    #[inline]
    pub fn compute_objective(
        novel_late_bpb: f64,
        general_before_bpb: f64,
        general_after_bpb: f64,
        epsilon_tol: f64,
        kappa_forget: f64,
    ) -> f64 {
        let drift = (general_after_bpb - general_before_bpb - epsilon_tol).max(0.0);
        novel_late_bpb + kappa_forget * drift
    }

    /// Antithetic Spherical Rademacher Perturbation `(psi_plus, psi_minus)` for Zero-BP ES.
    pub fn sample_antithetic_pair(
        &self,
        rng: &mut Rng,
        sigma_rel: f32,
    ) -> (Self, Self, Vec<[f32; 4]>) {
        let mut plus = self.clone();
        let mut minus = self.clone();
        let mut signs = Vec::with_capacity(self.loci.len());

        for l in 0..self.loci.len() {
            let mut s4 = [0.0f32; 4];
            for item in &mut s4 {
                *item = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
            }
            signs.push(s4);
            let base = self.loci[l];

            let apply = |b: LayerPlasticityLocus, dir: f32| -> LayerPlasticityLocus {
                LayerPlasticityLocus {
                    eta_fast: (b.eta_fast * (1.0 + dir * sigma_rel * s4[0]).exp())
                        .clamp(1e-4, 0.50),
                    eta_slow: (b.eta_slow * (1.0 + dir * sigma_rel * s4[1]).exp())
                        .clamp(1e-4, 0.35),
                    lambda_dec: (b.lambda_dec * (1.0 + dir * 0.6 * sigma_rel * s4[2]).exp())
                        .clamp(0.002, 0.35),
                    tau_s: (b.tau_s * (1.0 + dir * 0.5 * sigma_rel * s4[3]).exp())
                        .clamp(0.20, 3.00),
                }
            };
            plus.loci[l] = apply(base, 1.0);
            minus.loci[l] = apply(base, -1.0);
        }
        (plus, minus, signs)
    }

    /// Spherical Geodesic Recombination + Antithetic ES Update across all `L` loci.
    pub fn update_from_antithetic(
        &mut self,
        plus: &Self,
        minus: &Self,
        signs: &[[f32; 4]],
        j_cur: f64,
        j_plus: f64,
        j_minus: f64,
        es_lr: f32,
    ) -> f64 {
        // 1. Elitist spherical crossover if either antithetic probe strictly beat `j_cur`
        if j_plus < j_cur && j_plus <= j_minus {
            self.spherical_blend_with(plus, 0.65);
            return j_plus;
        }
        if j_minus < j_cur && j_minus < j_plus {
            self.spherical_blend_with(minus, 0.65);
            return j_minus;
        }

        // 2. Smooth log-space antithetic gradient step
        let diff = ((j_plus - j_minus) as f32).clamp(-0.5, 0.5);
        for (l, s4) in signs.iter().enumerate() {
            let loc = &mut self.loci[l];
            loc.eta_fast = (loc.eta_fast * (-es_lr * diff * s4[0]).exp()).clamp(1e-4, 0.50);
            loc.eta_slow = (loc.eta_slow * (-es_lr * diff * s4[1]).exp()).clamp(1e-4, 0.35);
            loc.lambda_dec =
                (loc.lambda_dec * (-0.6 * es_lr * diff * s4[2]).exp()).clamp(0.002, 0.35);
            loc.tau_s = (loc.tau_s * (-0.5 * es_lr * diff * s4[3]).exp()).clamp(0.20, 3.00);
        }
        j_cur
    }

    /// Norm-preserving log-spherical interpolation between two plasticity schedules.
    pub fn spherical_blend_with(&mut self, other: &Self, alpha: f32) {
        let a = alpha.clamp(0.0, 1.0);
        let b = 1.0 - a;
        let mut n0_sq = 0.0f64;
        for loc in &self.loci {
            n0_sq += (loc.eta_fast as f64).powi(2) + (loc.eta_slow as f64).powi(2);
        }
        let mut n1_sq = 0.0f64;
        for (dst, src) in self.loci.iter_mut().zip(other.loci.iter()) {
            dst.eta_fast = b * dst.eta_fast + a * src.eta_fast;
            dst.eta_slow = b * dst.eta_slow + a * src.eta_slow;
            dst.lambda_dec = b * dst.lambda_dec + a * src.lambda_dec;
            dst.tau_s = b * dst.tau_s + a * src.tau_s;
            n1_sq += (dst.eta_fast as f64).powi(2) + (dst.eta_slow as f64).powi(2);
        }
        if n0_sq > 1e-16 && n1_sq > 1e-16 {
            let sc = (n0_sq.sqrt() / n1_sq.sqrt()) as f32;
            for dst in &mut self.loci {
                dst.eta_fast = (dst.eta_fast * sc).clamp(1e-4, 0.50);
                dst.eta_slow = (dst.eta_slow * sc).clamp(1e-4, 0.35);
            }
        }
    }
}

/// Runs `n_generations` of Zero-BP Spherical ES Meta-Tuning on an evaluator closure.
pub fn run_spherical_es_meta_tuning<F>(
    initial: ZbtMetaSchedule,
    n_generations: usize,
    epsilon_tol: f64,
    kappa_forget: f64,
    seed: u64,
    mut eval_fn: F,
) -> (ZbtMetaSchedule, MetaEvalOutcome)
where
    F: FnMut(&ZbtMetaSchedule) -> (f64, f64, f64, f64), // (early_novel, late_novel, gen_before, gen_after)
{
    let mut rng = Rng::new(seed);
    let mut best_sched = initial;
    let (e0, l0, gb0, ga0) = eval_fn(&best_sched);
    let mut best_out = MetaEvalOutcome {
        novel_early_bpb: e0,
        novel_late_bpb: l0,
        general_before_bpb: gb0,
        general_after_bpb: ga0,
        objective_j: ZbtMetaSchedule::compute_objective(l0, gb0, ga0, epsilon_tol, kappa_forget),
    };

    for gen_idx in 0..n_generations {
        let prog = (gen_idx as f32) / (n_generations.max(1) as f32);
        let sigma = 0.22 * (1.0 - 0.55 * prog);
        let (cand_p, cand_m, signs) = best_sched.sample_antithetic_pair(&mut rng, sigma);

        let (ep, lp, gbp, gap) = eval_fn(&cand_p);
        let jp = ZbtMetaSchedule::compute_objective(lp, gbp, gap, epsilon_tol, kappa_forget);

        let (em, lm, gbm, gam) = eval_fn(&cand_m);
        let jm = ZbtMetaSchedule::compute_objective(lm, gbm, gam, epsilon_tol, kappa_forget);

        if jp < best_out.objective_j && jp <= jm {
            best_sched.spherical_blend_with(&cand_p, 0.70);
            let (eb, lb, gbb, gab) = eval_fn(&best_sched);
            let jb = ZbtMetaSchedule::compute_objective(lb, gbb, gab, epsilon_tol, kappa_forget);
            if jb <= jp {
                best_out = MetaEvalOutcome {
                    novel_early_bpb: eb,
                    novel_late_bpb: lb,
                    general_before_bpb: gbb,
                    general_after_bpb: gab,
                    objective_j: jb,
                };
            } else {
                best_sched = cand_p;
                best_out = MetaEvalOutcome {
                    novel_early_bpb: ep,
                    novel_late_bpb: lp,
                    general_before_bpb: gbp,
                    general_after_bpb: gap,
                    objective_j: jp,
                };
            }
        } else if jm < best_out.objective_j {
            best_sched.spherical_blend_with(&cand_m, 0.70);
            let (eb, lb, gbb, gab) = eval_fn(&best_sched);
            let jb = ZbtMetaSchedule::compute_objective(lb, gbb, gab, epsilon_tol, kappa_forget);
            if jb <= jm {
                best_out = MetaEvalOutcome {
                    novel_early_bpb: eb,
                    novel_late_bpb: lb,
                    general_before_bpb: gbb,
                    general_after_bpb: gab,
                    objective_j: jb,
                };
            } else {
                best_sched = cand_m;
                best_out = MetaEvalOutcome {
                    novel_early_bpb: em,
                    novel_late_bpb: lm,
                    general_before_bpb: gbm,
                    general_after_bpb: gam,
                    objective_j: jm,
                };
            }
        } else {
            best_sched.update_from_antithetic(
                &cand_p,
                &cand_m,
                &signs,
                best_out.objective_j,
                jp,
                jm,
                0.08,
            );
        }
    }
    (best_sched, best_out)
}
