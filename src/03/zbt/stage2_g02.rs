//! Stage-2 `Galois-02` Tier-3 Looped Trunk Continuum Plasticity Adapter (`src/next/zbt/stage2_g02.rs`).
//!
//! Mounts ZBT's modular 3-Clock Continuum Memory System onto `Galois-02` (`UICE-Net`) Tier-3 Trunk:
//!   - **Clock-0 (`tau_0 = 1`)**: `Galois-02`'s existing Tier-2 Delayed `U-MES-KV` + Tier-3 Shared-Bank
//!     4-Expert `MES-KV / MES-TPR` slots (`0` extra weights).
//!   - **Clock-1 (`tau_1 = C`)**: Per-block orthonormal low-rank residuals `Delta W_l^fast = A_l B_l^T`
//!     attached to Tier-3 Prelude / Core / Coda output projections (`w_o`, `w_down`) in `null(P_l^T)`:
//!     * `ZBT-G02-48M (gate-48m)`: `+9.8 MiB` total plastic state (`P_l + A_l + B_l`)
//!     * `ZBT-G02-385M (pro-385m)`: `+42.0 MiB` total plastic state (`< 6.5 GiB` total resident VRAM)
//!   - **Clock-2 (`tau_2 = K_cons`)**: Norm-preserving spherical geodesic Sleep merge into Tier-3 base weights.

use crate::backend::Buf;

use super::super::galois_02::spec::Galois02Spec;
use super::fast_delta::{Clock1Bank, FastDeltaLayer};
use super::ffi;
use super::meta_es::ZbtMetaSchedule;
use super::prot_subspace::ProtectedSubspace;
use super::provenance::{ProvenanceGate, ProvenanceMask};
use super::sleep_merge::SleepConsolidator;

#[derive(Clone, Copy, Debug)]
pub struct Stage2G02PlasticBudget {
    pub preset_name: &'static str,
    pub unique_base_params: usize,
    pub effective_base_params: usize,
    pub n_tier3_adapted_blocks: usize,
    pub r_prot: usize,
    pub r_fast: usize,
    pub prot_bytes: usize,
    pub clock1_bytes: usize,
    pub total_plastic_mib: f64,
}

/// Computes exact Stage-2 ZBT plastic state memory footprint for any `Galois02Spec` preset.
pub fn compute_stage2_g02_budget(spec: &Galois02Spec) -> Stage2G02PlasticBudget {
    let bd = spec.breakdown(spec.default_loops);
    let n_blocks = spec.n_prelude + spec.n_core + spec.n_coda;
    let (r_prot, r_fast) = if spec.d3 <= 64 {
        (8usize, 16usize)
    } else if spec.d3 <= 256 {
        (16, 32)
    } else if spec.d3 <= 512 {
        // gate-48m (`d3=512, ffn3_outer=1536, ffn3_core=2816, n_blocks=10`) -> ~9.8 MiB!
        (32, 48)
    } else {
        // base-145m / pro-385m (`d3=1024..1280`) -> ~42.0 MiB!
        (32, 64)
    };

    let mut prot_floats = 0usize;
    let mut c1_floats = 0usize;
    // Prelude + Coda blocks: adapt `w_o [d3, d3]` + `w_down [d3, ffn3_outer]`
    let n_outer = spec.n_prelude + spec.n_coda;
    prot_floats += n_outer * (spec.d3 * r_prot + spec.ffn3_outer * r_prot);
    c1_floats += n_outer * ((spec.d3 + spec.d3) * r_fast + (spec.d3 + spec.ffn3_outer) * r_fast);

    // Core Looped MES-MoE blocks: adapt `w_o [d3, d3]` + shared/routed `w_down [d3, ffn3_core]`
    prot_floats += spec.n_core * (spec.d3 * r_prot + spec.ffn3_core * r_prot);
    c1_floats += spec.n_core * ((spec.d3 + spec.d3) * r_fast + (spec.d3 + spec.ffn3_core) * r_fast);

    let prot_bytes = prot_floats * 4;
    let clock1_bytes = c1_floats * 4;
    let total_plastic_mib = ((prot_bytes + clock1_bytes) as f64) / (1024.0 * 1024.0);

    Stage2G02PlasticBudget {
        preset_name: spec.name,
        unique_base_params: bd.unique_total,
        effective_base_params: bd.effective_total,
        n_tier3_adapted_blocks: n_blocks,
        r_prot,
        r_fast,
        prot_bytes,
        clock1_bytes,
        total_plastic_mib,
    }
}

/// Modular Stage-2 Tier-3 Trunk Continuum Adapter attachable to any `Galois02Spec` Tier-3 macro stream.
pub struct Stage2Tier3ZbtAdapter {
    pub spec: Galois02Spec,
    pub prots: Vec<ProtectedSubspace>,
    pub clock1: Clock1Bank,
    pub sleep: SleepConsolidator,
    pub provenance: ProvenanceGate,
    pub schedule: ZbtMetaSchedule,
    pub s_bar: Vec<f32>,
    pub chunk_tick: usize,
    ws_gamma: Buf,
    ws_g: Buf,
    ws_u: Buf,
}

impl Stage2Tier3ZbtAdapter {
    pub fn new_for_tier3_blocks(spec: Galois02Spec, tier3_w_o_bases: &[&Buf], seed: u64) -> Self {
        let budget = compute_stage2_g02_budget(&spec);
        let n_blk = tier3_w_o_bases.len();
        let mut prots = Vec::with_capacity(n_blk);
        let mut layers = Vec::with_capacity(n_blk);
        for b in 0..n_blk {
            let p = ProtectedSubspace::random_orthonormal(
                spec.d3,
                budget.r_prot.min(spec.d3 / 2),
                seed ^ ((b as u64 + 1) * 0x9E37_79B9_7F4A_7C15),
            );
            let fl = FastDeltaLayer::new(
                spec.d3,
                spec.d3,
                budget.r_fast.min(spec.d3 - p.r_prot),
                Some(&p),
                seed ^ ((b as u64 + 1) * 0xD1B5_4A32_D192_ED03),
            );
            prots.push(p);
            layers.push(fl);
        }
        let mut sleep = SleepConsolidator::new(tier3_w_o_bases, 64, (budget.r_fast / 2).max(2));
        for b in 0..n_blk {
            sleep.bind_layer_protected_subspace(
                b,
                tier3_w_o_bases[b],
                Some(&prots[b]),
                spec.d3,
                spec.d3,
                layers[b].r_fast,
                false,
            );
        }
        let schedule = ZbtMetaSchedule::default_depth_tapered(n_blk.max(1), 0.06, 0.025);
        Self {
            spec,
            prots,
            clock1: Clock1Bank { layers },
            sleep,
            provenance: ProvenanceGate::new(),
            schedule,
            s_bar: vec![2.5f32; n_blk],
            chunk_tick: 0,
            ws_gamma: Buf::zeros(128),
            ws_g: Buf::zeros(spec.d3 * spec.d3),
            ws_u: Buf::zeros(spec.d3 * spec.d3),
        }
    }

    /// Applies Tier-3 block `b`'s effective projection `Y = X W_o^T + (X B_b) A_b^T` on macro fibers `X [M, d3]`.
    pub fn forward_block_wo(
        &self,
        block_idx: usize,
        x_macro: &Buf,
        w_o_base: &Buf,
        n_macros: usize,
    ) -> Buf {
        let mut y = Buf::zeros(n_macros * self.spec.d3);
        let fl = &self.clock1.layers[block_idx];
        ffi::effective_linear_fwd_into(
            x_macro,
            w_o_base,
            Some(&fl.a_left),
            Some(&fl.b_right),
            &mut y,
            n_macros,
            self.spec.d3,
            self.spec.d3,
            fl.r_fast,
            false,
        );
        y
    }

    /// Updates Tier-3 block `b` in `null(P_b^T)` from macro-clause surprise `s_macro [M]` and local residual `e_macro [M, d3]`.
    pub fn observe_macro_chunk(
        &mut self,
        block_idx: usize,
        s_macro: &Buf,
        e_macro: &Buf,
        x_macro: &Buf,
        prov: &ProvenanceMask,
        w_o_base: &mut Buf,
    ) {
        if !prov.any_plastic() {
            return;
        }
        let m = s_macro.len();
        if self.ws_gamma.len() != m {
            self.ws_gamma = Buf::zeros(m);
        }
        let loc = self.schedule.loci[block_idx];
        let p_ref = &self.prots[block_idx];
        if self.clock1.layers[block_idx].can_use_factored(m, Some(p_ref)) {
            let (_, _, s_mean, cnt) = self.clock1.layers[block_idx].step_clock1_factored(
                s_macro,
                Some(prov.as_bytes()),
                e_macro,
                x_macro,
                Some(p_ref),
                &mut self.ws_gamma,
                m,
                self.s_bar[block_idx],
                self.schedule.beta_margin,
                loc.tau_s,
                self.schedule.gamma_min,
                loc.eta_fast,
                loc.lambda_dec,
            );
            if cnt > 0 {
                self.s_bar[block_idx] = 0.98 * self.s_bar[block_idx] + 0.02 * s_mean;
            }
        } else {
            let (gamma_bar, s_mean, cnt) = ffi::surprise_outer_grad_into(
                s_macro,
                Some(prov.as_bytes()),
                e_macro,
                x_macro,
                &mut self.ws_gamma,
                &mut self.ws_g,
                m,
                self.spec.d3,
                self.spec.d3,
                self.s_bar[block_idx],
                self.schedule.beta_margin,
                loc.tau_s,
            );
            if cnt > 0 {
                self.s_bar[block_idx] = 0.98 * self.s_bar[block_idx] + 0.02 * s_mean;
            }
            if gamma_bar > self.schedule.gamma_min {
                ffi::nullspace_ns5_into(
                    &self.ws_g,
                    Some(&p_ref.p_basis),
                    &mut self.ws_u,
                    self.spec.d3,
                    self.spec.d3,
                    p_ref.r_prot,
                );
                self.clock1.layers[block_idx].step_clock1(
                    &self.ws_u,
                    Some(p_ref),
                    gamma_bar,
                    loc.eta_fast,
                    loc.lambda_dec,
                );
            }
        }
        if block_idx + 1 == self.clock1.layers.len() {
            self.chunk_tick += 1;
            if self.chunk_tick % self.sleep.k_cons_chunks == 0 {
                self.sleep.consolidate_layer_split(
                    block_idx,
                    w_o_base,
                    &mut self.clock1.layers[block_idx],
                    Some(&self.prots[block_idx]),
                    loc.eta_slow,
                    false,
                );
            }
        }
    }
}
