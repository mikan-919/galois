//! `Galois-03` Unified 3rd-Generation Architecture Specifications & Resource Accounting (`src/next/galois_03/spec.rs`).
//!
//! Unifies the four GPU-verified Post-Causal / Post-Static tracks onto the `Galois-02 v5` Plan-A
//! 2-Tier backbone (`ByteWing [Engram4 + Tight SWA + Delayed 128-slot U-MES-KV]` x `Looped WordTrunk`):
//!   1. **GOPA Axis**: Word-rate (`~4.18 B/word`) multi-mode `Spin(4)` gauge operators (`K_hyp = 4`),
//!      Straight-Through Hard 1-Hot Mode Commitment, `SIGReg` zero-EMA isotropy, and `< 20 us`
//!      bit-exact Shared-Bank Undo Rewind orbit planning.
//!   2. **Bi-UICE Turbo v0.4 Axis**: Semi-causal `O(1)` inter-block Shared Bank x intra-block (`W_blk = 32` words)
//!      bidirectional `Spin-VO-RoPE` + `sm_120` 1-warp forward/backward gated scan + Spin-Shortcut geodesic
//!      distillation + Active-Byte Compacted (`n_act_pad`) 100%-byte Dual-Masking & 3-Phase UTF-8 Cascade.
//!   3. **ZBT Axis**: 100% Zero-Backprop (`M=0, V=0`) 3-Clock Continuum Memory System driven by GOPA's
//!      single-forward operator surprise & local Nibble-DFA residual in `null(P_l^T)` (`0.0%` core-grammar drift,
//!      spherical geodesic Sleep consolidation, and `pi_prov in {0, 1}` provenance gate).
//!   4. **ARL Axis (`Adaptive Reasoning Loop`)**: Additive Write-on-Ready Dual-State Bus (`z^(r)` working thought
//!      scratchpad vs. `y^(r)` committed readout bus) + Uncensored Multi-Horizon Reducible-Loss (`\Delta^\star_r`)
//!      Router + Loss-Free Occupancy Controller + Physical Active-Row GPU FFN/Bridge Compaction.

use super::super::bi_uice::mask_sched::{BI_DEFAULT_W_BLK, BI_MAX_W_BLK};
use super::super::galois_02::spec::{
    resolve_preset, Galois02Spec, MAX_B_PER_WORD, MAX_LOOPS, SPEC_BASE_145M, SPEC_GATE_48M,
    SPEC_MICRO, SPEC_MINI_8M, SPEC_PRO_385M,
};
use super::super::gopa::rewind_plan::OrbitPlanConfig;

pub const G03_CKPT_MAGIC: &[u8; 8] = b"GAL03CK1";
pub const G03_CKPT_VERSION: u32 = 3;
pub const G03_SUBSLOTS: usize = 8;

#[derive(Clone, Debug)]
pub struct Galois03Config {
    pub base: Galois02Spec,

    // Axis 1: GOPA Multi-Mode Spin(4) Operators & Reversible Orbit Planning
    pub k_hyp: usize,
    pub tau_op: f32,
    pub hard_1hot_mode: bool,
    pub lambda_op: f32,
    pub lambda_bal: f32,
    pub lambda_sig: f32,
    pub orbit_plan: OrbitPlanConfig,

    // Axis 2: Bi-UICE Word-Block Bidirectional Revision & Parallel Intra-Word UTF-8 Diffusion
    pub w_blk: usize,
    pub s_rev_infer: usize,
    pub s_surf_infer: usize,
    pub remask_ratio: f32,
    pub delta_ok: f32,
    pub p_self_cond: f32,
    pub p_shortcut: f32,
    pub p_mask_seam_prefix3: f32,
    pub p_local_drop: f32,
    pub lambda_rev: f32,
    pub lambda_shortcut: f32,
    pub lambda_conf: f32,
    pub lambda_len: f32,
    pub lambda_byte_diff: f32,

    // Axis 3: ZBT 100% Zero-BP 3-Clock Nullspace-NS5 Continuum Plasticity
    pub r_prot: usize,
    pub r_fast: usize,
    pub k_cons_chunks: usize,
    pub eta_fast: f32,
    pub eta_slow: f32,
    pub lambda_dec: f32,
    pub tau_s: f32,
    pub beta_margin: f32,
    pub gamma_min: f32,

    // Axis 4: ARL Additive Write-on-Ready Dual-State Bus & Reducible-Loss (Delta*_r) Router
    pub arl_r_bridge: usize,
    pub arl_r_max: usize,
    pub arl_tau_target: f32,
    pub arl_tau_infer: f32,
    pub lambda_arl_any: f32,
    pub beta_arl_route: f32,
    pub arl_oracle_period: usize,
}

impl Galois03Config {
    pub fn from_preset(name: &str) -> Self {
        Self::from_spec(resolve_preset(name))
    }

    pub fn from_spec(base: Galois02Spec) -> Self {
        assert_eq!(
            base.d3 % 4,
            0,
            "Galois-03 requires WordTrunk d3 ({}) divisible by 4 for H^B quaternion fibers",
            base.d3
        );
        assert_eq!(
            base.d2 % 32,
            0,
            "Galois-03 requires ByteWing d2 ({}) divisible by 32 for warp32x32 parallel surface diffusion",
            base.d2
        );
        let (r_prot, r_fast) = if base.d3 <= 64 {
            (8usize, 16usize)
        } else if base.d3 <= 256 {
            (16, 32)
        } else if base.d3 <= 512 {
            (32, 48)
        } else {
            (32, 64)
        };
        let w_blk = if base.d3 <= 64 { 16 } else { BI_DEFAULT_W_BLK };
        let arl_r_bridge = (base.d3 / 8).clamp(8, 64);
        let arl_r_max = (base.default_loops + 1).clamp(2, MAX_LOOPS);
        Self {
            base,
            k_hyp: 4,
            tau_op: 0.25,
            hard_1hot_mode: true,
            lambda_op: 0.25,
            lambda_bal: 0.05,
            lambda_sig: 0.08,
            orbit_plan: OrbitPlanConfig::default(),
            w_blk,
            s_rev_infer: 3,
            s_surf_infer: 3,
            remask_ratio: 0.32,
            delta_ok: 0.35,
            p_self_cond: 0.50,
            p_shortcut: 0.25,
            p_mask_seam_prefix3: 0.60,
            p_local_drop: 0.25,
            lambda_rev: 1.00,
            lambda_shortcut: 0.50,
            lambda_conf: 0.20,
            lambda_len: 0.35,
            lambda_byte_diff: 1.00,
            r_prot,
            r_fast,
            k_cons_chunks: 64,
            eta_fast: 0.12,
            eta_slow: 0.03,
            lambda_dec: 0.04,
            tau_s: 0.35,
            beta_margin: -0.15,
            gamma_min: 0.05,
            arl_r_bridge,
            arl_r_max,
            arl_tau_target: 0.035,
            arl_tau_infer: 0.035,
            lambda_arl_any: 0.30,
            beta_arl_route: 0.50,
            arl_oracle_period: 4,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Galois03Breakdown {
    pub preset_name: &'static str,
    pub base_unique_params: usize,
    pub gopa_added_params: usize,
    pub bi_sweep_added_params: usize,
    pub parallel_surf_params: usize,
    pub arl_added_params: usize,
    pub unique_total_params: usize,
    pub effective_total_params: usize,
    pub o1_stream_state_kib: f64,
    pub zbt_plastic_state_mib: f64,
    pub causal_gflops_per_byte: f64,
    pub biblock_gflops_per_byte: f64,
}

impl Galois03Config {
    pub fn breakdown(&self) -> Galois03Breakdown {
        let r = self.base.default_loops.max(1);
        let b02 = self.base.breakdown(r);
        let d2 = self.base.d2;
        let d3 = self.base.d3;
        let b_q = d3 / 4;
        let r_br = self.arl_r_bridge;

        // `Galois03WordTrunk` replaces `norm_word_in [d3]` with spherical fiber projection `sphere2_norm_fwd`.
        let g03_shared_backbone = b02.unique_total - d3;
        let g03_shared_effective = b02.effective_total - d3;

        // 1. Axis 1 (`GOPA`): w_op [K*10*B, d3] + gamma [K*B] + w_pi [K, d3] + w_ver [d3, d3] + g_op_mix [1]
        let gopa_added =
            self.k_hyp * 10 * b_q * d3 + self.k_hyp * b_q + self.k_hyp * d3 + d3 * d3 + 1;

        // 2. Axis 2a (`Bi-UICE Word-Block Refiner`):
        //    - BiWarpSweep per core block: 4 * d3^2 + 2 * d3
        //    - Fourier (t, d) conditioner: 64 * 16 + d3 * 64
        //    - MaskAnchorParams: BI_MAX_W_BLK * d3 + d3
        //    - w_self_cond [d3, d3] + w_conf_emb [d3] + w_step_op [10*B, d3] + eta_step [B] + w_conf_head [d3] + b_conf_head [1]
        let bi_per_core = 4 * d3 * d3 + 2 * d3;
        let bi_sweep_added = self.base.n_core * bi_per_core
            + (64 * 16 + d3 * 64)
            + (BI_MAX_W_BLK * d3 + d3)
            + d3 * d3
            + d3
            + 10 * b_q * d3
            + b_q
            + d3
            + 1;

        // 3. Axis 2b (`ParallelWordSurfaceDiffuser`):
        let n_surf_layers = 2usize;
        let ffn_surf = self.base.ffn2_right.max(2 * d2);
        let surf_blk = 4 * d2 * d2 + 2 * d2 * ffn_surf + 2 * d2;
        let parallel_surf = (2 * d2 * d3 + d2)
            + 133 * d3
            + 3 * (4 * 32 * 16)
            + 128 * d2
            + (d2 * d2 + 32 * d2 + 32)
            + (G03_SUBSLOTS + 2) * d2 * d3
            + (257 + 32 + 32 + 3 * 257) * d2
            + n_surf_layers * surf_blk
            + (1 + 256) * d2;
        let _ = MAX_B_PER_WORD;

        // 4. Axis 4 (`ARL` Dual-State Bridge + Token-Wise Commit Gate + Reducible-Loss Router):
        //    w_bridge_down [r_br, d3] + w_bridge_up [d3, r_br]
        //    + w_commit_p [6, d3] + w_commit_delta [6, d3] + b_commit [6]
        //    + w_route_z [6, d3] + w_route_gap [6, d3] + scale_route_gap [6] + bias_route [6]
        let arl_added = 2 * r_br * d3 + 4 * MAX_LOOPS * d3 + 3 * MAX_LOOPS;

        let unique_total =
            g03_shared_backbone + gopa_added + bi_sweep_added + parallel_surf + arl_added;
        let effective_total = g03_shared_effective
            + gopa_added
            + bi_sweep_added
            + (r.saturating_sub(1)) * (self.base.n_core * bi_per_core + 2 * r_br * d3)
            + parallel_surf
            + arl_added;

        // ZBT 3-Clock Plastic State:
        //   Protected bases `P_d3 [d3, r_prot]` + `P_d2 [d2, r_prot_d2]`
        //   + Clock-1 `fl_lat [d3, d3]` + `fl_ctx [d2, d3]` + `fl_nibble [272, d2]`
        let r_prot_d3 = self.r_prot.min(d3 / 2);
        let r_fast_d3 = self.r_fast.min(d3 - r_prot_d3).max(2);
        let r_prot_d2 = (self.r_prot / 2).max(4).min(d2 / 2);
        let r_fast_d2 = self.r_fast.min(d2 - r_prot_d2).max(2);
        let prot_floats = d3 * r_prot_d3 + d2 * r_prot_d2;
        let c1_floats = (2 * d3) * r_fast_d3 + (d2 + d3) * r_fast_d3 + (272 + d2) * r_fast_d2;
        let zbt_mib = ((prot_floats + c1_floats) * 4) as f64 / (1024.0 * 1024.0);

        let arl_step_params = 2 * r_br * d3 + 4 * d3;
        let causal_gf = b02.est_gflops_per_byte
            + (6.0 * ((gopa_added + r * arl_step_params) as f64) / 4.18) / 1e9;
        let s_rev = self.s_rev_infer.max(1) as f64;
        let s_surf = self.s_surf_infer.max(1) as f64;
        let trunk_bi_params =
            (b02.tier3_outer - d3) + b02.tier3_core_unique + gopa_added + bi_sweep_added;
        let biblock_gf = (6.0
            * ((b02.tier1_left as f64) / 1.0
                + s_rev * (trunk_bi_params as f64) / 4.18
                + s_surf * (parallel_surf as f64) / 4.18))
            / 1e9;

        Galois03Breakdown {
            preset_name: self.base.name,
            base_unique_params: b02.unique_total,
            gopa_added_params: gopa_added,
            bi_sweep_added_params: bi_sweep_added,
            parallel_surf_params: parallel_surf,
            arl_added_params: arl_added,
            unique_total_params: unique_total,
            effective_total_params: effective_total,
            o1_stream_state_kib: b02.o1_stream_state_kib,
            zbt_plastic_state_mib: zbt_mib,
            causal_gflops_per_byte: causal_gf,
            biblock_gflops_per_byte: biblock_gf,
        }
    }
}

pub fn print_galois03_spec_table() {
    println!("==============================================================================================================================================");
    println!("  Galois-03 Unified 4-Axis Engine (`2-Tier Plan-A` x `GOPA` x `Bi-UICE Turbo v0.4` x `ZBT` x `ARL`) — RTX 5060 Ti 16GB");
    println!("==============================================================================================================================================");
    println!(
        "  {: <16} | {: >10} | {: >10} | {: >9} | {: >10} | {: >10} | {: >11} | {: >11} | {: >12}",
        "Preset",
        "G02 Base",
        "G03 Unique",
        "+ARL Bus",
        "Eff (R=3)",
        "O(1) Bank",
        "ZBT L2 CMS",
        "Causal GF/B",
        "BiBlock GF/B"
    );
    println!("----------------------------------------------------------------------------------------------------------------------------------------------");
    for sp in [
        SPEC_MICRO,
        SPEC_MINI_8M,
        SPEC_GATE_48M,
        SPEC_BASE_145M,
        SPEC_PRO_385M,
    ] {
        let cfg = Galois03Config::from_spec(sp);
        let bd = cfg.breakdown();
        println!(
            "  {: <16} | {: >8.2}M | {: >8.2}M | {: >+7.1}K | {: >8.2}M | {: >6.1} KiB | {: >7.2} MiB | {: >11.3} | {: >12.3}",
            bd.preset_name,
            (bd.base_unique_params as f64) / 1e6,
            (bd.unique_total_params as f64) / 1e6,
            (bd.arl_added_params as f64) / 1e3,
            (bd.effective_total_params as f64) / 1e6,
            bd.o1_stream_state_kib,
            bd.zbt_plastic_state_mib,
            bd.causal_gflops_per_byte,
            bd.biblock_gflops_per_byte,
        );
    }
    println!("==============================================================================================================================================");
}
