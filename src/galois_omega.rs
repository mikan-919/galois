//! Galois-Omega: Unified All-5 Architecture & Empirical Progressive Ablation Suite
//!
//! Integrates all 5 verified research breakthroughs into ONE end-to-end tokenizer-free
//! hierarchical hybrid model (`GaloisOmegaModel`) backed by `crate::backend` CUDA ops:
//!   - **Idea 5 (Outer Multilingual Shell & Lossless Bottleneck Bypass)**:
//!     Bijective 512-symbol low-byte-first `UBE` transcoder (`Kim 2026`), streaming polynomial
//!     byte-equivalence `FactorEngram` with basis-level contextual gating (`Yang et al. 2026`,
//!     `Lim & Chieu 2026`), and `DEEPMEM` 9-bit invertible bipolar lifting carrier + `R=2`
//!     weight-shared bottleneck refinement (`Khadangi 2026`).
//!   - **Idea 3 (Hybrid Labor Division & Bilateral Ruiz Equilibration)**:
//!     `ShortConv-2 + Q-Split` inductive query filter, strictly causal `mu_h` DC-sink key centering,
//!     Pyramidal Funnel wide-to-global horizon, 4-iteration `Bilateral Ruiz INT8` fast-weight codec,
//!     and `Centered Ruiz 4-bit` KV cache quantization (`Cheng et al. 2026`).
//!   - **Idea 1 (Norm-Decoupled Phase-Householder Recurrence)**:
//!     Elimination of parasitic additive state drift (`Howe 2026`) combined with Semidirect Fourier
//!     planar Givens phase-controlled delta memory (`SFDA`, `Zhang 2026`).
//!   - **Idea 2 (Dual-Delta Value Reorganization & Stiefel-Projected Cubic Tucker Memory)**:
//!     Value-side collision erasure (`Qian et al. 2026`) + Newton-Schulz Stiefel-manifold
//!     asymmetric tensor outer-product associative memory with exact 1-step subspace unlearning
//!     (`Barmase 2026`).
//!   - **Idea 4 (Post-Hoc `GateSight` Cross-Memory Eviction & `FwRT` Content-Gated Slot Revision)**:
//!     Zero-retraining position-free KV eviction driven by live recurrent write/decay/delta-surprise
//!     telemetry with gate-proportional head budgets (`Li, Lou & Li 2026`) and content-gated slot
//!     value revision (`Anokhin et al. 2026`).

use std::f64::consts::{LN_2, PI};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::idea3_hybrid_labor::{quantize_naive_row_int8, BilateralRuizPacket};
use crate::idea5_hnet_ube_factor::{
    bipolar_carrier_to_symbols, causal_shifted_unpack_bwd, causal_shifted_unpack_fwd, decode_ube,
    encode_ube, symbols_to_bipolar_carrier, CarrierLiftStage, CarrierLiftTape, FactorEngram,
    FactorEngramTape, BYTE_VOCAB, UBE_VOCAB,
};
use crate::model::Rng;
use crate::omega_core::{
    clone_buf, query_tucker_core, unlearn_tucker_subspace_1step, ElasticMemoryTelemetry,
    HybridLaborAttn, HybridLaborAttnTape, OmegaFastWeightCore, OmegaFastWeightTape, OmegaParam,
    PostHocKvPolicy, StateCodec, SwiGLUFfn, SwiGLUFfnTape,
};

const EPS_RMS: f32 = 1e-5;

// =============================================================================
// 1. Unified Galois-Omega Configuration & Stage Definitions
// =============================================================================

#[derive(Clone, Debug)]
pub struct OmegaConfig {
    pub name: &'static str,
    pub use_ube: bool,
    pub use_factor_engram: bool,
    pub use_deepmem: bool,
    pub r_bot_steps: usize,
    pub use_labor_div: bool,
    pub use_sfda_norm_decouple: bool,
    pub use_dual_stiefel: bool,

    pub d_local: usize,
    pub h_local: usize,
    pub d_trunk: usize,
    pub h_trunk: usize,
    pub stiefel_rk: usize,
    pub carrier_bits: usize,
    pub engram_basis_s: usize,
    pub engram_banks: usize,
    pub engram_slots: usize,
    pub engram_l1: f32,
}

impl OmegaConfig {
    pub fn vocab_size(&self) -> usize {
        if self.use_ube {
            UBE_VOCAB
        } else {
            BYTE_VOCAB
        }
    }

    pub fn stage0_base_hybrid() -> Self {
        Self {
            name: "Stage0_Base_Hybrid",
            use_ube: false,
            use_factor_engram: false,
            use_deepmem: false,
            r_bot_steps: 1,
            use_labor_div: false,
            use_sfda_norm_decouple: false,
            use_dual_stiefel: false,
            d_local: 64,
            h_local: 2,
            d_trunk: 64,
            h_trunk: 2,
            stiefel_rk: 4,
            carrier_bits: 9,
            engram_basis_s: 24,
            engram_banks: 2,
            engram_slots: 512,
            engram_l1: 1e-3,
        }
    }

    pub fn stage1_plus_idea5() -> Self {
        let mut c = Self::stage0_base_hybrid();
        c.name = "Stage1_+Idea5_UBE_Factor_DeepMem";
        c.use_ube = true;
        c.use_factor_engram = true;
        c.use_deepmem = true;
        c.r_bot_steps = 2;
        c
    }

    pub fn stage2_plus_idea3_arch() -> Self {
        let mut c = Self::stage1_plus_idea5();
        c.name = "Stage2_+Idea3_SC2_QSplit_MuH_Funnel";
        c.use_labor_div = true;
        c
    }

    pub fn stage3_plus_idea1_sfda() -> Self {
        let mut c = Self::stage2_plus_idea3_arch();
        c.name = "Stage3_+Idea1_NormDecoupled_SFDA";
        c.use_sfda_norm_decouple = true;
        c
    }

    pub fn stage4_full_omega() -> Self {
        let mut c = Self::stage3_plus_idea1_sfda();
        c.name = "Stage4_+Idea2_DualDelta_StiefelTucker";
        c.use_dual_stiefel = true;
        c
    }
}

// =============================================================================
// 2. Pair Packing Helpers (with optional DEEPMEM Lifting Carrier [c0, delta0])
// =============================================================================

fn pack_pairs_fwd(
    h_fine: &Buf,
    car_opt: Option<(&Buf, &Buf, usize)>,
    batch: usize,
    t_coarse: usize,
    d_loc: usize,
) -> (Buf, usize) {
    let hv = h_fine.to_vec();
    let t_fine = 2 * t_coarse;
    if let Some((c0, d0, d_c)) = car_opt {
        let cv = c0.to_vec();
        let dv = d0.to_vec();
        let out_dim = 2 * d_loc + 2 * d_c;
        let mut out = vec![0.0f32; batch * t_coarse * out_dim];
        for b in 0..batch {
            for j in 0..t_coarse {
                let dst = (b * t_coarse + j) * out_dim;
                let e_off = (b * t_fine + 2 * j) * d_loc;
                let o_off = (b * t_fine + 2 * j + 1) * d_loc;
                let c_off = (b * t_coarse + j) * d_c;
                out[dst..dst + d_loc].copy_from_slice(&hv[e_off..e_off + d_loc]);
                out[dst + d_loc..dst + 2 * d_loc].copy_from_slice(&hv[o_off..o_off + d_loc]);
                out[dst + 2 * d_loc..dst + 2 * d_loc + d_c]
                    .copy_from_slice(&cv[c_off..c_off + d_c]);
                out[dst + 2 * d_loc + d_c..dst + out_dim]
                    .copy_from_slice(&dv[c_off..c_off + d_c]);
            }
        }
        (Buf::from_slice(&out), out_dim)
    } else {
        let out_dim = 2 * d_loc;
        let mut out = vec![0.0f32; batch * t_coarse * out_dim];
        for b in 0..batch {
            for j in 0..t_coarse {
                let dst = (b * t_coarse + j) * out_dim;
                let e_off = (b * t_fine + 2 * j) * d_loc;
                let o_off = (b * t_fine + 2 * j + 1) * d_loc;
                out[dst..dst + d_loc].copy_from_slice(&hv[e_off..e_off + d_loc]);
                out[dst + d_loc..dst + 2 * d_loc].copy_from_slice(&hv[o_off..o_off + d_loc]);
            }
        }
        (Buf::from_slice(&out), out_dim)
    }
}

fn pack_pairs_bwd(
    dpacked: &Buf,
    has_car: bool,
    d_c: usize,
    batch: usize,
    t_coarse: usize,
    d_loc: usize,
) -> (Buf, Option<(Buf, Buf)>) {
    let dp = dpacked.to_vec();
    let t_fine = 2 * t_coarse;
    let mut dh = vec![0.0f32; batch * t_fine * d_loc];
    if has_car {
        let in_dim = 2 * d_loc + 2 * d_c;
        let mut dc0 = vec![0.0f32; batch * t_coarse * d_c];
        let mut dd0 = vec![0.0f32; batch * t_coarse * d_c];
        for b in 0..batch {
            for j in 0..t_coarse {
                let src = (b * t_coarse + j) * in_dim;
                let e_off = (b * t_fine + 2 * j) * d_loc;
                let o_off = (b * t_fine + 2 * j + 1) * d_loc;
                let c_off = (b * t_coarse + j) * d_c;
                dh[e_off..e_off + d_loc].copy_from_slice(&dp[src..src + d_loc]);
                dh[o_off..o_off + d_loc].copy_from_slice(&dp[src + d_loc..src + 2 * d_loc]);
                dc0[c_off..c_off + d_c]
                    .copy_from_slice(&dp[src + 2 * d_loc..src + 2 * d_loc + d_c]);
                dd0[c_off..c_off + d_c].copy_from_slice(&dp[src + 2 * d_loc + d_c..src + in_dim]);
            }
        }
        (
            Buf::from_slice(&dh),
            Some((Buf::from_slice(&dc0), Buf::from_slice(&dd0))),
        )
    } else {
        let in_dim = 2 * d_loc;
        for b in 0..batch {
            for j in 0..t_coarse {
                let src = (b * t_coarse + j) * in_dim;
                let e_off = (b * t_fine + 2 * j) * d_loc;
                let o_off = (b * t_fine + 2 * j + 1) * d_loc;
                dh[e_off..e_off + d_loc].copy_from_slice(&dp[src..src + d_loc]);
                dh[o_off..o_off + d_loc].copy_from_slice(&dp[src + d_loc..src + 2 * d_loc]);
            }
        }
        (Buf::from_slice(&dh), None)
    }
}

fn concat_c_delta(c0: &Buf, d0: &Buf, rows: usize, d_c: usize) -> Buf {
    let cv = c0.to_vec();
    let dv = d0.to_vec();
    let mut out = vec![0.0f32; rows * 2 * d_c];
    for r in 0..rows {
        out[r * 2 * d_c..r * 2 * d_c + d_c].copy_from_slice(&cv[r * d_c..(r + 1) * d_c]);
        out[r * 2 * d_c + d_c..(r + 1) * 2 * d_c].copy_from_slice(&dv[r * d_c..(r + 1) * d_c]);
    }
    Buf::from_slice(&out)
}

fn split_c_delta(dcat: &Buf, rows: usize, d_c: usize) -> (Buf, Buf) {
    let v = dcat.to_vec();
    let mut dc = vec![0.0f32; rows * d_c];
    let mut dd = vec![0.0f32; rows * d_c];
    for r in 0..rows {
        dc[r * d_c..(r + 1) * d_c].copy_from_slice(&v[r * 2 * d_c..r * 2 * d_c + d_c]);
        dd[r * d_c..(r + 1) * d_c].copy_from_slice(&v[r * 2 * d_c + d_c..(r + 1) * 2 * d_c]);
    }
    (Buf::from_slice(&dc), Buf::from_slice(&dd))
}

fn scale_buf(x: &Buf, alpha: f32) -> Buf {
    let z = Buf::zeros(x.len());
    backend::axpy(&z, x, alpha)
}

// =============================================================================
// 3. Unified GaloisOmegaModel (End-to-End Forward, Backward & Post-Hoc Elastic)
// =============================================================================

pub struct GaloisOmegaModel {
    pub cfg: OmegaConfig,
    pub w_emb: OmegaParam,
    pub enc_attn: HybridLaborAttn,
    pub lift0: Option<CarrierLiftStage>,
    pub w_down: OmegaParam,
    pub w_car_bot: Option<OmegaParam>,
    pub trunk_core: OmegaFastWeightCore,
    pub trunk_attn: HybridLaborAttn,
    pub w_up: OmegaParam,
    pub w_car_dec: Option<OmegaParam>,
    pub dec_ffn: SwiGLUFfn,
    pub factor_engram: Option<FactorEngram>,
    pub final_norm: OmegaParam,
    pub lm_head: OmegaParam,
}

pub struct GaloisOmegaTape {
    pub tokens: Vec<usize>,
    pub enc_tape: HybridLaborAttnTape,
    pub h_enc0: Buf,
    pub car_info: Option<(Buf, CarrierLiftTape, Buf)>, // (k0, lift_tape, cat_c0_d0)
    pub packed0: Buf,
    pub pack0_dim: usize,
    pub rec_tapes: Vec<OmegaFastWeightTape>,
    pub attn_tapes: Vec<HybridLaborAttnTape>,
    pub z_final: Buf,
    pub h_dec_in: Buf,
    pub dec_ffn_tape: SwiGLUFfnTape,
    pub engram_tape: Option<FactorEngramTape>,
    pub h_dec_out: Buf,
    pub h_final: Buf,
}

impl GaloisOmegaModel {
    pub fn new(cfg: OmegaConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let vocab = cfg.vocab_size();
        let d_loc = cfg.d_local;
        let d_bot = cfg.d_trunk;
        let d_c = cfg.carrier_bits;

        let w_emb = OmegaParam::normal(&mut rng, vocab * d_loc, 0.04);

        // Idea 3 Pyramidal Funnel + Galois SWA+NoPE Hybrid Labor Division:
        // Early fine layer uses RoPE + wide local window (W=32) for local syntax/code grammar,
        // while compressed trunk overflow KV bank uses position-free NoPE content addressing for OOD extrapolation!
        let w_early = if cfg.use_labor_div {
            Some(32)
        } else {
            Some(12)
        };
        let enc_attn = HybridLaborAttn::new(
            d_loc,
            cfg.h_local,
            2 * d_loc,
            w_early,
            cfg.use_labor_div,
            true,
            &mut rng,
        );

        let (lift0, pack_dim, w_car_bot, w_car_dec) = if cfg.use_deepmem {
            let l0 = CarrierLiftStage::new(d_c, 2 * d_c, 0.08, &mut rng);
            let pdim = 2 * d_loc + 2 * d_c;
            let wcb = OmegaParam::normal(&mut rng, d_bot * (2 * d_c), 0.05);
            let wcd = OmegaParam::normal(&mut rng, d_loc * d_c, 0.05);
            (Some(l0), pdim, Some(wcb), Some(wcd))
        } else {
            (None, 2 * d_loc, None, None)
        };

        let w_down = OmegaParam::normal(&mut rng, d_bot * pack_dim, 1.0 / (pack_dim as f32).sqrt());

        let trunk_core = OmegaFastWeightCore::new(
            d_bot,
            cfg.h_trunk,
            cfg.stiefel_rk,
            2 * d_bot,
            cfg.use_labor_div,
            cfg.use_sfda_norm_decouple,
            cfg.use_dual_stiefel,
            &mut rng,
        );

        // Coupled trunk attention: position-free NoPE causal overflow KV bank when Labor Division is enabled (else narrow W=6)
        let w_trunk_attn = if cfg.use_labor_div { None } else { Some(6) };
        let trunk_attn = HybridLaborAttn::new(
            d_bot,
            cfg.h_trunk,
            2 * d_bot,
            w_trunk_attn,
            cfg.use_labor_div,
            !cfg.use_labor_div,
            &mut rng,
        );

        let w_up = OmegaParam::normal(&mut rng, (2 * d_loc) * d_bot, 1.0 / (d_bot as f32).sqrt());
        let dec_ffn = SwiGLUFfn::new(d_loc, 2 * d_loc, &mut rng);

        let factor_engram = if cfg.use_factor_engram {
            Some(FactorEngram::new(
                d_loc,
                cfg.engram_basis_s,
                cfg.engram_banks,
                cfg.engram_slots,
                cfg.engram_l1,
                &mut rng,
            ))
        } else {
            None
        };

        let final_norm = OmegaParam::ones(d_loc);
        let lm_head = OmegaParam::normal(&mut rng, vocab * d_loc, 1.0 / (d_loc as f32).sqrt());

        Self {
            cfg,
            w_emb,
            enc_attn,
            lift0,
            w_down,
            w_car_bot,
            trunk_core,
            trunk_attn,
            w_up,
            w_car_dec,
            dec_ffn,
            factor_engram,
            final_norm,
            lm_head,
        }
    }

    pub fn num_params(&self) -> usize {
        self.w_emb.len()
            + self.enc_attn.num_params()
            + self.lift0.as_ref().map(|l| l.num_params()).unwrap_or(0)
            + self.w_down.len()
            + self.w_car_bot.as_ref().map(|p| p.len()).unwrap_or(0)
            + self.trunk_core.num_params()
            + self.trunk_attn.num_params()
            + self.w_up.len()
            + self.w_car_dec.as_ref().map(|p| p.len()).unwrap_or(0)
            + self.dec_ffn.num_params()
            + self
                .factor_engram
                .as_ref()
                .map(|f| f.num_params())
                .unwrap_or(0)
            + self.final_norm.len()
            + self.lm_head.len()
    }

    pub fn fnv1a_checksum(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        h = self.w_emb.fnv1a_update(h);
        h = self.enc_attn.fnv1a_update(h);
        h = self.w_down.fnv1a_update(h);
        if let Some(p) = &self.w_car_bot {
            h = p.fnv1a_update(h);
        }
        h = self.trunk_core.fnv1a_update(h);
        h = self.trunk_attn.fnv1a_update(h);
        h = self.w_up.fnv1a_update(h);
        if let Some(p) = &self.w_car_dec {
            h = p.fnv1a_update(h);
        }
        h = self.dec_ffn.fnv1a_update(h);
        h = self.final_norm.fnv1a_update(h);
        self.lm_head.fnv1a_update(h)
    }

    pub fn zero_grad(&mut self) {
        self.w_emb.zero_grad();
        self.enc_attn.zero_grad();
        if let Some(l) = &mut self.lift0 {
            l.zero_grad();
        }
        self.w_down.zero_grad();
        if let Some(p) = &mut self.w_car_bot {
            p.zero_grad();
        }
        self.trunk_core.zero_grad();
        self.trunk_attn.zero_grad();
        self.w_up.zero_grad();
        if let Some(p) = &mut self.w_car_dec {
            p.zero_grad();
        }
        self.dec_ffn.zero_grad();
        if let Some(f) = &mut self.factor_engram {
            f.zero_grad();
        }
        self.final_norm.zero_grad();
        self.lm_head.zero_grad();
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, step: usize, max_grad_norm: f32) {
        let mut grefs: Vec<&Buf> = Vec::with_capacity(64);
        grefs.push(&self.w_emb.g);
        self.enc_attn.collect_grad_refs(&mut grefs);
        if let Some(l) = &self.lift0 {
            l.collect_grad_refs(&mut grefs);
        }
        grefs.push(&self.w_down.g);
        if let Some(p) = &self.w_car_bot {
            grefs.push(&p.g);
        }
        self.trunk_core.collect_grad_refs(&mut grefs);
        self.trunk_attn.collect_grad_refs(&mut grefs);
        grefs.push(&self.w_up.g);
        if let Some(p) = &self.w_car_dec {
            grefs.push(&p.g);
        }
        self.dec_ffn.collect_grad_refs(&mut grefs);
        if let Some(f) = &self.factor_engram {
            f.collect_grad_refs(&mut grefs);
        }
        grefs.push(&self.final_norm.g);
        grefs.push(&self.lm_head.g);

        let gnorm = backend::global_grad_norm(&grefs, 1.0);
        let gscale = if gnorm > max_grad_norm && gnorm > 0.0 {
            max_grad_norm / gnorm
        } else {
            1.0
        };

        self.w_emb.step_opt(lr, wd, step, gscale);
        self.enc_attn.step_opt(lr, wd, step, gscale);
        if let Some(l) = &mut self.lift0 {
            l.step_opt(lr, wd, step, gscale);
        }
        self.w_down.step_opt(lr, wd, step, gscale);
        if let Some(p) = &mut self.w_car_bot {
            p.step_opt(lr, wd, step, gscale);
        }
        self.trunk_core.step_opt(lr, wd, step, gscale);
        self.trunk_attn.step_opt(lr, wd, step, gscale);
        self.w_up.step_opt(lr, wd, step, gscale);
        if let Some(p) = &mut self.w_car_dec {
            p.step_opt(lr, wd, step, gscale);
        }
        self.dec_ffn.step_opt(lr, wd, step, gscale);
        if let Some(f) = &mut self.factor_engram {
            f.step_opt(lr, wd, step, gscale);
        }
        self.final_norm.step_opt(lr, 0.0, step, gscale);
        self.lm_head.step_opt(lr, wd, step, gscale);
    }

    pub fn forward_full(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
        state_codec: StateCodec,
        kv_policy: PostHocKvPolicy,
        mut telem: Option<&mut ElasticMemoryTelemetry>,
    ) -> (Buf, f32, GaloisOmegaTape) {
        assert_eq!(tokens.len(), batch * seq_len);
        assert_eq!(seq_len % 2, 0, "GaloisOmega 2:1 shell requires even seq_len");
        let rows_f = batch * seq_len;
        let t_coarse = seq_len / 2;
        let rows_c = batch * t_coarse;
        let d_loc = self.cfg.d_local;
        let d_bot = self.cfg.d_trunk;
        let d_c = self.cfg.carrier_bits;

        let x0 = backend::embed_lookup(&self.w_emb.w, tokens, d_loc);
        let (h_enc0, enc_tape) = self.enc_attn.forward(
            &x0,
            batch,
            seq_len,
            PostHocKvPolicy::FullFp32,
            None,
            None,
        );

        let (packed0, pack0_dim, z_init, car_info) = if self.cfg.use_deepmem {
            let k0 = symbols_to_bipolar_carrier(tokens, d_c);
            let l0 = self.lift0.as_ref().unwrap();
            let (c0, delta0, lift_tape) = l0.forward_lift(&k0, batch, seq_len);
            let (pk, pdim) =
                pack_pairs_fwd(&h_enc0, Some((&c0, &delta0, d_c)), batch, t_coarse, d_loc);
            let cat_cd = concat_c_delta(&c0, &delta0, rows_c, d_c);
            let z0 = backend::linear(
                &cat_cd,
                &self.w_car_bot.as_ref().unwrap().w,
                rows_c,
                2 * d_c,
                d_bot,
            );
            (pk, pdim, z0, Some((k0, lift_tape, cat_cd)))
        } else {
            let (pk, pdim) = pack_pairs_fwd(&h_enc0, None, batch, t_coarse, d_loc);
            (pk, pdim, Buf::zeros(rows_c * d_bot), None)
        };

        let b_bot = backend::linear(&packed0, &self.w_down.w, rows_c, pack0_dim, d_bot);

        // R-step Weight-Shared Unified Trunk (OmegaFastWeightCore -> Coupled HybridLaborAttn)
        let mut z_cur = z_init;
        let mut rec_tapes = Vec::with_capacity(self.cfg.r_bot_steps);
        let mut attn_tapes = Vec::with_capacity(self.cfg.r_bot_steps);

        for r in 0..self.cfg.r_bot_steps {
            let s_in = backend::axpy(&b_bot, &z_cur, 1.0);
            let count_telem = r + 1 == self.cfg.r_bot_steps;
            let (h_rec, rec_sigs, rec_tp) = if count_telem {
                self.trunk_core.forward(
                    &s_in,
                    batch,
                    t_coarse,
                    state_codec,
                    telem.as_deref_mut(),
                )
            } else {
                self.trunk_core
                    .forward(&s_in, batch, t_coarse, state_codec, None)
            };
            let (delta_z, attn_tp) = if count_telem {
                self.trunk_attn.forward(
                    &h_rec,
                    batch,
                    t_coarse,
                    kv_policy,
                    Some(&rec_sigs),
                    telem.as_deref_mut(),
                )
            } else {
                self.trunk_attn
                    .forward(&h_rec, batch, t_coarse, kv_policy, Some(&rec_sigs), None)
            };
            z_cur = backend::axpy(&z_cur, &delta_z, 0.5);
            rec_tapes.push(rec_tp);
            attn_tapes.push(attn_tp);
        }

        // Strictly causal shifted super-resolution unpacking (T/2 -> T)
        let p_lr = backend::linear(&z_cur, &self.w_up.w, rows_c, d_bot, 2 * d_loc);
        let u_fine = causal_shifted_unpack_fwd(&p_lr, batch, t_coarse, d_loc);
        let mut h_dec_in = backend::axpy(&h_enc0, &u_fine, 1.0);
        if let (Some(wcd), Some((k0, _, _))) = (&self.w_car_dec, &car_info) {
            let car_fine = backend::linear(k0, &wcd.w, rows_f, d_c, d_loc);
            h_dec_in = backend::axpy(&h_dec_in, &car_fine, 1.0);
        }

        let (h_dec_mid, dec_ffn_tape) = self.dec_ffn.forward(&h_dec_in, rows_f);
        let (h_dec_out, aux_l1, engram_tape) = if let Some(fe) = &self.factor_engram {
            let (o, l1, _sp, tp) = fe.forward(&h_dec_mid, tokens, batch, seq_len);
            (o, l1, Some(tp))
        } else {
            (h_dec_mid, 0.0, None)
        };

        let h_final = backend::rmsnorm(&h_dec_out, &self.final_norm.w, rows_f, d_loc, EPS_RMS);
        let logits = backend::linear(
            &h_final,
            &self.lm_head.w,
            rows_f,
            d_loc,
            self.cfg.vocab_size(),
        );

        let tape = GaloisOmegaTape {
            tokens: tokens.to_vec(),
            enc_tape,
            h_enc0,
            car_info,
            packed0,
            pack0_dim,
            rec_tapes,
            attn_tapes,
            z_final: z_cur,
            h_dec_in,
            dec_ffn_tape,
            engram_tape,
            h_dec_out,
            h_final,
        };
        (logits, aux_l1, tape)
    }

    pub fn backward(
        &mut self,
        dlogits: &Buf,
        tape: &GaloisOmegaTape,
        batch: usize,
        seq_len: usize,
    ) {
        let rows_f = batch * seq_len;
        let t_coarse = seq_len / 2;
        let rows_c = batch * t_coarse;
        let d_loc = self.cfg.d_local;
        let d_bot = self.cfg.d_trunk;
        let d_c = self.cfg.carrier_bits;
        let vocab = self.cfg.vocab_size();

        let dh_final = backend::linear_backward(
            dlogits,
            &tape.h_final,
            &self.lm_head.w,
            &mut self.lm_head.g,
            rows_f,
            d_loc,
            vocab,
        );
        let dh_dec_out = backend::rmsnorm_backward(
            &tape.h_dec_out,
            &self.final_norm.w,
            &dh_final,
            &mut self.final_norm.g,
            rows_f,
            d_loc,
            EPS_RMS,
        );

        let dh_dec_mid = if let (Some(fe), Some(fe_tp)) = (&mut self.factor_engram, &tape.engram_tape)
        {
            fe.backward(&dh_dec_out, fe_tp, batch, seq_len)
        } else {
            dh_dec_out
        };

        let dh_dec_in = self.dec_ffn.backward(&dh_dec_mid, &tape.dec_ffn_tape, rows_f);

        if let (Some(wcd), Some((k0, _, _))) = (&mut self.w_car_dec, &tape.car_info) {
            let _dk0_unused = backend::linear_backward(
                &dh_dec_in,
                k0,
                &wcd.w,
                &mut wcd.g,
                rows_f,
                d_c,
                d_loc,
            );
        }

        let mut dh_enc0 = clone_buf(&dh_dec_in);
        let dp_lr = causal_shifted_unpack_bwd(&dh_dec_in, batch, t_coarse, d_loc);
        let mut dz_cur = backend::linear_backward(
            &dp_lr,
            &tape.z_final,
            &self.w_up.w,
            &mut self.w_up.g,
            rows_c,
            d_bot,
            2 * d_loc,
        );

        // Reverse R-step Weight-Shared Unified Trunk
        let mut db_bot = Buf::zeros(rows_c * d_bot);
        for r in (0..self.cfg.r_bot_steps).rev() {
            let ddelta = scale_buf(&dz_cur, 0.5);
            let dh_rec =
                self.trunk_attn
                    .backward(&ddelta, &tape.attn_tapes[r], batch, t_coarse);
            let ds_in =
                self.trunk_core
                    .backward(&dh_rec, &tape.rec_tapes[r], batch, t_coarse);
            db_bot = backend::axpy(&db_bot, &ds_in, 1.0);
            dz_cur = backend::axpy(&dz_cur, &ds_in, 1.0);
        }

        let dpacked0 = backend::linear_backward(
            &db_bot,
            &tape.packed0,
            &self.w_down.w,
            &mut self.w_down.g,
            rows_c,
            tape.pack0_dim,
            d_bot,
        );

        let (dh_from_pack, car_grads_opt) = pack_pairs_bwd(
            &dpacked0,
            self.cfg.use_deepmem,
            d_c,
            batch,
            t_coarse,
            d_loc,
        );
        dh_enc0 = backend::axpy(&dh_enc0, &dh_from_pack, 1.0);

        if let (Some(l0), Some(wcb), Some((_, lift_tp, cat_cd)), Some((mut dc0, mut dd0))) = (
            &mut self.lift0,
            &mut self.w_car_bot,
            &tape.car_info,
            car_grads_opt,
        ) {
            let dcat = backend::linear_backward(
                &dz_cur,
                cat_cd,
                &wcb.w,
                &mut wcb.g,
                rows_c,
                2 * d_c,
                d_bot,
            );
            let (dc_from_bot, dd_from_bot) = split_c_delta(&dcat, rows_c, d_c);
            dc0 = backend::axpy(&dc0, &dc_from_bot, 1.0);
            dd0 = backend::axpy(&dd0, &dd_from_bot, 1.0);
            let _dk0 = l0.backward_lift(&dc0, &dd0, lift_tp, batch, seq_len);
        }

        let dx0 = self
            .enc_attn
            .backward(&dh_enc0, &tape.enc_tape, batch, seq_len);
        backend::embed_backward(&dx0, &tape.tokens, &mut self.w_emb.g, d_loc);
    }

    pub fn forward_backward_batch(
        &mut self,
        x_toks: &[usize],
        y_toks: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> f32 {
        let rows = batch * seq_len;
        let vocab = self.cfg.vocab_size();
        let (logits, aux_l1, tape) = self.forward_full(
            x_toks,
            batch,
            seq_len,
            StateCodec::Fp32,
            PostHocKvPolicy::FullFp32,
            None,
        );
        let (ce_loss, dlogits) = backend::cross_entropy(&logits, y_toks, rows, vocab);
        self.backward(&dlogits, &tape, batch, seq_len);
        ce_loss + aux_l1
    }

    /// Answer-focused cross-entropy supervision for multi-capability diagnostic training:
    /// gives primary weight `1.0` to every query-answer step where `x_toks[r] == b'='`
    /// and auxiliary weight `prefix_w` across context tokens so key/value embeddings form cleanly.
    pub fn forward_backward_query_focused(
        &mut self,
        x_toks: &[usize],
        y_toks: &[usize],
        batch: usize,
        seq_len: usize,
        prefix_w: f32,
    ) -> f32 {
        let rows = batch * seq_len;
        let vocab = self.cfg.vocab_size();
        let (logits, aux_l1, tape) = self.forward_full(
            x_toks,
            batch,
            seq_len,
            StateCodec::Fp32,
            PostHocKvPolicy::FullFp32,
            None,
        );
        let lv = logits.to_vec();
        let mut dlog = vec![0.0f32; rows * vocab];
        let mut ans_loss = 0.0f32;

        let eq_tok = b'=' as usize;
        let n_eq = x_toks.iter().filter(|&&x| x == eq_tok).count().max(1) as f32;
        let n_ctx = (rows as f32 - n_eq).max(1.0);

        for r in 0..rows {
            let is_ans = x_toks[r] == eq_tok;
            let w = if is_ans {
                1.0 / n_eq
            } else {
                prefix_w / n_ctx
            };
            let row = &lv[r * vocab..(r + 1) * vocab];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0.0f32;
            for &val in row {
                s += (val - mx).exp();
            }
            let inv_s = 1.0 / s;
            let tgt = y_toks[r];
            if is_ans {
                ans_loss += ((mx + s.ln()) - row[tgt]) / n_eq;
            }
            let out_r = &mut dlog[r * vocab..(r + 1) * vocab];
            for v in 0..vocab {
                let p = (row[v] - mx).exp() * inv_s;
                out_r[v] = w * (p - if v == tgt { 1.0 } else { 0.0 });
            }
        }
        let dlogits = Buf::from_slice(&dlog);
        self.backward(&dlogits, &tape, batch, seq_len);
        ans_loss + aux_l1
    }
}

// =============================================================================
// 4. Galois Rigor Verification Suite (All 5 Integrated Mechanisms)
// =============================================================================

#[derive(Clone, Debug)]
pub struct OmegaRigorReport {
    pub ube_roundtrip_errors: usize,
    pub ube_ja_symbol_reduction_pct: f64,
    pub deepmem_lift_max_diff: f32,
    pub deepmem_carrier_bit_errors: usize,
    pub stiefel_max_ortho_err: f64,
    pub causality_fp32_max_prefix_diff: f32,
    pub causality_posthoc_max_prefix_diff: f32,
    pub fd_grad_max_rel_err: f32,
    pub unlearn_erased_residual: f64,
    pub unlearn_bystander_cos: f64,
    pub ruiz_int8_weak_tail_err_pct: f32,
    pub row_int8_weak_tail_err_pct: f32,
}

pub fn verify_omega_rigor() -> OmegaRigorReport {
    backend::set_tf32(false);

    // 1. UBE Bijective Transcoder on Multilingual + Code + Real Corpus
    let ja_sample = "Galois-Omega統合検証：直交ハウスホルダー位相記憶と双対デルタ則・Stiefel多様体テンソル積によりゼロ依存Rustで完全因果推論を実現する。";
    let code_sample = "pub fn lift(e: f32, o: f32) -> (f32, f32) { (e + 0.5 * o, o - e) } // 🚀🌌\n";
    let mut samples = vec![ja_sample.to_string(), code_sample.to_string()];
    if Path::new("/home/nixos/.hyph/data/val.bin").exists() {
        let raw = read_valid_utf8_slice("/home/nixos/.hyph/data/val.bin", 4096, 1024);
        samples.push(raw);
    }
    let mut ube_err = 0usize;
    for s in &samples {
        let syms = encode_ube(s);
        let dec = decode_ube(&syms).expect("UBE decode");
        if dec != s.as_bytes() {
            ube_err += 1;
        }
    }
    assert_eq!(ube_err, 0, "UBE roundtrip mismatch");
    let ja_syms = encode_ube(ja_sample);
    let ja_red_pct =
        100.0 * (1.0 - (ja_syms.len() as f64) / (ja_sample.as_bytes().len() as f64));

    // 2. DEEPMEM 9-bit Bipolar Lifting Exact Invertibility + Stiefel Orthogonality
    let mut cfg = OmegaConfig::stage4_full_omega();
    cfg.d_local = 64;
    cfg.h_local = 2;
    cfg.d_trunk = 64;
    cfg.h_trunk = 2;
    cfg.stiefel_rk = 4;
    cfg.engram_basis_s = 16;
    cfg.engram_slots = 64;
    let model = GaloisOmegaModel::new(cfg.clone(), 20261212);

    let test_toks: Vec<usize> = (0..64).map(|i| (i * 37 + 13) % UBE_VOCAB).collect();
    let k0 = symbols_to_bipolar_carrier(&test_toks, cfg.carrier_bits);
    let l0 = model.lift0.as_ref().unwrap();
    let (c0, d0, _) = l0.forward_lift(&k0, 2, 32);
    let k0_rec = l0.inverse_lift(&c0, &d0, 2, 32);
    let k0_v = k0.to_vec();
    let k0_rv = k0_rec.to_vec();
    let lift_diff = k0_v
        .iter()
        .zip(k0_rv.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let rec_syms = bipolar_carrier_to_symbols(&k0_rv, cfg.carrier_bits);
    let bit_errs = test_toks
        .iter()
        .zip(rec_syms.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        lift_diff < 1e-5 && bit_errs == 0,
        "DEEPMEM carrier invertibility failed: diff={:.3e}, errs={}",
        lift_diff,
        bit_errs
    );

    let stiefel_ortho = model.trunk_core.max_stiefel_ortho_error();
    assert!(
        stiefel_ortho < 1e-5,
        "Stiefel orthogonality error too high: {:.3e}",
        stiefel_ortho
    );

    // 3. Exhaustive Future-Perturbation Causality Check (Full FP32 AND Stage 5 Post-Hoc Mode!)
    let b_c = 2usize;
    let t_c = 24usize;
    let mut seq1 = vec![0usize; b_c * t_c];
    for i in 0..seq1.len() {
        seq1[i] = (i * 53 + 7) % UBE_VOCAB;
    }
    let mut seq2 = seq1.clone();
    let split_t = 12usize;
    for b in 0..b_c {
        for t in split_t..t_c {
            seq2[b * t_c + t] = (seq2[b * t_c + t] + 199) % UBE_VOCAB;
        }
    }

    let (log1, _, _) = model.forward_full(
        &seq1,
        b_c,
        t_c,
        StateCodec::Fp32,
        PostHocKvPolicy::FullFp32,
        None,
    );
    let (log2, _, _) = model.forward_full(
        &seq2,
        b_c,
        t_c,
        StateCodec::Fp32,
        PostHocKvPolicy::FullFp32,
        None,
    );
    let l1v = log1.to_vec();
    let l2v = log2.to_vec();
    let mut max_pre_fp32 = 0.0f32;
    for b in 0..b_c {
        for t in 0..split_t {
            let off = (b * t_c + t) * UBE_VOCAB;
            for v in 0..UBE_VOCAB {
                max_pre_fp32 = max_pre_fp32.max((l1v[off + v] - l2v[off + v]).abs());
            }
        }
    }
    assert!(
        max_pre_fp32 < 1e-5,
        "Galois-Omega FP32 causality leak: {:.3e}",
        max_pre_fp32
    );

    let ph_pol = PostHocKvPolicy::GateSightFwRtRuiz4b {
        keep_ratio: 0.35,
        rev_cos_thresh: 0.65,
    };
    let (pl1, _, _) = model.forward_full(
        &seq1,
        b_c,
        t_c,
        StateCodec::BilateralRuizInt8,
        ph_pol,
        None,
    );
    let (pl2, _, _) = model.forward_full(
        &seq2,
        b_c,
        t_c,
        StateCodec::BilateralRuizInt8,
        ph_pol,
        None,
    );
    let pl1v = pl1.to_vec();
    let pl2v = pl2.to_vec();
    let mut max_pre_ph = 0.0f32;
    for b in 0..b_c {
        for t in 0..split_t {
            let off = (b * t_c + t) * UBE_VOCAB;
            for v in 0..UBE_VOCAB {
                max_pre_ph = max_pre_ph.max((pl1v[off + v] - pl2v[off + v]).abs());
            }
        }
    }
    assert!(
        max_pre_ph < 1e-5,
        "Galois-Omega Post-Hoc GateSight+Ruiz causality leak: {:.3e}",
        max_pre_ph
    );

    // 4. End-to-End Central Finite-Difference Gradient Check Across ALL 5 Subsystems Simultaneously
    let b_g = 2usize;
    let t_g = 12usize;
    let x_g: Vec<usize> = (0..(b_g * t_g)).map(|i| (i * 29 + 5) % UBE_VOCAB).collect();
    let y_g: Vec<usize> = (0..(b_g * t_g))
        .map(|i| (i * 31 + 11) % UBE_VOCAB)
        .collect();

    let mut cfg_fd = cfg.clone();
    cfg_fd.engram_l1 = 1e-3;
    let mut m_fd = GaloisOmegaModel::new(cfg_fd.clone(), 919);
    m_fd.zero_grad();
    let _loss0 = m_fd.forward_backward_batch(&x_g, &y_g, b_g, t_g);

    let eval_perturbed = |mutator: &dyn Fn(&mut GaloisOmegaModel, f32), delta: f32| -> f64 {
        let mut m = GaloisOmegaModel::new(cfg_fd.clone(), 919);
        mutator(&mut m, delta);
        let (logits, aux_l1, _) = m.forward_full(
            &x_g,
            b_g,
            t_g,
            StateCodec::Fp32,
            PostHocKvPolicy::FullFp32,
            None,
        );
        let lv = logits.to_vec();
        let rows = b_g * t_g;
        let mut ce_sum = 0.0f64;
        for r in 0..rows {
            let row = &lv[r * UBE_VOCAB..(r + 1) * UBE_VOCAB];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut s = 0.0f64;
            for &val in row {
                s += ((val as f64) - mx).exp();
            }
            ce_sum += (mx + s.ln()) - (row[y_g[r]] as f64);
        }
        (ce_sum / (rows as f64)) + (aux_l1 as f64)
    };

    let eps = 3e-3f32;
    let mut max_rel = 0.0f32;
    let mut check_param =
        |label: &str, analytic: f32, mutator: &dyn Fn(&mut GaloisOmegaModel, f32)| {
            let lp = eval_perturbed(mutator, eps);
            let lm = eval_perturbed(mutator, -eps);
            let num = ((lp - lm) / (2.0 * (eps as f64))) as f32;
            let rel = (analytic - num).abs() / analytic.abs().max(num.abs()).max(1e-3);
            assert!(
                rel < 1.5e-2,
                "FD grad mismatch on {}: analytic={:.6e}, numeric={:.6e}, rel={:.3e}",
                label,
                analytic,
                num,
                rel
            );
            if rel > max_rel {
                max_rel = rel;
            }
        };

    // Probe across every integrated module in the full R=2 graph
    check_param(
        "enc_attn.sc2_q_w[2]",
        m_fd.enc_attn.sc2_q_w.as_ref().unwrap().g.to_vec()[2],
        &|m, d| {
            let p = m.enc_attn.sc2_q_w.as_mut().unwrap();
            let mut v = p.w.to_vec();
            v[2] += d;
            p.w = Buf::from_slice(&v);
        },
    );
    check_param(
        "deepmem.w_car_bot[3]",
        m_fd.w_car_bot.as_ref().unwrap().g.to_vec()[3],
        &|m, d| {
            let p = m.w_car_bot.as_mut().unwrap();
            let mut v = p.w.to_vec();
            v[3] += d;
            p.w = Buf::from_slice(&v);
        },
    );
    check_param("w_down[5]", m_fd.w_down.g.to_vec()[5], &|m, d| {
        let mut v = m.w_down.w.to_vec();
        v[5] += d;
        m.w_down.w = Buf::from_slice(&v);
    });
    check_param(
        "trunk_core.w_qkvg[9]",
        m_fd.trunk_core.w_qkvg.g.to_vec()[9],
        &|m, d| {
            let mut v = m.trunk_core.w_qkvg.w.to_vec();
            v[9] += d;
            m.trunk_core.w_qkvg.w = Buf::from_slice(&v);
        },
    );
    // Probe SFDA planar phase control weight (offset 3 inside head 0's control slice)
    check_param(
        "trunk_core.b_ctrl_sfda_phase[3]",
        m_fd.trunk_core.b_ctrl.g.to_vec()[3],
        &|m, d| {
            let mut v = m.trunk_core.b_ctrl.w.to_vec();
            v[3] += d;
            m.trunk_core.b_ctrl.w = Buf::from_slice(&v);
        },
    );
    // Probe Dual-Delta value reorganization control weight (offset 2)
    check_param(
        "trunk_core.b_ctrl_dual_gamma[2]",
        m_fd.trunk_core.b_ctrl.g.to_vec()[2],
        &|m, d| {
            let mut v = m.trunk_core.b_ctrl.w.to_vec();
            v[2] += d;
            m.trunk_core.b_ctrl.w = Buf::from_slice(&v);
        },
    );
    // Probe Stiefel manifold Newton-Schulz weight
    check_param(
        "trunk_core.stiefel_w1[1]",
        m_fd.trunk_core.stiefel_w1.as_ref().unwrap().g.to_vec()[1],
        &|m, d| {
            let p = m.trunk_core.stiefel_w1.as_mut().unwrap();
            let mut v = p.w.to_vec();
            v[1] += d;
            p.w = Buf::from_slice(&v);
        },
    );
    check_param(
        "trunk_core.branch_mix[0]",
        m_fd.trunk_core.branch_mix.as_ref().unwrap().g.to_vec()[0],
        &|m, d| {
            let p = m.trunk_core.branch_mix.as_mut().unwrap();
            let mut v = p.w.to_vec();
            v[0] += d;
            p.w = Buf::from_slice(&v);
        },
    );
    check_param(
        "trunk_attn.w_gate[2]",
        m_fd.trunk_attn.w_gate.g.to_vec()[2],
        &|m, d| {
            let mut v = m.trunk_attn.w_gate.w.to_vec();
            v[2] += d;
            m.trunk_attn.w_gate.w = Buf::from_slice(&v);
        },
    );
    // Probe dec_ffn.w12 (backpropagates directly through FactorEngram!)
    check_param(
        "dec_ffn_through_factor_engram.w12[4]",
        m_fd.dec_ffn.w12.g.to_vec()[4],
        &|m, d| {
            let mut v = m.dec_ffn.w12.w.to_vec();
            v[4] += d;
            m.dec_ffn.w12.w = Buf::from_slice(&v);
        },
    );
    check_param("lm_head[7]", m_fd.lm_head.g.to_vec()[7], &|m, d| {
        let mut v = m.lm_head.w.to_vec();
        v[7] += d;
        m.lm_head.w = Buf::from_slice(&v);
    });

    // 5. Exact 1-Step Stiefel Subspace Unlearning & Bilateral Ruiz INT8 Weak-Tail Check
    let hd = 8usize;
    let rk = 3usize;
    let m_dim = rk * rk;
    let mut u1 = vec![0.0f64; hd * rk];
    let mut u2 = vec![0.0f64; hd * rk];
    for c in 0..rk {
        u1[c * rk + c] = 1.0;
        u2[(c + rk) * rk + c] = 1.0;
    }
    let mut k_forget = vec![0.0f64; hd];
    k_forget[0] = 1.0;
    k_forget[rk] = 1.0;
    let mut k_keep = vec![0.0f64; hd];
    k_keep[1] = 1.0;
    k_keep[rk + 1] = 1.0;
    let v_forget = vec![1.0, -0.5, 0.8, -0.3, 0.4, 0.9, -0.7, 0.2];
    let v_keep = vec![-0.4, 0.9, 0.2, 0.7, -0.8, 0.3, 0.5, -0.6];

    let mut t_core = vec![0.0f64; m_dim * hd];
    // Write orthogonalized tensor associations for k_forget and k_keep
    for (k_vec, v_vec) in [(&k_forget, &v_forget), (&k_keep, &v_keep)] {
        let k_sq: f64 = k_vec.iter().map(|x| x * x).sum();
        let kh: Vec<f64> = k_vec.iter().map(|x| x / k_sq.sqrt()).collect();
        let mut ak = vec![0.0f64; rk];
        let mut bk = vec![0.0f64; rk];
        for r in 0..hd {
            for c in 0..rk {
                ak[c] += u1[r * rk + c] * kh[r];
                bk[c] += u2[r * rk + c] * kh[r];
            }
        }
        let mut phi = vec![0.0f64; m_dim];
        for i in 0..rk {
            for l in 0..rk {
                phi[i * rk + l] = ak[i] * bk[l];
            }
        }
        let p_sq: f64 = phi.iter().map(|x| x * x).sum();
        for m in 0..m_dim {
            let ph = phi[m] / p_sq.sqrt();
            for j in 0..hd {
                // Note query_tucker_core uses unnormalized psi(q_hat) whose norm is 0.5 here, so scale by 2.0
                t_core[m * hd + j] += 2.0 * ph * v_vec[j];
            }
        }
    }
    unlearn_tucker_subspace_1step(&mut t_core, &u1, &u2, hd, rk, &k_forget);
    let out_erased = query_tucker_core(&t_core, &u1, &u2, hd, rk, &k_forget);
    let erased_res = out_erased
        .iter()
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    let out_kept = query_tucker_core(&t_core, &u1, &u2, hd, rk, &k_keep);
    let dot_keep: f64 = out_kept.iter().zip(v_keep.iter()).map(|(a, b)| a * b).sum();
    let n1 = out_kept.iter().map(|x| x * x).sum::<f64>().sqrt();
    let n2 = v_keep.iter().map(|x| x * x).sum::<f64>().sqrt();
    let bystander_cos = dot_keep / (n1 * n2 + 1e-12);
    assert!(
        erased_res < 1e-10 && bystander_cos > 0.999999,
        "1-step unlearning failed: res={:.3e}, cos={:.6}",
        erased_res,
        bystander_cos
    );

    // Anisotropic multi-timescale fast-weight state equilibration check (Bilateral Ruiz INT8 vs Row-INT8)
    let mut aniso = vec![0.0f32; 16 * 16];
    let mut rng_r = Rng::new(77);
    let base_noise = rng_r.normal_buf(16 * 16, 1.0).to_vec();
    for i in 0..16 {
        let r_scale = if i < 2 { 12.0 } else { 0.08 };
        for j in 0..16 {
            let c_scale = if j < 2 { 15.0 } else { 0.05 };
            aniso[i * 16 + j] = base_noise[i * 16 + j] * r_scale * c_scale;
        }
    }
    let ruiz_dec = BilateralRuizPacket::encode(&aniso, 16, 16, 4).decode();
    let row_dec = quantize_naive_row_int8(&aniso, 16, 16);
    let mut ruiz_tail = 0.0f32;
    let mut row_tail = 0.0f32;
    for i in 4..16 {
        for j in 4..16 {
            let orig = aniso[i * 16 + j];
            if orig.abs() > 1e-4 {
                ruiz_tail += (orig - ruiz_dec[i * 16 + j]).abs() / orig.abs();
                row_tail += (orig - row_dec[i * 16 + j]).abs() / orig.abs();
            }
        }
    }
    let n_tail = (12 * 12) as f32;
    let ruiz_tail_pct = 100.0 * ruiz_tail / n_tail;
    let row_tail_pct = 100.0 * row_tail / n_tail;
    assert!(
        ruiz_tail_pct < 3.0 && row_tail_pct > 25.0,
        "Expected Bilateral Ruiz INT8 << Row-INT8 weak-tail error: {:.2}% vs {:.2}%",
        ruiz_tail_pct,
        row_tail_pct
    );

    backend::set_tf32(true);

    OmegaRigorReport {
        ube_roundtrip_errors: ube_err,
        ube_ja_symbol_reduction_pct: ja_red_pct,
        deepmem_lift_max_diff: lift_diff,
        deepmem_carrier_bit_errors: bit_errs,
        stiefel_max_ortho_err: stiefel_ortho,
        causality_fp32_max_prefix_diff: max_pre_fp32,
        causality_posthoc_max_prefix_diff: max_pre_ph,
        fd_grad_max_rel_err: max_rel,
        unlearn_erased_residual: erased_res,
        unlearn_bystander_cos: bystander_cos,
        ruiz_int8_weak_tail_err_pct: ruiz_tail_pct,
        row_int8_weak_tail_err_pct: row_tail_pct,
    }
}

// =============================================================================
// 5. Real Corpus + Multilingual UTF-8 Data & Exact Lossless UTF-8 BPB Evaluator
// =============================================================================

fn read_valid_utf8_slice(path: &str, offset: u64, len: usize) -> String {
    let mut f = File::open(path).expect("open shard");
    let file_len = f.metadata().expect("meta").len();
    let start = offset.min(file_len.saturating_sub(1));
    let take = len.min((file_len - start) as usize);
    f.seek(SeekFrom::Start(start)).expect("seek");
    let mut buf = vec![0u8; take];
    f.read_exact(&mut buf).expect("read");

    let mut s = 0;
    while s < buf.len() && (buf[s] & 0b1100_0000) == 0b1000_0000 {
        s += 1;
    }
    let slice = &buf[s..];
    let text = match std::str::from_utf8(slice) {
        Ok(v) => v.to_string(),
        Err(e) => {
            if e.valid_up_to() > 0 {
                String::from_utf8_lossy(&slice[..e.valid_up_to()]).into_owned()
            } else {
                String::from_utf8_lossy(slice).into_owned()
            }
        }
    };
    let mut end = text.len();
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_string()
}

fn build_multilingual_corpus() -> (String, String) {
    let ja_blocks = [
        "Galoisアーキテクチャはトークナイザ不要のバイト列階層モデルであり、直交ハウスホルダー反射と双対デルタ記憶を統合して長文脈を定数メモリで処理する。\n",
        "日本語のUTF-8表現では漢字や仮名が3バイトに展開されるが、下位バイト先行のUBE変換により情報密度の高い識別バイトが先頭に配置され、境界予測精度と圧縮率が同時に向上する。\n",
        "連想記憶の容量限界を超える長距離参照に対しては、再帰層の書き込みゲートと予測誤差から重要スロットを選別するGateSight機構が追加学習なしでKVキャッシュを圧縮する。\n",
        "さらに双方向Ruiz平衡化を用いたINT8量子化により、速い減衰と遅い減衰が混在する異方性状態行列の微小成分まで高精度に保持できることが実証された。\n",
    ];
    let code_blocks = [
        "pub fn sfda_step(s: &mut [f32], k: &[f32], v: &[f32], alpha: f32, beta: f32, theta: f32) {\n    let (sn, cs) = theta.sin_cos();\n    for i in 0..k.len() { s[i] = alpha * cs * s[i] + beta * k[i] * (v[i] - sn * s[i]); }\n}\n",
        "impl StiefelFrame {\n    pub fn project_cubic(&self, x: &[f64]) -> Vec<f64> {\n        let a = self.u1_t_mul(x);\n        let b = self.u2_t_mul(x);\n        kron_outer(&a, &b)\n    }\n}\n",
        "fn gatesight_budget(gates: &[f32], cap: usize) -> Vec<usize> {\n    let sum: f32 = gates.iter().sum();\n    gates.iter().map(|&g| ((g / sum) * cap as f32).round() as usize).collect()\n}\n",
    ];
    let en_blocks = [
        "In hybrid recurrent-attention language models, local inductive heads and long-horizon associative fast weights naturally divide labor when conditioned with causal key centering.\n",
        "Decoupling the parasitic additive input drift restores exact group automaton state tracking across out-of-distribution sequence lengths without sacrificing token modeling throughput.\n",
    ];

    let mut train_multi = String::with_capacity(65536);
    for i in 0..72 {
        train_multi.push_str(ja_blocks[i % ja_blocks.len()]);
        train_multi.push_str(code_blocks[(i * 3 + 1) % code_blocks.len()]);
        train_multi.push_str(en_blocks[i % en_blocks.len()]);
    }

    // Held-out phrasing combinations & unseen transitions for validation
    let mut val_multi = String::with_capacity(8192);
    val_multi.push_str("双方向Ruiz平衡化とGateSight機構を組み合わせることで、Galoisアーキテクチャは追加学習なしでKVキャッシュと再帰状態を同時に圧縮し長距離参照を維持する。\n");
    val_multi.push_str("pub fn omega_infer(x: &[u8], alpha: f32, beta: f32) -> Vec<f32> {\n    let syms = encode_ube_bytes(x);\n    let a = project_cubic(&syms, alpha, beta);\n    gatesight_budget(&a, 64)\n}\n");
    val_multi.push_str("Lower-byte-first UBE transcoding aligns informative character bytes at boundaries while dual-delta value reorganization resolves multi-overwrite collisions in hybrid models.\n");
    val_multi.push_str("日本語とRustコードおよび英語が混在するマルチリンガル環境において、下位バイト先行のUBE変換とFactorEngram基底ゲーティングは曖昧なNグラム衝突を解消する。\n");
    let base_val = val_multi.clone();
    for _ in 0..3 {
        val_multi.push_str(&base_val);
    }

    (train_multi, val_multi)
}

fn encode_stream(text: &str, use_ube: bool) -> Vec<usize> {
    if use_ube {
        encode_ube(text).into_iter().map(|u| u as usize).collect()
    } else {
        text.as_bytes().iter().map(|&b| b as usize).collect()
    }
}

/// Evaluates exact lossless UTF-8 Bits-per-Byte (`BPB`) of `model` on a valid UTF-8 document `text`,
/// accounting for the exact bijection between UTF-8 bytes and UBE symbols (`total_bits / utf8_bytes`).
fn eval_document_utf8_bpb(
    model: &GaloisOmegaModel,
    text: &str,
    win_len: usize,
    state_codec: StateCodec,
    kv_policy: PostHocKvPolicy,
    mut telem: Option<&mut ElasticMemoryTelemetry>,
) -> f64 {
    assert_eq!(win_len % 2, 0);
    let utf8_bytes = text.as_bytes().len();
    let syms = encode_stream(text, model.cfg.use_ube);
    assert!(syms.len() > win_len + 2);
    let vocab = model.cfg.vocab_size();

    // Exact lossless prefix code cost: first symbol uniform ln(vocab), then sliding non-overlapping target spans
    let mut total_nats = (vocab as f64).ln();
    let mut scored_pos = 1usize; // next target index in `syms` to score

    while scored_pos < syms.len() {
        let rem = syms.len() - scored_pos;
        let span = rem.min(win_len);
        // Build an even-length window of length `win_len` ending right before `scored_pos + span`
        let end_tgt = scored_pos + span;
        let start_in = (end_tgt - 1).saturating_sub(win_len);
        let actual_end_in = start_in + win_len;
        let x_win = &syms[start_in..actual_end_in];
        let y_win = &syms[start_in + 1..actual_end_in + 1];

        let (logits, _, _) = model.forward_full(
            x_win,
            1,
            win_len,
            state_codec,
            kv_policy,
            telem.as_deref_mut(),
        );
        let lv = logits.to_vec();

        // Score ONLY targets at indices >= scored_pos so every symbol 1..N-1 is scored ONCE!
        for pos_in_win in 0..win_len {
            let tgt_global_idx = start_in + 1 + pos_in_win;
            if tgt_global_idx >= scored_pos && tgt_global_idx < end_tgt {
                let row = &lv[pos_in_win * vocab..(pos_in_win + 1) * vocab];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let mut sum_exp = 0.0f64;
                for &val in row {
                    sum_exp += ((val as f64) - mx).exp();
                }
                let log_z = mx + sum_exp.ln();
                let tgt = y_win[pos_in_win];
                let nll = log_z - (row[tgt] as f64);
                total_nats += nll;
            }
        }
        scored_pos = end_tgt;
    }

    total_nats / ((utf8_bytes as f64) * LN_2)
}

// =============================================================================
// 6. Suite B: Unified Multi-Capability Diagnostic Generator (Recall + Overwrite + Phase)
// =============================================================================

#[derive(Clone, Debug)]
struct CapabilitySample {
    text: String,
    eval_last_k_eqs: usize,
}

fn gen_capability_sample(
    rng: &mut Rng,
    kind: usize,
    n_ops: usize,
    use_ube: bool,
    target_syms_opt: Option<usize>,
) -> CapabilitySample {
    let ja_keys = ["甲", "乙", "丙", "丁"];
    let fillers = [".;", ":;", "-;", "~;"];

    let (prefix, mut mid, suffix, k_eqs) = match kind % 3 {
        0 => {
            let mut vals = [0u8; 4];
            let mut perm = [0usize, 1, 2, 3];
            for i in (1..4).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                perm.swap(i, j);
            }
            let mut p = String::from("M;");
            for idx in 0..3 {
                let k = perm[idx];
                let v = ((rng.next_u64() % 10) as u8) + b'0';
                vals[k] = v;
                p.push_str(ja_keys[k]);
                p.push(v as char);
                p.push(';');
            }
            let mut m = String::new();
            for step in 0..n_ops {
                m.push_str(fillers[(step + (rng.next_u64() as usize)) % fillers.len()]);
            }
            let mut q = String::new();
            for &qk in &[perm[1], perm[0], perm[2]] {
                q.push('?');
                q.push_str(ja_keys[qk]);
                q.push('=');
                q.push(vals[qk] as char);
            }
            (p, m, q, 3usize)
        }
        1 => {
            let roles = ["A", "B", "C", "D"];
            let mut role_of_val = [0usize, 1, 2, 3];
            let mut val_of_role = [b'0', b'1', b'2', b'3'];
            let mut p = String::from("V;A0;B1;C2;D3;");
            let updates = (n_ops / 3).clamp(3, 4);
            for _ in 0..updates {
                let r_new = (rng.next_u64() as usize) % 4;
                let v_idx = (rng.next_u64() as usize) % 4;
                let r_old = role_of_val[v_idx];
                if r_old != r_new {
                    let old_v_of_rnew = (val_of_role[r_new] - b'0') as usize;
                    val_of_role[r_new] = b'0' + (v_idx as u8);
                    val_of_role[r_old] = b'0' + (old_v_of_rnew as u8);
                    role_of_val[v_idx] = r_new;
                    role_of_val[old_v_of_rnew] = r_old;
                    p.push_str(roles[r_new]);
                    p.push((b'0' + v_idx as u8) as char);
                    p.push(';');
                    p.push_str(roles[r_old]);
                    p.push((b'0' + old_v_of_rnew as u8) as char);
                    p.push(';');
                }
            }
            let mut m = String::new();
            for step in 0..8 {
                m.push_str(fillers[(step + (rng.next_u64() as usize)) % fillers.len()]);
            }
            let mut q = String::new();
            for qr in 0..4 {
                q.push('?');
                q.push_str(roles[qr]);
                q.push('=');
                q.push(val_of_role[qr] as char);
            }
            (p, m, q, 4usize)
        }
        _ => {
            // Multi-step hidden cyclic Mod-5 composition: 3 hidden ops per checkpoint (`+1+2+1=4;`)
            // Local SWA cannot solve OOD composition without tracking phase across hidden blocks & resets!
            let mut state = (rng.next_u64() % 5) as u8;
            let p = format!("C;{};", state);
            let mut m = String::new();
            let n_blocks = (n_ops / 2).max(3);
            for blk in 0..n_blocks {
                for sub in 0..3 {
                    let op = if blk == 0 && sub == 0 {
                        rng.next_u64() % 6
                    } else {
                        rng.next_u64() % 7
                    };
                    if op < 3 {
                        state = (state + 1) % 5;
                        m.push_str("+1");
                    } else if op < 6 {
                        state = (state + 2) % 5;
                        m.push_str("+2");
                    } else {
                        state = 0;
                        m.push_str("Z0");
                    }
                }
                m.push('=');
                m.push((b'0' + state) as char);
            }
            (p, m, String::new(), 2usize)
        }
    };

    if let Some(tgt_len) = target_syms_opt {
        let cur_len = encode_stream(&prefix, use_ube).len()
            + encode_stream(&mid, use_ube).len()
            + encode_stream(&suffix, use_ube).len();
        assert!(cur_len <= tgt_len, "Sample len {} > {}", cur_len, tgt_len);
        let need = tgt_len - cur_len;
        if kind % 3 == 2 {
            // Pad AFTER final checkpoint so hidden transition stream has zero out-of-distribution pad tokens!
            for _ in 0..(need / 2) {
                mid.push_str(".;");
            }
            if need % 2 == 1 {
                mid.push(';');
            }
        } else {
            for _ in 0..(need / 2) {
                mid.push_str(".;");
            }
            if need % 2 == 1 {
                mid.push(';');
            }
        }
    } else {
        let cur_len = encode_stream(&prefix, use_ube).len()
            + encode_stream(&mid, use_ube).len()
            + encode_stream(&suffix, use_ube).len();
        if (cur_len - 1) % 2 != 0 {
            mid.push(';');
        }
    }

    let mut full = prefix;
    full.push_str(&mid);
    full.push_str(&suffix);
    CapabilitySample {
        text: full,
        eval_last_k_eqs: k_eqs,
    }
}

fn eval_capability_accuracy(
    model: &GaloisOmegaModel,
    samples: &[CapabilitySample],
    state_codec: StateCodec,
    kv_policy: PostHocKvPolicy,
    mut telem: Option<&mut ElasticMemoryTelemetry>,
) -> f64 {
    let vocab = model.cfg.vocab_size();
    let eq_tok = b'=' as usize;
    let mut hit = 0usize;
    let mut total = 0usize;

    for smp in samples {
        let mut syms = encode_stream(&smp.text, model.cfg.use_ube);
        // Ensure `syms.len() - 1` (input length) is even by left-padding with ';' if needed
        if (syms.len() - 1) % 2 != 0 {
            syms.insert(0, b';' as usize);
        }
        let seq_len = syms.len() - 1;
        let x_in = &syms[..seq_len];
        let y_tg = &syms[1..];

        let (logits, _, _) = model.forward_full(
            x_in,
            1,
            seq_len,
            state_codec,
            kv_policy,
            telem.as_deref_mut(),
        );
        let lv = logits.to_vec();

        let eq_positions: Vec<usize> = (0..seq_len).filter(|&i| x_in[i] == eq_tok).collect();
        let start_k = eq_positions.len().saturating_sub(smp.eval_last_k_eqs);
        for &pos in &eq_positions[start_k..] {
            let row = &lv[pos * vocab..(pos + 1) * vocab];
            let mut best_d = b'0' as usize;
            let mut best_v = f32::NEG_INFINITY;
            for d in (b'0' as usize)..=(b'9' as usize) {
                if row[d] > best_v {
                    best_v = row[d];
                    best_d = d;
                }
            }
            if best_d == y_tg[pos] {
                hit += 1;
            }
            total += 1;
        }
    }
    100.0 * (hit as f64) / (total.max(1) as f64)
}

// =============================================================================
// 7. End-to-End Progressive Cumulative Benchmark Runner & JSON Exporter
// =============================================================================

#[derive(Clone, Debug)]
pub struct StageEvalRow {
    pub stage_name: &'static str,
    pub params: usize,
    pub weight_fnv1a: u64,
    pub multiling_utf8_bpb: f64,
    pub real_val_utf8_bpb: f64,
    pub train_kb_per_sec: f64,
    pub ood_needle_recall_pct: f64,
    pub role_overwrite_acc_pct: f64,
    pub ood_cyclic_phase_acc_pct: f64,
    pub avg_capability_pct: f64,
    pub total_mem_fp32_bytes: usize,
    pub total_mem_comp_bytes: usize,
    pub compression_ratio: f64,
}

fn cosine_lr(step: usize, total_steps: usize, max_lr: f32) -> f32 {
    let frac = (step as f64) / (total_steps.max(1) as f64);
    if frac < 0.10 {
        max_lr * ((frac / 0.10).max(0.1) as f32)
    } else {
        let p = (frac - 0.10) / 0.90;
        let min_lr = max_lr * 0.12;
        min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (PI * p).cos() as f32)
    }
}

pub fn run_omega_benchmarks(quick: bool) -> (OmegaRigorReport, Vec<StageEvalRow>) {
    println!("========================================================================================================");
    println!("  GALOIS-OMEGA: ALL-5 UNIFIED ARCHITECTURE — RIGOR VERIFICATION & PROGRESSIVE CUMULATIVE ABLATION");
    println!("========================================================================================================");

    let t_rigor = Instant::now();
    let rigor = verify_omega_rigor();
    println!(
        "[PASS] Rigor Gates ({:.2}s): UBE_err={} (JA -{:.1}% syms) | DeepMem_lift={:.2e} (bit_err={}) | Stiefel_ortho={:.2e}",
        t_rigor.elapsed().as_secs_f64(),
        rigor.ube_roundtrip_errors,
        rigor.ube_ja_symbol_reduction_pct,
        rigor.deepmem_lift_max_diff,
        rigor.deepmem_carrier_bit_errors,
        rigor.stiefel_max_ortho_err
    );
    println!(
        "[PASS] Causality & Grads: FP32_leak={:.2e} | PostHoc_GateSight_Ruiz_leak={:.2e} | E2E_FD_grad_rel={:.3e}",
        rigor.causality_fp32_max_prefix_diff,
        rigor.causality_posthoc_max_prefix_diff,
        rigor.fd_grad_max_rel_err
    );
    println!(
        "[PASS] Exact Unlearning & Ruiz: 1-Step_Erased={:.2e} (Bystander_cos={:.6}) | WeakTail_Err: Ruiz={:.2}% vs RowINT8={:.2}%",
        rigor.unlearn_erased_residual,
        rigor.unlearn_bystander_cos,
        rigor.ruiz_int8_weak_tail_err_pct,
        rigor.row_int8_weak_tail_err_pct
    );

    // Prepare Suite A Corpus (Real /home/nixos/.hyph/data/{train,val}.bin + Multilingual EN/JA/Code)
    let (train_multi, val_multi) = build_multilingual_corpus();
    let has_real_shards = Path::new("/home/nixos/.hyph/data/train.bin").exists()
        && Path::new("/home/nixos/.hyph/data/val.bin").exists();

    let real_train_text = if has_real_shards {
        read_valid_utf8_slice("/home/nixos/.hyph/data/train.bin", 131072, 98304)
    } else {
        train_multi.clone()
    };
    let real_val_text = if has_real_shards {
        read_valid_utf8_slice("/home/nixos/.hyph/data/val.bin", 65536, 4096)
    } else {
        val_multi.clone()
    };

    // Prepare Suite B Diagnostic Evaluation Sets (Generated per encoding alignment inside loop)
    let n_eval_each = if quick { 30 } else { 60 };

    let configs = vec![
        OmegaConfig::stage0_base_hybrid(),
        OmegaConfig::stage1_plus_idea5(),
        OmegaConfig::stage2_plus_idea3_arch(),
        OmegaConfig::stage3_plus_idea1_sfda(),
        OmegaConfig::stage4_full_omega(),
    ];

    let lm_steps = if quick { 120 } else { 360 };
    let cap_steps = if quick { 240 } else { 1080 };
    let batch_lm = 4usize;
    let seq_lm = 96usize;
    let batch_cap = 6usize;
    let seq_cap = 80usize;

    let mut rows_out: Vec<StageEvalRow> = Vec::new();
    let mut stage4_trained_lm: Option<GaloisOmegaModel> = None;
    let mut stage4_trained_cap: Option<GaloisOmegaModel> = None;

    println!("\n--------------------------------------------------------------------------------------------------------");
    println!("  PROGRESSIVE ABLATION: STAGE 0 (BASE) -> STAGE 4 (ALL-5 FP32) -> STAGE 5 (POST-HOC GATESIGHT + RUIZ)");
    println!("--------------------------------------------------------------------------------------------------------");

    for (s_idx, cfg) in configs.into_iter().enumerate() {
        // --- Part 1: Train & Evaluate Unified UTF-8 Language Model (Real Corpus + Multilingual) ---
        let mut model_lm = GaloisOmegaModel::new(cfg.clone(), 1000 + 7);
        let multi_syms = encode_stream(&train_multi, cfg.use_ube);
        let real_syms = encode_stream(&real_train_text, cfg.use_ube);

        let mut data_rng = Rng::new(7777);
        let mut total_utf8_trained = 0usize;
        let t_train = Instant::now();

        for step in 1..=lm_steps {
            let mut x_batch = Vec::with_capacity(batch_lm * seq_lm);
            let mut y_batch = Vec::with_capacity(batch_lm * seq_lm);
            for b_i in 0..batch_lm {
                let src = if b_i % 2 == 0 {
                    &multi_syms
                } else {
                    &real_syms
                };
                let max_start = src.len() - seq_lm - 2;
                let off = (data_rng.next_u64() as usize) % max_start;
                x_batch.extend_from_slice(&src[off..off + seq_lm]);
                y_batch.extend_from_slice(&src[off + 1..off + seq_lm + 1]);
                // Approximate raw UTF-8 byte throughput (exact for ASCII, ~1.22x for UBE multilingual)
                total_utf8_trained += if cfg.use_ube && (b_i % 2 == 0) {
                    (seq_lm * 122) / 100
                } else {
                    seq_lm
                };
            }
            let lr = cosine_lr(step, lm_steps, 3.2e-3);
            model_lm.zero_grad();
            let _loss = model_lm.forward_backward_batch(&x_batch, &y_batch, batch_lm, seq_lm);
            model_lm.step_opt(lr, 0.01, step, 1.0);
        }
        let train_secs = t_train.elapsed().as_secs_f64();
        let kb_per_sec = (total_utf8_trained as f64 / 1024.0) / train_secs.max(1e-6);

        let mut telem_fp32 = ElasticMemoryTelemetry::default();
        let multi_bpb = eval_document_utf8_bpb(
            &model_lm,
            &val_multi,
            seq_lm,
            StateCodec::Fp32,
            PostHocKvPolicy::FullFp32,
            Some(&mut telem_fp32),
        );
        let real_bpb = eval_document_utf8_bpb(
            &model_lm,
            &real_val_text,
            seq_lm,
            StateCodec::Fp32,
            PostHocKvPolicy::FullFp32,
            None,
        );

        // --- Part 2: Train & Evaluate Unified Multi-Capability Model (Recall + Overwrite + Cyclic Phase) ---
        let mut model_cap = GaloisOmegaModel::new(cfg.clone(), 5000 + 13);
        let mut cap_rng = Rng::new(8888);
        for step in 1..=cap_steps {
            let mut x_batch = Vec::with_capacity(batch_cap * seq_cap);
            let mut y_batch = Vec::with_capacity(batch_cap * seq_cap);
            for b_i in 0..batch_cap {
                let kind = (step + b_i) % 3;
                let n_ops = if kind == 2 {
                    2 + ((cap_rng.next_u64() as usize) % 9) // 2..=10 curriculum for hidden automaton!
                } else {
                    10 + ((cap_rng.next_u64() as usize) % 6)
                };
                let smp = gen_capability_sample(
                    &mut cap_rng,
                    kind,
                    n_ops,
                    cfg.use_ube,
                    Some(seq_cap + 1),
                );
                let syms = encode_stream(&smp.text, cfg.use_ube);
                assert_eq!(syms.len(), seq_cap + 1);
                x_batch.extend_from_slice(&syms[..seq_cap]);
                y_batch.extend_from_slice(&syms[1..seq_cap + 1]);
            }
            let lr = cosine_lr(step, cap_steps, 4.0e-3);
            model_cap.zero_grad();
            let _loss = model_cap.forward_backward_query_focused(
                &x_batch, &y_batch, batch_cap, seq_cap, 0.25,
            );
            model_cap.step_opt(lr, 0.01, step, 1.0);
        }

        let mut eval_rng = Rng::new(424242);
        let eval_needles_ood: Vec<CapabilitySample> = (0..n_eval_each)
            .map(|_| gen_capability_sample(&mut eval_rng, 0, 44, cfg.use_ube, None)) // ~130B OOD horizon (> 1.6x train!)
            .collect();
        let eval_overwrites: Vec<CapabilitySample> = (0..n_eval_each)
            .map(|_| gen_capability_sample(&mut eval_rng, 1, 12, cfg.use_ube, None))
            .collect();
        let eval_cyclic_ood: Vec<CapabilitySample> = (0..n_eval_each)
            .map(|_| gen_capability_sample(&mut eval_rng, 2, 16, cfg.use_ube, None)) // 1.6x OOD hidden transition depth
            .collect();

        let needle_acc = eval_capability_accuracy(
            &model_cap,
            &eval_needles_ood,
            StateCodec::Fp32,
            PostHocKvPolicy::FullFp32,
            None,
        );
        let ov_acc = eval_capability_accuracy(
            &model_cap,
            &eval_overwrites,
            StateCodec::Fp32,
            PostHocKvPolicy::FullFp32,
            None,
        );
        let cyc_acc = eval_capability_accuracy(
            &model_cap,
            &eval_cyclic_ood,
            StateCodec::Fp32,
            PostHocKvPolicy::FullFp32,
            None,
        );
        let avg_acc = (needle_acc + ov_acc + cyc_acc) / 3.0;

        let tot_fp32 = telem_fp32.state_fp32_bytes + telem_fp32.kv_fp32_bytes;
        let tot_comp = telem_fp32.state_compressed_bytes + telem_fp32.kv_compressed_bytes;
        let fnv = model_lm.fnv1a_checksum();

        println!(
            "{:<38} | {:>6.1}K | Multi {:>6.4} | Val {:>6.4} | {:>6.1} KB/s | Needle {:>5.1}% | Overwr {:>5.1}% | Phase {:>5.1}% | Avg {:>5.1}%",
            cfg.name,
            model_lm.num_params() as f64 / 1000.0,
            multi_bpb,
            real_bpb,
            kb_per_sec,
            needle_acc,
            ov_acc,
            cyc_acc,
            avg_acc
        );

        rows_out.push(StageEvalRow {
            stage_name: cfg.name,
            params: model_lm.num_params(),
            weight_fnv1a: fnv,
            multiling_utf8_bpb: multi_bpb,
            real_val_utf8_bpb: real_bpb,
            train_kb_per_sec: kb_per_sec,
            ood_needle_recall_pct: needle_acc,
            role_overwrite_acc_pct: ov_acc,
            ood_cyclic_phase_acc_pct: cyc_acc,
            avg_capability_pct: avg_acc,
            total_mem_fp32_bytes: tot_fp32,
            total_mem_comp_bytes: tot_comp,
            compression_ratio: (tot_fp32 as f64) / (tot_comp.max(1) as f64),
        });

        if s_idx == 4 {
            stage4_trained_lm = Some(model_lm);
            stage4_trained_cap = Some(model_cap);
        }
    }

    // --- Stage 5 (Post-Hoc GateSight 20% KV + FwRT + Bilateral Ruiz INT8/4b) vs Stage 5b (Naive FIFO 20% + Row-INT8) ---
    let mut eval_rng = Rng::new(424242);
    let eval_needles_ood: Vec<CapabilitySample> = (0..n_eval_each)
        .map(|_| gen_capability_sample(&mut eval_rng, 0, 44, true, None))
        .collect();
    let eval_overwrites: Vec<CapabilitySample> = (0..n_eval_each)
        .map(|_| gen_capability_sample(&mut eval_rng, 1, 12, true, None))
        .collect();
    let eval_cyclic_ood: Vec<CapabilitySample> = (0..n_eval_each)
        .map(|_| gen_capability_sample(&mut eval_rng, 2, 16, true, None))
        .collect();

    let m_lm4 = stage4_trained_lm.as_ref().expect("stage4 lm");
    let m_cap4 = stage4_trained_cap.as_ref().expect("stage4 cap");
    let hash_before = m_lm4.fnv1a_checksum();

    // 5b Control: Naive FIFO (20% KV) + Row-INT8 on 100% Frozen Stage 4 Backbone
    let pol_fifo = PostHocKvPolicy::NaiveFifoRowInt8 { keep_ratio: 0.20 };
    let mut telem_fifo = ElasticMemoryTelemetry::default();
    let multi_bpb_fifo = eval_document_utf8_bpb(
        m_lm4,
        &val_multi,
        seq_lm,
        StateCodec::NaiveRowInt8,
        pol_fifo,
        Some(&mut telem_fifo),
    );
    let real_bpb_fifo = eval_document_utf8_bpb(
        m_lm4,
        &real_val_text,
        seq_lm,
        StateCodec::NaiveRowInt8,
        pol_fifo,
        None,
    );
    let needle_fifo = eval_capability_accuracy(
        m_cap4,
        &eval_needles_ood,
        StateCodec::NaiveRowInt8,
        pol_fifo,
        None,
    );
    let ov_fifo = eval_capability_accuracy(
        m_cap4,
        &eval_overwrites,
        StateCodec::NaiveRowInt8,
        pol_fifo,
        None,
    );
    let cyc_fifo = eval_capability_accuracy(
        m_cap4,
        &eval_cyclic_ood,
        StateCodec::NaiveRowInt8,
        pol_fifo,
        None,
    );
    let avg_fifo = (needle_fifo + ov_fifo + cyc_fifo) / 3.0;
    let fp32_b_fifo = telem_fifo.state_fp32_bytes + telem_fifo.kv_fp32_bytes;
    let comp_b_fifo = telem_fifo.state_compressed_bytes + telem_fifo.kv_compressed_bytes;

    // Stage 5 Full Galois-Omega Elastic: GateSight (20% KV, Gate-Prop) + FwRT + Bilateral Ruiz INT8 + Centered Ruiz 4b
    let pol_gs = PostHocKvPolicy::GateSightFwRtRuiz4b {
        keep_ratio: 0.20,
        rev_cos_thresh: 0.88,
    };
    let mut telem_gs = ElasticMemoryTelemetry::default();
    let multi_bpb_gs = eval_document_utf8_bpb(
        m_lm4,
        &val_multi,
        seq_lm,
        StateCodec::BilateralRuizInt8,
        pol_gs,
        Some(&mut telem_gs),
    );
    let real_bpb_gs = eval_document_utf8_bpb(
        m_lm4,
        &real_val_text,
        seq_lm,
        StateCodec::BilateralRuizInt8,
        pol_gs,
        None,
    );
    let needle_gs = eval_capability_accuracy(
        m_cap4,
        &eval_needles_ood,
        StateCodec::BilateralRuizInt8,
        pol_gs,
        None,
    );
    let ov_gs = eval_capability_accuracy(
        m_cap4,
        &eval_overwrites,
        StateCodec::BilateralRuizInt8,
        pol_gs,
        None,
    );
    let cyc_gs = eval_capability_accuracy(
        m_cap4,
        &eval_cyclic_ood,
        StateCodec::BilateralRuizInt8,
        pol_gs,
        None,
    );
    let avg_gs = (needle_gs + ov_gs + cyc_gs) / 3.0;
    let fp32_b_gs = telem_gs.state_fp32_bytes + telem_gs.kv_fp32_bytes;
    let comp_b_gs = telem_gs.state_compressed_bytes + telem_gs.kv_compressed_bytes;

    let hash_after = m_lm4.fnv1a_checksum();
    assert_eq!(
        hash_before, hash_after,
        "Post-Hoc Stage 5 modified frozen backbone weights!"
    );

    println!(
        "{:<38} | {:>6.1}K | Multi {:>6.4} | Val {:>6.4} | {:>5.2}x Mem | Needle {:>5.1}% | Overwr {:>5.1}% | Phase {:>5.1}% | Avg {:>5.1}%",
        "Stage5b_Control_FIFO20_RowINT8",
        m_lm4.num_params() as f64 / 1000.0,
        multi_bpb_fifo,
        real_bpb_fifo,
        (fp32_b_fifo as f64) / (comp_b_fifo.max(1) as f64),
        needle_fifo,
        ov_fifo,
        cyc_fifo,
        avg_fifo
    );
    println!(
        "{:<38} | {:>6.1}K | Multi {:>6.4} | Val {:>6.4} | {:>5.2}x Mem | Needle {:>5.1}% | Overwr {:>5.1}% | Phase {:>5.1}% | Avg {:>5.1}%",
        "Stage5_Omega_GateSight20_FwRT_Ruiz",
        m_lm4.num_params() as f64 / 1000.0,
        multi_bpb_gs,
        real_bpb_gs,
        (fp32_b_gs as f64) / (comp_b_gs.max(1) as f64),
        needle_gs,
        ov_gs,
        cyc_gs,
        avg_gs
    );
    println!(
        "  [Frozen Backbone FNV-1a Verified]: 0x{:016x} == 0x{:016x} | Memory: {} B -> {} B ({:.2}x compression)",
        hash_before,
        hash_after,
        fp32_b_gs,
        comp_b_gs,
        (fp32_b_gs as f64) / (comp_b_gs.max(1) as f64)
    );

    rows_out.push(StageEvalRow {
        stage_name: "Stage5b_Control_FIFO20_RowINT8",
        params: m_lm4.num_params(),
        weight_fnv1a: hash_after,
        multiling_utf8_bpb: multi_bpb_fifo,
        real_val_utf8_bpb: real_bpb_fifo,
        train_kb_per_sec: rows_out[4].train_kb_per_sec,
        ood_needle_recall_pct: needle_fifo,
        role_overwrite_acc_pct: ov_fifo,
        ood_cyclic_phase_acc_pct: cyc_fifo,
        avg_capability_pct: avg_fifo,
        total_mem_fp32_bytes: fp32_b_fifo,
        total_mem_comp_bytes: comp_b_fifo,
        compression_ratio: (fp32_b_fifo as f64) / (comp_b_fifo.max(1) as f64),
    });

    rows_out.push(StageEvalRow {
        stage_name: "Stage5_Omega_GateSight20_FwRT_Ruiz",
        params: m_lm4.num_params(),
        weight_fnv1a: hash_after,
        multiling_utf8_bpb: multi_bpb_gs,
        real_val_utf8_bpb: real_bpb_gs,
        train_kb_per_sec: rows_out[4].train_kb_per_sec,
        ood_needle_recall_pct: needle_gs,
        role_overwrite_acc_pct: ov_gs,
        ood_cyclic_phase_acc_pct: cyc_gs,
        avg_capability_pct: avg_gs,
        total_mem_fp32_bytes: fp32_b_gs,
        total_mem_comp_bytes: comp_b_gs,
        compression_ratio: (fp32_b_gs as f64) / (comp_b_gs.max(1) as f64),
    });

    export_omega_json(&rigor, &rows_out, has_real_shards);
    (rigor, rows_out)
}

fn export_omega_json(rigor: &OmegaRigorReport, rows: &[StageEvalRow], has_real_shards: bool) {
    let _ = fs::create_dir_all("experiments");
    let mut json = String::with_capacity(8192);
    json.push_str("{\n");
    json.push_str("  \"architecture\": \"Galois-Omega (Unified All-5 Tokenizer-Free Elastic Hybrid Backbone)\",\n");
    json.push_str(&format!("  \"real_utf8_shards_used\": {},\n", has_real_shards));
    json.push_str("  \"rigor_verification\": {\n");
    json.push_str(&format!("    \"ube_roundtrip_errors\": {},\n", rigor.ube_roundtrip_errors));
    json.push_str(&format!(
        "    \"ube_ja_symbol_reduction_pct\": {:.4},\n",
        rigor.ube_ja_symbol_reduction_pct
    ));
    json.push_str(&format!(
        "    \"deepmem_lift_max_diff\": {:.6e},\n",
        rigor.deepmem_lift_max_diff
    ));
    json.push_str(&format!(
        "    \"deepmem_carrier_bit_errors\": {},\n",
        rigor.deepmem_carrier_bit_errors
    ));
    json.push_str(&format!(
        "    \"stiefel_max_ortho_err\": {:.6e},\n",
        rigor.stiefel_max_ortho_err
    ));
    json.push_str(&format!(
        "    \"causality_fp32_max_prefix_diff\": {:.6e},\n",
        rigor.causality_fp32_max_prefix_diff
    ));
    json.push_str(&format!(
        "    \"causality_posthoc_max_prefix_diff\": {:.6e},\n",
        rigor.causality_posthoc_max_prefix_diff
    ));
    json.push_str(&format!(
        "    \"fd_grad_max_rel_err\": {:.6e},\n",
        rigor.fd_grad_max_rel_err
    ));
    json.push_str(&format!(
        "    \"unlearn_erased_residual\": {:.6e},\n",
        rigor.unlearn_erased_residual
    ));
    json.push_str(&format!(
        "    \"unlearn_bystander_cos\": {:.8},\n",
        rigor.unlearn_bystander_cos
    ));
    json.push_str(&format!(
        "    \"ruiz_int8_weak_tail_err_pct\": {:.4},\n",
        rigor.ruiz_int8_weak_tail_err_pct
    ));
    json.push_str(&format!(
        "    \"row_int8_weak_tail_err_pct\": {:.4}\n",
        rigor.row_int8_weak_tail_err_pct
    ));
    json.push_str("  },\n");
    json.push_str("  \"progressive_ablation\": [\n");
    for (idx, r) in rows.iter().enumerate() {
        json.push_str("    {\n");
        json.push_str(&format!("      \"stage\": \"{}\",\n", r.stage_name));
        json.push_str(&format!("      \"params\": {},\n", r.params));
        json.push_str(&format!(
            "      \"weight_fnv1a\": \"0x{:016x}\",\n",
            r.weight_fnv1a
        ));
        json.push_str(&format!(
            "      \"multilingual_utf8_bpb\": {:.6},\n",
            r.multiling_utf8_bpb
        ));
        json.push_str(&format!(
            "      \"real_val_utf8_bpb\": {:.6},\n",
            r.real_val_utf8_bpb
        ));
        json.push_str(&format!(
            "      \"train_kb_per_sec\": {:.3},\n",
            r.train_kb_per_sec
        ));
        json.push_str(&format!(
            "      \"ood_needle_recall_pct\": {:.2},\n",
            r.ood_needle_recall_pct
        ));
        json.push_str(&format!(
            "      \"role_overwrite_acc_pct\": {:.2},\n",
            r.role_overwrite_acc_pct
        ));
        json.push_str(&format!(
            "      \"ood_cyclic_phase_acc_pct\": {:.2},\n",
            r.ood_cyclic_phase_acc_pct
        ));
        json.push_str(&format!(
            "      \"avg_capability_pct\": {:.2},\n",
            r.avg_capability_pct
        ));
        json.push_str(&format!(
            "      \"total_mem_fp32_bytes\": {},\n",
            r.total_mem_fp32_bytes
        ));
        json.push_str(&format!(
            "      \"total_mem_comp_bytes\": {},\n",
            r.total_mem_comp_bytes
        ));
        json.push_str(&format!(
            "      \"compression_ratio\": {:.4}\n",
            r.compression_ratio
        ));
        if idx + 1 < rows.len() {
            json.push_str("    },\n");
        } else {
            json.push_str("    }\n");
        }
    }
    json.push_str("  ]\n}\n");
    fs::write("experiments/galois_omega_unified.json", json)
        .expect("write experiments/galois_omega_unified.json");
    println!("[SAVED] experiments/galois_omega_unified.json");
}

pub fn run_cli(args: &[String]) {
    let only_verify = args.iter().any(|a| a == "--verify" || a == "verify");
    let quick = args.iter().any(|a| a == "--quick" || a == "quick");
    if only_verify {
        let r = verify_omega_rigor();
        println!(
            "[PASS] Galois-Omega Rigor Suite: UBE_err={} | Lift_diff={:.2e} | Stiefel={:.2e} | Leak_FP32={:.2e} | Leak_PostHoc={:.2e} | FD_grad={:.3e}",
            r.ube_roundtrip_errors,
            r.deepmem_lift_max_diff,
            r.stiefel_max_ortho_err,
            r.causality_fp32_max_prefix_diff,
            r.causality_posthoc_max_prefix_diff,
            r.fd_grad_max_rel_err
        );
        return;
    }
    let _ = run_omega_benchmarks(quick);
}
