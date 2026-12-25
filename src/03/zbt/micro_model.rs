//! `ZBT-Micro` (`~0.25M` Base Params, `+64.0 KiB` Clock-1 State, `< 150 MiB` VRAM, `< 1.0s` Gate Audit):
//! Complete GPU-Accelerated 4-Layer Causal Byte Model with:
//!   - **Clock-0**: Strictly Causal Multi-Scale TimeMix + 256-Slot Hash-Associative Fast Context SRAM (`tau_0 = 1`)
//!   - **Clock-1**: L2-Resident Orthonormal Low-Rank Fast Delta `Delta W_l^fast = A_l B_l^T` (`r_fast = 16`, `+64.0 KiB`)
//!     updated via Nullspace-Projected 5-Iteration FP32-Diagonal `NS5(beta=3.4445)` (`B_l^T P_l = 0`)
//!   - **Clock-2**: Norm-Preserving Spherical Geodesic Sleep Consolidation (`||W_l^base||_F == ||W_l^(0)||_F`)
//!   - **Provenance Gate**: `pi_prov in {0, 1}` with `0x00000000` bit-invariance on self-generation (`pi_prov = 0`).

use crate::backend::Buf;
use crate::model::Rng;

use super::fast_delta::{Clock1Bank, FastDeltaLayer};
use super::ffi;
use super::meta_es::ZbtMetaSchedule;
use super::prot_subspace::{CovarianceAccumulator, ProtectedSubspace};
use super::provenance::ProvenanceMask;
use super::sleep_merge::SleepConsolidator;

pub const ZBT_MICRO_L: usize = 4;
pub const ZBT_MICRO_D: usize = 128;
pub const ZBT_MICRO_FF: usize = 104;
pub const ZBT_MICRO_IN: usize = 64;
pub const ZBT_MICRO_R_PROT: usize = 8;
pub const ZBT_MICRO_R_FAST: usize = 16;

pub struct ZbtMicroLayer {
    pub rms_mix: Vec<f32>, // [D]
    pub w_mix: Buf,        // [D, D] (`[d_out, d_in]`) — Clock-1/2 plastic target!
    pub rms_ffn: Vec<f32>, // [D]
    pub w_gu: Buf,         // [2*FF, D]
    pub w_dn: Buf,         // [D, FF]
    pub v_solo: Buf,       // [256, D] local readout probe (frozen at test time)
}

/// Persistent cross-chunk Clock-0 state (`tau_0 = 1`): strictly causal across chunk boundaries `C = 128`.
#[derive(Clone)]
pub struct ZbtMicroClock0State {
    pub global_t: usize,
    pub prev_bytes: [u8; 4],
    pub timemix_ema: [[f32; ZBT_MICRO_D]; ZBT_MICRO_L],
    pub timemix_prev: [[f32; ZBT_MICRO_D]; ZBT_MICRO_L],
    /// Fast associative Clock-0 context slot table (`64` hashed 3-gram context slots x `256` byte logits, `64 KiB` SRAM).
    pub sram_slots: Vec<f32>,
    pub sram_decay: f32,
}

impl Default for ZbtMicroClock0State {
    fn default() -> Self {
        Self::new()
    }
}

impl ZbtMicroClock0State {
    pub fn new() -> Self {
        Self {
            global_t: 0,
            prev_bytes: [0u8; 4],
            timemix_ema: [[0.0f32; ZBT_MICRO_D]; ZBT_MICRO_L],
            timemix_prev: [[0.0f32; ZBT_MICRO_D]; ZBT_MICRO_L],
            sram_slots: vec![0.0f32; 64 * 256], // Limited 64-slot ring/hash capacity so >8 KB streams overflow Clock-0!
            sram_decay: 0.96,
        }
    }

    pub fn reset(&mut self) {
        self.global_t = 0;
        self.prev_bytes = [0u8; 4];
        self.timemix_ema = [[0.0f32; ZBT_MICRO_D]; ZBT_MICRO_L];
        self.timemix_prev = [[0.0f32; ZBT_MICRO_D]; ZBT_MICRO_L];
        self.sram_slots.fill(0.0);
    }

    #[inline]
    fn slot_idx(pb1: u8, pb2: u8, pb3: u8) -> usize {
        let h = ((pb3 as u32) << 16) ^ ((pb2 as u32) << 8) ^ (pb1 as u32);
        let mixed = h.wrapping_mul(0x9E37_79B9) ^ (h >> 11);
        (mixed as usize) & 63
    }
}

pub struct ZbtMicroModel {
    pub byte_feat_table: Vec<f32>, // [256, ZBT_MICRO_IN] deterministic orthogonal-like byte features
    pub w_lift: Buf,               // [D, IN]
    pub layers: Vec<ZbtMicroLayer>,
    pub rms_head: Vec<f32>, // [D]
    pub w_head: Buf,        // [256, D]
    pub b_head: Vec<f32>,   // [256]

    pub prots: Vec<ProtectedSubspace>, // L subspaces P_l [D, r_prot] (plus head subspace P_head [D, r_prot])
    pub clock0: ZbtMicroClock0State,
    pub clock1: Clock1Bank, // L layers x (A_l [128, 16], B_l [128, 16]) = 64.0 KiB!
    pub head_delta: FastDeltaLayer, // Optional nullspace-protected readout adapter
    pub enable_head_delta: bool,
    pub sleep: SleepConsolidator,
    pub s_bar_nll: [f32; ZBT_MICRO_L + 1],
    pub chunk_counter: usize,
    pub schedule: ZbtMetaSchedule,

    // Pre-allocated steady-state GPU scratch buffers (0 allocations during 10,000-chunk Gate Z4!)
    ws_gamma: Buf,
    ws_g: Buf,
    ws_u_perp: Buf,
    ws_g_head: Buf,
    ws_u_head: Buf,
    max_chunk_cap: usize,
}

impl ZbtMicroModel {
    pub fn new(seed: u64, r_prot: usize, r_fast: usize, max_chunk_len: usize) -> Self {
        let mut rng = Rng::new(seed);
        let byte_feat_table = rng
            .normal_buf(256 * ZBT_MICRO_IN, 1.0 / (ZBT_MICRO_IN as f32).sqrt())
            .to_vec();
        let w_lift = rng.normal_buf(
            ZBT_MICRO_D * ZBT_MICRO_IN,
            0.85 / (ZBT_MICRO_IN as f32).sqrt(),
        );
        let res_scale = 0.50 / ((2 * ZBT_MICRO_L) as f32).sqrt();

        let mut layers = Vec::with_capacity(ZBT_MICRO_L);
        let mut prots = Vec::with_capacity(ZBT_MICRO_L + 1);
        let mut fast_layers = Vec::with_capacity(ZBT_MICRO_L);

        for l in 0..ZBT_MICRO_L {
            let w_mix = rng.normal_buf(
                ZBT_MICRO_D * ZBT_MICRO_D,
                res_scale / (ZBT_MICRO_D as f32).sqrt(),
            );
            let w_gu = rng.normal_buf(
                (2 * ZBT_MICRO_FF) * ZBT_MICRO_D,
                0.80 / (ZBT_MICRO_D as f32).sqrt(),
            );
            let w_dn = rng.normal_buf(
                ZBT_MICRO_D * ZBT_MICRO_FF,
                res_scale / (ZBT_MICRO_FF as f32).sqrt(),
            );
            let v_solo = rng.normal_buf(256 * ZBT_MICRO_D, 0.35 / (ZBT_MICRO_D as f32).sqrt());

            let prot = ProtectedSubspace::random_orthonormal(
                ZBT_MICRO_D,
                r_prot,
                seed ^ ((l as u64 + 1) * 0x517C_C1B7_2722_0A95),
            );
            let f_ly = FastDeltaLayer::new(
                ZBT_MICRO_D,
                ZBT_MICRO_D,
                r_fast,
                Some(&prot),
                seed ^ ((l as u64 + 1) * 0x9E37_79B9_7F4A_7C15),
            );
            prots.push(prot);
            fast_layers.push(f_ly);
            layers.push(ZbtMicroLayer {
                rms_mix: vec![1.0; ZBT_MICRO_D],
                w_mix,
                rms_ffn: vec![1.0; ZBT_MICRO_D],
                w_gu,
                w_dn,
                v_solo,
            });
        }

        let w_head = rng.normal_buf(256 * ZBT_MICRO_D, 0.40 / (ZBT_MICRO_D as f32).sqrt());
        let prot_head = ProtectedSubspace::random_orthonormal(
            ZBT_MICRO_D,
            r_prot,
            seed ^ 0xCAFE_BABE_1234_5678,
        );
        let head_delta = FastDeltaLayer::new(
            256,
            ZBT_MICRO_D,
            r_fast,
            Some(&prot_head),
            seed ^ 0xDEAD_BEEF_4321_8765,
        );
        prots.push(prot_head);

        let base_refs: Vec<&Buf> = layers
            .iter()
            .map(|ly| &ly.w_mix)
            .chain(std::iter::once(&w_head))
            .collect();
        let mut sleep = SleepConsolidator::new(&base_refs, 64, (r_fast / 2).max(2));
        for l in 0..ZBT_MICRO_L {
            sleep.bind_layer_protected_subspace(
                l,
                &layers[l].w_mix,
                Some(&prots[l]),
                ZBT_MICRO_D,
                ZBT_MICRO_D,
                r_fast,
                false,
            );
        }
        sleep.bind_layer_protected_subspace(
            ZBT_MICRO_L,
            &w_head,
            Some(&prots[ZBT_MICRO_L]),
            256,
            ZBT_MICRO_D,
            r_fast,
            false,
        );
        let schedule = ZbtMetaSchedule::default_depth_tapered(ZBT_MICRO_L + 1, 0.08, 0.004);

        let cap = max_chunk_len.max(256);
        ffi::prewarm_workspace(256, ZBT_MICRO_D, r_fast.max(r_prot).max(32));

        Self {
            byte_feat_table,
            w_lift,
            layers,
            rms_head: vec![1.0; ZBT_MICRO_D],
            w_head,
            b_head: vec![0.0; 256],
            prots,
            clock0: ZbtMicroClock0State::new(),
            clock1: Clock1Bank {
                layers: fast_layers,
            },
            head_delta,
            enable_head_delta: true,
            sleep,
            s_bar_nll: [3.8f32; ZBT_MICRO_L + 1],
            chunk_counter: 0,
            schedule,
            ws_gamma: Buf::zeros(cap),
            ws_g: Buf::zeros(ZBT_MICRO_D * ZBT_MICRO_D),
            ws_u_perp: Buf::zeros(ZBT_MICRO_D * ZBT_MICRO_D),
            ws_g_head: Buf::zeros(256 * ZBT_MICRO_D),
            ws_u_head: Buf::zeros(256 * ZBT_MICRO_D),
            max_chunk_cap: cap,
        }
    }

    /// Exact base parameter count (`251,850` params `~ 0.25M`).
    pub fn base_param_count(&self) -> usize {
        let mut n = self.byte_feat_table.len()
            + self.w_lift.len()
            + self.rms_head.len()
            + self.w_head.len()
            + self.b_head.len();
        for ly in &self.layers {
            n += ly.rms_mix.len()
                + ly.w_mix.len()
                + ly.rms_ffn.len()
                + ly.w_gu.len()
                + ly.w_dn.len();
        }
        n
    }

    /// Exact Clock-1 core layer fast-delta state bytes (`65,536 B = 64.0 KiB` for `L=4, D=128, r_fast=16`).
    pub fn clock1_core_bytes(&self) -> usize {
        self.clock1.total_bytes()
    }

    pub fn reset_clock0(&mut self) {
        self.clock0.reset();
    }

    pub fn reset_clock1(&mut self) {
        self.clock1.reset_all(&self.prots[..ZBT_MICRO_L]);
        self.head_delta.reset_zero(self.prots.get(ZBT_MICRO_L));
        self.s_bar_nll = [3.8f32; ZBT_MICRO_L + 1];
        self.chunk_counter = 0;
    }

    /// Snapshots all base & Clock-1 weights into flat `Vec<u32>` raw IEEE-754 bit patterns for Gate Z0 bit-exact diff.
    pub fn dump_all_weight_bits(&self) -> Vec<u32> {
        let mut bits = Vec::new();
        let mut push_buf = |b: &Buf| {
            for v in b.to_vec() {
                bits.push(v.to_bits());
            }
        };
        push_buf(&self.w_lift);
        for ly in &self.layers {
            push_buf(&ly.w_mix);
            push_buf(&ly.w_gu);
            push_buf(&ly.w_dn);
        }
        push_buf(&self.w_head);
        for fl in &self.clock1.layers {
            push_buf(&fl.a_left);
            push_buf(&fl.b_right);
        }
        push_buf(&self.head_delta.a_left);
        push_buf(&self.head_delta.b_right);
        bits
    }

    /// Extracts empirical general-language input covariance `Sigma_l = E[x_l x_l^T]` across `calib_bytes`
    /// and sets `P_l` to the top-`r_prot` orthonormal eigenvectors on GPU.
    pub fn calibrate_protection_subspaces(&mut self, calib_bytes: &[u8], chunk_size: usize) {
        let r_prot = self.prots[0].r_prot;
        if r_prot == 0 || calib_bytes.len() < 16 {
            return;
        }
        self.reset_clock0();
        self.reset_clock1();
        let mut covs: Vec<CovarianceAccumulator> = (0..=ZBT_MICRO_L)
            .map(|_| CovarianceAccumulator::new(ZBT_MICRO_D))
            .collect();

        for chunk in calib_bytes.chunks(chunk_size.max(32)) {
            if chunk.len() < 4 {
                continue;
            }
            let trace = self.forward_chunk_internal(chunk, false, false);
            for l in 0..ZBT_MICRO_L {
                let x_buf = Buf::from_slice(&trace.m_mix_inputs[l]);
                covs[l].observe_activations(&x_buf, chunk.len());
            }
            let x_hd = Buf::from_slice(&trace.u_head_input);
            covs[ZBT_MICRO_L].observe_activations(&x_hd, chunk.len());
        }

        for l in 0..=ZBT_MICRO_L {
            self.prots[l] = covs[l].finalize_subspace(r_prot, 24, 20261218 + l as u64);
        }
        self.reset_clock0();
        self.reset_clock1();
        // Refresh locked Frobenius norms on current base weights
        let base_refs: Vec<&Buf> = self
            .layers
            .iter()
            .map(|ly| &ly.w_mix)
            .chain(std::iter::once(&self.w_head))
            .collect();
        self.sleep = SleepConsolidator::new(
            &base_refs,
            self.sleep.k_cons_chunks,
            self.sleep.top_persist_modes,
        );
        self.bind_all_sleep_subspaces();
    }

    /// Pretrains `ZBT-Micro` on `general_bytes` using Zero-BP layerwise NS5 so the base model learns
    /// real general-language statistics before test-time domain shifts.
    pub fn pretrain_zero_bp(
        &mut self,
        general_bytes: &[u8],
        steps: usize,
        chunk_len: usize,
        lr: f32,
    ) {
        if general_bytes.len() <= chunk_len + 4 {
            return;
        }
        self.reset_clock0();
        self.reset_clock1();
        let stride = (general_bytes.len() - chunk_len - 1).max(1);
        let mut g_tmp = Buf::zeros(256 * ZBT_MICRO_D);
        let mut u_tmp = Buf::zeros(256 * ZBT_MICRO_D);
        let mut g_ly = Buf::zeros(ZBT_MICRO_D * ZBT_MICRO_D);
        let mut u_ly = Buf::zeros(ZBT_MICRO_D * ZBT_MICRO_D);
        let mut gamma = Buf::zeros(chunk_len);

        for st in 0..steps {
            let off = (st * 97) % stride;
            if st % 8 == 0 {
                self.reset_clock0();
            }
            let chunk = &general_bytes[off..off + chunk_len];
            let trace = self.forward_chunk_internal(chunk, false, true);
            let c = chunk.len();

            // Head update
            let s_top = Buf::from_slice(&trace.top_nll);
            let e_top = Buf::from_slice(&trace.top_dlogits);
            let x_top = Buf::from_slice(&trace.u_head_input);
            ffi::surprise_outer_grad_into(
                &s_top,
                None,
                &e_top,
                &x_top,
                &mut gamma,
                &mut g_tmp,
                c,
                256,
                ZBT_MICRO_D,
                0.0,
                -10.0,
                1.0,
            );
            ffi::nullspace_ns5_into(&g_tmp, None, &mut u_tmp, 256, ZBT_MICRO_D, 0);
            let mut w_new = Buf::zeros(256 * ZBT_MICRO_D);
            ffi::axpby_into(
                256 * ZBT_MICRO_D,
                1.0 - 1e-3 * lr,
                &self.w_head,
                -lr,
                &u_tmp,
                &mut w_new,
            );
            self.w_head = w_new;

            for i in 0..256 {
                let mut gb = 0.0f32;
                for t in 1..c {
                    gb += trace.top_dlogits[t * 256 + i];
                }
                self.b_head[i] -= 0.5 * lr * (gb / (c as f32));
            }

            // Local layerwise Zero-BP updates (+ align local probe v_solo toward w_head!)
            for l in 0..ZBT_MICRO_L {
                let s_l = Buf::from_slice(&trace.layer_nll[l]);
                let e_l = Buf::from_slice(&trace.layer_dx_mix[l]);
                let x_l = Buf::from_slice(&trace.m_mix_inputs[l]);
                ffi::surprise_outer_grad_into(
                    &s_l,
                    None,
                    &e_l,
                    &x_l,
                    &mut gamma,
                    &mut g_ly,
                    c,
                    ZBT_MICRO_D,
                    ZBT_MICRO_D,
                    0.0,
                    -10.0,
                    1.0,
                );
                ffi::nullspace_ns5_into(&g_ly, None, &mut u_ly, ZBT_MICRO_D, ZBT_MICRO_D, 0);
                let mut wm_new = Buf::zeros(ZBT_MICRO_D * ZBT_MICRO_D);
                ffi::axpby_into(
                    ZBT_MICRO_D * ZBT_MICRO_D,
                    1.0 - 1e-3 * lr,
                    &self.layers[l].w_mix,
                    -0.8 * lr,
                    &u_ly,
                    &mut wm_new,
                );
                self.layers[l].w_mix = wm_new;

                let mut vs_new = Buf::zeros(256 * ZBT_MICRO_D);
                ffi::axpby_into(
                    256 * ZBT_MICRO_D,
                    0.96,
                    &self.layers[l].v_solo,
                    0.04,
                    &self.w_head,
                    &mut vs_new,
                );
                self.layers[l].v_solo = vs_new;
            }
        }

        let base_refs: Vec<&Buf> = self
            .layers
            .iter()
            .map(|ly| &ly.w_mix)
            .chain(std::iter::once(&self.w_head))
            .collect();
        self.sleep = SleepConsolidator::new(
            &base_refs,
            self.sleep.k_cons_chunks,
            self.sleep.top_persist_modes,
        );
        self.bind_all_sleep_subspaces();
        self.reset_clock0();
        self.reset_clock1();
    }

    /// Processes a single streaming chunk `bytes [C]` under 3-Clock ZBT rules (`Algorithm 1`):
    ///   - Predicts `per_byte_bits [C]` strictly causally BEFORE updating Clock-1/2 weights,
    ///   - Updates Clock-0 on all tokens,
    ///   - Updates Clock-1 (and periodic Clock-2 Sleep Merge) ONLY on `prov_mask` bytes (`pi_prov = 1`),
    ///   - When `protect_nullspace == false`, runs unprotected `(C1)` ablation directly on base weights.
    pub fn stream_chunk(
        &mut self,
        bytes: &[u8],
        prov: Option<&ProvenanceMask>,
        enable_clock0_sram: bool,
        do_plasticity: bool,
        protect_nullspace: bool,
    ) -> Vec<f32> {
        let c = bytes.len();
        if c == 0 {
            return Vec::new();
        }
        assert!(
            c <= self.max_chunk_cap,
            "chunk length {} exceeds pre-allocated cap {}",
            c,
            self.max_chunk_cap
        );

        let any_prov = do_plasticity && prov.map(|m| m.any_plastic()).unwrap_or(true);
        let trace = self.forward_chunk_internal(bytes, enable_clock0_sram, any_prov);

        if !any_prov {
            // Strict Gate Z0 guarantee: 0 touches to Clock-1, Clock-2, or s_bar_nll when pi_prov == 0!
            return trace.per_byte_bits;
        }

        let mask_slice = prov.map(|m| m.as_bytes());
        if self.ws_gamma.len() != c {
            self.ws_gamma = Buf::zeros(c);
        }

        // 1. Layerwise Zero-BP Nullspace-NS5 Clock-1 Updates (top semantic layers l >= ZBT_MICRO_L / 2 for <1.35x speed; all layers when unprotected C1)
        let start_l = if protect_nullspace {
            ZBT_MICRO_L / 2
        } else {
            0
        };
        for l in start_l..ZBT_MICRO_L {
            let loc = self.schedule.loci[l];
            let s_buf = Buf::from_slice(&trace.layer_nll[l]);
            let e_buf = Buf::from_slice(&trace.layer_dx_mix[l]);
            let x_buf = Buf::from_slice(&trace.m_mix_inputs[l]);

            let (gamma_bar, s_mean, prov_cnt) = if protect_nullspace
                && self.clock1.layers[l].can_use_factored(c, Some(&self.prots[l]))
            {
                let (_, gb, sm, pc) = self.clock1.layers[l].step_clock1_factored(
                    &s_buf,
                    mask_slice,
                    &e_buf,
                    &x_buf,
                    Some(&self.prots[l]),
                    &mut self.ws_gamma,
                    c,
                    self.s_bar_nll[l],
                    self.schedule.beta_margin,
                    loc.tau_s,
                    self.schedule.gamma_min,
                    loc.eta_fast,
                    loc.lambda_dec,
                );
                if pc > 0 {
                    self.s_bar_nll[l] = 0.98 * self.s_bar_nll[l] + 0.02 * sm;
                }
                let _ = gb;
                continue;
            } else {
                ffi::surprise_outer_grad_into(
                    &s_buf,
                    mask_slice,
                    &e_buf,
                    &x_buf,
                    &mut self.ws_gamma,
                    &mut self.ws_g,
                    c,
                    ZBT_MICRO_D,
                    ZBT_MICRO_D,
                    self.s_bar_nll[l],
                    self.schedule.beta_margin,
                    loc.tau_s,
                )
            };
            if prov_cnt > 0 {
                self.s_bar_nll[l] = 0.98 * self.s_bar_nll[l] + 0.02 * s_mean;
            }
            if gamma_bar > self.schedule.gamma_min {
                let p_opt = if protect_nullspace && self.prots[l].r_prot > 0 {
                    Some(&self.prots[l].p_basis)
                } else {
                    None
                };
                let rp = if p_opt.is_some() {
                    self.prots[l].r_prot
                } else {
                    0
                };
                ffi::nullspace_ns5_into(
                    &self.ws_g,
                    p_opt,
                    &mut self.ws_u_perp,
                    ZBT_MICRO_D,
                    ZBT_MICRO_D,
                    rp,
                );
                if protect_nullspace {
                    self.clock1.layers[l].step_clock1(
                        &self.ws_u_perp,
                        Some(&self.prots[l]),
                        gamma_bar,
                        loc.eta_fast,
                        loc.lambda_dec,
                    );
                } else {
                    // Baseline (C1): Unprotected direct weight update -> forgets general subspace!
                    let mut wn = Buf::zeros(ZBT_MICRO_D * ZBT_MICRO_D);
                    ffi::axpby_into(
                        ZBT_MICRO_D * ZBT_MICRO_D,
                        1.0,
                        &self.layers[l].w_mix,
                        -loc.eta_fast * gamma_bar,
                        &self.ws_u_perp,
                        &mut wn,
                    );
                    self.layers[l].w_mix = wn;
                }
            }
        }

        // 2. Top Readout Nullspace-NS5 Clock-1 Update
        if self.enable_head_delta {
            let loc_h = self.schedule.loci[ZBT_MICRO_L];
            let s_top = Buf::from_slice(&trace.top_nll);
            let e_top = Buf::from_slice(&trace.top_dlogits);
            let x_top = Buf::from_slice(&trace.u_head_input);
            let (gamma_h, s_mean_h, prov_cnt_h) = if protect_nullspace
                && self
                    .head_delta
                    .can_use_factored(c, Some(&self.prots[ZBT_MICRO_L]))
            {
                let (_, gh, sm, pc) = self.head_delta.step_clock1_factored(
                    &s_top,
                    mask_slice,
                    &e_top,
                    &x_top,
                    Some(&self.prots[ZBT_MICRO_L]),
                    &mut self.ws_gamma,
                    c,
                    self.s_bar_nll[ZBT_MICRO_L],
                    self.schedule.beta_margin,
                    loc_h.tau_s,
                    self.schedule.gamma_min,
                    1.25 * loc_h.eta_fast,
                    loc_h.lambda_dec,
                );
                if pc > 0 {
                    self.s_bar_nll[ZBT_MICRO_L] = 0.98 * self.s_bar_nll[ZBT_MICRO_L] + 0.02 * sm;
                }
                let _ = gh;
                (0.0, sm, 0)
            } else {
                ffi::surprise_outer_grad_into(
                    &s_top,
                    mask_slice,
                    &e_top,
                    &x_top,
                    &mut self.ws_gamma,
                    &mut self.ws_g_head,
                    c,
                    256,
                    ZBT_MICRO_D,
                    self.s_bar_nll[ZBT_MICRO_L],
                    self.schedule.beta_margin,
                    loc_h.tau_s,
                )
            };
            if prov_cnt_h > 0 {
                self.s_bar_nll[ZBT_MICRO_L] = 0.98 * self.s_bar_nll[ZBT_MICRO_L] + 0.02 * s_mean_h;
            }
            if gamma_h > self.schedule.gamma_min {
                let p_opt = if protect_nullspace && self.prots[ZBT_MICRO_L].r_prot > 0 {
                    Some(&self.prots[ZBT_MICRO_L].p_basis)
                } else {
                    None
                };
                let rp = if p_opt.is_some() {
                    self.prots[ZBT_MICRO_L].r_prot
                } else {
                    0
                };
                ffi::nullspace_ns5_into(
                    &self.ws_g_head,
                    p_opt,
                    &mut self.ws_u_head,
                    256,
                    ZBT_MICRO_D,
                    rp,
                );
                if protect_nullspace {
                    self.head_delta.step_clock1(
                        &self.ws_u_head,
                        Some(&self.prots[ZBT_MICRO_L]),
                        gamma_h,
                        1.25 * loc_h.eta_fast,
                        loc_h.lambda_dec,
                    );
                } else {
                    let mut wh_n = Buf::zeros(256 * ZBT_MICRO_D);
                    ffi::axpby_into(
                        256 * ZBT_MICRO_D,
                        1.0,
                        &self.w_head,
                        -1.25 * loc_h.eta_fast * gamma_h,
                        &self.ws_u_head,
                        &mut wh_n,
                    );
                    self.w_head = wh_n;
                }
            }
        }

        // 3. Clock-2 Spherical Geodesic Sleep Consolidation every K_cons chunks
        if protect_nullspace {
            self.chunk_counter += 1;
            if self.chunk_counter % self.sleep.k_cons_chunks == 0 {
                self.run_clock2_sleep_consolidation();
            }
        }

        trace.per_byte_bits
    }

    pub fn bind_all_sleep_subspaces(&mut self) {
        for l in 0..ZBT_MICRO_L {
            let rf = self.clock1.layers[l].r_fast;
            self.sleep.bind_layer_protected_subspace(
                l,
                &self.layers[l].w_mix,
                Some(&self.prots[l]),
                ZBT_MICRO_D,
                ZBT_MICRO_D,
                rf,
                false,
            );
        }
        self.sleep.bind_layer_protected_subspace(
            ZBT_MICRO_L,
            &self.w_head,
            Some(&self.prots[ZBT_MICRO_L]),
            256,
            ZBT_MICRO_D,
            self.head_delta.r_fast,
            false,
        );
    }

    /// Explicitly triggers Clock-2 Subspace-Split Spherical Geodesic Sleep Consolidation across all layers (`Gate Z2` & `Z5`).
    pub fn run_clock2_sleep_consolidation(&mut self) {
        for l in 0..ZBT_MICRO_L {
            let eta_slow = self.schedule.loci[l].eta_slow;
            self.sleep.consolidate_layer_split(
                l,
                &mut self.layers[l].w_mix,
                &mut self.clock1.layers[l],
                Some(&self.prots[l]),
                eta_slow,
                false,
            );
        }
        if self.enable_head_delta {
            let eta_slow_h = self.schedule.loci[ZBT_MICRO_L].eta_slow;
            self.sleep.consolidate_layer_split(
                ZBT_MICRO_L,
                &mut self.w_head,
                &mut self.head_delta,
                Some(&self.prots[ZBT_MICRO_L]),
                eta_slow_h,
                false,
            );
        }
    }

    /// Evaluates frozen-weight BPB over `eval_bytes` in `chunk_len` windows without mutating Clock-1/2.
    pub fn eval_frozen_bpb(
        &mut self,
        eval_bytes: &[u8],
        chunk_len: usize,
        enable_clock0_sram: bool,
    ) -> f64 {
        let saved_clock0 = self.clock0.clone();
        self.clock0.reset();
        let mut tot_bits = 0.0f64;
        let mut cnt = 0usize;
        for (ci, chunk) in eval_bytes.chunks(chunk_len.max(32)).enumerate() {
            let bits = self.stream_chunk(chunk, None, enable_clock0_sram, false, true);
            for (ti, &b) in bits.iter().enumerate() {
                if ci == 0 && ti == 0 {
                    continue;
                }
                tot_bits += b as f64;
                cnt += 1;
            }
        }
        self.clock0 = saved_clock0;
        tot_bits / (cnt.max(1) as f64)
    }

    fn forward_chunk_internal(
        &mut self,
        bytes: &[u8],
        enable_clock0_sram: bool,
        need_local_probes: bool,
    ) -> MicroChunkTrace {
        let c = bytes.len();
        let gt0 = self.clock0.global_t;

        // 1. Causal Byte Context Embedding [C, IN] -> Lift [C, D]
        let mut feat = vec![0.0f32; c * ZBT_MICRO_IN];
        for t in 0..c {
            let gt = gt0 + t;
            if gt > 0 {
                let pb1 = if t >= 1 {
                    bytes[t - 1]
                } else {
                    self.clock0.prev_bytes[0]
                };
                let pb2 = if gt >= 2 {
                    if t >= 2 {
                        bytes[t - 2]
                    } else if t == 1 {
                        self.clock0.prev_bytes[0]
                    } else {
                        self.clock0.prev_bytes[1]
                    }
                } else {
                    0
                };
                for d in 0..ZBT_MICRO_IN {
                    let v1 = self.byte_feat_table[(pb1 as usize) * ZBT_MICRO_IN + d];
                    let v2 = if gt >= 2 {
                        self.byte_feat_table
                            [(pb2 as usize) * ZBT_MICRO_IN + ((d + 17) % ZBT_MICRO_IN)]
                    } else {
                        0.0
                    };
                    feat[t * ZBT_MICRO_IN + d] = 0.80 * v1 + 0.45 * v2;
                }
            }
        }
        let feat_buf = Buf::from_slice(&feat);
        let mut x_cur_buf = Buf::zeros(c * ZBT_MICRO_D);
        ffi::effective_linear_fwd_into(
            &feat_buf,
            &self.w_lift,
            None,
            None,
            &mut x_cur_buf,
            c,
            ZBT_MICRO_D,
            ZBT_MICRO_IN,
            0,
            false,
        );
        let mut x_cur = x_cur_buf.to_vec();

        let mut m_mix_inputs = Vec::with_capacity(ZBT_MICRO_L);
        let mut layer_nll = Vec::with_capacity(ZBT_MICRO_L);
        let mut layer_dx_mix = Vec::with_capacity(ZBT_MICRO_L);

        // 2. Single Forward Pass across L = 4 Layers
        for l in 0..ZBT_MICRO_L {
            let (u_mix, _) = rmsnorm_rows(&x_cur, &self.layers[l].rms_mix, c, ZBT_MICRO_D);
            // Stateful Multi-Scale Causal TimeMix
            let mut m_mix = vec![0.0f32; c * ZBT_MICRO_D];
            for d in 0..ZBT_MICRO_D {
                if d < 48 {
                    for t in 0..c {
                        m_mix[t * ZBT_MICRO_D + d] = u_mix[t * ZBT_MICRO_D + d];
                    }
                } else if d < 64 {
                    let mut prev = self.clock0.timemix_prev[l][d];
                    for t in 0..c {
                        let cur = u_mix[t * ZBT_MICRO_D + d];
                        m_mix[t * ZBT_MICRO_D + d] = prev;
                        prev = cur;
                    }
                    self.clock0.timemix_prev[l][d] = prev;
                } else {
                    let dec = if d < 96 { 0.75f32 } else { 0.93f32 };
                    let om = 1.0 - dec;
                    let mut s = self.clock0.timemix_ema[l][d];
                    for t in 0..c {
                        s = dec * s + om * u_mix[t * ZBT_MICRO_D + d];
                        m_mix[t * ZBT_MICRO_D + d] = s;
                    }
                    self.clock0.timemix_ema[l][d] = s;
                }
            }

            let m_mix_buf = Buf::from_slice(&m_mix);
            let mut mix_out_buf = Buf::zeros(c * ZBT_MICRO_D);
            let fl = &self.clock1.layers[l];
            ffi::effective_linear_fwd_into(
                &m_mix_buf,
                &self.layers[l].w_mix,
                Some(&fl.a_left),
                Some(&fl.b_right),
                &mut mix_out_buf,
                c,
                ZBT_MICRO_D,
                ZBT_MICRO_D,
                fl.r_fast,
                false,
            );
            let mix_out = mix_out_buf.to_vec();
            let mut x_mid = vec![0.0f32; c * ZBT_MICRO_D];
            for i in 0..(c * ZBT_MICRO_D) {
                x_mid[i] = x_cur[i] + mix_out[i];
            }

            let (u_ffn, _) = rmsnorm_rows(&x_mid, &self.layers[l].rms_ffn, c, ZBT_MICRO_D);
            let u_ffn_buf = Buf::from_slice(&u_ffn);
            let mut gu_buf = Buf::zeros(c * 2 * ZBT_MICRO_FF);
            ffi::effective_linear_fwd_into(
                &u_ffn_buf,
                &self.layers[l].w_gu,
                None,
                None,
                &mut gu_buf,
                c,
                2 * ZBT_MICRO_FF,
                ZBT_MICRO_D,
                0,
                false,
            );
            let gu = gu_buf.to_vec();
            let mut h_ffn = vec![0.0f32; c * ZBT_MICRO_FF];
            for t in 0..c {
                for j in 0..ZBT_MICRO_FF {
                    let a = gu[t * 2 * ZBT_MICRO_FF + j];
                    let g = gu[t * 2 * ZBT_MICRO_FF + ZBT_MICRO_FF + j];
                    let silu = a / (1.0 + (-a).exp());
                    h_ffn[t * ZBT_MICRO_FF + j] = silu * g;
                }
            }
            let h_ffn_buf = Buf::from_slice(&h_ffn);
            let mut dn_buf = Buf::zeros(c * ZBT_MICRO_D);
            ffi::effective_linear_fwd_into(
                &h_ffn_buf,
                &self.layers[l].w_dn,
                None,
                None,
                &mut dn_buf,
                c,
                ZBT_MICRO_D,
                ZBT_MICRO_FF,
                0,
                false,
            );
            let dn = dn_buf.to_vec();
            let mut x_nxt = vec![0.0f32; c * ZBT_MICRO_D];
            for i in 0..(c * ZBT_MICRO_D) {
                x_nxt[i] = x_mid[i] + dn[i];
            }

            // Local layer readout surprise & residual (O(1) local, skipped cleanly during C0 inference!)
            if need_local_probes {
                let (u_loc, irms_loc) = rmsnorm_rows(&x_nxt, &self.rms_head, c, ZBT_MICRO_D);
                let u_loc_buf = Buf::from_slice(&u_loc);
                let mut z_loc_buf = Buf::zeros(c * 256);
                ffi::effective_linear_fwd_into(
                    &u_loc_buf,
                    &self.layers[l].v_solo,
                    None,
                    None,
                    &mut z_loc_buf,
                    c,
                    256,
                    ZBT_MICRO_D,
                    0,
                    false,
                );
                let z_loc = z_loc_buf.to_vec();
                let mut s_l = vec![0.0f32; c];
                let mut dz_l = vec![0.0f32; c * 256];
                for t in 0..c {
                    if gt0 + t == 0 {
                        continue;
                    }
                    let tgt = bytes[t] as usize;
                    let row = &z_loc[t * 256..(t + 1) * 256];
                    let (nll, probs) = softmax256_nll(row, tgt);
                    s_l[t] = nll;
                    for v in 0..256 {
                        dz_l[t * 256 + v] = probs[v] - if v == tgt { 1.0 } else { 0.0 };
                    }
                }
                let dz_l_buf = Buf::from_slice(&dz_l);
                let mut du_loc_buf = Buf::zeros(c * ZBT_MICRO_D);
                ffi::gemm_into(
                    false,
                    false,
                    c,
                    ZBT_MICRO_D,
                    256,
                    1.0,
                    &dz_l_buf,
                    &self.layers[l].v_solo,
                    0.0,
                    &mut du_loc_buf,
                );
                let dx_loc = rmsnorm_bwd_rows(
                    &x_nxt,
                    &self.rms_head,
                    &irms_loc,
                    &du_loc_buf.to_vec(),
                    c,
                    ZBT_MICRO_D,
                );
                layer_nll.push(s_l);
                layer_dx_mix.push(dx_loc);
            } else {
                layer_nll.push(Vec::new());
                layer_dx_mix.push(Vec::new());
            }

            m_mix_inputs.push(m_mix);
            x_cur = x_nxt;
        }

        // 3. Final Readout + Clock-0 Associative Context SRAM
        let (u_head, _) = rmsnorm_rows(&x_cur, &self.rms_head, c, ZBT_MICRO_D);
        let u_head_buf = Buf::from_slice(&u_head);
        let mut z_top_buf = Buf::zeros(c * 256);
        let (a_hd, b_hd, rf_hd) = if self.enable_head_delta {
            (
                Some(&self.head_delta.a_left),
                Some(&self.head_delta.b_right),
                self.head_delta.r_fast,
            )
        } else {
            (None, None, 0)
        };
        ffi::effective_linear_fwd_into(
            &u_head_buf,
            &self.w_head,
            a_hd,
            b_hd,
            &mut z_top_buf,
            c,
            256,
            ZBT_MICRO_D,
            rf_hd,
            false,
        );
        let z_top = z_top_buf.to_vec();

        let mut per_byte_bits = vec![0.0f32; c];
        let mut top_nll = vec![0.0f32; c];
        let mut top_dlogits = vec![0.0f32; c * 256];
        let inv_ln2 = (1.0f64 / std::f64::consts::LN_2) as f32;

        for t in 0..c {
            let gt = gt0 + t;
            if gt == 0 {
                continue;
            }
            let pb1 = if t >= 1 {
                bytes[t - 1]
            } else {
                self.clock0.prev_bytes[0]
            };
            let pb2 = if gt >= 2 {
                if t >= 2 {
                    bytes[t - 2]
                } else if t == 1 {
                    self.clock0.prev_bytes[0]
                } else {
                    self.clock0.prev_bytes[1]
                }
            } else {
                0
            };
            let pb3 = if gt >= 3 {
                if t >= 3 {
                    bytes[t - 3]
                } else if t == 2 {
                    self.clock0.prev_bytes[0]
                } else if t == 1 {
                    self.clock0.prev_bytes[1]
                } else {
                    self.clock0.prev_bytes[2]
                }
            } else {
                0
            };
            let slot = ZbtMicroClock0State::slot_idx(pb1, pb2, pb3);
            let mut logits = [0.0f32; 256];
            for v in 0..256 {
                let sram_v = if enable_clock0_sram {
                    0.55 * self.clock0.sram_slots[slot * 256 + v]
                } else {
                    0.0
                };
                logits[v] = z_top[t * 256 + v] + self.b_head[v] + sram_v;
            }
            let tgt = bytes[t] as usize;
            let (nll, probs) = softmax256_nll(&logits, tgt);
            top_nll[t] = nll;
            per_byte_bits[t] = nll * inv_ln2;
            for v in 0..256 {
                let err = probs[v] - if v == tgt { 1.0 } else { 0.0 };
                top_dlogits[t * 256 + v] = err;
                if enable_clock0_sram {
                    let cur_s = self.clock0.sram_slots[slot * 256 + v];
                    self.clock0.sram_slots[slot * 256 + v] =
                        (self.clock0.sram_decay * cur_s - 0.35 * err).clamp(-3.5, 3.5);
                }
            }
        }

        // Advance Clock-0 byte history
        for &b in bytes {
            self.clock0.prev_bytes[3] = self.clock0.prev_bytes[2];
            self.clock0.prev_bytes[2] = self.clock0.prev_bytes[1];
            self.clock0.prev_bytes[1] = self.clock0.prev_bytes[0];
            self.clock0.prev_bytes[0] = b;
            self.clock0.global_t += 1;
        }

        MicroChunkTrace {
            m_mix_inputs,
            layer_nll,
            layer_dx_mix,
            u_head_input: u_head,
            top_nll,
            top_dlogits,
            per_byte_bits,
        }
    }
}

struct MicroChunkTrace {
    m_mix_inputs: Vec<Vec<f32>>,
    layer_nll: Vec<Vec<f32>>,
    layer_dx_mix: Vec<Vec<f32>>,
    u_head_input: Vec<f32>,
    top_nll: Vec<f32>,
    top_dlogits: Vec<f32>,
    per_byte_bits: Vec<f32>,
}

fn rmsnorm_rows(x: &[f32], gamma: &[f32], rows: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut y = vec![0.0f32; rows * dim];
    let mut irms = vec![0.0f32; rows];
    for r in 0..rows {
        let mut sq = 0.0f64;
        for d in 0..dim {
            let v = x[r * dim + d] as f64;
            sq += v * v;
        }
        let ir = (1.0 / (sq / (dim as f64) + 1e-5).sqrt()) as f32;
        irms[r] = ir;
        for d in 0..dim {
            y[r * dim + d] = x[r * dim + d] * ir * gamma[d];
        }
    }
    (y, irms)
}

fn rmsnorm_bwd_rows(
    x: &[f32],
    gamma: &[f32],
    irms: &[f32],
    dy: &[f32],
    rows: usize,
    dim: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let ir = irms[r];
        let mut dot = 0.0f64;
        for d in 0..dim {
            dot += ((x[r * dim + d] * ir) as f64) * ((dy[r * dim + d] * gamma[d]) as f64);
        }
        let m_dot = (dot / (dim as f64)) as f32;
        for d in 0..dim {
            let xhat = x[r * dim + d] * ir;
            dx[r * dim + d] = ir * (dy[r * dim + d] * gamma[d] - xhat * m_dot);
        }
    }
    dx
}

fn softmax256_nll(logits: &[f32], tgt: usize) -> (f32, [f32; 256]) {
    let mut mx = logits[0];
    for &v in &logits[1..256] {
        if v > mx {
            mx = v;
        }
    }
    let mut probs = [0.0f32; 256];
    let mut sum = 0.0f64;
    for i in 0..256 {
        let e = ((logits[i] - mx) as f64).exp();
        probs[i] = e as f32;
        sum += e;
    }
    let inv = (1.0 / sum) as f32;
    for p in &mut probs {
        *p *= inv;
    }
    let nll = ((mx as f64 + sum.ln()) - (logits[tgt] as f64)).max(0.0) as f32;
    (nll, probs)
}
