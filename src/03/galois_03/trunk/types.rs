//! Core tape structures, `Galois03WordTrunk` struct definition, constructor, parameter registration, and router bias updates.

use super::*;

pub struct G03CoreStepCkpt {
    pub x_in: Buf,
    pub bank_out: Buf,
}

pub struct Galois03ArlLoopTape {
    pub u_word_raw: Buf,
    pub e_true: Buf,
    pub z_prev: Buf,
    pub w_max: usize,
    pub d_seq_word_offs: G02RawDev,
    pub prelude_tapes: Vec<SpinSwaTape>,
    pub loop_tapes: ArlLoopTapes,
    pub core_ckpts: Vec<Vec<G03CoreStepCkpt>>,
}

pub struct Galois03GopaReadoutTape {
    pub w_max: usize,
    pub coda_tapes: Vec<SpinSwaTape>,
    pub h_unpad: Buf,
    pub h_norm: Buf,
    pub op_tape: OperatorStepTape,
    pub pi_prior: Buf,
    pub st_sel_tape: StHardModeTape,
    pub z_pred: Buf,
    pub h_plan: Buf,
    pub de_hat_op_loss: Buf,
    pub dlogits_op_loss: Buf,
    pub de_true_sig_loss: Buf,
    pub dz_pred_sig_loss: Buf,
}

pub struct Galois03CausalTape {
    pub arl_tape: Galois03ArlLoopTape,
    pub readout_tape: Galois03GopaReadoutTape,
}

pub struct BiOuterLayerTape {
    pub x_in: Buf,
    pub h1: Buf,
    pub sdpa_tape: BlockBiSpinSdpaTape,
    pub x_mid: Buf,
    pub h2: Buf,
    pub u_pre: Buf,
    pub u_act: Buf,
    pub ffn_bf16: bool,
}

pub struct BiCoreLayerTape {
    pub x_in: Buf,
    pub h1: Buf,
    pub h_routed: Buf,
    pub sdpa_tape: BlockBiSpinSdpaTape,
    pub bisweep_tape: BiWarpSweepTape,
    pub q_mem: Buf,
    pub router_raw: Buf,
    pub y_mem: Buf,
    pub probs4: Buf,
    pub x_mid: Buf,
    pub h2: Buf,
    pub u_pre: Buf,
    pub u_act: Buf,
    pub fast_core_bf16: bool,
}

pub struct Galois03BiSweepTape {
    pub n_blks: usize,
    pub w_blk: usize,
    pub z_in: Buf,
    pub c_in: Buf,
    pub z_sc_opt: Option<Buf>,
    pub td_tape: SpinTimeStepTape,
    pub prelude_tapes: Vec<BiOuterLayerTape>,
    pub core_tapes: Vec<BiCoreLayerTape>,
    pub coda_tapes: Vec<BiOuterLayerTape>,
    pub h_coda_out: Buf,
    pub h_ref: Buf,
    pub step_op_raw: Buf,
    pub z_damped: Buf,
    pub op_tape: OperatorStepTape,
    pub conf_logits: Buf,
}

pub struct CausalGopaForwardOut {
    pub e_true: Buf,
    pub z_pred: Buf,
    pub h_norm: Buf,
    pub h_plan: Buf,
    pub z_word_d2: Buf,
    pub z_byte_slot_d2: Buf,
    pub s_word_surprise: Buf,
    pub l_op: f64,
    pub l_bal: f64,
    pub l_sigreg: f64,
    pub mode_usage: Vec<f32>,
    pub trunk_telem: TrunkTelemetry,
    pub arl_telem: ArlTelemetry,
}

// =============================================================================
// 4. Unified 4-Axis `Galois03WordTrunk` (`GOPA` x `Bi-UICE Turbo v0.4` x `ZBT` x `ARL`)
// =============================================================================

pub struct Galois03WordTrunk {
    pub d_byte: usize,
    pub d3: usize,
    pub n_blocks_q: usize,
    pub r_bridge: usize,

    pub w_word_in: G02Param, // [d3, d_byte]
    pub z_bos_raw: G02Param, // [d3] -> projected onto (S^3_2)^B

    pub prelude: Vec<SpinSwaBlock>,
    pub core_blocks: Vec<LoopedCoreBlock>,
    pub loop_emb: G02Param,        // [MAX_LOOPS * d3]
    pub beta_write: G02Param,      // [MAX_LOOPS * 4]
    pub lambda_loop: G02Param,     // [MAX_LOOPS]
    pub alpha_loop: G02Param,      // [MAX_LOOPS]
    pub router_bal_bias: G02Param, // [n_core * 4]
    pub coda: Vec<SpinSwaBlock>,
    pub norm_out: G02Param, // [d3]

    // Axis 1: GOPA Multi-Mode Spin(4) Gauge Operator Head
    pub op_head: GaugeOperatorHead,
    pub g_op_mix: G02Param, // [1] scalar mix weight (`gated_lerp_fwd`)

    pub w_word_to_byte_slots: G02Param, // [MAX_B_PER_WORD * d_byte, d3]
    pub w_to_byte_ctx: G02Param,        // [d_byte, d3] (Clock-2 Sleep Consolidation target!)

    // Axis 2: Bi-UICE Turbo v0.4 Word-Block Bidirectional Sweep & Geodesic Flow
    pub bi_sweeps: Vec<BiWarpSweepLayer>,
    pub td_cond: SpinTimeStepConditioner,
    pub mask_anchors: MaskAnchorParams,
    pub w_self_cond: G02Param, // [d3, d3]
    pub w_conf_emb: G02Param,  // [d3]
    pub w_step_op: G02Param,   // [10 * B, d3]
    pub eta_step: G02Param,    // [B]
    pub w_conf_head: G02Param, // [1, d3]
    pub b_conf_head: G02Param, // [1]

    // Axis 4: ARL Additive Write-on-Ready Bridge, Commit Gate & Reducible-Loss (Delta*_r) Router
    pub w_bridge_down: G02Param,   // [r_bridge, d3]
    pub w_bridge_up: G02Param,     // [d3, r_bridge]
    pub w_commit_p: G02Param,      // [MAX_LOOPS, d3]
    pub w_commit_delta: G02Param,  // [MAX_LOOPS, d3]
    pub b_commit: G02Param,        // [MAX_LOOPS]
    pub w_route_z: G02Param,       // [MAX_LOOPS, d3]
    pub w_route_gap: G02Param,     // [MAX_LOOPS, d3]
    pub scale_route_gap: G02Param, // [MAX_LOOPS]
    pub bias_route: G02Param,      // [MAX_LOOPS]

    // Auxiliary-loss-free depth occupancy controller biases (`r = 0..MAX_LOOPS`)
    pub budget_bias: [f32; MAX_LOOPS],
    pub target_occupancy: [f32; MAX_LOOPS],
    pub force_fp32: bool,
}

impl Galois03WordTrunk {
    pub fn new(spec: &Galois02Spec, k_hyp: usize, rng: &mut Rng) -> Self {
        let db = spec.d2;
        let d3 = spec.d3;
        assert_eq!(d3 % 4, 0);
        let n_blocks_q = d3 / 4;
        let r_bridge = (d3 / 8).clamp(8, 64);
        let std_db = 1.0 / (db as f32).sqrt();
        let std_d3 = 1.0 / (d3 as f32).sqrt();
        let std_br = 1.0 / (r_bridge as f32).sqrt();
        let eff_layers = spec.n_prelude + spec.n_core * spec.default_loops.max(1) + spec.n_coda;
        let dscale = 1.0 / ((2 * eff_layers.max(1)) as f32).sqrt();

        let mut prelude = Vec::with_capacity(spec.n_prelude);
        for _ in 0..spec.n_prelude {
            prelude.push(SpinSwaBlock::new(
                d3,
                spec.h3,
                spec.ffn3_outer,
                spec.swa_t3,
                spec.rope_base,
                dscale,
                rng,
            ));
        }
        let mut core_blocks = Vec::with_capacity(spec.n_core);
        let mut bi_sweeps = Vec::with_capacity(spec.n_core);
        for _ in 0..spec.n_core {
            core_blocks.push(LoopedCoreBlock::new(spec, dscale, rng));
            bi_sweeps.push(BiWarpSweepLayer::new(d3, dscale, rng));
        }
        let mut coda = Vec::with_capacity(spec.n_coda);
        for _ in 0..spec.n_coda {
            coda.push(SpinSwaBlock::new(
                d3,
                spec.h3,
                spec.ffn3_outer,
                spec.swa_t3,
                spec.rope_base,
                dscale,
                rng,
            ));
        }

        let mut bw_init = vec![0.0f32; MAX_LOOPS * 4];
        for r in 0..MAX_LOOPS {
            bw_init[r * 4] = if r == 0 { 0.40 } else { 0.0 };
            bw_init[r * 4 + 1] = 0.25;
            bw_init[r * 4 + 2] = if r >= 1 { 0.50 } else { 0.15 };
            bw_init[r * 4 + 3] = if r >= 1 { 0.40 } else { 0.15 };
        }
        let beta_write = G02Param {
            w: Buf::from_slice(&bw_init),
            g: Buf::zeros(MAX_LOOPS * 4),
            m: Buf::zeros(MAX_LOOPS * 4),
            v: Buf::zeros(MAX_LOOPS * 4),
            rows: MAX_LOOPS,
            cols: 4,
            use_rc_muon: false,
            wd_mult: 0.0,
            muon_chunks: 1,
        };

        // ARL working thought `z^(r)` step gate (`g_z = 0.15 + 0.85 * sigmoid(alpha_loop[r])`):
        // stays unthrottled for multi-hop exploration while `b_commit` shields `y^(r)` on deeper loops!
        let alpha_init = [1.30f32, 0.35, 0.20, 0.10, 0.0, -0.20];
        let alpha_loop = G02Param {
            w: Buf::from_slice(&alpha_init),
            g: Buf::zeros(MAX_LOOPS),
            m: Buf::zeros(MAX_LOOPS),
            v: Buf::zeros(MAX_LOOPS),
            rows: 1,
            cols: MAX_LOOPS,
            use_rc_muon: false,
            wd_mult: 0.0,
            muon_chunks: 1,
        };

        let op_head = GaugeOperatorHead::new(d3, k_hyp, rng);
        let mut w_word_to_byte_slots =
            G02Param::embed_or_head(MAX_B_PER_WORD * db, d3, std_d3, rng);
        w_word_to_byte_slots.wd_mult = 1.0;

        let td_cond = SpinTimeStepConditioner::new(d3, rng);
        let mask_anchors = MaskAnchorParams::new(d3, rng);
        let w_step_op = G02Param::matrix(10 * n_blocks_q, d3, 0.25 * std_d3, rng);

        let w_word_in = G02Param::matrix(d3, db, std_db, rng);
        let z_bos_raw = G02Param::vector_normal(d3, std_d3, rng);
        let loop_emb = G02Param::vector_normal(MAX_LOOPS * d3, 0.25 * std_d3, rng);
        let lambda_loop = G02Param::vector_fill(MAX_LOOPS, 0.65);
        let router_bal_bias = G02Param::vector_fill(spec.n_core.max(1) * 4, 0.0);
        let norm_out = G02Param::vector_fill(d3, 1.0);
        let g_op_mix = G02Param::vector_fill(1, -0.60);
        let w_to_byte_ctx = G02Param::matrix(db, d3, std_d3, rng);
        let w_self_cond = G02Param::matrix(d3, d3, 0.35 * std_d3, rng);
        let w_conf_emb = G02Param::vector_normal(d3, 0.25 * std_d3, rng);
        let eta_step = G02Param::vector_fill(n_blocks_q, 0.15);
        let w_conf_head = G02Param::embed_or_head(1, d3, 0.25 * std_d3, rng);
        let b_conf_head = G02Param::vector_fill(1, 0.0);

        // Axis 4 (`ARL`) Dual-State Write-on-Ready Bridge, Commit Head & Reducible-Loss Router
        let w_bridge_down = G02Param::matrix(r_bridge, d3, std_d3, rng);
        let w_bridge_up = G02Param::matrix(d3, r_bridge, 0.08 * std_br, rng);
        let mut w_commit_p = G02Param::embed_or_head(MAX_LOOPS, d3, 0.25 * std_d3, rng);
        w_commit_p.wd_mult = 0.2;
        let mut w_commit_delta = G02Param::embed_or_head(MAX_LOOPS, d3, 0.25 * std_d3, rng);
        w_commit_delta.wd_mult = 0.2;
        let b_commit_init = [2.20f32, 1.60, 1.20, -1.20, -1.80, -2.20];
        let b_commit = G02Param {
            w: Buf::from_slice(&b_commit_init),
            g: Buf::zeros(MAX_LOOPS),
            m: Buf::zeros(MAX_LOOPS),
            v: Buf::zeros(MAX_LOOPS),
            rows: 1,
            cols: MAX_LOOPS,
            use_rc_muon: false,
            wd_mult: 0.0,
            muon_chunks: 1,
        };

        let mut w_route_z = G02Param::embed_or_head(MAX_LOOPS, d3, 0.20 * std_d3, rng);
        w_route_z.wd_mult = 0.2;
        let mut w_route_gap = G02Param::embed_or_head(MAX_LOOPS, d3, 0.25 * std_d3, rng);
        w_route_gap.wd_mult = 0.2;
        let scale_route_gap = G02Param::vector_fill(MAX_LOOPS, 0.35);
        let bias_route_init = [0.08f32, 0.04, -0.02, -0.08, -0.14, -0.20];
        let bias_route = G02Param {
            w: Buf::from_slice(&bias_route_init),
            g: Buf::zeros(MAX_LOOPS),
            m: Buf::zeros(MAX_LOOPS),
            v: Buf::zeros(MAX_LOOPS),
            rows: 1,
            cols: MAX_LOOPS,
            use_rc_muon: false,
            wd_mult: 0.0,
            muon_chunks: 1,
        };

        Self {
            d_byte: db,
            d3,
            n_blocks_q,
            r_bridge,
            w_word_in,
            z_bos_raw,
            prelude,
            core_blocks,
            loop_emb,
            beta_write,
            lambda_loop,
            alpha_loop,
            router_bal_bias,
            coda,
            norm_out,
            op_head,
            g_op_mix,
            w_word_to_byte_slots,
            w_to_byte_ctx,
            bi_sweeps,
            td_cond,
            mask_anchors,
            w_self_cond,
            w_conf_emb,
            w_step_op,
            eta_step,
            w_conf_head,
            b_conf_head,
            w_bridge_down,
            w_bridge_up,
            w_commit_p,
            w_commit_delta,
            b_commit,
            w_route_z,
            w_route_gap,
            scale_route_gap,
            bias_route,
            budget_bias: [0.0; MAX_LOOPS],
            target_occupancy: [1.00, 0.75, 0.50, 0.25, 0.15, 0.10],
            force_fp32: false,
        }
    }

    pub fn collect_params<'a>(&'a self, out: &mut Vec<&'a G02Param>) {
        out.extend([&self.w_word_in, &self.z_bos_raw]);
        for blk in &self.prelude {
            blk.collect_params(out);
        }
        for blk in &self.core_blocks {
            blk.collect_params(out);
        }
        out.extend([
            &self.loop_emb,
            &self.beta_write,
            &self.lambda_loop,
            &self.alpha_loop,
            &self.router_bal_bias,
        ]);
        for blk in &self.coda {
            blk.collect_params(out);
        }
        out.push(&self.norm_out);
        self.op_head.collect_params(out);
        out.extend([
            &self.g_op_mix,
            &self.w_word_to_byte_slots,
            &self.w_to_byte_ctx,
        ]);
        for sw in &self.bi_sweeps {
            sw.collect_params(out);
        }
        self.td_cond.collect_params(out);
        self.mask_anchors.collect_params(out);
        out.extend([
            &self.w_self_cond,
            &self.w_conf_emb,
            &self.w_step_op,
            &self.eta_step,
            &self.w_conf_head,
            &self.b_conf_head,
            &self.w_bridge_down,
            &self.w_bridge_up,
            &self.w_commit_p,
            &self.w_commit_delta,
            &self.b_commit,
            &self.w_route_z,
            &self.w_route_gap,
            &self.scale_route_gap,
            &self.bias_route,
        ]);
    }

    /// Collects all task-differentiated trunk parameters (excluding `stop_grad` router parameters).
    pub fn collect_task_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([&mut self.w_word_in, &mut self.z_bos_raw]);
        for blk in &mut self.prelude {
            blk.collect_params_mut(out);
        }
        for blk in &mut self.core_blocks {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.loop_emb,
            &mut self.beta_write,
            &mut self.lambda_loop,
            &mut self.alpha_loop,
            &mut self.router_bal_bias,
        ]);
        for blk in &mut self.coda {
            blk.collect_params_mut(out);
        }
        out.push(&mut self.norm_out);
        self.op_head.collect_params_mut(out);
        out.extend([
            &mut self.g_op_mix,
            &mut self.w_word_to_byte_slots,
            &mut self.w_to_byte_ctx,
        ]);
        for sw in &mut self.bi_sweeps {
            sw.collect_params_mut(out);
        }
        self.td_cond.collect_params_mut(out);
        self.mask_anchors.collect_params_mut(out);
        out.extend([
            &mut self.w_self_cond,
            &mut self.w_conf_emb,
            &mut self.w_step_op,
            &mut self.eta_step,
            &mut self.w_conf_head,
            &mut self.b_conf_head,
            &mut self.w_bridge_down,
            &mut self.w_bridge_up,
            &mut self.w_commit_p,
            &mut self.w_commit_delta,
            &mut self.b_commit,
        ]);
    }

    pub fn collect_params_mut<'a>(&'a mut self, out: &mut Vec<&'a mut G02Param>) {
        out.extend([&mut self.w_word_in, &mut self.z_bos_raw]);
        for blk in &mut self.prelude {
            blk.collect_params_mut(out);
        }
        for blk in &mut self.core_blocks {
            blk.collect_params_mut(out);
        }
        out.extend([
            &mut self.loop_emb,
            &mut self.beta_write,
            &mut self.lambda_loop,
            &mut self.alpha_loop,
            &mut self.router_bal_bias,
        ]);
        for blk in &mut self.coda {
            blk.collect_params_mut(out);
        }
        out.push(&mut self.norm_out);
        self.op_head.collect_params_mut(out);
        out.extend([
            &mut self.g_op_mix,
            &mut self.w_word_to_byte_slots,
            &mut self.w_to_byte_ctx,
        ]);
        for sw in &mut self.bi_sweeps {
            sw.collect_params_mut(out);
        }
        self.td_cond.collect_params_mut(out);
        self.mask_anchors.collect_params_mut(out);
        out.extend([
            &mut self.w_self_cond,
            &mut self.w_conf_emb,
            &mut self.w_step_op,
            &mut self.eta_step,
            &mut self.w_conf_head,
            &mut self.b_conf_head,
            &mut self.w_bridge_down,
            &mut self.w_bridge_up,
            &mut self.w_commit_p,
            &mut self.w_commit_delta,
            &mut self.b_commit,
            &mut self.w_route_z,
            &mut self.w_route_gap,
            &mut self.scale_route_gap,
            &mut self.bias_route,
        ]);
    }

    pub fn update_router_balance_blocks(&mut self, per_blk_util: &[[f32; 4]], step_rate: f32) {
        let mut b = self.router_bal_bias.w.to_vec();
        let n_blk = self.core_blocks.len().min(per_blk_util.len());
        let mut changed = false;
        for (ell, util) in per_blk_util.iter().take(n_blk).enumerate() {
            let base = ell * 4;
            let mut blk_changed = false;
            for k in 0..4 {
                let err = 0.25 - util[k];
                if err.abs() > 0.02 {
                    b[base + k] += step_rate * err;
                    blk_changed = true;
                }
            }
            if blk_changed {
                let mean = 0.25 * (b[base] + b[base + 1] + b[base + 2] + b[base + 3]);
                for k in 0..4 {
                    b[base + k] = (b[base + k] - mean).clamp(-4.0, 4.0);
                }
                changed = true;
            }
        }
        if changed {
            self.router_bal_bias.w = Buf::from_slice(&b);
        }
    }

    /// Auxiliary-loss-free dual ascent on ARL depth occupancy (`r >= 1`):
    /// prevents `R=1` collapse without task-loss tug-of-war.
    pub fn update_depth_budget_bias(&mut self, actual_occ: &[f32], step_rate: f32) {
        for r in 1..actual_occ.len().min(MAX_LOOPS) {
            let err = self.target_occupancy[r] - actual_occ[r];
            if err.abs() > 0.015 {
                self.budget_bias[r] = (self.budget_bias[r] + step_rate * err).clamp(-1.5, 1.5);
            }
        }
    }

    pub fn encode_word_fibers(&self, w_left: &Buf, nw: usize) -> (Buf, Buf) {
        let u_raw = backend::linear(w_left, &self.w_word_in.w, nw, self.d_byte, self.d3);
        let e_sph = gopa_ffi::sphere2_norm_fwd(&u_raw, nw * self.n_blocks_q);
        (e_sph, u_raw)
    }

    pub fn z_bos_spherical(&self) -> Buf {
        gopa_ffi::sphere2_norm_fwd(&self.z_bos_raw.w, self.n_blocks_q)
    }
}
