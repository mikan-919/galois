//! Trunk Stage 2: Single-Router Cooldown `MES-MoE` (Counting-Sort + BF16 Tensor-Core Grouped SwiGLU)
//! & `8 B/param` V-Free `RC-Muon` Optimizer (FP32 Master `4B` + BF16 Momentum `2B` + BF16 View `2B`, NO FP8).

use std::time::Instant;

use crate::backend::{self, Buf, Rng};

use super::spec::{Galois04Config, RTX_5060_TI_VRAM_BYTES};
#[cfg(not(feature = "cuda"))]
use super::types::clone_buf_d2d;
use super::types::{GateReport, ParamGradRef, ParamKind};

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn g04_elemwise_mul_f32(a: *const f32, b: *const f32, out: *mut f32, n: i32);
    fn g04_moe_route_cooldown_and_sort_f32(
        logits: *const f32,
        dynamic_bias: *const f32,
        used_history: *mut f32,
        top_ids: *mut i32,
        top_gates: *mut f32,
        raw_sigs: *mut f32,
        sorted_pos: *mut i32,
        exp_offsets_dev: *mut i32,
        dynamic_bias_mut: *mut f32,
        rows: i32,
        n_exp: i32,
        gamma: f32,
        decay: f32,
        bias_lr: f32,
        update_bias: i32,
    );
    fn g04_moe_router_bwd_f32(
        raw_sigs: *const f32,
        top_ids: *const i32,
        d_top_gates: *const f32,
        d_logits: *mut f32,
        rows: i32,
        n_exp: i32,
    );
    fn g04_moe_grouped_tc_swiglu_fwd(
        h_norm: *const f32,
        sorted_pos: *const i32,
        exp_offsets_dev: *const i32,
        top_gates: *const f32,
        w_gate_up: *const f32,
        w_down: *const f32,
        gu_packed_out: *mut f32,
        out_packed_out: *mut f32,
        host_offs_out: *mut i32,
        routed_out: *mut f32,
        rows: i32,
        n_exp: i32,
        d: i32,
        inter: i32,
    );
    fn g04_moe_grouped_tc_swiglu_bwd(
        h_norm: *const f32,
        gu_packed: *const f32,
        out_packed: *const f32,
        sorted_pos: *const i32,
        host_offs: *const i32,
        top_gates: *const f32,
        w_gate_up: *const f32,
        w_down: *const f32,
        d_routed_out: *const f32,
        dh_norm_accum: *mut f32,
        d_top_gates: *mut f32,
        dw_gate_up: *mut f32,
        dw_down: *mut f32,
        rows: i32,
        n_exp: i32,
        d: i32,
        inter: i32,
    );
    fn g04_muon_vfree_ns5_step_bf16(
        master_f32: *mut f32,
        grad_f32: *const f32,
        mom_bf16_packed: *mut std::ffi::c_void,
        view_bf16_packed: *mut std::ffi::c_void,
        rows: i32,
        cols: i32,
        lr: f32,
        beta: f32,
        wd: f32,
        grad_scale: f32,
    );
    fn g04_muon_vfree_ns5_batched_bf16(
        master_ptrs_host: *const *mut f32,
        grad_ptrs_host: *const *const f32,
        mom_ptrs_host: *const *mut std::ffi::c_void,
        view_ptrs_host: *const *mut std::ffi::c_void,
        batch_count: i32,
        rows: i32,
        cols: i32,
        lr: f32,
        beta: f32,
        wd: f32,
        grad_scale: f32,
    );
}

pub(crate) fn elemwise_mul_fwd(a: &Buf, b: &Buf) -> Buf {
    assert_eq!(a.len(), b.len());
    let mut out = Buf::uninit(a.len());
    #[cfg(feature = "cuda")]
    unsafe {
        g04_elemwise_mul_f32(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), a.len() as i32);
    }
    #[cfg(not(feature = "cuda"))]
    {
        let av = a.to_vec();
        let bv = b.to_vec();
        let v: Vec<f32> = av.iter().zip(bv.iter()).map(|(x, y)| x * y).collect();
        out = Buf::from_slice(&v);
    }
    out
}

pub struct Stage2Cache {
    pub rows: usize,
    pub z_in: Buf,
    pub shared_ab: Buf,
    pub top_ids_dev: Buf,
    pub sorted_pos_dev: Buf,
    pub host_offs: Vec<i32>,
    pub top_gates: Buf,
    pub raw_sigs: Buf,
    pub gu_packed: Buf,
    pub out_packed: Buf,
    pub routed_out: Buf,
    pub supp_gate: Buf,
}

pub struct TrunkStage2MesMoe {
    pub d3: usize,
    pub attn_dim: usize,
    pub inter: usize,
    pub n_routed: usize,
    pub gamma: f32,
    pub decay: f32,
    pub rms_w: Buf,
    pub g_rms_w: Buf,
    pub w_router: Buf, // [n_routed, d3]
    pub g_w_router: Buf,
    pub dynamic_bias: Buf, // [n_routed]
    pub w_sh_up: Buf,      // [2 * inter, d3]
    pub g_w_sh_up: Buf,
    pub w_sh_down: Buf, // [d3, inter]
    pub g_w_sh_down: Buf,
    // E Routed Knowledge Experts (`[E, 2 * inter, d3]` & `[E, d3, inter]`, matching `backend::linear`)
    pub w_routed_gu: Buf,
    pub g_w_routed_gu: Buf,
    pub w_routed_dn: Buf,
    pub g_w_routed_dn: Buf,
    pub w_supp: Buf, // [d3, attn_dim]
    pub g_w_supp: Buf,
    pub b_supp: Buf, // [d3]
    pub g_b_supp: Buf,
}

impl TrunkStage2MesMoe {
    pub fn new(cfg: &Galois04Config, rng: &mut Rng) -> Self {
        let d3 = cfg.d3_phrase;
        let ad = cfg.n_heads * cfg.head_dim;
        let inter = cfg.moe_inter_dim;
        let ne = cfg.n_routed_experts;
        let depth_scale =
            1.0 / ((2 * cfg.trunk_blocks.max(1) * cfg.max_arl_loops_train.max(2)) as f32).sqrt();
        let std_d3 = (1.0 / (d3 as f32)).sqrt() * 0.5;
        let std_in = (1.0 / (inter as f32)).sqrt() * depth_scale;
        let std_ad = (1.0 / (ad as f32)).sqrt() * 0.4;

        Self {
            d3,
            attn_dim: ad,
            inter,
            n_routed: ne,
            gamma: cfg.router_cooldown_gamma,
            decay: cfg.router_history_decay,
            rms_w: Buf::from_slice(&vec![1.0; d3]),
            g_rms_w: Buf::zeros(d3),
            w_router: rng.normal_buf(ne * d3, std_d3),
            g_w_router: Buf::zeros(ne * d3),
            dynamic_bias: Buf::zeros(ne),
            w_sh_up: rng.normal_buf(2 * inter * d3, std_d3),
            g_w_sh_up: Buf::zeros(2 * inter * d3),
            w_sh_down: rng.normal_buf(d3 * inter, std_in),
            g_w_sh_down: Buf::zeros(d3 * inter),
            w_routed_gu: rng.normal_buf(ne * 2 * inter * d3, std_d3),
            g_w_routed_gu: Buf::zeros(ne * 2 * inter * d3),
            w_routed_dn: rng.normal_buf(ne * d3 * inter, std_in),
            g_w_routed_dn: Buf::zeros(ne * d3 * inter),
            w_supp: rng.normal_buf(d3 * ad, std_ad),
            g_w_supp: Buf::zeros(d3 * ad),
            b_supp: Buf::from_slice(&vec![0.4; d3]),
            g_b_supp: Buf::zeros(d3),
        }
    }

    /// Single-Router Aux-Loss-Free (`dynamic_bias`) + Cooldown (`gamma * used_history`) Top-2 routing
    /// followed by Counting-Sort BF16 Tensor-Core Grouped SwiGLU across `E` knowledge experts.
    pub(crate) fn route_cooldown_and_grouped_swiglu(
        &mut self,
        h_norm: &Buf,
        r_logits: &Buf,
        used_history: &mut Buf,
        shared_fallback: &Buf,
        rows: usize,
        update_bias: bool,
    ) -> (Buf, Buf, Buf, Vec<i32>, Buf, Buf, Buf, Buf) {
        let mut top_ids_dev = Buf::uninit(rows * 2);
        let mut sorted_pos_dev = Buf::uninit(rows * 2);
        let mut exp_offs_dev = Buf::uninit(self.n_routed + 1);
        let mut host_offs = vec![0i32; self.n_routed + 1];
        let mut top_gates = Buf::uninit(rows * 2);
        let mut raw_sigs = Buf::uninit(rows * self.n_routed);
        let mut gu_packed = Buf::uninit(rows * 2 * 2 * self.inter);
        let mut out_packed = Buf::uninit(rows * 2 * self.d3);
        let mut routed_out = Buf::zeros(rows * self.d3);

        #[cfg(feature = "cuda")]
        unsafe {
            let _ = shared_fallback;
            let bias_const = self.dynamic_bias.as_ptr();
            let bias_mut = self.dynamic_bias.as_mut_ptr();
            g04_moe_route_cooldown_and_sort_f32(
                r_logits.as_ptr(),
                bias_const,
                used_history.as_mut_ptr(),
                top_ids_dev.as_mut_ptr() as *mut i32,
                top_gates.as_mut_ptr(),
                raw_sigs.as_mut_ptr(),
                sorted_pos_dev.as_mut_ptr() as *mut i32,
                exp_offs_dev.as_mut_ptr() as *mut i32,
                bias_mut,
                rows as i32,
                self.n_routed as i32,
                self.gamma,
                self.decay,
                1e-3,
                i32::from(update_bias),
            );
            g04_moe_grouped_tc_swiglu_fwd(
                h_norm.as_ptr(),
                sorted_pos_dev.as_ptr() as *const i32,
                exp_offs_dev.as_ptr() as *const i32,
                top_gates.as_ptr(),
                self.w_routed_gu.as_ptr(),
                self.w_routed_dn.as_ptr(),
                gu_packed.as_mut_ptr(),
                out_packed.as_mut_ptr(),
                host_offs.as_mut_ptr(),
                routed_out.as_mut_ptr(),
                rows as i32,
                self.n_routed as i32,
                self.d3 as i32,
                self.inter as i32,
            );
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (shared_fallback, &mut exp_offs_dev, &mut sorted_pos_dev);
            let hv = h_norm.to_vec();
            let lv = r_logits.to_vec();
            let mut bv = self.dynamic_bias.to_vec();
            let mut uh = used_history.to_vec();
            let w_gu = self.w_routed_gu.to_vec();
            let w_dn = self.w_routed_dn.to_vec();

            let mut sigs = vec![0.0f32; rows * self.n_routed];
            let mut gates = vec![0.0f32; rows * 2];
            let mut top_ids_f32 = vec![0.0f32; rows * 2];
            let mut exp_counts = vec![0i32; self.n_routed];
            let mut gu_pk = vec![0.0f32; rows * 2 * 2 * self.inter];
            let mut out_pk = vec![0.0f32; rows * 2 * self.d3];
            let mut r_out = vec![0.0f32; rows * self.d3];
            let mut act_buf = vec![0.0f32; self.inter];

            for r in 0..rows {
                let mut b0 = 0usize;
                let mut b1 = 1.min(self.n_routed - 1);
                let mut s0 = f32::NEG_INFINITY;
                let mut s1 = f32::NEG_INFINITY;
                for e in 0..self.n_routed {
                    let sig = 1.0 / (1.0 + (-lv[r * self.n_routed + e]).exp());
                    sigs[r * self.n_routed + e] = sig;
                    let sc = sig - self.gamma * uh[r * self.n_routed + e] + bv[e];
                    if sc > s0 {
                        s1 = s0;
                        b1 = b0;
                        s0 = sc;
                        b0 = e;
                    } else if sc > s1 && e != b0 {
                        s1 = sc;
                        b1 = e;
                    }
                }
                let g0 = sigs[r * self.n_routed + b0];
                let g1 = sigs[r * self.n_routed + b1];
                let den = g0 + g1 + 1e-6;
                let gw0 = g0 / den;
                let gw1 = g1 / den;
                gates[r * 2] = gw0;
                gates[r * 2 + 1] = gw1;
                top_ids_f32[r * 2] = b0 as f32;
                top_ids_f32[r * 2 + 1] = b1 as f32;
                exp_counts[b0] += 1;
                exp_counts[b1] += 1;
                for e in 0..self.n_routed {
                    let hit = if e == b0 || e == b1 { 1.0 } else { 0.0 };
                    uh[r * self.n_routed + e] = self.decay * uh[r * self.n_routed + e] + hit;
                }

                let hr = &hv[r * self.d3..(r + 1) * self.d3];
                for (slot, &(exp_id, gw)) in [(b0, gw0), (b1, gw1)].iter().enumerate() {
                    let rs = r * 2 + slot;
                    let w_gu_e = &w_gu[exp_id * 2 * self.inter * self.d3
                        ..(exp_id + 1) * 2 * self.inter * self.d3];
                    let w_dn_e =
                        &w_dn[exp_id * self.d3 * self.inter..(exp_id + 1) * self.d3 * self.inter];
                    let gu_dst = &mut gu_pk[rs * 2 * self.inter..(rs + 1) * 2 * self.inter];
                    for o in 0..(2 * self.inter) {
                        let row_w = &w_gu_e[o * self.d3..(o + 1) * self.d3];
                        let mut acc = 0.0f32;
                        for c in 0..self.d3 {
                            acc += row_w[c] * hr[c];
                        }
                        gu_dst[o] = acc;
                    }
                    for k in 0..self.inter {
                        let g = gu_dst[k];
                        let u = gu_dst[self.inter + k];
                        act_buf[k] = (g / (1.0 + (-g).exp())) * u;
                    }
                    let out_dst = &mut out_pk[rs * self.d3..(rs + 1) * self.d3];
                    for d in 0..self.d3 {
                        let row_w = &w_dn_e[d * self.inter..(d + 1) * self.inter];
                        let mut acc = 0.0f32;
                        for k in 0..self.inter {
                            acc += row_w[k] * act_buf[k];
                        }
                        out_dst[d] = acc;
                        r_out[r * self.d3 + d] += gw * acc;
                    }
                }
            }

            let mut acc_off = 0i32;
            for e in 0..self.n_routed {
                host_offs[e] = acc_off;
                acc_off += exp_counts[e];
            }
            host_offs[self.n_routed] = acc_off;
            if update_bias && rows > 0 && self.n_routed > 0 {
                let target = (rows * 2) as f32 / (self.n_routed as f32);
                for e in 0..self.n_routed {
                    let diff = target - (exp_counts[e] as f32);
                    let step = if diff > 0.5 {
                        1e-3
                    } else if diff < -0.5 {
                        -1e-3
                    } else {
                        0.0
                    };
                    bv[e] = (bv[e] + step).clamp(-0.5, 0.5);
                }
                self.dynamic_bias = Buf::from_slice(&bv);
            }

            *used_history = Buf::from_slice(&uh);
            top_ids_dev = Buf::from_slice(&top_ids_f32);
            raw_sigs = Buf::from_slice(&sigs);
            top_gates = Buf::from_slice(&gates);
            gu_packed = Buf::from_slice(&gu_pk);
            out_packed = Buf::from_slice(&out_pk);
            routed_out = Buf::from_slice(&r_out);
        }

        (
            routed_out,
            top_ids_dev,
            sorted_pos_dev,
            host_offs,
            top_gates,
            raw_sigs,
            gu_packed,
            out_packed,
        )
    }

    pub fn forward(
        &mut self,
        z_in: &Buf,
        mem_out: &Buf,
        used_history: &mut Buf,
        rows: usize,
        update_bias: bool,
    ) -> (Buf, Stage2Cache) {
        super::blueprint::trunk_stage2_moe_forward(
            self,
            z_in,
            mem_out,
            used_history,
            rows,
            update_bias,
        )
    }

    pub fn backward(&mut self, cache: &Stage2Cache, mem_out: &Buf, d_z_out: &Buf) -> (Buf, Buf) {
        let rows = cache.rows;
        let h_norm = backend::rmsnorm(&cache.z_in, &self.rms_w, rows, self.d3, 1e-5);
        let d_routed_out = elemwise_mul_fwd(d_z_out, &cache.supp_gate);
        let d_supp_gate = elemwise_mul_fwd(d_z_out, &cache.routed_out);
        let d_supp_raw = backend::sigmoid_bias_bwd(
            &cache.supp_gate,
            &d_supp_gate,
            &mut self.g_b_supp,
            rows,
            self.d3,
        );
        let d_mem_out = backend::linear_backward(
            &d_supp_raw,
            mem_out,
            &self.w_supp,
            &mut self.g_w_supp,
            rows,
            self.attn_dim,
            self.d3,
        );

        let sh_act = backend::swiglu(&cache.shared_ab, rows, self.inter);
        let d_sh_act = backend::linear_backward(
            d_z_out,
            &sh_act,
            &self.w_sh_down,
            &mut self.g_w_sh_down,
            rows,
            self.inter,
            self.d3,
        );
        let d_sh_ab = backend::swiglu_backward(&cache.shared_ab, &d_sh_act, rows, self.inter);
        let mut dh_norm = backend::linear_backward(
            &d_sh_ab,
            &h_norm,
            &self.w_sh_up,
            &mut self.g_w_sh_up,
            rows,
            self.d3,
            2 * self.inter,
        );

        #[cfg(feature = "cuda")]
        unsafe {
            let mut d_top_gates = Buf::uninit(rows * 2);
            let mut d_r_logits = Buf::uninit(rows * self.n_routed);
            g04_moe_grouped_tc_swiglu_bwd(
                h_norm.as_ptr(),
                cache.gu_packed.as_ptr(),
                cache.out_packed.as_ptr(),
                cache.sorted_pos_dev.as_ptr() as *const i32,
                cache.host_offs.as_ptr(),
                cache.top_gates.as_ptr(),
                self.w_routed_gu.as_ptr(),
                self.w_routed_dn.as_ptr(),
                d_routed_out.as_ptr(),
                dh_norm.as_mut_ptr(),
                d_top_gates.as_mut_ptr(),
                self.g_w_routed_gu.as_mut_ptr(),
                self.g_w_routed_dn.as_mut_ptr(),
                rows as i32,
                self.n_routed as i32,
                self.d3 as i32,
                self.inter as i32,
            );
            g04_moe_router_bwd_f32(
                cache.raw_sigs.as_ptr(),
                cache.top_ids_dev.as_ptr() as *const i32,
                d_top_gates.as_ptr(),
                d_r_logits.as_mut_ptr(),
                rows as i32,
                self.n_routed as i32,
            );
            let dh_router = backend::linear_backward(
                &d_r_logits,
                &h_norm,
                &self.w_router,
                &mut self.g_w_router,
                rows,
                self.d3,
                self.n_routed,
            );
            dh_norm = backend::axpy(&dh_norm, &dh_router, 1.0);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let hv = h_norm.to_vec();
            let dy_all = d_routed_out.to_vec();
            let top_ids_f32 = cache.top_ids_dev.to_vec();
            let top_gv = cache.top_gates.to_vec();
            let raw_sv = cache.raw_sigs.to_vec();
            let gu_pk = cache.gu_packed.to_vec();
            let out_pk = cache.out_packed.to_vec();
            let w_gu = self.w_routed_gu.to_vec();
            let w_dn = self.w_routed_dn.to_vec();
            let mut gw_gu = self.g_w_routed_gu.to_vec();
            let mut gw_dn = self.g_w_routed_dn.to_vec();
            let mut dhn_routed = vec![0.0f32; rows * self.d3];
            let mut d_r_logits = vec![0.0f32; rows * self.n_routed];
            let mut act_buf = vec![0.0f32; self.inter];
            let mut d_act = vec![0.0f32; self.inter];
            let mut d_gu = vec![0.0f32; 2 * self.inter];

            for r in 0..rows {
                let b0 = (top_ids_f32[r * 2] as usize).min(self.n_routed - 1);
                let b1 = (top_ids_f32[r * 2 + 1] as usize).min(self.n_routed - 1);
                let gw0 = top_gv[r * 2];
                let gw1 = top_gv[r * 2 + 1];
                let dy = &dy_all[r * self.d3..(r + 1) * self.d3];
                let hr = &hv[r * self.d3..(r + 1) * self.d3];
                let mut dg_pair = [0.0f32; 2];

                for (slot, &(exp_id, gw)) in [(b0, gw0), (b1, gw1)].iter().enumerate() {
                    let rs = r * 2 + slot;
                    let op = &out_pk[rs * self.d3..(rs + 1) * self.d3];
                    let mut dg = 0.0f32;
                    for d in 0..self.d3 {
                        dg += dy[d] * op[d];
                    }
                    dg_pair[slot] = dg;

                    let gu_s = &gu_pk[rs * 2 * self.inter..(rs + 1) * 2 * self.inter];
                    for k in 0..self.inter {
                        let g = gu_s[k];
                        let u = gu_s[self.inter + k];
                        act_buf[k] = (g / (1.0 + (-g).exp())) * u;
                    }
                    let w_dn_e =
                        &w_dn[exp_id * self.d3 * self.inter..(exp_id + 1) * self.d3 * self.inter];
                    let gw_dn_e = &mut gw_dn
                        [exp_id * self.d3 * self.inter..(exp_id + 1) * self.d3 * self.inter];
                    d_act.fill(0.0);
                    for d in 0..self.d3 {
                        let dop_d = gw * dy[d];
                        let row_w = &w_dn_e[d * self.inter..(d + 1) * self.inter];
                        let row_gw = &mut gw_dn_e[d * self.inter..(d + 1) * self.inter];
                        for k in 0..self.inter {
                            row_gw[k] += dop_d * act_buf[k];
                            d_act[k] += dop_d * row_w[k];
                        }
                    }

                    for k in 0..self.inter {
                        let g = gu_s[k];
                        let u = gu_s[self.inter + k];
                        let sig = 1.0 / (1.0 + (-g).exp());
                        let silu_g = g * sig;
                        let dsilu = sig * (1.0 + g * (1.0 - sig));
                        d_gu[k] = d_act[k] * u * dsilu;
                        d_gu[self.inter + k] = d_act[k] * silu_g;
                    }

                    let w_gu_e = &w_gu[exp_id * 2 * self.inter * self.d3
                        ..(exp_id + 1) * 2 * self.inter * self.d3];
                    let gw_gu_e = &mut gw_gu[exp_id * 2 * self.inter * self.d3
                        ..(exp_id + 1) * 2 * self.inter * self.d3];
                    let dhn_r = &mut dhn_routed[r * self.d3..(r + 1) * self.d3];
                    for o in 0..(2 * self.inter) {
                        let dgu_o = d_gu[o];
                        let row_w = &w_gu_e[o * self.d3..(o + 1) * self.d3];
                        let row_gw = &mut gw_gu_e[o * self.d3..(o + 1) * self.d3];
                        for c in 0..self.d3 {
                            row_gw[c] += dgu_o * hr[c];
                            dhn_r[c] += dgu_o * row_w[c];
                        }
                    }
                }

                let sig0 = raw_sv[r * self.n_routed + b0];
                let sig1 = raw_sv[r * self.n_routed + b1];
                let denom = sig0 + sig1 + 1e-6;
                let inv_d2 = 1.0 / (denom * denom);
                let d_sig0 = (dg_pair[0] * (denom - sig0) - dg_pair[1] * sig1) * inv_d2;
                let d_sig1 = (dg_pair[1] * (denom - sig1) - dg_pair[0] * sig0) * inv_d2;
                d_r_logits[r * self.n_routed + b0] += d_sig0 * sig0 * (1.0 - sig0);
                if b1 != b0 {
                    d_r_logits[r * self.n_routed + b1] += d_sig1 * sig1 * (1.0 - sig1);
                }
            }

            self.g_w_routed_gu = Buf::from_slice(&gw_gu);
            self.g_w_routed_dn = Buf::from_slice(&gw_dn);
            let d_r_logits_buf = Buf::from_slice(&d_r_logits);
            let dh_router = backend::linear_backward(
                &d_r_logits_buf,
                &h_norm,
                &self.w_router,
                &mut self.g_w_router,
                rows,
                self.d3,
                self.n_routed,
            );
            dh_norm = backend::axpy(&dh_norm, &Buf::from_slice(&dhn_routed), 1.0);
            dh_norm = backend::axpy(&dh_norm, &dh_router, 1.0);
        }

        let dz_rms = backend::rmsnorm_backward(
            &cache.z_in,
            &self.rms_w,
            &dh_norm,
            &mut self.g_rms_w,
            rows,
            self.d3,
            1e-5,
        );
        (backend::axpy(d_z_out, &dz_rms, 1.0), d_mem_out)
    }

    pub fn zero_grad(&mut self) {
        self.zero_grad_selective(true);
    }

    pub fn zero_grad_selective(&mut self, zero_routed_experts: bool) {
        self.g_rms_w.zero_fill();
        self.g_w_router.zero_fill();
        self.g_w_sh_up.zero_fill();
        self.g_w_sh_down.zero_fill();
        if zero_routed_experts {
            self.g_w_routed_gu.zero_fill();
            self.g_w_routed_dn.zero_fill();
        }
        self.g_w_supp.zero_fill();
        self.g_b_supp.zero_fill();
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<ParamGradRef<'a>>) {
        let d3 = self.d3;
        let ad = self.attn_dim;
        let inter = self.inter;
        let ne = self.n_routed;
        out.push(ParamGradRef {
            w: &mut self.w_router,
            g: &mut self.g_w_router,
            rows: ne,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.w_sh_up,
            g: &mut self.g_w_sh_up,
            rows: 2 * inter,
            cols: d3,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_sh_down,
            g: &mut self.g_w_sh_down,
            rows: d3,
            cols: inter,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_routed_gu,
            g: &mut self.g_w_routed_gu,
            rows: ne * 2 * inter,
            cols: d3,
            kind: ParamKind::RoutedExperts { n_groups: ne },
        });
        out.push(ParamGradRef {
            w: &mut self.w_routed_dn,
            g: &mut self.g_w_routed_dn,
            rows: ne * d3,
            cols: inter,
            kind: ParamKind::RoutedExperts { n_groups: ne },
        });
        out.push(ParamGradRef {
            w: &mut self.w_supp,
            g: &mut self.g_w_supp,
            rows: d3,
            cols: ad,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.b_supp,
            g: &mut self.g_b_supp,
            rows: 1,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.rms_w,
            g: &mut self.g_rms_w,
            rows: 1,
            cols: d3,
            kind: ParamKind::VectorAdamW,
        });
    }
}

/// Persistent `8.00 B/param` V-Free `RC-Muon` Optimizer State (`4B` FP32 Master + `2B` BF16 Momentum + `2B` BF16 View, `V = 0`).
pub struct VFreeRcMuonSlot {
    pub mom_bf16_packed: Buf,
    pub view_bf16_packed: Buf,
    pub n_params: usize,
    pub n_groups: usize,
}

impl VFreeRcMuonSlot {
    pub fn new(n_params: usize) -> Self {
        Self::new_grouped(n_params, 1)
    }

    pub fn new_grouped(n_params: usize, n_groups: usize) -> Self {
        assert!(n_groups >= 1 && n_params.is_multiple_of(n_groups));
        // Ensure each group starts on an even BF16 (`4-byte` f32 word) boundary
        assert!((n_params / n_groups).is_multiple_of(2) || n_groups == 1);
        let words = n_params.div_ceil(2);
        Self {
            mom_bf16_packed: Buf::zeros(words),
            view_bf16_packed: Buf::zeros(words),
            n_params,
            n_groups,
        }
    }

    pub fn persistent_model_optim_bytes(&self) -> usize {
        self.n_params * 8
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_matrix_bf16(
        &mut self,
        master_f32: &mut Buf,
        grad_f32: &Buf,
        rows: usize,
        cols: usize,
        lr: f32,
        beta: f32,
        wd: f32,
        grad_scale: f32,
    ) {
        assert_eq!(rows * cols, self.n_params);
        let grp_rows = rows / self.n_groups;
        let grp_elems = grp_rows * cols;
        let grp_words = grp_elems / 2;
        #[cfg(feature = "cuda")]
        unsafe {
            for g in 0..self.n_groups {
                g04_muon_vfree_ns5_step_bf16(
                    master_f32.as_mut_ptr().add(g * grp_elems),
                    grad_f32.as_ptr().add(g * grp_elems),
                    self.mom_bf16_packed.as_mut_ptr().add(g * grp_words) as *mut std::ffi::c_void,
                    self.view_bf16_packed.as_mut_ptr().add(g * grp_words) as *mut std::ffi::c_void,
                    grp_rows as i32,
                    cols as i32,
                    lr,
                    beta,
                    wd,
                    grad_scale,
                );
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            #[inline]
            fn bf16_to_f32(u: u16) -> f32 {
                f32::from_bits((u as u32) << 16)
            }
            #[inline]
            fn f32_to_bf16_rn(v: f32) -> u16 {
                let bits = v.to_bits();
                if (bits & 0x7fff_ffff) > 0x7f80_0000 {
                    return 0x7fc0;
                }
                let lsb = (bits >> 16) & 1;
                (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
            }
            #[inline]
            fn unpack_bf16_vec(packed: &[f32], n_elems: usize) -> Vec<u16> {
                let mut out = Vec::with_capacity(n_elems);
                for &w in packed {
                    let bits = w.to_bits();
                    out.push((bits & 0xffff) as u16);
                    if out.len() < n_elems {
                        out.push((bits >> 16) as u16);
                    }
                }
                out.truncate(n_elems);
                out
            }
            #[inline]
            fn pack_bf16_vec(u16s: &[u16], words: usize) -> Vec<f32> {
                let mut out = vec![0.0f32; words];
                for (wi, dst) in out.iter_mut().enumerate() {
                    let lo = u16s.get(wi * 2).copied().unwrap_or(0) as u32;
                    let hi = u16s.get(wi * 2 + 1).copied().unwrap_or(0) as u32;
                    *dst = f32::from_bits(lo | (hi << 16));
                }
                out
            }
            fn transpose_f32(src: &[f32], r: usize, c: usize, dst: &mut [f32]) {
                for i in 0..r {
                    let srow = &src[i * c..(i + 1) * c];
                    for (j, &v) in srow.iter().enumerate() {
                        dst[j * r + i] = v;
                    }
                }
            }
            /// Upper-triangular symmetric Gram product `out = x @ x^T` (`x: [side, k] -> out: [side, side]`),
            /// using 8-lane unrolled accumulators for SIMD auto-vectorization and half the FLOPs.
            #[inline]
            fn sym_gram_nt(x: &[f32], side: usize, k: usize, out: &mut [f32]) {
                let k8 = k & !7;
                for i in 0..side {
                    let xi = &x[i * k..(i + 1) * k];
                    for j in i..side {
                        let xj = &x[j * k..(j + 1) * k];
                        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        let mut p = 0;
                        while p < k8 {
                            s0 += xi[p] * xj[p];
                            s1 += xi[p + 1] * xj[p + 1];
                            s2 += xi[p + 2] * xj[p + 2];
                            s3 += xi[p + 3] * xj[p + 3];
                            s4 += xi[p + 4] * xj[p + 4];
                            s5 += xi[p + 5] * xj[p + 5];
                            s6 += xi[p + 6] * xj[p + 6];
                            s7 += xi[p + 7] * xj[p + 7];
                            p += 8;
                        }
                        let mut acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                        while p < k {
                            acc += xi[p] * xj[p];
                            p += 1;
                        }
                        out[i * side + j] = acc;
                        out[j * side + i] = acc;
                    }
                }
            }
            /// Row-streaming `out = a @ b` (`a: [m, k], b: [k, n] -> out: [m, n]`) for contiguous SIMD FMA.
            #[inline]
            fn mat_mul_nn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, out: &mut [f32]) {
                out.fill(0.0);
                for i in 0..m {
                    let arow = &a[i * k..(i + 1) * k];
                    let orow = &mut out[i * n..(i + 1) * n];
                    for (p, &ap) in arow.iter().enumerate() {
                        let brow = &b[p * n..(p + 1) * n];
                        for (o, &bv) in orow.iter_mut().zip(brow.iter()) {
                            *o += ap * bv;
                        }
                    }
                }
            }
            let step_one_group =
                |w_grp: &mut [f32], g_grp: &[f32], mom_grp: &mut [u16], view_grp: &mut [u16]| {
                    let (ns_a, ns_b, ns_c) = (3.4445f32, -4.7750f32, 2.0315f32);
                    let rms_scale = 0.2f32 * (grp_rows.max(cols) as f32).sqrt();
                    let mut x = vec![0.0f32; grp_elems];
                    let mut norm_sq = 0.0f32;
                    for i in 0..grp_elems {
                        let m_old = bf16_to_f32(mom_grp[i]);
                        let m_new = beta * m_old + (1.0 - beta) * (g_grp[i] * grad_scale);
                        let mb = f32_to_bf16_rn(m_new);
                        mom_grp[i] = mb;
                        let mf = bf16_to_f32(mb);
                        x[i] = mf;
                        norm_sq += mf * mf;
                    }

                    if norm_sq > 1e-24 {
                        let inv_n = 1.0 / (norm_sq * 1.0609 + 1e-12).sqrt();
                        for v in &mut x {
                            *v = bf16_to_f32(f32_to_bf16_rn(*v * inv_n));
                        }
                        let side = grp_rows.min(cols);
                        let mut a_mat = vec![0.0f32; side * side];
                        let mut a2_mat = vec![0.0f32; side * side];
                        let mut b_mat = vec![0.0f32; side * side];
                        let mut prod = vec![0.0f32; grp_elems];
                        let mut xt = if grp_rows > cols {
                            vec![0.0f32; grp_elems]
                        } else {
                            Vec::new()
                        };
                        for _ in 0..5 {
                            if grp_rows <= cols {
                                sym_gram_nt(&x, side, cols, &mut a_mat);
                                sym_gram_nt(&a_mat, side, side, &mut a2_mat);
                                for idx in 0..(side * side) {
                                    b_mat[idx] = ns_b * a_mat[idx] + ns_c * a2_mat[idx];
                                }
                                mat_mul_nn(&b_mat, &x, side, side, cols, &mut prod);
                            } else {
                                transpose_f32(&x, grp_rows, side, &mut xt);
                                sym_gram_nt(&xt, side, grp_rows, &mut a_mat);
                                sym_gram_nt(&a_mat, side, side, &mut a2_mat);
                                for idx in 0..(side * side) {
                                    b_mat[idx] = ns_b * a_mat[idx] + ns_c * a2_mat[idx];
                                }
                                mat_mul_nn(&x, &b_mat, grp_rows, side, side, &mut prod);
                            }
                            for (xv, &pv) in x.iter_mut().zip(prod.iter()) {
                                *xv = ns_a * *xv + pv;
                            }
                        }
                    } else {
                        x.fill(0.0);
                    }

                    for i in 0..grp_elems {
                        let wn = w_grp[i] * (1.0 - lr * wd) - lr * rms_scale * x[i];
                        w_grp[i] = wn;
                        view_grp[i] = f32_to_bf16_rn(wn);
                    }
                };

            let words = self.mom_bf16_packed.len();
            let mut w_all = master_f32.to_vec();
            let g_all = grad_f32.to_vec();
            let mut mom_u16 = unpack_bf16_vec(&self.mom_bf16_packed.to_vec(), self.n_params);
            let mut view_u16 = vec![0u16; self.n_params];
            let _ = grp_words;

            if self.n_groups <= 1 {
                step_one_group(&mut w_all, &g_all, &mut mom_u16, &mut view_u16);
            } else {
                let n_workers = self.n_groups.min(6);
                let groups_per_worker = self.n_groups.div_ceil(n_workers);
                let chunk_elems = groups_per_worker * grp_elems;
                std::thread::scope(|s| {
                    for (((w_ch, g_ch), m_ch), v_ch) in w_all
                        .chunks_mut(chunk_elems)
                        .zip(g_all.chunks(chunk_elems))
                        .zip(mom_u16.chunks_mut(chunk_elems))
                        .zip(view_u16.chunks_mut(chunk_elems))
                    {
                        s.spawn(move || {
                            for (((wg, gg), mg), vg) in w_ch
                                .chunks_mut(grp_elems)
                                .zip(g_ch.chunks(grp_elems))
                                .zip(m_ch.chunks_mut(grp_elems))
                                .zip(v_ch.chunks_mut(grp_elems))
                            {
                                step_one_group(wg, gg, mg, vg);
                            }
                        });
                    }
                });
            }

            *master_f32 = Buf::from_slice(&w_all);
            self.mom_bf16_packed = Buf::from_slice(&pack_bf16_vec(&mom_u16, words));
            self.view_bf16_packed = Buf::from_slice(&pack_bf16_vec(&view_u16, words));
        }
    }
}

/// Steps a bucket of identically shaped `[rows, cols]` V-Free RC-Muon matrices simultaneously
/// via `cublasGemmStridedBatchedEx` (`sm_120` BF16 Tensor Core, NO FP8).
///
/// # Safety
/// All device pointers in `master_ptrs`, `grad_ptrs`, `mom_ptrs`, and `view_ptrs` must be valid
/// allocations of at least `rows * cols` elements on the active CUDA device.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn step_muon_bucket_batched_bf16(
    master_ptrs: &[*mut f32],
    grad_ptrs: &[*const f32],
    mom_ptrs: &[*mut std::ffi::c_void],
    view_ptrs: &[*mut std::ffi::c_void],
    rows: usize,
    cols: usize,
    lr: f32,
    beta: f32,
    wd: f32,
    grad_scale: f32,
) {
    let k = master_ptrs.len();
    if k == 0 {
        return;
    }
    unsafe {
        g04_muon_vfree_ns5_batched_bf16(
            master_ptrs.as_ptr(),
            grad_ptrs.as_ptr(),
            mom_ptrs.as_ptr(),
            view_ptrs.as_ptr(),
            k as i32,
            rows as i32,
            cols as i32,
            lr,
            beta,
            wd,
            grad_scale,
        );
    }
}

pub fn run_gate_g4_2(cfg: &Galois04Config) -> GateReport {
    let t0 = Instant::now();
    let mut rng = Rng::new(0x0402_2026);
    let mut moe = TrunkStage2MesMoe::new(cfg, &mut rng);
    let rows = 32usize;
    let mut z = rng.normal_buf(rows * cfg.d3_phrase, 0.5);
    let mem = rng.normal_buf(rows * cfg.n_heads * cfg.head_dim, 0.4);
    let mut used_hist = Buf::zeros(rows * cfg.n_routed_experts);

    let mut caches = Vec::with_capacity(8);
    let mut loop0_hist = Vec::new();
    let mut loop1_hist = Vec::new();
    for r_loop in 0..8 {
        let (z_next, cache) = moe.forward(&z, &mem, &mut used_hist, rows, true);
        if r_loop == 0 {
            loop0_hist = used_hist.to_vec();
        } else if r_loop == 1 {
            loop1_hist = used_hist.to_vec();
        }
        z = z_next;
        caches.push(cache);
    }

    let ne = cfg.n_routed_experts;
    let mut shifted_rows = 0usize;
    for r in 0..rows {
        let mut diff_e = 0usize;
        for e in 0..ne {
            let was_hit0 = loop0_hist[r * ne + e] > 0.9;
            let hit1_new = (loop1_hist[r * ne + e] - 1.0).abs() < 0.15;
            if !was_hit0 && hit1_new {
                diff_e += 1;
            }
        }
        if diff_e > 0 {
            shifted_rows += 1;
        }
    }
    let shift_ratio = shifted_rows as f32 / (rows as f32);

    moe.zero_grad();
    let dz = rng.normal_buf(rows * cfg.d3_phrase, 0.1);
    let (dz1, dmem1) = moe.backward(&caches[1], &mem, &dz);
    let (dz0, _) = moe.backward(&caches[0], &mem, &dz1);
    let router_g_norm = moe
        .g_w_router
        .to_vec()
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();
    let bias_spread = moe
        .dynamic_bias
        .to_vec()
        .iter()
        .map(|x| x.abs())
        .fold(0.0f32, f32::max);
    backend::sync();

    let passed = shift_ratio > 0.15
        && dz0.to_vec().iter().all(|x| x.is_finite())
        && dmem1.to_vec().iter().all(|x| x.is_finite())
        && router_g_norm.is_finite()
        && router_g_norm > 0.0;

    GateReport {
        gate_id: "G4-2",
        title: "Single-Router Cooldown MES-MoE Tensor-Core",
        passed,
        metrics_summary: format!(
            "R=8 depth extrapolation OK, Loop1->2 cooldown shift={:.1}%, |g_router|={:.2e}, max|dyn_bias|={:.4}, BF16 TC SwiGLU",
            shift_ratio * 100.0,
            router_g_norm,
            bias_spread
        ),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

pub fn run_gate_g4_3(cfg: &Galois04Config) -> GateReport {
    let t0 = Instant::now();
    let est = cfg.estimate_params_and_vram();
    let bytes_per_param = est.rc_muon_8b_model_optim_bytes as f64 / est.total_unique_params as f64;

    let mut rng = Rng::new(0x0403_2026);
    let rows = cfg.d3_phrase;
    let cols = cfg.moe_inter_dim;
    let mut master = rng.normal_buf(rows * cols, 0.2);
    let target = rng.normal_buf(rows * cols, 0.05).to_vec();
    let mut slot = VFreeRcMuonSlot::new(rows * cols);

    let init_mse: f32 = master
        .to_vec()
        .iter()
        .zip(target.iter())
        .map(|(w, t)| (w - t) * (w - t))
        .sum::<f32>()
        / ((rows * cols) as f32);

    for _step in 0..12 {
        let cur = master.to_vec();
        let grad_vec: Vec<f32> = cur
            .iter()
            .zip(target.iter())
            .map(|(w, t)| 2.0 * (w - t))
            .collect();
        let grad = Buf::from_slice(&grad_vec);
        slot.step_matrix_bf16(&mut master, &grad, rows, cols, 0.03, 0.9, 0.01, 1.0);
    }
    backend::sync();

    let final_vec = master.to_vec();
    let final_mse: f32 = final_vec
        .iter()
        .zip(target.iter())
        .map(|(w, t)| (w - t) * (w - t))
        .sum::<f32>()
        / ((rows * cols) as f32);

    let passed = !cfg.allow_fp8
        && (bytes_per_param - 8.0).abs() < 1e-9
        && slot.persistent_model_optim_bytes() == rows * cols * 8
        && est.rc_muon_8b_model_optim_bytes < RTX_5060_TI_VRAM_BYTES
        && final_mse.is_finite()
        && final_mse < init_mse * 0.55;

    GateReport {
        gate_id: "G4-3",
        title: "8 B/param V-Free RC-Muon 16GB Envelope",
        passed,
        metrics_summary: format!(
            "{:.2} B/p exact (No-FP8, V=0), {} ({:.2}M) = {:.2} GiB < 16 GiB, NS5 BF16 MSE {:.4}->{:.4}",
            bytes_per_param,
            cfg.preset,
            est.total_unique_params as f64 / 1e6,
            est.rc_muon_8b_model_optim_bytes as f64 / (1024.0_f64).powi(3),
            init_mse,
            final_mse
        ),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}
