#[allow(unused_imports)]
use super::*;

#[derive(Clone, Copy, Debug)]
pub struct WfMesScaleSpec {
    pub name: &'static str,
    pub d_model: usize,
    pub n_layers: usize,
    pub d_kv: usize,
    pub d_tpr: usize,
    pub ffn_d: usize,
    pub d_spell_stem: usize,
    pub d_spell_mid: usize,
    pub d_spell_top: usize,
    pub chunk_kv: usize,
    pub cap_kv: usize,
    pub pre_lr: f32,
    pub sft_lr: f32,
}

pub const SCALING_LADDER: [WfMesScaleSpec; 6] = [
    WfMesScaleSpec {
        name: "1m",
        d_model: 128,
        n_layers: 4,
        d_kv: 128,
        d_tpr: 64,
        ffn_d: 52,
        d_spell_stem: 80,
        d_spell_mid: 80,
        d_spell_top: 112,
        chunk_kv: 16,
        cap_kv: 32,
        pre_lr: 2.2e-3,
        sft_lr: 1.7e-3,
    },
    WfMesScaleSpec {
        name: "480k",
        d_model: 96,
        n_layers: 3,
        d_kv: 64,
        d_tpr: 32,
        ffn_d: 48,
        d_spell_stem: 64,
        d_spell_mid: 64,
        d_spell_top: 64,
        chunk_kv: 16,
        cap_kv: 32,
        pre_lr: 2.5e-3,
        sft_lr: 1.9e-3,
    },
    WfMesScaleSpec {
        name: "240k",
        d_model: 56,
        n_layers: 2,
        d_kv: 64,
        d_tpr: 32,
        ffn_d: 24,
        d_spell_stem: 24,
        d_spell_mid: 24,
        d_spell_top: 24,
        chunk_kv: 16,
        cap_kv: 32,
        pre_lr: 2.8e-3,
        sft_lr: 2.2e-3,
    },
    WfMesScaleSpec {
        name: "120k",
        d_model: 32,
        n_layers: 2,
        d_kv: 64,
        d_tpr: 32,
        ffn_d: 16,
        d_spell_stem: 16,
        d_spell_mid: 16,
        d_spell_top: 16,
        chunk_kv: 16,
        cap_kv: 32,
        pre_lr: 3.2e-3,
        sft_lr: 2.5e-3,
    },
    WfMesScaleSpec {
        name: "60k",
        d_model: 16,
        n_layers: 2,
        d_kv: 64,
        d_tpr: 32,
        ffn_d: 16,
        d_spell_stem: 8,
        d_spell_mid: 8,
        d_spell_top: 16,
        chunk_kv: 16,
        cap_kv: 32,
        pre_lr: 3.8e-3,
        sft_lr: 3.0e-3,
    },
    WfMesScaleSpec {
        name: "30k",
        d_model: 8,
        n_layers: 2,
        d_kv: 64,
        d_tpr: 32,
        ffn_d: 8,
        d_spell_stem: 8,
        d_spell_mid: 8,
        d_spell_top: 8,
        chunk_kv: 16,
        cap_kv: 32,
        pre_lr: 4.4e-3,
        sft_lr: 3.4e-3,
    },
];

pub const SPEC_100K_THINK: WfMesScaleSpec = WfMesScaleSpec {
    name: "100k",
    d_model: 24,
    n_layers: 2,
    d_kv: 64,
    d_tpr: 32,
    ffn_d: 16,
    d_spell_stem: 16,
    d_spell_mid: 16,
    d_spell_top: 16,
    chunk_kv: 16,
    cap_kv: 32,
    pre_lr: 3.4e-3,
    sft_lr: 2.7e-3,
};

pub fn find_scale_spec(name: &str) -> WfMesScaleSpec {
    let low = name.to_ascii_lowercase();
    for sp in SCALING_LADDER {
        if sp.name == low {
            return sp;
        }
    }
    match low.as_str() {
        "980k" | "1000k" => SCALING_LADDER[0],
        "500k" => SCALING_LADDER[1],
        "250k" | "230k" => SCALING_LADDER[2],
        "125k" | "130k" => SCALING_LADDER[3],
        "100k" | "0.1m" | "98k" => SPEC_100K_THINK,
        "64k" | "65k" => SCALING_LADDER[4],
        "32k" | "33k" => SCALING_LADDER[5],
        _ => panic!(
            "Unknown Waterfall-MES-MoE scale `{}` (supported: 1m, 480k, 240k, 120k, 100k, 60k, 30k)",
            name
        ),
    }
}

pub(crate) fn clone_buf(b: &Buf) -> Buf {
    let mut out = Buf::uninit(b.len());
    out.copy_range_from(0, b, 0, b.len());
    out
}

pub(crate) fn make_dyn_qaks_vec(
    d_in: usize,
    n_heads: usize,
    std_d: f32,
    rng: &mut Rng,
) -> Vec<f32> {
    let mut w = normal_vec(rng, 2 * n_heads * d_in, 0.25 * std_d);
    for hi in 0..n_heads {
        let row_even = hi * 2;
        for col in 0..d_in {
            w[row_even * d_in + col] *= 0.2;
        }
    }
    w
}

/// 4-Expert Heterogeneous Stateful Memory MoE Layer (`[NoPE MES-KV #0, #1, Pure DTPR-H #0, #1]`)
/// with Sandwich RMSNorm + ReLU² FFN + Paper IV `RC-Muon` 2D Matrix Optimization.
pub(crate) struct WfMesMoeLayer {
    pub(crate) d_model: usize,
    pub(crate) d_kv: usize,
    pub(crate) h_kv: usize,
    pub(crate) hd_kv: usize,
    pub(crate) d_tpr: usize,
    pub(crate) h_tpr: usize,
    pub(crate) ffn_d: usize,
    pub(crate) chunk_kv: usize,
    pub(crate) cap_kv: usize,
    pub(crate) tau_kv: f32,

    pub(crate) norm1: Param1D,
    pub(crate) post_norm1: Param1D,
    pub(crate) norm2: Param1D,
    pub(crate) post_norm2: Param1D,

    // Experts 0 & 1: NoPE MES-KV Slot Banks
    pub(crate) kv_qkv: Param2D,  // [3 * d_kv, d_model] (RC-Muon)
    pub(crate) kv_qn: Param1D,   // [hd_kv = 32]
    pub(crate) kv_kn: Param1D,   // [hd_kv = 32]
    pub(crate) kv_beta: Param1D, // [h_kv * d_model]
    pub(crate) kv_gloc: Param1D, // [h_kv * d_model]
    pub(crate) kv_gglb: Param1D, // [h_kv * d_model]

    // Experts 2 & 3: Pure DTPR-H + Dyn-SwiGLU QAKS-R1Only
    pub(crate) tpr_main: Param2D,  // [5 * d_tpr, d_model] (RC-Muon)
    pub(crate) tpr_gates: Param1D, // [2 * h_tpr * d_model]
    pub(crate) tpr_qaks: Param1D,  // [2 * h_tpr * d_model]

    // Key-Query Aligned 4-Expert Router + Aux-Loss-Free Balance Biases
    pub(crate) r_wfam: Param1D,    // [d_model]
    pub(crate) r_bfam: Param1D,    // [1]
    pub(crate) r_wkv_sh: Param1D,  // [d_kv / 2]
    pub(crate) r_wtpr_sh: Param1D, // [d_tpr / 2]
    pub(crate) bal_fam: Cell<f32>,
    pub(crate) bal_kv: Cell<f32>,
    pub(crate) bal_tpr: Cell<f32>,
    pub(crate) fwd_tick: Cell<usize>,
    pub(crate) last_gates: Cell<[f32; 4]>,

    // Output & ReLU² FFN Projections (RC-Muon)
    pub(crate) o_w: Param2D,    // [d_model, d_kv + d_tpr]
    pub(crate) ffn_w1: Param2D, // [ffn_d, d_model]
    pub(crate) ffn_w2: Param2D, // [d_model, ffn_d]
}

pub(crate) struct WfMesLayerTape {
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
    pub(crate) rows: usize,
    pub(crate) x_in: Buf,
    pub(crate) h1: Buf,
    pub(crate) q_pre_kv: Buf,
    pub(crate) k_pre_kv: Buf,
    pub(crate) v_pre_kv: Buf,
    pub(crate) q_norm_kv: Buf,
    pub(crate) k_norm_kv: Buf,
    pub(crate) gloc_kv: Buf,
    pub(crate) gglb_kv: Buf,
    pub(crate) o_swa_kv: Buf,
    pub(crate) lse_swa_kv: Buf,
    pub(crate) o_lm_kv: Buf,
    pub(crate) lse_lm_kv: Buf,
    pub(crate) mes_tape: MesKvTape,
    pub(crate) y_kv: Buf,
    pub(crate) r1: Buf,
    pub(crate) r1_inv: Buf,
    pub(crate) r2: Buf,
    pub(crate) r2_inv: Buf,
    pub(crate) r1_sh: Buf,
    pub(crate) r1_sh_inv: Buf,
    pub(crate) gv_tpr: Buf,
    pub(crate) q1: Buf,
    pub(crate) q1_inv: Buf,
    pub(crate) q2: Buf,
    pub(crate) q2_inv: Buf,
    pub(crate) f: Buf,
    pub(crate) gamma: Buf,
    pub(crate) beta_tpr_raw: Buf,
    pub(crate) s_ckpt_tpr: Buf,
    pub(crate) y_tpr: Buf,
    pub(crate) probs4: Buf,
    pub(crate) beta_kv_routed: Buf,
    pub(crate) y_comb: Buf,
    pub(crate) o_proj: Buf,
    pub(crate) x_mid: Buf,
    pub(crate) h2: Buf,
    pub(crate) f1: Buf,
    pub(crate) f_act: Buf,
    pub(crate) f2: Buf,
}

impl WfMesMoeLayer {
    pub(crate) fn new(spec: WfMesScaleSpec, rng: &mut Rng) -> Self {
        let d = spec.d_model;
        let d_kv = spec.d_kv;
        let hd_kv = 32usize;
        assert!(
            d_kv >= 64 && d_kv % 64 == 0,
            "d_kv must be a multiple of 64 so h_kv >= 2 is even"
        );
        let h_kv = d_kv / hd_kv;
        let d_tpr = spec.d_tpr;
        assert!(
            d_tpr >= 32 && d_tpr % 32 == 0,
            "d_tpr must be a multiple of 32 so h_tpr >= 2 is even"
        );
        let h_tpr = d_tpr / 16;
        let ffn_d = spec.ffn_d;
        let o_in_d = d_kv + d_tpr;

        let std_d = 1.0 / (d as f32).sqrt();
        let std_ke = 1.0 / ((d_kv / 2) as f32).sqrt();
        let std_te = 1.0 / ((d_tpr / 2) as f32).sqrt();
        let std_o = 1.0 / ((2.0 * spec.n_layers as f32) * (o_in_d as f32)).sqrt();
        let std_f2 = 1.0 / ((2.0 * spec.n_layers as f32) * (ffn_d as f32)).sqrt();

        Self {
            d_model: d,
            d_kv,
            h_kv,
            hd_kv,
            d_tpr,
            h_tpr,
            ffn_d,
            chunk_kv: spec.chunk_kv,
            cap_kv: spec.cap_kv,
            tau_kv: 0.75,
            norm1: Param1D::from_vec(vec![1.0; d]),
            post_norm1: Param1D::from_vec(vec![1.0; d]),
            norm2: Param1D::from_vec(vec![1.0; d]),
            post_norm2: Param1D::from_vec(vec![1.0; d]),

            kv_qkv: Param2D::new(3 * d_kv, d, normal_vec(rng, 3 * d_kv * d, std_d)),
            kv_qn: Param1D::from_vec(vec![1.0; hd_kv]),
            kv_kn: Param1D::from_vec(vec![1.0; hd_kv]),
            kv_beta: Param1D::from_vec(normal_vec(rng, h_kv * d, 0.1 * std_d)),
            kv_gloc: Param1D::from_vec(normal_vec(rng, h_kv * d, 0.1 * std_d)),
            kv_gglb: Param1D::from_vec(normal_vec(rng, h_kv * d, 0.1 * std_d)),

            tpr_main: Param2D::new(5 * d_tpr, d, normal_vec(rng, 5 * d_tpr * d, std_d)),
            tpr_gates: Param1D::from_vec(normal_vec(rng, 2 * h_tpr * d, 0.1 * std_d)),
            tpr_qaks: Param1D::from_vec(make_dyn_qaks_vec(d, h_tpr, std_d, rng)),

            r_wfam: Param1D::from_vec(normal_vec(rng, d, 0.2 * std_d)),
            r_bfam: Param1D::from_vec(vec![0.0]),
            r_wkv_sh: Param1D::from_vec(normal_vec(rng, d_kv / 2, 0.5 * std_ke)),
            r_wtpr_sh: Param1D::from_vec(normal_vec(rng, d_tpr / 2, 0.5 * std_te)),
            bal_fam: Cell::new(0.0),
            bal_kv: Cell::new(0.0),
            bal_tpr: Cell::new(0.0),
            fwd_tick: Cell::new(0),
            last_gates: Cell::new([0.25; 4]),

            o_w: Param2D::new(d, o_in_d, normal_vec(rng, d * o_in_d, std_o)),
            ffn_w1: Param2D::new(ffn_d, d, normal_vec(rng, ffn_d * d, std_d)),
            ffn_w2: Param2D::new(d, ffn_d, normal_vec(rng, d * ffn_d, std_f2)),
        }
    }

    pub(crate) fn num_params(&self) -> usize {
        self.norm1.len()
            + self.post_norm1.len()
            + self.norm2.len()
            + self.post_norm2.len()
            + self.kv_qkv.len()
            + self.kv_qn.len()
            + self.kv_kn.len()
            + self.kv_beta.len()
            + self.kv_gloc.len()
            + self.kv_gglb.len()
            + self.tpr_main.len()
            + self.tpr_gates.len()
            + self.tpr_qaks.len()
            + self.r_wfam.len()
            + self.r_bfam.len()
            + self.r_wkv_sh.len()
            + self.r_wtpr_sh.len()
            + self.o_w.len()
            + self.ffn_w1.len()
            + self.ffn_w2.len()
    }

    pub(crate) fn forward_seq(
        &self,
        x_in: &Buf,
        batch: usize,
        seq_len: usize,
        keep_tape: bool,
        update_balance: bool,
    ) -> (Buf, Option<WfMesLayerTape>) {
        let d = self.d_model;
        let rows = batch * seq_len;
        let h1 = backend::rmsnorm(x_in, &self.norm1.w, rows, d, 1e-6);

        // 1. NoPE MES-KV #0 & #1
        let qkv_kv = backend::linear(&h1, &self.kv_qkv.w, rows, d, 3 * self.d_kv);
        let (q_pre_kv, k_pre_kv, v_pre_kv) = backend::qkv_split(&qkv_kv, rows, self.d_kv);
        let q_norm_kv =
            backend::rmsnorm(&q_pre_kv, &self.kv_qn.w, rows * self.h_kv, self.hd_kv, 1e-6);
        let k_norm_kv =
            backend::rmsnorm(&k_pre_kv, &self.kv_kn.w, rows * self.h_kv, self.hd_kv, 1e-6);
        let beta_kv_raw = backend::linear(&h1, &self.kv_beta.w, rows, d, self.h_kv);
        let gloc_kv = backend::linear(&h1, &self.kv_gloc.w, rows, d, self.h_kv);
        let gglb_kv = backend::linear(&h1, &self.kv_gglb.w, rows, d, self.h_kv);

        // 2. Pure DTPR-H #0 & #1 (`topk_tpr = 0` full rank, `Dyn-SwiGLU QAKS-R1Only`)
        let proj_tpr = backend::linear(&h1, &self.tpr_main.w, rows, d, 5 * self.d_tpr);
        let gates_tpr = backend::linear(&h1, &self.tpr_gates.w, rows, d, 2 * self.h_tpr);
        let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta_tpr_raw) =
            backend::tpr_prep_fwd(&proj_tpr, &gates_tpr, rows, self.h_tpr, 1, 0);
        let gv_tpr = backend::linear(&h1, &self.tpr_qaks.w, rows, d, 2 * self.h_tpr);
        let (r1_sh, r1_sh_inv) =
            backend::qaks_swiglu_fwd(&r1, &q1, &gv_tpr, None, batch, seq_len, self.h_tpr);

        // 3. Key-Query Aligned 4-Expert CUDA Router
        let tick = self.fwd_tick.get();
        let sample_gates = if update_balance {
            self.fwd_tick.set(tick + 1);
            tick % 4 == 0
        } else {
            !keep_tape
        };
        let z_fam_raw = backend::linear(&h1, &self.r_wfam.w, rows, d, 1);
        let (probs4, beta_kv_routed, mean_gates_opt) = backend::moe4_prep_fwd(
            &z_fam_raw,
            &self.r_bfam.w,
            &k_norm_kv,
            &q_norm_kv,
            &beta_kv_raw,
            &q1,
            &self.r_wkv_sh.w,
            &self.r_wtpr_sh.w,
            self.bal_fam.get(),
            self.bal_kv.get(),
            self.bal_tpr.get(),
            sample_gates,
            rows,
            self.d_kv,
            self.h_kv,
            self.d_tpr,
        );

        if let Some(mg) = mean_gates_opt {
            self.last_gates.set(mg);
            if update_balance && keep_tape {
                let pk_mean = mg[0] + mg[1];
                let pt_mean = mg[2] + mg[3];
                let kv0_frac = mg[0] / pk_mean.max(1e-4);
                let tpr0_frac = mg[2] / pt_mean.max(1e-4);
                let bf_cur = self.bal_fam.get();
                let bf_next = if pk_mean < 0.08 {
                    (bf_cur + 0.15 * (0.08 - pk_mean)).clamp(-2.5, 2.5)
                } else if pk_mean > 0.92 {
                    (bf_cur + 0.15 * (0.92 - pk_mean)).clamp(-2.5, 2.5)
                } else {
                    bf_cur * 0.98
                };
                self.bal_fam.set(bf_next);
                if pk_mean > 0.04 {
                    self.bal_kv
                        .set((self.bal_kv.get() + 0.12 * (0.5 - kv0_frac)).clamp(-2.0, 2.0));
                }
                if pt_mean > 0.04 {
                    self.bal_tpr
                        .set((self.bal_tpr.get() + 0.12 * (0.5 - tpr0_frac)).clamp(-2.0, 2.0));
                }
            }
        }

        // 4. Batched Fused Execution of MES-KV #0 + #1
        let (o_swa_kv, lse_swa_kv) = backend::online_sdpa_fwd_lse_batched(
            &q_norm_kv,
            &k_norm_kv,
            &v_pre_kv,
            batch,
            seq_len,
            self.h_kv,
            self.hd_kv,
            Some(self.chunk_kv),
        );
        let (mes_tape, o_lm_kv, lse_lm_kv) = backend::mes_kv_fwd(
            &q_norm_kv,
            &k_norm_kv,
            &v_pre_kv,
            &beta_kv_routed,
            batch,
            seq_len,
            self.h_kv,
            self.hd_kv,
            self.chunk_kv,
            self.cap_kv,
            self.tau_kv,
        );
        let y_kv = backend::mes_lse_merge_fwd(
            &o_swa_kv,
            &lse_swa_kv,
            &o_lm_kv,
            &lse_lm_kv,
            &gloc_kv,
            &gglb_kv,
            batch,
            seq_len,
            self.h_kv,
            self.hd_kv,
        );

        // 5. Batched Fused Execution of Pure DTPR-H #0 + #1
        let (y_tpr, s_ckpt_tpr) = backend::tri_delta_tpr_fwd(
            &r1_sh,
            &r2,
            &q1,
            &q2,
            &f,
            &gamma,
            &beta_tpr_raw,
            batch,
            seq_len,
            self.h_tpr,
        );

        // 6. Router-Weighted 4-Expert Readout Combination + Sandwich RMSNorm + ReLU² FFN
        let o_in_d = self.d_kv + self.d_tpr;
        let y_comb = backend::moe4_combine_fwd(
            &y_kv, &y_tpr, &probs4, rows, self.d_kv, self.h_kv, self.d_tpr,
        );
        let o_proj = backend::linear(&y_comb, &self.o_w.w, rows, o_in_d, d);
        let o_sand = backend::rmsnorm(&o_proj, &self.post_norm1.w, rows, d, 1e-6);
        let x_mid = backend::axpy(x_in, &o_sand, 1.0);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, d, 1e-6);
        let f1 = backend::linear(&h2, &self.ffn_w1.w, rows, d, self.ffn_d);
        let f_act = backend::relu2(&f1);
        let f2 = backend::linear(&f_act, &self.ffn_w2.w, rows, self.ffn_d, d);
        let f_sand = backend::rmsnorm(&f2, &self.post_norm2.w, rows, d, 1e-6);
        let x_out = backend::axpy(&x_mid, &f_sand, 1.0);

        let tape = if keep_tape {
            Some(WfMesLayerTape {
                batch,
                seq_len,
                rows,
                x_in: clone_buf(x_in),
                h1,
                q_pre_kv,
                k_pre_kv,
                v_pre_kv,
                q_norm_kv,
                k_norm_kv,
                gloc_kv,
                gglb_kv,
                o_swa_kv,
                lse_swa_kv,
                o_lm_kv,
                lse_lm_kv,
                mes_tape,
                y_kv,
                r1,
                r1_inv,
                r2,
                r2_inv,
                r1_sh,
                r1_sh_inv,
                gv_tpr,
                q1,
                q1_inv,
                q2,
                q2_inv,
                f,
                gamma,
                beta_tpr_raw,
                s_ckpt_tpr,
                y_tpr,
                probs4,
                beta_kv_routed,
                y_comb,
                o_proj,
                x_mid,
                h2,
                f1,
                f_act,
                f2,
            })
        } else {
            None
        };
        (x_out, tape)
    }
}
