#[allow(unused_imports)]
use super::*;

// =============================================================================
// 4. Unified Trunk Block:
//    - Mode 0 (`FullCausal`): `O(M^2)` SDPA + 1-step Key-Shift + HeadGate
//    - Mode 1 (`DtprDynQaks`): `O(1)` Householder `DTPR-H` + `Dyn-SwiGLU QAKS-R1Only`
//    - Mode 2 (`SwaMesKv`): `O(1)` `SWA128 (RoPE)` + `NoPE MES-KV(64)` Eviction Slot Bank
//    - Mode 3 (`SwaOnly`): `O(1)` `SWA128 (RoPE)` Only
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TrunkArch {
    /// `L0(FC) + L1(DTPR-H) + L2(FC)` (`O(M^2)` baseline matching `hnet_auto2.rs`)
    FullCausalDtpr,
    /// `L0(SWA128) + L1(Dyn-QAKS DTPR-H) + L2(SWA128)` (`O(1)` local + associative state)
    ConstantSwaDtpr,
    /// `L0(SWA128 + NoPE MES-KV64) + L1(Dyn-QAKS DTPR-H) + L2(SWA128 + NoPE MES-KV64)` (`O(1)` flagship!)
    ConstantMesDtpr,
}

impl TrunkArch {
    pub fn layer_modes(self) -> [u8; 3] {
        match self {
            TrunkArch::FullCausalDtpr => [0, 1, 0],
            TrunkArch::ConstantSwaDtpr => [3, 1, 3],
            // L0: SWA256 (fast local chunk syntax), L1: Dyn-QAKS DTPR-H (associative state), L2: SWA128 + NoPE MES-KV64 (exact episodic bank)
            TrunkArch::ConstantMesDtpr => [3, 1, 2],
        }
    }

    pub fn layer_modes_for_depth(self, n_trunk: usize) -> Vec<u8> {
        let base = self.layer_modes();
        let n = n_trunk.max(3);
        let mut out = Vec::with_capacity(n);
        out.push(base[0]);
        for l in 1..n {
            if l + 1 == n {
                out.push(base[2]);
            } else {
                let cyc = [base[1], base[2], base[0]];
                out.push(cyc[(l - 1) % 3]);
            }
        }
        out
    }
}

pub(crate) struct TrunkBlock {
    pub(crate) dim: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) mode: u8, // 0=FC, 1=DTPR-H(Dyn-SwiGLU QAKS), 2=SWA128+NoPE-MES-KV64, 3=SWA128
    pub(crate) norm1: Buf,
    pub(crate) qkv_w: Buf,
    pub(crate) q_norm: Buf,
    pub(crate) k_norm: Buf,
    pub(crate) v_res_alpha: Buf,
    pub(crate) ks_w: Buf,
    pub(crate) gate_w: Buf,
    pub(crate) qaks_w: Buf, // [2 * h_tpr, dim] for Dyn-SwiGLU QAKS (mode 1)
    pub(crate) beta_w: Buf, // [nh, dim] for MES-KV write beta (mode 2)
    pub(crate) gloc_w: Buf, // [nh, dim] for MES-KV local LSE gate (mode 2)
    pub(crate) gglb_w: Buf, // [nh, dim] for MES-KV global bank LSE gate (mode 2)
    pub(crate) out_proj_w: Buf,
    pub(crate) norm2: Buf,
    pub(crate) w1: Buf,
    pub(crate) w2: Buf,
}

impl TrunkBlock {
    pub(crate) fn new_scaled(
        dim: usize,
        n_heads: usize,
        mode: u8,
        res_scale: f32,
        rng: &mut Rng,
    ) -> Self {
        let hd = dim / n_heads;
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let std_d = (1.0 / dim as f32).sqrt();
        let w1 = rng.normal_buf(3 * dim * dim, s);
        let w2 = rng.normal_buf(dim * 3 * dim, s * 0.5 * res_scale);
        if mode == 1 {
            let d_tpr = dim / 2;
            let h_tpr = d_tpr / 16;
            return Self {
                dim,
                n_heads,
                head_dim: hd,
                mode,
                norm1: Buf::from_slice(&vec![1.0; dim]),
                qkv_w: rng.normal_buf(5 * d_tpr * dim, std_d),
                q_norm: Buf::zeros(1),
                k_norm: Buf::zeros(1),
                v_res_alpha: Buf::zeros(1),
                ks_w: rng.normal_buf(2 * h_tpr * dim, 0.1 * std_d),
                gate_w: Buf::zeros(1),
                qaks_w: rng.normal_buf(2 * h_tpr * dim, 0.05 * std_d),
                beta_w: Buf::zeros(1),
                gloc_w: Buf::zeros(1),
                gglb_w: Buf::zeros(1),
                out_proj_w: rng
                    .normal_buf(dim * d_tpr, (1.0 / d_tpr as f32).sqrt() * 0.5 * res_scale),
                norm2: Buf::from_slice(&vec![1.0; dim]),
                w1,
                w2,
            };
        }
        let is_mes = mode == 2;
        Self {
            dim,
            n_heads,
            head_dim: hd,
            mode,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, s),
            q_norm: Buf::from_slice(&vec![1.0; hd]),
            k_norm: Buf::from_slice(&vec![1.0; hd]),
            v_res_alpha: Buf::zeros(dim),
            ks_w: rng.normal_buf(n_heads * dim, 0.02),
            gate_w: rng.normal_buf(n_heads * dim, 0.02),
            qaks_w: Buf::zeros(1),
            beta_w: if is_mes {
                rng.normal_buf(n_heads * dim, 0.02)
            } else {
                Buf::zeros(1)
            },
            gloc_w: if is_mes {
                rng.normal_buf(n_heads * dim, 0.02)
            } else {
                Buf::zeros(1)
            },
            gglb_w: if is_mes {
                rng.normal_buf(n_heads * dim, 0.02)
            } else {
                Buf::zeros(1)
            },
            out_proj_w: rng.normal_buf(dim * dim, s * 0.5 * res_scale),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1,
            w2,
        }
    }

    pub(crate) fn num_params(&self) -> usize {
        if self.mode == 1 {
            return self.norm1.len()
                + self.qkv_w.len()
                + self.ks_w.len()
                + self.qaks_w.len()
                + self.out_proj_w.len()
                + self.norm2.len()
                + self.w1.len()
                + self.w2.len();
        }
        let mes_p = if self.mode == 2 {
            self.beta_w.len() + self.gloc_w.len() + self.gglb_w.len()
        } else {
            0
        };
        self.norm1.len()
            + self.qkv_w.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.v_res_alpha.len()
            + self.ks_w.len()
            + self.gate_w.len()
            + mes_p
            + self.out_proj_w.len()
            + self.norm2.len()
            + self.w1.len()
            + self.w2.len()
    }
}

pub(crate) struct TrunkGrads {
    pub(crate) norm1: Buf,
    pub(crate) qkv_w: Buf,
    pub(crate) q_norm: Buf,
    pub(crate) k_norm: Buf,
    pub(crate) v_res_alpha: Buf,
    pub(crate) ks_w: Buf,
    pub(crate) gate_w: Buf,
    pub(crate) qaks_w: Buf,
    pub(crate) beta_w: Buf,
    pub(crate) gloc_w: Buf,
    pub(crate) gglb_w: Buf,
    pub(crate) out_proj_w: Buf,
    pub(crate) norm2: Buf,
    pub(crate) w1: Buf,
    pub(crate) w2: Buf,
}
impl TrunkGrads {
    pub(crate) fn new(b: &TrunkBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()),
            k_norm: Buf::zeros(b.k_norm.len()),
            v_res_alpha: Buf::zeros(b.v_res_alpha.len()),
            ks_w: Buf::zeros(b.ks_w.len()),
            gate_w: Buf::zeros(b.gate_w.len()),
            qaks_w: Buf::zeros(b.qaks_w.len()),
            beta_w: Buf::zeros(b.beta_w.len()),
            gloc_w: Buf::zeros(b.gloc_w.len()),
            gglb_w: Buf::zeros(b.gglb_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
        }
    }
    pub(crate) fn zero_fill(&mut self) {
        self.norm1.zero_fill();
        self.qkv_w.zero_fill();
        self.q_norm.zero_fill();
        self.k_norm.zero_fill();
        self.v_res_alpha.zero_fill();
        self.ks_w.zero_fill();
        self.gate_w.zero_fill();
        self.qaks_w.zero_fill();
        self.beta_w.zero_fill();
        self.gloc_w.zero_fill();
        self.gglb_w.zero_fill();
        self.out_proj_w.zero_fill();
        self.norm2.zero_fill();
        self.w1.zero_fill();
        self.w2.zero_fill();
    }
}

pub(crate) struct TrunkOpt {
    pub(crate) norm1: Opt1D,
    pub(crate) qkv_w: Opt2D,
    pub(crate) q_norm: Opt1D,
    pub(crate) k_norm: Opt1D,
    pub(crate) v_res_alpha: Opt1D,
    pub(crate) ks_w: Opt2D,
    pub(crate) gate_w: Opt2D,
    pub(crate) qaks_w: Opt2D,
    pub(crate) beta_w: Opt2D,
    pub(crate) gloc_w: Opt2D,
    pub(crate) gglb_w: Opt2D,
    pub(crate) out_proj_w: Opt2D,
    pub(crate) norm2: Opt1D,
    pub(crate) w1: Opt2D,
    pub(crate) w2: Opt2D,
}
impl TrunkOpt {
    pub(crate) fn new(b: &TrunkBlock, use_nm: bool) -> Self {
        let d = b.dim;
        if b.mode == 1 {
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            return Self {
                norm1: Opt1D::new(d),
                qkv_w: Opt2D::new(5 * d_tpr, d, use_nm),
                q_norm: Opt1D::new(1),
                k_norm: Opt1D::new(1),
                v_res_alpha: Opt1D::new(1),
                ks_w: Opt2D::new(2 * h_tpr, d, false),
                gate_w: Opt2D::new(1, 1, false),
                qaks_w: Opt2D::new(2 * h_tpr, d, false),
                beta_w: Opt2D::new(1, 1, false),
                gloc_w: Opt2D::new(1, 1, false),
                gglb_w: Opt2D::new(1, 1, false),
                out_proj_w: Opt2D::new(d, d_tpr, use_nm),
                norm2: Opt1D::new(d),
                w1: Opt2D::new(3 * d, d, use_nm),
                w2: Opt2D::new(d, 3 * d, use_nm),
            };
        }
        let is_mes = b.mode == 2;
        Self {
            norm1: Opt1D::new(d),
            qkv_w: Opt2D::new(3 * d, d, use_nm),
            q_norm: Opt1D::new(b.head_dim),
            k_norm: Opt1D::new(b.head_dim),
            v_res_alpha: Opt1D::new(d),
            ks_w: Opt2D::new(b.n_heads, d, false),
            gate_w: Opt2D::new(b.n_heads, d, false),
            qaks_w: Opt2D::new(1, 1, false),
            beta_w: if is_mes {
                Opt2D::new(b.n_heads, d, false)
            } else {
                Opt2D::new(1, 1, false)
            },
            gloc_w: if is_mes {
                Opt2D::new(b.n_heads, d, false)
            } else {
                Opt2D::new(1, 1, false)
            },
            gglb_w: if is_mes {
                Opt2D::new(b.n_heads, d, false)
            } else {
                Opt2D::new(1, 1, false)
            },
            out_proj_w: Opt2D::new(d, d, use_nm),
            norm2: Opt1D::new(d),
            w1: Opt2D::new(3 * d, d, use_nm),
            w2: Opt2D::new(d, 3 * d, use_nm),
        }
    }

    pub(crate) fn step(
        &mut self,
        b: &mut TrunkBlock,
        g: &TrunkGrads,
        lr: f32,
        wd: f32,
        s: usize,
        eff: f32,
        skip_nm: bool,
    ) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if !(skip_nm && self.qkv_w.use_normuon) {
            self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, lr, wd, s, eff);
        }
        self.ks_w.step(&mut b.ks_w, &g.ks_w, lr, wd, s, eff);
        if b.mode == 1 {
            self.qaks_w.step(&mut b.qaks_w, &g.qaks_w, lr, wd, s, eff);
        } else {
            self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
            self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
            self.v_res_alpha
                .step(&mut b.v_res_alpha, &g.v_res_alpha, lr, 0.0, s, eff);
            self.gate_w.step(&mut b.gate_w, &g.gate_w, lr, wd, s, eff);
            if b.mode == 2 {
                self.beta_w.step(&mut b.beta_w, &g.beta_w, lr, wd, s, eff);
                self.gloc_w.step(&mut b.gloc_w, &g.gloc_w, lr, wd, s, eff);
                self.gglb_w.step(&mut b.gglb_w, &g.gglb_w, lr, wd, s, eff);
            }
        }
        if !(skip_nm && self.out_proj_w.use_normuon) {
            self.out_proj_w
                .step(&mut b.out_proj_w, &g.out_proj_w, lr, wd, s, eff);
        }
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !(skip_nm && self.w1.use_normuon) {
            self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
        }
        if !(skip_nm && self.w2.use_normuon) {
            self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
        }
    }
}

pub(crate) struct DtprSubTape {
    pub(crate) r1: Buf,
    pub(crate) r1_inv: Buf,
    pub(crate) r2: Buf,
    pub(crate) r2_inv: Buf,
    pub(crate) gv_qaks: Buf,
    pub(crate) r1_sh: Buf,
    pub(crate) r1_sh_inv: Buf,
    pub(crate) q1: Buf,
    pub(crate) q1_inv: Buf,
    pub(crate) q2: Buf,
    pub(crate) q2_inv: Buf,
    pub(crate) f: Buf,
    pub(crate) gamma: Buf,
    pub(crate) beta: Buf,
    pub(crate) s_ckpt: Buf,
    pub(crate) y_out: Buf,
}

pub(crate) struct MesSubTape {
    pub(crate) mes_tape: MesKvTape,
    pub(crate) beta_logit: Buf,
    pub(crate) gloc: Buf,
    pub(crate) gglb: Buf,
    pub(crate) o_lm: Buf,
    pub(crate) lse_lm: Buf,
    pub(crate) o_merged: Buf,
}

pub(crate) struct TrunkTape {
    pub(crate) x_in: Buf,
    pub(crate) h1: Buf,
    pub(crate) q_raw: Buf,
    pub(crate) k_raw: Buf,
    pub(crate) v_raw: Buf,
    pub(crate) v_eff: Buf,
    pub(crate) q_n: Buf,
    pub(crate) k_n: Buf,
    pub(crate) ks_logit: Buf,
    pub(crate) k_ks: Buf,
    pub(crate) q_rope: Buf,
    pub(crate) k_rope: Buf,
    pub(crate) o_swa: Buf,
    pub(crate) lse_swa: Buf,
    pub(crate) g_swa: Buf,
    pub(crate) attn_comb: Buf,
    pub(crate) dtpr: Option<DtprSubTape>,
    pub(crate) mes: Option<MesSubTape>,
    pub(crate) x1: Buf,
    pub(crate) h2: Buf,
    pub(crate) ffn_u: Buf,
    pub(crate) ffn_a: Option<Buf>,
    pub(crate) ffn_bf16: bool,
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
}

// =============================================================================
// 5. Routing Modes (`FixedStride`, `PI-Fixed`, `IsoInfo`, `Compute-Toll`, `2-Stage`)
// =============================================================================

#[derive(Clone, Copy)]
pub enum IceRouteMode {
    /// MegaByte-style Fixed-Stride Patching (`t % k == 0`).
    FixedStride { k: usize },
    /// H-Net-style 1-Stage Ratio-Targeted PI Controller (`m1_step = ceil(T / target_b)`).
    Pi1Stage { target_b: f32 },
    /// 1-Stage Iso-Information (`utf8_dfa=false` -> BLT-style Raw Entropy; `utf8_dfa=true` -> `ICENet-1`).
    Auto1StageIso { h1_bits: f32 },
    /// 1-Stage Recoverable-Surprisal Compute-Toll (`ICENet-Toll`).
    Auto1StageToll { h1_bits: f32, l1_bits: f32 },
    /// 2-Stage Iso-Information Cascade (`ICENet-2`, Double Elastic-M: `T -> M1 -> M2`).
    Auto2StageIso { h1_bits: f32, h2_bits: f32 },
    /// 2-Stage Compute-Toll Cascade (`ICENet-2-Toll`).
    Auto2StageToll {
        h1_bits: f32,
        l1_bits: f32,
        h2_bits: f32,
        l2_bits: f32,
    },
}

impl IceRouteMode {
    #[inline]
    pub fn is_two_stage(self) -> bool {
        matches!(
            self,
            IceRouteMode::Auto2StageIso { .. } | IceRouteMode::Auto2StageToll { .. }
        )
    }
    #[inline]
    pub fn toll1(self) -> Option<f32> {
        match self {
            IceRouteMode::Auto1StageToll { l1_bits, .. }
            | IceRouteMode::Auto2StageToll { l1_bits, .. } => Some(l1_bits),
            _ => None,
        }
    }
    #[inline]
    pub fn toll2(self) -> Option<f32> {
        match self {
            IceRouteMode::Auto2StageToll { l2_bits, .. } => Some(l2_bits),
            _ => None,
        }
    }
}

pub struct Stage1Route {
    pub m1_step: usize,
    pub n_active: Vec<usize>,
    pub fire_times: Vec<Vec<usize>>,
    pub sel_idx: Vec<i32>,
    pub p_sel: Vec<f32>,
    pub chunk_of_tok: Vec<i32>,
    pub chunk_pos: Vec<usize>,
    pub pool_dst: Vec<i32>,
    pub seq_offs: Vec<i32>,
    pub span_h0: Vec<i32>,
    pub span_h1: Vec<i32>,
    pub fired_mask: Vec<bool>,
    pub uncapped_rate: f32,
}

pub struct Stage2Route {
    pub m2_step: usize,
    pub sel_idx: Vec<i32>,
    pub p_sel: Vec<f32>,
    pub s2_of_s1: Vec<i32>,
    pub pos_in_s2: Vec<usize>,
    pub pool_dst: Vec<i32>,
    pub seq_offs: Vec<i32>,
    pub fired_s1_mask: Vec<bool>,
    pub fired_byte_mask: Vec<bool>,
    pub uncapped_byte_rate: f32,
}
