#[allow(unused_imports)]
use super::*;

pub(crate) const D_BOARD: usize = 64;
pub(crate) const N_CARDS: usize = 8;
pub(crate) const END_MARKER: &[u8] = b"<|end|>";

pub(crate) fn normal_vec(rng: &mut Rng, n: usize, std: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = rng.uniform_f32().max(1e-7);
        let u2 = rng.uniform_f32();
        let r = (-2.0 * u1.ln()).sqrt() * std;
        let th = 2.0 * std::f32::consts::PI * u2;
        out.push(r * th.cos());
        if out.len() < n {
            out.push(r * th.sin());
        }
    }
    out
}

pub(crate) fn build_recency_feats_dev(k: usize) -> Buf {
    let mut v = vec![0.0f32; k * 4];
    for j in 0..k {
        let jf = j as f32;
        v[j * 4] = if j == 0 { 1.0 } else { 0.0 };
        v[j * 4 + 1] = 1.0 / (1.0 + jf);
        v[j * 4 + 2] = (-0.35 * jf).exp();
        v[j * 4 + 3] = (-0.10 * jf).exp();
    }
    Buf::from_slice(&v)
}

/// Zero-parameter continuous sinusoidal Byte-RGB pixel position basis `[b * s_tgt, d_model]`.
/// Derivative w.r.t. `xc0` is exact identity `I`, giving the 4-layer recurrent Chair a non-decaying
/// length/progress clock across 300+ character (`350+` pixel) essays without adding 1 parameter!
pub(crate) fn build_sinusoidal_pixel_pos_dev(b: usize, s_tgt: usize, d_model: usize) -> Buf {
    let half = d_model / 2;
    let mut single = vec![0.0f32; s_tgt * d_model];
    for s in 0..s_tgt {
        let sf = s as f32;
        for m in 0..half {
            let freq = (-(m as f32) * 0.09).exp();
            let ang = sf * freq;
            single[s * d_model + m] = 0.075 * ang.cos();
            single[s * d_model + half + m] = 0.075 * ang.sin();
        }
    }
    let mut out = Vec::with_capacity(b * s_tgt * d_model);
    for _ in 0..b {
        out.extend_from_slice(&single);
    }
    Buf::from_slice(&out)
}

pub(crate) fn init_recurrent_r_gru_d(d_model: usize, rng: &mut Rng, gain: f32) -> Vec<f32> {
    assert!(d_model == 128 || d_model == 256);
    let n_heads = 32usize;
    let c_dim = d_model / n_heads; // 4 for D=128, 8 for D=256
    let r_stride = c_dim * c_dim * n_heads;
    let mut out = vec![0.0f32; 3 * r_stride];
    for gate in 0..3 {
        let g_scale = if gate == 2 { gain } else { gain * 0.85 };
        for hd in 0..n_heads {
            let mut mat = vec![0.0f32; c_dim * c_dim];
            let raw = normal_vec(rng, c_dim * c_dim, 1.0);
            for r in 0..c_dim {
                for c in 0..c_dim {
                    mat[r * c_dim + c] = raw[r * c_dim + c];
                }
                for prev in 0..r {
                    let mut dot = 0.0f32;
                    for c in 0..c_dim {
                        dot += mat[r * c_dim + c] * mat[prev * c_dim + c];
                    }
                    for c in 0..c_dim {
                        mat[r * c_dim + c] -= dot * mat[prev * c_dim + c];
                    }
                }
                let mut norm2 = 0.0f32;
                for c in 0..c_dim {
                    norm2 += mat[r * c_dim + c] * mat[r * c_dim + c];
                }
                let inv = if norm2 > 1e-8 {
                    g_scale / norm2.sqrt()
                } else {
                    g_scale
                };
                for c in 0..c_dim {
                    mat[r * c_dim + c] *= inv;
                }
            }
            for r in 0..c_dim {
                for c in 0..c_dim {
                    out[gate * r_stride + (r * c_dim + c) * n_heads + hd] = mat[r * c_dim + c];
                }
            }
        }
    }
    out
}

pub(crate) struct Param1D {
    pub(crate) w: Buf,
    pub(crate) g: Buf,
    pub(crate) m: Buf,
    pub(crate) v: Buf,
}

impl Param1D {
    pub(crate) fn from_vec(init: Vec<f32>) -> Self {
        let n = init.len();
        Self {
            w: Buf::from_slice(&init),
            g: Buf::zeros(n),
            m: Buf::zeros(n),
            v: Buf::zeros(n),
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.w.len()
    }
}

pub(crate) struct Param2D {
    pub(crate) w: Buf,
    pub(crate) g: Buf,
    pub(crate) m: Buf,
    pub(crate) v: Buf,
}

impl Param2D {
    pub(crate) fn new(out_dim: usize, in_dim: usize, init: Vec<f32>) -> Self {
        assert_eq!(init.len(), out_dim * in_dim);
        Self {
            w: Buf::from_slice(&init),
            g: Buf::zeros(out_dim * in_dim),
            m: Buf::zeros(out_dim * in_dim),
            v: Buf::zeros(out_dim.max(in_dim) + 8),
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.w.len()
    }
}

pub(crate) struct GruSwigluLayerD {
    pub(crate) d_model: usize,
    pub(crate) d_ffn: usize,
    pub(crate) ln1: Param1D,
    pub(crate) w_x: Param2D,
    pub(crate) r_gru: Param1D,
    pub(crate) b_gru: Param1D,
    pub(crate) w_o: Param2D,
    pub(crate) ln2: Param1D,
    pub(crate) w_up: Param2D,
    pub(crate) w_down: Param2D,
}

pub(crate) struct LayerScanTapeD {
    pub(crate) x_in: Buf,
    pub(crate) x_norm1: Buf,
    pub(crate) rstd1: Buf,
    pub(crate) gru_tape: ExtrapGruScanTape,
    pub(crate) x_mid: Buf,
    pub(crate) x_norm2: Buf,
    pub(crate) rstd2: Buf,
    pub(crate) ffn_gu: Buf,
    pub(crate) ffn_act: Buf,
}

impl GruSwigluLayerD {
    pub(crate) fn new(n_layers: usize, d_model: usize, d_ffn: usize, rng: &mut Rng) -> Self {
        let res_scale = 1.0 / ((2 * n_layers) as f32).sqrt();
        let s_d = 1.0 / (d_model as f32).sqrt();
        let s_ffn = 1.0 / (d_ffn as f32).sqrt();

        let mut b_gru_init = vec![0.0f32; 3 * d_model];
        for d in 0..d_model {
            let frac = (d as f32) / (d_model as f32);
            b_gru_init[d] = 1.45 - 3.80 * frac;
            b_gru_init[d_model + d] = 0.50;
        }

        Self {
            d_model,
            d_ffn,
            ln1: Param1D::from_vec(vec![1.0; d_model]),
            w_x: Param2D::new(
                3 * d_model,
                d_model,
                normal_vec(rng, 3 * d_model * d_model, s_d),
            ),
            r_gru: Param1D::from_vec(init_recurrent_r_gru_d(d_model, rng, 0.90)),
            b_gru: Param1D::from_vec(b_gru_init),
            w_o: Param2D::new(
                d_model,
                d_model,
                normal_vec(rng, d_model * d_model, s_d * res_scale),
            ),
            ln2: Param1D::from_vec(vec![1.0; d_model]),
            w_up: Param2D::new(
                2 * d_ffn,
                d_model,
                normal_vec(rng, 2 * d_ffn * d_model, s_d),
            ),
            w_down: Param2D::new(
                d_model,
                d_ffn,
                normal_vec(rng, d_model * d_ffn, s_ffn * res_scale),
            ),
        }
    }

    pub(crate) fn num_params(&self) -> usize {
        self.ln1.len()
            + self.w_x.len()
            + self.r_gru.len()
            + self.b_gru.len()
            + self.w_o.len()
            + self.ln2.len()
            + self.w_up.len()
            + self.w_down.len()
    }

    pub(crate) fn forward_seq(
        &self,
        x: Buf,
        n_seq: usize,
        t: usize,
        dbgru_zero: &Buf,
    ) -> (Buf, LayerScanTapeD) {
        let d = self.d_model;
        let d_ffn = self.d_ffn;
        let rows = n_seq * t;
        let (x_norm1, rstd1) = backend::rnn_batched_rmsnorm_fwd(&x, &self.ln1.w, 1, rows, d, 1e-5);
        let wx = backend::rnn_batched_linear_fwd(&x_norm1, &self.w_x.w, 1, rows, d, 3 * d);
        let gru_tape = backend::extrap_gru_scan_d_fwd(
            &wx,
            &self.r_gru.w,
            &self.b_gru.w,
            dbgru_zero,
            n_seq,
            1,
            t,
            d,
            0.0,
        );
        let aproj = backend::rnn_batched_linear_fwd(&gru_tape.h_out, &self.w_o.w, 1, rows, d, d);
        let x_mid = backend::rnn_vec_add(&x, &aproj);

        let (x_norm2, rstd2) =
            backend::rnn_batched_rmsnorm_fwd(&x_mid, &self.ln2.w, 1, rows, d, 1e-5);
        let ffn_gu = backend::rnn_batched_linear_fwd(&x_norm2, &self.w_up.w, 1, rows, d, 2 * d_ffn);
        let ffn_act = backend::rnn_swiglu_fwd(&ffn_gu, rows, d_ffn);
        let ffn_out = backend::rnn_batched_linear_fwd(&ffn_act, &self.w_down.w, 1, rows, d_ffn, d);
        let x_next = backend::rnn_vec_add(&x_mid, &ffn_out);

        (
            x_next,
            LayerScanTapeD {
                x_in: x,
                x_norm1,
                rstd1,
                gru_tape,
                x_mid,
                x_norm2,
                rstd2,
                ffn_gu,
                ffn_act,
            },
        )
    }

    pub(crate) fn backward_seq(
        &mut self,
        mut dx: Buf,
        tp: &LayerScanTapeD,
        n_seq: usize,
        t: usize,
        accum_weights: bool,
    ) -> Buf {
        let d = self.d_model;
        let d_ffn = self.d_ffn;
        let rows = n_seq * t;
        if accum_weights {
            let mut dffn_act = Buf::uninit(rows * d_ffn);
            backend::rnn_batched_linear_bwd(
                &dx,
                &tp.ffn_act,
                &self.w_down.w,
                Some(&mut dffn_act),
                &mut self.w_down.g,
                1,
                rows,
                d_ffn,
                d,
                0.0,
            );
            let dffn_gu = backend::rnn_swiglu_bwd(&tp.ffn_gu, &dffn_act, rows, d_ffn);
            let mut dx_norm2 = Buf::uninit(rows * d);
            backend::rnn_batched_linear_bwd(
                &dffn_gu,
                &tp.x_norm2,
                &self.w_up.w,
                Some(&mut dx_norm2),
                &mut self.w_up.g,
                1,
                rows,
                d,
                2 * d_ffn,
                0.0,
            );
            backend::rnn_batched_rmsnorm_bwd(
                &dx_norm2,
                &tp.x_mid,
                &self.ln2.w,
                &tp.rstd2,
                &mut dx,
                &mut self.ln2.g,
                1,
                rows,
                d,
                1.0,
            );

            let mut dh_out = Buf::uninit(rows * d);
            backend::rnn_batched_linear_bwd(
                &dx,
                &tp.gru_tape.h_out,
                &self.w_o.w,
                Some(&mut dh_out),
                &mut self.w_o.g,
                1,
                rows,
                d,
                d,
                0.0,
            );
            let dwx = backend::extrap_gru_scan_d_bwd_fast(
                &self.r_gru.w,
                &tp.gru_tape,
                &dh_out,
                Some((&mut self.r_gru.g, &mut self.b_gru.g)),
                n_seq,
                t,
                d,
            );
            let mut dx_norm1 = Buf::uninit(rows * d);
            backend::rnn_batched_linear_bwd(
                &dwx,
                &tp.x_norm1,
                &self.w_x.w,
                Some(&mut dx_norm1),
                &mut self.w_x.g,
                1,
                rows,
                d,
                3 * d,
                0.0,
            );
            backend::rnn_batched_rmsnorm_bwd(
                &dx_norm1,
                &tp.x_in,
                &self.ln1.w,
                &tp.rstd1,
                &mut dx,
                &mut self.ln1.g,
                1,
                rows,
                d,
                1.0,
            );
            dx
        } else {
            let mut dm_down = Buf::zeros(self.w_down.len());
            let mut dm_up = Buf::zeros(self.w_up.len());
            let mut dm_ln2 = Buf::zeros(d);
            let mut dm_wo = Buf::zeros(self.w_o.len());
            let mut dm_wx = Buf::zeros(self.w_x.len());
            let mut dm_ln1 = Buf::zeros(d);

            let mut dffn_act = Buf::uninit(rows * d_ffn);
            backend::rnn_batched_linear_bwd(
                &dx,
                &tp.ffn_act,
                &self.w_down.w,
                Some(&mut dffn_act),
                &mut dm_down,
                1,
                rows,
                d_ffn,
                d,
                0.0,
            );
            let dffn_gu = backend::rnn_swiglu_bwd(&tp.ffn_gu, &dffn_act, rows, d_ffn);
            let mut dx_norm2 = Buf::uninit(rows * d);
            backend::rnn_batched_linear_bwd(
                &dffn_gu,
                &tp.x_norm2,
                &self.w_up.w,
                Some(&mut dx_norm2),
                &mut dm_up,
                1,
                rows,
                d,
                2 * d_ffn,
                0.0,
            );
            backend::rnn_batched_rmsnorm_bwd(
                &dx_norm2,
                &tp.x_mid,
                &self.ln2.w,
                &tp.rstd2,
                &mut dx,
                &mut dm_ln2,
                1,
                rows,
                d,
                1.0,
            );

            let mut dh_out = Buf::uninit(rows * d);
            backend::rnn_batched_linear_bwd(
                &dx,
                &tp.gru_tape.h_out,
                &self.w_o.w,
                Some(&mut dh_out),
                &mut dm_wo,
                1,
                rows,
                d,
                d,
                0.0,
            );
            let dwx = backend::extrap_gru_scan_d_bwd_fast(
                &self.r_gru.w,
                &tp.gru_tape,
                &dh_out,
                None,
                n_seq,
                t,
                d,
            );
            let mut dx_norm1 = Buf::uninit(rows * d);
            backend::rnn_batched_linear_bwd(
                &dwx,
                &tp.x_norm1,
                &self.w_x.w,
                Some(&mut dx_norm1),
                &mut dm_wx,
                1,
                rows,
                d,
                3 * d,
                0.0,
            );
            backend::rnn_batched_rmsnorm_bwd(
                &dx_norm1,
                &tp.x_in,
                &self.ln1.w,
                &tp.rstd1,
                &mut dx,
                &mut dm_ln1,
                1,
                rows,
                d,
                1.0,
            );
            dx
        }
    }
}

pub(crate) struct CardEmitterD {
    pub(crate) d_model: usize,
    pub(crate) slot_emb: Param1D,
    pub(crate) w_rec: Param1D,
    pub(crate) ln_card: Param1D,
    pub(crate) w_vkq: Param1D,
    pub(crate) w_gate: Param1D,
}

pub(crate) struct CardBankTapeD {
    pub(crate) cfeat: Buf,
    pub(crate) cnorm: Buf,
    pub(crate) crstd: Buf,
    pub(crate) cards_vkq: Buf,
    pub(crate) cards_gate: Buf,
}

impl CardEmitterD {
    pub(crate) fn new(d_model: usize, rng: &mut Rng) -> Self {
        let s_d = 1.0 / (d_model as f32).sqrt();
        Self {
            d_model,
            slot_emb: Param1D::from_vec(normal_vec(rng, N_CARDS * d_model, 0.03)),
            w_rec: Param1D::from_vec(normal_vec(rng, d_model * 4, 0.10)),
            ln_card: Param1D::from_vec(vec![1.0; d_model]),
            w_vkq: Param1D::from_vec(normal_vec(rng, 192 * d_model, s_d)),
            w_gate: Param1D::from_vec(normal_vec(rng, 3 * d_model, s_d * 0.6)),
        }
    }

    pub(crate) fn num_params(&self) -> usize {
        self.slot_emb.len()
            + self.w_rec.len()
            + self.ln_card.len()
            + self.w_vkq.len()
            + self.w_gate.len()
    }

    pub(crate) fn emit_cards(
        &self,
        x_top: &Buf,
        x_mid: &Buf,
        rec_feats: &Buf,
        b: usize,
        k: usize,
        s_sh: usize,
    ) -> CardBankTapeD {
        let d = self.d_model;
        let n_cards = b * k * N_CARDS;
        let rec_emb = backend::rnn_batched_linear_fwd(rec_feats, &self.w_rec.w, 1, k, 4, d);
        let cfeat = backend::wf2_extract_card_feats_fwd(
            x_top,
            x_mid,
            &self.slot_emb.w,
            &rec_emb,
            b,
            k,
            s_sh,
            d,
        );
        let (cnorm, crstd) =
            backend::rnn_batched_rmsnorm_fwd(&cfeat, &self.ln_card.w, 1, n_cards, d, 1e-5);
        let raw_vkq = backend::rnn_batched_linear_fwd(&cnorm, &self.w_vkq.w, 1, n_cards, d, 192);
        let cards_vkq = backend::wf2_tanh_fwd(&raw_vkq);
        let cards_gate = backend::rnn_batched_linear_fwd(&cnorm, &self.w_gate.w, 1, n_cards, d, 3);
        CardBankTapeD {
            cfeat,
            cnorm,
            crstd,
            cards_vkq,
            cards_gate,
        }
    }

    pub(crate) fn backward_cards(
        &mut self,
        tp: &CardBankTapeD,
        rec_feats: &Buf,
        dcards_vkq: &Buf,
        dcards_gate: &Buf,
        b: usize,
        k: usize,
        s_sh: usize,
    ) -> (Buf, Buf) {
        let d = self.d_model;
        let n_cards = b * k * N_CARDS;
        let draw_vkq = backend::wf2_tanh_bwd(&tp.cards_vkq, dcards_vkq);
        let mut dcnorm = Buf::uninit(n_cards * d);
        backend::rnn_batched_linear_bwd(
            &draw_vkq,
            &tp.cnorm,
            &self.w_vkq.w,
            Some(&mut dcnorm),
            &mut self.w_vkq.g,
            1,
            n_cards,
            d,
            192,
            0.0,
        );
        backend::rnn_batched_linear_bwd(
            dcards_gate,
            &tp.cnorm,
            &self.w_gate.w,
            Some(&mut dcnorm),
            &mut self.w_gate.g,
            1,
            n_cards,
            d,
            3,
            1.0,
        );

        let mut dcfeat = Buf::uninit(n_cards * d);
        backend::rnn_batched_rmsnorm_bwd(
            &dcnorm,
            &tp.cfeat,
            &self.ln_card.w,
            &tp.crstd,
            &mut dcfeat,
            &mut self.ln_card.g,
            1,
            n_cards,
            d,
            0.0,
        );
        let (dx_top, dx_mid, drec_emb) =
            backend::wf2_extract_card_feats_bwd(&dcfeat, &mut self.slot_emb.g, b, k, s_sh, d);
        backend::rnn_batched_linear_bwd(
            &drec_emb,
            rec_feats,
            &self.w_rec.w,
            None,
            &mut self.w_rec.g,
            1,
            k,
            4,
            d,
            0.0,
        );
        (dx_top, dx_mid)
    }
}

/// Chair Council Reader + Submodular `v_j^\perp` Orthogonal Whiteboard + Bilinear SwiGLU Speller.
/// Placed at THREE Chair sites (`Stem L0`, `Mid L2`, `Top L4`) so conditioning never washes out!
pub(crate) struct CouncilSpellerD {
    pub(crate) d_model: usize,
    pub(crate) d_spell: usize,
    pub(crate) pos_emb16: Param1D,
    pub(crate) ln_chair: Param1D,
    pub(crate) w_qu: Param1D,
    pub(crate) bias5: Param1D,
    pub(crate) w_ctx: Param2D,
    pub(crate) b_ctx: Param1D,
    pub(crate) w_ev: Param1D,
    pub(crate) w_out: Param2D,
    pub(crate) gamma: Param1D,
}

pub(crate) struct CouncilExecTapeD {
    pub(crate) x_pos: Buf,
    pub(crate) x_chair_norm: Buf,
    pub(crate) rstd_chair: Buf,
    pub(crate) chair_qu: Buf,
    pub(crate) ctx_proj: Buf,
    pub(crate) mu_stages: Buf,
    pub(crate) u_stages: Buf,
    pub(crate) act_stages: Buf,
}

pub(crate) struct SpellStageTapeD {
    pub(crate) stage_j: usize,
    pub(crate) mu_sel: Buf,
    pub(crate) ev_proj: Buf,
    pub(crate) z_spell: Buf,
    pub(crate) out_proj: Buf,
}

impl CouncilSpellerD {
    pub(crate) fn new(d_model: usize, d_spell: usize, gamma_init: f32, rng: &mut Rng) -> Self {
        let s_d = 1.0 / (d_model as f32).sqrt();
        let s_b = 1.0 / (D_BOARD as f32).sqrt();
        let s_sp = 1.0 / (d_spell as f32).sqrt();
        Self {
            d_model,
            d_spell,
            pos_emb16: Param1D::from_vec(normal_vec(rng, 16 * d_model, 0.03)),
            ln_chair: Param1D::from_vec(vec![1.0; d_model]),
            w_qu: Param1D::from_vec(normal_vec(rng, 65 * d_model, s_d)),
            // Higher initial alpha/beta openness (`-0.65`) + `q_hop` (`-0.10`) + `orth` (`0.25`) so Seat 0 & follow-up hops speak strongly from step 1!
            bias5: Param1D::from_vec(vec![1.10, -0.65, -0.65, -0.10, 0.25]),
            w_ctx: Param2D::new(d_spell, d_model, normal_vec(rng, d_spell * d_model, s_d)),
            b_ctx: Param1D::from_vec(vec![1.0; d_spell]),
            w_ev: Param1D::from_vec(normal_vec(rng, d_spell * D_BOARD, s_b)),
            w_out: Param2D::new(
                d_model,
                d_spell,
                normal_vec(rng, d_model * d_spell, s_sp * 0.70),
            ),
            gamma: Param1D::from_vec(vec![gamma_init; d_model]),
        }
    }

    pub(crate) fn num_params(&self) -> usize {
        self.pos_emb16.len()
            + self.ln_chair.len()
            + self.w_qu.len()
            + self.bias5.len()
            + self.w_ctx.len()
            + self.b_ctx.len()
            + self.w_ev.len()
            + self.w_out.len()
            + self.gamma.len()
    }

    pub(crate) fn convene(
        &self,
        x_chair: &Buf,
        cards_vkq: &Buf,
        cards_gate: &Buf,
        b: usize,
        k: usize,
        s_tgt: usize,
        mute: bool,
        use_orth: bool,
    ) -> CouncilExecTapeD {
        let d = self.d_model;
        let rows = b * s_tgt;
        let x_pos =
            backend::wf2_add_chair_boundary_pos_fwd(x_chair, &self.pos_emb16.w, b, s_tgt, d);
        let (x_chair_norm, rstd_chair) =
            backend::rnn_batched_rmsnorm_fwd(&x_pos, &self.ln_chair.w, 1, rows, d, 1e-5);
        let chair_qu = backend::rnn_batched_linear_fwd(&x_chair_norm, &self.w_qu.w, 1, rows, d, 65);
        let ctx_proj =
            backend::rnn_batched_linear_fwd(&x_chair_norm, &self.w_ctx.w, 1, rows, d, self.d_spell);
        let (mu_stages, u_stages, act_stages) = backend::wf3_orth_council_fwd(
            &chair_qu,
            cards_vkq,
            cards_gate,
            &self.bias5.w,
            b,
            k,
            s_tgt,
            mute,
            use_orth,
        );
        CouncilExecTapeD {
            x_pos,
            x_chair_norm,
            rstd_chair,
            chair_qu,
            ctx_proj,
            mu_stages,
            u_stages,
            act_stages,
        }
    }

    pub(crate) fn spell_fwd(
        &self,
        x_base: &Buf,
        ct: &CouncilExecTapeD,
        b: usize,
        k: usize,
        s_tgt: usize,
        stage_j: usize,
        early_exit_tau: f32,
    ) -> (Buf, SpellStageTapeD, f64) {
        let d = self.d_model;
        let rows = b * s_tgt;
        let (mu_sel, avg_spk) = backend::wf2_gather_stage_mu_fwd(
            &ct.mu_stages,
            &ct.u_stages,
            b,
            k,
            s_tgt,
            stage_j,
            early_exit_tau,
        );
        let ev_proj =
            backend::rnn_batched_linear_fwd(&mu_sel, &self.w_ev.w, 1, rows, D_BOARD, self.d_spell);
        let z_spell = backend::wf2_bilinear_spell_fwd(
            &ct.ctx_proj,
            &self.b_ctx.w,
            &ev_proj,
            rows,
            self.d_spell,
        );
        let out_proj =
            backend::rnn_batched_linear_fwd(&z_spell, &self.w_out.w, 1, rows, self.d_spell, d);
        let y_out = backend::extrap_scale_add_fwd(x_base, &out_proj, &self.gamma.w, rows, d);
        (
            y_out,
            SpellStageTapeD {
                stage_j,
                mu_sel,
                ev_proj,
                z_spell,
                out_proj,
            },
            avg_spk,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spell_bwd(
        &mut self,
        dy_out: &Buf,
        ct: &CouncilExecTapeD,
        st: &SpellStageTapeD,
        dctx_accum: &mut Buf,
        dmu_stages_accum: &mut Buf,
        b: usize,
        k: usize,
        s_tgt: usize,
        accum_weights: bool,
    ) {
        let d = self.d_model;
        let rows = b * s_tgt;
        if accum_weights {
            let dout_proj = backend::extrap_scale_bwd(
                dy_out,
                &st.out_proj,
                &self.gamma.w,
                &mut self.gamma.g,
                rows,
                d,
            );
            let mut dz_spell = Buf::uninit(rows * self.d_spell);
            backend::rnn_batched_linear_bwd(
                &dout_proj,
                &st.z_spell,
                &self.w_out.w,
                Some(&mut dz_spell),
                &mut self.w_out.g,
                1,
                rows,
                self.d_spell,
                d,
                0.0,
            );
            let dev_proj = backend::wf2_bilinear_spell_bwd(
                &ct.ctx_proj,
                &self.b_ctx.w,
                &st.ev_proj,
                &dz_spell,
                dctx_accum,
                &mut self.b_ctx.g,
                rows,
                self.d_spell,
                true,
            );
            let mut dmu_sel = Buf::uninit(rows * D_BOARD);
            backend::rnn_batched_linear_bwd(
                &dev_proj,
                &st.mu_sel,
                &self.w_ev.w,
                Some(&mut dmu_sel),
                &mut self.w_ev.g,
                1,
                rows,
                D_BOARD,
                self.d_spell,
                0.0,
            );
            backend::wf2_scatter_stage_mu_bwd(
                &dmu_sel,
                dmu_stages_accum,
                b,
                k,
                s_tgt,
                st.stage_j,
                1.0,
            );
        } else {
            let mut dm_gam = Buf::zeros(d);
            let mut dm_wout = Buf::zeros(self.w_out.len());
            let mut dm_bctx = Buf::zeros(self.d_spell);
            let mut dm_wev = Buf::zeros(self.w_ev.len());
            let dout_proj = backend::extrap_scale_bwd(
                dy_out,
                &st.out_proj,
                &self.gamma.w,
                &mut dm_gam,
                rows,
                d,
            );
            let mut dz_spell = Buf::uninit(rows * self.d_spell);
            backend::rnn_batched_linear_bwd(
                &dout_proj,
                &st.z_spell,
                &self.w_out.w,
                Some(&mut dz_spell),
                &mut dm_wout,
                1,
                rows,
                self.d_spell,
                d,
                0.0,
            );
            let dev_proj = backend::wf2_bilinear_spell_bwd(
                &ct.ctx_proj,
                &self.b_ctx.w,
                &st.ev_proj,
                &dz_spell,
                dctx_accum,
                &mut dm_bctx,
                rows,
                self.d_spell,
                false,
            );
            let mut dmu_sel = Buf::uninit(rows * D_BOARD);
            backend::rnn_batched_linear_bwd(
                &dev_proj,
                &st.mu_sel,
                &self.w_ev.w,
                Some(&mut dmu_sel),
                &mut dm_wev,
                1,
                rows,
                D_BOARD,
                self.d_spell,
                0.0,
            );
            backend::wf2_scatter_stage_mu_bwd(
                &dmu_sel,
                dmu_stages_accum,
                b,
                k,
                s_tgt,
                st.stage_j,
                1.0,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_council(
        &mut self,
        ct: &CouncilExecTapeD,
        cards_vkq: &Buf,
        cards_gate: &Buf,
        dctx_accum: &Buf,
        dmu_stages: &Buf,
        dx_chair_accum: &mut Buf,
        dcards_vkq_accum: &mut Buf,
        dcards_gate_accum: &mut Buf,
        b: usize,
        k: usize,
        s_tgt: usize,
        mute: bool,
        use_orth: bool,
        speak_fee_per_bt: f32,
        accum_chair_weights: bool,
    ) {
        let d = self.d_model;
        let rows = b * s_tgt;
        if accum_chair_weights {
            let dchair_qu = backend::wf3_orth_council_bwd(
                &ct.chair_qu,
                cards_vkq,
                cards_gate,
                &self.bias5.w,
                dmu_stages,
                dcards_vkq_accum,
                dcards_gate_accum,
                &mut self.bias5.g,
                b,
                k,
                s_tgt,
                mute,
                use_orth,
                speak_fee_per_bt,
            );
            let mut dx_chair_norm = Buf::uninit(rows * d);
            backend::rnn_batched_linear_bwd(
                &dchair_qu,
                &ct.x_chair_norm,
                &self.w_qu.w,
                Some(&mut dx_chair_norm),
                &mut self.w_qu.g,
                1,
                rows,
                d,
                65,
                0.0,
            );
            backend::rnn_batched_linear_bwd(
                dctx_accum,
                &ct.x_chair_norm,
                &self.w_ctx.w,
                Some(&mut dx_chair_norm),
                &mut self.w_ctx.g,
                1,
                rows,
                d,
                self.d_spell,
                1.0,
            );
            let mut dx_pos = Buf::uninit(rows * d);
            backend::rnn_batched_rmsnorm_bwd(
                &dx_chair_norm,
                &ct.x_pos,
                &self.ln_chair.w,
                &ct.rstd_chair,
                &mut dx_pos,
                &mut self.ln_chair.g,
                1,
                rows,
                d,
                0.0,
            );
            backend::wf2_add_chair_boundary_pos_bwd(&dx_pos, &mut self.pos_emb16.g, b, s_tgt, d);
            *dx_chair_accum = backend::rnn_vec_add(dx_chair_accum, &dx_pos);
        } else {
            let mut dm_bias5 = Buf::zeros(5);
            let _ = backend::wf3_orth_council_bwd(
                &ct.chair_qu,
                cards_vkq,
                cards_gate,
                &self.bias5.w,
                dmu_stages,
                dcards_vkq_accum,
                dcards_gate_accum,
                &mut dm_bias5,
                b,
                k,
                s_tgt,
                mute,
                use_orth,
                0.0,
            );
        }
    }
}

pub(crate) const D_COPY: usize = 24;
pub(crate) const COPY_AUX_LAMBDA: f32 = 0.14;

/// Pure Galois Phase-Invariant Byte-RGB Copy-Speller (`15,899` params at `D=128` -> Total `989,802 < 993,905`!):
/// Directly points from each Chair `(h_r, h_g, h_b)` sub-state to all individual Premise Seat bytes `0 .. K * L_sh - 1`
/// via `[k_cur(m, sub) + k_prev(m - 1)]` induction-continuation byte keys, mixing `P_final = (1 - g) P_vocab + g P_copy`!
pub(crate) struct ByteCopySpellerD {
    pub(crate) d_model: usize,
    pub(crate) w_k_cur: Param2D,  // [3 * 24, d_model] (Paper IV RC-Muon)
    pub(crate) w_k_prev: Param2D, // [24, d_model]     (Paper IV RC-Muon)
    pub(crate) w_q: Param2D,      // [24, d_model]     (Paper IV RC-Muon)
    pub(crate) scale_q_rgb: Param1D, // [3 * 24]
    pub(crate) bias_q_rgb: Param1D, // [3 * 24]
    pub(crate) w_gate_r: Param1D, // [d_model]
    pub(crate) w_gate_g: Param1D, // [d_model]
    pub(crate) w_gate_b: Param1D, // [d_model]
    pub(crate) b_gate_rgb: Param1D, // [3]
    pub(crate) seat_bias: Param1D, // [8]
}

pub(crate) struct CopyKeyTapeD {
    pub(crate) byte_keys: Buf,   // [B * K * L_sh, 24]
    pub(crate) valid_bytes: Buf, // [B * K * L_sh]
}

impl ByteCopySpellerD {
    pub(crate) fn new(d_model: usize, rng: &mut Rng) -> Self {
        let s_d = 1.0 / (d_model as f32).sqrt();
        Self {
            d_model,
            w_k_cur: Param2D::new(
                3 * D_COPY,
                d_model,
                normal_vec(rng, 3 * D_COPY * d_model, s_d),
            ),
            w_k_prev: Param2D::new(
                D_COPY,
                d_model,
                normal_vec(rng, D_COPY * d_model, s_d * 0.8),
            ),
            w_q: Param2D::new(D_COPY, d_model, normal_vec(rng, D_COPY * d_model, s_d)),
            scale_q_rgb: Param1D::from_vec(vec![1.0; 3 * D_COPY]),
            bias_q_rgb: Param1D::from_vec(vec![0.0; 3 * D_COPY]),
            w_gate_r: Param1D::from_vec(normal_vec(rng, d_model, s_d * 0.5)),
            w_gate_g: Param1D::from_vec(normal_vec(rng, d_model, s_d * 0.5)),
            w_gate_b: Param1D::from_vec(normal_vec(rng, d_model, s_d * 0.5)),
            b_gate_rgb: Param1D::from_vec(vec![-0.85, -0.60, -0.60]),
            seat_bias: Param1D::from_vec(vec![0.20, 0.35, 0.25, 0.15, 0.05, 0.0, 0.0, 0.0]),
        }
    }

    pub(crate) fn num_params(&self) -> usize {
        self.w_k_cur.len()
            + self.w_k_prev.len()
            + self.w_q.len()
            + self.scale_q_rgb.len()
            + self.bias_q_rgb.len()
            + self.w_gate_r.len()
            + self.w_gate_g.len()
            + self.w_gate_b.len()
            + self.b_gate_rgb.len()
            + self.seat_bias.len()
    }

    pub(crate) fn emit_byte_keys(
        &self,
        xp4: &Buf,
        d_prem_rgb: &Buf,
        n_prem: usize,
        s_sh: usize,
    ) -> CopyKeyTapeD {
        let rows_prem = n_prem * s_sh;
        let k_cur = backend::rnn_batched_linear_fwd(
            xp4,
            &self.w_k_cur.w,
            1,
            rows_prem,
            self.d_model,
            3 * D_COPY,
        );
        let k_prev = backend::rnn_batched_linear_fwd(
            xp4,
            &self.w_k_prev.w,
            1,
            rows_prem,
            self.d_model,
            D_COPY,
        );
        let (byte_keys, valid_bytes) =
            backend::wf3_pack_copy_keys_fwd(&k_cur, &k_prev, d_prem_rgb, n_prem, s_sh);
        CopyKeyTapeD {
            byte_keys,
            valid_bytes,
        }
    }

    pub(crate) fn backward_byte_keys(
        &mut self,
        xp4: &Buf,
        tp: &CopyKeyTapeD,
        dbyte_keys: &Buf,
        n_prem: usize,
        s_sh: usize,
    ) -> Buf {
        let rows_prem = n_prem * s_sh;
        let d = self.d_model;
        let (dk_cur, dk_prev) =
            backend::wf3_pack_copy_keys_bwd(&tp.byte_keys, dbyte_keys, n_prem, s_sh);
        let mut dx_p4 = Buf::uninit(rows_prem * d);
        backend::rnn_batched_linear_bwd(
            &dk_cur,
            xp4,
            &self.w_k_cur.w,
            Some(&mut dx_p4),
            &mut self.w_k_cur.g,
            1,
            rows_prem,
            d,
            3 * D_COPY,
            0.0,
        );
        backend::rnn_batched_linear_bwd(
            &dk_prev,
            xp4,
            &self.w_k_prev.w,
            Some(&mut dx_p4),
            &mut self.w_k_prev.g,
            1,
            rows_prem,
            d,
            D_COPY,
            1.0,
        );
        dx_p4
    }
}
