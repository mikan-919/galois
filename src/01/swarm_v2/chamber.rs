#[allow(unused_imports)]
use super::*;

pub(crate) const D_MODEL: usize = 256;
pub(crate) const N_HEADS: usize = 32;
pub(crate) const D_HEAD: usize = 8;
pub(crate) const D_FFN: usize = 448; // 14 * 32 Tensor Core aligned -> 2.99M total shared parameters (< 3.09M Hier-Swarm v3!)
pub(crate) const D_BOARD: usize = 64;
pub(crate) const N_CARDS: usize = 8;
pub(crate) const D_SPELL_MID: usize = 192;
pub(crate) const D_SPELL_TOP: usize = 256;

pub(crate) fn vdc_base2(mut n: usize) -> f32 {
    let mut v = 0.0f32;
    let mut denom = 2.0f32;
    while n > 0 {
        if (n & 1) != 0 {
            v += 1.0f32 / denom;
        }
        n >>= 1;
        denom *= 2.0f32;
    }
    v
}

/// Prefix-invariant bounded recency features `[K, 4]` in `[0, 1]^4` (`depends ONLY on j, NEVER on K`!):
///   - `f0(j) = 1_{j == 0}` (immediate contiguous prefix shard `-64..0B`)
///   - `f1(j) = 1 / (1 + j)`
///   - `f2(j) = exp(-0.25 * j)` (~256B decay scale)
///   - `f3(j) = exp(-0.06 * j)` (~1024B-2048B decay scale)
pub(crate) fn build_recency_feats_dev(k: usize) -> Buf {
    let mut v = vec![0.0f32; k * 4];
    for j in 0..k {
        let jf = j as f32;
        v[j * 4 + 0] = if j == 0 { 1.0 } else { 0.0 };
        v[j * 4 + 1] = 1.0 / (1.0 + jf);
        v[j * 4 + 2] = (-0.25 * jf).exp();
        v[j * 4 + 3] = (-0.06 * jf).exp();
    }
    Buf::from_slice(&v)
}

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

pub(crate) fn init_recurrent_r_gru_shared(rng: &mut Rng, gain: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; 3 * 64 * N_HEADS];
    for gate in 0..3 {
        let g_scale = if gate == 2 { gain } else { gain * 0.85 };
        for hd in 0..N_HEADS {
            let mut mat = [[0.0f32; D_HEAD]; D_HEAD];
            let raw = normal_vec(rng, 64, 1.0);
            for r in 0..D_HEAD {
                for c in 0..D_HEAD {
                    mat[r][c] = raw[r * D_HEAD + c];
                }
                for prev in 0..r {
                    let mut dot = 0.0f32;
                    for c in 0..D_HEAD {
                        dot += mat[r][c] * mat[prev][c];
                    }
                    for c in 0..D_HEAD {
                        mat[r][c] -= dot * mat[prev][c];
                    }
                }
                let mut norm2 = 0.0f32;
                for c in 0..D_HEAD {
                    norm2 += mat[r][c] * mat[r][c];
                }
                let inv = if norm2 > 1e-8 {
                    g_scale / norm2.sqrt()
                } else {
                    g_scale
                };
                for c in 0..D_HEAD {
                    mat[r][c] *= inv;
                }
            }
            for r in 0..D_HEAD {
                for c in 0..D_HEAD {
                    out[gate * 2048 + (r * D_HEAD + c) * N_HEADS + hd] = mat[r][c];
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

pub(crate) struct GruSwigluLayer {
    pub(crate) ln1: Param1D,
    pub(crate) w_x: Param2D,   // [3*D, D]
    pub(crate) r_gru: Param1D, // [3, 8, 8, 32]
    pub(crate) b_gru: Param1D, // [3, D]
    pub(crate) w_o: Param2D,   // [D, D]

    pub(crate) ln2: Param1D,
    pub(crate) w_up: Param2D,   // [2*D_FFN, D]
    pub(crate) w_down: Param2D, // [D, D_FFN]
}

pub(crate) struct LayerScanTape {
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

impl GruSwigluLayer {
    pub(crate) fn new(n_layers: usize, d_ffn: usize, rng: &mut Rng) -> Self {
        let res_scale = 1.0 / ((2 * n_layers) as f32).sqrt();
        let s_d = 1.0 / (D_MODEL as f32).sqrt();
        let s_ffn = 1.0 / (d_ffn as f32).sqrt();

        let mut b_gru_init = vec![0.0f32; 3 * D_MODEL];
        for d in 0..D_MODEL {
            let frac = (d as f32) / (D_MODEL as f32);
            // Multi-timescale recurrent retention spanning ~1 byte to ~180+ bytes
            b_gru_init[0 * D_MODEL + d] = 1.35 - 3.60 * frac;
            b_gru_init[1 * D_MODEL + d] = 0.50;
        }

        Self {
            ln1: Param1D::from_vec(vec![1.0; D_MODEL]),
            w_x: Param2D::new(
                3 * D_MODEL,
                D_MODEL,
                normal_vec(rng, 3 * D_MODEL * D_MODEL, s_d),
            ),
            r_gru: Param1D::from_vec(init_recurrent_r_gru_shared(rng, 0.88)),
            b_gru: Param1D::from_vec(b_gru_init),
            w_o: Param2D::new(
                D_MODEL,
                D_MODEL,
                normal_vec(rng, D_MODEL * D_MODEL, s_d * res_scale),
            ),
            ln2: Param1D::from_vec(vec![1.0; D_MODEL]),
            w_up: Param2D::new(
                2 * d_ffn,
                D_MODEL,
                normal_vec(rng, 2 * d_ffn * D_MODEL, s_d),
            ),
            w_down: Param2D::new(
                D_MODEL,
                d_ffn,
                normal_vec(rng, D_MODEL * d_ffn, s_ffn * res_scale),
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
        d_ffn: usize,
    ) -> (Buf, LayerScanTape) {
        let rows = n_seq * t;
        let (x_norm1, rstd1) =
            backend::rnn_batched_rmsnorm_fwd(&x, &self.ln1.w, 1, rows, D_MODEL, 1e-5);
        let wx =
            backend::rnn_batched_linear_fwd(&x_norm1, &self.w_x.w, 1, rows, D_MODEL, 3 * D_MODEL);
        let gru_tape = backend::extrap_gru_scan_fwd(
            &wx,
            &self.r_gru.w,
            &self.b_gru.w,
            dbgru_zero,
            n_seq,
            1,
            t,
            0.0,
        );
        let aproj = backend::rnn_batched_linear_fwd(
            &gru_tape.h_out,
            &self.w_o.w,
            1,
            rows,
            D_MODEL,
            D_MODEL,
        );
        let x_mid = backend::rnn_vec_add(&x, &aproj);

        let (x_norm2, rstd2) =
            backend::rnn_batched_rmsnorm_fwd(&x_mid, &self.ln2.w, 1, rows, D_MODEL, 1e-5);
        let ffn_gu =
            backend::rnn_batched_linear_fwd(&x_norm2, &self.w_up.w, 1, rows, D_MODEL, 2 * d_ffn);
        let ffn_act = backend::rnn_swiglu_fwd(&ffn_gu, rows, d_ffn);
        let ffn_out =
            backend::rnn_batched_linear_fwd(&ffn_act, &self.w_down.w, 1, rows, d_ffn, D_MODEL);
        let x_next = backend::rnn_vec_add(&x_mid, &ffn_out);

        (
            x_next,
            LayerScanTape {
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
        tp: &LayerScanTape,
        n_seq: usize,
        t: usize,
        d_ffn: usize,
        accum_weights: bool,
    ) -> Buf {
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
                D_MODEL,
                0.0,
            );
            let dffn_gu = backend::rnn_swiglu_bwd(&tp.ffn_gu, &dffn_act, rows, d_ffn);
            let mut dx_norm2 = Buf::uninit(rows * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dffn_gu,
                &tp.x_norm2,
                &self.w_up.w,
                Some(&mut dx_norm2),
                &mut self.w_up.g,
                1,
                rows,
                D_MODEL,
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
                D_MODEL,
                1.0,
            );

            let mut dh_out = Buf::uninit(rows * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dx,
                &tp.gru_tape.h_out,
                &self.w_o.w,
                Some(&mut dh_out),
                &mut self.w_o.g,
                1,
                rows,
                D_MODEL,
                D_MODEL,
                0.0,
            );
            let dwx = backend::extrap_gru_scan_bwd_fast(
                &self.r_gru.w,
                &tp.gru_tape,
                &dh_out,
                Some((&mut self.r_gru.g, &mut self.b_gru.g)),
                n_seq,
                t,
            );
            let mut dx_norm1 = Buf::uninit(rows * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dwx,
                &tp.x_norm1,
                &self.w_x.w,
                Some(&mut dx_norm1),
                &mut self.w_x.g,
                1,
                rows,
                D_MODEL,
                3 * D_MODEL,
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
                D_MODEL,
                1.0,
            );
            dx
        } else {
            // Input-dx ONLY backward (used on Detached-Chair Shuf branch so Chair weights receive ZERO repulsive gradient!)
            let mut dm_down = Buf::zeros(self.w_down.len());
            let mut dm_up = Buf::zeros(self.w_up.len());
            let mut dm_ln2 = Buf::zeros(D_MODEL);
            let mut dm_wo = Buf::zeros(self.w_o.len());
            let mut dm_wx = Buf::zeros(self.w_x.len());
            let mut dm_ln1 = Buf::zeros(D_MODEL);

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
                D_MODEL,
                0.0,
            );
            let dffn_gu = backend::rnn_swiglu_bwd(&tp.ffn_gu, &dffn_act, rows, d_ffn);
            let mut dx_norm2 = Buf::uninit(rows * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dffn_gu,
                &tp.x_norm2,
                &self.w_up.w,
                Some(&mut dx_norm2),
                &mut dm_up,
                1,
                rows,
                D_MODEL,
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
                D_MODEL,
                1.0,
            );

            let mut dh_out = Buf::uninit(rows * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dx,
                &tp.gru_tape.h_out,
                &self.w_o.w,
                Some(&mut dh_out),
                &mut dm_wo,
                1,
                rows,
                D_MODEL,
                D_MODEL,
                0.0,
            );
            let dwx = backend::extrap_gru_scan_bwd_fast(
                &self.r_gru.w,
                &tp.gru_tape,
                &dh_out,
                None,
                n_seq,
                t,
            );
            let mut dx_norm1 = Buf::uninit(rows * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dwx,
                &tp.x_norm1,
                &self.w_x.w,
                Some(&mut dx_norm1),
                &mut dm_wx,
                1,
                rows,
                D_MODEL,
                3 * D_MODEL,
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
                D_MODEL,
                1.0,
            );
            dx
        }
    }
}

pub(crate) struct EpistemicCouncilChamber {
    pub(crate) d_spell: usize,
    // Premise 8-Card Emitter
    pub(crate) slot_emb: Param1D, // [8, D]
    pub(crate) w_rec: Param1D,    // [D, 4]
    pub(crate) ln_card: Param1D,  // [D]
    pub(crate) w_vkq: Param1D,    // [192, D] -> (v[64], k[64], qhop[64])
    pub(crate) w_gate: Param1D,   // [3, D]   -> (g1, g2, g3)

    // Chair Agenda Proposer
    pub(crate) pos_emb16: Param1D, // [16, D]
    pub(crate) ln_chair: Param1D,  // [D]
    pub(crate) w_qu: Param1D,      // [65, D] -> (q_init[64], u0_logit[1])
    pub(crate) bias4: Param1D,     // [4]     -> (b_u0, b_alpha, b_beta, b_eta)

    // Zero-Anchored Bilinear SwiGLU Spelling Fusion
    pub(crate) w_ctx: Param2D, // [d_spell, D]
    pub(crate) b_ctx: Param1D, // [d_spell]
    pub(crate) w_ev: Param1D,  // [d_spell, 64]
    pub(crate) w_out: Param2D, // [D, d_spell]
    pub(crate) gamma: Param1D, // [D]
}

pub(crate) struct CardBankTape {
    pub(crate) cfeat: Buf,
    pub(crate) cnorm: Buf,
    pub(crate) crstd: Buf,
    pub(crate) cards_vkq: Buf,
    pub(crate) cards_gate: Buf,
}

pub(crate) struct CouncilExecTape {
    pub(crate) x_pos: Buf,
    pub(crate) x_chair_norm: Buf,
    pub(crate) rstd_chair: Buf,
    pub(crate) chair_qu: Buf,
    pub(crate) ctx_proj: Buf,
    pub(crate) mu_stages: Buf,
    pub(crate) u_stages: Buf,
    pub(crate) act_stages: Buf,
}

pub(crate) struct SpellStageTape {
    pub(crate) stage_j: usize,
    pub(crate) mu_sel: Buf,
    pub(crate) ev_proj: Buf,
    pub(crate) z_spell: Buf,
    pub(crate) out_proj: Buf,
}

impl EpistemicCouncilChamber {
    pub(crate) fn new(d_spell: usize, gamma_init: f32, rng: &mut Rng) -> Self {
        let s_d = 1.0 / (D_MODEL as f32).sqrt();
        let s_b = 1.0 / (D_BOARD as f32).sqrt();
        let s_sp = 1.0 / (d_spell as f32).sqrt();

        Self {
            d_spell,
            slot_emb: Param1D::from_vec(normal_vec(rng, N_CARDS * D_MODEL, 0.03)),
            w_rec: Param1D::from_vec(normal_vec(rng, D_MODEL * 4, 0.08)),
            ln_card: Param1D::from_vec(vec![1.0; D_MODEL]),
            w_vkq: Param1D::from_vec(normal_vec(rng, 192 * D_MODEL, s_d)),
            w_gate: Param1D::from_vec(normal_vec(rng, 3 * D_MODEL, s_d * 0.5)),

            pos_emb16: Param1D::from_vec(normal_vec(rng, 16 * D_MODEL, 0.03)),
            ln_chair: Param1D::from_vec(vec![1.0; D_MODEL]),
            w_qu: Param1D::from_vec(normal_vec(rng, 65 * D_MODEL, s_d)),
            // Quorum-capped Double-Key biases: silent alpha = 0.55 * sigma(-1.35)^2 ~ 0.023 (97.7% pass-through!)
            bias4: Param1D::from_vec(vec![0.75, -1.35, -1.35, -0.40]),

            w_ctx: Param2D::new(d_spell, D_MODEL, normal_vec(rng, d_spell * D_MODEL, s_d)),
            b_ctx: Param1D::from_vec(vec![1.0; d_spell]),
            w_ev: Param1D::from_vec(normal_vec(rng, d_spell * D_BOARD, s_b)),
            w_out: Param2D::new(
                D_MODEL,
                d_spell,
                normal_vec(rng, D_MODEL * d_spell, s_sp * 0.65),
            ),
            gamma: Param1D::from_vec(vec![gamma_init; D_MODEL]),
        }
    }

    pub(crate) fn num_params(&self) -> usize {
        self.slot_emb.len()
            + self.w_rec.len()
            + self.ln_card.len()
            + self.w_vkq.len()
            + self.w_gate.len()
            + self.pos_emb16.len()
            + self.ln_chair.len()
            + self.w_qu.len()
            + self.bias4.len()
            + self.w_ctx.len()
            + self.b_ctx.len()
            + self.w_ev.len()
            + self.w_out.len()
            + self.gamma.len()
    }

    pub(crate) fn emit_cards(
        &self,
        x_top: &Buf,
        x_mid: &Buf,
        rec_feats: &Buf,
        b: usize,
        k: usize,
        l_sh: usize,
    ) -> CardBankTape {
        let n_cards = b * k * N_CARDS;
        let rec_emb = backend::rnn_batched_linear_fwd(rec_feats, &self.w_rec.w, 1, k, 4, D_MODEL);
        let cfeat = backend::wf2_extract_card_feats_fwd(
            x_top,
            x_mid,
            &self.slot_emb.w,
            &rec_emb,
            b,
            k,
            l_sh,
            D_MODEL,
        );
        let (cnorm, crstd) =
            backend::rnn_batched_rmsnorm_fwd(&cfeat, &self.ln_card.w, 1, n_cards, D_MODEL, 1e-5);
        let raw_vkq =
            backend::rnn_batched_linear_fwd(&cnorm, &self.w_vkq.w, 1, n_cards, D_MODEL, 192);
        let cards_vkq = backend::wf2_tanh_fwd(&raw_vkq);
        let cards_gate =
            backend::rnn_batched_linear_fwd(&cnorm, &self.w_gate.w, 1, n_cards, D_MODEL, 3);
        CardBankTape {
            cfeat,
            cnorm,
            crstd,
            cards_vkq,
            cards_gate,
        }
    }

    pub(crate) fn backward_cards(
        &mut self,
        tp: &CardBankTape,
        rec_feats: &Buf,
        dcards_vkq: &Buf,
        dcards_gate: &Buf,
        b: usize,
        k: usize,
        l_sh: usize,
    ) -> (Buf, Buf) {
        let n_cards = b * k * N_CARDS;
        let draw_vkq = backend::wf2_tanh_bwd(&tp.cards_vkq, dcards_vkq);
        let mut dcnorm = Buf::uninit(n_cards * D_MODEL);
        backend::rnn_batched_linear_bwd(
            &draw_vkq,
            &tp.cnorm,
            &self.w_vkq.w,
            Some(&mut dcnorm),
            &mut self.w_vkq.g,
            1,
            n_cards,
            D_MODEL,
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
            D_MODEL,
            3,
            1.0,
        );

        let mut dcfeat = Buf::uninit(n_cards * D_MODEL);
        backend::rnn_batched_rmsnorm_bwd(
            &dcnorm,
            &tp.cfeat,
            &self.ln_card.w,
            &tp.crstd,
            &mut dcfeat,
            &mut self.ln_card.g,
            1,
            n_cards,
            D_MODEL,
            0.0,
        );
        let (dx_top, dx_mid, drec_emb) =
            backend::wf2_extract_card_feats_bwd(&dcfeat, &mut self.slot_emb.g, b, k, l_sh, D_MODEL);
        backend::rnn_batched_linear_bwd(
            &drec_emb,
            rec_feats,
            &self.w_rec.w,
            None,
            &mut self.w_rec.g,
            1,
            k,
            4,
            D_MODEL,
            0.0,
        );
        (dx_top, dx_mid)
    }

    pub(crate) fn convene_council(
        &self,
        x_chair: &Buf,
        cards_vkq: &Buf,
        cards_gate: &Buf,
        b: usize,
        k: usize,
        t: usize,
        mute: bool,
    ) -> CouncilExecTape {
        self.convene_council_ex(x_chair, cards_vkq, cards_gate, b, k, t, mute, None)
    }

    pub(crate) fn convene_council_ex(
        &self,
        x_chair: &Buf,
        cards_vkq: &Buf,
        cards_gate: &Buf,
        b: usize,
        k: usize,
        t: usize,
        mute: bool,
        orth_logit_opt: Option<f32>,
    ) -> CouncilExecTape {
        let rows = b * t;
        let x_pos =
            backend::wf2_add_chair_boundary_pos_fwd(x_chair, &self.pos_emb16.w, b, t, D_MODEL);
        let (x_chair_norm, rstd_chair) =
            backend::rnn_batched_rmsnorm_fwd(&x_pos, &self.ln_chair.w, 1, rows, D_MODEL, 1e-5);
        let chair_qu =
            backend::rnn_batched_linear_fwd(&x_chair_norm, &self.w_qu.w, 1, rows, D_MODEL, 65);
        let ctx_proj = backend::rnn_batched_linear_fwd(
            &x_chair_norm,
            &self.w_ctx.w,
            1,
            rows,
            D_MODEL,
            self.d_spell,
        );
        let (mu_stages, u_stages, act_stages) = if let Some(ol) = orth_logit_opt {
            let mut b4 = self.bias4.w.to_vec();
            b4.push(ol);
            let bias5 = Buf::from_slice(&b4);
            backend::wf3_orth_council_fwd(
                &chair_qu, cards_vkq, cards_gate, &bias5, b, k, t, mute, true,
            )
        } else {
            backend::wf2_epistemic_council_fwd(
                &chair_qu,
                cards_vkq,
                cards_gate,
                &self.bias4.w,
                b,
                k,
                t,
                mute,
            )
        };
        CouncilExecTape {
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

    pub(crate) fn spell_stage_fwd(
        &self,
        x_base: &Buf,
        ct: &CouncilExecTape,
        b: usize,
        k: usize,
        t: usize,
        stage_j: usize,
        early_exit_tau: f32,
    ) -> (Buf, SpellStageTape, f64) {
        let rows = b * t;
        let (mu_sel, avg_spk) = backend::wf2_gather_stage_mu_fwd(
            &ct.mu_stages,
            &ct.u_stages,
            b,
            k,
            t,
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
        let out_proj = backend::rnn_batched_linear_fwd(
            &z_spell,
            &self.w_out.w,
            1,
            rows,
            self.d_spell,
            D_MODEL,
        );
        let y_out = backend::extrap_scale_add_fwd(x_base, &out_proj, &self.gamma.w, rows, D_MODEL);
        (
            y_out,
            SpellStageTape {
                stage_j,
                mu_sel,
                ev_proj,
                z_spell,
                out_proj,
            },
            avg_spk,
        )
    }

    pub(crate) fn spell_stage_bwd(
        &mut self,
        dy_out: &Buf,
        ct: &CouncilExecTape,
        st: &SpellStageTape,
        dctx_accum: &mut Buf,
        dmu_stages_accum: &mut Buf,
        b: usize,
        k: usize,
        t: usize,
        accum_weights: bool,
    ) {
        let rows = b * t;
        if accum_weights {
            let dout_proj = backend::extrap_scale_bwd(
                dy_out,
                &st.out_proj,
                &self.gamma.w,
                &mut self.gamma.g,
                rows,
                D_MODEL,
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
                D_MODEL,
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
            backend::wf2_scatter_stage_mu_bwd(&dmu_sel, dmu_stages_accum, b, k, t, st.stage_j, 1.0);
        } else {
            let mut dm_gam = Buf::zeros(D_MODEL);
            let mut dm_wout = Buf::zeros(self.w_out.len());
            let mut dm_bctx = Buf::zeros(self.d_spell);
            let mut dm_wev = Buf::zeros(self.w_ev.len());

            let dout_proj = backend::extrap_scale_bwd(
                dy_out,
                &st.out_proj,
                &self.gamma.w,
                &mut dm_gam,
                rows,
                D_MODEL,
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
                D_MODEL,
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
            backend::wf2_scatter_stage_mu_bwd(&dmu_sel, dmu_stages_accum, b, k, t, st.stage_j, 1.0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_council(
        &mut self,
        x_chair: &Buf,
        ct: &CouncilExecTape,
        cards_vkq: &Buf,
        cards_gate: &Buf,
        dctx_accum: &Buf,
        dmu_stages: &Buf,
        dx_chair_accum: &mut Buf,
        dcards_vkq_accum: &mut Buf,
        dcards_gate_accum: &mut Buf,
        b: usize,
        k: usize,
        t: usize,
        mute: bool,
        speak_fee_per_bt: f32,
        accum_chair_weights: bool,
    ) {
        self.backward_council_ex(
            x_chair,
            ct,
            cards_vkq,
            cards_gate,
            dctx_accum,
            dmu_stages,
            dx_chair_accum,
            dcards_vkq_accum,
            dcards_gate_accum,
            b,
            k,
            t,
            mute,
            speak_fee_per_bt,
            accum_chair_weights,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn backward_council_ex(
        &mut self,
        _x_chair: &Buf,
        ct: &CouncilExecTape,
        cards_vkq: &Buf,
        cards_gate: &Buf,
        dctx_accum: &Buf,
        dmu_stages: &Buf,
        dx_chair_accum: &mut Buf,
        dcards_vkq_accum: &mut Buf,
        dcards_gate_accum: &mut Buf,
        b: usize,
        k: usize,
        t: usize,
        mute: bool,
        speak_fee_per_bt: f32,
        accum_chair_weights: bool,
        orth_opt: Option<(f32, &mut f32)>,
    ) {
        let rows = b * t;
        if accum_chair_weights {
            let dchair_qu = if let Some((ol, dol_acc)) = orth_opt {
                let mut b4 = self.bias4.w.to_vec();
                b4.push(ol);
                let bias5 = Buf::from_slice(&b4);
                let mut db5 = Buf::zeros(5);
                let dq = backend::wf3_orth_council_bwd(
                    &ct.chair_qu,
                    cards_vkq,
                    cards_gate,
                    &bias5,
                    dmu_stages,
                    dcards_vkq_accum,
                    dcards_gate_accum,
                    &mut db5,
                    b,
                    k,
                    t,
                    mute,
                    true,
                    speak_fee_per_bt,
                );
                let db5_v = db5.to_vec();
                let mut cur_b4g = self.bias4.g.to_vec();
                for idx in 0..4 {
                    cur_b4g[idx] += db5_v[idx];
                }
                self.bias4.g = Buf::from_slice(&cur_b4g);
                *dol_acc += db5_v[4];
                dq
            } else {
                backend::wf2_epistemic_council_bwd(
                    &ct.chair_qu,
                    cards_vkq,
                    cards_gate,
                    &self.bias4.w,
                    dmu_stages,
                    dcards_vkq_accum,
                    dcards_gate_accum,
                    &mut self.bias4.g,
                    b,
                    k,
                    t,
                    mute,
                    speak_fee_per_bt,
                )
            };
            let mut dx_chair_norm = Buf::uninit(rows * D_MODEL);
            backend::rnn_batched_linear_bwd(
                &dchair_qu,
                &ct.x_chair_norm,
                &self.w_qu.w,
                Some(&mut dx_chair_norm),
                &mut self.w_qu.g,
                1,
                rows,
                D_MODEL,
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
                D_MODEL,
                self.d_spell,
                1.0,
            );
            let mut dx_pos = Buf::uninit(rows * D_MODEL);
            backend::rnn_batched_rmsnorm_bwd(
                &dx_chair_norm,
                &ct.x_pos,
                &self.ln_chair.w,
                &ct.rstd_chair,
                &mut dx_pos,
                &mut self.ln_chair.g,
                1,
                rows,
                D_MODEL,
                0.0,
            );
            backend::wf2_add_chair_boundary_pos_bwd(&dx_pos, &mut self.pos_emb16.g, b, t, D_MODEL);
            let sum_dx = backend::rnn_vec_add(dx_chair_accum, &dx_pos);
            *dx_chair_accum = sum_dx;
        } else if let Some((ol, _)) = orth_opt {
            let mut b4 = self.bias4.w.to_vec();
            b4.push(ol);
            let bias5 = Buf::from_slice(&b4);
            let mut dm_bias5 = Buf::zeros(5);
            let _ = backend::wf3_orth_council_bwd(
                &ct.chair_qu,
                cards_vkq,
                cards_gate,
                &bias5,
                dmu_stages,
                dcards_vkq_accum,
                dcards_gate_accum,
                &mut dm_bias5,
                b,
                k,
                t,
                mute,
                true,
                0.0,
            );
        } else {
            let mut dm_bias4 = Buf::zeros(4);
            let _ = backend::wf2_epistemic_council_bwd(
                &ct.chair_qu,
                cards_vkq,
                cards_gate,
                &self.bias4.w,
                dmu_stages,
                dcards_vkq_accum,
                dcards_gate_accum,
                &mut dm_bias4,
                b,
                k,
                t,
                mute,
                0.0,
            );
        }
    }
}
