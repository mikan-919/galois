#[allow(unused_imports)]
use super::*;

pub(crate) const LN2: f64 = std::f64::consts::LN_2;
pub(crate) const LN2_F32: f32 = std::f32::consts::LN_2;
pub(crate) const AUX_LOSS_WEIGHT: f32 = 0.03;
pub(crate) const LIF_KAPPA: f32 = 1.5;
pub(crate) const MAX_S1_CHUNK: usize = 64;
pub(crate) const MAX_M1_PER_S2: usize = 32;
pub(crate) const MES_SWA_CHUNK: usize = 128;
pub(crate) const SWA_ONLY_WIN: usize = 256;
pub(crate) const MES_BANK_CAP: usize = 64;
pub(crate) const MDL_UNIF_CAP_BITS: f32 = 5.6;

pub(crate) fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

// =============================================================================
// 1. Exact 8-State RFC-3629 UTF-8 DFA (Boundary Constraint & Sampling Mask)
// =============================================================================
//
// Attribution: The 8-state RFC-3629 state assignment (`0`: boundary, `1..3`: remaining
// continuation bytes, `4..7`: `0xE0`/`0xED`/`0xF0`/`0xF4` second-byte guards) and
// autoregressive sampling logit mask (`< 0 -> -inf`) are adapted from `PixelOmni`
// (`pixel_omni/omni.py:_utf8_transitions`, Copyright (c) 2026 Summer110622 / SummerAIO
// Research, MIT License, https://github.com/Summer110622/PixelOmni). ICENet extends this
// automaton with (i) dynamic iso-information / MDL chunk-boundary router gating (`state == 0`),
// (ii) `step_stream` recovery on arbitrary non-UTF-8 raw binary streams, and (iii) 1-to-1
// alignment with 4-Slot Sub-Chunk Dechunking and 1-byte Trunk-skipping decode.

pub struct Utf8Dfa {
    pub(crate) table: [[i8; 256]; 8],
}

impl Utf8Dfa {
    pub const fn new() -> Self {
        let mut t = [[-1i8; 256]; 8];
        let mut b = 0usize;
        while b < 128 {
            t[0][b] = 0;
            b += 1;
        }
        b = 0xC2;
        while b < 0xE0 {
            t[0][b] = 1;
            b += 1;
        }
        b = 0xE0;
        while b < 0xF0 {
            t[0][b] = 2;
            b += 1;
        }
        b = 0xF0;
        while b < 0xF5 {
            t[0][b] = 3;
            b += 1;
        }
        let mut rem = 1usize;
        while rem <= 3 {
            let mut c = 0x80usize;
            while c < 0xC0 {
                t[rem][c] = (rem - 1) as i8;
                c += 1;
            }
            rem += 1;
        }
        // Reject overlong 3-byte (0xE0), UTF-16 surrogates (0xED), overlong 4-byte (0xF0), >U+10FFFF (0xF4)
        t[0][0xE0] = 4;
        b = 0xA0;
        while b < 0xC0 {
            t[4][b] = 1;
            b += 1;
        }
        t[0][0xED] = 5;
        b = 0x80;
        while b < 0xA0 {
            t[5][b] = 1;
            b += 1;
        }
        t[0][0xF0] = 6;
        b = 0x90;
        while b < 0xC0 {
            t[6][b] = 2;
            b += 1;
        }
        t[0][0xF4] = 7;
        b = 0x80;
        while b < 0x90 {
            t[7][b] = 2;
            b += 1;
        }
        Self { table: t }
    }

    #[inline]
    pub fn next_state(&self, state: u8, byte_val: u8) -> i8 {
        if state >= 8 {
            -1
        } else {
            self.table[state as usize][byte_val as usize]
        }
    }

    /// Advance DFA with recovery to state 0 on malformed external binary input (for arbitrary byte streams).
    #[inline]
    pub fn step_stream(&self, state: u8, byte_val: u8) -> u8 {
        let ns = self.next_state(state, byte_val);
        if ns >= 0 {
            ns as u8
        } else {
            let ns0 = self.next_state(0, byte_val);
            if ns0 >= 0 {
                ns0 as u8
            } else {
                0
            }
        }
    }
}

pub(crate) static UTF8_DFA: Utf8Dfa = Utf8Dfa::new();

// =============================================================================
// 2. Optimizers (NorMuon + AdamW) & Recoverable-Surprisal Compute-Toll MLP
// =============================================================================

pub(crate) struct Opt2D {
    pub(crate) m: Buf,
    pub(crate) v: Buf,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) use_normuon: bool,
}
impl Opt2D {
    pub(crate) fn new(rows: usize, cols: usize, use_normuon: bool) -> Self {
        Self {
            m: Buf::zeros(rows * cols),
            v: Buf::zeros(if use_normuon { rows } else { rows * cols }),
            rows,
            cols,
            use_normuon,
        }
    }
    pub(crate) fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        if self.use_normuon {
            backend::normuon_step(
                p,
                g,
                &mut self.m,
                &mut self.v,
                self.rows,
                self.cols,
                lr * 6.0,
                wd,
                s,
                eff,
            );
        } else {
            backend::adamw_step(
                p,
                g,
                &mut self.m,
                &mut self.v,
                lr,
                0.9,
                0.95,
                1e-8,
                wd,
                s,
                eff,
            );
        }
    }
}

pub(crate) struct Opt1D {
    pub(crate) m: Buf,
    pub(crate) v: Buf,
}
impl Opt1D {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            m: Buf::zeros(len),
            v: Buf::zeros(len),
        }
    }
    pub(crate) fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        backend::adamw_step(
            p,
            g,
            &mut self.m,
            &mut self.v,
            lr,
            0.9,
            0.95,
            1e-8,
            wd,
            s,
            eff,
        );
    }
}

#[derive(Clone)]
pub(crate) struct TollMlp {
    pub(crate) w1: [f32; 16 * 7],
    pub(crate) b1: [f32; 16],
    pub(crate) w2: [f32; 16],
    pub(crate) b2: f32,
    pub(crate) m_w1: [f32; 16 * 7],
    pub(crate) v_w1: [f32; 16 * 7],
    pub(crate) m_b1: [f32; 16],
    pub(crate) v_b1: [f32; 16],
    pub(crate) m_w2: [f32; 16],
    pub(crate) v_w2: [f32; 16],
    pub(crate) m_b2: f32,
    pub(crate) v_b2: f32,
}

impl TollMlp {
    pub(crate) fn new(rng: &mut Rng) -> Self {
        let mut w1 = [0.0f32; 16 * 7];
        for v in &mut w1 {
            *v = (rng.uniform_f32() - 0.5) * 0.4;
        }
        let mut w2 = [0.0f32; 16];
        for v in &mut w2 {
            *v = (rng.uniform_f32() - 0.5) * 0.3;
        }
        Self {
            w1,
            b1: [0.0; 16],
            w2,
            b2: -0.25,
            m_w1: [0.0; 16 * 7],
            v_w1: [0.0; 16 * 7],
            m_b1: [0.0; 16],
            v_b1: [0.0; 16],
            m_w2: [0.0; 16],
            v_w2: [0.0; 16],
            m_b2: 0.0,
            v_b2: 0.0,
        }
    }

    #[inline]
    pub(crate) fn num_params() -> usize {
        16 * 7 + 16 + 16 + 1
    }

    #[inline]
    pub(crate) fn eval(
        &self,
        proj4: &[f32],
        s_bits: f32,
        s_ema4: f32,
        staleness_norm: f32,
    ) -> ([f32; 7], [f32; 16], f32) {
        let feat = [
            proj4[0],
            proj4[1],
            proj4[2],
            proj4[3],
            s_bits * 0.125,
            s_ema4 * 0.125,
            staleness_norm,
        ];
        let mut h = [0.0f32; 16];
        let mut logit = self.b2;
        for j in 0..16 {
            let mut z = self.b1[j];
            let base = j * 7;
            for k in 0..7 {
                z += self.w1[base + k] * feat[k];
            }
            let a = z.tanh();
            h[j] = a;
            logit += self.w2[j] * a;
        }
        let u = 1.0 / (1.0 + (-logit).exp());
        (feat, h, u)
    }

    pub(crate) fn adam_step(
        &mut self,
        gw1: &[f32; 16 * 7],
        gb1: &[f32; 16],
        gw2: &[f32; 16],
        gb2: f32,
        inv_n: f32,
        step: usize,
    ) {
        let s_adam = (step + 1) as i32;
        let bc1 = 1.0 - 0.9f32.powi(s_adam);
        let bc2 = 1.0 - 0.98f32.powi(s_adam);
        let r_lr = 1.0e-2f32;
        for k in 0..(16 * 7) {
            let g = gw1[k] * inv_n;
            self.m_w1[k] = 0.9 * self.m_w1[k] + 0.1 * g;
            self.v_w1[k] = 0.98 * self.v_w1[k] + 0.02 * g * g;
            self.w1[k] -= r_lr * (self.m_w1[k] / bc1) / ((self.v_w1[k] / bc2).sqrt() + 1e-8);
        }
        for j in 0..16 {
            let g1 = gb1[j] * inv_n;
            self.m_b1[j] = 0.9 * self.m_b1[j] + 0.1 * g1;
            self.v_b1[j] = 0.98 * self.v_b1[j] + 0.02 * g1 * g1;
            self.b1[j] -= r_lr * (self.m_b1[j] / bc1) / ((self.v_b1[j] / bc2).sqrt() + 1e-8);

            let g2 = gw2[j] * inv_n;
            self.m_w2[j] = 0.9 * self.m_w2[j] + 0.1 * g2;
            self.v_w2[j] = 0.98 * self.v_w2[j] + 0.02 * g2 * g2;
            self.w2[j] -= r_lr * (self.m_w2[j] / bc1) / ((self.v_w2[j] / bc2).sqrt() + 1e-8);
        }
        let gb = gb2 * inv_n;
        self.m_b2 = 0.9 * self.m_b2 + 0.1 * gb;
        self.v_b2 = 0.98 * self.v_b2 + 0.02 * gb * gb;
        self.b2 -= r_lr * (self.m_b2 / bc1) / ((self.v_b2 / bc2).sqrt() + 1e-8);
    }
}

pub(crate) fn hash_byte_engram_flat(
    tokens: &[usize],
    batch: usize,
    seq_len: usize,
    n_slots: usize,
) -> Vec<i32> {
    let rows = batch * seq_len;
    let mask = (n_slots - 1) as u64;
    let mut idx4 = vec![0i32; 4 * rows];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            let r = base + t;
            let b0 = tokens[r] as u64;
            let b1 = if t >= 1 { tokens[r - 1] as u64 } else { 256 };
            let b2 = if t >= 2 { tokens[r - 2] as u64 } else { 257 };
            let b3 = if t >= 3 { tokens[r - 3] as u64 } else { 258 };
            let b4 = if t >= 4 { tokens[r - 4] as u64 } else { 259 };
            let b5 = if t >= 5 { tokens[r - 5] as u64 } else { 260 };

            let v2 = ((b1 & 0xFF) << 8) | (b0 & 0xFF);
            let v3 = (b2.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ b1.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ b0.wrapping_mul(0x94D0_49BB_1331_11EB))
            .wrapping_mul(0xD6E8_FEB8_6659_FD93);
            let v4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let v6 = (((b5 << 40) | (b4 << 32) | (b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
                .wrapping_mul(0x94D0_49BB_1331_11EB)
                ^ 0xA076_1D64_78BD_642F)
                .wrapping_mul(0xE703_7ED1_A0B4_28DB);

            idx4[r] = (v2 & mask) as i32;
            idx4[rows + r] = ((v3 >> 16) & mask) as i32;
            idx4[2 * rows + r] = ((v4 >> 16) & mask) as i32;
            idx4[3 * rows + r] = ((v6 >> 16) & mask) as i32;
        }
    }
    idx4
}

pub(crate) fn hash_span_2head(bytes: &[usize], n_slots: usize) -> (i32, i32) {
    let mask = (n_slots - 1) as u64;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in bytes.iter().take(16) {
        h1 ^= (b as u64) & 0xFF;
        h1 = h1.wrapping_mul(0x1000_0000_01b3);
        h2 ^= ((b as u64) & 0xFF).wrapping_add(0x9E37);
        h2 = h2.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h1 ^= (bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h2 ^= (bytes.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((h1 >> 16) & mask) as i32, ((h2 >> 16) & mask) as i32)
}

// =============================================================================
// 3. Local Byte Block (`Canon-4` + Optional `LocalSWA64 + KS` + `2d ReLU^2` + Engram)
// =============================================================================

pub(crate) struct LocalBlock {
    pub(crate) dim: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) swa_window: usize,
    pub(crate) eg_in: usize,
    pub(crate) no_ffn: bool,
    pub(crate) norm1: Buf,
    pub(crate) qkv_w: Buf,
    pub(crate) q_norm: Buf,
    pub(crate) k_norm: Buf,
    pub(crate) ks_w: Buf,
    pub(crate) gate_w: Buf,
    pub(crate) out_proj_w: Buf,
    pub(crate) canon_w: Buf,
    pub(crate) norm2: Buf,
    pub(crate) w1: Buf,
    pub(crate) w2: Buf,
    pub(crate) engram_proj: Buf,
    pub(crate) engram_gate: Buf,
}

impl LocalBlock {
    pub(crate) fn new(
        dim: usize,
        n_heads: usize,
        swa_window: usize,
        eg_in: usize,
        no_ffn: bool,
        rng: &mut Rng,
    ) -> Self {
        let hd = dim / n_heads;
        let use_swa = swa_window > 0;
        let mut canon_init = vec![0.0f32; 4 * dim];
        for d in 0..dim {
            canon_init[d] = 0.25;
            canon_init[dim + d] = 0.10;
        }
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let (w1, w2) = if no_ffn {
            (Buf::zeros(1), Buf::zeros(1))
        } else {
            (
                rng.normal_buf(2 * dim * dim, s),
                rng.normal_buf(dim * 2 * dim, s * 0.5),
            )
        };
        Self {
            dim,
            n_heads,
            head_dim: hd,
            swa_window,
            eg_in,
            no_ffn,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: if use_swa {
                rng.normal_buf(3 * dim * dim, s)
            } else {
                Buf::zeros(1)
            },
            q_norm: if use_swa {
                Buf::from_slice(&vec![1.0; hd])
            } else {
                Buf::zeros(1)
            },
            k_norm: if use_swa {
                Buf::from_slice(&vec![1.0; hd])
            } else {
                Buf::zeros(1)
            },
            ks_w: if use_swa {
                rng.normal_buf(n_heads * dim, 0.02)
            } else {
                Buf::zeros(1)
            },
            gate_w: if use_swa {
                rng.normal_buf(n_heads * dim, 0.02)
            } else {
                Buf::zeros(1)
            },
            out_proj_w: if use_swa {
                rng.normal_buf(dim * dim, s * 0.5)
            } else {
                Buf::zeros(1)
            },
            canon_w: Buf::from_slice(&canon_init),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1,
            w2,
            engram_proj: rng.normal_buf(dim * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5),
            engram_gate: Buf::from_slice(&vec![0.50; dim]),
        }
    }
    pub(crate) fn num_params(&self) -> usize {
        let swa_p = if self.swa_window > 0 {
            self.qkv_w.len()
                + self.q_norm.len()
                + self.k_norm.len()
                + self.ks_w.len()
                + self.gate_w.len()
                + self.out_proj_w.len()
        } else {
            0
        };
        let ffn_p = if self.no_ffn {
            0
        } else {
            self.w1.len() + self.w2.len()
        };
        self.norm1.len()
            + swa_p
            + self.canon_w.len()
            + self.norm2.len()
            + ffn_p
            + self.engram_proj.len()
            + self.engram_gate.len()
    }
}

pub(crate) struct LocalGrads {
    pub(crate) norm1: Buf,
    pub(crate) qkv_w: Buf,
    pub(crate) q_norm: Buf,
    pub(crate) k_norm: Buf,
    pub(crate) ks_w: Buf,
    pub(crate) gate_w: Buf,
    pub(crate) out_proj_w: Buf,
    pub(crate) canon_w: Buf,
    pub(crate) norm2: Buf,
    pub(crate) w1: Buf,
    pub(crate) w2: Buf,
    pub(crate) engram_proj: Buf,
    pub(crate) engram_gate: Buf,
}
impl LocalGrads {
    pub(crate) fn new(b: &LocalBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()),
            k_norm: Buf::zeros(b.k_norm.len()),
            ks_w: Buf::zeros(b.ks_w.len()),
            gate_w: Buf::zeros(b.gate_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            canon_w: Buf::zeros(b.canon_w.len()),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
            engram_proj: Buf::zeros(b.engram_proj.len()),
            engram_gate: Buf::zeros(b.engram_gate.len()),
        }
    }
    pub(crate) fn zero_fill(&mut self) {
        self.norm1.zero_fill();
        self.qkv_w.zero_fill();
        self.q_norm.zero_fill();
        self.k_norm.zero_fill();
        self.ks_w.zero_fill();
        self.gate_w.zero_fill();
        self.out_proj_w.zero_fill();
        self.canon_w.zero_fill();
        self.norm2.zero_fill();
        self.w1.zero_fill();
        self.w2.zero_fill();
        self.engram_proj.zero_fill();
        self.engram_gate.zero_fill();
    }
}

pub(crate) struct LocalOpt {
    pub(crate) norm1: Opt1D,
    pub(crate) qkv_w: Opt2D,
    pub(crate) q_norm: Opt1D,
    pub(crate) k_norm: Opt1D,
    pub(crate) ks_w: Opt2D,
    pub(crate) gate_w: Opt2D,
    pub(crate) out_proj_w: Opt2D,
    pub(crate) canon_w: Opt1D,
    pub(crate) norm2: Opt1D,
    pub(crate) w1: Opt2D,
    pub(crate) w2: Opt2D,
    pub(crate) engram_proj: Opt2D,
    pub(crate) engram_gate: Opt1D,
}
impl LocalOpt {
    pub(crate) fn new(b: &LocalBlock, use_nm: bool) -> Self {
        let d = b.dim;
        let use_swa = b.swa_window > 0;
        Self {
            norm1: Opt1D::new(d),
            qkv_w: if use_swa {
                Opt2D::new(3 * d, d, false)
            } else {
                Opt2D::new(1, 1, false)
            },
            q_norm: Opt1D::new(if use_swa { b.head_dim } else { 1 }),
            k_norm: Opt1D::new(if use_swa { b.head_dim } else { 1 }),
            ks_w: if use_swa {
                Opt2D::new(b.n_heads, d, false)
            } else {
                Opt2D::new(1, 1, false)
            },
            gate_w: if use_swa {
                Opt2D::new(b.n_heads, d, false)
            } else {
                Opt2D::new(1, 1, false)
            },
            out_proj_w: if use_swa {
                Opt2D::new(d, d, false)
            } else {
                Opt2D::new(1, 1, false)
            },
            canon_w: Opt1D::new(4 * d),
            norm2: Opt1D::new(d),
            w1: if b.no_ffn {
                Opt2D::new(1, 1, false)
            } else {
                Opt2D::new(2 * d, d, use_nm)
            },
            w2: if b.no_ffn {
                Opt2D::new(1, 1, false)
            } else {
                Opt2D::new(d, 2 * d, use_nm)
            },
            engram_proj: Opt2D::new(d, b.eg_in, use_nm),
            engram_gate: Opt1D::new(d),
        }
    }
    pub(crate) fn step(
        &mut self,
        b: &mut LocalBlock,
        g: &LocalGrads,
        lr: f32,
        wd: f32,
        s: usize,
        eff: f32,
        skip_nm: bool,
    ) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        if b.swa_window > 0 {
            let swa_lr = lr * 2.0;
            self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, swa_lr, wd, s, eff);
            self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
            self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
            self.ks_w.step(&mut b.ks_w, &g.ks_w, swa_lr, wd, s, eff);
            self.gate_w
                .step(&mut b.gate_w, &g.gate_w, swa_lr, wd, s, eff);
            self.out_proj_w
                .step(&mut b.out_proj_w, &g.out_proj_w, swa_lr, wd, s, eff);
        }
        self.canon_w
            .step(&mut b.canon_w, &g.canon_w, lr, 0.0, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        if !b.no_ffn {
            if !(skip_nm && self.w1.use_normuon) {
                self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
            }
            if !(skip_nm && self.w2.use_normuon) {
                self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
            }
        }
        if !(skip_nm && self.engram_proj.use_normuon) {
            self.engram_proj
                .step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff);
        }
        self.engram_gate
            .step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
    }
}

#[allow(dead_code)]
pub(crate) struct LocalSwaSubTape {
    pub(crate) q_raw: Buf,
    pub(crate) k_raw: Buf,
    pub(crate) v: Buf,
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
}

pub(crate) struct LocalTape {
    pub(crate) x_in: Buf,
    pub(crate) h1: Buf,
    pub(crate) swa: Option<LocalSwaSubTape>,
    pub(crate) x1: Buf,
    pub(crate) h2: Buf,
    pub(crate) ffn_u: Buf,
    pub(crate) ffn_a: Option<Buf>,
    pub(crate) ffn_bf16: bool,
    pub(crate) e_proj: Buf,
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
}
