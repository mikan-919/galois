#[allow(unused_imports)]
use super::*;

// =============================================================================
// 3. N-Gram & Span Hashers + Optimizers (`NorMuon` + `AdamW` + `TollMlp`)
// =============================================================================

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
            let [h0, h1, h2, h3] = hash_byte_engram_step(
                tokens[r],
                if t >= 1 { Some(tokens[r - 1]) } else { None },
                if t >= 2 { Some(tokens[r - 2]) } else { None },
                if t >= 3 { Some(tokens[r - 3]) } else { None },
                if t >= 4 { Some(tokens[r - 4]) } else { None },
                if t >= 5 { Some(tokens[r - 5]) } else { None },
                mask,
            );
            idx4[r] = h0;
            idx4[rows + r] = h1;
            idx4[2 * rows + r] = h2;
            idx4[3 * rows + r] = h3;
        }
    }
    idx4
}

#[inline]
pub(crate) fn hash_byte_engram_step(
    t0: usize,
    t1: Option<usize>,
    t2: Option<usize>,
    t3: Option<usize>,
    t4: Option<usize>,
    t5: Option<usize>,
    mask: u64,
) -> [i32; 4] {
    let b0 = t0 as u64;
    let b1 = t1.map(|x| x as u64).unwrap_or(256);
    let b2 = t2.map(|x| x as u64).unwrap_or(257);
    let b3 = t3.map(|x| x as u64).unwrap_or(258);
    let b4 = t4.map(|x| x as u64).unwrap_or(259);
    let b5 = t5.map(|x| x as u64).unwrap_or(260);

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

    [
        (v2 & mask) as i32,
        ((v3 >> 16) & mask) as i32,
        ((v4 >> 16) & mask) as i32,
        ((v6 >> 16) & mask) as i32,
    ]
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

pub(crate) fn hash_super_span_2head(pairs: &[(i32, i32)], n_slots: usize) -> (i32, i32) {
    let mask = (n_slots - 1) as u64;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
    for &(a, b) in pairs.iter().take(16) {
        let u = ((a as u32 as u64) << 32) | (b as u32 as u64);
        h1 = (h1 ^ u).wrapping_mul(0x1000_0000_01b3);
        h2 = (h2.wrapping_mul(0xBF58_476D_1CE4_E5B9)) ^ u.wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    h1 ^= (pairs.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h2 ^= (pairs.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((h1 >> 16) & mask) as i32, ((h2 >> 16) & mask) as i32)
}

pub(crate) struct Opt2D {
    pub(crate) m: Buf,
    pub(crate) v: Buf,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) use_normuon: bool,
    pub(crate) m_is_bf16: bool,
}
impl Opt2D {
    pub(crate) fn new(rows: usize, cols: usize, use_normuon: bool) -> Self {
        let m_is_bf16 = use_normuon && cfg!(feature = "cuda") && backend::is_fast_gemm();
        let m_words = if m_is_bf16 {
            (rows * cols + 1) / 2
        } else {
            rows * cols
        };
        Self {
            m: Buf::zeros(m_words),
            v: Buf::zeros(if use_normuon { rows + 2 } else { rows * cols }),
            rows,
            cols,
            use_normuon,
            m_is_bf16,
        }
    }
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
pub struct TollMlp {
    pub w1: [f32; 16 * 7],
    pub b1: [f32; 16],
    pub w2: [f32; 16],
    pub b2: f32,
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
    pub fn eval(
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
        let r_lr = 1.5e-3f32;
        for i in 0..(16 * 7) {
            let g = gw1[i] * inv_n;
            self.m_w1[i] = 0.9 * self.m_w1[i] + 0.1 * g;
            self.v_w1[i] = 0.98 * self.v_w1[i] + 0.02 * g * g;
            self.w1[i] -= r_lr
                * ((self.m_w1[i] / bc1) / ((self.v_w1[i] / bc2).sqrt() + 1e-8) + 0.01 * self.w1[i]);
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

    pub fn pack_state(&self) -> [f32; 435] {
        let mut s = [0.0f32; 435];
        s[0..112].copy_from_slice(&self.w1);
        s[112..128].copy_from_slice(&self.b1);
        s[128..144].copy_from_slice(&self.w2);
        s[144] = self.b2;
        s[145..257].copy_from_slice(&self.m_w1);
        s[257..273].copy_from_slice(&self.m_b1);
        s[273..289].copy_from_slice(&self.m_w2);
        s[289] = self.m_b2;
        s[290..402].copy_from_slice(&self.v_w1);
        s[402..418].copy_from_slice(&self.v_b1);
        s[418..434].copy_from_slice(&self.v_w2);
        s[434] = self.v_b2;
        s
    }

    pub fn unpack_state(&mut self, s: &[f32]) {
        if s.len() < 435 {
            return;
        }
        self.w1.copy_from_slice(&s[0..112]);
        self.b1.copy_from_slice(&s[112..128]);
        self.w2.copy_from_slice(&s[128..144]);
        self.b2 = s[144];
        self.m_w1.copy_from_slice(&s[145..257]);
        self.m_b1.copy_from_slice(&s[257..273]);
        self.m_w2.copy_from_slice(&s[273..289]);
        self.m_b2 = s[289];
        self.v_w1.copy_from_slice(&s[290..402]);
        self.v_b1.copy_from_slice(&s[402..418]);
        self.v_w2.copy_from_slice(&s[418..434]);
        self.v_b2 = s[434];
    }
}

// =============================================================================
// 4. Local Byte Shell Block (`Canon-4` + `LocalSWA64 + Key-Shift` + `2d ReLU^2`)
// =============================================================================

pub struct LocalBlock {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub swa_window: usize,
    pub eg_in: usize,
    pub norm1: Buf,
    pub qkv_w: Buf,
    pub q_norm: Buf,
    pub k_norm: Buf,
    pub ks_w: Buf,
    pub gate_w: Buf,
    pub out_proj_w: Buf,
    pub canon_w: Buf,
    pub norm2: Buf,
    pub w1: Buf,
    pub w2: Buf,
    pub engram_proj: Buf,
    pub engram_gate: Buf,
}

impl LocalBlock {
    pub(crate) fn new(
        dim: usize,
        n_heads: usize,
        swa_window: usize,
        eg_in: usize,
        rng: &mut Rng,
    ) -> Self {
        let hd = dim / n_heads;
        let mut canon_init = vec![0.0f32; 4 * dim];
        for d in 0..dim {
            canon_init[d] = 0.25;
            canon_init[dim + d] = 0.10;
        }
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        Self {
            dim,
            n_heads,
            head_dim: hd,
            swa_window,
            eg_in,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, s),
            q_norm: Buf::from_slice(&vec![1.0; hd]),
            k_norm: Buf::from_slice(&vec![1.0; hd]),
            ks_w: rng.normal_buf(n_heads * dim, 0.02),
            gate_w: rng.normal_buf(n_heads * dim, 0.02),
            out_proj_w: rng.normal_buf(dim * dim, s * 0.5),
            canon_w: Buf::from_slice(&canon_init),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(2 * dim * dim, s),
            w2: rng.normal_buf(dim * 2 * dim, s * 0.5),
            engram_proj: rng.normal_buf(dim * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5),
            engram_gate: Buf::from_slice(&vec![0.50; dim]),
        }
    }

    pub fn num_params(&self) -> usize {
        self.norm1.len()
            + self.qkv_w.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.ks_w.len()
            + self.gate_w.len()
            + self.out_proj_w.len()
            + self.canon_w.len()
            + self.norm2.len()
            + self.w1.len()
            + self.w2.len()
            + self.engram_proj.len()
            + self.engram_gate.len()
    }

    pub(crate) fn collect_weights<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.extend([
            &self.norm1,
            &self.qkv_w,
            &self.q_norm,
            &self.k_norm,
            &self.ks_w,
            &self.gate_w,
            &self.out_proj_w,
            &self.canon_w,
            &self.norm2,
            &self.w1,
            &self.w2,
            &self.engram_proj,
            &self.engram_gate,
        ]);
    }

    pub(crate) fn collect_weights_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.extend([
            &mut self.norm1,
            &mut self.qkv_w,
            &mut self.q_norm,
            &mut self.k_norm,
            &mut self.ks_w,
            &mut self.gate_w,
            &mut self.out_proj_w,
            &mut self.canon_w,
            &mut self.norm2,
            &mut self.w1,
            &mut self.w2,
            &mut self.engram_proj,
            &mut self.engram_gate,
        ]);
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
    #[allow(dead_code)]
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
    pub(crate) fn collect<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.extend([
            &self.norm1,
            &self.qkv_w,
            &self.q_norm,
            &self.k_norm,
            &self.ks_w,
            &self.gate_w,
            &self.out_proj_w,
            &self.canon_w,
            &self.norm2,
            &self.w1,
            &self.w2,
            &self.engram_proj,
            &self.engram_gate,
        ]);
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn collect_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.extend([
            &mut self.norm1,
            &mut self.qkv_w,
            &mut self.q_norm,
            &mut self.k_norm,
            &mut self.ks_w,
            &mut self.gate_w,
            &mut self.out_proj_w,
            &mut self.canon_w,
            &mut self.norm2,
            &mut self.w1,
            &mut self.w2,
            &mut self.engram_proj,
            &mut self.engram_gate,
        ]);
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
        Self {
            norm1: Opt1D::new(d),
            qkv_w: Opt2D::new(3 * d, d, false),
            q_norm: Opt1D::new(b.head_dim),
            k_norm: Opt1D::new(b.head_dim),
            ks_w: Opt2D::new(b.n_heads, d, false),
            gate_w: Opt2D::new(b.n_heads, d, false),
            out_proj_w: Opt2D::new(d, d, false),
            canon_w: Opt1D::new(4 * d),
            norm2: Opt1D::new(d),
            w1: Opt2D::new(2 * d, d, use_nm),
            w2: Opt2D::new(d, 2 * d, use_nm),
            engram_proj: Opt2D::new(d, b.eg_in, use_nm),
            engram_gate: Opt1D::new(d),
        }
    }
    #[allow(dead_code)]
    pub(crate) fn step(
        &mut self,
        b: &mut LocalBlock,
        g: &LocalGrads,
        lr: f32,
        wd: f32,
        s: usize,
        eff: f32,
    ) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        let swa_lr = lr * 2.0;
        self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, swa_lr, wd, s, eff);
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.ks_w.step(&mut b.ks_w, &g.ks_w, swa_lr, wd, s, eff);
        self.gate_w
            .step(&mut b.gate_w, &g.gate_w, swa_lr, wd, s, eff);
        self.out_proj_w
            .step(&mut b.out_proj_w, &g.out_proj_w, swa_lr, wd, s, eff);
        self.canon_w
            .step(&mut b.canon_w, &g.canon_w, lr * 2.0, 0.0, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
        self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
        self.engram_proj
            .step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff);
        self.engram_gate
            .step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
    }
}

pub(crate) struct LocalTape {
    pub(crate) x_in: Buf,
    pub(crate) h1: Buf,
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
    pub(crate) x1: Buf,
    pub(crate) h2: Buf,
    pub(crate) ffn_u: Buf,
    pub(crate) ffn_a: Option<Buf>,
    pub(crate) ffn_bf16: bool,
    pub(crate) e_proj: Buf,
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
}
