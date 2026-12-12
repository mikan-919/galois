//! Idea 5: Multilingual UBE Low-Byte-First Routing, FactorEngram Basis Gating & DEEPMEM Lossless Lifting Carrier
//!
//! Implements and benchmarks three tokenizer-free byte-level LM upgrades:
//!   1. Kim (2026-10), "The Right Byte First: How UTF-16 Helps Multilingual Boundary Prediction" (arXiv:2610.22071)
//!      - Bijective 512-symbol UBE (UTF-8 for 1B/2B scalars in 0..255; UTF-16LE low-byte-first for 3B/4B scalars in 256..511)
//!      - Matched-length big-endian control UBE-BE and causal k=1 lookahead H-Net cosine boundary predictor
//!   2. Yang et al. (2026-09), "FactorEngram: Factorized N-gram Memory with Basis-Level Gating" (arXiv:2609.35578)
//!      & Lim & Chieu (2026-07), "Tokenizer-Agnostic Engram Module" (arXiv:2607.29065)
//!      - Streaming byte-equivalence polynomial hashing across joint multi-order tables (N = 1, 2, 3, 4)
//!      - Basis-level contextual gating alpha_t = sigma(D q_t / sqrt(d)) with L1 coefficient sparsity
//!   3. Khadangi (2026-11), "Going Deeper With Memories (DEEPMEM)" (arXiv:2611.05255)
//!      - Parameter-free bipolar bit carrier K^(0)_t in {-1, +1}^B with multi-level learned invertible lifting
//!      - R=2 weight-shared Fast-Weight bottleneck refinement + strictly causal shifted super-resolution unpacking

use crate::backend::{self, Buf};
use crate::model::Rng;
use std::f32::consts::LN_2;
use std::fs;
use std::time::Instant;

pub const UBE_VOCAB: usize = 512;
pub const BYTE_VOCAB: usize = 256;

// Mersenne prime 2^61 - 1 for overflow-free u128 polynomial rolling hash
const POLY_MOD: u64 = (1u64 << 61) - 1;
const POLY_BASE: u64 = 257_000_017;
const POLY_BOS: u64 = 0x517C_C1B7_2722_0A95 & POLY_MOD;

fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

// =============================================================================
// 1. Lossless Bijective UBE (UTF-8 / UTF-16LE) & UBE-BE (UTF-8 / UTF-16BE)
// =============================================================================

/// Encodes a valid UTF-8 string into the 512-symbol UBE alphabet (low-byte-first for >= 3B UTF-8 scalars).
pub fn encode_ube(text: &str) -> Vec<u16> {
    encode_ube_impl(text, false)
}

/// Encodes a valid UTF-8 string into the matched-length big-endian control UBE-BE (high-byte-first for >= 3B scalars).
pub fn encode_ube_be(text: &str) -> Vec<u16> {
    encode_ube_impl(text, true)
}

fn encode_ube_impl(text: &str, big_endian: bool) -> Vec<u16> {
    let mut out = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let u = ch as u32;
        if u <= 0x7F {
            out.push(u as u16);
        } else if u <= 0x07FF {
            let mut buf = [0u8; 2];
            ch.encode_utf8(&mut buf);
            out.push(buf[0] as u16);
            out.push(buf[1] as u16);
        } else if u <= 0xFFFF {
            let low = (u & 0xFF) as u16;
            let high = ((u >> 8) & 0xFF) as u16;
            if big_endian {
                out.push(256 + high);
                out.push(256 + low);
            } else {
                out.push(256 + low);
                out.push(256 + high);
            }
        } else {
            let v = u - 0x10000;
            let lead = 0xD800u16 + ((v >> 10) as u16);
            let trail = 0xDC00u16 + ((v & 0x3FF) as u16);
            for cu in [lead, trail] {
                let low = cu & 0xFF;
                let high = (cu >> 8) & 0xFF;
                if big_endian {
                    out.push(256 + high);
                    out.push(256 + low);
                } else {
                    out.push(256 + low);
                    out.push(256 + high);
                }
            }
        }
    }
    out
}

/// Decodes a UBE symbol sequence back into exact UTF-8 bytes.
pub fn decode_ube(syms: &[u16]) -> Result<Vec<u8>, &'static str> {
    decode_ube_impl(syms, false)
}

/// Decodes a UBE-BE symbol sequence back into exact UTF-8 bytes.
pub fn decode_ube_be(syms: &[u16]) -> Result<Vec<u8>, &'static str> {
    decode_ube_impl(syms, true)
}

fn decode_ube_impl(syms: &[u16], big_endian: bool) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity(syms.len() * 3 / 2);
    let mut i = 0usize;
    while i < syms.len() {
        let s0 = syms[i];
        if s0 <= 0x7F {
            out.push(s0 as u8);
            i += 1;
        } else if s0 < 256 {
            if !(0xC2..=0xDF).contains(&s0) {
                return Err("invalid 2-byte UTF-8 lead in UBE 0..255 range");
            }
            if i + 1 >= syms.len() {
                return Err("truncated 2-byte UTF-8 sequence in UBE");
            }
            let s1 = syms[i + 1];
            if !(0x80..=0xBF).contains(&s1) {
                return Err("invalid 2-byte UTF-8 continuation in UBE");
            }
            let bytes = [s0 as u8, s1 as u8];
            let s = std::str::from_utf8(&bytes).map_err(|_| "malformed 2-byte UTF-8")?;
            let ch = s.chars().next().ok_or("empty 2-byte char")?;
            if (ch as u32) < 0x80 || (ch as u32) > 0x07FF {
                return Err("non-canonical 2-byte range");
            }
            out.extend_from_slice(&bytes);
            i += 2;
        } else if s0 < 512 {
            if i + 1 >= syms.len() {
                return Err("truncated UTF-16 code unit in UBE");
            }
            let s1 = syms[i + 1];
            if !(256..512).contains(&s1) {
                return Err("UTF-16 second symbol out of 256..511 range");
            }
            let cu0 = if big_endian {
                ((s0 - 256) << 8) | (s1 - 256)
            } else {
                (s0 - 256) | ((s1 - 256) << 8)
            };
            if (0xD800..=0xDBFF).contains(&cu0) {
                if i + 3 >= syms.len() {
                    return Err("truncated UTF-16 surrogate pair in UBE");
                }
                let s2 = syms[i + 2];
                let s3 = syms[i + 3];
                if !(256..512).contains(&s2) || !(256..512).contains(&s3) {
                    return Err("UTF-16 trail surrogate symbol out of 256..511 range");
                }
                let cu1 = if big_endian {
                    ((s2 - 256) << 8) | (s3 - 256)
                } else {
                    (s2 - 256) | ((s3 - 256) << 8)
                };
                if !(0xDC00..=0xDFFF).contains(&cu1) {
                    return Err("expected UTF-16 trail surrogate 0xDC00..0xDFFF");
                }
                let cp = 0x10000u32
                    + (((cu0 - 0xD800) as u32) << 10)
                    + ((cu1 - 0xDC00) as u32);
                let ch = char::from_u32(cp).ok_or("invalid supplementary scalar")?;
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                i += 4;
            } else if (0xDC00..=0xDFFF).contains(&cu0) {
                return Err("unpaired UTF-16 trail surrogate");
            } else {
                if cu0 < 0x0800 {
                    return Err("non-bijective <0x0800 codepoint in UTF-16 route");
                }
                let ch = char::from_u32(cu0 as u32).ok_or("invalid BMP scalar")?;
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                i += 2;
            }
        } else {
            return Err("symbol >= 512 out of UBE alphabet");
        }
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamEncoding {
    Utf8,
    UbeBe,
    Ube,
}

impl StreamEncoding {
    pub fn name(self) -> &'static str {
        match self {
            StreamEncoding::Utf8 => "UTF-8",
            StreamEncoding::UbeBe => "UBE-BE",
            StreamEncoding::Ube => "UBE",
        }
    }
}

/// Causally computes the deterministic scalar-end mask `can_bound[t]` from `syms[0..=t]` alone:
/// `true` iff symbol `t` completes a Unicode scalar (so a linguistic boundary after `t` is legal),
/// `false` whenever `t` is strictly interior to a multi-symbol Unicode scalar.
pub fn causal_scalar_end_mask(syms: &[usize], enc: StreamEncoding) -> Vec<bool> {
    let n = syms.len();
    let mut mask = vec![false; n];
    match enc {
        StreamEncoding::Utf8 => {
            let mut rem = 0usize;
            for (t, &s) in syms.iter().enumerate() {
                let b = (s & 0xFF) as u8;
                if rem == 0 {
                    rem = if b < 0x80 {
                        1
                    } else if (0xC2..=0xDF).contains(&b) {
                        2
                    } else if (0xE0..=0xEF).contains(&b) {
                        3
                    } else if (0xF0..=0xF4).contains(&b) {
                        4
                    } else {
                        1
                    };
                }
                rem = rem.saturating_sub(1);
                mask[t] = rem == 0;
            }
        }
        StreamEncoding::Ube | StreamEncoding::UbeBe => {
            let be = matches!(enc, StreamEncoding::UbeBe);
            let mut state = 0u8; // 0: start, 1: 2B utf8 tail, 2: utf16 cu0_second, 3: utf16 trail_first, 4: utf16 trail_second
            let mut first_u16 = 0u16;
            for (t, &s) in syms.iter().enumerate() {
                let sym = s as u16;
                match state {
                    0 => {
                        if sym <= 0x7F {
                            mask[t] = true;
                        } else if sym < 256 {
                            mask[t] = false;
                            state = 1;
                        } else {
                            first_u16 = sym - 256;
                            mask[t] = false;
                            state = 2;
                        }
                    }
                    1 => {
                        mask[t] = true;
                        state = 0;
                    }
                    2 => {
                        let second = sym.saturating_sub(256);
                        let cu0 = if be {
                            (first_u16 << 8) | second
                        } else {
                            first_u16 | (second << 8)
                        };
                        if (0xD800..=0xDBFF).contains(&cu0) {
                            mask[t] = false;
                            state = 3;
                        } else {
                            mask[t] = true;
                            state = 0;
                        }
                    }
                    3 => {
                        mask[t] = false;
                        state = 4;
                    }
                    _ => {
                        mask[t] = true;
                        state = 0;
                    }
                }
            }
        }
    }
    mask
}

// =============================================================================
// 2. Streaming Polynomial Byte Hashing & FactorEngram (Basis-Level Gating + L1)
// =============================================================================

#[inline]
fn mod_mul(a: u64, b: u64) -> u64 {
    (((a as u128) * (b as u128)) % (POLY_MOD as u128)) as u64
}

#[inline]
fn mod_add(a: u64, b: u64) -> u64 {
    let s = (a as u128) + (b as u128);
    (s % (POLY_MOD as u128)) as u64
}

#[inline]
fn mod_sub(a: u64, b: u64) -> u64 {
    let s = (a as u128) + (POLY_MOD as u128) - ((b as u128) % (POLY_MOD as u128));
    (s % (POLY_MOD as u128)) as u64
}

pub fn poly_pow_base(mut exp: usize) -> u64 {
    let mut res = 1u64;
    let mut base = POLY_BASE;
    while exp > 0 {
        if (exp & 1) != 0 {
            res = mod_mul(res, base);
        }
        base = mod_mul(base, base);
        exp >>= 1;
    }
    res
}

/// Non-zero injective byte code h(b) in [1, POLY_MOD - 1].
#[inline]
pub fn poly_byte_code(b: u8) -> u64 {
    let mixed = ((b as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (mixed % (POLY_MOD - 1)) + 1
}

/// Direct polynomial hash: Hash_p(S) = sum_{i=0}^{|S|-1} h(s_i) * base^{|S|-1-i} mod M.
pub fn poly_hash_bytes(bytes: &[u8]) -> u64 {
    let mut acc = 0u64;
    for &b in bytes {
        acc = mod_add(mod_mul(acc, POLY_BASE), poly_byte_code(b));
    }
    acc
}

/// Chunk-homomorphic streaming polynomial byte hasher:
/// For any tokenization T(S) = (c_0, ..., c_{m-1}), pushing (Hash_p(c_k), |c_k|) yields exact Hash_p(S).
#[derive(Clone, Debug)]
pub struct PolyHashStream {
    pub acc: u64,
    pub total_bytes: usize,
    prefix_hashes: Vec<u64>, // P_0 = 0, P_{k} = Hash_p(S[0..k])
}

impl PolyHashStream {
    pub fn new() -> Self {
        Self {
            acc: 0,
            total_bytes: 0,
            prefix_hashes: vec![0],
        }
    }

    /// Combines a pre-hashed token/subword chunk `(chunk_hash, chunk_byte_len)` in O(1) without rescanning bytes.
    pub fn push_prehashed_chunk(&mut self, chunk_hash: u64, chunk_byte_len: usize) {
        let p = poly_pow_base(chunk_byte_len);
        self.acc = mod_add(mod_mul(self.acc, p), chunk_hash);
        self.total_bytes += chunk_byte_len;
    }

    /// Streams raw bytes of an arbitrary token/chunk while maintaining exact byte-level prefix table for O(1) N-gram windows.
    pub fn push_token_bytes(&mut self, token_bytes: &[u8]) {
        for &b in token_bytes {
            self.acc = mod_add(mod_mul(self.acc, POLY_BASE), poly_byte_code(b));
            self.total_bytes += 1;
            self.prefix_hashes.push(self.acc);
        }
    }

    /// Exact polynomial hash of the trailing N-byte suffix ending at byte offset `end_byte_inclusive` (0-indexed).
    pub fn window_hash_at(&self, end_byte_inclusive: usize, order_n: usize) -> u64 {
        let p_end = self.prefix_hashes[end_byte_inclusive + 1];
        if end_byte_inclusive + 1 >= order_n {
            let p_start = self.prefix_hashes[end_byte_inclusive + 1 - order_n];
            let pow_n = poly_pow_base(order_n);
            mod_sub(p_end, mod_mul(p_start, pow_n))
        } else {
            // Pad missing BOS positions deterministically with POLY_BOS
            let missing = order_n - (end_byte_inclusive + 1);
            let mut pad_h = 0u64;
            for k in 0..missing {
                pad_h = mod_add(
                    mod_mul(pad_h, POLY_BASE),
                    mod_add(POLY_BOS, (k as u64) + 1),
                );
            }
            let pow_have = poly_pow_base(end_byte_inclusive + 1);
            mod_add(mod_mul(pad_h, pow_have), p_end)
        }
    }
}

const BANK_MUL: [u64; 4] = [
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xD6E8_FEB8_6659_FD93,
];

const ORDER_SALT: [[u64; 4]; 4] = [
    [0x1111_2222_3333_4444, 0x5555_6666_7777_8888, 0x9999_AAAA_BBBB_CCCC, 0xDDDD_EEEE_FFFF_1234],
    [0x243F_6A88_85A3_08D3, 0x1319_8A2E_0370_7344, 0xA409_3822_299F_31D0, 0x082E_FA98_EC4E_6C89],
    [0x4528_21E6_38D0_1377, 0xBE54_66CF_34E9_0C6C, 0xC0AC_29B7_C97C_50DD, 0x3F84_D5B5_B547_0917],
    [0x9216_D5D9_8979_FB1B, 0xD131_0BA6_98DF_B5AC, 0x2FFD_72DB_D01A_DFB7, 0xB8E1_AFED_6A26_7E96],
];

/// Computes joint multi-order (N = 1, 2, 3, 4) slot indices across `n_banks` shared hash tables
/// using streaming polynomial byte hashing. Returns `n_banks * 4` index vectors, each of length `batch * seq_len`.
pub fn hash_poly_multi_order(
    tokens: &[usize],
    batch: usize,
    seq_len: usize,
    n_banks: usize,
    n_slots: usize,
) -> Vec<Vec<i32>> {
    assert!(n_slots.is_power_of_two());
    let mask = (n_slots - 1) as u64;
    let rows = batch * seq_len;
    let mut out = vec![Vec::with_capacity(rows); n_banks * 4];
    for b in 0..batch {
        let mut stream = PolyHashStream::new();
        let base = b * seq_len;
        for t in 0..seq_len {
            let byte_val = (tokens[base + t] & 0xFF) as u8;
            stream.push_token_bytes(&[byte_val]);
            for ord_idx in 0..4 {
                let wh = stream.window_hash_at(t, ord_idx + 1);
                for bank in 0..n_banks {
                    let mixed = (wh ^ ORDER_SALT[bank][ord_idx]).wrapping_mul(BANK_MUL[bank]);
                    let slot = (((mixed >> 17) ^ (mixed >> 41)) & mask) as i32;
                    out[bank * 4 + ord_idx].push(slot);
                }
            }
        }
    }
    out
}

// =============================================================================
// Elementwise GPU/CPU helpers (backed by backend::axpy / sigmoid / silu / etc.)
// =============================================================================

fn scale_buf(x: &Buf, alpha: f32) -> Buf {
    let z = Buf::zeros(x.len());
    backend::axpy(&z, x, alpha)
}

fn elem_mul(a: &Buf, b: &Buf) -> Buf {
    let av = a.to_vec();
    let bv = b.to_vec();
    let mut out = vec![0.0f32; av.len()];
    for i in 0..av.len() {
        out[i] = av[i] * bv[i];
    }
    Buf::from_slice(&out)
}

fn silu_fwd(x: &Buf) -> Buf {
    let mut y = clone_buf(x);
    backend::silu_inplace(&mut y);
    y
}

struct Param {
    w: Buf,
    g: Buf,
    m: Buf,
    v: Buf,
    wd_mult: f32,
}

impl Param {
    fn new(w: Buf, wd_mult: f32) -> Self {
        let n = w.len();
        Self {
            w,
            g: Buf::zeros(n),
            m: Buf::zeros(n),
            v: Buf::zeros(n),
            wd_mult,
        }
    }

    fn zero_grad(&mut self) {
        self.g.zero_fill();
    }

    fn step(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        backend::adamw_step(
            &mut self.w,
            &self.g,
            &mut self.m,
            &mut self.v,
            lr,
            0.9,
            0.95,
            1e-8,
            wd * self.wd_mult,
            step,
            gscale,
        );
    }
}

// =============================================================================
// FactorEngram Module (Joint Multi-Order Poly-Hash + Basis-Level Gating + L1)
// =============================================================================

pub struct FactorEngram {
    pub dim: usize,
    pub basis_s: usize,
    pub n_banks: usize,
    pub n_slots: usize,
    pub l1_lambda: f32,

    e_banks: Vec<Param>, // n_banks x [n_slots, basis_s] joint multi-order (N=1..4) tables
    d_dict: Param,       // [basis_s, dim] shared basis dictionary D
    w_q: Param,          // [dim, dim] query projection
    q_norm: Param,       // [dim] query RMSNorm gain
    w_v: Param,          // [dim, dim] value integration projection
    conv_w: Param,       // [4 * dim] causal 4-tap Conv1D
    res_scale: Param,    // [dim] residual integration gate
}

pub struct FactorEngramTape {
    ids: Vec<Vec<i32>>,
    x_in: Buf,
    z: Buf,
    u_q: Buf,
    q: Buf,
    alpha: Buf,
    z_tilde: Buf,
    e_rec: Buf,
    v: Buf,
    c_conv: Buf,
    v_ref: Buf,
}

impl FactorEngram {
    pub fn new(
        dim: usize,
        basis_s: usize,
        n_banks: usize,
        n_slots: usize,
        l1_lambda: f32,
        rng: &mut Rng,
    ) -> Self {
        let mut e_banks = Vec::with_capacity(n_banks);
        for _ in 0..n_banks {
            e_banks.push(Param::new(rng.normal_buf(n_slots * basis_s, 0.18), 0.05));
        }
        let d_std = 1.0 / (dim as f32).sqrt();
        let q_gain = (dim as f32).sqrt(); // Ensures D q_t / sqrt(d) has O(1) variance at init!
        Self {
            dim,
            basis_s,
            n_banks,
            n_slots,
            l1_lambda,
            e_banks,
            d_dict: Param::new(rng.normal_buf(basis_s * dim, d_std), 0.2),
            w_q: Param::new(rng.normal_buf(dim * dim, d_std), 1.0),
            q_norm: Param::new(Buf::from_slice(&vec![q_gain; dim]), 0.0),
            w_v: Param::new(rng.normal_buf(dim * dim, d_std), 1.0),
            conv_w: Param::new(rng.normal_buf(4 * dim, 0.15), 0.0),
            res_scale: Param::new(Buf::from_slice(&vec![0.8; dim]), 0.0),
        }
    }

    pub fn num_params(&self) -> usize {
        let table_p: usize = self.e_banks.iter().map(|p| p.w.len()).sum();
        table_p
            + self.d_dict.w.len()
            + self.w_q.w.len()
            + self.q_norm.w.len()
            + self.w_v.w.len()
            + self.conv_w.w.len()
            + self.res_scale.w.len()
    }

    pub fn zero_grad(&mut self) {
        for b in &mut self.e_banks {
            b.zero_grad();
        }
        self.d_dict.zero_grad();
        self.w_q.zero_grad();
        self.q_norm.zero_grad();
        self.w_v.zero_grad();
        self.conv_w.zero_grad();
        self.res_scale.zero_grad();
    }

    pub fn collect_grad_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        for b in &self.e_banks {
            out.push(&b.g);
        }
        out.push(&self.d_dict.g);
        out.push(&self.w_q.g);
        out.push(&self.q_norm.g);
        out.push(&self.w_v.g);
        out.push(&self.conv_w.g);
        out.push(&self.res_scale.g);
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        for b in &mut self.e_banks {
            b.step(lr * 2.0, wd, step, gscale);
        }
        self.d_dict.step(lr * 2.5, wd, step, gscale);
        self.w_q.step(lr * 2.5, wd, step, gscale);
        self.q_norm.step(lr * 1.5, wd, step, gscale);
        self.w_v.step(lr, wd, step, gscale);
        self.conv_w.step(lr, wd, step, gscale);
        self.res_scale.step(lr, wd, step, gscale);
    }

    /// Forward pass returning `(h_out, l1_penalty_loss, active_gate_sparsity, tape)`.
    pub fn forward(
        &self,
        x: &Buf,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> (Buf, f32, f32, FactorEngramTape) {
        let rows = batch * seq_len;
        let d = self.dim;
        let s = self.basis_s;
        let ids = hash_poly_multi_order(tokens, batch, seq_len, self.n_banks, self.n_slots);

        let inv_lookups = 1.0f32 / ((self.n_banks * 4) as f32);
        let mut z = Buf::zeros(rows * s);
        for bank in 0..self.n_banks {
            for ord in 0..4 {
                let g = backend::gather_rows(&self.e_banks[bank].w, &ids[bank * 4 + ord], s);
                z = backend::axpy(&z, &g, inv_lookups);
            }
        }

        let z_host = z.to_vec();
        let mut l1_sum = 0.0f64;
        for &zv in &z_host {
            l1_sum += (zv.abs()) as f64;
        }
        let l1_loss = if self.l1_lambda > 0.0 {
            self.l1_lambda * (l1_sum as f32) / ((rows * s) as f32)
        } else {
            0.0
        };

        // Contextual query q_t = RMSNorm(W_Q h_t)
        let u_q = backend::linear(x, &self.w_q.w, rows, d, d);
        let q = backend::rmsnorm(&u_q, &self.q_norm.w, rows, d, 1e-5);

        // Basis-level gating: alpha_t = sigma(D q_t / sqrt(d))
        let g_raw = backend::linear(&q, &self.d_dict.w, rows, d, s);
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let g_scaled = scale_buf(&g_raw, inv_sqrt_d);
        let alpha = backend::sigmoid(&g_scaled);

        let alpha_v = alpha.to_vec();
        let active_frac = alpha_v.iter().filter(|&&a| a > 0.5).count() as f32 / (alpha_v.len() as f32);

        // Modulate & reconstruct: z_tilde = z * alpha, e_t = D^T z_tilde
        let z_tilde = elem_mul(&z, &alpha);
        let e_rec = backend::matmul_nn(&z_tilde, &self.d_dict.w, rows, s, d);

        // Value projection + causal Conv1D + SiLU residual refinement
        let v = backend::linear(&e_rec, &self.w_v.w, rows, d, d);
        let c_conv = backend::canon4_fwd_batched(&v, &self.conv_w.w, batch, seq_len, d);
        let c_silu = silu_fwd(&c_conv);
        let v_ref = backend::axpy(&v, &c_silu, 1.0);

        let out = backend::vec_scale_add_fwd(x, &v_ref, &self.res_scale.w, rows, d);

        let tape = FactorEngramTape {
            ids,
            x_in: clone_buf(x),
            z,
            u_q,
            q,
            alpha,
            z_tilde,
            e_rec,
            v,
            c_conv,
            v_ref,
        };
        (out, l1_loss, active_frac, tape)
    }

    pub fn backward(&mut self, dout: &Buf, tape: &FactorEngramTape, batch: usize, seq_len: usize) -> Buf {
        let rows = batch * seq_len;
        let d = self.dim;
        let s = self.basis_s;

        // out = x + res_scale * v_ref
        let dv_ref = backend::vec_scale_bwd(
            &tape.v_ref,
            &self.res_scale.w,
            dout,
            &mut self.res_scale.g,
            rows,
            d,
        );

        // v_ref = v + silu(c_conv)
        let dc_conv = backend::silu_backward(&tape.c_conv, &dv_ref);
        let dv_conv = backend::canon4_bwd_batched(
            &tape.v,
            &self.conv_w.w,
            &dc_conv,
            &mut self.conv_w.g,
            batch,
            seq_len,
            d,
        );
        let dv = backend::axpy(&dv_ref, &dv_conv, 1.0);

        // v = linear(e_rec, w_v)
        let de_rec = backend::linear_backward(
            &dv,
            &tape.e_rec,
            &self.w_v.w,
            &mut self.w_v.g,
            rows,
            d,
            d,
        );

        // e_rec = z_tilde @ D  (z_tilde: [rows, s], D: [s, d])
        let dz_tilde = backend::linear(&de_rec, &self.d_dict.w, rows, d, s);
        let _ = backend::linear_backward(
            &tape.z_tilde,
            &de_rec,
            &self.d_dict.w,
            &mut self.d_dict.g,
            rows,
            d,
            s,
        );

        // z_tilde = z * alpha, plus L1 penalty lambda / (rows * s) * sum |z|
        let dz_tilde_v = dz_tilde.to_vec();
        let z_v = tape.z.to_vec();
        let alpha_v = tape.alpha.to_vec();
        let l1_scale = if self.l1_lambda > 0.0 {
            self.l1_lambda / ((rows * s) as f32)
        } else {
            0.0
        };
        let mut dz_v = vec![0.0f32; rows * s];
        let mut dalpha_v = vec![0.0f32; rows * s];
        for i in 0..(rows * s) {
            let sign_z = if z_v[i] > 0.0 {
                1.0
            } else if z_v[i] < 0.0 {
                -1.0
            } else {
                0.0
            };
            dz_v[i] = dz_tilde_v[i] * alpha_v[i] + l1_scale * sign_z;
            dalpha_v[i] = dz_tilde_v[i] * z_v[i];
        }
        let dz = Buf::from_slice(&dz_v);
        let dalpha = Buf::from_slice(&dalpha_v);

        // alpha = sigmoid(g_scaled), g_scaled = (1 / sqrt(d)) * linear(q, D)
        let dg_scaled = backend::sigmoid_bwd(&tape.alpha, &dalpha);
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let dg_raw = scale_buf(&dg_scaled, inv_sqrt_d);
        let dq = backend::linear_backward(
            &dg_raw,
            &tape.q,
            &self.d_dict.w,
            &mut self.d_dict.g,
            rows,
            d,
            s,
        );

        // q = rmsnorm(u_q, q_norm), u_q = linear(x, w_q)
        let du_q = backend::rmsnorm_backward(
            &tape.u_q,
            &self.q_norm.w,
            &dq,
            &mut self.q_norm.g,
            rows,
            d,
            1e-5,
        );
        let dx_q = backend::linear_backward(
            &du_q,
            &tape.x_in,
            &self.w_q.w,
            &mut self.w_q.g,
            rows,
            d,
            d,
        );

        // Scatter dz into joint multi-order tables E_b
        let inv_lookups = 1.0f32 / ((self.n_banks * 4) as f32);
        let dz_scaled = scale_buf(&dz, inv_lookups);
        for bank in 0..self.n_banks {
            for ord in 0..4 {
                backend::scatter_add_rows(
                    &dz_scaled,
                    &tape.ids[bank * 4 + ord],
                    &mut self.e_banks[bank].g,
                    s,
                );
            }
        }

        backend::axpy(dout, &dx_q, 1.0)
    }
}

// =============================================================================
// Matched Monolithic Engram Baseline (Scalar Contextual Gate at Narrow d_local)
// =============================================================================

pub struct MonolithicEngram {
    pub dim: usize,
    pub n_banks: usize,
    pub n_slots: usize,

    m_banks: Vec<Param>, // n_banks x [n_slots, dim]
    w_q: Param,          // [dim, dim]
    q_norm: Param,       // [dim]
    w_k: Param,          // [dim, dim]
    k_norm: Param,       // [dim]
    w_v: Param,          // [dim, dim]
    conv_w: Param,       // [4 * dim]
    res_scale: Param,    // [dim]
}

pub struct MonolithicEngramTape {
    ids: Vec<Vec<i32>>,
    x_in: Buf,
    m_raw: Buf,
    u_q: Buf,
    q: Buf,
    u_k: Buf,
    k: Buf,
    alpha_scalar: Vec<f32>,
    m_gated: Buf,
    v: Buf,
    c_conv: Buf,
    v_ref: Buf,
}

impl MonolithicEngram {
    pub fn new(dim: usize, n_banks: usize, n_slots: usize, rng: &mut Rng) -> Self {
        let mut m_banks = Vec::with_capacity(n_banks);
        for _ in 0..n_banks {
            m_banks.push(Param::new(rng.normal_buf(n_slots * dim, 0.12), 0.1));
        }
        let d_std = 1.0 / (dim as f32).sqrt();
        Self {
            dim,
            n_banks,
            n_slots,
            m_banks,
            w_q: Param::new(rng.normal_buf(dim * dim, d_std), 1.0),
            q_norm: Param::new(Buf::from_slice(&vec![1.0; dim]), 0.0),
            w_k: Param::new(rng.normal_buf(dim * dim, d_std), 1.0),
            k_norm: Param::new(Buf::from_slice(&vec![1.0; dim]), 0.0),
            w_v: Param::new(rng.normal_buf(dim * dim, d_std), 1.0),
            conv_w: Param::new(rng.normal_buf(4 * dim, 0.15), 0.0),
            res_scale: Param::new(Buf::from_slice(&vec![0.5; dim]), 0.0),
        }
    }

    pub fn num_params(&self) -> usize {
        let table_p: usize = self.m_banks.iter().map(|p| p.w.len()).sum();
        table_p
            + self.w_q.w.len()
            + self.q_norm.w.len()
            + self.w_k.w.len()
            + self.k_norm.w.len()
            + self.w_v.w.len()
            + self.conv_w.w.len()
            + self.res_scale.w.len()
    }

    pub fn zero_grad(&mut self) {
        for b in &mut self.m_banks {
            b.zero_grad();
        }
        self.w_q.zero_grad();
        self.q_norm.zero_grad();
        self.w_k.zero_grad();
        self.k_norm.zero_grad();
        self.w_v.zero_grad();
        self.conv_w.zero_grad();
        self.res_scale.zero_grad();
    }

    pub fn collect_grad_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        for b in &self.m_banks {
            out.push(&b.g);
        }
        out.push(&self.w_q.g);
        out.push(&self.q_norm.g);
        out.push(&self.w_k.g);
        out.push(&self.k_norm.g);
        out.push(&self.w_v.g);
        out.push(&self.conv_w.g);
        out.push(&self.res_scale.g);
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        for b in &mut self.m_banks {
            b.step(lr * 2.5, wd, step, gscale);
        }
        self.w_q.step(lr, wd, step, gscale);
        self.q_norm.step(lr, wd, step, gscale);
        self.w_k.step(lr, wd, step, gscale);
        self.k_norm.step(lr, wd, step, gscale);
        self.w_v.step(lr, wd, step, gscale);
        self.conv_w.step(lr, wd, step, gscale);
        self.res_scale.step(lr, wd, step, gscale);
    }

    pub fn forward(
        &self,
        x: &Buf,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> (Buf, MonolithicEngramTape) {
        let rows = batch * seq_len;
        let d = self.dim;
        let ids = hash_poly_multi_order(tokens, batch, seq_len, self.n_banks, self.n_slots);

        let inv_lookups = 1.0f32 / ((self.n_banks * 4) as f32);
        let mut m_raw = Buf::zeros(rows * d);
        for bank in 0..self.n_banks {
            for ord in 0..4 {
                let g = backend::gather_rows(&self.m_banks[bank].w, &ids[bank * 4 + ord], d);
                m_raw = backend::axpy(&m_raw, &g, inv_lookups);
            }
        }

        let u_q = backend::linear(x, &self.w_q.w, rows, d, d);
        let q = backend::rmsnorm(&u_q, &self.q_norm.w, rows, d, 1e-5);
        let u_k = backend::linear(&m_raw, &self.w_k.w, rows, d, d);
        let k = backend::rmsnorm(&u_k, &self.k_norm.w, rows, d, 1e-5);

        // Single 1D scalar gate per token: alpha_t = sigma(<q_t, k_t> / sqrt(d))
        let qv = q.to_vec();
        let kv = k.to_vec();
        let mv = m_raw.to_vec();
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let mut alpha_scalar = vec![0.0f32; rows];
        let mut m_gated_v = vec![0.0f32; rows * d];
        for r in 0..rows {
            let mut dot = 0.0f32;
            for c in 0..d {
                dot += qv[r * d + c] * kv[r * d + c];
            }
            let a = 1.0f32 / (1.0f32 + (-(dot * inv_sqrt_d)).exp());
            alpha_scalar[r] = a;
            for c in 0..d {
                m_gated_v[r * d + c] = a * mv[r * d + c];
            }
        }
        let m_gated = Buf::from_slice(&m_gated_v);

        let v = backend::linear(&m_gated, &self.w_v.w, rows, d, d);
        let c_conv = backend::canon4_fwd_batched(&v, &self.conv_w.w, batch, seq_len, d);
        let c_silu = silu_fwd(&c_conv);
        let v_ref = backend::axpy(&v, &c_silu, 1.0);
        let out = backend::vec_scale_add_fwd(x, &v_ref, &self.res_scale.w, rows, d);

        let tape = MonolithicEngramTape {
            ids,
            x_in: clone_buf(x),
            m_raw,
            u_q,
            q,
            u_k,
            k,
            alpha_scalar,
            m_gated,
            v,
            c_conv,
            v_ref,
        };
        (out, tape)
    }

    pub fn backward(
        &mut self,
        dout: &Buf,
        tape: &MonolithicEngramTape,
        batch: usize,
        seq_len: usize,
    ) -> Buf {
        let rows = batch * seq_len;
        let d = self.dim;

        let dv_ref = backend::vec_scale_bwd(
            &tape.v_ref,
            &self.res_scale.w,
            dout,
            &mut self.res_scale.g,
            rows,
            d,
        );
        let dc_conv = backend::silu_backward(&tape.c_conv, &dv_ref);
        let dv_conv = backend::canon4_bwd_batched(
            &tape.v,
            &self.conv_w.w,
            &dc_conv,
            &mut self.conv_w.g,
            batch,
            seq_len,
            d,
        );
        let dv = backend::axpy(&dv_ref, &dv_conv, 1.0);
        let dm_gated = backend::linear_backward(
            &dv,
            &tape.m_gated,
            &self.w_v.w,
            &mut self.w_v.g,
            rows,
            d,
            d,
        );

        let dmg = dm_gated.to_vec();
        let mv = tape.m_raw.to_vec();
        let qv = tape.q.to_vec();
        let kv = tape.k.to_vec();
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let mut dm_raw_v = vec![0.0f32; rows * d];
        let mut dq_v = vec![0.0f32; rows * d];
        let mut dk_v = vec![0.0f32; rows * d];
        for r in 0..rows {
            let a = tape.alpha_scalar[r];
            let mut da = 0.0f32;
            for c in 0..d {
                dm_raw_v[r * d + c] = dmg[r * d + c] * a;
                da += dmg[r * d + c] * mv[r * d + c];
            }
            let dlogit = da * a * (1.0 - a) * inv_sqrt_d;
            for c in 0..d {
                dq_v[r * d + c] = dlogit * kv[r * d + c];
                dk_v[r * d + c] = dlogit * qv[r * d + c];
            }
        }
        let dq = Buf::from_slice(&dq_v);
        let dk = Buf::from_slice(&dk_v);

        let du_q = backend::rmsnorm_backward(
            &tape.u_q,
            &self.q_norm.w,
            &dq,
            &mut self.q_norm.g,
            rows,
            d,
            1e-5,
        );
        let dx_q = backend::linear_backward(
            &du_q,
            &tape.x_in,
            &self.w_q.w,
            &mut self.w_q.g,
            rows,
            d,
            d,
        );

        let du_k = backend::rmsnorm_backward(
            &tape.u_k,
            &self.k_norm.w,
            &dk,
            &mut self.k_norm.g,
            rows,
            d,
            1e-5,
        );
        let dm_k = backend::linear_backward(
            &du_k,
            &tape.m_raw,
            &self.w_k.w,
            &mut self.w_k.g,
            rows,
            d,
            d,
        );
        let dm_total = backend::axpy(&Buf::from_slice(&dm_raw_v), &dm_k, 1.0);

        let inv_lookups = 1.0f32 / ((self.n_banks * 4) as f32);
        let dm_scaled = scale_buf(&dm_total, inv_lookups);
        for bank in 0..self.n_banks {
            for ord in 0..4 {
                backend::scatter_add_rows(
                    &dm_scaled,
                    &tape.ids[bank * 4 + ord],
                    &mut self.m_banks[bank].g,
                    d,
                );
            }
        }

        backend::axpy(dout, &dx_q, 1.0)
    }
}

// =============================================================================
// 3. DEEPMEM Lossless Bipolar Lifting Carrier + R=2 Bottleneck Fast-Weight U-Net
// =============================================================================

/// Maps symbols in `0..(1 << n_bits)` to parameter-free bipolar bit carrier `K^(0)_t in {-1, +1}^{n_bits}`.
pub fn symbols_to_bipolar_carrier(tokens: &[usize], n_bits: usize) -> Buf {
    let mut out = vec![0.0f32; tokens.len() * n_bits];
    for (t, &sym) in tokens.iter().enumerate() {
        for bit in 0..n_bits {
            out[t * n_bits + bit] = if ((sym >> bit) & 1) == 1 { 1.0 } else { -1.0 };
        }
    }
    Buf::from_slice(&out)
}

/// Reconstructs discrete symbols from bipolar carrier values by zero-thresholding each bit.
pub fn bipolar_carrier_to_symbols(carrier: &[f32], n_bits: usize) -> Vec<usize> {
    let n_tok = carrier.len() / n_bits;
    let mut out = Vec::with_capacity(n_tok);
    for t in 0..n_tok {
        let mut sym = 0usize;
        for bit in 0..n_bits {
            if carrier[t * n_bits + bit] > 0.0 {
                sym |= 1usize << bit;
            }
        }
        out.push(sym);
    }
    out
}

/// Non-linear MLP used for learned lifting operators P_l and U_l: Linear(d_c -> d_h) -> SiLU -> Linear(d_h -> d_c).
struct LiftMlp {
    d_c: usize,
    d_h: usize,
    w1: Param, // [d_h, d_c]
    w2: Param, // [d_c, d_h]
}

struct LiftMlpTape {
    x: Buf,
    h_pre: Buf,
    h_act: Buf,
}

impl LiftMlp {
    fn new(d_c: usize, d_h: usize, std: f32, rng: &mut Rng) -> Self {
        Self {
            d_c,
            d_h,
            w1: Param::new(rng.normal_buf(d_h * d_c, std), 1.0),
            w2: Param::new(rng.normal_buf(d_c * d_h, std), 1.0),
        }
    }

    fn num_params(&self) -> usize {
        self.w1.w.len() + self.w2.w.len()
    }

    fn zero_grad(&mut self) {
        self.w1.zero_grad();
        self.w2.zero_grad();
    }

    fn collect_grad_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.w1.g);
        out.push(&self.w2.g);
    }

    fn step_opt(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.w1.step(lr, wd, step, gscale);
        self.w2.step(lr, wd, step, gscale);
    }

    fn forward(&self, x: &Buf, rows: usize) -> (Buf, LiftMlpTape) {
        let h_pre = backend::linear(x, &self.w1.w, rows, self.d_c, self.d_h);
        let h_act = silu_fwd(&h_pre);
        let y = backend::linear(&h_act, &self.w2.w, rows, self.d_h, self.d_c);
        (
            y,
            LiftMlpTape {
                x: clone_buf(x),
                h_pre,
                h_act,
            },
        )
    }

    fn backward(&mut self, dy: &Buf, tape: &LiftMlpTape, rows: usize) -> Buf {
        let dh_act = backend::linear_backward(
            dy,
            &tape.h_act,
            &self.w2.w,
            &mut self.w2.g,
            rows,
            self.d_h,
            self.d_c,
        );
        let dh_pre = backend::silu_backward(&tape.h_pre, &dh_act);
        backend::linear_backward(
            &dh_pre,
            &tape.x,
            &self.w1.w,
            &mut self.w1.g,
            rows,
            self.d_c,
            self.d_h,
        )
    }
}

/// Single invertible lifting stage on carrier K^(l):
///   Delta_j = o_j - P_l(e_j),   C_j = e_j + U_l(Delta_j)
/// Exact inverse:
///   e_j = C_j - U_l(Delta_j),   o_j = Delta_j + P_l(e_j)
pub struct CarrierLiftStage {
    pub d_c: usize,
    p_net: LiftMlp,
    u_net: LiftMlp,
}

pub struct CarrierLiftTape {
    n_pairs: usize,
    p_tape: LiftMlpTape,
    u_tape: LiftMlpTape,
}

impl CarrierLiftStage {
    pub fn new(d_c: usize, d_h: usize, std: f32, rng: &mut Rng) -> Self {
        Self {
            d_c,
            p_net: LiftMlp::new(d_c, d_h, std, rng),
            u_net: LiftMlp::new(d_c, d_h, std, rng),
        }
    }

    pub fn num_params(&self) -> usize {
        self.p_net.num_params() + self.u_net.num_params()
    }

    pub fn zero_grad(&mut self) {
        self.p_net.zero_grad();
        self.u_net.zero_grad();
    }

    pub fn collect_grad_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        self.p_net.collect_grad_refs(out);
        self.u_net.collect_grad_refs(out);
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.p_net.step_opt(lr, wd, step, gscale);
        self.u_net.step_opt(lr, wd, step, gscale);
    }

    pub fn forward_lift(
        &self,
        k_in: &Buf,
        batch: usize,
        seq_len: usize,
    ) -> (Buf, Buf, CarrierLiftTape) {
        assert!(seq_len % 2 == 0, "CarrierLiftStage expects even seq_len");
        let n_pairs = seq_len / 2;
        let pair_rows = batch * n_pairs;
        let (e, o) = backend::split_even_odd_batched(k_in, batch, seq_len, n_pairs, self.d_c);
        let (p_val, p_tape) = self.p_net.forward(&e, pair_rows);
        let delta = backend::axpy(&o, &p_val, -1.0);
        let (u_val, u_tape) = self.u_net.forward(&delta, pair_rows);
        let c = backend::axpy(&e, &u_val, 1.0);
        (c, delta, CarrierLiftTape { n_pairs, p_tape, u_tape })
    }

    pub fn inverse_lift(&self, c: &Buf, delta: &Buf, batch: usize, seq_len: usize) -> Buf {
        assert!(seq_len % 2 == 0);
        let n_pairs = seq_len / 2;
        let pair_rows = batch * n_pairs;
        let (u_val, _) = self.u_net.forward(delta, pair_rows);
        let e_hat = backend::axpy(c, &u_val, -1.0);
        let (p_val, _) = self.p_net.forward(&e_hat, pair_rows);
        let o_hat = backend::axpy(delta, &p_val, 1.0);
        let mut out = Buf::uninit(batch * seq_len * self.d_c);
        backend::merge_even_odd_batched(&e_hat, &o_hat, &mut out, batch, seq_len, n_pairs, self.d_c);
        out
    }

    pub fn backward_lift(
        &mut self,
        dc: &Buf,
        ddelta: &Buf,
        tape: &CarrierLiftTape,
        batch: usize,
        seq_len: usize,
    ) -> Buf {
        let pair_rows = batch * tape.n_pairs;
        // C = e + U(Delta)
        let ddelta_from_u = self.u_net.backward(dc, &tape.u_tape, pair_rows);
        let ddelta_tot = backend::axpy(ddelta, &ddelta_from_u, 1.0);
        // Delta = o - P(e)
        let dp = scale_buf(&ddelta_tot, -1.0);
        let de_from_p = self.p_net.backward(&dp, &tape.p_tape, pair_rows);
        let de = backend::axpy(dc, &de_from_p, 1.0);
        let do_ = ddelta_tot;
        let mut dk_in = Buf::uninit(batch * seq_len * self.d_c);
        backend::merge_even_odd_batched(&de, &do_, &mut dk_in, batch, seq_len, tape.n_pairs, self.d_c);
        dk_in
    }
}

/// Strictly causal shifted super-resolution unpacking:
/// Given `p_lr` of shape `[B * T_coarse, 2 * d]` (concatenated `[p_{L, j}, p_{R, j}]` per coarse step `j`):
///   U_{2j}   = 0         if j == 0 else p_{L, j-1}
///   U_{2j+1} = p_{R, j}
pub fn causal_shifted_unpack_fwd(p_lr: &Buf, batch: usize, t_coarse: usize, d: usize) -> Buf {
    let t_fine = 2 * t_coarse;
    let src = p_lr.to_vec();
    let mut dst = vec![0.0f32; batch * t_fine * d];
    for b in 0..batch {
        for j in 0..t_coarse {
            let src_row = (b * t_coarse + j) * (2 * d);
            // Odd position 2*j + 1 receives p_{R, j}
            let odd_dst = (b * t_fine + (2 * j + 1)) * d;
            dst[odd_dst..odd_dst + d].copy_from_slice(&src[src_row + d..src_row + 2 * d]);
            // Even position 2*j receives p_{L, j - 1} for j > 0 (0 for j == 0)
            if j > 0 {
                let prev_row = (b * t_coarse + (j - 1)) * (2 * d);
                let even_dst = (b * t_fine + (2 * j)) * d;
                dst[even_dst..even_dst + d].copy_from_slice(&src[prev_row..prev_row + d]);
            }
        }
    }
    Buf::from_slice(&dst)
}

pub fn causal_shifted_unpack_bwd(du: &Buf, batch: usize, t_coarse: usize, d: usize) -> Buf {
    let t_fine = 2 * t_coarse;
    let dy = du.to_vec();
    let mut dp = vec![0.0f32; batch * t_coarse * (2 * d)];
    for b in 0..batch {
        for j in 0..t_coarse {
            let dst_row = (b * t_coarse + j) * (2 * d);
            // p_{R, j} went to odd position 2*j + 1
            let odd_src = (b * t_fine + (2 * j + 1)) * d;
            dp[dst_row + d..dst_row + 2 * d].copy_from_slice(&dy[odd_src..odd_src + d]);
            // p_{L, j} went to even position 2*(j + 1) when j + 1 < t_coarse
            if j + 1 < t_coarse {
                let even_src = (b * t_fine + (2 * (j + 1))) * d;
                dp[dst_row..dst_row + d].copy_from_slice(&dy[even_src..even_src + d]);
            }
        }
    }
    Buf::from_slice(&dp)
}

/// Packs adjacent pairs `[h_{2j}, h_{2j+1}]` along with optional carrier `(C_j, Delta_j)` at coarse index `j`.
fn pack_pairs_with_carrier_fwd(
    h_in: &Buf,
    car_opt: Option<(&Buf, &Buf, usize)>,
    batch: usize,
    t_coarse: usize,
    d_in: usize,
) -> (Buf, usize) {
    let t_fine = 2 * t_coarse;
    let hv = h_in.to_vec();
    if let Some((c_buf, d_buf, d_c)) = car_opt {
        let cv = c_buf.to_vec();
        let dv = d_buf.to_vec();
        let pack_d = 2 * d_in + 2 * d_c;
        let mut out = vec![0.0f32; batch * t_coarse * pack_d];
        for b in 0..batch {
            for j in 0..t_coarse {
                let dst = (b * t_coarse + j) * pack_d;
                let s0 = (b * t_fine + 2 * j) * d_in;
                let s1 = (b * t_fine + 2 * j + 1) * d_in;
                let sc = (b * t_coarse + j) * d_c;
                out[dst..dst + d_in].copy_from_slice(&hv[s0..s0 + d_in]);
                out[dst + d_in..dst + 2 * d_in].copy_from_slice(&hv[s1..s1 + d_in]);
                out[dst + 2 * d_in..dst + 2 * d_in + d_c].copy_from_slice(&cv[sc..sc + d_c]);
                out[dst + 2 * d_in + d_c..dst + pack_d].copy_from_slice(&dv[sc..sc + d_c]);
            }
        }
        (Buf::from_slice(&out), pack_d)
    } else {
        let pack_d = 2 * d_in;
        let mut out = vec![0.0f32; batch * t_coarse * pack_d];
        for b in 0..batch {
            for j in 0..t_coarse {
                let dst = (b * t_coarse + j) * pack_d;
                let s0 = (b * t_fine + 2 * j) * d_in;
                let s1 = (b * t_fine + 2 * j + 1) * d_in;
                out[dst..dst + d_in].copy_from_slice(&hv[s0..s0 + d_in]);
                out[dst + d_in..dst + 2 * d_in].copy_from_slice(&hv[s1..s1 + d_in]);
            }
        }
        (Buf::from_slice(&out), pack_d)
    }
}

fn pack_pairs_with_carrier_bwd(
    dpacked: &Buf,
    has_car: Option<usize>,
    batch: usize,
    t_coarse: usize,
    d_in: usize,
) -> (Buf, Option<(Buf, Buf)>) {
    let t_fine = 2 * t_coarse;
    let dp = dpacked.to_vec();
    let mut dh = vec![0.0f32; batch * t_fine * d_in];
    if let Some(d_c) = has_car {
        let pack_d = 2 * d_in + 2 * d_c;
        let mut dc = vec![0.0f32; batch * t_coarse * d_c];
        let mut dd = vec![0.0f32; batch * t_coarse * d_c];
        for b in 0..batch {
            for j in 0..t_coarse {
                let src = (b * t_coarse + j) * pack_d;
                let d0 = (b * t_fine + 2 * j) * d_in;
                let d1 = (b * t_fine + 2 * j + 1) * d_in;
                let sc = (b * t_coarse + j) * d_c;
                dh[d0..d0 + d_in].copy_from_slice(&dp[src..src + d_in]);
                dh[d1..d1 + d_in].copy_from_slice(&dp[src + d_in..src + 2 * d_in]);
                dc[sc..sc + d_c].copy_from_slice(&dp[src + 2 * d_in..src + 2 * d_in + d_c]);
                dd[sc..sc + d_c].copy_from_slice(&dp[src + 2 * d_in + d_c..src + pack_d]);
            }
        }
        (Buf::from_slice(&dh), Some((Buf::from_slice(&dc), Buf::from_slice(&dd))))
    } else {
        let pack_d = 2 * d_in;
        for b in 0..batch {
            for j in 0..t_coarse {
                let src = (b * t_coarse + j) * pack_d;
                let d0 = (b * t_fine + 2 * j) * d_in;
                let d1 = (b * t_fine + 2 * j + 1) * d_in;
                dh[d0..d0 + d_in].copy_from_slice(&dp[src..src + d_in]);
                dh[d1..d1 + d_in].copy_from_slice(&dp[src + d_in..src + 2 * d_in]);
            }
        }
        (Buf::from_slice(&dh), None)
    }
}

// =============================================================================
// Causal Fast-Weight Delta-Rule Block (CUDA ds11_deltaflow_fwd + SwiGLU FFN)
// =============================================================================

struct FastWeightBlock {
    dim: usize,
    n_heads: usize,
    head_dim: usize,
    ffn_dim: usize,

    norm1: Param,
    w_qkv: Param,
    conv_w: Param,
    w_alpha: Param,
    b_alpha: Param,
    w_beta: Param,
    b_beta: Param,
    out_norm: Param,
    w_gate: Param,
    w_out: Param,

    norm2: Param,
    w_ffn12: Param,
    w_ffn3: Param,
}

struct FastWeightTape {
    x_in: Buf,
    h1: Buf,
    qkv_lin: Buf,
    q_pre: Buf,
    k_pre: Buf,
    v_pre: Buf,
    q_norm: Buf,
    q_inv: Buf,
    k_norm: Buf,
    k_inv: Buf,
    alpha: Buf,
    beta: Buf,
    df_out: backend::DeltaFlowV11Out,
    o_norm: Buf,
    g_out: Buf,
    o_gated: Buf,
    x_mid: Buf,
    h2: Buf,
    ffn_ab: Buf,
    ffn_act: Buf,
}

impl FastWeightBlock {
    fn new(dim: usize, n_heads: usize, ffn_dim: usize, rng: &mut Rng) -> Self {
        let head_dim = dim / n_heads;
        assert!(head_dim == 32 || head_dim == 64, "FastWeightBlock uses CUDA DeltaFlow hd in {{32, 64}}");
        let std = 0.8 / (dim as f32).sqrt();
        let std_ffn = 0.8 / (ffn_dim as f32).sqrt();
        Self {
            dim,
            n_heads,
            head_dim,
            ffn_dim,
            norm1: Param::new(Buf::from_slice(&vec![1.0; dim]), 0.0),
            w_qkv: Param::new(rng.normal_buf(3 * dim * dim, std), 1.0),
            conv_w: Param::new(rng.normal_buf(4 * 3 * dim, 0.15), 0.0),
            w_alpha: Param::new(rng.normal_buf(n_heads * dim, std), 1.0),
            b_alpha: Param::new(Buf::from_slice(&vec![3.8; n_heads]), 0.0),
            w_beta: Param::new(rng.normal_buf(n_heads * dim, std), 1.0),
            b_beta: Param::new(Buf::from_slice(&vec![-0.2; n_heads]), 0.0),
            out_norm: Param::new(Buf::from_slice(&vec![1.0; head_dim]), 0.0),
            w_gate: Param::new(rng.normal_buf(dim * dim, std), 1.0),
            w_out: Param::new(rng.normal_buf(dim * dim, std * 0.5), 1.0),
            norm2: Param::new(Buf::from_slice(&vec![1.0; dim]), 0.0),
            w_ffn12: Param::new(rng.normal_buf(2 * ffn_dim * dim, std), 1.0),
            w_ffn3: Param::new(rng.normal_buf(dim * ffn_dim, std_ffn * 0.5), 1.0),
        }
    }

    fn num_params(&self) -> usize {
        self.norm1.w.len()
            + self.w_qkv.w.len()
            + self.conv_w.w.len()
            + self.w_alpha.w.len()
            + self.b_alpha.w.len()
            + self.w_beta.w.len()
            + self.b_beta.w.len()
            + self.out_norm.w.len()
            + self.w_gate.w.len()
            + self.w_out.w.len()
            + self.norm2.w.len()
            + self.w_ffn12.w.len()
            + self.w_ffn3.w.len()
    }

    fn zero_grad(&mut self) {
        self.norm1.zero_grad();
        self.w_qkv.zero_grad();
        self.conv_w.zero_grad();
        self.w_alpha.zero_grad();
        self.b_alpha.zero_grad();
        self.w_beta.zero_grad();
        self.b_beta.zero_grad();
        self.out_norm.zero_grad();
        self.w_gate.zero_grad();
        self.w_out.zero_grad();
        self.norm2.zero_grad();
        self.w_ffn12.zero_grad();
        self.w_ffn3.zero_grad();
    }

    fn collect_grad_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.norm1.g);
        out.push(&self.w_qkv.g);
        out.push(&self.conv_w.g);
        out.push(&self.w_alpha.g);
        out.push(&self.b_alpha.g);
        out.push(&self.w_beta.g);
        out.push(&self.b_beta.g);
        out.push(&self.out_norm.g);
        out.push(&self.w_gate.g);
        out.push(&self.w_out.g);
        out.push(&self.norm2.g);
        out.push(&self.w_ffn12.g);
        out.push(&self.w_ffn3.g);
    }

    fn step_opt(&mut self, lr: f32, wd: f32, step: usize, gscale: f32) {
        self.norm1.step(lr, wd, step, gscale);
        self.w_qkv.step(lr, wd, step, gscale);
        self.conv_w.step(lr, wd, step, gscale);
        self.w_alpha.step(lr, wd, step, gscale);
        self.b_alpha.step(lr, wd, step, gscale);
        self.w_beta.step(lr, wd, step, gscale);
        self.b_beta.step(lr, wd, step, gscale);
        self.out_norm.step(lr, wd, step, gscale);
        self.w_gate.step(lr, wd, step, gscale);
        self.w_out.step(lr, wd, step, gscale);
        self.norm2.step(lr, wd, step, gscale);
        self.w_ffn12.step(lr, wd, step, gscale);
        self.w_ffn3.step(lr, wd, step, gscale);
    }

    /// If `residual_on_input` is true, returns `x + delta(x)`; otherwise returns pure refinement delta `delta(x)`
    /// (used for `R_bot(RMSNorm(B + Z_r))` in `Z_{r+1} = Z_r + R_bot(RMSNorm(B + Z_r))`).
    fn forward(
        &self,
        x: &Buf,
        batch: usize,
        seq_len: usize,
        residual_on_input: bool,
    ) -> (Buf, FastWeightTape) {
        let rows = batch * seq_len;
        let d = self.dim;
        let h = self.n_heads;
        let hd = self.head_dim;

        let h1 = backend::rmsnorm(x, &self.norm1.w, rows, d, 1e-5);
        let qkv_lin = backend::linear(&h1, &self.w_qkv.w, rows, d, 3 * d);
        let qkv_conv = backend::canon4_fwd_batched(&qkv_lin, &self.conv_w.w, batch, seq_len, 3 * d);
        let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv_conv, rows, d);

        let (q_norm, q_inv) = backend::l2_norm_hd_fwd(&q_pre, rows * h, hd, 1e-5);
        let (k_norm, k_inv) = backend::l2_norm_hd_fwd(&k_pre, rows * h, hd, 1e-5);

        let a_lin = backend::linear(&h1, &self.w_alpha.w, rows, d, h);
        let alpha = backend::sigmoid_bias(&a_lin, &self.b_alpha.w, rows, h);
        let b_lin = backend::linear(&h1, &self.w_beta.w, rows, d, h);
        let beta = backend::sigmoid_bias(&b_lin, &self.b_beta.w, rows, h);

        let df_out = backend::ds11_deltaflow_fwd(
            &q_norm, &k_norm, &v_pre, &alpha, &beta, None, None, batch, seq_len, h, hd,
        );

        let o_norm = backend::rmsnorm(&df_out.out, &self.out_norm.w, rows * h, hd, 1e-5);
        let g_out = backend::linear(&h1, &self.w_gate.w, rows, d, d);
        let o_gated = backend::mul_silu_fwd(&o_norm, &g_out);
        let attn_delta = backend::linear(&o_gated, &self.w_out.w, rows, d, d);

        let x_mid = backend::axpy(x, &attn_delta, 1.0);
        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, d, 1e-5);
        let ffn_ab = backend::linear(&h2, &self.w_ffn12.w, rows, d, 2 * self.ffn_dim);
        let ffn_act = backend::swiglu(&ffn_ab, rows, self.ffn_dim);
        let ffn_delta = backend::linear(&ffn_act, &self.w_ffn3.w, rows, self.ffn_dim, d);

        let out = if residual_on_input {
            backend::axpy(&x_mid, &ffn_delta, 1.0)
        } else {
            backend::axpy(&attn_delta, &ffn_delta, 1.0)
        };

        let tape = FastWeightTape {
            x_in: clone_buf(x),
            h1,
            qkv_lin,
            q_pre,
            k_pre,
            v_pre,
            q_norm,
            q_inv,
            k_norm,
            k_inv,
            alpha,
            beta,
            df_out,
            o_norm,
            g_out,
            o_gated,
            x_mid,
            h2,
            ffn_ab,
            ffn_act,
        };
        (out, tape)
    }

    fn backward(
        &mut self,
        dout: &Buf,
        tape: &FastWeightTape,
        batch: usize,
        seq_len: usize,
        residual_on_input: bool,
    ) -> Buf {
        let rows = batch * seq_len;
        let d = self.dim;
        let h = self.n_heads;
        let hd = self.head_dim;

        // FFN backward
        let dffn_act = backend::linear_backward(
            dout,
            &tape.ffn_act,
            &self.w_ffn3.w,
            &mut self.w_ffn3.g,
            rows,
            self.ffn_dim,
            d,
        );
        let dffn_ab = backend::swiglu_backward(&tape.ffn_ab, &dffn_act, rows, self.ffn_dim);
        let dh2 = backend::linear_backward(
            &dffn_ab,
            &tape.h2,
            &self.w_ffn12.w,
            &mut self.w_ffn12.g,
            rows,
            d,
            2 * self.ffn_dim,
        );
        let dx_mid_from_ffn = backend::rmsnorm_backward(
            &tape.x_mid,
            &self.norm2.w,
            &dh2,
            &mut self.norm2.g,
            rows,
            d,
            1e-5,
        );

        // If residual_on_input: out = x_mid + ffn_delta => dx_mid = dout + dx_mid_from_ffn, d_attn_delta = dx_mid
        // Else: out = attn_delta + ffn_delta, x_mid = x + attn_delta => d_attn_delta = dout + dx_mid_from_ffn, dx_skip = dx_mid_from_ffn
        let d_attn_delta = backend::axpy(dout, &dx_mid_from_ffn, 1.0);
        let dx_skip = if residual_on_input {
            clone_buf(&d_attn_delta)
        } else {
            dx_mid_from_ffn
        };

        let do_gated = backend::linear_backward(
            &d_attn_delta,
            &tape.o_gated,
            &self.w_out.w,
            &mut self.w_out.g,
            rows,
            d,
            d,
        );
        let (do_norm, dg_out) = backend::mul_silu_bwd(&tape.o_norm, &tape.g_out, &do_gated);
        let dh1_gate = backend::linear_backward(
            &dg_out,
            &tape.h1,
            &self.w_gate.w,
            &mut self.w_gate.g,
            rows,
            d,
            d,
        );
        let d_df_out = backend::rmsnorm_backward(
            &tape.df_out.out,
            &self.out_norm.w,
            &do_norm,
            &mut self.out_norm.g,
            rows * h,
            hd,
            1e-5,
        );

        let df_grads = backend::ds11_deltaflow_bwd(
            &tape.q_norm,
            &tape.k_norm,
            &tape.v_pre,
            &tape.alpha,
            &tape.beta,
            None,
            None,
            &tape.df_out.s_ckpt,
            &tape.df_out.res_norm,
            &d_df_out,
            None,
            None,
            None,
            None,
            batch,
            seq_len,
            h,
            hd,
        );

        let da_lin = backend::sigmoid_bias_bwd(
            &tape.alpha,
            &df_grads.dalpha_sig,
            &mut self.b_alpha.g,
            rows,
            h,
        );
        let dh1_a = backend::linear_backward(
            &da_lin,
            &tape.h1,
            &self.w_alpha.w,
            &mut self.w_alpha.g,
            rows,
            d,
            h,
        );

        let db_lin = backend::sigmoid_bias_bwd(
            &tape.beta,
            &df_grads.dbeta_sig,
            &mut self.b_beta.g,
            rows,
            h,
        );
        let dh1_b = backend::linear_backward(
            &db_lin,
            &tape.h1,
            &self.w_beta.w,
            &mut self.w_beta.g,
            rows,
            d,
            h,
        );

        let dq_pre = backend::l2_norm_hd_bwd(&tape.q_norm, &tape.q_inv, &df_grads.dq, rows * h, hd);
        let dk_pre = backend::l2_norm_hd_bwd(&tape.k_norm, &tape.k_inv, &df_grads.dk, rows * h, hd);
        let dqkv_conv = backend::qkv_merge(&dq_pre, &dk_pre, &df_grads.dv, rows, d);
        let dqkv_lin = backend::canon4_bwd_batched(
            &tape.qkv_lin,
            &self.conv_w.w,
            &dqkv_conv,
            &mut self.conv_w.g,
            batch,
            seq_len,
            3 * d,
        );
        let dh1_qkv = backend::linear_backward(
            &dqkv_lin,
            &tape.h1,
            &self.w_qkv.w,
            &mut self.w_qkv.g,
            rows,
            d,
            3 * d,
        );

        let mut dh1 = backend::axpy(&dh1_qkv, &dh1_gate, 1.0);
        dh1 = backend::axpy(&dh1, &dh1_a, 1.0);
        dh1 = backend::axpy(&dh1, &dh1_b, 1.0);

        let dx_attn = backend::rmsnorm_backward(
            &tape.x_in,
            &self.norm1.w,
            &dh1,
            &mut self.norm1.g,
            rows,
            d,
            1e-5,
        );
        backend::axpy(&dx_skip, &dx_attn, 1.0)
    }
}

// =============================================================================
// Full Unified Byte-Level U-Net + Engram + DEEPMEM Model (2-Stage T -> T/2 -> T/4)
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramKind {
    None,
    MonolithicScalar,
    FactorBasisL1,
}

#[derive(Clone, Copy, Debug)]
pub struct DeepMemConfig {
    pub vocab_size: usize,
    pub carrier_bits: usize,
    pub d_local: usize,
    pub h_local: usize,
    pub d_mid: usize,
    pub h_mid: usize,
    pub d_bot: usize,
    pub h_bot: usize,
    pub engram_kind: EngramKind,
    pub use_deepmem_carrier: bool,
    pub r_bot_steps: usize, // 1 for standard single-pass bottleneck, 2 for DEEPMEM R=2 weight-shared refinement
}

pub struct DeepMemUNet {
    pub cfg: DeepMemConfig,
    w_emb: Param,
    mono_engram: Option<MonolithicEngram>,
    factor_engram: Option<FactorEngram>,

    enc_lvl0: FastWeightBlock,
    lift0: Option<CarrierLiftStage>,
    lift1: Option<CarrierLiftStage>,

    w_down0: Param, // [d_mid, 2*d_local (+ 2*d_c)]
    enc_lvl1: FastWeightBlock,
    w_down1: Param, // [d_bot, 2*d_mid (+ 2*d_c)]

    w_car_bot: Option<Param>, // [d_bot, 2*d_c] seeds Z_0 from top-level lossless carrier (C^(1), Delta^(1))
    bot_pre_norm: Param,      // [d_bot] RMSNorm(B + Z_r)
    r_bot: FastWeightBlock,   // Weight-shared across r = 0..R-1

    w_up1: Param,             // [2 * d_mid, d_bot] -> [p^(1)_L, p^(1)_R]
    w_car_dec1: Option<Param>,// [d_mid, 2*d_c] injects reconstructed (C_hat^(0), Delta^(0)) at T/2
    w_up0: Param,             // [2 * d_local, d_mid] -> [p^(0)_L, p^(0)_R]
    w_car_dec0: Option<Param>,// [d_local, d_c] injects reconstructed lossless K_hat^(0) at T

    dec_lvl0: FastWeightBlock,
    final_norm: Param,
    w_head: Param,
}

enum EngramTape {
    None,
    Mono(MonolithicEngramTape),
    Factor(FactorEngramTape),
}

pub struct DeepMemTape {
    tokens: Vec<usize>,
    engram_tape: EngramTape,
    enc0_tape: FastWeightTape,
    h_enc0: Buf,

    car_tapes: Option<(
        Buf,
        CarrierLiftTape,
        Buf,
        Buf,
        CarrierLiftTape,
        Buf,
        Buf,
        Buf, // packed top [C^(1), Delta^(1)]
        Buf, // packed mid [C_hat^(0), Delta^(0)]
        Buf, // reconstructed K_hat^(0)
    )>,

    packed0: Buf,
    pack0_dim: usize,
    enc1_tape: FastWeightTape,
    h_enc1: Buf,

    packed1: Buf,
    pack1_dim: usize,
    b_bot: Buf,

    bot_s_list: Vec<Buf>,
    bot_tapes: Vec<FastWeightTape>,
    z_final: Buf,

    y_mid: Buf,
    h_dec_in: Buf,
    dec0_tape: FastWeightTape,
    h_dec_out: Buf,
    h_final: Buf,
}

impl DeepMemUNet {
    pub fn new(cfg: DeepMemConfig, rng: &mut Rng) -> Self {
        let d_loc = cfg.d_local;
        let d_mid = cfg.d_mid;
        let d_bot = cfg.d_bot;
        let d_c = cfg.carrier_bits;

        // Dedicated deterministic sub-streams so Base U-Net, +Monolithic Engram, and +FactorEngram
        // share identical initial backbone weights (strictly controlled ablation!).
        let mut eng_rng = Rng::new(rng.state() ^ 0xE67A_5123_99AB_CDEF);
        let mut car_rng = Rng::new(rng.state() ^ 0xDEE9_4567_1122_3344);

        let (mono_engram, factor_engram) = match cfg.engram_kind {
            EngramKind::None => (None, None),
            // Exact iso-table budget at realistic collision/polysemy load:
            // Monolithic: 3 * 256 * 64 = 49,152 floats vs FactorEngram: 2 * 256 * 96 = 49,152 floats!
            EngramKind::MonolithicScalar => {
                (Some(MonolithicEngram::new(d_loc, 3, 256, &mut eng_rng)), None)
            }
            EngramKind::FactorBasisL1 => (
                None,
                Some(FactorEngram::new(d_loc, 96, 2, 256, 5e-4, &mut eng_rng)),
            ),
        };

        let pack0_d = if cfg.use_deepmem_carrier {
            2 * d_loc + 2 * d_c
        } else {
            2 * d_loc
        };
        let pack1_d = if cfg.use_deepmem_carrier {
            2 * d_mid + 2 * d_c
        } else {
            2 * d_mid
        };

        let (lift0, lift1, w_car_bot, w_car_dec1, w_car_dec0) = if cfg.use_deepmem_carrier {
            (
                Some(CarrierLiftStage::new(d_c, 16, 0.25, &mut car_rng)),
                Some(CarrierLiftStage::new(d_c, 16, 0.25, &mut car_rng)),
                Some(Param::new(
                    car_rng.normal_buf(d_bot * (2 * d_c), 0.3 / ((2 * d_c) as f32).sqrt()),
                    1.0,
                )),
                Some(Param::new(
                    car_rng.normal_buf(d_mid * (2 * d_c), 0.2 / ((2 * d_c) as f32).sqrt()),
                    1.0,
                )),
                Some(Param::new(
                    car_rng.normal_buf(d_loc * d_c, 0.2 / (d_c as f32).sqrt()),
                    1.0,
                )),
            )
        } else {
            (None, None, None, None, None)
        };

        Self {
            cfg,
            w_emb: Param::new(rng.normal_buf(cfg.vocab_size * d_loc, 0.08), 0.1),
            mono_engram,
            factor_engram,
            enc_lvl0: FastWeightBlock::new(d_loc, cfg.h_local, 2 * d_loc, rng),
            lift0,
            lift1,
            w_down0: Param::new(
                rng.normal_buf(d_mid * pack0_d, 0.8 / (pack0_d as f32).sqrt()),
                1.0,
            ),
            enc_lvl1: FastWeightBlock::new(d_mid, cfg.h_mid, 2 * d_mid, rng),
            w_down1: Param::new(
                rng.normal_buf(d_bot * pack1_d, 0.8 / (pack1_d as f32).sqrt()),
                1.0,
            ),
            w_car_bot,
            bot_pre_norm: Param::new(Buf::from_slice(&vec![1.0; d_bot]), 0.0),
            r_bot: FastWeightBlock::new(d_bot, cfg.h_bot, 2 * d_bot, rng),
            w_up1: Param::new(
                rng.normal_buf((2 * d_mid) * d_bot, 0.7 / (d_bot as f32).sqrt()),
                1.0,
            ),
            w_car_dec1,
            w_up0: Param::new(
                rng.normal_buf((2 * d_loc) * d_mid, 0.7 / (d_mid as f32).sqrt()),
                1.0,
            ),
            w_car_dec0,
            dec_lvl0: FastWeightBlock::new(d_loc, cfg.h_local, 2 * d_loc, rng),
            final_norm: Param::new(Buf::from_slice(&vec![1.0; d_loc]), 0.0),
            w_head: Param::new(
                rng.normal_buf(cfg.vocab_size * d_loc, 0.7 / (d_loc as f32).sqrt()),
                1.0,
            ),
        }
    }

    pub fn num_params(&self) -> usize {
        let mut n = self.w_emb.w.len()
            + self.enc_lvl0.num_params()
            + self.w_down0.w.len()
            + self.enc_lvl1.num_params()
            + self.w_down1.w.len()
            + self.bot_pre_norm.w.len()
            + self.r_bot.num_params()
            + self.w_up1.w.len()
            + self.w_up0.w.len()
            + self.dec_lvl0.num_params()
            + self.final_norm.w.len()
            + self.w_head.w.len();
        if let Some(m) = &self.mono_engram {
            n += m.num_params();
        }
        if let Some(f) = &self.factor_engram {
            n += f.num_params();
        }
        if let Some(l0) = &self.lift0 {
            n += l0.num_params();
        }
        if let Some(l1) = &self.lift1 {
            n += l1.num_params();
        }
        if let Some(p) = &self.w_car_bot {
            n += p.w.len();
        }
        if let Some(p) = &self.w_car_dec1 {
            n += p.w.len();
        }
        if let Some(p) = &self.w_car_dec0 {
            n += p.w.len();
        }
        n
    }

    pub fn zero_grad(&mut self) {
        self.w_emb.zero_grad();
        if let Some(m) = &mut self.mono_engram {
            m.zero_grad();
        }
        if let Some(f) = &mut self.factor_engram {
            f.zero_grad();
        }
        self.enc_lvl0.zero_grad();
        if let Some(l0) = &mut self.lift0 {
            l0.zero_grad();
        }
        if let Some(l1) = &mut self.lift1 {
            l1.zero_grad();
        }
        self.w_down0.zero_grad();
        self.enc_lvl1.zero_grad();
        self.w_down1.zero_grad();
        if let Some(p) = &mut self.w_car_bot {
            p.zero_grad();
        }
        self.bot_pre_norm.zero_grad();
        self.r_bot.zero_grad();
        self.w_up1.zero_grad();
        if let Some(p) = &mut self.w_car_dec1 {
            p.zero_grad();
        }
        self.w_up0.zero_grad();
        if let Some(p) = &mut self.w_car_dec0 {
            p.zero_grad();
        }
        self.dec_lvl0.zero_grad();
        self.final_norm.zero_grad();
        self.w_head.zero_grad();
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, step: usize) {
        let mut grefs = Vec::with_capacity(96);
        grefs.push(&self.w_emb.g);
        if let Some(m) = &self.mono_engram {
            m.collect_grad_refs(&mut grefs);
        }
        if let Some(f) = &self.factor_engram {
            f.collect_grad_refs(&mut grefs);
        }
        self.enc_lvl0.collect_grad_refs(&mut grefs);
        if let Some(l0) = &self.lift0 {
            l0.collect_grad_refs(&mut grefs);
        }
        if let Some(l1) = &self.lift1 {
            l1.collect_grad_refs(&mut grefs);
        }
        grefs.push(&self.w_down0.g);
        self.enc_lvl1.collect_grad_refs(&mut grefs);
        grefs.push(&self.w_down1.g);
        if let Some(p) = &self.w_car_bot {
            grefs.push(&p.g);
        }
        grefs.push(&self.bot_pre_norm.g);
        self.r_bot.collect_grad_refs(&mut grefs);
        grefs.push(&self.w_up1.g);
        if let Some(p) = &self.w_car_dec1 {
            grefs.push(&p.g);
        }
        grefs.push(&self.w_up0.g);
        if let Some(p) = &self.w_car_dec0 {
            grefs.push(&p.g);
        }
        self.dec_lvl0.collect_grad_refs(&mut grefs);
        grefs.push(&self.final_norm.g);
        grefs.push(&self.w_head.g);

        let gnorm = backend::global_grad_norm(&grefs, 1.0);
        let gscale = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 };

        self.w_emb.step(lr, wd, step, gscale);
        if let Some(m) = &mut self.mono_engram {
            m.step_opt(lr, wd, step, gscale);
        }
        if let Some(f) = &mut self.factor_engram {
            f.step_opt(lr, wd, step, gscale);
        }
        self.enc_lvl0.step_opt(lr, wd, step, gscale);
        if let Some(l0) = &mut self.lift0 {
            l0.step_opt(lr, wd, step, gscale);
        }
        if let Some(l1) = &mut self.lift1 {
            l1.step_opt(lr, wd, step, gscale);
        }
        self.w_down0.step(lr, wd, step, gscale);
        self.enc_lvl1.step_opt(lr, wd, step, gscale);
        self.w_down1.step(lr, wd, step, gscale);
        if let Some(p) = &mut self.w_car_bot {
            p.step(lr, wd, step, gscale);
        }
        self.bot_pre_norm.step(lr, wd, step, gscale);
        self.r_bot.step_opt(lr, wd, step, gscale);
        self.w_up1.step(lr, wd, step, gscale);
        if let Some(p) = &mut self.w_car_dec1 {
            p.step(lr, wd, step, gscale);
        }
        self.w_up0.step(lr, wd, step, gscale);
        if let Some(p) = &mut self.w_car_dec0 {
            p.step(lr, wd, step, gscale);
        }
        self.dec_lvl0.step_opt(lr, wd, step, gscale);
        self.final_norm.step(lr, wd, step, gscale);
        self.w_head.step(lr, wd, step, gscale);
    }

    pub fn forward(
        &self,
        tokens: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> (Buf, f32, DeepMemTape) {
        assert!(seq_len % 4 == 0, "DeepMemUNet 2-stage U-Net expects seq_len % 4 == 0");
        let rows0 = batch * seq_len;
        let t_mid = seq_len / 2;
        let rows1 = batch * t_mid;
        let t_bot = seq_len / 4;
        let rows2 = batch * t_bot;

        let d_loc = self.cfg.d_local;
        let d_mid = self.cfg.d_mid;
        let d_bot = self.cfg.d_bot;
        let d_c = self.cfg.carrier_bits;

        let x0 = backend::embed_lookup(&self.w_emb.w, tokens, d_loc);
        let (h_enc0, enc0_tape) = self.enc_lvl0.forward(&x0, batch, seq_len, true);

        // Multi-level lossless carrier forward & exact inverse lifting (T -> T/2 -> T/4 -> T/2 -> T)
        let car_tapes = if self.cfg.use_deepmem_carrier {
            let k0 = symbols_to_bipolar_carrier(tokens, d_c);
            let l0 = self.lift0.as_ref().unwrap();
            let l1 = self.lift1.as_ref().unwrap();
            let (c0, delta0, tp0) = l0.forward_lift(&k0, batch, seq_len);
            let (c1, delta1, tp1) = l1.forward_lift(&c0, batch, t_mid);

            // Exact lossless inverse lifting from bottleneck carrier (c1, delta1, delta0)
            let c0_hat = l1.inverse_lift(&c1, &delta1, batch, t_mid);
            let k0_hat = l0.inverse_lift(&c0_hat, &delta0, batch, seq_len);

            let top_cat = backend::concat_halves(&c1, &delta1, rows2, d_c);
            let mid_cat = backend::concat_halves(&c0_hat, &delta0, rows1, d_c);
            Some((k0, tp0, c0, delta0, tp1, c1, delta1, top_cat, mid_cat, k0_hat))
        } else {
            None
        };

        // Stage 0 -> Stage 1 (T -> T/2)
        let (packed0, pack0_dim) = if let Some((_, _, c0, d0, _, _, _, _, _, _)) = &car_tapes {
            pack_pairs_with_carrier_fwd(&h_enc0, Some((c0, d0, d_c)), batch, t_mid, d_loc)
        } else {
            pack_pairs_with_carrier_fwd(&h_enc0, None, batch, t_mid, d_loc)
        };
        let h1_in = backend::linear(&packed0, &self.w_down0.w, rows1, pack0_dim, d_mid);
        let (h_enc1, enc1_tape) = self.enc_lvl1.forward(&h1_in, batch, t_mid, true);

        // Stage 1 -> Bottleneck Stage 2 (T/2 -> T/4)
        let (packed1, pack1_dim) = if let Some((_, _, _, _, _, c1, d1, _, _, _)) = &car_tapes {
            pack_pairs_with_carrier_fwd(&h_enc1, Some((c1, d1, d_c)), batch, t_bot, d_mid)
        } else {
            pack_pairs_with_carrier_fwd(&h_enc1, None, batch, t_bot, d_mid)
        };
        let b_bot = backend::linear(&packed1, &self.w_down1.w, rows2, pack1_dim, d_bot);

        // R-step Weight-Shared Fast-Weight Bottleneck Refinement: Z_{r+1} = Z_r + R_bot(RMSNorm(B + Z_r))
        let mut z_cur = if let (Some(w_cb), Some((_, _, _, _, _, _, _, top_cat, _, _))) =
            (&self.w_car_bot, &car_tapes)
        {
            backend::linear(top_cat, &w_cb.w, rows2, 2 * d_c, d_bot)
        } else {
            Buf::zeros(rows2 * d_bot)
        };

        let mut bot_s_list = Vec::with_capacity(self.cfg.r_bot_steps);
        let mut bot_tapes = Vec::with_capacity(self.cfg.r_bot_steps);
        for _r in 0..self.cfg.r_bot_steps {
            let s_r = backend::axpy(&b_bot, &z_cur, 1.0);
            let n_r = backend::rmsnorm(&s_r, &self.bot_pre_norm.w, rows2, d_bot, 1e-5);
            let (delta_r, tp_r) = self.r_bot.forward(&n_r, batch, t_bot, false);
            z_cur = backend::axpy(&z_cur, &delta_r, 1.0);
            bot_s_list.push(s_r);
            bot_tapes.push(tp_r);
        }

        // Strictly causal shifted super-resolution unpacking 1: T/4 -> T/2
        let p1_lr = backend::linear(&z_cur, &self.w_up1.w, rows2, d_bot, 2 * d_mid);
        let u1 = causal_shifted_unpack_fwd(&p1_lr, batch, t_bot, d_mid);
        let mut y_mid = backend::axpy(&h_enc1, &u1, 1.0);
        if let (Some(w_cd1), Some((_, _, _, _, _, _, _, _, mid_cat, _))) =
            (&self.w_car_dec1, &car_tapes)
        {
            let car_mid_feat = backend::linear(mid_cat, &w_cd1.w, rows1, 2 * d_c, d_mid);
            y_mid = backend::axpy(&y_mid, &car_mid_feat, 1.0);
        }

        // Strictly causal shifted super-resolution unpacking 0: T/2 -> T
        let p0_lr = backend::linear(&y_mid, &self.w_up0.w, rows1, d_mid, 2 * d_loc);
        let u0 = causal_shifted_unpack_fwd(&p0_lr, batch, t_mid, d_loc);
        let mut h_dec_in = backend::axpy(&h_enc0, &u0, 1.0);
        if let (Some(w_cd0), Some((_, _, _, _, _, _, _, _, _, k0_hat))) =
            (&self.w_car_dec0, &car_tapes)
        {
            let car0_feat = backend::linear(k0_hat, &w_cd0.w, rows0, d_c, d_loc);
            h_dec_in = backend::axpy(&h_dec_in, &car0_feat, 1.0);
        }

        let (h_dec_raw, dec0_tape) = self.dec_lvl0.forward(&h_dec_in, batch, seq_len, true);
        // Apply contextualized Engram / FactorEngram AFTER causal encoder + U-Net + decoder context propagation
        // so query q_t = RMSNorm(W_Q h_t) carries full causal domain context for basis-level polysemy disambiguation!
        let (h_dec_out, aux_l1, engram_tape) = match (&self.mono_engram, &self.factor_engram) {
            (Some(m), None) => {
                let (o, tp) = m.forward(&h_dec_raw, tokens, batch, seq_len);
                (o, 0.0, EngramTape::Mono(tp))
            }
            (None, Some(f)) => {
                let (o, l1, _sp, tp) = f.forward(&h_dec_raw, tokens, batch, seq_len);
                (o, l1, EngramTape::Factor(tp))
            }
            _ => (h_dec_raw, 0.0, EngramTape::None),
        };
        let h_final = backend::rmsnorm(&h_dec_out, &self.final_norm.w, rows0, d_loc, 1e-5);
        let logits = backend::linear(&h_final, &self.w_head.w, rows0, d_loc, self.cfg.vocab_size);

        let tape = DeepMemTape {
            tokens: tokens.to_vec(),
            engram_tape,
            enc0_tape,
            h_enc0,
            car_tapes,
            packed0,
            pack0_dim,
            enc1_tape,
            h_enc1,
            packed1,
            pack1_dim,
            b_bot,
            bot_s_list,
            bot_tapes,
            z_final: z_cur,
            y_mid,
            h_dec_in,
            dec0_tape,
            h_dec_out,
            h_final,
        };
        (logits, aux_l1, tape)
    }

    pub fn backward(&mut self, dlogits: &Buf, tape: &DeepMemTape, batch: usize, seq_len: usize) {
        let rows0 = batch * seq_len;
        let t_mid = seq_len / 2;
        let rows1 = batch * t_mid;
        let t_bot = seq_len / 4;
        let rows2 = batch * t_bot;

        let d_loc = self.cfg.d_local;
        let d_mid = self.cfg.d_mid;
        let d_bot = self.cfg.d_bot;
        let d_c = self.cfg.carrier_bits;

        let dh_final = backend::linear_backward(
            dlogits,
            &tape.h_final,
            &self.w_head.w,
            &mut self.w_head.g,
            rows0,
            d_loc,
            self.cfg.vocab_size,
        );
        let dh_dec_out = backend::rmsnorm_backward(
            &tape.h_dec_out,
            &self.final_norm.w,
            &dh_final,
            &mut self.final_norm.g,
            rows0,
            d_loc,
            1e-5,
        );
        let dh_dec_raw = match (&mut self.mono_engram, &mut self.factor_engram, &tape.engram_tape) {
            (Some(m), None, EngramTape::Mono(tp)) => m.backward(&dh_dec_out, tp, batch, seq_len),
            (None, Some(f), EngramTape::Factor(tp)) => f.backward(&dh_dec_out, tp, batch, seq_len),
            _ => dh_dec_out,
        };
        let dh_dec_in = self.dec_lvl0.backward(&dh_dec_raw, &tape.dec0_tape, batch, seq_len, true);

        // h_dec_in = h_enc0 + u0 (+ car0_feat)
        let mut dh_enc0 = clone_buf(&dh_dec_in);
        if let (Some(w_cd0), Some((_, _, _, _, _, _, _, _, _, k0_hat))) =
            (&mut self.w_car_dec0, &tape.car_tapes)
        {
            // Note: k0_hat == k0 identically by exact algebraic lifting invertibility (dk0_hat wrt P/U is 0)
            let _ = backend::linear_backward(
                &dh_dec_in,
                k0_hat,
                &w_cd0.w,
                &mut w_cd0.g,
                rows0,
                d_c,
                d_loc,
            );
        }

        // u0 = causal_shifted_unpack_fwd(p0_lr), p0_lr = linear(y_mid, w_up0)
        let dp0_lr = causal_shifted_unpack_bwd(&dh_dec_in, batch, t_mid, d_loc);
        let dy_mid = backend::linear_backward(
            &dp0_lr,
            &tape.y_mid,
            &self.w_up0.w,
            &mut self.w_up0.g,
            rows1,
            d_mid,
            2 * d_loc,
        );

        // y_mid = h_enc1 + u1 (+ car_mid_feat where mid_cat == [c0, delta0])
        let mut dh_enc1 = clone_buf(&dy_mid);
        let mut dc0_acc = if self.cfg.use_deepmem_carrier {
            Some(Buf::zeros(rows1 * d_c))
        } else {
            None
        };
        let mut dd0_acc = if self.cfg.use_deepmem_carrier {
            Some(Buf::zeros(rows1 * d_c))
        } else {
            None
        };

        if let (Some(w_cd1), Some((_, _, _, _, _, _, _, _, mid_cat, _))) =
            (&mut self.w_car_dec1, &tape.car_tapes)
        {
            let dmid_cat = backend::linear_backward(
                &dy_mid,
                mid_cat,
                &w_cd1.w,
                &mut w_cd1.g,
                rows1,
                2 * d_c,
                d_mid,
            );
            let (dc0_m, dd0_m) = backend::split_halves(&dmid_cat, rows1, d_c);
            dc0_acc = Some(backend::axpy(dc0_acc.as_ref().unwrap(), &dc0_m, 1.0));
            dd0_acc = Some(backend::axpy(dd0_acc.as_ref().unwrap(), &dd0_m, 1.0));
        }

        // u1 = causal_shifted_unpack_fwd(p1_lr), p1_lr = linear(z_final, w_up1)
        let dp1_lr = causal_shifted_unpack_bwd(&dy_mid, batch, t_bot, d_mid);
        let mut dz = backend::linear_backward(
            &dp1_lr,
            &tape.z_final,
            &self.w_up1.w,
            &mut self.w_up1.g,
            rows2,
            d_bot,
            2 * d_mid,
        );

        // Backward through R=2 weight-shared bottleneck refinement: Z_{r+1} = Z_r + R_bot(RMSNorm(B + Z_r))
        let mut db_bot = Buf::zeros(rows2 * d_bot);
        for r in (0..self.cfg.r_bot_steps).rev() {
            let d_delta_r = clone_buf(&dz);
            let dn_r = self.r_bot.backward(&d_delta_r, &tape.bot_tapes[r], batch, t_bot, false);
            let ds_r = backend::rmsnorm_backward(
                &tape.bot_s_list[r],
                &self.bot_pre_norm.w,
                &dn_r,
                &mut self.bot_pre_norm.g,
                rows2,
                d_bot,
                1e-5,
            );
            db_bot = backend::axpy(&db_bot, &ds_r, 1.0);
            dz = backend::axpy(&dz, &ds_r, 1.0);
        }

        let mut dc1_acc = if self.cfg.use_deepmem_carrier {
            Some(Buf::zeros(rows2 * d_c))
        } else {
            None
        };
        let mut dd1_acc = if self.cfg.use_deepmem_carrier {
            Some(Buf::zeros(rows2 * d_c))
        } else {
            None
        };

        if let (Some(w_cb), Some((_, _, _, _, _, _, _, top_cat, _, _))) =
            (&mut self.w_car_bot, &tape.car_tapes)
        {
            let dtop_cat = backend::linear_backward(
                &dz,
                top_cat,
                &w_cb.w,
                &mut w_cb.g,
                rows2,
                2 * d_c,
                d_bot,
            );
            let (dc1_z, dd1_z) = backend::split_halves(&dtop_cat, rows2, d_c);
            dc1_acc = Some(backend::axpy(dc1_acc.as_ref().unwrap(), &dc1_z, 1.0));
            dd1_acc = Some(backend::axpy(dd1_acc.as_ref().unwrap(), &dd1_z, 1.0));
        }

        // Stage 1 -> Stage 2 downsample backward
        let dpacked1 = backend::linear_backward(
            &db_bot,
            &tape.packed1,
            &self.w_down1.w,
            &mut self.w_down1.g,
            rows2,
            tape.pack1_dim,
            d_bot,
        );
        let (dh1_down, dcar1_opt) = pack_pairs_with_carrier_bwd(
            &dpacked1,
            if self.cfg.use_deepmem_carrier { Some(d_c) } else { None },
            batch,
            t_bot,
            d_mid,
        );
        dh_enc1 = backend::axpy(&dh_enc1, &dh1_down, 1.0);
        if let Some((dc1_p, dd1_p)) = dcar1_opt {
            dc1_acc = Some(backend::axpy(dc1_acc.as_ref().unwrap(), &dc1_p, 1.0));
            dd1_acc = Some(backend::axpy(dd1_acc.as_ref().unwrap(), &dd1_p, 1.0));
        }

        let dh1_in = self.enc_lvl1.backward(&dh_enc1, &tape.enc1_tape, batch, t_mid, true);

        // Stage 0 -> Stage 1 downsample backward
        let dpacked0 = backend::linear_backward(
            &dh1_in,
            &tape.packed0,
            &self.w_down0.w,
            &mut self.w_down0.g,
            rows1,
            tape.pack0_dim,
            d_mid,
        );
        let (dh0_down, dcar0_opt) = pack_pairs_with_carrier_bwd(
            &dpacked0,
            if self.cfg.use_deepmem_carrier { Some(d_c) } else { None },
            batch,
            t_mid,
            d_loc,
        );
        dh_enc0 = backend::axpy(&dh_enc0, &dh0_down, 1.0);
        if let Some((dc0_p, dd0_p)) = dcar0_opt {
            dc0_acc = Some(backend::axpy(dc0_acc.as_ref().unwrap(), &dc0_p, 1.0));
            dd0_acc = Some(backend::axpy(dd0_acc.as_ref().unwrap(), &dd0_p, 1.0));
        }

        // Backward through multi-level learned lifting stages (P_1, U_1) and (P_0, U_0)
        if let Some((_, tp0, _, _, tp1, _, _, _, _, _)) = &tape.car_tapes {
            let dc0_from_l1 = self.lift1.as_mut().unwrap().backward_lift(
                dc1_acc.as_ref().unwrap(),
                dd1_acc.as_ref().unwrap(),
                tp1,
                batch,
                t_mid,
            );
            let dc0_tot = backend::axpy(dc0_acc.as_ref().unwrap(), &dc0_from_l1, 1.0);
            let _dk0 = self.lift0.as_mut().unwrap().backward_lift(
                &dc0_tot,
                dd0_acc.as_ref().unwrap(),
                tp0,
                batch,
                seq_len,
            );
        }

        let dx0 = self.enc_lvl0.backward(&dh_enc0, &tape.enc0_tape, batch, seq_len, true);
        backend::embed_backward(&dx0, &tape.tokens, &mut self.w_emb.g, d_loc);
    }
}

// =============================================================================
// 4. Causal k=1 Lookahead H-Net Cosine Boundary Predictor (arXiv:2610.22071)
// =============================================================================

struct CausalK1BoundaryPredictor {
    dim: usize,
    bnd_dim: usize,
    enc: StreamEncoding,

    w_emb: Param,   // [512, dim]
    conv1: Param,   // [4 * dim]
    norm1: Param,   // [dim]
    w_mlp12: Param, // [2 * dim, dim]
    w_mlp3: Param,  // [dim, dim]
    conv2: Param,   // [4 * dim]
    norm2: Param,   // [dim]
    w_f: Param,     // [bnd_dim, dim] left state f(h_i)
    w_g: Param,     // [bnd_dim, dim] 1-symbol lookahead state g(h_{i+1})
}

struct BndPredTape {
    tokens: Vec<usize>,
    c1: Buf,
    h1: Buf,
    n1: Buf,
    mlp_ab: Buf,
    mlp_act: Buf,
    h2: Buf,
    c2: Buf,
    h3: Buf,
    h_out: Buf,
    f_raw: Buf,
    f_norm: Buf,
    f_inv: Buf,
    g_raw: Buf,
    g_norm: Buf,
    g_inv: Buf,
    can_bound: Vec<bool>,
    probs: Vec<f32>,
}

impl CausalK1BoundaryPredictor {
    fn new(dim: usize, bnd_dim: usize, enc: StreamEncoding, rng: &mut Rng) -> Self {
        let std = 0.8 / (dim as f32).sqrt();
        Self {
            dim,
            bnd_dim,
            enc,
            w_emb: Param::new(rng.normal_buf(UBE_VOCAB * dim, 0.12), 0.1),
            conv1: Param::new(rng.normal_buf(4 * dim, 0.2), 0.0),
            norm1: Param::new(Buf::from_slice(&vec![1.0; dim]), 0.0),
            w_mlp12: Param::new(rng.normal_buf(2 * dim * dim, std), 1.0),
            w_mlp3: Param::new(rng.normal_buf(dim * dim, std * 0.5), 1.0),
            conv2: Param::new(rng.normal_buf(4 * dim, 0.2), 0.0),
            norm2: Param::new(Buf::from_slice(&vec![1.0; dim]), 0.0),
            w_f: Param::new(rng.normal_buf(bnd_dim * dim, std), 1.0),
            w_g: Param::new(rng.normal_buf(bnd_dim * dim, std), 1.0),
        }
    }

    fn zero_grad(&mut self) {
        self.w_emb.zero_grad();
        self.conv1.zero_grad();
        self.norm1.zero_grad();
        self.w_mlp12.zero_grad();
        self.w_mlp3.zero_grad();
        self.conv2.zero_grad();
        self.norm2.zero_grad();
        self.w_f.zero_grad();
        self.w_g.zero_grad();
    }

    fn step_opt(&mut self, lr: f32, wd: f32, step: usize) {
        let grefs = [
            &self.w_emb.g,
            &self.conv1.g,
            &self.norm1.g,
            &self.w_mlp12.g,
            &self.w_mlp3.g,
            &self.conv2.g,
            &self.norm2.g,
            &self.w_f.g,
            &self.w_g.g,
        ];
        let gnorm = backend::global_grad_norm(&grefs, 1.0);
        let gscale = if gnorm > 1.0 { 1.0 / gnorm } else { 1.0 };
        self.w_emb.step(lr * 1.5, wd, step, gscale);
        self.conv1.step(lr, wd, step, gscale);
        self.norm1.step(lr, wd, step, gscale);
        self.w_mlp12.step(lr, wd, step, gscale);
        self.w_mlp3.step(lr, wd, step, gscale);
        self.conv2.step(lr, wd, step, gscale);
        self.norm2.step(lr, wd, step, gscale);
        self.w_f.step(lr, wd, step, gscale);
        self.w_g.step(lr, wd, step, gscale);
    }

    fn forward(&self, tokens: &[usize], batch: usize, seq_len: usize) -> BndPredTape {
        let rows = batch * seq_len;
        let d = self.dim;
        let bd = self.bnd_dim;

        // Strictly causal symbol encoder: h_t depends ONLY on tokens[0..=t]
        let x0 = backend::embed_lookup(&self.w_emb.w, tokens, d);
        let c1 = backend::canon4_fwd_batched(&x0, &self.conv1.w, batch, seq_len, d);
        let h1 = backend::axpy(&x0, &silu_fwd(&c1), 1.0);

        let n1 = backend::rmsnorm(&h1, &self.norm1.w, rows, d, 1e-5);
        let mlp_ab = backend::linear(&n1, &self.w_mlp12.w, rows, d, 2 * d);
        let mlp_act = backend::swiglu(&mlp_ab, rows, d);
        let mlp_out = backend::linear(&mlp_act, &self.w_mlp3.w, rows, d, d);
        let h2 = backend::axpy(&h1, &mlp_out, 1.0);

        let c2 = backend::canon4_fwd_batched(&h2, &self.conv2.w, batch, seq_len, d);
        let h3 = backend::axpy(&h2, &silu_fwd(&c2), 1.0);
        let h_out = backend::rmsnorm(&h3, &self.norm2.w, rows, d, 1e-5);

        let f_raw = backend::linear(&h_out, &self.w_f.w, rows, d, bd);
        let g_raw = backend::linear(&h_out, &self.w_g.w, rows, d, bd);
        let (f_norm, f_inv) = backend::l2_norm_hd_fwd(&f_raw, rows, bd, 1e-5);
        let (g_norm, g_inv) = backend::l2_norm_hd_fwd(&g_raw, rows, bd, 1e-5);

        // Deterministic scalar-interior mask + k=1 lookahead cosine predictor:
        // p_i = 0.5 * (1 - cos(f(h_i), g(h_{i+1}))) when can_bound[i] else 0.0
        let fv = f_norm.to_vec();
        let gv = g_norm.to_vec();
        let mut can_bound = vec![false; rows];
        let mut probs = vec![0.0f32; rows];
        for b in 0..batch {
            let base = b * seq_len;
            let mask_b = causal_scalar_end_mask(&tokens[base..base + seq_len], self.enc);
            for i in 0..seq_len {
                if i + 1 < seq_len && mask_b[i] {
                    can_bound[base + i] = true;
                    let fi = &fv[(base + i) * bd..(base + i + 1) * bd];
                    let gi1 = &gv[(base + i + 1) * bd..(base + i + 2) * bd];
                    let mut cos = 0.0f32;
                    for c in 0..bd {
                        cos += fi[c] * gi1[c];
                    }
                    probs[base + i] = (0.5 * (1.0 - cos)).clamp(1e-5, 1.0 - 1e-5);
                }
            }
        }

        BndPredTape {
            tokens: tokens.to_vec(),
            c1,
            h1,
            n1,
            mlp_ab,
            mlp_act,
            h2,
            c2,
            h3,
            h_out,
            f_raw,
            f_norm,
            f_inv,
            g_raw,
            g_norm,
            g_inv,
            can_bound,
            probs,
        }
    }

    fn backward_bce(&mut self, targets: &[u8], valid_mask: &[bool], tape: &BndPredTape, batch: usize, seq_len: usize) -> f32 {
        let rows = batch * seq_len;
        let d = self.dim;
        let bd = self.bnd_dim;
        let fv = tape.f_norm.to_vec();
        let gv = tape.g_norm.to_vec();

        let mut df_norm = vec![0.0f32; rows * bd];
        let mut dg_norm = vec![0.0f32; rows * bd];
        let mut active_cnt = 0usize;
        let mut loss_sum = 0.0f64;

        for idx in 0..rows {
            if tape.can_bound[idx] && valid_mask[idx] {
                active_cnt += 1;
            }
        }
        let inv_n = 1.0f32 / (active_cnt.max(1) as f32);

        for b in 0..batch {
            let base = b * seq_len;
            for i in 0..(seq_len.saturating_sub(1)) {
                let idx = base + i;
                if !tape.can_bound[idx] || !valid_mask[idx] {
                    continue;
                }
                let y = targets[idx] as f32;
                let p = tape.probs[idx];
                loss_sum += -(y as f64 * (p as f64).ln() + (1.0 - y as f64) * ((1.0 - p as f64)).ln());
                // dBCE/dp = (p - y) / (p * (1 - p)); dp/dcos = -0.5
                let dp = ((p - y) / (p * (1.0 - p)).max(1e-4)) * inv_n;
                let dcos = -0.5 * dp;
                for c in 0..bd {
                    df_norm[idx * bd + c] += dcos * gv[(idx + 1) * bd + c];
                    dg_norm[(idx + 1) * bd + c] += dcos * fv[idx * bd + c];
                }
            }
        }

        let df_raw = backend::l2_norm_hd_bwd(
            &tape.f_norm,
            &tape.f_inv,
            &Buf::from_slice(&df_norm),
            rows,
            bd,
        );
        let dg_raw = backend::l2_norm_hd_bwd(
            &tape.g_norm,
            &tape.g_inv,
            &Buf::from_slice(&dg_norm),
            rows,
            bd,
        );

        let dh_f = backend::linear_backward(
            &df_raw,
            &tape.h_out,
            &self.w_f.w,
            &mut self.w_f.g,
            rows,
            d,
            bd,
        );
        let dh_g = backend::linear_backward(
            &dg_raw,
            &tape.h_out,
            &self.w_g.w,
            &mut self.w_g.g,
            rows,
            d,
            bd,
        );
        let dh_out = backend::axpy(&dh_f, &dh_g, 1.0);

        let dh3 = backend::rmsnorm_backward(
            &tape.h3,
            &self.norm2.w,
            &dh_out,
            &mut self.norm2.g,
            rows,
            d,
            1e-5,
        );
        let dc2 = backend::silu_backward(&tape.c2, &dh3);
        let dh2_conv = backend::canon4_bwd_batched(
            &tape.h2,
            &self.conv2.w,
            &dc2,
            &mut self.conv2.g,
            batch,
            seq_len,
            d,
        );
        let dh2 = backend::axpy(&dh3, &dh2_conv, 1.0);

        let dmlp_act = backend::linear_backward(
            &dh2,
            &tape.mlp_act,
            &self.w_mlp3.w,
            &mut self.w_mlp3.g,
            rows,
            d,
            d,
        );
        let dmlp_ab = backend::swiglu_backward(&tape.mlp_ab, &dmlp_act, rows, d);
        let dn1 = backend::linear_backward(
            &dmlp_ab,
            &tape.n1,
            &self.w_mlp12.w,
            &mut self.w_mlp12.g,
            rows,
            d,
            2 * d,
        );
        let dh1_mlp = backend::rmsnorm_backward(
            &tape.h1,
            &self.norm1.w,
            &dn1,
            &mut self.norm1.g,
            rows,
            d,
            1e-5,
        );
        let dh1 = backend::axpy(&dh2, &dh1_mlp, 1.0);

        let x0 = backend::embed_lookup(&self.w_emb.w, &tape.tokens, d);
        let dc1 = backend::silu_backward(&tape.c1, &dh1);
        let dx0_conv = backend::canon4_bwd_batched(
            &x0,
            &self.conv1.w,
            &dc1,
            &mut self.conv1.g,
            batch,
            seq_len,
            d,
        );
        let dx0 = backend::axpy(&dh1, &dx0_conv, 1.0);
        backend::embed_backward(&dx0, &tape.tokens, &mut self.w_emb.g, d);

        (loss_sum as f32) * inv_n
    }
}

// =============================================================================
// 5. Verification Suite (`verify`)
// =============================================================================

#[derive(Clone, Debug)]
pub struct VerifyReport {
    pub ube_mismatches: usize,
    pub ube_be_mismatches: usize,
    pub ja_utf8_bytes: usize,
    pub ja_ube_symbols: usize,
    pub ja_compression_pct: f32,
    pub poly_hash_mismatches: usize,
    pub poly_hash_trials: usize,
    pub carrier_8bit_max_abs_diff: f32,
    pub carrier_9bit_max_abs_diff: f32,
    pub carrier_bit_mismatches: usize,
    pub deepmem_causality_max_prefix_diff: f32,
    pub factor_engram_grad_max_rel_err: f32,
    pub deepmem_grad_max_rel_err: f32,
}

#[inline]
fn snap_tf32(x: f32) -> f32 {
    f32::from_bits((x.to_bits().wrapping_add(0x1000)) & !0x1FFF)
}

fn check_param_fd<F>(
    name: &str,
    param_w: &mut Buf,
    ana_g: &Buf,
    indices: &[usize],
    eps: f32,
    tol: f32,
    mut eval_loss: F,
) -> f32
where
    F: FnMut(&Buf) -> f64,
{
    let mut base = param_w.to_vec();
    let ana = ana_g.to_vec();
    let mut max_rel = 0.0f32;
    for &idx in indices {
        if idx >= base.len() {
            continue;
        }
        let orig = base[idx];
        // Snap perturbed probe points to exact TF32 10-bit mantissa grid so CUDA 13 cuBLAS
        // CUBLAS_DEFAULT_MATH (TF32) introduces zero weight-quantization step error!
        let wp = snap_tf32(orig + eps);
        let wm = snap_tf32(orig - eps);
        let span = (wp as f64) - (wm as f64);

        base[idx] = wp;
        *param_w = Buf::from_slice(&base);
        let lp = eval_loss(param_w);

        base[idx] = wm;
        *param_w = Buf::from_slice(&base);
        let lm = eval_loss(param_w);

        base[idx] = orig;
        *param_w = Buf::from_slice(&base);

        let num = ((lp - lm) / span) as f32;
        let ag = ana[idx];
        let denom = ag.abs().max(num.abs()).max(5e-2);
        let rel = (ag - num).abs() / denom;
        if rel > max_rel {
            max_rel = rel;
        }
        assert!(
            rel < tol,
            "Gradcheck FAILED on {}[{}]: ana={:.6e}, num={:.6e}, rel_err={:.4e} >= tol {:.4e}",
            name, idx, ag, num, rel, tol
        );
    }
    max_rel
}

pub fn run_verify() -> VerifyReport {
    println!("==========================================================================");
    println!(" [Idea 5 Verify] UBE Bijectivity, Poly-Hash Equivalence, DEEPMEM & Grads");
    println!("==========================================================================");

    // Force strict IEEE-FP32 (disable TF32 / BF16 fast-GEMM approximations) for exact verification
    backend::set_tf32(false);

    // -------------------------------------------------------------------------
    // Test 1: UBE & UBE-BE Bijectivity + Japanese Symbol Compression Ratio
    // -------------------------------------------------------------------------
    let ja_sample = concat!(
        "日本語のトークナイザ不要言語モデルでは、ひらがな・カタカナ・漢字がすべて3バイトのUTF-8系列となる。",
        "低位バイト先行のUBE符号化は1シンボルの先読みだけで形態素境界と同一ページ漢字連接を識別する！",
        "高速な階層チャンク推論と可逆リフティング記憶により、多言語の圧縮率と境界予測精度を同時に改善します。"
    );
    let test_corpora = [
        ("ASCII_Code", "pub fn lift(e: f32, o: f32) -> (f32, f32) { (e + 0.5 * o, o - e) }\n\x00\x7F"),
        ("Latin_Greek_Cyrillic_2B", "Café naïve résumé Ωμέγα αβγδ Привет мир ñoño ÆØÅ"),
        ("Japanese_Kana_Kanji_3B", ja_sample),
        ("Indic_Devanagari_Thai_3B", "भारत विज्ञान संगणक प्रणाली भाषा गणित ภาษาไทย การเรียนรู้เชิงลึก"),
        ("Emoji_Supplementary_4B", "Rust🦀 + CUDA🚀 + DNA🧬 + Math 𝕏𝕐ℤ 𝄞𝄢 🔥✨"),
        ("Mixed_Multilingual_All", "EN/Code fn main() -> Café Ω 日本語かな漢字 भारत हिन्दी 🦀🚀🧬!"),
    ];

    let mut ube_mismatches = 0usize;
    let mut ube_be_mismatches = 0usize;
    for (_label, txt) in &test_corpora {
        let orig = txt.as_bytes();
        let ube_syms = encode_ube(txt);
        let ube_dec = decode_ube(&ube_syms).expect("decode_ube failed");
        if ube_dec != orig {
            ube_mismatches += orig
                .iter()
                .zip(ube_dec.iter())
                .filter(|(a, b)| a != b)
                .count()
                .max(1);
        }

        let ube_be_syms = encode_ube_be(txt);
        let ube_be_dec = decode_ube_be(&ube_be_syms).expect("decode_ube_be failed");
        if ube_be_dec != orig {
            ube_be_mismatches += orig
                .iter()
                .zip(ube_be_dec.iter())
                .filter(|(a, b)| a != b)
                .count()
                .max(1);
        }
        assert_eq!(
            ube_syms.len(),
            ube_be_syms.len(),
            "UBE and UBE-BE must have identical symbol length"
        );
    }

    let ja_utf8_bytes = ja_sample.len();
    let ja_ube_symbols = encode_ube(ja_sample).len();
    let ja_compression_pct = 100.0 * (1.0 - (ja_ube_symbols as f32) / (ja_utf8_bytes as f32));
    assert_eq!(ube_mismatches, 0, "UBE roundtrip had byte mismatches");
    assert_eq!(ube_be_mismatches, 0, "UBE-BE roundtrip had byte mismatches");
    assert!(
        (28.0..=35.0).contains(&ja_compression_pct),
        "Expected ~30-33% Japanese UBE symbol compression, got {:.2}%",
        ja_compression_pct
    );
    println!(
        "  [PASS 1/4] UBE & UBE-BE Bijectivity: ube_mismatches={}, ube_be_mismatches={} | JA UTF-8={}B -> UBE={} syms ({:.2}% compression)",
        ube_mismatches, ube_be_mismatches, ja_utf8_bytes, ja_ube_symbols, ja_compression_pct
    );

    // -------------------------------------------------------------------------
    // Test 2: Streaming Polynomial Hash Byte-Equivalence Across Arbitrary Splits
    // -------------------------------------------------------------------------
    let mut rng = Rng::new(20261212);
    let poly_corpus = format!(
        "{} | {} | {} | {}",
        test_corpora[0].1, test_corpora[2].1, test_corpora[3].1, test_corpora[4].1
    );
    let raw_bytes = poly_corpus.as_bytes();
    let ref_full_hash = poly_hash_bytes(raw_bytes);

    let mut ref_stream = PolyHashStream::new();
    ref_stream.push_token_bytes(raw_bytes);
    assert_eq!(ref_stream.acc, ref_full_hash);

    let mut poly_hash_mismatches = 0usize;
    let poly_hash_trials = 256usize;
    for trial in 0..poly_hash_trials {
        // Partition `raw_bytes` into two completely different random variable-length chunkings T_A and T_B
        let mut s_a = PolyHashStream::new();
        let mut s_b = PolyHashStream::new();
        let mut s_tok = PolyHashStream::new();

        let mut pos = 0usize;
        while pos < raw_bytes.len() {
            let len_a = if trial == 0 {
                1 // pure byte-level
            } else {
                ((rng.next_u64() as usize) % 11 + 1).min(raw_bytes.len() - pos)
            };
            let chunk = &raw_bytes[pos..pos + len_a];
            s_a.push_prehashed_chunk(poly_hash_bytes(chunk), chunk.len());
            s_tok.push_token_bytes(chunk);
            pos += len_a;
        }

        let mut pos_b = 0usize;
        while pos_b < raw_bytes.len() {
            let len_b = if trial == 0 {
                // Unicode scalar / UBE decoded chunking!
                let ch = poly_corpus[pos_b..].chars().next().unwrap();
                ch.len_utf8()
            } else {
                ((rng.next_u64() as usize) % 17 + 1).min(raw_bytes.len() - pos_b)
            };
            let chunk = &raw_bytes[pos_b..pos_b + len_b];
            s_b.push_prehashed_chunk(poly_hash_bytes(chunk), chunk.len());
            pos_b += len_b;
        }

        if s_a.acc != ref_full_hash || s_b.acc != ref_full_hash || s_tok.acc != ref_full_hash {
            poly_hash_mismatches += 1;
        }

        // Also verify every causal N-gram window (N = 1, 2, 3, 4) against direct substring poly_hash_bytes
        if trial < 4 {
            for t in 0..raw_bytes.len() {
                for n in 1..=4 {
                    let got = s_tok.window_hash_at(t, n);
                    if t + 1 >= n {
                        let direct = poly_hash_bytes(&raw_bytes[t + 1 - n..=t]);
                        if got != direct {
                            poly_hash_mismatches += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(poly_hash_mismatches, 0, "Polynomial hash byte-equivalence mismatch");
    println!(
        "  [PASS 2/4] Poly-Hash Byte-Equivalence: mismatches={} across {} arbitrary subword/UBE/byte splits & N=1..4 windows",
        poly_hash_mismatches, poly_hash_trials
    );

    // -------------------------------------------------------------------------
    // Test 3: DEEPMEM Multi-Level Learned Lifting Reconstruction & Exhaustive Causality
    // -------------------------------------------------------------------------
    let mut lift_rng = Rng::new(777_888);
    // 3-level learned lifting tower (T=64 -> 32 -> 16 -> 8) on 8-bit UTF-8 and 9-bit UBE carriers
    let stages_8: Vec<CarrierLiftStage> = (0..3)
        .map(|_| CarrierLiftStage::new(8, 24, 0.35, &mut lift_rng))
        .collect();
    let stages_9: Vec<CarrierLiftStage> = (0..3)
        .map(|_| CarrierLiftStage::new(9, 24, 0.35, &mut lift_rng))
        .collect();

    let batch_c = 4usize;
    let seq_c = 64usize;
    let toks_8: Vec<usize> = (0..(batch_c * seq_c))
        .map(|i| ((lift_rng.next_u64() as usize) + i * 37) & 0xFF)
        .collect();
    let toks_9: Vec<usize> = (0..(batch_c * seq_c))
        .map(|i| ((lift_rng.next_u64() as usize) + i * 73) & 0x1FF)
        .collect();

    let eval_tower = |toks: &[usize], bits: usize, stages: &[CarrierLiftStage]| -> (f32, usize) {
        let k0 = symbols_to_bipolar_carrier(toks, bits);
        let mut cur = clone_buf(&k0);
        let mut cur_t = seq_c;
        let mut deltas = Vec::with_capacity(stages.len());
        for st in stages {
            let (c, d, _) = st.forward_lift(&cur, batch_c, cur_t);
            deltas.push((d, cur_t));
            cur = c;
            cur_t /= 2;
        }
        for (st, (d, orig_t)) in stages.iter().rev().zip(deltas.iter().rev()) {
            cur = st.inverse_lift(&cur, d, batch_c, *orig_t);
        }
        let orig_v = k0.to_vec();
        let rec_v = cur.to_vec();
        let mut max_diff = 0.0f32;
        for (a, b) in orig_v.iter().zip(rec_v.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        let rec_syms = bipolar_carrier_to_symbols(&rec_v, bits);
        let bit_errs = toks
            .iter()
            .zip(rec_syms.iter())
            .filter(|(a, b)| a != b)
            .count();
        (max_diff, bit_errs)
    };

    let (carrier_8bit_max_abs_diff, errs8) = eval_tower(&toks_8, 8, &stages_8);
    let (carrier_9bit_max_abs_diff, errs9) = eval_tower(&toks_9, 9, &stages_9);
    let carrier_bit_mismatches = errs8 + errs9;
    assert!(
        carrier_8bit_max_abs_diff < 1e-5 && carrier_9bit_max_abs_diff < 1e-5 && carrier_bit_mismatches == 0,
        "DEEPMEM carrier invertibility failed: 8b={:.3e}, 9b={:.3e}, bit_errs={}",
        carrier_8bit_max_abs_diff,
        carrier_9bit_max_abs_diff,
        carrier_bit_mismatches
    );

    // Exhaustive future-perturbation causality check across EVERY position t in 0..T-1
    let mut c_rng = Rng::new(314159);
    let dm_caus_cfg = DeepMemConfig {
        vocab_size: 64,
        carrier_bits: 8,
        d_local: 32,
        h_local: 1,
        d_mid: 32,
        h_mid: 1,
        d_bot: 64,
        h_bot: 2,
        engram_kind: EngramKind::FactorBasisL1,
        use_deepmem_carrier: true,
        r_bot_steps: 2,
    };
    let dm_caus_model = DeepMemUNet::new(dm_caus_cfg, &mut c_rng);
    let b_caus = 2usize;
    let t_caus = 20usize; // divisible by 4, tests t % 4 in {0, 1, 2, 3}
    let base_toks: Vec<usize> = (0..(b_caus * t_caus))
        .map(|_| (c_rng.next_u64() as usize) % dm_caus_cfg.vocab_size)
        .collect();
    let (base_logits_buf, _, _) = dm_caus_model.forward(&base_toks, b_caus, t_caus);
    let base_logits = base_logits_buf.to_vec();

    let mut deepmem_causality_max_prefix_diff = 0.0f32;
    for cut_t in 0..(t_caus - 1) {
        // Perturb ALL future tokens strictly after `cut_t` (t > cut_t)
        let mut pert_toks = base_toks.clone();
        for b in 0..b_caus {
            for future_t in (cut_t + 1)..t_caus {
                let idx = b * t_caus + future_t;
                pert_toks[idx] = (pert_toks[idx] + 17 + future_t * 3) % dm_caus_cfg.vocab_size;
            }
        }
        let (pert_logits_buf, _, _) = dm_caus_model.forward(&pert_toks, b_caus, t_caus);
        let pert_logits = pert_logits_buf.to_vec();

        // Check every prefix position t <= cut_t
        for b in 0..b_caus {
            for t in 0..=cut_t {
                let off = (b * t_caus + t) * dm_caus_cfg.vocab_size;
                for v in 0..dm_caus_cfg.vocab_size {
                    let diff = (base_logits[off + v] - pert_logits[off + v]).abs();
                    if diff > deepmem_causality_max_prefix_diff {
                        deepmem_causality_max_prefix_diff = diff;
                    }
                }
            }
        }
    }
    assert!(
        deepmem_causality_max_prefix_diff < 1e-5,
        "DEEPMEM causality violation! max_prefix_diff = {:.4e}",
        deepmem_causality_max_prefix_diff
    );
    println!(
        "  [PASS 3/4] DEEPMEM 3-Level Carrier & Causality: rec_8b={:.2e}, rec_9b={:.2e}, bit_errs={} | exhaustive causality max_prefix_diff={:.2e}",
        carrier_8bit_max_abs_diff,
        carrier_9bit_max_abs_diff,
        carrier_bit_mismatches,
        deepmem_causality_max_prefix_diff
    );

    // -------------------------------------------------------------------------
    // Test 4: Analytical vs Central Finite-Difference Gradient Verification
    // -------------------------------------------------------------------------
    let mut g_rng = Rng::new(424242);
    let b_fd = 2usize;
    let t_fd = 8usize;
    let d_fd = 16usize;
    let s_fd = 12usize;
    let mut fe = FactorEngram::new(d_fd, s_fd, 2, 32, 0.25, &mut g_rng);
    // Shift table entries away from 0 kink so |z_i| does not cross 0 within +-eps
    for bank in &mut fe.e_banks {
        let mut v = bank.w.to_vec();
        for x in &mut v {
            *x = if *x >= 0.0 { *x + 0.08 } else { *x - 0.08 };
        }
        bank.w = Buf::from_slice(&v);
    }
    let fe_toks: Vec<usize> = (0..(b_fd * t_fd))
        .map(|i| ((g_rng.next_u64() as usize) + i * 19) & 0xFF)
        .collect();
    let fe_x = g_rng.normal_buf(b_fd * t_fd * d_fd, 0.5);
    let fe_w_out = g_rng.normal_buf(b_fd * t_fd * d_fd, 0.5);
    let fe_w_out_v = fe_w_out.to_vec();

    fe.zero_grad();
    let (_fe_out, _fe_l1, _, fe_tape) = fe.forward(&fe_x, &fe_toks, b_fd, t_fd);
    let _fe_dx = fe.backward(&fe_w_out, &fe_tape, b_fd, t_fd);

    let dot_loss = |y: &Buf, l1: f32| -> f64 {
        let yv = y.to_vec();
        let dot: f64 = yv
            .iter()
            .zip(fe_w_out_v.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        dot + (l1 as f64)
    };

    let eps_fd = 3e-3f32;
    let tol_fd = 2e-2f32;
    let mut factor_engram_grad_max_rel_err = 0.0f32;

    // 4a. Dictionary D (used in BOTH basis gate and reconstruction!)
    let d_g_copy = clone_buf(&fe.d_dict.g);
    let mut d_w_copy = clone_buf(&fe.d_dict.w);
    let err_d = check_param_fd("FactorEngram.D", &mut d_w_copy, &d_g_copy, &[0, 7, 23, 55, 119, 191], eps_fd, tol_fd, |w| {
        fe.d_dict.w.copy_range_from(0, w, 0, w.len());
        let (o, l1, _, _) = fe.forward(&fe_x, &fe_toks, b_fd, t_fd);
        dot_loss(&o, l1)
    });
    fe.d_dict.w = d_w_copy;
    factor_engram_grad_max_rel_err = factor_engram_grad_max_rel_err.max(err_d);

    // 4b. Active slots of coefficient table E_0 (including L1 penalty gradient!)
    let active_slot0 = fe_tape.ids[0][0] as usize;
    let active_slot1 = fe_tape.ids[1][3] as usize;
    let e_idxs = [
        active_slot0 * s_fd,
        active_slot0 * s_fd + 3,
        active_slot1 * s_fd + 5,
        active_slot1 * s_fd + (s_fd - 1),
    ];
    let e0_g_copy = clone_buf(&fe.e_banks[0].g);
    let mut e0_w_copy = clone_buf(&fe.e_banks[0].w);
    let err_e0 = check_param_fd("FactorEngram.E_0+L1", &mut e0_w_copy, &e0_g_copy, &e_idxs, eps_fd, tol_fd, |w| {
        fe.e_banks[0].w.copy_range_from(0, w, 0, w.len());
        let (o, l1, _, _) = fe.forward(&fe_x, &fe_toks, b_fd, t_fd);
        dot_loss(&o, l1)
    });
    fe.e_banks[0].w = e0_w_copy;
    factor_engram_grad_max_rel_err = factor_engram_grad_max_rel_err.max(err_e0);

    // 4c. Query & Value projections + Causal Conv1D
    let wq_g_copy = clone_buf(&fe.w_q.g);
    let mut wq_w_copy = clone_buf(&fe.w_q.w);
    let err_wq = check_param_fd("FactorEngram.W_Q", &mut wq_w_copy, &wq_g_copy, &[0, 19, 73, 145, 255], eps_fd, tol_fd, |w| {
        fe.w_q.w.copy_range_from(0, w, 0, w.len());
        let (o, l1, _, _) = fe.forward(&fe_x, &fe_toks, b_fd, t_fd);
        dot_loss(&o, l1)
    });
    fe.w_q.w = wq_w_copy;
    factor_engram_grad_max_rel_err = factor_engram_grad_max_rel_err.max(err_wq);

    let wv_g_copy = clone_buf(&fe.w_v.g);
    let mut wv_w_copy = clone_buf(&fe.w_v.w);
    let err_wv = check_param_fd("FactorEngram.W_V", &mut wv_w_copy, &wv_g_copy, &[1, 33, 98, 177, 250], eps_fd, tol_fd, |w| {
        fe.w_v.w.copy_range_from(0, w, 0, w.len());
        let (o, l1, _, _) = fe.forward(&fe_x, &fe_toks, b_fd, t_fd);
        dot_loss(&o, l1)
    });
    fe.w_v.w = wv_w_copy;
    factor_engram_grad_max_rel_err = factor_engram_grad_max_rel_err.max(err_wv);

    // 4d. Full DEEPMEM U-Net + R=2 Bottleneck + Learned Lifting P_l/U_l + Shifted Super-Res gradcheck
    let mut dm_rng = Rng::new(987654);
    let dm_fd_cfg = DeepMemConfig {
        vocab_size: 32,
        carrier_bits: 8,
        d_local: 32,
        h_local: 1,
        d_mid: 32,
        h_mid: 1,
        d_bot: 64,
        h_bot: 2,
        engram_kind: EngramKind::None,
        use_deepmem_carrier: true,
        r_bot_steps: 2,
    };
    let mut dm = DeepMemUNet::new(dm_fd_cfg, &mut dm_rng);
    let b_dm = 2usize;
    let t_dm = 12usize;
    let dm_toks: Vec<usize> = (0..(b_dm * t_dm))
        .map(|_| (dm_rng.next_u64() as usize) % dm_fd_cfg.vocab_size)
        .collect();
    let dm_probe = dm_rng.normal_buf(b_dm * t_dm * dm_fd_cfg.vocab_size, 0.25);
    let dm_probe_v = dm_probe.to_vec();

    dm.zero_grad();
    let (_dm_logits, _dm_aux, dm_tape) = dm.forward(&dm_toks, b_dm, t_dm);
    dm.backward(&dm_probe, &dm_tape, b_dm, t_dm);

    let eval_dm_loss = |m: &DeepMemUNet| -> f64 {
        let (lg, aux, _) = m.forward(&dm_toks, b_dm, t_dm);
        let lg_v = lg.to_vec();
        let dot: f64 = lg_v
            .iter()
            .zip(dm_probe_v.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        dot + (aux as f64)
    };

    let mut deepmem_grad_max_rel_err = 0.0f32;

    // Weight-shared R=2 bottleneck Fast-Weight QKV & Out projections
    let rb_qkv_g = clone_buf(&dm.r_bot.w_qkv.g);
    let mut rb_qkv_w = clone_buf(&dm.r_bot.w_qkv.w);
    let err_rb = check_param_fd("DeepMem.R_bot(R=2).w_qkv", &mut rb_qkv_w, &rb_qkv_g, &[0, 97, 513, 2049, 6001], eps_fd, tol_fd, |w| {
        dm.r_bot.w_qkv.w.copy_range_from(0, w, 0, w.len());
        eval_dm_loss(&dm)
    });
    dm.r_bot.w_qkv.w = rb_qkv_w;
    deepmem_grad_max_rel_err = deepmem_grad_max_rel_err.max(err_rb);

    let rb_out_g = clone_buf(&dm.r_bot.w_out.g);
    let mut rb_out_w = clone_buf(&dm.r_bot.w_out.w);
    let err_rbo = check_param_fd("DeepMem.R_bot(R=2).w_out", &mut rb_out_w, &rb_out_g, &[3, 129, 777, 2500, 4090], eps_fd, tol_fd, |w| {
        dm.r_bot.w_out.w.copy_range_from(0, w, 0, w.len());
        eval_dm_loss(&dm)
    });
    dm.r_bot.w_out.w = rb_out_w;
    deepmem_grad_max_rel_err = deepmem_grad_max_rel_err.max(err_rbo);

    // Causal shifted super-resolution unpacking projection w_up0
    let up0_g = clone_buf(&dm.w_up0.g);
    let mut up0_w = clone_buf(&dm.w_up0.w);
    let err_up0 = check_param_fd("DeepMem.ShiftedUnpack.w_up0", &mut up0_w, &up0_g, &[0, 65, 333, 1025, 2040], eps_fd, tol_fd, |w| {
        dm.w_up0.w.copy_range_from(0, w, 0, w.len());
        eval_dm_loss(&dm)
    });
    dm.w_up0.w = up0_w;
    deepmem_grad_max_rel_err = deepmem_grad_max_rel_err.max(err_up0);

    // Learned lifting predictor P_0 & updater U_1 weights
    let p0_g = clone_buf(&dm.lift0.as_ref().unwrap().p_net.w1.g);
    let mut p0_w = clone_buf(&dm.lift0.as_ref().unwrap().p_net.w1.w);
    let err_p0 = check_param_fd("DeepMem.Lift0.P_0.w1", &mut p0_w, &p0_g, &[0, 11, 47, 91, 127], eps_fd, tol_fd, |w| {
        dm.lift0.as_mut().unwrap().p_net.w1.w.copy_range_from(0, w, 0, w.len());
        eval_dm_loss(&dm)
    });
    dm.lift0.as_mut().unwrap().p_net.w1.w = p0_w;
    deepmem_grad_max_rel_err = deepmem_grad_max_rel_err.max(err_p0);

    let u1_g = clone_buf(&dm.lift1.as_ref().unwrap().u_net.w2.g);
    let mut u1_w = clone_buf(&dm.lift1.as_ref().unwrap().u_net.w2.w);
    let err_u1 = check_param_fd("DeepMem.Lift1.U_1.w2", &mut u1_w, &u1_g, &[2, 19, 53, 88, 125], eps_fd, tol_fd, |w| {
        dm.lift1.as_mut().unwrap().u_net.w2.w.copy_range_from(0, w, 0, w.len());
        eval_dm_loss(&dm)
    });
    dm.lift1.as_mut().unwrap().u_net.w2.w = u1_w;
    deepmem_grad_max_rel_err = deepmem_grad_max_rel_err.max(err_u1);

    println!(
        "  [PASS 4/4] Finite-Difference Gradcheck: FactorEngram max_rel_err={:.3e} (< 2e-2) | DEEPMEM U-Net+R=2+Lift max_rel_err={:.3e} (< 2e-2)",
        factor_engram_grad_max_rel_err, deepmem_grad_max_rel_err
    );

    VerifyReport {
        ube_mismatches,
        ube_be_mismatches,
        ja_utf8_bytes,
        ja_ube_symbols,
        ja_compression_pct,
        poly_hash_mismatches,
        poly_hash_trials,
        carrier_8bit_max_abs_diff,
        carrier_9bit_max_abs_diff,
        carrier_bit_mismatches,
        deepmem_causality_max_prefix_diff,
        factor_engram_grad_max_rel_err,
        deepmem_grad_max_rel_err,
    }
}

// =============================================================================
// 6. Experiment A: Multilingual Boundary Prediction (UTF-8 vs UBE-BE vs UBE, k=1)
// =============================================================================

#[derive(Clone, Debug)]
struct SegmentedSentence {
    segments: Vec<String>,
}

/// Builds a rich multilingual morpheme / Indic Akshara cluster / English+Code segmented dataset
/// with strict train/test compositional split (unseen subject-modifier-object-verb combinations in test).
fn build_multilingual_boundary_corpus() -> (Vec<SegmentedSentence>, Vec<SegmentedSentence>) {
    // Japanese morphemes rich in same-BMP-page (0x30__ Kana, 0x4E__, 0x5B__, 0x65__) continuations AND boundaries
    let ja_prefixes = ["今", "新", "実", "全", "高"];
    let ja_subjects = [
        "仕事", "人事", "事件", "安定", "実存", "日数", "方式",
        "モデル", "データ", "メモリ", "カーネル", "システム", "トークン",
    ];
    let ja_sub_particles = ["は", "が", "も", "の"];
    let ja_objects = [
        "こと", "もの", "文字", "学習", "実験", "数字", "文書",
        "ネットワーク", "バッファ", "コード", "テンソル",
    ];
    let ja_obj_particles = ["を", "に", "で", "と", "から", "まで"];
    let ja_verbs = [
        ["する", "。"],
        ["なる", "。"],
        ["ます", "。"],
        ["です", "。"],
        ["ない", "。"],
        ["保つ", "。"],
    ];

    // Devanagari words decomposed into true orthographic Akshara (syllable) clusters:
    // Every single scalar is on BMP page 0x09__ (and UTF-8 lead 0xE0):
    // Dependent matras (ा, ि, ी, ु, ू, े, ै, ो) & virama (्) continue the cluster (NO boundary),
    // while next consonant / vowel starts a new Akshara cluster (YES boundary)!
    let indic_words: &[&[&str]] = &[
        &["भा", "र", "त"],
        &["वि", "ज्ञा", "न"],
        &["सं", "ग", "ण", "क"],
        &["प्र", "णा", "ली"],
        &["भा", "षा"],
        &["ग", "णि", "त"],
        &["स", "म", "य"],
        &["स्मृ", "ति"],
        &["सू", "च", "ना"],
        &["त", "क", "नी", "क"],
        &["मॉ", "ड", "ल"],
        &["क्र", "म"],
    ];

    let code_fns = ["encode", "decode", "lift", "predict", "refine", "unpack"];
    let code_vars = ["buf", "sym", "state", "gate", "hash", "norm"];
    let code_ops = ["+", "-", "*=", "=="];

    let mut train = Vec::new();
    let mut test = Vec::new();
    let mut rng = Rng::new(2026_1022);

    for idx in 0..480usize {
        let is_test = (idx % 4) == 3; // 360 train, 120 held-out compositional combinations
        let mut segs: Vec<String> = Vec::new();

        // 1. Japanese clause (includes Kanji same-page pairs like 今|仕事, 新|方式, 実|安定 & Kana 0x30__ pairs)
        let p = ja_prefixes[idx % ja_prefixes.len()];
        let s = ja_subjects[(idx * 3 + 1) % ja_subjects.len()];
        let sp = ja_sub_particles[(idx * 5 + 2) % ja_sub_particles.len()];
        let o = ja_objects[(idx * 7 + 3) % ja_objects.len()];
        let op = ja_obj_particles[(idx * 2 + 1) % ja_obj_particles.len()];
        let vb = &ja_verbs[(idx * 11 + 4) % ja_verbs.len()];
        if idx % 2 == 0 {
            segs.push(p.to_string());
        }
        segs.extend([
            s.to_string(),
            sp.to_string(),
            o.to_string(),
            op.to_string(),
            vb[0].to_string(),
            vb[1].to_string(),
        ]);

        // 2. Indic Devanagari Akshara clause (3 words -> 8..11 Akshara clusters)
        let w1 = indic_words[(idx * 3) % indic_words.len()];
        let w2 = indic_words[(idx * 5 + 2) % indic_words.len()];
        let w3 = indic_words[(idx * 7 + 5) % indic_words.len()];
        for &ak in w1.iter().chain(w2.iter()).chain(w3.iter()) {
            segs.push(ak.to_string());
        }

        // 3. English / Rust Code clause
        let fn_name = code_fns[(idx * 3 + (rng.next_u64() as usize % 2)) % code_fns.len()];
        let v_a = code_vars[(idx * 5 + 1) % code_vars.len()];
        let v_b = code_vars[(idx * 2 + 3) % code_vars.len()];
        let op_c = code_ops[idx % code_ops.len()];
        for tok in ["fn ", fn_name, "(", v_a, ") ", "{ ", v_a, " ", op_c, " ", v_b, " } "] {
            segs.push(tok.to_string());
        }

        let sent = SegmentedSentence { segments: segs };
        if is_test {
            test.push(sent);
        } else {
            train.push(sent);
        }
    }
    (train, test)
}

#[derive(Clone, Debug)]
struct EncodedBoundaryStream {
    syms: Vec<usize>,
    labels: Vec<u8>,          // 1 at final symbol of a segment (when followed by another scalar), 0 otherwise
    is_scalar_end: Vec<bool>, // true at final symbol of each Unicode scalar (excluding stream-final symbol)
    is_same_page: Vec<bool>,  // true when scalar ending here and next scalar are both >= U+0800 and share (u >> 8)!
}

fn encode_segmented_corpus(sents: &[SegmentedSentence], enc: StreamEncoding) -> EncodedBoundaryStream {
    let mut scalars: Vec<(char, bool)> = Vec::new(); // (char, is_last_char_of_segment)
    for sent in sents {
        for seg in &sent.segments {
            let chs: Vec<char> = seg.chars().collect();
            for (ci, &ch) in chs.iter().enumerate() {
                scalars.push((ch, ci + 1 == chs.len()));
            }
        }
    }

    let mut syms = Vec::with_capacity(scalars.len() * 2);
    let mut labels = Vec::with_capacity(scalars.len() * 2);
    let mut is_scalar_end = Vec::with_capacity(scalars.len() * 2);
    let mut is_same_page = Vec::with_capacity(scalars.len() * 2);

    let mut buf_str = String::new();
    for idx in 0..scalars.len() {
        let (ch, seg_end) = scalars[idx];
        buf_str.clear();
        buf_str.push(ch);
        let ch_syms: Vec<usize> = match enc {
            StreamEncoding::Utf8 => buf_str.as_bytes().iter().map(|&b| b as usize).collect(),
            StreamEncoding::UbeBe => encode_ube_be(&buf_str).into_iter().map(|s| s as usize).collect(),
            StreamEncoding::Ube => encode_ube(&buf_str).into_iter().map(|s| s as usize).collect(),
        };

        let has_next = idx + 1 < scalars.len();
        let same_page_next = if has_next {
            let u_cur = ch as u32;
            let u_nxt = scalars[idx + 1].0 as u32;
            (0x0800..=0xFFFF).contains(&u_cur)
                && (0x0800..=0xFFFF).contains(&u_nxt)
                && ((u_cur >> 8) == (u_nxt >> 8))
        } else {
            false
        };

        for (si, &sym) in ch_syms.iter().enumerate() {
            let last_sym = si + 1 == ch_syms.len();
            syms.push(sym);
            if last_sym && has_next {
                is_scalar_end.push(true);
                labels.push(if seg_end { 1 } else { 0 });
                is_same_page.push(same_page_next);
            } else {
                is_scalar_end.push(false);
                labels.push(0);
                is_same_page.push(false);
            }
        }
    }

    EncodedBoundaryStream {
        syms,
        labels,
        is_scalar_end,
        is_same_page,
    }
}

#[derive(Clone, Debug)]
pub struct ExpARow {
    pub encoding: &'static str,
    pub total_eval_symbols: usize,
    pub symbol_savings_pct: f32,
    pub scalar_boundary_error_pct: f32,
    pub boundary_f1_pct: f32,
    pub same_page_pair_acc_pct: f32,
}

pub fn run_experiment_a() -> Vec<ExpARow> {
    println!("\n--------------------------------------------------------------------------");
    println!(" [Experiment A] k=1 Lookahead Boundary Prediction: UTF-8 vs UBE-BE vs UBE");
    println!("--------------------------------------------------------------------------");

    let (train_sents, test_sents) = build_multilingual_boundary_corpus();
    let utf8_test_len = encode_segmented_corpus(&test_sents, StreamEncoding::Utf8).syms.len();

    let batch = 16usize;
    let seq_len = 80usize;
    let steps = 140usize;
    let mut results = Vec::new();

    for enc in [StreamEncoding::Utf8, StreamEncoding::UbeBe, StreamEncoding::Ube] {
        let train_stream = encode_segmented_corpus(&train_sents, enc);
        let test_stream = encode_segmented_corpus(&test_sents, enc);

        let mut model_rng = Rng::new(5050);
        let mut pred = CausalK1BoundaryPredictor::new(64, 32, enc, &mut model_rng);
        let mut data_rng = Rng::new(8080);

        for step in 1..=steps {
            let mut batch_toks = vec![0usize; batch * seq_len];
            let mut batch_lbls = vec![0u8; batch * seq_len];
            let mut batch_valid = vec![false; batch * seq_len];

            let max_off = train_stream.syms.len() - seq_len;
            for b in 0..batch {
                // Start on a scalar boundary so the causal framing DFA is aligned
                let mut off = (data_rng.next_u64() as usize) % max_off;
                while off > 0 && !train_stream.is_scalar_end[off - 1] {
                    off -= 1;
                }
                for t in 0..seq_len {
                    batch_toks[b * seq_len + t] = train_stream.syms[off + t];
                    batch_lbls[b * seq_len + t] = train_stream.labels[off + t];
                    batch_valid[b * seq_len + t] = t + 1 < seq_len && train_stream.is_scalar_end[off + t];
                }
            }

            pred.zero_grad();
            let tape = pred.forward(&batch_toks, batch, seq_len);
            let _loss = pred.backward_bce(&batch_lbls, &batch_valid, &tape, batch, seq_len);
            let lr = 3.5e-3 * (0.25 + 0.75 * (1.0 - (step as f32) / (steps as f32)));
            pred.step_opt(lr, 1e-2, step);
        }

        // Evaluate across the entire held-out test stream in non-overlapping windows (with 1-symbol lookahead overlap)
        let stride = seq_len - 4;
        let mut total_scalars = 0usize;
        let mut scalar_errors = 0usize;
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_ = 0usize;
        let mut same_page_total = 0usize;
        let mut same_page_correct = 0usize;

        let mut pos = 0usize;
        while pos + 2 < test_stream.syms.len() {
            while pos > 0 && pos < test_stream.syms.len() && !test_stream.is_scalar_end[pos - 1] {
                pos += 1;
            }
            if pos + 2 >= test_stream.syms.len() {
                break;
            }
            let win = seq_len.min(test_stream.syms.len() - pos);
            let mut padded = vec![0usize; seq_len];
            padded[..win].copy_from_slice(&test_stream.syms[pos..pos + win]);
            let tape = pred.forward(&padded, 1, seq_len);

            let eval_end = stride.min(win - 1);
            for t in 0..eval_end {
                if !test_stream.is_scalar_end[pos + t] {
                    continue;
                }
                let pred_b = if tape.probs[t] >= 0.5 { 1u8 } else { 0u8 };
                let gold_b = test_stream.labels[pos + t];
                total_scalars += 1;
                if pred_b != gold_b {
                    scalar_errors += 1;
                }
                if pred_b == 1 && gold_b == 1 {
                    tp += 1;
                } else if pred_b == 1 && gold_b == 0 {
                    fp += 1;
                } else if pred_b == 0 && gold_b == 1 {
                    fn_ += 1;
                }
                if test_stream.is_same_page[pos + t] {
                    same_page_total += 1;
                    if pred_b == gold_b {
                        same_page_correct += 1;
                    }
                }
            }
            pos += eval_end.max(1);
        }

        let err_pct = 100.0 * (scalar_errors as f32) / (total_scalars.max(1) as f32);
        let f1_pct = if 2 * tp + fp + fn_ > 0 {
            100.0 * ((2 * tp) as f32) / ((2 * tp + fp + fn_) as f32)
        } else {
            0.0
        };
        let sp_acc_pct = 100.0 * (same_page_correct as f32) / (same_page_total.max(1) as f32);
        let savings_pct =
            100.0 * (1.0 - (test_stream.syms.len() as f32) / (utf8_test_len as f32));

        println!(
            "  {:7} (k=1) | syms={:5} (savings={:+5.2}%) | bnd_err={:5.2}% | F1={:5.2}% | same_page_acc={:5.2}% ({}/{})",
            enc.name(),
            test_stream.syms.len(),
            savings_pct,
            err_pct,
            f1_pct,
            sp_acc_pct,
            same_page_correct,
            same_page_total
        );

        results.push(ExpARow {
            encoding: enc.name(),
            total_eval_symbols: test_stream.syms.len(),
            symbol_savings_pct: savings_pct,
            scalar_boundary_error_pct: err_pct,
            boundary_f1_pct: f1_pct,
            same_page_pair_acc_pct: sp_acc_pct,
        });
    }
    results
}

// =============================================================================
// 7. Experiment B: Byte-Level Multilingual BPB & Polysemous Pattern Recall
// =============================================================================

#[derive(Clone, Debug)]
struct PolysemousProbe {
    prompt_bytes: Vec<u8>,
    target_bytes: Vec<u8>,
    competitor_a: Vec<u8>,
    competitor_b: Vec<u8>,
}

/// Builds a multilingual (EN + JA + Rust Code) byte stream containing context-switched polysemous n-grams,
/// record-aligned training offsets (so causal domain headers precede polysemous triggers inside windows),
/// held-out validation bytes, and 108 held-out polysemous recall probes with unseen neutral bridges (>= 18B > N=4).
fn build_multilingual_lm_and_polysemy_corpus() -> (Vec<u8>, Vec<usize>, Vec<u8>, Vec<PolysemousProbe>) {
    // 12 polysemous triggers across English, Code, and Japanese, each mapping to 3 distinct domain continuations
    // depending on an earlier long-range context clause ([DOM=SYS...], [DOM=NAT...], [DOM=FIN...])!
    let triggers: &[(&str, [&str; 3])] = &[
        ("bank=>", ["register", "riverbed", "treasury"]),
        ("rust=>", ["borrowck", "ironoxid", "scrapmkt"]),
        ("cell=>", ["sramgrid", "mitochon", "vaultbox"]),
        ("port=>", ["tcp8080!", "harborbay", "freezone"]),
        ("tree=>", ["bplustri", "oakcanop", "yieldcur"]),
        ("pipe=>", ["unixfifo", "aqueduct", "cashflow"]),
        ("雲=>", ["計算基盤", "積乱雨雲", "均衡指標"]),
        ("鍵=>", ["公開署名", "真鍮錠前", "金庫保管"]),
        ("橋=>", ["バス接続", "渓谷吊橋", "融資仲介"]),
        ("核=>", ["カーネル", "原子構造", "中核資産"]),
        ("線=>", ["配線回路", "海岸稜線", "収益曲線"]),
        ("型=>", ["静的型付", "結晶構造", "標準約款"]),
    ];

    // Domain headers + domain-consistent cues, followed by a >= 18-byte domain-NEUTRAL bridge
    // so zero domain bytes ever enter the N=1..4 polynomial byte hash window!
    let dom_contexts: [&[&str]; 3] = [
        &[
            "[DOM=SYS] fn gpu_kernel(u32) CUDA同期",
            "[DOM=SYS] let mutex_lock = thread_id;",
            "[DOM=SYS] pub struct TensorArena<T>",
        ],
        &[
            "[DOM=NAT] 森林と河川の生態系観測",
            "[DOM=NAT] mountain valley rain wind",
            "[DOM=NAT] 季節風と渓谷の自然地形",
        ],
        &[
            "[DOM=FIN] 金利市場と資産台帳の決済",
            "[DOM=FIN] bond ledger credit balance",
            "[DOM=FIN] 証券口座と為替流動性監査",
        ],
    ];

    // 6 domain-neutral bridges (all >= 18 bytes, 100% identical across domains).
    // Compositional holdout: for each trigger `ti`, bridge `(ti + 5) % 6` and `(ti + 4) % 6` are held out
    // for `(ti, dom)` evaluation while appearing in training with OTHER triggers (in-vocabulary, unseen composition!).
    let bridges = [
        " :: resolve_item_ref ",
        " :: lookup_entry_val ",
        " :: 参照先データ値 ",
        " :: check_slot_state ",
        " :: query_target_key ",
        " :: 状態スロット値 ",
    ];
    let general_clauses = [
        "Galois lifting preserves exact UTF-8 byte parity across multi-stage bottlenecks.\n",
        "日本語のひらがな・カタカナ・漢字とRustコードを単一バイト空間で同時に学習する。\n",
        "pub fn lift_pair(e: f32, o: f32) -> (f32, f32) { let d = o - e; (e + 0.5 * d, d) }\n",
        "多段双極ビットキャリアは情報損失ゼロで局所表層と長期文脈を結合します。\n",
        "Basis-level contextual gating activates sparse dictionary atoms per domain.\n",
        "多義語とn-gramハッシュ衝突を基底レベルの文脈ゲートで高精度に分離する。\n",
        "let q_norm = rmsnorm(&u_q, &gamma_q, rows, dim, 1e-5); // causal query\n",
        "高速重み再帰は圧縮されたボトルネック上で反復的に状態表現を洗練する。\n",
        "Streaming polynomial hashing guarantees tokenizer-agnostic byte equivalence.\n",
        "任意のサブワード分割に対して多項式ローリングハッシュは同一の値を返す。\n",
        "for r in 0..2 { z = z + r_bot.forward(rmsnorm(b + z)); } // R=2 shared\n",
        "因果シフト超解像展開により未来トークンの情報漏洩を数学的にゼロへ抑える。\n",
    ];

    let mut train_bytes = Vec::with_capacity(160_000);
    let mut train_starts = Vec::with_capacity(1100);
    let mut val_bytes = Vec::with_capacity(32_000);
    let mut probes = Vec::new();

    for idx in 0..1080usize {
        let q = idx / 36; // Cycle index 0..30 across all 36 (trigger, domain) pairs
        let pair = (idx * 7) % (triggers.len() * 3);
        let trig_idx = pair / 3;
        let dom = pair % 3;
        let (trig, senses) = &triggers[trig_idx];
        let gen = general_clauses[(idx * 5 + q) % general_clauses.len()];

        if idx < 900 {
            // Cycle uniformly over all 3 domain context variants and all 4 training bridges per trigger!
            let d_slot = (q + trig_idx + dom) % dom_contexts[dom].len();
            let b_slot = (trig_idx + (q / 3) % 4) % bridges.len();
            let start_pos = train_bytes.len();
            let rec = format!(
                "{}{}{}{}; {}\n",
                dom_contexts[dom][d_slot],
                bridges[b_slot],
                trig,
                senses[dom],
                gen.trim_end()
            );
            train_bytes.extend_from_slice(rec.as_bytes());
            train_starts.push(start_pos);
        } else {
            // Held-out compositional combinations: bridges (trig_idx + 4) % 6 and (trig_idx + 5) % 6
            let b_slot = (trig_idx + 4 + (q % 2)) % bridges.len();
            let d_slot = (q + dom + 1) % dom_contexts[dom].len();
            let rec = format!(
                "{}{}{}{}; {}\n",
                dom_contexts[dom][d_slot],
                bridges[b_slot],
                trig,
                senses[dom],
                gen.trim_end()
            );
            val_bytes.extend_from_slice(rec.as_bytes());
        }
    }

    // Ensure safe tail padding for fixed-size window reads from last train_starts
    train_bytes.extend_from_slice(&vec![b'\n'; 256]);
    val_bytes.extend_from_slice(&vec![b'\n'; 256]);

    // Build 108 balanced held-out compositional polysemous probes (12 triggers x 3 domains x 3 held-out combinations)
    for (ti, (trig, senses)) in triggers.iter().enumerate() {
        for dom in 0..3 {
            for k in 0..3 {
                let b_slot = (ti + 4 + (k % 2)) % bridges.len();
                let d_slot = (ti + k) % dom_contexts[dom].len();
                let prompt = format!("{}{}{}", dom_contexts[dom][d_slot], bridges[b_slot], trig);
                probes.push(PolysemousProbe {
                    prompt_bytes: prompt.into_bytes(),
                    target_bytes: senses[dom].as_bytes().to_vec(),
                    competitor_a: senses[(dom + 1) % 3].as_bytes().to_vec(),
                    competitor_b: senses[(dom + 2) % 3].as_bytes().to_vec(),
                });
            }
        }
    }

    (train_bytes, train_starts, val_bytes, probes)
}

/// Evaluates all 108 x 3 = 324 candidate continuations in batched GPU forward calls (`batch = 36`, 9 launches total).
fn eval_polysemous_probes_batched(
    model: &DeepMemUNet,
    probes: &[PolysemousProbe],
    seq_len: usize,
) -> usize {
    let mut items: Vec<(&[u8], &[u8])> = Vec::with_capacity(probes.len() * 3);
    for pr in probes {
        items.push((&pr.prompt_bytes, &pr.target_bytes));
        items.push((&pr.prompt_bytes, &pr.competitor_a));
        items.push((&pr.prompt_bytes, &pr.competitor_b));
    }

    let b_eval = 36usize;
    let mut scores = vec![0.0f32; items.len()];
    let mut batch_in = vec![b'\n' as usize; b_eval * seq_len];
    let mut meta: Vec<(usize, usize, &[u8])> = Vec::with_capacity(b_eval);

    let mut base_idx = 0usize;
    while base_idx < items.len() {
        let cur_b = b_eval.min(items.len() - base_idx);
        batch_in.fill(b'\n' as usize);
        meta.clear();

        for bi in 0..cur_b {
            let (prompt, cand) = items[base_idx + bi];
            let total = prompt.len() + cand.len();
            assert!(total <= seq_len);
            // Left-align at t = 0 (padding on the right, invisible to strictly causal model!)
            let start = 0usize;
            let row_off = bi * seq_len;
            for (i, &b) in prompt.iter().enumerate() {
                if start + i < seq_len {
                    batch_in[row_off + start + i] = b as usize;
                }
            }
            for (i, &b) in cand.iter().enumerate() {
                if start + prompt.len() + i < seq_len {
                    batch_in[row_off + start + prompt.len() + i] = b as usize;
                }
            }
            meta.push((bi, start + prompt.len(), cand));
        }

        let (logits_buf, _, _) = model.forward(&batch_in, b_eval, seq_len);
        let logits = logits_buf.to_vec();

        for &(bi, cand_start, cand) in &meta {
            let mut logp = 0.0f32;
            for i in 0..cand.len() {
                let pred_pos = bi * seq_len + (cand_start + i - 1);
                let row = &logits[pred_pos * BYTE_VOCAB..(pred_pos + 1) * BYTE_VOCAB];
                let mut mx = f32::NEG_INFINITY;
                for &v in row {
                    mx = mx.max(v);
                }
                let mut sm = 0.0f32;
                for &v in row {
                    sm += (v - mx).exp();
                }
                let lse = mx + sm.ln();
                logp += row[cand[i] as usize] - lse;
            }
            scores[base_idx + bi] = logp / (cand.len().max(1) as f32);
        }
        base_idx += cur_b;
    }

    let mut hits = 0usize;
    for pi in 0..probes.len() {
        let s_gold = scores[pi * 3];
        let s_ca = scores[pi * 3 + 1];
        let s_cb = scores[pi * 3 + 2];
        if s_gold > s_ca && s_gold > s_cb {
            hits += 1;
        }
    }
    hits
}

#[derive(Clone, Debug)]
pub struct ExpBRow {
    pub model_name: &'static str,
    pub num_params: usize,
    pub val_bpb: f32,
    pub polysemous_recall_acc_pct: f32,
    pub train_ms: f64,
}

pub fn run_experiment_b() -> Vec<ExpBRow> {
    println!("\n--------------------------------------------------------------------------");
    println!(" [Experiment B] Multilingual Byte BPB & Polysemous Recall (d_local=64)");
    println!("--------------------------------------------------------------------------");

    // Enable fast GPU GEMM for benchmark throughput (all layers remain FP32-safe)
    backend::set_tf32(true);

    let (train_bytes, train_starts, val_bytes, probes) =
        build_multilingual_lm_and_polysemy_corpus();

    let variants: [(&'static str, DeepMemConfig); 4] = [
        (
            "Base U-Net",
            DeepMemConfig {
                vocab_size: BYTE_VOCAB,
                carrier_bits: 8,
                d_local: 64,
                h_local: 2,
                d_mid: 96,
                h_mid: 3,
                d_bot: 128,
                h_bot: 4,
                engram_kind: EngramKind::None,
                use_deepmem_carrier: false,
                r_bot_steps: 1,
            },
        ),
        (
            "+Monolithic Engram (Scalar Gate)",
            DeepMemConfig {
                vocab_size: BYTE_VOCAB,
                carrier_bits: 8,
                d_local: 64,
                h_local: 2,
                d_mid: 96,
                h_mid: 3,
                d_bot: 128,
                h_bot: 4,
                engram_kind: EngramKind::MonolithicScalar,
                use_deepmem_carrier: false,
                r_bot_steps: 1,
            },
        ),
        (
            "+FactorEngram (Basis Gate + L1)",
            DeepMemConfig {
                vocab_size: BYTE_VOCAB,
                carrier_bits: 8,
                d_local: 64,
                h_local: 2,
                d_mid: 96,
                h_mid: 3,
                d_bot: 128,
                h_bot: 4,
                engram_kind: EngramKind::FactorBasisL1,
                use_deepmem_carrier: false,
                r_bot_steps: 1,
            },
        ),
        (
            "+DEEPMEM Carrier & R=2 Bottleneck",
            DeepMemConfig {
                vocab_size: BYTE_VOCAB,
                carrier_bits: 8,
                d_local: 64,
                h_local: 2,
                d_mid: 96,
                h_mid: 3,
                d_bot: 128,
                h_bot: 4,
                engram_kind: EngramKind::FactorBasisL1,
                use_deepmem_carrier: true,
                r_bot_steps: 2,
            },
        ),
    ];

    let batch = 12usize;
    let seq_len = 96usize;
    let steps = 140usize;
    let mut rows_out = Vec::with_capacity(variants.len());

    let valid_starts: Vec<usize> = train_starts
        .into_iter()
        .filter(|&s| s + seq_len + 1 <= train_bytes.len())
        .collect();

    for (name, cfg) in variants {
        let mut init_rng = Rng::new(2026_0911);
        let mut model = DeepMemUNet::new(cfg, &mut init_rng);
        let n_params = model.num_params();
        let mut batch_rng = Rng::new(13579);

        let t0 = Instant::now();
        let max_off = train_bytes.len() - (seq_len + 1);
        let mut x_batch = vec![0usize; batch * seq_len];
        let mut y_batch = vec![0usize; batch * seq_len];

        for step in 1..=steps {
            for b in 0..batch {
                // Record-aligned paragraph packing (with 1-in-8 arbitrary byte shift for cross-boundary coverage)
                let r = batch_rng.next_u64() as usize;
                let off = if (b & 7) == 7 {
                    r % max_off
                } else {
                    valid_starts[r % valid_starts.len()]
                };
                for t in 0..seq_len {
                    x_batch[b * seq_len + t] = train_bytes[off + t] as usize;
                    y_batch[b * seq_len + t] = train_bytes[off + t + 1] as usize;
                }
            }

            model.zero_grad();
            let (logits, _aux_l1, tape) = model.forward(&x_batch, batch, seq_len);
            let (_ce, dlogits) =
                backend::cross_entropy(&logits, &y_batch, batch * seq_len, BYTE_VOCAB);
            model.backward(&dlogits, &tape, batch, seq_len);

            // Warmup + cosine-ish decay
            let warm = (step as f32 / 12.0).min(1.0);
            let decay = 0.25 + 0.75 * (1.0 - (step as f32) / (steps as f32));
            let lr = 4.8e-3 * warm * decay;
            model.step_opt(lr, 1e-2, step);
        }
        backend::sync();
        let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Evaluate exact UTF-8-normalized Bits-per-Byte (BPB) across held-out validation stream
        let n_val_seqs = (val_bytes.len() - 260) / seq_len;
        let eval_batches = (n_val_seqs / batch).max(1);
        let mut total_nats = 0.0f64;
        let mut total_eval_bytes = 0usize;
        for eb in 0..eval_batches {
            for b in 0..batch {
                let off = (eb * batch + b) * seq_len;
                for t in 0..seq_len {
                    x_batch[b * seq_len + t] = val_bytes[off + t] as usize;
                    y_batch[b * seq_len + t] = val_bytes[off + t + 1] as usize;
                }
            }
            let (logits, _, _) = model.forward(&x_batch, batch, seq_len);
            let (ce_mean, _) =
                backend::cross_entropy(&logits, &y_batch, batch * seq_len, BYTE_VOCAB);
            total_nats += (ce_mean as f64) * ((batch * seq_len) as f64);
            total_eval_bytes += batch * seq_len;
        }
        let val_bpb = ((total_nats / (total_eval_bytes as f64)) as f32) / LN_2;

        // Evaluate 3-way context-switched polysemous pattern recall on held-out probes (batched GPU eval)
        let poly_hits = eval_polysemous_probes_batched(&model, &probes, seq_len);
        let poly_acc = 100.0 * (poly_hits as f32) / (probes.len() as f32);

        println!(
            "  {:33} | params={:7} | UTF-8 BPB={:.4} | polysemy_recall={:5.2}% ({}/{}) | {:.1}s",
            name,
            n_params,
            val_bpb,
            poly_acc,
            poly_hits,
            probes.len(),
            train_ms / 1000.0
        );

        rows_out.push(ExpBRow {
            model_name: name,
            num_params: n_params,
            val_bpb,
            polysemous_recall_acc_pct: poly_acc,
            train_ms,
        });
    }

    rows_out
}

// =============================================================================
// 8. JSON Serialization (`std` only) & CLI Entry Point
// =============================================================================

fn write_results_json(
    verify_opt: Option<&VerifyReport>,
    exp_a: &[ExpARow],
    exp_b: &[ExpBRow],
    elapsed_s: f64,
) {
    let mut s = String::with_capacity(4096);
    s.push_str("{\n");
    s.push_str("  \"experiment\": \"idea5_hnet_ube_factor\",\n");
    s.push_str("  \"date\": \"2026-12-12\",\n");
    s.push_str(&format!("  \"backend\": \"{}\",\n", backend::backend_name()));
    s.push_str(&format!("  \"total_elapsed_sec\": {:.3},\n", elapsed_s));
    s.push_str("  \"references\": [\n");
    s.push_str("    \"arXiv:2610.22071 (Kim 2026-10: UBE Low-Byte-First Multilingual Boundary Prediction)\",\n");
    s.push_str("    \"arXiv:2609.35578 (Yang et al. 2026-09: FactorEngram Basis-Level Gating)\",\n");
    s.push_str("    \"arXiv:2607.29065 (Lim & Chieu 2026-07: Streaming Polynomial Byte-Equivalence Hash)\",\n");
    s.push_str("    \"arXiv:2611.05255 (Khadangi 2026-11: DEEPMEM Lossless Bipolar Lifting Carrier & R=2 Bottleneck)\"\n");
    s.push_str("  ],\n");

    if let Some(v) = verify_opt {
        s.push_str("  \"verification\": {\n");
        s.push_str(&format!("    \"ube_mismatches\": {},\n", v.ube_mismatches));
        s.push_str(&format!("    \"ube_be_mismatches\": {},\n", v.ube_be_mismatches));
        s.push_str(&format!("    \"ja_utf8_bytes\": {},\n", v.ja_utf8_bytes));
        s.push_str(&format!("    \"ja_ube_symbols\": {},\n", v.ja_ube_symbols));
        s.push_str(&format!("    \"ja_symbol_compression_pct\": {:.4},\n", v.ja_compression_pct));
        s.push_str(&format!("    \"poly_hash_mismatches\": {},\n", v.poly_hash_mismatches));
        s.push_str(&format!("    \"poly_hash_trials\": {},\n", v.poly_hash_trials));
        s.push_str(&format!("    \"carrier_8bit_max_abs_diff\": {:.6e},\n", v.carrier_8bit_max_abs_diff));
        s.push_str(&format!("    \"carrier_9bit_max_abs_diff\": {:.6e},\n", v.carrier_9bit_max_abs_diff));
        s.push_str(&format!("    \"carrier_bit_mismatches\": {},\n", v.carrier_bit_mismatches));
        s.push_str(&format!(
            "    \"deepmem_causality_max_prefix_diff\": {:.6e},\n",
            v.deepmem_causality_max_prefix_diff
        ));
        s.push_str(&format!(
            "    \"factor_engram_grad_max_rel_err\": {:.6e},\n",
            v.factor_engram_grad_max_rel_err
        ));
        s.push_str(&format!(
            "    \"deepmem_grad_max_rel_err\": {:.6e}\n",
            v.deepmem_grad_max_rel_err
        ));
        s.push_str("  },\n");
    }

    s.push_str("  \"experiment_a_k1_boundary_prediction\": [\n");
    for (i, r) in exp_a.iter().enumerate() {
        s.push_str("    {\n");
        s.push_str(&format!("      \"encoding\": \"{}\",\n", r.encoding));
        s.push_str(&format!("      \"total_eval_symbols\": {},\n", r.total_eval_symbols));
        s.push_str(&format!("      \"symbol_savings_pct\": {:.4},\n", r.symbol_savings_pct));
        s.push_str(&format!(
            "      \"scalar_boundary_error_pct\": {:.4},\n",
            r.scalar_boundary_error_pct
        ));
        s.push_str(&format!("      \"boundary_f1_pct\": {:.4},\n", r.boundary_f1_pct));
        s.push_str(&format!(
            "      \"same_page_pair_acc_pct\": {:.4}\n",
            r.same_page_pair_acc_pct
        ));
        s.push_str(if i + 1 == exp_a.len() { "    }\n" } else { "    },\n" });
    }
    s.push_str("  ],\n");

    s.push_str("  \"experiment_b_multilingual_bpb_and_polysemy\": [\n");
    for (i, r) in exp_b.iter().enumerate() {
        s.push_str("    {\n");
        s.push_str(&format!("      \"model\": \"{}\",\n", r.model_name));
        s.push_str(&format!("      \"num_params\": {},\n", r.num_params));
        s.push_str(&format!("      \"utf8_normalized_bpb\": {:.4},\n", r.val_bpb));
        s.push_str(&format!(
            "      \"polysemous_recall_acc_pct\": {:.4},\n",
            r.polysemous_recall_acc_pct
        ));
        s.push_str(&format!("      \"train_ms\": {:.2}\n", r.train_ms));
        s.push_str(if i + 1 == exp_b.len() { "    }\n" } else { "    },\n" });
    }
    s.push_str("  ]\n");
    s.push_str("}\n");

    let _ = fs::create_dir_all("experiments");
    let out_path = "experiments/idea5_hnet_ube_factor.json";
    fs::write(out_path, s).expect("Failed to write experiments/idea5_hnet_ube_factor.json");
    println!("\n[Saved JSON] {}", out_path);
}

pub fn run_cli(args: &[String]) {
    let mode = args.first().map(|s| s.as_str()).unwrap_or("all");
    match mode {
        "help" | "--help" | "-h" => {
            println!("Usage: idea5_runner [verify | bench | all | help]");
            println!("  verify : Run UBE bijectivity, PolyHash equivalence, DEEPMEM invertibility/causality & FD gradchecks");
            println!("  bench  : Run Experiment A (UTF-8 vs UBE-BE vs UBE k=1) & Experiment B (FactorEngram + DEEPMEM) and save JSON");
            println!("  all    : Run verify + bench (default)");
        }
        "verify" => {
            let t0 = Instant::now();
            let _ = run_verify();
            println!("[Verify Complete in {:.2}s]", t0.elapsed().as_secs_f64());
        }
        "bench" => {
            let t0 = Instant::now();
            let exp_a = run_experiment_a();
            let exp_b = run_experiment_b();
            let elapsed = t0.elapsed().as_secs_f64();
            write_results_json(None, &exp_a, &exp_b, elapsed);
            println!("[Bench Complete in {:.2}s]", elapsed);
        }
        "all" | _ => {
            let t0 = Instant::now();
            let v = run_verify();
            let exp_a = run_experiment_a();
            let exp_b = run_experiment_b();
            let elapsed = t0.elapsed().as_secs_f64();
            write_results_json(Some(&v), &exp_a, &exp_b, elapsed);
            println!("[All Complete in {:.2}s]", elapsed);
        }
    }
}
