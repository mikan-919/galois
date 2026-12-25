//! Exact `.hcpt` (`HCPT03A1`) binary checkpoint encoder, quantizer, and self-test decoder.

use std::fs;
use std::path::Path;

use super::spec::{
    engram_hd_for_dbyte, Galois03aSpec, HcptModelDims, ENGRAM_SLOTS, MAX_B_PER_WORD, MAX_LOOPS,
    UMES_BANK_LEN, UMES_TOTAL_DIM,
};

pub const HCPT_MAGIC: &[u8; 8] = b"HCPT03A1";
pub const HCPT_VERSION: u32 = 1;
pub const HCPT_FLAGS: u32 = 0;

pub const FNV1A_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
pub const FNV1A_PRIME: u64 = 0x100000001b3;

/// Tensor storage dtype tag inside `.hcpt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HcptDtype {
    F32 = 0,
    Bf16 = 1,
    I8RowScale = 2,
}

impl HcptDtype {
    pub fn from_str_flag(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "bf16" => Ok(Self::Bf16),
            "i8" | "int8" | "i8rowscale" => Ok(Self::I8RowScale),
            other => Err(format!(
                "unsupported --dtype '{}'; expected f32 | bf16 | i8",
                other
            )),
        }
    }

    pub fn from_u8(tag: u8) -> Result<Self, String> {
        match tag {
            0 => Ok(Self::F32),
            1 => Ok(Self::Bf16),
            2 => Ok(Self::I8RowScale),
            other => Err(format!("unknown HCPT tensor dtype tag {}", other)),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::I8RowScale => "i8",
        }
    }
}

/// Computes FNV-1a 64-bit checksum over `bytes`.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = FNV1A_OFFSET_BASIS;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

/// Converts `f32` to IEEE-754 `bf16` bits using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    if val.is_nan() {
        return 0x7fc0;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts `bf16` bits back to `f32`.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Encodes a 2D tensor `[rows, cols]` as symmetric per-row `i8` with `f32` row scales.
/// Layout: `rows * f32` little-endian scales followed by `rows * cols` `i8` bytes.
pub fn encode_i8_row_scale(data: &[f32], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    if data.len()
        != rows
            .checked_mul(cols)
            .ok_or_else(|| "dims overflow".to_string())?
    {
        return Err(format!(
            "i8_row_scale size mismatch: data.len()={} != {}*{}",
            data.len(),
            rows,
            cols
        ));
    }
    let mut scales = Vec::with_capacity(rows);
    let mut quants = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let mut max_abs = 0.0f32;
        for &x in row {
            let a = x.abs();
            if a.is_finite() && a > max_abs {
                max_abs = a;
            }
        }
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let inv_scale = 1.0 / scale;
        scales.push(scale);
        for &x in row {
            let q = if x.is_finite() {
                (x * inv_scale).round().clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            quants.push(q as u8);
        }
    }
    let mut out = Vec::with_capacity(rows * 4 + quants.len());
    for s in scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out.extend_from_slice(&quants);
    Ok(out)
}

/// Decodes a 2D `I8RowScale` tensor back into `f32`.
pub fn decode_i8_row_scale(raw: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    let scale_bytes = rows
        .checked_mul(4)
        .ok_or_else(|| "rows overflow".to_string())?;
    let elem_count = rows
        .checked_mul(cols)
        .ok_or_else(|| "dims overflow".to_string())?;
    if raw.len() != scale_bytes + elem_count {
        return Err(format!(
            "i8_row_scale raw len mismatch: {} != {}",
            raw.len(),
            scale_bytes + elem_count
        ));
    }
    let mut out = Vec::with_capacity(elem_count);
    for r in 0..rows {
        let sb = &raw[r * 4..(r + 1) * 4];
        let scale = f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
        let qrow = &raw[scale_bytes + r * cols..scale_bytes + (r + 1) * cols];
        for &qb in qrow {
            out.push((qb as i8 as f32) * scale);
        }
    }
    Ok(out)
}

/// A named FP32 tensor ready to be serialized into `.hcpt`.
#[derive(Clone, Debug)]
pub struct HcptTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub data: Vec<f32>,
}

impl HcptTensor {
    pub fn new(name: impl Into<String>, dims: Vec<u64>, data: Vec<f32>) -> Result<Self, String> {
        let name = name.into();
        let expected: u64 = dims
            .iter()
            .copied()
            .try_fold(1u64, |acc, d| acc.checked_mul(d))
            .ok_or_else(|| format!("tensor '{}' dims overflow", name))?;
        if expected != data.len() as u64 {
            return Err(format!(
                "tensor '{}' element count mismatch: dims {:?} expect {}, got {}",
                name,
                dims,
                expected,
                data.len()
            ));
        }
        Ok(Self { name, dims, data })
    }

    /// Selects the wire dtype: 2D weight matrices quantize to `I8RowScale`, while 1D norms/biases
    /// (and tiny `[6, 4]` loop write tables) stay `F32` when `--dtype i8` is requested.
    pub fn effective_dtype(&self, requested: HcptDtype) -> HcptDtype {
        match requested {
            HcptDtype::I8RowScale if self.dims.len() == 2 && self.dims[1] >= 8 => {
                HcptDtype::I8RowScale
            }
            HcptDtype::I8RowScale => HcptDtype::F32,
            other => other,
        }
    }
}

/// Returns the exact canonical `(name, dims)` schema for every causal `Galois-03a` tensor.
/// Axis-2 `Bi-UICE` (`bi_sweeps`, `td_cond`, `mask_anchors`) and `ParallelWordSurfaceDiffuser`
/// are strictly excluded.
pub fn canonical_tensor_specs(spec: &Galois03aSpec) -> Vec<(String, Vec<u64>)> {
    let mut out = Vec::new();
    let d2 = spec.d2 as u64;
    let f2l = spec.ffn2_left as u64;
    let f2r = spec.ffn2_right as u64;
    let n_left = spec.n_t2_left.clamp(1, 2);
    let hd_eng = engram_hd_for_dbyte(spec.d2) as u64;

    let d3 = spec.d3 as u64;
    let hm = (spec.h3_mem.max(1)) as u64;
    let d_mem = hm * 16;
    let f3o = spec.ffn3_outer as u64;
    let f3c = spec.ffn3_core as u64;
    let k_hyp = spec.k_hyp as u64;
    let b_q = (d3 / 4).max(1);
    let rb = (spec.arl_r_bridge.max(1)) as u64;
    let ml = MAX_LOOPS as u64;

    // 1. ByteWing (`bw.*`)
    out.push(("bw.byte_emb".to_string(), vec![256, d2]));
    for i in 0..n_left {
        out.push((format!("bw.left.{i}.norm1"), vec![d2]));
        out.push((format!("bw.left.{i}.w_qkv"), vec![3 * d2, d2]));
        out.push((format!("bw.left.{i}.w_o"), vec![d2, d2]));
        out.push((format!("bw.left.{i}.norm2"), vec![d2]));
        out.push((format!("bw.left.{i}.w_up"), vec![f2l, d2]));
        out.push((format!("bw.left.{i}.w_down"), vec![d2, f2l]));
    }
    out.push((
        "bw.w_word_pack".to_string(),
        vec![d2, (MAX_B_PER_WORD as u64) * d2],
    ));
    out.push(("bw.norm_word_left".to_string(), vec![d2]));
    out.push(("bw.norm_umes_w".to_string(), vec![d2]));
    out.push(("bw.w_umes_k".to_string(), vec![UMES_TOTAL_DIM as u64, d2]));
    out.push(("bw.w_umes_v".to_string(), vec![UMES_TOTAL_DIM as u64, d2]));
    out.push(("bw.w_umes_beta".to_string(), vec![4, d2]));
    out.push(("bw.umes_proto".to_string(), vec![UMES_BANK_LEN as u64]));
    out.push(("bw.umes_init_k".to_string(), vec![UMES_BANK_LEN as u64]));
    out.push(("bw.umes_init_v".to_string(), vec![UMES_BANK_LEN as u64]));
    out.push(("bw.w_bos".to_string(), vec![d2]));
    out.push(("bw.norm_prev_word".to_string(), vec![d2]));
    out.push(("bw.w_prev_word".to_string(), vec![d2, d2]));
    out.push(("bw.norm_umes_q".to_string(), vec![d2]));
    out.push(("bw.w_umes_q".to_string(), vec![UMES_TOTAL_DIM as u64, d2]));
    out.push(("bw.w_umes_out".to_string(), vec![d2, UMES_TOTAL_DIM as u64]));
    out.push(("bw.byte_bos".to_string(), vec![d2]));
    out.push(("bw.prefix_emb0".to_string(), vec![257, d2]));
    out.push(("bw.prefix_emb1".to_string(), vec![257, d2]));
    out.push(("bw.prefix_emb2".to_string(), vec![257, d2]));
    out.push(("bw.engram0".to_string(), vec![ENGRAM_SLOTS as u64, hd_eng]));
    out.push(("bw.engram1".to_string(), vec![ENGRAM_SLOTS as u64, hd_eng]));
    out.push(("bw.engram2".to_string(), vec![ENGRAM_SLOTS as u64, hd_eng]));
    out.push(("bw.engram3".to_string(), vec![ENGRAM_SLOTS as u64, hd_eng]));
    out.push(("bw.w_engram_proj".to_string(), vec![d2, 4 * hd_eng]));
    out.push((
        "bw.byte_word_slot_emb".to_string(),
        vec![MAX_B_PER_WORD as u64, d2],
    ));
    for i in 0..spec.n_t2_right {
        out.push((format!("bw.right.{i}.norm1"), vec![d2]));
        out.push((format!("bw.right.{i}.w_qkv"), vec![3 * d2, d2]));
        out.push((format!("bw.right.{i}.w_o"), vec![d2, d2]));
        out.push((format!("bw.right.{i}.norm2"), vec![d2]));
        out.push((format!("bw.right.{i}.w_up"), vec![f2r, d2]));
        out.push((format!("bw.right.{i}.w_down"), vec![d2, f2r]));
    }
    out.push(("bw.norm_head".to_string(), vec![d2]));
    out.push(("bw.w_hi".to_string(), vec![16, d2]));
    out.push(("bw.w_lo".to_string(), vec![256, d2]));

    // 2. Causal WordTrunk (`tr.*`)
    out.push(("tr.w_word_in".to_string(), vec![d3, d2]));
    out.push(("tr.z_bos_raw".to_string(), vec![d3]));
    for i in 0..spec.n_prelude {
        out.push((format!("tr.prelude.{i}.norm1"), vec![d3]));
        out.push((format!("tr.prelude.{i}.w_qkv"), vec![3 * d3, d3]));
        out.push((format!("tr.prelude.{i}.w_omega"), vec![2 * d3, d3]));
        out.push((format!("tr.prelude.{i}.w_o"), vec![d3, d3]));
        out.push((format!("tr.prelude.{i}.norm2"), vec![d3]));
        out.push((format!("tr.prelude.{i}.w_up"), vec![f3o, d3]));
        out.push((format!("tr.prelude.{i}.w_down"), vec![d3, f3o]));
    }
    for i in 0..spec.n_core {
        out.push((format!("tr.core.{i}.norm1"), vec![d3]));
        out.push((format!("tr.core.{i}.w_qkv"), vec![3 * d3, d3]));
        out.push((format!("tr.core.{i}.w_omega"), vec![2 * d3, d3]));
        out.push((format!("tr.core.{i}.w_o_swa"), vec![d3, d3]));
        out.push((format!("tr.core.{i}.w_q_mem"), vec![d_mem, d3]));
        out.push((format!("tr.core.{i}.w_k_mem"), vec![d_mem, d3]));
        out.push((format!("tr.core.{i}.w_v_mem"), vec![d_mem, d3]));
        out.push((format!("tr.core.{i}.theta_qaks"), vec![hm]));
        out.push((format!("tr.core.{i}.w_router"), vec![4, d3]));
        out.push((format!("tr.core.{i}.w_write_gate"), vec![hm, d3]));
        out.push((format!("tr.core.{i}.w_o_mem"), vec![d3, d_mem]));
        out.push((format!("tr.core.{i}.norm2"), vec![d3]));
        out.push((format!("tr.core.{i}.w_up"), vec![f3c, d3]));
        out.push((format!("tr.core.{i}.w_down"), vec![d3, f3c]));
    }
    out.push(("tr.loop_emb".to_string(), vec![ml, d3]));
    out.push(("tr.beta_write".to_string(), vec![ml, 4]));
    out.push(("tr.lambda_loop".to_string(), vec![ml]));
    out.push(("tr.alpha_loop".to_string(), vec![ml]));
    out.push((
        "tr.router_bal_bias".to_string(),
        vec![spec.n_core as u64, 4],
    ));
    for i in 0..spec.n_coda {
        out.push((format!("tr.coda.{i}.norm1"), vec![d3]));
        out.push((format!("tr.coda.{i}.w_qkv"), vec![3 * d3, d3]));
        out.push((format!("tr.coda.{i}.w_omega"), vec![2 * d3, d3]));
        out.push((format!("tr.coda.{i}.w_o"), vec![d3, d3]));
        out.push((format!("tr.coda.{i}.norm2"), vec![d3]));
        out.push((format!("tr.coda.{i}.w_up"), vec![f3o, d3]));
        out.push((format!("tr.coda.{i}.w_down"), vec![d3, f3o]));
    }
    out.push(("tr.norm_out".to_string(), vec![d3]));
    out.push(("tr.op_head.w_op".to_string(), vec![k_hyp * 10 * b_q, d3]));
    out.push(("tr.op_head.gamma".to_string(), vec![k_hyp * b_q]));
    out.push(("tr.op_head.w_pi".to_string(), vec![k_hyp, d3]));
    out.push(("tr.op_head.w_ver".to_string(), vec![d3, d3]));
    out.push(("tr.g_op_mix".to_string(), vec![1]));
    out.push((
        "tr.w_word_to_byte_slots".to_string(),
        vec![(MAX_B_PER_WORD as u64) * d2, d3],
    ));
    out.push(("tr.w_to_byte_ctx".to_string(), vec![d2, d3]));
    out.push(("tr.arl.w_bridge_down".to_string(), vec![rb, d3]));
    out.push(("tr.arl.w_bridge_up".to_string(), vec![d3, rb]));
    out.push(("tr.arl.w_commit_p".to_string(), vec![ml, d3]));
    out.push(("tr.arl.w_commit_delta".to_string(), vec![ml, d3]));
    out.push(("tr.arl.b_commit".to_string(), vec![ml]));
    out.push(("tr.arl.w_route_z".to_string(), vec![ml, d3]));
    out.push(("tr.arl.w_route_gap".to_string(), vec![ml, d3]));
    out.push(("tr.arl.scale_route_gap".to_string(), vec![ml]));
    out.push(("tr.arl.bias_route".to_string(), vec![ml]));

    out
}

/// Returns the exact canonical `Galois-03a` tensor names in wire export order.
pub fn canonical_tensor_names(spec: &Galois03aSpec) -> Vec<String> {
    canonical_tensor_specs(spec)
        .into_iter()
        .map(|(n, _)| n)
        .collect()
}

/// Checks whether a tensor name belongs to forbidden Axis-2 (`Bi-UICE` / surface diffuser) state.
pub fn is_forbidden_axis2_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("bi_uice")
        || lower.contains("bi_sweeps")
        || lower.contains("td_cond")
        || lower.contains("mask_anchor")
        || lower.contains("diffuser")
        || lower.contains("w_self_cond")
        || lower.contains("w_conf_")
        || lower.contains("w_step_op")
}

/// Encodes a complete `.hcpt` (`HCPT03A1`) byte buffer.
pub fn encode_hcpt(
    spec: &Galois03aSpec,
    step: u64,
    val_bpb: f64,
    requested_dtype: HcptDtype,
    tensors: &[HcptTensor],
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(65536);
    out.extend_from_slice(HCPT_MAGIC);
    out.extend_from_slice(&HCPT_VERSION.to_le_bytes());
    out.extend_from_slice(&HCPT_FLAGS.to_le_bytes());
    out.extend_from_slice(&step.to_le_bytes());
    out.extend_from_slice(&val_bpb.to_le_bytes());

    let preset_bytes = spec.preset.as_bytes();
    out.extend_from_slice(&(preset_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(preset_bytes);

    let dims = spec.hcpt_dims();
    dims.write_le(&mut out);

    out.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
    for t in tensors {
        if is_forbidden_axis2_tensor(&t.name) {
            return Err(format!(
                "refusing to export Axis-2 Bi-UICE/diffuser tensor '{}' in HCPT03A1",
                t.name
            ));
        }
        let name_bytes = t.name.as_bytes();
        out.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        let eff_dtype = t.effective_dtype(requested_dtype);
        out.push(eff_dtype as u8);

        let payload: Vec<u8> = match eff_dtype {
            HcptDtype::F32 => {
                let mut b = Vec::with_capacity(t.data.len() * 4);
                for &v in &t.data {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                b
            }
            HcptDtype::Bf16 => {
                let mut b = Vec::with_capacity(t.data.len() * 2);
                for &v in &t.data {
                    b.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
                b
            }
            HcptDtype::I8RowScale => {
                encode_i8_row_scale(&t.data, t.dims[0] as usize, t.dims[1] as usize)?
            }
        };
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&payload);
    }

    let hash = fnv1a64(&out);
    out.extend_from_slice(&hash.to_le_bytes());
    Ok(out)
}

/// Decoded header summary returned by [`verify_hcpt_bytes`].
#[derive(Clone, Debug, PartialEq)]
pub struct HcptVerifiedSummary {
    pub version: u32,
    pub flags: u32,
    pub step: u64,
    pub val_bpb: f64,
    pub preset: String,
    pub dims: HcptModelDims,
    pub tensor_count: usize,
    pub tensor_names: Vec<String>,
    pub dtypes: Vec<HcptDtype>,
    pub footer_hash: u64,
}

/// Verifies magic, version, FNV-1a 64-bit footer checksum, dims, tensor records, and absence of Axis-2 tensors.
pub fn verify_hcpt_bytes(bytes: &[u8]) -> Result<HcptVerifiedSummary, String> {
    if bytes.len() < 8 + 4 + 4 + 8 + 8 + 4 + 88 + 4 + 8 {
        return Err(format!("hcpt buffer too short: {} bytes", bytes.len()));
    }
    let body_len = bytes.len() - 8;
    let body = &bytes[..body_len];
    let expected_hash = fnv1a64(body);
    let stored_hash = u64::from_le_bytes([
        bytes[body_len],
        bytes[body_len + 1],
        bytes[body_len + 2],
        bytes[body_len + 3],
        bytes[body_len + 4],
        bytes[body_len + 5],
        bytes[body_len + 6],
        bytes[body_len + 7],
    ]);
    if expected_hash != stored_hash {
        return Err(format!(
            "FNV-1a checksum mismatch: expected 0x{:016x}, got 0x{:016x}",
            expected_hash, stored_hash
        ));
    }

    let mut cur = 0usize;
    let magic = &body[cur..cur + 8];
    cur += 8;
    if magic != HCPT_MAGIC {
        return Err(format!("invalid HCPT magic: {:?}", magic));
    }
    let read_u32 = |buf: &[u8], c: &mut usize| -> Result<u32, String> {
        let e = c.checked_add(4).ok_or_else(|| "overflow".to_string())?;
        let s = buf.get(*c..e).ok_or_else(|| "truncated u32".to_string())?;
        *c = e;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let read_u64 = |buf: &[u8], c: &mut usize| -> Result<u64, String> {
        let e = c.checked_add(8).ok_or_else(|| "overflow".to_string())?;
        let s = buf.get(*c..e).ok_or_else(|| "truncated u64".to_string())?;
        *c = e;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    };
    let read_f64 = |buf: &[u8], c: &mut usize| -> Result<f64, String> {
        let e = c.checked_add(8).ok_or_else(|| "overflow".to_string())?;
        let s = buf.get(*c..e).ok_or_else(|| "truncated f64".to_string())?;
        *c = e;
        Ok(f64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    };

    let version = read_u32(body, &mut cur)?;
    if version != HCPT_VERSION {
        return Err(format!("unsupported HCPT version {}", version));
    }
    let flags = read_u32(body, &mut cur)?;
    let step = read_u64(body, &mut cur)?;
    let val_bpb = read_f64(body, &mut cur)?;
    let preset_len = read_u32(body, &mut cur)? as usize;
    let preset_end = cur
        .checked_add(preset_len)
        .ok_or_else(|| "preset len overflow".to_string())?;
    let preset = std::str::from_utf8(
        body.get(cur..preset_end)
            .ok_or_else(|| "truncated preset".to_string())?,
    )
    .map_err(|e| format!("invalid preset utf8: {}", e))?
    .to_string();
    cur = preset_end;

    let dims = HcptModelDims::read_le(body, &mut cur)?;
    let n_tensors = read_u32(body, &mut cur)? as usize;
    let mut tensor_names = Vec::with_capacity(n_tensors);
    let mut dtypes = Vec::with_capacity(n_tensors);

    for _ in 0..n_tensors {
        let name_len = read_u32(body, &mut cur)? as usize;
        let name_end = cur
            .checked_add(name_len)
            .ok_or_else(|| "name len overflow".to_string())?;
        let name = std::str::from_utf8(
            body.get(cur..name_end)
                .ok_or_else(|| "truncated name".to_string())?,
        )
        .map_err(|e| format!("invalid tensor name utf8: {}", e))?
        .to_string();
        cur = name_end;

        if is_forbidden_axis2_tensor(&name) {
            return Err(format!(
                "forbidden Axis-2 tensor found in HCPT03A1: {}",
                name
            ));
        }

        let ndim = read_u32(body, &mut cur)? as usize;
        let mut tdims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            tdims.push(read_u64(body, &mut cur)?);
        }
        let dtype_tag = *body
            .get(cur)
            .ok_or_else(|| "truncated dtype tag".to_string())?;
        cur += 1;
        let dtype = HcptDtype::from_u8(dtype_tag)?;
        let data_len = read_u64(body, &mut cur)? as usize;
        let data_end = cur
            .checked_add(data_len)
            .ok_or_else(|| "data len overflow".to_string())?;
        let raw = body
            .get(cur..data_end)
            .ok_or_else(|| format!("truncated payload for {}", name))?;
        cur = data_end;

        let elem_count: usize = tdims
            .iter()
            .copied()
            .try_fold(1usize, |acc, d| acc.checked_mul(d as usize))
            .ok_or_else(|| format!("dims overflow for {}", name))?;
        match dtype {
            HcptDtype::F32 => {
                if raw.len() != elem_count * 4 {
                    return Err(format!("f32 length mismatch for {}", name));
                }
            }
            HcptDtype::Bf16 => {
                if raw.len() != elem_count * 2 {
                    return Err(format!("bf16 length mismatch for {}", name));
                }
            }
            HcptDtype::I8RowScale => {
                if tdims.len() != 2 {
                    return Err(format!(
                        "i8_row_scale requires 2D tensor, got {}D for {}",
                        tdims.len(),
                        name
                    ));
                }
                let expected = (tdims[0] as usize) * 4 + elem_count;
                if raw.len() != expected {
                    return Err(format!("i8 length mismatch for {}", name));
                }
            }
        }
        tensor_names.push(name);
        dtypes.push(dtype);
    }

    if cur != body.len() {
        return Err(format!(
            "trailing bytes in HCPT body: {} != {}",
            cur,
            body.len()
        ));
    }

    Ok(HcptVerifiedSummary {
        version,
        flags,
        step,
        val_bpb,
        preset,
        dims,
        tensor_count: n_tensors,
        tensor_names,
        dtypes,
        footer_hash: stored_hash,
    })
}

/// Decodes a verified `HCPT03A1` byte buffer back into `(HcptVerifiedSummary, Vec<HcptTensor>)` (FP32).
pub fn decode_hcpt_tensors(bytes: &[u8]) -> Result<(HcptVerifiedSummary, Vec<HcptTensor>), String> {
    let summary = verify_hcpt_bytes(bytes)?;
    let body = &bytes[..bytes.len() - 8];
    let mut cur = 8 + 4 + 4 + 8 + 8; // magic + version + flags + step + val_bpb
    let preset_len =
        u32::from_le_bytes([body[cur], body[cur + 1], body[cur + 2], body[cur + 3]]) as usize;
    cur += 4 + preset_len + 88; // preset + HcptModelDims (88 bytes)
    let n_tensors =
        u32::from_le_bytes([body[cur], body[cur + 1], body[cur + 2], body[cur + 3]]) as usize;
    cur += 4;

    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name_len =
            u32::from_le_bytes([body[cur], body[cur + 1], body[cur + 2], body[cur + 3]]) as usize;
        cur += 4;
        let name = std::str::from_utf8(&body[cur..cur + name_len])
            .map_err(|e| e.to_string())?
            .to_string();
        cur += name_len;

        let ndim =
            u32::from_le_bytes([body[cur], body[cur + 1], body[cur + 2], body[cur + 3]]) as usize;
        cur += 4;
        let mut tdims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let s = &body[cur..cur + 8];
            tdims.push(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]));
            cur += 8;
        }
        let dtype = HcptDtype::from_u8(body[cur])?;
        cur += 1;
        let s = &body[cur..cur + 8];
        let data_len =
            u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as usize;
        cur += 8;
        let raw = &body[cur..cur + data_len];
        cur += data_len;

        let elem_count: usize = tdims.iter().copied().map(|d| d as usize).product();
        let data = match dtype {
            HcptDtype::F32 => {
                let mut v = Vec::with_capacity(elem_count);
                for ch in raw.chunks_exact(4) {
                    v.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
                v
            }
            HcptDtype::Bf16 => {
                let mut v = Vec::with_capacity(elem_count);
                for ch in raw.chunks_exact(2) {
                    v.push(bf16_bits_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
                v
            }
            HcptDtype::I8RowScale => {
                decode_i8_row_scale(raw, tdims[0] as usize, tdims[1] as usize)?
            }
        };
        tensors.push(HcptTensor::new(name, tdims, data)?);
    }
    Ok((summary, tensors))
}

/// Writes encoded `.hcpt` bytes to `path` and returns the FNV-1a footer hash.
pub fn write_hcpt_file(
    path: impl AsRef<Path>,
    spec: &Galois03aSpec,
    step: u64,
    val_bpb: f64,
    dtype: HcptDtype,
    tensors: &[HcptTensor],
) -> Result<u64, String> {
    let bytes = encode_hcpt(spec, step, val_bpb, dtype, tensors)?;
    let hash = u64::from_le_bytes([
        bytes[bytes.len() - 8],
        bytes[bytes.len() - 7],
        bytes[bytes.len() - 6],
        bytes[bytes.len() - 5],
        bytes[bytes.len() - 4],
        bytes[bytes.len() - 3],
        bytes[bytes.len() - 2],
        bytes[bytes.len() - 1],
    ]);
    let p = path.as_ref();
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {}", e))?;
        }
    }
    fs::write(p, &bytes).map_err(|e| format!("write '{}' failed: {}", p.display(), e))?;
    Ok(hash)
}

/// Builds a deterministic synthetic tensor list with 100% exact `Galois-03a` shapes.
/// Every exported tensor matches `HalfcutEngine::from_hcpt` element-for-element.
pub fn build_synthetic_canonical_tensors(spec: &Galois03aSpec) -> Vec<HcptTensor> {
    let schema = canonical_tensor_specs(spec);
    let mut out = Vec::with_capacity(schema.len());
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for (name, dims) in schema {
        let count: usize = dims.iter().copied().product::<u64>() as usize;
        let is_unit_norm = name.contains("norm") || name.ends_with("scale_route_gap");
        let mut data = Vec::with_capacity(count);
        if is_unit_norm {
            data.resize(count, 1.0f32);
        } else {
            let scale = 1.0 / ((dims.last().copied().unwrap_or(1).max(1) as f32).sqrt());
            for _ in 0..count {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let u = ((state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32)
                    / ((1u32 << 24) as f32);
                data.push((u * 2.0 - 1.0) * scale * 0.5);
            }
        }
        out.push(HcptTensor::new(name, dims, data).expect("valid canonical tensor"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fnv1a64_known_vectors() {
        assert_eq!(fnv1a64(b""), 0xcbf29ce484222325);
        assert_eq!(fnv1a64(b"a"), 0xaf63dc4c8601ec8c);
        assert_eq!(fnv1a64(b"foobar"), 0x85944171f73967e8);
    }

    #[test]
    fn test_bf16_and_i8_roundtrip() {
        let vals = [-2.5f32, -1.0, -0.001, 0.0, 0.25, 1.5, 3.25, 12.0];
        for &v in &vals {
            let r = bf16_bits_to_f32(f32_to_bf16_bits(v));
            assert!((r - v).abs() <= v.abs() * 0.01 + 1e-6);
        }
        let encoded = encode_i8_row_scale(&vals, 2, 4).unwrap();
        let decoded = decode_i8_row_scale(&encoded, 2, 4).unwrap();
        for (a, b) in vals.iter().zip(decoded.iter()) {
            assert!((a - b).abs() <= a.abs() * 0.02 + 0.1);
        }
    }

    #[test]
    fn test_hcpt_encode_verify_all_dtypes_and_exact_param_sum() {
        let spec = Galois03aSpec::micro();
        let tensors = build_synthetic_canonical_tensors(&spec);
        let total_elems: u64 = tensors.iter().map(|t| t.data.len() as u64).sum();
        assert_eq!(total_elems, spec.param_accounting().galois_03a_total);

        for dtype in [HcptDtype::F32, HcptDtype::Bf16, HcptDtype::I8RowScale] {
            let bytes = encode_hcpt(&spec, 42, 1.234, dtype, &tensors).unwrap();
            let verified = verify_hcpt_bytes(&bytes).unwrap();
            assert_eq!(verified.version, 1);
            assert_eq!(verified.flags, 0);
            assert_eq!(verified.step, 42);
            assert!((verified.val_bpb - 1.234).abs() < 1e-9);
            assert_eq!(verified.preset, "micro-gradcheck");
            assert_eq!(verified.dims, spec.hcpt_dims());
            assert_eq!(verified.tensor_count, tensors.len());
            if dtype == HcptDtype::I8RowScale {
                assert!(verified.dtypes.contains(&HcptDtype::I8RowScale));
                assert!(verified.dtypes.contains(&HcptDtype::F32));
            }
            let mut tampered = bytes.clone();
            tampered[12] ^= 0x01;
            assert!(verify_hcpt_bytes(&tampered).is_err());
        }
    }
}
