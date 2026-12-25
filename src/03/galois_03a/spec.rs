//! Architecture specification and parameter accounting for `Galois-03a`.
//!
//! `Galois-03a` specializes `Galois-03` for causal $O(1)$-memory neural Japanese IME
//! conversion (Halfcut) by removing Axis 2 (`Bi-UICE` bidirectional block diffusion
//! and `ParallelWordSurfaceDiffuser`) while retaining:
//! - `ByteWing` (left/right causal byte wings, delayed 128-slot `U-MES-KV`, 4-order `Engram`)
//! - Causal `WordTrunk` (`Spin-VO-RoPE` SWA prelude/coda, looped core, `GOPA` operator head, `ARL` bridges)
//! - `Galois03ZbtContinuum` (zero-backprop Clock-1 / Clock-2 session adaptation)

use std::fmt;

pub const MAX_B_PER_WORD: usize = 10;
pub const MAX_LOOPS: usize = 6;
pub const ENGRAM_SLOTS: usize = 4096;
pub const UMES_TOTAL_DIM: usize = 64;
pub const UMES_BANK_LEN: usize = 2048; // 4 heads * 32 slots * 16 hd

#[inline]
pub fn engram_hd_for_dbyte(d_byte: usize) -> usize {
    (d_byte / 4).clamp(8, 64)
}

/// Exact 20 `u32` + 2 `f32` model dimension header written to `.hcpt` (`HCPT03A1`) checkpoints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HcptModelDims {
    pub d_byte: u32,
    pub h_byte: u32,
    pub ffn_byte: u32,
    pub n_byte_left: u32,
    pub n_byte_right: u32,
    pub d_trunk: u32,
    pub h_trunk: u32,
    pub h_mem: u32,
    pub ffn_outer: u32,
    pub ffn_core: u32,
    pub n_prelude: u32,
    pub n_core: u32,
    pub n_coda: u32,
    pub default_loops: u32,
    pub swa_trunk: u32,
    pub k_hyp: u32,
    pub r_prot: u32,
    pub r_fast: u32,
    pub arl_r_bridge: u32,
    pub arl_r_max: u32,
    pub rope_base: f32,
    pub dfa_penalty: f32,
}

impl HcptModelDims {
    /// Serializes the 20 `u32`s + 2 `f32`s (88 bytes) in exact Little-Endian wire order.
    pub fn write_le(&self, out: &mut Vec<u8>) {
        let u32_fields: [u32; 20] = [
            self.d_byte,
            self.h_byte,
            self.ffn_byte,
            self.n_byte_left,
            self.n_byte_right,
            self.d_trunk,
            self.h_trunk,
            self.h_mem,
            self.ffn_outer,
            self.ffn_core,
            self.n_prelude,
            self.n_core,
            self.n_coda,
            self.default_loops,
            self.swa_trunk,
            self.k_hyp,
            self.r_prot,
            self.r_fast,
            self.arl_r_bridge,
            self.arl_r_max,
        ];
        for v in u32_fields {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.rope_base.to_le_bytes());
        out.extend_from_slice(&self.dfa_penalty.to_le_bytes());
    }

    /// Reads the 20 `u32`s + 2 `f32`s (88 bytes) from `bytes` starting at `*cursor`.
    pub fn read_le(bytes: &[u8], cursor: &mut usize) -> Result<Self, String> {
        let read_u32 = |buf: &[u8], cur: &mut usize| -> Result<u32, String> {
            let end = cur
                .checked_add(4)
                .ok_or_else(|| "offset overflow".to_string())?;
            let slice = buf
                .get(*cur..end)
                .ok_or_else(|| "truncated header u32".to_string())?;
            *cur = end;
            Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
        };
        let read_f32 = |buf: &[u8], cur: &mut usize| -> Result<f32, String> {
            let end = cur
                .checked_add(4)
                .ok_or_else(|| "offset overflow".to_string())?;
            let slice = buf
                .get(*cur..end)
                .ok_or_else(|| "truncated header f32".to_string())?;
            *cur = end;
            Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
        };

        let d_byte = read_u32(bytes, cursor)?;
        let h_byte = read_u32(bytes, cursor)?;
        let ffn_byte = read_u32(bytes, cursor)?;
        let n_byte_left = read_u32(bytes, cursor)?;
        let n_byte_right = read_u32(bytes, cursor)?;
        let d_trunk = read_u32(bytes, cursor)?;
        let h_trunk = read_u32(bytes, cursor)?;
        let h_mem = read_u32(bytes, cursor)?;
        let ffn_outer = read_u32(bytes, cursor)?;
        let ffn_core = read_u32(bytes, cursor)?;
        let n_prelude = read_u32(bytes, cursor)?;
        let n_core = read_u32(bytes, cursor)?;
        let n_coda = read_u32(bytes, cursor)?;
        let default_loops = read_u32(bytes, cursor)?;
        let swa_trunk = read_u32(bytes, cursor)?;
        let k_hyp = read_u32(bytes, cursor)?;
        let r_prot = read_u32(bytes, cursor)?;
        let r_fast = read_u32(bytes, cursor)?;
        let arl_r_bridge = read_u32(bytes, cursor)?;
        let arl_r_max = read_u32(bytes, cursor)?;
        let rope_base = read_f32(bytes, cursor)?;
        let dfa_penalty = read_f32(bytes, cursor)?;

        Ok(Self {
            d_byte,
            h_byte,
            ffn_byte,
            n_byte_left,
            n_byte_right,
            d_trunk,
            h_trunk,
            h_mem,
            ffn_outer,
            ffn_core,
            n_prelude,
            n_core,
            n_coda,
            default_loops,
            swa_trunk,
            k_hyp,
            r_prot,
            r_fast,
            arl_r_bridge,
            arl_r_max,
            rope_base,
            dfa_penalty,
        })
    }
}

/// Complete architectural specification for `Galois-03a`, aligned 1-to-1 with
/// `galois_02::spec::Galois02Spec`, `galois_03::spec::Galois03Config`, and
/// `halfcut_format::Galois03aArchSpec`.
#[derive(Clone, Debug, PartialEq)]
pub struct Galois03aSpec {
    pub preset: String,
    pub d2: usize,
    pub h2: usize,
    pub ffn2_left: usize,
    pub ffn2_right: usize,
    pub n_t2_left: usize,
    pub n_t2_right: usize,
    pub d3: usize,
    pub h3: usize,
    pub h3_mem: usize,
    pub ffn3_outer: usize,
    pub ffn3_core: usize,
    pub n_prelude: usize,
    pub n_core: usize,
    pub n_coda: usize,
    pub default_loops: usize,
    pub swa_t3: usize,
    pub k_hyp: usize,
    pub r_prot: usize,
    pub r_fast: usize,
    pub arl_r_bridge: usize,
    pub arl_r_max: usize,
    pub rope_base: f32,
    pub dfa_penalty: f32,
}

impl Galois03aSpec {
    /// Exact `SPEC_MICRO` (`micro-gradcheck`) preset matching `galois_02::spec::SPEC_MICRO`.
    pub fn micro() -> Self {
        Self {
            preset: "micro-gradcheck".to_string(),
            d2: 32,
            h2: 1,
            ffn2_left: 48,
            ffn2_right: 48,
            n_t2_left: 1,
            n_t2_right: 2,
            d3: 64,
            h3: 2,
            h3_mem: 2,
            ffn3_outer: 96,
            ffn3_core: 96,
            n_prelude: 1,
            n_core: 2,
            n_coda: 1,
            default_loops: 2,
            swa_t3: 8,
            k_hyp: 4,
            r_prot: 8,
            r_fast: 16,
            arl_r_bridge: 8,
            arl_r_max: 3,
            rope_base: 10_000.0,
            dfa_penalty: 12.0,
        }
    }

    /// Exact `SPEC_MINI_8M` (`mini-8m`) preset matching `galois_02::spec::SPEC_MINI_8M`.
    pub fn mini_8m() -> Self {
        Self {
            preset: "mini-8m".to_string(),
            d2: 128,
            h2: 2,
            ffn2_left: 384,
            ffn2_right: 384,
            n_t2_left: 2,
            n_t2_right: 2,
            d3: 256,
            h3: 4,
            h3_mem: 8,
            ffn3_outer: 768,
            ffn3_core: 1408,
            n_prelude: 1,
            n_core: 4,
            n_coda: 1,
            default_loops: 3,
            swa_t3: 64,
            k_hyp: 4,
            r_prot: 16,
            r_fast: 32,
            arl_r_bridge: 32,
            arl_r_max: 4,
            rope_base: 10_000.0,
            dfa_penalty: 12.0,
        }
    }

    /// Exact `SPEC_GATE_48M` (`gate-48m`) preset matching `galois_02::spec::SPEC_GATE_48M`.
    pub fn gate_48m() -> Self {
        Self {
            preset: "gate-48m".to_string(),
            d2: 256,
            h2: 4,
            ffn2_left: 768,
            ffn2_right: 896,
            n_t2_left: 2,
            n_t2_right: 3,
            d3: 512,
            h3: 8,
            h3_mem: 16,
            ffn3_outer: 1536,
            ffn3_core: 2816,
            n_prelude: 2,
            n_core: 6,
            n_coda: 2,
            default_loops: 3,
            swa_t3: 64,
            k_hyp: 4,
            r_prot: 32,
            r_fast: 48,
            arl_r_bridge: 64,
            arl_r_max: 4,
            rope_base: 10_000.0,
            dfa_penalty: 12.0,
        }
    }

    /// Parses a preset name (`micro` / `micro-gradcheck`, `mini-8m`, `gate-48m`).
    pub fn from_preset(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "micro" | "micro-gradcheck" => Ok(Self::micro()),
            "mini-8m" | "mini8m" | "mini" => Ok(Self::mini_8m()),
            "gate-48m" | "gate48m" | "gate" => Ok(Self::gate_48m()),
            other => Err(format!(
                "unknown Galois-03a preset '{}'; expected micro | micro-gradcheck | mini-8m | gate-48m",
                other
            )),
        }
    }

    /// Builds the exact `.hcpt` header dimension struct, clamping `n_byte_left` to `[1, 2]`.
    pub fn hcpt_dims(&self) -> HcptModelDims {
        HcptModelDims {
            d_byte: self.d2 as u32,
            h_byte: self.h2 as u32,
            ffn_byte: self.ffn2_right as u32,
            n_byte_left: (self.n_t2_left.clamp(1, 2)) as u32,
            n_byte_right: self.n_t2_right as u32,
            d_trunk: self.d3 as u32,
            h_trunk: self.h3 as u32,
            h_mem: self.h3_mem as u32,
            ffn_outer: self.ffn3_outer as u32,
            ffn_core: self.ffn3_core as u32,
            n_prelude: self.n_prelude as u32,
            n_core: self.n_core as u32,
            n_coda: self.n_coda as u32,
            default_loops: self.default_loops as u32,
            swa_trunk: self.swa_t3 as u32,
            k_hyp: self.k_hyp as u32,
            r_prot: self.r_prot as u32,
            r_fast: self.r_fast as u32,
            arl_r_bridge: self.arl_r_bridge as u32,
            arl_r_max: self.arl_r_max as u32,
            rope_base: self.rope_base,
            dfa_penalty: self.dfa_penalty,
        }
    }

    /// Exact parameter breakdown for `Galois-03a` vs baseline `Galois-03`.
    pub fn param_accounting(&self) -> ParamAccounting {
        let d2 = self.d2 as u64;
        let f2l = self.ffn2_left as u64;
        let f2r = self.ffn2_right as u64;
        let nl = self.n_t2_left.clamp(1, 2) as u64;
        let nr = self.n_t2_right as u64;
        let hd_eng = engram_hd_for_dbyte(self.d2) as u64;

        let d3 = self.d3 as u64;
        let hm = self.h3_mem as u64;
        let d_mem = hm * 16;
        let f3o = self.ffn3_outer as u64;
        let f3c = self.ffn3_core as u64;
        let np = self.n_prelude as u64;
        let nc = self.n_core as u64;
        let nco = self.n_coda as u64;
        let k_hyp = self.k_hyp as u64;
        let b_q = (d3 / 4).max(1);
        let rb = self.arl_r_bridge as u64;

        // Exact ByteWing tensor elements
        let bw_left_blk = 2 * d2 + 3 * d2 * d2 + d2 * d2 + f2l * d2 + d2 * f2l;
        let bw_right_blk = 2 * d2 + 3 * d2 * d2 + d2 * d2 + f2r * d2 + d2 * f2r;
        let byte_wing_params = 256 * d2
            + nl * bw_left_blk
            + d2 * (MAX_B_PER_WORD as u64 * d2)
            + d2
            + d2
            + 2 * (UMES_TOTAL_DIM as u64 * d2)
            + 4 * d2
            + 3 * (UMES_BANK_LEN as u64)
            + d2
            + d2
            + d2 * d2
            + d2
            + (UMES_TOTAL_DIM as u64) * d2
            + d2 * (UMES_TOTAL_DIM as u64)
            + d2
            + 3 * 257 * d2
            + 4 * (ENGRAM_SLOTS as u64) * hd_eng
            + d2 * (4 * hd_eng)
            + (MAX_B_PER_WORD as u64) * d2
            + nr * bw_right_blk
            + d2
            + 16 * d2
            + 256 * d2;

        // Exact Causal WordTrunk tensor elements
        let spin_swa_blk = 2 * d3 + 3 * d3 * d3 + 2 * d3 * d3 + d3 * d3 + f3o * d3 + d3 * f3o;
        let core_blk = 2 * d3
            + 3 * d3 * d3
            + 2 * d3 * d3
            + d3 * d3
            + 3 * d_mem * d3
            + hm
            + 4 * d3
            + hm * d3
            + d3 * d_mem
            + f3c * d3
            + d3 * f3c;
        let op_head_params = (k_hyp * 10 * b_q) * d3 + (k_hyp * b_q) + k_hyp * d3 + d3 * d3 + 1;
        let arl_params = rb * d3
            + d3 * rb
            + 2 * (MAX_LOOPS as u64 * d3)
            + (MAX_LOOPS as u64)
            + 2 * (MAX_LOOPS as u64 * d3)
            + 2 * (MAX_LOOPS as u64);
        let trunk_params = d3 * d2
            + d3
            + (np + nco) * spin_swa_blk
            + nc * core_blk
            + (MAX_LOOPS as u64) * d3
            + (MAX_LOOPS as u64) * 4
            + 2 * (MAX_LOOPS as u64)
            + nc * 4
            + d3
            + op_head_params
            + (MAX_B_PER_WORD as u64 * d2) * d3
            + d2 * d3
            + arl_params;

        // Removed Axis-2 Bi-UICE sweeps & ParallelWordSurfaceDiffuser in baseline Galois-03
        let removed_bi_uice_params =
            nc * (2 * d3 * d3 + 4 * d3) + d3 * d3 + d3 + (10 * b_q) * d3 + b_q + d3 + 1 + 32 * d3;
        let removed_surface_diffuser_params =
            10 * (d2 * d2 + 256 * d2) + 2 * (3 * d2 * d2 + d2 * d2 + 4 * d2 * d2);
        let removed_axis2_params = removed_bi_uice_params + removed_surface_diffuser_params;

        let galois_03a_total = byte_wing_params + trunk_params;
        let galois_03_total = galois_03a_total + removed_axis2_params;

        ParamAccounting {
            byte_wing_params,
            trunk_params,
            galois_03a_total,
            removed_bi_uice_params,
            removed_surface_diffuser_params,
            removed_axis2_params,
            galois_03_total,
        }
    }
}

/// Parameter comparison between `Galois-03a` (causal IME) and `Galois-03` (with Bi-UICE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamAccounting {
    pub byte_wing_params: u64,
    pub trunk_params: u64,
    pub galois_03a_total: u64,
    pub removed_bi_uice_params: u64,
    pub removed_surface_diffuser_params: u64,
    pub removed_axis2_params: u64,
    pub galois_03_total: u64,
}

impl ParamAccounting {
    pub fn savings_pct(&self) -> f64 {
        if self.galois_03_total == 0 {
            return 0.0;
        }
        100.0 * (self.removed_axis2_params as f64) / (self.galois_03_total as f64)
    }
}

impl fmt::Display for ParamAccounting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "byte_wing={} trunk={} g03a_total={} removed_bi_uice={} removed_diffuser={} g03_total={} saved={} ({:.2}%)",
            self.byte_wing_params,
            self.trunk_params,
            self.galois_03a_total,
            self.removed_bi_uice_params,
            self.removed_surface_diffuser_params,
            self.galois_03_total,
            self.removed_axis2_params,
            self.savings_pct()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_preset_dims_roundtrip() {
        for name in ["micro", "micro-gradcheck", "mini-8m", "gate-48m"] {
            let spec = Galois03aSpec::from_preset(name).unwrap();
            let dims = spec.hcpt_dims();
            assert!((1..=2).contains(&dims.n_byte_left));
            let mut buf = Vec::new();
            dims.write_le(&mut buf);
            assert_eq!(buf.len(), 20 * 4 + 2 * 4);
            let mut cur = 0;
            let decoded = HcptModelDims::read_le(&buf, &mut cur).unwrap();
            assert_eq!(cur, buf.len());
            assert_eq!(decoded, dims);
        }
    }

    #[test]
    fn test_bi_uice_savings_positive() {
        for spec in [
            Galois03aSpec::micro(),
            Galois03aSpec::mini_8m(),
            Galois03aSpec::gate_48m(),
        ] {
            let acct = spec.param_accounting();
            assert!(acct.removed_axis2_params > 0);
            assert!(acct.galois_03a_total < acct.galois_03_total);
            assert!(acct.savings_pct() > 0.0);
        }
    }
}
