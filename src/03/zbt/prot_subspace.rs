//! Section 3.2: Nullspace-Protected Plasticity (`src/next/zbt/prot_subspace.rs`).
//!
//! Extracts and persists the top-`r_prot` principal input directions `P_l in R^{d_in x r_prot}`
//! (`P_l^T P_l = I_{r_prot}`, `128 KiB/layer` at `d_in = 1024, r_prot = 32`) from general-language
//! empirical activation covariance `Sigma_l = E[x_l x_l^T]` via GPU block power iteration + FP64 MGS QR.

use std::fs;
use std::io;
use std::path::Path;

use crate::backend::Buf;
use crate::model::Rng;

use super::ffi;

const ZBT_PROT_MAGIC: &[u8; 8] = b"ZBTPV001";

pub struct ProtectedSubspace {
    pub d_in: usize,
    pub r_prot: usize,
    /// Orthonormal basis `P_l [d_in, r_prot]` satisfying `||P_l^T P_l - I||_F < 1e-6`.
    pub p_basis: Buf,
}

pub struct CovarianceAccumulator {
    pub d_in: usize,
    pub total_tokens: usize,
    pub sigma: Buf,
}

impl CovarianceAccumulator {
    pub fn new(d_in: usize) -> Self {
        Self {
            d_in,
            total_tokens: 0,
            sigma: Buf::zeros(d_in * d_in),
        }
    }

    /// Accumulates `X [N, d_in]` into `Sigma = E[x x^T]` using incremental running mean scaling on GPU.
    pub fn observe_activations(&mut self, x: &Buf, n_tokens: usize) {
        if n_tokens == 0 {
            return;
        }
        assert_eq!(x.len(), n_tokens * self.d_in);
        let new_tot = self.total_tokens + n_tokens;
        let beta = (self.total_tokens as f32) / (new_tot as f32);
        let scale = 1.0 / (new_tot as f32);
        ffi::accum_covariance(x, &mut self.sigma, n_tokens, self.d_in, scale, beta);
        self.total_tokens = new_tot;
    }

    pub fn finalize_subspace(
        &self,
        r_prot: usize,
        n_power_iters: usize,
        seed: u64,
    ) -> ProtectedSubspace {
        ProtectedSubspace::from_covariance(&self.sigma, self.d_in, r_prot, n_power_iters, seed)
    }
}

impl ProtectedSubspace {
    pub fn random_orthonormal(d_in: usize, r_prot: usize, seed: u64) -> Self {
        assert!(
            r_prot <= d_in,
            "r_prot ({}) must be <= d_in ({})",
            r_prot,
            d_in
        );
        let mut rng = Rng::new(seed);
        let mut p_basis = if r_prot > 0 {
            let mut b = rng.normal_buf(d_in * r_prot, 1.0 / (d_in as f32).sqrt());
            ffi::qr_orth_nullspace(&mut b, None, d_in, r_prot, 0);
            b
        } else {
            Buf::zeros(0)
        };
        if r_prot > 0 {
            let _ = &mut p_basis;
        }
        Self {
            d_in,
            r_prot,
            p_basis,
        }
    }

    pub fn from_covariance(
        sigma: &Buf,
        d_in: usize,
        r_prot: usize,
        n_power_iters: usize,
        seed: u64,
    ) -> Self {
        assert_eq!(sigma.len(), d_in * d_in);
        assert!(r_prot <= d_in);
        if r_prot == 0 {
            return Self {
                d_in,
                r_prot: 0,
                p_basis: Buf::zeros(0),
            };
        }
        let mut rng = Rng::new(seed);
        let mut p_basis = rng.normal_buf(d_in * r_prot, 1.0 / (d_in as f32).sqrt());
        ffi::power_iter_subspace(sigma, &mut p_basis, d_in, r_prot, n_power_iters.max(20));
        Self {
            d_in,
            r_prot,
            p_basis,
        }
    }

    #[inline]
    pub fn bytes_size(&self) -> usize {
        self.d_in * self.r_prot * std::mem::size_of::<f32>()
    }

    /// Computes `||P_l^T P_l - I_{r_prot}||_F` to audit exact column orthonormality.
    pub fn orthonormality_error_frob(&self) -> f64 {
        if self.r_prot == 0 {
            return 0.0;
        }
        let mut gram = Buf::zeros(self.r_prot * self.r_prot);
        ffi::gemm_into(
            true,
            false,
            self.r_prot,
            self.r_prot,
            self.d_in,
            1.0,
            &self.p_basis,
            &self.p_basis,
            0.0,
            &mut gram,
        );
        let g = gram.to_vec();
        let mut sq = 0.0f64;
        for r in 0..self.r_prot {
            for c in 0..self.r_prot {
                let target = if r == c { 1.0f64 } else { 0.0f64 };
                let diff = (g[r * self.r_prot + c] as f64) - target;
                sq += diff * diff;
            }
        }
        sq.sqrt()
    }

    /// Computes `||M * P_l||_F` for any `M [rows, d_in]` to verify Zero Core-Grammar Drift (`< 1e-6`).
    pub fn right_projection_leak_frob(&self, mat: &Buf, rows: usize) -> f64 {
        if self.r_prot == 0 || rows == 0 {
            return 0.0;
        }
        assert_eq!(mat.len(), rows * self.d_in);
        let mut mp = Buf::zeros(rows * self.r_prot);
        ffi::gemm_into(
            false,
            false,
            rows,
            self.r_prot,
            self.d_in,
            1.0,
            mat,
            &self.p_basis,
            0.0,
            &mut mp,
        );
        ffi::frob_norm_f64(&mp)
    }

    pub fn save_set(path: &Path, list: &[Self]) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(ZBT_PROT_MAGIC);
        bytes.extend_from_slice(&(list.len() as u32).to_le_bytes());
        for s in list {
            bytes.extend_from_slice(&(s.d_in as u32).to_le_bytes());
            bytes.extend_from_slice(&(s.r_prot as u32).to_le_bytes());
            for v in s.p_basis.to_vec() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        fs::write(path, bytes)
    }

    pub fn load_set(path: &Path) -> io::Result<Vec<Self>> {
        let raw = fs::read(path)?;
        if raw.len() < 12 || &raw[0..8] != ZBT_PROT_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid ZBT ProtectedSubspace header",
            ));
        }
        let count = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let mut off = 12usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            if off + 8 > raw.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated ZBT ProtectedSubspace metadata",
                ));
            }
            let d_in = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
            let r_prot = u32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap()) as usize;
            off += 8;
            let n = d_in * r_prot;
            if off + n * 4 > raw.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated ZBT ProtectedSubspace payload",
                ));
            }
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                let b4 = raw[off + i * 4..off + (i + 1) * 4].try_into().unwrap();
                vals.push(f32::from_le_bytes(b4));
            }
            off += n * 4;
            out.push(Self {
                d_in,
                r_prot,
                p_basis: Buf::from_slice(&vals),
            });
        }
        Ok(out)
    }
}
