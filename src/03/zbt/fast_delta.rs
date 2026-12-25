//! Section 3.3 & 4.4: Clock-1 L2-Resident Orthogonal Low-Rank Fast Delta (`src/next/zbt/fast_delta.rs`, ZBT v0.2).
//!
//! Maintains per-layer fast plastic weights `Delta W_l^fast = A_l B_l^T` (`A_l in R^{d_out x r_fast}`,
//! `B_l in R^{d_in x r_fast}`) under strict mathematical invariants:
//!   1. Initial Zero Residual: `A_l = 0` at `t = 0` => `Delta W_l^fast == 0` bit-for-bit.
//!   2. Orthonormal Nullspace Right Factor: `B_l^T B_l = I_{r_fast}` AND `B_l^T P_l = 0` at every step,
//!      guaranteeing `Delta W_l^fast v = A_l (B_l^T v) == 0` for all `v in span(P_l)` (Zero Core-Grammar Drift).
//!   3. ZBT v0.2 Exact `C x C` Factored Clock-1 Update (`step_clock1_factored`): avoids dense `d_out x d_in`
//!      matrix materialization whenever `C <= min(d_out, d_in - r_prot)`, reducing NS5 + Clock-1 complexity
//!      from `O(d^3)` to `O((d_out + d_in) C^2 + C^3)`.
//!   4. Millisecond Hot-Swap Snapshot Save / Restore / Reset (`.zbtd`, `~18 MiB` for `ZBT-100M`).

use std::fs;
use std::io;
use std::path::Path;

use crate::backend::Buf;
use crate::model::Rng;

use super::ffi;
use super::prot_subspace::ProtectedSubspace;

const ZBT_DELTA_MAGIC: &[u8; 8] = b"ZBTDV001";

pub struct FastDeltaLayer {
    pub d_out: usize,
    pub d_in: usize,
    pub r_fast: usize,
    /// Left factor `A_l [d_out, r_fast]` (`0` at initialization).
    pub a_left: Buf,
    /// Right orthonormal nullspace factor `B_l [d_in, r_fast]` (`B_l^T B_l = I`, `B_l^T P_l = 0`).
    pub b_right: Buf,
    /// Pre-allocated device buffers for zero-allocation steady-state updates (Gate Z4 & G3-5).
    ws_b_old: Buf,
    ws_b_cand: Buf,
    ws_a_pinv_t: Buf,
    ws_u_b: Buf,
    ws_gram: Buf,
    ws_a_rot: Buf,
}

impl FastDeltaLayer {
    pub fn new(
        d_out: usize,
        d_in: usize,
        r_fast: usize,
        prot: Option<&ProtectedSubspace>,
        seed: u64,
    ) -> Self {
        let r_prot = prot.map(|p| p.r_prot).unwrap_or(0);
        assert!(
            r_fast + r_prot <= d_in,
            "r_fast ({}) + r_prot ({}) must fit inside d_in ({})",
            r_fast,
            r_prot,
            d_in
        );
        let a_left = Buf::zeros(d_out * r_fast);
        let mut rng = Rng::new(seed);
        let mut b_right = rng.normal_buf(d_in * r_fast, 1.0 / (d_in as f32).sqrt());
        ffi::qr_orth_nullspace(
            &mut b_right,
            prot.filter(|p| p.r_prot > 0).map(|p| &p.p_basis),
            d_in,
            r_fast,
            r_prot,
        );

        Self {
            d_out,
            d_in,
            r_fast,
            a_left,
            b_right,
            ws_b_old: Buf::zeros(d_in * r_fast),
            ws_b_cand: Buf::zeros(d_in * r_fast),
            ws_a_pinv_t: Buf::zeros(d_out * r_fast),
            ws_u_b: Buf::zeros(d_out * r_fast),
            ws_gram: Buf::zeros(r_fast * r_fast),
            ws_a_rot: Buf::zeros(d_out * r_fast),
        }
    }

    #[inline]
    pub fn state_bytes(&self) -> usize {
        (self.d_out * self.r_fast + self.d_in * self.r_fast) * std::mem::size_of::<f32>()
    }

    /// Returns `true` when chunk size `c` fits inside the exact `C x C` Factored-NS5 subspace
    /// (`c <= d_out` and `c + r_prot <= d_in`).
    #[inline]
    pub fn can_use_factored(&self, c: usize, prot: Option<&ProtectedSubspace>) -> bool {
        let r_prot = prot.map(|p| p.r_prot).unwrap_or(0);
        c > 0 && c <= self.d_out && c + r_prot <= self.d_in
    }

    /// Resets session plasticity `Delta W_l^fast -> 0` instantaneously without touching `W_l^base`.
    pub fn reset_zero(&mut self, prot: Option<&ProtectedSubspace>) {
        self.a_left.zero_fill();
        let r_prot = prot.map(|p| p.r_prot).unwrap_or(0);
        ffi::qr_orth_nullspace(
            &mut self.b_right,
            prot.filter(|p| p.r_prot > 0).map(|p| &p.p_basis),
            self.d_in,
            self.r_fast,
            r_prot,
        );
    }

    /// Materializes `Delta W_l^fast = A_l B_l^T [d_out, d_in]` on device (for Gate Z1 & audit checks).
    pub fn materialize_dense(&self) -> Buf {
        let mut dw = Buf::zeros(self.d_out * self.d_in);
        ffi::gemm_into(
            false,
            true,
            self.d_out,
            self.d_in,
            self.r_fast,
            1.0,
            &self.a_left,
            &self.b_right,
            0.0,
            &mut dw,
        );
        dw
    }

    /// ZBT v0.2 Fused Exact `C x C` Factored-NS5 + Clock-1 Orthonormal Rank Update:
    /// Never allocates, writes, or reads a `d_out x d_in` matrix!
    /// Returns `(did_update, mean_gamma, mean_prov_s, prov_token_count)`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_clock1_factored(
        &mut self,
        s_nll: &Buf,
        pi_prov: Option<&[u8]>,
        e_err: &Buf,
        x_act: &Buf,
        prot: Option<&ProtectedSubspace>,
        gamma_out: &mut Buf,
        c: usize,
        s_bar: f32,
        beta_margin: f32,
        tau_s: f32,
        gamma_min: f32,
        eta_fast: f32,
        lambda_dec: f32,
    ) -> (bool, f32, f32, usize) {
        let r_prot = prot.map(|p| p.r_prot).unwrap_or(0);
        let p_opt = prot.filter(|p| p.r_prot > 0).map(|p| &p.p_basis);
        ffi::factored_clock1_step_into(
            s_nll,
            pi_prov,
            e_err,
            x_act,
            p_opt,
            gamma_out,
            &mut self.a_left,
            &mut self.b_right,
            &mut self.ws_b_old,
            &mut self.ws_b_cand,
            &mut self.ws_a_pinv_t,
            &mut self.ws_u_b,
            &mut self.ws_gram,
            &mut self.ws_a_rot,
            c,
            self.d_out,
            self.d_in,
            r_prot,
            self.r_fast,
            s_bar,
            beta_margin,
            tau_s,
            gamma_min,
            eta_fast,
            lambda_dec,
        )
    }

    /// Executes Eq. (3) Clock-1 adaptive-decay rank update given materialized Nullspace-NS5 `u_perp [d_out, d_in]`:
    ///   - Combines stored left modes `A_l` with incoming orthogonal action `U_perp * B_old`,
    ///   - Updates `B_l <- QR_Orth_{null(P_l^T)}(sqrt(1 - lambda_dec * gamma_bar) B_l - eta_fast * gamma_bar * U_perp^T W_A)`,
    ///   - Transports `A_l` onto `B_{l,new}` (`B_{l,new}^+ = B_{l,new}^T`) and applies `-eta_fast * gamma_bar * U_perp B_{l,new}`.
    pub fn step_clock1(
        &mut self,
        u_perp: &Buf,
        prot: Option<&ProtectedSubspace>,
        gamma_bar: f32,
        eta_fast: f32,
        lambda_dec: f32,
    ) {
        if self.r_fast == 0 || gamma_bar <= 0.0 || eta_fast <= 0.0 {
            return;
        }
        assert_eq!(u_perp.len(), self.d_out * self.d_in);

        let dec = (1.0 - lambda_dec * gamma_bar).clamp(0.10, 1.0).sqrt();
        let step = eta_fast * gamma_bar;
        let rf = self.r_fast;

        self.ws_b_old
            .copy_range_from(0, &self.b_right, 0, self.d_in * rf);

        ffi::gemm_into(
            false,
            false,
            self.d_out,
            rf,
            self.d_in,
            1.0,
            u_perp,
            &self.ws_b_old,
            0.0,
            &mut self.ws_u_b,
        );
        ffi::axpby_into(
            self.d_out * rf,
            0.5,
            &self.a_left,
            0.5,
            &self.ws_u_b,
            &mut self.ws_a_pinv_t,
        );

        self.ws_b_cand
            .copy_range_from(0, &self.ws_b_old, 0, self.d_in * rf);
        ffi::gemm_into(
            true,
            false,
            self.d_in,
            rf,
            self.d_out,
            -step,
            u_perp,
            &self.ws_a_pinv_t,
            dec,
            &mut self.ws_b_cand,
        );

        let r_prot = prot.map(|p| p.r_prot).unwrap_or(0);
        ffi::qr_orth_nullspace(
            &mut self.ws_b_cand,
            prot.filter(|p| p.r_prot > 0).map(|p| &p.p_basis),
            self.d_in,
            rf,
            r_prot,
        );
        self.b_right
            .copy_range_from(0, &self.ws_b_cand, 0, self.d_in * rf);

        ffi::gemm_into(
            true,
            false,
            rf,
            rf,
            self.d_in,
            1.0,
            &self.ws_b_old,
            &self.b_right,
            0.0,
            &mut self.ws_gram,
        );
        ffi::gemm_into(
            false,
            false,
            self.d_out,
            rf,
            rf,
            dec,
            &self.a_left,
            &self.ws_gram,
            0.0,
            &mut self.ws_a_rot,
        );
        ffi::gemm_into(
            false,
            false,
            self.d_out,
            rf,
            self.d_in,
            -step,
            u_perp,
            &self.b_right,
            1.0,
            &mut self.ws_a_rot,
        );
        self.a_left
            .copy_range_from(0, &self.ws_a_rot, 0, self.d_out * rf);
    }
}

/// Collection of per-layer Clock-1 fast deltas supporting millisecond hot-swap snapshots (`.zbtd`).
pub struct Clock1Bank {
    pub layers: Vec<FastDeltaLayer>,
}

impl Clock1Bank {
    pub fn total_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.state_bytes()).sum()
    }

    pub fn reset_all(&mut self, prots: &[ProtectedSubspace]) {
        for (i, ly) in self.layers.iter_mut().enumerate() {
            ly.reset_zero(prots.get(i));
        }
    }

    /// Saves all Clock-1 `(A_l, B_l)` adapters to a compact binary snapshot file in milliseconds.
    pub fn save_snapshot(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out = Vec::with_capacity(16 + self.total_bytes());
        out.extend_from_slice(ZBT_DELTA_MAGIC);
        out.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for ly in &self.layers {
            out.extend_from_slice(&(ly.d_out as u32).to_le_bytes());
            out.extend_from_slice(&(ly.d_in as u32).to_le_bytes());
            out.extend_from_slice(&(ly.r_fast as u32).to_le_bytes());
            for v in ly.a_left.to_vec() {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in ly.b_right.to_vec() {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        fs::write(path, out)
    }

    /// Hot-swaps a saved `.zbtd` session snapshot back into GPU L2-resident Clock-1 buffers.
    pub fn load_snapshot(&mut self, path: &Path) -> io::Result<()> {
        let raw = fs::read(path)?;
        if raw.len() < 12 || &raw[0..8] != ZBT_DELTA_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid ZBT Clock-1 snapshot header",
            ));
        }
        let count = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        if count != self.layers.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ZBT Clock-1 layer count mismatch",
            ));
        }
        let mut off = 12usize;
        for ly in &mut self.layers {
            if off + 12 > raw.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated header",
                ));
            }
            let d_out = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
            let d_in = u32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap()) as usize;
            let r_fast = u32::from_le_bytes(raw[off + 8..off + 12].try_into().unwrap()) as usize;
            off += 12;
            if d_out != ly.d_out || d_in != ly.d_in || r_fast != ly.r_fast {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "ZBT Clock-1 layer shape mismatch",
                ));
            }
            let na = d_out * r_fast;
            let nb = d_in * r_fast;
            if off + (na + nb) * 4 > raw.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated payload",
                ));
            }
            let mut a_vec = Vec::with_capacity(na);
            for i in 0..na {
                a_vec.push(f32::from_le_bytes(
                    raw[off + i * 4..off + (i + 1) * 4].try_into().unwrap(),
                ));
            }
            off += na * 4;
            let mut b_vec = Vec::with_capacity(nb);
            for i in 0..nb {
                b_vec.push(f32::from_le_bytes(
                    raw[off + i * 4..off + (i + 1) * 4].try_into().unwrap(),
                ));
            }
            off += nb * 4;
            ly.a_left = Buf::from_slice(&a_vec);
            ly.b_right = Buf::from_slice(&b_vec);
        }
        Ok(())
    }
}
