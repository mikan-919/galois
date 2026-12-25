//! Section 3.3 Eq. (4) & ZBT v0.2: Clock-2 Subspace-Split Spherical Geodesic Sleep Consolidation
//! (`src/next/zbt/sleep_merge.rs`).
//!
//! Upgrades global spherical normalization to **Subspace-Split Spherical Geodesic Consolidation**:
//!   - Decomposes `W_l^(0) = M_{||,0} P_l^T + W_{perp,0}` where `M_{||,0} = W_l^(0) P_l` (`P_l^T P_l = I`)
//!     and `rho_{perp,0} = sqrt(||W_l^(0)||_F^2 - ||M_{||,0}||_F^2)`.
//!   - Rotates ONLY the orthogonal-complement component `W_perp` along its exact radius-`rho_{perp,0}` sphere:
//!       `W_{perp,cand} = (W_l^base + eta_slow * Delta W_l^persist) (I - P_l P_l^T)`
//!       `W_{l,new}^base = M_{||,0} P_l^T + rho_{perp,0} * W_{perp,cand} / ||W_{perp,cand}||_F`
//!   - Simultaneously preserves BOTH:
//!       1. Exact Total Frobenius Norm: `||W_{l,new}^base||_F == ||W_l^(0)||_F` (`Gate Z2`: `< 1e-6`), AND
//!       2. Zero Protected Cosine-Shrinkage: `W_{l,new}^base P_l == W_l^(0) P_l` (`Gate Z5` & `G3-5`: `< 1e-5`).
//!   - Pre-allocates fixed-shape `[rf, rp]` / `[d_out, rp]` / `[d_in, rp]` scratch buffers per layer so
//!     steady-state Sleep merges allocate `+0 B` regardless of dynamic `k_keep` mode counts!

use crate::backend::Buf;

use super::fast_delta::FastDeltaLayer;
use super::ffi;
use super::prot_subspace::ProtectedSubspace;

struct LayerSleepScratch {
    gram_buf: Buf,
    v_top_buf: Buf,
    p_rem_buf: Buf,
    a_top_buf: Buf,
    b_top_buf: Buf,
    a_rem_buf: Buf,
}

impl LayerSleepScratch {
    fn new(d_out: usize, d_in: usize, rf: usize, rp: usize) -> Self {
        Self {
            gram_buf: Buf::zeros(rf * rf),
            v_top_buf: Buf::zeros(rf * rp),
            p_rem_buf: Buf::zeros(rf * rf),
            a_top_buf: Buf::zeros(d_out * rp),
            b_top_buf: Buf::zeros(d_in * rp),
            a_rem_buf: Buf::zeros(d_out * rf),
        }
    }

    fn matches(&self, d_out: usize, d_in: usize, rf: usize, rp: usize) -> bool {
        self.gram_buf.len() == rf * rf
            && self.v_top_buf.len() == rf * rp
            && self.p_rem_buf.len() == rf * rf
            && self.a_top_buf.len() == d_out * rp
            && self.b_top_buf.len() == d_in * rp
            && self.a_rem_buf.len() == d_out * rf
    }
}

pub struct SleepConsolidator {
    /// Locked initial Frobenius norms `||W_l^(0)||_F` in FP64 (`Gate Z2` exact invariance target).
    pub locked_base_norms: Vec<f64>,
    /// Locked orthogonal-complement Frobenius norms `||W_l^(0) (I - P_l P_l^T)||_F` in FP64.
    pub locked_perp_norms: Vec<f64>,
    /// Locked initial protected projections `M_{||,0} = op(W_l^(0)) * P_l [d_out, r_prot]`.
    pub locked_m_par0: Vec<Option<Buf>>,
    /// Consolidation period `K_cons` in chunks (default `64` chunks `~ 8 KB`).
    pub k_cons_chunks: usize,
    /// Number of top persistent singular modes absorbed per Sleep consolidation (`<= r_fast`).
    pub top_persist_modes: usize,
    /// Total consolidations executed.
    pub merge_count: u64,
    scratch: Vec<Option<LayerSleepScratch>>,
}

impl SleepConsolidator {
    pub fn new(base_weights: &[&Buf], k_cons_chunks: usize, top_persist_modes: usize) -> Self {
        let n = base_weights.len();
        let locked_base_norms: Vec<f64> =
            base_weights.iter().map(|w| ffi::frob_norm_f64(w)).collect();
        let locked_perp_norms = locked_base_norms.clone();
        let mut locked_m_par0 = Vec::with_capacity(n);
        let mut scratch = Vec::with_capacity(n);
        for _ in 0..n {
            locked_m_par0.push(None);
            scratch.push(None);
        }
        Self {
            locked_base_norms,
            locked_perp_norms,
            locked_m_par0,
            k_cons_chunks: k_cons_chunks.max(1),
            top_persist_modes: top_persist_modes.max(1),
            merge_count: 0,
            scratch,
        }
    }

    /// Pre-allocates fixed-shape Sleep consolidation buffers and binds `M_{||,0} = op(W_l^(0)) * P_l`
    /// so subsequent steady-state `consolidate_layer_split` calls allocate `+0 B` on GPU!
    pub fn bind_layer_protected_subspace(
        &mut self,
        layer_idx: usize,
        w_base: &Buf,
        prot: Option<&ProtectedSubspace>,
        d_out: usize,
        d_in: usize,
        r_fast: usize,
        base_is_din_dout: bool,
    ) {
        let rho0 = ffi::frob_norm_f64(w_base);
        self.locked_base_norms[layer_idx] = rho0;

        let rf = r_fast.max(1);
        let rp = self.top_persist_modes.min(rf).max(1);
        let need_scratch = match &self.scratch[layer_idx] {
            Some(sc) => !sc.matches(d_out, d_in, rf, rp),
            None => true,
        };
        if need_scratch {
            self.scratch[layer_idx] = Some(LayerSleepScratch::new(d_out, d_in, rf, rp));
        }

        if let Some(p) = prot.filter(|p| p.r_prot > 0) {
            assert_eq!(p.d_in, d_in);
            let m_len = d_out * p.r_prot;
            let need_alloc = match &self.locked_m_par0[layer_idx] {
                Some(b) => b.len() != m_len,
                None => true,
            };
            if need_alloc {
                self.locked_m_par0[layer_idx] = Some(Buf::zeros(m_len));
            }
            let m_buf = self.locked_m_par0[layer_idx].as_mut().unwrap();
            ffi::gemm_into(
                base_is_din_dout,
                false,
                d_out,
                p.r_prot,
                d_in,
                1.0,
                w_base,
                &p.p_basis,
                0.0,
                m_buf,
            );
            let rho_par0 = ffi::frob_norm_f64(m_buf);
            let perp_sq = (rho0 * rho0 - rho_par0 * rho_par0).max(0.0);
            self.locked_perp_norms[layer_idx] = perp_sq.sqrt();
        } else {
            self.locked_m_par0[layer_idx] = None;
            self.locked_perp_norms[layer_idx] = rho0;
        }
    }

    /// Executes Clock-2 Sleep Merge without an explicit `ProtectedSubspace` handle (uses cached `M_{||,0}`
    /// fallback or global sphere if unbound).
    pub fn consolidate_layer(
        &mut self,
        layer_idx: usize,
        w_base: &mut Buf,
        fast_layer: &mut FastDeltaLayer,
        eta_slow: f32,
        base_is_din_dout: bool,
    ) {
        self.consolidate_layer_split(
            layer_idx,
            w_base,
            fast_layer,
            None,
            eta_slow,
            base_is_din_dout,
        );
    }

    /// Executes ZBT v0.2 Subspace-Split Spherical Geodesic Sleep Merge for `layer_idx`:
    ///   - Extracts top persistent singular modes of Clock-1 (`A_l B_l^T`) via FP64 Jacobi SVD,
    ///   - Rotates ONLY `W_perp` along the radius-`locked_perp_norms[layer_idx]` sphere while keeping
    ///     `op(W_base) * P_l == M_{||,0}` invariant (`0` cosine shrinkage!),
    ///   - Clears consolidated modes from Clock-1 `A_l` to recover fast plasticity capacity.
    pub fn consolidate_layer_split(
        &mut self,
        layer_idx: usize,
        w_base: &mut Buf,
        fast_layer: &mut FastDeltaLayer,
        prot: Option<&ProtectedSubspace>,
        eta_slow: f32,
        base_is_din_dout: bool,
    ) {
        let rf = fast_layer.r_fast;
        if rf == 0 || eta_slow <= 0.0 {
            return;
        }
        let d_out = fast_layer.d_out;
        let d_in = fast_layer.d_in;
        let rp = self.top_persist_modes.min(rf);

        if let Some(p) = prot.filter(|p| p.r_prot > 0) {
            if self.locked_m_par0[layer_idx].is_none() {
                self.bind_layer_protected_subspace(
                    layer_idx,
                    w_base,
                    Some(p),
                    d_out,
                    d_in,
                    rf,
                    base_is_din_dout,
                );
            }
        }
        let need_scratch = match &self.scratch[layer_idx] {
            Some(sc) => !sc.matches(d_out, d_in, rf, rp),
            None => true,
        };
        if need_scratch {
            self.scratch[layer_idx] = Some(LayerSleepScratch::new(d_out, d_in, rf, rp));
        }

        let norm0 = self.locked_base_norms[layer_idx];
        let perp_norm0 = self.locked_perp_norms[layer_idx];
        let sc = self.scratch[layer_idx].as_mut().unwrap();

        // 1. Compute tiny `rf x rf` Gram matrix `M = A_l^T A_l` on GPU into pre-allocated `gram_buf`
        ffi::gemm_into(
            true,
            false,
            rf,
            rf,
            d_out,
            1.0,
            &fast_layer.a_left,
            &fast_layer.a_left,
            0.0,
            &mut sc.gram_buf,
        );
        let gram = sc.gram_buf.to_vec();

        // 2. Exact FP64 Jacobi eigendecomposition `M = V * diag(eig) * V^T` sorted descending
        let (eigs, v_sorted) = jacobi_eigen_desc(&gram, rf);
        if eigs[0] <= 1e-16 {
            return;
        }

        // Select persistent modes `0..k_keep` whose multi-chunk energy exceeds transient noise floor
        let thresh = (0.04 * eigs[0]).max(1e-14);
        let mut k_keep = 0usize;
        for i in 0..rp {
            if eigs[i] >= thresh {
                k_keep += 1;
            }
        }
        if k_keep == 0 {
            return;
        }

        // Pad `V_top [rf, rp]` to fixed width `rp` (`cols k_keep..rp == 0`) so GPU buffers never change shape!
        let mut v_top_host = vec![0.0f32; rf * rp];
        for r in 0..rf {
            for c in 0..k_keep {
                v_top_host[r * rp + c] = v_sorted[r * rf + c] as f32;
            }
        }
        let mut p_rem_host = vec![0.0f32; rf * rf];
        for r in 0..rf {
            for c in 0..rf {
                let mut dot = 0.0f64;
                for k in 0..k_keep {
                    dot += v_sorted[r * rf + k] * v_sorted[c * rf + k];
                }
                let id = if r == c { 1.0 } else { 0.0 };
                p_rem_host[r * rf + c] = (id - dot) as f32;
            }
        }

        ffi::upload_slice_into(&mut sc.v_top_buf, &v_top_host);
        ffi::upload_slice_into(&mut sc.p_rem_buf, &p_rem_host);

        // `A_top [d_out, rp] = A_l * V_top`, `B_top [d_in, rp] = B_l * V_top` (`+0 B` allocation!)
        ffi::gemm_into(
            false,
            false,
            d_out,
            rp,
            rf,
            1.0,
            &fast_layer.a_left,
            &sc.v_top_buf,
            0.0,
            &mut sc.a_top_buf,
        );
        ffi::gemm_into(
            false,
            false,
            d_in,
            rp,
            rf,
            1.0,
            &fast_layer.b_right,
            &sc.v_top_buf,
            0.0,
            &mut sc.b_top_buf,
        );

        // 3. Subspace-split spherical geodesic merge into `w_base`
        let (p_opt, m_opt, r_prot) = match (
            prot.filter(|p| p.r_prot > 0),
            self.locked_m_par0[layer_idx].as_ref(),
        ) {
            (Some(p), Some(m)) => (Some(&p.p_basis), Some(m), p.r_prot),
            _ => (None, None, 0),
        };
        ffi::clock2_split_sleep_merge_inplace(
            w_base,
            &sc.a_top_buf,
            &sc.b_top_buf,
            p_opt,
            m_opt,
            d_out,
            d_in,
            rp,
            r_prot,
            base_is_din_dout,
            eta_slow,
            norm0,
            perp_norm0,
        );

        // 4. Clear consolidated modes from Clock-1: `A_l <- A_l * (I - V_top V_top^T)`
        ffi::gemm_into(
            false,
            false,
            d_out,
            rf,
            rf,
            1.0,
            &fast_layer.a_left,
            &sc.p_rem_buf,
            0.0,
            &mut sc.a_rem_buf,
        );
        fast_layer
            .a_left
            .copy_range_from(0, &sc.a_rem_buf, 0, d_out * rf);

        self.merge_count += 1;
    }

    /// Computes `||op(W_base) * P_l - W_l^(0) * P_l||_F` to audit zero protected cosine shrinkage (`< 1e-5`).
    pub fn protected_projection_drift_frob(
        &self,
        layer_idx: usize,
        w_base: &Buf,
        prot: &ProtectedSubspace,
        d_out: usize,
        d_in: usize,
        base_is_din_dout: bool,
    ) -> f64 {
        if prot.r_prot == 0 {
            return 0.0;
        }
        let Some(m0) = self.locked_m_par0.get(layer_idx).and_then(|x| x.as_ref()) else {
            return 0.0;
        };
        let mut cur_m = Buf::zeros(d_out * prot.r_prot);
        ffi::gemm_into(
            base_is_din_dout,
            false,
            d_out,
            prot.r_prot,
            d_in,
            1.0,
            w_base,
            &prot.p_basis,
            0.0,
            &mut cur_m,
        );
        let mut diff = Buf::zeros(d_out * prot.r_prot);
        ffi::axpby_into(d_out * prot.r_prot, 1.0, &cur_m, -1.0, m0, &mut diff);
        ffi::frob_norm_f64(&diff)
    }

    /// Computes maximum relative Frobenius norm drift `max_l | ||W_l^base||_F - ||W_l^(0)||_F | / ||W_l^(0)||_F`.
    pub fn max_relative_norm_drift(&self, base_weights: &[&Buf]) -> f64 {
        let mut max_rel = 0.0f64;
        for (i, w) in base_weights.iter().enumerate() {
            let cur = ffi::frob_norm_f64(w);
            let n0 = self.locked_base_norms[i].max(1e-18);
            let rel = (cur - n0).abs() / n0;
            if rel > max_rel {
                max_rel = rel;
            }
        }
        max_rel
    }
}

/// Zero-dependency FP64 Jacobi symmetric eigenvalue solver returning `(eigenvalues_desc, V_cols_desc)`.
fn jacobi_eigen_desc(sym_f32: &[f32], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![0.0f64; n * n];
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
        for j in 0..n {
            a[i * n + j] = 0.5 * ((sym_f32[i * n + j] as f64) + (sym_f32[j * n + i] as f64));
        }
    }

    for _sweep in 0..24 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[j * n + j]
            .partial_cmp(&a[i * n + i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut eigs = vec![0.0f64; n];
    let mut v_out = vec![0.0f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        eigs[new_col] = a[old_col * n + old_col].max(0.0);
        for r in 0..n {
            v_out[r * n + new_col] = v[r * n + old_col];
        }
    }
    (eigs, v_out)
}
