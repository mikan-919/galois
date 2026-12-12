//! Finite-difference CUDA gradcheck tests for all 5 Architecture Arena kernels:
//!   1. DPB-FA
//!   2. CREA
//!   3. ASQE (Masked SDPA + Contractive Update)
//!   4. Tri-Delta TPR
//!   5. WS-DPS

use super::*;
use crate::model::Rng;

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (*x as f64) * (*y as f64)).sum::<f64>() as f32
}

fn check_fd<F>(name: &str, base: &[f32], grad: &[f32], idxs: &[usize], eps: f32, tol: f32, mut eval: F)
where
    F: FnMut(&[f32]) -> f32,
{
    let mut max_err = 0.0f32;
    let mut tmp = base.to_vec();
    for &idx in idxs {
        let orig = tmp[idx];
        tmp[idx] = orig + eps;
        let lp = eval(&tmp);
        tmp[idx] = orig - eps;
        let lm = eval(&tmp);
        tmp[idx] = orig;
        let num = (lp - lm) / (2.0 * eps);
        let ana = grad[idx];
        let denom = ana.abs().max(num.abs()).max(5e-2);
        let err = (ana - num).abs() / denom;
        if err > max_err {
            max_err = err;
        }
        assert!(
            err < tol,
            "{} gradcheck failed at idx {}: ana={:.6}, num={:.6}, rel_err={:.4e}",
            name, idx, ana, num, err
        );
    }
    eprintln!("[PASS] {} max_rel_err={:.3e}", name, max_err);
}

#[test]
fn test_dpb_fa_gradcheck() {
    let mut rng = Rng::new(101);
    let (b, t, h, hd) = (2, 17, 2, 16);
    let n = b * t * h * hd;
    let q_v = rng.normal_buf(n, 0.5).to_vec();
    let k_v = rng.normal_buf(n, 0.5).to_vec();
    let v_v = rng.normal_buf(n, 0.5).to_vec();
    let g_v = rng.normal_buf(h * hd, 0.3).to_vec();
    let w_v = rng.normal_buf(n, 0.5).to_vec();

    let q = Buf::from_slice(&q_v);
    let k = Buf::from_slice(&k_v);
    let v = Buf::from_slice(&v_v);
    let g = Buf::from_slice(&g_v);
    let do_ = Buf::from_slice(&w_v);

    let (_o, op, on, zp, zn) = dpb_fa_fwd(&q, &k, &v, &g, b, t, h, hd, 1e-4);
    let mut dg = Buf::zeros(h * hd);
    let (dq, dk, dv) = dpb_fa_bwd(&q, &k, &v, &g, &op, &on, &zp, &zn, &do_, &mut dg, b, t, h, hd);
    let (dq_v, dk_v, dv_v, dg_v) = (dq.to_vec(), dk.to_vec(), dv.to_vec(), dg.to_vec());

    let idxs = [0, 17, 131, 412, n - 5];
    check_fd("dpb_fa.dQ", &q_v, &dq_v, &idxs, 1e-3, 1e-2, |x| {
        let (o, _, _, _, _) = dpb_fa_fwd(&Buf::from_slice(x), &k, &v, &g, b, t, h, hd, 1e-4);
        dot_f32(&o.to_vec(), &w_v)
    });
    check_fd("dpb_fa.dK", &k_v, &dk_v, &idxs, 1e-3, 1e-2, |x| {
        let (o, _, _, _, _) = dpb_fa_fwd(&q, &Buf::from_slice(x), &v, &g, b, t, h, hd, 1e-4);
        dot_f32(&o.to_vec(), &w_v)
    });
    check_fd("dpb_fa.dV", &v_v, &dv_v, &idxs, 1e-3, 1e-2, |x| {
        let (o, _, _, _, _) = dpb_fa_fwd(&q, &k, &Buf::from_slice(x), &g, b, t, h, hd, 1e-4);
        dot_f32(&o.to_vec(), &w_v)
    });
    check_fd("dpb_fa.dGamma", &g_v, &dg_v, &[0, 7, 16, 31], 1e-3, 1e-2, |x| {
        let (o, _, _, _, _) = dpb_fa_fwd(&q, &k, &v, &Buf::from_slice(x), b, t, h, hd, 1e-4);
        dot_f32(&o.to_vec(), &w_v)
    });
}

#[test]
fn test_crea_gradcheck() {
    let mut rng = Rng::new(202);
    let (b, t, h, hd) = (2, 13, 2, 16);
    let n = b * t * h * hd;
    let q_v = rng.normal_buf(n, 0.5).to_vec();
    let k_v = rng.normal_buf(n, 0.5).to_vec();
    let v_v = rng.normal_buf(n, 0.5).to_vec();
    let bi_v = rng.normal_buf(n, 0.3).to_vec();
    let gr_v = rng.normal_buf(b * t * h, 0.5).to_vec();
    let w_v = rng.normal_buf(n, 0.5).to_vec();

    let (q, k, v, bi, gr, dz) = (
        Buf::from_slice(&q_v), Buf::from_slice(&k_v), Buf::from_slice(&v_v),
        Buf::from_slice(&bi_v), Buf::from_slice(&gr_v), Buf::from_slice(&w_v),
    );
    let (z, ht, a_mat) = crea_fwd(&q, &k, &v, &bi, &gr, b, t, h, hd);
    let (dq, dk, dv, dbi, dgr) = crea_bwd(&q, &k, &v, &a_mat, &z, &ht, &gr, &dz, b, t, h, hd);
    let (dq_v, dk_v, dv_v, dbi_v, dgr_v) = (dq.to_vec(), dk.to_vec(), dv.to_vec(), dbi.to_vec(), dgr.to_vec());

    let idxs = [5, 45, 211, n - 17];
    check_fd("crea.dQ", &q_v, &dq_v, &idxs, 1e-3, 1e-2, |x| {
        let (z, _, _) = crea_fwd(&Buf::from_slice(x), &k, &v, &bi, &gr, b, t, h, hd);
        dot_f32(&z.to_vec(), &w_v)
    });
    check_fd("crea.dK", &k_v, &dk_v, &idxs, 1e-3, 1e-2, |x| {
        let (z, _, _) = crea_fwd(&q, &Buf::from_slice(x), &v, &bi, &gr, b, t, h, hd);
        dot_f32(&z.to_vec(), &w_v)
    });
    check_fd("crea.dV", &v_v, &dv_v, &idxs, 1e-3, 1e-2, |x| {
        let (z, _, _) = crea_fwd(&q, &k, &Buf::from_slice(x), &bi, &gr, b, t, h, hd);
        dot_f32(&z.to_vec(), &w_v)
    });
    check_fd("crea.dB_inj", &bi_v, &dbi_v, &idxs, 1e-3, 1e-2, |x| {
        let (z, _, _) = crea_fwd(&q, &k, &v, &Buf::from_slice(x), &gr, b, t, h, hd);
        dot_f32(&z.to_vec(), &w_v)
    });
    check_fd("crea.dG_raw", &gr_v, &dgr_v, &[0, 5, 19, b * t * h - 1], 1e-3, 1e-2, |x| {
        let (z, _, _) = crea_fwd(&q, &k, &v, &bi, &Buf::from_slice(x), b, t, h, hd);
        dot_f32(&z.to_vec(), &w_v)
    });
}

#[test]
fn test_asqe_gradcheck() {
    let mut rng = Rng::new(303);
    let (b, t, h, hd) = (2, 15, 2, 16);
    let n = b * t * h * hd;
    let q_v = rng.normal_buf(n, 0.5).to_vec();
    let k_v = rng.normal_buf(n, 0.5).to_vec();
    let v_v = rng.normal_buf(n, 0.5).to_vec();
    let mask_v: Vec<f32> = (0..b * t).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
    let w_v = rng.normal_buf(n, 0.5).to_vec();

    let (q, k, v, mask, do_) = (
        Buf::from_slice(&q_v), Buf::from_slice(&k_v), Buf::from_slice(&v_v),
        Buf::from_slice(&mask_v), Buf::from_slice(&w_v),
    );
    let (o, lse) = masked_sdpa_fwd(&q, &k, &v, &mask, b, t, h, hd);
    let mut dk = Buf::zeros(n);
    let mut dv = Buf::zeros(n);
    let dq = masked_sdpa_bwd_accum_kv(&q, &k, &v, &o, &lse, &do_, &mask, &mut dk, &mut dv, b, t, h, hd);
    let (dq_v, dk_v, dv_v) = (dq.to_vec(), dk.to_vec(), dv.to_vec());

    let idxs = [0, 35, 100, 260, n - 3];
    check_fd("masked_sdpa.dQ", &q_v, &dq_v, &idxs, 1e-3, 1e-2, |x| {
        let (o, _) = masked_sdpa_fwd(&Buf::from_slice(x), &k, &v, &mask, b, t, h, hd);
        dot_f32(&o.to_vec(), &w_v)
    });
    check_fd("masked_sdpa.dK", &k_v, &dk_v, &idxs, 1e-3, 1e-2, |x| {
        let (o, _) = masked_sdpa_fwd(&q, &Buf::from_slice(x), &v, &mask, b, t, h, hd);
        dot_f32(&o.to_vec(), &w_v)
    });
    check_fd("masked_sdpa.dV", &v_v, &dv_v, &idxs, 1e-3, 1e-2, |x| {
        let (o, _) = masked_sdpa_fwd(&q, &k, &Buf::from_slice(x), &mask, b, t, h, hd);
        dot_f32(&o.to_vec(), &w_v)
    });

    // Also test asqe_update
    let ar_v = rng.normal_buf(b * t * h, 0.5).to_vec();
    let ar = Buf::from_slice(&ar_v);
    let (_so, _ao) = asqe_update_fwd(&q, &k, &ar, &mask, b * t, h, hd, 0.05);
    let (dsin, dcand, dar) = asqe_update_bwd(&q, &k, &ar, &mask, &do_, b * t, h, hd);
    check_fd("asqe_upd.dSin", &q_v, &dsin.to_vec(), &idxs, 1e-3, 1e-2, |x| {
        let (so, _) = asqe_update_fwd(&Buf::from_slice(x), &k, &ar, &mask, b * t, h, hd, 0.05);
        dot_f32(&so.to_vec(), &w_v)
    });
    check_fd("asqe_upd.dCand", &k_v, &dcand.to_vec(), &idxs, 1e-3, 1e-2, |x| {
        let (so, _) = asqe_update_fwd(&q, &Buf::from_slice(x), &ar, &mask, b * t, h, hd, 0.05);
        dot_f32(&so.to_vec(), &w_v)
    });
    check_fd("asqe_upd.dAlpha", &ar_v, &dar.to_vec(), &[0, 2, 7, b * t * h - 1], 1e-3, 1e-2, |x| {
        let (so, _) = asqe_update_fwd(&q, &k, &Buf::from_slice(x), &mask, b * t, h, hd, 0.05);
        dot_f32(&so.to_vec(), &w_v)
    });
}

#[test]
fn test_tri_delta_tpr_gradcheck() {
    let mut rng = Rng::new(404);
    let (b, t, h) = (2, 21, 2); // crosses TPR_CHUNK=16 boundary!
    let n = b * t * h * 16;
    let r1_raw = rng.normal_buf(n, 0.5);
    let r2_raw = rng.normal_buf(n, 0.5);
    let q1_raw = rng.normal_buf(n, 0.5);
    let q2_raw = rng.normal_buf(n, 0.5);
    let (r1, _) = l2_norm_hd_fwd(&r1_raw, b * t * h, 16, 1e-6);
    let (r2, _) = l2_norm_hd_fwd(&r2_raw, b * t * h, 16, 1e-6);
    let (q1, _) = l2_norm_hd_fwd(&q1_raw, b * t * h, 16, 1e-6);
    let (q2, _) = l2_norm_hd_fwd(&q2_raw, b * t * h, 16, 1e-6);
    let r1_v = r1.to_vec();
    let r2_v = r2.to_vec();
    let q1_v = q1.to_vec();
    let q2_v = q2.to_vec();
    let f_v = rng.normal_buf(n, 0.5).to_vec();
    let gam_v: Vec<f32> = (0..b * t * h).map(|i| 0.7 + 0.25 * ((i % 7) as f32 / 7.0)).collect();
    let bet_v: Vec<f32> = (0..b * t * h).map(|i| 0.4 + 0.8 * ((i % 5) as f32 / 5.0)).collect();
    let w_v = rng.normal_buf(n, 0.5).to_vec();

    let (f, gam, bet, dy) = (
        Buf::from_slice(&f_v), Buf::from_slice(&gam_v), Buf::from_slice(&bet_v), Buf::from_slice(&w_v),
    );
    let (_y, ckpt) = tri_delta_tpr_fwd(&r1, &r2, &q1, &q2, &f, &gam, &bet, b, t, h);
    let (dr1, dr2, dq1, dq2, df, dgam, dbet) =
        tri_delta_tpr_bwd(&r1, &r2, &q1, &q2, &f, &gam, &bet, &ckpt, &dy, b, t, h);

    let idxs = [3, 64, 515, n - 9];
    check_fd("tpr.dr1", &r1_v, &dr1.to_vec(), &idxs, 1e-3, 1e-2, |x| {
        let (y, _) = tri_delta_tpr_fwd(&Buf::from_slice(x), &r2, &q1, &q2, &f, &gam, &bet, b, t, h);
        dot_f32(&y.to_vec(), &w_v)
    });
    check_fd("tpr.dr2", &r2_v, &dr2.to_vec(), &idxs, 1e-3, 1e-2, |x| {
        let (y, _) = tri_delta_tpr_fwd(&r1, &Buf::from_slice(x), &q1, &q2, &f, &gam, &bet, b, t, h);
        dot_f32(&y.to_vec(), &w_v)
    });
    check_fd("tpr.dq1", &q1_v, &dq1.to_vec(), &idxs, 1e-3, 1e-2, |x| {
        let (y, _) = tri_delta_tpr_fwd(&r1, &r2, &Buf::from_slice(x), &q2, &f, &gam, &bet, b, t, h);
        dot_f32(&y.to_vec(), &w_v)
    });
    check_fd("tpr.dq2", &q2_v, &dq2.to_vec(), &idxs, 1e-3, 1e-2, |x| {
        let (y, _) = tri_delta_tpr_fwd(&r1, &r2, &q1, &Buf::from_slice(x), &f, &gam, &bet, b, t, h);
        dot_f32(&y.to_vec(), &w_v)
    });
    check_fd("tpr.df", &f_v, &df.to_vec(), &idxs, 1e-3, 1e-2, |x| {
        let (y, _) = tri_delta_tpr_fwd(&r1, &r2, &q1, &q2, &Buf::from_slice(x), &gam, &bet, b, t, h);
        dot_f32(&y.to_vec(), &w_v)
    });
    check_fd("tpr.dgamma", &gam_v, &dgam.to_vec(), &[0, 7, 33, b * t * h - 1], 1e-3, 1e-2, |x| {
        let (y, _) = tri_delta_tpr_fwd(&r1, &r2, &q1, &q2, &f, &Buf::from_slice(x), &bet, b, t, h);
        dot_f32(&y.to_vec(), &w_v)
    });
    check_fd("tpr.dbeta", &bet_v, &dbet.to_vec(), &[0, 7, 33, b * t * h - 1], 1e-3, 1e-2, |x| {
        let (y, _) = tri_delta_tpr_fwd(&r1, &r2, &q1, &q2, &f, &gam, &Buf::from_slice(x), b, t, h);
        dot_f32(&y.to_vec(), &w_v)
    });
}

#[test]
fn test_tpr_prep_gradcheck() {
    let mut rng = Rng::new(409);
    let (rows, h) = (6, 3);
    let d = h * 16;
    let proj_v = rng.normal_buf(rows * 5 * d, 0.8).to_vec();
    let gates_v = rng.normal_buf(rows * 2 * h, 0.7).to_vec();
    let dr1_v = rng.normal_buf(rows * d, 0.5).to_vec();
    let dr2_v = rng.normal_buf(rows * d, 0.5).to_vec();
    let dq1_v = rng.normal_buf(rows * d, 0.5).to_vec();
    let dq2_v = rng.normal_buf(rows * d, 0.5).to_vec();
    let df_v = rng.normal_buf(rows * d, 0.5).to_vec();
    let dgam_v = rng.normal_buf(rows * h, 0.5).to_vec();
    let dbet_v = rng.normal_buf(rows * h, 0.5).to_vec();

    let (proj, gates) = (Buf::from_slice(&proj_v), Buf::from_slice(&gates_v));
    let (dr1, dr2, dq1, dq2, df, dgam, dbet) = (
        Buf::from_slice(&dr1_v), Buf::from_slice(&dr2_v),
        Buf::from_slice(&dq1_v), Buf::from_slice(&dq2_v),
        Buf::from_slice(&df_v), Buf::from_slice(&dgam_v), Buf::from_slice(&dbet_v),
    );
    let loss_fn = |p: &Buf, g: &Buf, act: u8, topk: u8| -> f32 {
        let (r1, _, r2, _, q1, _, q2, _, f, gam, bet) = tpr_prep_fwd(p, g, rows, h, act, topk);
        dot_f32(&r1.to_vec(), &dr1_v)
            + dot_f32(&r2.to_vec(), &dr2_v)
            + dot_f32(&q1.to_vec(), &dq1_v)
            + dot_f32(&q2.to_vec(), &dq2_v)
            + dot_f32(&f.to_vec(), &df_v)
            + dot_f32(&gam.to_vec(), &dgam_v)
            + dot_f32(&bet.to_vec(), &dbet_v)
    };

    for &(act, topk) in &[(0u8, 0u8), (1u8, 0u8), (2u8, 0u8), (1u8, 4u8), (1u8, 2u8)] {
        let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, _f, gam, bet) =
            tpr_prep_fwd(&proj, &gates, rows, h, act, topk);
        let (dproj, dgates) = tpr_prep_bwd(
            &r1, &r1_inv, &r2, &r2_inv, &q1, &q1_inv, &q2, &q2_inv, &gam, &bet,
            &dr1, &dr2, &dq1, &dq2, &df, &dgam, &dbet, rows, h, act, topk,
        );
        let idxs = [3, d + 7, 2 * d + 5, 3 * d + 11, 4 * d + 2, rows * 5 * d - 5];
        let tag = format!("tpr_prep(act={},k={}).dproj", act, topk);
        check_fd(&tag, &proj_v, &dproj.to_vec(), &idxs, 1e-3, 1e-2, |x| {
            loss_fn(&Buf::from_slice(x), &gates, act, topk)
        });
        let g_idxs = [0, h + 1, rows * 2 * h - 1];
        let gtag = format!("tpr_prep(act={},k={}).dgates", act, topk);
        check_fd(&gtag, &gates_v, &dgates.to_vec(), &g_idxs, 1e-3, 1e-2, |x| {
            loss_fn(&proj, &Buf::from_slice(x), act, topk)
        });
    }
}

#[test]
fn test_bi_sparse_freeze_tpr_gradcheck() {
    let mut rng = Rng::new(713);
    let (b, t, h) = (2, 23, 2); // crosses BS_TPR_CHUNK=16 boundary!
    let rows = b * t;
    let d = h * 16;
    let proj_v = rng.normal_buf(rows * 5 * d, 0.8).to_vec();
    let gates_v = rng.normal_buf(rows * 2 * h, 0.6).to_vec();
    let dy_v = rng.normal_buf(rows * d, 0.5).to_vec();

    let (proj, gates, dy) = (Buf::from_slice(&proj_v), Buf::from_slice(&gates_v), Buf::from_slice(&dy_v));
    let (r1, _r1i, r2, _r2i, q1, _q1i, q2, _q2i, f, gam, bet) =
        tpr_prep_fwd(&proj, &gates, rows, h, 1, 4);
    let (_y, ckpt) = bi_sparse_freeze_tpr_fwd(&r1, &r2, &q1, &q2, &f, &gam, &bet, b, t, h);
    let (dr1, dr2, dq1, dq2, df, dgam, dbet) =
        bi_sparse_freeze_tpr_bwd(&r1, &r2, &q1, &q2, &f, &gam, &bet, &ckpt, &dy, b, t, h);

    // Check gradients only on non-zero (active) entries of r1, r2, q1, q2, and all entries of f, gam, bet
    let r1_v = r1.to_vec();
    let r2_v = r2.to_vec();
    let q1_v = q1.to_vec();
    let q2_v = q2.to_vec();
    let f_v = f.to_vec();
    let gam_v = gam.to_vec();
    let bet_v = bet.to_vec();

    let pick_nz = |v: &[f32]| -> Vec<usize> {
        v.iter().enumerate().filter(|(_, x)| **x != 0.0).map(|(i, _)| i).step_by(37).take(6).collect()
    };
    let r1_idxs = pick_nz(&r1_v);
    let r2_idxs = pick_nz(&r2_v);
    let q1_idxs = pick_nz(&q1_v);
    let q2_idxs = pick_nz(&q2_v);
    let f_idxs = [0, 17, 256, 513, rows * d - 3];
    let g_idxs = [0, 5, 31, rows * h - 2];

    check_fd("bs_freeze.dr1", &r1_v, &dr1.to_vec(), &r1_idxs, 1e-3, 2e-2, |x| {
        let (y, _) = bi_sparse_freeze_tpr_fwd(&Buf::from_slice(x), &r2, &q1, &q2, &f, &gam, &bet, b, t, h);
        dot_f32(&y.to_vec(), &dy_v)
    });
    check_fd("bs_freeze.dr2", &r2_v, &dr2.to_vec(), &r2_idxs, 1e-3, 2e-2, |x| {
        let (y, _) = bi_sparse_freeze_tpr_fwd(&r1, &Buf::from_slice(x), &q1, &q2, &f, &gam, &bet, b, t, h);
        dot_f32(&y.to_vec(), &dy_v)
    });
    check_fd("bs_freeze.dq1", &q1_v, &dq1.to_vec(), &q1_idxs, 1e-3, 2e-2, |x| {
        let (y, _) = bi_sparse_freeze_tpr_fwd(&r1, &r2, &Buf::from_slice(x), &q2, &f, &gam, &bet, b, t, h);
        dot_f32(&y.to_vec(), &dy_v)
    });
    check_fd("bs_freeze.dq2", &q2_v, &dq2.to_vec(), &q2_idxs, 1e-3, 2e-2, |x| {
        let (y, _) = bi_sparse_freeze_tpr_fwd(&r1, &r2, &q1, &Buf::from_slice(x), &f, &gam, &bet, b, t, h);
        dot_f32(&y.to_vec(), &dy_v)
    });
    check_fd("bs_freeze.df", &f_v, &df.to_vec(), &f_idxs, 1e-3, 2e-2, |x| {
        let (y, _) = bi_sparse_freeze_tpr_fwd(&r1, &r2, &q1, &q2, &Buf::from_slice(x), &gam, &bet, b, t, h);
        dot_f32(&y.to_vec(), &dy_v)
    });
    check_fd("bs_freeze.dgam", &gam_v, &dgam.to_vec(), &g_idxs, 1e-3, 2e-2, |x| {
        let (y, _) = bi_sparse_freeze_tpr_fwd(&r1, &r2, &q1, &q2, &f, &Buf::from_slice(x), &bet, b, t, h);
        dot_f32(&y.to_vec(), &dy_v)
    });
    check_fd("bs_freeze.dbet", &bet_v, &dbet.to_vec(), &g_idxs, 1e-3, 2e-2, |x| {
        let (y, _) = bi_sparse_freeze_tpr_fwd(&r1, &r2, &q1, &q2, &f, &gam, &Buf::from_slice(x), b, t, h);
        dot_f32(&y.to_vec(), &dy_v)
    });
}

#[test]
fn test_ws_dps_gradcheck() {
    let mut rng = Rng::new(505);
    let (b, t, h, hd) = (2, 37, 2, 32); // crosses DPS_CHUNK=32 boundary!
    let n = b * t * h * hd;
    let v_v = rng.normal_buf(n, 0.5).to_vec();
    let g_v = rng.normal_buf(b * t * h * 3, 0.7).to_vec();
    let w_v = rng.normal_buf(n, 0.5).to_vec();

    let (v, g, dy) = (Buf::from_slice(&v_v), Buf::from_slice(&g_v), Buf::from_slice(&w_v));
    let (_y, ckpt) = ws_dps_fwd(&v, &g, b, t, h, hd);
    let (dv, dg) = ws_dps_bwd(&v, &g, &ckpt, &dy, b, t, h, hd);

    let idxs = [0, 33, 512, 2049, n - 5];
    check_fd("ws_dps.dV", &v_v, &dv.to_vec(), &idxs, 1e-3, 1e-2, |x| {
        let (y, _) = ws_dps_fwd(&Buf::from_slice(x), &g, b, t, h, hd);
        dot_f32(&y.to_vec(), &w_v)
    });
    check_fd("ws_dps.dGates", &g_v, &dg.to_vec(), &[0, 1, 2, 99, b * t * h * 3 - 2], 1e-3, 1e-2, |x| {
        let (y, _) = ws_dps_fwd(&v, &Buf::from_slice(x), b, t, h, hd);
        dot_f32(&y.to_vec(), &w_v)
    });
}

#[test]
fn test_mes_tpr_gradcheck() {
    let mut rng = Rng::new(707);
    let (b, t, h) = (2, 37, 2); // crosses Q_TILE=16 and TPR_CHUNK=16 boundaries!
    let n = b * t * h * 16;
    let norm16 = |mut v: Vec<f32>| -> Vec<f32> {
        for ch in v.chunks_exact_mut(16) {
            let s = ch.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in ch.iter_mut() { *x /= s; }
        }
        v
    };
    let r1_v = norm16(rng.normal_buf(n, 1.0).to_vec());
    let r2_v = norm16(rng.normal_buf(n, 1.0).to_vec());
    let q1_v = norm16(rng.normal_buf(n, 1.0).to_vec());
    let q2_v = norm16(rng.normal_buf(n, 1.0).to_vec());
    let f_v = rng.normal_buf(n, 0.5).to_vec();
    let ybase_v = rng.normal_buf(n, 0.4).to_vec();
    let araw_v = rng.normal_buf(b * t * h, 0.8).to_vec();
    // Fixed surprisal values spanning above/below tau=0.45
    let surp_v: Vec<f32> = (0..b * t * h)
        .map(|i| ((i * 37 + 11) % 100) as f32 / 100.0)
        .collect();
    let dy_v = rng.normal_buf(n, 0.5).to_vec();

    let (r1, r2, q1, q2, f, ybase, araw, surp, dy) = (
        Buf::from_slice(&r1_v), Buf::from_slice(&r2_v),
        Buf::from_slice(&q1_v), Buf::from_slice(&q2_v),
        Buf::from_slice(&f_v), Buf::from_slice(&ybase_v),
        Buf::from_slice(&araw_v), Buf::from_slice(&surp_v),
        Buf::from_slice(&dy_v),
    );

    // Test both bounded cap=7 (O(1) sliding overflow bank) and cap=0 (full O(L) overflow bank)
    for &cap in &[7usize, 0usize] {
        let tau = 0.45f32;
        let alpha_bias = -1.2f32;
        let (_y_out, o_bank, lse, bank_pos, prefix_cnt, _bank_len) = kron_overflow_fwd(
            &r1, &r2, &q1, &q2, &f, &ybase, &araw, &surp, tau, alpha_bias, cap, b, t, h,
        );
        let mut dr1 = Buf::zeros(n);
        let mut dr2 = Buf::zeros(n);
        let mut dq1 = Buf::zeros(n);
        let mut dq2 = Buf::zeros(n);
        let mut df = Buf::zeros(n);
        let dalpha = kron_overflow_bwd_accum(
            &r1, &r2, &q1, &q2, &f, &araw, &o_bank, &lse, &bank_pos, &prefix_cnt, &dy,
            &mut dr1, &mut dr2, &mut dq1, &mut dq2, &mut df, alpha_bias, cap, b, t, h,
        );

        let idxs = [3, 67, 515, 1122, n - 9];
        let a_idxs = [0, 7, 35, 73, b * t * h - 1];
        let tag = if cap == 0 { "mes_tpr_OL" } else { "mes_tpr_cap7" };
        check_fd(&format!("{}.dr1", tag), &r1_v, &dr1.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
            let (y, ..) = kron_overflow_fwd(&Buf::from_slice(x), &r2, &q1, &q2, &f, &ybase, &araw, &surp, tau, alpha_bias, cap, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.dr2", tag), &r2_v, &dr2.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
            let (y, ..) = kron_overflow_fwd(&r1, &Buf::from_slice(x), &q1, &q2, &f, &ybase, &araw, &surp, tau, alpha_bias, cap, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.dq1", tag), &q1_v, &dq1.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
            let (y, ..) = kron_overflow_fwd(&r1, &r2, &Buf::from_slice(x), &q2, &f, &ybase, &araw, &surp, tau, alpha_bias, cap, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.dq2", tag), &q2_v, &dq2.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
            let (y, ..) = kron_overflow_fwd(&r1, &r2, &q1, &Buf::from_slice(x), &f, &ybase, &araw, &surp, tau, alpha_bias, cap, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.df", tag), &f_v, &df.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
            let (y, ..) = kron_overflow_fwd(&r1, &r2, &q1, &q2, &Buf::from_slice(x), &ybase, &araw, &surp, tau, alpha_bias, cap, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.dalpha", tag), &araw_v, &dalpha.to_vec(), &a_idxs, 1e-3, 1.5e-2, |x| {
            let (y, ..) = kron_overflow_fwd(&r1, &r2, &q1, &q2, &f, &ybase, &Buf::from_slice(x), &surp, tau, alpha_bias, cap, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
    }
}

#[test]
fn test_mes_tpr_v2_gradcheck() {
    let mut rng = Rng::new(909);
    let (b, t, h) = (2, 37, 2);
    let n = b * t * h * 16;
    let norm16 = |mut v: Vec<f32>| -> Vec<f32> {
        for ch in v.chunks_exact_mut(16) {
            let s = ch.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in ch.iter_mut() { *x /= s; }
        }
        v
    };
    // Make some tokens intentionally share similar (r1, r2) so 3D Kronecker merge fires across multi-hop chains
    let mut r1_v = norm16(rng.normal_buf(n, 1.0).to_vec());
    let mut r2_v = norm16(rng.normal_buf(n, 1.0).to_vec());
    for bi in 0..b {
        for hi in 0..h {
            for &dst_t in &[9usize, 18, 29] {
                let src_off = ((bi * t + 2) * h + hi) * 16;
                let dst_off = ((bi * t + dst_t) * h + hi) * 16;
                for a in 0..16 {
                    r1_v[dst_off + a] = 0.9 * r1_v[src_off + a] + 0.1 * r1_v[dst_off + a];
                    r2_v[dst_off + a] = 0.9 * r2_v[src_off + a] + 0.1 * r2_v[dst_off + a];
                }
            }
        }
    }
    let r1_v = norm16(r1_v);
    let r2_v = norm16(r2_v);
    let q1_v = norm16(rng.normal_buf(n, 1.0).to_vec());
    let q2_v = norm16(rng.normal_buf(n, 1.0).to_vec());
    let f_v = rng.normal_buf(n, 0.5).to_vec();
    let ybase_v = rng.normal_buf(n, 0.4).to_vec();
    let araw_v = rng.normal_buf(b * t * h, 0.8).to_vec();
    let surp_v: Vec<f32> = (0..b * t * h)
        .map(|i| ((i * 37 + 11) % 100) as f32 / 100.0)
        .collect();
    let dy_v = rng.normal_buf(n, 0.5).to_vec();

    let (r1, r2, q1, q2, f, ybase, araw, surp, dy) = (
        Buf::from_slice(&r1_v), Buf::from_slice(&r2_v),
        Buf::from_slice(&q1_v), Buf::from_slice(&q2_v),
        Buf::from_slice(&f_v), Buf::from_slice(&ybase_v),
        Buf::from_slice(&araw_v), Buf::from_slice(&surp_v),
        Buf::from_slice(&dy_v),
    );

    let tau = 0.40f32;
    let alpha_bias = -1.2f32;
    let cap = 7usize;
    // Include indices from merged tokens (t=2, t=9, t=18) as well as unmerged tokens
    let idxs = [2 * 32 + 3, 9 * 32 + 7, 18 * 32 + 11, 25 * 32 + 5, n - 9];
    let a_idxs = [0, 7, 35, 73, b * t * h - 1];

    for &(attn_mode, aname) in &[(0u8, "sm1"), (1u8, "relu2"), (2u8, "relu3")] {
        for &(t_val, merge_tau, mname) in &[
            (tau, 2.0f32, "nomerge"),
            (tau, 0.55f32, "merge3d"),
            (-0.6f32, -1.0f32, "auto_z_cap"),
        ] {
            let (_y_out, tape) = kron_overflow_v2_fwd(
                &r1, &r2, &q1, &q2, &f, &ybase, &araw, &surp,
                None, None,
                t_val, merge_tau, alpha_bias, cap, attn_mode, b, t, h,
            );
            let mut dr1 = Buf::zeros(n);
            let mut dr2 = Buf::zeros(n);
            let mut dq1 = Buf::zeros(n);
            let mut dq2 = Buf::zeros(n);
            let mut df = Buf::zeros(n);
            let dalpha = kron_overflow_v2_bwd_accum(
                &tape, &r1, &r2, &f, &surp, None, None, &q1, &q2, &araw, &dy,
                &mut dr1, &mut dr2, &mut dq1, &mut dq2, &mut df, None, None,
                t_val, merge_tau, alpha_bias, attn_mode, b, t, h,
            );
            let tag = format!("v2_{}_{}", aname, mname);
            check_fd(&format!("{}.dr1", tag), &r1_v, &dr1.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
                let (y, _) = kron_overflow_v2_fwd(&Buf::from_slice(x), &r2, &q1, &q2, &f, &ybase, &araw, &surp, None, None, t_val, merge_tau, alpha_bias, cap, attn_mode, b, t, h);
                dot_f32(&y.to_vec(), &dy_v)
            });
            check_fd(&format!("{}.dr2", tag), &r2_v, &dr2.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
                let (y, _) = kron_overflow_v2_fwd(&r1, &Buf::from_slice(x), &q1, &q2, &f, &ybase, &araw, &surp, None, None, t_val, merge_tau, alpha_bias, cap, attn_mode, b, t, h);
                dot_f32(&y.to_vec(), &dy_v)
            });
            check_fd(&format!("{}.dq1", tag), &q1_v, &dq1.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
                let (y, _) = kron_overflow_v2_fwd(&r1, &r2, &Buf::from_slice(x), &q2, &f, &ybase, &araw, &surp, None, None, t_val, merge_tau, alpha_bias, cap, attn_mode, b, t, h);
                dot_f32(&y.to_vec(), &dy_v)
            });
            check_fd(&format!("{}.dq2", tag), &q2_v, &dq2.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
                let (y, _) = kron_overflow_v2_fwd(&r1, &r2, &q1, &Buf::from_slice(x), &f, &ybase, &araw, &surp, None, None, t_val, merge_tau, alpha_bias, cap, attn_mode, b, t, h);
                dot_f32(&y.to_vec(), &dy_v)
            });
            check_fd(&format!("{}.df", tag), &f_v, &df.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
                let (y, _) = kron_overflow_v2_fwd(&r1, &r2, &q1, &q2, &Buf::from_slice(x), &ybase, &araw, &surp, None, None, t_val, merge_tau, alpha_bias, cap, attn_mode, b, t, h);
                dot_f32(&y.to_vec(), &dy_v)
            });
            check_fd(&format!("{}.dalpha", tag), &araw_v, &dalpha.to_vec(), &a_idxs, 1e-3, 1.5e-2, |x| {
                let (y, _) = kron_overflow_v2_fwd(&r1, &r2, &q1, &q2, &f, &ybase, &Buf::from_slice(x), &surp, None, None, t_val, merge_tau, alpha_bias, cap, attn_mode, b, t, h);
                dot_f32(&y.to_vec(), &dy_v)
            });
        }

        // Learnable per-head tau_surp & tau_merge exact gradcheck (all 8 tensors!)
        let ts_v = vec![-0.75f32, -0.55f32]; // softplus ~ 0.386, 0.456
        let tm_v = vec![0.15f32, 0.35f32];   // sigmoid  ~ 0.537, 0.587
        let ts_buf = Buf::from_slice(&ts_v);
        let tm_buf = Buf::from_slice(&tm_v);
        let (_y_out, tape) = kron_overflow_v2_fwd(
            &r1, &r2, &q1, &q2, &f, &ybase, &araw, &surp,
            Some(&ts_buf), Some(&tm_buf),
            -10.0f32, -10.0f32, alpha_bias, cap, attn_mode, b, t, h,
        );
        let mut dr1 = Buf::zeros(n);
        let mut dr2 = Buf::zeros(n);
        let mut dq1 = Buf::zeros(n);
        let mut dq2 = Buf::zeros(n);
        let mut df = Buf::zeros(n);
        let mut dts = Buf::zeros(h);
        let mut dtm = Buf::zeros(h);
        let dalpha = kron_overflow_v2_bwd_accum(
            &tape, &r1, &r2, &f, &surp, Some(&ts_buf), Some(&tm_buf), &q1, &q2, &araw, &dy,
            &mut dr1, &mut dr2, &mut dq1, &mut dq2, &mut df, Some(&mut dts), Some(&mut dtm),
            -10.0f32, -10.0f32, alpha_bias, attn_mode, b, t, h,
        );
        let tag = format!("v2_{}_learn_tau", aname);
        let h_idxs = [0usize, 1];
        check_fd(&format!("{}.dr1", tag), &r1_v, &dr1.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
            let (y, _) = kron_overflow_v2_fwd(&Buf::from_slice(x), &r2, &q1, &q2, &f, &ybase, &araw, &surp, Some(&ts_buf), Some(&tm_buf), -10.0, -10.0, alpha_bias, cap, attn_mode, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.dr2", tag), &r2_v, &dr2.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
            let (y, _) = kron_overflow_v2_fwd(&r1, &Buf::from_slice(x), &q1, &q2, &f, &ybase, &araw, &surp, Some(&ts_buf), Some(&tm_buf), -10.0, -10.0, alpha_bias, cap, attn_mode, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.dq1", tag), &q1_v, &dq1.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
            let (y, _) = kron_overflow_v2_fwd(&r1, &r2, &Buf::from_slice(x), &q2, &f, &ybase, &araw, &surp, Some(&ts_buf), Some(&tm_buf), -10.0, -10.0, alpha_bias, cap, attn_mode, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.dq2", tag), &q2_v, &dq2.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
            let (y, _) = kron_overflow_v2_fwd(&r1, &r2, &q1, &Buf::from_slice(x), &f, &ybase, &araw, &surp, Some(&ts_buf), Some(&tm_buf), -10.0, -10.0, alpha_bias, cap, attn_mode, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.df", tag), &f_v, &df.to_vec(), &idxs, 1e-3, 1.5e-2, |x| {
            let (y, _) = kron_overflow_v2_fwd(&r1, &r2, &q1, &q2, &Buf::from_slice(x), &ybase, &araw, &surp, Some(&ts_buf), Some(&tm_buf), -10.0, -10.0, alpha_bias, cap, attn_mode, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.dalpha", tag), &araw_v, &dalpha.to_vec(), &a_idxs, 1e-3, 1.5e-2, |x| {
            let (y, _) = kron_overflow_v2_fwd(&r1, &r2, &q1, &q2, &f, &ybase, &Buf::from_slice(x), &surp, Some(&ts_buf), Some(&tm_buf), -10.0, -10.0, alpha_bias, cap, attn_mode, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.dtau_surp", tag), &ts_v, &dts.to_vec(), &h_idxs, 1e-3, 1.5e-2, |x| {
            let (y, _) = kron_overflow_v2_fwd(&r1, &r2, &q1, &q2, &f, &ybase, &araw, &surp, Some(&Buf::from_slice(x)), Some(&tm_buf), -10.0, -10.0, alpha_bias, cap, attn_mode, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
        check_fd(&format!("{}.dtau_merge", tag), &tm_v, &dtm.to_vec(), &h_idxs, 1e-3, 1.5e-2, |x| {
            let (y, _) = kron_overflow_v2_fwd(&r1, &r2, &q1, &q2, &f, &ybase, &araw, &surp, Some(&ts_buf), Some(&Buf::from_slice(x)), -10.0, -10.0, alpha_bias, cap, attn_mode, b, t, h);
            dot_f32(&y.to_vec(), &dy_v)
        });
    }
}

#[test]
#[cfg(feature = "cuda")]
fn test_qaks_shift_gradcheck() {
    let (b, t, h) = (2usize, 8usize, 4usize);
    let n = b * t * h * 16;
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15u64);
    let k_v = rng.normal_buf(n, 0.8).to_vec();
    let q_v = rng.normal_buf(n, 0.8).to_vec();
    let th_v = vec![-2.0f32, -1.2, 0.1, 0.9];
    let dy_v = rng.normal_buf(n, 0.5).to_vec();

    let k = Buf::from_slice(&k_v);
    let q = Buf::from_slice(&q_v);
    let th = Buf::from_slice(&th_v);
    let dy = Buf::from_slice(&dy_v);

    let (k_out, inv_norm) = qaks_shift_fwd(&k, &q, &th, b, t, h);
    let mut dq = Buf::zeros(n);
    let mut dth = Buf::zeros(h);
    let dk = qaks_shift_bwd_accum(&k, &q, &k_out, &inv_norm, &th, &dy, &mut dq, &mut dth, b, t, h);

    let idxs = [0, 5, 64, 71, 200, 513, n - 17, n - 3];
    let h_idxs = [0, 1, 2, 3];
    check_fd("qaks.dk", &k_v, &dk.to_vec(), &idxs, 1e-3, 1.0e-2, |x| {
        let (ko, _) = qaks_shift_fwd(&Buf::from_slice(x), &q, &th, b, t, h);
        dot_f32(&ko.to_vec(), &dy_v)
    });
    check_fd("qaks.dq", &q_v, &dq.to_vec(), &idxs, 1e-3, 1.0e-2, |x| {
        let (ko, _) = qaks_shift_fwd(&k, &Buf::from_slice(x), &th, b, t, h);
        dot_f32(&ko.to_vec(), &dy_v)
    });
    check_fd("qaks.dtheta_raw", &th_v, &dth.to_vec(), &h_idxs, 1e-3, 1.0e-2, |x| {
        let (ko, _) = qaks_shift_fwd(&k, &q, &Buf::from_slice(x), b, t, h);
        dot_f32(&ko.to_vec(), &dy_v)
    });
}

#[test]
#[cfg(feature = "cuda")]
fn test_qaks_swiglu_gradcheck() {
    let (b, t, h) = (2usize, 8usize, 4usize);
    let n = b * t * h * 16;
    let ngv = b * t * h * 2;
    let mut rng = Rng::new(0x517C_C1B7_2722_0A95u64);
    let k_v = rng.normal_buf(n, 0.8).to_vec();
    let q_v = rng.normal_buf(n, 0.8).to_vec();
    let gv_v = rng.normal_buf(ngv, 0.7).to_vec();
    let dy_v = rng.normal_buf(n, 0.5).to_vec();

    let k = Buf::from_slice(&k_v);
    let q = Buf::from_slice(&q_v);
    let gv = Buf::from_slice(&gv_v);
    let dy = Buf::from_slice(&dy_v);

    let (k_out, inv_norm) = qaks_swiglu_fwd(&k, &q, &gv, None, b, t, h);
    let mut dq = Buf::zeros(n);
    let (dk, dgv) = qaks_swiglu_bwd_accum(&k, &q, &k_out, &inv_norm, &gv, None, &dy, &mut dq, None, b, t, h);

    let idxs = [0, 5, 64, 71, 200, 513, n - 17, n - 3];
    let gv_idxs = [0, 1, 8, 9, 14, 15, ngv - 4, ngv - 3, ngv - 2, ngv - 1];
    check_fd("qaks_swiglu.dk", &k_v, &dk.to_vec(), &idxs, 1e-3, 1.0e-2, |x| {
        let (ko, _) = qaks_swiglu_fwd(&Buf::from_slice(x), &q, &gv, None, b, t, h);
        dot_f32(&ko.to_vec(), &dy_v)
    });
    check_fd("qaks_swiglu.dq", &q_v, &dq.to_vec(), &idxs, 1e-3, 1.0e-2, |x| {
        let (ko, _) = qaks_swiglu_fwd(&k, &Buf::from_slice(x), &gv, None, b, t, h);
        dot_f32(&ko.to_vec(), &dy_v)
    });
    check_fd("qaks_swiglu.dgv", &gv_v, &dgv.to_vec(), &gv_idxs, 1e-3, 1.0e-2, |x| {
        let (ko, _) = qaks_swiglu_fwd(&k, &q, &Buf::from_slice(x), None, b, t, h);
        dot_f32(&ko.to_vec(), &dy_v)
    });
}

#[test]
#[cfg(feature = "cuda")]
fn test_qaks_hybrid_gradcheck() {
    let (b, t, h) = (2usize, 8usize, 4usize);
    let n = b * t * h * 16;
    let ngv = b * t * h * 2;
    let mut rng = Rng::new(0x4859_4252_4944_5141u64);
    let k_v = rng.normal_buf(n, 0.8).to_vec();
    let q_v = rng.normal_buf(n, 0.8).to_vec();
    let gv_v = rng.normal_buf(ngv, 0.7).to_vec();
    let base_v = vec![0.1843f32, -0.12f32, 0.35f32, 0.05f32];
    let dy_v = rng.normal_buf(n, 0.5).to_vec();

    let k = Buf::from_slice(&k_v);
    let q = Buf::from_slice(&q_v);
    let gv = Buf::from_slice(&gv_v);
    let base = Buf::from_slice(&base_v);
    let dy = Buf::from_slice(&dy_v);

    let (k_out, inv_norm) = qaks_swiglu_fwd(&k, &q, &gv, Some(&base), b, t, h);
    let mut dq = Buf::zeros(n);
    let mut dbase = Buf::zeros(h);
    let (dk, dgv) = qaks_swiglu_bwd_accum(
        &k, &q, &k_out, &inv_norm, &gv, Some(&base), &dy, &mut dq, Some(&mut dbase), b, t, h,
    );

    let idxs = [0, 5, 64, 71, 200, 513, n - 17, n - 3];
    let gv_idxs = [0, 1, 8, 9, 14, 15, ngv - 4, ngv - 3, ngv - 2, ngv - 1];
    let b_idxs = [0, 1, 2, 3];
    check_fd("qaks_hybrid.dk", &k_v, &dk.to_vec(), &idxs, 1e-3, 1.0e-2, |x| {
        let (ko, _) = qaks_swiglu_fwd(&Buf::from_slice(x), &q, &gv, Some(&base), b, t, h);
        dot_f32(&ko.to_vec(), &dy_v)
    });
    check_fd("qaks_hybrid.dq", &q_v, &dq.to_vec(), &idxs, 1e-3, 1.0e-2, |x| {
        let (ko, _) = qaks_swiglu_fwd(&k, &Buf::from_slice(x), &gv, Some(&base), b, t, h);
        dot_f32(&ko.to_vec(), &dy_v)
    });
    check_fd("qaks_hybrid.dgv", &gv_v, &dgv.to_vec(), &gv_idxs, 1e-3, 1.0e-2, |x| {
        let (ko, _) = qaks_swiglu_fwd(&k, &q, &Buf::from_slice(x), Some(&base), b, t, h);
        dot_f32(&ko.to_vec(), &dy_v)
    });
    check_fd("qaks_hybrid.dbase", &base_v, &dbase.to_vec(), &b_idxs, 1e-3, 1.0e-2, |x| {
        let (ko, _) = qaks_swiglu_fwd(&k, &q, &gv, Some(&Buf::from_slice(x)), b, t, h);
        dot_f32(&ko.to_vec(), &dy_v)
    });
}

#[test]
#[cfg(feature = "cuda")]
fn test_profile_mes_tpr() {
    use std::time::Instant;
    let (b, t, d) = (8usize, 512usize, 256usize);
    let h = d / 16; // 16
    let rows = b * t;
    let iters = 50usize;
    let mut rng = Rng::new(0x1234_5678u64);

    let h1 = rng.normal_buf(rows * d, 0.5);
    let w_main = rng.normal_buf(d * 5 * d, 0.05);
    let w_gates = rng.normal_buf(d * 2 * h, 0.05);
    let w_alpha = rng.normal_buf(d * h, 0.05);
    let w_dyn = rng.normal_buf(d * 2 * h, 0.05);
    let ts_raw = Buf::from_slice(&vec![-0.433f32; h]); // tau_surp ~ 0.50
    let tm_raw = Buf::from_slice(&vec![0.619f32; h]);  // tau_merge ~ 0.65
    let do_post = rng.normal_buf(rows * d, 0.1);

    let proj = crate::backend::linear(&h1, &w_main, rows, d, 5 * d);
    let gates_raw = crate::backend::linear(&h1, &w_gates, rows, d, 2 * h);
    let alpha_raw = crate::backend::linear(&h1, &w_alpha, rows, d, h);
    let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta) =
        tpr_prep_fwd(&proj, &gates_raw, rows, h, 1, 4);
    let gv1 = crate::backend::linear(&h1, &w_dyn, rows, d, 2 * h);
    let (r1_sh, r1_sh_inv) = qaks_swiglu_fwd(&r1, &q1, &gv1, None, b, t, h);
    let (y_base, s_ckpt, surp) = tri_delta_tpr_fwd_surp(&r1_sh, &r2, &q1, &q2, &f, &gamma, &beta, b, t, h);
    let (_y_out, tape) = kron_overflow_v2_fwd(
        &r1_sh, &r2, &q1, &q2, &f, &y_base, &alpha_raw, &surp,
        Some(&ts_raw), Some(&tm_raw),
        -20.0, -20.0, -2.0, 64, 2, b, t, h,
    );
    crate::backend::sync();

    fn bench<F: FnMut()>(name: &str, iters: usize, mut f_op: F) -> f64 {
        for _ in 0..10 { f_op(); }
        crate::backend::sync();
        let t0 = Instant::now();
        for _ in 0..iters { f_op(); }
        crate::backend::sync();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!("  {:<30} : {:8.1} us/layer", name, us);
        us
    }

    eprintln!("\n=== PER-KERNEL GPU PROFILE (B={}, T={}, d={}, H={}, cap=64, 1 layer) ===", b, t, d, h);
    let mut tot_fwd = 0.0;
    tot_fwd += bench("1. linear proj+gates+alpha", iters, || {
        let _ = crate::backend::linear(&h1, &w_main, rows, d, 5 * d);
        let _ = crate::backend::linear(&h1, &w_gates, rows, d, 2 * h);
        let _ = crate::backend::linear(&h1, &w_alpha, rows, d, h);
    });
    tot_fwd += bench("2. tpr_prep_fwd", iters, || {
        let _ = tpr_prep_fwd(&proj, &gates_raw, rows, h, 1, 4);
    });
    tot_fwd += bench("3. qaks_swiglu (lin + fwd)", iters, || {
        let g = crate::backend::linear(&h1, &w_dyn, rows, d, 2 * h);
        let _ = qaks_swiglu_fwd(&r1, &q1, &g, None, b, t, h);
    });
    tot_fwd += bench("4. tri_delta_tpr_fwd_surp", iters, || {
        let _ = tri_delta_tpr_fwd_surp(&r1_sh, &r2, &q1, &q2, &f, &gamma, &beta, b, t, h);
    });
    tot_fwd += bench("5. kron_overflow_v2_fwd", iters, || {
        let _ = kron_overflow_v2_fwd(
            &r1_sh, &r2, &q1, &q2, &f, &y_base, &alpha_raw, &surp,
            Some(&ts_raw), Some(&tm_raw),
            -20.0, -20.0, -2.0, 64, 2, b, t, h,
        );
    });

    let mut tot_bwd = 0.0;
    let (mut dr1, mut dr2, mut dq1, mut dq2, mut df, dgam, dbet) =
        tri_delta_tpr_bwd(&r1_sh, &r2, &q1, &q2, &f, &gamma, &beta, &s_ckpt, &do_post, b, t, h);
    let mut dts = Buf::zeros(h);
    let mut dtm = Buf::zeros(h);
    tot_bwd += bench("6. tri_delta_tpr_bwd", iters, || {
        let _ = tri_delta_tpr_bwd(&r1_sh, &r2, &q1, &q2, &f, &gamma, &beta, &s_ckpt, &do_post, b, t, h);
    });
    tot_bwd += bench("7. kron_overflow_v2_bwd_accum", iters, || {
        let _ = kron_overflow_v2_bwd_accum(
            &tape, &r1_sh, &r2, &f, &surp, Some(&ts_raw), Some(&tm_raw),
            &q1, &q2, &alpha_raw, &do_post,
            &mut dr1, &mut dr2, &mut dq1, &mut dq2, &mut df, Some(&mut dts), Some(&mut dtm),
            -20.0, -20.0, -2.0, 2, b, t, h,
        );
    });
    tot_bwd += bench("8. qaks_swiglu_bwd", iters, || {
        let _ = qaks_swiglu_bwd_accum(&r1, &q1, &r1_sh, &r1_sh_inv, &gv1, None, &dr1, &mut dq1, None, b, t, h);
    });
    tot_bwd += bench("9. tpr_prep_bwd", iters, || {
        let _ = tpr_prep_bwd(&r1, &r1_inv, &r2, &r2_inv, &q1, &q1_inv, &q2, &q2_inv, &gamma, &beta, &dr1, &dr2, &dq1, &dq2, &df, &dgam, &dbet, rows, h, 1, 4);
    });
    eprintln!("  --- TOTAL MIXER FWD={:.1} us | BWD={:.1} us | FWD+BWD={:.1} us/layer ---\n", tot_fwd, tot_bwd, tot_fwd + tot_bwd);
}

#[test]
fn test_qaks_hd64_gradcheck() {
    let (b, t, h, hd) = (2usize, 6usize, 3usize, 64usize);
    let mut s = 0xD317A57Fu64;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n).map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 1.4
        }).collect()
    };
    let mut k_vec = rnd(b * t * h * hd);
    let mut q_vec = rnd(b * t * h * hd);
    for i in 0..(b * t * h) {
        let kn: f32 = k_vec[i * hd..(i + 1) * hd].iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        let qn: f32 = q_vec[i * hd..(i + 1) * hd].iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for d in 0..hd {
            k_vec[i * hd + d] /= kn;
            q_vec[i * hd + d] /= qn;
        }
    }
    let dy_vec = rnd(b * t * h * hd);
    let th_vec = vec![-1.2f32, 0.3, -0.4];
    let gv_vec = rnd(b * t * h * 2);

    // 1. Static QAKS hd=64
    let k_buf = Buf::from_slice(&k_vec);
    let q_buf = Buf::from_slice(&q_vec);
    let dy_buf = Buf::from_slice(&dy_vec);
    let th_buf = Buf::from_slice(&th_vec);
    let (ko, inv) = qaks_shift_hd64_fwd(&k_buf, &q_buf, &th_buf, b, t, h);
    let mut dq_acc = Buf::zeros(b * t * h * hd);
    let mut dth = Buf::zeros(h);
    let dk_buf = qaks_shift_hd64_bwd_accum(&k_buf, &q_buf, &ko, &inv, &th_buf, &dy_buf, &mut dq_acc, &mut dth, b, t, h);
    let dk_ana = dk_buf.to_vec();
    let dq_ana = dq_acc.to_vec();
    let dth_ana = dth.to_vec();

    let loss_st = |kv: &[f32], qv: &[f32], tv: &[f32]| -> f64 {
        let (y, _) = qaks_shift_hd64_fwd(&Buf::from_slice(kv), &Buf::from_slice(qv), &Buf::from_slice(tv), b, t, h);
        y.to_vec().iter().zip(dy_vec.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
    };
    let eps = 2e-3f32;
    let (mut dk_err, mut dq_err, mut dt_err) = (0.0f64, 0.0f64, 0.0f64);
    for &idx in &[0usize, 64, 195, 512, 1025] {
        let mut kp = k_vec.clone(); kp[idx] += eps;
        let mut km = k_vec.clone(); km[idx] -= eps;
        let num = (loss_st(&kp, &q_vec, &th_vec) - loss_st(&km, &q_vec, &th_vec)) / (2.0 * eps as f64);
        dk_err = dk_err.max((num - dk_ana[idx] as f64).abs());

        let mut qp = q_vec.clone(); qp[idx] += eps;
        let mut qm = q_vec.clone(); qm[idx] -= eps;
        let num_q = (loss_st(&k_vec, &qp, &th_vec) - loss_st(&k_vec, &qm, &th_vec)) / (2.0 * eps as f64);
        dq_err = dq_err.max((num_q - dq_ana[idx] as f64).abs());
    }
    for hi in 0..h {
        let mut tp = th_vec.clone(); tp[hi] += eps;
        let mut tm = th_vec.clone(); tm[hi] -= eps;
        let num_t = (loss_st(&k_vec, &q_vec, &tp) - loss_st(&k_vec, &q_vec, &tm)) / (2.0 * eps as f64);
        dt_err = dt_err.max((num_t - dth_ana[hi] as f64).abs());
    }
    eprintln!("QAKS-hd64 Static gradcheck: dk={:.3e}, dq={:.3e}, dth={:.3e}", dk_err, dq_err, dt_err);
    assert!(dk_err < 5e-3 && dq_err < 5e-3 && dt_err < 5e-3, "Static QAKS hd64 gradcheck failed");

    // 2. Dyn-SwiGLU QAKS hd=64
    let gv_buf = Buf::from_slice(&gv_vec);
    let (ko2, inv2) = qaks_swiglu_hd64_fwd(&k_buf, &q_buf, &gv_buf, b, t, h);
    let mut dq2_acc = Buf::zeros(b * t * h * hd);
    let (dk2_buf, dgv_buf) = qaks_swiglu_hd64_bwd_accum(&k_buf, &q_buf, &ko2, &inv2, &gv_buf, &dy_buf, &mut dq2_acc, b, t, h);
    let dk2_ana = dk2_buf.to_vec();
    let dq2_ana = dq2_acc.to_vec();
    let dgv_ana = dgv_buf.to_vec();

    let loss_dyn = |kv: &[f32], qv: &[f32], gvv: &[f32]| -> f64 {
        let (y, _) = qaks_swiglu_hd64_fwd(&Buf::from_slice(kv), &Buf::from_slice(qv), &Buf::from_slice(gvv), b, t, h);
        y.to_vec().iter().zip(dy_vec.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum()
    };
    let (mut dk2_err, mut dq2_err, mut dgv_err) = (0.0f64, 0.0f64, 0.0f64);
    for &idx in &[0usize, 64, 200, 600, 1100] {
        let mut kp = k_vec.clone(); kp[idx] += eps;
        let mut km = k_vec.clone(); km[idx] -= eps;
        let num = (loss_dyn(&kp, &q_vec, &gv_vec) - loss_dyn(&km, &q_vec, &gv_vec)) / (2.0 * eps as f64);
        dk2_err = dk2_err.max((num - dk2_ana[idx] as f64).abs());

        let mut qp = q_vec.clone(); qp[idx] += eps;
        let mut qm = q_vec.clone(); qm[idx] -= eps;
        let num_q = (loss_dyn(&k_vec, &qp, &gv_vec) - loss_dyn(&k_vec, &qm, &gv_vec)) / (2.0 * eps as f64);
        dq2_err = dq2_err.max((num_q - dq2_ana[idx] as f64).abs());
    }
    for idx in 0..gv_vec.len().min(16) {
        let mut gp = gv_vec.clone(); gp[idx] += eps;
        let mut gm = gv_vec.clone(); gm[idx] -= eps;
        let num_g = (loss_dyn(&k_vec, &q_vec, &gp) - loss_dyn(&k_vec, &q_vec, &gm)) / (2.0 * eps as f64);
        dgv_err = dgv_err.max((num_g - dgv_ana[idx] as f64).abs());
    }
    eprintln!("QAKS-hd64 Dyn-SwiGLU gradcheck: dk={:.3e}, dq={:.3e}, dgv={:.3e}", dk2_err, dq2_err, dgv_err);
    assert!(dk2_err < 5e-3 && dq2_err < 5e-3 && dgv_err < 5e-3, "Dyn-SwiGLU QAKS hd64 gradcheck failed");
}
