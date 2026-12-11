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
