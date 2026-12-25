//! Finite-difference CUDA gradcheck tests for 3rd-Order Householder TPR, KronBankV2 & Unit-Sphere QAKS.

use super::Rng;
use super::*;

fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum::<f64>() as f32
}

fn check_fd<F>(
    name: &str,
    base: &[f32],
    grad: &[f32],
    idxs: &[usize],
    eps: f32,
    tol: f32,
    mut eval: F,
) where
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
            name,
            idx,
            ana,
            num,
            err
        );
    }
    eprintln!("[PASS] {} max_rel_err={:.3e}", name, max_err);
}

#[test]
fn test_tri_delta_tpr_gradcheck() {
    let _cuda_guard = super::cuda_test_lock();
    let mut rng = Rng::new(404);
    let (b, t, h) = (2, 21, 2);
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
    let gam_v: Vec<f32> = (0..b * t * h)
        .map(|i| 0.7 + 0.25 * ((i % 7) as f32 / 7.0))
        .collect();
    let bet_v: Vec<f32> = (0..b * t * h)
        .map(|i| 0.4 + 0.8 * ((i % 5) as f32 / 5.0))
        .collect();
    let w_v = rng.normal_buf(n, 0.5).to_vec();

    let (f, gam, bet, dy) = (
        Buf::from_slice(&f_v),
        Buf::from_slice(&gam_v),
        Buf::from_slice(&bet_v),
        Buf::from_slice(&w_v),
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
        let (y, _) =
            tri_delta_tpr_fwd(&r1, &r2, &q1, &q2, &Buf::from_slice(x), &gam, &bet, b, t, h);
        dot_f32(&y.to_vec(), &w_v)
    });
    check_fd(
        "tpr.dgamma",
        &gam_v,
        &dgam.to_vec(),
        &[0, 7, 33, b * t * h - 1],
        1e-3,
        1e-2,
        |x| {
            let (y, _) =
                tri_delta_tpr_fwd(&r1, &r2, &q1, &q2, &f, &Buf::from_slice(x), &bet, b, t, h);
            dot_f32(&y.to_vec(), &w_v)
        },
    );
    check_fd(
        "tpr.dbeta",
        &bet_v,
        &dbet.to_vec(),
        &[0, 7, 33, b * t * h - 1],
        1e-3,
        1e-2,
        |x| {
            let (y, _) =
                tri_delta_tpr_fwd(&r1, &r2, &q1, &q2, &f, &gam, &Buf::from_slice(x), b, t, h);
            dot_f32(&y.to_vec(), &w_v)
        },
    );
}

#[test]
fn test_tpr_prep_gradcheck() {
    let _cuda_guard = super::cuda_test_lock();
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
        Buf::from_slice(&dr1_v),
        Buf::from_slice(&dr2_v),
        Buf::from_slice(&dq1_v),
        Buf::from_slice(&dq2_v),
        Buf::from_slice(&df_v),
        Buf::from_slice(&dgam_v),
        Buf::from_slice(&dbet_v),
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
            &r1, &r1_inv, &r2, &r2_inv, &q1, &q1_inv, &q2, &q2_inv, &gam, &bet, &dr1, &dr2, &dq1,
            &dq2, &df, &dgam, &dbet, rows, h, act, topk,
        );
        let idxs = [3, d + 7, 2 * d + 5, 3 * d + 11, 4 * d + 2, rows * 5 * d - 5];
        let tag = format!("tpr_prep(act={},k={}).dproj", act, topk);
        check_fd(&tag, &proj_v, &dproj.to_vec(), &idxs, 1e-3, 1e-2, |x| {
            loss_fn(&Buf::from_slice(x), &gates, act, topk)
        });
        let g_idxs = [0, h + 1, rows * 2 * h - 1];
        let gtag = format!("tpr_prep(act={},k={}).dgates", act, topk);
        check_fd(
            &gtag,
            &gates_v,
            &dgates.to_vec(),
            &g_idxs,
            1e-3,
            1e-2,
            |x| loss_fn(&proj, &Buf::from_slice(x), act, topk),
        );
    }
}

#[test]
fn test_mes_tpr_v2_gradcheck() {
    let _cuda_guard = super::cuda_test_lock();
    let mut rng = Rng::new(909);
    let (b, t, h) = (2, 37, 2);
    let n = b * t * h * 16;
    let norm16 = |mut v: Vec<f32>| -> Vec<f32> {
        for ch in v.chunks_exact_mut(16) {
            let s = ch.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for x in ch.iter_mut() {
                *x /= s;
            }
        }
        v
    };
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
        Buf::from_slice(&r1_v),
        Buf::from_slice(&r2_v),
        Buf::from_slice(&q1_v),
        Buf::from_slice(&q2_v),
        Buf::from_slice(&f_v),
        Buf::from_slice(&ybase_v),
        Buf::from_slice(&araw_v),
        Buf::from_slice(&surp_v),
        Buf::from_slice(&dy_v),
    );

    let tau = 0.40f32;
    let alpha_bias = -1.2f32;
    let cap = 7usize;
    let idxs = [2 * 32 + 3, 9 * 32 + 7, 18 * 32 + 11, 25 * 32 + 5, n - 9];
    let a_idxs = [0, 7, 35, 73, b * t * h - 1];

    for &(attn_mode, aname) in &[(0u8, "sm1"), (1u8, "relu2"), (2u8, "relu3")] {
        for &(t_val, merge_tau, mname) in &[
            (tau, 2.0f32, "nomerge"),
            (tau, 0.55f32, "merge3d"),
            (-0.6f32, -1.0f32, "auto_z_cap"),
        ] {
            let (_y_out, tape) = kron_overflow_v2_fwd(
                &r1, &r2, &q1, &q2, &f, &ybase, &araw, &surp, None, None, t_val, merge_tau,
                alpha_bias, cap, attn_mode, b, t, h,
            );
            let mut dr1 = Buf::zeros(n);
            let mut dr2 = Buf::zeros(n);
            let mut dq1 = Buf::zeros(n);
            let mut dq2 = Buf::zeros(n);
            let mut df = Buf::zeros(n);
            let dalpha = kron_overflow_v2_bwd_accum(
                &tape, &r1, &r2, &f, &surp, None, None, &q1, &q2, &araw, &dy, &mut dr1, &mut dr2,
                &mut dq1, &mut dq2, &mut df, None, None, t_val, merge_tau, alpha_bias, attn_mode,
                b, t, h,
            );
            let tag = format!("v2_{}_{}", aname, mname);
            check_fd(
                &format!("{}.dr1", tag),
                &r1_v,
                &dr1.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| {
                    let (y, _) = kron_overflow_v2_fwd(
                        &Buf::from_slice(x),
                        &r2,
                        &q1,
                        &q2,
                        &f,
                        &ybase,
                        &araw,
                        &surp,
                        None,
                        None,
                        t_val,
                        merge_tau,
                        alpha_bias,
                        cap,
                        attn_mode,
                        b,
                        t,
                        h,
                    );
                    dot_f32(&y.to_vec(), &dy_v)
                },
            );
            check_fd(
                &format!("{}.dr2", tag),
                &r2_v,
                &dr2.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| {
                    let (y, _) = kron_overflow_v2_fwd(
                        &r1,
                        &Buf::from_slice(x),
                        &q1,
                        &q2,
                        &f,
                        &ybase,
                        &araw,
                        &surp,
                        None,
                        None,
                        t_val,
                        merge_tau,
                        alpha_bias,
                        cap,
                        attn_mode,
                        b,
                        t,
                        h,
                    );
                    dot_f32(&y.to_vec(), &dy_v)
                },
            );
            check_fd(
                &format!("{}.dq1", tag),
                &q1_v,
                &dq1.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| {
                    let (y, _) = kron_overflow_v2_fwd(
                        &r1,
                        &r2,
                        &Buf::from_slice(x),
                        &q2,
                        &f,
                        &ybase,
                        &araw,
                        &surp,
                        None,
                        None,
                        t_val,
                        merge_tau,
                        alpha_bias,
                        cap,
                        attn_mode,
                        b,
                        t,
                        h,
                    );
                    dot_f32(&y.to_vec(), &dy_v)
                },
            );
            check_fd(
                &format!("{}.dq2", tag),
                &q2_v,
                &dq2.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| {
                    let (y, _) = kron_overflow_v2_fwd(
                        &r1,
                        &r2,
                        &q1,
                        &Buf::from_slice(x),
                        &f,
                        &ybase,
                        &araw,
                        &surp,
                        None,
                        None,
                        t_val,
                        merge_tau,
                        alpha_bias,
                        cap,
                        attn_mode,
                        b,
                        t,
                        h,
                    );
                    dot_f32(&y.to_vec(), &dy_v)
                },
            );
            check_fd(
                &format!("{}.df", tag),
                &f_v,
                &df.to_vec(),
                &idxs,
                1e-3,
                1.5e-2,
                |x| {
                    let (y, _) = kron_overflow_v2_fwd(
                        &r1,
                        &r2,
                        &q1,
                        &q2,
                        &Buf::from_slice(x),
                        &ybase,
                        &araw,
                        &surp,
                        None,
                        None,
                        t_val,
                        merge_tau,
                        alpha_bias,
                        cap,
                        attn_mode,
                        b,
                        t,
                        h,
                    );
                    dot_f32(&y.to_vec(), &dy_v)
                },
            );
            check_fd(
                &format!("{}.dalpha", tag),
                &araw_v,
                &dalpha.to_vec(),
                &a_idxs,
                1e-3,
                1.5e-2,
                |x| {
                    let (y, _) = kron_overflow_v2_fwd(
                        &r1,
                        &r2,
                        &q1,
                        &q2,
                        &f,
                        &ybase,
                        &Buf::from_slice(x),
                        &surp,
                        None,
                        None,
                        t_val,
                        merge_tau,
                        alpha_bias,
                        cap,
                        attn_mode,
                        b,
                        t,
                        h,
                    );
                    dot_f32(&y.to_vec(), &dy_v)
                },
            );
        }
    }
}

#[test]
#[cfg(feature = "cuda")]
fn test_qaks_shift_and_swiglu_gradcheck() {
    let _cuda_guard = super::cuda_test_lock();
    let (b, t, h) = (2usize, 8usize, 4usize);
    let n = b * t * h * 16;
    let ngv = b * t * h * 2;
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15u64);
    let k_v = rng.normal_buf(n, 0.8).to_vec();
    let q_v = rng.normal_buf(n, 0.8).to_vec();
    let th_v = vec![-2.0f32, -1.2, 0.1, 0.9];
    let gv_v = rng.normal_buf(ngv, 0.7).to_vec();
    let dy_v = rng.normal_buf(n, 0.5).to_vec();

    let k = Buf::from_slice(&k_v);
    let q = Buf::from_slice(&q_v);
    let th = Buf::from_slice(&th_v);
    let gv = Buf::from_slice(&gv_v);
    let dy = Buf::from_slice(&dy_v);

    let (k_out, inv_norm) = qaks_shift_fwd(&k, &q, &th, b, t, h);
    let mut dq = Buf::zeros(n);
    let mut dth = Buf::zeros(h);
    let dk = qaks_shift_bwd_accum(
        &k, &q, &k_out, &inv_norm, &th, &dy, &mut dq, &mut dth, b, t, h,
    );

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
    check_fd(
        "qaks.dtheta_raw",
        &th_v,
        &dth.to_vec(),
        &h_idxs,
        1e-3,
        1.0e-2,
        |x| {
            let (ko, _) = qaks_shift_fwd(&k, &q, &Buf::from_slice(x), b, t, h);
            dot_f32(&ko.to_vec(), &dy_v)
        },
    );

    let (k_out2, inv_norm2) = qaks_swiglu_fwd(&k, &q, &gv, None, b, t, h);
    let mut dq2 = Buf::zeros(n);
    let (dk2, dgv) = qaks_swiglu_bwd_accum(
        &k, &q, &k_out2, &inv_norm2, &gv, None, &dy, &mut dq2, None, b, t, h,
    );
    let gv_idxs = [0, 1, 8, 9, 14, 15, ngv - 4, ngv - 3, ngv - 2, ngv - 1];
    check_fd(
        "qaks_swiglu.dk",
        &k_v,
        &dk2.to_vec(),
        &idxs,
        1e-3,
        1.0e-2,
        |x| {
            let (ko, _) = qaks_swiglu_fwd(&Buf::from_slice(x), &q, &gv, None, b, t, h);
            dot_f32(&ko.to_vec(), &dy_v)
        },
    );
    check_fd(
        "qaks_swiglu.dq",
        &q_v,
        &dq2.to_vec(),
        &idxs,
        1e-3,
        1.0e-2,
        |x| {
            let (ko, _) = qaks_swiglu_fwd(&k, &Buf::from_slice(x), &gv, None, b, t, h);
            dot_f32(&ko.to_vec(), &dy_v)
        },
    );
    check_fd(
        "qaks_swiglu.dgv",
        &gv_v,
        &dgv.to_vec(),
        &gv_idxs,
        1e-3,
        1.0e-2,
        |x| {
            let (ko, _) = qaks_swiglu_fwd(&k, &q, &Buf::from_slice(x), None, b, t, h);
            dot_f32(&ko.to_vec(), &dy_v)
        },
    );
}

#[test]
fn test_qaks_hd64_gradcheck() {
    let _cuda_guard = super::cuda_test_lock();
    let (b, t, h, hd) = (2usize, 6usize, 3usize, 64usize);
    let mut s = 0xD317A57Fu64;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 1.4
            })
            .collect()
    };
    let mut k_vec = rnd(b * t * h * hd);
    let mut q_vec = rnd(b * t * h * hd);
    for i in 0..(b * t * h) {
        let kn: f32 = k_vec[i * hd..(i + 1) * hd]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(1e-6);
        let qn: f32 = q_vec[i * hd..(i + 1) * hd]
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(1e-6);
        for d in 0..hd {
            k_vec[i * hd + d] /= kn;
            q_vec[i * hd + d] /= qn;
        }
    }
    let dy_vec = rnd(b * t * h * hd);
    let th_vec = vec![-1.2f32, 0.3, -0.4];
    let gv_vec = rnd(b * t * h * 2);

    let k_buf = Buf::from_slice(&k_vec);
    let q_buf = Buf::from_slice(&q_vec);
    let dy_buf = Buf::from_slice(&dy_vec);
    let th_buf = Buf::from_slice(&th_vec);
    let (ko, inv) = qaks_shift_hd64_fwd(&k_buf, &q_buf, &th_buf, b, t, h);
    let mut dq_acc = Buf::zeros(b * t * h * hd);
    let mut dth = Buf::zeros(h);
    let dk_buf = qaks_shift_hd64_bwd_accum(
        &k_buf,
        &q_buf,
        &ko,
        &inv,
        &th_buf,
        &dy_buf,
        &mut dq_acc,
        &mut dth,
        b,
        t,
        h,
    );
    let dk_ana = dk_buf.to_vec();

    let loss_st = |kv: &[f32], qv: &[f32], tv: &[f32]| -> f64 {
        let (y, _) = qaks_shift_hd64_fwd(
            &Buf::from_slice(kv),
            &Buf::from_slice(qv),
            &Buf::from_slice(tv),
            b,
            t,
            h,
        );
        y.to_vec()
            .iter()
            .zip(dy_vec.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum()
    };
    let eps = 2e-3f32;
    let mut dk_err = 0.0f64;
    for &idx in &[0usize, 64, 195, 512, 1025] {
        let mut kp = k_vec.clone();
        kp[idx] += eps;
        let mut km = k_vec.clone();
        km[idx] -= eps;
        let num =
            (loss_st(&kp, &q_vec, &th_vec) - loss_st(&km, &q_vec, &th_vec)) / (2.0 * eps as f64);
        dk_err = dk_err.max((num - dk_ana[idx] as f64).abs());
    }
    assert!(dk_err < 5e-3, "Static QAKS hd64 gradcheck failed");

    let gv_buf = Buf::from_slice(&gv_vec);
    let (ko2, inv2) = qaks_swiglu_hd64_fwd(&k_buf, &q_buf, &gv_buf, b, t, h);
    let mut dq2_acc = Buf::zeros(b * t * h * hd);
    let (dk2_buf, _) = qaks_swiglu_hd64_bwd_accum(
        &k_buf,
        &q_buf,
        &ko2,
        &inv2,
        &gv_buf,
        &dy_buf,
        &mut dq2_acc,
        b,
        t,
        h,
    );
    let dk2_ana = dk2_buf.to_vec();
    let loss_dyn = |kv: &[f32], qv: &[f32], gvv: &[f32]| -> f64 {
        let (y, _) = qaks_swiglu_hd64_fwd(
            &Buf::from_slice(kv),
            &Buf::from_slice(qv),
            &Buf::from_slice(gvv),
            b,
            t,
            h,
        );
        y.to_vec()
            .iter()
            .zip(dy_vec.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum()
    };
    let mut dk2_err = 0.0f64;
    for &idx in &[0usize, 64, 200, 600, 1100] {
        let mut kp = k_vec.clone();
        kp[idx] += eps;
        let mut km = k_vec.clone();
        km[idx] -= eps;
        let num =
            (loss_dyn(&kp, &q_vec, &gv_vec) - loss_dyn(&km, &q_vec, &gv_vec)) / (2.0 * eps as f64);
        dk2_err = dk2_err.max((num - dk2_ana[idx] as f64).abs());
    }
    assert!(dk2_err < 5e-3, "Dyn-SwiGLU QAKS hd64 gradcheck failed");
}
