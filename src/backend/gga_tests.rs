use super::*;
use crate::model::Rng;

#[test]
fn test_gga_orthogonality_and_identity_init() {
    let batch = 2usize;
    let seq_len = 256usize;
    let dim = 64usize;
    let g = dim / 8;
    let mut rng = Rng::new(42);

    let q = rng.normal_buf(batch * seq_len * dim, 1.0);
    let k = rng.normal_buf(batch * seq_len * dim, 1.0);
    let v = rng.normal_buf(batch * seq_len * dim, 1.0);

    // 1. Identity init (u_raw = 0 => G_t = I_8, U_t = I_8)
    let u_zero = Buf::zeros(batch * seq_len * g * 16);
    let (qt, kt, vt, u_all) = gga_fwd(&q, &k, &v, &u_zero, batch, seq_len, dim);
    let max_id_err = q.to_vec().iter().zip(qt.to_vec().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_id_err < 1e-6, "Identity init failed: max_err={:.3e}", max_id_err);
    let _ = (kt, vt, u_all);

    // 2. Random u_raw over T=256: verify U_t^T U_t == I_8
    let u_rand = rng.normal_buf(batch * seq_len * g * 16, 0.7);
    let (_, _, _, u_all_r) = gga_fwd(&q, &k, &v, &u_rand, batch, seq_len, dim);
    let u_host = u_all_r.to_vec();
    let mut max_orth_err = 0.0f32;
    for b in 0..batch {
        for t in [0, 1, 63, 127, 255] {
            for blk in 0..g {
                let base = ((b * seq_len + t) * g + blk) * 64;
                for i in 0..8 {
                    for j in 0..8 {
                        let mut dot = 0.0f32;
                        for r in 0..8 {
                            dot += u_host[base + r * 8 + i] * u_host[base + r * 8 + j];
                        }
                        let target = if i == j { 1.0f32 } else { 0.0f32 };
                        max_orth_err = max_orth_err.max((dot - target).abs());
                    }
                }
            }
        }
    }
    assert!(max_orth_err < 1e-4, "SO(8) orthogonality drift too large: {:.3e}", max_orth_err);
}

#[test]
fn test_gga_finite_difference_gradients() {
    let batch = 2usize;
    let seq_len = 8usize;
    let dim = 16usize;
    let g = dim / 8;
    let mut rng = Rng::new(12345);

    let q_v = rng.normal_buf(batch * seq_len * dim, 0.5).to_vec();
    let k_v = rng.normal_buf(batch * seq_len * dim, 0.5).to_vec();
    let v_v = rng.normal_buf(batch * seq_len * dim, 0.5).to_vec();
    let u_v = rng.normal_buf(batch * seq_len * g * 16, 0.4).to_vec();

    let w_qt = rng.normal_buf(batch * seq_len * dim, 0.5).to_vec();
    let w_kt = rng.normal_buf(batch * seq_len * dim, 0.5).to_vec();
    let w_vt = rng.normal_buf(batch * seq_len * dim, 0.5).to_vec();
    let w_o  = rng.normal_buf(batch * seq_len * dim, 0.5).to_vec();
    let ot_v = rng.normal_buf(batch * seq_len * dim, 0.5).to_vec();

    let eval_loss = |qv: &[f32], kv: &[f32], vv: &[f32], uv: &[f32]| -> f64 {
        let q = Buf::from_slice(qv);
        let k = Buf::from_slice(kv);
        let v = Buf::from_slice(vv);
        let u = Buf::from_slice(uv);
        let ot = Buf::from_slice(&ot_v);
        let (qt, kt, vt, u_all) = gga_fwd(&q, &k, &v, &u, batch, seq_len, dim);
        let o = gga_push_fwd(&u_all, &ot, batch, seq_len, dim);
        let mut loss = 0.0f64;
        for (a, b) in qt.to_vec().iter().zip(w_qt.iter()) { loss += (*a as f64) * (*b as f64); }
        for (a, b) in kt.to_vec().iter().zip(w_kt.iter()) { loss += (*a as f64) * (*b as f64); }
        for (a, b) in vt.to_vec().iter().zip(w_vt.iter()) { loss += (*a as f64) * (*b as f64); }
        for (a, b) in o.to_vec().iter().zip(w_o.iter())   { loss += (*a as f64) * (*b as f64); }
        loss
    };

    let q = Buf::from_slice(&q_v);
    let k = Buf::from_slice(&k_v);
    let v = Buf::from_slice(&v_v);
    let u = Buf::from_slice(&u_v);
    let ot = Buf::from_slice(&ot_v);
    let (_, _, _, u_all) = gga_fwd(&q, &k, &v, &u, batch, seq_len, dim);

    let d_o = Buf::from_slice(&w_o);
    let d_qt = Buf::from_slice(&w_qt);
    let d_kt = Buf::from_slice(&w_kt);
    let d_vt = Buf::from_slice(&w_vt);

    let d_ot = gga_push_bwd(&u_all, &d_o, batch, seq_len, dim);
    let (dq, dk, dv, du) = gga_bwd(&q, &k, &v, &ot, &u, &u_all, &d_o, &d_qt, &d_kt, &d_vt, batch, seq_len, dim);

    let eps = 2e-3f32;
    let du_host = du.to_vec();
    let mut max_rel_u = 0.0f64;
    let mut max_abs_u = 0.0f64;
    for idx in (0..u_v.len()).step_by(7) {
        let mut up = u_v.clone(); up[idx] += eps;
        let mut um = u_v.clone(); um[idx] -= eps;
        let num = (eval_loss(&q_v, &k_v, &v_v, &up) - eval_loss(&q_v, &k_v, &v_v, &um)) / (2.0 * eps as f64);
        let ana = du_host[idx] as f64;
        let abs_d = (num - ana).abs();
        let rel = abs_d / (num.abs().max(ana.abs()).max(1e-2));
        if rel > max_rel_u {
            max_rel_u = rel;
        }
        max_abs_u = max_abs_u.max(abs_d);
    }
    println!("[GGA gradcheck] du_raw: max_rel={:.3e}, max_abs={:.3e}", max_rel_u, max_abs_u);
    assert!(max_rel_u < 5e-3, "du_raw finite-diff mismatch: max_rel={:.3e}, max_abs={:.3e}", max_rel_u, max_abs_u);

    let dq_host = dq.to_vec();
    let mut max_rel_q = 0.0f64;
    for idx in (0..q_v.len()).step_by(11) {
        let mut qp = q_v.clone(); qp[idx] += eps;
        let mut qm = q_v.clone(); qm[idx] -= eps;
        let num = (eval_loss(&qp, &k_v, &v_v, &u_v) - eval_loss(&qm, &k_v, &v_v, &u_v)) / (2.0 * eps as f64);
        let ana = dq_host[idx] as f64;
        let rel = (num - ana).abs() / (num.abs().max(ana.abs()).max(1e-2));
        max_rel_q = max_rel_q.max(rel);
    }
    println!("[GGA gradcheck] dq: max_rel={:.3e}", max_rel_q);
    assert!(max_rel_q < 5e-3, "dq finite-diff mismatch: max_rel={:.3e}", max_rel_q);
    let _ = (dk, dv, d_ot);
}
