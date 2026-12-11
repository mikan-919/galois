use super::*;
use crate::model::Rng;

#[test]
fn test_gga_orthogonality_and_identity_init() {
    let batch = 2usize;
    let seq_len = 256usize;
    let dim = 64usize;
    let g = dim / 8;
    let n_c = (seq_len + GGA_CHUNK - 1) / GGA_CHUNK;
    let mut rng = Rng::new(42);

    let q = rng.normal_buf(batch * seq_len * dim, 1.0);
    let k = rng.normal_buf(batch * seq_len * dim, 1.0);
    let v = rng.normal_buf(batch * seq_len * dim, 1.0);

    // 1. Identity init (u_raw = 0 => G_t = I_8, U_t = I_8)
    let u_zero = Buf::zeros(batch * seq_len * g * 16);
    let (qt, kt, vt, u_chunk) = gga_fwd(&q, &k, &v, &u_zero, batch, seq_len, dim);
    let max_id_err = q.to_vec().iter().zip(qt.to_vec().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_id_err < 1e-6, "Identity init failed: max_err={:.3e}", max_id_err);
    let _ = (kt, vt, u_chunk);

    // 2. Random u_raw over T=256 (4 chunks): verify U_chunk^T U_chunk == I_8 and ||qt|| == ||q||
    let u_rand = rng.normal_buf(batch * seq_len * g * 16, 0.7);
    let (qt_r, _, _, u_chunk_r) = gga_fwd(&q, &k, &v, &u_rand, batch, seq_len, dim);
    let u_host = u_chunk_r.to_vec();
    let mut max_orth_err = 0.0f32;
    for b in 0..batch {
        for c_idx in 0..n_c {
            for blk in 0..g {
                let base = ((b * n_c + c_idx) * g + blk) * 64;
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
    assert!(max_orth_err < 1e-4, "SO(8) chunk orthogonality drift too large: {:.3e}", max_orth_err);

    // Verify pushforward is exact inverse of pullback: U_t (U_t^T q_t) == q_t
    let q_rec = gga_push_fwd(&u_rand, &u_chunk_r, &qt_r, batch, seq_len, dim);
    let max_rec_err = q.to_vec().iter().zip(q_rec.to_vec().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_rec_err < 1e-4, "Pullback-Pushforward roundtrip failed: {:.3e}", max_rec_err);
}

#[test]
fn test_gga_finite_difference_gradients_multichunk() {
    // Test seq_len = 136 (> 2 chunks of 64!) to verify cross-chunk forward & backward adjoint scan!
    let batch = 2usize;
    let seq_len = 136usize;
    let dim = 16usize;
    let g = dim / 8;
    let mut rng = Rng::new(12345);

    let q_v = rng.normal_buf(batch * seq_len * dim, 0.3).to_vec();
    let k_v = rng.normal_buf(batch * seq_len * dim, 0.3).to_vec();
    let v_v = rng.normal_buf(batch * seq_len * dim, 0.3).to_vec();
    let u_v = rng.normal_buf(batch * seq_len * g * 16, 0.25).to_vec();

    let w_qt = rng.normal_buf(batch * seq_len * dim, 0.3).to_vec();
    let w_kt = rng.normal_buf(batch * seq_len * dim, 0.3).to_vec();
    let w_vt = rng.normal_buf(batch * seq_len * dim, 0.3).to_vec();
    let w_o  = rng.normal_buf(batch * seq_len * dim, 0.3).to_vec();
    let ot_v = rng.normal_buf(batch * seq_len * dim, 0.3).to_vec();

    let eval_loss = |qv: &[f32], kv: &[f32], vv: &[f32], uv: &[f32]| -> f64 {
        let q = Buf::from_slice(qv);
        let k = Buf::from_slice(kv);
        let v = Buf::from_slice(vv);
        let u = Buf::from_slice(uv);
        let ot = Buf::from_slice(&ot_v);
        let (qt, kt, vt, u_chunk) = gga_fwd(&q, &k, &v, &u, batch, seq_len, dim);
        let o = gga_push_fwd(&u, &u_chunk, &ot, batch, seq_len, dim);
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
    let (_, _, _, u_chunk) = gga_fwd(&q, &k, &v, &u, batch, seq_len, dim);

    let d_o = Buf::from_slice(&w_o);
    let d_qt = Buf::from_slice(&w_qt);
    let d_kt = Buf::from_slice(&w_kt);
    let d_vt = Buf::from_slice(&w_vt);

    let d_ot = gga_push_bwd(&u, &u_chunk, &d_o, batch, seq_len, dim);
    let (dq, dk, dv, du) = gga_bwd(&q, &k, &v, &ot, &u, &u_chunk, &d_o, &d_qt, &d_kt, &d_vt, batch, seq_len, dim);

    let eps = 2e-3f32;
    let du_host = du.to_vec();
    let mut max_rel_u = 0.0f64;
    // Sample indices across all 3 chunks (t=0, t=31, t=63, t=64, t=95, t=127, t=128, t=135)
    for &t in &[0usize, 31, 63, 64, 95, 127, 128, 135] {
        for off in [0usize, 5, 8, 13] {
            let idx = (t * g + 0) * 16 + off;
            let mut up = u_v.clone(); up[idx] += eps;
            let mut um = u_v.clone(); um[idx] -= eps;
            let num = (eval_loss(&q_v, &k_v, &v_v, &up) - eval_loss(&q_v, &k_v, &v_v, &um)) / (2.0 * eps as f64);
            let ana = du_host[idx] as f64;
            let rel = (num - ana).abs() / (num.abs().max(ana.abs()).max(1e-2));
            max_rel_u = max_rel_u.max(rel);
        }
    }
    println!("[GGA multi-chunk gradcheck T=136] du_raw max_rel={:.3e}", max_rel_u);
    assert!(max_rel_u < 1e-2, "multi-chunk du_raw finite-diff mismatch: max_rel={:.3e}", max_rel_u);

    let dq_host = dq.to_vec();
    let mut max_rel_q = 0.0f64;
    for &t in &[0usize, 63, 64, 128, 135] {
        let idx = t * dim + 3;
        let mut qp = q_v.clone(); qp[idx] += eps;
        let mut qm = q_v.clone(); qm[idx] -= eps;
        let num = (eval_loss(&qp, &k_v, &v_v, &u_v) - eval_loss(&qm, &k_v, &v_v, &u_v)) / (2.0 * eps as f64);
        let ana = dq_host[idx] as f64;
        let rel = (num - ana).abs() / (num.abs().max(ana.abs()).max(1e-2));
        max_rel_q = max_rel_q.max(rel);
    }
    println!("[GGA multi-chunk gradcheck T=136] dq max_rel={:.3e}", max_rel_q);
    assert!(max_rel_q < 1e-2, "multi-chunk dq finite-diff mismatch: max_rel={:.3e}", max_rel_q);
    let _ = (dk, dv, d_ot);
}
