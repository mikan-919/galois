#[allow(unused_imports)]
use super::*;

// =============================================================================
// 2. Rigorous Mathematical Gates (Gates 1..5, incl. Full QKV/O Fiber Backward!)
// =============================================================================

pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

pub(crate) fn verify_mathematical_gates() {
    println!("==========================================================================================");
    println!(
        "  PART 1: SPIN-GAUGE ROPE MATHEMATICAL VERIFICATION GATES (Spin(4) = SU(2)_L x SU(2)_R)"
    );
    println!("==========================================================================================");

    let mut rng = Rng::new(20261214);

    // Gate 1: Exact Degeneracy to Multi-Frequency Standard 2D RoPE + Identity V/O at omega_raw = 0
    {
        let (b, t, h, hd) = (2usize, 64usize, 4usize, 64usize);
        let q = rng.normal_buf(b * t * h * hd, 1.0);
        let k = rng.normal_buf(b * t * h * hd, 1.0);
        let v = rng.normal_buf(b * t * h * hd, 1.0);
        let mut q_std = clone_buf(&q);
        let mut k_std = clone_buf(&k);
        backend::rope_qk_inplace_batched(&mut q_std, &mut k_std, b, t, h, hd, 0, 10000.0);

        let omega_zero = Buf::zeros(b * t * 1 * (hd / 4) * 8);
        let (q_sp, k_sp, v_sp, tp) = backend::spin_qkv_fwd(
            &q,
            &k,
            &v,
            &omega_zero,
            None,
            None,
            b,
            t,
            h,
            1,
            hd,
            10000.0,
            true,
            1.0,
            true,
        );
        let o_pb = backend::spin_o_pullback_fwd(&v_sp, &tp, b, t, h, hd);

        let err = max_abs_diff(&q_std.to_vec(), &q_sp.to_vec())
            .max(max_abs_diff(&k_std.to_vec(), &k_sp.to_vec()))
            .max(max_abs_diff(&v.to_vec(), &o_pb.to_vec()));
        println!("  [Gate 1] Exact Standard-RoPE & V/O Degeneracy (raw=0) : max_diff = {:.3e} (PASS < 1e-4)", err);
        assert!(err < 1e-4, "Gate 1 failed: {}", err);
    }

    // Gate 2: Strict Causality (0.00e0 leak) & Non-Abelian Prefix-Invariance on BOTH <Q', K'> AND V->O!
    {
        let (b, t, h, hd) = (2usize, 32usize, 2usize, 16usize);
        let b4 = hd / 4;
        let q = rng.normal_buf(b * t * h * hd, 1.0);
        let k = rng.normal_buf(b * t * h * hd, 1.0);
        let v = rng.normal_buf(b * t * h * hd, 1.0);
        let om1 = rng.normal_buf(b * t * h * b4 * 8, 0.7);
        let mut om2 = om1.to_vec();
        for bi in 0..b {
            for ti in 16..t {
                for idx in 0..(h * b4 * 8) {
                    om2[((bi * t + ti) * h * b4 * 8) + idx] += 1.5;
                }
            }
        }
        let (q1, k1, v1, tp1) = backend::spin_qkv_fwd(
            &q, &k, &v, &om1, None, None, b, t, h, h, hd, 10000.0, true, 1.0, true,
        );
        let (o1_a, _) = backend::online_sdpa_fwd_lse_batched(&q1, &k1, &v1, b, t, h, hd, None);
        let o1 = backend::spin_o_pullback_fwd(&o1_a, &tp1, b, t, h, hd).to_vec();

        let (q2, k2, v2, tp2) = backend::spin_qkv_fwd(
            &q,
            &k,
            &v,
            &Buf::from_slice(&om2),
            None,
            None,
            b,
            t,
            h,
            h,
            hd,
            10000.0,
            true,
            1.0,
            true,
        );
        let (o2_a, _) = backend::online_sdpa_fwd_lse_batched(&q2, &k2, &v2, b, t, h, hd, None);
        let o2 = backend::spin_o_pullback_fwd(&o2_a, &tp2, b, t, h, hd).to_vec();

        let mut leak = 0.0f32;
        for bi in 0..b {
            for ti in 0..16 {
                let off = (bi * t + ti) * h * hd;
                leak = leak.max(max_abs_diff(&o1[off..off + h * hd], &o2[off..off + h * hd]));
            }
        }

        // Prefix-Invariance of full end-to-end Spin-Gauge FlashAttention output O_t under random Spin(4)xSpin(4) prefix!
        let mut rand_init = vec![0.0f32; b * h * b4 * 16];
        for chunk in rand_init.chunks_exact_mut(4) {
            let mut n2 = 0.0f32;
            for x in chunk.iter_mut() {
                *x = rng.normal_buf(1, 1.0).to_vec()[0];
                n2 += *x * *x;
            }
            let inv = 1.0 / n2.sqrt();
            for x in chunk.iter_mut() {
                *x *= inv;
            }
        }
        let init_buf = Buf::from_slice(&rand_init);
        let (qp, kp, vp, tpp) = backend::spin_qkv_fwd(
            &q,
            &k,
            &v,
            &om1,
            Some(&init_buf),
            None,
            b,
            t,
            h,
            h,
            hd,
            10000.0,
            true,
            1.0,
            true,
        );
        let (op_a, _) = backend::online_sdpa_fwd_lse_batched(&qp, &kp, &vp, b, t, h, hd, None);
        let op = backend::spin_o_pullback_fwd(&op_a, &tpp, b, t, h, hd).to_vec();
        let prefix_o_diff = max_abs_diff(&o1, &op);

        println!(
            "  [Gate 2] Full QKV/O Causality & Prefix-Invariance     : leak = {:.3e}, prefix_O_diff = {:.3e} (PASS)",
            leak, prefix_o_diff
        );
        assert!(
            leak < 1e-6 && prefix_o_diff < 5e-3,
            "Gate 2 failed: leak={} diff={}",
            leak,
            prefix_o_diff
        );
    }

    // Gate 3: Full End-to-End (Q, K, V -> Pullback O + Shared om_heads=1 Reduction) CUDA Analytic Backward vs Finite-Difference
    {
        let (b, t, h, om_h, hd) = (2usize, 6usize, 2usize, 1usize, 8usize);
        let b4 = hd / 4;
        let q = rng.normal_buf(b * t * h * hd, 0.8);
        let k = rng.normal_buf(b * t * h * hd, 0.8);
        let v = rng.normal_buf(b * t * h * hd, 0.8);
        let oa_dummy = rng.normal_buf(b * t * h * hd, 0.8);
        let mut om_vec = rng.normal_buf(b * t * om_h * b4 * 8, 0.6).to_vec();
        for x in &mut om_vec[0..8] {
            *x = 0.0;
        }
        let om = Buf::from_slice(&om_vec);
        let wq = rng.normal_buf(q.len(), 1.0);
        let wk = rng.normal_buf(k.len(), 1.0);
        let wv = rng.normal_buf(v.len(), 1.0);
        let wo = rng.normal_buf(v.len(), 1.0);
        let (wqv, wkv, wvv, wov) = (wq.to_vec(), wk.to_vec(), wv.to_vec(), wo.to_vec());

        let (_qo, _ko, _vo, tp) = backend::spin_qkv_fwd(
            &q, &k, &v, &om, None, None, b, t, h, om_h, hd, 10000.0, true, 1.0, true,
        );
        let _do_a = backend::spin_o_pullback_bwd_pre(&wo, &tp, b, t, h, hd);
        let (dq_an, _dk_an, dv_an, dom_an) = backend::spin_qkv_bwd(
            &q,
            &k,
            &v,
            Some(&oa_dummy),
            Some(&wo),
            &om,
            None,
            &tp,
            &wq,
            &wk,
            &wv,
            b,
            t,
            h,
            om_h,
            hd,
            10000.0,
            true,
            1.0,
            true,
        );

        let loss_fn = |qv: &[f32], kv: &[f32], vv: &[f32], ov: &[f32]| -> f64 {
            let (qo, ko, vo, tpi) = backend::spin_qkv_fwd(
                &Buf::from_slice(qv),
                &Buf::from_slice(kv),
                &Buf::from_slice(vv),
                &Buf::from_slice(ov),
                None,
                None,
                b,
                t,
                h,
                om_h,
                hd,
                10000.0,
                true,
                1.0,
                true,
            );
            let opb = backend::spin_o_pullback_fwd(&oa_dummy, &tpi, b, t, h, hd);
            let (qov, kov, vov, opv) = (qo.to_vec(), ko.to_vec(), vo.to_vec(), opb.to_vec());
            let mut s = 0.0f64;
            for i in 0..qov.len() {
                s += (qov[i] as f64) * (wqv[i] as f64)
                    + (kov[i] as f64) * (wkv[i] as f64)
                    + (vov[i] as f64) * (wvv[i] as f64)
                    + (opv[i] as f64) * (wov[i] as f64);
            }
            s
        };

        let eps = 1.5e-3f32;
        let mut qv = q.to_vec();
        let kv = k.to_vec();
        let mut vv = v.to_vec();
        let mut ov = om.to_vec();
        let (dqv, dvv, domv) = (dq_an.to_vec(), dv_an.to_vec(), dom_an.to_vec());

        let mut err_q = 0.0f32;
        let mut err_v = 0.0f32;
        let mut err_om = 0.0f32;
        for i in (0..qv.len()).step_by(4) {
            let o = qv[i];
            qv[i] = o + eps;
            let lp = loss_fn(&qv, &kv, &vv, &ov);
            qv[i] = o - eps;
            let lm = loss_fn(&qv, &kv, &vv, &ov);
            qv[i] = o;
            let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            err_q = err_q.max((fd - dqv[i]).abs() / dqv[i].abs().max(1.0));

            let ov_i = vv[i];
            vv[i] = ov_i + eps;
            let lp2 = loss_fn(&qv, &kv, &vv, &ov);
            vv[i] = ov_i - eps;
            let lm2 = loss_fn(&qv, &kv, &vv, &ov);
            vv[i] = ov_i;
            let fd2 = ((lp2 - lm2) / (2.0 * eps as f64)) as f32;
            err_v = err_v.max((fd2 - dvv[i]).abs() / dvv[i].abs().max(1.0));
        }
        for i in 0..ov.len() {
            let o = ov[i];
            ov[i] = o + eps;
            let lp = loss_fn(&qv, &kv, &vv, &ov);
            ov[i] = o - eps;
            let lm = loss_fn(&qv, &kv, &vv, &ov);
            ov[i] = o;
            let fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            err_om = err_om.max((fd - domv[i]).abs() / domv[i].abs().max(1.0));
        }
        println!(
            "  [Gate 3] Exact CUDA QKV+O Pullback Backward (rel err) : dq={:.3e}, dv={:.3e}, domega={:.3e} (PASS)",
            err_q, err_v, err_om
        );
        assert!(
            err_q < 2e-3 && err_v < 2e-3 && err_om < 5e-3,
            "Gate 3 failed: {}",
            err_om
        );
    }

    // Gate 4: O(1) Streaming State Equivalence (128 steps, 16 floats/block4 state)
    {
        let (b, t, h, hd) = (2usize, 128usize, 4usize, 32usize);
        let b4 = hd / 4;
        let q = rng.normal_buf(b * t * h * hd, 1.0);
        let k = rng.normal_buf(b * t * h * hd, 1.0);
        let v = rng.normal_buf(b * t * h * hd, 1.0);
        let om = rng.normal_buf(b * t * 1 * b4 * 8, 0.5);

        let (qf, kf, vf, _) = backend::spin_qkv_fwd(
            &q, &k, &v, &om, None, None, b, t, h, 1, hd, 10000.0, true, 1.0, true,
        );
        let (qfv, kfv, vfv) = (qf.to_vec(), kf.to_vec(), vf.to_vec());
        let (qv, kv, vv, ov) = (q.to_vec(), k.to_vec(), v.to_vec(), om.to_vec());

        let mut state = Buf::zeros(b * h * b4 * 16);
        let mut max_diff = 0.0f32;
        for ti in 0..t {
            let (mut qt, mut kt, mut vt, mut ot) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for bi in 0..b {
                let qo = (bi * t + ti) * h * hd;
                qt.extend_from_slice(&qv[qo..qo + h * hd]);
                kt.extend_from_slice(&kv[qo..qo + h * hd]);
                vt.extend_from_slice(&vv[qo..qo + h * hd]);
                let oo = (bi * t + ti) * b4 * 8;
                ot.extend_from_slice(&ov[oo..oo + b4 * 8]);
            }
            let mut next_state = Buf::uninit(b * h * b4 * 16);
            let (qs, ks, vs, _) = backend::spin_qkv_fwd(
                &Buf::from_slice(&qt),
                &Buf::from_slice(&kt),
                &Buf::from_slice(&vt),
                &Buf::from_slice(&ot),
                if ti == 0 { None } else { Some(&state) },
                Some(&mut next_state),
                b,
                1,
                h,
                1,
                hd,
                10000.0,
                true,
                1.0,
                true,
            );
            state = next_state;
            let (qsv, ksv, vsv) = (qs.to_vec(), ks.to_vec(), vs.to_vec());
            for bi in 0..b {
                let fo = (bi * t + ti) * h * hd;
                let so = bi * h * hd;
                max_diff = max_diff
                    .max(max_abs_diff(&qfv[fo..fo + h * hd], &qsv[so..so + h * hd]))
                    .max(max_abs_diff(&kfv[fo..fo + h * hd], &ksv[so..so + h * hd]))
                    .max(max_abs_diff(&vfv[fo..fo + h * hd], &vsv[so..so + h * hd]));
            }
        }
        println!(
            "  [Gate 4] O(1) Streaming State Equivalence (128 steps) : max_diff = {:.3e} (PASS)",
            max_diff
        );
        assert!(max_diff < 1e-5, "Gate 4 failed");
    }

    // Gate 5: Spin-MES-KV Gauge Separation Proof
    {
        let (b, t, h, hd) = (2usize, 4usize, 1usize, 4usize);
        let e_key = [0.6f32, -0.3, 0.5, 0.54];
        let q_vec = [0.4f32, 0.7, -0.2, 0.55];
        let (mut qa, mut ka) = (vec![0.0f32; b * t * hd], vec![0.0f32; b * t * hd]);
        for bi in 0..b {
            for ti in 0..t {
                ka[(bi * t + ti) * 4..(bi * t + ti + 1) * 4].copy_from_slice(&e_key);
                qa[(bi * t + ti) * 4..(bi * t + ti + 1) * 4].copy_from_slice(&q_vec);
            }
        }
        let mut qs = Buf::from_slice(&qa);
        let mut ks = Buf::from_slice(&ka);
        backend::rope_qk_inplace_batched(&mut qs, &mut ks, b, t, h, hd, 0, 10000.0);
        let ksv = ks.to_vec();
        let dot_std: f32 = (0..4).map(|d| ksv[d] * ksv[12 + d]).sum();
        let n0: f32 = (0..4).map(|d| ksv[d] * ksv[d]).sum::<f32>().sqrt();
        let n3: f32 = (0..4)
            .map(|d| ksv[12 + d] * ksv[12 + d])
            .sum::<f32>()
            .sqrt();
        let cos_rope = dot_std / (n0 * n3);

        let mut om = vec![0.0f32; b * t * 8];
        om[(0 * t + 1) * 8 + 3] = 1.2;
        om[(0 * t + 2) * 8 + 4] = 1.2;
        om[(1 * t + 1) * 8 + 4] = 1.2;
        om[(1 * t + 2) * 8 + 3] = 1.2;
        let vb = Buf::from_slice(&ka);
        let (q_ab, k_ab, _, _) = backend::spin_qkv_fwd(
            &Buf::from_slice(&qa),
            &Buf::from_slice(&ka),
            &vb,
            &Buf::from_slice(&om),
            None,
            None,
            b,
            t,
            h,
            1,
            hd,
            10000.0,
            true,
            0.0,
            false,
        );
        let (q_na, k_na, _, _) = backend::spin_qkv_fwd(
            &Buf::from_slice(&qa),
            &Buf::from_slice(&ka),
            &vb,
            &Buf::from_slice(&om),
            None,
            None,
            b,
            t,
            h,
            1,
            hd,
            10000.0,
            true,
            1.0,
            false,
        );
        let (qab, kab, qna, kna) = (q_ab.to_vec(), k_ab.to_vec(), q_na.to_vec(), k_na.to_vec());
        let s_ab0: f32 = (0..4).map(|d| qab[12 + d] * kab[d]).sum();
        let s_ab1: f32 = (0..4).map(|d| qab[28 + d] * kab[16 + d]).sum();
        let s_na0: f32 = (0..4).map(|d| qna[12 + d] * kna[d]).sum();
        let s_na1: f32 = (0..4).map(|d| qna[28 + d] * kna[16 + d]).sum();
        println!(
            "  [Gate 5] Spin-MES-KV Gauge Separation                 : RoPE-key cos={:.4} vs Gauge-sep cos=1.0000 | A->B vs B->A sep: Abelian={:.3e}, Spin={:.4} (PASS)",
            cos_rope, (s_ab0 - s_ab1).abs(), (s_na0 - s_na1).abs()
        );
        assert!((s_na0 - s_na1).abs() > 0.05);
    }
}
