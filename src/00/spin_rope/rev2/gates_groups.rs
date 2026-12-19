#[allow(unused_imports)]
use super::*;

// =============================================================================
// Gate 6: Automated Gradchecks for Coupled-Clock Spin, ALiBi & PaTH Attention
// =============================================================================

pub fn verify_rev2_gates() {
    println!("==========================================================================================");
    println!(
        "  REV2 GATES (6a-6d): COUPLED-CLOCK IDENTITY, COUPLED ADJOINT, ALIBI & PATH GRADCHECKS"
    );
    println!("==========================================================================================");
    let mut rng = Rng::new(20261215);

    // Gate 6a: Coupled-clock (clock_mode=2) strict identity Delta-tau -> 0 => delta_q -> 1 even for huge omega!
    {
        let (b, t, h, hd) = (1usize, 8usize, 2usize, 16usize);
        let b4 = hd / 4;
        let q = rng.normal_buf(b * t * h * hd, 1.0);
        let k = rng.normal_buf(b * t * h * hd, 1.0);
        let v = rng.normal_buf(b * t * h * hd, 1.0);
        let mut om = vec![0.0f32; b * t * b4 * 8];
        for ti in 0..t {
            for blk in 0..b4 {
                let off = (ti * b4 + blk) * 8;
                om[off] = -25.0; // tau0 -> 0
                om[off + 1] = -25.0; // tau1 -> 0
                om[off + 2] = 2.7; // huge non-zero transverse omega!
                om[off + 3] = -3.1;
                om[off + 4] = 1.9;
                om[off + 5] = -2.4;
                om[off + 6] = 2.2;
                om[off + 7] = -1.8;
            }
        }
        let (qo, _ko, vo, tp) = backend::spin_qkv_fwd_ex(
            &q,
            &k,
            &v,
            &Buf::from_slice(&om),
            None,
            None,
            b,
            t,
            h,
            1,
            hd,
            10000.0,
            2,
            1.0,
            true,
        );
        // Since t=0..7 all have delta_q = 1, q_out[t] must equal q_out[0] rotated only by q_init, and v_out == v_in!
        let v_diff = max_abs_diff(&v.to_vec(), &vo.to_vec());
        let vo_pull = backend::spin_o_pullback_fwd(&vo, &tp, b, t, h, hd);
        let vp_diff = max_abs_diff(&v.to_vec(), &vo_pull.to_vec());
        // Also check step-to-step constancy of q frame between t=0 and t=7 when q_in is constant
        let q0 = rng.normal_buf(h * hd, 1.0).to_vec();
        let mut q_rep = Vec::with_capacity(t * h * hd);
        for _ in 0..t {
            q_rep.extend_from_slice(&q0);
        }
        let (qro, _, _, _) = backend::spin_qkv_fwd_ex(
            &Buf::from_slice(&q_rep),
            &k,
            &v,
            &Buf::from_slice(&om),
            None,
            None,
            b,
            t,
            h,
            1,
            hd,
            10000.0,
            2,
            1.0,
            true,
        );
        let qrv = qro.to_vec();
        let q_drift = max_abs_diff(&qrv[0..h * hd], &qrv[(t - 1) * h * hd..t * h * hd]);
        let _ = qo;
        println!(
            "  [Gate 6a] Coupled dtau->0 => delta_q->1 (||omega||>>1) : Q-drift={:.2e}, V-diff={:.2e}, Pull-diff={:.2e} (PASS)",
            q_drift, v_diff, vp_diff
        );
        assert!(q_drift < 1e-6 && v_diff < 1e-6 && vp_diff < 1e-6);
    }

    // Gate 6b: Coupled-clock analytical CUDA backward vs central finite differences
    {
        let (b, t, h, hd) = (1usize, 5usize, 2usize, 8usize);
        let b4 = hd / 4;
        let qv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let kv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let vv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let omv = rng.normal_buf(b * t * b4 * 8, 0.6).to_vec();
        let dov = rng.normal_buf(b * t * h * hd, 0.7).to_vec();

        let loss_fn = |om_s: &[f32]| -> f64 {
            let (qr, kr, vr, tp) = backend::spin_qkv_fwd_ex(
                &Buf::from_slice(&qv),
                &Buf::from_slice(&kv),
                &Buf::from_slice(&vv),
                &Buf::from_slice(om_s),
                None,
                None,
                b,
                t,
                h,
                1,
                hd,
                1000.0,
                2,
                1.0,
                true,
            );
            let (oa, _) = backend::online_sdpa_fwd_lse_batched(&qr, &kr, &vr, b, t, h, hd, None);
            let op = backend::spin_o_pullback_fwd(&oa, &tp, b, t, h, hd).to_vec();
            op.iter()
                .zip(dov.iter())
                .map(|(&a, &c)| (a as f64) * (c as f64))
                .sum()
        };

        let (qr, kr, vr, tp) = backend::spin_qkv_fwd_ex(
            &Buf::from_slice(&qv),
            &Buf::from_slice(&kv),
            &Buf::from_slice(&vv),
            &Buf::from_slice(&omv),
            None,
            None,
            b,
            t,
            h,
            1,
            hd,
            1000.0,
            2,
            1.0,
            true,
        );
        let (oa, lse) = backend::online_sdpa_fwd_lse_batched(&qr, &kr, &vr, b, t, h, hd, None);
        let do_buf = Buf::from_slice(&dov);
        let do_attn = backend::spin_o_pullback_bwd_pre(&do_buf, &tp, b, t, h, hd);
        let (dqr, dkr, dvr) = backend::online_sdpa_backward_batched(
            &qr, &kr, &vr, &oa, &do_attn, &lse, b, t, h, hd, None,
        );
        let (_, _, _, dom) = backend::spin_qkv_bwd_ex(
            &Buf::from_slice(&qv),
            &Buf::from_slice(&kv),
            &Buf::from_slice(&vv),
            Some(&oa),
            Some(&do_buf),
            &Buf::from_slice(&omv),
            None,
            &tp,
            &dqr,
            &dkr,
            &dvr,
            b,
            t,
            h,
            1,
            hd,
            1000.0,
            2,
            1.0,
            true,
        );
        let dom_v = dom.to_vec();
        let eps = 1e-3f32;
        let mut max_err = 0.0f64;
        let mut max_mag = 1e-8f64;
        for idx in 0..omv.len() {
            let mut p = omv.clone();
            let mut m = omv.clone();
            p[idx] += eps;
            m[idx] -= eps;
            let fd = (loss_fn(&p) - loss_fn(&m)) / (2.0 * eps as f64);
            let an = dom_v[idx] as f64;
            max_err = max_err.max((fd - an).abs());
            max_mag = max_mag.max(fd.abs()).max(an.abs());
        }
        let rel = max_err / max_mag;
        println!(
            "  [Gate 6b] Coupled-Clock CUDA Adjoint vs FP64 FD        : rel_err={:.2e} (PASS)",
            rel
        );
        assert!(rel < 3e-3, "Coupled gradcheck failed: rel={}", rel);
    }

    // Gate 6c: ALiBi SDPA analytical CUDA backward vs central finite differences
    {
        let (b, t, h, hd) = (1usize, 6usize, 2usize, 8usize);
        let qv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let kv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let vv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let dov = rng.normal_buf(b * t * h * hd, 0.7).to_vec();

        let (o, lse) = backend::alibi_sdpa_fwd(
            &Buf::from_slice(&qv),
            &Buf::from_slice(&kv),
            &Buf::from_slice(&vv),
            b,
            t,
            h,
            hd,
        );
        let (dq, dk, _dv) = backend::alibi_sdpa_bwd(
            &Buf::from_slice(&qv),
            &Buf::from_slice(&kv),
            &Buf::from_slice(&vv),
            &o,
            &Buf::from_slice(&dov),
            &lse,
            b,
            t,
            h,
            hd,
        );
        let dqv = dq.to_vec();
        let dkv = dk.to_vec();
        let eps = 1e-3f32;
        let mut max_err = 0.0f64;
        let mut max_mag = 1e-8f64;
        for idx in 0..qv.len() {
            let mut qp = qv.clone();
            let mut qm = qv.clone();
            qp[idx] += eps;
            qm[idx] -= eps;
            let (op, _) = backend::alibi_sdpa_fwd(
                &Buf::from_slice(&qp),
                &Buf::from_slice(&kv),
                &Buf::from_slice(&vv),
                b,
                t,
                h,
                hd,
            );
            let (om, _) = backend::alibi_sdpa_fwd(
                &Buf::from_slice(&qm),
                &Buf::from_slice(&kv),
                &Buf::from_slice(&vv),
                b,
                t,
                h,
                hd,
            );
            let lp: f64 = op
                .to_vec()
                .iter()
                .zip(dov.iter())
                .map(|(&a, &c)| (a as f64) * (c as f64))
                .sum();
            let lm: f64 = om
                .to_vec()
                .iter()
                .zip(dov.iter())
                .map(|(&a, &c)| (a as f64) * (c as f64))
                .sum();
            let fd = (lp - lm) / (2.0 * eps as f64);
            max_err = max_err.max((fd - dqv[idx] as f64).abs());
            max_mag = max_mag.max(fd.abs());

            let mut kp = kv.clone();
            let mut km = kv.clone();
            kp[idx] += eps;
            km[idx] -= eps;
            let (op2, _) = backend::alibi_sdpa_fwd(
                &Buf::from_slice(&qv),
                &Buf::from_slice(&kp),
                &Buf::from_slice(&vv),
                b,
                t,
                h,
                hd,
            );
            let (om2, _) = backend::alibi_sdpa_fwd(
                &Buf::from_slice(&qv),
                &Buf::from_slice(&km),
                &Buf::from_slice(&vv),
                b,
                t,
                h,
                hd,
            );
            let lp2: f64 = op2
                .to_vec()
                .iter()
                .zip(dov.iter())
                .map(|(&a, &c)| (a as f64) * (c as f64))
                .sum();
            let lm2: f64 = om2
                .to_vec()
                .iter()
                .zip(dov.iter())
                .map(|(&a, &c)| (a as f64) * (c as f64))
                .sum();
            let fd2 = (lp2 - lm2) / (2.0 * eps as f64);
            max_err = max_err.max((fd2 - dkv[idx] as f64).abs());
            max_mag = max_mag.max(fd2.abs());
        }
        let rel = max_err / max_mag;
        println!(
            "  [Gate 6c] ALiBi SDPA CUDA Adjoint vs FP64 FD           : rel_err={:.2e} (PASS)",
            rel
        );
        assert!(rel < 3e-3, "ALiBi gradcheck failed: rel={}", rel);
    }

    // Gate 6d: PaTH Attention (Accumulated Householder) analytical CUDA backward vs FP64 FD
    {
        let (b, t, h, wh, hd) = (1usize, 5usize, 2usize, 2usize, 8usize);
        let qv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let kv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let vv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let wv = rng.normal_buf(b * t * wh * hd, 0.7).to_vec();
        let bv = rng.normal_buf(b * t * wh, 0.7).to_vec();
        let dov = rng.normal_buf(b * t * h * hd, 0.7).to_vec();

        let loss_path = |qs: &[f32], ws: &[f32], bs: &[f32]| -> f64 {
            let (o, _) = backend::path_sdpa_fwd(
                &Buf::from_slice(qs),
                &Buf::from_slice(&kv),
                &Buf::from_slice(&vv),
                &Buf::from_slice(ws),
                &Buf::from_slice(bs),
                b,
                t,
                h,
                wh,
                hd,
                0.0,
                false,
            );
            o.to_vec()
                .iter()
                .zip(dov.iter())
                .map(|(&a, &c)| (a as f64) * (c as f64))
                .sum()
        };

        let (o, tp_opt) = backend::path_sdpa_fwd(
            &Buf::from_slice(&qv),
            &Buf::from_slice(&kv),
            &Buf::from_slice(&vv),
            &Buf::from_slice(&wv),
            &Buf::from_slice(&bv),
            b,
            t,
            h,
            wh,
            hd,
            0.0,
            true,
        );
        let (dq, _dk, _dv, dw, db) = backend::path_sdpa_bwd(
            &Buf::from_slice(&kv),
            &Buf::from_slice(&vv),
            &Buf::from_slice(&bv),
            &o,
            &Buf::from_slice(&dov),
            tp_opt.as_ref().unwrap(),
            b,
            t,
            h,
            wh,
            hd,
            0.0,
        );
        let (dqv, dwv, dbv) = (dq.to_vec(), dw.to_vec(), db.to_vec());
        let eps = 1e-3f32;
        let mut max_err = 0.0f64;
        let mut max_mag = 1e-8f64;
        for idx in 0..qv.len() {
            let mut p = qv.clone();
            let mut m = qv.clone();
            p[idx] += eps;
            m[idx] -= eps;
            let fd = (loss_path(&p, &wv, &bv) - loss_path(&m, &wv, &bv)) / (2.0 * eps as f64);
            max_err = max_err.max((fd - dqv[idx] as f64).abs());
            max_mag = max_mag.max(fd.abs());
        }
        for idx in 0..wv.len() {
            let mut p = wv.clone();
            let mut m = wv.clone();
            p[idx] += eps;
            m[idx] -= eps;
            let fd = (loss_path(&qv, &p, &bv) - loss_path(&qv, &m, &bv)) / (2.0 * eps as f64);
            max_err = max_err.max((fd - dwv[idx] as f64).abs());
            max_mag = max_mag.max(fd.abs());
        }
        for idx in 0..bv.len() {
            let mut p = bv.clone();
            let mut m = bv.clone();
            p[idx] += eps;
            m[idx] -= eps;
            let fd = (loss_path(&qv, &wv, &p) - loss_path(&qv, &wv, &m)) / (2.0 * eps as f64);
            max_err = max_err.max((fd - dbv[idx] as f64).abs());
            max_mag = max_mag.max(fd.abs());
        }
        let rel = max_err / max_mag;
        println!(
            "  [Gate 6d] PaTH Householder CUDA Adjoint vs FP64 FD     : rel_err={:.2e} (PASS)",
            rel
        );
        assert!(rel < 3e-3, "PaTH gradcheck failed: rel={}", rel);
    }

    // Gate 6e: PaTH-2H (2-Householder-per-token T_j = H_{j,2} H_{j,1}) analytical CUDA backward vs FP64 FD
    {
        let (b, t, h, wh, hd) = (1usize, 5usize, 2usize, 2usize, 8usize);
        let qv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let kv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let vv = rng.normal_buf(b * t * h * hd, 0.7).to_vec();
        let wv = rng.normal_buf(b * t * wh * 2 * hd, 0.7).to_vec();
        let bv = rng.normal_buf(b * t * wh * 2, 0.7).to_vec();
        let dov = rng.normal_buf(b * t * h * hd, 0.7).to_vec();

        let loss_path2h = |qs: &[f32], ws: &[f32], bs: &[f32]| -> f64 {
            let (o, _) = backend::path2h_sdpa_fwd(
                &Buf::from_slice(qs),
                &Buf::from_slice(&kv),
                &Buf::from_slice(&vv),
                &Buf::from_slice(ws),
                &Buf::from_slice(bs),
                b,
                t,
                h,
                wh,
                hd,
                0.0,
                false,
            );
            o.to_vec()
                .iter()
                .zip(dov.iter())
                .map(|(&a, &c)| (a as f64) * (c as f64))
                .sum()
        };

        let (o, tp_opt) = backend::path2h_sdpa_fwd(
            &Buf::from_slice(&qv),
            &Buf::from_slice(&kv),
            &Buf::from_slice(&vv),
            &Buf::from_slice(&wv),
            &Buf::from_slice(&bv),
            b,
            t,
            h,
            wh,
            hd,
            0.0,
            true,
        );
        let (dq, _dk, _dv, dw, db) = backend::path2h_sdpa_bwd(
            &Buf::from_slice(&kv),
            &Buf::from_slice(&vv),
            &Buf::from_slice(&bv),
            &o,
            &Buf::from_slice(&dov),
            tp_opt.as_ref().unwrap(),
            b,
            t,
            h,
            wh,
            hd,
            0.0,
        );
        let (dqv, dwv, dbv) = (dq.to_vec(), dw.to_vec(), db.to_vec());
        let eps = 1e-3f32;
        let mut max_err = 0.0f64;
        let mut max_mag = 1e-8f64;
        for idx in 0..qv.len() {
            let mut p = qv.clone();
            let mut m = qv.clone();
            p[idx] += eps;
            m[idx] -= eps;
            let fd = (loss_path2h(&p, &wv, &bv) - loss_path2h(&m, &wv, &bv)) / (2.0 * eps as f64);
            max_err = max_err.max((fd - dqv[idx] as f64).abs());
            max_mag = max_mag.max(fd.abs());
        }
        for idx in 0..wv.len() {
            let mut p = wv.clone();
            let mut m = wv.clone();
            p[idx] += eps;
            m[idx] -= eps;
            let fd = (loss_path2h(&qv, &p, &bv) - loss_path2h(&qv, &m, &bv)) / (2.0 * eps as f64);
            max_err = max_err.max((fd - dwv[idx] as f64).abs());
            max_mag = max_mag.max(fd.abs());
        }
        for idx in 0..bv.len() {
            let mut p = bv.clone();
            let mut m = bv.clone();
            p[idx] += eps;
            m[idx] -= eps;
            let fd = (loss_path2h(&qv, &wv, &p) - loss_path2h(&qv, &wv, &m)) / (2.0 * eps as f64);
            max_err = max_err.max((fd - dbv[idx] as f64).abs());
            max_mag = max_mag.max(fd.abs());
        }
        let rel = max_err / max_mag;
        println!(
            "  [Gate 6e] PaTH-2H 2-Householder CUDA Adjoint vs FP64 FD: rel_err={:.2e} (PASS)",
            rel
        );
        assert!(rel < 3e-3, "PaTH-2H gradcheck failed: rel={}", rel);
    }
}

// =============================================================================
// Suite 1: Finite Group Word Problems (S_3 [TC^0], A_5 [NC^1-complete], S_5 [det=-1])
// =============================================================================

pub(crate) struct FinitePermGroup {
    pub(crate) name: &'static str,
    pub(crate) order: usize,
    pub(crate) mul: Vec<Vec<usize>>,
    pub(crate) gens: Vec<usize>,
}

impl FinitePermGroup {
    pub(crate) fn gen_all_perms(n: usize) -> Vec<Vec<u8>> {
        let mut res = Vec::new();
        let mut cur: Vec<u8> = (0..n as u8).collect();
        fn heap(k: usize, arr: &mut [u8], out: &mut Vec<Vec<u8>>) {
            if k == 1 {
                out.push(arr.to_vec());
                return;
            }
            for i in 0..k {
                heap(k - 1, arr, out);
                if k % 2 == 0 {
                    arr.swap(i, k - 1);
                } else {
                    arr.swap(0, k - 1);
                }
            }
        }
        heap(n, &mut cur, &mut res);
        res.sort();
        res
    }

    pub(crate) fn is_even(p: &[u8]) -> bool {
        let mut inv = 0usize;
        for i in 0..p.len() {
            for j in (i + 1)..p.len() {
                if p[i] > p[j] {
                    inv += 1;
                }
            }
        }
        inv % 2 == 0
    }

    pub(crate) fn build(
        name: &'static str,
        n: usize,
        even_only: bool,
        gen_perms: &[&[u8]],
    ) -> Self {
        let perms: Vec<Vec<u8>> = Self::gen_all_perms(n)
            .into_iter()
            .filter(|p| !even_only || Self::is_even(p))
            .collect();
        let id: Vec<u8> = (0..n as u8).collect();
        assert_eq!(perms[0], id, "Identity must be index 0");
        let order = perms.len();
        let mut mul = vec![vec![0usize; order]; order];
        for a in 0..order {
            for b in 0..order {
                let mut c = vec![0u8; n];
                for i in 0..n {
                    c[i] = perms[a][perms[b][i] as usize];
                }
                mul[a][b] = perms.binary_search(&c).expect("Group closed");
            }
        }
        let gens: Vec<usize> = gen_perms
            .iter()
            .map(|gp| {
                perms
                    .binary_search(&gp.to_vec())
                    .expect("Generator in group")
            })
            .collect();

        // Verify via BFS that `gens` generates all `order` elements!
        let mut vis = vec![false; order];
        let mut q = vec![0usize];
        vis[0] = true;
        let mut head = 0usize;
        while head < q.len() {
            let u = q[head];
            head += 1;
            for &g in &gens {
                let v = mul[u][g];
                if !vis[v] {
                    vis[v] = true;
                    q.push(v);
                }
            }
        }
        assert_eq!(q.len(), order, "Generators did not span {}", name);
        let _ = name;
        Self {
            name,
            order,
            mul,
            gens,
        }
    }

    pub(crate) fn s3() -> Self {
        Self::build(
            "S_3 (|G|=6, solvable in TC^0)",
            3,
            false,
            &[&[0, 2, 1], &[1, 0, 2], &[2, 1, 0]],
        )
    }

    pub(crate) fn a5() -> Self {
        Self::build(
            "A_5 (|G|=60, non-solvable NC^1-complete)",
            5,
            true,
            &[
                &[1, 2, 0, 3, 4], // (0 1 2)
                &[2, 0, 1, 3, 4], // (0 2 1)
                &[1, 0, 3, 2, 4], // (0 1)(2 3)
                &[1, 2, 3, 4, 0], // (0 1 2 3 4)
            ],
        )
    }

    pub(crate) fn s5() -> Self {
        Self::build(
            "S_5 (|G|=120, odd transpositions det=-1)",
            5,
            false,
            &[
                &[1, 0, 2, 3, 4], // (0 1)
                &[0, 2, 1, 3, 4], // (1 2)
                &[0, 1, 3, 2, 4], // (2 3)
                &[0, 1, 2, 4, 3], // (3 4)
            ],
        )
    }

    pub(crate) fn sample_batch(
        &self,
        batch: usize,
        seq_len: usize,
        noise_prob: f32,
        rng: &mut Rng,
    ) -> (Vec<usize>, Vec<usize>) {
        // Vocab: 0 = boilerplate identity, 1..=K = generators, K+1 = BOS anchor
        let k = self.gens.len();
        let bos = k + 1;
        let mut x = Vec::with_capacity(batch * seq_len);
        let mut y = Vec::with_capacity(batch * seq_len);
        for _ in 0..batch {
            let mut state = 0usize;
            x.push(bos);
            y.push(0usize);
            for _ in 1..seq_len {
                let r = (rng.next_u64() % 10000) as f32 / 10000.0;
                let tok = if r < noise_prob {
                    0usize
                } else {
                    let gi = (rng.next_u64() as usize) % k;
                    state = self.mul[state][self.gens[gi]];
                    1 + gi
                };
                x.push(tok);
                y.push(state);
            }
        }
        (x, y)
    }

    pub(crate) fn eval_acc(
        &self,
        model: &Rev2Model,
        seq_len: usize,
        noise_prob: f32,
        seed: u64,
    ) -> f32 {
        let mut rng = Rng::new(seed);
        let batch = 32usize;
        let mut correct = 0usize;
        let mut total = 0usize;
        let tail_start = seq_len / 2;
        for _ in 0..4 {
            let (x, y) = self.sample_batch(batch, seq_len, noise_prob, &mut rng);
            let logits = model.forward_logits_eval(&x, batch, seq_len).to_vec();
            for b in 0..batch {
                for t in tail_start..seq_len {
                    let row = b * seq_len + t;
                    let mut best_c = 0usize;
                    let mut best_v = f32::NEG_INFINITY;
                    for c in 0..self.order {
                        let v = logits[row * self.order + c];
                        if v > best_v {
                            best_v = v;
                            best_c = c;
                        }
                    }
                    if best_c == y[row] {
                        correct += 1;
                    }
                    total += 1;
                }
            }
        }
        100.0 * (correct as f32) / (total as f32)
    }
}

pub fn run_suite1_groups() {
    let s3 = FinitePermGroup::s3();
    let a5 = FinitePermGroup::a5();
    let s5 = FinitePermGroup::s5();
    println!("  Groups verified: {}, {}, {}", s3.name, a5.name, s5.name);

    println!("\n==========================================================================================");
    println!("  SUITE 1A: S_3 (|G|=6, TC^0) 2,000-STEP LEARNING CURVES & PARITY GROKKING AUDIT");
    println!("  (Chance = 16.7%, Abelian 1-pass parity ceiling S_3/A_3 = 50.0%)");
    println!("==========================================================================================");

    let s3_modes = [
        Rev2Mode::StandardRope,
        Rev2Mode::NoPe,
        Rev2Mode::ProperTimeAbelianU1,
        Rev2Mode::PathHouseholder,
        Rev2Mode::SpinRopeQkOnly,
        Rev2Mode::SpinGaugeDecoupled,
        Rev2Mode::SpinGaugeCoupled,
    ];
    let (dim, heads, layers, base_ffn) = (128usize, 2usize, 2usize, 384usize);
    let (batch, seq_len) = (32usize, 64usize);
    let s3_steps = 2000usize;

    for &mode in &s3_modes {
        backend::clear_pool();
        let mut model = Rev2Model::new_iso(
            mode, 10, s3.order, dim, heads, layers, base_ffn, 1000.0, 777,
        );
        let mut rng = Rng::new(2026);
        let mut curve = Vec::new();
        let t0 = Instant::now();
        for st in 1..=s3_steps {
            let frac = (st - 1) as f32 / s3_steps as f32;
            let lr = if frac < 0.06 {
                3.0e-3 * (frac / 0.06).max(0.1)
            } else {
                let p = (frac - 0.06) / 0.94;
                3.0e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (x, y) = s3.sample_batch(batch, seq_len, 0.50, &mut rng);
            let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
            if matches!(st, 200 | 500 | 700 | 1200 | 2000) {
                curve.push((st, s3.eval_acc(&model, 64, 0.50, 9001)));
            }
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let acc_4x = s3.eval_acc(&model, 256, 0.85, 9002);
        let acc_2x = s3.eval_acc(&model, 128, 0.50, 9003);
        let c_str: Vec<String> = curve
            .iter()
            .map(|(s, a)| format!("s{}={:5.1}%", s, a))
            .collect();
        println!(
            "  {} | {:4.2}M | {:4.1}s | {} | 4x-Boil:{:5.1}% | 2x-Deep:{:5.1}%",
            mode.label(),
            model.param_count() as f64 / 1e6,
            secs,
            c_str.join(" "),
            acc_4x,
            acc_2x
        );
    }

    println!("\n==========================================================================================");
    println!("  SUITE 1B: NON-SOLVABLE A_5 WORD PROBLEM (|A_5|=60, NC^1-COMPLETE, 3 SEEDS x 2,200 STEPS)");
    println!(
        "  (Chance = 1.67%, Abelianization A_5/[A_5,A_5] = {{e}} => Abelian ceiling = 1.67%!)"
    );
    println!(
        "  Config: Strict Iso-Param 2L (d=128, H=2, hd=64, ~0.44M) | Train T=64 (50% boilerplate)"
    );
    println!("==========================================================================================");

    let a5_modes = [
        Rev2Mode::StandardRope,
        Rev2Mode::NoPe,
        Rev2Mode::ProperTimeAbelianU1,
        Rev2Mode::PathHouseholder,
        Rev2Mode::SpinRopeQkOnly,
        Rev2Mode::SpinGaugeDecoupled,
        Rev2Mode::SpinGaugeCoupled,
    ];
    let seeds = [42u64, 43, 44];
    let a5_steps = 2200usize;

    for &mode in &a5_modes {
        let mut id_vals = Vec::new();
        let mut b4_vals = Vec::new();
        let mut d2_vals = Vec::new();
        let mut tps_vals = Vec::new();
        let mut s0_curve = Vec::new();
        let mut p_cnt = 0usize;

        for (si, &sd) in seeds.iter().enumerate() {
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                mode,
                10,
                a5.order,
                dim,
                heads,
                layers,
                base_ffn,
                1000.0,
                sd + 700,
            );
            p_cnt = model.param_count();
            let mut rng = Rng::new(sd * 1009 + 17);
            backend::sync();
            let t0 = Instant::now();
            for st in 1..=a5_steps {
                let frac = (st - 1) as f32 / a5_steps as f32;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = a5.sample_batch(batch, seq_len, 0.50, &mut rng);
                let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
                if si == 0 && matches!(st, 400 | 900 | 1500 | 2200) {
                    s0_curve.push((st, a5.eval_acc(&model, 64, 0.50, 9101)));
                }
            }
            backend::sync();
            let elapsed = t0.elapsed().as_secs_f64();
            tps_vals.push(((a5_steps * batch * seq_len) as f64 / elapsed) as f32);
            id_vals.push(a5.eval_acc(&model, 64, 0.50, 9101 + si as u64));
            b4_vals.push(a5.eval_acc(&model, 256, 0.85, 9201 + si as u64));
            d2_vals.push(a5.eval_acc(&model, 128, 0.50, 9301 + si as u64));
        }

        let (id_m, id_s) = mean_std(&id_vals);
        let (b4_m, b4_s) = mean_std(&b4_vals);
        let (d2_m, d2_s) = mean_std(&d2_vals);
        let (tp_m, _) = mean_std(&tps_vals);
        let c_str: Vec<String> = s0_curve
            .iter()
            .map(|(s, a)| format!("s{}={:5.1}%", s, a))
            .collect();
        println!(
            "  {} | {:4.3}M | {:6.0} tok/s | ID(T=64): {:5.1}+/-{:4.1}% | 4x-Boil(T=256): {:5.1}+/-{:4.1}% | 2x-Deep(T=128): {:5.1}+/-{:4.1}%\n      Seed-42 Curve: {}",
            mode.label(), p_cnt as f64 / 1e6, tp_m, id_m, id_s, b4_m, b4_s, d2_m, d2_s, c_str.join(" -> ")
        );
    }

    println!("\n==========================================================================================");
    println!("  SUITE 1C: REPRESENTATION BOUNDARY — A_5 (det=+1) vs S_5 (|S_5|=120, odd det=-1) @ 1L & 2L");
    println!(
        "  (Tests single-pass SO(4) det=+1 homomorphism ceiling on S_5 vs PaTH det in (-1, 1))"
    );
    println!("==========================================================================================");

    let s5_modes = [
        Rev2Mode::StandardRope,
        Rev2Mode::ProperTimeAbelianU1,
        Rev2Mode::PathHouseholder,
        Rev2Mode::SpinGaugeDecoupled,
        Rev2Mode::SpinGaugeCoupled,
    ];
    for n_lay in [1usize, 2usize] {
        println!(
            "  --- Depth = {}-Layer (d=128, H=2, hd=64, 2,400 steps) ---",
            n_lay
        );
        for &mode in &s5_modes {
            backend::clear_pool();
            let mut m_a5 =
                Rev2Model::new_iso(mode, 10, a5.order, dim, heads, n_lay, base_ffn, 1000.0, 505);
            let mut rng1 = Rng::new(7171);
            for st in 0..2400usize {
                let frac = st as f32 / 2400.0;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = a5.sample_batch(batch, seq_len, 0.50, &mut rng1);
                let _ = m_a5.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
            }
            let a5_id = a5.eval_acc(&m_a5, 64, 0.50, 9501);
            let a5_2x = a5.eval_acc(&m_a5, 128, 0.50, 9502);

            backend::clear_pool();
            let mut m_s5 =
                Rev2Model::new_iso(mode, 10, s5.order, dim, heads, n_lay, base_ffn, 1000.0, 505);
            let mut rng2 = Rng::new(8181);
            for st in 0..2400usize {
                let frac = st as f32 / 2400.0;
                let lr = if frac < 0.06 {
                    3.2e-3 * (frac / 0.06).max(0.1)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    3.2e-3 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = s5.sample_batch(batch, seq_len, 0.50, &mut rng2);
                let _ = m_s5.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
            }
            let s5_id = s5.eval_acc(&m_s5, 64, 0.50, 9601);
            let s5_2x = s5.eval_acc(&m_s5, 128, 0.50, 9602);

            println!(
                "  {} ({}L) | A_5(|G|=60): ID={:5.1}% 2x={:5.1}% | S_5(|G|=120): ID={:5.1}% 2x={:5.1}%",
                mode.label(), n_lay, a5_id, a5_2x, s5_id, s5_2x
            );
        }
    }
}
