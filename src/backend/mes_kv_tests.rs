use super::*;

#[cfg(feature = "cuda")]
#[test]
fn test_mes_kv_grad_check() {
    let _cuda_guard = super::cuda_test_lock();
    // Small exact finite-difference check on (q, k, v, beta_logit) with repeated keys to trigger Delta-Update
    // Use multiples of 16 for Tensor Core BF16 GEMM alignment (chunk_sz=16, bank_cap=16).
    let (batch, seq_len, n_heads, head_dim) = (1, 64, 2, 32);
    let (chunk_sz, bank_cap, tau) = (16, 16, 0.50);
    let n_qkv = batch * seq_len * n_heads * head_dim;
    let n_beta = batch * seq_len * n_heads;

    let mut q_h = vec![0.0f32; n_qkv];
    let mut k_h = vec![0.0f32; n_qkv];
    let mut v_h = vec![0.0f32; n_qkv];
    let mut beta_h = vec![0.0f32; n_beta];
    let mut dout_h = vec![0.0f32; n_qkv];

    let mut seed: u64 = 1234567;
    let mut randf = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 32) as f32) / (u32::MAX as f32 / 2.0)) - 1.0
    };
    for x in &mut q_h {
        *x = randf() * 1.5;
    }
    for x in &mut v_h {
        *x = randf() * 1.5;
    }
    for x in &mut beta_h {
        *x = randf() * 0.8;
    }
    for x in &mut dout_h {
        *x = randf() * 1.5;
    }

    // Create 3 base keys and repeat them across chunks so Delta-Update triggers heavily
    let mut base_k = vec![vec![0.0f32; head_dim]; 3];
    for b in 0..3 {
        for d in 0..head_dim {
            base_k[b][d] = randf();
        }
    }
    for t in 0..seq_len {
        for h in 0..n_heads {
            let bk = &base_k[(t + h) % 3];
            for d in 0..head_dim {
                let idx = (t * n_heads + h) * head_dim + d;
                k_h[idx] = bk[d] + randf() * 0.05;
            }
        }
    }

    let q = Buf::from_slice(&q_h);
    let k = Buf::from_slice(&k_h);
    let v = Buf::from_slice(&v_h);
    let beta = Buf::from_slice(&beta_h);
    let dout = Buf::from_slice(&dout_h);

    let (tape, out, lse) = mes_kv_fwd(
        &q, &k, &v, &beta, batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, tau,
    );
    let mut dk = Buf::zeros(n_qkv);
    let mut dv = Buf::zeros(n_qkv);
    let (dq, dbeta) = mes_kv_bwd(
        &q, &k, &v, &beta, &tape, &out, &dout, &lse, &mut dk, &mut dv, batch, seq_len, n_heads,
        head_dim,
    );

    let dk_h = dk.to_vec();
    let dv_h = dv.to_vec();
    let dbeta_h = dbeta.to_vec();
    let dq_h = dq.to_vec();

    // Finite difference check on (dbeta_logit, dv, dq) via cosine similarity & relative error.
    // Inner Tensor Core GEMMs run in BF16 (ULP ~ 4e-3), so eps=0.08 keeps finite-diff SNR high.
    let eps = 0.08f32;
    let eval_loss = |q_v: &[f32], k_v: &[f32], v_v: &[f32], b_v: &[f32]| -> f32 {
        let (_, o, _) = mes_kv_fwd(
            &Buf::from_slice(q_v),
            &Buf::from_slice(k_v),
            &Buf::from_slice(v_v),
            &Buf::from_slice(b_v),
            batch,
            seq_len,
            n_heads,
            head_dim,
            chunk_sz,
            bank_cap,
            tau,
        );
        let o_h = o.to_vec();
        o_h.iter()
            .zip(dout_h.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>()
    };

    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let dot: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum();
        let na: f64 = a
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = b
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        (dot / (na * nb + 1e-12)) as f32
    };

    // 1. Check dbeta_logit on both new and merged tokens (t=0..48)
    let mut num_b = Vec::new();
    let mut ana_b = Vec::new();
    for idx in (0..(48 * n_heads)).step_by(3) {
        let mut bp = beta_h.clone();
        bp[idx] += eps;
        let mut bm = beta_h.clone();
        bm[idx] -= eps;
        let num =
            (eval_loss(&q_h, &k_h, &v_h, &bp) - eval_loss(&q_h, &k_h, &v_h, &bm)) / (2.0 * eps);
        num_b.push(num);
        ana_b.push(dbeta_h[idx]);
    }
    let cos_b = cos_sim(&num_b, &ana_b);

    // 2. Check dv on early tokens (t=0..32)
    let mut num_v = Vec::new();
    let mut ana_v = Vec::new();
    for idx in (0..(32 * n_heads * head_dim)).step_by(79) {
        let mut vp = v_h.clone();
        vp[idx] += eps;
        let mut vm = v_h.clone();
        vm[idx] -= eps;
        let num = (eval_loss(&q_h, &k_h, &vp, &beta_h) - eval_loss(&q_h, &k_h, &vm, &beta_h))
            / (2.0 * eps);
        num_v.push(num);
        ana_v.push(dv_h[idx]);
    }
    let cos_v = cos_sim(&num_v, &ana_v);

    // 3. Check dk on chunk 2 tokens (t=32..48, directly read by chunk 3)
    // Use eps_k=0.25 so signal exceeds BF16 bk16 quantization step (1/128) on small dk entries
    let eps_k = 0.25f32;
    let mut num_k = Vec::new();
    let mut ana_k = Vec::new();
    for idx in ((32 * n_heads * head_dim)..(48 * n_heads * head_dim)).step_by(43) {
        let mut kp = k_h.clone();
        kp[idx] += eps_k;
        let mut km = k_h.clone();
        km[idx] -= eps_k;
        let num = (eval_loss(&q_h, &kp, &v_h, &beta_h) - eval_loss(&q_h, &km, &v_h, &beta_h))
            / (2.0 * eps_k);
        num_k.push(num);
        ana_k.push(dk_h[idx]);
    }
    let cos_k = cos_sim(&num_k, &ana_k);

    // 4. Check dq on late tokens (t=32..64)
    let eps_q = 0.08f32;
    let mut num_q = Vec::new();
    let mut ana_q = Vec::new();
    for idx in ((32 * n_heads * head_dim)..(64 * n_heads * head_dim)).step_by(79) {
        let mut qp = q_h.clone();
        qp[idx] += eps_q;
        let mut qm = q_h.clone();
        qm[idx] -= eps_q;
        let num = (eval_loss(&qp, &k_h, &v_h, &beta_h) - eval_loss(&qm, &k_h, &v_h, &beta_h))
            / (2.0 * eps_q);
        num_q.push(num);
        ana_q.push(dq_h[idx]);
    }
    let cos_q = cos_sim(&num_q, &ana_q);

    println!(
        "MES-KV grad check cosine sim: dbeta={:.4}, dv={:.4}, dk={:.4}, dq={:.4}",
        cos_b, cos_v, cos_k, cos_q
    );
    println!(
        "  hist_act={:?}",
        tape.hist_act
            .to_vec()
            .iter()
            .map(|x| x.to_bits() as i32)
            .collect::<Vec<_>>()
    );
    println!(
        "  dk num[..6]={:?} ana[..6]={:?}",
        &num_k[..6.min(num_k.len())],
        &ana_k[..6.min(ana_k.len())]
    );
    println!("  dq num[..4]={:?} ana[..4]={:?}", &num_q[..4], &ana_q[..4]);
    assert!(cos_b > 0.95, "dbeta_logit cosine sim too low: {:.4}", cos_b);
    assert!(cos_v > 0.98, "dv cosine sim too low: {:.4}", cos_v);
    assert!(cos_k > 0.90, "dk cosine sim too low: {:.4}", cos_k);
    assert!(cos_q > 0.95, "dq cosine sim too low: {:.4}", cos_q);
}

#[cfg(feature = "cuda")]
#[test]
fn test_mes_kv_grad_check_hd64() {
    let _cuda_guard = super::cuda_test_lock();
    let (batch, seq_len, n_heads, head_dim) = (1, 256, 2, 64);
    let (chunk_sz, bank_cap, tau) = (64, 128, 0.50);
    let n_qkv = batch * seq_len * n_heads * head_dim;
    let n_beta = batch * seq_len * n_heads;

    let mut q_h = vec![0.0f32; n_qkv];
    let mut k_h = vec![0.0f32; n_qkv];
    let mut v_h = vec![0.0f32; n_qkv];
    let mut beta_h = vec![0.0f32; n_beta];
    let mut dout_h = vec![0.0f32; n_qkv];

    let mut seed: u64 = 9876543;
    let mut randf = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 32) as f32) / (u32::MAX as f32 / 2.0)) - 1.0
    };
    for x in &mut q_h {
        *x = randf() * 1.5;
    }
    for x in &mut v_h {
        *x = randf() * 1.5;
    }
    for x in &mut beta_h {
        *x = randf() * 0.8;
    }
    for x in &mut dout_h {
        *x = randf() * 1.5;
    }

    let mut base_k = vec![vec![0.0f32; head_dim]; 5];
    for b in 0..5 {
        for d in 0..head_dim {
            base_k[b][d] = randf();
        }
    }
    for t in 0..seq_len {
        for h in 0..n_heads {
            let bk = &base_k[(t + h) % 5];
            for d in 0..head_dim {
                let idx = (t * n_heads + h) * head_dim + d;
                k_h[idx] = bk[d] + randf() * 0.05;
            }
        }
    }

    let q = Buf::from_slice(&q_h);
    let k = Buf::from_slice(&k_h);
    let v = Buf::from_slice(&v_h);
    let beta = Buf::from_slice(&beta_h);
    let dout = Buf::from_slice(&dout_h);

    let (tape, out, lse) = mes_kv_fwd(
        &q, &k, &v, &beta, batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, tau,
    );
    let mut dk = Buf::zeros(n_qkv);
    let mut dv = Buf::zeros(n_qkv);
    let (dq, dbeta) = mes_kv_bwd(
        &q, &k, &v, &beta, &tape, &out, &dout, &lse, &mut dk, &mut dv, batch, seq_len, n_heads,
        head_dim,
    );

    let dk_h = dk.to_vec();
    let dv_h = dv.to_vec();
    let dbeta_h = dbeta.to_vec();
    let dq_h = dq.to_vec();

    let eps = 0.08f32;
    let eval_loss = |q_v: &[f32], k_v: &[f32], v_v: &[f32], b_v: &[f32]| -> f32 {
        let (_, o, _) = mes_kv_fwd(
            &Buf::from_slice(q_v),
            &Buf::from_slice(k_v),
            &Buf::from_slice(v_v),
            &Buf::from_slice(b_v),
            batch,
            seq_len,
            n_heads,
            head_dim,
            chunk_sz,
            bank_cap,
            tau,
        );
        let o_h = o.to_vec();
        o_h.iter()
            .zip(dout_h.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>()
    };
    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let dot: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum();
        let na: f64 = a
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = b
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        (dot / (na * nb + 1e-12)) as f32
    };

    let mut num_b = Vec::new();
    let mut ana_b = Vec::new();
    for idx in (0..(192 * n_heads)).step_by(17) {
        let mut bp = beta_h.clone();
        bp[idx] += eps;
        let mut bm = beta_h.clone();
        bm[idx] -= eps;
        num_b.push(
            (eval_loss(&q_h, &k_h, &v_h, &bp) - eval_loss(&q_h, &k_h, &v_h, &bm)) / (2.0 * eps),
        );
        ana_b.push(dbeta_h[idx]);
    }
    let cos_b = cos_sim(&num_b, &ana_b);

    let mut num_v = Vec::new();
    let mut ana_v = Vec::new();
    for idx in (0..(128 * n_heads * head_dim)).step_by(509) {
        let mut vp = v_h.clone();
        vp[idx] += eps;
        let mut vm = v_h.clone();
        vm[idx] -= eps;
        num_v.push(
            (eval_loss(&q_h, &k_h, &vp, &beta_h) - eval_loss(&q_h, &k_h, &vm, &beta_h))
                / (2.0 * eps),
        );
        ana_v.push(dv_h[idx]);
    }
    let cos_v = cos_sim(&num_v, &ana_v);

    let eps_k = 0.25f32;
    let mut num_k = Vec::new();
    let mut ana_k = Vec::new();
    for idx in ((128 * n_heads * head_dim)..(192 * n_heads * head_dim)).step_by(257) {
        let mut kp = k_h.clone();
        kp[idx] += eps_k;
        let mut km = k_h.clone();
        km[idx] -= eps_k;
        num_k.push(
            (eval_loss(&q_h, &kp, &v_h, &beta_h) - eval_loss(&q_h, &km, &v_h, &beta_h))
                / (2.0 * eps_k),
        );
        ana_k.push(dk_h[idx]);
    }
    let cos_k = cos_sim(&num_k, &ana_k);

    let mut num_q = Vec::new();
    let mut ana_q = Vec::new();
    for idx in ((128 * n_heads * head_dim)..(256 * n_heads * head_dim)).step_by(509) {
        let mut qp = q_h.clone();
        qp[idx] += eps;
        let mut qm = q_h.clone();
        qm[idx] -= eps;
        num_q.push(
            (eval_loss(&qp, &k_h, &v_h, &beta_h) - eval_loss(&qm, &k_h, &v_h, &beta_h))
                / (2.0 * eps),
        );
        ana_q.push(dq_h[idx]);
    }
    let cos_q = cos_sim(&num_q, &ana_q);

    println!(
        "MES-KV hd=64 grad check cosine sim: dbeta={:.4}, dv={:.4}, dk={:.4}, dq={:.4}",
        cos_b, cos_v, cos_k, cos_q
    );
    assert!(cos_b > 0.95, "hd64 dbeta cosine sim too low: {:.4}", cos_b);
    assert!(cos_v > 0.98, "hd64 dv cosine sim too low: {:.4}", cos_v);
    assert!(cos_k > 0.90, "hd64 dk cosine sim too low: {:.4}", cos_k);
    assert!(cos_q > 0.95, "hd64 dq cosine sim too low: {:.4}", cos_q);
}

#[cfg(feature = "cuda")]
#[test]
fn test_mes_kv_shared_bank_grad_check() {
    let _cuda_guard = super::cuda_test_lock();
    // Exact finite-difference check for Shared-Bank Looped MES-KV:
    // Loop 0: mes_kv_fwd_shared(q0, k, v, beta) -> (shared_tape, out0, lse0)
    // Loop 1: mes_kv_readonly_fwd(q1, &shared_tape) -> (out1, lse1)
    // Loss = <out0, dout0> + <out1, dout1>
    // Verifies that gradients from Loop 1 flow exactly through ext_gk/ext_gv into k, v, beta!
    let (batch, seq_len, n_heads, head_dim) = (1, 64, 2, 32);
    let (chunk_sz, bank_cap, tau) = (16, 16, 0.50);
    let n_chunks = (seq_len + chunk_sz - 1) / chunk_sz;
    let bh = batch * n_heads;
    let n_qkv = batch * seq_len * n_heads * head_dim;
    let n_beta = batch * seq_len * n_heads;

    let mut seed: u64 = 987654321;
    let mut randf = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 32) as f32) / (u32::MAX as f32 / 2.0)) - 1.0
    };

    let q0_h: Vec<f32> = (0..n_qkv).map(|_| randf() * 1.4).collect();
    let q1_h: Vec<f32> = (0..n_qkv).map(|_| randf() * 1.4).collect();
    let v_h: Vec<f32> = (0..n_qkv).map(|_| randf() * 1.4).collect();
    let beta_h: Vec<f32> = (0..n_beta).map(|_| randf() * 0.8).collect();
    let dout0_h: Vec<f32> = (0..n_qkv).map(|_| randf() * 1.0).collect();
    let dout1_h: Vec<f32> = (0..n_qkv).map(|_| randf() * 1.5).collect();

    let mut base_k = vec![vec![0.0f32; head_dim]; 3];
    for b in 0..3 {
        for d in 0..head_dim {
            base_k[b][d] = randf();
        }
    }
    let mut k_h = vec![0.0f32; n_qkv];
    for t in 0..seq_len {
        for h in 0..n_heads {
            let bk = &base_k[(t + h) % 3];
            for d in 0..head_dim {
                k_h[(t * n_heads + h) * head_dim + d] = bk[d] + randf() * 0.05;
            }
        }
    }

    let q0 = Buf::from_slice(&q0_h);
    let q1 = Buf::from_slice(&q1_h);
    let k = Buf::from_slice(&k_h);
    let v = Buf::from_slice(&v_h);
    let beta = Buf::from_slice(&beta_h);
    let dout0 = Buf::from_slice(&dout0_h);
    let dout1 = Buf::from_slice(&dout1_h);

    let (shared, out0, lse0) = mes_kv_fwd_shared(
        &q0, &k, &v, &beta, batch, seq_len, n_heads, head_dim, chunk_sz, bank_cap, tau,
    );
    let (out1, lse1) = mes_kv_readonly_fwd(&q1, &shared, batch, seq_len, n_heads, head_dim);

    let ext_len = n_chunks * bh * bank_cap * head_dim;
    let mut ext_gk = Buf::zeros(ext_len);
    let mut ext_gv = Buf::zeros(ext_len);
    let dq1 = mes_kv_readonly_bwd(
        &q1,
        &shared,
        &out1,
        &dout1,
        &lse1,
        Some(&mut ext_gk),
        Some(&mut ext_gv),
        batch,
        seq_len,
        n_heads,
        head_dim,
    );
    let mut dk = Buf::zeros(n_qkv);
    let mut dv = Buf::zeros(n_qkv);
    let (dq0, dbeta) = mes_kv_bwd_shared(
        &q0,
        &k,
        &v,
        &beta,
        &shared,
        Some(&ext_gk),
        Some(&ext_gv),
        &out0,
        &dout0,
        &lse0,
        &mut dk,
        &mut dv,
        batch,
        seq_len,
        n_heads,
        head_dim,
    );

    let dk_h = dk.to_vec();
    let dv_h = dv.to_vec();
    let dbeta_h = dbeta.to_vec();
    let dq0_h = dq0.to_vec();
    let dq1_h = dq1.to_vec();

    let eval_loss = |q0v: &[f32], q1v: &[f32], kv: &[f32], vv: &[f32], bv: &[f32]| -> f32 {
        let (sh, o0, _) = mes_kv_fwd_shared(
            &Buf::from_slice(q0v),
            &Buf::from_slice(kv),
            &Buf::from_slice(vv),
            &Buf::from_slice(bv),
            batch,
            seq_len,
            n_heads,
            head_dim,
            chunk_sz,
            bank_cap,
            tau,
        );
        let (o1, _) = mes_kv_readonly_fwd(
            &Buf::from_slice(q1v),
            &sh,
            batch,
            seq_len,
            n_heads,
            head_dim,
        );
        let l0: f32 = o0
            .to_vec()
            .iter()
            .zip(dout0_h.iter())
            .map(|(a, b)| a * b)
            .sum();
        let l1: f32 = o1
            .to_vec()
            .iter()
            .zip(dout1_h.iter())
            .map(|(a, b)| a * b)
            .sum();
        l0 + l1
    };
    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let dot: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum();
        let na: f64 = a
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = b
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        (dot / (na * nb + 1e-12)) as f32
    };

    let eps = 0.08f32;
    let (mut num_b, mut ana_b) = (Vec::new(), Vec::new());
    for idx in (0..(48 * n_heads)).step_by(3) {
        let mut bp = beta_h.clone();
        bp[idx] += eps;
        let mut bm = beta_h.clone();
        bm[idx] -= eps;
        num_b.push(
            (eval_loss(&q0_h, &q1_h, &k_h, &v_h, &bp) - eval_loss(&q0_h, &q1_h, &k_h, &v_h, &bm))
                / (2.0 * eps),
        );
        ana_b.push(dbeta_h[idx]);
    }
    let cos_b = cos_sim(&num_b, &ana_b);

    let (mut num_v, mut ana_v) = (Vec::new(), Vec::new());
    for idx in (0..(32 * n_heads * head_dim)).step_by(79) {
        let mut vp = v_h.clone();
        vp[idx] += eps;
        let mut vm = v_h.clone();
        vm[idx] -= eps;
        num_v.push(
            (eval_loss(&q0_h, &q1_h, &k_h, &vp, &beta_h)
                - eval_loss(&q0_h, &q1_h, &k_h, &vm, &beta_h))
                / (2.0 * eps),
        );
        ana_v.push(dv_h[idx]);
    }
    let cos_v = cos_sim(&num_v, &ana_v);

    let eps_k = 0.25f32;
    let (mut num_k, mut ana_k) = (Vec::new(), Vec::new());
    for idx in ((32 * n_heads * head_dim)..(48 * n_heads * head_dim)).step_by(43) {
        let mut kp = k_h.clone();
        kp[idx] += eps_k;
        let mut km = k_h.clone();
        km[idx] -= eps_k;
        num_k.push(
            (eval_loss(&q0_h, &q1_h, &kp, &v_h, &beta_h)
                - eval_loss(&q0_h, &q1_h, &km, &v_h, &beta_h))
                / (2.0 * eps_k),
        );
        ana_k.push(dk_h[idx]);
    }
    let cos_k = cos_sim(&num_k, &ana_k);

    let (mut num_q0, mut ana_q0) = (Vec::new(), Vec::new());
    let (mut num_q1, mut ana_q1) = (Vec::new(), Vec::new());
    for idx in ((32 * n_heads * head_dim)..(64 * n_heads * head_dim)).step_by(79) {
        let mut qp = q0_h.clone();
        qp[idx] += eps;
        let mut qm = q0_h.clone();
        qm[idx] -= eps;
        num_q0.push(
            (eval_loss(&qp, &q1_h, &k_h, &v_h, &beta_h)
                - eval_loss(&qm, &q1_h, &k_h, &v_h, &beta_h))
                / (2.0 * eps),
        );
        ana_q0.push(dq0_h[idx]);

        let mut qp1 = q1_h.clone();
        qp1[idx] += eps;
        let mut qm1 = q1_h.clone();
        qm1[idx] -= eps;
        num_q1.push(
            (eval_loss(&q0_h, &qp1, &k_h, &v_h, &beta_h)
                - eval_loss(&q0_h, &qm1, &k_h, &v_h, &beta_h))
                / (2.0 * eps),
        );
        ana_q1.push(dq1_h[idx]);
    }
    let cos_q0 = cos_sim(&num_q0, &ana_q0);
    let cos_q1 = cos_sim(&num_q1, &ana_q1);

    println!(
            "Shared-Bank Looped MES-KV grad check: dbeta={:.4}, dv={:.4}, dk={:.4}, dq0={:.4}, dq1={:.4}",
            cos_b, cos_v, cos_k, cos_q0, cos_q1
        );
    assert!(
        cos_b > 0.95,
        "shared dbeta cosine sim too low: {:.4}",
        cos_b
    );
    assert!(cos_v > 0.98, "shared dv cosine sim too low: {:.4}", cos_v);
    assert!(cos_k > 0.90, "shared dk cosine sim too low: {:.4}", cos_k);
    assert!(
        cos_q0 > 0.95,
        "shared dq0 cosine sim too low: {:.4}",
        cos_q0
    );
    assert!(
        cos_q1 > 0.95,
        "shared dq1 cosine sim too low: {:.4}",
        cos_q1
    );
}

#[cfg(feature = "cuda")]
#[test]
fn test_mes_key_shift_grad_check() {
    let _cuda_guard = super::cuda_test_lock();
    let (batch, seq_len, n_heads, head_dim) = (2usize, 16usize, 4usize, 32usize);
    let kv_n = batch * seq_len * n_heads * head_dim;
    let bl_n = batch * seq_len * n_heads;
    let mut seed = 13579u64;
    let mut randf = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
    };
    let k_h: Vec<f32> = (0..kv_n).map(|_| randf()).collect();
    let q_h: Vec<f32> = (0..kv_n).map(|_| randf()).collect();
    let s_h: Vec<f32> = (0..bl_n).map(|_| randf() * 2.0).collect();
    let dout_h: Vec<f32> = (0..kv_n).map(|_| randf()).collect();

    let k_d = Buf::from_slice(&k_h);
    let q_d = Buf::from_slice(&q_h);
    let s_d = Buf::from_slice(&s_h);
    let dout_d = Buf::from_slice(&dout_h);
    let mut dk_d = Buf::zeros(kv_n);
    let mut dq_d = Buf::zeros(kv_n);
    let ds_d = mes_key_shift_bwd(
        &k_d, &q_d, &s_d, &dout_d, &mut dk_d, &mut dq_d, batch, seq_len, n_heads, head_dim,
    );
    let dk_h = dk_d.to_vec();
    let dq_h = dq_d.to_vec();
    let ds_h = ds_d.to_vec();

    let eval_loss = |kh: &[f32], qh: &[f32], sh: &[f32]| -> f64 {
        let ko = mes_key_shift_fwd(
            &Buf::from_slice(kh),
            &Buf::from_slice(qh),
            &Buf::from_slice(sh),
            batch,
            seq_len,
            n_heads,
            head_dim,
        )
        .to_vec();
        ko.iter()
            .zip(dout_h.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum()
    };
    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let dot: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum();
        let na: f64 = a
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = b
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        (dot / (na * nb + 1e-12)) as f32
    };

    let eps = 1e-3f32;
    let (mut num_k, mut ana_k) = (Vec::new(), Vec::new());
    let (mut num_q, mut ana_q) = (Vec::new(), Vec::new());
    for idx in (0..kv_n).step_by(37) {
        let mut kp = k_h.clone();
        kp[idx] += eps;
        let mut km = k_h.clone();
        km[idx] -= eps;
        num_k.push(
            ((eval_loss(&kp, &q_h, &s_h) - eval_loss(&km, &q_h, &s_h)) / (2.0 * eps as f64)) as f32,
        );
        ana_k.push(dk_h[idx]);
        let mut qp = q_h.clone();
        qp[idx] += eps;
        let mut qm = q_h.clone();
        qm[idx] -= eps;
        num_q.push(
            ((eval_loss(&k_h, &qp, &s_h) - eval_loss(&k_h, &qm, &s_h)) / (2.0 * eps as f64)) as f32,
        );
        ana_q.push(dq_h[idx]);
    }
    let (mut num_s, mut ana_s) = (Vec::new(), Vec::new());
    for idx in (0..bl_n).step_by(3) {
        let mut sp = s_h.clone();
        sp[idx] += eps;
        let mut sm = s_h.clone();
        sm[idx] -= eps;
        num_s.push(
            ((eval_loss(&k_h, &q_h, &sp) - eval_loss(&k_h, &q_h, &sm)) / (2.0 * eps as f64)) as f32,
        );
        ana_s.push(ds_h[idx]);
    }
    let cos_k = cos_sim(&num_k, &ana_k);
    let cos_q = cos_sim(&num_q, &ana_q);
    let cos_s = cos_sim(&num_s, &ana_s);
    println!(
        "MES-KV key_shift grad check cosine sim: dk={:.6}, dq={:.6}, dshift={:.6}",
        cos_k, cos_q, cos_s
    );
    assert!(
        cos_k > 0.999,
        "key_shift dk cosine sim too low: {:.6}",
        cos_k
    );
    assert!(
        cos_q > 0.999,
        "key_shift dq cosine sim too low: {:.6}",
        cos_q
    );
    assert!(
        cos_s > 0.999,
        "key_shift dshift cosine sim too low: {:.6}",
        cos_s
    );
}

#[test]
fn test_sdpa_flash64_grad_check() {
    let _cuda_guard = super::cuda_test_lock();
    let (batch, seq_len, n_heads, head_dim) = (2, 192, 2, 64);
    let n = batch * seq_len * n_heads * head_dim;
    let mut seed: u64 = 123456789;
    let mut randf = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((seed >> 32) as f32) / (u32::MAX as f32 / 2.0)) - 1.0
    };
    let q_h: Vec<f32> = (0..n).map(|_| randf() * 0.8).collect();
    let k_h: Vec<f32> = (0..n).map(|_| randf() * 0.8).collect();
    let v_h: Vec<f32> = (0..n).map(|_| randf() * 0.8).collect();
    let dout_h: Vec<f32> = (0..n).map(|_| randf() * 0.8).collect();

    let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
        let dot: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum();
        let na: f64 = a
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = b
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        (dot / (na * nb + 1e-12)) as f32
    };

    for win in [None, Some(128)] {
        let q = Buf::from_slice(&q_h);
        let k = Buf::from_slice(&k_h);
        let v = Buf::from_slice(&v_h);
        let dout = Buf::from_slice(&dout_h);
        let (o, lse) =
            online_sdpa_fwd_lse_batched(&q, &k, &v, batch, seq_len, n_heads, head_dim, win);
        let (dq, dk, dv) = online_sdpa_backward_batched(
            &q, &k, &v, &o, &dout, &lse, batch, seq_len, n_heads, head_dim, win,
        );
        let (o_h, lse_h, dq_h, dk_h, dv_h) = (
            o.to_vec(),
            lse.to_vec(),
            dq.to_vec(),
            dk.to_vec(),
            dv.to_vec(),
        );

        // Exact FP64 CPU reference for O, LSE, dQ, dK, dV
        let scale = 1.0f64 / (head_dim as f64).sqrt();
        let mut o_ref = vec![0.0f32; n];
        let mut lse_ref = vec![0.0f32; batch * seq_len * n_heads];
        let mut dq_ref = vec![0.0f32; n];
        let mut dk_ref = vec![0.0f32; n];
        let mut dv_ref = vec![0.0f32; n];
        for b in 0..batch {
            for h in 0..n_heads {
                for i in 0..seq_len {
                    let k_lo = win.map(|w| (i + 1).saturating_sub(w)).unwrap_or(0);
                    let qi = ((b * seq_len + i) * n_heads + h) * head_dim;
                    let mut scores = vec![0.0f64; i + 1 - k_lo];
                    let mut mx = f64::NEG_INFINITY;
                    for j in k_lo..=i {
                        let kj = ((b * seq_len + j) * n_heads + h) * head_dim;
                        let mut dot = 0.0f64;
                        for d in 0..head_dim {
                            dot += q_h[qi + d] as f64 * k_h[kj + d] as f64;
                        }
                        let sc = dot * scale;
                        scores[j - k_lo] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum_e += *s;
                    }
                    lse_ref[(b * seq_len + i) * n_heads + h] = (mx + sum_e.ln()) as f32;
                    let mut d_i = 0.0f64;
                    for d in 0..head_dim {
                        let mut acc = 0.0f64;
                        for j in k_lo..=i {
                            let vj = ((b * seq_len + j) * n_heads + h) * head_dim;
                            acc += (scores[j - k_lo] / sum_e) * v_h[vj + d] as f64;
                        }
                        o_ref[qi + d] = acc as f32;
                        d_i += acc * dout_h[qi + d] as f64;
                    }
                    for j in k_lo..=i {
                        let kj = ((b * seq_len + j) * n_heads + h) * head_dim;
                        let p = scores[j - k_lo] / sum_e;
                        let mut dp = 0.0f64;
                        for d in 0..head_dim {
                            dp += dout_h[qi + d] as f64 * v_h[kj + d] as f64;
                            dv_ref[kj + d] += (p * dout_h[qi + d] as f64) as f32;
                        }
                        let ds = scale * p * (dp - d_i);
                        for d in 0..head_dim {
                            dq_ref[qi + d] += (ds * k_h[kj + d] as f64) as f32;
                            dk_ref[kj + d] += (ds * q_h[qi + d] as f64) as f32;
                        }
                    }
                }
            }
        }
        let co = cos_sim(&o_ref, &o_h);
        let cl = cos_sim(&lse_ref, &lse_h);
        let cq = cos_sim(&dq_ref, &dq_h);
        let ck = cos_sim(&dk_ref, &dk_h);
        let cv = cos_sim(&dv_ref, &dv_h);
        println!(
            "SDPA Flash64 ({:?}) vs FP64 ref: o={:.6}, lse={:.6}, dq={:.6}, dk={:.6}, dv={:.6}",
            win, co, cl, cq, ck, cv
        );
        assert!(
            co > 0.9999,
            "SDPA Flash64 ({:?}) o cos too low: {:.6}",
            win,
            co
        );
        assert!(
            cl > 0.9999,
            "SDPA Flash64 ({:?}) lse cos too low: {:.6}",
            win,
            cl
        );
        assert!(
            cq > 0.999,
            "SDPA Flash64 ({:?}) dq cos too low: {:.6}",
            win,
            cq
        );
        assert!(
            ck > 0.999,
            "SDPA Flash64 ({:?}) dk cos too low: {:.6}",
            win,
            ck
        );
        assert!(
            cv > 0.999,
            "SDPA Flash64 ({:?}) dv cos too low: {:.6}",
            win,
            cv
        );
    }
}
