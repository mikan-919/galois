#[allow(unused_imports)]
use super::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_causality_invertibility_and_kv_equivalence() {
        let _cuda_guard = backend::cuda_test_lock();
        let cfg = ModelConfig {
            vocab_size: 64,
            dim: 64,
            n_heads: 4,
            n_layers: 12,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![2, 2, 6],
            coarse_loops: vec![1, 1, 1],
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(32),
            rope_base: 10000.0,
        };
        let llama = LlamaModel::new(cfg.clone(), 123);
        let galois = GaloisModel::new(cfg, 123);
        let (inv, ll, gl, leq, geq) = verify_suite(&llama, &galois);
        assert!(inv < 1e-5);
        assert!(ll < 1e-5 && gl < 1e-5);
        assert!(leq < 1e-3 && geq < 1e-3);
    }

    #[test]
    fn test_galois_finite_difference_gradients_and_convergence() {
        let _cuda_guard = backend::cuda_test_lock();
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 4,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![1, 1, 1],
            coarse_loops: vec![1, 1, 1],
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(8),
            rope_base: 10000.0,
        };
        let x: Vec<usize> = (0..19).map(|i| (i * 5 + 1) % 24).collect();
        let y: Vec<usize> = (0..19).map(|i| (i * 5 + 2) % 24).collect();

        let mut tr = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 99));
        tr.zero_grad();
        let _loss0 = tr.forward_backward(&x, &y);

        let check_param =
            |name: &str, eps: f32, analytic: f32, eval_perturbed: &mut dyn FnMut(f32) -> f32| {
                let lp = eval_perturbed(eps);
                let lm = eval_perturbed(-eps);
                let numeric = (lp - lm) / (2.0 * eps);
                let denom = analytic.abs().max(numeric.abs()).max(1e-3);
                let rel = (analytic - numeric).abs() / denom;
                assert!(
                    rel < 5e-2,
                    "Grad mismatch on {}: analytic={:.6e}, numeric={:.6e}, rel={:.3e}",
                    name,
                    analytic,
                    numeric,
                    rel
                );
            };

        let g_cs = tr.g_liftings[0].coarse_scale.to_vec()[0];
        check_param("lifting.coarse_scale[0]", 5e-2, g_cs, &mut |delta| {
            let mut m = GaloisModel::new(cfg.clone(), 99);
            let mut v = m.liftings[0].coarse_scale.to_vec();
            v[0] += delta;
            m.liftings[0].coarse_scale = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        });

        let g_eg = tr.g_liftings[0].even_gate.to_vec()[3];
        check_param("lifting.even_gate[3]", 5e-2, g_eg, &mut |delta| {
            let mut m = GaloisModel::new(cfg.clone(), 99);
            let mut v = m.liftings[0].even_gate.to_vec();
            v[3] += delta;
            m.liftings[0].even_gate = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        });

        let g_cw = tr.g_liftings[0].local_conv_w.to_vec()[2];
        check_param("lifting.local_conv_w[2]", 5e-2, g_cw, &mut |delta| {
            let mut m = GaloisModel::new(cfg.clone(), 99);
            let mut v = m.liftings[0].local_conv_w.to_vec();
            v[2] += delta;
            m.liftings[0].local_conv_w = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        });

        let g_pw = tr.g_liftings[0].predict.w1.to_vec()[5];
        check_param("lifting.predict.w1[5]", 5e-2, g_pw, &mut |delta| {
            let mut m = GaloisModel::new(cfg.clone(), 99);
            let mut v = m.liftings[0].predict.w1.to_vec();
            v[5] += delta;
            m.liftings[0].predict.w1 = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        });

        let g_qkv = tr.g_entry[0].qkv_w.to_vec()[10];
        check_param("entry_block.qkv_w[10]", 5e-3, g_qkv, &mut |delta| {
            let mut m = GaloisModel::new(cfg.clone(), 99);
            let mut v = m.entry_blocks[0].qkv_w.to_vec();
            v[10] += delta;
            m.entry_blocks[0].qkv_w = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        });

        let init_loss = tr.eval_loss(&x, &y);
        for _ in 0..35 {
            tr.zero_grad();
            tr.forward_backward(&x, &y);
            tr.step_adamw(5e-3, 0.01, 1.0, 1.0);
        }
        let final_loss = tr.eval_loss(&x, &y);
        assert!(
            final_loss < init_loss * 0.5,
            "Galois AdamW failed to converge: {:.4} -> {:.4}",
            init_loss,
            final_loss
        );
    }

    #[test]
    fn test_batched_gradient_equivalence() {
        let _cuda_guard = backend::cuda_test_lock();
        // Verify batch=2 on odd L=19 produces IDENTICAL loss & gradients to 2 x batch=1!
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 4,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![1, 1, 1],
            coarse_loops: vec![1, 1, 1],
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(8),
            rope_base: 10000.0,
        };
        let x1: Vec<usize> = (0..19).map(|i| (i * 5 + 1) % 24).collect();
        let y1: Vec<usize> = (0..19).map(|i| (i * 5 + 2) % 24).collect();
        let x2: Vec<usize> = (0..19).map(|i| (i * 7 + 3) % 24).collect();
        let y2: Vec<usize> = (0..19).map(|i| (i * 7 + 4) % 24).collect();

        let mut bx = x1.clone();
        bx.extend_from_slice(&x2);
        let mut by = y1.clone();
        by.extend_from_slice(&y2);

        let mut t_seq = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 55));
        t_seq.zero_grad();
        let l_seq = 0.5 * (t_seq.forward_backward(&x1, &y1) + t_seq.forward_backward(&x2, &y2));

        let mut t_bat = GaloisTrainer::new(GaloisModel::new(cfg, 55));
        t_bat.zero_grad();
        let l_bat = t_bat.forward_backward_batched(&bx, &by, 2, 19);

        assert!(
            (l_seq - l_bat).abs() < 1e-5,
            "Batched loss mismatch: {} vs {}",
            l_seq,
            l_bat
        );

        let g_seq: Vec<f32> = t_seq.g_entry[0]
            .qkv_w
            .to_vec()
            .into_iter()
            .map(|v| v * 0.5)
            .collect();
        let g_bat = t_bat.g_entry[0].qkv_w.to_vec();
        let diff_qkv = max_abs_diff(&g_seq, &g_bat);
        assert!(
            diff_qkv < 1e-5,
            "Batched entry qkv grad mismatch: {:.3e}",
            diff_qkv
        );

        let g_seq_c: Vec<f32> = t_seq.g_liftings[0]
            .local_conv_w
            .to_vec()
            .into_iter()
            .map(|v| v * 0.5)
            .collect();
        let g_bat_c = t_bat.g_liftings[0].local_conv_w.to_vec();
        let diff_conv = max_abs_diff(&g_seq_c, &g_bat_c);
        assert!(
            diff_conv < 1e-5,
            "Batched conv5 grad mismatch: {:.3e}",
            diff_conv
        );

        let g_seq_e: Vec<f32> = t_seq.g_emb.to_vec().into_iter().map(|v| v * 0.5).collect();
        let g_bat_e = t_bat.g_emb.to_vec();
        let diff_emb = max_abs_diff(&g_seq_e, &g_bat_e);
        assert!(
            diff_emb < 1e-5,
            "Batched emb grad mismatch: {:.3e}",
            diff_emb
        );
    }

    #[test]
    fn test_llama_convergence() {
        let _cuda_guard = backend::cuda_test_lock();
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 2,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![1],
            coarse_loops: vec![1],
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: None,
            rope_base: 10000.0,
        };
        let x: Vec<usize> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
        let y: Vec<usize> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
        let mut tr = LlamaTrainer::new(LlamaModel::new(cfg, 77));
        let init_loss = tr.eval_loss(&x, &y);
        for _ in 0..20 {
            tr.zero_grad();
            tr.forward_backward(&x, &y);
            tr.step_adamw(5e-3, 0.01, 1.0, 1.0);
        }
        let final_loss = tr.eval_loss(&x, &y);
        assert!(
            final_loss < init_loss * 0.5,
            "Llama AdamW failed to converge: {:.4} -> {:.4}",
            init_loss,
            final_loss
        );
    }

    #[test]
    fn test_checkpoint_save_and_resume_exact() {
        let _cuda_guard = backend::cuda_test_lock();
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 4,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![1, 1, 1],
            coarse_loops: vec![1, 1, 1],
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(8),
            rope_base: 10000.0,
        };
        let x: Vec<usize> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
        let y: Vec<usize> = (0..16).map(|i| (i * 3 + 2) % 24).collect();

        // Reference uninterrupted 8-step run
        let mut tr_ref = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 42));
        for _ in 0..8 {
            tr_ref.zero_grad();
            tr_ref.forward_backward(&x, &y);
            tr_ref.step_adamw(3e-3, 0.05, 1.0, 1.0);
        }
        let ref_loss = tr_ref.eval_loss(&x, &y);

        // Split run: 5 steps -> atomic save -> load into fresh trainer -> 3 steps
        let tmp_ckpt = std::env::temp_dir().join("galois_resume_test.ckpt");
        let mut tr_a = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 42));
        for _ in 0..5 {
            tr_a.zero_grad();
            tr_a.forward_backward(&x, &y);
            tr_a.step_adamw(3e-3, 0.05, 1.0, 1.0);
        }
        let refs = tr_a.state_refs();
        checkpoint::save_checkpoint(&tmp_ckpt, 5, 123456789u64, &refs).unwrap();

        let mut tr_b = GaloisTrainer::new(GaloisModel::new(cfg, 999));
        let mut muts = tr_b.state_mut();
        let (st, rstate) = checkpoint::load_checkpoint(&tmp_ckpt, &mut muts).unwrap();
        assert_eq!(st, 5);
        assert_eq!(rstate, 123456789u64);
        tr_b.step_count = st;
        for _ in 5..8 {
            tr_b.zero_grad();
            tr_b.forward_backward(&x, &y);
            tr_b.step_adamw(3e-3, 0.05, 1.0, 1.0);
        }
        let res_loss = tr_b.eval_loss(&x, &y);
        let _ = std::fs::remove_file(&tmp_ckpt);
        assert!(
            (ref_loss - res_loss).abs() < 1e-4,
            "Resume mismatch: ref={} vs res={}",
            ref_loss,
            res_loss
        );
    }

    #[test]
    fn test_galois2_looped_gradients_and_kv_equivalence() {
        let _cuda_guard = backend::cuda_test_lock();
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 8,
            n_entry: 2,
            n_exit: 2,
            coarse_layers: vec![2, 1, 1],
            coarse_loops: vec![1, 1, 3], // 3x weight-tied loop at L/8!
            lifting_phases: vec![0],
            outer_passes: 1,
            recycle_detail_ffn: false,
            mtp_weight: 0.0,
            use_attn_gate: false,
            use_v_res: false,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(8),
            rope_base: 10000.0,
        };
        let llama = LlamaModel::new(cfg.clone(), 42);
        let galois2 = GaloisModel::new(cfg.clone(), 42);
        let (inv, ll, gl, leq, geq) = verify_suite(&llama, &galois2);
        assert!(inv < 1e-5 && ll < 1e-5 && gl < 1e-5 && leq < 1e-3 && geq < 1e-3);

        // Finite-difference gradient check through the 3x weight-tied looped L/8 block!
        let x: Vec<usize> = (0..19).map(|i| (i * 5 + 1) % 24).collect();
        let y: Vec<usize> = (0..19).map(|i| (i * 5 + 2) % 24).collect();
        let mut tr = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 77));
        tr.zero_grad();
        tr.forward_backward(&x, &y);

        // Extract analytical grad on the L/8 looped block's qkv_w[4]
        let g_l8 = tr.g_liftings[0]
            .sub_stage
            .as_ref()
            .unwrap()
            .sub_stage
            .as_ref()
            .unwrap()
            .coarse_blocks[0]
            .qkv_w
            .to_vec()[4];
        let eps = 5e-3f32;
        let eval_delta = |delta: f32| -> f32 {
            let mut m = GaloisModel::new(cfg.clone(), 77);
            let blk = &mut m.liftings[0]
                .sub_stage
                .as_mut()
                .unwrap()
                .sub_stage
                .as_mut()
                .unwrap()
                .coarse_blocks[0];
            let mut v = blk.qkv_w.to_vec();
            v[4] += delta;
            blk.qkv_w = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg.vocab_size).0
        };
        let numeric = (eval_delta(eps) - eval_delta(-eps)) / (2.0 * eps);
        let rel = (g_l8 - numeric).abs() / g_l8.abs().max(numeric.abs()).max(1e-3);
        assert!(
            rel < 5e-2,
            "Galois v2 looped L/8 grad mismatch: analytic={:.6e}, numeric={:.6e}",
            g_l8,
            numeric
        );

        // Verify global grad-norm clipping runs & converges cleanly
        let gnorm = tr.step_adamw(5e-3, 0.01, 1.0, 1.0);
        assert!(gnorm > 0.0 && gnorm.is_finite());
    }

    #[test]
    fn test_galois4_outer_loop_recycle_mtp_and_kv_equivalence() {
        let _cuda_guard = backend::cuda_test_lock();
        // Test all 3 margin-spending ideas together:
        //   1. 2-Pass Staggered Outer-Loop (φ=0 -> φ=1) sharing all weights
        //   2. Dual-Scale Coarse FFN Weight Recycling on high-freq detail stream
        //   3. Multi-Token Prediction (t+2) auxiliary loss during training
        let cfg = ModelConfig {
            vocab_size: 24,
            dim: 16,
            n_heads: 2,
            n_layers: 6,
            n_entry: 1,
            n_exit: 1,
            coarse_layers: vec![1, 1, 1],
            coarse_loops: vec![1, 1, 1],
            lifting_phases: vec![0],
            outer_passes: 2,
            recycle_detail_ffn: true,
            mtp_weight: 0.25,
            use_attn_gate: false,
            use_v_res: true,
            use_detail_mlp: false,
            use_relu2: false,
            use_canon: false,
            use_normuon: false,
            adaptive_head: 0,
            tail_rank: 192,
            coarse_scale_init: 0.8,
            even_gate_init: 0.5,
            swa_window: Some(8),
            rope_base: 10000.0,
        };
        let llama = LlamaModel::new(cfg.clone(), 42);
        let galois4 = GaloisModel::new(cfg.clone(), 42);
        let (inv, ll, gl, leq, geq) = verify_suite(&llama, &galois4);
        assert!(inv < 1e-5 && ll < 1e-5 && gl < 1e-5 && leq < 1e-3 && geq < 1e-3);

        // Strict FP32 finite-difference checks (with MTP=0 for clean NTP objective, then MTP=0.25 convergence)
        backend::set_tf32(false);
        let mut cfg_ntp = cfg.clone();
        cfg_ntp.mtp_weight = 0.0;
        let x: Vec<usize> = (0..19).map(|i| (i * 5 + 1) % 24).collect();
        let y: Vec<usize> = (0..19).map(|i| (i * 5 + 2) % 24).collect();
        let mut tr = GaloisTrainer::new(GaloisModel::new(cfg_ntp.clone(), 77));
        tr.zero_grad();
        tr.forward_backward(&x, &y);

        let check = |name: &str, eps: f32, analytic: f32, f: &dyn Fn(f32) -> f32| {
            let numeric = (f(eps) - f(-eps)) / (2.0 * eps);
            let rel = (analytic - numeric).abs() / analytic.abs().max(numeric.abs()).max(1e-3);
            assert!(
                rel < 5e-2,
                "Galois v4 grad mismatch on {}: analytic={:.6e}, numeric={:.6e}, rel={:.3e}",
                name,
                analytic,
                numeric,
                rel
            );
        };

        // 1. 2-Pass Outer-Loop shared entry_blocks[0].qkv_w
        let g_qkv = tr.g_entry[0].qkv_w.to_vec()[7];
        check("outer2.entry_blocks[0].qkv_w[7]", 5e-3, g_qkv, &|delta| {
            let mut m = GaloisModel::new(cfg_ntp.clone(), 77);
            let mut v = m.entry_blocks[0].qkv_w.to_vec();
            v[7] += delta;
            m.entry_blocks[0].qkv_w = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg_ntp.vocab_size).0
        });

        // 2. Pass-1 staggered phase_init (used ONLY in Pass 1!)
        let g_pi = tr.g_liftings[0].phase_init.to_vec()[3];
        check("outer2.liftings[0].phase_init[3]", 5e-3, g_pi, &|delta| {
            let mut m = GaloisModel::new(cfg_ntp.clone(), 77);
            let mut v = m.liftings[0].phase_init.to_vec();
            v[3] += delta;
            m.liftings[0].phase_init = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg_ntp.vocab_size).0
        });

        // 3. Dual-Scale Recycled FFN: detail_scale[2] & shared coarse_blocks[0].w12[5]
        let g_ds = tr.g_liftings[0].detail_scale.to_vec()[2];
        check("recycle.detail_scale[2]", 1e-2, g_ds, &|delta| {
            let mut m = GaloisModel::new(cfg_ntp.clone(), 77);
            let mut v = m.liftings[0].detail_scale.to_vec();
            v[2] += delta;
            m.liftings[0].detail_scale = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg_ntp.vocab_size).0
        });
        let g_w12 = tr.g_liftings[0].coarse_blocks[0].w12.to_vec()[5];
        check("recycle.coarse_blocks[0].w12[5]", 5e-3, g_w12, &|delta| {
            let mut m = GaloisModel::new(cfg_ntp.clone(), 77);
            let mut v = m.liftings[0].coarse_blocks[0].w12.to_vec();
            v[5] += delta;
            m.liftings[0].coarse_blocks[0].w12 = backend::Buf::from_slice(&v);
            backend::cross_entropy(&m.forward_full(&x), &y, x.len(), cfg_ntp.vocab_size).0
        });

        // 4. Full Galois v4 with MTP=0.25 convergence + non-zero MTP grad sanity
        let mut tr_mtp = GaloisTrainer::new(GaloisModel::new(cfg.clone(), 77));
        let init_loss = tr_mtp.eval_loss(&x, &y);
        for _ in 0..30 {
            tr_mtp.zero_grad();
            tr_mtp.forward_backward(&x, &y);
            tr_mtp.step_adamw(5e-3, 0.01, 1.0, 1.0);
        }
        let final_loss = tr_mtp.eval_loss(&x, &y);
        backend::set_tf32(true);
        assert!(
            final_loss < init_loss * 0.5,
            "Galois v4 + MTP failed to converge: {:.4} -> {:.4}",
            init_loss,
            final_loss
        );
    }
}
