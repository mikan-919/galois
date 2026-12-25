//! Exact CUDA Per-Phase Profiler for `Galois-03` (`src/03/galois_03/profile.rs`).
//!
//! Synchronizes CUDA before/after every sub-phase and tracks `g_live_pool_bytes` / `g_free_pool_bytes`
//! to isolate compute time, host-device sync stalls, and device slab pool eviction churn.

use std::fs::File;
use std::io::Read;
use std::time::Instant;

use crate::backend::{self, Buf};

use super::super::bi_uice::ffi as bi_ffi;
use super::super::bi_uice::mask_sched::BI_MAX_W_BLK;
use super::super::galois_02::blocks::{shift_right_per_seq, shift_right_per_seq_bwd};
use super::super::galois_02::cutter::TreeBatch;
use super::super::galois_02::ffi::{self as g02_ffi, TreeBatchDev};
use super::super::galois_02::spec::resolve_preset;
use super::super::gopa::ffi as gopa_ffi;
use super::super::gopa::sigreg::{compute_dual_sigreg_loss_ex, SIGREG_NUM_DIRS};
use super::model::Galois03Model;
use super::parallel_surface::WordByteCanvasBatch;
use super::spec::Galois03Config;
use super::trunk::{sample_word_geodesic_corruption, ArlExecPolicy, WordBlockLayout};

#[cfg(feature = "cuda")]
extern "C" {
    static g_live_pool_bytes: usize;
    static g_free_pool_bytes: usize;
}

fn pool_mib() -> (f64, f64) {
    #[cfg(feature = "cuda")]
    unsafe {
        (
            (g_live_pool_bytes as f64) / 1048576.0,
            (g_free_pool_bytes as f64) / 1048576.0,
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        (0.0, 0.0)
    }
}

fn load_real_chunks(seq_bytes: usize, count: usize) -> Vec<Vec<u8>> {
    let candidates = [
        "data/galois_03/s1a_pretrain_16g_train.utf8",
        "data/flagship/galois02_high_density_mix_train.utf8",
        "data/flagship/fineweb2_ja_train.utf8",
    ];
    let want_raw = (seq_bytes + 64) * (count + 4);
    for p in &candidates {
        if let Ok(mut f) = File::open(p) {
            let mut raw = vec![0u8; want_raw];
            let mut got = 0usize;
            while got < want_raw {
                match f.read(&mut raw[got..]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => got += n,
                }
            }
            raw.truncate(got);
            if raw.len() >= seq_bytes * 2 {
                let mut out = Vec::with_capacity(count);
                let mut pos = 0usize;
                while out.len() < count {
                    if pos + seq_bytes + 16 >= raw.len() {
                        pos = 0;
                    }
                    while pos < raw.len() && (raw[pos] & 0xC0) == 0x80 {
                        pos += 1;
                    }
                    let mut end = (pos + seq_bytes).min(raw.len());
                    while end > pos && end < raw.len() && (raw[end] & 0xC0) == 0x80 {
                        end -= 1;
                    }
                    if end > pos + 64 {
                        out.push(raw[pos..end].to_vec());
                    }
                    pos = end.max(pos + 64);
                }
                return out;
            }
        }
    }
    let fb = "日本語の階層型自己同期バイト表現とSpin(4)多様体上の多モード軌道計画を統合した第3世代言語モデル。\n"
        .repeat(64)
        .into_bytes();
    (0..count)
        .map(|_| fb[..seq_bytes.min(fb.len())].to_vec())
        .collect()
}

fn sync_ms(t0: Instant) -> f64 {
    backend::sync();
    t0.elapsed().as_secs_f64() * 1000.0
}

pub fn run_g03_profile(preset: &str, seq_bytes: usize) {
    backend::set_tf32(true);
    let spec = resolve_preset(preset);
    let cfg = Galois03Config::from_spec(spec);
    let bd = cfg.breakdown();
    let (live0, free0) = pool_mib();
    let mut model = Galois03Model::new(cfg, 20261221);
    backend::sync();
    let (live_init, free_init) = pool_mib();

    println!("==========================================================================================================");
    println!(
        "  Galois-03 Exact CUDA Per-Phase Profiler | preset={} | unique={:.2}M | eff(R=3)={:.2}M | seq_bytes={}",
        spec.name,
        (bd.unique_total_params as f64) / 1e6,
        (bd.effective_total_params as f64) / 1e6,
        seq_bytes
    );
    println!(
        "  Pool pre-model: live={:.1} MiB free={:.1} MiB | post-model(w,g,m,v): live={:.1} MiB free={:.1} MiB",
        live0, free0, live_init, free_init
    );
    println!("==========================================================================================================");

    let chunks = load_real_chunks(seq_bytes, 64);
    let batch2: Vec<&[u8]> = vec![&chunks[0], &chunks[1]];
    let batch4: Vec<&[u8]> = vec![&chunks[0], &chunks[1], &chunks[2], &chunks[3]];

    // Warmup 1 joint micro-step at 2 x seq_bytes so BF16 weight caches & cuBLAS handles initialize
    model.zero_grad();
    let _ = model.run_batch_causal_gopa_adaptive_step(&batch2, 3, 1, 1001, 0.10, false);
    let _ = model.run_batch_biblock(
        &batch2,
        2002,
        true,
        true,
        Some(false),
        Some(false),
        None,
        None,
        None,
    );
    let _ = model.step_rc_muon_adamw(1, 3.0e-4, 0.05, 1.0);
    backend::sync();
    let (live_warm, free_warm) = pool_mib();
    println!(
        "  Post-warmup(2x{}B): pool live={:.1} MiB free={:.1} MiB",
        seq_bytes, live_warm, free_warm
    );

    // -------------------------------------------------------------------------
    // 1. Fine-grained sub-phase breakdown of Causal Mode A (2 x 1024B, R=3)
    // -------------------------------------------------------------------------
    {
        model.zero_grad();
        backend::sync();
        let t_tb = Instant::now();
        let tb = TreeBatch::from_sequences(&batch2);
        let tdev = TreeBatchDev::upload(&tb);
        let ms_tb = sync_ms(t_tb);

        let t_bwl = Instant::now();
        let (x_byte_left, w_left, bw_l_opt) = model.byte_wing.forward_left(&tb, &tdev, true);
        let ms_bwl = sync_ms(t_bwl);

        let pol_adapt = ArlExecPolicy::DualAdaptiveBudget {
            r_max: 3,
            tau_target: model.cfg.arl_tau_target,
        };
        let t_arl_adapt = Instant::now();
        let (e_true, z_prev, y_hist, w_max, arl_tp_opt, arl_telem) = model
            .trunk
            .forward_arl_trajectory(&w_left, &tb, &tdev, &pol_adapt, true, false, false);
        let ms_arl_adapt = sync_ms(t_arl_adapt);

        let pol_unthr = ArlExecPolicy::DualUnthrottled {
            r_loops: 3,
            use_compaction: false,
        };
        let t_arl_unthr = Instant::now();
        let _ = model
            .trunk
            .forward_arl_trajectory(&w_left, &tb, &tdev, &pol_unthr, false, false, false);
        let ms_arl_unthr_fwd_only = sync_ms(t_arl_unthr);

        let t_ro = Instant::now();
        let (cg_m, ro_tp_opt) = model.trunk.project_gopa_readout(
            y_hist.last().unwrap(),
            &e_true,
            &z_prev,
            w_max,
            &tb,
            &tdev,
            model.cfg.tau_op,
            model.cfg.hard_1hot_mode,
            model.cfg.lambda_op,
            model.cfg.lambda_bal,
            model.cfg.lambda_sig,
            &model.sigreg_dirs_d3,
            SIGREG_NUM_DIRS,
            None,
            true,
            true,
            false,
            &arl_telem,
        );
        let ms_ro = sync_ms(t_ro);

        let t_bwr = Instant::now();
        let (_, bw_r_opt) = model.byte_wing.forward_right_loss_ex(
            &x_byte_left,
            &w_left,
            &cg_m.z_word_d2,
            &cg_m.z_byte_slot_d2,
            &tb,
            &tdev,
            3333,
            0.10,
            true,
            true,
        );
        let _ = g02_ffi::read_last_nll();
        let ms_bwr = sync_ms(t_bwr);

        let bw_l = bw_l_opt.unwrap();
        let bw_r = bw_r_opt.unwrap();
        let ro_tp = ro_tp_opt.unwrap();
        let arl_tp = arl_tp_opt.unwrap();

        let t_bw_bwd_r = Instant::now();
        let (dzw, dzs, dw_l_r, dx_skip) =
            model
                .byte_wing
                .backward_right(&bw_l.w_left, &bw_r, &tb, &tdev);
        let ms_bw_bwd_r = sync_ms(t_bw_bwd_r);

        let t_ro_bwd = Instant::now();
        let (dy_m, dz_prev_op, de_sig) = model
            .trunk
            .backward_gopa_readout(&dzw, &dzs, &ro_tp, &tb, &tdev);
        let ms_ro_bwd = sync_ms(t_ro_bwd);

        let t_arl_bwd = Instant::now();
        let mut dy_at_loops: Vec<Option<Buf>> = (0..y_hist.len()).map(|_| None).collect();
        *dy_at_loops.last_mut().unwrap() = Some(dy_m);
        let dw_l_trk = model.trunk.backward_arl_loops_owned(
            &dy_at_loops,
            &dz_prev_op,
            &de_sig,
            &bw_l.w_left,
            arl_tp,
            &tb,
        );
        let ms_arl_bwd = sync_ms(t_arl_bwd);

        let t_bw_bwd_l = Instant::now();
        let dw_l_tot = backend::axpy(&dw_l_r, &dw_l_trk, 1.0);
        model
            .byte_wing
            .backward_left(&dw_l_tot, &dx_skip, &bw_l, &tb, &tdev);
        let ms_bw_bwd_l = sync_ms(t_bw_bwd_l);

        let (lv, fr) = pool_mib();
        println!(
            "\n  [A. Causal Sub-Phases @ 2x{}B (nw={})] pool live={:.1} free={:.1} MiB:",
            seq_bytes, tb.total_words, lv, fr
        );
        println!(
            "    TreeBatch upload: {:6.2} ms | ByteWing.left fwd: {:6.2} ms | ARL Trunk fwd(Adapt): {:6.2} ms (Unthr no-tape: {:6.2} ms)",
            ms_tb, ms_bwl, ms_arl_adapt, ms_arl_unthr_fwd_only
        );
        println!(
            "    GOPA Readout fwd: {:6.2} ms | ByteWing.right fwd:{:6.2} ms | ByteWing.right bwd:   {:6.2} ms",
            ms_ro, ms_bwr, ms_bw_bwd_r
        );
        println!(
            "    GOPA Readout bwd: {:6.2} ms | ARL Trunk bwd:     {:6.2} ms | ByteWing.left bwd:    {:6.2} ms | SUM = {:6.2} ms",
            ms_ro_bwd,
            ms_arl_bwd,
            ms_bw_bwd_l,
            ms_tb + ms_bwl + ms_arl_adapt + ms_ro + ms_bwr + ms_bw_bwd_r + ms_ro_bwd + ms_arl_bwd + ms_bw_bwd_l
        );
    }

    // -------------------------------------------------------------------------
    // 2. Fine-grained sub-phase breakdown of BiBlock Mode B (2 x 1024B)
    // -------------------------------------------------------------------------
    {
        model.zero_grad();
        backend::sync();
        let d3 = model.cfg.base.d3;
        let b_q = d3 / 4;
        let k_hyp = model.cfg.k_hyp;
        let w_blk = model.cfg.w_blk.clamp(1, BI_MAX_W_BLK);
        let fast_bf16 = backend::is_fast_gemm();

        let t0 = Instant::now();
        let tb = TreeBatch::from_sequences(&batch2);
        let tdev = TreeBatchDev::upload(&tb);
        let nw = tb.total_words;
        let (_xl, w_left, bw_l_opt) = model.byte_wing.forward_left(&tb, &tdev, true);
        let (e_true, u_word_raw) = model.trunk.encode_word_fibers(&w_left, nw);
        let z_bos_sph = model.trunk.z_bos_spherical();
        let layout = WordBlockLayout::from_tree_batch(&tb, w_blk);
        let n_rows_canvas = layout.n_blks_tot * w_blk;
        let (e_target_canvas_sg, f_init_buf) = bi_ffi::pack_canvas_and_finit_gpu(
            &e_true,
            &z_bos_sph,
            &layout.flat_to_slot_dev,
            &layout.blk_valid_dev,
            nw,
            tb.batch_size,
            layout.blks_per_seq,
            w_blk,
            d3,
        );
        let ms_bi_enc = sync_ms(t0);

        let t1 = Instant::now();
        let (past_bank_snaps, _) =
            model
                .trunk
                .build_readonly_past_word_banks(&e_target_canvas_sg, &layout, None, false);
        let ms_bi_bank = sync_ms(t1);

        let t2 = Instant::now();
        let mu_sph_buf = model.trunk.mask_anchors.mu_spherical();
        let corr = sample_word_geodesic_corruption(
            &e_target_canvas_sg,
            &mu_sph_buf,
            &layout,
            d3,
            4444,
            0.0,
            None,
            Some(false),
        );
        let ms_bi_corr = sync_ms(t2);

        let t_teach = Instant::now();
        let (_zd0, eh0, lg0, _cf0, _) = model.trunk.forward_biblock_sweep_gpu(
            &corr.z_corrupt,
            &corr.c_init,
            &corr.t_buf,
            &corr.d_buf,
            None,
            &past_bank_snaps,
            Some(&f_init_buf),
            None,
            Some(&layout.blk_valid_dev),
            layout.n_blks_tot,
            w_blk,
            0,
            fast_bf16,
            false,
        );
        let pi0 = bi_ffi::turbo_mode_softmax_gpu(&lg0, n_rows_canvas, k_hyp);
        let (z_sc, _) = model.trunk.op_head.select_fiber_fwd(
            &eh0,
            &pi0,
            n_rows_canvas,
            false,
            model.cfg.tau_op,
            false,
        );
        let ms_bi_1teach = sync_ms(t_teach);

        let t3 = Instant::now();
        let (_z_damped, e_hat_khyp, mode_logits, conf_logits, bi_tp_opt) =
            model.trunk.forward_biblock_sweep_gpu(
                &corr.z_corrupt,
                &corr.c_init,
                &corr.t_buf,
                &corr.d_buf,
                Some(&z_sc),
                &past_bank_snaps,
                Some(&f_init_buf),
                None,
                Some(&layout.blk_valid_dev),
                layout.n_blks_tot,
                w_blk,
                1,
                fast_bf16,
                true,
            );
        let (_, _, _pi_c, resp_c, rev_grads_opt) = gopa_ffi::mixture_loss_fwd_bwd_ex(
            &e_hat_khyp,
            &e_target_canvas_sg,
            &mode_logits,
            Some(&corr.loss_weight_mask),
            model.cfg.tau_op,
            model.cfg.lambda_bal,
            model.cfg.lambda_rev,
            true,
            false,
            n_rows_canvas,
            k_hyp,
            d3,
        );
        let mode_w = bi_ffi::turbo_mode_one_hot_gpu(&resp_c, 0.0, 0, n_rows_canvas, k_hyp);
        let (z_sel_canvas, sel_tp_opt) = model.trunk.op_head.select_fiber_fwd(
            &e_hat_khyp,
            &mode_w,
            n_rows_canvas,
            false,
            model.cfg.tau_op,
            true,
        );
        let (_, _, dconf_opt) = bi_ffi::conf_bce_fwd_bwd(
            &z_sel_canvas,
            &e_target_canvas_sg,
            &conf_logits,
            Some(&corr.valid_slot_mask),
            model.cfg.delta_ok,
            model.cfg.lambda_conf,
            true,
            n_rows_canvas,
            d3,
        );
        let ms_bi_sweep_fwd = sync_ms(t3);

        let t4 = Instant::now();
        let z_surf_buf = bi_ffi::gather_z_surf_fwd_gpu(
            &z_sel_canvas,
            &e_true,
            &corr.loss_weight_mask,
            &layout.flat_to_slot_dev,
            nw,
            d3,
        );
        let z_prev_surf = shift_right_per_seq(&z_surf_buf, &z_bos_sph, &tb.seq_word_offs, d3);
        let (wba, wbb) =
            WordByteCanvasBatch::build_complementary_pair(&tb, 5555, model.cfg.p_mask_seam_prefix3);
        let (len_logits32, logits_a, surf_tp_opt) = model.parallel_surface.forward_train_compact(
            &z_prev_surf,
            &z_surf_buf,
            &wba,
            tb.batch_size,
            layout.blks_per_seq,
            w_blk,
            true,
        );
        let stp = surf_tp_opt.unwrap();
        let (logits_b, tp_b_opt) = model.parallel_surface.forward_canvas_compact(
            &wbb,
            &stp.z_subslots,
            &stp.z_global,
            true,
        );
        let tp_b = tp_b_opt.unwrap();
        let (_, _, dlen_opt) = bi_ffi::len32_ce_fwd_bwd(
            &len_logits32,
            &wba.word_lens_dev,
            None,
            model.cfg.lambda_len,
            true,
            nw,
        );
        let norm_tot = tb.total_bytes.max(1);
        let (_, dlog_a_opt) = bi_ffi::masked_byte_ce_fwd_bwd(
            &logits_a,
            &wba.compact_targets_u8_dev,
            &wba.compact_weights_buf,
            model.cfg.lambda_byte_diff,
            Some(norm_tot),
            true,
            wba.n_act_pad,
        );
        let (_, dlog_b_opt) = bi_ffi::masked_byte_ce_fwd_bwd(
            &logits_b,
            &wbb.compact_targets_u8_dev,
            &wbb.compact_weights_buf,
            model.cfg.lambda_byte_diff,
            Some(norm_tot),
            true,
            wbb.n_act_pad,
        );
        let (dz_prev_s, mut dz_cur_s) = model.parallel_surface.backward_train_compact(
            dlen_opt.as_ref().unwrap(),
            dlog_a_opt.as_ref().unwrap(),
            &wba,
            Some((&wbb, dlog_b_opt.as_ref().unwrap(), &tp_b)),
            tb.batch_size,
            &stp,
        );
        let mut dz_bos_sph = Buf::zeros(d3);
        let dz_from_shift =
            shift_right_per_seq_bwd(&dz_prev_s, &mut dz_bos_sph, &tb.seq_word_offs, d3);
        dz_cur_s = backend::axpy(&dz_cur_s, &dz_from_shift, 1.0);
        let mut de_true_tot = Buf::zeros(nw * d3);
        let mut dz_sig_s = Buf::zeros(nw * d3);
        let _ = compute_dual_sigreg_loss_ex(
            &e_true,
            &z_surf_buf,
            &model.sigreg_dirs_d3,
            None,
            model.cfg.lambda_sig,
            Some(&mut de_true_tot),
            Some(&mut dz_sig_s),
            false,
            nw,
            d3,
            SIGREG_NUM_DIRS,
        );
        dz_cur_s = backend::axpy(&dz_cur_s, &dz_sig_s, 1.0);
        let mut dz_sel_c = Buf::zeros(n_rows_canvas * d3);
        let ms_bi_surf = sync_ms(t4);

        let t5 = Instant::now();
        let (dz_sel_g, de_true_g) = bi_ffi::scatter_dz_surf_bwd_gpu(
            &dz_cur_s,
            &corr.loss_weight_mask,
            &layout.flat_to_slot_dev,
            nw,
            n_rows_canvas,
            d3,
        );
        dz_sel_c = backend::axpy(&dz_sel_c, &dz_sel_g, 1.0);
        de_true_tot = backend::axpy(&de_true_tot, &de_true_g, 1.0);
        let (mut de_hat_rev, mut dlogits_rev) = rev_grads_opt.unwrap();
        model.trunk.op_head.select_fiber_bwd_gpu(
            &dz_sel_c,
            &e_hat_khyp,
            None,
            sel_tp_opt.as_ref().unwrap(),
            &mut de_hat_rev,
            &mut dlogits_rev,
            n_rows_canvas,
        );
        let dz_corrupt = model.trunk.backward_biblock_sweep(
            None,
            &de_hat_rev,
            &dlogits_rev,
            dconf_opt.as_ref().unwrap(),
            &past_bank_snaps,
            Some(&f_init_buf),
            None,
            Some(&layout.blk_valid_dev),
            1,
            bi_tp_opt.as_ref().unwrap(),
        );
        let (_, dmu_opt) = bi_ffi::slerp2_bwd(
            &e_target_canvas_sg,
            &corr.mu_canvas,
            &corr.t_buf,
            &dz_corrupt,
            false,
            true,
            n_rows_canvas,
            b_q,
        );
        let _ = dmu_opt;
        let du_word = gopa_ffi::sphere2_norm_bwd(&u_word_raw, &de_true_tot, nw * b_q);
        let dw_left = backend::linear_backward(
            &du_word,
            &w_left,
            &model.trunk.w_word_in.w,
            &mut model.trunk.w_word_in.g,
            nw,
            model.cfg.base.d2,
            d3,
        );
        let zero_skip = Buf::zeros(tb.total_bytes * model.cfg.base.d2);
        model
            .byte_wing
            .backward_left(&dw_left, &zero_skip, &bw_l_opt.unwrap(), &tb, &tdev);
        let ms_bi_bwd = sync_ms(t5);

        let (lv, fr) = pool_mib();
        println!(
            "\n  [B. BiBlock Sub-Phases @ 2x{}B (nw={}, canvas={}, actA={}, actB={})] pool live={:.1} free={:.1} MiB:",
            seq_bytes, nw, n_rows_canvas, wba.n_act_pad, wbb.n_act_pad, lv, fr
        );
        println!(
            "    ByteWing.left+Pack:{:6.2} ms | PastBank Snap:     {:6.2} ms | Geodesic Corrupt:     {:6.2} ms",
            ms_bi_enc, ms_bi_bank, ms_bi_corr
        );
        println!(
            "    1x Teacher Sweep:  {:6.2} ms | Main Sweep fwd:    {:6.2} ms | Dual-Mask Surface:    {:6.2} ms",
            ms_bi_1teach, ms_bi_sweep_fwd, ms_bi_surf
        );
        println!(
            "    Sweep+ByteWing bwd:{:6.2} ms | SUM (with 1-teach) = {:6.2} ms",
            ms_bi_bwd,
            ms_bi_enc
                + ms_bi_bank
                + ms_bi_corr
                + ms_bi_1teach
                + ms_bi_sweep_fwd
                + ms_bi_surf
                + ms_bi_bwd
        );
    }

    // -------------------------------------------------------------------------
    // 3. Macro Calls Comparison: 2x1024 vs 4x1024 + GradAccum + Optimizer
    // -------------------------------------------------------------------------
    println!("\n  [C. Macro Phase Timings & Pool Behavior]:");
    for &(bsz_label, ref sl) in &[("2x seq", &batch2[..]), ("4x seq", &batch4[..])] {
        // Causal Adaptive (non-oracle: step=1)
        model.zero_grad();
        backend::sync();
        let t0 = Instant::now();
        let _ = model.run_batch_causal_gopa_adaptive_step(sl, 3, 1, 7001, 0.10, false);
        let ms_c_adapt = sync_ms(t0);
        let (lv_ca, fr_ca) = pool_mib();

        // Causal Unthrottled (zero-D2H router)
        model.zero_grad();
        backend::sync();
        let t1 = Instant::now();
        let _ = model.run_batch_causal_gopa(sl, 3, 7002, 0.10, true, false);
        let ms_c_unthr = sync_ms(t1);

        // Causal Oracle (step=4)
        model.zero_grad();
        backend::sync();
        let t2 = Instant::now();
        let _ = model.run_batch_causal_gopa_adaptive_step(sl, 3, 4, 7004, 0.10, false);
        let ms_c_oracle = sync_ms(t2);
        let (lv_co, fr_co) = pool_mib();

        println!(
            "    {} Causal: Adaptive={:6.2} ms (pool {:.0}/{:.0} MiB) | Unthrottled={:6.2} ms | Oracle(step%4==0)={:6.2} ms (pool {:.0}/{:.0} MiB)",
            bsz_label, ms_c_adapt, lv_ca, fr_ca, ms_c_unthr, ms_c_oracle, lv_co, fr_co
        );
    }

    // BiBlock at 2x seq (0-teach, 1-teach SC, 2-teach Shortcut)
    {
        model.zero_grad();
        backend::sync();
        let t0 = Instant::now();
        let _ = model.run_batch_biblock(
            &batch2,
            8001,
            true,
            true,
            Some(false),
            Some(false),
            None,
            None,
            None,
        );
        let ms_bi0 = sync_ms(t0);

        model.zero_grad();
        backend::sync();
        let t1 = Instant::now();
        let _ = model.run_batch_biblock(
            &batch2,
            8002,
            true,
            true,
            Some(true),
            Some(false),
            None,
            None,
            None,
        );
        let ms_bi1 = sync_ms(t1);

        model.zero_grad();
        backend::sync();
        let t2 = Instant::now();
        let _ = model.run_batch_biblock(
            &batch2,
            8003,
            true,
            true,
            Some(false),
            Some(true),
            None,
            None,
            None,
        );
        let ms_bi2 = sync_ms(t2);
        let (lv_bi, fr_bi) = pool_mib();

        println!(
            "    2x seq BiBlock: 0-teach={:6.2} ms | 1-teach(SC)={:6.2} ms | 2-teach(Shortcut)={:6.2} ms (pool {:.0}/{:.0} MiB)",
            ms_bi0, ms_bi1, ms_bi2, lv_bi, fr_bi
        );
    }

    // Optimizer alone + Zero-VRAM In-Place E2E Throughput Benchmarks
    {
        backend::clear_pool();
        backend::sync();
        let t_opt = Instant::now();
        let _ = model.step_rc_muon_adamw(2, 3.0e-4, 0.05, 1.0);
        let ms_opt = sync_ms(t_opt);
        let (lv_opt, fr_opt) = pool_mib();
        println!(
            "    Optimizer `step_rc_muon_adamw` (chunked MoE + BF16 cache inv): {:6.2} ms (pool {:.0}/{:.0} MiB)",
            ms_opt, lv_opt, fr_opt
        );

        // Apply optimized `train_wsd` ARL invariants (`0% R = 1` + `oracle_period = 16` + `batch = 32` zero-VRAM accum)
        model.trunk.target_occupancy[0] = 1.0;
        if model.trunk.target_occupancy.len() > 1 {
            model.trunk.target_occupancy[1] = 1.0;
        }
        model.cfg.arl_oracle_period = 16;

        // 1. Default Joint K=1 (batch=32, micro=2x16, R=3, 0% R=1, oracle=1/16, zero-VRAM accum)
        println!("\n  [D1. Optimized `train_wsd` Joint K=1 (batch=32, micro=2x16, R=3, oracle=1/16, zero-VRAM accum)]:");
        let mut sum_ms_d1 = 0.0f64;
        let mut sum_b_d1 = 0usize;
        for step in 1..=4 {
            let t_step = Instant::now();
            model.zero_grad();
            let mut step_bytes = 0usize;
            let mut last_cs = Default::default();
            let mut last_adapt = false;
            let r_exec = if step % 16 == 0 { 4 } else { 3 };
            for m in 0..16 {
                let base = (step * 16 + m * 2) % (chunks.len() - 2);
                let sub = [chunks[base].as_slice(), chunks[base + 1].as_slice()];
                let sb: usize = sub.iter().map(|s| s.len()).sum();
                step_bytes += sb;
                let is_last = m == 15;
                let (cs, _bs, is_adapt) = model.run_microbatch_joint_scaled(
                    &sub,
                    r_exec,
                    step,
                    9000 + (step * 32 + m) as u64,
                    0.10,
                    1.0 / 16.0,
                    is_last,
                    false,
                    is_last,
                );
                if is_last {
                    last_cs = cs;
                    last_adapt = is_adapt;
                }
            }
            model.apply_post_step_arl_updates(&last_cs, last_adapt);
            let _ = model.step_rc_muon_adamw(step, 3.0e-4, 0.05, 1.0);
            let ms_tot = sync_ms(t_step);
            if step >= 2 {
                sum_ms_d1 += ms_tot;
                sum_b_d1 += step_bytes;
            }
            let kbs = (step_bytes as f64 / 1024.0) / (ms_tot / 1000.0);
            let tflops = ((bd.causal_gflops_per_byte + bd.biblock_gflops_per_byte)
                * (step_bytes as f64))
                / ms_tot;
            let (lv, fr) = pool_mib();
            println!(
                "    Step {} (R={}, 32KB): {:7.1} ms | {:6.2} KB/s | {:5.2} TFLOPS | pool live={:6.1} MiB free={:6.1} MiB",
                step, r_exec, ms_tot, kbs, tflops, lv, fr
            );
        }
        let kbs_joint_r3 = (sum_b_d1 as f64 / 1024.0) / (sum_ms_d1 / 1000.0);
        println!(
            "    => Sustained Joint K=1 (batch=32, micro=2x16, R=3): {:.2} KB/s ({:.1} ms/32KB step)",
            kbs_joint_r3,
            sum_ms_d1 / 3.0
        );

        // 2. Joint K=2 (--biblock-every 2, batch=32, micro=2x16, R=3)
        println!("\n  [D2. Optimized Joint `--biblock-every 2` (batch=32, micro=2x16, R=3)]:");
        let mut sum_ms_d2 = 0.0f64;
        let mut sum_b_d2 = 0usize;
        for step in 1..=5 {
            let t_step = Instant::now();
            model.zero_grad();
            let mut step_bytes = 0usize;
            let mut last_cs = Default::default();
            let mut last_adapt = false;
            for m in 0..16 {
                let b0 = (step * 16 + m * 2) % (chunks.len() - 2);
                let sub = [chunks[b0].as_slice(), chunks[b0 + 1].as_slice()];
                step_bytes += sub.iter().map(|s| s.len()).sum::<usize>();
                let is_last = m == 15;
                if step % 2 == 0 {
                    let (cs, _bs, is_adapt) = model.run_microbatch_joint_scaled(
                        &sub,
                        3,
                        step,
                        11000 + (step * 32 + m) as u64,
                        0.10,
                        1.0 / 16.0,
                        is_last,
                        false,
                        is_last,
                    );
                    if is_last {
                        last_cs = cs;
                        last_adapt = is_adapt;
                    }
                } else {
                    let (cs, is_adapt) = model.run_batch_causal_gopa_adaptive_step_scaled(
                        &sub,
                        3,
                        step,
                        11500 + (step * 32 + m) as u64,
                        0.10,
                        1.0 / 16.0,
                        is_last,
                        false,
                        is_last,
                    );
                    if is_last {
                        last_cs = cs;
                        last_adapt = is_adapt;
                    }
                }
            }
            model.apply_post_step_arl_updates(&last_cs, last_adapt);
            let _ = model.step_rc_muon_adamw(step, 3.0e-4, 0.05, 1.0);
            let ms_tot = sync_ms(t_step);
            if step >= 2 {
                sum_ms_d2 += ms_tot;
                sum_b_d2 += step_bytes;
            }
            let (lv, fr) = pool_mib();
            println!(
                "    Step {} (bi={:<5}, R=3): {:7.1} ms | {:6.2} KB/s | pool live={:6.1} MiB free={:6.1} MiB",
                step,
                step % 2 == 0,
                ms_tot,
                (step_bytes as f64 / 1024.0) / (ms_tot / 1000.0),
                lv,
                fr
            );
        }
        let kbs_joint_k2 = (sum_b_d2 as f64 / 1024.0) / (sum_ms_d2 / 1000.0);
        println!(
            "    => Sustained Joint K=2 (batch=32, steps 2..=5): {:.2} KB/s ({:.1} ms/32KB step)",
            kbs_joint_k2,
            sum_ms_d2 / 4.0
        );

        // 3. Stage-1 Causal Backbone (`batch=32, micro=4x8`) at R=3 and R=2 (`0% R=1`)
        backend::clear_pool();
        println!(
            "\n  [D3. Stage-1 Causal + GOPA + ARL (`batch=32, micro=4x8, 0% R=1, oracle=1/16`)]:"
        );
        let mut measure_causal_r = |r_loop: usize| -> f64 {
            let mut s_ms = 0.0f64;
            let mut s_b = 0usize;
            for step in 1..=5 {
                let t_step = Instant::now();
                model.zero_grad();
                let mut step_bytes = 0usize;
                let mut last_cs = Default::default();
                let mut last_adapt = false;
                for m in 0..8 {
                    let b0 = (step * 16 + m * 4) % (chunks.len() - 4);
                    let sub = [
                        chunks[b0].as_slice(),
                        chunks[b0 + 1].as_slice(),
                        chunks[b0 + 2].as_slice(),
                        chunks[b0 + 3].as_slice(),
                    ];
                    step_bytes += sub.iter().map(|s| s.len()).sum::<usize>();
                    let is_last = m == 7;
                    let (cs, is_adapt) = model.run_batch_causal_gopa_adaptive_step_scaled(
                        &sub,
                        r_loop,
                        step,
                        12000 + (r_loop * 1000 + step * 16 + m) as u64,
                        0.10,
                        1.0 / 8.0,
                        is_last,
                        false,
                        is_last,
                    );
                    if is_last {
                        last_cs = cs;
                        last_adapt = is_adapt;
                    }
                }
                model.apply_post_step_arl_updates(&last_cs, last_adapt);
                let _ = model.step_rc_muon_adamw(step, 3.0e-4, 0.05, 1.0);
                let ms_tot = sync_ms(t_step);
                if step >= 2 {
                    s_ms += ms_tot;
                    s_b += step_bytes;
                }
                let (lv, fr) = pool_mib();
                let kbs = (step_bytes as f64 / 1024.0) / (ms_tot / 1000.0);
                let r_scale = (4.0 + 6.0 * (r_loop as f64)) / 22.0;
                let tflops = (bd.causal_gflops_per_byte * r_scale * (step_bytes as f64)) / ms_tot;
                println!(
                    "    Causal R={} Step {}: {:7.1} ms | {:6.2} KB/s | {:5.2} TFLOPS | pool live={:6.1} MiB free={:6.1} MiB",
                    r_loop, step, ms_tot, kbs, tflops, lv, fr
                );
            }
            let kbs = (s_b as f64 / 1024.0) / (s_ms / 1000.0);
            println!(
                "    => Sustained Causal R={} (batch=32, micro=4x8): {:.2} KB/s ({:.1} ms/32KB step)",
                r_loop,
                kbs,
                s_ms / 4.0
            );
            kbs
        };
        let kbs_causal_r2 = measure_causal_r(2);
        let kbs_causal_r3 = measure_causal_r(3);

        // 4. Effective End-to-End 1-Day Chinchilla Schedule Summary (`--train-mode graft`)
        //    50% tokens @ Causal R=2 + 35% tokens @ Causal R=3 + 15% tokens @ Joint R=3 (K=1 / K=2)
        let sec_per_kb_graft_k1 = 0.50 / kbs_causal_r2 + 0.35 / kbs_causal_r3 + 0.15 / kbs_joint_r3;
        let kbs_graft_k1 = 1.0 / sec_per_kb_graft_k1;
        let sec_per_kb_graft_k2 = 0.50 / kbs_causal_r2 + 0.35 / kbs_causal_r3 + 0.15 / kbs_joint_k2;
        let kbs_graft_k2 = 1.0 / sec_per_kb_graft_k2;
        let chinchilla_kb = 8.6 * 1024.0 * 1024.0;
        println!(
            "\n  [D4. Two-Stage Graft Schedule (`--train-mode graft`, 0% R=1, BF16+FP32, 8.6 GiB Chinchilla)]:"
        );
        println!(
            "    Graft (K=1 tail): {:6.2} KB/s ({:.2} GiB/day) -> 8.6 GiB Chinchilla in {:.1} hours ({:.2} days)",
            kbs_graft_k1,
            (kbs_graft_k1 * 86400.0) / (1024.0 * 1024.0),
            (chinchilla_kb * sec_per_kb_graft_k1) / 3600.0,
            (chinchilla_kb * sec_per_kb_graft_k1) / 86400.0
        );
        println!(
            "    Graft (K=2 tail): {:6.2} KB/s ({:.2} GiB/day) -> 8.6 GiB Chinchilla in {:.1} hours ({:.2} days)",
            kbs_graft_k2,
            (kbs_graft_k2 * 86400.0) / (1024.0 * 1024.0),
            (chinchilla_kb * sec_per_kb_graft_k2) / 3600.0,
            (chinchilla_kb * sec_per_kb_graft_k2) / 86400.0
        );
    }
}
