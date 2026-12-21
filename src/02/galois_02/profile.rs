//! Exact Stage-by-Stage GPU Micro-Profiler & End-to-End Throughput Benchmark for `Galois-02`.

use std::path::PathBuf;
use std::time::Instant;

use crate::backend;
use crate::model::Rng;

use super::blocks::{clone_buf, pad_ragged_sequences, shift_right_per_seq, unpad_ragged_sequences};
use super::cutter::TreeBatch;
use super::ffi::{self, TreeBatchDev};
use super::model::Galois02Model;
use super::spec::{resolve_preset, MAX_B_PER_WORD};
use super::train_wsd::{step_rc_muon_adamw, RealUtf8Corpus};

pub fn run_profile_cli(args: &[String]) {
    let mut presets = vec!["mini-8m".to_string(), "gate-48m".to_string()];
    let mut batch_size = 16usize;
    let mut seq_bytes = 1024usize;
    let warmup = 5usize;
    let mut iters = 15usize;
    let mut corpus_path = PathBuf::from("data/flagship/galois02_high_density_mix_train.utf8");
    if !corpus_path.exists() {
        corpus_path = PathBuf::from("data/flagship/fineweb2_ja_val.utf8");
    }

    let mut i = 0usize;
    let mut custom_presets = Vec::new();
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                custom_presets.push(args[i + 1].clone());
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().unwrap_or(batch_size);
                i += 2;
            }
            "--seq" if i + 1 < args.len() => {
                seq_bytes = args[i + 1].parse().unwrap_or(seq_bytes);
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().unwrap_or(iters);
                i += 2;
            }
            _ => i += 1,
        }
    }
    if !custom_presets.is_empty() {
        presets = custom_presets;
    }

    // Load first 32 MB of corpus for realistic multi-domain UTF-8 word/macro distributions
    let corpus =
        RealUtf8Corpus::load(&corpus_path, Some(32 * 1024 * 1024)).expect("load profile corpus");

    for p_name in &presets {
        backend::clear_pool();
        let spec = resolve_preset(p_name);
        let r_loops = spec.default_loops;
        let mut model = Galois02Model::new(spec, 20261219);
        let bd = model.breakdown(r_loops);
        let unique_p = model.exact_unique_params();

        println!(
            "\n========================================================================\n\
             [Galois-02 Profiler] Preset `{}` | Unique={:.2}M | Eff(R={})={:.2}M | B={} x {}B\n\
             ========================================================================",
            spec.name,
            unique_p as f64 / 1e6,
            r_loops,
            bd.effective_total as f64 / 1e6,
            batch_size,
            seq_bytes
        );

        let mut rng = Rng::new(42);
        let mut cursor = 0u64;

        // 1. Warmup pool slabs & cuBLAS handles
        for w in 1..=warmup {
            let slices = corpus.sample_random_batch(&mut rng, &mut cursor, batch_size, seq_bytes);
            model.zero_grad();
            let _ = model.forward_backward_batch_with_drop(&slices, r_loops, false, w as u64, 0.25);
            let _ = step_rc_muon_adamw(&mut model, w, 1.0e-3, 0.05, 1.0);
            backend::sync();
        }

        // 2. Measure true asynchronous end-to-end throughput (`iters` consecutive steps, zero mid-step sync)
        let t_e2e = Instant::now();
        let mut last_bpb = 0.0f64;
        for it in 1..=iters {
            let slices = corpus.sample_random_batch(&mut rng, &mut cursor, batch_size, seq_bytes);
            model.zero_grad();
            let st = model.forward_backward_batch_with_drop(
                &slices,
                r_loops,
                false,
                (100 + it) as u64,
                0.25,
            );
            last_bpb = st.bpb;
            let _ = step_rc_muon_adamw(&mut model, warmup + it, 1.0e-3, 0.05, 1.0);
        }
        backend::sync();
        let e2e_s = t_e2e.elapsed().as_secs_f64();
        let ms_per_step = (e2e_s * 1000.0) / (iters as f64);
        let step_bytes = (batch_size * seq_bytes) as f64;
        let kb_per_sec = (step_bytes * (iters as f64) / 1024.0) / e2e_s;
        let tflops = (bd.est_gflops_per_byte * step_bytes * (iters as f64)) / (e2e_s * 1000.0);
        let vram_mb = backend::vram_used_mb();

        // 3. Synchronized stage-by-stage breakdown over 8 steps
        let prof_n = 8usize;
        let mut t_cutter = 0.0f64;
        let mut t_upload = 0.0f64;
        let mut t_zero_g = 0.0f64;
        let mut t_bwl_fwd = 0.0f64;
        let mut t_t3_pre_coda_fwd = 0.0f64;
        let mut t_t3_core_fwd = 0.0f64;
        let mut t_bwr_fwd = 0.0f64;
        let mut t_bwr_bwd = 0.0f64;
        let mut t_t3_bwd = 0.0f64;
        let mut t_bwl_bwd = 0.0f64;
        let mut t_optim = 0.0f64;
        let mut sum_w_max = 0usize;
        let mut sum_nw = 0usize;

        for it in 1..=prof_n {
            let slices = corpus.sample_random_batch(&mut rng, &mut cursor, batch_size, seq_bytes);

            let t0 = Instant::now();
            let tb = TreeBatch::from_sequences(&slices);
            t_cutter += t0.elapsed().as_secs_f64() * 1000.0;
            sum_nw += tb.total_words;

            let t0 = Instant::now();
            let tdev = TreeBatchDev::upload(&tb);
            backend::sync();
            t_upload += t0.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            model.zero_grad();
            backend::sync();
            t_zero_g += t0.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            let (x_byte_left, w_left, bw_l_opt) = model.byte_wing.forward_left(&tb, &tdev, true);
            backend::sync();
            t_bwl_fwd += t0.elapsed().as_secs_f64() * 1000.0;

            // Split WordTrunk forward into Prelude/Unpack vs Looped Core
            let db = model.tier3.d_byte;
            let d3 = model.tier3.d3;
            let nw = tb.total_words;
            let nb = tb.total_bytes;

            let t0 = Instant::now();
            let x_word_raw = backend::linear(&w_left, &model.tier3.w_word_in.w, nw, db, d3);
            let x_word = backend::rmsnorm(&x_word_raw, &model.tier3.norm_word_in.w, nw, d3, 1e-6);
            let x_shifted =
                shift_right_per_seq(&x_word, &model.tier3.z_bos.w, &tb.seq_word_offs, d3);
            let (mut h_pad, w_max) = pad_ragged_sequences(&x_shifted, &tb.seq_word_offs, d3);
            sum_w_max += w_max;
            let mut prelude_tapes = Vec::with_capacity(model.tier3.prelude.len());
            for blk in &model.tier3.prelude {
                let (nh, tp) = blk.forward(&h_pad, tb.batch_size, w_max, true);
                h_pad = nh;
                prelude_tapes.push(tp.unwrap());
            }
            backend::sync();
            t_t3_pre_coda_fwd += t0.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            ffi::zero_expert_util();
            let n_core = model.tier3.core_blocks.len();
            let use_core_ckpt = d3 >= 512 || r_loops * n_core > 12;
            let mut core_step_tapes = Vec::new();
            let mut core_ckpts = Vec::new();
            let mut loop_h_before = Vec::with_capacity(r_loops);
            let mut loop_h_core = Vec::with_capacity(r_loops);
            for r in 0..r_loops {
                let h_before_buf = clone_buf(&h_pad);
                for (ell, blk) in model.tier3.core_blocks.iter().enumerate() {
                    if use_core_ckpt {
                        let x_step_in = clone_buf(&h_pad);
                        let prev_ref = core_ckpts
                            .last()
                            .map(|c: &super::tier3_trunk::LoopedCoreCkpt| &c.bank_out);
                        let (nh, bank_opt, probs4, _) = blk.forward_step_owned_ragged(
                            &h_pad,
                            &model.tier3.loop_emb.w,
                            &model.tier3.beta_write.w,
                            &model.tier3.lambda_loop.w,
                            &model.tier3.router_bal_bias.w,
                            prev_ref,
                            Some((&tdev.seq_word_offs, nw)),
                            tb.batch_size,
                            w_max,
                            r,
                            ell,
                            false,
                            true,
                        );
                        h_pad = nh;
                        ffi::accum_expert_probs4(
                            &probs4,
                            &tdev.seq_word_offs,
                            ell,
                            tb.batch_size,
                            w_max,
                        );
                        core_ckpts.push(super::tier3_trunk::LoopedCoreCkpt {
                            x_in: x_step_in,
                            bank_out: bank_opt.unwrap(),
                        });
                    } else {
                        let prev_ref = core_step_tapes
                            .last()
                            .map(|t: &super::tier3_trunk::LoopedCoreStepTape| &t.bank_out);
                        let need_bank = (r + 1 < r_loops) || (ell + 1 < n_core);
                        let (nh, _, _, tp) = blk.forward_step_owned_ragged(
                            &h_pad,
                            &model.tier3.loop_emb.w,
                            &model.tier3.beta_write.w,
                            &model.tier3.lambda_loop.w,
                            &model.tier3.router_bal_bias.w,
                            prev_ref,
                            Some((&tdev.seq_word_offs, nw)),
                            tb.batch_size,
                            w_max,
                            r,
                            ell,
                            true,
                            need_bank,
                        );
                        h_pad = nh;
                        let tp_u = tp.unwrap();
                        ffi::accum_expert_probs4(
                            &tp_u.probs4,
                            &tdev.seq_word_offs,
                            ell,
                            tb.batch_size,
                            w_max,
                        );
                        core_step_tapes.push(tp_u);
                    }
                }
                let h_core_buf = h_pad;
                h_pad =
                    ffi::gated_lerp_fwd(&h_before_buf, &h_core_buf, &model.tier3.alpha_loop.w, r);
                loop_h_before.push(h_before_buf);
                loop_h_core.push(h_core_buf);
            }
            backend::sync();
            t_t3_core_fwd += t0.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            let mut coda_tapes = Vec::with_capacity(model.tier3.coda.len());
            for blk in &model.tier3.coda {
                let (nh, tp) = blk.forward(&h_pad, tb.batch_size, w_max, true);
                h_pad = nh;
                coda_tapes.push(tp.unwrap());
            }
            let h_unpad = unpad_ragged_sequences(&h_pad, &tb.seq_word_offs, w_max, d3);
            let h_norm = backend::rmsnorm(&h_unpad, &model.tier3.norm_out.w, nw, d3, 1e-6);
            let z_word_d2 = backend::linear(&h_norm, &model.tier3.w_to_byte_ctx.w, nw, d3, db);
            let z_slots = backend::linear(
                &h_norm,
                &model.tier3.w_word_to_byte_slots.w,
                nw,
                d3,
                MAX_B_PER_WORD * db,
            );
            let z_byte_slot_d2 = ffi::slot_pack_bwd(
                &z_slots,
                &tdev.byte_to_word,
                &tdev.byte_word_slot,
                nb,
                MAX_B_PER_WORD,
                db,
            );
            let mut t3_tape = super::tier3_trunk::WordTrunkTape {
                x_word_raw,
                w_max,
                prelude_tapes,
                core_step_tapes,
                core_ckpts,
                loop_h_before,
                loop_h_core,
                coda_tapes,
                h_unpad,
                h_norm,
            };
            backend::sync();
            t_t3_pre_coda_fwd += t0.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            let (_, bw_r_opt) = model.byte_wing.forward_right_loss_ex(
                &x_byte_left,
                &w_left,
                &z_word_d2,
                &z_byte_slot_d2,
                &tb,
                &tdev,
                (200 + it) as u64,
                0.25,
                true,
                true,
            );
            backend::sync();
            t_bwr_fwd += t0.elapsed().as_secs_f64() * 1000.0;

            let bw_l = bw_l_opt.unwrap();
            let bw_r = bw_r_opt.unwrap();

            let t0 = Instant::now();
            let (dz_w, dz_s, dw_l_r, dx_skip) =
                model
                    .byte_wing
                    .backward_right(&bw_l.w_left, &bw_r, &tb, &tdev);
            backend::sync();
            t_bwr_bwd += t0.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            drop(bw_r);
            let dw_l_t3 =
                model
                    .tier3
                    .backward(&dz_w, &dz_s, &bw_l.w_left, &mut t3_tape, &tb, &tdev);
            drop(t3_tape);
            let dw_tot = backend::axpy(&dw_l_r, &dw_l_t3, 1.0);
            backend::sync();
            t_t3_bwd += t0.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            model
                .byte_wing
                .backward_left(&dw_tot, &dx_skip, &bw_l, &tb, &tdev);
            let _ = ffi::read_last_nll();
            let (_, per_blk) = ffi::read_expert_util_blocks(model.tier3.core_blocks.len());
            backend::sync();
            t_bwl_bwd += t0.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            let _ = step_rc_muon_adamw(&mut model, 100 + it, 1.0e-3, 0.05, 1.0);
            model.tier3.update_router_balance_blocks(&per_blk, 0.60);
            backend::sync();
            t_optim += t0.elapsed().as_secs_f64() * 1000.0;
        }

        let inv = 1.0 / (prof_n as f64);
        println!(
            "  [Async E2E] {:6.2} ms/step | {:7.1} KB/s | {:5.2} TFLOPS | VRAM={:.0} MB | bpb={:.4} | avg_nw={} (padded w_max={})",
            ms_per_step,
            kb_per_sec,
            tflops,
            vram_mb,
            last_bpb,
            sum_nw / prof_n,
            sum_w_max / prof_n
        );
        println!(
            "  [Breakdown] cutter={:.2}ms | upload={:.2}ms | zero_g={:.2}ms | bwl_fwd={:.2}ms | t3_outer_fwd={:.2}ms | t3_core_fwd={:.2}ms | bwr_fwd={:.2}ms | bwr_bwd={:.2}ms | t3_bwd={:.2}ms | bwl_bwd={:.2}ms | optim={:.2}ms",
            t_cutter * inv,
            t_upload * inv,
            t_zero_g * inv,
            t_bwl_fwd * inv,
            t_t3_pre_coda_fwd * inv,
            t_t3_core_fwd * inv,
            t_bwr_fwd * inv,
            t_bwr_bwd * inv,
            t_t3_bwd * inv,
            t_bwl_bwd * inv,
            t_optim * inv
        );

        // 4. Micro-benchmark 1 LoopedCoreBlock (`12x` in mini-8m, `18x` in gate-48m) by kernel family
        {
            let w_prof = 576usize;
            let rows = batch_size * w_prof;
            let avg_w_per_seq = 320usize;
            let tot_w = batch_size * avg_w_per_seq;
            let offs_host: Vec<i32> = (0..=batch_size)
                .map(|b| (b * avg_w_per_seq) as i32)
                .collect();
            let d_offs = ffi::G02RawDev::from_i32(&offs_host);
            let cap_w = (tot_w + 2047) & !2047;
            let blk = &mut model.tier3.core_blocks[0];
            let x_dummy = crate::backend::Buf::zeros(rows * blk.dim);
            let dx_dummy = crate::backend::Buf::zeros(rows * blk.dim);
            let prev_bank = crate::backend::Buf::zeros(cap_w * blk.h_mem * 2 * 256);
            let mut dbeta = crate::backend::Buf::zeros(super::spec::MAX_LOOPS * 4);
            let mut dloop = crate::backend::Buf::zeros(super::spec::MAX_LOOPS * blk.dim);
            let mut dlam = crate::backend::Buf::zeros(super::spec::MAX_LOOPS);
            backend::sync();

            let mut ms_gemm_f = 0.0;
            let mut ms_spin_f = 0.0;
            let mut ms_sdpa_f = 0.0;
            let mut ms_moe_f = 0.0;
            let mut ms_gemm_b = 0.0;
            let mut ms_spin_b = 0.0;
            let mut ms_sdpa_b = 0.0;
            let mut ms_moe_b = 0.0;
            let k_iters = 10usize;
            for _ in 0..k_iters {
                let t0 = Instant::now();
                let h1 = backend::rmsnorm(&x_dummy, &blk.norm1.w, rows, blk.dim, 1e-6);
                let h_rin = ffi::add_row_slice(&h1, &model.tier3.loop_emb.w, 1, rows, blk.dim);
                let mut qr = crate::backend::Buf::uninit(rows * blk.dim);
                let mut kr = crate::backend::Buf::uninit(rows * blk.dim);
                let mut vr = crate::backend::Buf::uninit(rows * blk.dim);
                let mut om = crate::backend::Buf::uninit(rows * blk.omega_dim);
                let mut km = crate::backend::Buf::uninit(rows * blk.d_mem);
                let mut vm = crate::backend::Buf::uninit(rows * blk.d_mem);
                backend::multi_linear_fwd_bf16(
                    &h1,
                    &[
                        (&blk.w_qkv.w, 3 * blk.dim),
                        (&blk.w_omega.w, blk.omega_dim),
                        (&blk.w_k_mem.w, blk.d_mem),
                        (&blk.w_v_mem.w, blk.d_mem),
                    ],
                    &mut [
                        (&mut qr, blk.dim),
                        (&mut kr, blk.dim),
                        (&mut vr, blk.dim),
                        (&mut om, blk.omega_dim),
                        (&mut km, blk.d_mem),
                        (&mut vm, blk.d_mem),
                    ],
                    rows,
                    blk.dim,
                );
                let mut qm = crate::backend::Buf::uninit(rows * blk.d_mem);
                let mut rr = crate::backend::Buf::uninit(rows * 4);
                let mut wr = crate::backend::Buf::uninit(rows * blk.h_mem);
                backend::multi_linear_fwd_bf16(
                    &h_rin,
                    &[
                        (&blk.w_q_mem.w, blk.d_mem),
                        (&blk.w_router.w, 4),
                        (&blk.w_write_gate.w, blk.h_mem),
                    ],
                    &mut [(&mut qm, blk.d_mem), (&mut rr, 4), (&mut wr, blk.h_mem)],
                    rows,
                    blk.dim,
                );
                backend::sync();
                ms_gemm_f += t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = Instant::now();
                let (qs, ks, vs, stp) = backend::spin_qkv_fwd_mode(
                    &qr,
                    &kr,
                    &vr,
                    &om,
                    None,
                    None,
                    batch_size,
                    w_prof,
                    blk.n_heads,
                    blk.n_heads,
                    blk.head_dim,
                    blk.rope_base,
                    1,
                    0.25,
                    3,
                );
                backend::sync();
                ms_spin_f += t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = Instant::now();
                let (osd, lse) = backend::online_sdpa_fwd_lse_batched(
                    &qs,
                    &ks,
                    &vs,
                    batch_size,
                    w_prof,
                    blk.n_heads,
                    blk.head_dim,
                    Some(blk.window),
                );
                backend::sync();
                ms_sdpa_f += t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = Instant::now();
                let op = backend::spin_o_pullback_fwd(
                    &osd,
                    &stp,
                    batch_size,
                    w_prof,
                    blk.n_heads,
                    blk.head_dim,
                );
                backend::sync();
                ms_spin_f += t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = Instant::now();
                let (ym, pr4, bout_opt) = ffi::looped_moe4_rw_fwd_ragged(
                    &qm,
                    &km,
                    &vm,
                    &blk.theta_qaks.w,
                    &rr,
                    &wr,
                    &model.tier3.beta_write.w,
                    Some(&prev_bank),
                    None,
                    &model.tier3.lambda_loop.w,
                    1,
                    Some((&d_offs, tot_w)),
                    None,
                    batch_size,
                    w_prof,
                    blk.h_mem,
                    true,
                );
                let bout = bout_opt.unwrap();
                backend::sync();
                ms_moe_f += t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = Instant::now();
                let swa_p = backend::linear(&op, &blk.w_o_swa.w, rows, blk.dim, blk.dim);
                let mem_p = backend::linear(&ym, &blk.w_o_mem.w, rows, blk.d_mem, blk.dim);
                let x_mid = backend::axpy(&swa_p, &mem_p, 1.0);
                let h2 = backend::rmsnorm(&x_mid, &blk.norm2.w, rows, blk.dim, 1e-6);
                let mut xo = clone_buf(&x_mid);
                let u_bf = backend::ffn_relu2_fwd_bf16(
                    &h2,
                    &blk.w_up.w,
                    &blk.w_down.w,
                    &mut xo,
                    rows,
                    blk.dim,
                    blk.ffn_dim,
                );
                backend::sync();
                ms_gemm_f += t0.elapsed().as_secs_f64() * 1000.0;

                // Backward sub-stages
                let t0 = Instant::now();
                let dh2 = backend::ffn_relu2_bwd_bf16(
                    &dx_dummy,
                    &h2,
                    &u_bf,
                    &blk.w_up.w,
                    &blk.w_down.w,
                    &mut blk.w_up.g,
                    &mut blk.w_down.g,
                    rows,
                    blk.dim,
                    blk.ffn_dim,
                );
                let _dx_ffn = backend::rmsnorm_backward(
                    &x_mid,
                    &blk.norm2.w,
                    &dh2,
                    &mut blk.norm2.g,
                    rows,
                    blk.dim,
                    1e-6,
                );
                let dy_mem = backend::linear_backward(
                    &dx_dummy,
                    &ym,
                    &blk.w_o_mem.w,
                    &mut blk.w_o_mem.g,
                    rows,
                    blk.d_mem,
                    blk.dim,
                );
                let do_pull = backend::linear_backward(
                    &dx_dummy,
                    &op,
                    &blk.w_o_swa.w,
                    &mut blk.w_o_swa.g,
                    rows,
                    blk.dim,
                    blk.dim,
                );
                backend::sync();
                ms_gemm_b += t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = Instant::now();
                let (dqm, dkm, dvm, drr, dwr, _dprev) = ffi::looped_moe4_rw_bwd_ragged(
                    &qm,
                    &km,
                    &vm,
                    &blk.theta_qaks.w,
                    &pr4,
                    &wr,
                    &model.tier3.beta_write.w,
                    Some(&prev_bank),
                    None,
                    &bout,
                    &dy_mem,
                    Some(&prev_bank),
                    &model.tier3.lambda_loop.w,
                    1,
                    Some((&d_offs, tot_w)),
                    &mut blk.theta_qaks.g,
                    &mut dbeta,
                    &mut dlam,
                    batch_size,
                    w_prof,
                    blk.h_mem,
                );
                backend::sync();
                ms_moe_b += t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = Instant::now();
                let do_sd = backend::spin_o_pullback_bwd_pre(
                    &do_pull,
                    &stp,
                    batch_size,
                    w_prof,
                    blk.n_heads,
                    blk.head_dim,
                );
                backend::sync();
                ms_spin_b += t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = Instant::now();
                let (dqs, dks, dvs) = backend::online_sdpa_backward_batched(
                    &qs,
                    &ks,
                    &vs,
                    &osd,
                    &do_sd,
                    &lse,
                    batch_size,
                    w_prof,
                    blk.n_heads,
                    blk.head_dim,
                    Some(blk.window),
                );
                backend::sync();
                ms_sdpa_b += t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = Instant::now();
                let (dqr, dkr, dvr, dom) = backend::spin_qkv_bwd_mode(
                    &qr,
                    &kr,
                    &vr,
                    Some(&osd),
                    Some(&do_pull),
                    &om,
                    None,
                    &stp,
                    &dqs,
                    &dks,
                    &dvs,
                    batch_size,
                    w_prof,
                    blk.n_heads,
                    blk.n_heads,
                    blk.head_dim,
                    blk.rope_base,
                    1,
                    0.25,
                    3,
                );
                backend::sync();
                ms_spin_b += t0.elapsed().as_secs_f64() * 1000.0;

                let t0 = Instant::now();
                let mut dh_r = crate::backend::Buf::uninit(rows * blk.dim);
                backend::multi_linear_bwd_bf16(
                    &h_rin,
                    &mut [
                        (&blk.w_q_mem.w, &mut blk.w_q_mem.g, blk.d_mem),
                        (&blk.w_router.w, &mut blk.w_router.g, 4),
                        (&blk.w_write_gate.w, &mut blk.w_write_gate.g, blk.h_mem),
                    ],
                    &[(&dqm, blk.d_mem), (&drr, 4), (&dwr, blk.h_mem)],
                    &mut dh_r,
                    0.0,
                    rows,
                    blk.dim,
                );
                ffi::reduce_rows_to_slice(&dh_r, &mut dloop, 1, rows, blk.dim);
                backend::multi_linear_bwd_bf16(
                    &h1,
                    &mut [
                        (&blk.w_qkv.w, &mut blk.w_qkv.g, 3 * blk.dim),
                        (&blk.w_omega.w, &mut blk.w_omega.g, blk.omega_dim),
                        (&blk.w_k_mem.w, &mut blk.w_k_mem.g, blk.d_mem),
                        (&blk.w_v_mem.w, &mut blk.w_v_mem.g, blk.d_mem),
                    ],
                    &[
                        (&dqr, blk.dim),
                        (&dkr, blk.dim),
                        (&dvr, blk.dim),
                        (&dom, blk.omega_dim),
                        (&dkm, blk.d_mem),
                        (&dvm, blk.d_mem),
                    ],
                    &mut dh_r,
                    1.0,
                    rows,
                    blk.dim,
                );
                let _dx_a = backend::rmsnorm_backward(
                    &x_dummy,
                    &blk.norm1.w,
                    &dh_r,
                    &mut blk.norm1.g,
                    rows,
                    blk.dim,
                    1e-6,
                );
                backend::sync();
                ms_gemm_b += t0.elapsed().as_secs_f64() * 1000.0;
            }
            let ki = 1.0 / (k_iters as f64);
            let n_steps = (r_loops * model.tier3.core_blocks.len()) as f64;
            println!(
                "  [1-CoreBlk] FWD: gemm={:.2}ms spin={:.2}ms sdpa={:.2}ms moe4={:.2}ms | BWD: gemm={:.2}ms spin={:.2}ms sdpa={:.2}ms moe4={:.2}ms (x{:.0} steps => moe4_tot={:.1}ms, spin_tot={:.1}ms, sdpa_tot={:.1}ms, gemm_tot={:.1}ms)",
                ms_gemm_f * ki, ms_spin_f * ki, ms_sdpa_f * ki, ms_moe_f * ki,
                ms_gemm_b * ki, ms_spin_b * ki, ms_sdpa_b * ki, ms_moe_b * ki,
                n_steps,
                (ms_moe_f + ms_moe_b) * ki * n_steps,
                (ms_spin_f + ms_spin_b) * ki * n_steps,
                (ms_sdpa_f + ms_sdpa_b) * ki * n_steps,
                (ms_gemm_f + ms_gemm_b) * ki * n_steps,
            );
        }
    }
}
