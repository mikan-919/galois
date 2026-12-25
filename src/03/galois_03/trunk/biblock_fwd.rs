//! Mode B (`Bi-UICE Turbo v0.4`): Semi-causal `O(1)` past word-bank construction and bidirectional block revision forward.

use super::*;

impl Galois03WordTrunk {
    pub fn build_readonly_past_word_banks(
        &self,
        e_clean_canvas: &Buf,
        layout: &WordBlockLayout,
        init_banks: Option<&[Buf]>,
        want_final_banks: bool,
    ) -> (Vec<Buf>, Vec<Buf>) {
        let rows = layout.n_blks_tot * layout.w_blk;
        let d3 = self.d3;
        let mut bw_row0 = Buf::uninit(4);
        bw_row0.copy_range_from(0, &self.beta_write.w, 0, 4);
        let mut snaps_per_layer = Vec::with_capacity(self.core_blocks.len());
        let mut finals_per_layer = Vec::new();
        let fast = backend::is_fast_gemm() && rows > 0 && (d3 % 8 == 0);

        for (ell, blk) in self.core_blocks.iter().enumerate() {
            let h1 = backend::rmsnorm(e_clean_canvas, &blk.norm1.w, rows, d3, 1e-6);
            let h_routed = g02_ffi::add_row_slice(&h1, &self.loop_emb.w, 0, rows, d3);
            let (k_mem, v_mem, q_mem, r_raw, w_raw) = if fast && (blk.d_mem % 8 == 0) {
                let mut km = Buf::uninit(rows * blk.d_mem);
                let mut vm = Buf::uninit(rows * blk.d_mem);
                backend::multi_linear_fwd_bf16(
                    &h1,
                    &[(&blk.w_k_mem.w, blk.d_mem), (&blk.w_v_mem.w, blk.d_mem)],
                    &mut [(&mut km, blk.d_mem), (&mut vm, blk.d_mem)],
                    rows,
                    d3,
                );
                let mut qm = Buf::uninit(rows * blk.d_mem);
                let mut rr = Buf::uninit(rows * 4);
                let mut wr = Buf::uninit(rows * blk.h_mem);
                backend::multi_linear_fwd_bf16(
                    &h_routed,
                    &[
                        (&blk.w_q_mem.w, blk.d_mem),
                        (&blk.w_router.w, 4),
                        (&blk.w_write_gate.w, blk.h_mem),
                    ],
                    &mut [(&mut qm, blk.d_mem), (&mut rr, 4), (&mut wr, blk.h_mem)],
                    rows,
                    d3,
                );
                (km, vm, qm, rr, wr)
            } else {
                (
                    backend::linear(&h1, &blk.w_k_mem.w, rows, d3, blk.d_mem),
                    backend::linear(&h1, &blk.w_v_mem.w, rows, d3, blk.d_mem),
                    backend::linear(&h_routed, &blk.w_q_mem.w, rows, d3, blk.d_mem),
                    backend::linear(&h_routed, &blk.w_router.w, rows, d3, 4),
                    backend::linear(&h_routed, &blk.w_write_gate.w, rows, d3, blk.h_mem),
                )
            };
            let r_cap = g02_ffi::tanh_cap_fwd(&r_raw, 2.5);
            let init_opt = init_banks.map(|ibs| &ibs[ell]);

            let (snaps, fin_opt) = bi_ffi::past_bank_commit_blocks(
                &k_mem,
                &v_mem,
                &q_mem,
                &blk.theta_qaks.w,
                &r_cap,
                &w_raw,
                &bw_row0,
                init_opt,
                Some(&layout.blk_valid_dev),
                want_final_banks,
                layout.bsz,
                layout.blks_per_seq,
                layout.w_blk,
                blk.h_mem,
            );
            snaps_per_layer.push(snaps);
            if let Some(fb) = fin_opt {
                finals_per_layer.push(fb);
            }
        }
        (snaps_per_layer, finals_per_layer)
    }

    pub(super) fn forward_bi_outer_block(
        blk: &SpinSwaBlock,
        x_in: &Buf,
        blk_valid_len: Option<&G02RawDev>,
        n_blks: usize,
        w_blk: usize,
        allow_bf16: bool,
        keep_tape: bool,
    ) -> (Buf, Option<BiOuterLayerTape>) {
        let rows = n_blks * w_blk;
        let h1 = backend::rmsnorm(x_in, &blk.norm1.w, rows, blk.dim, 1e-6);
        let (attn_proj, sdpa_tp) = forward_block_bi_spin_sdpa(
            &h1,
            &blk.w_qkv,
            &blk.w_omega,
            &blk.w_o,
            blk_valid_len,
            n_blks,
            w_blk,
            blk.dim,
            blk.n_heads,
            blk.head_dim,
            blk.omega_dim,
            blk.rope_base,
            allow_bf16,
            keep_tape,
        );
        let x_mid = backend::axpy(x_in, &attn_proj, 1.0);
        let h2 = backend::rmsnorm(&x_mid, &blk.norm2.w, rows, blk.dim, 1e-6);
        let fast_ffn = backend::is_fast_gemm()
            && rows > 0
            && (blk.dim % 8 == 0)
            && (blk.ffn_dim % 8 == 0)
            && ((rows * blk.ffn_dim) % 2 == 0);
        let (x_out, u_pre, u_act) = if fast_ffn {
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
            (xo, u_bf, Buf::uninit(0))
        } else {
            let up = backend::linear(&h2, &blk.w_up.w, rows, blk.dim, blk.ffn_dim);
            let ua = backend::relu2(&up);
            let ffn_out = backend::linear(&ua, &blk.w_down.w, rows, blk.ffn_dim, blk.dim);
            let xo = backend::axpy(&x_mid, &ffn_out, 1.0);
            (xo, up, ua)
        };
        let tape = sdpa_tp.map(|sdpa_tape| BiOuterLayerTape {
            x_in: clone_buf(x_in),
            h1,
            sdpa_tape,
            x_mid,
            h2,
            u_pre,
            u_act,
            ffn_bf16: fast_ffn,
        });
        (x_out, tape)
    }

    /// Runs 1 complete `Bi-UICE Turbo v0.4` Zero-Sync GPU Bidirectional Word-Block Revision Sweep
    /// sharing `prelude`, `core_blocks`, `coda`, and `op_head` with Causal Mode A!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_biblock_sweep_gpu(
        &self,
        z_in: &Buf,
        c_in: &Buf,
        t_buf: &Buf,
        d_buf: &Buf,
        z_self_cond: Option<&Buf>,
        past_bank_snaps: &[Buf],
        f_init_opt: Option<&Buf>,
        b_init_opt: Option<&Buf>,
        blk_valid_len: Option<&G02RawDev>,
        n_blks: usize,
        w_blk: usize,
        sweep_idx: usize,
        allow_bf16_flash64: bool,
        keep_tape: bool,
    ) -> (Buf, Buf, Buf, Buf, Option<Galois03BiSweepTape>) {
        let rows = n_blks * w_blk;
        let d3 = self.d3;
        let s_idx = sweep_idx.min(MAX_LOOPS - 1);

        let (psi_td, td_tp_opt) = self
            .td_cond
            .forward_gpu_with_tape(t_buf, d_buf, rows, keep_tape);
        let c_emb = backend::linear(c_in, &self.w_conf_emb.w, rows, 1, d3);
        let mut x_cur = backend::axpy(z_in, &c_emb, 1.0);
        x_cur = backend::axpy(&x_cur, &psi_td, 1.0);
        if let Some(z_sc) = z_self_cond {
            let sc_proj = backend::linear(z_sc, &self.w_self_cond.w, rows, d3, d3);
            x_cur = backend::axpy(&x_cur, &sc_proj, 1.0);
        }

        let mut prelude_tapes = if keep_tape {
            Vec::with_capacity(self.prelude.len())
        } else {
            Vec::new()
        };
        for blk in &self.prelude {
            let (nx, tp) = Self::forward_bi_outer_block(
                blk,
                &x_cur,
                blk_valid_len,
                n_blks,
                w_blk,
                allow_bf16_flash64,
                keep_tape,
            );
            x_cur = nx;
            if let Some(t) = tp {
                prelude_tapes.push(t);
            }
        }

        let mut core_tapes = if keep_tape {
            Vec::with_capacity(self.core_blocks.len())
        } else {
            Vec::new()
        };
        for (ell, blk) in self.core_blocks.iter().enumerate() {
            let h1 = backend::rmsnorm(&x_cur, &blk.norm1.w, rows, d3, 1e-6);
            let h_routed = g02_ffi::add_row_slice(&h1, &self.loop_emb.w, s_idx, rows, d3);

            let (attn_proj, sdpa_tp) = forward_block_bi_spin_sdpa(
                &h1,
                &blk.w_qkv,
                &blk.w_omega,
                &blk.w_o_swa,
                blk_valid_len,
                n_blks,
                w_blk,
                d3,
                blk.n_heads,
                blk.head_dim,
                blk.omega_dim,
                blk.rope_base,
                allow_bf16_flash64,
                keep_tape,
            );
            let (fb_scan, bisw_tp) = self.bi_sweeps[ell].forward(
                &h1,
                f_init_opt,
                b_init_opt,
                blk_valid_len,
                n_blks,
                w_blk,
                keep_tape,
            );

            let fast_core = backend::is_fast_gemm()
                && rows > 0
                && (d3 % 8 == 0)
                && (blk.d_mem % 8 == 0)
                && (blk.ffn_dim % 8 == 0)
                && ((rows * blk.ffn_dim) % 2 == 0);
            let (q_mem, router_raw) = if fast_core {
                let mut qm = Buf::uninit(rows * blk.d_mem);
                let mut rr = Buf::uninit(rows * 4);
                backend::multi_linear_fwd_bf16(
                    &h_routed,
                    &[(&blk.w_q_mem.w, blk.d_mem), (&blk.w_router.w, 4)],
                    &mut [(&mut qm, blk.d_mem), (&mut rr, 4)],
                    rows,
                    d3,
                );
                (qm, rr)
            } else {
                (
                    backend::linear(&h_routed, &blk.w_q_mem.w, rows, d3, blk.d_mem),
                    backend::linear(&h_routed, &blk.w_router.w, rows, d3, 4),
                )
            };
            let router_cap = g02_ffi::tanh_cap_fwd(&router_raw, 2.5);
            let (y_mem, probs4) = bi_ffi::past_bank_ro_query_fwd(
                &q_mem,
                &router_cap,
                &past_bank_snaps[ell],
                blk_valid_len,
                n_blks,
                w_blk,
                blk.h_mem,
            );
            let mem_proj = backend::linear(&y_mem, &blk.w_o_mem.w, rows, blk.d_mem, d3);

            let mut x_mid = backend::axpy(&x_cur, &attn_proj, 1.0);
            x_mid = backend::axpy(&x_mid, &fb_scan, 1.0);
            x_mid = backend::axpy(&x_mid, &mem_proj, 1.0);

            let h2 = backend::rmsnorm(&x_mid, &blk.norm2.w, rows, d3, 1e-6);
            let (x_out, u_pre, u_act) = if fast_core {
                let mut xo = clone_buf(&x_mid);
                let u_bf = backend::ffn_relu2_fwd_bf16(
                    &h2,
                    &blk.w_up.w,
                    &blk.w_down.w,
                    &mut xo,
                    rows,
                    d3,
                    blk.ffn_dim,
                );
                (xo, u_bf, Buf::uninit(0))
            } else {
                let up = backend::linear(&h2, &blk.w_up.w, rows, d3, blk.ffn_dim);
                let ua = backend::relu2(&up);
                let ffn_out = backend::linear(&ua, &blk.w_down.w, rows, blk.ffn_dim, d3);
                let xo = backend::axpy(&x_mid, &ffn_out, 1.0);
                (xo, up, ua)
            };

            if keep_tape {
                core_tapes.push(BiCoreLayerTape {
                    x_in: clone_buf(&x_cur),
                    h1,
                    h_routed,
                    sdpa_tape: sdpa_tp.unwrap(),
                    bisweep_tape: bisw_tp.unwrap(),
                    q_mem,
                    router_raw,
                    y_mem,
                    probs4,
                    x_mid,
                    h2,
                    u_pre,
                    u_act,
                    fast_core_bf16: fast_core,
                });
            }
            x_cur = x_out;
        }

        let mut coda_tapes = if keep_tape {
            Vec::with_capacity(self.coda.len())
        } else {
            Vec::new()
        };
        for blk in &self.coda {
            let (nx, tp) = Self::forward_bi_outer_block(
                blk,
                &x_cur,
                blk_valid_len,
                n_blks,
                w_blk,
                allow_bf16_flash64,
                keep_tape,
            );
            x_cur = nx;
            if let Some(t) = tp {
                coda_tapes.push(t);
            }
        }
        let h_coda_out = clone_buf(&x_cur);
        let h_ref = backend::rmsnorm(&h_coda_out, &self.norm_out.w, rows, d3, 1e-6);

        let step_op_raw =
            backend::linear(&h_ref, &self.w_step_op.w, rows, d3, 10 * self.n_blocks_q);
        let z_damped = bi_ffi::damped_spin4_fwd(
            z_in,
            c_in,
            &step_op_raw,
            &self.eta_step.w,
            rows,
            self.n_blocks_q,
        );

        let (e_hat_khyp, mode_logits, op_tp_opt) = self
            .op_head
            .forward_operators(&z_damped, &h_ref, rows, keep_tape);

        let conf_lin = backend::linear(&h_ref, &self.w_conf_head.w, rows, d3, 1);
        let conf_logits = g02_ffi::add_row_slice(&conf_lin, &self.b_conf_head.w, 0, rows, 1);

        let tape = if keep_tape {
            Some(Galois03BiSweepTape {
                n_blks,
                w_blk,
                z_in: clone_buf(z_in),
                c_in: clone_buf(c_in),
                z_sc_opt: z_self_cond.map(clone_buf),
                td_tape: td_tp_opt.unwrap(),
                prelude_tapes,
                core_tapes,
                coda_tapes,
                h_coda_out,
                h_ref,
                step_op_raw,
                z_damped: clone_buf(&z_damped),
                op_tape: op_tp_opt.unwrap(),
                conf_logits: clone_buf(&conf_logits),
            })
        } else {
            None
        };
        (z_damped, e_hat_khyp, mode_logits, conf_logits, tape)
    }
}
