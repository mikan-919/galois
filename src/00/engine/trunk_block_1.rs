#[allow(unused_imports)]
use super::*;

// =============================================================================
// 5. Trunk Block (`SWA(256)` or Bank-Free 4-Expert `MES-MoE`)
// =============================================================================

pub(crate) fn make_dyn_qaks_w(dim: usize, n_heads: usize, std_d: f32, rng: &mut Rng) -> Buf {
    let mut w = rng.normal_buf((2 * n_heads) * dim, 0.25 * std_d).to_vec();
    // Row-major [2 * n_heads, dim]: even rows are SwiGLU gate `g`, scaled 0.2x -> ~0 deg init
    for hi in 0..n_heads {
        let g_row = hi * 2;
        for col in 0..dim {
            w[g_row * dim + col] *= 0.2;
        }
    }
    Buf::from_slice(&w)
}

pub struct SpinTrunkConn {
    pub omega_dim: usize,
    pub conv_w: Buf,
    pub conv_scale: Buf,
    pub w_omega: Buf,
}

pub(crate) struct SpinTrunkConnTape {
    pub(crate) h_conv: Buf,
    pub(crate) omega_raw: Buf,
    pub(crate) spin_tape: SpinRopeTape,
}

impl SpinTrunkConn {
    pub(crate) fn new(dim: usize, head_dim: usize, rng: &mut Rng) -> Self {
        let b4 = head_dim / 4;
        let omega_dim = b4 * 8; // om_heads = 1 -> 2 * head_dim
        let conv_w = rng.normal_buf(dim * 5, (1.0 / 5.0f32).sqrt());
        let conv_scale = Buf::from_slice(&vec![0.25f32; dim]);
        let std_om = 0.01 / (dim as f32).sqrt();
        let mut raw = rng.normal_buf(omega_dim * dim, std_om).to_vec();
        // Keep proper-time clock logits (rows 8*b + 0, 8*b + 1 of [omega_dim, dim]) at exact 0.0 at init!
        for blk in 0..b4 {
            for c in 0..dim {
                raw[(blk * 8) * dim + c] = 0.0;
                raw[(blk * 8 + 1) * dim + c] = 0.0;
            }
        }
        Self {
            omega_dim,
            conv_w,
            conv_scale,
            w_omega: Buf::from_slice(&raw),
        }
    }

    pub(crate) fn collect_weights<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.extend([&self.conv_w, &self.conv_scale, &self.w_omega]);
    }

    pub(crate) fn collect_weights_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.extend([&mut self.conv_w, &mut self.conv_scale, &mut self.w_omega]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fwd(
        &self,
        h1: &Buf,
        q_n: &Buf,
        k_n: &Buf,
        v_in: &Buf,
        batch: usize,
        seq_len: usize,
        dim: usize,
        n_heads: usize,
        head_dim: usize,
        rope_base: f32,
        use_base_clock: bool,
        na_scale: f32,
        keep_tape: bool,
    ) -> (Buf, Buf, Buf, SpinRopeTape, Option<SpinTrunkConnTape>) {
        let rows = batch * seq_len;
        let h_conv = backend::causal_conv5_prefill_batched(
            h1,
            &self.conv_w,
            &self.conv_scale,
            None,
            batch,
            seq_len,
            dim,
        );
        let omega_raw = backend::linear(&h_conv, &self.w_omega, rows, dim, self.omega_dim);
        let (q_sp, k_sp, v_sp, spin_tape) = backend::spin_qkv_fwd(
            q_n,
            k_n,
            v_in,
            &omega_raw,
            None,
            None,
            batch,
            seq_len,
            n_heads,
            1,
            head_dim,
            rope_base,
            use_base_clock,
            na_scale,
            true,
        );
        if keep_tape {
            let tape_clone = SpinRopeTape {
                tape_state: clone_buf(&spin_tape.tape_state),
            };
            (
                q_sp,
                k_sp,
                v_sp,
                spin_tape,
                Some(SpinTrunkConnTape {
                    h_conv,
                    omega_raw,
                    spin_tape: tape_clone,
                }),
            )
        } else {
            (q_sp, k_sp, v_sp, spin_tape, None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bwd(
        &self,
        h1: &Buf,
        q_n: &Buf,
        k_n: &Buf,
        v_in: &Buf,
        o_pre_pull: &Buf,
        do_post_pull: &Buf,
        ct: &SpinTrunkConnTape,
        dq_sp: &Buf,
        dk_sp: &Buf,
        dv_sp: &Buf,
        g_conv_w: &mut Buf,
        g_conv_scale: &mut Buf,
        g_w_omega: &mut Buf,
        batch: usize,
        seq_len: usize,
        dim: usize,
        n_heads: usize,
        head_dim: usize,
        rope_base: f32,
        use_base_clock: bool,
        na_scale: f32,
    ) -> (Buf, Buf, Buf, Buf) {
        let rows = batch * seq_len;
        let (dqn, dkn, dvr, domega) = backend::spin_qkv_bwd(
            q_n,
            k_n,
            v_in,
            Some(o_pre_pull),
            Some(do_post_pull),
            &ct.omega_raw,
            None,
            &ct.spin_tape,
            dq_sp,
            dk_sp,
            dv_sp,
            batch,
            seq_len,
            n_heads,
            1,
            head_dim,
            rope_base,
            use_base_clock,
            na_scale,
            true,
        );
        let dh_conv = backend::linear_backward(
            &domega,
            &ct.h_conv,
            &self.w_omega,
            g_w_omega,
            rows,
            dim,
            self.omega_dim,
        );
        let dh1_sp = backend::causal_conv5_backward_batched(
            h1,
            &self.conv_w,
            &self.conv_scale,
            &dh_conv,
            g_conv_w,
            g_conv_scale,
            batch,
            seq_len,
            dim,
        );
        (dqn, dkn, dvr, dh1_sp)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fwd_stream(
        &self,
        h1: &Buf,
        q_n: &Buf,
        k_n: &Buf,
        v_in: &Buf,
        conv_buf: &mut Buf,
        spin_state: &mut Buf,
        m_start: usize,
        rows: usize,
        dim: usize,
        n_heads: usize,
        head_dim: usize,
        rope_base: f32,
        use_base_clock: bool,
        na_scale: f32,
    ) -> (Buf, Buf, Buf, SpinRopeTape) {
        let h_conv = if m_start == 0 {
            backend::causal_conv5_prefill(
                h1,
                &self.conv_w,
                &self.conv_scale,
                Some(conv_buf),
                rows,
                dim,
            )
        } else if rows == 1 {
            backend::causal_conv5_step(h1, &self.conv_w, &self.conv_scale, conv_buf, dim)
        } else {
            let mut hc = Buf::uninit(rows * dim);
            let mut row_x = Buf::uninit(dim);
            for r in 0..rows {
                row_x.copy_range_from(0, h1, r * dim, dim);
                let ry = backend::causal_conv5_step(
                    &row_x,
                    &self.conv_w,
                    &self.conv_scale,
                    conv_buf,
                    dim,
                );
                hc.copy_range_from(r * dim, &ry, 0, dim);
            }
            hc
        };
        let omega_raw = backend::linear(&h_conv, &self.w_omega, rows, dim, self.omega_dim);
        let mut next_state = Buf::uninit(spin_state.len());
        let init_opt = if m_start == 0 {
            None
        } else {
            Some(&*spin_state)
        };
        let (q_sp, k_sp, v_sp, spin_tape) = backend::spin_qkv_fwd(
            q_n,
            k_n,
            v_in,
            &omega_raw,
            init_opt,
            Some(&mut next_state),
            1,
            rows,
            n_heads,
            1,
            head_dim,
            rope_base,
            use_base_clock,
            na_scale,
            true,
        );
        spin_state.copy_range_from(0, &next_state, 0, next_state.len());
        (q_sp, k_sp, v_sp, spin_tape)
    }
}

pub struct FlagshipTrunkBlock {
    pub is_moe: bool,
    pub spin_swa: bool,
    pub mem_kind: u8,
    pub dim: usize,
    pub n_heads: usize,
    pub ffn_d: usize,
    pub swa_win: usize,
    pub chunk_kv: usize,
    pub cap_kv: usize,
    pub tau_kv: f32,

    pub norm1: Buf,
    pub post_norm1: Buf,
    pub norm2: Buf,
    pub post_norm2: Buf,

    // SWA-only fields
    pub swa_qkv: Option<Buf>,
    pub swa_qn: Option<Buf>,
    pub swa_kn: Option<Buf>,

    // Optional Spin-Gauge / Spin-MES-KV connection (`spin_swa` on SWA blocks, `mem_kind >= 1` on MoE/KV blocks)
    pub spin_conn: Option<SpinTrunkConn>,
    // Shared Key-Shift projection `[h_kv, dim]` for Pure Spin-MES-KV (`mem_kind == 2`)
    pub kv_ks_w: Option<Buf>,

    // 4-Expert Bank-Free MES-MoE fields: [Pure-NoPE/Spin MES-KV #0/#1, Bank-Free QAKS DTPR-H #0/#1]
    pub kv_qkv: Option<Buf>,
    pub kv_qn: Option<Buf>,
    pub kv_kn: Option<Buf>,
    pub kv_beta: Option<Buf>,
    pub kv_gloc: Option<Buf>,
    pub kv_gglb: Option<Buf>,

    pub tpr_main: Option<Buf>,
    pub tpr_gates: Option<Buf>,
    pub tpr_qaks: Option<Buf>,

    pub r_wfam: Option<Buf>,
    pub r_bfam: Option<Buf>,
    pub r_wkv_sh: Option<Buf>,
    pub r_wtpr_sh: Option<Buf>,

    pub bal_fam: Cell<f32>,
    pub bal_kv: Cell<f32>,
    pub bal_tpr: Cell<f32>,
    pub fwd_tick: Cell<usize>,
    pub last_gates: Cell<[f32; 4]>,

    pub o_w: Buf,
    pub ffn_w1: Buf,
    pub ffn_w2: Buf,
}

impl FlagshipTrunkBlock {
    #[inline]
    pub fn o_in_dim(&self) -> usize {
        if self.is_moe && self.mem_kind != 2 {
            self.dim + self.dim / 2
        } else {
            self.dim
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        is_moe: bool,
        spin_swa: bool,
        mem_kind: u8,
        dim: usize,
        n_heads: usize,
        n_layers: usize,
        ffn_d: usize,
        swa_win: usize,
        chunk_kv: usize,
        cap_kv: usize,
        tau_kv: f32,
        rng: &mut Rng,
    ) -> Self {
        let hd = dim / n_heads;
        let std_d = 1.0 / (dim as f32).sqrt();
        let o_in_d = if is_moe && mem_kind != 2 {
            dim + dim / 2
        } else {
            dim
        };
        let std_o = 1.0 / ((2.0 * n_layers as f32) * (o_in_d as f32)).sqrt();

        if !is_moe {
            let spin_conn = if spin_swa {
                Some(SpinTrunkConn::new(dim, hd, rng))
            } else {
                None
            };
            return Self {
                is_moe: false,
                spin_swa,
                mem_kind,
                dim,
                n_heads,
                ffn_d,
                swa_win,
                chunk_kv,
                cap_kv,
                tau_kv,
                norm1: Buf::from_slice(&vec![1.0; dim]),
                post_norm1: Buf::from_slice(&vec![1.0; dim]),
                norm2: Buf::from_slice(&vec![1.0; dim]),
                post_norm2: Buf::from_slice(&vec![1.0; dim]),
                swa_qkv: Some(rng.normal_buf(3 * dim * dim, std_d)),
                swa_qn: Some(Buf::from_slice(&vec![1.0; hd])),
                swa_kn: Some(Buf::from_slice(&vec![1.0; hd])),
                spin_conn,
                kv_ks_w: None,
                kv_qkv: None,
                kv_qn: None,
                kv_kn: None,
                kv_beta: None,
                kv_gloc: None,
                kv_gglb: None,
                tpr_main: None,
                tpr_gates: None,
                tpr_qaks: None,
                r_wfam: None,
                r_bfam: None,
                r_wkv_sh: None,
                r_wtpr_sh: None,
                bal_fam: Cell::new(0.0),
                bal_kv: Cell::new(0.0),
                bal_tpr: Cell::new(0.0),
                fwd_tick: Cell::new(0),
                last_gates: Cell::new([0.25; 4]),
                o_w: rng.normal_buf(dim * o_in_d, std_o),
                ffn_w1: rng.normal_buf(ffn_d * dim, std_d),
                ffn_w2: rng.normal_buf(
                    dim * ffn_d,
                    1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt(),
                ),
            };
        }

        let d_kv = dim;
        let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 {
            64
        } else {
            32
        };
        let h_kv = d_kv / hd_kv;

        if mem_kind == 2 {
            // Pure Spin-MES-KV + Shared Key-Shift (no DTPR-H / 4-expert router)
            let spin_conn = Some(SpinTrunkConn::new(dim, hd_kv, rng));
            return Self {
                is_moe: true,
                spin_swa,
                mem_kind,
                dim,
                n_heads,
                ffn_d,
                swa_win,
                chunk_kv,
                cap_kv,
                tau_kv,
                norm1: Buf::from_slice(&vec![1.0; dim]),
                post_norm1: Buf::from_slice(&vec![1.0; dim]),
                norm2: Buf::from_slice(&vec![1.0; dim]),
                post_norm2: Buf::from_slice(&vec![1.0; dim]),
                swa_qkv: None,
                swa_qn: None,
                swa_kn: None,
                spin_conn,
                kv_ks_w: Some(rng.normal_buf(h_kv * dim, 0.1 * std_d)),
                kv_qkv: Some(rng.normal_buf(3 * d_kv * dim, std_d)),
                kv_qn: Some(Buf::from_slice(&vec![1.0; hd_kv])),
                kv_kn: Some(Buf::from_slice(&vec![1.0; hd_kv])),
                kv_beta: Some(rng.normal_buf(h_kv * dim, 0.1 * std_d)),
                kv_gloc: Some(rng.normal_buf(h_kv * dim, 0.1 * std_d)),
                kv_gglb: Some(rng.normal_buf(h_kv * dim, 0.1 * std_d)),
                tpr_main: None,
                tpr_gates: None,
                tpr_qaks: None,
                r_wfam: None,
                r_bfam: None,
                r_wkv_sh: None,
                r_wtpr_sh: None,
                bal_fam: Cell::new(0.0),
                bal_kv: Cell::new(0.0),
                bal_tpr: Cell::new(0.0),
                fwd_tick: Cell::new(0),
                last_gates: Cell::new([0.5, 0.5, 0.0, 0.0]),
                o_w: rng.normal_buf(dim * o_in_d, std_o),
                ffn_w1: rng.normal_buf(ffn_d * dim, std_d),
                ffn_w2: rng.normal_buf(
                    dim * ffn_d,
                    1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt(),
                ),
            };
        }

        let d_tpr = dim / 2;
        let h_tpr = d_tpr / 16;
        let std_ke = 1.0 / ((d_kv / 2) as f32).sqrt();
        let std_te = 1.0 / ((d_tpr / 2) as f32).sqrt();
        let spin_conn = if mem_kind == 1 {
            Some(SpinTrunkConn::new(dim, hd_kv, rng))
        } else {
            None
        };

        Self {
            is_moe: true,
            spin_swa,
            mem_kind,
            dim,
            n_heads,
            ffn_d,
            swa_win,
            chunk_kv,
            cap_kv,
            tau_kv,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            post_norm1: Buf::from_slice(&vec![1.0; dim]),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            post_norm2: Buf::from_slice(&vec![1.0; dim]),
            swa_qkv: None,
            swa_qn: None,
            swa_kn: None,
            spin_conn,
            kv_ks_w: None,
            kv_qkv: Some(rng.normal_buf(3 * d_kv * dim, std_d)),
            kv_qn: Some(Buf::from_slice(&vec![1.0; hd_kv])),
            kv_kn: Some(Buf::from_slice(&vec![1.0; hd_kv])),
            kv_beta: Some(rng.normal_buf(h_kv * dim, 0.1 * std_d)),
            kv_gloc: Some(rng.normal_buf(h_kv * dim, 0.1 * std_d)),
            kv_gglb: Some(rng.normal_buf(h_kv * dim, 0.1 * std_d)),
            tpr_main: Some(rng.normal_buf(5 * d_tpr * dim, std_d)),
            tpr_gates: Some(rng.normal_buf(2 * h_tpr * dim, 0.1 * std_d)),
            tpr_qaks: Some(make_dyn_qaks_w(dim, h_tpr, std_d, rng)),
            r_wfam: Some(rng.normal_buf(dim, 0.2 * std_d)),
            r_bfam: Some(Buf::from_slice(&[0.0f32])),
            r_wkv_sh: Some(rng.normal_buf(d_kv / 2, 0.5 * std_ke)),
            r_wtpr_sh: Some(rng.normal_buf(d_tpr / 2, 0.5 * std_te)),
            bal_fam: Cell::new(0.0),
            bal_kv: Cell::new(0.0),
            bal_tpr: Cell::new(0.0),
            fwd_tick: Cell::new(0),
            last_gates: Cell::new([0.25; 4]),
            o_w: rng.normal_buf(dim * o_in_d, std_o),
            ffn_w1: rng.normal_buf(ffn_d * dim, std_d),
            ffn_w2: rng.normal_buf(
                dim * ffn_d,
                1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt(),
            ),
        }
    }

    pub fn num_params(&self) -> usize {
        let mut ws = Vec::new();
        self.collect_weights(&mut ws);
        ws.into_iter().map(|b| b.len()).sum()
    }

    pub(crate) fn collect_weights<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.extend([&self.norm1, &self.post_norm1, &self.norm2, &self.post_norm2]);
        for opt in [
            &self.swa_qkv,
            &self.swa_qn,
            &self.swa_kn,
            &self.kv_ks_w,
            &self.kv_qkv,
            &self.kv_qn,
            &self.kv_kn,
            &self.kv_beta,
            &self.kv_gloc,
            &self.kv_gglb,
            &self.tpr_main,
            &self.tpr_gates,
            &self.tpr_qaks,
            &self.r_wfam,
            &self.r_bfam,
            &self.r_wkv_sh,
            &self.r_wtpr_sh,
        ] {
            if let Some(ref b) = opt {
                out.push(b);
            }
        }
        if let Some(ref sc) = self.spin_conn {
            sc.collect_weights(out);
        }
        out.extend([&self.o_w, &self.ffn_w1, &self.ffn_w2]);
    }

    pub(crate) fn collect_weights_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.extend([
            &mut self.norm1,
            &mut self.post_norm1,
            &mut self.norm2,
            &mut self.post_norm2,
        ]);
        for opt in [
            &mut self.swa_qkv,
            &mut self.swa_qn,
            &mut self.swa_kn,
            &mut self.kv_ks_w,
            &mut self.kv_qkv,
            &mut self.kv_qn,
            &mut self.kv_kn,
            &mut self.kv_beta,
            &mut self.kv_gloc,
            &mut self.kv_gglb,
            &mut self.tpr_main,
            &mut self.tpr_gates,
            &mut self.tpr_qaks,
            &mut self.r_wfam,
            &mut self.r_bfam,
            &mut self.r_wkv_sh,
            &mut self.r_wtpr_sh,
        ] {
            if let Some(ref mut b) = opt {
                out.push(b);
            }
        }
        if let Some(ref mut sc) = self.spin_conn {
            sc.collect_weights_mut(out);
        }
        out.extend([&mut self.o_w, &mut self.ffn_w1, &mut self.ffn_w2]);
    }

    pub(crate) fn apply_moe_balance_means(&self, mg: [f32; 4]) {
        if self.mem_kind == 2 {
            return;
        }
        self.last_gates.set(mg);
        let pk_mean = mg[0] + mg[1];
        let pt_mean = mg[2] + mg[3];
        let kv0_frac = mg[0] / pk_mean.max(1e-4);
        let tpr0_frac = mg[2] / pt_mean.max(1e-4);
        let bf_cur = self.bal_fam.get();
        let bf_next = if pk_mean < 0.05 {
            (bf_cur + 0.15 * (0.05 - pk_mean)).clamp(-2.5, 2.5)
        } else if pk_mean > 0.95 {
            (bf_cur + 0.15 * (0.95 - pk_mean)).clamp(-2.5, 2.5)
        } else {
            bf_cur * 0.98
        };
        self.bal_fam.set(bf_next);
        if pk_mean > 0.04 {
            self.bal_kv
                .set((self.bal_kv.get() + 0.12 * (0.5 - kv0_frac)).clamp(-2.0, 2.0));
        }
        if pt_mean > 0.04 {
            self.bal_tpr
                .set((self.bal_tpr.get() + 0.12 * (0.5 - tpr0_frac)).clamp(-2.0, 2.0));
        }
    }

    pub(crate) fn forward(
        &self,
        x_in: &Buf,
        batch: usize,
        seq_len: usize,
        keep_tape: bool,
        update_balance_slot: Option<usize>,
    ) -> (Buf, Option<TrunkBlockTape>) {
        let rows = batch * seq_len;
        let d = self.dim;
        let nh = self.n_heads;
        let hd = d / nh;
        let h1 = backend::rmsnorm(x_in, &self.norm1, rows, d, 1e-6);

        let (y_comb, mixer_tape) = if !self.is_moe {
            let qkv = backend::linear(&h1, self.swa_qkv.as_ref().unwrap(), rows, d, 3 * d);
            let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
            let q_n = backend::rmsnorm(&q_pre, self.swa_qn.as_ref().unwrap(), rows * nh, hd, 1e-6);
            let k_n = backend::rmsnorm(&k_pre, self.swa_kn.as_ref().unwrap(), rows * nh, hd, 1e-6);
            if let Some(ref sc) = self.spin_conn {
                let (q_sp, k_sp, v_sp, spin_tape, ct_opt) = sc.fwd(
                    &h1, &q_n, &k_n, &v_pre, batch, seq_len, d, nh, hd, 10000.0, true, 1.0,
                    keep_tape,
                );
                let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
                    &q_sp,
                    &k_sp,
                    &v_sp,
                    batch,
                    seq_len,
                    nh,
                    hd,
                    Some(self.swa_win),
                );
                let yc = backend::spin_o_pullback_fwd(&o_attn, &spin_tape, batch, seq_len, nh, hd);
                let mt = if keep_tape {
                    Some(TrunkMixerTape::SwaSpin {
                        q_pre,
                        k_pre,
                        v_pre,
                        q_n,
                        k_n,
                        q_sp,
                        k_sp,
                        v_sp,
                        o_attn,
                        lse,
                        conn_tape: ct_opt.unwrap(),
                    })
                } else {
                    None
                };
                (yc, mt)
            } else {
                let mut q_attn = q_n;
                let mut k_attn = k_n;
                backend::rope_qk_inplace_batched(
                    &mut q_attn,
                    &mut k_attn,
                    batch,
                    seq_len,
                    nh,
                    hd,
                    0,
                    10000.0,
                );
                let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
                    &q_attn,
                    &k_attn,
                    &v_pre,
                    batch,
                    seq_len,
                    nh,
                    hd,
                    Some(self.swa_win),
                );
                let yc = clone_buf(&o_attn);
                let mt = if keep_tape {
                    Some(TrunkMixerTape::Swa {
                        q_pre,
                        k_pre,
                        v_pre,
                        q_attn,
                        k_attn,
                        o_attn,
                        lse,
                    })
                } else {
                    None
                };
                (yc, mt)
            }
        } else if self.mem_kind == 2 {
            // Pure Spin-MES-KV + Shared Key-Shift (no DTPR-H / 4-expert router)
            let d_kv = d;
            let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 {
                64
            } else {
                32
            };
            let h_kv = d_kv / hd_kv;

            let (q_pre_kv, k_pre_kv, v_pre_kv, ks_logit, beta_kv_raw, gloc_kv, gglb_kv) =
                if backend::is_fast_gemm() {
                    let (mut qp, mut kp, mut vp) = (
                        Buf::uninit(rows * d_kv),
                        Buf::uninit(rows * d_kv),
                        Buf::uninit(rows * d_kv),
                    );
                    let (mut ks, mut bk, mut gl, mut gg) = (
                        Buf::uninit(rows * h_kv),
                        Buf::uninit(rows * h_kv),
                        Buf::uninit(rows * h_kv),
                        Buf::uninit(rows * h_kv),
                    );
                    let ws = [
                        (self.kv_qkv.as_ref().unwrap(), 3 * d_kv),
                        (self.kv_ks_w.as_ref().unwrap(), h_kv),
                        (self.kv_beta.as_ref().unwrap(), h_kv),
                        (self.kv_gloc.as_ref().unwrap(), h_kv),
                        (self.kv_gglb.as_ref().unwrap(), h_kv),
                    ];
                    let mut os = [
                        (&mut qp, d_kv),
                        (&mut kp, d_kv),
                        (&mut vp, d_kv),
                        (&mut ks, h_kv),
                        (&mut bk, h_kv),
                        (&mut gl, h_kv),
                        (&mut gg, h_kv),
                    ];
                    backend::multi_linear_fwd_bf16(&h1, &ws, &mut os, rows, d);
                    (qp, kp, vp, ks, bk, gl, gg)
                } else {
                    let qkv_kv =
                        backend::linear(&h1, self.kv_qkv.as_ref().unwrap(), rows, d, 3 * d_kv);
                    let (qp, kp, vp) = backend::qkv_split(&qkv_kv, rows, d_kv);
                    let ks = backend::linear(&h1, self.kv_ks_w.as_ref().unwrap(), rows, d, h_kv);
                    let bk = backend::linear(&h1, self.kv_beta.as_ref().unwrap(), rows, d, h_kv);
                    let gl = backend::linear(&h1, self.kv_gloc.as_ref().unwrap(), rows, d, h_kv);
                    let gg = backend::linear(&h1, self.kv_gglb.as_ref().unwrap(), rows, d, h_kv);
                    (qp, kp, vp, ks, bk, gl, gg)
                };

            let q_norm_kv = backend::rmsnorm(
                &q_pre_kv,
                self.kv_qn.as_ref().unwrap(),
                rows * h_kv,
                hd_kv,
                1e-6,
            );
            let k_norm_kv = backend::rmsnorm(
                &k_pre_kv,
                self.kv_kn.as_ref().unwrap(),
                rows * h_kv,
                hd_kv,
                1e-6,
            );
            let k_ks_kv = backend::mes_key_shift_fwd(
                &k_norm_kv, &q_norm_kv, &ks_logit, batch, seq_len, h_kv, hd_kv,
            );

            let sc = self.spin_conn.as_ref().unwrap();
            let (q_sp_kv, k_sp_kv, v_sp_kv, spin_tape, ct_opt) = sc.fwd(
                &h1, &q_norm_kv, &k_ks_kv, &v_pre_kv, batch, seq_len, d, h_kv, hd_kv, 10000.0,
                false, 0.50, keep_tape,
            );
            let (o_swa_kv, lse_swa_kv) = backend::online_sdpa_fwd_lse_batched(
                &q_sp_kv,
                &k_sp_kv,
                &v_sp_kv,
                batch,
                seq_len,
                h_kv,
                hd_kv,
                Some(self.chunk_kv),
            );
            let (mes_tape, o_lm_kv, lse_lm_kv) = backend::mes_kv_fwd(
                &q_sp_kv,
                &k_sp_kv,
                &v_sp_kv,
                &beta_kv_raw,
                batch,
                seq_len,
                h_kv,
                hd_kv,
                self.chunk_kv,
                self.cap_kv,
                self.tau_kv,
            );
            let y_kv_gauge = backend::mes_lse_merge_fwd(
                &o_swa_kv,
                &lse_swa_kv,
                &o_lm_kv,
                &lse_lm_kv,
                &gloc_kv,
                &gglb_kv,
                batch,
                seq_len,
                h_kv,
                hd_kv,
            );
            let yc =
                backend::spin_o_pullback_fwd(&y_kv_gauge, &spin_tape, batch, seq_len, h_kv, hd_kv);
            let mt = if keep_tape {
                Some(TrunkMixerTape::PureSpinMesKv {
                    d_kv,
                    h_kv,
                    hd_kv,
                    q_pre_kv,
                    k_pre_kv,
                    v_pre_kv,
                    q_norm_kv,
                    k_norm_kv,
                    ks_logit,
                    k_ks_kv,
                    q_sp_kv,
                    k_sp_kv,
                    v_sp_kv,
                    beta_kv_raw,
                    gloc_kv,
                    gglb_kv,
                    o_swa_kv,
                    lse_swa_kv,
                    o_lm_kv,
                    lse_lm_kv,
                    mes_tape,
                    y_kv_gauge,
                    conn_tape: ct_opt.unwrap(),
                })
            } else {
                None
            };
            (yc, mt)
        } else {
            let d_kv = d;
            let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 {
                64
            } else {
                32
            };
            let h_kv = d_kv / hd_kv;
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;

            // 1 & 2. Fused 8-in-1 BF16 Super-GEMM across all MES-KV + QAKS DTPR-H + Router projections
            let (
                q_pre_kv,
                k_pre_kv,
                v_pre_kv,
                beta_kv_raw,
                gloc_kv,
                gglb_kv,
                proj_tpr,
                gates_tpr,
                gv_tpr,
                z_fam_raw,
            ) = if backend::is_fast_gemm() {
                let (mut qp, mut kp, mut vp) = (
                    Buf::uninit(rows * d_kv),
                    Buf::uninit(rows * d_kv),
                    Buf::uninit(rows * d_kv),
                );
                let (mut bk, mut gl, mut gg) = (
                    Buf::uninit(rows * h_kv),
                    Buf::uninit(rows * h_kv),
                    Buf::uninit(rows * h_kv),
                );
                let (mut pt, mut gt, mut gv, mut zf) = (
                    Buf::uninit(rows * 5 * d_tpr),
                    Buf::uninit(rows * 2 * h_tpr),
                    Buf::uninit(rows * 2 * h_tpr),
                    Buf::uninit(rows),
                );
                let ws = [
                    (self.kv_qkv.as_ref().unwrap(), 3 * d_kv),
                    (self.kv_beta.as_ref().unwrap(), h_kv),
                    (self.kv_gloc.as_ref().unwrap(), h_kv),
                    (self.kv_gglb.as_ref().unwrap(), h_kv),
                    (self.tpr_main.as_ref().unwrap(), 5 * d_tpr),
                    (self.tpr_gates.as_ref().unwrap(), 2 * h_tpr),
                    (self.tpr_qaks.as_ref().unwrap(), 2 * h_tpr),
                    (self.r_wfam.as_ref().unwrap(), 1),
                ];
                let mut os = [
                    (&mut qp, d_kv),
                    (&mut kp, d_kv),
                    (&mut vp, d_kv),
                    (&mut bk, h_kv),
                    (&mut gl, h_kv),
                    (&mut gg, h_kv),
                    (&mut pt, 5 * d_tpr),
                    (&mut gt, 2 * h_tpr),
                    (&mut gv, 2 * h_tpr),
                    (&mut zf, 1),
                ];
                backend::multi_linear_fwd_bf16(&h1, &ws, &mut os, rows, d);
                (qp, kp, vp, bk, gl, gg, pt, gt, gv, zf)
            } else {
                let qkv_kv = backend::linear(&h1, self.kv_qkv.as_ref().unwrap(), rows, d, 3 * d_kv);
                let (qp, kp, vp) = backend::qkv_split(&qkv_kv, rows, d_kv);
                let bk = backend::linear(&h1, self.kv_beta.as_ref().unwrap(), rows, d, h_kv);
                let gl = backend::linear(&h1, self.kv_gloc.as_ref().unwrap(), rows, d, h_kv);
                let gg = backend::linear(&h1, self.kv_gglb.as_ref().unwrap(), rows, d, h_kv);
                let pt = backend::linear(&h1, self.tpr_main.as_ref().unwrap(), rows, d, 5 * d_tpr);
                let gt = backend::linear(&h1, self.tpr_gates.as_ref().unwrap(), rows, d, 2 * h_tpr);
                let gv = backend::linear(&h1, self.tpr_qaks.as_ref().unwrap(), rows, d, 2 * h_tpr);
                let zf = backend::linear(&h1, self.r_wfam.as_ref().unwrap(), rows, d, 1);
                (qp, kp, vp, bk, gl, gg, pt, gt, gv, zf)
            };

            let q_norm_kv = backend::rmsnorm(
                &q_pre_kv,
                self.kv_qn.as_ref().unwrap(),
                rows * h_kv,
                hd_kv,
                1e-6,
            );
            let k_norm_kv = backend::rmsnorm(
                &k_pre_kv,
                self.kv_kn.as_ref().unwrap(),
                rows * h_kv,
                hd_kv,
                1e-6,
            );
            let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta_tpr_raw) =
                backend::tpr_prep_fwd(&proj_tpr, &gates_tpr, rows, h_tpr, 1, 0);
            let (r1_sh, r1_sh_inv) =
                backend::qaks_swiglu_fwd(&r1, &q1, &gv_tpr, None, batch, seq_len, h_tpr);

            // 3. Key-Query Aligned 4-Expert CUDA Router (zero-sync async device gate accumulation)
            let sample_slot = if let Some(slot) = update_balance_slot {
                let tick = self.fwd_tick.get();
                self.fwd_tick.set(tick + 1);
                if tick % 4 == 0 {
                    Some(slot)
                } else {
                    None
                }
            } else {
                None
            };
            let (probs4, beta_kv_routed, _) = backend::moe4_prep_fwd(
                &z_fam_raw,
                self.r_bfam.as_ref().unwrap(),
                &k_norm_kv,
                &q_norm_kv,
                &beta_kv_raw,
                &q1,
                self.r_wkv_sh.as_ref().unwrap(),
                self.r_wtpr_sh.as_ref().unwrap(),
                self.bal_fam.get(),
                self.bal_kv.get(),
                self.bal_tpr.get(),
                false,
                rows,
                d_kv,
                h_kv,
                d_tpr,
            );
            if let Some(slot) = sample_slot {
                #[cfg(feature = "cuda")]
                backend::moe4_gates_accum_async(&probs4, rows, slot);
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = slot;
                    let pv = probs4.to_vec();
                    let mut sums = [0.0f32; 4];
                    for r in 0..rows {
                        for k in 0..4 {
                            sums[k] += pv[r * 4 + k];
                        }
                    }
                    let inv = 1.0 / (rows.max(1) as f32);
                    self.apply_moe_balance_means([
                        sums[0] * inv,
                        sums[1] * inv,
                        sums[2] * inv,
                        sums[3] * inv,
                    ]);
                }
            }

            // 4. Fused NoPE or Spin(4) Origin-Gauge MES-KV #0 + #1
            let (y_kv, o_swa_kv, lse_swa_kv, o_lm_kv, lse_lm_kv, mes_tape, kv_spin_saved) =
                if let Some(ref sc) = self.spin_conn {
                    let (q_sp, k_sp, v_sp, spin_tape, ct_opt) = sc.fwd(
                        &h1, &q_norm_kv, &k_norm_kv, &v_pre_kv, batch, seq_len, d, h_kv, hd_kv,
                        10000.0, false, 0.50, keep_tape,
                    );
                    let (oswa, lswa) = backend::online_sdpa_fwd_lse_batched(
                        &q_sp,
                        &k_sp,
                        &v_sp,
                        batch,
                        seq_len,
                        h_kv,
                        hd_kv,
                        Some(self.chunk_kv),
                    );
                    let (mtape, olm, llm) = backend::mes_kv_fwd(
                        &q_sp,
                        &k_sp,
                        &v_sp,
                        &beta_kv_routed,
                        batch,
                        seq_len,
                        h_kv,
                        hd_kv,
                        self.chunk_kv,
                        self.cap_kv,
                        self.tau_kv,
                    );
                    let y_gauge = backend::mes_lse_merge_fwd(
                        &oswa, &lswa, &olm, &llm, &gloc_kv, &gglb_kv, batch, seq_len, h_kv, hd_kv,
                    );
                    let y_pull = backend::spin_o_pullback_fwd(
                        &y_gauge, &spin_tape, batch, seq_len, h_kv, hd_kv,
                    );
                    let saved = if keep_tape {
                        Some((q_sp, k_sp, v_sp, y_gauge, ct_opt.unwrap()))
                    } else {
                        None
                    };
                    (y_pull, oswa, lswa, olm, llm, mtape, saved)
                } else {
                    let (oswa, lswa) = backend::online_sdpa_fwd_lse_batched(
                        &q_norm_kv,
                        &k_norm_kv,
                        &v_pre_kv,
                        batch,
                        seq_len,
                        h_kv,
                        hd_kv,
                        Some(self.chunk_kv),
                    );
                    let (mtape, olm, llm) = backend::mes_kv_fwd(
                        &q_norm_kv,
                        &k_norm_kv,
                        &v_pre_kv,
                        &beta_kv_routed,
                        batch,
                        seq_len,
                        h_kv,
                        hd_kv,
                        self.chunk_kv,
                        self.cap_kv,
                        self.tau_kv,
                    );
                    let y_m = backend::mes_lse_merge_fwd(
                        &oswa, &lswa, &olm, &llm, &gloc_kv, &gglb_kv, batch, seq_len, h_kv, hd_kv,
                    );
                    (y_m, oswa, lswa, olm, llm, mtape, None)
                };

            // 5. Fused Bank-Free DTPR-H #0 + #1
            let (y_tpr, s_ckpt_tpr) = backend::tri_delta_tpr_fwd(
                &r1_sh,
                &r2,
                &q1,
                &q2,
                &f,
                &gamma,
                &beta_tpr_raw,
                batch,
                seq_len,
                h_tpr,
            );

            // 6. Router-Weighted 4-Expert Readout Combination -> [rows, d_kv + d_tpr]
            let yc = backend::moe4_combine_fwd(&y_kv, &y_tpr, &probs4, rows, d_kv, h_kv, d_tpr);
            let mt = if keep_tape {
                Some(TrunkMixerTape::MesMoe {
                    d_kv,
                    h_kv,
                    hd_kv,
                    d_tpr,
                    h_tpr,
                    q_pre_kv,
                    k_pre_kv,
                    v_pre_kv,
                    q_norm_kv,
                    k_norm_kv,
                    gloc_kv,
                    gglb_kv,
                    o_swa_kv,
                    lse_swa_kv,
                    o_lm_kv,
                    lse_lm_kv,
                    mes_tape,
                    y_kv,
                    kv_spin_saved,
                    r1,
                    r1_inv,
                    r2,
                    r2_inv,
                    r1_sh,
                    r1_sh_inv,
                    gv_tpr,
                    q1,
                    q1_inv,
                    q2,
                    q2_inv,
                    f,
                    gamma,
                    beta_tpr_raw,
                    s_ckpt_tpr,
                    y_tpr,
                    probs4,
                    beta_kv_routed,
                })
            } else {
                None
            };
            (yc, mt)
        };

        let o_in_d = self.o_in_dim();
        let o_proj = backend::linear(&y_comb, &self.o_w, rows, o_in_d, d);
        let x_mid = backend::rmsnorm_add(&o_proj, &self.post_norm1, x_in, rows, d, 1e-6);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2, rows, d, 1e-6);
        let (f2, u_bf16, f1, f_act) = if backend::is_fast_gemm() {
            let (f2_b, u_b) = backend::ffn_relu2_nores_fwd_bf16(
                &h2,
                &self.ffn_w1,
                &self.ffn_w2,
                rows,
                d,
                self.ffn_d,
            );
            (f2_b, if keep_tape { Some(u_b) } else { None }, None, None)
        } else {
            let f1_b = backend::linear(&h2, &self.ffn_w1, rows, d, self.ffn_d);
            let fa_b = backend::relu2(&f1_b);
            let f2_b = backend::linear(&fa_b, &self.ffn_w2, rows, self.ffn_d, d);
            if keep_tape {
                (f2_b, None, Some(f1_b), Some(fa_b))
            } else {
                (f2_b, None, None, None)
            }
        };
        let x_out = backend::rmsnorm_add(&f2, &self.post_norm2, &x_mid, rows, d, 1e-6);

        let tape = if keep_tape {
            Some(TrunkBlockTape {
                rows,
                batch,
                seq_len,
                x_in: clone_buf(x_in),
                h1,
                mixer_tape: mixer_tape.unwrap(),
                y_comb,
                o_proj,
                x_mid,
                h2,
                u_bf16,
                f1,
                f_act,
                f2,
            })
        } else {
            None
        };
        (x_out, tape)
    }
}
