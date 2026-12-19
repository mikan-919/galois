#[allow(unused_imports)]
use super::*;

// =============================================================================
// 2. DeepSeek-Style Shared + 8-Routed Top-1 Sparse MoE Transformer (Suite 3)
// =============================================================================

pub(crate) const N_ROUTED: usize = 8;

pub(crate) struct ExpertFfn {
    pub(crate) w_up: Param,
    pub(crate) w_down: Param,
}

impl ExpertFfn {
    pub(crate) fn new(dim: usize, ffn_d: usize, n_layers: usize, rng: &mut Rng) -> Self {
        let std_in = (1.0 / dim as f32).sqrt();
        let std_down = (1.0 / (2.0 * n_layers as f32 * ffn_d as f32)).sqrt();
        Self {
            w_up: Param::new(rng.normal_buf(2 * ffn_d * dim, std_in)),
            w_down: Param::new(rng.normal_buf(dim * ffn_d, std_down)),
        }
    }
    pub(crate) fn param_count(&self) -> usize {
        self.w_up.len() + self.w_down.len()
    }
    pub(crate) fn zero_grad(&mut self) {
        self.w_up.zero_grad();
        self.w_down.zero_grad();
    }
}

pub(crate) struct MoeLayer {
    pub(crate) dim: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) ffn_d: usize,
    pub(crate) norm1: Param,
    pub(crate) wqkv: Param,
    pub(crate) q_norm: Param,
    pub(crate) k_norm: Param,
    pub(crate) wo: Param,
    pub(crate) norm2: Param,
    pub(crate) w_router: Param,
    pub(crate) shared_exp: ExpertFfn,
    pub(crate) routed_exps: Vec<ExpertFfn>,
    pub(crate) last_counts: [usize; N_ROUTED],
}

pub(crate) struct RoutedSubTape {
    pub(crate) rows_idx: Vec<usize>,
    pub(crate) h_in: Buf,
    pub(crate) ab: Buf,
    pub(crate) act: Buf,
    pub(crate) out_v: Vec<f32>,
    pub(crate) gates: Vec<f32>,
}

pub(crate) struct MoeTape {
    pub(crate) x_in: Buf,
    pub(crate) h1: Buf,
    pub(crate) qkv_packed: Option<Buf>,
    pub(crate) q_raw: Buf,
    pub(crate) k_raw: Buf,
    pub(crate) v_raw: Buf,
    pub(crate) q_rot: Buf,
    pub(crate) k_rot: Buf,
    pub(crate) o_attn: Buf,
    pub(crate) lse: Buf,
    pub(crate) x_mid: Buf,
    pub(crate) h2: Buf,
    pub(crate) sh_ab: Buf,
    pub(crate) sh_act: Buf,
    pub(crate) chosen_exp: Vec<usize>,
    pub(crate) routed_tapes: Vec<Option<RoutedSubTape>>,
    pub(crate) gpu_moe_pack: Option<MoeGpuPackTape>,
}

impl MoeLayer {
    pub(crate) fn new(
        dim: usize,
        n_heads: usize,
        ffn_d: usize,
        n_layers: usize,
        rng: &mut Rng,
    ) -> Self {
        let head_dim = dim / n_heads;
        let std_in = (1.0 / dim as f32).sqrt();
        let std_out = (1.0 / (2.0 * n_layers as f32 * dim as f32)).sqrt();
        let ones_d = Buf::from_slice(&vec![1.0f32; dim]);
        let ones_hd = Buf::from_slice(&vec![1.0f32; head_dim]);
        let w_router = Param::new(rng.normal_buf(N_ROUTED * dim, 0.08));
        let shared_exp = ExpertFfn::new(dim, ffn_d, n_layers, rng);
        let mut routed_exps = Vec::with_capacity(N_ROUTED);
        for _ in 0..N_ROUTED {
            routed_exps.push(ExpertFfn::new(dim, ffn_d, n_layers, rng));
        }
        Self {
            dim,
            n_heads,
            head_dim,
            ffn_d,
            norm1: Param::new(clone_buf(&ones_d)),
            wqkv: Param::new(rng.normal_buf(3 * dim * dim, std_in)),
            q_norm: Param::new(clone_buf(&ones_hd)),
            k_norm: Param::new(ones_hd),
            wo: Param::new(rng.normal_buf(dim * dim, std_out)),
            norm2: Param::new(ones_d),
            w_router,
            shared_exp,
            routed_exps,
            last_counts: [0; N_ROUTED],
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        self.norm1.len()
            + self.wqkv.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.wo.len()
            + self.norm2.len()
            + self.w_router.len()
            + self.shared_exp.param_count()
            + self
                .routed_exps
                .iter()
                .map(|e| e.param_count())
                .sum::<usize>()
    }

    pub(crate) fn zero_grad(&mut self) {
        self.norm1.zero_grad();
        self.wqkv.zero_grad();
        self.q_norm.zero_grad();
        self.k_norm.zero_grad();
        self.wo.zero_grad();
        self.norm2.zero_grad();
        self.w_router.zero_grad();
        self.shared_exp.zero_grad();
        for e in &mut self.routed_exps {
            e.zero_grad();
        }
    }

    pub(crate) fn forward(&mut self, x_in: Buf, batch: usize, seq_len: usize) -> (Buf, MoeTape) {
        let rows = batch * seq_len;
        #[cfg(feature = "cuda")]
        if is_rc_fast() && self.head_dim == 64 && self.dim <= 1024 && (self.dim & 127) == 0 {
            let (h1_bf16, x_mid_opt) =
                fast_rmsnorm_bf16_and_res_d384(&x_in, &self.norm1.w, rows, self.dim, 1e-5, true);
            let mut x_mid = x_mid_opt.unwrap();
            let (qkv_bf16, q_rot, k_rot, v_raw) = fast_qkv_bf16_fwd_d64(
                &h1_bf16,
                &self.wqkv.w,
                &self.q_norm.w,
                &self.k_norm.w,
                batch,
                seq_len,
                self.n_heads,
            );
            let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
                &q_rot,
                &k_rot,
                &v_raw,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
                None,
            );
            fast_wo_res_fwd_bf16(&o_attn, &self.wo.w, &mut x_mid, rows, self.dim);
            let (h2_bf16, _) =
                fast_rmsnorm_bf16_and_res_d384(&x_mid, &self.norm2.w, rows, self.dim, 1e-5, false);
            let mut sh_out = Buf::uninit(rows * self.dim);
            let sh_ab_bf16 = fast_ffn_swiglu_res_fwd_bf16(
                &h2_bf16,
                &self.shared_exp.w_up.w,
                &self.shared_exp.w_down.w,
                &mut sh_out,
                rows,
                self.dim,
                self.ffn_d,
                0.0,
            );
            let (x_out, gpu_pack) = fast_moe_ffn_fwd_bf16(self, &x_mid, h2_bf16, &sh_out, rows);
            return (
                x_out,
                MoeTape {
                    x_in,
                    h1: h1_bf16,
                    qkv_packed: Some(qkv_bf16),
                    q_raw: Buf::uninit(0),
                    k_raw: Buf::uninit(0),
                    v_raw,
                    q_rot,
                    k_rot,
                    o_attn,
                    lse,
                    x_mid,
                    h2: Buf::uninit(0),
                    sh_ab: sh_ab_bf16,
                    sh_act: Buf::uninit(0),
                    chosen_exp: Vec::new(),
                    routed_tapes: Vec::new(),
                    gpu_moe_pack: Some(gpu_pack),
                },
            );
        }

        let h1 = backend::rmsnorm(&x_in, &self.norm1.w, rows, self.dim, 1e-5);
        let qkv = backend::linear(&h1, &self.wqkv.w, rows, self.dim, 3 * self.dim);
        let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, self.dim);
        let mut q_rot = backend::rmsnorm(
            &q_raw,
            &self.q_norm.w,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );
        let mut k_rot = backend::rmsnorm(
            &k_raw,
            &self.k_norm.w,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );
        backend::rope_qk_inplace_batched(
            &mut q_rot,
            &mut k_rot,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            0,
            2000.0,
        );
        let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
            &q_rot,
            &k_rot,
            &v_raw,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            None,
        );
        let proj = backend::linear(&o_attn, &self.wo.w, rows, self.dim, self.dim);
        let x_mid = backend::axpy(&x_in, &proj, 1.0);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2.w, rows, self.dim, 1e-5);

        let sh_ab = backend::linear(&h2, &self.shared_exp.w_up.w, rows, self.dim, 2 * self.ffn_d);
        let sh_act = backend::swiglu(&sh_ab, rows, self.ffn_d);
        let sh_out = backend::linear(
            &sh_act,
            &self.shared_exp.w_down.w,
            rows,
            self.ffn_d,
            self.dim,
        );

        let r_logits = backend::linear(&h2, &self.w_router.w, rows, self.dim, N_ROUTED).to_vec();
        let h2_v = h2.to_vec();
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); N_ROUTED];
        let mut bucket_gates: Vec<Vec<f32>> = vec![Vec::new(); N_ROUTED];
        let mut chosen_exp = vec![0usize; rows];

        for r in 0..rows {
            let mut best_e = 0usize;
            let mut best_z = f32::NEG_INFINITY;
            for e in 0..N_ROUTED {
                let z = r_logits[r * N_ROUTED + e];
                if z > best_z {
                    best_z = z;
                    best_e = e;
                }
            }
            let g = 1.0 / (1.0 + (-best_z).exp());
            chosen_exp[r] = best_e;
            buckets[best_e].push(r);
            bucket_gates[best_e].push(g);
        }

        let mut comb_v = sh_out.to_vec();
        let mut routed_tapes = Vec::with_capacity(N_ROUTED);
        for e in 0..N_ROUTED {
            let m_e = buckets[e].len();
            self.last_counts[e] = m_e;
            if m_e == 0 {
                routed_tapes.push(None);
                continue;
            }
            let mut he_v = vec![0.0f32; m_e * self.dim];
            for (i, &r) in buckets[e].iter().enumerate() {
                he_v[i * self.dim..(i + 1) * self.dim]
                    .copy_from_slice(&h2_v[r * self.dim..(r + 1) * self.dim]);
            }
            let h_in = Buf::from_slice(&he_v);
            let ab = backend::linear(
                &h_in,
                &self.routed_exps[e].w_up.w,
                m_e,
                self.dim,
                2 * self.ffn_d,
            );
            let act = backend::swiglu(&ab, m_e, self.ffn_d);
            let out_e = backend::linear(
                &act,
                &self.routed_exps[e].w_down.w,
                m_e,
                self.ffn_d,
                self.dim,
            );
            let out_v = out_e.to_vec();
            for (i, &r) in buckets[e].iter().enumerate() {
                let g = bucket_gates[e][i];
                for d in 0..self.dim {
                    comb_v[r * self.dim + d] += g * out_v[i * self.dim + d];
                }
            }
            routed_tapes.push(Some(RoutedSubTape {
                rows_idx: buckets[e].clone(),
                h_in,
                ab,
                act,
                out_v,
                gates: bucket_gates[e].clone(),
            }));
        }

        let x_out = backend::axpy(&x_mid, &Buf::from_slice(&comb_v), 1.0);
        (
            x_out,
            MoeTape {
                x_in,
                h1,
                qkv_packed: None,
                q_raw,
                k_raw,
                v_raw,
                q_rot,
                k_rot,
                o_attn,
                lse,
                x_mid,
                h2,
                sh_ab,
                sh_act,
                chosen_exp,
                routed_tapes,
                gpu_moe_pack: None,
            },
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn forward_eval(&self, mut x_in: Buf, batch: usize, seq_len: usize) -> Buf {
        let rows = batch * seq_len;
        let (h1_bf16, _) =
            fast_rmsnorm_bf16_and_res_d384(&x_in, &self.norm1.w, rows, self.dim, 1e-5, false);
        let (qkv_bf16, q_rot, k_rot, v_raw) = fast_qkv_bf16_fwd_d64(
            &h1_bf16,
            &self.wqkv.w,
            &self.q_norm.w,
            &self.k_norm.w,
            batch,
            seq_len,
            self.n_heads,
        );
        drop(h1_bf16);
        drop(qkv_bf16);
        let (o_attn, _lse) = backend::online_sdpa_fwd_lse_batched(
            &q_rot,
            &k_rot,
            &v_raw,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            None,
        );
        drop(q_rot);
        drop(k_rot);
        drop(v_raw);
        fast_wo_res_fwd_bf16(&o_attn, &self.wo.w, &mut x_in, rows, self.dim);
        drop(o_attn);
        let (h2_bf16, _) =
            fast_rmsnorm_bf16_and_res_d384(&x_in, &self.norm2.w, rows, self.dim, 1e-5, false);
        let mut sh_out = Buf::uninit(rows * self.dim);
        let _sh_ab = fast_ffn_swiglu_res_fwd_bf16(
            &h2_bf16,
            &self.shared_exp.w_up.w,
            &self.shared_exp.w_down.w,
            &mut sh_out,
            rows,
            self.dim,
            self.ffn_d,
            0.0,
        );
        fast_moe_ffn_eval_bf16(self, &x_in, &h2_bf16, &sh_out, rows)
    }

    pub(crate) fn backward(
        &mut self,
        dout: Buf,
        tape: MoeTape,
        batch: usize,
        seq_len: usize,
    ) -> Buf {
        let rows = batch * seq_len;
        #[cfg(feature = "cuda")]
        if let (Some(qkv_bf16), Some(gpu_pack)) = (tape.qkv_packed, tape.gpu_moe_pack) {
            let dh2_sh = fast_ffn_swiglu_bwd_bf16(
                &dout,
                &gpu_pack.h2_bf16,
                &tape.sh_ab,
                &self.shared_exp.w_up.w,
                &self.shared_exp.w_down.w,
                &mut self.shared_exp.w_up.g,
                &mut self.shared_exp.w_down.g,
                rows,
                self.dim,
                self.ffn_d,
            );
            drop(tape.sh_ab);

            let dh2_tot = fast_moe_ffn_bwd_bf16(self, &dout, dh2_sh, gpu_pack, rows);
            let mut dx_mid = backend::rmsnorm_backward(
                &tape.x_mid,
                &self.norm2.w,
                &dh2_tot,
                &mut self.norm2.g,
                rows,
                self.dim,
                1e-5,
            );
            drop(dh2_tot);
            drop(tape.x_mid);
            fast_axpy_inplace(&mut dx_mid, &dout, 1.0);
            drop(dout);

            let do_attn = backend::linear_backward(
                &dx_mid,
                &tape.o_attn,
                &self.wo.w,
                &mut self.wo.g,
                rows,
                self.dim,
                self.dim,
            );
            let (dq_rot, dk_rot, dv_raw) = backend::online_sdpa_backward_batched(
                &tape.q_rot,
                &tape.k_rot,
                &tape.v_raw,
                &tape.o_attn,
                &do_attn,
                &tape.lse,
                batch,
                seq_len,
                self.n_heads,
                self.head_dim,
                None,
            );
            drop(do_attn);
            drop(tape.o_attn);
            drop(tape.q_rot);
            drop(tape.k_rot);
            drop(tape.v_raw);
            drop(tape.lse);

            let dh1 = fast_qkv_bf16_bwd_d64(
                &tape.h1,
                &qkv_bf16,
                &self.wqkv.w,
                &self.q_norm.w,
                &self.k_norm.w,
                &dq_rot,
                &dk_rot,
                &dv_raw,
                &mut self.wqkv.g,
                &mut self.q_norm.g,
                &mut self.k_norm.g,
                batch,
                seq_len,
                self.n_heads,
            );
            drop(dq_rot);
            drop(dk_rot);
            drop(dv_raw);
            drop(qkv_bf16);
            drop(tape.h1);

            let mut dx1 = backend::rmsnorm_backward(
                &tape.x_in,
                &self.norm1.w,
                &dh1,
                &mut self.norm1.g,
                rows,
                self.dim,
                1e-5,
            );
            drop(dh1);
            drop(tape.x_in);
            fast_axpy_inplace(&mut dx1, &dx_mid, 1.0);
            return dx1;
        }

        let dsh_act = backend::linear_backward(
            &dout,
            &tape.sh_act,
            &self.shared_exp.w_down.w,
            &mut self.shared_exp.w_down.g,
            rows,
            self.ffn_d,
            self.dim,
        );
        let dsh_ab = backend::swiglu_backward(&tape.sh_ab, &dsh_act, rows, self.ffn_d);
        let dh2_sh = backend::linear_backward(
            &dsh_ab,
            &tape.h2,
            &self.shared_exp.w_up.w,
            &mut self.shared_exp.w_up.g,
            rows,
            self.dim,
            2 * self.ffn_d,
        );

        let dout_v = dout.to_vec();
        let mut dh2_routed = vec![0.0f32; rows * self.dim];
        let mut dr_logits = vec![0.0f32; rows * N_ROUTED];

        for (e, sub_opt) in tape.routed_tapes.into_iter().enumerate() {
            let Some(sub) = sub_opt else {
                continue;
            };
            let m_e = sub.rows_idx.len();
            let mut dy_e = vec![0.0f32; m_e * self.dim];
            for (i, &r) in sub.rows_idx.iter().enumerate() {
                let g = sub.gates[i];
                let mut dot_dy_y = 0.0f32;
                for d in 0..self.dim {
                    let dy = dout_v[r * self.dim + d];
                    dy_e[i * self.dim + d] = g * dy;
                    dot_dy_y += dy * sub.out_v[i * self.dim + d];
                }
                debug_assert_eq!(tape.chosen_exp[r], e);
                dr_logits[r * N_ROUTED + e] = dot_dy_y * g * (1.0 - g);
            }
            let dy_buf = Buf::from_slice(&dy_e);
            let exp = &mut self.routed_exps[e];
            let dact = backend::linear_backward(
                &dy_buf,
                &sub.act,
                &exp.w_down.w,
                &mut exp.w_down.g,
                m_e,
                self.ffn_d,
                self.dim,
            );
            let dab = backend::swiglu_backward(&sub.ab, &dact, m_e, self.ffn_d);
            let dh_in = backend::linear_backward(
                &dab,
                &sub.h_in,
                &exp.w_up.w,
                &mut exp.w_up.g,
                m_e,
                self.dim,
                2 * self.ffn_d,
            );
            let dh_in_v = dh_in.to_vec();
            for (i, &r) in sub.rows_idx.iter().enumerate() {
                for d in 0..self.dim {
                    dh2_routed[r * self.dim + d] += dh_in_v[i * self.dim + d];
                }
            }
        }

        let dh2_gate = backend::linear_backward(
            &Buf::from_slice(&dr_logits),
            &tape.h2,
            &self.w_router.w,
            &mut self.w_router.g,
            rows,
            self.dim,
            N_ROUTED,
        );
        let dh2_tot = backend::axpy(
            &backend::axpy(&dh2_sh, &Buf::from_slice(&dh2_routed), 1.0),
            &dh2_gate,
            1.0,
        );
        let dx_ffn = backend::rmsnorm_backward(
            &tape.x_mid,
            &self.norm2.w,
            &dh2_tot,
            &mut self.norm2.g,
            rows,
            self.dim,
            1e-5,
        );
        let dx_mid = backend::axpy(&dout, &dx_ffn, 1.0);

        let do_attn = backend::linear_backward(
            &dx_mid,
            &tape.o_attn,
            &self.wo.w,
            &mut self.wo.g,
            rows,
            self.dim,
            self.dim,
        );
        let (mut dq_rot, mut dk_rot, dv_raw) = backend::online_sdpa_backward_batched(
            &tape.q_rot,
            &tape.k_rot,
            &tape.v_raw,
            &tape.o_attn,
            &do_attn,
            &tape.lse,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            None,
        );
        backend::rope_qk_backward_inplace_batched(
            &mut dq_rot,
            &mut dk_rot,
            batch,
            seq_len,
            self.n_heads,
            self.head_dim,
            0,
            2000.0,
        );
        let dq_raw = backend::rmsnorm_backward(
            &tape.q_raw,
            &self.q_norm.w,
            &dq_rot,
            &mut self.q_norm.g,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );
        let dk_raw = backend::rmsnorm_backward(
            &tape.k_raw,
            &self.k_norm.w,
            &dk_rot,
            &mut self.k_norm.g,
            rows * self.n_heads,
            self.head_dim,
            1e-5,
        );
        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, self.dim);
        let dh1 = backend::linear_backward(
            &dqkv,
            &tape.h1,
            &self.wqkv.w,
            &mut self.wqkv.g,
            rows,
            self.dim,
            3 * self.dim,
        );
        let dx1 = backend::rmsnorm_backward(
            &tape.x_in,
            &self.norm1.w,
            &dh1,
            &mut self.norm1.g,
            rows,
            self.dim,
            1e-5,
        );
        backend::axpy(&dx_mid, &dx1, 1.0)
    }
}

pub(crate) struct SparseMoeTransformer {
    pub(crate) dim: usize,
    pub(crate) emb: Param,
    pub(crate) layers: Vec<MoeLayer>,
    pub(crate) norm_f: Param,
    pub(crate) head: Param,
    pub(crate) step: usize,
    pub(crate) tau_attn_cum: f64,
}

impl SparseMoeTransformer {
    pub(crate) fn new(
        dim: usize,
        n_heads: usize,
        n_layers: usize,
        ffn_d: usize,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let emb = Param::new(rng.normal_buf(256 * dim, 0.04));
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(MoeLayer::new(dim, n_heads, ffn_d, n_layers, &mut rng));
        }
        let norm_f = Param::new(Buf::from_slice(&vec![1.0f32; dim]));
        let head = Param::new(rng.normal_buf(256 * dim, (1.0 / dim as f32).sqrt()));
        Self {
            dim,
            emb,
            layers,
            norm_f,
            head,
            step: 0,
            tau_attn_cum: 0.0,
        }
    }

    pub(crate) fn clone_weights(&self) -> Self {
        let cp = |p: &Param| Param::new(clone_buf(&p.w));
        let ce = |e: &ExpertFfn| ExpertFfn {
            w_up: cp(&e.w_up),
            w_down: cp(&e.w_down),
        };
        let layers = self
            .layers
            .iter()
            .map(|l| MoeLayer {
                dim: l.dim,
                n_heads: l.n_heads,
                head_dim: l.head_dim,
                ffn_d: l.ffn_d,
                norm1: cp(&l.norm1),
                wqkv: cp(&l.wqkv),
                q_norm: cp(&l.q_norm),
                k_norm: cp(&l.k_norm),
                wo: cp(&l.wo),
                norm2: cp(&l.norm2),
                w_router: cp(&l.w_router),
                shared_exp: ce(&l.shared_exp),
                routed_exps: l.routed_exps.iter().map(ce).collect(),
                last_counts: [0; N_ROUTED],
            })
            .collect();
        Self {
            dim: self.dim,
            emb: cp(&self.emb),
            layers,
            norm_f: cp(&self.norm_f),
            head: cp(&self.head),
            step: 0,
            tau_attn_cum: 0.0,
        }
    }

    pub(crate) fn param_count(&self) -> usize {
        self.emb.len()
            + self.layers.iter().map(|l| l.param_count()).sum::<usize>()
            + self.norm_f.len()
            + self.head.len()
    }

    pub(crate) fn zero_grad(&mut self) {
        #[cfg(feature = "cuda")]
        if is_rc_fast() {
            let mut ptrs = Vec::with_capacity(128);
            let mut lens = Vec::with_capacity(128);
            let mut push = |p: &mut Param| {
                ptrs.push(p.g.as_mut_ptr());
                lens.push(p.g.len() as i32);
            };
            push(&mut self.emb);
            for l in &mut self.layers {
                push(&mut l.norm1);
                push(&mut l.wqkv);
                push(&mut l.q_norm);
                push(&mut l.k_norm);
                push(&mut l.wo);
                push(&mut l.norm2);
                push(&mut l.w_router);
                push(&mut l.shared_exp.w_up);
                push(&mut l.shared_exp.w_down);
                for e in &mut l.routed_exps {
                    push(&mut e.w_up);
                    push(&mut e.w_down);
                }
            }
            push(&mut self.norm_f);
            push(&mut self.head);
            fast_multi_zero_params(&ptrs, &lens);
            return;
        }
        self.emb.zero_grad();
        for l in &mut self.layers {
            l.zero_grad();
        }
        self.norm_f.zero_grad();
        self.head.zero_grad();
    }

    pub(crate) fn forward_backward_core(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> f32 {
        let rows = batch * seq_len;
        self.zero_grad();
        #[cfg(feature = "cuda")]
        if is_rc_fast() {
            let (d_tok, d_tgt) = fast_stage_usize_pair(tokens, targets);
            let mut x = fast_embed_fwd_dev(&self.emb.w, d_tok, rows, self.dim);
            let mut tapes = Vec::with_capacity(self.layers.len());
            for l in &mut self.layers {
                let (xn, tp) = l.forward(x, batch, seq_len);
                x = xn;
                tapes.push(tp);
            }
            let xf = fast_rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);
            let mut logits = backend::linear(&xf, &self.head.w, rows, self.dim, 256);
            fast_ce_v256_train_async(&mut logits, d_tgt, rows);
            let dxf = backend::linear_backward(
                &logits,
                &xf,
                &self.head.w,
                &mut self.head.g,
                rows,
                self.dim,
                256,
            );
            drop(logits);
            drop(xf);
            let mut dx = backend::rmsnorm_backward(
                &x,
                &self.norm_f.w,
                &dxf,
                &mut self.norm_f.g,
                rows,
                self.dim,
                1e-5,
            );
            drop(dxf);
            drop(x);
            for (l, tp) in self.layers.iter_mut().zip(tapes.into_iter()).rev() {
                dx = l.backward(dx, tp, batch, seq_len);
            }
            fast_embed_bwd_vocab256_dev(&dx, d_tok, &mut self.emb.g, rows, self.dim);
            return 0.0;
        }

        let mut x = backend::embed_lookup(&self.emb.w, tokens, self.dim);
        let mut tapes = Vec::with_capacity(self.layers.len());
        for l in &mut self.layers {
            let (xn, tp) = l.forward(x, batch, seq_len);
            x = xn;
            tapes.push(tp);
        }
        let xf = backend::rmsnorm(&x, &self.norm_f.w, rows, self.dim, 1e-5);
        let logits = backend::linear(&xf, &self.head.w, rows, self.dim, 256);
        let (loss, dlogits) = backend::cross_entropy(&logits, targets, rows, 256);

        let dxf = backend::linear_backward(
            &dlogits,
            &xf,
            &self.head.w,
            &mut self.head.g,
            rows,
            self.dim,
            256,
        );
        let mut dx = backend::rmsnorm_backward(
            &x,
            &self.norm_f.w,
            &dxf,
            &mut self.norm_f.g,
            rows,
            self.dim,
            1e-5,
        );
        for (l, tp) in self.layers.iter_mut().zip(tapes.into_iter()).rev() {
            dx = l.backward(dx, tp, batch, seq_len);
        }
        backend::embed_backward(&dx, tokens, &mut self.emb.g, self.dim);
        loss
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn train_step(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        lr: f32,
        wd: f32,
        opt: OptKind,
        ref_attn_tokens: f32,
        ref_exp_tokens: f32,
    ) -> (f32, f32, f32) {
        let rows = batch * seq_len;
        let loss = self.forward_backward_core(tokens, targets, batch, seq_len);

        self.step += 1;
        let st = self.step;
        let dtau_attn_raw = (rows as f32) / ref_attn_tokens;

        let mut min_dtau_e = f32::INFINITY;
        let mut max_dtau_e = 0.0f32;

        #[cfg(feature = "cuda")]
        {
            let mut g_ptrs = Vec::with_capacity(128);
            let mut g_lens = Vec::with_capacity(128);
            let mut push_g = |b: &Buf| {
                g_ptrs.push(b.as_ptr());
                g_lens.push(b.len() as i32);
            };
            push_g(&self.emb.g);
            for l in &self.layers {
                push_g(&l.norm1.g);
                push_g(&l.wqkv.g);
                push_g(&l.q_norm.g);
                push_g(&l.k_norm.g);
                push_g(&l.wo.g);
                push_g(&l.norm2.g);
                push_g(&l.w_router.g);
                push_g(&l.shared_exp.w_up.g);
                push_g(&l.shared_exp.w_down.g);
                for e in &l.routed_exps {
                    push_g(&e.w_up.g);
                    push_g(&e.w_down.g);
                }
            }
            push_g(&self.norm_f.g);
            push_g(&self.head.g);
            let norm_sq_dev = backend::multi_grad_norm2_ptrs(&g_ptrs, &g_lens, &[], &[]);

            let mut adam_descs = Vec::with_capacity(32);
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.emb.w,
                &self.emb.g,
                &mut self.emb.m,
                &mut self.emb.v,
                lr * 2.0,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.norm_f.w,
                &self.norm_f.g,
                &mut self.norm_f.m,
                &mut self.norm_f.v,
                lr,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.head.w,
                &self.head.g,
                &mut self.head.m,
                &mut self.head.v,
                lr * 2.0,
                wd,
                0,
            ));

            let nl = self.layers.len();
            let ffn_d = self.layers[0].ffn_d;
            let (mut qkv_p, mut qkv_g, mut qkv_m, mut qkv_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wo_p, mut wo_g, mut wo_m, mut wo_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let max_ffn = nl * (1 + N_ROUTED);
            let (mut up_p, mut up_g, mut up_m, mut up_v, mut up_dt) = (
                Vec::with_capacity(max_ffn),
                Vec::with_capacity(max_ffn),
                Vec::with_capacity(max_ffn),
                Vec::with_capacity(max_ffn),
                Vec::with_capacity(max_ffn),
            );
            let (mut dn_p, mut dn_g, mut dn_m, mut dn_v, mut dn_dt) = (
                Vec::with_capacity(max_ffn),
                Vec::with_capacity(max_ffn),
                Vec::with_capacity(max_ffn),
                Vec::with_capacity(max_ffn),
                Vec::with_capacity(max_ffn),
            );

            for l in &mut self.layers {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.norm1.w,
                    &l.norm1.g,
                    &mut l.norm1.m,
                    &mut l.norm1.v,
                    lr,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.q_norm.w,
                    &l.q_norm.g,
                    &mut l.q_norm.m,
                    &mut l.q_norm.v,
                    lr,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.k_norm.w,
                    &l.k_norm.g,
                    &mut l.k_norm.m,
                    &mut l.k_norm.v,
                    lr,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.norm2.w,
                    &l.norm2.g,
                    &mut l.norm2.m,
                    &mut l.norm2.v,
                    lr,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.w_router.w,
                    &l.w_router.g,
                    &mut l.w_router.m,
                    &mut l.w_router.v,
                    lr,
                    0.0,
                    0,
                ));

                qkv_p.push(l.wqkv.w.as_mut_ptr());
                qkv_g.push(l.wqkv.g.as_ptr());
                qkv_m.push(l.wqkv.m.as_mut_ptr());
                qkv_v.push(l.wqkv.v.as_mut_ptr());
                wo_p.push(l.wo.w.as_mut_ptr());
                wo_g.push(l.wo.g.as_ptr());
                wo_m.push(l.wo.m.as_mut_ptr());
                wo_v.push(l.wo.v.as_mut_ptr());

                up_p.push(l.shared_exp.w_up.w.as_mut_ptr());
                up_g.push(l.shared_exp.w_up.g.as_ptr());
                up_m.push(l.shared_exp.w_up.m.as_mut_ptr());
                up_v.push(l.shared_exp.w_up.v.as_mut_ptr());
                up_dt.push(dtau_attn_raw);
                dn_p.push(l.shared_exp.w_down.w.as_mut_ptr());
                dn_g.push(l.shared_exp.w_down.g.as_ptr());
                dn_m.push(l.shared_exp.w_down.m.as_mut_ptr());
                dn_v.push(l.shared_exp.w_down.v.as_mut_ptr());
                dn_dt.push(dtau_attn_raw);
            }

            let nm_lr = lr * 6.0;
            match opt {
                OptKind::RcMuon(rc_mode) => {
                    let dtau_attn = if rc_mode == 17 {
                        1.0f32
                    } else if rc_mode >= 5 {
                        dtau_attn_raw.clamp(1e-3, 64.0)
                    } else {
                        dtau_attn_raw.clamp(0.25, 16.0)
                    };
                    self.tau_attn_cum += dtau_attn as f64;
                    apply_companion_adamw_rc(
                        &mut adam_descs,
                        norm_sq_dev,
                        rc_mode,
                        dtau_attn,
                        self.tau_attn_cum,
                        st,
                    );

                    let kern_mode = match rc_mode {
                        18 => 9,
                        17 => 7,
                        19 | 20 | 21 | 23 => 8,
                        22 => 6,
                        _ => rc_mode,
                    };
                    let attn_dt = if rc_mode == 17 { 1.0f32 } else { dtau_attn_raw };
                    if rc_mode == 17 {
                        for v in &mut up_dt {
                            *v = 1.0f32;
                        }
                        for v in &mut dn_dt {
                            *v = 1.0f32;
                        }
                    }
                    let dtau_attn_vec = vec![attn_dt; nl];
                    backend::rc_muon_step_multi_dtau_clipped_ex(
                        &qkv_p,
                        &qkv_g,
                        &qkv_m,
                        &qkv_v,
                        &dtau_attn_vec,
                        3 * self.dim,
                        self.dim,
                        nm_lr,
                        nm_lr,
                        wd,
                        kern_mode,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                    backend::rc_muon_step_multi_dtau_clipped_ex(
                        &wo_p,
                        &wo_g,
                        &wo_m,
                        &wo_v,
                        &dtau_attn_vec,
                        self.dim,
                        self.dim,
                        nm_lr,
                        nm_lr,
                        wd,
                        kern_mode,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );

                    // Gather active Routed Experts (or all experts when rc_mode == 18 tests No-Freeze Token-Sum)
                    max_dtau_e = max_dtau_e.max(dtau_attn);
                    let no_idle_freeze = rc_mode == 18;
                    for l in &mut self.layers {
                        for e in 0..N_ROUTED {
                            let m_e = l.last_counts[e];
                            if m_e == 0 && !no_idle_freeze {
                                continue;
                            } // Exact 0-FLOP idle freeze!
                            let dtau_e = if rc_mode == 17 {
                                1.0f32
                            } else if m_e == 0 {
                                0.0f32
                            } else {
                                (m_e as f32) / ref_exp_tokens
                            };
                            if m_e > 0 {
                                min_dtau_e = min_dtau_e.min(dtau_e);
                                max_dtau_e = max_dtau_e.max(dtau_e);
                            }
                            let exp = &mut l.routed_exps[e];
                            up_p.push(exp.w_up.w.as_mut_ptr());
                            up_g.push(exp.w_up.g.as_ptr());
                            up_m.push(exp.w_up.m.as_mut_ptr());
                            up_v.push(exp.w_up.v.as_mut_ptr());
                            up_dt.push(dtau_e);
                            dn_p.push(exp.w_down.w.as_mut_ptr());
                            dn_g.push(exp.w_down.g.as_ptr());
                            dn_m.push(exp.w_down.m.as_mut_ptr());
                            dn_v.push(exp.w_down.v.as_mut_ptr());
                            dn_dt.push(dtau_e);
                        }
                    }
                    backend::rc_muon_step_multi_dtau_clipped_ex(
                        &up_p,
                        &up_g,
                        &up_m,
                        &up_v,
                        &up_dt,
                        2 * ffn_d,
                        self.dim,
                        nm_lr,
                        nm_lr,
                        wd,
                        kern_mode,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                    backend::rc_muon_step_multi_dtau_clipped_ex(
                        &dn_p,
                        &dn_g,
                        &dn_m,
                        &dn_v,
                        &dn_dt,
                        self.dim,
                        ffn_d,
                        nm_lr,
                        nm_lr,
                        wd,
                        kern_mode,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                }
                OptKind::NorMuon => {
                    self.tau_attn_cum += 1.0;
                    backend::multi_adamw_clipped(
                        &adam_descs,
                        norm_sq_dev,
                        0.90,
                        0.95,
                        1e-8,
                        st,
                        1.0,
                        1.0,
                        0.0,
                        1.0,
                    );
                    backend::normuon_step_batched_clipped_ex(
                        &qkv_p,
                        &qkv_g,
                        &qkv_m,
                        &qkv_v,
                        3 * self.dim,
                        self.dim,
                        nm_lr,
                        wd,
                        st,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                    backend::normuon_step_batched_clipped_ex(
                        &wo_p,
                        &wo_g,
                        &wo_m,
                        &wo_v,
                        self.dim,
                        self.dim,
                        nm_lr,
                        wd,
                        st,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                    for l in &mut self.layers {
                        for e in &mut l.routed_exps {
                            up_p.push(e.w_up.w.as_mut_ptr());
                            up_g.push(e.w_up.g.as_ptr());
                            up_m.push(e.w_up.m.as_mut_ptr());
                            up_v.push(e.w_up.v.as_mut_ptr());
                            dn_p.push(e.w_down.w.as_mut_ptr());
                            dn_g.push(e.w_down.g.as_ptr());
                            dn_m.push(e.w_down.m.as_mut_ptr());
                            dn_v.push(e.w_down.v.as_mut_ptr());
                        }
                    }
                    backend::normuon_step_batched_clipped_ex(
                        &up_p,
                        &up_g,
                        &up_m,
                        &up_v,
                        2 * ffn_d,
                        self.dim,
                        nm_lr,
                        wd,
                        st,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                    backend::normuon_step_batched_clipped_ex(
                        &dn_p,
                        &dn_g,
                        &dn_m,
                        &dn_v,
                        self.dim,
                        ffn_d,
                        nm_lr,
                        wd,
                        st,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                }
            }
            if !is_rc_fast() {
                backend::invalidate_multi_w_cache();
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (st, lr, wd, opt, ref_attn_tokens, ref_exp_tokens);
        }
        (loss, min_dtau_e, max_dtau_e)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn train_step_rev9_static(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        batch: usize,
        seq_len: usize,
        lr: f32,
        wd: f32,
        is_malladi_clock: bool,
        sh_scale: f32,
        exp_scale: f32,
        idle_freeze: bool,
    ) -> f32 {
        let loss = self.forward_backward_core(tokens, targets, batch, seq_len);

        self.step += 1;
        let st = self.step;

        #[cfg(feature = "cuda")]
        {
            let mut g_ptrs = Vec::with_capacity(128);
            let mut g_lens = Vec::with_capacity(128);
            let mut push_g = |b: &Buf| {
                g_ptrs.push(b.as_ptr());
                g_lens.push(b.len() as i32);
            };
            push_g(&self.emb.g);
            for l in &self.layers {
                push_g(&l.norm1.g);
                push_g(&l.wqkv.g);
                push_g(&l.q_norm.g);
                push_g(&l.k_norm.g);
                push_g(&l.wo.g);
                push_g(&l.norm2.g);
                push_g(&l.w_router.g);
                push_g(&l.shared_exp.w_up.g);
                push_g(&l.shared_exp.w_down.g);
                for e in &l.routed_exps {
                    push_g(&e.w_up.g);
                    push_g(&e.w_down.g);
                }
            }
            push_g(&self.norm_f.g);
            push_g(&self.head.g);
            let norm_sq_dev = backend::multi_grad_norm2_ptrs(&g_ptrs, &g_lens, &[], &[]);

            let sh_lr_1d = if is_malladi_clock { lr } else { lr * sh_scale };
            let mut adam_descs = Vec::with_capacity(32);
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.emb.w,
                &self.emb.g,
                &mut self.emb.m,
                &mut self.emb.v,
                sh_lr_1d * 2.0,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.norm_f.w,
                &self.norm_f.g,
                &mut self.norm_f.m,
                &mut self.norm_f.v,
                sh_lr_1d,
                0.0,
                0,
            ));
            adam_descs.push(backend::CudaAdamWDesc::new(
                &mut self.head.w,
                &self.head.g,
                &mut self.head.m,
                &mut self.head.v,
                sh_lr_1d * 2.0,
                wd,
                0,
            ));

            let nl = self.layers.len();
            let ffn_d = self.layers[0].ffn_d;
            let (mut qkv_p, mut qkv_g, mut qkv_m, mut qkv_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut wo_p, mut wo_g, mut wo_m, mut wo_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut sh_up_p, mut sh_up_g, mut sh_up_m, mut sh_up_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let (mut sh_dn_p, mut sh_dn_g, mut sh_dn_m, mut sh_dn_v) = (
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
                Vec::with_capacity(nl),
            );
            let max_exp = nl * N_ROUTED;
            let (mut ex_up_p, mut ex_up_g, mut ex_up_m, mut ex_up_v) = (
                Vec::with_capacity(max_exp),
                Vec::with_capacity(max_exp),
                Vec::with_capacity(max_exp),
                Vec::with_capacity(max_exp),
            );
            let (mut ex_dn_p, mut ex_dn_g, mut ex_dn_m, mut ex_dn_v) = (
                Vec::with_capacity(max_exp),
                Vec::with_capacity(max_exp),
                Vec::with_capacity(max_exp),
                Vec::with_capacity(max_exp),
            );

            for l in &mut self.layers {
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.norm1.w,
                    &l.norm1.g,
                    &mut l.norm1.m,
                    &mut l.norm1.v,
                    sh_lr_1d,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.q_norm.w,
                    &l.q_norm.g,
                    &mut l.q_norm.m,
                    &mut l.q_norm.v,
                    sh_lr_1d,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.k_norm.w,
                    &l.k_norm.g,
                    &mut l.k_norm.m,
                    &mut l.k_norm.v,
                    sh_lr_1d,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.norm2.w,
                    &l.norm2.g,
                    &mut l.norm2.m,
                    &mut l.norm2.v,
                    sh_lr_1d,
                    0.0,
                    0,
                ));
                adam_descs.push(backend::CudaAdamWDesc::new(
                    &mut l.w_router.w,
                    &l.w_router.g,
                    &mut l.w_router.m,
                    &mut l.w_router.v,
                    sh_lr_1d,
                    0.0,
                    0,
                ));

                qkv_p.push(l.wqkv.w.as_mut_ptr());
                qkv_g.push(l.wqkv.g.as_ptr());
                qkv_m.push(l.wqkv.m.as_mut_ptr());
                qkv_v.push(l.wqkv.v.as_mut_ptr());
                wo_p.push(l.wo.w.as_mut_ptr());
                wo_g.push(l.wo.g.as_ptr());
                wo_m.push(l.wo.m.as_mut_ptr());
                wo_v.push(l.wo.v.as_mut_ptr());

                sh_up_p.push(l.shared_exp.w_up.w.as_mut_ptr());
                sh_up_g.push(l.shared_exp.w_up.g.as_ptr());
                sh_up_m.push(l.shared_exp.w_up.m.as_mut_ptr());
                sh_up_v.push(l.shared_exp.w_up.v.as_mut_ptr());
                sh_dn_p.push(l.shared_exp.w_down.w.as_mut_ptr());
                sh_dn_g.push(l.shared_exp.w_down.g.as_ptr());
                sh_dn_m.push(l.shared_exp.w_down.m.as_mut_ptr());
                sh_dn_v.push(l.shared_exp.w_down.v.as_mut_ptr());

                for e in 0..N_ROUTED {
                    let m_e = l.last_counts[e];
                    if m_e == 0 && idle_freeze {
                        continue;
                    }
                    let exp = &mut l.routed_exps[e];
                    ex_up_p.push(exp.w_up.w.as_mut_ptr());
                    ex_up_g.push(exp.w_up.g.as_ptr());
                    ex_up_m.push(exp.w_up.m.as_mut_ptr());
                    ex_up_v.push(exp.w_up.v.as_mut_ptr());
                    ex_dn_p.push(exp.w_down.w.as_mut_ptr());
                    ex_dn_g.push(exp.w_down.g.as_ptr());
                    ex_dn_m.push(exp.w_down.m.as_mut_ptr());
                    ex_dn_v.push(exp.w_down.v.as_mut_ptr());
                }
            }

            let nm_lr = lr * 6.0;
            if is_malladi_clock {
                // Static Malladi SDE scaling: sh_scale = kappa_sh, exp_scale = kappa_exp (beta^kappa, sqrt(kappa)*lr, kappa*WD)
                self.tau_attn_cum += sh_scale as f64;
                apply_companion_adamw_rc(
                    &mut adam_descs,
                    norm_sq_dev,
                    8,
                    sh_scale,
                    self.tau_attn_cum,
                    st,
                );
                let dt_sh = vec![sh_scale; nl];
                backend::rc_muon_step_multi_dtau_clipped_ex(
                    &qkv_p,
                    &qkv_g,
                    &qkv_m,
                    &qkv_v,
                    &dt_sh,
                    3 * self.dim,
                    self.dim,
                    nm_lr,
                    nm_lr,
                    wd,
                    8,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::rc_muon_step_multi_dtau_clipped_ex(
                    &wo_p,
                    &wo_g,
                    &wo_m,
                    &wo_v,
                    &dt_sh,
                    self.dim,
                    self.dim,
                    nm_lr,
                    nm_lr,
                    wd,
                    8,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::rc_muon_step_multi_dtau_clipped_ex(
                    &sh_up_p,
                    &sh_up_g,
                    &sh_up_m,
                    &sh_up_v,
                    &dt_sh,
                    2 * ffn_d,
                    self.dim,
                    nm_lr,
                    nm_lr,
                    wd,
                    8,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::rc_muon_step_multi_dtau_clipped_ex(
                    &sh_dn_p,
                    &sh_dn_g,
                    &sh_dn_m,
                    &sh_dn_v,
                    &dt_sh,
                    self.dim,
                    ffn_d,
                    nm_lr,
                    nm_lr,
                    wd,
                    8,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                if !ex_up_p.is_empty() {
                    let dt_ex = vec![exp_scale; ex_up_p.len()];
                    backend::rc_muon_step_multi_dtau_clipped_ex(
                        &ex_up_p,
                        &ex_up_g,
                        &ex_up_m,
                        &ex_up_v,
                        &dt_ex,
                        2 * ffn_d,
                        self.dim,
                        nm_lr,
                        nm_lr,
                        wd,
                        8,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                    backend::rc_muon_step_multi_dtau_clipped_ex(
                        &ex_dn_p,
                        &ex_dn_g,
                        &ex_dn_m,
                        &ex_dn_v,
                        &dt_ex,
                        self.dim,
                        ffn_d,
                        nm_lr,
                        nm_lr,
                        wd,
                        8,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                }
            } else {
                // Hunyuan-Large style static expert-specific LR scaling (step-clocked beta=0.95, distinct sh_scale vs exp_scale)
                self.tau_attn_cum += 1.0;
                backend::multi_adamw_clipped(
                    &adam_descs,
                    norm_sq_dev,
                    0.90,
                    0.95,
                    1e-8,
                    st,
                    1.0,
                    1.0,
                    0.0,
                    1.0,
                );
                let dt_one_sh = vec![1.0f32; nl];
                let sh_nm = nm_lr * sh_scale;
                backend::rc_muon_step_multi_dtau_clipped_ex(
                    &qkv_p,
                    &qkv_g,
                    &qkv_m,
                    &qkv_v,
                    &dt_one_sh,
                    3 * self.dim,
                    self.dim,
                    sh_nm,
                    sh_nm,
                    wd,
                    7,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::rc_muon_step_multi_dtau_clipped_ex(
                    &wo_p,
                    &wo_g,
                    &wo_m,
                    &wo_v,
                    &dt_one_sh,
                    self.dim,
                    self.dim,
                    sh_nm,
                    sh_nm,
                    wd,
                    7,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::rc_muon_step_multi_dtau_clipped_ex(
                    &sh_up_p,
                    &sh_up_g,
                    &sh_up_m,
                    &sh_up_v,
                    &dt_one_sh,
                    2 * ffn_d,
                    self.dim,
                    sh_nm,
                    sh_nm,
                    wd,
                    7,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                backend::rc_muon_step_multi_dtau_clipped_ex(
                    &sh_dn_p,
                    &sh_dn_g,
                    &sh_dn_m,
                    &sh_dn_v,
                    &dt_one_sh,
                    self.dim,
                    ffn_d,
                    nm_lr * sh_scale,
                    nm_lr * sh_scale,
                    wd,
                    7,
                    norm_sq_dev,
                    1.0,
                    1.0,
                    false,
                    false,
                );
                if !ex_up_p.is_empty() {
                    let dt_one_ex = vec![1.0f32; ex_up_p.len()];
                    let ex_nm = nm_lr * exp_scale;
                    backend::rc_muon_step_multi_dtau_clipped_ex(
                        &ex_up_p,
                        &ex_up_g,
                        &ex_up_m,
                        &ex_up_v,
                        &dt_one_ex,
                        2 * ffn_d,
                        self.dim,
                        ex_nm,
                        ex_nm,
                        wd,
                        7,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                    backend::rc_muon_step_multi_dtau_clipped_ex(
                        &ex_dn_p,
                        &ex_dn_g,
                        &ex_dn_m,
                        &ex_dn_v,
                        &dt_one_ex,
                        self.dim,
                        ffn_d,
                        ex_nm,
                        ex_nm,
                        wd,
                        7,
                        norm_sq_dev,
                        1.0,
                        1.0,
                        false,
                        false,
                    );
                }
            }
            if !is_rc_fast() {
                backend::invalidate_multi_w_cache();
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (
                st,
                lr,
                wd,
                is_malladi_clock,
                sh_scale,
                exp_scale,
                idle_freeze,
            );
        }
        loss
    }

    pub(crate) fn eval_bpb(&mut self, corpus: &[u8], seq_len: usize, n_windows: usize) -> f32 {
        #[cfg(feature = "cuda")]
        if is_rc_fast()
            && self
                .layers
                .first()
                .map(|l| l.head_dim == 64 && l.dim <= 1024 && (l.dim & 127) == 0)
                .unwrap_or(false)
        {
            let legacy_batch = 32usize.min(n_windows);
            let legacy_rounds = (n_windows / legacy_batch).max(1);
            let total_wins = legacy_rounds * legacy_batch;
            let stride = (corpus.len() - seq_len - 2) / total_wins.max(1);
            let batch = 128usize.min(total_wins);
            let total_toks = total_wins * seq_len;
            let inv_tot = 1.0f32 / (total_toks.max(1) as f32);
            fast_loss_reset_dev();
            let mut x_u8 = Vec::with_capacity(batch * seq_len);
            let mut y_u8 = Vec::with_capacity(batch * seq_len);
            let mut w0 = 0usize;
            while w0 < total_wins {
                let cur_b = batch.min(total_wins - w0);
                x_u8.clear();
                y_u8.clear();
                for b in 0..cur_b {
                    let start = (w0 + b) * stride;
                    x_u8.extend_from_slice(&corpus[start..start + seq_len]);
                    y_u8.extend_from_slice(&corpus[start + 1..start + 1 + seq_len]);
                }
                let rows = cur_b * seq_len;
                let (d_tok, d_tgt) = fast_stage_u8_pair(&x_u8, &y_u8);
                let mut h = fast_embed_fwd_dev(&self.emb.w, d_tok, rows, self.dim);
                for l in &self.layers {
                    h = l.forward_eval(h, cur_b, seq_len);
                }
                let xf = fast_rmsnorm(&h, &self.norm_f.w, rows, self.dim, 1e-5);
                drop(h);
                let mut logits = backend::linear(&xf, &self.head.w, rows, self.dim, 256);
                drop(xf);
                fast_ce_v256_eval_add(&mut logits, d_tgt, rows, inv_tot);
                w0 += cur_b;
            }
            let mean_nats = fast_loss_read_dev() as f64;
            return (mean_nats / std::f64::consts::LN_2) as f32;
        }

        let batch = 32usize.min(n_windows);
        let rounds = (n_windows / batch).max(1);
        let stride = (corpus.len() - seq_len - 2) / (rounds * batch).max(1);
        let mut total_nats = 0.0f64;
        let mut total_toks = 0usize;
        for r in 0..rounds {
            let mut x = Vec::with_capacity(batch * seq_len);
            let mut y = Vec::with_capacity(batch * seq_len);
            for b in 0..batch {
                let start = (r * batch + b) * stride;
                for i in 0..seq_len {
                    x.push(corpus[start + i] as usize);
                    y.push(corpus[start + i + 1] as usize);
                }
            }
            let rows = batch * seq_len;
            let mut h = backend::embed_lookup(&self.emb.w, &x, self.dim);
            for l in &mut self.layers {
                let (hn, _) = l.forward(h, batch, seq_len);
                h = hn;
            }
            let xf = backend::rmsnorm(&h, &self.norm_f.w, rows, self.dim, 1e-5);
            let logits = backend::linear(&xf, &self.head.w, rows, self.dim, 256);
            let (loss, _) = backend::cross_entropy(&logits, &y, rows, 256);
            total_nats += (loss as f64) * (rows as f64);
            total_toks += rows;
        }
        ((total_nats / total_toks as f64) / std::f64::consts::LN_2) as f32
    }
}
