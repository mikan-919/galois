#[allow(unused_imports)]
use super::*;

// =============================================================================
// 7. Trainer (`FlagshipTrainer`) with Bit-Exact Layer-Wise Activation Checkpointing
// =============================================================================

#[cfg(feature = "cuda")]
pub(crate) struct NorMuonBatchGroup {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) lr: f32,
    pub(crate) wd: f32,
    pub(crate) stage_id: u8,
    pub(crate) g_is_bf16: bool,
    pub(crate) m_is_bf16: bool,
    pub(crate) p_ptrs: Vec<*mut f32>,
    pub(crate) g_ptrs: Vec<*const f32>,
    pub(crate) m_ptrs: Vec<*mut f32>,
    pub(crate) v_ptrs: Vec<*mut f32>,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
pub(crate) struct FlagshipOptScratch {
    pub(crate) cur_stage_id: u8,
    pub(crate) zero_ptrs: Vec<*mut f32>,
    pub(crate) zero_lens: Vec<i32>,
    pub(crate) main_g_ptrs: Vec<*const f32>,
    pub(crate) main_g_lens: Vec<i32>,
    pub(crate) aux_g_ptrs: Vec<*const f32>,
    pub(crate) aux_g_lens: Vec<i32>,
    pub(crate) adam_descs: Vec<backend::CudaAdamWDesc>,
    pub(crate) nm_groups: Vec<NorMuonBatchGroup>,
}

#[cfg(feature = "cuda")]
impl FlagshipOptScratch {
    #[inline]
    pub(crate) fn clear_step(&mut self) {
        self.cur_stage_id = 0;
        self.main_g_ptrs.clear();
        self.main_g_lens.clear();
        self.aux_g_ptrs.clear();
        self.aux_g_lens.clear();
        self.adam_descs.clear();
        for grp in &mut self.nm_groups {
            grp.p_ptrs.clear();
            grp.g_ptrs.clear();
            grp.m_ptrs.clear();
            grp.v_ptrs.clear();
        }
    }

    #[inline]
    pub(crate) fn push_1d(
        &mut self,
        o: &mut Opt1D,
        p: &mut Buf,
        g: &Buf,
        lr: f32,
        wd: f32,
        mode: i32,
    ) {
        self.adam_descs.push(backend::CudaAdamWDesc::new(
            p, g, &mut o.m, &mut o.v, lr, wd, mode,
        ));
    }

    #[inline]
    pub(crate) fn push_2d(
        &mut self,
        o: &mut Opt2D,
        p: &mut Buf,
        g: &Buf,
        lr: f32,
        wd: f32,
        mode: i32,
    ) {
        self.push_2d_ex(o, p, g, lr, wd, mode, false);
    }

    #[inline]
    pub(crate) fn push_2d_ex(
        &mut self,
        o: &mut Opt2D,
        p: &mut Buf,
        g: &Buf,
        lr: f32,
        wd: f32,
        mode: i32,
        g_is_bf16: bool,
    ) {
        if o.use_normuon && mode == 0 {
            let nm_lr = lr * 6.0;
            let lr_bits = nm_lr.to_bits();
            let wd_bits = wd.to_bits();
            let m_bf16 = o.m_is_bf16;
            let stg = self.cur_stage_id;
            if let Some(grp) = self.nm_groups.iter_mut().find(|x| {
                x.rows == o.rows
                    && x.cols == o.cols
                    && x.lr.to_bits() == lr_bits
                    && x.wd.to_bits() == wd_bits
                    && x.stage_id == stg
                    && x.g_is_bf16 == g_is_bf16
                    && x.m_is_bf16 == m_bf16
            }) {
                grp.p_ptrs.push(p.as_mut_ptr());
                grp.g_ptrs.push(g.as_ptr());
                grp.m_ptrs.push(o.m.as_mut_ptr());
                grp.v_ptrs.push(o.v.as_mut_ptr());
            } else {
                self.nm_groups.push(NorMuonBatchGroup {
                    rows: o.rows,
                    cols: o.cols,
                    lr: nm_lr,
                    wd,
                    stage_id: stg,
                    g_is_bf16,
                    m_is_bf16: m_bf16,
                    p_ptrs: vec![p.as_mut_ptr()],
                    g_ptrs: vec![g.as_ptr()],
                    m_ptrs: vec![o.m.as_mut_ptr()],
                    v_ptrs: vec![o.v.as_mut_ptr()],
                });
            }
        } else {
            self.adam_descs.push(backend::CudaAdamWDesc::new(
                p, g, &mut o.m, &mut o.v, lr, wd, mode,
            ));
        }
    }

    pub(crate) fn push_local(
        &mut self,
        o: &mut LocalOpt,
        b: &mut LocalBlock,
        g: &LocalGrads,
        lr: f32,
        wd: f32,
    ) {
        self.push_local_ex(o, b, g, lr, lr, wd);
    }

    pub(crate) fn push_local_ex(
        &mut self,
        o: &mut LocalOpt,
        b: &mut LocalBlock,
        g: &LocalGrads,
        lr: f32,
        ffn_lr: f32,
        wd: f32,
    ) {
        let swa_lr = (lr * 2.0).max(ffn_lr);
        self.push_1d(&mut o.norm1, &mut b.norm1, &g.norm1, lr, 0.0, 0);
        self.push_2d(&mut o.qkv_w, &mut b.qkv_w, &g.qkv_w, swa_lr, wd, 0);
        self.push_1d(&mut o.q_norm, &mut b.q_norm, &g.q_norm, lr, 0.0, 0);
        self.push_1d(&mut o.k_norm, &mut b.k_norm, &g.k_norm, lr, 0.0, 0);
        self.push_2d(&mut o.ks_w, &mut b.ks_w, &g.ks_w, swa_lr, wd, 0);
        self.push_2d(&mut o.gate_w, &mut b.gate_w, &g.gate_w, swa_lr, wd, 0);
        self.push_2d(
            &mut o.out_proj_w,
            &mut b.out_proj_w,
            &g.out_proj_w,
            swa_lr,
            wd,
            0,
        );
        self.push_1d(&mut o.canon_w, &mut b.canon_w, &g.canon_w, lr * 2.0, 0.0, 0);
        self.push_1d(&mut o.norm2, &mut b.norm2, &g.norm2, lr, 0.0, 0);
        self.push_2d(&mut o.w1, &mut b.w1, &g.w1, ffn_lr, wd, 0);
        self.push_2d(&mut o.w2, &mut b.w2, &g.w2, ffn_lr, wd, 0);
        self.push_2d(
            &mut o.engram_proj,
            &mut b.engram_proj,
            &g.engram_proj,
            ffn_lr,
            wd,
            0,
        );
        self.push_1d(
            &mut o.engram_gate,
            &mut b.engram_gate,
            &g.engram_gate,
            lr,
            0.0,
            0,
        );
    }

    pub(crate) fn push_trunk(
        &mut self,
        o: &mut TrunkBlockOpt,
        b: &mut FlagshipTrunkBlock,
        g: &TrunkBlockGrads,
        lr: f32,
        wd: f32,
    ) {
        let gh = g.bf16_heavy;
        self.push_1d(&mut o.norm1, &mut b.norm1, &g.norm1, lr, 0.0, 0);
        self.push_1d(
            &mut o.post_norm1,
            &mut b.post_norm1,
            &g.post_norm1,
            lr,
            0.0,
            0,
        );
        self.push_1d(&mut o.norm2, &mut b.norm2, &g.norm2, lr, 0.0, 0);
        self.push_1d(
            &mut o.post_norm2,
            &mut b.post_norm2,
            &g.post_norm2,
            lr,
            0.0,
            0,
        );
        if !b.is_moe {
            self.push_2d_ex(
                o.swa_qkv.as_mut().unwrap(),
                b.swa_qkv.as_mut().unwrap(),
                g.swa_qkv.as_ref().unwrap(),
                lr,
                wd,
                0,
                gh,
            );
            self.push_2d_ex(&mut o.o_w, &mut b.o_w, &g.o_w, lr, wd, 0, gh);
            self.push_1d(
                o.swa_qn.as_mut().unwrap(),
                b.swa_qn.as_mut().unwrap(),
                g.swa_qn.as_ref().unwrap(),
                lr,
                0.0,
                0,
            );
            self.push_1d(
                o.swa_kn.as_mut().unwrap(),
                b.swa_kn.as_mut().unwrap(),
                g.swa_kn.as_ref().unwrap(),
                lr,
                0.0,
                0,
            );
        } else if b.mem_kind == 2 {
            self.push_2d_ex(
                o.kv_qkv.as_mut().unwrap(),
                b.kv_qkv.as_mut().unwrap(),
                g.kv_qkv.as_ref().unwrap(),
                lr,
                wd,
                0,
                gh,
            );
            self.push_2d_ex(&mut o.o_w, &mut b.o_w, &g.o_w, lr, wd, 0, gh);
            self.push_2d(
                o.kv_ks_w.as_mut().unwrap(),
                b.kv_ks_w.as_mut().unwrap(),
                g.kv_ks_w.as_ref().unwrap(),
                lr,
                wd,
                0,
            );
            self.push_1d(
                o.kv_qn.as_mut().unwrap(),
                b.kv_qn.as_mut().unwrap(),
                g.kv_qn.as_ref().unwrap(),
                lr,
                0.0,
                0,
            );
            self.push_1d(
                o.kv_kn.as_mut().unwrap(),
                b.kv_kn.as_mut().unwrap(),
                g.kv_kn.as_ref().unwrap(),
                lr,
                0.0,
                0,
            );
            self.push_2d(
                o.kv_beta.as_mut().unwrap(),
                b.kv_beta.as_mut().unwrap(),
                g.kv_beta.as_ref().unwrap(),
                lr,
                wd,
                0,
            );
            self.push_2d(
                o.kv_gloc.as_mut().unwrap(),
                b.kv_gloc.as_mut().unwrap(),
                g.kv_gloc.as_ref().unwrap(),
                lr,
                wd,
                0,
            );
            self.push_2d(
                o.kv_gglb.as_mut().unwrap(),
                b.kv_gglb.as_mut().unwrap(),
                g.kv_gglb.as_ref().unwrap(),
                lr,
                wd,
                0,
            );
        } else {
            self.push_2d_ex(
                o.kv_qkv.as_mut().unwrap(),
                b.kv_qkv.as_mut().unwrap(),
                g.kv_qkv.as_ref().unwrap(),
                lr,
                wd,
                0,
                gh,
            );
            self.push_2d_ex(
                o.tpr_main.as_mut().unwrap(),
                b.tpr_main.as_mut().unwrap(),
                g.tpr_main.as_ref().unwrap(),
                lr,
                wd,
                0,
                gh,
            );
            self.push_2d_ex(&mut o.o_w, &mut b.o_w, &g.o_w, lr, wd, 0, gh);
            self.push_1d(
                o.kv_qn.as_mut().unwrap(),
                b.kv_qn.as_mut().unwrap(),
                g.kv_qn.as_ref().unwrap(),
                lr,
                0.0,
                0,
            );
            self.push_1d(
                o.kv_kn.as_mut().unwrap(),
                b.kv_kn.as_mut().unwrap(),
                g.kv_kn.as_ref().unwrap(),
                lr,
                0.0,
                0,
            );
            self.push_2d(
                o.kv_beta.as_mut().unwrap(),
                b.kv_beta.as_mut().unwrap(),
                g.kv_beta.as_ref().unwrap(),
                lr,
                wd,
                0,
            );
            self.push_2d(
                o.kv_gloc.as_mut().unwrap(),
                b.kv_gloc.as_mut().unwrap(),
                g.kv_gloc.as_ref().unwrap(),
                lr,
                wd,
                0,
            );
            self.push_2d(
                o.kv_gglb.as_mut().unwrap(),
                b.kv_gglb.as_mut().unwrap(),
                g.kv_gglb.as_ref().unwrap(),
                lr,
                wd,
                0,
            );
            self.push_2d(
                o.tpr_gates.as_mut().unwrap(),
                b.tpr_gates.as_mut().unwrap(),
                g.tpr_gates.as_ref().unwrap(),
                lr,
                wd,
                0,
            );
            self.push_2d(
                o.tpr_qaks.as_mut().unwrap(),
                b.tpr_qaks.as_mut().unwrap(),
                g.tpr_qaks.as_ref().unwrap(),
                lr,
                wd,
                0,
            );
            self.push_1d(
                o.r_wfam.as_mut().unwrap(),
                b.r_wfam.as_mut().unwrap(),
                g.r_wfam.as_ref().unwrap(),
                lr * 4.0,
                0.0,
                0,
            );
            self.push_1d(
                o.r_bfam.as_mut().unwrap(),
                b.r_bfam.as_mut().unwrap(),
                g.r_bfam.as_ref().unwrap(),
                lr * 4.0,
                0.0,
                0,
            );
            self.push_1d(
                o.r_wkv_sh.as_mut().unwrap(),
                b.r_wkv_sh.as_mut().unwrap(),
                g.r_wkv_sh.as_ref().unwrap(),
                lr * 2.0,
                0.0,
                0,
            );
            self.push_1d(
                o.r_wtpr_sh.as_mut().unwrap(),
                b.r_wtpr_sh.as_mut().unwrap(),
                g.r_wtpr_sh.as_ref().unwrap(),
                lr * 2.0,
                0.0,
                0,
            );
        }
        if let Some(ref mut sc) = b.spin_conn {
            self.push_1d(
                o.spin_conv_w.as_mut().unwrap(),
                &mut sc.conv_w,
                g.spin_conv_w.as_ref().unwrap(),
                lr * 2.0,
                0.0,
                0,
            );
            self.push_1d(
                o.spin_conv_scale.as_mut().unwrap(),
                &mut sc.conv_scale,
                g.spin_conv_scale.as_ref().unwrap(),
                lr,
                0.0,
                0,
            );
            self.push_2d(
                o.spin_w_omega.as_mut().unwrap(),
                &mut sc.w_omega,
                g.spin_w_omega.as_ref().unwrap(),
                lr * 1.5,
                0.01,
                0,
            );
        }
        self.push_2d_ex(&mut o.ffn_w1, &mut b.ffn_w1, &g.ffn_w1, lr, wd, 0, gh);
        self.push_2d_ex(&mut o.ffn_w2, &mut b.ffn_w2, &g.ffn_w2, lr, wd, 0, gh);
    }
}

pub(crate) struct MultiScaleStage2Ctx {
    pub(crate) dm: usize,
    pub(crate) ks2: usize,
    pub(crate) m2_step: usize,
    pub(crate) total_m2: usize,
    pub(crate) route2: Stage2Route,
    pub(crate) h_r2_opt: Option<Buf>,
    pub(crate) r2_proj8_opt: Option<Vec<f32>>,
    pub(crate) c1_enc: Buf,
    pub(crate) c2_pool_sum: Buf,
    pub(crate) c2_pool_norm: Buf,
    pub(crate) c2_mid: Buf,
    pub(crate) c2_up: Buf,
    pub(crate) sp2_raw: Buf,
    pub(crate) sp2_proj: Buf,
    pub(crate) c2_out: Buf,
    pub(crate) p2_buf: Buf,
    pub(crate) c2_bar: Buf,
    pub(crate) subslot2_idx: Vec<i32>,
    pub(crate) c2_full: Buf,
    pub(crate) mid_enc_ckpt: Vec<(Buf, [f32; 3])>,
    pub(crate) mid_enc_tapes: Vec<TrunkBlockTape>,
    pub(crate) trunk_ckpt: Vec<(Buf, [f32; 3])>,
    pub(crate) trunk_tapes: Vec<TrunkBlockTape>,
    pub(crate) mid_dec_ckpt: Vec<(Buf, [f32; 3])>,
    pub(crate) mid_dec_tapes: Vec<TrunkBlockTape>,
}

pub struct FlagshipTrainer {
    pub model: FlagshipModel,
    pub grad_ckpt: bool,
    pub decouple_aux_opt: bool,
    pub toll_warmup_frac: f32,
    pub last_c1_bytes: f32,
    pub last_m1_step: usize,
    pub last_c2_bytes: f32,
    pub last_m2_step: usize,
    pub last_core_tokens: usize,
    pub rc_muon: bool,
    pub rc_mode: i32,
    pub stage_mod_kind: i32,
    pub custom_stage_psi: Option<(f32, f32)>,
    pub fixed_dtau_override: Option<f32>,
    pub per_stage_chunk_clock: bool,
    pub c1_cal_ref: f32,
    pub c2_cal_ref: f32,
    pub ref_step_bytes: usize,
    pub last_step_bytes: usize,
    pub tau_data_cum: f64,
    pub last_rc_telem: (f32, f32, f32),
    pub last_stage_rc_telem: [(f32, f32, f32); 3],
    pub(crate) last_did_route1_sup: bool,
    pub(crate) last_did_route2_sup: bool,
    pub(crate) bf16_heavy_g: bool,
    pub step: usize,
    pub(crate) d_mlp1_state: Buf,
    pub(crate) d_mlp2_state: Option<Buf>,
    pub(crate) mlp_gpu_dirty: bool,

    pub(crate) g_emb: Buf,
    pub(crate) g_engram_tables: Vec<Buf>,
    pub(crate) g_enc: LocalGrads,
    pub(crate) g_aux_norm: Buf,
    pub(crate) g_w_aux: Buf,
    pub(crate) g_w_route1: Buf,
    pub(crate) g_span_tables: Vec<Buf>,
    pub(crate) g_w_span_proj: Buf,
    pub(crate) g_span_gate: Buf,
    pub(crate) g_pool_norm: Buf,
    pub(crate) g_pool_scale: Buf,
    pub(crate) g_w_up: Buf,
    // Optional Stage-1 Mid & Stage-2 Bridge gradients (`Some` / non-empty iff `cfg.d_mid > 0`)
    pub(crate) g_mid_enc: Vec<TrunkBlockGrads>,
    pub(crate) g_route2_norm: Option<Buf>,
    pub(crate) g_w_route2: Option<Buf>,
    pub(crate) g_span2_tables: Vec<Buf>,
    pub(crate) g_w_span2_proj: Option<Buf>,
    pub(crate) g_span2_gate: Option<Buf>,
    pub(crate) g_pool2_norm: Option<Buf>,
    pub(crate) g_pool2_scale: Option<Buf>,
    pub(crate) g_w_up2: Option<Buf>,
    pub(crate) g_trunk: Vec<TrunkBlockGrads>,
    pub(crate) g_w_down2: Option<Buf>,
    pub(crate) g_coarse_scale2: Option<Buf>,
    pub(crate) g_chunk2_pos_emb: Option<Buf>,
    pub(crate) g_mid_dec: Vec<TrunkBlockGrads>,
    pub(crate) g_w_down: Buf,
    pub(crate) g_coarse_scale: Buf,
    pub(crate) g_chunk_pos_emb: Buf,
    pub(crate) g_dec: Vec<LocalGrads>,
    pub(crate) g_out_engram_proj: Buf,
    pub(crate) g_out_engram_gate: Buf,
    pub(crate) g_norm_f: Buf,
    pub g_lm_head: Buf,

    pub(crate) o_emb: Opt1D,
    pub(crate) o_engram: Vec<Opt1D>,
    pub(crate) o_enc: LocalOpt,
    pub(crate) o_aux_norm: Opt1D,
    pub(crate) o_w_aux: Opt2D,
    pub(crate) o_w_route1: Opt1D,
    pub(crate) o_span: Vec<Opt1D>,
    pub(crate) o_w_span_proj: Opt2D,
    pub(crate) o_span_gate: Opt1D,
    pub(crate) o_pool_norm: Opt1D,
    pub(crate) o_pool_scale: Opt1D,
    pub(crate) o_w_up: Opt2D,
    pub(crate) o_mid_enc: Vec<TrunkBlockOpt>,
    pub(crate) o_route2_norm: Option<Opt1D>,
    pub(crate) o_w_route2: Option<Opt1D>,
    pub(crate) o_span2: Vec<Opt1D>,
    pub(crate) o_w_span2_proj: Option<Opt2D>,
    pub(crate) o_span2_gate: Option<Opt1D>,
    pub(crate) o_pool2_norm: Option<Opt1D>,
    pub(crate) o_pool2_scale: Option<Opt1D>,
    pub(crate) o_w_up2: Option<Opt2D>,
    pub(crate) o_trunk: Vec<TrunkBlockOpt>,
    pub(crate) o_w_down2: Option<Opt2D>,
    pub(crate) o_coarse_scale2: Option<Opt1D>,
    pub(crate) o_chunk2_pos_emb: Option<Opt1D>,
    pub(crate) o_mid_dec: Vec<TrunkBlockOpt>,
    pub(crate) o_w_down: Opt2D,
    pub(crate) o_coarse_scale: Opt1D,
    pub(crate) o_chunk_pos_emb: Opt1D,
    pub(crate) o_dec: Vec<LocalOpt>,
    pub(crate) o_out_engram_proj: Opt2D,
    pub(crate) o_out_engram_gate: Opt1D,
    pub(crate) o_norm_f: Opt1D,
    pub(crate) o_lm_head: Opt2D,

    pub(crate) tok_i32_scratch: Vec<i32>,
    pub(crate) tgt_i32_scratch: Vec<i32>,
    pub(crate) router1_host_scratch: Vec<f32>,
    pub(crate) surp_final_scratch: Vec<f32>,
    #[cfg(feature = "cuda")]
    pub(crate) opt_scratch: FlagshipOptScratch,
}

pub struct FlagshipSavedTape {
    pub h_f: Buf,
    pub(crate) batch: usize,
    pub(crate) seq_len: usize,
    pub(crate) rows: usize,
    pub(crate) m1_step: usize,
    pub(crate) total_m1: usize,
    pub(crate) eraw: Buf,
    pub(crate) enc_tape: LocalTape,
    pub(crate) x_enc: Buf,
    pub(crate) route1: Stage1Route,
    pub(crate) c1_pool_sum: Buf,
    pub(crate) c1_pool_norm: Buf,
    pub(crate) c1_byte: Buf,
    pub(crate) c1_up: Buf,
    pub(crate) s_raw: Buf,
    pub(crate) s_proj: Buf,
    pub(crate) ckpt_inputs_1s: Vec<(Buf, [f32; 3])>,
    pub(crate) full_tapes_1s: Vec<TrunkBlockTape>,
    pub(crate) ms_ctx_opt: Option<MultiScaleStage2Ctx>,
    pub(crate) c1_out: Buf,
    pub(crate) subslot_idx: Vec<i32>,
    pub(crate) p1_buf: Buf,
    pub(crate) c1_bar: Buf,
    pub(crate) c1_full: Buf,
    pub(crate) x_dec: Buf,
    pub(crate) dec_tapes: Vec<LocalTape>,
    pub(crate) out_e_proj: Buf,
    pub(crate) x_final: Buf,
    pub(crate) dh_aux: Option<Buf>,
}

impl FlagshipTrainer {
    pub fn new(model: FlagshipModel, use_nm: bool, grad_ckpt: bool) -> Self {
        let dl = model.cfg.d_local;
        let ds1 = model.cfg.d_stage1();
        let dt = model.cfg.d_trunk;
        let eg_in = 4 * model.cfg.engram_hd;
        let span_in = 2 * model.cfg.span_hd;
        let ks = model.cfg.dechunk_slots;
        let is_ms = model.cfg.is_multiscale();

        let bf16_heavy_g = use_nm && cfg!(feature = "cuda") && backend::is_fast_gemm();
        let z_heavy = |n: usize| Buf::zeros(if bf16_heavy_g { (n + 1) / 2 } else { n });

        let g_emb = Buf::zeros(model.tok_emb.len());
        let g_engram_tables = model
            .engram_tables
            .iter()
            .map(|t| Buf::zeros(t.len()))
            .collect();
        let g_enc = LocalGrads::new(&model.enc_block);
        let g_aux_norm = Buf::zeros(dl);
        let g_w_aux = Buf::zeros(model.w_aux.len());
        let g_w_route1 = Buf::zeros(4 * dl);
        let g_span_tables = model
            .span_tables
            .iter()
            .map(|t| Buf::zeros(t.len()))
            .collect();
        let g_w_span_proj = Buf::zeros(model.w_span_proj.len());
        let g_span_gate = Buf::zeros(ds1);
        let g_pool_norm = Buf::zeros(dl);
        let g_pool_scale = Buf::zeros(dl);
        let g_w_up = z_heavy(model.w_up.len());

        let g_mid_enc = model
            .mid_enc_blocks
            .iter()
            .map(|b| TrunkBlockGrads::new_ex(b, bf16_heavy_g))
            .collect();
        let g_route2_norm = model.route2_norm.as_ref().map(|b| Buf::zeros(b.len()));
        let g_w_route2 = model.w_route2.as_ref().map(|b| Buf::zeros(b.len()));
        let g_span2_tables = model
            .span2_tables
            .iter()
            .map(|t| Buf::zeros(t.len()))
            .collect();
        let g_w_span2_proj = model.w_span2_proj.as_ref().map(|b| Buf::zeros(b.len()));
        let g_span2_gate = model.span2_gate.as_ref().map(|b| Buf::zeros(b.len()));
        let g_pool2_norm = model.pool2_norm.as_ref().map(|b| Buf::zeros(b.len()));
        let g_pool2_scale = model.pool2_scale.as_ref().map(|b| Buf::zeros(b.len()));
        let g_w_up2 = model.w_up2.as_ref().map(|b| z_heavy(b.len()));

        let g_trunk = model
            .trunk_blocks
            .iter()
            .map(|b| TrunkBlockGrads::new_ex(b, bf16_heavy_g))
            .collect();

        let g_w_down2 = model.w_down2.as_ref().map(|b| z_heavy(b.len()));
        let g_coarse_scale2 = model.coarse_scale2.as_ref().map(|b| Buf::zeros(b.len()));
        let g_chunk2_pos_emb = model.chunk2_pos_emb.as_ref().map(|b| Buf::zeros(b.len()));
        let g_mid_dec = model
            .mid_dec_blocks
            .iter()
            .map(|b| TrunkBlockGrads::new_ex(b, bf16_heavy_g))
            .collect();

        let g_w_down = z_heavy(model.w_down.len());
        let g_coarse_scale = Buf::zeros(dl);
        let g_chunk_pos_emb = Buf::zeros(model.chunk_pos_emb.len());
        let g_dec = model.dec_blocks.iter().map(LocalGrads::new).collect();
        let g_out_engram_proj = Buf::zeros(model.out_engram_proj.len());
        let g_out_engram_gate = Buf::zeros(dl);
        let g_norm_f = Buf::zeros(dl);
        let g_lm_head = Buf::zeros(model.lm_head.len());

        let o_emb = Opt1D::new(model.tok_emb.len());
        let o_engram = model
            .engram_tables
            .iter()
            .map(|t| Opt1D::new(t.len()))
            .collect();
        let o_enc = LocalOpt::new(&model.enc_block, use_nm);
        let o_aux_norm = Opt1D::new(dl);
        let o_w_aux = Opt2D::new(256, dl, false);
        let o_w_route1 = Opt1D::new(4 * dl);
        let o_span = model
            .span_tables
            .iter()
            .map(|t| Opt1D::new(t.len()))
            .collect();
        let o_w_span_proj = Opt2D::new(ds1, span_in, use_nm);
        let o_span_gate = Opt1D::new(ds1);
        let o_pool_norm = Opt1D::new(dl);
        let o_pool_scale = Opt1D::new(dl);
        let o_w_up = Opt2D::new(ds1, dl, use_nm);

        let dm = model.cfg.d_mid;
        let ks2 = model.cfg.dechunk2_slots.max(1);
        let o_mid_enc = model
            .mid_enc_blocks
            .iter()
            .map(|b| TrunkBlockOpt::new(b, use_nm))
            .collect();
        let o_route2_norm = if is_ms { Some(Opt1D::new(dm)) } else { None };
        let o_w_route2 = if is_ms {
            Some(Opt1D::new(8 * dm))
        } else {
            None
        };
        let o_span2 = model
            .span2_tables
            .iter()
            .map(|t| Opt1D::new(t.len()))
            .collect();
        let o_w_span2_proj = if is_ms {
            Some(Opt2D::new(dt, span_in, use_nm))
        } else {
            None
        };
        let o_span2_gate = if is_ms { Some(Opt1D::new(dt)) } else { None };
        let o_pool2_norm = if is_ms { Some(Opt1D::new(dm)) } else { None };
        let o_pool2_scale = if is_ms { Some(Opt1D::new(dm)) } else { None };
        let o_w_up2 = if is_ms {
            Some(Opt2D::new(dt, dm, use_nm))
        } else {
            None
        };

        let o_trunk = model
            .trunk_blocks
            .iter()
            .map(|b| TrunkBlockOpt::new(b, use_nm))
            .collect();

        let o_w_down2 = if is_ms {
            Some(Opt2D::new(ks2 * dm, dt, use_nm))
        } else {
            None
        };
        let o_coarse_scale2 = if is_ms { Some(Opt1D::new(dm)) } else { None };
        let o_chunk2_pos_emb = model.chunk2_pos_emb.as_ref().map(|b| Opt1D::new(b.len()));
        let o_mid_dec = model
            .mid_dec_blocks
            .iter()
            .map(|b| TrunkBlockOpt::new(b, use_nm))
            .collect();

        let o_w_down = Opt2D::new(ks * dl, ds1, use_nm);
        let o_coarse_scale = Opt1D::new(dl);
        let o_chunk_pos_emb = Opt1D::new(model.chunk_pos_emb.len());
        let o_dec = model
            .dec_blocks
            .iter()
            .map(|b| LocalOpt::new(b, use_nm))
            .collect();
        let o_out_engram_proj = Opt2D::new(dl, eg_in, use_nm);
        let o_out_engram_gate = Opt1D::new(dl);
        let o_norm_f = Opt1D::new(dl);
        let o_lm_head = Opt2D::new(VOCAB_PAD, dl, false);
        let d_mlp1_state = Buf::from_slice(&model.mlp1.pack_state());
        let d_mlp2_state = model
            .mlp2
            .as_ref()
            .map(|m| Buf::from_slice(&m.pack_state()));

        Self {
            model,
            grad_ckpt,
            decouple_aux_opt: true,
            toll_warmup_frac: 1.0,
            last_c1_bytes: 3.5,
            last_m1_step: 256,
            last_c2_bytes: 15.0,
            last_m2_step: 64,
            last_core_tokens: 256,
            rc_muon: false,
            rc_mode: 5,
            stage_mod_kind: 0,
            custom_stage_psi: None,
            fixed_dtau_override: None,
            per_stage_chunk_clock: false,
            c1_cal_ref: 0.0,
            c2_cal_ref: 0.0,
            ref_step_bytes: 8192,
            last_step_bytes: 8192,
            tau_data_cum: 0.0,
            last_rc_telem: (1.0, 0.0, 0.0),
            last_stage_rc_telem: [(1.0, 0.0, 0.0); 3],
            last_did_route1_sup: false,
            last_did_route2_sup: false,
            bf16_heavy_g,
            step: 0,
            d_mlp1_state,
            d_mlp2_state,
            mlp_gpu_dirty: false,
            g_emb,
            g_engram_tables,
            g_enc,
            g_aux_norm,
            g_w_aux,
            g_w_route1,
            g_span_tables,
            g_w_span_proj,
            g_span_gate,
            g_pool_norm,
            g_pool_scale,
            g_w_up,
            g_mid_enc,
            g_route2_norm,
            g_w_route2,
            g_span2_tables,
            g_w_span2_proj,
            g_span2_gate,
            g_pool2_norm,
            g_pool2_scale,
            g_w_up2,
            g_trunk,
            g_w_down2,
            g_coarse_scale2,
            g_chunk2_pos_emb,
            g_mid_dec,
            g_w_down,
            g_coarse_scale,
            g_chunk_pos_emb,
            g_dec,
            g_out_engram_proj,
            g_out_engram_gate,
            g_norm_f,
            g_lm_head,
            o_emb,
            o_engram,
            o_enc,
            o_aux_norm,
            o_w_aux,
            o_w_route1,
            o_span,
            o_w_span_proj,
            o_span_gate,
            o_pool_norm,
            o_pool_scale,
            o_w_up,
            o_mid_enc,
            o_route2_norm,
            o_w_route2,
            o_span2,
            o_w_span2_proj,
            o_span2_gate,
            o_pool2_norm,
            o_pool2_scale,
            o_w_up2,
            o_trunk,
            o_w_down2,
            o_coarse_scale2,
            o_chunk2_pos_emb,
            o_mid_dec,
            o_w_down,
            o_coarse_scale,
            o_chunk_pos_emb,
            o_dec,
            o_out_engram_proj,
            o_out_engram_gate,
            o_norm_f,
            o_lm_head,
            tok_i32_scratch: Vec::new(),
            tgt_i32_scratch: Vec::new(),
            router1_host_scratch: Vec::new(),
            surp_final_scratch: Vec::new(),
            #[cfg(feature = "cuda")]
            opt_scratch: FlagshipOptScratch::default(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn trunk0_ffn_w2_grad(&self, idx: usize) -> f32 {
        self.g_trunk[0].ffn_w2.to_vec()[idx]
    }

    pub fn enable_rc_muon(&mut self, ref_step_bytes: usize) {
        self.rc_muon = true;
        // Canonical Zero-Constant Submodule Data-Clock + Diffusive Sqrt (rc_mode = 8) + H-Net Appendix C stage multipliers
        self.rc_mode = 8;
        self.stage_mod_kind = 2;
        self.ref_step_bytes = ref_step_bytes.max(1);
    }

    pub fn enable_rc_muon_ex(&mut self, ref_step_bytes: usize, rc_mode: i32, stage_mod_kind: i32) {
        self.rc_muon = true;
        self.rc_mode = rc_mode;
        self.stage_mod_kind = stage_mod_kind;
        self.ref_step_bytes = ref_step_bytes.max(1);
    }

    pub fn zero_grad(&mut self) {
        backend::moe4_gates_reset();
        #[cfg(feature = "cuda")]
        {
            self.opt_scratch.zero_ptrs.clear();
            self.opt_scratch.zero_lens.clear();
            let mut gs: Vec<&mut Buf> = Vec::with_capacity(512);
            gs.push(&mut self.g_emb);
            for g in &mut self.g_engram_tables {
                gs.push(g);
            }
            for g in &mut self.g_span_tables {
                gs.push(g);
            }
            for g in &mut self.g_span2_tables {
                gs.push(g);
            }
            self.g_enc.collect_mut(&mut gs);
            gs.extend([
                &mut self.g_aux_norm,
                &mut self.g_w_aux,
                &mut self.g_w_route1,
                &mut self.g_w_span_proj,
                &mut self.g_span_gate,
                &mut self.g_pool_norm,
                &mut self.g_pool_scale,
                &mut self.g_w_up,
                &mut self.g_w_down,
                &mut self.g_coarse_scale,
                &mut self.g_chunk_pos_emb,
            ]);
            for mg in &mut self.g_mid_enc {
                mg.collect_mut(&mut gs);
            }
            for opt in [
                &mut self.g_route2_norm,
                &mut self.g_w_route2,
                &mut self.g_w_span2_proj,
                &mut self.g_span2_gate,
                &mut self.g_pool2_norm,
                &mut self.g_pool2_scale,
                &mut self.g_w_up2,
                &mut self.g_w_down2,
                &mut self.g_coarse_scale2,
                &mut self.g_chunk2_pos_emb,
            ] {
                if let Some(ref mut b) = opt {
                    gs.push(b);
                }
            }
            for tg in &mut self.g_trunk {
                tg.collect_mut(&mut gs);
            }
            for mg in &mut self.g_mid_dec {
                mg.collect_mut(&mut gs);
            }
            for dg in &mut self.g_dec {
                dg.collect_mut(&mut gs);
            }
            gs.extend([
                &mut self.g_out_engram_proj,
                &mut self.g_out_engram_gate,
                &mut self.g_norm_f,
                &mut self.g_lm_head,
            ]);
            for b in gs {
                self.opt_scratch.zero_ptrs.push(b.as_mut_ptr());
                self.opt_scratch.zero_lens.push(b.len() as i32);
            }
            backend::multi_zero_ptrs(&self.opt_scratch.zero_ptrs, &self.opt_scratch.zero_lens);
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.g_emb.zero_fill();
            for g in &mut self.g_engram_tables {
                g.zero_fill();
            }
            for g in &mut self.g_span_tables {
                g.zero_fill();
            }
            for g in &mut self.g_span2_tables {
                g.zero_fill();
            }
            self.g_enc.zero_fill();
            self.g_aux_norm.zero_fill();
            self.g_w_aux.zero_fill();
            self.g_w_route1.zero_fill();
            self.g_w_span_proj.zero_fill();
            self.g_span_gate.zero_fill();
            self.g_pool_norm.zero_fill();
            self.g_pool_scale.zero_fill();
            self.g_w_up.zero_fill();
            for g in &mut self.g_mid_enc {
                g.zero_fill();
            }
            for opt in [
                &mut self.g_route2_norm,
                &mut self.g_w_route2,
                &mut self.g_w_span2_proj,
                &mut self.g_span2_gate,
                &mut self.g_pool2_norm,
                &mut self.g_pool2_scale,
                &mut self.g_w_up2,
                &mut self.g_w_down2,
                &mut self.g_coarse_scale2,
                &mut self.g_chunk2_pos_emb,
            ] {
                if let Some(ref mut b) = opt {
                    b.zero_fill();
                }
            }
            for g in &mut self.g_trunk {
                g.zero_fill();
            }
            for g in &mut self.g_mid_dec {
                g.zero_fill();
            }
            self.g_w_down.zero_fill();
            self.g_coarse_scale.zero_fill();
            self.g_chunk_pos_emb.zero_fill();
            for g in &mut self.g_dec {
                g.zero_fill();
            }
            self.g_out_engram_proj.zero_fill();
            self.g_out_engram_gate.zero_fill();
            self.g_norm_f.zero_fill();
            self.g_lm_head.zero_fill();
        }
    }

    /// Synchronizes device-updated `TollMlp` weights & Adam moments (`mlp1`, `mlp2`) back to host `self.model`.
    pub fn sync_gpu_routers(&mut self) {
        if self.mlp_gpu_dirty {
            let s1 = self.d_mlp1_state.to_vec();
            self.model.mlp1.unpack_state(&s1);
            if let (Some(ref mut m2), Some(ref d2)) = (&mut self.model.mlp2, &self.d_mlp2_state) {
                let s2 = d2.to_vec();
                m2.unpack_state(&s2);
            }
            self.mlp_gpu_dirty = false;
        }
    }

    /// Uploads host `self.model.mlp1` / `mlp2` state to device buffers.
    pub fn push_gpu_routers(&mut self) {
        self.d_mlp1_state = Buf::from_slice(&self.model.mlp1.pack_state());
        self.d_mlp2_state = self
            .model
            .mlp2
            .as_ref()
            .map(|m| Buf::from_slice(&m.pack_state()));
        self.mlp_gpu_dirty = false;
    }
}
