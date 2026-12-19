#[allow(unused_imports)]
use super::*;

// =============================================================================
// Suite 1: Structural & Theorem Verification (`galois ds11 verify`)
// =============================================================================

pub fn run_verify_suite() {
    println!("==========================================================================================================");
    println!("  DELTASTREAM v1.1 (ZENODO 25110505) STRUCTURAL & MATHEMATICAL VERIFICATION SUITE");
    println!("==========================================================================================================");
    backend::set_tf32(false);

    let (b, t, d, h) = (1usize, 48usize, 128usize, 4usize); // hd = 32
    let v = 64usize;
    let t_pert = 20usize;
    let x1: Vec<usize> = (0..t).map(|i| (i * 13 + 7) % v).collect();
    let mut x2 = x1.clone();
    for pos in t_pert..t {
        x2[pos] = (x2[pos] + 19) % v;
    }

    let check_causality = |name: &str, m: &DeltaStreamV11Model| {
        let y1 = m.forward_eval(&x1, b, t).to_vec();
        let y2 = m.forward_eval(&x2, b, t).to_vec();
        let leak = y1[..t_pert * v]
            .iter()
            .zip(y2[..t_pert * v].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "  [Causality] {:<44} | future_leak (t < {}) = {:.4e}",
            name, t_pert, leak
        );
        assert!(leak < 1e-6, "{} causality leak: {:e}", name, leak);
    };

    // 1. 1-Tier DeltaFlow v1.1 + StateFlow
    let df_tiers = make_deltaflow_schedule(4, d, h, 1);
    let m_df = DeltaStreamV11Model::new(v, v, d, h, &df_tiers, false, None, 42);
    check_causality("DeltaFlow v1.1 (beta<=2a + Conv4 + StateFlow)", &m_df);

    // 2. Full 3-Tier (DeltaFlow + SynapseCore + M_persist)
    let t3_tiers = make_ds11_3tier_schedule(6, d, h, 1);
    let m_3t = DeltaStreamV11Model::new(v, v, d, h, &t3_tiers, false, None, 42);
    check_causality("DeltaStream v1.1 3-Tier (DF + SC + M_persist)", &m_3t);

    // 3. 3D Hourglass (S=4, outer=2) + 3-Tier (Theorem 5)
    let m_hg = DeltaStreamV11Model::new(v, v, d, h, &t3_tiers, true, None, 42);
    check_causality("DeltaStream v1.1 Hourglass (S=4, outer=2)", &m_hg);

    // 4. Full 3-Tier + Dual-Tier RTC Z-Core + Chunk-Boundary Single-Commit (Theorems 7-8)
    let mut rtc_cfg = RtcConfig::v11_default(3);
    rtc_cfg.rtc_commit = true;
    rtc_cfg.commit_chunk = 16; // t_pert = 20 is inside chunk 1 (16..31), reading only chunk 0 (0..15)
    rtc_cfg.commit_bias_init = 1.0; // force active Single-Commit gate during causality test!
    let m_rtc = DeltaStreamV11Model::new(v, v, d, h, &t3_tiers, false, Some(rtc_cfg), 42);
    check_causality("DeltaStream v1.1 3-Tier + RTC Single-Commit (Z=3)", &m_rtc);

    // 5. Theorem 10 QAKS First-Principles Interior Angle Optimality Check
    let (p_ind, p_non) = (0.70f64, 0.30f64);
    let j_loss = |deg: f64| -> f64 {
        let rad = deg.to_radians();
        let (s, c) = rad.sin_cos();
        p_ind * (1.0 - s).powi(2) + p_non * (1.0 - c).powi(2)
    };
    let j0 = j_loss(0.0);
    let j90 = j_loss(90.0);
    let mut best_deg = 0.0f64;
    let mut best_j = f64::INFINITY;
    for step in 1..900 {
        let deg = step as f64 * 0.1;
        let val = j_loss(deg);
        if val < best_j {
            best_j = val;
            best_deg = deg;
        }
    }
    // Verify algebraic separation identity (1+s)^2*(J(0,1) - J(c,s)) == c*(p_non*(1+s)^2*(2-c) - p_ind*c^3)
    let rad_test = 82.5f64.to_radians();
    let (s_t, c_t) = rad_test.sin_cos();
    let lhs = (1.0 + s_t).powi(2) * (j90 - j_loss(82.5));
    let rhs = c_t * (p_non * (1.0 + s_t).powi(2) * (2.0 - c_t) - p_ind * c_t.powi(3));
    let id_err = (lhs - rhs).abs();
    println!(
        "  [Theorem 10 QAKS] J(0deg)={:.4}, J(90deg)={:.4} -> J(theta*={:.1}deg)={:.4} | Separation Identity Err={:.3e}",
        j0, j90, best_deg, best_j, id_err
    );
    assert!(best_j < j0 && best_j < j90 && id_err < 1e-14);

    // 6. End-to-End Model Finite-Difference Parameter Gradcheck (3-Tier + RTC)
    let mut m_grad = DeltaStreamV11Model::new(
        16,
        16,
        64,
        2,
        &make_ds11_3tier_schedule(3, 64, 2, 1),
        false,
        Some(RtcConfig::v11_default(2)),
        123,
    );
    let g_toks = vec![1usize, 5, 3, 9, 2, 11, 4, 8];
    let g_tgts = vec![5usize, 3, 9, 2, 11, 4, 8, 1];
    m_grad.zero_grad();
    let (logits_g, tape_g) = m_grad.forward_mode(&g_toks, 1, 8, None, None, true);
    let (_loss_g, dlogits_g) = backend::cross_entropy(&logits_g, &g_tgts, 8, 16);
    m_grad.backward(&g_toks, 1, 8, &dlogits_g, tape_g.as_ref().unwrap());
    let ana_wq0 = m_grad.rtc.as_ref().unwrap().w_q.g.to_vec()[0];
    let eps = 1e-3f32;
    let mut wq_vec = m_grad.rtc.as_ref().unwrap().w_q.w.to_vec();
    let orig = wq_vec[0];
    wq_vec[0] = orig + eps;
    m_grad.rtc.as_mut().unwrap().w_q.w = Buf::from_slice(&wq_vec);
    let (lp_buf, _) = m_grad.forward_mode(&g_toks, 1, 8, None, None, false);
    let (lp, _) = backend::cross_entropy(&lp_buf, &g_tgts, 8, 16);
    wq_vec[0] = orig - eps;
    m_grad.rtc.as_mut().unwrap().w_q.w = Buf::from_slice(&wq_vec);
    let (lm_buf, _) = m_grad.forward_mode(&g_toks, 1, 8, None, None, false);
    let (lm, _) = backend::cross_entropy(&lm_buf, &g_tgts, 8, 16);
    let num_wq0 = (lp - lm) / (2.0 * eps);
    let e2e_err = (ana_wq0 - num_wq0).abs();
    println!(
        "  [E2E RTC Grad]   3-Tier + Dual-Tier RTC Z=2 W_q[0]: analytic={:+.6e}, numeric={:+.6e}, abs_err={:.3e}",
        ana_wq0, num_wq0, e2e_err
    );
    assert!(
        e2e_err < 2e-3,
        "E2E RTC gradcheck mismatch: ana={} num={}",
        ana_wq0,
        num_wq0
    );

    // 7. Halted-Chunk [2, 1] + 1-Chunk TBPTT Single-Commit Gradcheck (`w_v_commit[0]` & `w_commit[3]`)
    let mut rcfg_sc = RtcConfig::v11_default(2);
    rcfg_sc.rtc_commit = true;
    rcfg_sc.commit_chunk = 4;
    rcfg_sc.commit_bias_init = 1.0;
    let mut m_sc = DeltaStreamV11Model::new(
        16,
        16,
        64,
        2,
        &make_ds11_3tier_schedule(3, 64, 2, 1),
        false,
        Some(rcfg_sc),
        321,
    );
    let sc_toks = vec![1usize, 5, 3, 9, 2, 11, 4, 9]; // token 3 == token 7 == 9 so tag cosine matches!
    let sc_tgts = vec![5usize, 3, 9, 2, 11, 4, 9, 6];
    let sch21 = [2usize, 1usize];
    m_sc.zero_grad();
    let (logits_sc, tape_sc) = m_sc.forward_mode(&sc_toks, 1, 8, Some(2), Some(&sch21), true);
    let (_loss_sc, dlogits_sc) = backend::cross_entropy(&logits_sc, &sc_tgts, 8, 16);
    m_sc.backward(&sc_toks, 1, 8, &dlogits_sc, tape_sc.as_ref().unwrap());
    let ana_wvc0 = m_sc.rtc.as_ref().unwrap().w_v_commit.g.to_vec()[0];
    let ana_wc3 = m_sc.rtc.as_ref().unwrap().w_commit.g.to_vec()[3];

    let mut wvc_vec = m_sc.rtc.as_ref().unwrap().w_v_commit.w.to_vec();
    let orig_wvc0 = wvc_vec[0];
    wvc_vec[0] = orig_wvc0 + eps;
    m_sc.rtc.as_mut().unwrap().w_v_commit.w = Buf::from_slice(&wvc_vec);
    let (lp_sc, _) = backend::cross_entropy(
        &m_sc
            .forward_mode(&sc_toks, 1, 8, Some(2), Some(&sch21), false)
            .0,
        &sc_tgts,
        8,
        16,
    );
    wvc_vec[0] = orig_wvc0 - eps;
    m_sc.rtc.as_mut().unwrap().w_v_commit.w = Buf::from_slice(&wvc_vec);
    let (lm_sc, _) = backend::cross_entropy(
        &m_sc
            .forward_mode(&sc_toks, 1, 8, Some(2), Some(&sch21), false)
            .0,
        &sc_tgts,
        8,
        16,
    );
    wvc_vec[0] = orig_wvc0;
    m_sc.rtc.as_mut().unwrap().w_v_commit.w = Buf::from_slice(&wvc_vec);
    let num_wvc0 = (lp_sc - lm_sc) / (2.0 * eps);

    let mut wc_vec = m_sc.rtc.as_ref().unwrap().w_commit.w.to_vec();
    let orig_wc3 = wc_vec[3];
    wc_vec[3] = orig_wc3 + eps;
    m_sc.rtc.as_mut().unwrap().w_commit.w = Buf::from_slice(&wc_vec);
    let (lp_wc, _) = backend::cross_entropy(
        &m_sc
            .forward_mode(&sc_toks, 1, 8, Some(2), Some(&sch21), false)
            .0,
        &sc_tgts,
        8,
        16,
    );
    wc_vec[3] = orig_wc3 - eps;
    m_sc.rtc.as_mut().unwrap().w_commit.w = Buf::from_slice(&wc_vec);
    let (lm_wc, _) = backend::cross_entropy(
        &m_sc
            .forward_mode(&sc_toks, 1, 8, Some(2), Some(&sch21), false)
            .0,
        &sc_tgts,
        8,
        16,
    );
    let num_wc3 = (lp_wc - lm_wc) / (2.0 * eps);
    let err_wvc = (ana_wvc0 - num_wvc0).abs();
    let err_wc = (ana_wc3 - num_wc3).abs();
    println!(
        "  [1-Chunk TBPTT]  Halted [2,1] W_v_commit[0] err={:.3e} | g_commit bias err={:.3e}",
        err_wvc, err_wc
    );
    assert!(
        err_wvc < 2e-3 && err_wc < 2e-3,
        "Single-Commit gradcheck mismatch: wvc={} vs {}, wc={} vs {}",
        ana_wvc0,
        num_wvc0,
        ana_wc3,
        num_wc3
    );

    backend::set_tf32(true);
    println!("  => ALL DELTASTREAM v1.1 VERIFICATION CHECKS PASSED.\n");
}

// =============================================================================
// Suite 2: Iso-Param Language Modeling & 64x Length Extrapolation (`galois ds11 lm`)
// =============================================================================

#[derive(Clone)]
pub struct LmBenchRow {
    pub name: String,
    pub params_m: f64,
    pub state_kb_bf16: f64,
    pub steps: usize,
    pub bytes_per_s: f64,
    pub val_bpb: f32,
    pub delta_vs_base: f32,
    pub extrap_bpb: Vec<(usize, f32)>,
}

pub(crate) enum ContenderModel {
    Arena(ArenaLM),
    Ds11(DeltaStreamV11Model),
}

impl ContenderModel {
    pub(crate) fn param_count(&self) -> usize {
        match self {
            Self::Arena(m) => m.param_count(),
            Self::Ds11(m) => m.param_count(),
        }
    }
    pub(crate) fn forward_eval(&self, tokens: &[usize], batch: usize, seq_len: usize) -> Buf {
        match self {
            Self::Arena(m) => m.forward_logits_eval(tokens, batch, seq_len).0,
            Self::Ds11(m) => m.forward_eval(tokens, batch, seq_len),
        }
    }
    pub(crate) fn train_lm_step(
        &mut self,
        in_t: &[usize],
        tg_t: &[usize],
        batch: usize,
        seq_len: usize,
        lr: f32,
        step: usize,
    ) {
        match self {
            Self::Arena(m) => {
                m.zero_grad();
                let (logits, x_pre, x_f, tapes, _) = m.forward_logits(in_t, batch, seq_len);
                let (_loss, dlogits) = backend::cross_entropy(&logits, tg_t, batch * seq_len, 256);
                m.backward(in_t, batch, seq_len, &dlogits, &x_pre, &x_f, &tapes);
                m.step(lr, 0.01, step);
            }
            Self::Ds11(m) => {
                m.zero_grad();
                let (logits, tape_opt) = m.forward_mode(in_t, batch, seq_len, None, None, true);
                let (_loss, dlogits) = backend::cross_entropy(&logits, tg_t, batch * seq_len, 256);
                m.backward(in_t, batch, seq_len, &dlogits, tape_opt.as_ref().unwrap());
                m.step(lr, 0.01, step);
            }
        }
    }
    pub(crate) fn train_masked_step(
        &mut self,
        toks: &[usize],
        tgts: &[Option<usize>],
        batch: usize,
        seq_len: usize,
        lr: f32,
        step: usize,
    ) -> (f32, f32) {
        match self {
            Self::Arena(m) => {
                let (l, a, _) = m.train_step_masked(toks, tgts, batch, seq_len, lr, step);
                (l, a)
            }
            Self::Ds11(m) => m.train_step_masked(toks, tgts, batch, seq_len, lr, step, None, None),
        }
    }
    pub(crate) fn eval_masked(
        &self,
        toks: &[usize],
        tgts: &[Option<usize>],
        batch: usize,
        seq_len: usize,
    ) -> f32 {
        match self {
            Self::Arena(m) => m.eval_masked(toks, tgts, batch, seq_len).0,
            Self::Ds11(m) => m.eval_masked_z(toks, tgts, batch, seq_len, None, None),
        }
    }
}

pub fn run_lm_comparison(
    train_path: &str,
    val_path: &str,
    seconds: f64,
    fixed_steps: Option<usize>,
    dim: usize,
    n_heads: usize,
    n_layers: usize,
    seq_len: usize,
    batch: usize,
    lr_max: f32,
    eval_lens: &[usize],
    seed: u64,
) -> Vec<LmBenchRow> {
    let mut train_shard = TokenShard::open_u8(train_path).expect("Failed to open train.bin");
    let mut val_shard = TokenShard::open_u8(val_path).expect("Failed to open val.bin");

    let n_val_batches = (32768 / (batch * seq_len)).clamp(2, 8);
    let mut val_batches = Vec::with_capacity(n_val_batches);
    let mut vrng = Rng::new(77777);
    for _ in 0..n_val_batches {
        let mut in_t = Vec::with_capacity(batch * seq_len);
        let mut tg_t = Vec::with_capacity(batch * seq_len);
        for _ in 0..batch {
            let max_off = val_shard.num_tokens - (seq_len as u64 + 1);
            let off = vrng.next_u64() % max_off;
            let (seq, tgt) = val_shard.read_window(off, seq_len).unwrap();
            in_t.extend_from_slice(&seq);
            tg_t.extend_from_slice(&tgt);
        }
        val_batches.push((in_t, tg_t));
    }

    let swa256 = LayerKind::Swa { window: 256 };
    let dtpr_st = LayerKind::MesTpr {
        topk: 0,
        tau: -20.0,
        cap: 0,
        attn_mode: 512 | 256 | 32 | 8 | 2,
        merge_tau: -20.0,
    };
    let dtpr_dyn = LayerKind::MesTpr {
        topk: 0,
        tau: -20.0,
        cap: 0,
        attn_mode: 512 | 256 | 64 | 32 | 2,
        merge_tau: -20.0,
    };
    let mes_tpr = LayerKind::MesTpr {
        topk: 4,
        tau: -20.0,
        cap: 64,
        attn_mode: 64 | 32 | 2,
        merge_tau: -20.0,
    };
    let mes_kv = LayerKind::MesKv {
        chunk: 64,
        cap: 64,
        tau: 0.70,
    };

    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
    let fd_swa = iso_ffn_d(swa256, dim, n_heads, 4);
    let fd_dtpr_st = iso_ffn_d(dtpr_st, dim, n_heads, 4);
    let fd_dtpr_dyn = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);
    let fd_mes = iso_ffn_d(mes_tpr, dim, n_heads, 4);
    let fd_mes_kv = iso_ffn_d(mes_kv, dim, n_heads, 4);

    let is_glb = |l: usize| l % 6 == 2 || (n_layers < 6 && l == n_layers / 2);
    let cfg_base: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|_| (LayerKind::Baseline, true, fd_base))
        .collect();
    let cfg_galois_st: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| {
            if is_glb(l) {
                (dtpr_st, false, fd_dtpr_st)
            } else {
                (swa256, true, fd_swa)
            }
        })
        .collect();
    let cfg_galois_dyn: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| {
            if is_glb(l) {
                (dtpr_dyn, false, fd_dtpr_dyn)
            } else {
                (swa256, true, fd_swa)
            }
        })
        .collect();
    let cfg_mes_kv_full: Vec<(LayerKind, bool, usize)> =
        (0..n_layers).map(|_| (mes_kv, true, fd_mes_kv)).collect();
    let cfg_mes_kv_hyb: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| {
            if is_glb(l) {
                (mes_kv, false, fd_mes_kv)
            } else {
                (swa256, true, fd_swa)
            }
        })
        .collect();
    let cfg_mes_tpr: Vec<(LayerKind, bool, usize)> =
        (0..n_layers).map(|_| (mes_tpr, false, fd_mes)).collect();
    let cfg_mes_tpr_hyb: Vec<(LayerKind, bool, usize)> = (0..n_layers)
        .map(|l| {
            if is_glb(l) {
                (mes_tpr, false, fd_mes)
            } else {
                (swa256, true, fd_swa)
            }
        })
        .collect();

    // Match RTC model's total parameter budget by trimming 1 layer or adjusting FFN width
    let rtc_z2 = RtcConfig::v11_default(2);
    let rtc_extra_params = 8 * dim * dim + 2 * n_heads * DS11_SLOTS * (dim / n_heads);
    let per_layer_trim = rtc_extra_params / n_layers.max(1);
    let ds_rtc_tiers: Vec<(DsTier, usize)> = make_ds11_3tier_schedule(n_layers, dim, n_heads, 1)
        .into_iter()
        .map(|(t, fd)| {
            let sub = per_layer_trim / (2 * dim);
            let fd_adj = ((fd.saturating_sub(sub) + 15) / 16 * 16)
                .max(dim / 2)
                .max(64);
            (t, fd_adj)
        })
        .collect();

    let state_kb_rope_32k = (n_layers * 2 * 32768 * dim * 2) as f64 / 1024.0;
    let n_global = cfg_galois_st
        .iter()
        .filter(|&&(k, _, _)| !matches!(k, LayerKind::Swa { .. }))
        .count();
    let n_swa = n_layers - n_global;
    let per_mes_kv_bytes = (2 * 64 * dim + 2 * 64 * dim) * 2 + 2 * n_heads * 64 * 4;
    let per_mes_tpr_bytes = ((dim / 16) * 4096 + (dim / 16) * 64 * 48) * 2;
    let state_kb_mes_kv_full = (n_layers * per_mes_kv_bytes) as f64 / 1024.0;
    let state_kb_mes_kv_hyb =
        (n_swa * 2 * 256 * dim * 2 + n_global * per_mes_kv_bytes) as f64 / 1024.0;
    let state_kb_mes_tpr = (n_layers * per_mes_tpr_bytes) as f64 / 1024.0;
    let state_kb_mes_tpr_hyb =
        (n_swa * 2 * 256 * dim * 2 + n_global * per_mes_tpr_bytes) as f64 / 1024.0;
    let state_kb_dtpr_hyb =
        ((n_swa * 2 * 256 * dim + n_global * (dim / 2 / 16) * 4096) * 2) as f64 / 1024.0;

    type Builder = Box<dyn Fn() -> (ContenderModel, f64)>;
    let builders: Vec<(&str, Builder)> = vec![
        (
            "Baseline (RoPE + FA2)",
            Box::new({
                let c = cfg_base.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)),
                        state_kb_rope_32k,
                    )
                }
            }),
        ),
        (
            "DeltaFlow v1.1 (1-Tier+SF)",
            Box::new(move || {
                let m = DeltaStreamV11Model::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_deltaflow_schedule(n_layers, dim, n_heads, 1),
                    false,
                    None,
                    seed,
                );
                let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                (ContenderModel::Ds11(m), skb)
            }),
        ),
        (
            "DeltaStream v1.1 (3-Tier)",
            Box::new(move || {
                let m = DeltaStreamV11Model::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1),
                    false,
                    None,
                    seed,
                );
                let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                (ContenderModel::Ds11(m), skb)
            }),
        ),
        (
            "DeltaStream v1.1 (3T+RTC Z2)",
            Box::new({
                let t = ds_rtc_tiers.clone();
                move || {
                    let m = DeltaStreamV11Model::new(
                        256,
                        256,
                        dim,
                        n_heads,
                        &t,
                        false,
                        Some(rtc_z2),
                        seed,
                    );
                    let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                    (ContenderModel::Ds11(m), skb)
                }
            }),
        ),
        (
            "Galois MES-KV (Full, c=64)",
            Box::new({
                let c = cfg_mes_kv_full.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)),
                        state_kb_mes_kv_full,
                    )
                }
            }),
        ),
        (
            "Galois SWA256+MES-KV (5:1)",
            Box::new({
                let c = cfg_mes_kv_hyb.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)),
                        state_kb_mes_kv_hyb,
                    )
                }
            }),
        ),
        (
            "Galois MES-TPR (Full, c=64)",
            Box::new({
                let c = cfg_mes_tpr.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)),
                        state_kb_mes_tpr,
                    )
                }
            }),
        ),
        (
            "Galois SWA256+MES-TPR (5:1)",
            Box::new({
                let c = cfg_mes_tpr_hyb.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)),
                        state_kb_mes_tpr_hyb,
                    )
                }
            }),
        ),
        (
            "Galois SWA256+DTPR-H (Stat)",
            Box::new({
                let c = cfg_galois_st.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)),
                        state_kb_dtpr_hyb,
                    )
                }
            }),
        ),
        (
            "Galois SWA256+DTPR-H (Dyn)",
            Box::new({
                let c = cfg_galois_dyn.clone();
                move || {
                    (
                        ContenderModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)),
                        state_kb_dtpr_hyb,
                    )
                }
            }),
        ),
    ];

    println!("==================================================================================================================");
    if let Some(st) = fixed_steps {
        println!(
            "  GALOIS vs. DELTASTREAM v1.1 — ISO-PARAM EQUAL-STEP LM & EXTRAPOLATION ({} steps, d={}, H={}, L={}, T={}, B={})",
            st, dim, n_heads, n_layers, seq_len, batch
        );
    } else {
        println!(
            "  GALOIS vs. DELTASTREAM v1.1 — ISO-PARAM EQUAL WALL-CLOCK LM & EXTRAPOLATION ({:.0}s/model, d={}, H={}, L={}, T={}, B={})",
            seconds, dim, n_heads, n_layers, seq_len, batch
        );
    }
    println!("==================================================================================================================");
    println!(
        "{:<28} | {:>6} | {:>10} | {:>6} | {:>9} | {:>8} | {:>8}",
        "Architecture", "Params", "State@32K", "Steps", "Bytes/s", "Val BPB", "Delta"
    );
    println!("{}", "-".repeat(94));

    let mut rows_out = Vec::with_capacity(builders.len());
    let mut base_bpb = 0.0f32;

    for (idx, (label, build)) in builders.iter().enumerate() {
        backend::clear_pool();
        let (mut model, state_kb) = build();
        let params_m = model.param_count() as f64 / 1e6;
        let mut trng = Rng::new(12345 ^ seed);

        let mut train_secs = 0.0f64;
        let mut step = 0usize;
        while if let Some(max_st) = fixed_steps {
            step < max_st
        } else {
            train_secs < seconds
        } {
            let t0 = Instant::now();
            step += 1;
            let frac = if let Some(max_st) = fixed_steps {
                (step as f32 / max_st as f32).min(1.0)
            } else {
                (train_secs / seconds).min(1.0) as f32
            };
            let lr = if frac < 0.05 {
                lr_max * (frac / 0.05).max(0.05)
            } else {
                let p = (frac - 0.05) / 0.95;
                lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };

            let mut in_t = Vec::with_capacity(batch * seq_len);
            let mut tg_t = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let max_off = train_shard.num_tokens - (seq_len as u64 + 1);
                let off = trng.next_u64() % max_off;
                let (seq, tgt) = train_shard.read_window(off, seq_len).unwrap();
                in_t.extend_from_slice(&seq);
                tg_t.extend_from_slice(&tgt);
            }

            model.train_lm_step(&in_t, &tg_t, batch, seq_len, lr, step);
            backend::sync();
            train_secs += t0.elapsed().as_secs_f64();
        }

        let mut val_loss = 0.0f32;
        for (in_t, tg_t) in &val_batches {
            let logits = model.forward_eval(in_t, batch, seq_len);
            let (l, _) = backend::cross_entropy(&logits, tg_t, batch * seq_len, 256);
            val_loss += l;
        }
        let val_bpb = (val_loss / val_batches.len() as f32) / std::f32::consts::LN_2;
        if idx == 0 {
            base_bpb = val_bpb;
        }
        let delta = val_bpb - base_bpb;
        let bps = (step * batch * seq_len) as f64 / train_secs.max(1e-6);
        let state_str = if state_kb >= 1024.0 {
            format!("{:>7.2} MB", state_kb / 1024.0)
        } else {
            format!("{:>7.1} KB", state_kb)
        };
        println!(
            "{:<28} | {:>5.2}M | {:>10} | {:>6} | {:>9.0} | {:>8.4} | {:>+8.4}",
            label, params_m, state_str, step, bps, val_bpb, delta
        );

        let mut extrap_bpb = Vec::new();
        if !eval_lens.is_empty() {
            let mut parts = Vec::with_capacity(eval_lens.len());
            for &elen in eval_lens {
                backend::clear_pool();
                let n_win = ((val_shard.num_tokens as usize).saturating_sub(1) / elen).clamp(1, 4);
                let mut erng = Rng::new(88888 ^ (elen as u64));
                let mut sum = 0.0f32;
                for _ in 0..n_win {
                    let max_off = val_shard.num_tokens - (elen as u64 + 1);
                    let off = erng.next_u64() % max_off;
                    let (seq, tgt) = val_shard.read_window(off, elen).unwrap();
                    let logits = model.forward_eval(&seq, 1, elen);
                    let (loss, _) = backend::cross_entropy(&logits, &tgt, elen, 256);
                    sum += loss / std::f32::consts::LN_2;
                }
                backend::sync();
                let eb = sum / n_win as f32;
                extrap_bpb.push((elen, eb));
                parts.push(format!("L={}: {:.4}", elen, eb));
            }
            println!("    [Zero-Shot Extrap] {}", parts.join(" | "));
        }

        rows_out.push(LmBenchRow {
            name: label.to_string(),
            params_m,
            state_kb_bf16: state_kb,
            steps: step,
            bytes_per_s: bps,
            val_bpb,
            delta_vs_base: delta,
            extrap_bpb,
        });
        drop(model);
        backend::clear_pool();
    }
    println!();
    rows_out
}
