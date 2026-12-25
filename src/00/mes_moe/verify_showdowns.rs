#[allow(unused_imports)]
use super::*;

// =============================================================================
// Suite 1: Causality & Analytical Router/Expert Gradcheck (`verify`)
// =============================================================================

pub fn run_verify() {
    println!("==========================================================================================================");
    println!("  GALOIS 4-EXPERT MEMORY MoE (`Router -> [MESKV x2, MESTPR x2]` + LOOPED) VERIFICATION SUITE");
    println!("==========================================================================================================");
    backend::set_tf32(false);

    let (b, t, d, h) = (1usize, 48usize, 128usize, 4usize);
    let v = 64usize;
    let t_pert = 20usize;
    let x1: Vec<usize> = (0..t).map(|i| (i * 17 + 5) % v).collect();
    let mut x2 = x1.clone();
    for pos in t_pert..t {
        x2[pos] = (x2[pos] + 23) % v;
    }

    // 1. Causality of Full 4-Expert MesMoe & SWA+MesMoe Hybrid
    let m_full = MesMoeLM::new(
        v,
        v,
        d,
        h,
        &make_mes_moe_full(3, d, h, 16, 32, 0.75, 32),
        None,
        42,
    );
    let y1 = m_full.forward_eval(&x1, b, t).to_vec();
    let y2 = m_full.forward_eval(&x2, b, t).to_vec();
    let leak_full = y1[..t_pert * v]
        .iter()
        .zip(&y2[..t_pert * v])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "  [Causality] Full 4-Expert MesMoe (2xMESKV + 2xMESTPR) | future_leak (t < {}) = {:.4e}",
        t_pert, leak_full
    );

    // 1b. Causality of Fast Pure-DTPR-H 4-Expert MesMoe (`[MESKV x2, Pure DTPR-H x2]`, zero 3D bank)
    let m_dtprh = MesMoeLM::new(
        v,
        v,
        d,
        h,
        &make_mes_moe_full_ex(3, d, h, 16, 32, 0.75, 0, 0, true, false, true),
        None,
        42,
    );
    let yd1 = m_dtprh.forward_eval(&x1, b, t).to_vec();
    let yd2 = m_dtprh.forward_eval(&x2, b, t).to_vec();
    let leak_dtprh = yd1[..t_pert * v]
        .iter()
        .zip(&yd2[..t_pert * v])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "  [Causality] Fast 4-Exp MesMoe (2xMESKV + 2xPureDTPR-H) | future_leak (t < {}) = {:.4e}",
        t_pert, leak_dtprh
    );

    // 2. Causality of Tied-Key Shared-Bank Looped MesMoe (Z = 4 hops)
    let lp_cfg = LoopedMoeConfig {
        z_steps: 4,
        chunk_kv: 16,
        cap_kv: 32,
        tau_kv: 0.75,
    };
    let m_loop = MesMoeLM::new(
        v,
        v,
        d,
        h,
        &make_swa_mes_moe_hybrid(2, d, h, 16, 16, 32, 0.75, 32, false),
        Some(lp_cfg),
        42,
    );
    let yl1 = m_loop.forward_eval(&x1, b, t).to_vec();
    let yl2 = m_loop.forward_eval(&x2, b, t).to_vec();
    let leak_loop = yl1[..t_pert * v]
        .iter()
        .zip(&yl2[..t_pert * v])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "  [Causality] Tied-Key Shared-Bank Looped MesMoe (Z=4)  | future_leak (t < {}) = {:.4e}",
        t_pert, leak_loop
    );
    assert!(leak_full < 1e-6 && leak_dtprh < 1e-6 && leak_loop < 1e-6);

    // 3. Central-Difference Gradcheck on 4-Expert Router (`w_fam`, `w_kv_sh`, `w_tpr_sh`)
    let spec_nb = MoeLayerSpec::MesMoe {
        chunk_kv: 8,
        cap_kv: 16,
        tau_kv: 0.75,
        cap_tpr: 16,
        topk_tpr: 4,
        use_kv_qaks: true,
        use_tpr_bank: true,
        half_tpr: false,
        use_balance: false,
    };
    let mut m_g = MesMoeLM::new(16, 16, 64, 2, &[(spec_nb, 128)], None, 123);
    let g_toks = vec![2usize, 7, 4, 11, 3, 9, 2, 7, 5, 13, 4, 11, 6, 1, 8, 10];
    let g_tgts = vec![7usize, 4, 11, 3, 9, 2, 7, 5, 13, 4, 11, 6, 1, 8, 10, 2];
    m_g.zero_grad();
    let (lg, tg) = m_g.forward_mode(&g_toks, 1, 16, None, true, false);
    let (_loss, dlg) = backend::cross_entropy(&lg, &g_tgts, 16, 16);
    m_g.backward(&g_toks, 1, 16, &dlg, tg.as_ref().unwrap());

    let cos_sim = |a: &[f32], b: &[f32]| -> (f32, f32) {
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let c = dot / (na.sqrt() * nb.sqrt() + 1e-12);
        let ratio = na.sqrt() / (nb.sqrt() + 1e-12);
        (c, ratio)
    };

    // Note: MES-KV stores BF16 bank tensors (`u16`, step ~7.8e-3), so use eps_bf16 = 2.5e-2 for paths touching MES-KV
    // and eps_fp32 = 1e-3 for pure FP32 MES-TPR shard router (`w_tpr_sh`).
    let eps_bf16 = 2.5e-2f32;
    let eps_fp32 = 1.0e-3f32;

    let ana_wf = m_g.blocks[0].r_wfam.as_ref().unwrap().g.to_vec();
    let ana_wks = m_g.blocks[0].r_wkv_sh.as_ref().unwrap().g.to_vec();
    let ana_wts = m_g.blocks[0].r_wtpr_sh.as_ref().unwrap().g.to_vec();

    let mut num_wf = Vec::with_capacity(8);
    let mut wf_v = m_g.blocks[0].r_wfam.as_ref().unwrap().w.to_vec();
    for idx in 0..8 {
        let orig = wf_v[idx];
        wf_v[idx] = orig + eps_bf16;
        m_g.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_v);
        let lp = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wf_v[idx] = orig - eps_bf16;
        m_g.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_v);
        let lm = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wf_v[idx] = orig;
        m_g.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_v);
        num_wf.push((lp - lm) / (2.0 * eps_bf16));
    }

    let mut num_wks = Vec::with_capacity(8);
    let mut wks_v = m_g.blocks[0].r_wkv_sh.as_ref().unwrap().w.to_vec();
    for idx in 0..8 {
        let orig_k = wks_v[idx];
        wks_v[idx] = orig_k + eps_bf16;
        m_g.blocks[0].r_wkv_sh.as_mut().unwrap().w = Buf::from_slice(&wks_v);
        let lpk = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wks_v[idx] = orig_k - eps_bf16;
        m_g.blocks[0].r_wkv_sh.as_mut().unwrap().w = Buf::from_slice(&wks_v);
        let lmk = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wks_v[idx] = orig_k;
        m_g.blocks[0].r_wkv_sh.as_mut().unwrap().w = Buf::from_slice(&wks_v);
        num_wks.push((lpk - lmk) / (2.0 * eps_bf16));
    }

    let mut wts_v = m_g.blocks[0].r_wtpr_sh.as_ref().unwrap().w.to_vec();
    let orig_t = wts_v[0];
    wts_v[0] = orig_t + eps_fp32;
    m_g.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_v);
    let lpt = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
    wts_v[0] = orig_t - eps_fp32;
    m_g.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_v);
    let lmt = backend::cross_entropy(&m_g.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
    wts_v[0] = orig_t;
    m_g.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_v);
    let num_wts0 = (lpt - lmt) / (2.0 * eps_fp32);
    let err_wts = (ana_wts[0] - num_wts0).abs();

    let (cos_wf, rat_wf) = cos_sim(&ana_wf[..8], &num_wf);
    let (cos_wks, rat_wks) = cos_sim(&ana_wks[..8], &num_wks);
    println!(
        "  [Router Grad]    w_fam cos={:.5} (norm_ratio={:.3}) | w_kv_shard cos={:.5} (ratio={:.3}) | w_tpr_shard[0] FP32 err={:.3e}",
        cos_wf, rat_wf, cos_wks, rat_wks, err_wts
    );
    assert!(
        cos_wf > 0.97 && cos_wks > 0.97 && err_wts < 1e-3,
        "Router gradcheck mismatch! wf_ana={:?} wf_num={:?} wks_ana={:?} wks_num={:?}",
        &ana_wf[..8],
        num_wf,
        &ana_wks[..8],
        num_wks
    );

    // 3b. Central-Difference Gradcheck on Fast Pure-DTPR-H 4-Expert Router (`[MESKV x2, Pure DTPR-H x2]`, zero 3D bank)
    let spec_dtprh = MoeLayerSpec::MesMoe {
        chunk_kv: 8,
        cap_kv: 16,
        tau_kv: 0.75,
        cap_tpr: 0,
        topk_tpr: 0,
        use_kv_qaks: true,
        use_tpr_bank: false,
        half_tpr: true,
        use_balance: false,
    };
    let mut m_gd = MesMoeLM::new(16, 16, 64, 2, &[(spec_dtprh, 128)], None, 456);
    m_gd.zero_grad();
    let (lgd, tgd) = m_gd.forward_mode(&g_toks, 1, 16, None, true, false);
    let (_loss_d, dlgd) = backend::cross_entropy(&lgd, &g_tgts, 16, 16);
    m_gd.backward(&g_toks, 1, 16, &dlgd, tgd.as_ref().unwrap());
    let ana_wf_d = m_gd.blocks[0].r_wfam.as_ref().unwrap().g.to_vec();
    let ana_wts_d = m_gd.blocks[0].r_wtpr_sh.as_ref().unwrap().g.to_vec();
    let mut num_wf_d = Vec::with_capacity(8);
    let mut wf_vd = m_gd.blocks[0].r_wfam.as_ref().unwrap().w.to_vec();
    for idx in 0..8 {
        let orig = wf_vd[idx];
        wf_vd[idx] = orig + eps_bf16;
        m_gd.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_vd);
        let lp = backend::cross_entropy(&m_gd.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wf_vd[idx] = orig - eps_bf16;
        m_gd.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_vd);
        let lm = backend::cross_entropy(&m_gd.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        wf_vd[idx] = orig;
        m_gd.blocks[0].r_wfam.as_mut().unwrap().w = Buf::from_slice(&wf_vd);
        num_wf_d.push((lp - lm) / (2.0 * eps_bf16));
    }
    let mut wts_vd = m_gd.blocks[0].r_wtpr_sh.as_ref().unwrap().w.to_vec();
    let orig_td = wts_vd[0];
    wts_vd[0] = orig_td + eps_fp32;
    m_gd.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_vd);
    let lptd = backend::cross_entropy(&m_gd.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
    wts_vd[0] = orig_td - eps_fp32;
    m_gd.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_vd);
    let lmtd = backend::cross_entropy(&m_gd.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
    wts_vd[0] = orig_td;
    m_gd.blocks[0].r_wtpr_sh.as_mut().unwrap().w = Buf::from_slice(&wts_vd);
    let err_wtsd = (ana_wts_d[0] - (lptd - lmtd) / (2.0 * eps_fp32)).abs();
    let (cos_wfd, rat_wfd) = cos_sim(&ana_wf_d[..8], &num_wf_d);
    println!(
        "  [PureDTPR-H Grad] w_fam cos={:.5} (norm_ratio={:.3}) | w_tpr_shard[0] FP32 err={:.3e}",
        cos_wfd, rat_wfd, err_wtsd
    );
    assert!(
        cos_wfd > 0.97 && err_wtsd < 1e-3,
        "PureDTPR-H gradcheck mismatch!"
    );

    // 4. LoopedMesMoeCore Tied-Key W_q_kv[0..8] Gradcheck (Z = 2)
    let mut m_lg = MesMoeLM::new(
        16,
        16,
        64,
        2,
        &[(MoeLayerSpec::Swa { window: 8 }, 128)],
        Some(LoopedMoeConfig {
            z_steps: 2,
            chunk_kv: 8,
            cap_kv: 16,
            tau_kv: 0.75,
        }),
        321,
    );
    m_lg.zero_grad();
    let (llg, tlg) = m_lg.forward_mode(&g_toks, 1, 16, None, true, false);
    let (_ll, dllg) = backend::cross_entropy(&llg, &g_tgts, 16, 16);
    m_lg.backward(&g_toks, 1, 16, &dllg, tlg.as_ref().unwrap());
    let ana_lwq_all = m_lg.looped.as_ref().unwrap().w_q_kv.g.to_vec();
    let mut lwq_v = m_lg.looped.as_ref().unwrap().w_q_kv.w.to_vec();
    let mut num_lwq = Vec::with_capacity(8);
    for idx in 0..8 {
        let orig_lq = lwq_v[idx];
        lwq_v[idx] = orig_lq + eps_bf16;
        m_lg.looped.as_mut().unwrap().w_q_kv.w = Buf::from_slice(&lwq_v);
        let lpl = backend::cross_entropy(&m_lg.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        lwq_v[idx] = orig_lq - eps_bf16;
        m_lg.looped.as_mut().unwrap().w_q_kv.w = Buf::from_slice(&lwq_v);
        let lml = backend::cross_entropy(&m_lg.forward_eval(&g_toks, 1, 16), &g_tgts, 16, 16).0;
        lwq_v[idx] = orig_lq;
        m_lg.looped.as_mut().unwrap().w_q_kv.w = Buf::from_slice(&lwq_v);
        num_lwq.push((lpl - lml) / (2.0 * eps_bf16));
    }
    let (cos_lwq, rat_lwq) = cos_sim(&ana_lwq_all[..8], &num_lwq);
    println!(
        "  [Looped Grad]    Shared-Bank Looped Z=2 Tied w_q_kv[0..8]: cos={:.5}, norm_ratio={:.3}",
        cos_lwq, rat_lwq
    );
    assert!(
        cos_lwq > 0.96,
        "Looped gradcheck mismatch: ana={:?} vs num={:?}",
        &ana_lwq_all[..8],
        num_lwq
    );

    backend::set_tf32(true);
    println!("  => ALL 4-EXPERT MEMORY MoE + LOOPED VERIFICATION CHECKS PASSED.\n");
}

// =============================================================================
// Unified Contender Wrapper (ArenaLM vs DeltaStreamV11 vs MesMoeLM)
// =============================================================================

pub(crate) enum AnyModel {
    Arena(ArenaLM),
    Ds11(DeltaStreamV11Model),
    Moe(MesMoeLM),
}

impl AnyModel {
    pub(crate) fn param_count(&self) -> usize {
        match self {
            Self::Arena(m) => m.param_count(),
            Self::Ds11(m) => m.param_count(),
            Self::Moe(m) => m.param_count(),
        }
    }
    pub(crate) fn forward_eval(&self, toks: &[usize], b: usize, t: usize) -> Buf {
        match self {
            Self::Arena(m) => m.forward_logits_eval(toks, b, t).0,
            Self::Ds11(m) => m.forward_eval(toks, b, t),
            Self::Moe(m) => m.forward_eval(toks, b, t),
        }
    }
    pub(crate) fn train_masked(
        &mut self,
        toks: &[usize],
        tgts: &[Option<usize>],
        b: usize,
        t: usize,
        lr: f32,
        step: usize,
    ) {
        match self {
            Self::Arena(m) => {
                let _ = m.train_step_masked(toks, tgts, b, t, lr, step);
            }
            Self::Ds11(m) => {
                let _ = m.train_step_masked(toks, tgts, b, t, lr, step, None, None);
            }
            Self::Moe(m) => {
                let _ = m.train_step_masked(toks, tgts, b, t, lr, step, None);
            }
        }
    }
    pub(crate) fn eval_masked(
        &self,
        toks: &[usize],
        tgts: &[Option<usize>],
        b: usize,
        t: usize,
    ) -> f32 {
        match self {
            Self::Arena(m) => m.eval_masked(toks, tgts, b, t).0,
            Self::Ds11(m) => m.eval_masked_z(toks, tgts, b, t, None, None),
            Self::Moe(m) => m.eval_masked_z(toks, tgts, b, t, None),
        }
    }
    pub(crate) fn train_lm(
        &mut self,
        in_t: &[usize],
        tg_t: &[usize],
        b: usize,
        t: usize,
        lr: f32,
        step: usize,
    ) {
        match self {
            Self::Arena(m) => {
                m.zero_grad();
                let (logits, xp, xf, tapes, _) = m.forward_logits(in_t, b, t);
                let (_l, dl) = backend::cross_entropy(&logits, tg_t, b * t, 256);
                m.backward(in_t, b, t, &dl, &xp, &xf, &tapes);
                m.step(lr, 0.01, step);
            }
            Self::Ds11(m) => {
                m.zero_grad();
                let (logits, tp) = m.forward_mode(in_t, b, t, None, None, true);
                let (_l, dl) = backend::cross_entropy(&logits, tg_t, b * t, 256);
                m.backward(in_t, b, t, &dl, tp.as_ref().unwrap());
                m.step(lr, 0.01, step);
            }
            Self::Moe(m) => {
                m.zero_grad();
                let (logits, tp) = m.forward_mode(in_t, b, t, None, true, true);
                let (_l, dl) = backend::cross_entropy(&logits, tg_t, b * t, 256);
                m.backward(in_t, b, t, &dl, tp.as_ref().unwrap());
                m.step(lr, 0.01, step);
            }
        }
    }
}

// =============================================================================
// Suite 2: MQAR Showdown (2-Token Induction + Hard-MQAR + Expert Routing Stats)
// =============================================================================

pub(crate) fn gen_2tok_mqar(
    rng: &mut Rng,
    batch: usize,
    seq_len: usize,
    n_kv: usize,
    n_q: usize,
) -> (Vec<usize>, Vec<Option<usize>>) {
    let mut toks = vec![128usize; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            toks[base + t] = 128 + ((rng.next_u64() as usize) % 34);
        }
        let mut keys: Vec<usize> = (0..64).collect();
        for i in 0..n_kv {
            let j = i + (rng.next_u64() as usize % (64 - i));
            keys.swap(i, j);
        }
        let mut vals = Vec::with_capacity(n_kv);
        for i in 0..n_kv {
            let v = (rng.next_u64() as usize) % 64;
            vals.push(v);
            toks[base + 2 * i] = keys[i];
            toks[base + 2 * i + 1] = 64 + v;
        }
        let mut q_ord: Vec<usize> = (0..n_kv).collect();
        for i in 0..n_q {
            let j = i + (rng.next_u64() as usize % (n_kv - i));
            q_ord.swap(i, j);
        }
        let q_region = seq_len - 2 * n_kv;
        for j in 0..n_q {
            let pos = 2 * n_kv + (j * q_region) / n_q.max(1);
            let idx = q_ord[j];
            toks[base + pos] = keys[idx];
            tgts[base + pos] = Some(vals[idx]);
        }
    }
    (toks, tgts)
}

pub fn run_mqar_showdown(steps_2tok: usize, steps_hard: usize, seed: u64) {
    let (dim, n_heads, l4, l6) = (128usize, 4usize, 4usize, 6usize);
    let mes_tpr = LayerKind::MesTpr {
        topk: 4,
        tau: -20.0,
        cap: 64,
        attn_mode: 64 | 32 | 2,
        merge_tau: -20.0,
    };
    let mes_kv32 = LayerKind::MesKv {
        chunk: 32,
        cap: 64,
        tau: 0.75,
    };
    let mes_kv64 = LayerKind::MesKv {
        chunk: 64,
        cap: 64,
        tau: 0.85,
    };
    let fd_mes = iso_ffn_d(mes_tpr, dim, n_heads, 4);
    let fd_mkv32 = iso_ffn_d(mes_kv32, dim, n_heads, 4);
    let fd_mkv64 = iso_ffn_d(mes_kv64, dim, n_heads, 4);

    println!("==================================================================================================================");
    println!(
        "  4-EXPERT MEMORY MoE SHOWDOWN A: ZOOLOGY 2-TOKEN INDUCTION MQAR (d=128, H=4, L=4, {} steps)",
        steps_2tok
    );
    println!("==================================================================================================================");
    println!(
        "{:<30} | {:>6} | {:>6} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Architecture", "Params", "Time", "KV=8", "KV=16(ID)", "KV=32(2x)", "KV=48*(3x)"
    );
    println!("{}", "-".repeat(94));

    type B2 = Box<dyn Fn() -> (AnyModel, u8)>;
    let list_a: Vec<(&str, B2)> = vec![
        (
            "DeltaStream v1.1 (3-Tier)",
            Box::new(move || {
                (
                    AnyModel::Ds11(DeltaStreamV11Model::new(
                        162,
                        64,
                        dim,
                        n_heads,
                        &make_ds11_3tier_schedule(l4, dim, n_heads, 1),
                        false,
                        None,
                        seed,
                    )),
                    0,
                )
            }),
        ),
        (
            "Single MES-KV (c=64)",
            Box::new(move || {
                let c: Vec<_> = (0..l4).map(|_| (mes_kv32, true, fd_mkv32)).collect();
                (
                    AnyModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)),
                    1,
                )
            }),
        ),
        (
            "Single MES-TPR (c=64)",
            Box::new(move || {
                let c: Vec<_> = (0..l4).map(|_| (mes_tpr, false, fd_mes)).collect();
                (
                    AnyModel::Arena(ArenaLM::new(162, 64, dim, n_heads, &c, seed)),
                    2,
                )
            }),
        ),
        (
            "4-Exp [MESKV + MESTPR] (c=64)",
            Box::new(move || {
                (
                    AnyModel::Moe(MesMoeLM::new(
                        162,
                        64,
                        dim,
                        n_heads,
                        &make_mes_moe_full(l4, dim, n_heads, 32, 64, 0.75, 64),
                        None,
                        seed,
                    )),
                    3,
                )
            }),
        ),
        (
            "4-Exp [MESKV + PureDTPR] (noB)",
            Box::new(move || {
                (
                    AnyModel::Moe(MesMoeLM::new(
                        162,
                        64,
                        dim,
                        n_heads,
                        &make_mes_moe_full_ex(
                            l4, dim, n_heads, 32, 64, 0.75, 0, 0, false, false, false,
                        ),
                        None,
                        seed,
                    )),
                    3,
                )
            }),
        ),
        (
            "4-Exp [MESKV + PureDTPR-H]",
            Box::new(move || {
                (
                    AnyModel::Moe(MesMoeLM::new(
                        162,
                        64,
                        dim,
                        n_heads,
                        &make_mes_moe_full_ex(
                            l4, dim, n_heads, 32, 64, 0.75, 0, 0, false, false, true,
                        ),
                        None,
                        seed,
                    )),
                    3,
                )
            }),
        ),
        (
            "4-Exp [MESKV+QAKS + DTPR-H]",
            Box::new(move || {
                (
                    AnyModel::Moe(MesMoeLM::new(
                        162,
                        64,
                        dim,
                        n_heads,
                        &make_mes_moe_full_ex(
                            l4, dim, n_heads, 32, 64, 0.75, 0, 0, true, false, true,
                        ),
                        None,
                        seed,
                    )),
                    3,
                )
            }),
        ),
    ];

    for (label, build) in list_a {
        backend::clear_pool();
        let (mut m, ek) = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20262511 ^ seed);
        let warmup = (steps_2tok / 10).clamp(20, 80);
        let t0 = Instant::now();
        for step in 1..=steps_2tok {
            let (toks, tgts) = gen_2tok_mqar(&mut rng, 32, 96, 16, 16);
            let lr = if step <= warmup {
                2.5e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps_2tok - warmup).max(1) as f32;
                2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_masked(&toks, &tgts, 32, 96, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let ev = |mdl: &AnyModel, nkv: usize, sl: usize| -> f32 {
            let mut erng = Rng::new(91000 + nkv as u64);
            let mut sum = 0.0f32;
            for _ in 0..4 {
                let (et, eg) = gen_2tok_mqar(&mut erng, 32, sl, nkv, nkv.min(16));
                sum += mdl.eval_masked(&et, &eg, 32, sl);
            }
            sum * 25.0
        };
        println!(
            "{:<30} | {:>5.2}M | {:>5.1}s | {:>8.2}% | {:>8.2}% | {:>8.2}% | {:>8.2}%",
            label,
            pm,
            secs,
            ev(&m, 8, 96),
            ev(&m, 16, 96),
            ev(&m, 32, 160),
            ev(&m, 48, 224)
        );
        if let AnyModel::Moe(ref mm) = m {
            let g = mm.avg_expert_gates();
            println!(
                "    [Router Gates] MESKV#0={:4.1}% | MESKV#1={:4.1}% | MESTPR#0={:4.1}% | MESTPR#1={:4.1}%",
                g[0] * 100.0, g[1] * 100.0, g[2] * 100.0, g[3] * 100.0
            );
        }
        if ek > 0 {
            match m {
                AnyModel::Arena(ref mut am) if ek == 1 => am.set_mes_kv_knobs(256, 0.75),
                AnyModel::Arena(ref mut am) => am.set_mes_tpr_knobs(-20.0, 256),
                AnyModel::Moe(ref mut mm) => mm.set_elastic_caps(256, 256),
                _ => {}
            }
            println!(
                "{:<30} | {:>5.2}M | {:>5}  | {:>8.2}% | {:>8.2}% | {:>8.2}% | {:>8.2}%",
                "  -> Post-Hoc Elastic c=256",
                pm,
                "0.0s",
                ev(&m, 8, 96),
                ev(&m, 16, 96),
                ev(&m, 32, 160),
                ev(&m, 48, 224)
            );
        }
        drop(m);
        backend::clear_pool();
    }

    println!("\n==================================================================================================================");
    println!(
        "  4-EXPERT MEMORY MoE SHOWDOWN B: GALOIS HARD-MQAR ATOMIC RECALL (d=128, H=4, L=6, train 512/64, {} steps)",
        steps_hard
    );
    println!("==================================================================================================================");
    println!(
        "{:<30} | {:>6} | {:>6} | {:>11} | {:>11} | {:>11}",
        "Architecture", "Params", "Time", "ID 512/64", "OOD 2K/128", "OOD 4K/192"
    );
    println!("{}", "-".repeat(88));

    let list_b: Vec<(&str, B2)> = vec![
        (
            "DeltaStream v1.1 (3-Tier)",
            Box::new(move || {
                (
                    AnyModel::Ds11(DeltaStreamV11Model::new(
                        2320,
                        8,
                        dim,
                        n_heads,
                        &make_ds11_3tier_schedule(l6, dim, n_heads, 2),
                        false,
                        None,
                        seed,
                    )),
                    0,
                )
            }),
        ),
        (
            "Single MES-KV (NoPE, c=64)",
            Box::new(move || {
                let c: Vec<_> = (0..l6).map(|_| (mes_kv64, false, fd_mkv64)).collect();
                (
                    AnyModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)),
                    1,
                )
            }),
        ),
        (
            "Single MES-TPR (Dyn, c=64)",
            Box::new(move || {
                let c: Vec<_> = (0..l6).map(|_| (mes_tpr, false, fd_mes)).collect();
                (
                    AnyModel::Arena(ArenaLM::new(2320, 8, dim, n_heads, &c, seed)),
                    2,
                )
            }),
        ),
        (
            "4-Exp [MESKV + MESTPR] (Full)",
            Box::new(move || {
                (
                    AnyModel::Moe(MesMoeLM::new(
                        2320,
                        8,
                        dim,
                        n_heads,
                        &make_mes_moe_full(l6, dim, n_heads, 64, 64, 0.85, 64),
                        None,
                        seed,
                    )),
                    3,
                )
            }),
        ),
        (
            "4-Exp [MESKV + PureDTPR-H] F",
            Box::new(move || {
                (
                    AnyModel::Moe(MesMoeLM::new(
                        2320,
                        8,
                        dim,
                        n_heads,
                        &make_mes_moe_full_ex(
                            l6, dim, n_heads, 64, 64, 0.85, 0, 0, false, false, true,
                        ),
                        None,
                        seed,
                    )),
                    3,
                )
            }),
        ),
        (
            "4-Exp [MESKV+QAKS + DTPR-H] F",
            Box::new(move || {
                (
                    AnyModel::Moe(MesMoeLM::new(
                        2320,
                        8,
                        dim,
                        n_heads,
                        &make_mes_moe_full_ex(
                            l6, dim, n_heads, 64, 64, 0.85, 0, 0, true, false, true,
                        ),
                        None,
                        seed,
                    )),
                    3,
                )
            }),
        ),
        (
            "SWA256+[MESKV + MESTPR] L0,L3",
            Box::new(move || {
                (
                    AnyModel::Moe(MesMoeLM::new(
                        2320,
                        8,
                        dim,
                        n_heads,
                        &make_swa_mes_moe_hybrid(l6, dim, n_heads, 256, 64, 64, 0.85, 64, true),
                        None,
                        seed,
                    )),
                    3,
                )
            }),
        ),
        (
            "SWA256+[MESKV + DTPR-H] L0,L3",
            Box::new(move || {
                (
                    AnyModel::Moe(MesMoeLM::new(
                        2320,
                        8,
                        dim,
                        n_heads,
                        &make_swa_mes_moe_hybrid_ex(
                            l6, dim, n_heads, 256, 64, 64, 0.85, 0, 0, false, false, true, true,
                        ),
                        None,
                        seed,
                    )),
                    3,
                )
            }),
        ),
        (
            "SWA256+[KV+QAKS+DTPR-H] L0,L3",
            Box::new(move || {
                (
                    AnyModel::Moe(MesMoeLM::new(
                        2320,
                        8,
                        dim,
                        n_heads,
                        &make_swa_mes_moe_hybrid_ex(
                            l6, dim, n_heads, 256, 64, 64, 0.85, 0, 0, true, false, true, true,
                        ),
                        None,
                        seed,
                    )),
                    3,
                )
            }),
        ),
    ];

    for (label, build) in list_b {
        backend::clear_pool();
        let (mut m, ek) = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20261211 ^ seed);
        let warmup = (steps_hard / 20).clamp(20, 60);
        let t0 = Instant::now();
        for step in 1..=steps_hard {
            let (toks, tgts) = gen_hard_mqar_batch(&mut rng, 16, 512, 64, 32, true);
            let lr = if step <= warmup {
                2.0e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (steps_hard - warmup).max(1) as f32;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_masked(&toks, &tgts, 16, 512, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let ev = |mdl: &AnyModel, elen: usize, nkv: usize, eb: usize, nb: usize, sc: bool| -> f32 {
            backend::clear_pool();
            let mut erng = Rng::new(77700 + elen as u64 + nkv as u64);
            let mut sum = 0.0f32;
            for _ in 0..nb {
                let (et, eg) = gen_hard_mqar_batch(&mut erng, eb, elen, nkv, 32, sc);
                sum += mdl.eval_masked(&et, &eg, eb, elen);
            }
            (sum / nb as f32) * 100.0
        };
        println!(
            "{:<30} | {:>5.2}M | {:>5.1}s | {:>10.2}% | {:>10.2}% | {:>10.2}%",
            label,
            pm,
            secs,
            ev(&m, 512, 64, 16, 2, true),
            ev(&m, 2048, 128, 4, 4, false),
            ev(&m, 4096, 192, 2, 4, false)
        );
        if let AnyModel::Moe(ref mm) = m {
            let g = mm.avg_expert_gates();
            println!(
                "    [Router Gates] MESKV#0={:4.1}% | MESKV#1={:4.1}% | MESTPR#0={:4.1}% | MESTPR#1={:4.1}%",
                g[0] * 100.0, g[1] * 100.0, g[2] * 100.0, g[3] * 100.0
            );
        }
        if ek > 0 {
            match m {
                AnyModel::Arena(ref mut am) if ek == 1 => am.set_mes_kv_knobs(256, 0.85),
                AnyModel::Arena(ref mut am) => am.set_mes_tpr_knobs(-20.0, 256),
                AnyModel::Moe(ref mut mm) => mm.set_elastic_caps(256, 256),
                _ => {}
            }
            println!(
                "{:<30} | {:>5.2}M | {:>5}  | {:>10.2}% | {:>10.2}% | {:>10.2}%",
                "  -> Post-Hoc Elastic c=256",
                pm,
                "0.0s",
                ev(&m, 512, 64, 16, 2, true),
                ev(&m, 2048, 128, 4, 4, false),
                ev(&m, 4096, 192, 2, 4, false)
            );
        }
        drop(m);
        backend::clear_pool();
    }
    println!();
}

// =============================================================================
// Suite 3: S_3 Non-Abelian Group Tracking & Z-Axis 8-Cycle Looped Extrapolation
// =============================================================================

pub(crate) fn gen_cycle_batch(
    rng: &mut Rng,
    batch: usize,
    n_nodes: usize,
    z_hops: usize,
) -> (Vec<usize>, Vec<Option<usize>>, usize) {
    let delim = n_nodes;
    let seq_len = 3 * n_nodes + 1;
    let mut toks = vec![delim; batch * seq_len];
    let mut tgts = vec![None; batch * seq_len];
    for b in 0..batch {
        let base = b * seq_len;
        let mut cycle: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            cycle.swap(i, j);
        }
        let mut next_of = vec![0usize; n_nodes];
        for i in 0..n_nodes {
            next_of[cycle[i]] = cycle[(i + 1) % n_nodes];
        }
        let mut ord: Vec<usize> = (0..n_nodes).collect();
        for i in 0..n_nodes {
            let j = i + (rng.next_u64() as usize % (n_nodes - i));
            ord.swap(i, j);
        }
        for (slot, &u) in ord.iter().enumerate() {
            toks[base + 3 * slot] = u;
            toks[base + 3 * slot + 1] = next_of[u];
            toks[base + 3 * slot + 2] = delim;
        }
        let x0 = (rng.next_u64() as usize) % n_nodes;
        toks[base + 3 * n_nodes] = x0;
        let mut cur = x0;
        for _ in 0..z_hops {
            cur = next_of[cur];
        }
        tgts[base + 3 * n_nodes] = Some(cur);
    }
    (toks, tgts, seq_len)
}

pub fn run_s3_and_zloop_showdown(s3_steps: usize, z_steps_train: usize, seed: u64) {
    let (dim, n_heads, n_layers) = (128usize, 4usize, 3usize);
    let mes_kv = LayerKind::MesKv {
        chunk: 32,
        cap: 64,
        tau: 0.75,
    };
    let mes_tpr = LayerKind::MesTpr {
        topk: 4,
        tau: -20.0,
        cap: 64,
        attn_mode: 64 | 32 | 2,
        merge_tau: -20.0,
    };
    let fd_mkv = iso_ffn_d(mes_kv, dim, n_heads, 4);
    let fd_mtpr = iso_ffn_d(mes_tpr, dim, n_heads, 4);

    println!("==================================================================================================================");
    println!(
        "  S_3 NON-ABELIAN GROUP STATE TRACKING ({} steps, d=128, L=3, train L=32 -> OOD L=128, 256 | Chance = 16.67%)",
        s3_steps
    );
    println!("==================================================================================================================");
    println!(
        "{:<30} | {:>6} | {:>6} | {:>10} | {:>11} | {:>11}",
        "Architecture", "Params", "Time", "ID L=32", "OOD L=128", "OOD L=256"
    );
    println!("{}", "-".repeat(88));

    type BS3 = Box<dyn Fn() -> AnyModel>;
    let s3_list: Vec<(&str, BS3)> = vec![
        (
            "Single MES-KV (Full, c=64)",
            Box::new(move || {
                let c: Vec<_> = (0..n_layers).map(|_| (mes_kv, true, fd_mkv)).collect();
                AnyModel::Arena(ArenaLM::new(6, 6, dim, n_heads, &c, seed))
            }),
        ),
        (
            "Single MES-TPR (Full, c=64)",
            Box::new(move || {
                let c: Vec<_> = (0..n_layers).map(|_| (mes_tpr, false, fd_mtpr)).collect();
                AnyModel::Arena(ArenaLM::new(6, 6, dim, n_heads, &c, seed))
            }),
        ),
        (
            "DeltaStream v1.1 (3-Tier)",
            Box::new(move || {
                AnyModel::Ds11(DeltaStreamV11Model::new(
                    6,
                    6,
                    dim,
                    n_heads,
                    &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1),
                    false,
                    None,
                    seed,
                ))
            }),
        ),
        (
            "4-Exp [MESKV + MESTPR] (3D-B)",
            Box::new(move || {
                AnyModel::Moe(MesMoeLM::new(
                    6,
                    6,
                    dim,
                    n_heads,
                    &make_mes_moe_full(n_layers, dim, n_heads, 32, 64, 0.75, 64),
                    None,
                    seed,
                ))
            }),
        ),
        (
            "4-Exp [MESKV + PureDTPR] (noB)",
            Box::new(move || {
                AnyModel::Moe(MesMoeLM::new(
                    6,
                    6,
                    dim,
                    n_heads,
                    &make_mes_moe_full_ex(
                        n_layers, dim, n_heads, 32, 64, 0.75, 0, 0, false, false, false,
                    ),
                    None,
                    seed,
                ))
            }),
        ),
        (
            "4-Exp [MESKV + PureDTPR-H]",
            Box::new(move || {
                AnyModel::Moe(MesMoeLM::new(
                    6,
                    6,
                    dim,
                    n_heads,
                    &make_mes_moe_full_ex(
                        n_layers, dim, n_heads, 32, 64, 0.75, 0, 0, false, false, true,
                    ),
                    None,
                    seed,
                ))
            }),
        ),
        (
            "4-Exp [MESKV+QAKS + DTPR-H]",
            Box::new(move || {
                AnyModel::Moe(MesMoeLM::new(
                    6,
                    6,
                    dim,
                    n_heads,
                    &make_mes_moe_full_ex(
                        n_layers, dim, n_heads, 32, 64, 0.75, 0, 0, true, false, true,
                    ),
                    None,
                    seed,
                ))
            }),
        ),
    ];

    for (label, build) in s3_list {
        backend::clear_pool();
        let mut m = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(20002 ^ seed);
        let t0 = Instant::now();
        for step in 1..=s3_steps {
            let (toks, tgts, sl) = gen_s3_batch(&mut rng, 32, 32);
            let lr = 3.0e-3
                * (0.5 * (1.0 + (std::f32::consts::PI * step as f32 / s3_steps as f32).cos()))
                    .max(0.1);
            m.train_masked(&toks, &tgts, 32, sl, lr, step);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let mut erng = Rng::new(90002);
        let (t32, g32, _) = gen_s3_batch(&mut erng, 128, 32);
        let (t128, g128, _) = gen_s3_batch(&mut erng, 128, 128);
        let (t256, g256, _) = gen_s3_batch(&mut erng, 64, 256);
        println!(
            "{:<30} | {:>5.2}M | {:>5.1}s | {:>9.2}% | {:>10.2}% | {:>10.2}%",
            label,
            pm,
            secs,
            m.eval_masked(&t32, &g32, 128, 32) * 100.0,
            m.eval_masked(&t128, &g128, 128, 128) * 100.0,
            m.eval_masked(&t256, &g256, 64, 256) * 100.0,
        );
        if let AnyModel::Moe(ref mm) = m {
            let g = mm.avg_expert_gates();
            println!(
                "    [Router Gates] MESKV#0={:4.1}% | MESKV#1={:4.1}% | MESTPR#0={:4.1}% | MESTPR#1={:4.1}%",
                g[0] * 100.0, g[1] * 100.0, g[2] * 100.0, g[3] * 100.0
            );
        }
        drop(m);
        backend::clear_pool();
    }

    // Z-Axis: Non-Looped 4L MesMoe vs Tied-Key Shared-Bank Looped MesMoe (Train Z=1..4 -> Zero-Shot Z=5..8)
    println!("\n==================================================================================================================");
    println!(
        "  Z-AXIS 8-CYCLE MULTI-HOP EXTRAPOLATION: NON-LOOPED vs. TIED-KEY SHARED-BANK LOOPED MesMoe ({} steps)",
        z_steps_train
    );
    println!("==================================================================================================================");
    println!(
        "{:<34} | {:>6} | {:>6} | {:>8} | {:>8} | {:>8} | {:>8}",
        "Architecture", "Params", "Time", "Z=4(ID)", "Z=5(OOD)", "Z=7(OOD)", "Z=8(Wrap)"
    );
    println!("{}", "-".repeat(94));

    // 1. Non-Looped Fixed-4L 4-Expert MesMoe
    {
        backend::clear_pool();
        let mut m = MesMoeLM::new(
            10,
            8,
            dim,
            n_heads,
            &make_mes_moe_full(4, dim, n_heads, 32, 32, 0.75, 32),
            None,
            seed,
        );
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(50505 ^ seed);
        let warmup = (z_steps_train / 10).clamp(20, 60);
        let t0 = Instant::now();
        for step in 1..=z_steps_train {
            let max_z = if step <= z_steps_train / 3 { 2 } else { 4 };
            let z_cur = 1 + (step % max_z);
            let (toks, tgts, sl) = gen_cycle_batch(&mut rng, 32, 8, z_cur);
            let lr = if step <= warmup {
                2.0e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (z_steps_train - warmup).max(1) as f32;
                2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step, None);
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let ev_z = |zh: usize| -> f32 {
            let mut erng = Rng::new(88000 + zh as u64);
            let mut sum = 0.0f32;
            for _ in 0..8 {
                let (et, eg, sl) = gen_cycle_batch(&mut erng, 128, 8, zh);
                sum += m.eval_masked_z(&et, &eg, 128, sl, None);
            }
            (sum / 8.0) * 100.0
        };
        println!(
            "{:<34} | {:>5.2}M | {:>5.1}s | {:>7.2}% | {:>7.2}% | {:>7.2}% | {:>7.2}%",
            "Fixed-4L MesMoe (Non-Looped)",
            pm,
            secs,
            ev_z(4),
            ev_z(5),
            ev_z(7),
            ev_z(8)
        );
        drop(m);
        backend::clear_pool();
    }

    // 2. Pure Tied-Key Shared-Bank Looped 4-Expert MesMoe (Train Z=1..4 -> Zero-Shot Z=5..8)
    {
        backend::clear_pool();
        let lp_cfg = LoopedMoeConfig {
            z_steps: 4,
            chunk_kv: 16,
            cap_kv: 32,
            tau_kv: 0.75,
        };
        let mut m = MesMoeLM::new(10, 8, dim, n_heads, &[], Some(lp_cfg), seed);
        let pm = m.param_count() as f64 / 1e6;
        let mut rng = Rng::new(50505 ^ seed);
        let warmup = (z_steps_train / 10).clamp(20, 60);
        let t0 = Instant::now();
        for step in 1..=z_steps_train {
            let max_z = if step <= z_steps_train / 3 { 2 } else { 4 };
            let z_cur = 1 + (step % max_z);
            let (toks, tgts, sl) = gen_cycle_batch(&mut rng, 32, 8, z_cur);
            let lr = if step <= warmup {
                2.5e-3 * (step as f32 / warmup as f32)
            } else {
                let p = (step - warmup) as f32 / (z_steps_train - warmup).max(1) as f32;
                2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            m.train_step_masked(&toks, &tgts, 32, sl, lr, step, Some(z_cur));
        }
        backend::sync();
        let secs = t0.elapsed().as_secs_f64();
        let ev_z = |zh: usize| -> f32 {
            let mut erng = Rng::new(88000 + zh as u64);
            let mut sum = 0.0f32;
            for _ in 0..8 {
                let (et, eg, sl) = gen_cycle_batch(&mut erng, 128, 8, zh);
                sum += m.eval_masked_z(&et, &eg, 128, sl, Some(zh));
            }
            (sum / 8.0) * 100.0
        };
        println!(
            "{:<34} | {:>5.2}M | {:>5.1}s | {:>7.2}% | {:>7.2}% | {:>7.2}% | {:>7.2}%",
            "Tied-Key Shared-Bank Looped MesMoe",
            pm,
            secs,
            ev_z(4),
            ev_z(5),
            ev_z(7),
            ev_z(8)
        );
        drop(m);
        backend::clear_pool();
    }
    println!();
}
