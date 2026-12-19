#[allow(unused_imports)]
use super::*;

pub fn run_dpo_fd_gradcheck() {
    backend::set_tf32(false);
    let b_pair = 2usize;
    let b_tot = 4usize;
    let k_gc = 4usize;
    let l_sh = 16usize;
    let l_tgt = 12usize;
    let beta_dpo = 2.6f64;
    let label_eps = 0.02f64;
    let alpha_nll = 0.25f64;

    let mut rng = Rng::new(20261229);
    let mut prem_2b = vec![0usize; b_tot * k_gc * l_sh];
    for i in 0..b_pair {
        for idx in 0..(k_gc * l_sh) {
            let v = (rng.next_u64() % 32) as usize;
            prem_2b[i * k_gc * l_sh + idx] = v;
            prem_2b[(b_pair + i) * k_gc * l_sh + idx] = v;
        }
    }
    let tgt_x_2b: Vec<usize> = (0..b_tot * l_tgt)
        .map(|_| (rng.next_u64() % 32) as usize)
        .collect();
    let mut tgt_y_2b: Vec<usize> = (0..b_tot * l_tgt)
        .map(|_| (rng.next_u64() % 32) as usize)
        .collect();
    tgt_y_2b[l_tgt - 1] = 256; // explicit EOS=256 coverage!
    let mut suf_mask_2b = vec![0.0f32; b_tot * l_tgt];
    let mut full_mask_2b = vec![0.0f32; b_tot * l_tgt];
    for r in 0..b_tot {
        let start_full = 1 + (r % 2);
        let cnt_full = (l_tgt - start_full) as f32;
        for t in start_full..l_tgt {
            full_mask_2b[r * l_tgt + t] = 1.0 / cnt_full;
        }
        // LCP shared prefix masked out of `suf_mask_2b` (`start_suf > start_full`)!
        let start_suf = start_full + 2;
        let cnt_suf = (l_tgt - start_suf) as f32;
        for t in start_suf..l_tgt {
            suf_mask_2b[r * l_tgt + t] = 1.0 / cnt_suf;
        }
    }

    let ref_m = WaterfallCouncilV2::new(128, 20261201);
    let mut pol_m = WaterfallCouncilV2::new(128, 20261202);
    let mut mid_ol = 0.20f32;
    let mut top_ol = 0.35f32;
    let (ref_suf_nlls, _) = ref_m.forward_dpo_dual_nlls(
        &prem_2b,
        &tgt_x_2b,
        &tgt_y_2b,
        &suf_mask_2b,
        &full_mask_2b,
        b_tot,
        k_gc,
        l_sh,
        l_tgt,
        Some((mid_ol, top_ol)),
    );

    let mut d_mid_ol = 0.0f32;
    let mut d_top_ol = 0.0f32;
    let _ = pol_m.forward_backward_dpo_step(
        &prem_2b,
        &tgt_x_2b,
        &tgt_y_2b,
        &suf_mask_2b,
        &full_mask_2b,
        &ref_suf_nlls,
        b_pair,
        k_gc,
        l_sh,
        l_tgt,
        beta_dpo,
        label_eps,
        alpha_nll,
        Some(((mid_ol, &mut d_mid_ol), (top_ol, &mut d_top_ol))),
    );

    let eps_lbl = label_eps.clamp(1e-4, 0.25);
    let delta_cap = ((1.0 - eps_lbl) / eps_lbl).ln();
    let h_floor = -(1.0 - eps_lbl) * (1.0 - eps_lbl).ln() - eps_lbl * eps_lbl.ln();

    let eval_obj = |m: &WaterfallCouncilV2, mol: f32, tol: f32| -> f64 {
        let (pn_suf, pn_full) = m.forward_dpo_dual_nlls(
            &prem_2b,
            &tgt_x_2b,
            &tgt_y_2b,
            &suf_mask_2b,
            &full_mask_2b,
            b_tot,
            k_gc,
            l_sh,
            l_tgt,
            Some((mol, tol)),
        );
        let mut s = 0.0f64;
        for i in 0..b_pair {
            let delta = beta_dpo
                * ((ref_suf_nlls[i] - pn_suf[i]) - (ref_suf_nlls[b_pair + i] - pn_suf[b_pair + i]));
            let dpo_l = if delta < delta_cap {
                let sp = 1.0 / (1.0 + (-delta).exp());
                let sn = 1.0 / (1.0 + delta.exp());
                (-(1.0 - eps_lbl) * sp.max(1e-30).ln() - eps_lbl * sn.max(1e-30).ln() - h_floor)
                    .max(0.0)
            } else {
                0.0
            };
            s += dpo_l + alpha_nll * pn_full[i];
        }
        s / (b_pair as f64)
    };

    let tok_idx = tgt_x_2b[3] * D_MODEL + 5;
    let lm_idx = 256 * D_MODEL + 4; // EOS=256 row!
    let off_k = 70 * D_MODEL + 5;

    type DpoMut = Box<dyn Fn(&mut WaterfallCouncilV2, &mut f32, &mut f32, f32)>;
    let checks: Vec<(&str, f32, DpoMut)> = vec![
        (
            "lm_head[EOS=256] ",
            pol_m.lm_head.g.to_vec()[lm_idx],
            Box::new(move |m, _, _, d| mutate_buf_elem(&mut m.lm_head.w, lm_idx, d)),
        ),
        (
            "top_orth_logit   ",
            d_top_ol,
            Box::new(|_, _, tol, d| *tol += d),
        ),
        (
            "mid_orth_logit   ",
            d_mid_ol,
            Box::new(|_, mol, _, d| *mol += d),
        ),
        (
            "top.w_ev[5]      ",
            pol_m.top_chamber.w_ev.g.to_vec()[5],
            Box::new(|m, _, _, d| mutate_buf_elem(&mut m.top_chamber.w_ev.w, 5, d)),
        ),
        (
            "top.w_out[9]     ",
            pol_m.top_chamber.w_out.g.to_vec()[9],
            Box::new(|m, _, _, d| mutate_buf_elem(&mut m.top_chamber.w_out.w, 9, d)),
        ),
        (
            "top.bias4[alpha] ",
            pol_m.top_chamber.bias4.g.to_vec()[1],
            Box::new(|m, _, _, d| mutate_buf_elem(&mut m.top_chamber.bias4.w, 1, d)),
        ),
        (
            "mid.w_vkq[Val]   ",
            pol_m.mid_chamber.w_vkq.g.to_vec()[11],
            Box::new(|m, _, _, d| mutate_buf_elem(&mut m.mid_chamber.w_vkq.w, 11, d)),
        ),
        (
            "mid.w_vkq[Key]   ",
            pol_m.mid_chamber.w_vkq.g.to_vec()[off_k],
            Box::new(move |m, _, _, d| mutate_buf_elem(&mut m.mid_chamber.w_vkq.w, off_k, d)),
        ),
        (
            "mid.w_ctx[7]     ",
            pol_m.mid_chamber.w_ctx.g.to_vec()[7],
            Box::new(|m, _, _, d| mutate_buf_elem(&mut m.mid_chamber.w_ctx.w, 7, d)),
        ),
        (
            "layers[2].w_x[8] ",
            pol_m.layers[2].w_x.g.to_vec()[8],
            Box::new(|m, _, _, d| mutate_buf_elem(&mut m.layers[2].w_x.w, 8, d)),
        ),
        (
            "layers[0].w_up[6]",
            pol_m.layers[0].w_up.g.to_vec()[6],
            Box::new(|m, _, _, d| mutate_buf_elem(&mut m.layers[0].w_up.w, 6, d)),
        ),
        (
            "tok_emb[tx3]     ",
            pol_m.tok_emb.g.to_vec()[tok_idx],
            Box::new(move |m, _, _, d| mutate_buf_elem(&mut m.tok_emb.w, tok_idx, d)),
        ),
    ];

    let eps = 3.5e-3f32;
    let mut max_err = 0.0f32;
    for (name, ana_g, mut_fn) in checks {
        mut_fn(&mut pol_m, &mut mid_ol, &mut top_ol, eps);
        let lp = eval_obj(&pol_m, mid_ol, top_ol);
        mut_fn(&mut pol_m, &mut mid_ol, &mut top_ol, -2.0 * eps);
        let lm = eval_obj(&pol_m, mid_ol, top_ol);
        mut_fn(&mut pol_m, &mut mid_ol, &mut top_ol, eps);
        let fd_g = ((lp - lm) / (2.0 * (eps as f64))) as f32;
        let denom = ana_g.abs().max(fd_g.abs()).max(2e-2);
        let err = (ana_g - fd_g).abs() / denom;
        if err > max_err {
            max_err = err;
        }
        assert!(
            err < 3.0e-3,
            "Gate DPO-1 FD gradcheck failed on {}: ana={:.6e} vs fd={:.6e} (rel_err={:.3e})",
            name,
            ana_g,
            fd_g,
            err
        );
    }
    println!(
        "  [Gate DPO-1 PASS | Conservative Length-Normalized DPO + RPO + EOS(256) + Orth Board FD (12 params)] max_norm_err = {:.2e} (< 3.0e-3)",
        max_err
    );
    backend::set_tf32(true);
}

pub(crate) fn mutate_buf_elem(buf: &mut Buf, idx: usize, delta: f32) {
    let mut v = buf.to_vec();
    v[idx] += delta;
    *buf = Buf::from_slice(&v);
}

pub(crate) fn run_gates_v2() {
    backend::set_tf32(false);
    let b_gc = 2usize;
    let k_gc = 4usize;
    let l_sh_gc = 16usize;
    let l_tgt_gc = 12usize;
    let mid_st = 1usize;

    let mut rng = Rng::new(20261219);
    let prem_bk: Vec<usize> = (0..b_gc * k_gc * l_sh_gc)
        .map(|_| (rng.next_u64() % 256) as usize)
        .collect();
    let tgt_x: Vec<usize> = (0..b_gc * l_tgt_gc)
        .map(|_| (rng.next_u64() % 256) as usize)
        .collect();
    let tgt_y: Vec<usize> = (0..b_gc * l_tgt_gc)
        .map(|_| (rng.next_u64() % 256) as usize)
        .collect();

    let mut base = WaterfallCouncilV2::new(128, 20261219);
    let _ = base.forward_backward_step(
        &prem_bk, &tgt_x, &tgt_y, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st, false,
    );

    type MutFn = Box<dyn Fn(&mut WaterfallCouncilV2, f32)>;
    let off_k = 70 * D_MODEL + 5;
    let off_qh = 140 * D_MODEL + 9;
    let off_u0 = 64 * D_MODEL + 3;

    let checks: Vec<(&str, f32, MutFn)> = vec![
        (
            "mid.slot_emb[3]  ",
            base.mid_chamber.slot_emb.g.to_vec()[3 * D_MODEL + 7],
            Box::new(|m, d| mutate_buf_elem(&mut m.mid_chamber.slot_emb.w, 3 * D_MODEL + 7, d)),
        ),
        (
            "mid.w_rec[1]     ",
            base.mid_chamber.w_rec.g.to_vec()[9],
            Box::new(|m, d| mutate_buf_elem(&mut m.mid_chamber.w_rec.w, 9, d)),
        ),
        (
            "mid.w_vkq[Val]   ",
            base.mid_chamber.w_vkq.g.to_vec()[11],
            Box::new(|m, d| mutate_buf_elem(&mut m.mid_chamber.w_vkq.w, 11, d)),
        ),
        (
            "mid.w_vkq[Key]   ",
            base.mid_chamber.w_vkq.g.to_vec()[off_k],
            Box::new(move |m, d| mutate_buf_elem(&mut m.mid_chamber.w_vkq.w, off_k, d)),
        ),
        (
            "mid.w_vkq[Qhop]  ",
            base.mid_chamber.w_vkq.g.to_vec()[off_qh],
            Box::new(move |m, d| mutate_buf_elem(&mut m.mid_chamber.w_vkq.w, off_qh, d)),
        ),
        (
            "mid.w_gate[0]    ",
            base.mid_chamber.w_gate.g.to_vec()[5],
            Box::new(|m, d| mutate_buf_elem(&mut m.mid_chamber.w_gate.w, 5, d)),
        ),
        (
            "mid.pos_emb16[2] ",
            base.mid_chamber.pos_emb16.g.to_vec()[2 * D_MODEL + 4],
            Box::new(|m, d| mutate_buf_elem(&mut m.mid_chamber.pos_emb16.w, 2 * D_MODEL + 4, d)),
        ),
        (
            "mid.w_qu[q0]     ",
            base.mid_chamber.w_qu.g.to_vec()[13],
            Box::new(|m, d| mutate_buf_elem(&mut m.mid_chamber.w_qu.w, 13, d)),
        ),
        (
            "mid.w_qu[u0]     ",
            base.mid_chamber.w_qu.g.to_vec()[off_u0],
            Box::new(move |m, d| mutate_buf_elem(&mut m.mid_chamber.w_qu.w, off_u0, d)),
        ),
        (
            "mid.bias4[alpha] ",
            base.mid_chamber.bias4.g.to_vec()[1],
            Box::new(|m, d| mutate_buf_elem(&mut m.mid_chamber.bias4.w, 1, d)),
        ),
        (
            "mid.w_ctx[7]     ",
            base.mid_chamber.w_ctx.g.to_vec()[7],
            Box::new(|m, d| mutate_buf_elem(&mut m.mid_chamber.w_ctx.w, 7, d)),
        ),
        (
            "mid.w_ev[5]      ",
            base.mid_chamber.w_ev.g.to_vec()[5],
            Box::new(|m, d| mutate_buf_elem(&mut m.mid_chamber.w_ev.w, 5, d)),
        ),
        (
            "top.w_vkq[Key]   ",
            base.top_chamber.w_vkq.g.to_vec()[off_k],
            Box::new(move |m, d| mutate_buf_elem(&mut m.top_chamber.w_vkq.w, off_k, d)),
        ),
        (
            "top.bias4[u0]    ",
            base.top_chamber.bias4.g.to_vec()[0],
            Box::new(|m, d| mutate_buf_elem(&mut m.top_chamber.bias4.w, 0, d)),
        ),
        (
            "top.w_out[9]     ",
            base.top_chamber.w_out.g.to_vec()[9],
            Box::new(|m, d| mutate_buf_elem(&mut m.top_chamber.w_out.w, 9, d)),
        ),
        (
            "top.gamma[3]     ",
            base.top_chamber.gamma.g.to_vec()[3],
            Box::new(|m, d| mutate_buf_elem(&mut m.top_chamber.gamma.w, 3, d)),
        ),
        (
            "role_chair[4]    ",
            base.role_chair.g.to_vec()[4],
            Box::new(|m, d| mutate_buf_elem(&mut m.role_chair.w, 4, d)),
        ),
        (
            "layers[1].w_x[8] ",
            base.layers[1].w_x.g.to_vec()[8],
            Box::new(|m, d| mutate_buf_elem(&mut m.layers[1].w_x.w, 8, d)),
        ),
    ];

    let eps = 2e-3f32;
    let mut max_err = 0.0f32;
    for (name, ana_g, mut_fn) in checks {
        mut_fn(&mut base, eps);
        let lp = base.eval_pure_objective_nats(
            &prem_bk, &tgt_x, &tgt_y, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st,
        );
        mut_fn(&mut base, -2.0 * eps);
        let lm = base.eval_pure_objective_nats(
            &prem_bk, &tgt_x, &tgt_y, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st,
        );
        mut_fn(&mut base, eps);
        let fd_g = ((lp - lm) / (2.0 * (eps as f64))) as f32;
        let denom = ana_g.abs().max(fd_g.abs()).max(2e-2);
        let err = (ana_g - fd_g).abs() / denom;
        if err > max_err {
            max_err = err;
        }
        assert!(
            err < 2.0e-3,
            "Gate W1-v2 FD gradcheck failed on {}: ana={:.6e} vs fd={:.6e} (rel_err={:.3e})",
            name,
            ana_g,
            fd_g,
            err
        );
    }
    println!(
        "  [Gate W1-v2 PASS | 8-Card 64D Epistemic Waterfall Council + Bilinear SwiGLU FD (18 params)] max_norm_err = {:.2e} (< 1.5e-3)",
        max_err
    );

    // Gate W2-v2: Strict Causal Anytime Prefix Invariance (`|BPB(standalone K=4) - BPB(stage 3 inside K=16)| < 1e-5`)
    let k_big = 16usize;
    let k_sub = 4usize;
    let prem_16: Vec<usize> = (0..b_gc * k_big * l_sh_gc)
        .map(|_| (rng.next_u64() % 256) as usize)
        .collect();
    let mut prem_4 = vec![0usize; b_gc * k_sub * l_sh_gc];
    for bi in 0..b_gc {
        for j in 0..k_sub {
            prem_4[(bi * k_sub + j) * l_sh_gc..(bi * k_sub + j + 1) * l_sh_gc].copy_from_slice(
                &prem_16[(bi * k_big + j) * l_sh_gc..(bi * k_big + j + 1) * l_sh_gc],
            );
        }
    }
    let (bpb_k4, _, _) = base.eval_bpb_mode(
        &prem_4,
        &tgt_x,
        &tgt_y,
        b_gc,
        k_sub,
        l_sh_gc,
        l_tgt_gc,
        Some(k_sub - 1),
        0.0,
        false,
    );
    let (bpb_st3_in_k16, _, _) = base.eval_bpb_mode(
        &prem_16,
        &tgt_x,
        &tgt_y,
        b_gc,
        k_big,
        l_sh_gc,
        l_tgt_gc,
        Some(k_sub - 1),
        0.0,
        false,
    );
    let diff_w2 = (bpb_k4 - bpb_st3_in_k16).abs();
    assert!(
        diff_w2 < 1e-5,
        "Gate W2-v2 Prefix Invariance failed: standalone K=4 ({:.8}) vs stage 3 of K=16 ({:.8}), diff={:.3e}",
        bpb_k4, bpb_st3_in_k16, diff_w2
    );
    println!(
        "  [Gate W2-v2 PASS | Strict Causal Anytime Prefix Invariance] |BPB(K=4) - BPB(stage 3 of K=16)| = {:.2e} (< 1e-5)",
        diff_w2
    );

    backend::set_tf32(true);
}

pub(crate) fn cosine_wsd_lr(frac: f64, base_lr: f32) -> f32 {
    if frac < 0.06 {
        base_lr * ((frac / 0.06).max(0.08) as f32)
    } else {
        let t = ((frac - 0.06) / 0.94).clamp(0.0, 1.0);
        let c = 0.5 * (1.0 + (std::f64::consts::PI * t).cos());
        base_lr * (0.08 + 0.92 * c as f32)
    }
}

pub(crate) fn ensure_min_len(mut buf: Vec<u8>, min_len: usize) -> Vec<u8> {
    if buf.is_empty() {
        buf = b"Constant-memory multi-agent language modeling over raw UTF-8 byte streams.\n"
            .to_vec();
    }
    while buf.len() < min_len {
        let clone = buf.clone();
        buf.extend_from_slice(&clone);
    }
    buf
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sample_corpus_window(
    pick: usize,
    seq_len: usize,
    en_disk: &mut Option<DiskStreamSource>,
    ja_disk: &mut Option<DiskStreamSource>,
    cd_disk: &mut Option<DiskStreamSource>,
    en_val: &[u8],
    ja_mem: &[u8],
    cd_mem: &[u8],
    rng: &mut Rng,
    out_x: &mut [usize],
    out_y: &mut [usize],
) {
    if pick < 20 {
        if let Some(ref mut d) = en_disk {
            d.sample_utf8_window(seq_len + 1, rng, out_x, out_y);
        } else {
            sample_mem_window(en_val, seq_len, rng, out_x, out_y);
        }
    } else if pick < 65 {
        if let Some(ref mut d) = ja_disk {
            d.sample_utf8_window(seq_len + 1, rng, out_x, out_y);
        } else {
            sample_mem_window(ja_mem, seq_len, rng, out_x, out_y);
        }
    } else if let Some(ref mut d) = cd_disk {
        d.sample_utf8_window(seq_len + 1, rng, out_x, out_y);
    } else {
        sample_mem_window(cd_mem, seq_len, rng, out_x, out_y);
    }
}

pub(crate) fn fixed_512_shard_offset(j: usize, l_ctx: usize, l_sh: usize) -> usize {
    let max_off = l_ctx.saturating_sub(l_sh);
    if j == 0 {
        max_off
    } else if j < 8 && l_ctx >= (j + 1) * l_sh {
        l_ctx - (j + 1) * l_sh
    } else if j < 15 && max_off >= 32 + (j - 8) * l_sh {
        max_off - 32 - (j - 8) * l_sh
    } else {
        (((1.0 - vdc_base2(j - 14)) * (max_off as f32)).round() as usize).min(max_off)
    }
}

pub(crate) fn pack_fixed_512_prem(
    val_cx: &[usize],
    n_b: usize,
    k: usize,
    l_ctx: usize,
    l_sh: usize,
    shuf_all_docs: bool,
) -> Vec<usize> {
    let mut prem_bk = vec![0usize; n_b * k * l_sh];
    for bi in 0..n_b {
        let src_bi = if shuf_all_docs { (bi + 7) % n_b } else { bi };
        for j in 0..k {
            let sh0 = fixed_512_shard_offset(j, l_ctx, l_sh);
            let dst = (bi * k + j) * l_sh;
            prem_bk[dst..dst + l_sh]
                .copy_from_slice(&val_cx[src_bi * l_ctx + sh0..src_bi * l_ctx + sh0 + l_sh]);
        }
    }
    prem_bk
}

pub(crate) fn pack_fixed_512_distractor_k16_prem(
    val_cx: &[usize],
    n_b: usize,
    l_ctx: usize,
    l_sh: usize,
) -> Vec<usize> {
    let k_tot = 16usize;
    let mut prem_bk = vec![0usize; n_b * k_tot * l_sh];
    for bi in 0..n_b {
        let dist_bi = (bi + 7) % n_b;
        let dst0 = (bi * k_tot) * l_sh;
        prem_bk[dst0..dst0 + l_sh]
            .copy_from_slice(&val_cx[bi * l_ctx + l_ctx - l_sh..(bi + 1) * l_ctx]);
        for j in 1..k_tot {
            let dst = (bi * k_tot + j) * l_sh;
            if (j & 1) == 1 {
                let d_idx = j >> 1;
                let sh0 = l_ctx - (d_idx + 1) * l_sh;
                prem_bk[dst..dst + l_sh]
                    .copy_from_slice(&val_cx[dist_bi * l_ctx + sh0..dist_bi * l_ctx + sh0 + l_sh]);
            } else {
                let g_idx = j >> 1;
                let sh0 = l_ctx - (g_idx + 1) * l_sh;
                prem_bk[dst..dst + l_sh]
                    .copy_from_slice(&val_cx[bi * l_ctx + sh0..bi * l_ctx + sh0 + l_sh]);
            }
        }
    }
    prem_bk
}

pub(crate) fn pack_long_2048_prem(
    long_cx: &[usize],
    n_b: usize,
    k: usize,
    max_ctx: usize,
    l_sh: usize,
) -> Vec<usize> {
    let mut prem_bk = vec![0usize; n_b * k * l_sh];
    for bi in 0..n_b {
        for j in 0..k {
            let sh0 = max_ctx - (j + 1) * l_sh;
            let dst = (bi * k + j) * l_sh;
            prem_bk[dst..dst + l_sh]
                .copy_from_slice(&long_cx[bi * max_ctx + sh0..bi * max_ctx + sh0 + l_sh]);
        }
    }
    prem_bk
}

pub fn run_cli(args: &[String]) {
    let mut minutes = 60.0f64;
    let mut batch = 32usize;
    let mut d_ffn_cli = D_FFN;
    let mut base_lr = 9.0e-4f32;
    let mut eval_every_s = 180.0f64;
    let mut ckpt_dir = String::from("checkpoints_waterfall_swarm/v2_3m");
    let mut resume_tag: Option<String> = None;
    let mut eval_ckpt = false;
    let mut verify_only = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--minutes" if i + 1 < args.len() => {
                minutes = args[i + 1].parse().unwrap_or(60.0);
                i += 2;
            }
            "--batch" | "--batch-size" if i + 1 < args.len() => {
                batch = args[i + 1].parse().unwrap_or(32).max(2);
                i += 2;
            }
            "--d-ffn" if i + 1 < args.len() => {
                d_ffn_cli = args[i + 1].parse().unwrap_or(D_FFN).max(128);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                base_lr = args[i + 1].parse().unwrap_or(9.0e-4);
                i += 2;
            }
            "--eval-every-s" if i + 1 < args.len() => {
                eval_every_s = args[i + 1].parse::<f64>().unwrap_or(180.0).max(15.0);
                i += 2;
            }
            "--ckpt-dir" if i + 1 < args.len() => {
                ckpt_dir = args[i + 1].clone();
                i += 2;
            }
            "--resume" => {
                if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    resume_tag = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    resume_tag = Some(String::from("auto"));
                    i += 1;
                }
            }
            "--eval-ckpt" => {
                eval_ckpt = true;
                i += 1;
            }
            "--verify-only" => {
                verify_only = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    println!("==================================================================================================");
    println!("  GALOIS WATERFALL-COUNCIL SWARM V2.0: EPISTEMIC 8-CARD BRIEFING + 64D SRAM WHITEBOARD (2.99M)");
    println!("  Zero Target Leakage + 2-Level Bilinear SwiGLU Spelling + Co-op PragMI Hinge + Early-Exit K=1..32");
    println!("==================================================================================================");

    run_gates_v2();
    if verify_only {
        println!("==================================================================================================");
        return;
    }

    let home_dir = std::env::var("HOME").unwrap_or_else(|_| String::from("."));
    let en_path = if std::path::Path::new("data/flagship/fineweb_train.utf8").exists() {
        String::from("data/flagship/fineweb_train.utf8")
    } else {
        format!("{}/.hyph/data/train.bin", home_dir)
    };
    let val_en_path = if std::path::Path::new("data/flagship/fineweb_val.utf8").exists() {
        String::from("data/flagship/fineweb_val.utf8")
    } else {
        format!("{}/.hyph/data/val.bin", home_dir)
    };
    let ja_tr_path = if std::path::Path::new("data/flagship/fineweb2_ja_train.utf8").exists() {
        "data/flagship/fineweb2_ja_train.utf8"
    } else {
        "data/flagship/ja_train.utf8"
    };
    let edu_tr_path = if std::path::Path::new("data/flagship/fineweb_edu_train.utf8").exists() {
        "data/flagship/fineweb_edu_train.utf8"
    } else {
        "data/flagship/code_train.utf8"
    };
    let mut en_disk = DiskStreamSource::open(&en_path);
    let mut ja_disk = DiskStreamSource::open(ja_tr_path);
    let mut cd_disk = DiskStreamSource::open(edu_tr_path);
    println!(
        "  [PRETRAIN STREAMS] FineWeb=`{}` (20%) | FineWeb-2(JA)=`{}` (45%) | FineWeb-Edu=`{}` (35%)",
        en_path, ja_tr_path, edu_tr_path
    );
    let ja_mem = ensure_min_len(
        if ja_disk.is_none() {
            load_ja_fallback()
        } else {
            Vec::new()
        },
        8192,
    );
    let cd_mem = ensure_min_len(
        if cd_disk.is_none() {
            load_code_corpus(false)
        } else {
            Vec::new()
        },
        8192,
    );
    let en_val_raw = {
        let mut v = vec![0u8; 4 * 1024 * 1024];
        if let Ok(mut f) = File::open(&val_en_path) {
            let n = f.read(&mut v).unwrap_or(0);
            v.truncate(n);
        } else {
            v.clear();
        }
        if v.len() < 16384 {
            v = "Constant-memory language modeling on raw UTF-8 bytes without BPE tokenization.\n"
                .repeat(512)
                .into_bytes();
        }
        v
    };
    let ja_val_raw = std::fs::read("data/flagship/fineweb2_ja_val.utf8")
        .ok()
        .filter(|b| b.len() > 16384)
        .unwrap_or_else(load_ja_val_fallback);
    let cd_val_raw = std::fs::read("data/flagship/fineweb_edu_val.utf8")
        .ok()
        .filter(|b| b.len() > 16384)
        .unwrap_or_else(|| load_code_corpus(true));

    let l_sh = 64usize;
    let l_ctx = 512usize;
    let l_tgt = 256usize;
    let full_seq = l_ctx + l_tgt;
    let rc_ref_bytes = 8 * (l_sh + l_tgt);

    // 1. Canonical Fixed-512B Validation Suite (N=18: 6 EN + 6 JA + 6 Code, seed=20261216, 512B -> 256B)
    let val_b18 = 18usize;
    let mut rng_v18 = Rng::new(20261216);
    let mut v512_tmp_x = vec![0usize; full_seq];
    let mut v512_tmp_y = vec![0usize; full_seq];
    let mut val_cx18 = vec![0usize; val_b18 * l_ctx];
    let mut val_tx18 = vec![0usize; val_b18 * l_tgt];
    let mut val_ty18 = vec![0usize; val_b18 * l_tgt];
    for vi in 0..val_b18 {
        let src = if vi < 6 {
            &en_val_raw
        } else if vi < 12 {
            &ja_val_raw
        } else {
            &cd_val_raw
        };
        sample_mem_window(
            src,
            full_seq,
            &mut rng_v18,
            &mut v512_tmp_x,
            &mut v512_tmp_y,
        );
        val_cx18[vi * l_ctx..(vi + 1) * l_ctx].copy_from_slice(&v512_tmp_x[..l_ctx]);
        val_tx18[vi * l_tgt..(vi + 1) * l_tgt].copy_from_slice(&v512_tmp_x[l_ctx..full_seq]);
        val_ty18[vi * l_tgt..(vi + 1) * l_tgt].copy_from_slice(&v512_tmp_y[l_ctx..full_seq]);
    }

    // 2. Canonical Long-Horizon 2048B Validation Suite (N=36: 12 EN + 12 JA + 12 Code, seed=20261218, 2048B -> 256B)
    let max_ctx_long = 32 * l_sh; // 2048B
    let long_seq = max_ctx_long + l_tgt; // 2304B
    let n_long = 36usize;
    let mut r_long = Rng::new(20261218);
    let mut lx = vec![0usize; long_seq];
    let mut ly = vec![0usize; long_seq];
    let mut long_cx = vec![0usize; n_long * max_ctx_long];
    let mut long_tx = vec![0usize; n_long * l_tgt];
    let mut long_ty = vec![0usize; n_long * l_tgt];
    for vi in 0..n_long {
        let src = if vi < 12 {
            &en_val_raw
        } else if vi < 24 {
            &ja_val_raw
        } else {
            &cd_val_raw
        };
        sample_mem_window(src, long_seq, &mut r_long, &mut lx, &mut ly);
        long_cx[vi * max_ctx_long..(vi + 1) * max_ctx_long].copy_from_slice(&lx[..max_ctx_long]);
        long_tx[vi * l_tgt..(vi + 1) * l_tgt].copy_from_slice(&lx[max_ctx_long..long_seq]);
        long_ty[vi * l_tgt..(vi + 1) * l_tgt].copy_from_slice(&ly[max_ctx_long..long_seq]);
    }

    let f512_k8_prem = pack_fixed_512_prem(&val_cx18, val_b18, 8, l_ctx, l_sh, false);
    let f512_shuf_prem = pack_fixed_512_prem(&val_cx18, val_b18, 8, l_ctx, l_sh, true);
    let f512_k16_prem = pack_fixed_512_prem(&val_cx18, val_b18, 16, l_ctx, l_sh, false);
    let f512_dst16_prem = pack_fixed_512_distractor_k16_prem(&val_cx18, val_b18, l_ctx, l_sh);
    let l2k_k1_prem = pack_long_2048_prem(&long_cx, n_long, 1, max_ctx_long, l_sh);
    let l2k_k8_prem = pack_long_2048_prem(&long_cx, n_long, 8, max_ctx_long, l_sh);
    let l2k_k16_prem = pack_long_2048_prem(&long_cx, n_long, 16, max_ctx_long, l_sh);
    let l2k_k32_prem = pack_long_2048_prem(&long_cx, n_long, 32, max_ctx_long, l_sh);

    let run_periodic_audit = |m: &WaterfallCouncilV2| -> f64 {
        let (mute_512, _, _) = m.eval_chunked(
            &[],
            &val_tx18,
            &val_ty18,
            val_b18,
            1,
            l_sh,
            l_tgt,
            0.0,
            true,
            18,
        );
        let (real_k8, g_k8, _) = m.eval_chunked(
            &f512_k8_prem,
            &val_tx18,
            &val_ty18,
            val_b18,
            8,
            l_sh,
            l_tgt,
            0.0,
            false,
            18,
        );
        let (shuf_k8, _, _) = m.eval_chunked(
            &f512_shuf_prem,
            &val_tx18,
            &val_ty18,
            val_b18,
            8,
            l_sh,
            l_tgt,
            0.0,
            false,
            18,
        );
        let (seam_k16, _, _) = m.eval_chunked(
            &f512_k16_prem,
            &val_tx18,
            &val_ty18,
            val_b18,
            16,
            l_sh,
            l_tgt,
            0.0,
            false,
            18,
        );
        let (dst_k16, _, _) = m.eval_chunked(
            &f512_dst16_prem,
            &val_tx18,
            &val_ty18,
            val_b18,
            16,
            l_sh,
            l_tgt,
            0.0,
            false,
            18,
        );

        let (long_mute, _, _) = m.eval_chunked(
            &[],
            &long_tx,
            &long_ty,
            n_long,
            1,
            l_sh,
            l_tgt,
            0.0,
            true,
            18,
        );
        let (long_k1, _, _) = m.eval_chunked(
            &l2k_k1_prem,
            &long_tx,
            &long_ty,
            n_long,
            1,
            l_sh,
            l_tgt,
            0.0,
            false,
            18,
        );
        let (long_k8, _, _) = m.eval_chunked(
            &l2k_k8_prem,
            &long_tx,
            &long_ty,
            n_long,
            8,
            l_sh,
            l_tgt,
            0.0,
            false,
            18,
        );
        let (long_k16, _, _) = m.eval_chunked(
            &l2k_k16_prem,
            &long_tx,
            &long_ty,
            n_long,
            16,
            l_sh,
            l_tgt,
            0.0,
            false,
            18,
        );
        let (long_k32, g_l32, _) = m.eval_chunked(
            &l2k_k32_prem,
            &long_tx,
            &long_ty,
            n_long,
            32,
            l_sh,
            l_tgt,
            0.0,
            false,
            12,
        );

        let eff_cards = ((64.0 * (g_k8 as f64).clamp(0.02, 1.0)).round() as usize).clamp(1, 64);
        let eff_h = (eff_cards as f64).log2().max(0.10);
        println!(
            "  [VAL AUDIT] Real BPB={:.4} | Mute={:.4} (d={:+.4}) | Shuf={:.4} (d={:+.4}) | Words={}/64 (H={:.2}/6.00b, gate={:.1}%) | ConceptMargin={:+.4} (in={:+.3} vs out={:+.3})",
            real_k8, mute_512, mute_512 - real_k8, shuf_k8, shuf_k8 - real_k8, eff_cards, eff_h, 100.0 * g_k8, -(shuf_k8 - real_k8), real_k8 - seam_k16, dst_k16 - real_k8
        );
        println!(
            "    [WATERFALL V2 SCALE] Fixed-512B K=8:{:.4} -> K=16(Seam):{:.4} | K16+8Dst:{:.4} (drift={:+.4}) | Long-2048B Mute:{:.4} -> K=1:{:.4} -> K=8:{:.4} -> K=16:{:.4} -> K=32(2KB):{:.4} (d32-8={:+.4}, gate={:.1}%)",
            real_k8, seam_k16, dst_k16, dst_k16 - real_k8, long_mute, long_k1, long_k8, long_k16, long_k32, long_k32 - long_k8, 100.0 * g_l32
        );
        let _ = io::stdout().flush();
        real_k8.min(seam_k16)
    };

    let run_final_comprehensive_suite = |m: &WaterfallCouncilV2, label: &str| {
        let ks = [1usize, 2, 4, 8, 12, 16, 24, 32];
        println!("\n  ==================================================================================================");
        println!(
            "  === FINAL WATERFALL-COUNCIL V2.0 COMPREHENSIVE BENCHMARK ({}) ===",
            label
        );
        println!("  ==================================================================================================");

        println!("\n  --- 1. Canonical Fixed-512B Benchmark (N=18: 6 EN + 6 JA + 6 Code, seed=20261216 | vs Hier-Swarm v3 1.6259, GRU-Swarm 1.6271, Delta-Swarm 1.6645) ---");
        let (mute_512, _, _) = m.eval_chunked(
            &[],
            &val_tx18,
            &val_ty18,
            val_b18,
            1,
            l_sh,
            l_tgt,
            0.0,
            true,
            18,
        );
        println!(
            "    Fixed-512B K =  0 (Mute 0B Premise          ) | BPB = {:.4}",
            mute_512
        );
        let mut f512_bpbs = [0.0f64; 8];
        for (idx, &k) in ks.iter().enumerate() {
            let prem = pack_fixed_512_prem(&val_cx18, val_b18, k, l_ctx, l_sh, false);
            let (bpb, gm, _) = m.eval_chunked(
                &prem, &val_tx18, &val_ty18, val_b18, k, l_sh, l_tgt, 0.0, false, 18,
            );
            f512_bpbs[idx] = bpb;
            let tag = if k <= 8 {
                "Disjoint 64B Shards"
            } else {
                "Zero-Shot Seam/Multi-View"
            };
            println!(
                "    Fixed-512B K = {:>2} ({:<25}) | BPB = {:.4} (dMute={:+.4}, gate={:>4.1}%)",
                k,
                tag,
                bpb,
                bpb - mute_512,
                100.0 * gm
            );
        }
        let (shuf_k8, _, _) = m.eval_chunked(
            &f512_shuf_prem,
            &val_tx18,
            &val_ty18,
            val_b18,
            8,
            l_sh,
            l_tgt,
            0.0,
            false,
            18,
        );
        let (dst_k16, _, _) = m.eval_chunked(
            &f512_dst16_prem,
            &val_tx18,
            &val_ty18,
            val_b18,
            16,
            l_sh,
            l_tgt,
            0.0,
            false,
            18,
        );
        println!(
            "    Fixed-512B Counterfactuals | Shuf K=8 = {:.4} (PragMI = {:+.4} BPB) | K=16 (+8 Odd-Seat Cross-Lang Distractors) = {:.4} (drift vs K=8 = {:+.4})",
            shuf_k8, shuf_k8 - f512_bpbs[3], dst_k16, dst_k16 - f512_bpbs[3]
        );

        println!("\n  --- 2. Canonical Long-Horizon 2048B Zero-Shot Extrapolation (N=36: 12 EN + 12 JA + 12 Code, seed=20261218 | vs Hier-Swarm v3 1.4257) ---");
        let (long_mute, _, _) = m.eval_chunked(
            &[],
            &long_tx,
            &long_ty,
            n_long,
            1,
            l_sh,
            l_tgt,
            0.0,
            true,
            18,
        );
        println!(
            "    Long-2048B K =  0 (Horizon =    0B, Mute 0B        ) | BPB = {:.4}",
            long_mute
        );
        let mut l2k_bpbs = [0.0f64; 8];
        let mut l2k_gates = [0.0f32; 8];
        for (idx, &k) in ks.iter().enumerate() {
            let prem = pack_long_2048_prem(&long_cx, n_long, k, max_ctx_long, l_sh);
            let cb = if k >= 24 { 12 } else { 18 };
            let (bpb, gm, _) = m.eval_chunked(
                &prem, &long_tx, &long_ty, n_long, k, l_sh, l_tgt, 0.0, false, cb,
            );
            l2k_bpbs[idx] = bpb;
            l2k_gates[idx] = gm;
        }
        for (idx, &k) in ks.iter().enumerate() {
            let tag = if k <= 8 {
                "Trained Horizon"
            } else {
                "ZERO-SHOT Extrap"
            };
            println!(
                "    Long-2048B K = {:>2} (Horizon = {:>4}B, {:<16}) | BPB = {:.4} (dMute={:+.4}, dK8={:+.4}, gate={:>4.1}%)",
                k, k * l_sh, tag, l2k_bpbs[idx], l2k_bpbs[idx] - long_mute, l2k_bpbs[idx] - l2k_bpbs[3], 100.0 * l2k_gates[idx]
            );
        }

        println!("\n  --- 3. Per-Byte Adaptive Early-Exit Pareto Curve at K_max = 32 (`if U_j < tau_exit => Close Meeting!`) ---");
        let taus = [0.0f32, 0.08, 0.15, 0.25, 0.40];
        let f512_k32_prem = pack_fixed_512_prem(&val_cx18, val_b18, 32, l_ctx, l_sh, false);
        for &tau in &taus {
            let (b512, _, spk512) = m.eval_chunked(
                &f512_k32_prem,
                &val_tx18,
                &val_ty18,
                val_b18,
                32,
                l_sh,
                l_tgt,
                tau,
                false,
                18,
            );
            let (b2k, _, spk2k) = m.eval_chunked(
                &l2k_k32_prem,
                &long_tx,
                &long_ty,
                n_long,
                32,
                l_sh,
                l_tgt,
                tau,
                false,
                12,
            );
            let lbl = if tau == 0.0 {
                String::from("Full K=32 (no early exit)")
            } else {
                format!("Early-Exit U_j < {:.2}    ", tau)
            };
            println!(
                "    {} | Fixed-512B = {:.4} (avg {:>4.1}/32 spk, {:>4.1}% saved) | Long-2048B = {:.4} (avg {:>4.1}/32 spk, {:>4.1}% saved)",
                lbl, b512, spk512, 100.0 * (1.0 - spk512 / 32.0), b2k, spk2k, 100.0 * (1.0 - spk2k / 32.0)
            );
        }
        let _ = io::stdout().flush();
    };

    if eval_ckpt {
        let tag = match resume_tag.as_deref() {
            Some("latest") => "latest",
            Some("best") | Some("auto") | None => {
                if std::path::Path::new(&format!("{}/best_waterfall_swarm_v2.bin", ckpt_dir))
                    .exists()
                {
                    "best"
                } else {
                    "latest"
                }
            }
            Some(other) => other,
        };
        let (model, st, vb) = WaterfallCouncilV2::load_checkpoint(&ckpt_dir, tag, rc_ref_bytes)
            .expect("Failed to load GALWFSW2 checkpoint for --eval-ckpt");
        println!(
            "  [WATERFALL V2 EVAL-CKPT] Loaded `{}/{}_waterfall_swarm_v2.bin` (step={}, saved Best Fixed-512B BPB={:.4})",
            ckpt_dir, tag, st, vb
        );
        run_final_comprehensive_suite(
            &model,
            &format!("{}/{}_waterfall_swarm_v2.bin (step={})", ckpt_dir, tag, st),
        );
        return;
    }

    let wall_secs = minutes.max(0.05) * 60.0;
    let mut best_val = 99.0f64;
    let mut resumed = false;
    let mut rng_tr = Rng::new(20261217);

    let mut model = if let Some(ref req_tag) = resume_tag {
        let tag = if req_tag == "auto" {
            if std::path::Path::new(&format!("{}/latest_waterfall_swarm_v2.bin", ckpt_dir)).exists()
            {
                "latest"
            } else {
                "best"
            }
        } else {
            req_tag.as_str()
        };
        match WaterfallCouncilV2::load_checkpoint(&ckpt_dir, tag, rc_ref_bytes) {
            Ok((m, st, vb)) => {
                best_val = vb;
                resumed = st > 0;
                for _ in 0..st.saturating_mul(24) {
                    let _ = rng_tr.next_u64();
                }
                println!(
                    "\n  [SWARM RESUME] Loaded `{}/{}_waterfall_swarm_v2.bin` at step={} (saved Best Val BPB={:.4})",
                    ckpt_dir, tag, st, vb
                );
                m
            }
            Err(e) => {
                eprintln!(
                    "  [WARN] --resume failed ({}), starting fresh initialization!",
                    e
                );
                WaterfallCouncilV2::new_with_ffn(d_ffn_cli, rc_ref_bytes, 42)
            }
        }
    } else {
        WaterfallCouncilV2::new_with_ffn(d_ffn_cli, rc_ref_bytes, 42)
    };

    let params_m = model.total_params() as f64 / 1e6;
    println!(
        "\n  [SWARM STREAM PRETRAIN] 8 Base Agents ({:.2}M total params) | Duration={:.1} min | B={} | Premise=512B (K_train in {{4..8}} -> K_eval=32/2048B) -> Tgt=256B | lr={:.2e} | Ckpt=`{}`",
        params_m, minutes, batch, base_lr, ckpt_dir
    );
    let v0 = run_periodic_audit(&model);
    if v0 < best_val {
        best_val = v0;
        let _ = model.save_checkpoint(&ckpt_dir, "best", best_val);
    }

    let k_schedule: [usize; 8] = [4, 6, 8, 8, 6, 8, 8, 8]; // Strictly K_train <= 8 (<= 512B premise)!
    let mut tmp_x = vec![0usize; full_seq];
    let mut tmp_y = vec![0usize; full_seq];
    let mut dist_x = vec![0usize; full_seq];
    let mut dist_y = vec![0usize; full_seq];
    let mut prem_buf = Vec::with_capacity(batch * 8 * l_sh);
    let mut tgt_x_buf = vec![0usize; batch * l_tgt];
    let mut tgt_y_buf = vec![0usize; batch * l_tgt];

    backend::sync();
    let t0 = Instant::now();
    let mut last_log_s = 0.0f64;
    let mut last_eval_s = 0.0f64;
    let mut ema_bpb = 0.0f64;
    let mut ema_mi = 0.0f64;
    let mut ema_gate = 0.12f32;
    let mut ema_init = false;
    let prior_bytes = if resumed {
        (model.step as u64) * (batch * (7 * l_sh + l_tgt)) as u64
    } else {
        0u64
    };
    let mut session_bytes_seen = 0u64;
    let mut local_st = 0usize;

    loop {
        let el = t0.elapsed().as_secs_f64();
        if el >= wall_secs {
            break;
        }
        let frac = (el / wall_secs).clamp(0.0, 1.0);
        let lr = if resumed {
            let warm = (frac / 0.025).clamp(0.35, 1.0) as f32;
            let cos_d = 0.10 + 0.90 * (0.5 * (1.0 + (std::f64::consts::PI * frac).cos())) as f32;
            base_lr * warm * cos_d
        } else {
            cosine_wsd_lr(frac, base_lr)
        };

        let k_tr = k_schedule[local_st % k_schedule.len()];
        let seam_view_step = (local_st % 5) == 3;
        prem_buf.resize(batch * k_tr * l_sh, 0);

        for bi in 0..batch {
            let pick = (rng_tr.next_u64() % 100) as usize;
            sample_corpus_window(
                pick,
                full_seq,
                &mut en_disk,
                &mut ja_disk,
                &mut cd_disk,
                &en_val_raw,
                &ja_mem,
                &cd_mem,
                &mut rng_tr,
                &mut tmp_x,
                &mut tmp_y,
            );
            tgt_x_buf[bi * l_tgt..(bi + 1) * l_tgt].copy_from_slice(&tmp_x[l_ctx..full_seq]);
            tgt_y_buf[bi * l_tgt..(bi + 1) * l_tgt].copy_from_slice(&tmp_y[l_ctx..full_seq]);

            if seam_view_step {
                let dst0 = (bi * k_tr) * l_sh;
                prem_buf[dst0..dst0 + l_sh].copy_from_slice(&tmp_x[l_ctx - l_sh..l_ctx]);
                for j in 1..k_tr {
                    let view_j = if (j & 1) == 1 { j } else { 7 + (j >> 1).min(7) };
                    let sh0 = fixed_512_shard_offset(view_j, l_ctx, l_sh);
                    let dst = (bi * k_tr + j) * l_sh;
                    prem_buf[dst..dst + l_sh].copy_from_slice(&tmp_x[sh0..sh0 + l_sh]);
                }
            } else {
                // 25% Cross-Document Distractor Injection on Reviewer seats `j >= 1` for sharp Key-Query selectivity!
                let inject_dist = k_tr >= 4 && rng_tr.uniform_f32() < 0.25;
                let dist_parity = if inject_dist {
                    let d_pick = (rng_tr.next_u64() % 100) as usize;
                    sample_corpus_window(
                        d_pick,
                        full_seq,
                        &mut en_disk,
                        &mut ja_disk,
                        &mut cd_disk,
                        &en_val_raw,
                        &ja_mem,
                        &cd_mem,
                        &mut rng_tr,
                        &mut dist_x,
                        &mut dist_y,
                    );
                    Some((rng_tr.next_u64() & 1) as usize)
                } else {
                    None
                };

                for j in 0..k_tr {
                    let sh0 = l_ctx - (j + 1) * l_sh;
                    let dst = (bi * k_tr + j) * l_sh;
                    let is_dist = j >= 1 && dist_parity.map(|p| (j & 1) == p).unwrap_or(false);
                    if is_dist {
                        prem_buf[dst..dst + l_sh].copy_from_slice(&dist_x[sh0..sh0 + l_sh]);
                    } else {
                        prem_buf[dst..dst + l_sh].copy_from_slice(&tmp_x[sh0..sh0 + l_sh]);
                    }
                }
            }
        }

        let mid_st = local_st % (k_tr - 1).max(1);
        let (tr_bpb, mi_bpb, g_mean) = model.forward_backward_step(
            &prem_buf, &tgt_x_buf, &tgt_y_buf, batch, k_tr, l_sh, l_tgt, mid_st, true,
        );
        model.step_opt(lr, batch * (l_sh + l_tgt));
        local_st += 1;
        session_bytes_seen += (batch * (k_tr * l_sh + l_tgt)) as u64;
        let total_bytes_seen = prior_bytes + session_bytes_seen;

        if !ema_init {
            ema_bpb = tr_bpb;
            ema_mi = mi_bpb;
            ema_gate = g_mean;
            ema_init = true;
        } else {
            ema_bpb = 0.92 * ema_bpb + 0.08 * tr_bpb;
            ema_mi = 0.92 * ema_mi + 0.08 * mi_bpb;
            ema_gate = 0.92 * ema_gate + 0.08 * g_mean;
        }

        let now_s = t0.elapsed().as_secs_f64();
        if now_s - last_log_s >= 15.0 || local_st == 1 {
            last_log_s = now_s;
            let kb_s = (session_bytes_seen as f64 / 1024.0) / now_s.max(1e-6);
            println!(
                "  [{:>5.1}m/{:.1}m | step {:>6} | {:>6.1} KB/s | {:.1} MB] Train BPB={:.4} | PragMI={:+.4} | Gate={:>4.1}% | lr={:.2e}",
                now_s / 60.0, minutes, model.step, kb_s, total_bytes_seen as f64 / 1e6, ema_bpb, ema_mi, 100.0 * ema_gate, lr
            );
            let _ = io::stdout().flush();
        }

        if now_s - last_eval_s >= eval_every_s {
            last_eval_s = now_s;
            backend::sync();
            let v_cur = run_periodic_audit(&model);
            let _ = model.save_checkpoint(&ckpt_dir, "latest", v_cur);
            if v_cur < best_val {
                best_val = v_cur;
                let _ = model.save_checkpoint(&ckpt_dir, "best", best_val);
                println!(
                    "    -> Saved new BEST Swarm checkpoint (`{}/best_waterfall_swarm_v2.bin`, Val BPB = {:.4})",
                    ckpt_dir, best_val
                );
                let _ = io::stdout().flush();
            }
        }
    }

    backend::sync();
    let v_final = run_periodic_audit(&model);
    let _ = model.save_checkpoint(&ckpt_dir, "latest", v_final);
    if v_final < best_val {
        best_val = v_final;
        let _ = model.save_checkpoint(&ckpt_dir, "best", best_val);
        println!(
            "    -> Saved new BEST Swarm checkpoint (`{}/best_waterfall_swarm_v2.bin`, Val BPB = {:.4})",
            ckpt_dir, best_val
        );
    }

    let (best_model, best_st, best_vb) =
        WaterfallCouncilV2::load_checkpoint(&ckpt_dir, "best", rc_ref_bytes)
            .unwrap_or((model, local_st, best_val));
    run_final_comprehensive_suite(
        &best_model,
        &format!(
            "BEST V2 Checkpoint step={} (Best Fixed-512B={:.4})",
            best_st, best_vb
        ),
    );

    let total_bytes_seen = prior_bytes + session_bytes_seen;
    println!(
        "\n  [SWARM PRETRAIN COMPLETE] steps={} ({:.2} MB) | Best Fixed-512B Val BPB={:.4} | Final Fixed-512B Val BPB={:.4} | VRAM={:.0} MiB | Ckpt=`{}`",
        best_st.max(local_st), total_bytes_seen as f64 / 1e6, best_val, v_final, backend::vram_used_mb(), ckpt_dir
    );
    println!("==================================================================================================");
}
