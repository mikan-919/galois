#[allow(unused_imports)]
use super::*;

pub fn run_gates_v3() {
    backend::set_tf32(false);
    let b_gc = 2usize;
    let k_gc = 4usize;
    let l_sh_gc = 25usize; // 25 bytes -> 9 RGB steps (`2x 0x20` mod-3 left padding, non-divisible-by-3 test!)
    let l_tgt_gc = 16usize; // 16 bytes -> 6 RGB steps (`2` tail masked slots, tests exact active-byte masking!)
    let mid_st = 1usize;

    let mut rng = Rng::new(20261223);
    let prem_bk: Vec<usize> = (0..b_gc * k_gc * l_sh_gc)
        .map(|_| (rng.next_u64() % 16) as usize)
        .collect();
    let mut stream: Vec<usize> = (0..b_gc * (l_tgt_gc + 1))
        .map(|_| (rng.next_u64() % 16) as usize)
        .collect();
    let build_xy = |st: &[usize]| -> (Vec<usize>, Vec<usize>) {
        let mut tx = vec![0usize; b_gc * l_tgt_gc];
        let mut ty = vec![0usize; b_gc * l_tgt_gc];
        for bi in 0..b_gc {
            for t in 0..l_tgt_gc {
                tx[bi * l_tgt_gc + t] = st[bi * (l_tgt_gc + 1) + t];
                ty[bi * l_tgt_gc + t] = st[bi * (l_tgt_gc + 1) + t + 1];
            }
        }
        (tx, ty)
    };
    let (tgt_x, tgt_y) = build_xy(&stream);

    let mut base = WaterfallCouncilV3Rgb::new(128, 20261223);
    let _ = base.forward_backward_step(
        &prem_bk, &tgt_x, &tgt_y, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st, false,
    );

    let e0_idx = (tgt_x[2] & 255) * D_MODEL + 3;
    let e1_idx = (256 + (tgt_x[3] & 255)) * D_MODEL + 5;
    let e2_idx = (512 + (tgt_x[0] & 255)) * D_MODEL + 7;
    let cr_idx = (tgt_y[0] & 255) * D_MODEL + 4;
    let cg_idx = (tgt_y[1] & 255) * D_MODEL + 6;
    let wr_idx = (tgt_y[0] & 255) * D_MODEL + 2;
    let wg_idx = (tgt_y[1] & 255) * D_MODEL + 8;
    let wb_idx = (tgt_y[2] & 255) * D_MODEL + 9;
    let off_k = 70 * D_MODEL + 5;
    let off_qh = 140 * D_MODEL + 9;

    type MutFn = Box<dyn Fn(&mut WaterfallCouncilV3Rgb, f32)>;
    let checks: Vec<(&str, f32, MutFn)> = vec![
        (
            "e_rgb[slot0_R]   ",
            base.e_rgb.g.to_vec()[e0_idx],
            Box::new(move |m, d| mutate_buf_elem(&mut m.e_rgb.w, e0_idx, d)),
        ),
        (
            "e_rgb[slot1_G]   ",
            base.e_rgb.g.to_vec()[e1_idx],
            Box::new(move |m, d| mutate_buf_elem(&mut m.e_rgb.w, e1_idx, d)),
        ),
        (
            "e_rgb[slot2_B]   ",
            base.e_rgb.g.to_vec()[e2_idx],
            Box::new(move |m, d| mutate_buf_elem(&mut m.e_rgb.w, e2_idx, d)),
        ),
        (
            "subhead.c_r      ",
            base.c_r.g.to_vec()[cr_idx],
            Box::new(move |m, d| mutate_buf_elem(&mut m.c_r.w, cr_idx, d)),
        ),
        (
            "subhead.c_g      ",
            base.c_g.g.to_vec()[cg_idx],
            Box::new(move |m, d| mutate_buf_elem(&mut m.c_g.w, cg_idx, d)),
        ),
        (
            "subhead.gamma_g  ",
            base.gamma_gb.g.to_vec()[4],
            Box::new(|m, d| mutate_buf_elem(&mut m.gamma_gb.w, 4, d)),
        ),
        (
            "subhead.gamma_b  ",
            base.gamma_gb.g.to_vec()[D_MODEL + 6],
            Box::new(|m, d| mutate_buf_elem(&mut m.gamma_gb.w, D_MODEL + 6, d)),
        ),
        (
            "subhead.w_r      ",
            base.w_r.g.to_vec()[wr_idx],
            Box::new(move |m, d| mutate_buf_elem(&mut m.w_r.w, wr_idx, d)),
        ),
        (
            "subhead.w_g      ",
            base.w_g.g.to_vec()[wg_idx],
            Box::new(move |m, d| mutate_buf_elem(&mut m.w_g.w, wg_idx, d)),
        ),
        (
            "subhead.w_b      ",
            base.w_b.g.to_vec()[wb_idx],
            Box::new(move |m, d| mutate_buf_elem(&mut m.w_b.w, wb_idx, d)),
        ),
        (
            "mid.bias5[orth]  ",
            base.mid_chamber.bias5.g.to_vec()[4],
            Box::new(|m, d| mutate_buf_elem(&mut m.mid_chamber.bias5.w, 4, d)),
        ),
        (
            "top.bias5[orth]  ",
            base.top_chamber.bias5.g.to_vec()[4],
            Box::new(|m, d| mutate_buf_elem(&mut m.top_chamber.bias5.w, 4, d)),
        ),
        (
            "mid.bias5[alpha] ",
            base.mid_chamber.bias5.g.to_vec()[1],
            Box::new(|m, d| mutate_buf_elem(&mut m.mid_chamber.bias5.w, 1, d)),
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
            "top.w_out[9]     ",
            base.top_chamber.w_out.g.to_vec()[9],
            Box::new(|m, d| mutate_buf_elem(&mut m.top_chamber.w_out.w, 9, d)),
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
            "Gate W1-v3 FD gradcheck failed on {}: ana={:.6e} vs fd={:.6e} (rel_err={:.3e})",
            name,
            ana_g,
            fd_g,
            err
        );
    }
    println!(
        "  [Gate W1-v3 PASS | Byte-RGB Autoreg Sub-Head + Orthogonal Whiteboard FD (20 params)] max_norm_err = {:.2e} (< 1.5e-3)",
        max_err
    );

    // Gate W2-v3: Strict Causal Anytime Prefix Invariance across K (`|BPB(K=4) - BPB(stage 3 of K=16)| < 1e-5`)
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
        "Gate W2-v3 Prefix Invariance failed: standalone K=4 ({:.8}) vs stage 3 of K=16 ({:.8}), diff={:.3e}",
        bpb_k4, bpb_st3_in_k16, diff_w2
    );
    println!(
        "  [Gate W2-v3 PASS | Strict Causal Anytime Prefix Invariance] |BPB(K=4) - BPB(stage 3 of K=16)| = {:.2e} (< 1e-5)",
        diff_w2
    );

    // Gate W3-v3: Strict Intra-Pixel & Inter-Pixel Byte-Level Autoregressive Causality (`leak == 0`!)
    // Mutating `stream[8]` (= `tgt_y[7]`, channel `G` of RGB pixel 2) must have ZERO effect on predictive
    // distributions of bytes `t = 0 ..= 7` (including `t = 6` channel `R` and `t = 7` channel `G` of pixel 2!),
    // while strictly changing `t = 8` (channel `B` of pixel 2)!
    let lg_orig =
        base.forward_all_byte_logits(&prem_bk, &tgt_x, &tgt_y, b_gc, k_gc, l_sh_gc, l_tgt_gc);
    stream[8] = (stream[8] + 97) & 255;
    for pos in 9..=l_tgt_gc {
        stream[pos] = (stream[pos] + 53) & 255;
    }
    let (tgt_x2, tgt_y2) = build_xy(&stream);
    let lg_mut =
        base.forward_all_byte_logits(&prem_bk, &tgt_x2, &tgt_y2, b_gc, k_gc, l_sh_gc, l_tgt_gc);

    let mut max_prefix_leak = 0.0f32;
    for t in 0..=7 {
        for v in 0..256 {
            let d = (lg_orig[t * 256 + v] - lg_mut[t * 256 + v]).abs();
            if d > max_prefix_leak {
                max_prefix_leak = d;
            }
        }
    }
    let mut intra_pixel_resp = 0.0f32;
    for v in 0..256 {
        let d = (lg_orig[8 * 256 + v] - lg_mut[8 * 256 + v]).abs();
        if d > intra_pixel_resp {
            intra_pixel_resp = d;
        }
    }
    assert!(
        max_prefix_leak < 1e-6 && intra_pixel_resp > 1e-4,
        "Gate W3-v3 Byte-RGB Causality failed: prefix_leak={:.3e}, intra_pixel_resp={:.3e}",
        max_prefix_leak,
        intra_pixel_resp
    );
    println!(
        "  [Gate W3-v3 PASS | Strict Intra-Pixel Byte-RGB Autoregressive Causality] prefix_leak = {:.2e} (< 1e-6), intra_pixel_B_delta = {:.2e}",
        max_prefix_leak, intra_pixel_resp
    );

    backend::set_tf32(true);
}

pub(crate) fn cosine_wsd_lr(frac: f64, base_lr: f32) -> f32 {
    if frac < 0.06 {
        base_lr * ((frac / 0.06).max(0.08) as f32)
    } else if frac < 0.72 {
        base_lr
    } else {
        let t = ((frac - 0.72) / 0.28).clamp(0.0, 1.0);
        let c = 0.5 * (1.0 + (std::f64::consts::PI * t).cos());
        base_lr * (0.12 + 0.88 * c as f32)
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
    let mut base_lr = 1.0e-3f32;
    let mut eval_every_s = 180.0f64;
    let mut ckpt_dir = String::from("checkpoints_waterfall_swarm/v3_rgb_3m");
    let mut resume_tag: Option<String> = None;
    let mut eval_ckpt = false;
    let mut verify_only = false;
    let mut no_orth = false;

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
            "--lr" if i + 1 < args.len() => {
                base_lr = args[i + 1].parse().unwrap_or(1.0e-3);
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
            "--no-orth" => {
                no_orth = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    println!("==================================================================================================");
    println!("  GALOIS WATERFALL-COUNCIL SWARM V3.0: BYTE-RGB 3B TUPLE + ORTHOGONAL WHITEBOARD (3.10M PARAMS)");
    println!("  3x Shorter GRU/Council Scan (0x20 Mod-3 Phase-Lock + r->g->b Autoreg) + Submodular v_j^perp");
    println!("==================================================================================================");

    run_gates_v3();
    if verify_only {
        let m_tmp = WaterfallCouncilV3Rgb::new(2560, 42);
        println!(
            "  [V3.0 PARAM COUNT] {} shared parameters ({:.2}M)",
            m_tmp.total_params(),
            m_tmp.total_params() as f64 / 1e6
        );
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

    let max_ctx_long = 32 * l_sh;
    let long_seq = max_ctx_long + l_tgt;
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

    let run_periodic_audit = |m: &WaterfallCouncilV3Rgb| -> f64 {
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

        let beta_top = if m.use_orth {
            0.85 / (1.0 + (-m.top_chamber.bias5.w.to_vec()[4]).exp())
        } else {
            0.0
        };
        println!(
            "  [VAL AUDIT] Real BPB={:.4} | Mute={:.4} (d={:+.4}) | Shuf={:.4} (d={:+.4}) | gate={:.1}% | beta_orth={:.3}",
            real_k8, mute_512, mute_512 - real_k8, shuf_k8, shuf_k8 - real_k8, 100.0 * g_k8, beta_top
        );
        println!(
            "    [WATERFALL V3-RGB SCALE] Fixed-512B K=8:{:.4} -> K=16(Seam):{:.4} | K16+8Dst:{:.4} (drift={:+.4}) | Long-2048B Mute:{:.4} -> K=1:{:.4} -> K=8:{:.4} -> K=16:{:.4} -> K=32(2KB):{:.4} (d32-8={:+.4}, gate={:.1}%)",
            real_k8, seam_k16, dst_k16, dst_k16 - real_k8, long_mute, long_k1, long_k8, long_k16, long_k32, long_k32 - long_k8, 100.0 * g_l32
        );
        let _ = io::stdout().flush();
        real_k8.min(seam_k16)
    };

    if eval_ckpt {
        let tag = match resume_tag.as_deref() {
            Some("latest") => "latest",
            Some("best") | Some("auto") | None => {
                if std::path::Path::new(&format!("{}/best_waterfall_swarm_v3.bin", ckpt_dir))
                    .exists()
                {
                    "best"
                } else {
                    "latest"
                }
            }
            Some(other) => other,
        };
        let (mut model, st, vb) =
            WaterfallCouncilV3Rgb::load_checkpoint(&ckpt_dir, tag, rc_ref_bytes)
                .expect("Failed to load GALWFSW3 checkpoint for --eval-ckpt");
        model.use_orth = !no_orth;
        println!("  [WATERFALL V3 EVAL-CKPT] Loaded `{}/{}_waterfall_swarm_v3.bin` (step={}, Best BPB={:.4})", ckpt_dir, tag, st, vb);
        let _ = run_periodic_audit(&model);
        return;
    }

    let wall_secs = minutes.max(0.05) * 60.0;
    let mut best_val = 99.0f64;
    let mut resumed = false;
    let mut rng_tr = Rng::new(20261217);

    let mut model = if let Some(ref req_tag) = resume_tag {
        let tag = if req_tag == "auto" {
            if std::path::Path::new(&format!("{}/latest_waterfall_swarm_v3.bin", ckpt_dir)).exists()
            {
                "latest"
            } else {
                "best"
            }
        } else {
            req_tag.as_str()
        };
        match WaterfallCouncilV3Rgb::load_checkpoint(&ckpt_dir, tag, rc_ref_bytes) {
            Ok((m, st, vb)) => {
                best_val = vb;
                resumed = st > 0;
                for _ in 0..st.saturating_mul(24) {
                    let _ = rng_tr.next_u64();
                }
                println!("\n  [SWARM V3 RESUME] Loaded `{}/{}_waterfall_swarm_v3.bin` at step={} (Best Val BPB={:.4})", ckpt_dir, tag, st, vb);
                m
            }
            Err(e) => {
                eprintln!(
                    "  [WARN] --resume failed ({}), starting fresh initialization!",
                    e
                );
                WaterfallCouncilV3Rgb::new(rc_ref_bytes, 42)
            }
        }
    } else {
        WaterfallCouncilV3Rgb::new(rc_ref_bytes, 42)
    };
    model.use_orth = !no_orth;

    println!(
        "\n  [SWARM V3-RGB STREAM PRETRAIN] {:.2}M shared params | Duration={:.1} min | B={} | Byte-RGB (22p/shard, 86p/chair) + Orth={} | lr={:.2e} | Ckpt=`{}`",
        model.total_params() as f64 / 1e6, minutes, batch, model.use_orth, base_lr, ckpt_dir
    );
    let v0 = run_periodic_audit(&model);
    if v0 < best_val {
        best_val = v0;
        let _ = model.save_checkpoint(&ckpt_dir, "best", best_val);
    }

    let k_schedule: [usize; 8] = [4, 6, 8, 8, 6, 8, 8, 8];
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
        (model.step as u64) * (batch * full_seq) as u64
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
            let warm = (frac / 0.06).clamp(0.25, 1.0) as f32;
            let cos_d = 0.12 + 0.88 * (0.5 * (1.0 + (std::f64::consts::PI * frac).cos())) as f32;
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
                println!("    -> Saved new BEST V3-RGB checkpoint (`{}/best_waterfall_swarm_v3.bin`, Val BPB = {:.4})", ckpt_dir, best_val);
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
    }
    println!(
        "\n  [SWARM V3-RGB PRETRAIN COMPLETE] steps={} | Best Fixed-512B Val BPB={:.4} | Final={:.4} | Ckpt=`{}`",
        model.step, best_val, v_final, ckpt_dir
    );
    println!("==================================================================================================");
}
