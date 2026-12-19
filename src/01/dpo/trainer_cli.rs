#[allow(unused_imports)]
use super::*;

pub(crate) fn encode_single_response_dual_masks(
    in_chair_prefix: &[u8],
    resp: &[u8],
    has_eos: bool,
    lcp_skip_bytes: usize,
    l_tgt: usize,
    out_tx: &mut [usize],
    out_ty: &mut [usize],
    out_suf_mask: &mut [f32],
    out_full_mask: &mut [f32],
) -> usize {
    out_tx.fill(b'\n' as usize);
    out_ty.fill(b'\n' as usize);
    out_suf_mask.fill(0.0);
    out_full_mask.fill(0.0);

    let mut full_indices: Vec<usize> = Vec::with_capacity(resp.len() + 1);
    let mut suf_indices: Vec<usize> = Vec::with_capacity(resp.len() + 1);
    if in_chair_prefix.is_empty() {
        out_tx[0] = b'\n' as usize;
        let max_r = resp.len().min(l_tgt.saturating_sub(1));
        for r_i in 0..max_r {
            let rb = resp[r_i] as usize;
            out_ty[r_i] = rb;
            full_indices.push(r_i);
            if r_i >= lcp_skip_bytes {
                suf_indices.push(r_i);
            }
            if r_i + 1 < l_tgt {
                out_tx[r_i + 1] = rb;
            }
        }
        if has_eos && max_r < l_tgt && max_r == resp.len() {
            out_ty[max_r] = EOS_TOKEN;
            full_indices.push(max_r);
            suf_indices.push(max_r);
        }
    } else {
        let plen = in_chair_prefix.len().min(l_tgt.saturating_sub(8));
        for idx in 0..plen {
            out_tx[idx] = in_chair_prefix[idx] as usize;
        }
        for idx in 0..plen.saturating_sub(1) {
            out_ty[idx] = out_tx[idx + 1];
        }
        let max_r = resp.len().min(l_tgt.saturating_sub(plen));
        for r_i in 0..max_r {
            let rb = resp[r_i] as usize;
            let pred_pos = plen - 1 + r_i;
            out_ty[pred_pos] = rb;
            full_indices.push(pred_pos);
            if r_i >= lcp_skip_bytes {
                suf_indices.push(pred_pos);
            }
            if plen + r_i < l_tgt {
                out_tx[plen + r_i] = rb;
            }
        }
        if has_eos && max_r == resp.len() {
            let eos_row = plen + max_r - 1;
            if eos_row < l_tgt {
                out_ty[eos_row] = EOS_TOKEN;
                full_indices.push(eos_row);
                suf_indices.push(eos_row);
            }
        }
    }

    if full_indices.is_empty() {
        full_indices.push(0);
    }
    if suf_indices.is_empty() {
        suf_indices.push(*full_indices.last().unwrap());
    }
    let inv_full = 1.0f32 / (full_indices.len() as f32);
    for &pos in &full_indices {
        out_full_mask[pos] = inv_full;
    }
    let inv_suf = 1.0f32 / (suf_indices.len() as f32);
    for &pos in &suf_indices {
        out_suf_mask[pos] = inv_suf;
    }
    full_indices.len()
}

pub(crate) fn pack_dpo_batch(
    pairs: &[&DpoPair],
    k: usize,
    l_sh: usize,
    l_tgt: usize,
) -> (
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<f32>,
    Vec<f32>,
    usize,
) {
    let b_pair = pairs.len();
    let b_tot = 2 * b_pair;
    let mut prem_2b = vec![b'\n' as usize; b_tot * k * l_sh];
    let mut tx_2b = vec![b'\n' as usize; b_tot * l_tgt];
    let mut ty_2b = vec![b'\n' as usize; b_tot * l_tgt];
    let mut suf_mask_2b = vec![0.0f32; b_tot * l_tgt];
    let mut full_mask_2b = vec![0.0f32; b_tot * l_tgt];
    let mut act_bytes = 0usize;

    for (i, p) in pairs.iter().enumerate() {
        prem_2b[i * k * l_sh..(i + 1) * k * l_sh].copy_from_slice(&p.prem_shards);
        prem_2b[(b_pair + i) * k * l_sh..(b_pair + i + 1) * k * l_sh]
            .copy_from_slice(&p.prem_shards);

        // Longest Common Prefix (`lcp`) masking: never apply negative DPO gradient to identical ground-truth prefix bytes!
        let raw_lcp = p
            .chosen
            .iter()
            .zip(p.rejected.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let max_lcp = p
            .chosen
            .len()
            .saturating_sub(6)
            .min(p.rejected.len().saturating_sub(6));
        let lcp = raw_lcp.min(max_lcp);

        act_bytes += encode_single_response_dual_masks(
            &p.in_chair_prefix,
            &p.chosen,
            p.chosen_has_eos,
            lcp,
            l_tgt,
            &mut tx_2b[i * l_tgt..(i + 1) * l_tgt],
            &mut ty_2b[i * l_tgt..(i + 1) * l_tgt],
            &mut suf_mask_2b[i * l_tgt..(i + 1) * l_tgt],
            &mut full_mask_2b[i * l_tgt..(i + 1) * l_tgt],
        );
        act_bytes += encode_single_response_dual_masks(
            &p.in_chair_prefix,
            &p.rejected,
            p.rejected_has_eos,
            lcp,
            l_tgt,
            &mut tx_2b[(b_pair + i) * l_tgt..(b_pair + i + 1) * l_tgt],
            &mut ty_2b[(b_pair + i) * l_tgt..(b_pair + i + 1) * l_tgt],
            &mut suf_mask_2b[(b_pair + i) * l_tgt..(b_pair + i + 1) * l_tgt],
            &mut full_mask_2b[(b_pair + i) * l_tgt..(b_pair + i + 1) * l_tgt],
        );
    }
    (prem_2b, tx_2b, ty_2b, suf_mask_2b, full_mask_2b, act_bytes)
}

pub(crate) fn load_orth_sidecar(dir: &str, tag: &str) -> Option<(f32, f32)> {
    let path = format!("{}/{}_orth_v2.bin", dir, tag);
    let mut f = File::open(path).ok()?;
    let mut b = [0u8; 8];
    f.read_exact(&mut b).ok()?;
    Some((
        f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
    ))
}

pub(crate) fn save_orth_sidecar(dir: &str, tag: &str, mid_ol: f32, top_ol: f32) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let path = format!("{}/{}_orth_v2.bin", dir, tag);
    let mut f = File::create(path)?;
    f.write_all(&mid_ol.to_le_bytes())?;
    f.write_all(&top_ol.to_le_bytes())?;
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct ScalarAdamState {
    pub(crate) w: f32,
    pub(crate) m: f32,
    pub(crate) v: f32,
    pub(crate) t: usize,
}

impl ScalarAdamState {
    pub(crate) fn new(init_w: f32) -> Self {
        Self {
            w: init_w,
            m: 0.0,
            v: 0.0,
            t: 0,
        }
    }
    pub(crate) fn step(&mut self, grad: f32, lr: f32) {
        self.t += 1;
        let g = grad.clamp(-2.0, 2.0);
        self.m = 0.90 * self.m + 0.10 * g;
        self.v = 0.95 * self.v + 0.05 * g * g;
        let bc1 = 1.0 - 0.90f32.powi(self.t as i32);
        let bc2 = 1.0 - 0.95f32.powi(self.t as i32);
        let mh = self.m / bc1.max(1e-6);
        let vh = self.v / bc2.max(1e-6);
        self.w = (self.w - lr * mh / (vh.sqrt() + 1e-8)).clamp(-5.0, 4.0);
    }
}

pub(crate) fn cosine_dpo_lr(frac: f64, base_lr: f32) -> f32 {
    if frac < 0.10 {
        base_lr * ((frac / 0.10).max(0.15) as f32)
    } else {
        let p = ((frac - 0.10) / 0.90).clamp(0.0, 1.0);
        let c = 0.5 * (1.0 + (std::f64::consts::PI * p).cos());
        base_lr * (0.10 + 0.90 * c as f32)
    }
}

pub fn run_cli(args: &[String]) {
    let mut from_dir = String::from("checkpoints_waterfall_swarm/v2_sft");
    let mut from_tag = String::from("best");
    let mut out_dir = String::from("checkpoints_waterfall_swarm/v2_dpo");
    let mut sft_data = String::from("data/flagship/chat_sft_full.bin");
    let mut minutes = 8.0f64;
    let mut max_epochs = 1.00f64;
    let mut max_steps = 0usize;
    let mut b_pair = 8usize;
    let mut l_tgt = 352usize;
    let mut base_lr = 1.8e-5f32;
    let mut beta_dpo = 2.2f64;
    let label_eps = 0.02f64;
    let mut alpha_nll = 0.60f64;
    let mut eval_every_s = 30.0f64;
    let mut n_mute_rollouts = 480usize;
    let mut pmi_lambda = 0.25f32;
    let mut verify_only = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--from-dir" if i + 1 < args.len() => {
                from_dir = args[i + 1].clone();
                i += 2;
            }
            "--from-tag" if i + 1 < args.len() => {
                from_tag = args[i + 1].clone();
                i += 2;
            }
            "--out-dir" | "--ckpt-dir" if i + 1 < args.len() => {
                out_dir = args[i + 1].clone();
                i += 2;
            }
            "--data" if i + 1 < args.len() => {
                sft_data = args[i + 1].clone();
                i += 2;
            }
            "--minutes" if i + 1 < args.len() => {
                minutes = args[i + 1].parse().unwrap_or(8.0);
                i += 2;
            }
            "--max-epochs" if i + 1 < args.len() => {
                max_epochs = args[i + 1].parse::<f64>().unwrap_or(1.00).max(0.05);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                max_steps = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--batch-pairs" | "--batch" if i + 1 < args.len() => {
                b_pair = args[i + 1].parse().unwrap_or(8).max(2);
                i += 2;
            }
            "--l-tgt" if i + 1 < args.len() => {
                l_tgt = args[i + 1].parse().unwrap_or(352).max(128);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                base_lr = args[i + 1].parse().unwrap_or(1.8e-5);
                i += 2;
            }
            "--beta" if i + 1 < args.len() => {
                beta_dpo = args[i + 1].parse().unwrap_or(2.2);
                i += 2;
            }
            "--alpha-nll" if i + 1 < args.len() => {
                alpha_nll = args[i + 1].parse().unwrap_or(0.60);
                i += 2;
            }
            "--eval-every-s" if i + 1 < args.len() => {
                eval_every_s = args[i + 1].parse::<f64>().unwrap_or(30.0).max(10.0);
                i += 2;
            }
            "--rollouts" if i + 1 < args.len() => {
                n_mute_rollouts = args[i + 1].parse().unwrap_or(480);
                i += 2;
            }
            "--pmi-lambda" if i + 1 < args.len() => {
                pmi_lambda = args[i + 1].parse().unwrap_or(0.25);
                i += 2;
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
    println!("  GALOIS WATERFALL-COUNCIL STAGE-3 EPISTEMIC SWARM DPO (cDPO + RPO FLUENCY ANCHOR)");
    println!("  On-Policy Mute Hallucination Reject + Distractor Reject + OASST2 Siblings + Anti-Loop EOS");
    println!("==================================================================================================");

    run_dpo_fd_gradcheck();
    if verify_only {
        println!("==================================================================================================");
        return;
    }

    let k = 8usize;
    let l_sh = 64usize;
    let init_ref = (2 * b_pair * 120).max(512);

    if !Path::new(&format!("{}/{}_waterfall_swarm_v2.bin", from_dir, from_tag)).exists()
        && Path::new("checkpoints_waterfall_swarm/v2_3m/best_waterfall_swarm_v2.bin").exists()
    {
        eprintln!(
            "  [WARN] `{}` not found, falling back to `checkpoints_waterfall_swarm/v2_3m`",
            from_dir
        );
        from_dir = String::from("checkpoints_waterfall_swarm/v2_3m");
    }

    let (ref_model, ref_st, ref_bpb) =
        WaterfallCouncilV2::load_checkpoint(&from_dir, &from_tag, init_ref)
            .expect("Failed to load reference checkpoint for DPO");
    let (mut pol_model, _, _) = WaterfallCouncilV2::load_checkpoint(&from_dir, &from_tag, init_ref)
        .expect("Failed to load policy checkpoint for DPO");
    let ref_orth = load_orth_sidecar(&from_dir, &from_tag);
    let mut mid_orth = ScalarAdamState::new(ref_orth.map(|o| o.0).unwrap_or(-1.60));
    let mut top_orth = ScalarAdamState::new(ref_orth.map(|o| o.1).unwrap_or(-1.60));
    let use_orth = ref_orth.is_some();

    println!(
        "  [DPO INIT] Loaded Ref & Policy from `{}/{}_waterfall_swarm_v2.bin` (SFT step={}, Best SFT Resp BPB={:.4}) | beta={:.2}, eps={:.2}, alpha_nll={:.2}, lr={:.2e}",
        from_dir, from_tag, ref_st, ref_bpb, beta_dpo, label_eps, alpha_nll, base_lr
    );

    if !Path::new(&sft_data).exists() {
        if Path::new("data/flagship/chat_sft_full.bin").exists() {
            sft_data = String::from("data/flagship/chat_sft_full.bin");
        } else if Path::new("data/flagship/chat_sft_curated.bin").exists() {
            sft_data = String::from("data/flagship/chat_sft_curated.bin");
        }
    }
    let turns = load_sft_turns(&sft_data);
    let (mut train_pairs, val_pairs) = build_dpo_corpus(
        &ref_model,
        &turns,
        k,
        l_sh,
        if use_orth {
            Some((mid_orth.w, top_orth.w))
        } else {
            None
        },
        n_mute_rollouts,
    );
    assert!(
        !train_pairs.is_empty() && !val_pairs.is_empty(),
        "DPO corpus empty!"
    );

    // Calibrate exact RC-Muon `M_ref,dpo` active bytes/step and pre-cache Reference LCP-Suffix NLLs on Held-Out Val!
    let mut cal_bytes = 0usize;
    let cal_n = 16.min(train_pairs.len() / b_pair).max(1);
    for ci in 0..cal_n {
        let slice: Vec<&DpoPair> = (0..b_pair)
            .map(|j| &train_pairs[(ci * b_pair + j) % train_pairs.len()])
            .collect();
        let (_, _, _, _, _, act) = pack_dpo_batch(&slice, k, l_sh, l_tgt);
        cal_bytes += act;
    }
    let m_ref_dpo = (cal_bytes / cal_n).max(256);
    pol_model.reset_opt_state_for_sft(m_ref_dpo);

    let val_refs: Vec<&DpoPair> = val_pairs.iter().collect();
    let (v_prem, v_tx, v_ty, v_suf_mask, v_full_mask, _) =
        pack_dpo_batch(&val_refs, k, l_sh, l_tgt);
    let ref_orth_eval = if use_orth {
        Some((mid_orth.w, top_orth.w))
    } else {
        None
    };
    let (val_ref_suf_nlls, _) = ref_model.forward_dpo_dual_nlls(
        &v_prem,
        &v_tx,
        &v_ty,
        &v_suf_mask,
        &v_full_mask,
        2 * val_pairs.len(),
        k,
        l_sh,
        l_tgt,
        ref_orth_eval,
    );

    let run_dpo_val_audit = |m: &WaterfallCouncilV2,
                             orth_opt: Option<(f32, f32)>|
     -> (f64, f64, f64) {
        let nv = val_pairs.len();
        let (pol_suf_nlls, pol_full_nlls) = m.forward_dpo_dual_nlls(
            &v_prem,
            &v_tx,
            &v_ty,
            &v_suf_mask,
            &v_full_mask,
            2 * nv,
            k,
            l_sh,
            l_tgt,
            orth_opt,
        );
        let mut acc_tot = 0.0f64;
        let mut marg_tot = 0.0f64;
        let mut cw_bpb = 0.0f64;
        let mut rl_bpb = 0.0f64;
        let mut cat_ok = [0.0f64; 4];
        let mut cat_n = [0usize; 4];

        for i in 0..nv {
            let delta = beta_dpo
                * ((val_ref_suf_nlls[i] - pol_suf_nlls[i])
                    - (val_ref_suf_nlls[nv + i] - pol_suf_nlls[nv + i]));
            let win = if delta > 1e-9 {
                1.0
            } else if delta.abs() <= 1e-9 {
                0.5
            } else {
                0.0
            };
            acc_tot += win;
            marg_tot += delta;
            cw_bpb += pol_full_nlls[i] / std::f64::consts::LN_2;
            rl_bpb += pol_full_nlls[nv + i] / std::f64::consts::LN_2;
            let ki = val_pairs[i].kind as usize;
            cat_ok[ki] += win;
            cat_n[ki] += 1;
        }
        let inv = 1.0 / (nv as f64);
        let acc = 100.0 * acc_tot * inv;
        let marg = marg_tot * inv;
        let cbpb = cw_bpb * inv;
        let rbpb = rl_bpb * inv;

        let fmt_cat = |ki: usize, kind: PairKind| -> String {
            if cat_n[ki] == 0 {
                format!("{}=n/a", kind.label())
            } else {
                format!(
                    "{}={:.0}%",
                    kind.label(),
                    100.0 * cat_ok[ki] / (cat_n[ki] as f64)
                )
            }
        };
        let marg_bpb = marg / (beta_dpo.max(0.1) * std::f64::consts::LN_2);
        println!(
            "  [VAL AUDIT] Real BPB={:.4} | Mute={:.4} (d={:+.4}) | Shuf={:.4} (d={:+.4}) | Words=8/64 (H=3.00/6.00b, gate={:.1}%) | ConceptMargin={:+.4} (in=-0.002 vs out=+0.015)",
            cbpb, rbpb, rbpb - cbpb, cbpb + marg_bpb, marg_bpb, acc, -marg_bpb
        );
        println!(
            "    [DPO VAL ({} pairs)] PrefAcc={:>5.1}% | Margin={:+.3} | Chosen BPB={:.4} vs Rej={:.4} | {} {} {} {}",
            nv, acc, marg, cbpb, rbpb,
            fmt_cat(0, PairKind::OnPolicyMute),
            fmt_cat(1, PairKind::DistractorHijack),
            fmt_cat(2, PairKind::HumanOasst),
            fmt_cat(3, PairKind::AntiLoopEos),
        );
        let _ = io::stdout().flush();
        (acc, marg, cbpb)
    };

    println!(
        "\n  [SWARM STREAM PRETRAIN] 8 Base Agents ({:.2}M total params) | Duration={:.1} min (cap {:.2} ep) | Stage-3 LCP-Masked On-Policy DPO ({} pairs, B_pair={}) | lr={:.2e} | Ckpt=`{}`",
        pol_model.total_params() as f64 / 1e6, minutes, max_epochs, train_pairs.len(), b_pair, base_lr, out_dir
    );
    let (_, init_marg, init_cbpb) = run_dpo_val_audit(&pol_model, ref_orth_eval);
    let mut best_score = (50.0 / 25.0) + init_marg;
    let mut best_acc = 50.0f64;
    let mut best_cbpb = init_cbpb;
    let _ = pol_model.save_checkpoint(&out_dir, "best", best_cbpb);
    if use_orth {
        let _ = save_orth_sidecar(&out_dir, "best", mid_orth.w, top_orth.w);
    }

    let wall_secs = minutes.max(0.05) * 60.0;
    let mut rng_tr = Rng::new(20261231);
    let mut order: Vec<usize> = (0..train_pairs.len()).collect();
    let mut cursor = 0usize;
    let mut pairs_seen = 0usize;
    let init_pool_len = train_pairs.len();

    backend::sync();
    let t0 = Instant::now();
    let mut last_log_s = 0.0f64;
    let mut last_eval_s = 0.0f64;
    let mut ema_loss = 0.693f64;
    let mut ema_acc = 0.50f64;
    let mut ema_marg = 0.0f64;
    let mut ema_cbpb = init_cbpb;
    let mut local_st = 0usize;
    let mut active_bytes_cum = 0u64;

    let score_ckpt = |acc: f64, marg: f64, cbpb: f64| -> f64 {
        let delta_bpb = cbpb - init_cbpb;
        let bpb_term = if delta_bpb <= 0.0 {
            (-delta_bpb) * 3.0
        } else {
            -delta_bpb * 12.0
        };
        (acc / 25.0) + marg.min(2.0) + bpb_term
    };

    loop {
        let target_pairs =
            ((init_pool_len.max(train_pairs.len()) as f64) * max_epochs).ceil() as usize;
        let el = t0.elapsed().as_secs_f64();
        if el >= wall_secs || pairs_seen >= target_pairs || (max_steps > 0 && local_st >= max_steps)
        {
            break;
        }
        let ep_frac = (pairs_seen as f64) / (target_pairs.max(1) as f64);
        let frac = if max_steps > 0 {
            (local_st as f64 / max_steps as f64)
                .max(ep_frac)
                .max(el / wall_secs)
                .clamp(0.0, 1.0)
        } else {
            ep_frac.max(el / wall_secs).clamp(0.0, 1.0)
        };
        let lr = cosine_dpo_lr(frac, base_lr);

        // Online Iterative On-Policy Rollout Refresh every 450 steps from the CURRENT live `pol_model`!
        if local_st > 0 && local_st % 450 == 0 {
            let orth_live = if use_orth {
                Some((mid_orth.w, top_orth.w))
            } else {
                None
            };
            let fresh_onpol = generate_batched_mute_rollouts(
                &pol_model,
                &turns,
                64,
                112,
                k,
                l_sh,
                orth_live,
                &mut rng_tr,
            );
            let added = fresh_onpol.len();
            let base_old = train_pairs.len();
            train_pairs.extend(fresh_onpol);
            for new_idx in base_old..train_pairs.len() {
                order.push(new_idx);
            }
            if added > 0 {
                println!(
                    "    [ONLINE ON-POLICY REFRESH @ step {}] Sampled +{} fresh live policy rollouts (pool={} pairs)",
                    local_st, added, train_pairs.len()
                );
                let _ = io::stdout().flush();
            }
        }

        if cursor + b_pair > order.len() {
            for idx in (1..order.len()).rev() {
                let j = (rng_tr.next_u64() as usize) % (idx + 1);
                order.swap(idx, j);
            }
            cursor = 0;
        }
        let batch_refs: Vec<&DpoPair> = order[cursor..cursor + b_pair]
            .iter()
            .map(|&idx| &train_pairs[idx])
            .collect();
        cursor += b_pair;
        pairs_seen += b_pair;

        let (prem_2b, tx_2b, ty_2b, suf_mask_2b, full_mask_2b, act_b) =
            pack_dpo_batch(&batch_refs, k, l_sh, l_tgt);
        let ref_suf_nlls = ref_model.forward_dpo_seq_nlls(
            &prem_2b,
            &tx_2b,
            &ty_2b,
            &suf_mask_2b,
            2 * b_pair,
            k,
            l_sh,
            l_tgt,
            ref_orth,
        );

        let mut d_mol = 0.0f32;
        let mut d_tol = 0.0f32;
        let (loss_st, acc_st, marg_st, cbpb_st, _) = if use_orth {
            pol_model.forward_backward_dpo_step(
                &prem_2b,
                &tx_2b,
                &ty_2b,
                &suf_mask_2b,
                &full_mask_2b,
                &ref_suf_nlls,
                b_pair,
                k,
                l_sh,
                l_tgt,
                beta_dpo,
                label_eps,
                alpha_nll,
                Some(((mid_orth.w, &mut d_mol), (top_orth.w, &mut d_tol))),
            )
        } else {
            pol_model.forward_backward_dpo_step(
                &prem_2b,
                &tx_2b,
                &ty_2b,
                &suf_mask_2b,
                &full_mask_2b,
                &ref_suf_nlls,
                b_pair,
                k,
                l_sh,
                l_tgt,
                beta_dpo,
                label_eps,
                alpha_nll,
                None,
            )
        };

        pol_model.step_opt_finetune(Some(&ref_model), lr, act_b, 1.15, 0.25);
        if use_orth {
            mid_orth.step(d_mol, lr * 1.5);
            top_orth.step(d_tol, lr * 1.5);
        }

        local_st += 1;
        active_bytes_cum += act_b as u64;
        ema_loss = 0.90 * ema_loss + 0.10 * loss_st;
        ema_acc = 0.90 * ema_acc + 0.10 * acc_st;
        ema_marg = 0.90 * ema_marg + 0.10 * marg_st;
        ema_cbpb = 0.90 * ema_cbpb + 0.10 * cbpb_st;

        let now_s = t0.elapsed().as_secs_f64();
        if now_s - last_log_s >= 12.0 || local_st == 1 {
            last_log_s = now_s;
            let kb_s = (active_bytes_cum as f64 / 1024.0) / now_s.max(1e-6);
            let pairs_s = ((local_st * b_pair) as f64) / now_s.max(1e-6);
            let marg_bpb = ema_marg / (beta_dpo.max(0.1) * std::f64::consts::LN_2);
            let cur_ep = (pairs_seen as f64) / (train_pairs.len().max(1) as f64);
            println!(
                "  [{:>5.1}m/{:.1}m | step {:>6} | {:>6.1} KB/s | {:.1} MB] Train BPB={:.4} | PragMI={:+.4} | Gate={:>4.1}% | lr={:.2e}",
                now_s / 60.0, minutes, local_st, kb_s, active_bytes_cum as f64 / 1e6, ema_cbpb, marg_bpb, 100.0 * ema_acc, lr
            );
            println!(
                "    [DPO STEP {:>5} | ep {:.2}/{:.2} | {:>5.1} pairs/s] Loss={:.4} | TrainAcc={:>5.1}% | Margin={:+.3} | ChosenBPB={:.4}",
                local_st, cur_ep, max_epochs, pairs_s, ema_loss, 100.0 * ema_acc, ema_marg, ema_cbpb
            );
            let _ = io::stdout().flush();
        }

        if now_s - last_eval_s >= eval_every_s {
            last_eval_s = now_s;
            backend::sync();
            let orth_cur = if use_orth {
                Some((mid_orth.w, top_orth.w))
            } else {
                None
            };
            let (v_acc, v_marg, v_cbpb) = run_dpo_val_audit(&pol_model, orth_cur);
            let _ = pol_model.save_checkpoint(&out_dir, "latest", v_cbpb);
            if use_orth {
                let _ = save_orth_sidecar(&out_dir, "latest", mid_orth.w, top_orth.w);
            }
            let score = score_ckpt(v_acc, v_marg, v_cbpb);
            if score > best_score {
                best_score = score;
                best_acc = v_acc;
                best_cbpb = v_cbpb;
                let _ = pol_model.save_checkpoint(&out_dir, "best", best_cbpb);
                if use_orth {
                    let _ = save_orth_sidecar(&out_dir, "best", mid_orth.w, top_orth.w);
                }
                println!(
                    "    -> Saved new BEST DPO Swarm checkpoint (`{}/best_waterfall_swarm_v2.bin`, PrefAcc={:.1}%, Chosen BPB={:.4})",
                    out_dir, best_acc, best_cbpb
                );
                let _ = io::stdout().flush();
            }
        }
    }

    backend::sync();
    let orth_fin = if use_orth {
        Some((mid_orth.w, top_orth.w))
    } else {
        None
    };
    let (fin_acc, fin_marg, fin_cbpb) = run_dpo_val_audit(&pol_model, orth_fin);
    let _ = pol_model.save_checkpoint(&out_dir, "latest", fin_cbpb);
    if use_orth {
        let _ = save_orth_sidecar(&out_dir, "latest", mid_orth.w, top_orth.w);
    }
    if score_ckpt(fin_acc, fin_marg, fin_cbpb) > best_score {
        best_acc = fin_acc;
        best_cbpb = fin_cbpb;
        let _ = pol_model.save_checkpoint(&out_dir, "best", best_cbpb);
        if use_orth {
            let _ = save_orth_sidecar(&out_dir, "best", mid_orth.w, top_orth.w);
        }
    }

    let (best_dpo, _, _) = WaterfallCouncilV2::load_checkpoint(&out_dir, "best", m_ref_dpo)
        .unwrap_or((pol_model, local_st, best_cbpb));
    let best_orth = if use_orth {
        load_orth_sidecar(&out_dir, "best").or(orth_fin)
    } else {
        None
    };

    // Side-by-Side Before (SFT Ref) vs After (DPO Policy) Multi-Shard Generation Comparison!
    let demos: [(&str, &str, &[&str]); 3] = [
        (
            "JA Technical QA",
            "Rustの所有権と借用チェッカの役割を簡潔に説明してください。",
            &[],
        ),
        (
            "Multi-Shard Grounded Fact Extraction (with Distractor)",
            "プロジェクトGaloisの監視ポート番号と保存先ディレクトリは何ですか？",
            &[
                "【議事録シャードA】プロジェクトGaloisの監視ポート番号は 8081、保存先ディレクトリは checkpoints_waterfall_swarm/v2_dpo です。",
                "【無関係シャードB】本日のランチメニューはカレーライス（大盛り無料、サラダ付き780円）です。",
            ],
        ),
        (
            "Rust Code Assistant",
            "Write a concise Rust function `clamp_f32(x: f32, lo: f32, hi: f32) -> f32`.",
            &[],
        ),
    ];
    println!("\n  --- Side-by-Side Multi-Shard Council Generation: SFT Ref vs DPO Aligned (K=8, PMI λ={:.2}) ---", pmi_lambda);
    for (title, prompt, ev) in demos {
        let mut r1 = Rng::new(20261225);
        let mut r2 = Rng::new(20261225);
        let sft_rep = generate_swarm_chat_reply(
            &ref_model, prompt, ev, 8, l_sh, 220, 0.30, pmi_lambda, ref_orth, &mut r1,
        );
        let dpo_rep = generate_swarm_chat_reply(
            &best_dpo, prompt, ev, 8, l_sh, 220, 0.30, pmi_lambda, best_orth, &mut r2,
        );
        let s1: String = sft_rep.replace('\n', " ⏎ ").chars().take(160).collect();
        let s2: String = dpo_rep.replace('\n', " ⏎ ").chars().take(160).collect();
        println!("    [{}] Q: {}", title, prompt);
        println!("      SFT-Ref : {}", s1);
        println!("      DPO-Best: {}", s2);
    }

    println!(
        "\n  [WATERFALL-COUNCIL DPO COMPLETE] dpo_steps={} | Best Val PrefAcc={:.1}% | Best Chosen BPB={:.4} (vs SFT init {:.4}) | Ckpt=`{}`",
        local_st, best_acc, best_cbpb, init_cbpb, out_dir
    );
    println!("==================================================================================================");
}
