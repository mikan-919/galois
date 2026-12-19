#[allow(unused_imports)]
use super::*;

// =============================================================================
// 16. Subcommand 6: `arena-scaling` (37.5M -> 102M -> 260M 3-Point Scaling Law)
// =============================================================================

pub(crate) fn load_large_nonrepeating_corpus() -> MultilingualCorpus {
    let tok =
        BpeTokenizer::load_from_json("data/tokenizer_ja.json").expect("load tokenizer_ja.json");
    let vocab_bpe = tok.vocab_size();
    let en_train = to_valid_utf8(&read_bytes_slice(
        "/home/nixos/.hyph/data/train.bin",
        0,
        48 * 1024 * 1024,
    ));
    let en_val = to_valid_utf8(&read_bytes_slice(
        "/home/nixos/.hyph/data/val.bin",
        0,
        1024 * 1024,
    ));
    let (ja_train, ja_val) = load_ja_utf8_split("data/val_ja.bin", &tok);

    let mut code_train = String::new();
    for dir in ["src", "kernels"] {
        if let Ok(entries) = fs::read_dir(dir) {
            let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for p in paths {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname == "bpe.rs" || fname == "hnet_arena.rs" || fname == "icenet.rs" {
                    continue;
                }
                if (fname.ends_with(".rs") || fname.ends_with(".cu")) && p.is_file() {
                    if let Ok(s) = fs::read_to_string(&p) {
                        code_train.push_str(&s);
                        code_train.push('\n');
                    }
                }
            }
        }
    }
    let mut code_val = String::new();
    for p in ["src/bpe.rs", "src/hnet_arena.rs"] {
        if let Ok(s) = fs::read_to_string(p) {
            code_val.push_str(&s);
            code_val.push('\n');
        }
    }

    let en_bpe = tok.encode(&en_train);
    let ja_bpe = tok.encode(&ja_train);
    let cd_bpe = tok.encode(&code_train);
    let en_bpt = en_train.len() as f64 / en_bpe.len().max(1) as f64;
    let ja_bpt = ja_train.len() as f64 / ja_bpe.len().max(1) as f64;
    let cd_bpt = code_train.len() as f64 / cd_bpe.len().max(1) as f64;
    let mean_bpt = 0.50 * en_bpt + 0.30 * ja_bpt + 0.20 * cd_bpt;

    let mut raw_wins = Vec::new();
    raw_wins.extend(slice_strided_windows(&en_val, DomainTag::En, 8, 1792));
    raw_wins.extend(slice_strided_windows(&ja_val, DomainTag::Ja, 6, 1792));
    raw_wins.extend(slice_strided_windows(&code_val, DomainTag::Code, 4, 1792));
    let clean_wins: Vec<BpeValWin> = raw_wins.iter().map(|w| make_bpe_val_win(w, &tok)).collect();

    let mut typo_rng = Rng::new(314159);
    let mut typo_wins: Vec<BpeValWin> = Vec::new();
    for idx in [0usize, 1, 8, 9, 14, 15] {
        if idx < raw_wins.len() {
            let p_txt = inject_realistic_typos(&raw_wins[idx].text, &mut typo_rng);
            let p_raw: Vec<usize> = p_txt.as_bytes().iter().map(|&b| b as usize).collect();
            let dw = DomainWindow {
                domain: raw_wins[idx].domain,
                text: p_txt,
                raw_bytes: p_raw,
            };
            typo_wins.push(make_bpe_val_win(&dw, &tok));
        }
    }

    let mut nrng = Rng::new(77777);
    let mut bin_noise_probe = vec![0usize; 1024];
    for slot in &mut bin_noise_probe {
        *slot = (nrng.next_u64() as usize) & 0xFF;
    }
    let b64_noise_probe = vec![b'A' as usize; 1024];

    MultilingualCorpus {
        tok,
        vocab_bpe,
        en_train,
        ja_train,
        code_train,
        en_bpe,
        ja_bpe,
        cd_bpe,
        en_bpt,
        ja_bpt,
        cd_bpt,
        mean_bpt,
        clean_wins,
        typo_wins,
        bin_noise_probe,
        b64_noise_probe,
    }
}

pub fn run_arena_scaling(args: &[String]) {
    let mut time_scale: f64 = 1.0;
    let mut iso_mb_target: f64 = 2.80;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--time-scale" if i + 1 < args.len() => {
                time_scale = args[i + 1].parse().unwrap_or(1.0);
                i += 2;
            }
            "--iso-mb" if i + 1 < args.len() => {
                iso_mb_target = args[i + 1].parse().unwrap_or(2.80);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    println!("==========================================================================================");
    println!(
        "  EXP 5: 3-POINT SCALING LAW ARENA (~37.5M -> ~102M -> ~260M | Iso-Data & Iso-Wall-Clock)"
    );
    println!(
        "  Iso-Data Checkpoint: {:.2} MB | Compute Budgets: 60s / 100s / 180s (x{:.2})",
        iso_mb_target, time_scale
    );
    println!("==========================================================================================");

    let corp = load_large_nonrepeating_corpus();
    println!(
        "  Corpus Loaded: EN={:.1}MB, JA={:.2}MB, Rust+CUDA={:.2}MB | BPE mean={:.2}B/tok",
        corp.en_train.len() as f64 / 1e6,
        corp.ja_train.len() as f64 / 1e6,
        corp.code_train.len() as f64 / 1e6,
        corp.mean_bpt
    );

    let batch = 4usize;
    let byte_seq = 1024usize;
    let bpe_seq = ((((byte_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let iso_bytes_target = iso_mb_target * 1e6;

    // 3 Matched Iso-Parameter Tiers (all 256-multiple Tensor Core widths, head_dim = 64!)
    struct TierCfg {
        tier_label: &'static str,
        seconds: f64,
        lr: f32,
        bpe_dim: usize,
        bpe_heads: usize,
        bpe_layers: usize,
        ice_d_local: usize,
        ice_d_trunk: usize,
        ice_heads: usize,
        ice_n_trunk: usize,
    }

    let tiers = [
        TierCfg {
            tier_label: "37.5M",
            seconds: 60.0 * time_scale,
            lr: 6.0e-4,
            bpe_dim: 512,
            bpe_heads: 8,
            bpe_layers: 8,
            ice_d_local: 384,
            ice_d_trunk: 768,
            ice_heads: 12,
            ice_n_trunk: 3,
        },
        TierCfg {
            tier_label: "102M",
            seconds: 100.0 * time_scale,
            lr: 5.0e-4,
            bpe_dim: 768,
            bpe_heads: 12,
            bpe_layers: 13,
            ice_d_local: 384,
            ice_d_trunk: 1024,
            ice_heads: 16,
            ice_n_trunk: 8,
        },
        TierCfg {
            tier_label: "260M",
            seconds: 180.0 * time_scale,
            lr: 4.2e-4,
            bpe_dim: 1024,
            bpe_heads: 16,
            bpe_layers: 22,
            ice_d_local: 384,
            ice_d_trunk: 1280,
            ice_heads: 20,
            ice_n_trunk: 15,
        },
    ];

    #[allow(dead_code)]
    struct ScaleRow {
        tier: String,
        arch: String,
        params: usize,
        trunk_pct: f64,
        steps: usize,
        mb_seen: f64,
        kb_s: f64,
        state_mb: f64,
        iso_data_bpb: f64,
        end_bpb: f64,
        end_en: f64,
        end_ja: f64,
        end_code: f64,
        end_typo: f64,
        gran: String,
    }

    let mut all_rows: Vec<ScaleRow> = Vec::new();
    let mut json_rows: Vec<String> = Vec::new();

    for tier in &tiers {
        println!(
            "\n  --- TIER {} (Wall-Clock = {:.0}s/model, LR = {:.1e}) ---",
            tier.tier_label, tier.seconds, tier.lr
        );

        // 1. BPE-32K
        {
            let mut tr = BpeBaselineTrainer::new(
                corp.vocab_bpe,
                tier.bpe_dim,
                tier.bpe_heads,
                tier.bpe_layers,
                TrunkArch::FullCausalDtpr,
                42,
            );
            let params = tr.num_params();
            let emb_p = corp.vocab_bpe * tier.bpe_dim;
            let trunk_pct = 100.0 * ((params - emb_p) as f64) / (params as f64);

            let mut rng = Rng::new(2026);
            let mut x_b = vec![0usize; batch * bpe_seq];
            let mut y_b = vec![0usize; batch * bpe_seq];
            let mut active_secs = 0.0f64;
            let mut steps = 0usize;
            let mut bytes_equiv = 0.0f64;
            let mut iso_bpb: Option<f64> = None;

            while active_secs < tier.seconds {
                let t_st = Instant::now();
                let frac = (active_secs / tier.seconds).clamp(0.0, 1.0);
                for bi in 0..batch {
                    let pick = (rng.next_u64() % 100) as usize;
                    let (src_ids, bpt) = if pick < 50 {
                        (&corp.en_bpe, corp.en_bpt)
                    } else if pick < 80 {
                        (&corp.ja_bpe, corp.ja_bpt)
                    } else {
                        (&corp.cd_bpe, corp.cd_bpt)
                    };
                    let off = (rng.next_u64() as usize) % src_ids.len().saturating_sub(bpe_seq + 2);
                    let dst = bi * bpe_seq;
                    x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                    y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
                    bytes_equiv += (bpe_seq as f64) * bpt;
                }
                tr.zero_grad();
                tr.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
                tr.step_opt(cosine_lr_time(frac, tier.lr), 0.05, 1.0, 1.0);
                steps += 1;
                if steps % 8 == 0
                    || (iso_bpb.is_none() && bytes_equiv >= iso_bytes_target)
                    || active_secs + 0.2 >= tier.seconds
                {
                    backend::sync();
                }
                active_secs += t_st.elapsed().as_secs_f64();

                if iso_bpb.is_none() && bytes_equiv >= iso_bytes_target {
                    backend::sync();
                    iso_bpb = Some(eval_bpe_full(&tr, &corp).bpb_all);
                }
            }
            backend::sync();
            let m = eval_bpe_full(&tr, &corp);
            let iso_val = iso_bpb.unwrap_or(m.bpb_all);
            let kb_s = bytes_equiv / (1024.0 * active_secs.max(1e-6));
            let state_mb = tr.active_state_kv_bytes(bpe_seq * 8) as f64 / (1024.0 * 1024.0); // @ 8K bytes
            let arch_name = format!("BPE-32K ({}L {}d)", tier.bpe_layers, tier.bpe_dim);
            println!(
                "  [{:<26}] {:>6.2}M (Trunk {:>4.1}%) | {:>4} st ({:>4.2}MB, {:>5.1} KB/s) | IsoData={:.4} | WallClk={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                arch_name, params as f64 / 1e6, trunk_pct, steps, bytes_equiv / 1e6, kb_s,
                iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
            );
            json_rows.push(format!(
                "    {{\"tier\": \"{}\", \"arch\": \"{}\", \"params\": {}, \"trunk_pct\": {:.2}, \"steps\": {}, \"mb_seen\": {:.3}, \"kb_s\": {:.2}, \"state_8k_mb\": {:.3}, \"iso_data_bpb\": {:.5}, \"wall_bpb\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                tier.tier_label, arch_name, params, trunk_pct, steps, bytes_equiv / 1e6, kb_s, state_mb,
                iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
            ));
            all_rows.push(ScaleRow {
                tier: tier.tier_label.into(),
                arch: arch_name,
                params,
                trunk_pct,
                steps,
                mb_seen: bytes_equiv / 1e6,
                kb_s,
                state_mb,
                iso_data_bpb: iso_val,
                end_bpb: m.bpb_all,
                end_en: m.bpb_en,
                end_ja: m.bpb_ja,
                end_code: m.bpb_code,
                end_typo: m.bpb_typo,
                gran: format!("{:.2}B (static)", corp.mean_bpt),
            });
        }

        // 2 & 3. ICENet-1 O(1) & ICENet-2 O(1)
        for (tag, mode) in [
            (
                "ICENet-1 O(1)",
                IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            ),
            (
                "ICENet-2 O(1)",
                IceRouteMode::Auto2StageIso {
                    h1_bits: 3.4,
                    h2_bits: 7.8,
                },
            ),
        ] {
            let mut tr = IceNetTrainer::new_with_depth(
                tier.ice_d_local,
                tier.ice_d_trunk,
                tier.ice_n_trunk,
                tier.ice_heads,
                64,
                mode,
                TrunkArch::ConstantMesDtpr,
                false,
                42,
            )
            .with_utf8_dfa(true);
            let params = tr.num_params();
            let trunk_p: usize = tr.trunk_blocks.iter().map(|b| b.num_params()).sum();
            let trunk_pct = 100.0 * (trunk_p as f64) / (params as f64);

            let mut rng = Rng::new(2026);
            let mut x_batch = vec![0usize; batch * byte_seq];
            let mut y_batch = vec![0usize; batch * byte_seq];
            let mut active_secs = 0.0f64;
            let mut steps = 0usize;
            let mut bytes_seen = 0usize;
            let mut iso_bpb: Option<f64> = None;

            while active_secs < tier.seconds {
                let t_st = Instant::now();
                let frac = (active_secs / tier.seconds).clamp(0.0, 1.0);
                for bi in 0..batch {
                    let pick = (rng.next_u64() % 100) as usize;
                    let src = if pick < 50 {
                        en_tr
                    } else if pick < 80 {
                        ja_tr
                    } else {
                        cd_tr
                    };
                    let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                    let dst = bi * byte_seq;
                    for j in 0..byte_seq {
                        x_batch[dst + j] = src[off + j] as usize;
                        y_batch[dst + j] = src[off + j + 1] as usize;
                    }
                }
                tr.zero_grad();
                tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
                tr.step_opt(cosine_lr_time(frac, tier.lr), 0.05, 1.0, 1.0);
                steps += 1;
                bytes_seen += batch * byte_seq;
                if steps % 8 == 0
                    || (iso_bpb.is_none() && (bytes_seen as f64) >= iso_bytes_target)
                    || active_secs + 0.2 >= tier.seconds
                {
                    backend::sync();
                }
                active_secs += t_st.elapsed().as_secs_f64();

                if iso_bpb.is_none() && (bytes_seen as f64) >= iso_bytes_target {
                    backend::sync();
                    iso_bpb = Some(eval_icenet_full(&tr, &corp).bpb_all);
                }
            }
            backend::sync();
            let m = eval_icenet_full(&tr, &corp);
            let iso_val = iso_bpb.unwrap_or(m.bpb_all);
            let kb_s = (bytes_seen as f64) / (1024.0 * active_secs.max(1e-6));
            let state_mb =
                tr.active_state_kv_bytes(8192, m.c1_en, m.c2_all) as f64 / (1024.0 * 1024.0);
            let arch_name = format!("{} ({}L {}d)", tag, tier.ice_n_trunk, tier.ice_d_trunk);
            let gran = if mode.is_two_stage() {
                format!("{:.2}->{:.2}B", m.c1_en, m.c2_all)
            } else {
                format!("{:.2}B (auto)", m.c1_en)
            };
            println!(
                "  [{:<26}] {:>6.2}M (Trunk {:>4.1}%) | {:>4} st ({:>4.2}MB, {:>5.1} KB/s) | IsoData={:.4} | WallClk={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | {}",
                arch_name, params as f64 / 1e6, trunk_pct, steps, bytes_seen as f64 / 1e6, kb_s,
                iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, gran
            );
            json_rows.push(format!(
                "    {{\"tier\": \"{}\", \"arch\": \"{}\", \"params\": {}, \"trunk_pct\": {:.2}, \"steps\": {}, \"mb_seen\": {:.3}, \"kb_s\": {:.2}, \"state_8k_mb\": {:.3}, \"iso_data_bpb\": {:.5}, \"wall_bpb\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}, \"c1_en\": {:.3}, \"c2_all\": {:.3}}}",
                tier.tier_label, arch_name, params, trunk_pct, steps, bytes_seen as f64 / 1e6, kb_s, state_mb,
                iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c2_all
            ));
            all_rows.push(ScaleRow {
                tier: tier.tier_label.into(),
                arch: arch_name,
                params,
                trunk_pct,
                steps,
                mb_seen: bytes_seen as f64 / 1e6,
                kb_s,
                state_mb,
                iso_data_bpb: iso_val,
                end_bpb: m.bpb_all,
                end_en: m.bpb_en,
                end_ja: m.bpb_ja,
                end_code: m.bpb_code,
                end_typo: m.bpb_typo,
                gran,
            });
        }
    }

    println!("\n==========================================================================================");
    println!("  3-POINT SCALING LAW SUMMARY (~37.5M -> ~102M -> ~260M | Iso-Param & Constant 384d Shell)");
    println!(
        "  {:<6} | {:<26} | {:>7} | {:>6} | {:>6} | {:>8} | {:>8} | {:>7} | {:>7}",
        "Tier",
        "Architecture",
        "Params",
        "Trk%",
        "KB/s",
        "Iso2.8MB",
        "WallBPB",
        "JA_BPB",
        "Cod_BPB"
    );
    for r in &all_rows {
        println!(
            "  {:<6} | {:<26} | {:>6.2}M | {:>5.1}% | {:>6.1} | {:>8.4} | {:>8.4} | {:>7.4} | {:>7.4}",
            r.tier, r.arch, r.params as f64 / 1e6, r.trunk_pct, r.kb_s, r.iso_data_bpb, r.end_bpb, r.end_ja, r.end_code
        );
    }

    let _ = fs::create_dir_all("experiments/icenet_paper");
    let j = format!(
        "{{\n  \"experiment\": \"arena_scaling_37m_102m_260m\",\n  \"iso_mb_target\": {:.2},\n  \"rows\": [\n{}\n  ]\n}}\n",
        iso_mb_target, json_rows.join(",\n")
    );
    fs::write("experiments/icenet_paper/exp5_scaling_laws.json", j).expect("write exp5 json");
    println!("  Saved -> experiments/icenet_paper/exp5_scaling_laws.json");
}

pub fn run_scaling_fix() {
    println!("==========================================================================================");
    println!("  EXP 5B: SCALE-INVARIANT ICENet-1 O(1) (Decoupled Router Warmup + Matched H*=4.5b)");
    println!("==========================================================================================");
    let corp = load_large_nonrepeating_corpus();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let iso_bytes_target = 2.80e6f64;

    let tiers = [
        (
            "37.5M", 60.0f64, 6.0e-4f32, 384usize, 768usize, 12usize, 3usize,
        ),
        (
            "102M", 100.0f64, 5.0e-4f32, 384usize, 1024usize, 16usize, 8usize,
        ),
        (
            "260M", 180.0f64, 4.2e-4f32, 384usize, 1280usize, 20usize, 15usize,
        ),
    ];

    let mut jrows = Vec::new();
    for &(tier_lbl, seconds, lr, dl, dt, nh, nt) in &tiers {
        let mut tr = IceNetTrainer::new_with_depth(
            dl,
            dt,
            nt,
            nh,
            64,
            IceRouteMode::Auto1StageIso { h1_bits: 4.5 },
            TrunkArch::ConstantMesDtpr,
            false,
            42,
        )
        .with_utf8_dfa(true)
        .with_decoupled_aux(true);
        let params = tr.num_params();
        let trunk_p: usize = tr.trunk_blocks.iter().map(|b| b.num_params()).sum();
        let trunk_pct = 100.0 * (trunk_p as f64) / (params as f64);

        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let mut active_secs = 0.0f64;
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;
        let mut iso_bpb: Option<f64> = None;

        while active_secs < seconds {
            let t_st = Instant::now();
            let frac = (active_secs / seconds).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 {
                    en_tr
                } else if pick < 80 {
                    ja_tr
                } else {
                    cd_tr
                };
                let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = src[off + j] as usize;
                    y_batch[dst + j] = src[off + j + 1] as usize;
                }
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
            if steps % 8 == 0
                || (iso_bpb.is_none() && (bytes_seen as f64) >= iso_bytes_target)
                || active_secs + 0.2 >= seconds
            {
                backend::sync();
            }
            active_secs += t_st.elapsed().as_secs_f64();

            if iso_bpb.is_none() && (bytes_seen as f64) >= iso_bytes_target {
                backend::sync();
                iso_bpb = Some(eval_icenet_full(&tr, &corp).bpb_all);
            }
        }
        backend::sync();
        let m = eval_icenet_full(&tr, &corp);
        let iso_val = iso_bpb.unwrap_or(m.bpb_all);
        let kb_s = (bytes_seen as f64) / (1024.0 * active_secs.max(1e-6));
        let state_mb = tr.active_state_kv_bytes(8192, m.c1_en, m.c2_all) as f64 / (1024.0 * 1024.0);
        println!(
            "  [{} | ICENet-Scale ({}L {}d)] {:>6.2}M (Trk {:>4.1}%) | {:>4} st ({:>4.2}MB, {:>5.1} KB/s) | Iso2.8MB={:.4} | WallClk={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | EN={:.2}B JA={:.2}B Cod={:.2}B",
            tier_lbl, nt, dt, params as f64 / 1e6, trunk_pct, steps, bytes_seen as f64 / 1e6, kb_s,
            iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
        );
        jrows.push(format!(
            "    {{\"tier\": \"{}\", \"arch\": \"ICENet-1-Scale O(1) ({}L {}d, H*=4.5b+DecAux)\", \"params\": {}, \"trunk_pct\": {:.2}, \"steps\": {}, \"mb_seen\": {:.3}, \"kb_s\": {:.2}, \"state_8k_mb\": {:.3}, \"iso_data_bpb\": {:.5}, \"wall_bpb\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}, \"c1_en\": {:.3}, \"c1_ja\": {:.3}, \"c1_code\": {:.3}}}",
            tier_lbl, nt, dt, params, trunk_pct, steps, bytes_seen as f64 / 1e6, kb_s, state_mb,
            iso_val, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
        ));
    }
    let j = format!(
        "{{\n  \"experiment\": \"scaling_fix_decoupled_aux_h4b5\",\n  \"rows\": [\n{}\n  ]\n}}\n",
        jrows.join(",\n")
    );
    fs::write("experiments/icenet_paper/exp5b_scaling_fix.json", j).expect("write exp5b json");
    println!("  Saved -> experiments/icenet_paper/exp5b_scaling_fix.json");
}

pub fn run_iso_260m() {
    println!("==========================================================================================");
    println!("  EXP 5C: EXACT 2.80 MB ISO-DATA CHECKPOINT AT 260M (684 steps = 2,801,664 bytes)");
    println!("==========================================================================================");
    let corp = load_large_nonrepeating_corpus();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let target_steps = 684usize; // 684 * 4096 = 2,801,664 bytes (~2.802 MB)
    let lr = 4.2e-4f32;

    let mut tr = IceNetTrainer::new_with_depth(
        384,
        1280,
        15,
        20,
        64,
        IceRouteMode::Auto1StageIso { h1_bits: 4.5 },
        TrunkArch::ConstantMesDtpr,
        false,
        42,
    )
    .with_utf8_dfa(true)
    .with_decoupled_aux(true);
    let params = tr.num_params();
    let mut rng = Rng::new(2026);
    let mut x_batch = vec![0usize; batch * byte_seq];
    let mut y_batch = vec![0usize; batch * byte_seq];
    let t0 = Instant::now();

    for step in 0..target_steps {
        let frac = (step as f64 / target_steps as f64).clamp(0.0, 1.0);
        for bi in 0..batch {
            let pick = (rng.next_u64() % 100) as usize;
            let src = if pick < 50 {
                en_tr
            } else if pick < 80 {
                ja_tr
            } else {
                cd_tr
            };
            let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
            let dst = bi * byte_seq;
            for j in 0..byte_seq {
                x_batch[dst + j] = src[off + j] as usize;
                y_batch[dst + j] = src[off + j + 1] as usize;
            }
        }
        tr.zero_grad();
        tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
        tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
    }
    backend::sync();
    let elapsed = t0.elapsed().as_secs_f64();
    let bytes_seen = target_steps * batch * byte_seq;
    let kb_s = (bytes_seen as f64) / (1024.0 * elapsed.max(1e-6));
    let m = eval_icenet_full(&tr, &corp);
    println!(
        "  [260M Iso-2.80MB | ICENet-1-Scale (15L 1280d)] {:.2}M | {} st ({:.3}MB in {:.1}s, {:.2} KB/s) | BPB All={:.5} (EN={:.5} JA={:.5} Rust={:.5} Typo={:.5}) | EN={:.2}B JA={:.2}B Cod={:.2}B",
        params as f64 / 1e6, target_steps, bytes_seen as f64 / 1e6, elapsed, kb_s,
        m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
    );
    let j = format!(
        "{{\n  \"experiment\": \"iso_260m_2p8mb\",\n  \"params\": {},\n  \"steps\": {},\n  \"mb_seen\": {:.3},\n  \"elapsed_s\": {:.2},\n  \"kb_s\": {:.2},\n  \"iso_2p8mb_bpb\": {:.5},\n  \"bpb_en\": {:.5},\n  \"bpb_ja\": {:.5},\n  \"bpb_code\": {:.5},\n  \"bpb_typo\": {:.5},\n  \"c1_en\": {:.3},\n  \"c1_ja\": {:.3},\n  \"c1_code\": {:.3}\n}}\n",
        params, target_steps, bytes_seen as f64 / 1e6, elapsed, kb_s,
        m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
    );
    fs::write("experiments/icenet_paper/exp5c_iso260m.json", j).expect("write exp5c json");
    println!("  Saved -> experiments/icenet_paper/exp5c_iso260m.json");
}

pub fn run_scaling_v2() {
    use std::io::Write;
    println!("==========================================================================================");
    println!(
        "  EXP 5D: ASYMMETRIC 4-SLOT 2L DECODER & SYMMETRIC HOURGLASS (37.5M -> 102M -> 260M)"
    );
    println!("  Both Exact 2.80 MB Per-Domain Iso-Data AND Equal Wall-Clock (60s / 100s / 180s)");
    println!("==========================================================================================");
    let corp = load_large_nonrepeating_corpus();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let bpe_seq = ((((byte_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let iso_bytes_target = 2.80e6f64;

    // 1. Capture exact BPE-32K Per-Domain Iso-2.80MB baselines at 37.5M & 102M (~78s total; 260M BPE already at 2.88MB in 180s)
    let mut jrows = Vec::new();
    for &(tier_lbl, seconds, lr, bpe_d, bpe_h, bpe_l) in &[
        ("37.5M", 60.0f64, 6.0e-4f32, 512usize, 8usize, 8usize),
        ("102M", 100.0f64, 5.0e-4f32, 768usize, 12usize, 13usize),
    ] {
        let mut tr = BpeBaselineTrainer::new(
            corp.vocab_bpe,
            bpe_d,
            bpe_h,
            bpe_l,
            TrunkArch::FullCausalDtpr,
            42,
        );
        let params = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];
        let mut active_secs = 0.0f64;
        let mut steps = 0usize;
        let mut bytes_equiv = 0.0f64;
        while bytes_equiv < iso_bytes_target {
            let t_st = Instant::now();
            let frac = (active_secs / seconds).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let (src_ids, bpt) = if pick < 50 {
                    (&corp.en_bpe, corp.en_bpt)
                } else if pick < 80 {
                    (&corp.ja_bpe, corp.ja_bpt)
                } else {
                    (&corp.cd_bpe, corp.cd_bpt)
                };
                let off = (rng.next_u64() as usize) % src_ids.len().saturating_sub(bpe_seq + 2);
                let dst = bi * bpe_seq;
                x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
                bytes_equiv += (bpe_seq as f64) * bpt;
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            if steps % 8 == 0 || bytes_equiv >= iso_bytes_target {
                backend::sync();
            }
            active_secs += t_st.elapsed().as_secs_f64();
        }
        backend::sync();
        let m = eval_bpe_full(&tr, &corp);
        println!(
            "  [{} | BPE-32K Iso-2.80MB ({}L {}d)] {:>6.2}M | {:>4} st ({:.2}MB in {:.1}s) | IsoAll={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
            tier_lbl, bpe_l, bpe_d, params as f64 / 1e6, steps, bytes_equiv / 1e6, active_secs,
            m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
        );
        let _ = std::io::stdout().flush();
        jrows.push(format!(
            "    {{\"tier\": \"{}\", \"arch\": \"BPE-32K ({}L {}d) Iso-2.8MB\", \"params\": {}, \"iso_all\": {:.5}, \"iso_en\": {:.5}, \"iso_ja\": {:.5}, \"iso_code\": {:.5}, \"iso_typo\": {:.5}}}",
            tier_lbl, bpe_l, bpe_d, params, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
        ));
    }

    // 2. Run ICENet-v2 (1-Stage + 4Slot + 2Dec) and ICENet-HG (Hourglass M1->M2->M1 + 4Slot + 2Dec) across 37.5M, 102M, 260M
    let tiers = [
        (
            "37.5M",
            60.0f64,
            6.0e-4f32,
            384usize,
            768usize,
            12usize,
            4usize,
            (1usize, 1usize),
        ),
        (
            "102M",
            100.0f64,
            5.0e-4f32,
            384usize,
            1024usize,
            16usize,
            8usize,
            (2usize, 2usize),
        ),
        (
            "260M",
            180.0f64,
            4.2e-4f32,
            384usize,
            1280usize,
            20usize,
            15usize,
            (2usize, 2usize),
        ),
    ];

    for &(tier_lbl, seconds, lr, dl, dt, nh, nt, hg_fb) in &tiers {
        println!(
            "\n  --- TIER {} (Wall-Clock = {:.0}s, Iso-Data = 2.80 MB) ---",
            tier_lbl, seconds
        );
        for &(v_idx, v_name) in &[
            (0usize, "ICENet-v2 (4Slot+2Dec)"),
            (1usize, "ICENet-HG (Hourglass+4Slot+2Dec)"),
        ] {
            let mut tr = if v_idx == 0 {
                IceNetTrainer::new_configured(
                    dl,
                    dt,
                    nt,
                    nh,
                    64,
                    4,
                    2,
                    65536,
                    None,
                    IceRouteMode::Auto1StageIso { h1_bits: 4.3 },
                    TrunkArch::ConstantMesDtpr,
                    false,
                    42,
                )
                .with_utf8_dfa(true)
                .with_decoupled_aux(true)
            } else {
                IceNetTrainer::new_configured(
                    dl,
                    dt,
                    nt,
                    nh,
                    64,
                    4,
                    2,
                    65536,
                    Some(hg_fb),
                    IceRouteMode::Auto2StageIso {
                        h1_bits: 4.2,
                        h2_bits: 7.2,
                    },
                    TrunkArch::ConstantMesDtpr,
                    false,
                    42,
                )
                .with_utf8_dfa(true)
                .with_decoupled_aux(true)
            };

            let params = tr.num_params();
            let trunk_p: usize = tr.trunk_blocks.iter().map(|b| b.num_params()).sum();
            let trunk_pct = 100.0 * (trunk_p as f64) / (params as f64);

            let mut rng = Rng::new(2026);
            let mut x_batch = vec![0usize; batch * byte_seq];
            let mut y_batch = vec![0usize; batch * byte_seq];
            let mut active_secs = 0.0f64;
            let mut steps = 0usize;
            let mut bytes_seen = 0usize;

            let mut iso_m: Option<FullEvalMetrics> = None;
            let mut wall_m: Option<(FullEvalMetrics, usize, f64, f64)> = None;

            while iso_m.is_none() || wall_m.is_none() {
                let t_st = Instant::now();
                let cur_lr = if active_secs <= seconds {
                    let frac = (active_secs / seconds).clamp(0.0, 1.0);
                    cosine_lr_time(frac, lr)
                } else {
                    lr * 0.18
                };
                for bi in 0..batch {
                    let pick = (rng.next_u64() % 100) as usize;
                    let src = if pick < 50 {
                        en_tr
                    } else if pick < 80 {
                        ja_tr
                    } else {
                        cd_tr
                    };
                    let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                    let dst = bi * byte_seq;
                    for j in 0..byte_seq {
                        x_batch[dst + j] = src[off + j] as usize;
                        y_batch[dst + j] = src[off + j + 1] as usize;
                    }
                }
                tr.zero_grad();
                tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
                tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
                steps += 1;
                bytes_seen += batch * byte_seq;
                if steps % 8 == 0
                    || (iso_m.is_none() && (bytes_seen as f64) >= iso_bytes_target)
                    || (wall_m.is_none() && active_secs + 0.25 >= seconds)
                {
                    backend::sync();
                }
                active_secs += t_st.elapsed().as_secs_f64();

                if iso_m.is_none() && (bytes_seen as f64) >= iso_bytes_target {
                    backend::sync();
                    iso_m = Some(eval_icenet_full(&tr, &corp));
                }
                if wall_m.is_none() && active_secs >= seconds {
                    backend::sync();
                    let kb_s = (bytes_seen as f64) / (1024.0 * active_secs.max(1e-6));
                    let mb = (bytes_seen as f64) / 1e6;
                    wall_m = Some((eval_icenet_full(&tr, &corp), steps, mb, kb_s));
                }
            }

            let im = iso_m.unwrap();
            let (wm, w_steps, w_mb, w_kbs) = wall_m.unwrap();
            let state_mb =
                tr.active_state_kv_bytes(8192, wm.c1_en, wm.c2_all) as f64 / (1024.0 * 1024.0);
            let gran = if v_idx == 1 {
                format!(
                    "EN={:.2}B JA={:.2}B -> M2={:.2}B",
                    wm.c1_en, wm.c1_ja, wm.c2_all
                )
            } else {
                format!(
                    "EN={:.2}B JA={:.2}B Cod={:.2}B",
                    wm.c1_en, wm.c1_ja, wm.c1_code
                )
            };
            println!(
                "  [{} | {} ({}L {}d)] {:>6.2}M (Trk {:>4.1}%, KV@8K={:.2}MiB) | {:>4}st ({:.2}MB, {:>5.1} KB/s)\n    -> Iso2.8MB: All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})\n    -> WallClk : All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | {}",
                tier_lbl, v_name, nt, dt, params as f64 / 1e6, trunk_pct, state_mb, w_steps, w_mb, w_kbs,
                im.bpb_all, im.bpb_en, im.bpb_ja, im.bpb_code, im.bpb_typo,
                wm.bpb_all, wm.bpb_en, wm.bpb_ja, wm.bpb_code, wm.bpb_typo, gran
            );
            let _ = std::io::stdout().flush();
            jrows.push(format!(
                "    {{\"tier\": \"{}\", \"arch\": \"{} ({}L {}d)\", \"params\": {}, \"trunk_pct\": {:.2}, \"state_8k_mb\": {:.3}, \"wall_steps\": {}, \"wall_mb\": {:.3}, \"kb_s\": {:.2}, \"iso_all\": {:.5}, \"iso_en\": {:.5}, \"iso_ja\": {:.5}, \"iso_code\": {:.5}, \"iso_typo\": {:.5}, \"wall_all\": {:.5}, \"wall_en\": {:.5}, \"wall_ja\": {:.5}, \"wall_code\": {:.5}, \"wall_typo\": {:.5}, \"c1_en\": {:.3}, \"c1_ja\": {:.3}, \"c1_code\": {:.3}, \"c2_all\": {:.3}}}",
                tier_lbl, v_name, nt, dt, params, trunk_pct, state_mb, w_steps, w_mb, w_kbs,
                im.bpb_all, im.bpb_en, im.bpb_ja, im.bpb_code, im.bpb_typo,
                wm.bpb_all, wm.bpb_en, wm.bpb_ja, wm.bpb_code, wm.bpb_typo,
                wm.c1_en, wm.c1_ja, wm.c1_code, wm.c2_all
            ));
        }
    }

    let j = format!(
        "{{\n  \"experiment\": \"scaling_v2_4slot_2dec_hourglass\",\n  \"rows\": [\n{}\n  ]\n}}\n",
        jrows.join(",\n")
    );
    fs::write("experiments/icenet_paper/exp5d_scaling_v2.json", j).expect("write exp5d json");
    println!("  Saved -> experiments/icenet_paper/exp5d_scaling_v2.json");
}

pub fn run_scaling_adaptive() {
    use std::io::Write;
    println!("==========================================================================================");
    println!(
        "  EXP 5E: SCALE-ADAPTIVE PATCH GROWTH H*(N) + 4-SLOT DECHUNK + 131K ENGRAM (102M & 260M)"
    );
    println!("==========================================================================================");
    let corp = load_large_nonrepeating_corpus();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let iso_bytes_target = 2.80e6f64;

    // Test Scale-Adaptive H*(N) with 4-Slot Dechunk (`k_slots=4`), fast 1-Layer Decoder (`n_dec=1`), and full `131,072` UTF-8 Engram:
    // - 102M: 8L 1024d (103.94M), H* = 5.4 bits, 100s
    // - 260M: 14L 1280d (245.71M < 260.28M BPE-32K!), H* = 6.1 bits, 180s
    let configs = [
        (
            "102M", 100.0f64, 5.2e-4f32, 384usize, 1024usize, 16usize, 8usize, 5.4f32,
        ),
        (
            "260M", 180.0f64, 4.8e-4f32, 384usize, 1280usize, 20usize, 14usize, 6.1f32,
        ),
    ];

    let mut jrows = Vec::new();
    for &(tier_lbl, seconds, lr, dl, dt, nh, nt, h_star) in &configs {
        let mut tr = IceNetTrainer::new_configured(
            dl,
            dt,
            nt,
            nh,
            64,
            4,
            1,
            131072,
            None,
            IceRouteMode::Auto1StageIso { h1_bits: h_star },
            TrunkArch::ConstantMesDtpr,
            false,
            42,
        )
        .with_utf8_dfa(true)
        .with_decoupled_aux(true);

        let params = tr.num_params();
        let trunk_p: usize = tr.trunk_blocks.iter().map(|b| b.num_params()).sum();
        let trunk_pct = 100.0 * (trunk_p as f64) / (params as f64);

        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let mut active_secs = 0.0f64;
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;
        let mut iso_m: Option<FullEvalMetrics> = None;
        let mut wall_m: Option<(FullEvalMetrics, usize, f64, f64)> = None;

        while iso_m.is_none() || wall_m.is_none() {
            let t_st = Instant::now();
            // Smooth schedule aligned with `max(seconds, time_to_2.8MB)` so neither checkpoint suffers a sharp cliff
            let frac_t = active_secs / seconds;
            let frac_b = (bytes_seen as f64) / iso_bytes_target.max(1.0);
            let frac = if seconds <= 105.0 {
                frac_t.clamp(0.0, 1.0)
            } else {
                frac_t.min(frac_b).clamp(0.0, 1.0)
            };
            let cur_lr = cosine_lr_time(frac, lr);

            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 {
                    en_tr
                } else if pick < 80 {
                    ja_tr
                } else {
                    cd_tr
                };
                let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = src[off + j] as usize;
                    y_batch[dst + j] = src[off + j + 1] as usize;
                }
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
            if steps % 8 == 0
                || (iso_m.is_none() && (bytes_seen as f64) >= iso_bytes_target)
                || (wall_m.is_none() && active_secs + 0.25 >= seconds)
            {
                backend::sync();
            }
            active_secs += t_st.elapsed().as_secs_f64();

            if iso_m.is_none() && (bytes_seen as f64) >= iso_bytes_target {
                backend::sync();
                iso_m = Some(eval_icenet_full(&tr, &corp));
            }
            if wall_m.is_none() && active_secs >= seconds {
                backend::sync();
                let kb_s = (bytes_seen as f64) / (1024.0 * active_secs.max(1e-6));
                let mb = (bytes_seen as f64) / 1e6;
                wall_m = Some((eval_icenet_full(&tr, &corp), steps, mb, kb_s));
            }
        }

        let im = iso_m.unwrap();
        let (wm, w_steps, w_mb, w_kbs) = wall_m.unwrap();
        let state_mb =
            tr.active_state_kv_bytes(8192, wm.c1_en, wm.c2_all) as f64 / (1024.0 * 1024.0);
        println!(
            "  [{} | ICENet-Adapt ({}L {}d, H*={:.1}b, 4Slot+131K)] {:>6.2}M (Trk {:>4.1}%, KV@8K={:.2}MiB) | {:>4}st ({:.2}MB, {:>5.1} KB/s)\n    -> Iso2.8MB: All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})\n    -> WallClk : All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | EN={:.2}B JA={:.2}B Cod={:.2}B",
            tier_lbl, nt, dt, h_star, params as f64 / 1e6, trunk_pct, state_mb, w_steps, w_mb, w_kbs,
            im.bpb_all, im.bpb_en, im.bpb_ja, im.bpb_code, im.bpb_typo,
            wm.bpb_all, wm.bpb_en, wm.bpb_ja, wm.bpb_code, wm.bpb_typo, wm.c1_en, wm.c1_ja, wm.c1_code
        );
        let _ = std::io::stdout().flush();
        jrows.push(format!(
            "    {{\"tier\": \"{}\", \"arch\": \"ICENet-Adapt ({}L {}d, H*={:.1}b, 4Slot)\", \"params\": {}, \"trunk_pct\": {:.2}, \"state_8k_mb\": {:.3}, \"wall_steps\": {}, \"wall_mb\": {:.3}, \"kb_s\": {:.2}, \"iso_all\": {:.5}, \"iso_en\": {:.5}, \"iso_ja\": {:.5}, \"iso_code\": {:.5}, \"iso_typo\": {:.5}, \"wall_all\": {:.5}, \"wall_en\": {:.5}, \"wall_ja\": {:.5}, \"wall_code\": {:.5}, \"wall_typo\": {:.5}, \"c1_en\": {:.3}, \"c1_ja\": {:.3}, \"c1_code\": {:.3}}}",
            tier_lbl, nt, dt, h_star, params, trunk_pct, state_mb, w_steps, w_mb, w_kbs,
            im.bpb_all, im.bpb_en, im.bpb_ja, im.bpb_code, im.bpb_typo,
            wm.bpb_all, wm.bpb_en, wm.bpb_ja, wm.bpb_code, wm.bpb_typo,
            wm.c1_en, wm.c1_ja, wm.c1_code
        ));
    }

    let j = format!(
        "{{\n  \"experiment\": \"scaling_adaptive_4slot_131k\",\n  \"rows\": [\n{}\n  ]\n}}\n",
        jrows.join(",\n")
    );
    fs::write("experiments/icenet_paper/exp5e_scaling_adaptive.json", j).expect("write exp5e json");
    println!("  Saved -> experiments/icenet_paper/exp5e_scaling_adaptive.json");
}

pub fn run_iso_260m_matched() {
    println!("==========================================================================================");
    println!("  EXP 5F: MATCHED-GRANULARITY 260M ISO-2.80MB (15L 1280d, H*=3.3b + DecAux + 4Slot + 131K)");
    println!("==========================================================================================");
    let corp = load_large_nonrepeating_corpus();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let target_steps = 684usize; // 2,801,664 bytes (~2.802 MB)
    let lr = 4.5e-4f32;

    let mut tr = IceNetTrainer::new_configured(
        384,
        1280,
        15,
        20,
        64,
        4,
        1,
        131072,
        None,
        IceRouteMode::Auto1StageIso { h1_bits: 3.3 },
        TrunkArch::ConstantMesDtpr,
        false,
        42,
    )
    .with_utf8_dfa(true)
    .with_decoupled_aux(true);

    let params = tr.num_params();
    let mut rng = Rng::new(2026);
    let mut x_batch = vec![0usize; batch * byte_seq];
    let mut y_batch = vec![0usize; batch * byte_seq];
    let t0 = Instant::now();

    for step in 0..target_steps {
        let frac = (step as f64 / target_steps as f64).clamp(0.0, 1.0);
        for bi in 0..batch {
            let pick = (rng.next_u64() % 100) as usize;
            let src = if pick < 50 {
                en_tr
            } else if pick < 80 {
                ja_tr
            } else {
                cd_tr
            };
            let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
            let dst = bi * byte_seq;
            for j in 0..byte_seq {
                x_batch[dst + j] = src[off + j] as usize;
                y_batch[dst + j] = src[off + j + 1] as usize;
            }
        }
        tr.zero_grad();
        tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
        tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
    }
    backend::sync();
    let elapsed = t0.elapsed().as_secs_f64();
    let bytes_seen = target_steps * batch * byte_seq;
    let kb_s = (bytes_seen as f64) / (1024.0 * elapsed.max(1e-6));
    let m = eval_icenet_full(&tr, &corp);
    println!(
        "  [260M Matched Iso-2.80MB | ICENet-4Slot (15L 1280d, H*=3.3b+DecAux)] {:.2}M | {} st ({:.3}MB in {:.1}s, {:.2} KB/s)\n    -> BPB All={:.5} (EN={:.5} JA={:.5} Rust={:.5} Typo={:.5}) | EN={:.2}B JA={:.2}B Cod={:.2}B",
        params as f64 / 1e6, target_steps, bytes_seen as f64 / 1e6, elapsed, kb_s,
        m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
    );
    let j = format!(
        "{{\n  \"experiment\": \"iso_260m_matched_h3p3_4slot_131k\",\n  \"params\": {},\n  \"steps\": {},\n  \"mb_seen\": {:.3},\n  \"elapsed_s\": {:.2},\n  \"kb_s\": {:.2},\n  \"iso_all\": {:.5},\n  \"iso_en\": {:.5},\n  \"iso_ja\": {:.5},\n  \"iso_code\": {:.5},\n  \"iso_typo\": {:.5},\n  \"c1_en\": {:.3},\n  \"c1_ja\": {:.3},\n  \"c1_code\": {:.3}\n}}\n",
        params, target_steps, bytes_seen as f64 / 1e6, elapsed, kb_s,
        m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_en, m.c1_ja, m.c1_code
    );
    fs::write("experiments/icenet_paper/exp5f_iso260m_matched.json", j).expect("write exp5f json");
    println!("  Saved -> experiments/icenet_paper/exp5f_iso260m_matched.json");
}

pub fn run_cli(args: &[String]) {
    match args.first().map(|s| s.as_str()) {
        Some("verify") => run_verify(),
        Some("toll-noisy") => run_toll_matched_noisy(),
        Some("converge-large") => run_converge_large(),
        Some("arena-scaling") => run_arena_scaling(&args[1..]),
        Some("scaling-fix") => run_scaling_fix(),
        Some("iso-260m") => run_iso_260m(),
        Some("scaling-v2") => run_scaling_v2(),
        Some("scaling-adaptive") => run_scaling_adaptive(),
        Some("iso-260m-matched") => run_iso_260m_matched(),
        Some("arena-chunking") => run_arena_chunking(&args[1..]),
        Some("arena-longctx") => run_arena_longctx(&args[1..]),
        Some("arena-converge") => run_arena_converge(&args[1..]),
        Some("bench-decode") => run_bench_decode(),
        Some("all") => {
            run_verify();
            run_bench_decode();
            run_arena_chunking(&args[1..]);
            run_arena_longctx(&args[1..]);
            run_arena_converge(&args[1..]);
        }
        _ => {
            println!("Usage: icenet_runner <verify | arena-chunking | arena-longctx | arena-converge | bench-decode | all>");
        }
    }
}
