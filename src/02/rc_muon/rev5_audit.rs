#[allow(unused_imports)]
use super::*;

pub(crate) fn run_rev5_audit(corpora: &[&[u8]; 3], en_val: &[u8], ja_va: &[u8], cd_va: &[u8]) {
    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win = 64usize;
    let seeds: [u64; 3] = [20261214, 20261215, 20261216];

    println!("\n==========================================================================================");
    println!(
        "  REV5 AUDIT 1: BIT-EXACT IEEE-754 EQUIVALENCE AT dtau = 1.0 (FIXED-ORDER NORM REDUCTION)"
    );
    println!("==========================================================================================");
    {
        backend::clear_pool();
        let base0 = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        let n_params = base0.param_count();
        let mut m_nm = base0.clone_weights();
        let mut m_dc = base0.clone_weights();
        let mut m_rc = base0.clone_weights();
        let mut m_sn = base0.clone_weights();
        println!(
            "  [Model] 6L Dense Transformer: {} total parameters",
            n_params
        );

        for st in 1..=10usize {
            let mut grng = Rng::new(0x5EED_0000 + st as u64);
            let mut g_snapshots: Vec<Buf> = Vec::new();
            base0.clone_weights().for_each_param_mut(|p| {
                g_snapshots.push(grng.normal_buf(p.len(), 0.02));
            });
            for m in [&mut m_nm, &mut m_dc, &mut m_rc, &mut m_sn] {
                let mut idx = 0usize;
                m.for_each_param_mut(|p| {
                    p.g.copy_range_from(0, &g_snapshots[idx], 0, p.len());
                    idx += 1;
                });
            }
            let lr_t = 2.0e-3f32;
            let _ = m_nm.apply_optimizer(lr_t, 0.05, OptKind::NorMuon, 1.0, false);
            let t_dc = m_dc.apply_optimizer(lr_t, 0.05, OptKind::RcMuon(7), 1.0, true);
            let t_rc = m_rc.apply_optimizer(lr_t, 0.05, OptKind::RcMuon(8), 1.0, true);
            let t_sn = m_sn.apply_optimizer(lr_t, 0.05, OptKind::RcMuon(5), 1.0, true);

            if st == 1 || st == 5 || st == 10 {
                let (w2_nm, wa_nm) = m_nm.collect_2d_and_all_weights();
                let (_w2_dc, wa_dc) = m_dc.collect_2d_and_all_weights();
                let (w2_rc, wa_rc) = m_rc.collect_2d_and_all_weights();
                let (_w2_sn, wa_sn) = m_sn.collect_2d_and_all_weights();
                println!(
                    "  Step {:2} | max|RC-NorMuon| 2D={:.3e} All={:.3e} (bit_diffs={}/{}) | max|RC-DC| All={:.3e} (diffs={}) | max|RC-Pers| All={:.3e} (diffs={}) | mult=({:.6},{:.6},{:.6})",
                    st,
                    max_abs_diff(&w2_rc, &w2_nm), max_abs_diff(&wa_rc, &wa_nm), count_bit_diffs(&wa_rc, &wa_nm), wa_rc.len(),
                    max_abs_diff(&wa_rc, &wa_dc), count_bit_diffs(&wa_rc, &wa_dc),
                    max_abs_diff(&wa_rc, &wa_sn), count_bit_diffs(&wa_rc, &wa_sn),
                    t_dc.0, t_rc.0, t_sn.0
                );
                let _ = io::stdout().flush();
            }
        }
    } // drop all REV5-1 models cleanly before clear_pool()

    println!("\n==========================================================================================");
    println!(
        "  REV5 AUDIT 2: EXACT TABLE-1 R1-A REPRODUCTION & 5-REPEAT CUDA NON-DETERMINISM DIAGNOSIS"
    );
    println!("==========================================================================================");
    let eta_star = 2.00e-3f32;
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;

    let mut streams: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(3);
    for &sd in &seeds {
        let mut rng_st = Rng::new(sd);
        let mut sx = Vec::with_capacity(total_bytes);
        let mut sy = Vec::with_capacity(total_bytes);
        for _ in 0..total_tiles {
            let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_st);
            sx.extend_from_slice(&tx);
            sy.extend_from_slice(&ty);
        }
        streams.push((sx, sy));
    }

    println!("\n  --- [REV5-2A] 5 Repeated Runs Under Exact Table-1 R1-A Seed-1 Setup (Rng::new(20261214), 400 st @ 2.00e-3) ---");
    let mut rep_r1a = Vec::new();
    for rep in 0..5 {
        backend::clear_pool();
        let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        let (sx, sy) = &streams[0];
        for st in 0..total_tiles {
            let bo = st * tile_bytes;
            let frac = bo as f32 / total_bytes as f32;
            let cos_lr = if frac < 0.08 {
                eta_star * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let _ = m.train_step_full(
                &sx[bo..bo + tile_bytes],
                &sy[bo..bo + tile_bytes],
                tile_b,
                seq_len,
                cos_lr,
                0.05,
                OptKind::NorMuon,
                1.0,
                false,
            );
        }
        let en = m.eval_bpb(en_val, 256, eval_win);
        let ja = m.eval_bpb(ja_va, 256, eval_win);
        let cd = m.eval_bpb(cd_va, 256, eval_win);
        let all = (en + ja + cd) / 3.0;
        println!(
            "  Exact-R1A NorMuon 1.00x Repeat #{} | All = {:.4} (EN={:.4} JA={:.4} Code={:.4})",
            rep + 1,
            all,
            en,
            ja,
            cd
        );
        let _ = io::stdout().flush();
        rep_r1a.push(all);
    }
    let (r1a_mu, r1a_sd) = mean_std(&rep_r1a);
    println!(
        "  Exact-R1A Single-Run Dispersion (N=5) | {:.4} +/- {:.4} (2-run diff SD sqrt(2)*sigma = {:.4}, 3-seed mean SE = {:.4})",
        r1a_mu, r1a_sd, r1a_sd * std::f32::consts::SQRT_2, r1a_sd / 3.0f32.sqrt()
    );
    let _ = io::stdout().flush();

    println!(
        "\n  --- [REV5-2B] Full 3-Seed Table-1 R1-A Verification (Seeds 20261214..20261216) ---"
    );
    for &(lbl, opt) in &[
        ("NorMuon Static 1.00x eta*(1)       ", OptKind::NorMuon),
        ("Canonical RC-Muon (alpha=1/2, rc=8)", OptKind::RcMuon(8)),
    ] {
        let mut vals = Vec::new();
        for (si, &sd) in seeds.iter().enumerate() {
            backend::clear_pool();
            let mut m = DenseTransformer::new(384, 6, 6, 1024, sd);
            let (sx, sy) = &streams[si];
            for st in 0..total_tiles {
                let bo = st * tile_bytes;
                let frac = bo as f32 / total_bytes as f32;
                let cos_lr = if frac < 0.08 {
                    eta_star * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let _ = m.train_step_full(
                    &sx[bo..bo + tile_bytes],
                    &sy[bo..bo + tile_bytes],
                    tile_b,
                    seq_len,
                    cos_lr,
                    0.05,
                    opt,
                    1.0,
                    false,
                );
            }
            let all = (m.eval_bpb(en_val, 256, eval_win)
                + m.eval_bpb(ja_va, 256, eval_win)
                + m.eval_bpb(cd_va, 256, eval_win))
                / 3.0;
            vals.push(all);
        }
        let (mu, sd) = mean_std(&vals);
        println!(
            "  {} | {:.4} +/- {:.4}  (seeds: {:.4}, {:.4}, {:.4})",
            lbl, mu, sd, vals[0], vals[1], vals[2]
        );
        let _ = io::stdout().flush();
    }

    println!("\n  --- [REV5-2C] Forensic Check of REV4-1B's Alternative Stream Seed (20261214 ^ 0xA5A5_5A5A) ---");
    {
        let mut rng_alt = Rng::new(20261214 ^ 0xA5A5_5A5A);
        let mut sx_a = Vec::with_capacity(total_bytes);
        let mut sy_a = Vec::with_capacity(total_bytes);
        for _ in 0..total_tiles {
            let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_alt);
            sx_a.extend_from_slice(&tx);
            sy_a.extend_from_slice(&ty);
        }
        backend::clear_pool();
        let mut m = DenseTransformer::new(384, 6, 6, 1024, 20261214);
        for st in 0..total_tiles {
            let bo = st * tile_bytes;
            let frac = bo as f32 / total_bytes as f32;
            let cos_lr = if frac < 0.08 {
                eta_star * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                eta_star * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let _ = m.train_step_full(
                &sx_a[bo..bo + tile_bytes],
                &sy_a[bo..bo + tile_bytes],
                tile_b,
                seq_len,
                cos_lr,
                0.05,
                OptKind::NorMuon,
                1.0,
                false,
            );
        }
        let en = m.eval_bpb(en_val, 256, eval_win);
        let ja = m.eval_bpb(ja_va, 256, eval_win);
        let cd = m.eval_bpb(cd_va, 256, eval_win);
        println!(
            "  Alt-Stream (v1 corpus, clean scope) | All = {:.4} (EN={:.4} JA={:.4} Code={:.4})",
            (en + ja + cd) / 3.0,
            en,
            ja,
            cd
        );
        let _ = io::stdout().flush();
    }

    println!("\n==========================================================================================");
    println!("  REV5 AUDIT 3: SUITE 2 SFT TOKEN-ACCUM + DYNAMIC SQRT(M_acc / 5052 B) (3 SEEDS)");
    println!("==========================================================================================");
    let specs: [(usize, usize); 4] = [(1, 230), (4, 38), (1, 225), (2, 89)];
    let m_ref_exact = 5052.0f32;

    let direct_sft: &[(&str, OptKind, DynRule)] = &[
        (
            "NorMuon Static 1.0x (160 st, Oracle Static)      ",
            OptKind::NorMuon,
            DynRule::Static(1.0),
        ),
        (
            "NorMuon Dynamic Sqrt(M_act/5052) (160 st)        ",
            OptKind::NorMuon,
            DynRule::SqrtDtau,
        ),
        (
            "NorMuon Dynamic Linear(M_act/5052) (160 st)      ",
            OptKind::NorMuon,
            DynRule::LinearDtau,
        ),
        (
            "DC-Muon Only (Abl: alpha=0, M_ref=5052 B, 160 st)",
            OptKind::RcMuon(7),
            DynRule::Static(1.0),
        ),
        (
            "Canonical RC-Muon (alpha=1/2, M_ref=5052 B,160st)",
            OptKind::RcMuon(8),
            DynRule::Static(1.0),
        ),
        (
            "RC-Muon + Opt Persistence (M_ref=5052 B, 160 st) ",
            OptKind::RcMuon(5),
            DynRule::Static(1.0),
        ),
    ];
    let mut s_direct: Vec<Vec<f32>> = vec![Vec::new(); direct_sft.len()];

    // (label, target_toks, static_mult_if_not_dyn, dyn_sqrt)
    let accum_sft: &[(&str, usize, f32, bool)] = &[
        (
            "Token-Accum (>= 5052 B, 80 st, 1.0x Unadjusted)  ",
            5052,
            1.0,
            false,
        ),
        (
            "Token-Accum (>= 5052 B, 80 st, Sqrt(M_acc/5052)) ",
            5052,
            1.0,
            true,
        ),
        (
            "Token-Accum (>= 5052 B, 80 st, 2.0x Oracle LR)   ",
            5052,
            2.0,
            false,
        ),
        (
            "Token-Accum (>=40416 B, 40 st, Sqrt(M_acc/5052)) ",
            40416,
            1.0,
            true,
        ),
        (
            "Token-Accum (>=40416 B, 40 st, 3.0x Oracle LR)   ",
            40416,
            3.0,
            false,
        ),
    ];
    let mut s_accum: Vec<Vec<f32>> = vec![Vec::new(); accum_sft.len()];
    let mut m_acc_min = usize::MAX;
    let mut m_acc_max = 0usize;
    let mut m_acc_sum = 0usize;
    let mut m_acc_cnt = 0usize;

    for &sd in &seeds {
        backend::clear_pool();
        let mut base_m = DenseTransformer::new(384, 6, 6, 1024, sd);
        let mut rng_w = Rng::new(sd ^ 0x11111);
        for st in 0..400 {
            let frac = st as f32 / 400.0;
            let lr = if frac < 0.08 {
                4.5e-4 * (frac / 0.08).max(0.1)
            } else {
                let p = (frac - 0.08) / 0.92;
                4.5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let (x, y) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_w);
            let _ = base_m.train_step_full(
                &x,
                &y,
                tile_b,
                seq_len,
                lr,
                0.05,
                OptKind::NorMuon,
                1.0,
                false,
            );
        }

        struct SftB {
            x: Vec<usize>,
            y: Vec<usize>,
            act: Vec<usize>,
            batch: usize,
        }
        let mut stream = Vec::with_capacity(160);
        let mut rng_s = Rng::new(sd ^ 0x7772026);
        let mut tot_act = 0usize;
        for st in 0..160 {
            let (nt, ptoks) = specs[st % 4];
            let b_sz = nt * tile_b;
            let mut x = Vec::with_capacity(b_sz * seq_len);
            let mut y = Vec::with_capacity(b_sz * seq_len);
            let mut act = Vec::new();
            for b in 0..b_sz {
                let pick = (rng_s.next_u64() % 100) as usize;
                let dom = if pick < 34 {
                    0
                } else if pick < 67 {
                    1
                } else {
                    2
                };
                let data = corpora[dom];
                let start = (rng_s.next_u64() as usize) % (data.len() - seq_len - 2);
                for i in 0..seq_len {
                    x.push(data[start + i] as usize);
                    y.push(data[start + i + 1] as usize);
                    if i >= ptoks {
                        act.push(b * seq_len + i);
                    }
                }
            }
            tot_act += act.len();
            stream.push(SftB {
                x,
                y,
                act,
                batch: b_sz,
            });
        }

        for (ci, &(_, opt, rule)) in direct_sft.iter().enumerate() {
            backend::clear_pool();
            let mut m = base_m.clone_weights();
            let mut seen = 0usize;
            for sb in &stream {
                let frac = seen as f32 / tot_act as f32;
                let cos_lr = if frac < 0.06 {
                    2.5e-4 * (frac / 0.06).max(0.15)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let dtau = sb.act.len() as f32 / m_ref_exact;
                let eff_lr = eval_rule_lr(cos_lr, dtau, rule);
                let _ = m.train_step_masked(
                    &sb.x, &sb.y, &sb.act, sb.batch, seq_len, eff_lr, 0.05, opt, dtau, false,
                );
                seen += sb.act.len();
            }
            let v = (m.eval_response_bpb(en_val, 256, 96, eval_win)
                + m.eval_response_bpb(ja_va, 256, 96, eval_win)
                + m.eval_response_bpb(cd_va, 256, 96, eval_win))
                / 3.0;
            s_direct[ci].push(v);
        }

        for (ai, &(_, target_toks, static_mult, dyn_sqrt)) in accum_sft.iter().enumerate() {
            backend::clear_pool();
            let mut m = base_m.clone_weights();
            let mut acc_bufs: Vec<Buf> = Vec::new();
            m.for_each_param_mut(|p| acc_bufs.push(Buf::zeros(p.len())));
            let mut acc_toks = 0usize;
            let mut seen_start_of_acc = 0usize;
            let mut seen = 0usize;

            for (bi, sb) in stream.iter().enumerate() {
                if acc_toks == 0 {
                    seen_start_of_acc = seen;
                }
                let m_act = sb.act.len();
                let _ = m.forward_backward_masked(&sb.x, &sb.y, &sb.act, sb.batch, seq_len);
                let mut idx = 0usize;
                m.for_each_param_mut(|p| {
                    acc_bufs[idx] = backend::axpy(&acc_bufs[idx], &p.g, m_act as f32);
                    idx += 1;
                });
                acc_toks += m_act;
                seen += m_act;

                if acc_toks >= target_toks || bi + 1 == stream.len() {
                    if ai == 1 && sd == seeds[0] {
                        m_acc_min = m_acc_min.min(acc_toks);
                        m_acc_max = m_acc_max.max(acc_toks);
                        m_acc_sum += acc_toks;
                        m_acc_cnt += 1;
                    }
                    let inv = 1.0f32 / (acc_toks as f32);
                    let mut idx2 = 0usize;
                    m.for_each_param_mut(|p| {
                        p.g.zero_fill();
                        p.g = backend::axpy(&p.g, &acc_bufs[idx2], inv);
                        acc_bufs[idx2].zero_fill();
                        idx2 += 1;
                    });
                    let frac = seen_start_of_acc as f32 / tot_act as f32;
                    let cos_lr = if frac < 0.06 {
                        2.5e-4 * (frac / 0.06).max(0.15)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let mult = if dyn_sqrt {
                        ((acc_toks as f32) / m_ref_exact).sqrt()
                    } else {
                        static_mult
                    };
                    let _ = m.apply_optimizer(cos_lr * mult, 0.05, OptKind::NorMuon, 1.0, false);
                    acc_toks = 0;
                }
            }
            let v = (m.eval_response_bpb(en_val, 256, 96, eval_win)
                + m.eval_response_bpb(ja_va, 256, 96, eval_win)
                + m.eval_response_bpb(cd_va, 256, 96, eval_win))
                / 3.0;
            s_accum[ai].push(v);
        }
    }

    println!(
        "  [Token-Accum >= 5052 B Load Telemetry] {} updates | min={} B, mean={:.1} B, max={} B (sqrt mult range: {:.2}x..{:.2}x)",
        m_acc_cnt, m_acc_min, m_acc_sum as f64 / m_acc_cnt.max(1) as f64, m_acc_max,
        (m_acc_min as f32 / m_ref_exact).sqrt(), (m_acc_max as f32 / m_ref_exact).sqrt()
    );
    for (ci, &(lbl, _, _)) in direct_sft.iter().enumerate() {
        let sc = &s_direct[ci];
        let (mu, sd) = mean_std(sc);
        println!(
            "  {} | {:.4} +/- {:.4}  (seeds: {:.4}, {:.4}, {:.4})",
            lbl, mu, sd, sc[0], sc[1], sc[2]
        );
    }
    for (ai, &(lbl, _, _, _)) in accum_sft.iter().enumerate() {
        let sc = &s_accum[ai];
        let (mu, sd) = mean_std(sc);
        println!(
            "  {} | {:.4} +/- {:.4}  (seeds: {:.4}, {:.4}, {:.4})",
            lbl, mu, sd, sc[0], sc[1], sc[2]
        );
    }
    println!("\n[REV5 AUDIT COMPLETE]");
    let _ = io::stdout().flush();
}

pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub(crate) fn paired_stats(a: &[f32], b: &[f32]) -> (f32, f32, f32, f32) {
    assert_eq!(a.len(), b.len());
    let diffs: Vec<f32> = a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect();
    let (mu, sd) = mean_std(&diffs);
    let se = sd / (diffs.len() as f32).sqrt();
    let t = if se > 1e-12 { mu / se } else { 0.0 };
    (mu, sd, se, t)
}
