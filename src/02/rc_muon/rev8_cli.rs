#[allow(unused_imports)]
use super::*;

pub(crate) fn run_rev8_audit(
    corpora: &[&[u8]; 3],
    en_val: &[u8],
    ja_va: &[u8],
    cd_va: &[u8],
    skip_part01: bool,
) {
    let seq_len = 256usize;
    let tile_b = 32usize;
    let tile_bytes = tile_b * seq_len;
    let eval_win_pr = 128usize;
    let eval_win_cd = 512usize;
    let eta_star = 2.00e-3f32;
    let total_tiles = 400usize;
    let total_bytes = total_tiles * tile_bytes;

    if !skip_part01 {
        // =========================================================================
        // REV8 PART 0: BIT-EXACT dtau=1.0 DEGENERACY ACROSS ALL NEW MODES (9..16)
        // =========================================================================
        println!("\n==========================================================================================");
        println!("  REV8 PART 0: BIT-EXACT IEEE-754 dtau=1.0 CHECK ACROSS ALL DECOMPOSITION MODES (7..16)");
        println!("==========================================================================================");
        {
            let mut rng_g = Rng::new(20261218);
            let (gx, gy) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_g);
            backend::clear_pool();
            let mut m_ref = DenseTransformer::new(384, 6, 6, 1024, 20261214);
            let mut grad_snaps: Vec<Vec<Vec<f32>>> = Vec::with_capacity(10);
            for _ in 0..10 {
                let _ = m_ref.forward_backward_masked(
                    &gx,
                    &gy,
                    &(0..tile_bytes).collect::<Vec<_>>(),
                    tile_b,
                    seq_len,
                );
                let mut snap = Vec::new();
                m_ref.for_each_param_mut(|p| snap.push(p.g.to_vec()));
                grad_snaps.push(snap);
                let _ = m_ref.apply_optimizer(eta_star, 0.05, OptKind::NorMuon, 1.0, false);
            }
            let mut ref_w = Vec::new();
            m_ref.for_each_param_mut(|p| ref_w.extend_from_slice(&p.w.to_vec()));
            for &rm in &[7i32, 8, 9, 10, 11, 12, 13, 14, 15, 16] {
                backend::clear_pool();
                let mut m_t = DenseTransformer::new(384, 6, 6, 1024, 20261214);
                for st in 0..10 {
                    let mut idx = 0usize;
                    m_t.for_each_param_mut(|p| {
                        p.g = Buf::from_slice(&grad_snaps[st][idx]);
                        idx += 1;
                    });
                    let _ = m_t.apply_optimizer(eta_star, 0.05, OptKind::RcMuon(rm), 1.0, false);
                }
                let mut tw = Vec::new();
                m_t.for_each_param_mut(|p| tw.extend_from_slice(&p.w.to_vec()));
                let diff_bits = ref_w
                    .iter()
                    .zip(&tw)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!("  rc_mode={:2} vs NorMuon at dtau=1.0 (10 steps) | differing_f32_bits = {} / {}", rm, diff_bits, ref_w.len());
                assert_eq!(diff_bits, 0, "rc_mode={} broke dtau=1.0 bit-exactness!", rm);
            }
            let _ = io::stdout().flush();
        }

        // =========================================================================
        // REV8 PART 1: SUITE 1 EXPANDED ORACLE GRID (1.0x..3.5x) + TOKEN-SUM & CLOCK DECOMPOSITION
        // =========================================================================
        println!("\n==========================================================================================");
        println!("  REV8 PART 1: SUITE 1 EXPANDED STATIC LR GRID (1.0x..3.5x) & TOKEN-SUM / CLOCK DECOMP");
        println!("==========================================================================================");
        {
            let seeds3 = [20261214u64, 20261215, 20261216];
            let mut streams3: Vec<(Vec<usize>, Vec<usize>)> = Vec::with_capacity(4);
            for &sd in &[20261214u64, 20261215, 20261216, 20261214 ^ 0xA5A5_5A5A] {
                let mut r = Rng::new(sd);
                let mut sx = Vec::with_capacity(total_bytes);
                let mut sy = Vec::with_capacity(total_bytes);
                for _ in 0..total_tiles {
                    let (tx, ty) = sample_utf8_batch(corpora, tile_b, seq_len, &mut r);
                    sx.extend_from_slice(&tx);
                    sy.extend_from_slice(&ty);
                }
                streams3.push((sx, sy));
            }

            let r1_4t: &[(&str, OptKind, DynRule)] = &[
                (
                    "NorMuon Static 1.00x eta*(1)         ",
                    OptKind::NorMuon,
                    DynRule::Static(1.00),
                ),
                (
                    "NorMuon Static 1.50x                 ",
                    OptKind::NorMuon,
                    DynRule::Static(1.50),
                ),
                (
                    "NorMuon Static 2.00x                 ",
                    OptKind::NorMuon,
                    DynRule::Static(2.00),
                ),
                (
                    "NorMuon Static 2.50x                 ",
                    OptKind::NorMuon,
                    DynRule::Static(2.50),
                ),
                (
                    "NorMuon Static 3.00x                 ",
                    OptKind::NorMuon,
                    DynRule::Static(3.00),
                ),
                (
                    "NorMuon Static 3.50x                 ",
                    OptKind::NorMuon,
                    DynRule::Static(3.50),
                ),
                (
                    "NorMuon Dynamic Sqrt(dtau)*eta*(1)   ",
                    OptKind::NorMuon,
                    DynRule::SqrtDtau,
                ),
                (
                    "NorMuon Dynamic Lin(dtau)*eta*(1)    ",
                    OptKind::NorMuon,
                    DynRule::LinearDtau,
                ),
                (
                    "NorMuon Token-Sum 1.00x (rc=9)       ",
                    OptKind::RcMuon(9),
                    DynRule::Static(1.00),
                ),
                (
                    "NorMuon Token-Sum + Sqrt(dtau)(rc=10)",
                    OptKind::RcMuon(10),
                    DynRule::Static(1.00),
                ),
                (
                    "DC-Muon Only (Abl: mu=1, rc=7)       ",
                    OptKind::RcMuon(7),
                    DynRule::Static(1.00),
                ),
                (
                    "Canonical RC-Muon (alpha=1/2, rc=8)  ",
                    OptKind::RcMuon(8),
                    DynRule::Static(1.00),
                ),
                (
                    "RC-Muon + Opt Persistence (rc=5)     ",
                    OptKind::RcMuon(5),
                    DynRule::Static(1.00),
                ),
            ];
            let r1_mr: &[(&str, OptKind, DynRule)] = &[
                (
                    "NorMuon Static 1.00x eta*(1)         ",
                    OptKind::NorMuon,
                    DynRule::Static(1.00),
                ),
                (
                    "NorMuon Static 1.50x                 ",
                    OptKind::NorMuon,
                    DynRule::Static(1.50),
                ),
                (
                    "NorMuon Static 2.00x                 ",
                    OptKind::NorMuon,
                    DynRule::Static(2.00),
                ),
                (
                    "NorMuon Static 2.50x                 ",
                    OptKind::NorMuon,
                    DynRule::Static(2.50),
                ),
                (
                    "NorMuon Static 3.00x                 ",
                    OptKind::NorMuon,
                    DynRule::Static(3.00),
                ),
                (
                    "NorMuon Static 3.50x                 ",
                    OptKind::NorMuon,
                    DynRule::Static(3.50),
                ),
                (
                    "NorMuon Dynamic Sqrt(dtau)*eta*(1)   ",
                    OptKind::NorMuon,
                    DynRule::SqrtDtau,
                ),
                (
                    "NorMuon Dynamic Lin(dtau)*eta*(1)    ",
                    OptKind::NorMuon,
                    DynRule::LinearDtau,
                ),
                (
                    "NorMuon Token-Sum 1.00x (rc=9)       ",
                    OptKind::RcMuon(9),
                    DynRule::Static(1.00),
                ),
                (
                    "NorMuon Token-Sum + Sqrt(dtau)(rc=10)",
                    OptKind::RcMuon(10),
                    DynRule::Static(1.00),
                ),
                (
                    "Decomp: Clock-beta2 Only [Marek](12) ",
                    OptKind::RcMuon(12),
                    DynRule::Static(1.00),
                ),
                (
                    "Decomp: Clock-WD Only (rc=13)        ",
                    OptKind::RcMuon(13),
                    DynRule::Static(1.00),
                ),
                (
                    "Decomp: Token-Sum+b2+WD (step b1,14) ",
                    OptKind::RcMuon(14),
                    DynRule::Static(1.00),
                ),
                (
                    "Decomp: Clock-beta1 Only (rc=11)     ",
                    OptKind::RcMuon(11),
                    DynRule::Static(1.00),
                ),
                (
                    "Decomp: 2D-Only Full Data-Clock (16) ",
                    OptKind::RcMuon(16),
                    DynRule::Static(1.00),
                ),
                (
                    "DC-Muon Only (Full Clock mu=1, rc=7) ",
                    OptKind::RcMuon(7),
                    DynRule::Static(1.00),
                ),
                (
                    "Canonical RC-Muon (Data-Clock+Sqrt,8)",
                    OptKind::RcMuon(8),
                    DynRule::Static(1.00),
                ),
                (
                    "RC-Muon + Opt Persistence (rc=5)     ",
                    OptKind::RcMuon(5),
                    DynRule::Static(1.00),
                ),
            ];

            for &(reg_lbl, sched, cells) in &[
                (
                    "[Suite 1B] 4-Tile Packed (100 steps, dtau=4.0, 3 Seeds + XOR)",
                    &[4usize][..],
                    r1_4t,
                ),
                (
                    "[Suite 1C] Multi-Rate [1t,4t,2t,3t] (160 steps, 3 Seeds + XOR)",
                    &[1usize, 4, 2, 3][..],
                    r1_mr,
                ),
            ] {
                println!("\n  --- {} ---", reg_lbl);
                let mut step_tiles = Vec::new();
                let (mut acc, mut idx) = (0usize, 0usize);
                while acc < total_tiles {
                    let nt = sched[idx % sched.len()].min(total_tiles - acc);
                    step_tiles.push(nt);
                    acc += nt;
                    idx += 1;
                }
                let mut all_store: Vec<Vec<f32>> = Vec::with_capacity(cells.len());
                let mut pr_store: Vec<Vec<f32>> = Vec::with_capacity(cells.len());
                let mut rc_idx = 0usize;
                for (ci, &(lbl, opt, rule)) in cells.iter().enumerate() {
                    if matches!(opt, OptKind::RcMuon(8)) {
                        rc_idx = ci;
                    }
                    let (mut va, mut vp, mut vc) = (Vec::new(), Vec::new(), Vec::new());
                    let mut xor_res = (0.0f32, 0.0f32, 0.0f32);
                    for si in 0..4 {
                        let sd_init = if si < 3 { seeds3[si] } else { 20261214 };
                        backend::clear_pool();
                        let mut m = DenseTransformer::new(384, 6, 6, 1024, sd_init);
                        let (sx, sy) = &streams3[si];
                        let mut bo = 0usize;
                        for &nt in step_tiles.iter() {
                            let sb = nt * tile_bytes;
                            let frac = bo as f32 / total_bytes as f32;
                            let cos_lr = if frac < 0.08 {
                                eta_star * (frac / 0.08).max(0.1)
                            } else {
                                let p = (frac - 0.08) / 0.92;
                                eta_star
                                    * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                            };
                            let dtau = nt as f32;
                            let eff_lr = eval_rule_lr(cos_lr, dtau, rule);
                            let _ = m.train_step_full(
                                &sx[bo..bo + sb],
                                &sy[bo..bo + sb],
                                nt * tile_b,
                                seq_len,
                                eff_lr,
                                0.05,
                                opt,
                                dtau,
                                false,
                            );
                            bo += sb;
                        }
                        let en = m.eval_bpb(en_val, 256, eval_win_pr);
                        let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
                        let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
                        let pr = 0.5 * (en + ja);
                        let all = (en + ja + cd) / 3.0;
                        if si < 3 {
                            va.push(all);
                            vp.push(pr);
                            vc.push(cd);
                        } else {
                            xor_res = (all, pr, cd);
                        }
                    }
                    let (ma, sa) = mean_std(&va);
                    let (mp, sp) = mean_std(&vp);
                    println!(
                    "  {} | All={:.4}+/-{:.4} {:?} | Prose={:.4}+/-{:.4} {:?} | XOR=(All={:.4}, Pr={:.4}, Cd={:.4})",
                    lbl, ma, sa, va, mp, sp, vp, xor_res.0, xor_res.1, xor_res.2
                );
                    let _ = io::stdout().flush();
                    all_store.push(va);
                    pr_store.push(vp);
                }
                println!(
                    "  --- Paired Contrasts vs Canonical RC-Muon ({}) ---",
                    reg_lbl
                );
                for (ci, &(lbl, _, _)) in cells.iter().enumerate() {
                    if ci == rc_idx {
                        continue;
                    }
                    let (da, sda, ta, cia_l, cia_h, wa) =
                        paired_t_ci(&all_store[rc_idx], &all_store[ci]);
                    let (dp, sdp, tp, cip_l, cip_h, wp) =
                        paired_t_ci(&pr_store[rc_idx], &pr_store[ci]);
                    println!(
                    "    RC - {} | All d={:+.4}+/-{:.4} t(2)={:+.2} CI=[{:+.4},{:+.4}] ({}/3) | Prose d={:+.4}+/-{:.4} t(2)={:+.2} CI=[{:+.4},{:+.4}] ({}/3)",
                    lbl, da, sda, ta, cia_l, cia_h, wa, dp, sdp, tp, cip_l, cip_h, wp
                );
                }
                let _ = io::stdout().flush();
            }
        }
    } // end if !skip_part01

    // =========================================================================
    // REV8 PART 2 & 3: 10-SEED SUITE 2A (PREFIX-MASKED 3-DOMAIN) + SUITE 2B (REAL DOLLY-15K SFT)
    // =========================================================================
    println!("\n==========================================================================================");
    println!(
        "  REV8 PART 2 & 3: 10-SEED SUITE 2A (PREFIX-MASKED) & SUITE 2B (HUMAN DOLLY-15K SFT)"
    );
    println!("==========================================================================================");
    {
        let (dolly_sh, dolly_md, dolly_lg, dolly_val) =
            load_dolly_sft_splits("data/raw_01m/dolly_15k_ja.json", seq_len);
        let val_act_sum: usize = dolly_val.iter().map(|r| r.2.len()).sum();
        println!(
            "  [Dolly-15k JA Human SFT Corpus] train_buckets=(short<=56B: {}, med<=148B: {}, long>=149B: {}) | heldout_val={} QA records ({} active response bytes)",
            dolly_sh.len(), dolly_md.len(), dolly_lg.len(), dolly_val.len(), val_act_sum
        );
        let _ = io::stdout().flush();

        let specs_2a: [(usize, usize); 4] = [(1, 230), (4, 38), (1, 225), (2, 89)];
        let m_ref_2a = 5052.0f32;
        let seeds10: [u64; 10] = [
            20261214, 20261215, 20261216, 20261217, 20261218, 20261219, 20261220, 20261221,
            20261222, 20261223,
        ];

        // (label, opt, rule, n_seeds_limit)
        let dir_2a: &[(&str, OptKind, DynRule, usize)] = &[
            (
                "NorMuon Static 0.50x (160 upd, 5s)              ",
                OptKind::NorMuon,
                DynRule::Static(0.50),
                5,
            ),
            (
                "NorMuon Static 0.75x (160 upd, 5s)              ",
                OptKind::NorMuon,
                DynRule::Static(0.75),
                5,
            ),
            (
                "NorMuon Static 1.50x (160 upd, 5s)              ",
                OptKind::NorMuon,
                DynRule::Static(1.50),
                5,
            ),
            (
                "NorMuon Static 2.00x (160 upd, 5s)              ",
                OptKind::NorMuon,
                DynRule::Static(2.00),
                5,
            ),
            (
                "NorMuon Token-Sum 1.00x (Step Clock, rc=9, 10s) ",
                OptKind::RcMuon(9),
                DynRule::Static(1.00),
                10,
            ),
            (
                "NorMuon Token-Sum + Sqrt(dtau) (rc=10, 10s)     ",
                OptKind::RcMuon(10),
                DynRule::Static(1.00),
                10,
            ),
            (
                "Decomp: Clock-beta2 Only [Marek] (rc=12, 10s)   ",
                OptKind::RcMuon(12),
                DynRule::Static(1.00),
                10,
            ),
            (
                "Decomp: Clock-WD Only (rc=13, 10s)              ",
                OptKind::RcMuon(13),
                DynRule::Static(1.00),
                10,
            ),
            (
                "Decomp: Token-Sum+b2+WD (step b1=0.95,rc=14,10s)",
                OptKind::RcMuon(14),
                DynRule::Static(1.00),
                10,
            ),
            (
                "Decomp: Clock-beta1 Only (rc=11, 10s)           ",
                OptKind::RcMuon(11),
                DynRule::Static(1.00),
                10,
            ),
            (
                "Canonical RC-Muon (Data-Clock+Sqrt, rc=8, 10s)  ",
                OptKind::RcMuon(8),
                DynRule::Static(1.00),
                10,
            ),
        ];
        let acc_2a: &[(&str, usize, f32, bool, usize)] = &[
            (
                "Token-Accum (>=5052 B, 80 upd, 1.50x LR, 5s)    ",
                5052,
                1.50,
                false,
                5,
            ),
            (
                "Token-Accum (>=5052 B, 80 upd, 2.50x LR, 5s)    ",
                5052,
                2.50,
                false,
                5,
            ),
        ];

        // Suite 2B: 5 paired seeds (20261214..20261218) on Human-Authored Dolly-15k JA Instruction SFT
        let dir_2b: &[(&str, OptKind, DynRule, bool)] = &[
            (
                "Dolly Static 0.50x (160 upd)                    ",
                OptKind::NorMuon,
                DynRule::Static(0.50),
                false,
            ),
            (
                "Dolly Static 0.75x (160 upd)                    ",
                OptKind::NorMuon,
                DynRule::Static(0.75),
                false,
            ),
            (
                "Dolly Static 1.00x (160 upd)                    ",
                OptKind::NorMuon,
                DynRule::Static(1.00),
                true,
            ),
            (
                "Dolly Static 1.50x (160 upd)                    ",
                OptKind::NorMuon,
                DynRule::Static(1.50),
                false,
            ),
            (
                "Dolly Static 2.00x (160 upd)                    ",
                OptKind::NorMuon,
                DynRule::Static(2.00),
                false,
            ),
            (
                "Dolly Dynamic Sqrt(M_act/M_ref) (160 upd)       ",
                OptKind::NorMuon,
                DynRule::SqrtDtau,
                false,
            ),
            (
                "Dolly Token-Sum 1.00x (Step Clock, rc=9)        ",
                OptKind::RcMuon(9),
                DynRule::Static(1.00),
                true,
            ),
            (
                "Dolly Token-Sum + Sqrt(dtau) (rc=10)            ",
                OptKind::RcMuon(10),
                DynRule::Static(1.00),
                false,
            ),
            (
                "Dolly Clock-beta2 Only [Marek et al.] (rc=12)   ",
                OptKind::RcMuon(12),
                DynRule::Static(1.00),
                true,
            ),
            (
                "Dolly Clock-beta1 Only (rc=11)                  ",
                OptKind::RcMuon(11),
                DynRule::Static(1.00),
                false,
            ),
            (
                "Dolly Full Data-Clock Only (mu=1, rc=7)         ",
                OptKind::RcMuon(7),
                DynRule::Static(1.00),
                true,
            ),
            (
                "Dolly Canonical RC-Muon (Data-Clock+Sqrt, rc=8) ",
                OptKind::RcMuon(8),
                DynRule::Static(1.00),
                true,
            ),
        ];
        let acc_2b: &[(&str, f32, bool, bool)] = &[
            (
                "Dolly Token-Accum (>=M_ref, 1.00x Unadjusted)   ",
                1.00,
                false,
                false,
            ),
            (
                "Dolly Token-Accum (>=M_ref, 2.00x Static LR)    ",
                2.00,
                false,
                false,
            ),
            (
                "Dolly Token-Accum (>=M_ref, +Sqrt Primary)      ",
                1.00,
                true,
                true,
            ),
        ];

        let mut s2a_dir_all = vec![Vec::new(); dir_2a.len()];
        let mut s2a_dir_pr = vec![Vec::new(); dir_2a.len()];
        let mut s2a_acc_all = vec![Vec::new(); acc_2a.len()];
        let mut s2a_acc_pr = vec![Vec::new(); acc_2a.len()];

        let mut s2b_dir_id = vec![Vec::new(); dir_2b.len()];
        let mut s2b_dir_gen = vec![Vec::new(); dir_2b.len()];
        let mut s2b_acc_id = vec![Vec::new(); acc_2b.len()];
        let mut s2b_acc_gen = vec![Vec::new(); acc_2b.len()];
        let mut s2b_acc_upds: Vec<usize> = Vec::new();
        let mut base_dolly_id = Vec::new();
        let mut dolly_mref_logged = false;

        for (s_idx, &sd) in seeds10.iter().enumerate() {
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
            if s_idx < 5 {
                base_dolly_id.push(base_m.eval_sft_windows_bpb(&dolly_val, seq_len));
            }

            // --- Suite 2A stream & runs ---
            struct SftB {
                x: Vec<usize>,
                y: Vec<usize>,
                act: Vec<usize>,
                batch: usize,
            }
            let mut stream_2a = Vec::with_capacity(160);
            let mut rng_s = Rng::new(sd ^ 0x7772026);
            let mut tot_act_2a = 0usize;
            for st in 0..160 {
                let (nt, ptoks) = specs_2a[st % 4];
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
                tot_act_2a += act.len();
                stream_2a.push(SftB {
                    x,
                    y,
                    act,
                    batch: b_sz,
                });
            }

            for (ci, &(_, opt, rule, max_s)) in dir_2a.iter().enumerate() {
                if s_idx >= max_s {
                    continue;
                }
                backend::clear_pool();
                let mut m = base_m.clone_weights();
                let mut seen = 0usize;
                for sb in stream_2a.iter() {
                    let frac = seen as f32 / tot_act_2a as f32;
                    let cos_lr = if frac < 0.06 {
                        2.5e-4 * (frac / 0.06).max(0.15)
                    } else {
                        let p = (frac - 0.06) / 0.94;
                        2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let dtau = sb.act.len() as f32 / m_ref_2a;
                    let eff_lr = eval_rule_lr(cos_lr, dtau, rule);
                    let _ = m.train_step_masked(
                        &sb.x, &sb.y, &sb.act, sb.batch, seq_len, eff_lr, 0.05, opt, dtau, false,
                    );
                    seen += sb.act.len();
                }
                let en = m.eval_response_bpb(en_val, 256, 96, eval_win_pr);
                let ja = m.eval_response_bpb(ja_va, 256, 96, eval_win_pr);
                let cd = m.eval_response_bpb(cd_va, 256, 96, eval_win_cd);
                s2a_dir_all[ci].push((en + ja + cd) / 3.0);
                s2a_dir_pr[ci].push(0.5 * (en + ja));
            }

            for (ai, &(_, target_toks, static_mult, dyn_sqrt, max_s)) in acc_2a.iter().enumerate() {
                if s_idx >= max_s {
                    continue;
                }
                backend::clear_pool();
                let mut m = base_m.clone_weights();
                let mut acc_bufs: Vec<Buf> = Vec::new();
                m.for_each_param_mut(|p| acc_bufs.push(Buf::zeros(p.len())));
                let (mut acc_toks, mut seen_start, mut seen) = (0usize, 0usize, 0usize);
                for (bi, sb) in stream_2a.iter().enumerate() {
                    if acc_toks == 0 {
                        seen_start = seen;
                    }
                    let m_act = sb.act.len();
                    let _ = m.forward_backward_masked(&sb.x, &sb.y, &sb.act, sb.batch, seq_len);
                    let mut idx = 0usize;
                    m.for_each_param_mut(|p| {
                        #[cfg(feature = "cuda")]
                        fast_axpy_inplace(&mut acc_bufs[idx], &p.g, m_act as f32);
                        #[cfg(not(feature = "cuda"))]
                        {
                            acc_bufs[idx] = backend::axpy(&acc_bufs[idx], &p.g, m_act as f32);
                        }
                        idx += 1;
                    });
                    acc_toks += m_act;
                    seen += m_act;
                    if acc_toks >= target_toks || bi + 1 == stream_2a.len() {
                        let inv = 1.0f32 / (acc_toks as f32);
                        let mut idx2 = 0usize;
                        m.for_each_param_mut(|p| {
                            p.g.zero_fill();
                            #[cfg(feature = "cuda")]
                            fast_axpy_inplace(&mut p.g, &acc_bufs[idx2], inv);
                            #[cfg(not(feature = "cuda"))]
                            {
                                p.g = backend::axpy(&p.g, &acc_bufs[idx2], inv);
                            }
                            acc_bufs[idx2].zero_fill();
                            idx2 += 1;
                        });
                        let frac = seen_start as f32 / tot_act_2a as f32;
                        let cos_lr = if frac < 0.06 {
                            2.5e-4 * (frac / 0.06).max(0.15)
                        } else {
                            let p = (frac - 0.06) / 0.94;
                            2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                        };
                        let mult = if dyn_sqrt {
                            ((acc_toks as f32) / m_ref_2a).sqrt()
                        } else {
                            static_mult
                        };
                        let _ =
                            m.apply_optimizer(cos_lr * mult, 0.05, OptKind::NorMuon, 1.0, false);
                        acc_toks = 0;
                    }
                }
                drop(acc_bufs);
                let en = m.eval_response_bpb(en_val, 256, 96, eval_win_pr);
                let ja = m.eval_response_bpb(ja_va, 256, 96, eval_win_pr);
                let cd = m.eval_response_bpb(cd_va, 256, 96, eval_win_cd);
                s2a_acc_all[ai].push((en + ja + cd) / 3.0);
                s2a_acc_pr[ai].push(0.5 * (en + ja));
            }

            if s_idx < 5 {
                // --- Suite 2B: Real Human Dolly-15k JA Instruction SFT (5 paired seeds) ---
                let mut stream_2b = Vec::with_capacity(160);
                let mut rng_d = Rng::new(sd ^ 0xD011_2026);
                let (mut tot_act_2b, mut tot_tiles_2b, mut min_act_2b, mut max_act_2b) =
                    (0usize, 0usize, usize::MAX, 0usize);
                for st in 0..160 {
                    let (nt, bucket) = match st % 4 {
                        0 => (1usize, &dolly_sh),
                        1 => (4usize, &dolly_lg),
                        2 => (1usize, &dolly_sh),
                        _ => (2usize, &dolly_md),
                    };
                    let b_sz = nt * tile_b;
                    let mut x = Vec::with_capacity(b_sz * seq_len);
                    let mut y = Vec::with_capacity(b_sz * seq_len);
                    let mut act = Vec::new();
                    for b in 0..b_sz {
                        let r_i = (rng_d.next_u64() as usize) % bucket.len();
                        let (wx, wy, wact) = &bucket[r_i];
                        x.extend_from_slice(wx);
                        y.extend_from_slice(wy);
                        for &pos in wact {
                            act.push(b * seq_len + pos);
                        }
                    }
                    min_act_2b = min_act_2b.min(act.len());
                    max_act_2b = max_act_2b.max(act.len());
                    tot_act_2b += act.len();
                    tot_tiles_2b += nt;
                    stream_2b.push(SftB {
                        x,
                        y,
                        act,
                        batch: b_sz,
                    });
                }
                let m_ref_2b = (tot_act_2b as f32) / (tot_tiles_2b as f32);
                let target_toks_2b = m_ref_2b.round() as usize;
                if !dolly_mref_logged {
                    println!(
                        "  [Dolly-15k SFT Stream Telemetry] tot_act={:.2} MB across {} tiles (160 steps) | M_act range=[{}, {}] B ({:.1}x swing) | Eq.(1) M_ref={:.1} B",
                        tot_act_2b as f64 / 1e6, tot_tiles_2b, min_act_2b, max_act_2b, max_act_2b as f64 / min_act_2b.max(1) as f64, m_ref_2b
                    );
                    let _ = io::stdout().flush();
                    dolly_mref_logged = true;
                }

                for (ci, &(_, opt, rule, eval_gen)) in dir_2b.iter().enumerate() {
                    backend::clear_pool();
                    let mut m = base_m.clone_weights();
                    let mut seen = 0usize;
                    for sb in stream_2b.iter() {
                        let frac = seen as f32 / tot_act_2b as f32;
                        let cos_lr = if frac < 0.06 {
                            2.5e-4 * (frac / 0.06).max(0.15)
                        } else {
                            let p = (frac - 0.06) / 0.94;
                            2.5e-4 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                        };
                        let dtau = sb.act.len() as f32 / m_ref_2b;
                        let eff_lr = eval_rule_lr(cos_lr, dtau, rule);
                        let _ = m.train_step_masked(
                            &sb.x, &sb.y, &sb.act, sb.batch, seq_len, eff_lr, 0.05, opt, dtau,
                            false,
                        );
                        seen += sb.act.len();
                    }
                    let id_bpb = m.eval_sft_windows_bpb(&dolly_val, seq_len);
                    let gen_bpb = if eval_gen {
                        (m.eval_bpb(en_val, 256, eval_win_pr)
                            + m.eval_bpb(ja_va, 256, eval_win_pr)
                            + m.eval_bpb(cd_va, 256, eval_win_cd))
                            / 3.0
                    } else {
                        0.0
                    };
                    s2b_dir_id[ci].push(id_bpb);
                    s2b_dir_gen[ci].push(gen_bpb);
                }

                for (ai, &(_, static_mult, dyn_sqrt, eval_gen)) in acc_2b.iter().enumerate() {
                    backend::clear_pool();
                    let mut m = base_m.clone_weights();
                    let mut acc_bufs: Vec<Buf> = Vec::new();
                    m.for_each_param_mut(|p| acc_bufs.push(Buf::zeros(p.len())));
                    let (mut acc_toks, mut seen_start, mut seen, mut n_upd) =
                        (0usize, 0usize, 0usize, 0usize);
                    for (bi, sb) in stream_2b.iter().enumerate() {
                        if acc_toks == 0 {
                            seen_start = seen;
                        }
                        let m_act = sb.act.len();
                        let _ = m.forward_backward_masked(&sb.x, &sb.y, &sb.act, sb.batch, seq_len);
                        let mut idx = 0usize;
                        m.for_each_param_mut(|p| {
                            #[cfg(feature = "cuda")]
                            fast_axpy_inplace(&mut acc_bufs[idx], &p.g, m_act as f32);
                            #[cfg(not(feature = "cuda"))]
                            {
                                acc_bufs[idx] = backend::axpy(&acc_bufs[idx], &p.g, m_act as f32);
                            }
                            idx += 1;
                        });
                        acc_toks += m_act;
                        seen += m_act;
                        if acc_toks >= target_toks_2b || bi + 1 == stream_2b.len() {
                            let inv = 1.0f32 / (acc_toks as f32);
                            let mut idx2 = 0usize;
                            m.for_each_param_mut(|p| {
                                p.g.zero_fill();
                                #[cfg(feature = "cuda")]
                                fast_axpy_inplace(&mut p.g, &acc_bufs[idx2], inv);
                                #[cfg(not(feature = "cuda"))]
                                {
                                    p.g = backend::axpy(&p.g, &acc_bufs[idx2], inv);
                                }
                                acc_bufs[idx2].zero_fill();
                                idx2 += 1;
                            });
                            let frac = seen_start as f32 / tot_act_2b as f32;
                            let cos_lr = if frac < 0.06 {
                                2.5e-4 * (frac / 0.06).max(0.15)
                            } else {
                                let p = (frac - 0.06) / 0.94;
                                2.5e-4
                                    * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                            };
                            let mult = if dyn_sqrt {
                                ((acc_toks as f32) / m_ref_2b).sqrt()
                            } else {
                                static_mult
                            };
                            let _ = m.apply_optimizer(
                                cos_lr * mult,
                                0.05,
                                OptKind::NorMuon,
                                1.0,
                                false,
                            );
                            acc_toks = 0;
                            n_upd += 1;
                        }
                    }
                    if ai == 0 {
                        s2b_acc_upds.push(n_upd);
                    }
                    drop(acc_bufs);
                    let id_bpb = m.eval_sft_windows_bpb(&dolly_val, seq_len);
                    let gen_bpb = if eval_gen {
                        (m.eval_bpb(en_val, 256, eval_win_pr)
                            + m.eval_bpb(ja_va, 256, eval_win_pr)
                            + m.eval_bpb(cd_va, 256, eval_win_cd))
                            / 3.0
                    } else {
                        0.0
                    };
                    s2b_acc_id[ai].push(id_bpb);
                    s2b_acc_gen[ai].push(gen_bpb);
                }

                println!(
                    "  [Seed {:2}/10 ({})] 2A(TSum={:.4} TSumSq={:.4} b2={:.4} b1={:.4} RC={:.4}) | 2B_DollyID(1x={:.4} TSum={:.4} b2={:.4} b1={:.4} AccSq={:.4} DC={:.4} RC={:.4})",
                    s_idx + 1, sd,
                    s2a_dir_all[4][s_idx], s2a_dir_all[5][s_idx], s2a_dir_all[6][s_idx], s2a_dir_all[9][s_idx], s2a_dir_all[10][s_idx],
                    s2b_dir_id[2][s_idx], s2b_dir_id[6][s_idx], s2b_dir_id[8][s_idx], s2b_dir_id[9][s_idx], s2b_acc_id[2][s_idx], s2b_dir_id[10][s_idx], s2b_dir_id[11][s_idx],
                );
            } else {
                println!(
                    "  [Seed {:2}/10 ({})] 2A(TSum={:.4} TSumSq={:.4} b2={:.4} WD={:.4} TS+b2+WD={:.4} b1={:.4} RC={:.4})",
                    s_idx + 1, sd,
                    s2a_dir_all[4][s_idx], s2a_dir_all[5][s_idx], s2a_dir_all[6][s_idx], s2a_dir_all[7][s_idx], s2a_dir_all[8][s_idx], s2a_dir_all[9][s_idx], s2a_dir_all[10][s_idx],
                );
            }
            let _ = io::stdout().flush();
        }

        let rc_2a = &s2a_dir_all[10];
        let rc_2a_pr = &s2a_dir_pr[10];
        println!("\n  === [SUITE 2A SUMMARY: 10-SEED DECOMPOSITION & 5-SEED LR BRACKETS (M_ref=5052 B)] ===");
        for (ci, &(lbl, _, _, max_s)) in dir_2a.iter().enumerate() {
            let (ma, sa) = mean_std(&s2a_dir_all[ci]);
            let (mp, sp) = mean_std(&s2a_dir_pr[ci]);
            if ci == 10 {
                println!(
                    "  {} | All={:.4}+/-{:.4} {:?} | Prose={:.4}+/-{:.4} {:?} [REF]",
                    lbl, ma, sa, s2a_dir_all[ci], mp, sp, s2a_dir_pr[ci]
                );
            } else {
                let (da, sda, ta, cl, ch, w) = paired_t_ci(&rc_2a[..max_s], &s2a_dir_all[ci]);
                let (dp, _, tp, _, _, wp) = paired_t_ci(&rc_2a_pr[..max_s], &s2a_dir_pr[ci]);
                println!(
                    "  {} | All={:.4}+/-{:.4} {:?} | Prose={:.4}+/-{:.4} | RC-Row d={:+.4}+/-{:.4} t({})={:+.2} CI=[{:+.4},{:+.4}] ({}/{}) | Pr d={:+.4} t={:+.2} ({}/{})",
                    lbl, ma, sa, s2a_dir_all[ci], mp, sp, da, sda, max_s - 1, ta, cl, ch, w, max_s, dp, tp, wp, max_s
                );
            }
        }
        for (ai, &(lbl, _, _, _, max_s)) in acc_2a.iter().enumerate() {
            let (ma, sa) = mean_std(&s2a_acc_all[ai]);
            let (mp, sp) = mean_std(&s2a_acc_pr[ai]);
            let (da, sda, ta, cl, ch, w) = paired_t_ci(&rc_2a[..max_s], &s2a_acc_all[ai]);
            let (dp, _, tp, _, _, wp) = paired_t_ci(&rc_2a_pr[..max_s], &s2a_acc_pr[ai]);
            println!(
                "  {} | All={:.4}+/-{:.4} {:?} | Prose={:.4}+/-{:.4} | RC-Row d={:+.4}+/-{:.4} t({})={:+.2} CI=[{:+.4},{:+.4}] ({}/{}) | Pr d={:+.4} t={:+.2} ({}/{})",
                lbl, ma, sa, s2a_acc_all[ai], mp, sp, da, sda, max_s - 1, ta, cl, ch, w, max_s, dp, tp, wp, max_s
            );
        }

        let (bd_m, bd_s) = mean_std(&base_dolly_id);
        let rc_2b = &s2b_dir_id[11];
        println!(
            "\n  === [SUITE 2B SUMMARY: 5-SEED HUMAN DOLLY-15K JA SFT (IN-DIST HELD-OUT ASSISTANT BPB, Base={:.4}+/-{:.4}, AccumUpds={:?})] ===",
            bd_m, bd_s, s2b_acc_upds
        );
        for (ci, &(lbl, _, _, _)) in dir_2b.iter().enumerate() {
            let (mi, si) = mean_std(&s2b_dir_id[ci]);
            let (mg, sg) = mean_std(&s2b_dir_gen[ci]);
            if ci == 11 {
                println!(
                    "  {} | DollyResp={:.4}+/-{:.4} {:?} | Gen192K={:.4}+/-{:.4} [REF]",
                    lbl, mi, si, s2b_dir_id[ci], mg, sg
                );
            } else {
                let (di, sdi, ti, cl, ch, w) = paired_t_ci(rc_2b, &s2b_dir_id[ci]);
                println!(
                    "  {} | DollyResp={:.4}+/-{:.4} {:?} | Gen192K={:.4}+/-{:.4} | RC-Row d={:+.4}+/-{:.4} t(4)={:+.2} CI=[{:+.4},{:+.4}] ({}/5)",
                    lbl, mi, si, s2b_dir_id[ci], mg, sg, di, sdi, ti, cl, ch, w
                );
            }
        }
        for (ai, &(lbl, _, _, _)) in acc_2b.iter().enumerate() {
            let (mi, si) = mean_std(&s2b_acc_id[ai]);
            let (mg, sg) = mean_std(&s2b_acc_gen[ai]);
            let (di, sdi, ti, cl, ch, w) = paired_t_ci(rc_2b, &s2b_acc_id[ai]);
            println!(
                "  {} | DollyResp={:.4}+/-{:.4} {:?} | Gen192K={:.4}+/-{:.4} | RC-Row d={:+.4}+/-{:.4} t(4)={:+.2} CI=[{:+.4},{:+.4}] ({}/5)",
                lbl, mi, si, s2b_acc_id[ai], mg, sg, di, sdi, ti, cl, ch, w
            );
        }
        let _ = io::stdout().flush();
    }

    // =========================================================================
    // REV8 PART 4: SUITE 3 SPARSE MoE 2D PARETO FRONTIER (0.25x..0.75x) & DECOMPOSITION (5 SEEDS)
    // =========================================================================
    println!("\n==========================================================================================");
    println!(
        "  REV8 PART 4: SUITE 3 SPARSE MoE 2D PARETO FRONTIER (0.25x..0.75x) & DECOMP (5 SEEDS)"
    );
    println!("==========================================================================================");
    {
        let seeds5 = [20261214u64, 20261215, 20261216, 20261217, 20261218];
        let moe_cells: &[(&str, OptKind, DynRule, f32)] = &[
            (
                "NorMuon Static 0.25x LR (Uniform Clock)    ",
                OptKind::NorMuon,
                DynRule::Static(0.25),
                1024.0,
            ),
            (
                "NorMuon Static 0.50x LR (Uniform Clock)    ",
                OptKind::NorMuon,
                DynRule::Static(0.50),
                1024.0,
            ),
            (
                "NorMuon Static 0.75x LR (Uniform Clock)    ",
                OptKind::NorMuon,
                DynRule::Static(0.75),
                1024.0,
            ),
            (
                "Decomp: 1.0x + 0-FLOP Idle Freeze Only (17)",
                OptKind::RcMuon(17),
                DynRule::Static(1.00),
                1024.0,
            ),
            (
                "Decomp: Token-Sum No Idle Freeze (rc=18)   ",
                OptKind::RcMuon(18),
                DynRule::Static(1.00),
                1024.0,
            ),
            (
                "Decomp: Token-Sum + Idle Freeze (rc=9)     ",
                OptKind::RcMuon(9),
                DynRule::Static(1.00),
                1024.0,
            ),
            (
                "Decomp: Token-Sum + Sqrt + Freeze (rc=10)  ",
                OptKind::RcMuon(10),
                DynRule::Static(1.00),
                1024.0,
            ),
            (
                "Decomp: Clock-beta2 Only + Freeze [Marek]  ",
                OptKind::RcMuon(12),
                DynRule::Static(1.00),
                1024.0,
            ),
            (
                "Decomp: Clock-WD Only + Freeze (rc=13)     ",
                OptKind::RcMuon(13),
                DynRule::Static(1.00),
                1024.0,
            ),
            (
                "Decomp: Clock-beta1 Only + Freeze (rc=11)  ",
                OptKind::RcMuon(11),
                DynRule::Static(1.00),
                1024.0,
            ),
            (
                "Canonical RC-Muon (Data-Clock+Sqrt, rc=8)  ",
                OptKind::RcMuon(8),
                DynRule::Static(1.00),
                1024.0,
            ),
        ];
        let mut moe_all = vec![Vec::new(); moe_cells.len()];
        let mut moe_pr = vec![Vec::new(); moe_cells.len()];
        let mut moe_cd = vec![Vec::new(); moe_cells.len()];
        let mut moe_fg = vec![Vec::new(); moe_cells.len()];
        let mut moe_sec = vec![0.0f64; moe_cells.len()];
        let (mut b_all_v, mut b_pr_v, mut b_cd_v) = (Vec::new(), Vec::new(), Vec::new());

        for &sd in &seeds5 {
            backend::clear_pool();
            let mut moe_base = SparseMoeTransformer::new(256, 4, 4, 384, sd);
            let mut rng_mb = Rng::new(sd ^ 0x5552026);
            for st in 0..300 {
                let frac = st as f32 / 300.0;
                let lr = if frac < 0.08 {
                    3.0e-3 * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    3.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = sample_utf8_batch(corpora, tile_b, seq_len, &mut rng_mb);
                let _ = moe_base.train_step(
                    &x,
                    &y,
                    tile_b,
                    seq_len,
                    lr,
                    0.05,
                    OptKind::NorMuon,
                    tile_bytes as f32,
                    1024.0,
                );
            }
            let b_en = moe_base.eval_bpb(en_val, 256, eval_win_pr);
            let b_ja = moe_base.eval_bpb(ja_va, 256, eval_win_pr);
            let b_cd = moe_base.eval_bpb(cd_va, 256, eval_win_cd);
            b_all_v.push((b_en + b_ja + b_cd) / 3.0);
            b_pr_v.push(0.5 * (b_en + b_ja));
            b_cd_v.push(b_cd);

            struct ContB {
                x: Vec<usize>,
                y: Vec<usize>,
                batch: usize,
                nt: usize,
            }
            let mut cstream = Vec::with_capacity(60);
            let mut rng_cs = Rng::new(sd ^ 0x9992026);
            let cyc = [1usize, 3, 2];
            for si in 0..60 {
                let nt = cyc[si % 3];
                let b_sz = nt * tile_b;
                let mut x = Vec::with_capacity(b_sz * seq_len);
                let mut y = Vec::with_capacity(b_sz * seq_len);
                for _ in 0..b_sz {
                    let pick = (rng_cs.next_u64() % 100) as usize;
                    let dom = if pick < 48 {
                        0
                    } else if pick < 96 {
                        1
                    } else {
                        2
                    };
                    let data = corpora[dom];
                    let start = (rng_cs.next_u64() as usize) % (data.len() - seq_len - 2);
                    for i in 0..seq_len {
                        x.push(data[start + i] as usize);
                        y.push(data[start + i + 1] as usize);
                    }
                }
                cstream.push(ContB {
                    x,
                    y,
                    batch: b_sz,
                    nt,
                });
            }

            let cont_lr = 1.2e-3f32;
            for (ci, &(_, opt, rule, m_ref_exp)) in moe_cells.iter().enumerate() {
                backend::clear_pool();
                let mut m = moe_base.clone_weights();
                backend::sync();
                let t0 = Instant::now();
                for (si, cb) in cstream.iter().enumerate() {
                    let frac = si as f32 / 60.0;
                    let cos_lr =
                        cont_lr * (0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos()));
                    let eff_lr = eval_rule_lr(cos_lr, cb.nt as f32, rule);
                    let _ = m.train_step(
                        &cb.x,
                        &cb.y,
                        cb.batch,
                        seq_len,
                        eff_lr,
                        0.05,
                        opt,
                        tile_bytes as f32,
                        m_ref_exp,
                    );
                }
                backend::sync();
                moe_sec[ci] += t0.elapsed().as_secs_f64() * 2.5 / (seeds5.len() as f64);
                let en = m.eval_bpb(en_val, 256, eval_win_pr);
                let ja = m.eval_bpb(ja_va, 256, eval_win_pr);
                let cd = m.eval_bpb(cd_va, 256, eval_win_cd);
                moe_all[ci].push((en + ja + cd) / 3.0);
                moe_pr[ci].push(0.5 * (en + ja));
                moe_cd[ci].push(cd);
                moe_fg[ci].push(cd - b_cd);
            }
        }
        let (ba, bas) = mean_std(&b_all_v);
        let (bp, bps) = mean_std(&b_pr_v);
        let (bc, bcs) = mean_std(&b_cd_v);
        println!("  [300-Step Pretrained MoE Base (5s)] | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Code={:.4}+/-{:.4}", ba, bas, bp, bps, bc, bcs);
        let rc_mi = moe_cells.len() - 1;
        for (ci, &(lbl, _, _, _)) in moe_cells.iter().enumerate() {
            let (ma, sa) = mean_std(&moe_all[ci]);
            let (mp, sp) = mean_std(&moe_pr[ci]);
            let (mc, sc) = mean_std(&moe_cd[ci]);
            let (mf, sf) = mean_std(&moe_fg[ci]);
            if ci == rc_mi {
                println!(
                    "  {} | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Code={:.4}+/-{:.4} | Forget={:+.4}+/-{:.4} ({:.1}s) [REF]",
                    lbl, ma, sa, mp, sp, mc, sc, mf, sf, moe_sec[ci]
                );
            } else {
                let (da, _, ta, _, _, wa) = paired_t_ci(&moe_all[rc_mi], &moe_all[ci]);
                let (dp, _, tp, cpl, cph, wp) = paired_t_ci(&moe_pr[rc_mi], &moe_pr[ci]);
                let (df, _, tf, cfl, cfh, wf) = paired_t_ci(&moe_fg[rc_mi], &moe_fg[ci]);
                println!(
                    "  {} | All={:.4}+/-{:.4} | Prose={:.4}+/-{:.4} | Code={:.4}+/-{:.4} | Forget={:+.4}+/-{:.4} ({:.1}s) | RC-Row All d={:+.4} t={:+.2}({}/5) | Pr d={:+.4} t={:+.2} CI=[{:+.4},{:+.4}]({}/5) | Fg d={:+.4} t={:+.2} CI=[{:+.4},{:+.4}]({}/5)",
                    lbl, ma, sa, mp, sp, mc, sc, mf, sf, moe_sec[ci], da, ta, wa, dp, tp, cpl, cph, wp, df, tf, cfl, cfh, wf
                );
            }
            let _ = io::stdout().flush();
        }
    }

    println!("\n[REV8 BENCH AUDIT COMPLETE]");
    let _ = io::stdout().flush();
}

pub fn run_cli(args: &[String]) {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let corpus_dir =
        std::env::var("GALOIS_RC_CORPUS_DIR").unwrap_or_else(|_| "data/flagship".into());
    let en_tr_cand = load_slice(&format!("{}/en_train.utf8", corpus_dir), 24 * 1024 * 1024);
    let en_tr = if en_tr_cand.len() >= 1024 * 1024 {
        en_tr_cand
    } else {
        load_slice(&format!("{}/.hyph/data/train.bin", home), 24 * 1024 * 1024)
    };
    let en_va_cand = load_slice(&format!("{}/en_val.utf8", corpus_dir), 512 * 1024);
    let en_va = if en_va_cand.len() >= 128 * 1024 {
        en_va_cand
    } else {
        load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024)
    };
    let ja_all = load_slice(&format!("{}/ja_train.utf8", corpus_dir), 24 * 1024 * 1024);
    let ja_va_ext = load_slice(&format!("{}/ja_val.utf8", corpus_dir), 512 * 1024);
    let cd_all = load_slice(&format!("{}/code_train.utf8", corpus_dir), 24 * 1024 * 1024);
    let cd_va_ext = load_slice(
        &format!("{}/code_val.utf8", corpus_dir),
        4 * 1024 * 1024 + 512 * 1024,
    );
    assert!(!en_tr.is_empty() && ja_all.len() >= 512 * 1024 && cd_all.len() >= 512 * 1024);
    let (ja_tr, ja_va_tail) = ja_all.split_at(ja_all.len() - 256 * 1024);
    let (cd_tr, cd_va_tail) = cd_all.split_at(cd_all.len() - 256 * 1024);
    let ja_va: &[u8] = if ja_va_ext.len() >= 128 * 1024 {
        &ja_va_ext
    } else {
        ja_va_tail
    };
    let cd_va: &[u8] = if cd_va_ext.len() >= 128 * 1024 {
        &cd_va_ext
    } else {
        cd_va_tail
    };
    let en_val: &[u8] = if en_va.len() >= 128 * 1024 {
        &en_va
    } else {
        &en_tr[..256 * 1024]
    };
    let corpora: [&[u8]; 3] = [
        &en_tr,
        if ja_va_ext.len() >= 128 * 1024 {
            &ja_all
        } else {
            ja_tr
        },
        if cd_va_ext.len() >= 128 * 1024 {
            &cd_all
        } else {
            cd_tr
        },
    ];

    let mode = args.first().map(|s| s.as_str()).unwrap_or("--default");
    match mode {
        "--sweep-dense" => run_dense_sweep(&corpora, en_val, ja_va, cd_va),
        "--sweep-sft" => run_sft_sweep(&corpora, en_val, ja_va, cd_va),
        "--sweep-moe" => run_moe_sweep(&corpora, en_val, ja_va, cd_va),
        "--multiseed" => run_multiseed_rigor(&corpora, en_val, ja_va, cd_va),
        "--calibrated-ucurve" => run_calibrated_ucurve_and_sft3seed(&corpora, en_val, ja_va, cd_va),
        "--rev3-audit" => run_rev3_audit(&corpora, en_val, ja_va, cd_va),
        "--rev3-r5" => run_rev3_r5_high_snr(cd_va),
        "--rev4-audit" => run_rev4_audit(&corpora, en_val, ja_va, cd_va),
        "--rev5-audit" => run_rev5_audit(&corpora, en_val, ja_va, cd_va),
        "--rev6-audit" => run_rev6_audit(&corpora, en_val, ja_va, cd_va),
        "--rev7-audit" => run_rev7_audit(&corpora, en_val, ja_va, cd_va),
        "--rev8-audit" => run_rev8_audit(&corpora, en_val, ja_va, cd_va, false),
        "--rev8-part234" => run_rev8_audit(&corpora, en_val, ja_va, cd_va, true),
        "--rev9-audit" => run_rev9_audit(&corpora, en_val, ja_va, cd_va),
        "--rev10-pilot" => run_rev10_pilot(&corpora, en_val, ja_va, cd_va),
        "--rev10-s1" => run_rev10_suite1(&corpora, en_val, ja_va, cd_va),
        "--rev10-s2" => run_rev10_suite2(&corpora, en_val, ja_va, cd_va),
        "--rev10-s2-job" => {
            let s_idx: usize = args
                .get(1)
                .and_then(|s| s.parse().ok())
                .expect("usage: --rev10-s2-job <0..9> <2a|2b|all>");
            let part = args.get(2).map(|s| s.as_str()).unwrap_or("all");
            run_rev10_suite2_job(&corpora, en_val, ja_va, cd_va, s_idx, part);
        }
        "--rev10-s2-range" => {
            let s0: usize = args
                .get(1)
                .and_then(|s| s.parse().ok())
                .expect("usage: --rev10-s2-range <start> <end> [part]");
            let s1: usize = args
                .get(2)
                .and_then(|s| s.parse().ok())
                .expect("usage: --rev10-s2-range <start> <end> [part]");
            let part = args.get(3).map(|s| s.as_str()).unwrap_or("all");
            run_rev10_suite2_range(&corpora, en_val, ja_va, cd_va, s0, s1, part);
        }
        "--rev10-s2-auto" => {
            let sb: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(240.0);
            run_rev10_suite2_auto(&corpora, en_val, ja_va, cd_va, sb);
        }
        "--rev10-s2-summary" => run_rev10_suite2_summary(),
        "--rev11-s1-auto" => {
            let sb: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(270.0);
            run_rev11_suite1_auto(&corpora, en_val, ja_va, cd_va, sb);
        }
        "--rev11-s1-summary" => run_rev11_suite1_summary(),
        "--rev12-s1-auto" => {
            let sb: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(360.0);
            run_rev12_suite1_auto(&corpora, en_val, ja_va, cd_va, sb);
        }
        "--rev12-s1-summary" => run_rev12_suite1_summary(),
        "--rev10-s3" => run_rev10_suite3(&corpora, en_val, ja_va, cd_va),
        "--rev10-all" => {
            run_rev10_pilot(&corpora, en_val, ja_va, cd_va);
            run_rev10_suite1(&corpora, en_val, ja_va, cd_va);
            run_rev10_suite2(&corpora, en_val, ja_va, cd_va);
            run_rev10_suite3(&corpora, en_val, ja_va, cd_va);
        }
        "--bench-speed" => run_speed_and_parity_bench(&corpora, en_val, ja_va, cd_va),
        "--all-audit" => {
            run_dense_sweep(&corpora, en_val, ja_va, cd_va);
            run_sft_sweep(&corpora, en_val, ja_va, cd_va);
            run_moe_sweep(&corpora, en_val, ja_va, cd_va);
            run_multiseed_rigor(&corpora, en_val, ja_va, cd_va);
        }
        _ => {
            run_calibrated_ucurve_and_sft3seed(&corpora, en_val, ja_va, cd_va);
        }
    }
}
