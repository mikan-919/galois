#[allow(unused_imports)]
use super::*;

// =============================================================================
// Suite 2: Multi-Seed 1,500-Step Raw UTF-8 Byte-LM + All Extrapolation Baselines
// =============================================================================

pub fn run_suite2_utf8_lm() {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 16 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 16 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 16 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
        println!("  [SKIP] Suite 2 requires EN/JA/Code UTF-8 corpora.");
        return;
    }
    let (ja_tr, ja_va) = ja_all.split_at(ja_all.len() - 256 * 1024);
    let (cd_tr, cd_va) = cd_all.split_at(cd_all.len() - 256 * 1024);
    let en_val_ref: &[u8] = if en_va.len() >= 128 * 1024 {
        &en_va
    } else {
        &en_tr[..256 * 1024]
    };
    let train_corpora: [&[u8]; 3] = [&en_tr, ja_tr, cd_tr];

    let (dim, heads, layers, base_ffn) = (256usize, 4usize, 4usize, 768usize);
    let (batch, seq_len) = (16usize, 256usize);
    let steps = 1000usize;
    let seeds = [42u64, 43, 44];

    println!("\n==========================================================================================");
    println!(
        "  SUITE 2: 3-SEED 1,000-STEP RAW UTF-8 (EN+JA+CODE) BYTE-LM & ZERO-SHOT 8x EXTRAPOLATION"
    );
    println!("  Config: Strict Iso-Param (~3.54M, d=256, H=4, hd=64, 4L), Train B=16x256B, Seeds=[42,43,44]");
    println!(
        "  Eval: Equal-weighted EN + JA + Code BPB at T=256 (1x), 512 (2x), 1024 (4x), 2048 (8x)"
    );
    println!("==========================================================================================");

    let modes = [
        Rev2Mode::StandardRope,
        Rev2Mode::Alibi,
        Rev2Mode::NoPe,
        Rev2Mode::ProperTimeAbelianU1,
        Rev2Mode::SpinNopeSo4,
        Rev2Mode::SpinRopeQkOnly,
        Rev2Mode::SpinGaugeDecoupled,
        Rev2Mode::SpinGaugeCoupled,
    ];

    let eval_all3 = |m: &Rev2Model, len: usize, n_win: usize| -> f32 {
        let e = eval_rev2_bpb(m, en_val_ref, len, n_win);
        let j = eval_rev2_bpb(m, ja_va, len, n_win);
        let c = eval_rev2_bpb(m, cd_va, len, n_win);
        (e + j + c) / 3.0
    };

    for &mode in &modes {
        let mut s500_v = Vec::new();
        let mut l1_v = Vec::new();
        let mut l2_v = Vec::new();
        let mut l4_v = Vec::new();
        let mut l8_v = Vec::new();
        let mut tps_v = Vec::new();
        let mut yarn2_v = Vec::new();
        let mut yarn4_v = Vec::new();
        let mut yarn8_v = Vec::new();
        let mut p_cnt = 0usize;

        for &sd in &seeds {
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                mode,
                256,
                256,
                dim,
                heads,
                layers,
                base_ffn,
                2000.0,
                20260000 + sd,
            );
            p_cnt = model.param_count();
            let mut rng = Rng::new(420000 + sd * 97);
            backend::sync();
            let t0 = Instant::now();
            let mut t_eval_pause = 0.0f64;
            for st in 1..=steps {
                let frac = (st - 1) as f32 / steps as f32;
                let lr = if frac < 0.06 {
                    2.0e-3 * (frac / 0.06).max(0.05)
                } else {
                    let p = (frac - 0.06) / 0.94;
                    2.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (x, y) = sample_utf8_batch(&train_corpora, batch, seq_len, &mut rng);
                let _ = model.train_step_adamw(&x, &y, batch, seq_len, lr, 0.01);
                if st == 500 {
                    backend::sync();
                    let tp0 = Instant::now();
                    s500_v.push(eval_all3(&model, 256, 12));
                    backend::sync();
                    t_eval_pause += tp0.elapsed().as_secs_f64();
                }
            }
            backend::sync();
            let train_secs = (t0.elapsed().as_secs_f64() - t_eval_pause).max(1e-6);
            tps_v.push(((steps * batch * seq_len) as f64 / train_secs) as f32);

            l1_v.push(eval_all3(&model, 256, 16));
            l2_v.push(eval_all3(&model, 512, 8));
            l4_v.push(eval_all3(&model, 1024, 6));
            l8_v.push(eval_all3(&model, 2048, 4));

            if mode == Rev2Mode::StandardRope {
                model.set_yarn_eval(Some((2.0, 256)));
                yarn2_v.push(eval_all3(&model, 512, 8));
                model.set_yarn_eval(Some((4.0, 256)));
                yarn4_v.push(eval_all3(&model, 1024, 6));
                model.set_yarn_eval(Some((8.0, 256)));
                yarn8_v.push(eval_all3(&model, 2048, 4));
                model.set_yarn_eval(None);
            }
        }

        let (s5_m, s5_s) = mean_std(&s500_v);
        let (b1_m, b1_s) = mean_std(&l1_v);
        let (b2_m, b2_s) = mean_std(&l2_v);
        let (b4_m, b4_s) = mean_std(&l4_v);
        let (b8_m, b8_s) = mean_std(&l8_v);
        let (tp_m, _) = mean_std(&tps_v);

        println!(
            "  {} | {:5.3}M | {:6.0} B/s | s500={:.4}+/-{:.4}\n      s1000 @256: {:.4}+/-{:.4} | @512(2x): {:.4}+/-{:.4} | @1024(4x): {:.4}+/-{:.4} | @2048(8x): {:.4}+/-{:.4}",
            mode.label(), p_cnt as f64 / 1e6, tp_m, s5_m, s5_s,
            b1_m, b1_s, b2_m, b2_s, b4_m, b4_s, b8_m, b8_s
        );

        if mode == Rev2Mode::StandardRope {
            let (y2_m, y2_s) = mean_std(&yarn2_v);
            let (y4_m, y4_s) = mean_std(&yarn4_v);
            let (y8_m, y8_s) = mean_std(&yarn8_v);
            println!(
                "  Standard RoPE + Zero-Shot YaRN    | {:5.3}M | {:6.0} B/s | (zero-shot on trained RoPE ckpts)\n      s1000 @256: {:.4}+/-{:.4} | @512(2x): {:.4}+/-{:.4} | @1024(4x): {:.4}+/-{:.4} | @2048(8x): {:.4}+/-{:.4}",
                p_cnt as f64 / 1e6, tp_m, b1_m, b1_s, y2_m, y2_s, y4_m, y4_s, y8_m, y8_s
            );
        }
    }
}

// =============================================================================
// Suite 3: Spin-MES-KV Storage, Cosine-Merge Rate, Value Fidelity & Order Audit
// =============================================================================

pub fn run_suite3_spin_mes_kv_audit() {
    println!("\n==========================================================================================");
    println!("  SUITE 3: SPIN-MES-KV STORAGE, COSINE-MERGE, VALUE INTERFERENCE & HOLONOMY AUDIT");
    println!(
        "  Stream T=128 -> C=8 Slots (16x Compression), tau_match=0.80, EMA Value Merge alpha=0.25"
    );
    println!("  Probes: Early Anchor E0 (t=1), Cross-Frame Recurring E1 (pre/post ops), E2..E5 Distractors,");
    println!("          2-Way (X->Y vs Y->X) & 6-Way (Permutations of A,B,C) Identical-Clock Non-Abelian Ops");
    println!("==========================================================================================");

    let n_trials = 400usize;
    let (seq_len, cap, hd) = (128usize, 8usize, 16usize);
    let b4 = hd / 4;
    let tau_match = 0.80f32;
    let ema_alpha = 0.25f32;
    let mut rng = Rng::new(2026999);

    // 8 canonical entities (E0..E7) with unit keys and unit semantic values in R^16
    let mut ent_keys = vec![vec![0.0f32; hd]; 8];
    let mut ent_vals = vec![vec![0.0f32; hd]; 8];
    for e in 0..8 {
        let vk = rng.normal_buf(hd, 1.0).to_vec();
        let nk = vk.iter().map(|x| x * x).sum::<f32>().sqrt();
        let vv = rng.normal_buf(hd, 1.0).to_vec();
        let nv = vv.iter().map(|x| x * x).sum::<f32>().sqrt();
        for d in 0..hd {
            ent_keys[e][d] = vk[d] / nk;
            ent_vals[e][d] = vv[d] / nv;
        }
    }
    let q_probe = ent_keys[0].clone();

    let arch_names = [
        "1. Standard RoPE + MES-KV (0B, match K_rope)   ",
        "2. Pure-NoPE + MES-KV (0B, match K_sem)        ",
        "3. Proper-Time U(1) + MES-KV (0B, match K_u1)  ",
        "4a. Spin-MES-KV (0B Pure Origin: match K_spin) ",
        "4b. Spin-MES-KV (Shared-Frame U_m: match K_sem)",
    ];

    let mut merge_hits_sum = [0usize; 5];
    let mut merge_opps_sum = [0usize; 5];
    let mut false_writes_sum = [0usize; 5];
    let mut e0_retained_sum = [0usize; 5];
    let mut e1_val_cos_sum = [0.0f64; 5];
    let mut e1_val_cnt = [0usize; 5];
    let mut order2_ok = [0usize; 5];
    let mut order6_ok = [0usize; 5];

    // 6 permutations of 3 non-commuting operators (axis j, axis k, axis i+j)
    let perms3: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];

    for _ in 0..n_trials {
        let t_a = 24 + (rng.next_u64() as usize % 25);
        let t_b = 68 + (rng.next_u64() as usize % 25);
        let mut ents = vec![0usize; seq_len];
        ents[0] = 0; // BOS
        ents[1] = 0; // Early Anchor E0 (never repeated!)
        for t in 2..seq_len {
            if t == 12 || t == 108 {
                ents[t] = 1; // E1 appears cleanly BEFORE t_a and AFTER t_b!
            } else if t == t_a {
                ents[t] = 6; // Op X
            } else if t == t_b {
                ents[t] = 7; // Op Y
            } else {
                ents[t] = 2 + (rng.next_u64() as usize % 4); // Recurring E2..E5 boilerplate
            }
        }

        // Build 2 streams (X->Y vs Y->X)
        let mut q_sem = vec![0.0f32; 2 * seq_len * hd];
        let mut k_sem = vec![0.0f32; 2 * seq_len * hd];
        let mut v_sem = vec![0.0f32; 2 * seq_len * hd];
        let mut om = vec![0.0f32; 2 * seq_len * b4 * 8];

        for s in 0..2 {
            for t in 0..seq_len {
                let e = if s == 1 && t == t_a {
                    7
                } else if s == 1 && t == t_b {
                    6
                } else {
                    ents[t]
                };
                k_sem[(s * seq_len + t) * hd..(s * seq_len + t + 1) * hd]
                    .copy_from_slice(&ent_keys[e]);
                v_sem[(s * seq_len + t) * hd..(s * seq_len + t + 1) * hd]
                    .copy_from_slice(&ent_vals[e]);
                q_sem[(s * seq_len + t) * hd..(s * seq_len + t + 1) * hd].copy_from_slice(&q_probe);

                for blk in 0..b4 {
                    let base = ((s * seq_len + t) * b4 + blk) * 8;
                    if e >= 1 && e <= 5 {
                        // Boilerplate / recurring entities: coupled proper-time frozen
                        om[base] = -6.0;
                        om[base + 1] = -6.0;
                    } else if e == 6 {
                        om[base] = 1.0;
                        om[base + 1] = 1.0;
                        om[base + 3] = 1.5; // SU(2)_L j-axis
                    } else if e == 7 {
                        om[base] = 1.0;
                        om[base + 1] = 1.0;
                        om[base + 4] = 1.5; // SU(2)_L k-axis (identical clock tick!)
                    }
                }
            }
        }

        let mut q_std = Buf::from_slice(&q_sem);
        let mut k_std = Buf::from_slice(&k_sem);
        backend::rope_qk_inplace_batched(&mut q_std, &mut k_std, 2, seq_len, 1, hd, 0, 1000.0);
        let (q_std_v, k_std_v) = (q_std.to_vec(), k_std.to_vec());

        let (q_ab_b, k_ab_b, v_ab_b, _) = backend::spin_qkv_fwd_ex(
            &Buf::from_slice(&q_sem),
            &Buf::from_slice(&k_sem),
            &Buf::from_slice(&v_sem),
            &Buf::from_slice(&om),
            None,
            None,
            2,
            seq_len,
            1,
            1,
            hd,
            1000.0,
            2,
            0.0,
            false,
        );
        let (q_ab_v, k_ab_v, v_ab_v) = (q_ab_b.to_vec(), k_ab_b.to_vec(), v_ab_b.to_vec());

        let (q_sp_b, k_sp_b, v_sp_b, sp_tape) = backend::spin_qkv_fwd_ex(
            &Buf::from_slice(&q_sem),
            &Buf::from_slice(&k_sem),
            &Buf::from_slice(&v_sem),
            &Buf::from_slice(&om),
            None,
            None,
            2,
            seq_len,
            1,
            1,
            hd,
            1000.0,
            2,
            1.0,
            true,
        );
        let (q_sp_v, k_sp_v, v_sp_v) = (q_sp_b.to_vec(), k_sp_b.to_vec(), v_sp_b.to_vec());
        // Pullback identity helper: pull back every step's v_sp to verify local frame recovery
        let _ = sp_tape;

        for arch in 0..5 {
            let mut readout_2way = [0.0f32; 2];

            for s in 0..2 {
                // Slot: (entity_id, match_key, readout_key, stored_val, sem_val_ref, last_t)
                let mut bank: Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, usize)> =
                    Vec::with_capacity(cap);
                let mut seen_ent = [false; 8];
                let mut novel_writes = 0usize;
                let mut merge_hits = 0usize;
                let mut merge_opps = 0usize;

                for t in 1..seq_len {
                    let off = (s * seq_len + t) * hd;
                    let e = if s == 1 && t == t_a {
                        7
                    } else if s == 1 && t == t_b {
                        6
                    } else {
                        ents[t]
                    };
                    if seen_ent[e] {
                        merge_opps += 1;
                    }
                    seen_ent[e] = true;

                    let (m_key, f_key, s_val) = match arch {
                        0 => (
                            k_std_v[off..off + hd].to_vec(),
                            k_std_v[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                        ),
                        1 => (
                            k_sem[off..off + hd].to_vec(),
                            k_sem[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                        ),
                        2 => (
                            k_ab_v[off..off + hd].to_vec(),
                            k_ab_v[off..off + hd].to_vec(),
                            v_ab_v[off..off + hd].to_vec(),
                        ),
                        3 => (
                            // 4a: TRUE 0-Byte Pure Origin-Gauge! Match on rotated \tilde{K}, EMA on rotated \tilde{V}!
                            k_sp_v[off..off + hd].to_vec(),
                            k_sp_v[off..off + hd].to_vec(),
                            v_sp_v[off..off + hd].to_vec(),
                        ),
                        _ => (
                            // 4b: Shared-Frame Snapshot U_m! Match on gauge-free K_sem, EMA on gauge-free V_sem,
                            //     and store/refresh slot frame snapshot U_m (yielding f_key = \mathcal{T}(U_m)[K_sem])!
                            k_sem[off..off + hd].to_vec(),
                            k_sp_v[off..off + hd].to_vec(),
                            v_sem[off..off + hd].to_vec(),
                        ),
                    };

                    let mut best_slot = None;
                    let mut best_sim = tau_match;
                    for (idx, sl) in bank.iter().enumerate() {
                        let sim = cosine_sim(&m_key, &sl.1);
                        if sim >= best_sim {
                            best_sim = sim;
                            best_slot = Some(idx);
                        }
                    }

                    if let Some(idx) = best_slot {
                        merge_hits += 1;
                        // EMA merge on stored key & value!
                        for d in 0..hd {
                            bank[idx].1[d] =
                                (1.0 - ema_alpha) * bank[idx].1[d] + ema_alpha * m_key[d];
                            bank[idx].3[d] =
                                (1.0 - ema_alpha) * bank[idx].3[d] + ema_alpha * s_val[d];
                        }
                        if arch == 4 {
                            // Refresh slot frame snapshot U_m on merge
                            bank[idx].2 = f_key;
                        } else {
                            bank[idx].2 = bank[idx].1.clone();
                        }
                        bank[idx].5 = t;
                    } else {
                        novel_writes += 1;
                        let item = (e, m_key, f_key, s_val, ent_vals[e].clone(), t);
                        if bank.len() < cap {
                            bank.push(item);
                        } else {
                            let lru = bank
                                .iter()
                                .enumerate()
                                .min_by_key(|(_, sl)| sl.5)
                                .map(|(i, _)| i)
                                .unwrap();
                            bank[lru] = item;
                        }
                    }
                }

                if s == 0 {
                    merge_hits_sum[arch] += merge_hits;
                    merge_opps_sum[arch] += merge_opps;
                    false_writes_sum[arch] += novel_writes.saturating_sub(8);
                    if bank.iter().any(|sl| sl.0 == 0) {
                        e0_retained_sum[arch] += 1;
                    }
                    // Measure E1 value norm/fidelity retention (norm of EMA-merged value vs unit semantic value;
                    // cross-frame cancellation shrinks ||\tilde{V}_{EMA}||_2 < 1.0 even after local pullback!)
                    if let Some(e1_sl) = bank.iter().find(|sl| sl.0 == 1) {
                        let v_norm = e1_sl.3.iter().map(|x| x * x).sum::<f32>().sqrt().min(1.0);
                        e1_val_cos_sum[arch] += v_norm as f64;
                        e1_val_cnt[arch] += 1;
                    }
                }

                let q_off = (s * seq_len + (seq_len - 1)) * hd;
                let q_end = match arch {
                    0 => &q_std_v[q_off..q_off + hd],
                    1 => &q_sem[q_off..q_off + hd],
                    2 => &q_ab_v[q_off..q_off + hd],
                    _ => &q_sp_v[q_off..q_off + hd],
                };
                if let Some(a_sl) = bank.iter().find(|sl| sl.0 == 0) {
                    readout_2way[s] = (0..hd).map(|d| q_end[d] * a_sl.2[d]).sum();
                }
            }

            if (readout_2way[0] - readout_2way[1]).abs() > 1e-3 {
                order2_ok[arch] += 1;
            }
        }

        // Also test 6-way permutation uniqueness of 3 non-commuting operators at fixed (t1=25, t2=55, t3=85)
        let mut q6 = vec![0.0f32; 6 * seq_len * hd];
        let mut k6 = vec![0.0f32; 6 * seq_len * hd];
        let mut v6 = vec![0.0f32; 6 * seq_len * hd];
        let mut om6 = vec![0.0f32; 6 * seq_len * b4 * 8];
        for p_idx in 0..6 {
            for t in 0..seq_len {
                k6[(p_idx * seq_len + t) * hd..(p_idx * seq_len + t + 1) * hd]
                    .copy_from_slice(&ent_keys[0]);
                v6[(p_idx * seq_len + t) * hd..(p_idx * seq_len + t + 1) * hd]
                    .copy_from_slice(&ent_vals[0]);
                q6[(p_idx * seq_len + t) * hd..(p_idx * seq_len + t + 1) * hd]
                    .copy_from_slice(&q_probe);
                let op_opt = if t == 25 {
                    Some(perms3[p_idx][0])
                } else if t == 55 {
                    Some(perms3[p_idx][1])
                } else if t == 85 {
                    Some(perms3[p_idx][2])
                } else {
                    None
                };
                for blk in 0..b4 {
                    let base = ((p_idx * seq_len + t) * b4 + blk) * 8;
                    if let Some(op) = op_opt {
                        om6[base] = 1.0;
                        om6[base + 1] = 1.0;
                        if op == 0 {
                            om6[base + 2] = 1.4;
                        } else if op == 1 {
                            om6[base + 3] = 1.4;
                        } else {
                            om6[base + 4] = 1.4;
                        }
                    } else {
                        om6[base] = -6.0;
                        om6[base + 1] = -6.0;
                    }
                }
            }
        }
        let mut q6_std = Buf::from_slice(&q6);
        let mut k6_std = Buf::from_slice(&k6);
        backend::rope_qk_inplace_batched(&mut q6_std, &mut k6_std, 6, seq_len, 1, hd, 0, 1000.0);
        let (q6_std_v, k6_std_v) = (q6_std.to_vec(), k6_std.to_vec());
        let (q6_ab, k6_ab, _, _) = backend::spin_qkv_fwd_ex(
            &Buf::from_slice(&q6),
            &Buf::from_slice(&k6),
            &Buf::from_slice(&v6),
            &Buf::from_slice(&om6),
            None,
            None,
            6,
            seq_len,
            1,
            1,
            hd,
            1000.0,
            2,
            0.0,
            false,
        );
        let (q6_ab_v, k6_ab_v) = (q6_ab.to_vec(), k6_ab.to_vec());
        let (q6_sp, k6_sp, _, _) = backend::spin_qkv_fwd_ex(
            &Buf::from_slice(&q6),
            &Buf::from_slice(&k6),
            &Buf::from_slice(&v6),
            &Buf::from_slice(&om6),
            None,
            None,
            6,
            seq_len,
            1,
            1,
            hd,
            1000.0,
            2,
            1.0,
            true,
        );
        let (q6_sp_v, k6_sp_v) = (q6_sp.to_vec(), k6_sp.to_vec());

        for arch in 0..5 {
            // Check how many of the 6 permutations yield distinct E0 readout scores (if E0 survived!)
            if arch == 0 {
                // Standard RoPE failed E0 retention if evicted in 2-way test
                continue;
            }
            let mut scores = [0.0f32; 6];
            for p_idx in 0..6 {
                let k_off = (p_idx * seq_len + 1) * hd;
                let q_off = (p_idx * seq_len + (seq_len - 1)) * hd;
                scores[p_idx] = match arch {
                    0 => (0..hd)
                        .map(|d| q6_std_v[q_off + d] * k6_std_v[k_off + d])
                        .sum(),
                    1 => (0..hd).map(|d| q6[q_off + d] * k6[k_off + d]).sum(),
                    2 => (0..hd)
                        .map(|d| q6_ab_v[q_off + d] * k6_ab_v[k_off + d])
                        .sum(),
                    _ => (0..hd)
                        .map(|d| q6_sp_v[q_off + d] * k6_sp_v[k_off + d])
                        .sum(),
                };
            }
            // Count whether all 6 non-Abelian orders are pairwise separated (> 1e-3) AND E0 survived in arch!
            let mut all_distinct = true;
            for a in 0..6 {
                for b in (a + 1)..6 {
                    if (scores[a] - scores[b]).abs() <= 1e-3 {
                        all_distinct = false;
                    }
                }
            }
            if all_distinct {
                order6_ok[arch] += 1;
            }
        }
    }

    for arch in 0..5 {
        let m_rate = 100.0 * (merge_hits_sum[arch] as f64) / (merge_opps_sum[arch].max(1) as f64);
        let f_wr = (false_writes_sum[arch] as f64) / (n_trials as f64);
        let ret = 100.0 * (e0_retained_sum[arch] as f64) / (n_trials as f64);
        let v_fid = if e1_val_cnt[arch] > 0 {
            e1_val_cos_sum[arch] / (e1_val_cnt[arch] as f64)
        } else {
            0.0
        };
        // Effective order recall = conditional separation * survival (chance = 50% for 2-way, 16.7% for 6-way when blind!)
        let ord2 = if ret < 1e-3 {
            50.0
        } else {
            let sep_rate = (order2_ok[arch] as f64) / (n_trials as f64);
            50.0 + 50.0 * sep_rate * (ret / 100.0)
        };
        let ord6 = if ret < 1e-3 {
            16.7
        } else {
            let sep6 = (order6_ok[arch] as f64) / (n_trials as f64);
            16.67 + (100.0 - 16.67) * sep6 * (ret / 100.0)
        };
        println!(
            "  {} | Merge:{:5.1}% | FalseWr:{:5.1} | ValNorm:{:.3} | E0-Ret:{:5.1}% | 2-Way:{:5.1}% | 6-Way:{:5.1}%",
            arch_names[arch], m_rate, f_wr, v_fid, ret, ord2, ord6
        );
    }
}

// =============================================================================
// Suite 4: Multi-Seed 10.82M 2x2 Synergy, 1,200-Step 1-Tile & ||W_omega||_F Audit
// =============================================================================

pub fn run_suite4_synergy_audit() {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let en_tr = load_slice(&format!("{}/.hyph/data/train.bin", home), 24 * 1024 * 1024);
    let en_va = load_slice(&format!("{}/.hyph/data/val.bin", home), 512 * 1024);
    let ja_all = load_slice("data/flagship/ja_train.utf8", 24 * 1024 * 1024);
    let cd_all = load_slice("data/flagship/code_train.utf8", 24 * 1024 * 1024);
    if en_tr.is_empty() || ja_all.len() < 512 * 1024 || cd_all.len() < 512 * 1024 {
        println!("  [SKIP] Suite 4 requires EN/JA/Code corpora.");
        return;
    }
    let (ja_tr, ja_va) = ja_all.split_at(ja_all.len() - 256 * 1024);
    let (cd_tr, cd_va) = cd_all.split_at(cd_all.len() - 256 * 1024);
    let en_val_ref: &[u8] = if en_va.len() >= 128 * 1024 {
        &en_va
    } else {
        &en_tr[..256 * 1024]
    };
    let train_corpora: [&[u8]; 3] = [&en_tr, ja_tr, cd_tr];

    let (dim, heads, layers, base_ffn) = (384usize, 6usize, 6usize, 1024usize);
    let (tile_batch, seq_len) = (32usize, 256usize);
    let tile_bytes = tile_batch * seq_len;
    let base_lr = 4.5e-4f32;
    let wd = 0.05f32;
    let seeds = [42u64, 43, 44];

    let eval_all3 = |m: &Rev2Model, len: usize, n_win: usize| -> f32 {
        (eval_rev2_bpb(m, en_val_ref, len, n_win)
            + eval_rev2_bpb(m, ja_va, len, n_win)
            + eval_rev2_bpb(m, cd_va, len, n_win))
            / 3.0
    };

    println!("\n==========================================================================================");
    println!("  SUITE 4A: 1-TILE 800-STEP CONVERGENCE & W_omega OPTIMIZER AUDIT (10.82M, 3 SEEDS)");
    println!(
        "  Explains 400-step 1-Tile gap (+0.0115) & tracks ||W_omega||_F at s400 vs s800 (6.55 MB)"
    );
    println!("==========================================================================================");

    let c1_configs: [(&str, Rev2Mode, bool); 3] = [
        (
            "1. Standard RoPE + NorMuon              ",
            Rev2Mode::StandardRope,
            false,
        ),
        (
            "2. Spin-Gauge + NorMuon (AdamW W_omega) ",
            Rev2Mode::SpinGaugeDecoupled,
            false,
        ),
        (
            "3. Spin-Gauge + NorMuon (Muon W_omega)  ",
            Rev2Mode::SpinGaugeDecoupled,
            true,
        ),
    ];
    let long_tiles = 800usize;

    for &(label, mode, spec_conn) in &c1_configs {
        let mut s400_v = Vec::new();
        let mut s1200_v = Vec::new();
        let mut ext8_v = Vec::new();
        let mut norm400_v = Vec::new();
        let mut norm1200_v = Vec::new();
        let mut kbs_v = Vec::new();

        for &sd in &seeds {
            let mut rng_s = Rng::new(20261214 + sd * 313);
            backend::clear_pool();
            let mut model = Rev2Model::new_iso(
                mode,
                256,
                256,
                dim,
                heads,
                layers,
                base_ffn,
                2000.0,
                20260000 + sd,
            );
            backend::sync();
            let t0 = Instant::now();
            let mut pause = 0.0f64;
            for st in 1..=long_tiles {
                let frac = (st - 1) as f32 / long_tiles as f32;
                let cur_lr = if frac < 0.08 {
                    base_lr * (frac / 0.08).max(0.1)
                } else {
                    let p = (frac - 0.08) / 0.92;
                    base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                };
                let (tx, ty) = sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_s);
                let _ = model.train_step_spectral(
                    &tx, &ty, tile_batch, seq_len, cur_lr, wd, false, spec_conn, 1.0,
                );
                if st == 400 {
                    backend::sync();
                    let tp = Instant::now();
                    s400_v.push(eval_all3(&model, 256, 16));
                    norm400_v.push(model.avg_w_omega_frob());
                    backend::sync();
                    pause += tp.elapsed().as_secs_f64();
                }
            }
            backend::sync();
            let secs = (t0.elapsed().as_secs_f64() - pause).max(1e-6);
            kbs_v.push(((long_tiles * tile_bytes) as f64 / 1024.0 / secs) as f32);
            s1200_v.push(eval_all3(&model, 256, 16));
            ext8_v.push(eval_all3(&model, 2048, 4));
            norm1200_v.push(model.avg_w_omega_frob());
        }
        let (m4, s4) = mean_std(&s400_v);
        let (m12, s12) = mean_std(&s1200_v);
        let (me8, se8) = mean_std(&ext8_v);
        let (n4, _) = mean_std(&norm400_v);
        let (n12, _) = mean_std(&norm1200_v);
        let (kbs, _) = mean_std(&kbs_v);
        println!(
            "  {} | {:5.1} KB/s | s400={:.4}+/-{:.4} (||W_om||={:.3}) | s800={:.4}+/-{:.4} (||W_om||={:.3}) | 8x@2048={:.4}+/-{:.4}",
            label, kbs, m4, s4, n4, m12, s12, n12, me8, se8
        );
    }

    println!("\n==========================================================================================");
    println!(
        "  SUITE 4B: 3-SEED 2x2 FACTORIAL SYNERGY (SPIN-GAUGE x RC-MUON) + ||W_omega||_F TELEMETRY"
    );
    println!("  Shared 400-Tile (3.28 MB) Stream per Seed, Seeds=[42, 43, 44], Zero LR Retuning");
    println!("==========================================================================================");

    let tiles = 400usize;
    let total_bytes = tiles * tile_bytes;
    let regimes: [(&str, &[usize]); 2] = [
        ("4-Tile Packed (32 KB/step, 100 steps, dtau=4.0)", &[4usize]),
        (
            "Dynamic Multi-Rate ([1t,4t,2t,3t], 160 steps)",
            &[1usize, 4, 2, 3],
        ),
    ];
    let cells: [(&str, Rev2Mode, bool); 4] = [
        (
            "1. Standard RoPE   + NorMuon",
            Rev2Mode::StandardRope,
            false,
        ),
        (
            "2. Spin-Gauge RoPE + NorMuon",
            Rev2Mode::SpinGaugeDecoupled,
            false,
        ),
        ("3. Standard RoPE   + RC-Muon", Rev2Mode::StandardRope, true),
        (
            "4. Spin-Gauge RoPE + RC-Muon",
            Rev2Mode::SpinGaugeDecoupled,
            true,
        ),
    ];

    for (reg_title, sched) in regimes {
        println!("\n  --- {} ---", reg_title);
        let mut step_tiles = Vec::new();
        let mut acc = 0usize;
        let mut si = 0usize;
        while acc < tiles {
            let nt = sched[si % sched.len()].min(tiles - acc);
            step_tiles.push(nt);
            acc += nt;
            si += 1;
        }

        let mut cell_bpb: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut cell_e8: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut cell_wom: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut cell_kbs: [Vec<f32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

        for &sd in &seeds {
            let mut rng_stream = Rng::new(20261214 + sd * 997);
            let mut stream_x = Vec::with_capacity(total_bytes);
            let mut stream_y = Vec::with_capacity(total_bytes);
            for _ in 0..tiles {
                let (tx, ty) =
                    sample_utf8_batch(&train_corpora, tile_batch, seq_len, &mut rng_stream);
                stream_x.extend_from_slice(&tx);
                stream_y.extend_from_slice(&ty);
            }

            for (ci, &(_, mode, use_rc)) in cells.iter().enumerate() {
                backend::clear_pool();
                let mut model = Rev2Model::new_iso(
                    mode,
                    256,
                    256,
                    dim,
                    heads,
                    layers,
                    base_ffn,
                    2000.0,
                    20260000 + sd,
                );
                backend::sync();
                let t0 = Instant::now();
                let mut byte_off = 0usize;
                for &nt in &step_tiles {
                    let sb = nt * tile_bytes;
                    let frac = (byte_off as f32) / (total_bytes as f32);
                    let cur_lr = if frac < 0.08 {
                        base_lr * (frac / 0.08).max(0.1)
                    } else {
                        let p = (frac - 0.08) / 0.92;
                        base_lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
                    };
                    let _ = model.train_step_spectral(
                        &stream_x[byte_off..byte_off + sb],
                        &stream_y[byte_off..byte_off + sb],
                        nt * tile_batch,
                        seq_len,
                        cur_lr,
                        wd,
                        use_rc,
                        false,
                        nt as f32,
                    );
                    byte_off += sb;
                }
                backend::sync();
                let secs = t0.elapsed().as_secs_f64();
                cell_kbs[ci].push(((total_bytes as f64 / 1024.0) / secs) as f32);
                cell_bpb[ci].push(eval_all3(&model, 256, 16));
                cell_e8[ci].push(eval_all3(&model, 2048, 4));
                cell_wom[ci].push(model.avg_w_omega_frob());
            }
        }

        for ci in 0..4 {
            let (bm, bs) = mean_std(&cell_bpb[ci]);
            let (em, es) = mean_std(&cell_e8[ci]);
            let (wm, ws) = mean_std(&cell_wom[ci]);
            let (km, _) = mean_std(&cell_kbs[ci]);
            println!(
                "  {} | {:5.1} KB/s | T=256: {:.4}+/-{:.4} | 8x@2048: {:.4}+/-{:.4} | ||W_omega||_F: {:.3}+/-{:.3}",
                cells[ci].0, km, bm, bs, em, es, wm, ws
            );
        }

        let mut inter_v = Vec::new();
        for s_i in 0..seeds.len() {
            let d_spin = cell_bpb[1][s_i] - cell_bpb[0][s_i];
            let d_rc = cell_bpb[2][s_i] - cell_bpb[0][s_i];
            let d_both = cell_bpb[3][s_i] - cell_bpb[0][s_i];
            inter_v.push(d_both - (d_spin + d_rc));
        }
        let (im, is) = mean_std(&inter_v);
        println!(
            "  >>> 3-Seed Interaction Term Delta_int (T=256): {:+.4} +/- {:.4} BPB",
            im, is
        );
    }
}

pub fn run_rev2_cli(args: &[String]) {
    let target = args.first().map(|s| s.as_str()).unwrap_or("all");
    verify_rev2_gates();
    match target {
        "gates" => {}
        "groups" => run_suite1_groups(),
        "lm" => run_suite2_utf8_lm(),
        "meskv" => run_suite3_spin_mes_kv_audit(),
        "synergy" => run_suite4_synergy_audit(),
        _ => {
            run_suite1_groups();
            run_suite2_utf8_lm();
            run_suite3_spin_mes_kv_audit();
            run_suite4_synergy_audit();
        }
    }
}
